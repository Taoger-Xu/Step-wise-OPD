"""Run an isolated SFT -> real checkpoint merge -> one SOD update smoke test."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--run-dir', type=Path, required=True)
parser.add_argument('--from-stage', choices=['sft', 'merge', 'sod'], default='sft')
args = parser.parse_args()
run = args.run_dir.resolve()
run.mkdir(parents=True, exist_ok=True)
if args.from_stage == 'sft' and not (run/'sft_train.parquet').exists():
    import pyarrow.parquet as pq
    table = pq.read_table(ROOT/'dataset/Open-AgentRL-SFT-3K/full_sft_3k_shuffled_v4.parquet')
    rows = table.to_pylist()
    longest = max(range(len(rows)), key=lambda i: sum(len(m.get('content') or '') for m in rows[i]['messages']))
    indices = list(dict.fromkeys([longest] + list(range(16))))[:16]
    subset = table.take(indices)
    pq.write_table(subset, run/'sft_train.parquet')
    # DP=2, micro batch=4 and drop_last require at least 8 validation rows.
    pq.write_table(subset, run/'sft_val.parquet')
    rl = pq.read_table(ROOT/'dataset/Open-AgentRL-30K/Open-AgentRL-30K.parquet')
    choices = [i for i, row in enumerate(rl.to_pylist())
               if 'code' not in row['data_source'].lower() and len(row['prompt'][0]['content']) < 2000][:8]
    pq.write_table(rl.take(choices), run/'rl_train.parquet')
    pq.write_table(pq.read_table(ROOT/'dataset/Open-AgentRL-Eval/aime2024/aime_2024_problems.parquet').slice(0, 2),
                   run/'aime_val.parquet')
env = os.environ.copy()
env.update(PATH=str(Path(sys.executable).parent) + ':' + env['PATH'], PYTHONUNBUFFERED='1',
           PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           WANDB_MODE='offline', NCCL_P2P_DISABLE='1', NCCL_CUMEM_HOST_ENABLE='0', VLLM_USE_V1='1',
           CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
           STUDENT_MODEL_PATH=str(run/'sft_hf'),
           TEACHER_MODEL_PATH=str(ROOT/'models/SOD-GRPO_teacher-4B'),
           OPEN_AGENT_RL=str(run/'rl_train.parquet'), AIME_2024=str(run/'aime_val.parquet'),
           AIME_2025=str(run/'aime_val.parquet'),
           TOOL_CONFIG_PATH=str(ROOT/'recipe/demystify/sandbox_fusion_tool_config.yaml'),
           SOD_SANDBOX_FUSION_URL='http://127.0.0.1:8080/run_code',
           DEFAULT_LOCAL_DIR=str(run/'sod_checkpoints'),
           EXPERIMENT_NAME='qwen3_0p6b_pipeline_smoke')
status = {'run_dir': str(run), 'pid': os.getpid()}
def phase(name, command):
    status.update(stage=name, state='running', updated=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), command=command)
    (run/'status.json').write_text(json.dumps(status, indent=2))
    print('Starting', name, flush=True)
    with (run/f'{name}.log').open('ab', buffering=0) as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    status.update(state='passed' if result.returncode == 0 else 'failed', returncode=result.returncode)
    (run/'status.json').write_text(json.dumps(status, indent=2))
    if result.returncode:
        raise SystemExit(f'{name} failed with exit code {result.returncode}; see {run/name}.log')

if args.from_stage == 'sft':
    phase('sft', ['bash', 'examples/SOD/run_sft_0p6b_4090.sh',
                 f'data.train_files={run}/sft_train.parquet', f'data.val_files={run}/sft_val.parquet',
                 'data.train_batch_size=8', 'data.micro_batch_size_per_gpu=4',
                 'trainer.total_training_steps=2', 'trainer.save_freq=1',
                 'trainer.resume_mode=disable', 'trainer.logger=[console]',
                 f'trainer.default_local_dir={run}/sft_checkpoints'])
if args.from_stage in ['sft', 'merge']:
    step = int((run/'sft_checkpoints/latest_checkpointed_iteration.txt').read_text())
    phase('merge', [sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
                   '--local_dir', str(run/f'sft_checkpoints/global_step_{step}'),
                   '--target_dir', str(run/'sft_hf')])
phase('sod', ['bash', 'examples/SOD/run_sod.sh',
              'data.train_batch_size=4', 'data.max_response_length=1024',
              'actor_rollout_ref.actor.ppo_mini_batch_size=2',
              'actor_rollout_ref.actor.fsdp_config.param_offload=True',
              'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True',
              'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=6144',
              'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=6144',
              'actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=6144',
              'actor_rollout_ref.actor.entropy_from_logits_with_chunking=True',
              'actor_rollout_ref.actor.entropy_checkpointing=True',
              'actor_rollout_ref.rollout.gpu_memory_utilization=0.5',
              'actor_rollout_ref.rollout.max_num_seqs=8',
              'actor_rollout_ref.rollout.max_num_batched_tokens=2048',
              'actor_rollout_ref.rollout.enforce_eager=True',
              'actor_rollout_ref.rollout.free_cache_engine=True',
              'actor_rollout_ref.rollout.max_model_len=3584',
              'actor_rollout_ref.rollout.n=2',
              'actor_rollout_ref.rollout.val_kwargs.n=1',
              'actor_rollout_ref.rollout.val_kwargs.do_sample=True',
              'actor_rollout_ref.rollout.multi_turn.max_user_turns=4',
              'actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4',
              'actor_rollout_ref.rollout.agent.num_workers=2',
              'reward_model.reward_kwargs.max_resp_len=1024',
              'reward_model.reward_kwargs.overlong_buffer_cfg.len=128',
              'trainer.total_training_steps=1', 'trainer.save_freq=1', 'trainer.test_freq=1',
              'trainer.logger=[console]', 'trainer.resume_mode=disable',
              'trainer.log_val_generations=2', f'trainer.rollout_data_dir={run}/rollouts',
              f'trainer.validation_data_dir={run}/validation',
              'ray_kwargs.ray_init.num_cpus=32',
              '+ray_kwargs.ray_init.object_store_memory=1073741824'])
status.update(stage='complete', state='passed')
(run/'status.json').write_text(json.dumps(status, indent=2))
print('Full pipeline smoke test passed.', flush=True)
