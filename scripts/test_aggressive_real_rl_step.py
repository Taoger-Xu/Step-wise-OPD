"""One short, real rollout/update/checkpoint at the SOD aggressive hardware profile."""
import json
from pathlib import Path

from sod_autotrain import Supervisor, complete_checkpoint

ROOT = Path(__file__).resolve().parents[1]
config = json.loads((ROOT / "examples/SOD/alternating_4090.json").read_text())["sod"]["aggressive"]
control = ROOT / "outputs/qwen3_0p6b/aggressive_real_rl_test"
control.mkdir(parents=True, exist_ok=True)
base = json.loads((ROOT / "outputs/qwen3_0p6b/autotrain/config.json").read_text())
base["profiles"] = [{"name": "aggressive_real_short", "token_budget": config["token_budget"],
                     "sp": config["sequence_parallel"], "tp": config["tensor_parallel"],
                     "gpu_memory_utilization": config["gpu_memory_utilization"],
                     "max_num_seqs": config["max_num_seqs"],
                     "prefill_tokens": config["max_num_batched_tokens"],
                     "activation_offload": config["activation_offload"]}]
base["student_model"] = "models/qwen3_0p6b_sft25_hf"
config_path = control / "config.json"
config_path.write_text(json.dumps(base, indent=2))
supervisor = Supervisor(config_path)
output = control / "checkpoints"
source = ROOT / base["smoke_source"]
args = supervisor.common_args(base["profiles"][0], output) + [
    "data.train_batch_size=4", "actor_rollout_ref.actor.ppo_mini_batch_size=2",
    "data.max_response_length=512", "actor_rollout_ref.rollout.n=2",
    "actor_rollout_ref.rollout.max_model_len=3072",
    "actor_rollout_ref.rollout.agent.num_workers=2",
    "actor_rollout_ref.rollout.multi_turn.max_user_turns=4",
    "actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4",
    "reward_model.reward_kwargs.max_resp_len=512",
    "reward_model.reward_kwargs.overlong_buffer_cfg.len=128",
    "trainer.total_training_steps=1", "trainer.save_freq=1", "trainer.test_freq=-1",
    "trainer.val_before_train=False", "trainer.resume_mode=disable", "trainer.logger=[console]"]
env = {"OPEN_AGENT_RL": str(source / "rl_train.parquet"),
       "AIME_2024": str(source / "aime_val.parquet"),
       "AIME_2025": str(source / "aime_val.parquet"),
       "EXPERIMENT_NAME": "aggressive_real_short_rl_test"}
supervisor.ensure_sandbox()
rc, text, log = supervisor.run("real_rl", ["bash", "examples/SOD/run_sod.sh", *args], env, output)
checkpoint = output / "global_step_1"
result = {"returncode": rc, "real_rollout": "ISOLATED MEMORY PROBE" not in text,
          "completed_step": "training/global_step:1" in text,
          "complete_checkpoint": complete_checkpoint(checkpoint, actor=True),
          "log": str(log), "checkpoint": str(checkpoint), "profile": base["profiles"][0],
          "train_batch_size": 4, "rollout_n": 2, "max_response_length": 512}
(control / "result.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
if rc or not all((result["real_rollout"], result["completed_step"], result["complete_checkpoint"])):
    raise SystemExit(1)
