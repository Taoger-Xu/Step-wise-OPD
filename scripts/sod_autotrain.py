"""Local, restartable SFT25 -> merge -> memory tuning -> SOD supervisor.

All recovery state is persisted; no assistant or internet connection is needed.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import shutil
import urllib.request

TZ = ZoneInfo('Asia/Shanghai')
OOM_PATTERNS = ('out of memory', 'cuda_error_out_of_memory', 'cublas_status_alloc_failed', 'outofmemoryerror')
CORRUPT_PATTERNS = ('pytorchstreamreader', 'failed finding central directory', 'pickle data was truncated', 'eoferror')

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    descriptor=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)

def complete_checkpoint(folder, actor=False):
    model = folder/'actor' if actor else folder
    return ((folder/'data.pt').is_file() and (model/'huggingface/config.json').is_file()
            and all((model/f'{kind}_world_size_8_rank_{rank}.pt').is_file()
                    and (model/f'{kind}_world_size_8_rank_{rank}.pt').stat().st_size > 0
                    for kind in ('model', 'optim', 'extra_state') for rank in range(8)))

def checkpoint_step(path):
    return int(path.name.removeprefix('global_step_'))

def failure_kind(text):
    lower = text.lower()
    if 'sod_supervisor_initialization_timeout' in lower:
        return 'initialization_timeout'
    if any(p in lower for p in OOM_PATTERNS):
        return 'oom'
    if any(p in lower for p in CORRUPT_PATTERNS):
        return 'corrupt_checkpoint'
    return 'process_failure'

class Supervisor:
    def __init__(self, config_path):
        self.config_path = config_path.resolve()
        self.cfg = json.loads(config_path.read_text())
        self.root = Path(self.cfg['root'])
        self.control = config_path.parent
        self.state_path = self.control/'status.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.state.setdefault('profile_index', 0)
        self.state.setdefault('rejected_checkpoints', [])
        self.state.setdefault('attempt', 0)
        self.child = None
        self.stop_requested = False
        self.lock = (self.control/'supervisor.lock').open('w')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.env = os.environ.copy()
        for name in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
            self.env.pop(name, None)
        self.env.update(PATH=str(Path(self.cfg['python']).parent)+':/home/jk/miniconda3/condabin:'+self.env.get('PATH',''),
                        PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TORCHINDUCTOR_COMPILE_THREADS='2',
                        WANDB_MODE='offline', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                        TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', RAY_USAGE_STATS_ENABLED='0',
                        NCCL_P2P_DISABLE='1', NCCL_CUMEM_HOST_ENABLE='0',
                        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:False',
                        VLLM_USE_V1='1', CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
                        NO_PROXY='127.0.0.1,localhost,::1', no_proxy='127.0.0.1,localhost,::1',
                        STUDENT_MODEL_PATH=str(self.root/self.cfg['student_model']),
                        TEACHER_MODEL_PATH=str(self.root/self.cfg['teacher_model']),
                        OPEN_AGENT_RL=str(self.root/'dataset/Open-AgentRL-30K/Open-AgentRL-30K.parquet'),
                        AIME_2024=str(self.root/'dataset/Open-AgentRL-Eval/aime2024/aime_2024_problems.parquet'),
                        AIME_2025=str(self.root/'dataset/Open-AgentRL-Eval/aime2025/aime_2025_problems.parquet'),
                        TOOL_CONFIG_PATH=str(self.root/'recipe/demystify/sandbox_fusion_tool_config.yaml'),
                        SOD_SANDBOX_FUSION_URL='http://127.0.0.1:8080/run_code')
        self.event('supervisor_started', pid=os.getpid())

    def save(self, **updates):
        self.state.update(updates, updated=datetime.now(TZ).isoformat(), supervisor_pid=os.getpid())
        atomic_json(self.state_path, self.state)

    def event(self, event, **values):
        record=dict(time=datetime.now(TZ).isoformat(), event=event, **values)
        with (self.control/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)

    def stop(self, *_):
        self.stop_requested = True
        self.cleanup()
        self.save(state='stopped_by_signal')
        raise SystemExit(0)

    def cleanup(self):
        # The service cgroup contains only this supervisor and its training children.
        # Ray workers may have separate process groups; include their cgroup PIDs.
        pids=set()
        try:
            relative=next(line.split('::',1)[1] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
            if 'sod-autotrain.service' in relative:
                pids={int(p) for p in (Path('/sys/fs/cgroup')/relative.lstrip('/')/'cgroup.procs').read_text().split()}
        except (OSError,StopIteration):
            pass
        if self.child and self.child.poll() is None:
            try:os.killpg(self.child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:
                import psutil
                pids.update(p.pid for p in psutil.Process(self.child.pid).children(recursive=True))
            except Exception:pass
        pids.discard(os.getpid())
        for pid in pids:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        if pids:time.sleep(3)
        for pid in pids:
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass
        if self.child:
            try:self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:pass
        self.child=None

    def ensure_sandbox(self):
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for attempt in range(12):
            try:
                with opener.open('http://127.0.0.1:8080/openapi.json',timeout=5) as response:
                    if response.status==200:return
            except Exception:
                subprocess.run(['systemctl','--user','restart','sod-sandbox.service'],check=False)
                time.sleep(5)
        raise RuntimeError('SandboxFusion health check failed')

    def checkpoints(self, directory):
        try: committed=int((directory/'latest_checkpointed_iteration.txt').read_text())
        except (FileNotFoundError,ValueError): return []
        return sorted((p for p in directory.glob('global_step_*')
                       if p.name.removeprefix('global_step_').isdigit()
                       and checkpoint_step(p)<=committed
                       and str(p) not in self.state['rejected_checkpoints']
                       and complete_checkpoint(p,actor=True)),key=checkpoint_step)

    def durable_checkpoint(self, folder):
        files=[folder/'data.pt',*sorted((folder/'actor').glob('*.pt'))]
        record={}
        for path in files:
            with path.open('rb') as stream:os.fsync(stream.fileno())
            record[str(path.relative_to(folder))]=path.stat().st_size
        atomic_json(folder/'SUPERVISOR_COMPLETE.json',{'step':checkpoint_step(folder),'files':record})

    def gpu_busy(self):
        try:
            result=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            return any(float(value.strip())>2 for value in result.stdout.splitlines())
        except Exception:return True

    def run(self, phase, command, env=None, checkpoint_dir=None):
        self.cleanup()
        self.state['attempt']+=1
        stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S')
        log=self.control/f'{phase}_{stamp}_{self.state["attempt"]}.log'
        run_env=self.env.copy()
        if env:run_env.update(env)
        started=time.monotonic();last_activity=started;last_size=0;last_step=-1;training_started=False
        with log.open('ab',buffering=0) as stream:
            self.child=subprocess.Popen(command,cwd=self.root,env=run_env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            initial_checks=self.checkpoints(checkpoint_dir) if checkpoint_dir else []
            initial_step=checkpoint_step(initial_checks[-1]) if initial_checks else (1 if phase=='recovery_validation' else 0)
            self.save(phase=phase,state='running',child_pid=self.child.pid,log=str(log),command=command,
                      committed_step=checkpoint_step(initial_checks[-1]) if initial_checks else 0,
                      last_logged_step=initial_step)
            self.event('attempt_started',phase=phase,pid=self.child.pid,log=str(log),profile=self.cfg['profiles'][self.state['profile_index']])
            while self.child.poll() is None:
                time.sleep(5)
                size=log.stat().st_size
                if size!=last_size:last_activity=time.monotonic();last_size=size
                if checkpoint_dir:
                    checks=self.checkpoints(checkpoint_dir)
                    if checks:
                        step=checkpoint_step(checks[-1])
                        if step!=self.state.get('committed_step'):
                            self.durable_checkpoint(checks[-1])
                            self.save(committed_step=step,checkpoint=str(checks[-1]))
                            self.event('checkpoint_committed',step=step,path=str(checks[-1]))
                if time.monotonic()-last_activity>self.cfg['idle_timeout_seconds']:
                    if self.gpu_busy():last_activity=time.monotonic()
                    else:
                        self.event('idle_watchdog_restart',phase=phase);self.cleanup();break
                if time.monotonic()-started>self.cfg['attempt_timeout_seconds']:
                    self.event('attempt_timeout_restart',phase=phase);self.cleanup();break
                # Parse bounded log tails for status, never interrupt long active generation merely for silence.
                if size:
                    with log.open('rb') as reader:
                        reader.seek(max(0,size-131072));text=reader.read().decode(errors='replace')
                    steps=re.findall(r'(?:training/global_step:|step:)(\d+)',text)
                    if 'Training Progress:' in text or 'ISOLATED MEMORY PROBE:' in text:
                        training_started=True
                    if steps and int(steps[-1])!=last_step:
                        last_step=int(steps[-1]);self.save(last_logged_step=last_step)
                    total=re.findall(r'Total training steps: (\d+)',text)
                    if total and phase=='train' and self.state.get('target_steps')!=int(total[-1]):self.save(target_steps=int(total[-1]))
                if phase in ('recovery_validation','memory_probe','train') and not training_started and time.monotonic()-started>self.cfg.get('initialization_timeout_seconds',600):
                    stream.write(b'\nSOD_SUPERVISOR_INITIALIZATION_TIMEOUT\n')
                    self.event('initialization_timeout_restart',phase=phase)
                    self.cleanup();break
            rc=self.child.returncode if self.child else -9
        text=log.read_text(errors='replace')
        self.cleanup()
        self.save(returncode=rc,state='attempt_finished')
        self.event('attempt_finished',phase=phase,returncode=rc,kind=failure_kind(text) if rc else 'success')
        return rc,text,log

    def common_args(self, profile, output):
        boolean=lambda x:str(x)
        cfg=self.cfg
        return [f'actor_rollout_ref.actor.fsdp_config.param_offload=True',
                'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True',
                'actor_rollout_ref.ref.fsdp_config.param_offload=True',
                f'actor_rollout_ref.actor.ppo_max_token_len_per_gpu={profile["token_budget"]}',
                f'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={profile["token_budget"]}',
                f'actor_rollout_ref.ref.log_prob_max_token_len_per_gpu={profile["token_budget"]}',
                f'actor_rollout_ref.actor.ulysses_sequence_parallel_size={profile["sp"]}',
                f'actor_rollout_ref.ref.ulysses_sequence_parallel_size={profile["sp"]}',
                f'actor_rollout_ref.rollout.tensor_model_parallel_size={profile["tp"]}',
                f'actor_rollout_ref.model.enable_activation_offload={boolean(profile["activation_offload"])}',
                'actor_rollout_ref.model.enable_gradient_checkpointing=True',
                'actor_rollout_ref.actor.entropy_from_logits_with_chunking=True',
                'actor_rollout_ref.actor.entropy_checkpointing=True',
                f'actor_rollout_ref.rollout.gpu_memory_utilization={profile["gpu_memory_utilization"]}',
                f'actor_rollout_ref.rollout.max_num_seqs={profile["max_num_seqs"]}',
                f'actor_rollout_ref.rollout.max_num_batched_tokens={profile["prefill_tokens"]}',
                'actor_rollout_ref.rollout.enforce_eager=True',
                'actor_rollout_ref.rollout.free_cache_engine=True',
                f'actor_rollout_ref.rollout.max_model_len={cfg["max_prompt_length"]+cfg["max_response_length"]}',
                f'actor_rollout_ref.rollout.agent.num_workers=8',
                'actor_rollout_ref.rollout.val_kwargs.do_sample=True',
                f'trainer.default_local_dir={output}', 'trainer.logger=[console,wandb]',
                'trainer.del_local_ckpt_after_load=False',
                f'trainer.max_actor_ckpt_to_keep={cfg["keep_checkpoints"]}',
                'trainer.max_critic_ckpt_to_keep=1',
                'ray_kwargs.ray_init.num_cpus=96',
                '+ray_kwargs.ray_init.object_store_memory=2147483648',
                '+ray_kwargs.ray_init._node_ip_address=127.0.0.1']

    def lower_profile(self, kind, log):
        index=self.state['profile_index']
        if kind in ('oom','initialization_timeout','insufficient_headroom') and index<len(self.cfg['profiles'])-1:
            self.save(profile_index=index+1)
            self.event('profile_lowered',reason=kind,old=index,new=index+1,log=str(log))
        else:
            self.event('retry_same_profile',reason=kind,index=index,log=str(log))

    def wait_sft_and_merge(self):
        marker=self.control/'sft_stopped_at_25.json'
        self.save(phase='wait_sft25',state='waiting')
        while not marker.exists() or not complete_checkpoint(self.root/self.cfg['sft_checkpoint']):
            time.sleep(2)
        target=self.root/self.cfg['student_model']
        if (target/'MERGE_COMPLETE.json').exists():return
        partial=target.with_name(target.name+'.partial')
        while True:
            if partial.exists():shutil.rmtree(partial)
            command=[self.cfg['python'],'-m','verl.model_merger','merge','--backend','fsdp',
                     '--local_dir',str(self.root/self.cfg['sft_checkpoint']),'--target_dir',str(partial)]
            rc,text,log=self.run('merge',command)
            if rc==0 and (partial/'config.json').exists() and list(partial.glob('*.safetensors')):
                atomic_json(partial/'MERGE_COMPLETE.json',{'source':self.cfg['sft_checkpoint'],'time':datetime.now(TZ).isoformat()})
                if target.exists():raise RuntimeError(f'Refusing to overwrite unmarked model: {target}')
                partial.rename(target)
                self.event('sft25_merged',path=str(target));return
            time.sleep(30)

    def resume_check(self):
        if self.state.get('resume_verified'):return
        source=self.root/self.cfg['smoke_source'];checkpoint=source/'sod_checkpoints/global_step_1'
        if not complete_checkpoint(checkpoint,actor=True):
            raise RuntimeError('The known smoke checkpoint needed for the recovery validation is missing.')
        output=self.control/'recovery_validation'
        while True:
            self.ensure_sandbox()
            profile=self.cfg['profiles'][self.state['profile_index']]
            args=self.common_args(profile,output)+[
                'data.train_batch_size=4','actor_rollout_ref.actor.ppo_mini_batch_size=2',
                'data.max_response_length=512','actor_rollout_ref.rollout.n=2',
                'actor_rollout_ref.rollout.max_model_len=3072',
                'actor_rollout_ref.rollout.agent.num_workers=2',
                'actor_rollout_ref.rollout.multi_turn.max_user_turns=4',
                'actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4',
                'reward_model.reward_kwargs.max_resp_len=512',
                'reward_model.reward_kwargs.overlong_buffer_cfg.len=128',
                'trainer.total_training_steps=2','trainer.save_freq=2','trainer.test_freq=-1',
                'trainer.val_before_train=False','trainer.resume_mode=resume_path',
                f'trainer.resume_from_path={checkpoint}', 'trainer.logger=[console]']
            env={'OPEN_AGENT_RL':str(source/'rl_train.parquet'), 'AIME_2024':str(source/'aime_val.parquet'),
                 'AIME_2025':str(source/'aime_val.parquet'),'EXPERIMENT_NAME':'sod_recovery_validation'}
            rc,text,log=self.run('recovery_validation',['bash','examples/SOD/run_sod.sh',*args],env,output)
            if rc==0 and complete_checkpoint(output/'global_step_2',actor=True):
                self.save(resume_verified=True);self.event('real_checkpoint_resume_verified',step=2);return
            self.lower_profile(failure_kind(text),log);time.sleep(30)

    def probe_profiles(self):
        if self.state.get('memory_probe_passed'):return
        source=self.root/self.cfg['smoke_source']
        while True:
            profile=self.cfg['profiles'][self.state['profile_index']]
            output=self.control/'memory_probes'/profile['name']
            args=self.common_args(profile,output)+[
                'data.train_batch_size=4','actor_rollout_ref.actor.ppo_mini_batch_size=4',
                'actor_rollout_ref.rollout.n=2','actor_rollout_ref.rollout.agent.num_workers=2',
                'trainer.total_training_steps=1','trainer.save_freq=-1','trainer.test_freq=-1',
                'trainer.val_before_train=False','trainer.resume_mode=disable','trainer.logger=[console]',
                'custom_reward_function.path=scripts/sod_memory_probe.py',
                'custom_reward_function.name=compute_score']
            env={'OPEN_AGENT_RL':str(source/'rl_train.parquet'),'AIME_2024':str(source/'aime_val.parquet'),
                 'AIME_2025':str(source/'aime_val.parquet'), 'EXPERIMENT_NAME':'isolated_memory_probe',
                 'SOD_ISOLATED_MEMORY_PROBE':'1','SOD_TRAIN_ENTRYPOINT':'scripts.sod_memory_probe'}
            rc,text,log=self.run('memory_probe',['bash','examples/SOD/run_sod.sh',*args],env)
            if rc==0 and 'training/global_step:1' in text:
                peaks=re.findall(r'perf/max_memory_allocated_gb:([0-9.]+)',text)
                peak=max(map(float,peaks)) if peaks else float('inf')
                if peak>self.cfg.get('probe_max_allocated_gib',21.0):
                    self.event('probe_insufficient_headroom',peak_gib=peak,profile=profile)
                    self.lower_profile('insufficient_headroom',log)
                    time.sleep(30)
                    continue
                self.save(memory_probe_passed=True,tested_profile=profile,memory_probe_peak_gib=peak)
                self.event('full_length_memory_probe_passed',profile=profile,log=str(log));return
            self.lower_profile(failure_kind(text),log);time.sleep(30)

    def train(self):
        directory=self.root/self.cfg['output_dir'];directory.mkdir(parents=True,exist_ok=True)
        failures=0
        while True:
            if shutil.disk_usage(self.root).free<50*1024**3:
                self.save(phase='train',state='waiting_for_disk_space');time.sleep(300);continue
            self.ensure_sandbox()
            profile=self.cfg['profiles'][self.state['profile_index']]
            checks=self.checkpoints(directory);checkpoint=checks[-1] if checks else None
            if checkpoint and self.state.get('target_steps') and checkpoint_step(checkpoint)>=self.state['target_steps']:
                self.save(phase='complete',state='completed');self.event('training_complete',step=checkpoint_step(checkpoint));return
            args=self.common_args(profile,directory)+[
                f'data.train_batch_size={self.cfg["train_batch_size"]}',
                f'data.max_prompt_length={self.cfg["max_prompt_length"]}',
                f'data.max_response_length={self.cfg["max_response_length"]}',
                f'actor_rollout_ref.actor.ppo_mini_batch_size={self.cfg["ppo_mini_batch_size"]}',
                f'actor_rollout_ref.rollout.n={self.cfg["responses_per_prompt"]}',
                f'actor_rollout_ref.rollout.multi_turn.max_user_turns={self.cfg["max_turns"]}',
                f'actor_rollout_ref.rollout.multi_turn.max_assistant_turns={self.cfg["max_turns"]}',
                f'actor_rollout_ref.rollout.val_kwargs.n={self.cfg["validation_samples"]}',
                f'trainer.save_freq={self.cfg["checkpoint_every"]}',
                f'trainer.test_freq={self.cfg["validation_every"]}',
                f'trainer.total_epochs={self.cfg["epochs"]}',
                'trainer.val_before_train=False']
            if checkpoint:
                args+=['trainer.resume_mode=resume_path',f'trainer.resume_from_path={checkpoint}']
            else:args+=['trainer.resume_mode=disable']
            rc,text,log=self.run('train',['bash','examples/SOD/run_sod.sh',*args],
                                 {'EXPERIMENT_NAME':'qwen3_0p6b_sod_from_sft25'},directory)
            totals=re.findall(r'Total training steps: (\d+)',text)
            if totals:self.save(target_steps=int(totals[-1]))
            checks=self.checkpoints(directory)
            if rc==0 and checks and self.state.get('target_steps') and checkpoint_step(checks[-1])>=self.state['target_steps']:
                self.save(phase='complete',state='completed');self.event('training_complete',step=checkpoint_step(checks[-1]));return
            kind=failure_kind(text)
            if kind=='corrupt_checkpoint' and checkpoint:
                self.state['rejected_checkpoints'].append(str(checkpoint));self.save()
                self.event('checkpoint_rejected',path=str(checkpoint))
            self.lower_profile(kind,log)
            failures+=1
            time.sleep(min(300,30*2**min(failures-1,4)))

    def main(self):
        self.wait_sft_and_merge()
        self.resume_check()
        self.probe_profiles()
        self.train()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args()
    supervisor=Supervisor(args.config)
    try:supervisor.main()
    finally:supervisor.cleanup()

if __name__=='__main__':main()
