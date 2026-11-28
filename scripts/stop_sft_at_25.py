"""Watch complete SFT checkpoint 25, then stop its process group safely."""
import json,os,signal,time,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/'outputs/qwen3_0p6b/autotrain';CONTROL.mkdir(parents=True,exist_ok=True)
STATE=ROOT/'outputs/qwen3_0p6b/logs/sft_run.json'
CKPT=ROOT/'outputs/qwen3_0p6b/sft_checkpoints'
def write(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split(')')[1].split()[0]!='Z'
 except FileNotFoundError:return False
def complete(step):
 p=CKPT/f'global_step_{step}'
 return (p/'data.pt').exists() and len(list(p.glob('model_world_size_8_rank_*.pt')))==8 and len(list(p.glob('optim_world_size_8_rank_*.pt')))==8
if (CONTROL/'sft_stopped_at_25.json').exists():raise SystemExit(0)
while True:
 state=json.loads(STATE.read_text());pid=state['pid']
 try:step=int((CKPT/'latest_checkpointed_iteration.txt').read_text())
 except (FileNotFoundError,ValueError):step=0
 if step>=25 and complete(25):
  if alive(pid):
   os.killpg(pid,signal.SIGTERM)
   for _ in range(100):
    if not alive(pid):break
    time.sleep(.2)
   if alive(pid):os.killpg(pid,signal.SIGKILL)
  state.update(state='paused_at_25',last_checkpoint_step=25)
  write(STATE,state)
  write(CONTROL/'sft_stopped_at_25.json',{'checkpoint':str(CKPT/'global_step_25'),'stopped':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'pid':pid})
  print('SFT checkpoint 25 complete; stopped SFT.',flush=True);break
 if not alive(pid):
  # Recover an interrupted SFT until checkpoint 25, keeping its global batch/length.
  log=CONTROL/f'sft_recovery_{int(time.time())}.log'
  env=os.environ.copy();env['PATH']='/home/jk/miniconda3/envs/SOD/bin:'+env['PATH']
  env.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',WANDB_MODE='offline',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
  old=Path(state['log']).read_text(errors='replace')[-100000:]
  micro=1 if ('out of memory' in old.lower() or state.get('micro_batch_size_per_gpu',2)==1) else 2
  with log.open('ab',buffering=0) as stream:
   p=subprocess.Popen(['bash','examples/SOD/run_sft_0p6b_4090.sh',f'data.micro_batch_size_per_gpu={micro}','trainer.resume_mode=auto','trainer.save_freq=1','trainer.max_ckpt_to_keep=2'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  state.update(pid=p.pid,log=str(log),micro_batch_size_per_gpu=micro,state='running')
  write(STATE,state);print('Recovered SFT',p.pid,'micro',micro,flush=True)
  time.sleep(10)
 time.sleep(.2)
