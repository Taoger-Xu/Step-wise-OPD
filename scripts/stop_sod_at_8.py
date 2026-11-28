"""Stop the local SOD pipeline once the complete step-8 checkpoint is committed."""
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from sod_autotrain import atomic_json, complete_checkpoint

CKPTS = ROOT / 'outputs/qwen3_0p6b/sod_from_sft_full'
CONTROL = ROOT / 'outputs/qwen3_0p6b/alternating/sod'
MARKER = CONTROL / 'stopped_at_8_for_migration.json'

while True:
    if MARKER.exists():
        break
    try:
        committed = int((CKPTS / 'latest_checkpointed_iteration.txt').read_text())
    except (FileNotFoundError, ValueError):
        committed = 0
    target = CKPTS / 'global_step_8'
    if committed >= 8 and complete_checkpoint(target, actor=True):
        # Disable restart before stopping; the pipeline may otherwise begin step 9.
        subprocess.run(['systemctl', '--user', 'disable', 'sod-pipeline.service'], check=True)
        subprocess.run(['systemctl', '--user', 'stop', 'sod-pipeline.service'], check=False)
        state = subprocess.run(['systemctl', '--user', 'is-active', 'sod-pipeline.service'],
                               capture_output=True, text=True).stdout.strip()
        if state in ('active', 'activating'):
            raise RuntimeError(f'Pipeline did not stop: {state}')
        payload = {'checkpoint': str(target), 'committed_step': committed,
                   'service_state': state,
                   'stopped_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
        atomic_json(MARKER, payload)
        atomic_json(CONTROL / 'status.json',
                    {'state': 'paused_for_migration', 'last_complete_step': committed,
                     'checkpoint': str(target), 'service_state': state})
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        break
    time.sleep(0.5)
