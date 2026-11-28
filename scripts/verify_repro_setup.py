"""Check local reproduction data, weights, CUDA and training imports."""
from pathlib import Path
import importlib
import json
import pyarrow.parquet as pq
import torch
from transformers import AutoConfig, AutoTokenizer
from safetensors import safe_open

root = Path(__file__).resolve().parents[1]
for path in sorted((root / 'dataset').rglob('*.parquet')):
    meta = pq.read_metadata(path)
    print(path.relative_to(root), 'rows=', meta.num_rows, 'columns=', meta.schema.names)
for name in ['Qwen3-0.6B', 'Qwen3-1.7B', 'SOD-GRPO_teacher-4B', 'SOD-Qwen3-1.7B-SFT']:
    path = root / 'models' / name
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    index = path / 'model.safetensors.index.json'
    files = set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
    for filename in files:
        assert (path / filename).stat().st_size > 0, filename
        with safe_open(path / filename, framework='pt') as weights:
            assert len(weights.keys()) > 0
    print(name, config.model_type, 'vocab=',len(tokenizer), 'weight_files=',len(files))
for name in ['vllm', 'flash_attn', 'ray', 'tensordict', 'verl.trainer.fsdp_sft_trainer', 'verl.trainer.main_ppo', 'recipe.demystify.reward']:
    importlib.import_module(name)
    print('import OK:', name)
assert torch.cuda.is_available()
print('torch=', torch.__version__, 'CUDA=',torch.version.cuda,'GPU count=',torch.cuda.device_count())
for device in range(torch.cuda.device_count()):
    x = torch.ones((32,32),device=f'cuda:{device}')
    assert (x @ x)[0,0].item()==32
print('CUDA matmul OK on all GPUs')
