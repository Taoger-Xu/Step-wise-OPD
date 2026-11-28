"""Download pinned reproduction assets to dataset/ and models/. Reruns resume downloads."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
(ROOT / '.local_setup').mkdir(exist_ok=True)
REPOS = [
    ('dataset', 'Gen-Verse/Open-AgentRL-SFT-3K', '29f7c779329730068f425ef9995f50440ff9a3f2'),
    ('dataset', 'Gen-Verse/Open-AgentRL-30K', '660eca7324319cd69a57738228a5e8e336f3bb40'),
    ('dataset', 'Gen-Verse/Open-AgentRL-Eval', '077b7dc22a73114216fa1a814a21ca31258573f6'),
    ('model', 'Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca'),
    ('model', 'Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'),
    ('model', 'youngzhong/SOD-GRPO_teacher-4B', 'fd4bded1e029aebd951be069dec63972e0bfb2c6'),
    ('model', 'Taoger-Xu/SOD-Qwen3-1.7B-SFT', 'd97cb0bf59d923c574ab4edf6cd157ed119a2a9a'),
]
manifest = []
api = HfApi()
for kind, repo, revision in REPOS:
    info = api.repo_info(repo, repo_type=kind, revision=revision)
    dest = ROOT / ('dataset' if kind == 'dataset' else 'models') / repo.split('/')[-1]
    print(f'Downloading {repo} @ {info.sha} -> {dest}', flush=True)
    snapshot_download(repo, repo_type=kind, revision=info.sha, local_dir=dest, max_workers=4,
                      ignore_patterns=['*.bin', '*.pt', '*.pth', 'original/*'])
    manifest.append(dict(repo=repo, type=kind, revision=info.sha, path=str(dest.relative_to(ROOT))))
    (ROOT / '.local_setup/assets-manifest.json').write_text(json.dumps(manifest, indent=2))
print('All assets downloaded.', flush=True)
