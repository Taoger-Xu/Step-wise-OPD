#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONDA_BASE="$(conda info --base)"
if [[ ! -x "$CONDA_BASE/envs/SOD/bin/python" ]]; then
  conda create -n SOD --override-channels -c conda-forge python=3.11 pip -y
fi
mkdir -p .local_setup/wheels
uv pip install --python "$CONDA_BASE/envs/SOD/bin/python" --find-links .local_setup/wheels -r examples/SOD/requirements-local.txt -e '.[vllm,math]'
mkdir -p .local_setup/wheels
WHEEL=flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
if [[ ! -f ".local_setup/wheels/$WHEEL" ]]; then
  curl -fL --retry 3 -o ".local_setup/wheels/$WHEEL" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/$WHEEL"
fi
uv pip install --python "$CONDA_BASE/envs/SOD/bin/python" ".local_setup/wheels/$WHEEL"
if [[ ! -d .local_setup/SandboxFusion/.git ]]; then
  git clone https://github.com/bytedance/SandboxFusion.git .local_setup/SandboxFusion
  git -C .local_setup/SandboxFusion checkout 469de0845cb7d665bc68044d541aa3aa28c5b30a
fi
if [[ ! -x "$CONDA_BASE/envs/sandbox-runtime/bin/python" ]]; then
  conda create -n sandbox-runtime --override-channels -c conda-forge python=3.11 pip -y
fi
uv pip install --python "$CONDA_BASE/envs/sandbox-runtime/bin/python" -e .local_setup/SandboxFusion 'numpy<2' sympy scipy pandas matplotlib httpx
mkdir -p .local_setup/SandboxFusion/docs/build
"$CONDA_BASE/envs/SOD/bin/python" -m pip freeze > .local_setup/requirements-freeze.txt
