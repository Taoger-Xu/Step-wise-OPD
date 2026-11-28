#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BASE="$(conda info --base)"
cd "$ROOT/.local_setup/SandboxFusion"
export PATH="$CONDA_BASE/envs/sandbox-runtime/bin:$PATH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SOD_SANDBOX_MAX_RUN_SECONDS="${SOD_SANDBOX_MAX_RUN_SECONDS:-10}"
exec "$CONDA_BASE/envs/sandbox-runtime/bin/python" -m uvicorn sandbox.server.server:app --host 127.0.0.1 --port "${SOD_SANDBOX_PORT:-8080}"
