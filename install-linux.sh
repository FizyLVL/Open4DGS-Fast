#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
command -v uv >/dev/null || { echo 'Install uv first (see README).'; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA driver is unavailable.'; exit 1; }
if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/nvcc" ]]; then
  export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
  export PATH="$CUDA_HOME/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo 'CUDA Toolkit with nvcc is required (tested manifest: 12.8).'; exit 1; }
export CUDA_HOME="${CUDA_HOME:-$(dirname -- "$(dirname -- "$(readlink -f -- "$(command -v nvcc)")")")}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u | paste -sd ';')}"
[[ "$TORCH_CUDA_ARCH_LIST" =~ ^[0-9]+\.[0-9]+(\;[0-9]+\.[0-9]+)*$ ]] || { echo 'Set TORCH_CUDA_ARCH_LIST explicitly for this GPU.'; exit 1; }
export UV_PROJECT_ENVIRONMENT="$root/.venv"
export MAX_JOBS="${MAX_JOBS:-4}"
(cd "$root/open4dgs-trigs" && uv sync --locked --inexact --no-dev --python 3.11 --preview-features extra-build-dependencies)
uv pip install --python "$root/.venv/bin/python" \
  'git+https://github.com/Parskatt/RoMaV2.git@v2.0.1' \
  'git+https://github.com/msu-video-group/memfof.git@a51de9fc59c6fe20ba08e079372c7b583d58a712'
"$root/.venv/bin/python" "$root/run_open4dgs.py" check-gpu

