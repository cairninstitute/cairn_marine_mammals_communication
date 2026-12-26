#!/usr/bin/env bash
# Prepare and VERIFY a CUDA toolkit (CUDA_HOME) so the Megatron/Nemotron track's
# source-only CUDA dependencies (Transformer Engine, mamba-ssm / causal-conv1d,
# fast-hadamard-transform) can build. See docs/megatron_training.md.
#
# IMPORTANT: a real `nvcc` compiler driver is required. The PyPI
# `nvidia-cuda-nvcc-cu12` wheel ships only `ptxas`, NOT `nvcc`, so pip wheels
# alone are NOT enough. Provide nvcc via ONE of:
#   (A) NGC PyTorch container  — nvcc + Transformer Engine prebuilt (recommended)
#   (B) conda/micromamba       — `micromamba install -c nvidia cuda-nvcc=12.8 \
#                                   cuda-cudart-dev cuda-cccl libcublas-dev`  (no root)
#   (C) CUDA runfile, user path — `sh cuda_12.8.*_linux.run --toolkit --silent \
#                                   --toolkitpath=$HOME/cuda-12.8`            (no root)
#   (D) system install         — apt/yum CUDA toolkit                        (needs root)
#
# This script then points CUDA_HOME at that toolkit, sets the Blackwell arch,
# validates nvcc actually compiles, and aborts clearly if only ptxas is present.
#
# Usage (inside your venv, cu12x torch installed):
#   export CUDA_HOME=/path/to/toolkit   # or let the script auto-detect nvcc on PATH
#   source scripts/setup_cuda_toolkit.sh
#   pip install -e '.[megatron]'

set -euo pipefail

# Match torch's CUDA build (e.g. torch 2.7.x+cu128 -> 12.8). Informational.
TORCH_CUDA="$(python -c 'import torch;print(torch.version.cuda)' 2>/dev/null || echo unknown)"
echo "[setup_cuda_toolkit] torch CUDA: ${TORCH_CUDA}"

# --- locate a real nvcc ---------------------------------------------------
find_nvcc() {
  if [ -n "${CUDA_HOME:-}" ] && [ -x "${CUDA_HOME}/bin/nvcc" ]; then
    echo "${CUDA_HOME}/bin/nvcc"; return
  fi
  if command -v nvcc >/dev/null 2>&1; then command -v nvcc; return; fi
  for d in "$HOME"/cuda-* /usr/local/cuda* "${CONDA_PREFIX:-/nonexistent}"; do
    [ -x "$d/bin/nvcc" ] && { echo "$d/bin/nvcc"; return; }
  done
  echo ""
}

NVCC="$(find_nvcc)"
if [ -z "${NVCC}" ]; then
  echo "[setup_cuda_toolkit] ERROR: no 'nvcc' found." >&2
  echo "  The pip 'nvidia-cuda-nvcc-cu12' wheel provides only ptxas, not nvcc." >&2
  echo "  Install a real toolkit (see options A-D in this script's header), then" >&2
  echo "  set CUDA_HOME or put nvcc on PATH and re-source this script." >&2
  return 1 2>/dev/null || exit 1
fi

CUDA_HOME="$(cd "$(dirname "${NVCC}")/.." && pwd)"
export CUDA_HOME CUDA_PATH="${CUDA_HOME}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
# Blackwell (RTX 50xx / B200 / GB200) is compute capability 12.0.
export CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-120}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"

echo "[setup_cuda_toolkit] CUDA_HOME=${CUDA_HOME}"
"${NVCC}" --version | tail -3

# --- verify nvcc can actually build for Blackwell -------------------------
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' RETURN
cat > "$tmp/t.cu" <<'EOF'
#include <cstdio>
__global__ void k(){}
int main(){ k<<<1,1>>>(); return cudaDeviceSynchronize(); }
EOF
if "${NVCC}" -arch=sm_120 "$tmp/t.cu" -o "$tmp/t" 2>"$tmp/err"; then
  echo "[setup_cuda_toolkit] OK: nvcc compiles + links for sm_120 (Blackwell)."
  echo "[setup_cuda_toolkit] next: pip install -e '.[megatron]'"
else
  echo "[setup_cuda_toolkit] ERROR: nvcc failed to build a trivial kernel:" >&2
  tail -12 "$tmp/err" >&2
  return 1 2>/dev/null || exit 1
fi
