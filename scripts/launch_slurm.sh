#!/usr/bin/env bash
# Multi-node launcher for the Megatron/Nemotron training track — runs inside the
# supported NeMo container (nvcr.io/nvidia/nemo:26.10) via SLURM + pyxis/enroot,
# so nothing needs to be installed on the cluster. See docs/megatron_training.md.
#
# This drives scripts/train_megatron.py only; it never touches the custom trainer
# or the DDP path (PR #1).
#
# Submit (parallelism comes from the YAML; GPU count must match it — see docs):
#   sbatch --nodes=1 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/nemotron_dense_large.yaml
#   sbatch --nodes=2 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/gpt_moe_large.yaml
#
# Override the image or GPUs/node via env:
#   NEMO_IMAGE=nvcr.io#nvidia/nemo:26.10  GPUS_PER_NODE=8  sbatch ... scripts/launch_slurm.sh <cfg>
#
# Requires pyxis/enroot on the cluster (standard on NVIDIA HPC). If your cluster
# uses a prebuilt .sqsh instead, set NEMO_IMAGE to its path. No-pyxis fallback:
# see docs/megatron_training.md ("Running on SLURM without pyxis").

#SBATCH --job-name=dolittle-megatron
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one task/node; torchrun spawns per-GPU procs
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm-%j.out

set -euo pipefail

CONFIG="${1:?usage: sbatch [--nodes=N --gres=gpu:G] scripts/launch_slurm.sh <config.yaml>}"
NEMO_IMAGE="${NEMO_IMAGE:-nvcr.io#nvidia/nemo:26.10}"   # pyxis image ref (note the '#')
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"                        # repo on the shared filesystem
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT="${MASTER_PORT:-29500}"

echo "Image:  ${NEMO_IMAGE}"
echo "Nodes:  ${SLURM_JOB_NUM_NODES:-1} x ${GPUS_PER_NODE} GPUs | master ${MASTER_ADDR}:${MASTER_PORT}"
echo "Repo:   ${REPO} -> /work   | Config: ${CONFIG}"

# One task per node; pyxis starts the NeMo container, torchrun spawns per-GPU ranks.
# Everything (megatron-bridge/core, TE, Mamba kernels) is already in the image.
srun --ntasks-per-node=1 \
     --container-image="${NEMO_IMAGE}" \
     --container-mounts="${REPO}:/work" \
     --container-workdir=/work \
     bash -c "
       export PYTHONPATH=/work
       torchrun \
         --nnodes=${SLURM_JOB_NUM_NODES:-1} \
         --nproc_per_node=${GPUS_PER_NODE} \
         --node_rank=\${SLURM_NODEID} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         scripts/train_megatron.py ${CONFIG}
     "
