#!/usr/bin/env bash
# Multi-node launcher for the Megatron/Nemotron training track.
# See docs/rfcs/megatron-nemotron-track-rfc.md and docs/megatron_training.md.
#
# This drives scripts/train_megatron.py only; it never touches the custom
# trainer or the DDP path (PR #1). Submit with:
#
#   sbatch --nodes=2 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/gpt_moe_large.yaml
#
# Defaults target the Oregon State CoE HPC layout (8× H100 / node, FP8-capable).
# For Blackwell (B200/GB200), the nvfp4 precision path in the config becomes
# usable with no launcher change; confirm Transformer Engine >= 2.7 on the nodes.

#SBATCH --job-name=dolittle-megatron
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1          # one task/node; torchrun spawns per-GPU procs
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=runs/slurm-%j.out

set -euo pipefail

CONFIG="${1:?usage: sbatch scripts/launch_slurm.sh <config.yaml>}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"

# Rendezvous: first node in the allocation is the master.
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT="${MASTER_PORT:-29500}"
export MASTER_ADDR MASTER_PORT

echo "Nodes: $SLURM_JOB_NUM_NODES x ${GPUS_PER_NODE} GPUs | master ${MASTER_ADDR}:${MASTER_PORT}"
echo "Config: ${CONFIG}"

# One torchrun per node (via srun); torchrun starts GPUS_PER_NODE ranks each.
srun --ntasks-per-node=1 bash -c "
  torchrun \
    --nnodes=${SLURM_JOB_NUM_NODES} \
    --nproc_per_node=${GPUS_PER_NODE} \
    --node_rank=\${SLURM_NODEID} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    scripts/train_megatron.py ${CONFIG}
"
