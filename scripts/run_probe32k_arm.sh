#!/usr/bin/env bash
# Launch ONE 32K muon probe arm, detached, with the best-by-val keeper sidecar.
#
#   scripts/run_probe32k_arm.sh <config.yaml> <run_subdir>
#
# Example:
#   scripts/run_probe32k_arm.sh configs/megatron/gpt_moe_probe32k_muon_3e4.yaml probe32k_muon_3e4
#
# Runs inside the nemo26 container. Training and the keeper are both detached
# (docker exec -d) so this returns immediately; monitor via runs/<subdir>/train.log.
# The keeper (megatron_keep_best.py) copies each new best-by-val checkpoint into
# runs/<subdir>/best/, and most_recent_k:3 in the config bounds the rolling iter_*
# dirs — together = "best-known + last three".
set -euo pipefail

CFG="${1:?usage: run_probe32k_arm.sh <config.yaml> <run_subdir>}"
SUB="${2:?usage: run_probe32k_arm.sh <config.yaml> <run_subdir>}"
CONTAINER="${CONTAINER:-nemo26}"
RUN="runs/${SUB}"

echo "[probe32k] config=${CFG} run=${RUN} container=${CONTAINER}"

# Refuse to clobber an existing run dir with checkpoints.
if docker exec "$CONTAINER" bash -lc "ls /work/${RUN}/iter_* >/dev/null 2>&1"; then
  echo "[probe32k] ERROR: /work/${RUN} already has iter_* checkpoints. Pick a fresh subdir or clear it." >&2
  exit 1
fi

docker exec "$CONTAINER" mkdir -p "/work/${RUN}"

docker exec -d "$CONTAINER" bash -lc "cd /work && \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nproc_per_node=1 scripts/train_megatron.py ${CFG} \
  > ${RUN}/train.log 2>&1"

docker exec -d "$CONTAINER" bash -lc "cd /work && \
  python scripts/megatron_keep_best.py ${RUN} \
  > ${RUN}/keep_best.log 2>&1"

echo "[probe32k] launched. Monitor:"
echo "  docker exec ${CONTAINER} tail -f /work/${RUN}/train.log"
echo "  docker exec ${CONTAINER} grep -E 'elapsed time per iteration|validation loss' /work/${RUN}/train.log"
