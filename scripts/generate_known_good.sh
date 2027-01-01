#!/bin/bash
# Known-good whale-audio generation — the validated, reproducible production recipe.
# See docs/megatron_student_handoff.md §0 "Known-good generation recipe".
#
# CRITICAL (two silent foot-guns that once faked a "model is drift-prone" conclusion):
#   1. Checkpoint MUST be best/iter_0009000 (best-by-val), NOT the final iter_0009766.
#   2. config-C is PURE NUCLEUS — you MUST pass `--top-k 0`. The script default is 80,
#      which silently narrows sampling every step and degrades the audio.
#
# Run inside the nemo26 container (repo mounted at /work):
#   docker exec -d nemo26 bash -lc 'cd /work && bash scripts/generate_known_good.sh'
#
# Override which traces / horizon via args, e.g.:
#   bash scripts/generate_known_good.sh 666,355321 2 8
set -eux
cd "$(dirname "$0")/.."

DOCS="${1:-666}"
PROMPT_S="${2:-2}"
GEN_S="${3:-8}"
OUT="${4:-analysis/known_good_gen}"

CKPT=runs/oneepoch_moe32k_muon/best/iter_0009000     # best-by-val, NOT final iter_0009766
CFG=configs/megatron/gpt_moe_oneepoch32k_muon_6e4.yaml
# config-C sampling (pure nucleus): top-k DISABLED, top-p 0.97, windowed rep-penalty.
SAMPLING="--temperature 1.1 --top-k 0 --top-p 0.97 --rep-penalty 1.4 --rep-window 135"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=1 scripts/eval_generate_megatron.py generate \
  --checkpoint "$CKPT" --config "$CFG" \
  --doc-indices "$DOCS" --prompt-seconds "$PROMPT_S" --gen-seconds "$GEN_S" \
  $SAMPLING --out "$OUT"

echo "known-good generation complete -> $OUT"
