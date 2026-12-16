#!/usr/bin/env bash
# Re-extract probe TSVs from the live training logs and rebuild both loss graphs.
# Idempotent: run as often as you like; it only rewrites files that changed.
# Exits 0 and prints "CHANGED" if any val TSV changed (a new eval landed), else
# prints "nochange". Intended to be called from the oversight cron, which commits
# only when this says CHANGED.
set -uo pipefail
cd "$(dirname "$0")"
CONTAINER="${CONTAINER:-nemo26}"

# arm_key -> run_subdir (8K probes); v3 is the 32K from-scratch adam run.
declare -A RUN=(
  [gpt_moe_adam]=probe8k_gpt_moe_adam
  [gpt_moe_muon]=probe8k_gpt_moe_muon
  [nemotron_h_adam]=probe8k_nemotron_h_adam
  [nemotron_h_muon]=probe8k_nemotron_h_muon
)

changed=0
extract() { # arm run_subdir
  local arm="$1" sub="$2" log="/work/runs/$2/train.log"
  local vtmp="${arm}_val.tsv.tmp" ttmp="${arm}_train.tsv.tmp"
  docker exec "$CONTAINER" bash -lc "grep -oE 'validation loss at iteration [0-9]+ \| lm loss value: [0-9.E+-]+' $log 2>/dev/null | sed -E 's#validation loss at iteration ([0-9]+) \| lm loss value: ([0-9.E+-]+)#\1\t\2#'" > "$vtmp"
  docker exec "$CONTAINER" bash -lc "grep -oE 'iteration +[0-9]+/.*lm loss: [0-9.E+-]+' $log 2>/dev/null | sed -E 's#iteration +([0-9]+)/.*learning rate: ([0-9.E+-]+).*lm loss: ([0-9.E+-]+)#\1\t\2\t\3#'" > "$ttmp"
  # only count a val change (new eval point) as significant for committing
  if [ -s "$vtmp" ] && ! cmp -s "$vtmp" "${arm}_val.tsv" 2>/dev/null; then changed=1; fi
  [ -s "$vtmp" ] && mv "$vtmp" "${arm}_val.tsv" || rm -f "$vtmp"
  [ -s "$ttmp" ] && mv "$ttmp" "${arm}_train.tsv" || rm -f "$ttmp"
}
for arm in "${!RUN[@]}"; do extract "$arm" "${RUN[$arm]}"; done

# 32K v3 (from-scratch adam) val for the token-axis graph
vtmp=gpt_moe_adam_32k_val.tsv.tmp
docker exec "$CONTAINER" bash -lc "grep -oE 'validation loss at iteration [0-9]+ \| lm loss value: [0-9.E+-]+' /work/runs/oneepoch_moe32k_v3/train.log 2>/dev/null | sed -E 's#validation loss at iteration ([0-9]+) \| lm loss value: ([0-9.E+-]+)#\1\t\2#'" > "$vtmp"
if [ -s "$vtmp" ] && ! cmp -s "$vtmp" gpt_moe_adam_32k_val.tsv 2>/dev/null; then changed=1; fi
[ -s "$vtmp" ] && mv "$vtmp" gpt_moe_adam_32k_val.tsv || rm -f "$vtmp"

python3 plot_curves.py >/dev/null && python3 plot_curves_tokens.py >/dev/null

[ "$changed" = 1 ] && echo CHANGED || echo nochange
