#!/usr/bin/env bash
# One-line status of a running megatron train job — keeps check output tiny.
# Usage: scripts/megatron_status.sh [container] [run_dir]
set -euo pipefail
C="${1:-nemo26}"
RUN="${2:-runs/oneepoch_moe32k}"
LOG="$RUN/train.log"

alive=$(docker exec "$C" bash -lc 'pgrep -f train_megatron >/dev/null && echo ALIVE || echo STOPPED' 2>/dev/null | tail -1)

# last training iteration line + last validation line (tail, never reads whole
# file). Tolerate the warmup window before the first iteration / first eval is
# logged: grep finding nothing must not abort the script under set -e/pipefail.
read -r it tot loss < <(grep -E 'iteration +[0-9]+/' "$LOG" 2>/dev/null | tail -1 \
  | sed -E 's#.*iteration +([0-9]+)/ *([0-9]+).*lm loss: *([0-9.Ee+]+).*#\1 \2 \3#') || true
val=$(grep -E 'validation loss at iteration' "$LOG" 2>/dev/null | tail -1 \
  | sed -E 's#.*iteration ([0-9]+) \| lm loss value: ([0-9.Ee+]+).*#\1=\2#' || true)
it="${it:-0}"; tot="${tot:-78127}"; loss="${loss:-?}"; val="${val:-pending}"

pct=$(awk "BEGIN{printf \"%.1f\", $it/$tot*100}")
# ETA from the per-iter elapsed-time the log reports (default 7.3s if unseen)
spi=$(grep -oE 'elapsed time per iteration \(ms\): [0-9.]+' "$LOG" 2>/dev/null | tail -1 | grep -oE '[0-9.]+' || echo 7300)
eta=$(awk "BEGIN{printf \"%.1f\", ($tot-$it)*${spi:-7300}/1000/86400}")
gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
free=$(df -h "$RUN" 2>/dev/null | awk 'NR==2{print $4}')
ck=$(docker exec "$C" bash -lc "ls -d /work/$RUN/iter_* 2>/dev/null | wc -l" 2>/dev/null | tail -1)

echo "$alive iter=$it/$tot (${pct}%) loss=$loss val@$val ~${eta}d left | GPU $gpu | disk ${free} free | ckpts $ck"
