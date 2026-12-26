#!/usr/bin/env bash
# Sequentially run the 8K convergence-probe matrix on one GPU.
# Each arm runs to completion (3000 iters), logging to its own run dir, with a
# DONE/FAILED marker so an external monitor can tell where the sequence is.
# Intended to run detached inside the nemo26 container's /work.
set -u

CONFIGS=(
  "configs/megatron/gpt_moe_small_probe_adam.yaml|runs/probe8k_gpt_moe_adam"
  "configs/megatron/gpt_moe_small_probe_muon.yaml|runs/probe8k_gpt_moe_muon"
  "configs/megatron/nemotron_h_small_probe_adam.yaml|runs/probe8k_nemotron_h_adam"
  "configs/megatron/nemotron_h_small_probe_muon.yaml|runs/probe8k_nemotron_h_muon"
)

echo "[$(date -u +%FT%TZ)] probe8k matrix start"
for entry in "${CONFIGS[@]}"; do
  cfg="${entry%%|*}"; dir="${entry##*|}"
  mkdir -p "$dir"
  rm -f "$dir/DONE" "$dir/FAILED"
  echo "[$(date -u +%FT%TZ)] START $cfg -> $dir"
  torchrun --nproc_per_node=1 scripts/train_megatron.py "$cfg" > "$dir/train.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "[$(date -u +%FT%TZ)] DONE  $cfg (rc=0)"; : > "$dir/DONE"
  else
    echo "[$(date -u +%FT%TZ)] FAIL  $cfg (rc=$rc)"; echo "$rc" > "$dir/FAILED"
  fi
done
echo "[$(date -u +%FT%TZ)] probe8k matrix complete"
: > runs/probe8k_MATRIX_DONE
