#!/usr/bin/env bash
# Re-run just the two nemotron_h (hybrid) probe arms, which OOM'd on the first
# matrix pass for lack of expandable_segments (fragmentation, ~100MB short on
# the 16GB card). Sets PYTORCH_CUDA_ALLOC_CONF to defragment. Sequential, one
# GPU; DONE/FAILED markers per arm, HYBRIDS_DONE sentinel at the end.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CONFIGS=(
  "configs/megatron/nemotron_h_small_probe_adam.yaml|runs/probe8k_nemotron_h_adam"
  "configs/megatron/nemotron_h_small_probe_muon.yaml|runs/probe8k_nemotron_h_muon"
)

echo "[$(date -u +%FT%TZ)] probe8k hybrid re-run start (expandable_segments on)"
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
echo "[$(date -u +%FT%TZ)] probe8k hybrid re-run complete"
: > runs/probe8k_HYBRIDS_DONE
