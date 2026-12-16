#!/usr/bin/env bash
# Autonomous 32K pre-flight -> week-run orchestrator. Runs detached on the HOST,
# issues `docker exec` into the nemo container. Survives the Claude session.
#
# Pipeline:
#   P1  wait for hybrid-muon (8K probe) to finish, then launch Arm A (3e-4)
#   P2  once iter_0000200 lands, run the kill/resume crash-recovery test
#   P3  wait Arm A -> 1000; check fit+descend; launch Arm B (6e-4)
#   P4  wait Arm B -> 1000; evaluate gate; pick LR (fallback = proven 3e-4)
#   P5  if the 3e-4 anchor passed, launch the week-long one-epoch run at chosen LR
#
# All state is appended to runs/orchestrate_32k.status (machine-readable KEY=VAL
# lines + human notes). Full trace in runs/orchestrate_32k.log. The Claude session
# monitors the .status file and can abort the week run early (checkpoints @500).
#
# Conservative by design: any ambiguity -> fall back to 3e-4; if even the 3e-4
# anchor fails fit/descend -> ABORT, do NOT launch the week run.
set -uo pipefail

REPO="/home/kjanik/Workspace/cairn_marine_mammals_communication"
CONTAINER="nemo26"
STATUS="${REPO}/orchestrate_32k.status"   # host-writable (runs/ is root-owned by the container)
POLL=120                      # seconds between polls
MAX_POLLS_PHASE=900           # ~30h guard per wait loop

CFG_A="configs/megatron/gpt_moe_probe32k_muon_3e4.yaml"
CFG_A_RESUME="configs/megatron/gpt_moe_probe32k_muon_3e4_resume.yaml"
CFG_B="configs/megatron/gpt_moe_probe32k_muon_6e4.yaml"
RUN_A="runs/probe32k_muon_3e4"
RUN_B="runs/probe32k_muon_6e4"
CFG_WEEK_3E4="configs/megatron/gpt_moe_oneepoch32k_muon_3e4.yaml"
CFG_WEEK_6E4="configs/megatron/gpt_moe_oneepoch32k_muon_6e4.yaml"
RUN_WEEK="runs/oneepoch_moe32k_muon"
ERR_RE='out of memory|CUDA error|CUDA out of memory|RuntimeError|AssertionError|Traceback \(most recent call last\)'

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }           # to status + stdout
trace() { echo "$(date -u +%FT%TZ) $*"; }                             # stdout(->log) only
dx() { docker exec "$CONTAINER" bash -lc "$1"; }                      # run in container
dxd() { docker exec -d "$CONTAINER" bash -lc "$1"; }                  # detached in container

running() { docker exec "$CONTAINER" pgrep -f "$1" >/dev/null 2>&1; } # pattern alive?
ckpt_exists() { dx "test -d /work/$1/iter_$(printf '%07d' "$2")"; }   # run, iter -> 0/1
has_err() { [ "$(dx "grep -icE '$ERR_RE' /work/$1/train.log 2>/dev/null" || echo 0)" -gt 0 ]; }
# last val loss value in a run's log (empty if none)
last_val() { dx "grep -oE 'lm loss value: [0-9.eE+-]+' /work/$1/train.log 2>/dev/null | tail -1 | grep -oE '[0-9.eE+-]+\$'"; }
# first val loss value
first_val() { dx "grep -oE 'lm loss value: [0-9.eE+-]+' /work/$1/train.log 2>/dev/null | head -1 | grep -oE '[0-9.eE+-]+\$'"; }
# val loss value at a specific iteration (empty if not yet)
val_at() { dx "grep -oE 'validation loss at iteration $2 \| lm loss value: [0-9.eE+-]+' /work/$1/train.log 2>/dev/null | grep -oE '[0-9.eE+-]+\$' | tail -1"; }

launch_arm() { # cfg, run_subdir
  say "LAUNCH train: $1 -> $2"
  dx "mkdir -p /work/$2"
  dxd "cd /work && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 scripts/train_megatron.py $1 > $2/train.log 2>&1"
  dxd "cd /work && python scripts/megatron_keep_best.py $2 > $2/keep_best.log 2>&1"
}

# wait until a run reaches `target` iters (ckpt present) OR its process dies.
# echoes: DONE (ckpt present) | DIED (process gone, no ckpt) | TIMEOUT
wait_arm() { # run_subdir, proc_pattern, target_iter
  local n=0
  while [ "$n" -lt "$MAX_POLLS_PHASE" ]; do
    if ckpt_exists "$1" "$3"; then echo DONE; return; fi
    if ! running "$2"; then
      sleep 20
      if ckpt_exists "$1" "$3"; then echo DONE; return; fi
      echo DIED; return
    fi
    sleep "$POLL"; n=$((n+1))
  done
  echo TIMEOUT
}

arm_ok() { # run_subdir, target_iter  -> fit+descend check
  ckpt_exists "$1" "$2" || { trace "arm_ok: $1 no iter_$2"; return 1; }
  has_err "$1" && { trace "arm_ok: $1 has error tokens"; return 1; }
  local fv lv
  fv=$(first_val "$1"); lv=$(last_val "$1")
  [ -z "$fv" ] || [ -z "$lv" ] && { trace "arm_ok: $1 missing val"; return 1; }
  awk -v a="$fv" -v b="$lv" 'BEGIN{exit !(b < a-0.1)}' || { trace "arm_ok: $1 no clear descent ($fv->$lv)"; return 1; }
  return 0
}

say "=== orchestrate_32k START (pid $$) ==="

############ P1: wait for hybrid-muon, then launch Arm A ############
say "P1 wait for hybrid-muon (8K) to finish"
n=0
while running "nemotron_h_small_probe_muon"; do
  [ "$n" -ge "$MAX_POLLS_PHASE" ] && { say "P1 TIMEOUT waiting hybrid-muon; ABORT"; exit 1; }
  sleep "$POLL"; n=$((n+1))
done
say "P1 hybrid-muon finished"
# guard: no stray trainer before we launch
if running "scripts/train_megatron.py"; then say "P1 ABORT: a trainer is still running unexpectedly"; exit 1; fi
sleep 10
launch_arm "$CFG_A" "$RUN_A"

############ P2: resume / crash-recovery test once iter_0000200 lands ############
say "P2 wait for $RUN_A iter_0000200 for the resume test"
n=0; RESUME_OK=0
while [ "$n" -lt "$MAX_POLLS_PHASE" ]; do
  if ckpt_exists "$RUN_A" 200; then break; fi
  if ! running "probe32k_muon_3e4\\.yaml"; then say "P2 WARN: Arm A process gone before iter_200"; break; fi
  sleep "$POLL"; n=$((n+1))
done
if ckpt_exists "$RUN_A" 200; then
  say "P2 iter_200 present; killing Arm A trainer to test resume"
  dx "pkill -9 -f 'probe32k_muon_3e4\\.yaml'" || true
  sleep 15
  say "P2 relaunch from resume config (append to same log)"
  dxd "cd /work && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 scripts/train_megatron.py $CFG_A_RESUME >> $RUN_A/train.log 2>&1"
  # verify it loads a checkpoint at iteration >=200 within ~5 min
  m=0
  while [ "$m" -lt 30 ]; do
    if [ "$(dx "grep -cE 'loading distributed checkpoint from runs/probe32k_muon_3e4 at iteration [0-9]+' /work/$RUN_A/train.log 2>/dev/null" || echo 0)" -gt 0 ]; then
      RESUME_OK=1; break
    fi
    sleep 20; m=$((m+1))
  done
  say "P2 RESUME_OK=$RESUME_OK"
else
  say "P2 SKIP resume test (no iter_200); RESUME_OK=0"
fi
echo "RESUME_OK=$RESUME_OK" >> "$STATUS"

############ P3: wait Arm A -> 1000, check, launch Arm B ############
say "P3 wait Arm A -> 1000"
R=$(wait_arm "$RUN_A" "probe32k_muon_3e4" 1000)
say "P3 Arm A wait result: $R"
if arm_ok "$RUN_A" 1000; then AOK=1; else AOK=0; fi
vA=$(val_at "$RUN_A" 1000); [ -z "$vA" ] && vA=$(last_val "$RUN_A")
say "P3 Arm A: AOK=$AOK val@1000=$vA (3e-4 anchor)"
echo "ARM_A_OK=$AOK ARM_A_VAL1000=$vA" >> "$STATUS"
# free any leftover trainer before Arm B
dx "pkill -9 -f 'probe32k_muon_3e4\\.yaml'" >/dev/null 2>&1 || true
sleep 10
launch_arm "$CFG_B" "$RUN_B"

############ P4: wait Arm B -> 1000, evaluate gate, pick LR ############
say "P4 wait Arm B -> 1000"
R=$(wait_arm "$RUN_B" "probe32k_muon_6e4" 1000)
say "P4 Arm B wait result: $R"
if arm_ok "$RUN_B" 1000; then BOK=1; else BOK=0; fi
vB=$(val_at "$RUN_B" 1000); [ -z "$vB" ] && vB=$(last_val "$RUN_B")
# grad-norm spike check on Arm B after warmup (iter>300): any > 2.0 or nan/inf
BSPIKE=0
maxg=$(dx "grep -oE 'grad norm: [0-9.]+' /work/$RUN_B/train.log 2>/dev/null | grep -oE '[0-9.]+' | sort -g | tail -1")
if [ -n "$maxg" ] && awk -v g="$maxg" 'BEGIN{exit !(g>2.0)}'; then BSPIKE=1; fi
if [ "$(dx "grep -icE 'lm loss: nan|grad norm: nan|grad norm: inf' /work/$RUN_B/train.log 2>/dev/null" || echo 0)" -gt 0 ]; then BSPIKE=1; fi
say "P4 Arm B: BOK=$BOK val@1000=$vB max_grad=$maxg spike=$BSPIKE"
echo "ARM_B_OK=$BOK ARM_B_VAL1000=$vB ARM_B_MAXGRAD=$maxg ARM_B_SPIKE=$BSPIKE" >> "$STATUS"
dx "pkill -9 -f 'probe32k_muon_6e4\\.yaml'" >/dev/null 2>&1 || true
sleep 10

# LR decision: 6e-4 only if it fit, descended, no spike, AND clearly beat 3e-4.
CHOSEN="3e4"; CFG_WEEK="$CFG_WEEK_3E4"
if [ "$BOK" = 1 ] && [ "$BSPIKE" = 0 ] && [ -n "$vA" ] && [ -n "$vB" ] \
   && awk -v a="$vA" -v b="$vB" 'BEGIN{exit !(b < a-0.05)}'; then
  CHOSEN="6e4"; CFG_WEEK="$CFG_WEEK_6E4"
fi
say "P4 LR DECISION: chosen=$CHOSEN (vA=$vA vB=$vB spikeB=$BSPIKE)"
echo "CHOSEN_LR=$CHOSEN WEEK_CONFIG=$CFG_WEEK" >> "$STATUS"

############ P5: launch the week-long run (or abort) ############
if [ "$AOK" != 1 ]; then
  say "P5 ABORT: the 3e-4 anchor failed fit/descend -> NOT launching the week run. Needs human review."
  echo "WEEK_LAUNCHED=0 ABORT_REASON=anchor_failed" >> "$STATUS"
  exit 1
fi
if running "scripts/train_megatron.py"; then say "P5 ABORT: a trainer still running; not launching week"; echo "WEEK_LAUNCHED=0 ABORT_REASON=trainer_busy" >> "$STATUS"; exit 1; fi
if dx "ls /work/$RUN_WEEK/iter_* >/dev/null 2>&1"; then
  say "P5 ABORT: $RUN_WEEK already has checkpoints; not clobbering"; echo "WEEK_LAUNCHED=0 ABORT_REASON=week_dir_nonempty" >> "$STATUS"; exit 1
fi
say "P5 LAUNCH week run: $CFG_WEEK -> $RUN_WEEK (LR=$CHOSEN, RESUME_OK=$RESUME_OK)"
launch_arm "$CFG_WEEK" "$RUN_WEEK"
sleep 60
if running "scripts/train_megatron.py"; then
  say "P5 week run is alive. Target 9766 iters (~6.6 days). keep_best + most_recent_k:3 active."
  echo "WEEK_LAUNCHED=1 WEEK_RUN=$RUN_WEEK" >> "$STATUS"
else
  say "P5 WARN: week trainer not visible 60s after launch; check $RUN_WEEK/train.log"
  echo "WEEK_LAUNCHED=unknown" >> "$STATUS"
fi
say "=== orchestrate_32k DONE ==="
