#!/usr/bin/env python3
"""Preserve the best-by-validation Megatron checkpoint alongside the last-K.

Megatron-Core's checkpointing keeps only the K most recent `iter_*` dirs
(``most_recent_k``) and has no notion of "best by validation loss" — so the
best checkpoint gets rotated out, exactly what sank runs/oneepoch_moe32k (the
iter_36000 / ppl 204 checkpoint was gone by the time the run diverged).

This sidecar watches a run's train.log for validation lines:

    validation loss at iteration 36000 | lm loss value: 5.317420E+00 | ...

and whenever a new minimum val loss appears, copies that `iter_<N>` dir into
``<run_dir>/best/`` (outside Megatron's pruning scope) and drops a BEST.txt
marker. Only the single current best is retained there, so the extra storage is
one checkpoint. Combine with ``most_recent_k: 3`` in the config to get
"best-known + last three".

Run it detached next to training, e.g. inside the nemo container:

    python scripts/megatron_keep_best.py runs/oneepoch_moe32k_retry

It is idempotent and resumable: on startup it re-scans the whole log and the
existing best/ marker, so restarting it never loses or duplicates work.
"""

import argparse
import os
import re
import shutil
import sys
import time

# "validation loss at iteration 36000 | lm loss value: 5.317420E+00 |"
_VAL_RE = re.compile(
    r"validation loss at iteration\s+(\d+)\s*\|\s*lm loss value:\s*([0-9.eE+\-]+)"
)


def _scan_log(log_path):
    """Yield (iteration, val_loss) pairs from the log, in file order."""
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            m = _VAL_RE.search(line)
            if m:
                yield int(m.group(1)), float(m.group(2))


def _read_marker(best_dir):
    """Return (iter, loss) recorded in best/BEST.txt, or (None, inf)."""
    marker = os.path.join(best_dir, "BEST.txt")
    try:
        with open(marker) as f:
            txt = f.read()
        it = int(re.search(r"iteration\s*=\s*(\d+)", txt).group(1))
        loss = float(re.search(r"val_loss\s*=\s*([0-9.eE+\-]+)", txt).group(1))
        return it, loss
    except (OSError, AttributeError, ValueError):
        return None, float("inf")


def _promote(run_dir, best_dir, it, loss):
    """Copy iter_<it> into best/ atomically; drop BEST.txt; drop older best."""
    src = os.path.join(run_dir, f"iter_{it:07d}")
    if not os.path.isdir(src):
        return False  # checkpoint not written yet; caller retries next poll
    os.makedirs(best_dir, exist_ok=True)
    dst = os.path.join(best_dir, f"iter_{it:07d}")
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.rename(tmp, dst)
    # Remove any other iter_* copies left in best/ (keep only this one).
    for name in os.listdir(best_dir):
        p = os.path.join(best_dir, name)
        if name.startswith("iter_") and p != dst and os.path.isdir(p):
            shutil.rmtree(p)
    with open(os.path.join(best_dir, "BEST.txt"), "w") as f:
        f.write(f"iteration = {it}\nval_loss = {loss:.6e}\n")
    return True


def main():
    ap = argparse.ArgumentParser(description="Keep the best-by-val Megatron checkpoint.")
    ap.add_argument("run_dir", help="Training output dir (contains iter_* and train.log)")
    ap.add_argument("--log", default=None, help="Log path (default <run_dir>/train.log)")
    ap.add_argument("--interval", type=float, default=60.0, help="Poll seconds (default 60)")
    ap.add_argument("--best-subdir", default="best", help="Subdir for the best ckpt")
    args = ap.parse_args()

    log_path = args.log or os.path.join(args.run_dir, "train.log")
    best_dir = os.path.join(args.run_dir, args.best_subdir)

    best_iter, best_loss = _read_marker(best_dir)
    pending = None  # (iter, loss) seen as best in log but not yet copied
    print(f"[keep_best] run_dir={args.run_dir} log={log_path} "
          f"start_best=iter_{best_iter} loss={best_loss}", flush=True)

    while True:
        try:
            if os.path.exists(log_path):
                for it, loss in _scan_log(log_path):
                    if loss < best_loss:
                        best_loss, best_iter = loss, it
                        pending = (it, loss)
                if pending is not None:
                    it, loss = pending
                    if _promote(args.run_dir, best_dir, it, loss):
                        print(f"[keep_best] new best -> iter_{it:07d} "
                              f"val_loss={loss:.6e} (copied to {best_dir})", flush=True)
                        pending = None
                    # else: iter dir not on disk yet; retry next poll
        except Exception as exc:  # never die on a transient FS/log hiccup
            print(f"[keep_best] WARN: {exc}", file=sys.stderr, flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
