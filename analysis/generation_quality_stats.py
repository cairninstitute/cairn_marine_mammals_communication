#!/usr/bin/env python3
"""Multi-draw generation quality statistics for the 32K gpt_moe production path.

Generates N stochastic draws per trace (fast KV-cached path, config-C sampling,
one reseed per draw) and quantifies HOW the free-running generation drifts over
time with a call-activity-vs-time metric:

  activity(t)  = mean power (dB) in the whale call band (200-3000 Hz) over a 0.5s bin.
  dynamics(t)  = std over time of per-frame call-band power (dB) in a 2s window -> how
                 much the energy VARIES (calling swings burst<->gap; a banded lock-in is
                 steady). This term separates clean calling from the banded-artifact
                 collapse, which has energy (so looks "active") but is degenerate.

Each generated 0.5s bin is classified as:
  GOOD  = active (energy) AND dynamic (varying)  -> clean calling
  DEGEN = active but steady                      -> banded-artifact lock-in
  QUIET = inactive                               -> drifted to silence
Thresholds are calibrated off the trace's own prompt region (real audio). We report
good/degenerate/quiet fractions over the generated region, split first/second half.

Outputs (per --out dir):
  activity_<trace>.png  : generated mean +/- std activity curve vs ground truth
  quality_stats.json    : per-trace, per-draw and aggregate metrics

Run inside nemo26 under torchrun:
  torchrun --nproc_per_node=1 analysis/generation_quality_stats.py \
    --checkpoint runs/oneepoch_moe32k_muon/best/iter_0009000 \
    --config configs/megatron/gpt_moe_oneepoch32k_muon_6e4.yaml \
    --traces 666,355321,126822 --n-draws 5 --prompt-seconds 2 --gen-seconds 22 \
    --out analysis/quality_stats
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/work")
from scripts.eval_generate_megatron import (
    build_real_model, generate_cached, N_CB, SEP_TOKEN, INTERLEAVED_PER_SEC,
)

BIN_SECONDS = 0.5
CALL_BAND = (200.0, 3000.0)
ACTIVE_MARGIN_DB = 10.0  # a gen bin is "active" if within this of prompt-region activity
DYN_WIN_SECONDS = 2.0    # window for the temporal-dynamics (call vs steady) measure
DYN_FRAC = 0.5           # a gen bin is "dynamic" if its dynamics >= DYN_FRAC * prompt dynamics


def activity_curve(audio, sr):
    """Return (bin_times, activity_db, dynamics_db) per BIN_SECONDS bin.

    activity_db  = mean call-band (200-3000 Hz) power (dB) in the bin -> how much energy.
    dynamics_db  = std over time of the per-frame call-band power (dB) in a DYN_WIN_SECONDS
                   window centered on the bin -> how MUCH the energy varies. Real calling
                   swings between bursts and gaps (HIGH dynamics); a degenerate banded
                   lock-in holds energy nearly constant (LOW dynamics) even though it still
                   has energy (so activity alone would call it "active"). This is the term
                   that distinguishes clean calling from the banded-artifact collapse."""
    from scipy.signal import spectrogram as scipy_spectrogram
    f, t, Sxx = scipy_spectrogram(audio, fs=sr, nperseg=2048, noverlap=1536)
    band = (f >= CALL_BAND[0]) & (f <= CALL_BAND[1])
    frame_db = 10 * np.log10(Sxx[band].mean(axis=0) + 1e-10)  # per-frame call-band power, dB
    nbins = int(np.floor(t[-1] / BIN_SECONDS)) if len(t) else 0
    times, acts, dyns = [], [], []
    for b in range(nbins):
        lo, hi = b * BIN_SECONDS, (b + 1) * BIN_SECONDS
        sel = (t >= lo) & (t < hi)
        if sel.sum() == 0:
            continue
        c = (lo + hi) / 2
        times.append(c)
        acts.append(frame_db[sel].mean())
        win = (t >= c - DYN_WIN_SECONDS / 2) & (t < c + DYN_WIN_SECONDS / 2)
        dyns.append(float(frame_db[win].std()) if win.sum() > 1 else 0.0)
    return np.array(times), np.array(acts), np.array(dyns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    ap.add_argument("--traces", default="666,355321,126822")
    ap.add_argument("--n-draws", type=int, default=5)
    ap.add_argument("--prompt-seconds", type=float, default=2.0)
    ap.add_argument("--gen-seconds", type=float, default=22.0)
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.97)
    ap.add_argument("--rep-penalty", type=float, default=1.4)
    ap.add_argument("--rep-window", type=int, default=135)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--out", default="/work/analysis/quality_stats")
    args = ap.parse_args()
    traces = [int(x) for x in args.traces.split(",")]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.tokenizer.dac_tokenizer import DACTokenizer

    os.makedirs(args.out, exist_ok=True)
    model = build_real_model(args.config, args.checkpoint, attention_backend="flash")
    tok = DACTokenizer(device="cuda", n_codebooks=N_CB)
    sr = tok.sample_rate
    p_tokens = int(round(args.prompt_seconds * INTERLEAVED_PER_SEC / N_CB)) * N_CB
    g_tokens = int(round(args.gen_seconds * INTERLEAVED_PER_SEC / N_CB)) * N_CB

    from megatron.core.datasets.indexed_dataset import IndexedDataset
    ds = IndexedDataset(args.data_prefix)

    def decode(ids):
        return tok.decode_tokens_to_audio(ids.astype(np.int32), n_codebooks=N_CB, sep_token=SEP_TOKEN)

    summary = {"config": vars(args), "traces": {}}

    for tr in traces:
        doc = np.array(ds[tr], dtype=np.int64)
        prompt = doc[:p_tokens]
        gt_full = doc[:p_tokens + g_tokens]
        gt_t, gt_act, gt_dyn = activity_curve(decode(gt_full), sr)

        act_curves, dyn_curves = [], []
        for d in range(args.n_draws):
            seed = args.seed_base + d
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            full = generate_cached(model, prompt, g_tokens, args.temperature, args.top_k,
                                   top_p=args.top_p, rep_penalty=args.rep_penalty,
                                   rep_window=args.rep_window)
            ct, ca, cd = activity_curve(decode(full), sr)
            act_curves.append((ct, ca)); dyn_curves.append(cd)
            print(f"  trace {tr} draw {d} (seed {seed}): {len(full)} tok, {len(ca)} bins", flush=True)

        # Align draws on the shortest common bin count (all same length in practice).
        nmin = min(len(ca) for _, ca in act_curves)
        T = act_curves[0][0][:nmin]
        act_mat = np.stack([ca[:nmin] for _, ca in act_curves])   # [n_draws, nbins] activity dB
        dyn_mat = np.stack([cd[:nmin] for cd in dyn_curves])       # [n_draws, nbins] dynamics dB
        mean, std = act_mat.mean(0), act_mat.std(0)
        dyn_mean, dyn_std = dyn_mat.mean(0), dyn_mat.std(0)

        # Reference levels from the prompt region (real audio) -> per-run thresholds.
        prompt_mask = T < args.prompt_seconds
        prompt_ref = float(mean[prompt_mask].mean()) if prompt_mask.any() else float(mean[:2].mean())
        act_thr = prompt_ref - ACTIVE_MARGIN_DB
        dyn_ref = float(np.median(dyn_mean[prompt_mask])) if prompt_mask.any() else float(np.median(dyn_mean[:2]))
        dyn_thr = DYN_FRAC * dyn_ref

        gen_idx = np.where(T >= args.prompt_seconds)[0]
        half = len(gen_idx) // 2
        first_idx, second_idx = gen_idx[:half], gen_idx[half:]

        # Per-bin classification (per draw): good = active & dynamic; degenerate = active &
        # steady (banded lock-in); quiet = inactive. Fractions over a set of bin indices.
        def classify_fracs(i, idx):
            if len(idx) == 0:
                return float("nan"), float("nan"), float("nan")
            act = act_mat[i, idx] >= act_thr
            dyn = dyn_mat[i, idx] >= dyn_thr
            good = float((act & dyn).mean())
            degen = float((act & ~dyn).mean())
            quiet = float((~act).mean())
            return good, degen, quiet

        def agg(idx):
            g = [classify_fracs(i, idx) for i in range(args.n_draws)]
            arr = np.array(g)  # [n_draws, 3]
            return arr

        gen_cls = agg(gen_idx)      # [n_draws, 3] good/degen/quiet over full gen region
        first_cls = agg(first_idx)
        second_cls = agg(second_idx)

        def ms(col_arr, c):
            return float(np.nanmean(col_arr[:, c])), float(np.nanstd(col_arr[:, c]))

        good_m, good_s = ms(gen_cls, 0)
        degen_m, degen_s = ms(gen_cls, 1)
        quiet_m, quiet_s = ms(gen_cls, 2)

        # Legacy energy-only active fraction (for comparison with earlier runs).
        per_draw_active = [float((act_mat[i, gen_idx] >= act_thr).mean()) for i in range(args.n_draws)]

        summary["traces"][str(tr)] = {
            "prompt_ref_db": prompt_ref, "active_threshold_db": act_thr,
            "dyn_ref_db": dyn_ref, "dyn_threshold_db": dyn_thr,
            # NEW primary metrics: good-calling / degenerate / quiet fractions of the gen region
            "good_fraction_mean": good_m, "good_fraction_std": good_s,
            "degenerate_fraction_mean": degen_m, "degenerate_fraction_std": degen_s,
            "quiet_fraction_mean": quiet_m, "quiet_fraction_std": quiet_s,
            "good_fraction_first_half": ms(first_cls, 0)[0],
            "good_fraction_second_half": ms(second_cls, 0)[0],
            "degenerate_fraction_first_half": ms(first_cls, 1)[0],
            "degenerate_fraction_second_half": ms(second_cls, 1)[0],
            "quiet_fraction_first_half": ms(first_cls, 2)[0],
            "quiet_fraction_second_half": ms(second_cls, 2)[0],
            # legacy energy-only metric (what earlier runs reported):
            "active_fraction_mean": float(np.mean(per_draw_active)),
            "active_fraction_std": float(np.std(per_draw_active)),
            # threshold-free absolute levels + raw curves:
            "gen_mean_db": float(mean[gen_idx].mean()) if len(gen_idx) else float("nan"),
            "gen_dyn_db": float(dyn_mean[gen_idx].mean()) if len(gen_idx) else float("nan"),
            "bin_times": [float(x) for x in T],
            "gen_mean_curve_db": [float(x) for x in mean],
            "gen_dyn_curve_db": [float(x) for x in dyn_mean],
            "prompt_seconds": args.prompt_seconds, "gen_seconds": args.gen_seconds,
        }
        print(f"trace {tr}: GOOD={good_m:.2f}+/-{good_s:.2f} DEGEN={degen_m:.2f} QUIET={quiet_m:.2f} "
              f"| 2nd-half good={ms(second_cls,0)[0]:.2f} degen={ms(second_cls,1)[0]:.2f} "
              f"(legacy active={np.mean(per_draw_active):.2f})", flush=True)

        # Two-panel plot: activity (energy) + dynamics (call vs steady).
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        ax1.fill_between(T, mean - std, mean + std, color="#f47230", alpha=0.25, label="generated +/- std")
        ax1.plot(T, mean, color="#f47230", lw=2, label=f"generated mean (n={args.n_draws})")
        ax1.plot(gt_t, gt_act, color="#257de0", lw=1.3, alpha=0.8, label="ground truth")
        ax1.axhline(act_thr, color="gray", ls=":", lw=1, alpha=0.7, label=f"active thr ({act_thr:.0f} dB)")
        ax1.set_ylabel("call-band power (dB)\n[activity / energy]")
        ax1.set_title(f"Trace {tr} — prompt {args.prompt_seconds:.0f}s / gen {args.gen_seconds:.0f}s, "
                      f"{args.n_draws} draws   (GOOD {good_m:.2f} / DEGEN {degen_m:.2f} / QUIET {quiet_m:.2f})")
        ax1.legend(loc="upper right", fontsize=8)
        ax2.fill_between(T, dyn_mean - dyn_std, dyn_mean + dyn_std, color="#2ca02c", alpha=0.22,
                         label="generated +/- std")
        ax2.plot(T, dyn_mean, color="#2ca02c", lw=2, label="generated dynamics mean")
        ax2.plot(gt_t, gt_dyn, color="#257de0", lw=1.3, alpha=0.8, label="ground truth")
        ax2.axhline(dyn_thr, color="gray", ls=":", lw=1, alpha=0.7,
                    label=f"dynamic thr ({dyn_thr:.1f} dB)")
        ax2.set_ylabel("call-band dynamics (dB std)\n[calling vs steady lock-in]")
        ax2.set_xlabel("Time (s)")
        ax2.legend(loc="upper right", fontsize=8)
        for ax in (ax1, ax2):
            ax.axvline(args.prompt_seconds, color="k", ls="--", lw=1, alpha=0.6)
        fig.tight_layout()
        fig.savefig(f"{args.out}/activity_{tr}.png", dpi=130)
        plt.close(fig)

    with open(f"{args.out}/quality_stats.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out}/quality_stats.json + activity_*.png", flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
