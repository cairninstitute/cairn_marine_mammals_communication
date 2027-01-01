#!/usr/bin/env python3
"""Multi-draw generation quality statistics for the 32K gpt_moe production path.

Generates N stochastic draws per trace (fast KV-cached path, config-C sampling,
one reseed per draw) and quantifies HOW the free-running generation drifts over
time with a call-activity-vs-time metric:

  activity(t) = mean power (dB) in the whale call band (200-3000 Hz) over a 0.5s bin.

A bin is "active" (still calling) if its activity is within ACTIVE_MARGIN_DB of the
trace's own prompt-region activity. Per draw we report the fraction of generated
bins that are active, split first-half vs second-half, to quantify back-half thinning.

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


def activity_curve(audio, sr):
    """Return (bin_times, activity_db) with activity = mean call-band power (dB) per BIN_SECONDS bin."""
    from scipy.signal import spectrogram as scipy_spectrogram
    f, t, Sxx = scipy_spectrogram(audio, fs=sr, nperseg=2048, noverlap=1536)
    band = (f >= CALL_BAND[0]) & (f <= CALL_BAND[1])
    frame_power = Sxx[band].mean(axis=0)  # mean power per STFT frame, call band
    nbins = int(np.floor(t[-1] / BIN_SECONDS)) if len(t) else 0
    times, acts = [], []
    for b in range(nbins):
        lo, hi = b * BIN_SECONDS, (b + 1) * BIN_SECONDS
        sel = (t >= lo) & (t < hi)
        if sel.sum() == 0:
            continue
        times.append((lo + hi) / 2)
        acts.append(10 * np.log10(frame_power[sel].mean() + 1e-10))
    return np.array(times), np.array(acts)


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
        gt_t, gt_act = activity_curve(decode(gt_full), sr)

        draw_curves = []
        for d in range(args.n_draws):
            seed = args.seed_base + d
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            full = generate_cached(model, prompt, g_tokens, args.temperature, args.top_k,
                                   top_p=args.top_p, rep_penalty=args.rep_penalty,
                                   rep_window=args.rep_window)
            gt_len_check = len(full)
            ct, ca = activity_curve(decode(full), sr)
            draw_curves.append((ct, ca))
            print(f"  trace {tr} draw {d} (seed {seed}): {gt_len_check} tok, {len(ca)} bins", flush=True)

        # Align draws on the shortest common bin count (all same length in practice).
        nmin = min(len(ca) for _, ca in draw_curves)
        T = draw_curves[0][0][:nmin]
        mat = np.stack([ca[:nmin] for _, ca in draw_curves])  # [n_draws, nbins]
        mean, std = mat.mean(0), mat.std(0)

        # Prompt-region activity (reference): bins before the prompt boundary.
        prompt_mask = T < args.prompt_seconds
        prompt_ref = float(mean[prompt_mask].mean()) if prompt_mask.any() else float(mean[:2].mean())
        thr = prompt_ref - ACTIVE_MARGIN_DB

        gen_mask = T >= args.prompt_seconds
        gen_idx = np.where(gen_mask)[0]
        half = len(gen_idx) // 2
        first_idx, second_idx = gen_idx[:half], gen_idx[half:]

        def active_frac(row):
            return float((row[gen_idx] >= thr).mean())

        def active_frac_sub(row, idx):
            return float((row[idx] >= thr).mean()) if len(idx) else float("nan")

        per_draw_active = [active_frac(mat[i]) for i in range(mat.shape[0])]
        per_draw_first = [active_frac_sub(mat[i], first_idx) for i in range(mat.shape[0])]
        per_draw_second = [active_frac_sub(mat[i], second_idx) for i in range(mat.shape[0])]

        # Threshold-INDEPENDENT summary: mean generated call-band power (dB) over the
        # generated region, reported as absolute levels so runs with different prompt
        # lengths (hence different active-thresholds) can be compared directly.
        gen_mean_db = float(mean[gen_idx].mean()) if len(gen_idx) else float("nan")
        gen_mean_db_first = float(mean[first_idx].mean()) if len(first_idx) else float("nan")
        gen_mean_db_second = float(mean[second_idx].mean()) if len(second_idx) else float("nan")

        summary["traces"][str(tr)] = {
            "prompt_ref_db": prompt_ref,
            "active_threshold_db": thr,
            "active_fraction_mean": float(np.mean(per_draw_active)),
            "active_fraction_std": float(np.std(per_draw_active)),
            "first_half_active_mean": float(np.nanmean(per_draw_first)),
            "second_half_active_mean": float(np.nanmean(per_draw_second)),
            "per_draw_active_fraction": per_draw_active,
            # absolute (threshold-free) generated call-band power, dB:
            "gen_mean_db": gen_mean_db,
            "gen_mean_db_first_half": gen_mean_db_first,
            "gen_mean_db_second_half": gen_mean_db_second,
            # raw curves for cross-run comparison:
            "bin_times": [float(x) for x in T],
            "gen_mean_curve_db": [float(x) for x in mean],
            "gen_std_curve_db": [float(x) for x in std],
            "prompt_seconds": args.prompt_seconds,
            "gen_seconds": args.gen_seconds,
        }
        print(f"trace {tr}: active_frac={np.mean(per_draw_active):.2f}+/-{np.std(per_draw_active):.2f} "
              f"(1st half {np.nanmean(per_draw_first):.2f}, 2nd half {np.nanmean(per_draw_second):.2f})", flush=True)

        # Plot
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.fill_between(T, mean - std, mean + std, color="#f47230", alpha=0.25, label="generated +/- std")
        ax.plot(T, mean, color="#f47230", lw=2, label=f"generated mean (n={args.n_draws})")
        m = min(len(gt_t), nmin)
        ax.plot(gt_t[:len(gt_t)], gt_act[:len(gt_t)], color="#257de0", lw=1.5, alpha=0.8, label="ground truth")
        ax.axvline(args.prompt_seconds, color="k", ls="--", lw=1, alpha=0.6, label="prompt end")
        ax.axhline(thr, color="gray", ls=":", lw=1, alpha=0.7, label=f"active threshold ({thr:.0f} dB)")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("call-band (200-3000 Hz) power (dB)")
        ax.set_title(f"Call activity vs time — trace {tr} (prompt {args.prompt_seconds}s, "
                     f"{args.n_draws} draws)")
        ax.legend(loc="upper right", fontsize=8)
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
