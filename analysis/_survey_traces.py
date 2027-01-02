#!/usr/bin/env python3
"""Ground-truth trace survey for the production-path continuation test.

Decodes the first ~29 s of a candidate set of documents (each doc = one ~30 s
whale trace), scores each for "richness" (strong, fluctuating call-band energy =
many discrete calls, as opposed to quiet or steady-tone clips), renders a GT-only
spectrogram per doc, and prints a ranked table so we can hand-pick the best traces
for the generation test. No model / no torch.distributed needed — decode only.

Run inside nemo26 (GPU for the DAC decoder):
    python analysis/_survey_traces.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/work")

N_CB = 9
SEP_TOKEN = 9218
TOKENS_PER_SEC = 86.133
INTERLEAVED_PER_SEC = TOKENS_PER_SEC * N_CB
SURVEY_SECONDS = 29.0
OUT = "/work/analysis/trace_survey"
N_CANDIDATES = 24
MIN_LEN = 23000  # ~30 s docs, so prompt+gen fits


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram as scipy_spectrogram
    from megatron.core.datasets.indexed_dataset import IndexedDataset
    from src.tokenizer.dac_tokenizer import DACTokenizer

    os.makedirs(OUT, exist_ok=True)
    ds = IndexedDataset("/work/data/megatron/humpback_full")
    n = len(ds)
    print(f"dataset: {n} documents", flush=True)

    # Deterministic candidate set: full-length (~30 s) docs sampled across the corpus.
    rng = np.random.default_rng(1234)
    cand = []
    tries = 0
    while len(cand) < N_CANDIDATES and tries < N_CANDIDATES * 20:
        i = int(rng.integers(0, n))
        tries += 1
        if len(ds[i]) >= MIN_LEN:
            cand.append(i)
    cand = sorted(set(cand))
    print(f"surveying {len(cand)} candidates: {cand}", flush=True)

    tok = DACTokenizer(device="cuda", n_codebooks=N_CB)
    sr = tok.sample_rate
    n_tokens = int(round(SURVEY_SECONDS * INTERLEAVED_PER_SEC / N_CB)) * N_CB

    rows = []
    for doc_id in cand:
        doc = np.array(ds[doc_id], dtype=np.int64)[:n_tokens]
        audio = tok.decode_tokens_to_audio(doc.astype(np.int32), n_codebooks=N_CB, sep_token=SEP_TOKEN)

        f, t, Sxx = scipy_spectrogram(audio, fs=sr, nperseg=2048, noverlap=1536)
        band = (f >= 200) & (f <= 3000)  # humpback call band
        band_power = Sxx[band, :].mean(axis=0)  # power over time in the call band
        # Richness: strong band energy that FLUCTUATES (discrete calls), not steady.
        mean_p = float(band_power.mean())
        # coefficient of variation over time captures call/gap structure
        cov = float(band_power.std() / (band_power.mean() + 1e-12))
        # fraction of frames that are "active" (above half the 90th-percentile level)
        thr = 0.5 * np.percentile(band_power, 90)
        active_frac = float((band_power > thr).mean())
        richness = mean_p * cov  # high energy + high fluctuation
        rows.append((doc_id, richness, mean_p, cov, active_frac))

        db = 10 * np.log10(Sxx + 1e-10)
        fig, ax = plt.subplots(figsize=(14, 4))
        im = ax.pcolormesh(t, f, db, shading="gouraud", cmap="magma",
                           vmin=db.max() - 80, vmax=db.max())
        ax.set_ylim(0, min(sr / 2, 10000)); ax.set_ylabel("Hz"); ax.set_xlabel("Time (s)")
        ax.set_title(f"GT doc {doc_id} — richness={richness:.2e} cov={cov:.2f} active={active_frac:.2f}",
                     loc="left", fontweight="bold")
        fig.colorbar(im, ax=ax, label="dB")
        fig.savefig(f"{OUT}/gt_{doc_id}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  doc {doc_id}: richness={richness:.3e} mean_p={mean_p:.3e} cov={cov:.2f} active={active_frac:.2f}",
              flush=True)

    rows.sort(key=lambda r: r[1], reverse=True)
    print("\n=== RANKED (most rich first) ===", flush=True)
    for doc_id, richness, mean_p, cov, active in rows:
        print(f"  doc {doc_id}: richness={richness:.3e} cov={cov:.2f} active={active:.2f}", flush=True)
    print("\nTOP 6:", [r[0] for r in rows[:6]], flush=True)
    print("SURVEY DONE", flush=True)


if __name__ == "__main__":
    main()
