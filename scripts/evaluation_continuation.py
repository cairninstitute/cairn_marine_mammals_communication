"""Held-out evaluation harness for 9-codebook DAC humpback whale continuations.

Provides four composable capabilities without requiring GPU/PyTorch in CPU CI:
1. Deterministic, leak-free grouped train/validation splitting (~10% held out).
2. Token-space teacher-forced cross-entropy loss & perplexity (overall, CB0, CB1-CB8)
   plus a token exact-match diagnostic showing why raw token matching breaks on
   free-running continuations.
3. Audio-space continuation comparison (X[0:15s] -> Y[15:30s] vs X[15:30s]) using
   phase- and time-shift-invariant spectral metrics over 20 Hz - 4,000 Hz.
4. CLI commands for generating split manifests, comparing real WAV/FLAC pairs, and
   running synthetic control checks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import soundfile as sf
from scipy import signal, stats

EPS = 1e-12
LOG_PSD_FLOOR = 1e-8
WHALE_FMIN_HZ = 20.0
WHALE_FMAX_HZ = 4000.0


def _to_numpy(arr) -> np.ndarray:
    """Convert NumPy arrays or PyTorch tensors to a NumPy array without importing torch."""
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


# ---------------------------------------------------------------------------
# 1. Leak-Free Grouped Validation Split (~10% Held Out)
# ---------------------------------------------------------------------------


def default_recording_group(file_path: str | Path) -> str:
    """Extract parent recording ID so adjacent 30s chunks never split across train/val.

    Example:
        'sanctsound_hi01_20200105_chunk004.npy' -> 'sanctsound_hi01_20200105'
    """
    stem = Path(file_path).stem
    return re.sub(r"([_-](?:chunk|seg|part|win)\d+)$", "", stem, flags=re.IGNORECASE)


def create_grouped_val_split(
    file_paths: Sequence[str | Path],
    val_ratio: float = 0.10,
    seed: int = 42,
    group_fn: Callable[[str | Path], str] = default_recording_group,
) -> dict[str, object]:
    """Deterministically split files by parent recording group to prevent data leakage."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}")

    grouped: dict[str, list[str]] = {}
    for fp in file_paths:
        path_str = str(fp)
        group_id = group_fn(path_str)
        grouped.setdefault(group_id, []).append(path_str)

    group_ids = sorted(grouped.keys())
    if len(group_ids) < 2:
        raise ValueError(
            f"Need at least 2 distinct recording groups to split, found {len(group_ids)}."
        )

    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n_val_groups = max(1, round(len(group_ids) * val_ratio))
    n_val_groups = min(n_val_groups, len(group_ids) - 1)

    val_groups = set(group_ids[:n_val_groups])
    train_groups = set(group_ids[n_val_groups:])

    # Hard runtime guard against data leakage
    assert train_groups.isdisjoint(val_groups), "Data leakage: group appears in train and val!"

    train_files = sorted(fp for gid in train_groups for fp in grouped[gid])
    val_files = sorted(fp for gid in val_groups for fp in grouped[gid])

    return {
        "seed": seed,
        "val_ratio_target": val_ratio,
        "train_groups": sorted(train_groups),
        "val_groups": sorted(val_groups),
        "train_files": train_files,
        "val_files": val_files,
    }


def save_split_manifest(split_data: dict[str, object], output_path: str | Path) -> Path:
    """Persist the deterministic split manifest as JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split_data, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 2. Token-Space Metrics (Teacher-Forced Perplexity + Exact-Match Diagnostic)
# ---------------------------------------------------------------------------


def compute_perplexity(
    logits,
    targets,
    ignore_index: int = -100,
) -> dict[str, float]:
    """Compute teacher-forced cross-entropy loss and perplexity (exp(loss)).

    Args:
        logits: Array/tensor of shape (..., vocab_size).
        targets: Integer array/tensor of shape (...).
        ignore_index: Target label excluded from loss calculation.
    """
    logits_np = _to_numpy(logits).astype(np.float64)
    targets_np = _to_numpy(targets).astype(np.int64)

    if logits_np.shape[:-1] != targets_np.shape:
        raise ValueError(
            f"Shape mismatch: logits prefix {logits_np.shape[:-1]} != targets {targets_np.shape}"
        )

    valid_mask = targets_np != ignore_index
    if not np.any(valid_mask):
        raise ValueError("No valid target tokens remaining after applying ignore_index.")

    # Numerically stable log-softmax
    max_logits = np.max(logits_np, axis=-1, keepdims=True)
    shifted = logits_np - max_logits
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    safe_targets = np.where(valid_mask, targets_np, 0)
    target_log_probs = np.take_along_axis(
        log_probs, safe_targets[..., None], axis=-1
    ).squeeze(-1)

    nll = -target_log_probs[valid_mask]
    mean_loss = float(np.mean(nll))
    perplexity = float(np.exp(min(mean_loss, 700.0)))  # prevent float64 overflow

    return {"loss": mean_loss, "perplexity": perplexity}


def compute_per_codebook_perplexity(
    logits,
    targets,
    ignore_index: int = -100,
) -> dict[str, float]:
    """Break down perplexity into overall, coarse (CB0), and fine (CB1-CB8) codebooks.

    Expected shapes:
        logits:  [K, T, V] or [B, K, T, V]
        targets: [K, T]    or [B, K, T]
    """
    logits_np = _to_numpy(logits)
    targets_np = _to_numpy(targets)

    if logits_np.ndim == 3:
        logits_np = logits_np[None, ...]
        targets_np = targets_np[None, ...]
    elif logits_np.ndim != 4:
        raise ValueError(f"Expected 3D [K,T,V] or 4D [B,K,T,V] logits, got {logits_np.ndim}D")

    overall = compute_perplexity(logits_np, targets_np, ignore_index=ignore_index)
    cb0 = compute_perplexity(logits_np[:, 0], targets_np[:, 0], ignore_index=ignore_index)

    result = {
        "overall_loss": overall["loss"],
        "overall_perplexity": overall["perplexity"],
        "cb0_loss": cb0["loss"],
        "cb0_perplexity": cb0["perplexity"],
    }

    if logits_np.shape[1] > 1:
        fine = compute_perplexity(logits_np[:, 1:], targets_np[:, 1:], ignore_index=ignore_index)
        result["cb_fine_loss"] = fine["loss"]
        result["cb_fine_perplexity"] = fine["perplexity"]

    return result


def compute_token_exact_match(pred_tokens, target_tokens) -> dict[str, float]:
    """Diagnostic token exact-match rate (expected near-zero on free-running audio)."""
    pred = _to_numpy(pred_tokens)
    target = _to_numpy(target_tokens)
    if pred.shape != target.shape:
        raise ValueError(f"Token shape mismatch: {pred.shape} vs {target.shape}")

    metrics = {"token_exact_match_all": float(np.mean(pred == target))}
    if pred.ndim == 2 and pred.shape[0] >= 1:
        metrics["token_exact_match_cb0"] = float(np.mean(pred[0] == target[0]))
    return metrics


# ---------------------------------------------------------------------------
# 3. Audio-Space Spectral Comparison & Audio I/O Utilities
# ---------------------------------------------------------------------------


def read_audio(path: str | Path) -> tuple[int, np.ndarray]:
    """Read WAV/FLAC audio into mono float64 normalized to [-1, 1]."""
    data, sr = sf.read(str(path), dtype="float64", always_2d=True)
    mono = data.mean(axis=1)
    return int(sr), mono


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 44100) -> Path:
    """Write mono float audio clipped to [-1, 1] as 16-bit PCM WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float64).reshape(-1), -1.0, 1.0)
    sf.write(str(out), clipped, sample_rate, subtype="PCM_16")
    return out


def slice_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> np.ndarray:
    """Slice a mono audio array by time offsets in seconds."""
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    if start_sec < 0.0:
        raise ValueError(f"start_sec must be >= 0, got {start_sec}")

    start_idx = int(round(start_sec * sample_rate))
    if start_idx >= wav.size:
        raise ValueError(
            f"start_sec={start_sec}s is past clip duration ({wav.size / sample_rate:.2f}s)."
        )

    if duration_sec is not None:
        if duration_sec <= 0.0:
            raise ValueError(f"duration_sec must be > 0, got {duration_sec}")
        end_idx = min(wav.size, start_idx + int(round(duration_sec * sample_rate)))
    else:
        end_idx = wav.size

    sliced = wav[start_idx:end_idx]
    if sliced.size == 0:
        raise ValueError("Audio slice is empty.")
    return sliced


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resample a mono waveform from orig_sr to target_sr."""
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    if orig_sr == target_sr:
        return wav
    divisor = math.gcd(orig_sr, target_sr)
    return signal.resample_poly(wav, target_sr // divisor, orig_sr // divisor)


def compute_log_psd(
    audio: np.ndarray,
    sample_rate: int = 44100,
    fmin: float = WHALE_FMIN_HZ,
    fmax: float = WHALE_FMAX_HZ,
    nperseg: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Welch Power Spectral Density restricted to [fmin, fmax]."""
    wav = np.asarray(audio, dtype=np.float64).reshape(-1)
    if wav.size == 0:
        raise ValueError("Audio clip cannot be empty.")

    seg_len = min(nperseg, wav.size)
    freqs, psd = signal.welch(wav, fs=sample_rate, nperseg=seg_len)
    band_mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(band_mask):
        raise ValueError(f"No FFT frequency bins fall within [{fmin}, {fmax}] Hz.")

    band_freqs = freqs[band_mask]
    band_psd = psd[band_mask]
    log_psd_db = 10.0 * np.log10(np.maximum(band_psd, LOG_PSD_FLOOR))
    return band_freqs, band_psd, log_psd_db


def compare_audio_clips(
    generated_audio: np.ndarray,
    ground_truth_audio: np.ndarray,
    sample_rate: int = 44100,
    fmin: float = WHALE_FMIN_HZ,
    fmax: float = WHALE_FMAX_HZ,
    nperseg: int = 2048,
) -> dict[str, float]:
    """Compare generated continuation Y[15:30s] against ground truth X[15:30s] in audio space.

    Uses phase- and time-shift-invariant spectral metrics rather than raw waveform MSE.
    """
    gen = np.asarray(generated_audio, dtype=np.float64).reshape(-1)
    gt = np.asarray(ground_truth_audio, dtype=np.float64).reshape(-1)

    freqs_gen, psd_gen, log_psd_gen = compute_log_psd(gen, sample_rate, fmin, fmax, nperseg)
    freqs_gt, psd_gt, log_psd_gt = compute_log_psd(gt, sample_rate, fmin, fmax, nperseg)

    # Align frequency grids if clip lengths differed slightly
    if freqs_gen.shape != freqs_gt.shape or not np.allclose(freqs_gen, freqs_gt):
        psd_gen = np.interp(freqs_gt, freqs_gen, psd_gen)
        log_psd_gen = np.interp(freqs_gt, freqs_gen, log_psd_gen)

    log_psd_l1_db = float(np.mean(np.abs(log_psd_gen - log_psd_gt)))

    # Spectral Wasserstein-1 distance (Earth Mover's Distance in Hz across whale band)
    sum_gen = float(np.sum(psd_gen))
    sum_gt = float(np.sum(psd_gt))
    if sum_gen <= EPS and sum_gt <= EPS:
        psd_wasserstein_hz = 0.0
    elif sum_gen <= EPS or sum_gt <= EPS:
        # One clip collapsed to silence while the other has vocal energy
        psd_wasserstein_hz = float(fmax - fmin)
    else:
        psd_wasserstein_hz = float(
            stats.wasserstein_distance(
                freqs_gt,
                freqs_gt,
                u_weights=psd_gen / sum_gen,
                v_weights=psd_gt / sum_gt,
            )
        )

    # Loudness (RMS in dB)
    rms_gen_db = float(20.0 * np.log10(np.sqrt(np.mean(gen**2) + EPS)))
    rms_gt_db = float(20.0 * np.log10(np.sqrt(np.mean(gt**2) + EPS)))
    rms_diff_db = abs(rms_gen_db - rms_gt_db)

    # Spectral centroid (Hz)
    centroid_gen = float(np.sum(freqs_gt * psd_gen) / sum_gen) if sum_gen > EPS else 0.0
    centroid_gt = float(np.sum(freqs_gt * psd_gt) / sum_gt) if sum_gt > EPS else 0.0
    centroid_diff_hz = abs(centroid_gen - centroid_gt)

    return {
        "log_psd_l1_db": log_psd_l1_db,
        "psd_wasserstein_hz": psd_wasserstein_hz,
        "rms_diff_db": rms_diff_db,
        "spectral_centroid_diff_hz": centroid_diff_hz,
    }


# ---------------------------------------------------------------------------
# 4. End-to-End Continuation Harness (X[0:15s] -> Y[15:30s] vs X[15:30s])
# ---------------------------------------------------------------------------


def evaluate_continuation_pair(
    clip_tokens: np.ndarray,
    generate_fn: Callable[[np.ndarray, int], np.ndarray],
    decode_fn: Callable[[np.ndarray], np.ndarray],
    prompt_frames: int,
    cont_frames: int,
    sample_rate: int = 44100,
    out_dir: str | Path | None = None,
    clip_id: str = "clip_0",
) -> dict[str, float | str]:
    """Run prompt->continuation evaluation on a single [K, T] tokenized audio clip."""
    tokens = _to_numpy(clip_tokens)
    if tokens.ndim != 2:
        raise ValueError(f"Expected 2D tokens [K, T], got shape {tokens.shape}")
    if tokens.shape[1] < prompt_frames + cont_frames:
        raise ValueError(
            f"Clip has {tokens.shape[1]} frames; need at least {prompt_frames + cont_frames}."
        )

    prompt_tokens = tokens[:, :prompt_frames]
    gt_cont_tokens = tokens[:, prompt_frames : prompt_frames + cont_frames]

    gen_cont_tokens = _to_numpy(generate_fn(prompt_tokens, cont_frames))
    if gen_cont_tokens.shape != gt_cont_tokens.shape:
        raise ValueError(
            f"generate_fn returned shape {gen_cont_tokens.shape}, expected {gt_cont_tokens.shape}"
        )

    token_metrics = compute_token_exact_match(gen_cont_tokens, gt_cont_tokens)

    gt_audio = _to_numpy(decode_fn(gt_cont_tokens))
    gen_audio = _to_numpy(decode_fn(gen_cont_tokens))
    audio_metrics = compare_audio_clips(gen_audio, gt_audio, sample_rate=sample_rate)

    result: dict[str, float | str] = {
        "clip_id": clip_id,
        **token_metrics,
        **audio_metrics,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        gt_wav = write_wav(out_path / f"{clip_id}_gt.wav", gt_audio, sample_rate)
        gen_wav = write_wav(out_path / f"{clip_id}_gen.wav", gen_audio, sample_rate)
        result["gt_wav"] = str(gt_wav)
        result["gen_wav"] = str(gen_wav)

    return result


# ---------------------------------------------------------------------------
# 5. CLI Entry Point (split, compare-wav, smoke)
# ---------------------------------------------------------------------------


def _run_smoke_demo() -> None:
    """Self-contained synthetic control demo for verifying metric behavior."""
    sr = 16000
    t = np.linspace(0.0, 5.0, sr * 5, endpoint=False)
    # Synthetic humpback-like frequency sweep (250 Hz -> 900 Hz)
    gt = _make_tapered_chirp(sr=sr, duration=5.0, start_sec=0.5, call_sec=3.0)
    shifted = _make_tapered_chirp(sr=sr, duration=5.0, start_sec=0.65, call_sec=3.0)  # 150 ms shift
    rng = np.random.default_rng(42)
    noise = 0.5 * rng.normal(0.0, 0.3, size=gt.shape)
    silence = np.zeros_like(gt)

    print("1) Audio-space synthetic controls (lower = closer to ground truth):")
    for label, candidate in [
        ("Identical signal", gt),
        ("Time-shifted 150ms", shifted),
        ("White noise", noise),
        ("Mode-collapse silence", silence),
    ]:
        m = compare_audio_clips(candidate, gt, sample_rate=sr)
        print(
            f"   {label:22s} | PSD L1: {m['log_psd_l1_db']:6.2f} dB "
            f"| Wass: {m['psd_wasserstein_hz']:7.1f} Hz "
            f"| RMS diff: {m['rms_diff_db']:6.2f} dB"
        )

    # Verify perplexity math controls
    vocab = 1024
    targets = np.array([[5, 42, 100]])
    ppl_uniform = compute_perplexity(np.zeros((1, 3, vocab)), targets)["perplexity"]
    print(f"\n2) Perplexity uniform-logit check (expected {vocab:.1f}): {ppl_uniform:.2f}")

    # Verify grouped split leakage guard
    dummy_files = [f"rec{r:02d}_chunk{c:02d}.npy" for r in range(20) for c in range(3)]
    split = create_grouped_val_split(dummy_files, val_ratio=0.10, seed=42)
    overlap = set(split["train_groups"]).intersection(set(split["val_groups"]))
    print(
        f"3) Grouped split check: {len(split['train_files'])} train / "
        f"{len(split['val_files'])} val files, group overlap = {len(overlap)}"
    )

def _make_tapered_chirp(sr: int, duration: float, start_sec: float, call_sec: float) -> np.ndarray:
    clip = np.zeros(int(sr * duration), dtype=np.float64)
    n_call = int(sr * call_sec)
    t_call = np.linspace(0.0, call_sec, n_call, endpoint=False)
    call = 0.5 * signal.chirp(t_call, f0=250.0, f1=900.0, t1=call_sec, method="linear")
    call *= np.hanning(n_call)
    start_idx = int(round(start_sec * sr))
    clip[start_idx : start_idx + n_call] = call
    return clip

def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Humpback DAC paired continuation evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("split", help="Create a leak-free grouped 10%% val split manifest.")
    p_split.add_argument("--data-dir", type=Path, required=True)
    p_split.add_argument("--glob", default="*.npy")
    p_split.add_argument("--val-ratio", type=float, default=0.10)
    p_split.add_argument("--seed", type=int, default=42)
    p_split.add_argument("--output", type=Path, default=Path("val_split_manifest.json"))

    p_wav = sub.add_parser("compare-wav", help="Compare generated and ground-truth WAV/FLAC files.")
    p_wav.add_argument("--gen", type=Path, required=True)
    p_wav.add_argument("--gt", type=Path, required=True)
    p_wav.add_argument("--gen-start-sec", type=float, default=0.0)
    p_wav.add_argument("--gt-start-sec", type=float, default=0.0)
    p_wav.add_argument("--duration-sec", type=float, default=None)
    p_wav.add_argument(
        "--resample",
        action="store_true",
        help="Resample --gen to match --gt sample rate if they differ.",
    )
    p_wav.add_argument("--output-json", type=Path, default=None)

    sub.add_parser("smoke", help="Run synthetic control sanity checks.")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "split":
        files = sorted(args.data_dir.glob(args.glob))
        if not files:
            raise FileNotFoundError(f"No files matching '{args.glob}' in {args.data_dir}")
        split = create_grouped_val_split(files, val_ratio=args.val_ratio, seed=args.seed)
        out = save_split_manifest(split, args.output)
        print(
            f"Saved manifest to {out}: "
            f"{len(split['train_files'])} train files ({len(split['train_groups'])} groups), "
            f"{len(split['val_files'])} val files ({len(split['val_groups'])} groups)."
        )
    elif args.command == "compare-wav":
        sr_gen, wav_gen = read_audio(args.gen)
        sr_gt, wav_gt = read_audio(args.gt)
        if sr_gen != sr_gt:
            if not args.resample:
                raise ValueError(
                    f"Sample rate mismatch: gen={sr_gen} Hz vs gt={sr_gt} Hz. "
                    "Re-run with --resample to align sample rates."
                )
            wav_gen = resample_audio(wav_gen, sr_gen, sr_gt)
            sr_gen = sr_gt

        wav_gen = slice_audio(wav_gen, sr_gen, args.gen_start_sec, args.duration_sec)
        wav_gt = slice_audio(wav_gt, sr_gt, args.gt_start_sec, args.duration_sec)
        metrics = compare_audio_clips(wav_gen, wav_gt, sample_rate=sr_gt)
        payload = {
            "gen_path": str(args.gen),
            "gt_path": str(args.gt),
            "sample_rate_hz": sr_gt,
            "gen_duration_sec": round(wav_gen.size / sr_gt, 3),
            "gt_duration_sec": round(wav_gt.size / sr_gt, 3),
            "metrics": metrics,
        }
        rendered = json.dumps(payload, indent=2)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(rendered, encoding="utf-8")
        print(rendered)
    elif args.command == "smoke":
        _run_smoke_demo()


if __name__ == "__main__":
    main()
