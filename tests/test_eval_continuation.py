"""CPU-only pytest controls for scripts/evaluation_continuation.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from scripts.evaluation_continuation import (
    WHALE_FMAX_HZ,
    WHALE_FMIN_HZ,
    compare_audio_clips,
    compute_per_codebook_perplexity,
    compute_perplexity,
    create_grouped_val_split,
    evaluate_continuation_pair,
    read_audio,
    resample_audio,
    slice_audio,
    write_wav,
)


def _make_whale_chirp(
    sr: int = 16000,
    duration: float = 4.0,
    start_sec: float = 0.5,
    call_sec: float = 2.5,
) -> np.ndarray:
    clip = np.zeros(int(sr * duration), dtype=np.float64)
    n_call = int(sr * call_sec)
    t_call = np.linspace(0.0, call_sec, n_call, endpoint=False)
    call = 0.5 * signal.chirp(t_call, f0=300.0, f1=1200.0, t1=call_sec, method="linear")
    call *= np.hanning(n_call)
    start_idx = int(round(start_sec * sr))
    clip[start_idx : start_idx + n_call] = call
    return clip

def test_grouped_split_prevents_chunk_leakage_and_is_deterministic():
    files = [
        f"data/sanctsound_rec{rec:02d}_chunk{chunk:02d}.npy"
        for rec in range(20)
        for chunk in range(3)
    ]

    split_a = create_grouped_val_split(files, val_ratio=0.10, seed=42)
    split_b = create_grouped_val_split(files, val_ratio=0.10, seed=42)

    assert split_a == split_b
    assert set(split_a["train_groups"]).isdisjoint(set(split_a["val_groups"]))
    assert len(split_a["val_groups"]) == 2
    assert len(split_a["val_files"]) == 6
    assert len(split_a["train_files"]) + len(split_a["val_files"]) == len(files)


def test_grouped_split_rejects_single_group_or_bad_ratio():
    single_rec_chunks = ["rec01_chunk0.npy", "rec01_chunk1.npy", "rec01_chunk2.npy"]
    with pytest.raises(ValueError, match="distinct recording groups"):
        create_grouped_val_split(single_rec_chunks, val_ratio=0.10)

    with pytest.raises(ValueError, match="val_ratio"):
        create_grouped_val_split(["a_chunk0.npy", "b_chunk0.npy"], val_ratio=1.5)


def test_perplexity_uniform_and_perfect_predictions():
    vocab_size = 1024
    targets = np.array([[5, 42, 100, -100]])

    uniform_logits = np.zeros((1, 4, vocab_size), dtype=np.float64)
    res_uniform = compute_perplexity(uniform_logits, targets, ignore_index=-100)
    assert res_uniform["perplexity"] == pytest.approx(vocab_size, rel=1e-6)

    perfect_logits = np.full((1, 4, vocab_size), -50.0, dtype=np.float64)
    for idx, tok in enumerate([5, 42, 100]):
        perfect_logits[0, idx, tok] = 50.0
    res_perfect = compute_perplexity(perfect_logits, targets, ignore_index=-100)
    assert res_perfect["loss"] == pytest.approx(0.0, abs=1e-6)
    assert res_perfect["perplexity"] == pytest.approx(1.0, rel=1e-6)


def test_per_codebook_perplexity_separates_cb0_from_fine_codebooks():
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 64, size=(1, 9, 8))
    logits = np.zeros((1, 9, 8, 64), dtype=np.float64)

    for t in range(8):
        logits[0, 0, t, targets[0, 0, t]] = 20.0

    metrics = compute_per_codebook_perplexity(logits, targets)
    assert metrics["cb0_perplexity"] < 1.05
    assert metrics["cb_fine_perplexity"] == pytest.approx(64.0, rel=1e-5)
    assert metrics["cb0_perplexity"] < metrics["overall_perplexity"] < metrics["cb_fine_perplexity"]


def test_audio_metrics_identical_signal_is_zero():
    gt = _make_whale_chirp()
    metrics = compare_audio_clips(gt, gt, sample_rate=16000)
    assert metrics["log_psd_l1_db"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["psd_wasserstein_hz"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["rms_diff_db"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["spectral_centroid_diff_hz"] == pytest.approx(0.0, abs=1e-9)


def test_audio_metrics_tolerate_time_shift_but_penalize_white_noise():
    sr = 16000
    gt = _make_whale_chirp(sr=sr, start_sec=0.5)
    shifted = _make_whale_chirp(sr=sr, start_sec=0.65)  # 150 ms shift without wraparound click
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.25, size=gt.shape)

    m_shifted = compare_audio_clips(shifted, gt, sample_rate=sr)
    m_noise = compare_audio_clips(noise, gt, sample_rate=sr)

    assert m_shifted["log_psd_l1_db"] < 1.5
    assert m_shifted["psd_wasserstein_hz"] < 25.0
    assert m_noise["log_psd_l1_db"] > m_shifted["log_psd_l1_db"] + 10.0
    assert m_noise["psd_wasserstein_hz"] > m_shifted["psd_wasserstein_hz"] + 200.0


def test_audio_metrics_flag_silence_mode_collapse_without_nan():
    gt = _make_whale_chirp(sr=16000)
    silence = np.zeros_like(gt)

    metrics = compare_audio_clips(silence, gt, sample_rate=16000)
    for value in metrics.values():
        assert np.isfinite(value)
    assert metrics["psd_wasserstein_hz"] == pytest.approx(WHALE_FMAX_HZ - WHALE_FMIN_HZ)
    assert metrics["rms_diff_db"] > 80.0


def test_continuation_harness_slices_correctly_and_shows_token_shift_fragility(tmp_path):
    clip_tokens = np.arange(9 * 60).reshape(9, 60) % 1024
    seen_prompt = {}

    def mock_generate(prompt_tokens: np.ndarray, cont_frames: int) -> np.ndarray:
        seen_prompt["shape"] = prompt_tokens.shape
        seen_prompt["data"] = prompt_tokens.copy()
        gt_future = clip_tokens[:, 30 : 30 + cont_frames]
        return np.roll(gt_future, shift=1, axis=1)

    def mock_decode(tokens: np.ndarray) -> np.ndarray:
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
        phase_shift = float(tokens[0, 0]) * 1e-3
        return 0.4 * np.sin(2.0 * np.pi * 600.0 * t + phase_shift)

    res = evaluate_continuation_pair(
        clip_tokens=clip_tokens,
        generate_fn=mock_generate,
        decode_fn=mock_decode,
        prompt_frames=30,
        cont_frames=30,
        sample_rate=16000,
        out_dir=tmp_path,
        clip_id="whale_test",
    )

    assert seen_prompt["shape"] == (9, 30)
    assert np.array_equal(seen_prompt["data"], clip_tokens[:, :30])
    assert res["token_exact_match_all"] == pytest.approx(0.0)
    assert res["log_psd_l1_db"] < 0.5
    assert res["psd_wasserstein_hz"] < 5.0

    sr, wav = read_audio(res["gen_wav"])
    assert sr == 16000
    assert wav.size == 32000


def test_wav_roundtrip_slice_and_resample(tmp_path):
    gt = _make_whale_chirp(sr=16000, duration=2.0, start_sec=0.2, call_sec=1.5)
    wav_path = write_wav(tmp_path / "roundtrip.wav", gt, sample_rate=16000)
    sr, loaded = read_audio(wav_path)
    assert sr == 16000
    assert loaded.shape == gt.shape
    assert np.max(np.abs(loaded - gt)) < 1e-3

    sliced = slice_audio(loaded, sr, start_sec=0.5, duration_sec=1.0)
    assert sliced.size == 16000

    resampled = resample_audio(sliced, orig_sr=16000, target_sr=8000)
    assert resampled.size == 8000
