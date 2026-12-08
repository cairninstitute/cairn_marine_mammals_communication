"""Function-level tests for helper logic that lives inside scripts/.

test_scripts.py only checks that each script starts (--help) and that train.py runs end to end.
These tests import the scripts as modules and check their pure helpers directly: no GPU, no network.
"""

import csv
import importlib.util
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.data.dataset import AudioTokenDataset
from src.model.transformer import CausalTransformer
from tests.helpers import N_CODEBOOKS, SEP, VOCAB, make_tiny_cfg

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def proc():
    return _load_script("process_sanctsound_humpback")


@pytest.fixture(scope="module")
def gen():
    return _load_script("generate_dac_9cb_unified")


def _tone(freq, seconds, sr, amp=0.5):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


# --- process_sanctsound_humpback.py: audio helpers ---

def test_bandpass_keeps_passband_and_cuts_low_rumble(proc):
    sr = 44100
    skip = sr // 10  # ignore the filter's start-up transient
    in_band = _tone(1000, 1.0, sr)
    rumble = _tone(30, 1.0, sr)
    assert _rms(proc.bandpass_audio(in_band, sr)[skip:]) / _rms(in_band[skip:]) > 0.9
    assert _rms(proc.bandpass_audio(rumble, sr)[skip:]) / _rms(rumble[skip:]) < 0.1


def test_bandpass_returns_input_when_band_is_empty(proc):
    # At sr=100 both edges clamp to 0.95 * Nyquist, so there's no band and the audio is left alone.
    audio = np.random.default_rng(0).standard_normal(500).astype(np.float32)
    assert proc.bandpass_audio(audio, sr=100) is audio


def test_whale_band_metrics_separate_in_band_from_out_of_band(proc):
    sr = 22050
    in_band, out_band = _tone(1000, 2.0, sr), _tone(8000, 2.0, sr)
    assert proc.whale_energy_ratio(in_band, sr) > 0.9
    assert proc.whale_energy_ratio(out_band, sr) < 0.1
    assert proc.whale_band_rms(in_band, sr) > 10 * proc.whale_band_rms(out_band, sr)


def test_whale_band_score_is_high_for_pulsed_and_low_for_steady(proc):
    sr = 22050
    steady = _tone(1000, 4.0, sr)
    gate = (np.arange(len(steady)) // (sr // 2)) % 2 == 0  # on/off every 0.5 s, aligned to the score's frames
    pulsed = steady * gate
    assert proc.whale_band_score(steady, sr) < 0.1
    assert proc.whale_band_score(pulsed, sr) > 0.5
    assert proc.whale_band_score(steady[: sr], sr) == 0.0  # fewer than 3 frames


def test_loudness_normalize_hits_target(proc):
    pyln = pytest.importorskip("pyloudnorm")
    sr = 22050
    audio = 0.05 * np.random.default_rng(0).standard_normal(3 * sr).astype(np.float32)
    out = proc.loudness_normalize(audio, sr, target_lufs=-20.0)
    assert out.dtype == np.float32 and np.abs(out).max() <= 1.0
    assert pyln.Meter(sr).integrated_loudness(out) == pytest.approx(-20.0, abs=0.5)


def test_loudness_normalize_leaves_silence_silent(proc):
    pytest.importorskip("pyloudnorm")
    out = proc.loudness_normalize(np.zeros(22050, dtype=np.float32), 22050)
    assert not out.any()


# --- process_sanctsound_humpback.py: segmentation ---

SEG_SR = 8000  # low rate keeps the per-frame Python loops fast


def _noise(seconds, amp=0.3, seed=0):
    return (amp * np.random.default_rng(seed).standard_normal(int(seconds * SEG_SR))).astype(np.float32)


def test_segment_short_and_medium_inputs(proc):
    assert proc.segment_audio_long(_noise(1.5), SEG_SR) == []
    medium = _noise(20)
    (only,) = proc.segment_audio_long(medium, SEG_SR)
    assert only is medium


def test_segment_long_audio_splits_without_losing_samples(proc):
    audio = _noise(70)
    chunks = proc.segment_audio_long(audio, SEG_SR)
    lengths = [len(c) / SEG_SR for c in chunks]
    assert all(2.0 <= s <= 30.0 for s in lengths), lengths
    np.testing.assert_array_equal(np.concatenate(chunks), audio)


def test_segment_removes_long_silence(proc):
    gap = np.zeros(12 * SEG_SR, dtype=np.float32)
    audio = np.concatenate([_noise(14, seed=1), gap, _noise(14, seed=2)])  # 40 s in
    (only,) = proc.segment_audio_long(audio, SEG_SR)
    # The 12 s gap becomes 0.5 s of zeros (give or take one 25 ms analysis frame).
    assert len(only) / SEG_SR == pytest.approx(28.5, abs=0.1)


def test_segment_prefers_splitting_in_a_pause(proc):
    pause = np.zeros(SEG_SR, dtype=np.float32)
    audio = np.concatenate([_noise(25, seed=1), pause, _noise(25, seed=2)])  # 51 s, pause at 25-26 s
    chunks = proc.segment_audio_long(audio, SEG_SR)
    assert len(chunks) == 2
    assert 25.0 <= len(chunks[0]) / SEG_SR <= 26.0  # cut inside the pause, not at the 30 s limit


# --- process_sanctsound_humpback.py: detection metadata ---

@pytest.mark.parametrize("filename,expected", [
    ("SanctSound_HI01_01_671129638_20181115T000002Z.flac", datetime(2018, 11, 15, 0, 0, 2)),  # deployment 01
    ("SanctSound_HI01_02_671129638_191201000002.flac", datetime(2019, 12, 1, 0, 0, 2)),  # deployment 02+
    ("SanctSound_HI01_02_notatimestamp.flac", None),
    ("SanctSound_HI01_02_991399000002.flac", None),  # 12 digits but month 13
])
def test_parse_flac_timestamp(proc, filename, expected):
    assert proc.parse_flac_timestamp(filename) == expected


def test_load_detection_hours(proc, tmp_path):
    station = tmp_path / "hi01"
    station.mkdir()
    (station / "SanctSound_HI01_01_humpbackwhale_1h.csv").write_text(
        "ISOStartTime,Humpback\n"
        '"2018-11-15T10:00:00Z","0.95"\n'
        '"2018-11-15T11:00:00Z","0.80"\n'  # threshold is inclusive
        '"2018-11-15T12:00:00Z","0.50"\n'
        "garbage\n"
        "2018-11-15T13:00:00Z,not-a-number\n"
    )
    (station / "unrelated.csv").write_text('ISOStartTime,X\n"2018-11-15T14:00:00Z","1.0"\n')
    assert proc.load_detection_hours(tmp_path, "hi01") == {"2018-11-15T10", "2018-11-15T11"}
    assert proc.load_detection_hours(tmp_path, "hi99") == set()


def test_append_score_rows_writes_header_once(proc, tmp_path):
    path = tmp_path / "chunk_scores.csv"
    row = dict(npy_file="a.npy", flac_name="a.flac", chunk_idx_in_flac=0, whale_cv=1.0,
               energy_ratio=0.5, whale_rms=0.1, detector_score=0.9, tokenized=True)
    proc.append_score_rows(path, [row])
    proc.append_score_rows(path, [{**row, "npy_file": "b.npy"}])
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert [r["npy_file"] for r in rows] == ["a.npy", "b.npy"]


# --- generate_dac_9cb_unified.py ---

def test_interleave_matches_training_dataset(gen, fake_token_dir):
    """Prompts must be tokenized exactly as the model saw tokens in training."""
    codes = np.load(sorted(fake_token_dir.glob("*.npy"))[0])
    ds = AudioTokenDataset(fake_token_dir, max_seq_len=32, vocab_size=VOCAB, interleave_codebooks=N_CODEBOOKS)
    flat = gen.interleave_2d(codes)
    np.testing.assert_array_equal(flat, ds._extract_1d(codes))
    np.testing.assert_array_equal(flat[:N_CODEBOOKS], codes[:, 0] + np.arange(N_CODEBOOKS) * 1024)
    assert gen.N_CB == N_CODEBOOKS and gen.SEP_TOKEN == SEP


@pytest.mark.parametrize("max_seq_len,stride,expected", [
    (131072, 4, "long"),
    (32768, 4, "nsa"),
    (10240, 0, "standard"),
])
def test_infer_mode(gen, max_seq_len, stride, expected):
    assert gen.infer_mode(SimpleNamespace(max_seq_len=max_seq_len, compressed_attn_stride=stride)) == expected


def test_prompt_tokens_from_args(gen):
    by_seconds = gen.prompt_tokens_from_args(Namespace(prompt_token_length=None, prompt_seconds=2.0), 10240)
    assert by_seconds == round(2.0 * gen.TOKENS_PER_SEC) * N_CODEBOOKS  # whole frames of 9 tokens
    assert gen.prompt_tokens_from_args(Namespace(prompt_token_length=None, prompt_seconds=60.0), 10240) == 5120
    assert gen.prompt_tokens_from_args(Namespace(prompt_token_length=50_000, prompt_seconds=0), 10240) == 10239


@pytest.mark.parametrize("args,mode,expected", [
    (dict(max_new_tokens=100, max_new_seconds=None), "standard", 100),
    (dict(max_new_tokens=99_999, max_new_seconds=None), "standard", 9240),  # capped by remaining context
    (dict(max_new_tokens=None, max_new_seconds=1.0), "standard", 86 * N_CODEBOOKS),
    (dict(max_new_tokens=None, max_new_seconds=None), "sep-stop", int(10 * 86.133 * N_CODEBOOKS)),
    (dict(max_new_tokens=None, max_new_seconds=None), "standard", 9240),
])
def test_max_new_tokens_from_args(gen, args, mode, expected):
    assert gen.max_new_tokens_from_args(Namespace(**args), 10240, 1000, mode) == expected


def test_max_new_tokens_is_zero_when_prompt_fills_context(gen):
    args = Namespace(max_new_tokens=10, max_new_seconds=None)
    assert gen.max_new_tokens_from_args(args, 1024, 1024, "standard") == 0


class _ScriptedModel:
    """Greedy-decodes a fixed token sequence; records the KV cache handed back on each step."""

    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.config = SimpleNamespace(max_seq_len=64)
        self.seen_cache = []

    def eval(self):
        return self

    def forward(self, x, past_kv=None):
        self.seen_cache.append(past_kv)
        logits = torch.zeros(1, x.shape[1], VOCAB)
        if self.tokens:
            logits[0, -1, self.tokens.pop(0)] = 1.0
        return {"logits": logits, "past_kv": len(self.seen_cache)}


def test_sep_stopping_stops_on_separator(gen):
    model = _ScriptedModel([5, 6, gen.SEP_GAP_TOKEN, 7])
    prompt = torch.tensor([[1, 2, 3]])
    out = gen.generate_with_sep_stopping(model, prompt, max_new_tokens=10, temperature=0)
    assert out.tolist() == [[1, 2, 3, 5, 6, gen.SEP_GAP_TOKEN]]
    assert model.seen_cache == [None, 1, 2]  # each step continues from the previous step's cache


def test_sep_stopping_respects_budget(gen):
    model = _ScriptedModel([5, 6, 7, 8])
    out = gen.generate_with_sep_stopping(model, torch.tensor([[1]]), max_new_tokens=2, temperature=0)
    assert out.tolist() == [[1, 5, 6]]


def test_sep_stopping_greedy_matches_model_generate(gen):
    """With a real model and no separator emitted, the script's loop agrees with CausalTransformer.generate."""
    model = CausalTransformer(make_tiny_cfg(vocab_size=VOCAB)).eval()
    prompt = torch.randint(1, 1025, (1, 9))
    ours = gen.generate_with_sep_stopping(model, prompt, max_new_tokens=8, temperature=0)
    ref = model.generate(prompt, max_new_tokens=8, temperature=0.0, eos_token_id=-1)
    assert ours.shape == (1, 17)
    assert torch.equal(ours, ref)


def test_pick_best_prompts_ranks_dedupes_and_backfills(gen, tmp_path):
    scores = tmp_path / "scores.csv"
    rows = [
        ("HI01_01_A_000001.npy", "0.95", "2.0"),
        ("HI01_01_A_000002.npy", "0.99", "2.5"),  # best overall; same recording prefix as the row above
        ("HI01_01_B_000001.npy", "0.90", "1.0"),
        ("HI01_01_C_000001.npy", "0.10", "3.0"),  # below min_detector: only used to backfill
        ("HI01_01_D_000001.npy", "", "0.1"),  # missing detector score counts as 0
    ]
    with open(scores, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["npy_file", "flac_name", "detector_score", "whale_cv", "energy_ratio"])
        for name, det, cv in rows:
            w.writerow([name, "x.flac", det, cv, "0.5"])

    picked = gen.pick_best_prompts(tmp_path, scores, n=3, min_detector=0.8)
    assert [p["npy_file"] for p in picked] == [
        "HI01_01_A_000002.npy", "HI01_01_B_000001.npy", "HI01_01_C_000001.npy",
    ]
    assert picked[0]["path"] == tmp_path / "HI01_01_A_000002.npy"


def test_format_metric(gen):
    assert gen.format_metric(float("nan")) == "n/a"
    assert gen.format_metric(0.12345) == "0.123"
