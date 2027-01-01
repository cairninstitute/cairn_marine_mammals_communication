#!/usr/bin/env python3
"""Evaluate / generate from a Megatron checkpoint using the REAL trained model.

This is the CORRECT way to do inference on the Megatron-track checkpoints. It
builds the actual model via the training recipe (`src.training.megatron_recipe`)
and loads weights with Megatron's own distributed-checkpoint loader, so the
forward pass is bit-for-bit the one used in training/eval.

⚠️  Do NOT use `scripts/generate_megatron_cpu.py` / `scripts/generate_nemotron_h_cpu.py`
    for conclusions about model quality. Those hand-rebuild the architecture in
    pure PyTorch for CPU-only use and contain a forward-pass bug: they score real
    held-out data at ppl ~44,000 (vs this real model's ~170) and produce bogus
    "steady-state / horizontal-band" spectrograms. See docs/megatron_student_handoff.md
    (2026-12-29 entry). This script supersedes them.

Must run inside the NeMo container (nemo26) under torchrun — Megatron-Bridge
needs torch.distributed initialized even for a single process. GPU required
(the Mamba/SSD kernels are CUDA-only):

    # teacher-forcing perplexity on real documents
    torchrun --nproc_per_node=1 scripts/eval_generate_megatron.py eval \
        --checkpoint /work/runs/oneepoch_hybrid_muon_8k/best/iter_0036000 \
        --config /work/configs/megatron/nemotron_h_small_muon_oneepoch8k.yaml \
        --doc-indices 3203,1780,9843

    # autoregressive generation -> WAV + spectrogram
    torchrun --nproc_per_node=1 scripts/eval_generate_megatron.py generate \
        --checkpoint /work/runs/oneepoch_hybrid_muon_8k/best/iter_0036000 \
        --config /work/configs/megatron/nemotron_h_small_muon_oneepoch8k.yaml \
        --doc-indices 3203 --prompt-seconds 2 --gen-seconds 2 --out /work/analysis/real_gen

Works for both backbones in the recipe (nemotron_h hybrid and gpt_moe) — the
recipe builds whichever the config specifies.
"""
import argparse
import collections
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/work")

N_CB = 9
SEP_TOKEN = 9218
TOKENS_PER_SEC = 86.133
INTERLEAVED_PER_SEC = TOKENS_PER_SEC * N_CB


def build_real_model(config_path: str, checkpoint_dir: str, attention_backend: str = None):
    """Build the real Megatron model and load checkpoint weights into it.

    ``attention_backend`` optionally overrides the config's attention backend
    (one of flash/fused/unfused/local/auto). KV-cached generation REQUIRES
    ``flash`` (or ``unfused``): the default ``auto`` backend (TE fused attention)
    is NOT causally correct when an ``inference_context`` / KV cache is passed —
    its prefill logits diverge completely from the plain forward (verified: the
    flash/unfused backends are bit-identical, auto is off by ~12 on the logits
    and ignores an explicit causal mask). Teacher-forcing / slow generation are
    unaffected and keep using the config backend (auto)."""
    import yaml
    from src.training.megatron_recipe import build_config
    from megatron.core import parallel_state, dist_checkpointing
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.enums import AttnBackend

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    torch.cuda.set_device(torch.distributed.get_rank())
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(0)
    torch.manual_seed(0)

    cfg = yaml.safe_load(open(config_path))
    provider = build_config(cfg).model
    provider.bf16 = True
    provider.params_dtype = torch.bfloat16
    if attention_backend is not None:
        provider.attention_backend = getattr(AttnBackend, attention_backend)
    # pretrain() normally derives fields like kv_channels / num_query_groups via
    # the provider's finalize(); call it here so direct provide() works too.
    if hasattr(provider, "finalize"):
        provider.finalize()
    if getattr(provider, "kv_channels", None) is None:
        provider.kv_channels = provider.hidden_size // provider.num_attention_heads
    if getattr(provider, "num_query_groups", None) is None:
        provider.num_query_groups = provider.num_attention_heads
    # Skip random init — every weight is overwritten from the checkpoint.
    provider.perform_initialization = False
    if getattr(provider, "init_method", None) is None:
        provider.init_method = lambda w: w
    if getattr(provider, "output_layer_init_method", None) is None:
        provider.output_layer_init_method = lambda w: w

    model = provider.provide(pre_process=True, post_process=True).cuda().eval()
    loaded = dist_checkpointing.load(model.sharded_state_dict(), checkpoint_dir)
    model.load_state_dict(loaded, strict=False)
    return model


@torch.no_grad()
def forward_logits(model, ids):
    S = ids.shape[1]
    pos = torch.arange(S, device=ids.device).unsqueeze(0)
    return model(input_ids=ids, position_ids=pos, attention_mask=None).float()


def cmd_eval(model, ds, args):
    for doc_id in args.doc_ids:
        doc = np.array(ds[doc_id], dtype=np.int64)[: args.seq]
        ids = torch.tensor(doc, dtype=torch.long, device="cuda").unsqueeze(0)
        S = ids.shape[1]
        logits = forward_logits(model, ids)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                               shift_labels.view(-1))
        print(f"  doc {doc_id}: teacher-forcing loss={loss.item():.4f}  ppl={math.exp(loss.item()):.1f}",
              flush=True)
        # per-codebook-phase loss (doc[0]=SEP, then frames of 9)
        per = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                              shift_labels.view(-1), reduction="none").cpu().numpy()
        agg = collections.defaultdict(list)
        for t, l in zip(range(1, S), per):
            agg[(t - 1) % N_CB].append(l)
        print("    per-codebook loss: "
              + "  ".join(f"cb{p}:{np.mean(agg[p]):.2f}" for p in range(N_CB)), flush=True)


def _sample_next_token(logits_row, recent, temp, topk, top_p=0.0, rep_penalty=1.0, rep_window=0):
    """Sample one next token from a [1, vocab] logits row, applying (in order) a
    windowed repetition penalty, temperature, top-k and nucleus (top-p). ``recent``
    is the 1-D tensor of recent token ids used by the repetition penalty. Operates on
    a copy so the caller's tensor is untouched. Shared by the slow and KV-cached paths
    so both sample identically."""
    logits = logits_row.clone()
    # repetition penalty over a recent window (discourages steady-tone loops)
    if rep_penalty != 1.0 and rep_window > 0:
        uniq = torch.unique(recent[-rep_window:])
        sel = logits[0, uniq]
        logits[0, uniq] = torch.where(sel > 0, sel / rep_penalty, sel * rep_penalty)
    logits = logits / temp
    if topk > 0:
        v, _ = logits.topk(min(topk, logits.shape[-1]))
        logits[logits < v[:, -1:]] = float("-inf")
    if top_p and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        scatter_remove = remove.scatter(1, sorted_idx, remove)
        logits[scatter_remove] = float("-inf")
    return torch.multinomial(F.softmax(logits, dim=-1), 1)  # [1, 1]


@torch.no_grad()
def generate(model, prompt, n_new, temp, topk, top_p=0.0, rep_penalty=1.0, rep_window=0):
    """SLOW reference generator: recomputes the full context every step (no KV cache).
    O(n^2) in context length — kept for correctness validation of generate_cached."""
    ids = torch.tensor(prompt, dtype=torch.long, device="cuda").unsqueeze(0)
    for step in range(n_new):
        logits = forward_logits(model, ids)[:, -1, :]
        tok = _sample_next_token(logits, ids[0], temp, topk, top_p, rep_penalty, rep_window)
        ids = torch.cat([ids, tok], dim=1)
        if (step + 1) % 200 == 0:
            print(f"    {step+1}/{n_new}", flush=True)
    return ids[0].cpu().numpy()


# ---------------------------------------------------------------------------
# FAST KV-cached generation (O(n) per step instead of the slow path's O(n^2)).
#
# Uses Megatron's StaticInferenceEngine stepping (prefill + single-token decode
# via GPTInferenceWrapper + TextGenerationController, which handle the KV cache,
# decode-mode toggles and offset bookkeeping correctly). Two non-obvious
# requirements that cost real debugging time:
#   1. The model MUST be built with attention_backend=flash (see build_real_model):
#      the default `auto` (TE fused) backend returns non-causal logits when a KV
#      cache is attached. flash/unfused are bit-identical to the plain forward.
#   2. The stock sampler (SamplingParams) has NO repetition penalty, which config-C
#      needs. We subclass the controller's sample_from_logits to apply our shared
#      _sample_next_token (windowed rep-penalty + temp + top-k + nucleus), tracking
#      the running token window ourselves.
# Validated: teacher-forced decode logits match the plain forward to bf16 precision
# (mean |diff| ~0.16, argmax ~91%); the few mismatches are near-ties far below the
# config-C sampling-noise floor. ~3x faster at short context and, unlike the slow
# path, the rate does NOT collapse as context grows.
# ---------------------------------------------------------------------------

class _RawTokenizerStub:
    """Minimal tokenizer for TextGenerationController with raw DAC token ids (no text)."""
    eod = -1  # never appears in DAC tokens (0..9218) -> no early stop

    def detokenize(self, tokens, *a, **k):
        return ""

    def decode(self, tokens, *a, **k):
        return ""


def _build_cached_controller(model, max_seq_len, temp, topk, top_p, rep_penalty, rep_window):
    from megatron.core.inference.contexts.static_context import StaticInferenceContext
    from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
        GPTInferenceWrapper,
    )
    from megatron.core.inference.text_generation_controllers.text_generation_controller import (
        TextGenerationController,
    )

    ctx = StaticInferenceContext(max_batch_size=1, max_sequence_length=max_seq_len)
    wrapper = GPTInferenceWrapper(model, ctx)

    class _RepPenController(TextGenerationController):
        def set_cfg(self, prompt_tokens):
            self._running = [int(t) for t in prompt_tokens]  # prompt + generated so far

        def sample_from_logits(self, last_token_logits, sampling_params=None, vocab_size=None,
                               generation_started=None, top_n_logprobs_dict=None, logits=None, **kw):
            win = self._running[-rep_window:] if rep_window > 0 else self._running
            recent = torch.tensor(win, device=last_token_logits.device, dtype=torch.long)
            tok = _sample_next_token(last_token_logits, recent, temp, topk, top_p,
                                     rep_penalty, rep_window)  # [1, 1]
            self._running.append(int(tok.item()))
            return tok.view(-1)  # [batch]

    return _RepPenController(wrapper, _RawTokenizerStub())


@torch.no_grad()
def generate_cached(model, prompt, n_new, temp, topk, top_p=0.0, rep_penalty=1.0, rep_window=0):
    """FAST generator: KV-cached prefill + single-token decode. Requires the model
    to have been built with attention_backend='flash'. Samples identically to the
    slow generate() via the shared _sample_next_token. Returns prompt+generated ids."""
    from collections import OrderedDict
    from megatron.core.inference.inference_request import InferenceRequest, Status
    from megatron.core.inference.sampling_params import SamplingParams

    prompt = [int(t) for t in prompt]
    controller = _build_cached_controller(
        model, len(prompt) + n_new + 4, temp, topk, top_p, rep_penalty, rep_window)
    controller.set_cfg(prompt)
    sp = SamplingParams(num_tokens_to_generate=n_new, termination_id=-1)
    req = InferenceRequest(
        request_id=0, prompt="", prompt_tokens=list(prompt), sampling_params=sp,
        arrival_time=0.0, status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS, tpot=None)
    out = controller.generate_all_output_tokens_static_batch(OrderedDict({0: req}))
    gen = out[0].generated_tokens
    if torch.is_tensor(gen):
        gen = gen.cpu().numpy().tolist()
    return np.array(prompt + [int(t) for t in gen][:n_new], dtype=np.int64)


def cmd_generate(model, ds, args):
    import soundfile as sf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram as scipy_spectrogram
    from src.tokenizer.dac_tokenizer import DACTokenizer

    os.makedirs(args.out, exist_ok=True)
    tok = DACTokenizer(device="cuda", n_codebooks=N_CB)
    sr = tok.sample_rate
    p_tokens = int(round(args.prompt_seconds * INTERLEAVED_PER_SEC / N_CB)) * N_CB
    g_tokens = int(round(args.gen_seconds * INTERLEAVED_PER_SEC / N_CB)) * N_CB

    def panel(ax, audio, title, color):
        f, t, Sxx = scipy_spectrogram(audio, fs=sr, nperseg=2048, noverlap=1536)
        db = 10 * np.log10(Sxx + 1e-10)
        im = ax.pcolormesh(t, f, db, shading="gouraud", cmap="magma",
                           vmin=db.max() - 80, vmax=db.max())
        ax.set_ylim(0, min(sr / 2, 10000)); ax.set_ylabel("Hz")
        ax.set_title(title, loc="left", color=color, fontweight="bold")
        return im

    for doc_id in args.doc_ids:
        doc = np.array(ds[doc_id], dtype=np.int64)
        prompt = doc[:p_tokens]
        gt = doc[:p_tokens + g_tokens]
        gen_fn = generate_cached if getattr(args, "fast", False) else generate
        print(f"\ndoc {doc_id}: generating {g_tokens} tokens from {p_tokens}-token prompt "
              f"({'FAST KV-cache' if getattr(args, 'fast', False) else 'slow full-recompute'})", flush=True)
        full = gen_fn(model, prompt, g_tokens, args.temperature, args.top_k,
                      top_p=args.top_p, rep_penalty=args.rep_penalty, rep_window=args.rep_window)

        gen_region = full[p_tokens:]
        bg = set(zip(gen_region[:-1].tolist(), gen_region[1:].tolist()))
        print(f"  generated bigram diversity: {len(bg)/max(len(gen_region)-1,1):.3f}", flush=True)

        gen_audio = tok.decode_tokens_to_audio(full.astype(np.int32), n_codebooks=N_CB, sep_token=SEP_TOKEN)
        gt_audio = tok.decode_tokens_to_audio(gt.astype(np.int32), n_codebooks=N_CB, sep_token=SEP_TOKEN)
        sf.write(f"{args.out}/real_generated_{doc_id}.wav", gen_audio, sr)
        sf.write(f"{args.out}/real_groundtruth_{doc_id}.wav", gt_audio, sr)

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle(f"REAL model — doc {doc_id} (prompt {args.prompt_seconds}s | gen {args.gen_seconds}s)")
        panel(axes[0], gt_audio, "Ground Truth", "#257de0")
        im = panel(axes[1], gen_audio, "Generated (REAL model)", "#f47230")
        for ax in axes:
            ax.axvline(args.prompt_seconds, color="white", ls="--", lw=1, alpha=0.7)
        axes[1].set_xlabel("Time (s)")
        fig.colorbar(im, ax=axes, label="dB")
        fig.savefig(f"{args.out}/real_spectrogram_{doc_id}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote real_spectrogram_{doc_id}.png + WAVs in {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Eval/generate from a Megatron checkpoint (real model)")
    ap.add_argument("mode", choices=["eval", "generate"])
    ap.add_argument("--checkpoint", default="/work/runs/oneepoch_hybrid_muon_8k/best/iter_0036000")
    ap.add_argument("--config", default="/work/configs/megatron/nemotron_h_small_muon_oneepoch8k.yaml")
    ap.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    ap.add_argument("--doc-indices", default="3203,1780,9843")
    ap.add_argument("--seq", type=int, default=3096, help="eval: tokens per doc for teacher forcing")
    ap.add_argument("--prompt-seconds", type=float, default=2.0)
    ap.add_argument("--gen-seconds", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-k", type=int, default=80)
    ap.add_argument("--top-p", type=float, default=0.0, help="nucleus sampling (0 disables)")
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="repetition penalty (1.0 disables)")
    ap.add_argument("--rep-window", type=int, default=0, help="window of recent tokens for rep penalty")
    ap.add_argument("--fast", action="store_true",
                    help="use the fast KV-cached generator (builds the model with the flash "
                         "attention backend; ~3x faster and no O(n^2) slowdown). generate mode only.")
    ap.add_argument("--out", default="/work/analysis/real_gen")
    args = ap.parse_args()
    args.doc_ids = [int(x) for x in args.doc_indices.split(",")]

    # KV-cached generation requires the flash backend (the default auto/TE-fused
    # backend is non-causal with a KV cache). Teacher-forcing eval keeps the config backend.
    backend = "flash" if (args.mode == "generate" and args.fast) else None
    print(f"Building real model from {args.config}\n  checkpoint {args.checkpoint}"
          + (f"\n  attention_backend override: {backend}" if backend else ""), flush=True)
    model = build_real_model(args.config, args.checkpoint, attention_backend=backend)
    print(f"Real model built + checkpoint loaded ({sum(p.numel() for p in model.parameters()):,} params)",
          flush=True)

    from megatron.core.datasets.indexed_dataset import IndexedDataset
    ds = IndexedDataset(args.data_prefix)

    if args.mode == "eval":
        cmd_eval(model, ds, args)
    else:
        cmd_generate(model, ds, args)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
