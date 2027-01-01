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


def build_real_model(config_path: str, checkpoint_dir: str):
    """Build the real Megatron model and load checkpoint weights into it."""
    import yaml
    from src.training.megatron_recipe import build_config
    from megatron.core import parallel_state, dist_checkpointing
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    torch.cuda.set_device(torch.distributed.get_rank())
    parallel_state.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(0)
    torch.manual_seed(0)

    cfg = yaml.safe_load(open(config_path))
    provider = build_config(cfg).model
    provider.bf16 = True
    provider.params_dtype = torch.bfloat16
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


# NOTE on KV-cached fast generation: the simple InferenceParams/StaticInferenceContext
# stepping (prefill then single-token decode) does NOT produce causally-correct logits
# in this Megatron-Bridge / TransformerEngine build — a multi-token prefill with
# inference_context is non-causal within the chunk, and token-by-token decode from
# offset 0 is also corrupted (verified: logits diverge from the full forward starting
# at position 1). Correct KV-caching here requires the full StaticInferenceEngine
# (block tables, initialize_attention_state, flash-decode kernels), whose stock sampler
# also lacks the windowed repetition penalty config-C relies on. Until that is wired up,
# generation uses the slow (correct) full-recompute path above.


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
        print(f"\ndoc {doc_id}: generating {g_tokens} tokens from {p_tokens}-token prompt", flush=True)
        full = generate(model, prompt, g_tokens, args.temperature, args.top_k,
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
    ap.add_argument("--out", default="/work/analysis/real_gen")
    args = ap.parse_args()
    args.doc_ids = [int(x) for x in args.doc_indices.split(",")]

    print(f"Building real model from {args.config}\n  checkpoint {args.checkpoint}", flush=True)
    model = build_real_model(args.config, args.checkpoint)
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
