#!/usr/bin/env python3
"""⚠️ DEPRECATED / BUGGY — DO NOT USE FOR QUALITY CONCLUSIONS. ⚠️

Generate humpback audio from a Megatron-Bridge GPT-MoE checkpoint on CPU by
hand-rebuilding the architecture in pure PyTorch (no Megatron dependency).

!!! This reconstruction has a forward-pass BUG. On 2026-12-29 it was shown to
    score real held-out data at ppl ~44,000–85,000 while the REAL Megatron model
    scores the same data at ~170 (matching training val). It also produces bogus
    "steady-state / horizontal-band" spectrograms that falsely suggested the model
    could not generate whale audio. The real model generates fine.

    USE `scripts/eval_generate_megatron.py` INSTEAD — it loads the actual trained
    model via the recipe + Megatron's dist-checkpoint loader, so the forward pass
    matches training exactly. See docs/megatron_student_handoff.md (2026-12-29).

    This file is kept only as a record of the mistake; its outputs are not
    trustworthy. The bug is somewhere in the hand-rolled attention/MoE forward
    pass and was never isolated (superseded rather than fixed).

Original intent (CPU-only, no Megatron): load the distributed checkpoint in pure
PyTorch, feed seed sequences, generate continuations, compare to ground truth,
decode to WAV via DAC.
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import soundfile as sf

sys.path.insert(0, "/work")

N_CB = 9
SEP_TOKEN = 9218
TOKENS_PER_SEC = 86.133
INTERLEAVED_PER_SEC = TOKENS_PER_SEC * N_CB


# ---------------------------------------------------------------------------
# Pure-PyTorch GPT-MoE matching the Megatron checkpoint layout
# ---------------------------------------------------------------------------

class MoERouter(nn.Module):
    def __init__(self, hidden, n_experts, top_k=2):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_experts, hidden))
        self.top_k = top_k

    def forward(self, x):
        logits = F.linear(x, self.weight)
        weights, indices = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)
        return weights, indices


class ExpertFFN(nn.Module):
    def __init__(self, hidden, ffn_hidden):
        super().__init__()
        self.fc1 = nn.Linear(hidden, ffn_hidden, bias=False)
        self.fc2 = nn.Linear(ffn_hidden, hidden, bias=False)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MoELayer(nn.Module):
    def __init__(self, hidden, ffn_hidden, n_experts, top_k=2):
        super().__init__()
        self.router = MoERouter(hidden, n_experts, top_k)
        self.experts = nn.ModuleList([ExpertFFN(hidden, ffn_hidden) for _ in range(n_experts)])

    def forward(self, x):
        B, S, H = x.shape
        x_flat = x.reshape(-1, H)
        weights, indices = self.router(x_flat)
        out = torch.zeros_like(x_flat)
        for k in range(self.router.top_k):
            expert_idx = indices[:, k]
            w = weights[:, k].unsqueeze(-1)
            for e_id in range(len(self.experts)):
                mask = expert_idx == e_id
                if mask.any():
                    out[mask] += w[mask] * self.experts[e_id](x_flat[mask])
        return out.reshape(B, S, H)


class TransformerBlock(nn.Module):
    def __init__(self, hidden, n_heads, kv_channels, ffn_hidden, n_experts, top_k):
        super().__init__()
        self.ln_qkv_weight = nn.Parameter(torch.empty(hidden))
        self.ln_qkv_bias = nn.Parameter(torch.empty(hidden))
        self.qkv = nn.Linear(hidden, 3 * n_heads * kv_channels, bias=False)
        self.proj = nn.Linear(n_heads * kv_channels, hidden, bias=False)
        self.pre_mlp_ln = nn.LayerNorm(hidden)
        self.moe = MoELayer(hidden, ffn_hidden, n_experts, top_k)
        self.n_heads = n_heads
        self.kv_channels = kv_channels

    def forward(self, x, causal_mask=None, kv_cache=None, use_cache=False):
        B, S, H = x.shape
        h = F.layer_norm(x, (H,), self.ln_qkv_weight, self.ln_qkv_bias)
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.kv_channels)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v) if use_cache else None

        T = k.shape[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.kv_channels)
        if causal_mask is not None:
            attn = attn + causal_mask[T - S:T, :T]
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, H)
        x = x + self.proj(out)
        h2 = self.pre_mlp_ln(x)
        x = x + self.moe(h2)
        return x, new_cache


class GPTMoE(nn.Module):
    def __init__(self, vocab, max_seq, hidden, n_layers, n_heads, kv_channels,
                 ffn_hidden, n_experts, top_k):
        super().__init__()
        self.word_emb = nn.Embedding(vocab, hidden)
        self.pos_emb = nn.Embedding(max_seq, hidden)
        self.layers = nn.ModuleList([
            TransformerBlock(hidden, n_heads, kv_channels, ffn_hidden, n_experts, top_k)
            for _ in range(n_layers)
        ])
        self.final_ln = nn.LayerNorm(hidden)
        self.lm_head_weight = None  # tied to word_emb
        self.max_seq = max_seq
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.full((max_seq, max_seq), float("-inf")), diagonal=1),
            persistent=False,
        )

    def forward(self, input_ids, past_kv=None, use_cache=False, pos_offset=0):
        B, S = input_ids.shape
        positions = torch.arange(pos_offset, pos_offset + S, device=input_ids.device).unsqueeze(0)
        x = self.word_emb(input_ids) + self.pos_emb(positions)
        new_kv = []
        for i, layer in enumerate(self.layers):
            cache_i = past_kv[i] if past_kv is not None else None
            x, kv_out = layer(x, self.causal_mask, kv_cache=cache_i, use_cache=use_cache)
            new_kv.append(kv_out)
        x = self.final_ln(x)
        logits = F.linear(x, self.word_emb.weight)
        return logits, new_kv if use_cache else None


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_megatron_checkpoint(ckpt_dir: str, device: str = "cpu") -> GPTMoE:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = FileSystemReader(ckpt_dir)
    metadata = reader.read_metadata()

    state_dict = {}
    for key, meta in metadata.state_dict_metadata.items():
        if isinstance(meta, TensorStorageMetadata):
            state_dict[key] = torch.empty(meta.size, dtype=meta.properties.dtype)

    dcp.load(state_dict, storage_reader=reader, no_dist=True)

    # Infer architecture from tensor shapes
    wemb = state_dict["embedding.word_embeddings.weight"]
    pemb = state_dict["embedding.position_embeddings.weight"]
    vocab, hidden = wemb.shape
    max_seq = pemb.shape[0]
    qkv_w = state_dict["decoder.layers.self_attention.linear_qkv.weight"]
    n_layers = qkv_w.shape[0]
    qkv_dim = qkv_w.shape[1]
    router_w = state_dict["decoder.layers.mlp.router.weight"]
    n_experts = router_w.shape[1]
    fc1_w = state_dict["decoder.layers.mlp.experts.experts.linear_fc1.weight"]
    ffn_hidden = fc1_w.shape[2]
    n_heads = qkv_dim // (3 * (hidden // (qkv_dim // 3 // (hidden // hidden))))

    # QKV is [n_layers, 3*n_heads*kv_ch, hidden]; 2304 = 3*12*64
    kv_channels = 64
    n_heads = qkv_dim // (3 * kv_channels)

    print(f"Architecture: vocab={vocab} max_seq={max_seq} hidden={hidden} "
          f"layers={n_layers} heads={n_heads} kv_ch={kv_channels} "
          f"experts={n_experts} ffn_hidden={ffn_hidden}")

    model = GPTMoE(vocab, max_seq, hidden, n_layers, n_heads, kv_channels,
                   ffn_hidden, n_experts, top_k=2)

    # Map checkpoint tensors → model parameters
    with torch.no_grad():
        model.word_emb.weight.copy_(wemb.float())
        model.pos_emb.weight.copy_(pemb.float())
        model.final_ln.weight.copy_(state_dict["decoder.final_layernorm.weight"].float())
        model.final_ln.bias.copy_(state_dict["decoder.final_layernorm.bias"].float())

        for i in range(n_layers):
            layer = model.layers[i]
            layer.ln_qkv_weight.copy_(
                state_dict["decoder.layers.self_attention.linear_qkv.layer_norm_weight"][i].float())
            layer.ln_qkv_bias.copy_(
                state_dict["decoder.layers.self_attention.linear_qkv.layer_norm_bias"][i].float())
            layer.qkv.weight.copy_(
                state_dict["decoder.layers.self_attention.linear_qkv.weight"][i].float())
            layer.proj.weight.copy_(
                state_dict["decoder.layers.self_attention.linear_proj.weight"][i].float())
            layer.pre_mlp_ln.weight.copy_(
                state_dict["decoder.layers.pre_mlp_layernorm.weight"][i].float())
            layer.pre_mlp_ln.bias.copy_(
                state_dict["decoder.layers.pre_mlp_layernorm.bias"][i].float())
            layer.moe.router.weight.copy_(
                state_dict["decoder.layers.mlp.router.weight"][i].float())
            for e in range(n_experts):
                layer.moe.experts[e].fc1.weight.copy_(
                    state_dict["decoder.layers.mlp.experts.experts.linear_fc1.weight"][i, e].float())
                layer.moe.experts[e].fc2.weight.copy_(
                    state_dict["decoder.layers.mlp.experts.experts.linear_fc2.weight"][i, e].float())

    model.to(device)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {total:,} params on {device}")
    return model


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, temperature=0.85, top_k=80):
    device = next(model.parameters()).device
    ids = prompt_ids.clone().to(device)
    seq_len = ids.shape[1]

    logits, past_kv = model(ids, use_cache=True, pos_offset=0)
    logits = logits[:, -1, :]

    for step in range(max_new_tokens):
        if seq_len >= model.max_seq:
            break
        scaled = logits / temperature
        if top_k > 0:
            v, _ = scaled.topk(top_k)
            scaled[scaled < v[:, -1:]] = float("-inf")
        probs = F.softmax(scaled, dim=-1)
        next_id = torch.multinomial(probs, 1)
        ids = torch.cat([ids, next_id], dim=1)
        seq_len += 1

        logits, past_kv = model(next_id, past_kv=past_kv, use_cache=True,
                                pos_offset=seq_len - 1)
        logits = logits[:, -1, :]

        if (step + 1) % 100 == 0:
            print(f"    generated {step + 1}/{max_new_tokens} tokens", flush=True)

    return ids


# ---------------------------------------------------------------------------
# Token comparison
# ---------------------------------------------------------------------------

def compare_tokens(generated, ground_truth, n_codebooks=9):
    min_len = min(len(generated), len(ground_truth))
    gen = generated[:min_len]
    gt = ground_truth[:min_len]

    overall_match = (gen == gt).sum() / min_len
    print(f"\n  Token comparison ({min_len} tokens):")
    print(f"    Overall accuracy: {overall_match:.1%}")

    # Per-codebook accuracy
    n_frames = min_len // n_codebooks
    if n_frames > 0:
        gen_frames = gen[:n_frames * n_codebooks].reshape(n_frames, n_codebooks)
        gt_frames = gt[:n_frames * n_codebooks].reshape(n_frames, n_codebooks)
        for cb in range(n_codebooks):
            cb_gen = gen_frames[:, cb] % 1024
            cb_gt = gt_frames[:, cb] % 1024
            acc = (cb_gen == cb_gt).sum() / n_frames
            print(f"    Codebook {cb}: {acc:.1%}")


# ---------------------------------------------------------------------------
# Analysis 1: Self-perplexity
# ---------------------------------------------------------------------------

@torch.no_grad()
def self_perplexity(model, token_seq, label=""):
    device = next(model.parameters()).device
    ids = torch.tensor(token_seq, dtype=torch.long, device=device).unsqueeze(0)
    max_len = min(ids.shape[1], model.max_seq)
    ids = ids[:, :max_len]
    logits, _ = model(ids)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = ids[:, 1:].contiguous()
    loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                           shift_labels.view(-1))
    ppl = math.exp(loss.item())
    print(f"    {label:16s} loss={loss.item():.4f}  ppl={ppl:.1f}")
    return loss.item(), ppl


# ---------------------------------------------------------------------------
# Analysis 2: Token distribution comparison
# ---------------------------------------------------------------------------

def token_distribution_analysis(generated, ground_truth, n_codebooks=9, out_path=None):
    min_len = min(len(generated), len(ground_truth))
    gen = generated[:min_len]
    gt = ground_truth[:min_len]

    n_frames = min_len // n_codebooks
    if n_frames == 0:
        return
    gen_frames = gen[:n_frames * n_codebooks].reshape(n_frames, n_codebooks)
    gt_frames = gt[:n_frames * n_codebooks].reshape(n_frames, n_codebooks)

    print(f"\n  Token distribution analysis ({n_frames} frames):")

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.suptitle("Codebook value distributions: Generated vs Ground Truth", fontsize=13)

    kl_divs = []
    for cb in range(n_codebooks):
        ax = axes[cb // 3, cb % 3]
        gen_vals = gen_frames[:, cb] % 1024
        gt_vals = gt_frames[:, cb] % 1024

        bins = np.arange(0, 1025, 16)
        gen_hist, _ = np.histogram(gen_vals, bins=bins, density=True)
        gt_hist, _ = np.histogram(gt_vals, bins=bins, density=True)

        eps = 1e-10
        gen_p = gen_hist + eps
        gt_p = gt_hist + eps
        gen_p /= gen_p.sum()
        gt_p /= gt_p.sum()
        kl = float(np.sum(gen_p * np.log(gen_p / gt_p)))
        kl_divs.append(kl)

        bin_centers = (bins[:-1] + bins[1:]) / 2
        ax.bar(bin_centers, gt_hist, width=14, alpha=0.5, color="#257de0", label="Ground truth")
        ax.bar(bin_centers, gen_hist, width=14, alpha=0.5, color="#f47230", label="Generated")
        ax.set_title(f"CB {cb}  (KL={kl:.3f})")
        ax.set_xlabel("Token value (mod 1024)")
        if cb % 3 == 0:
            ax.set_ylabel("Density")
        if cb == 0:
            ax.legend(fontsize=8)

    plt.tight_layout()
    if out_path:
        fig.savefig(str(out_path), dpi=150)
        print(f"    Saved distribution plot → {Path(out_path).name}")
    plt.close(fig)

    mean_kl = np.mean(kl_divs)
    print(f"    Per-codebook KL divergence (gen||gt):")
    for cb, kl in enumerate(kl_divs):
        print(f"      CB {cb}: {kl:.4f}")
    print(f"    Mean KL: {mean_kl:.4f}")

    # Bigram repetition rate
    gen_bigrams = set(zip(gen[:-1].tolist(), gen[1:].tolist()))
    gt_bigrams = set(zip(gt[:-1].tolist(), gt[1:].tolist()))
    gen_unique_ratio = len(gen_bigrams) / max(len(gen) - 1, 1)
    gt_unique_ratio = len(gt_bigrams) / max(len(gt) - 1, 1)
    print(f"    Unique bigram ratio: gen={gen_unique_ratio:.3f}  gt={gt_unique_ratio:.3f}")
    if gen_unique_ratio < gt_unique_ratio * 0.5:
        print(f"    ⚠ Generated has much lower bigram diversity — possible repetition collapse")

    return kl_divs, mean_kl


# ---------------------------------------------------------------------------
# Analysis 3: Spectrogram comparison
# ---------------------------------------------------------------------------

def spectrogram_comparison(gen_audio, gt_audio, sr, out_path=None, prompt_seconds=0):
    from scipy.signal import spectrogram as scipy_spectrogram

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Mel-scale Spectrogram: Generated vs Ground Truth", fontsize=13)

    for ax, audio, label, color in [
        (axes[0], gt_audio, "Ground Truth", "#257de0"),
        (axes[1], gen_audio, "Generated", "#f47230"),
    ]:
        f, t, Sxx = scipy_spectrogram(audio, fs=sr, nperseg=2048, noverlap=1536)
        Sxx_db = 10 * np.log10(Sxx + 1e-10)

        im = ax.pcolormesh(t, f, Sxx_db, shading="gouraud", cmap="magma",
                           vmin=Sxx_db.max() - 80, vmax=Sxx_db.max())
        ax.set_ylabel("Frequency (Hz)")
        ax.set_ylim(0, min(sr / 2, 10000))
        ax.set_title(label, loc="left", fontsize=11, color=color, fontweight="bold")
        fig.colorbar(im, ax=ax, label="dB", pad=0.01)

        if prompt_seconds > 0:
            ax.axvline(x=prompt_seconds, color="white", linestyle="--",
                       linewidth=1, alpha=0.7)
            ax.text(prompt_seconds + 0.1, ax.get_ylim()[1] * 0.92,
                    "prompt | generated", color="white", fontsize=8, alpha=0.7)

    axes[1].set_xlabel("Time (s)")
    plt.tight_layout()
    if out_path:
        fig.savefig(str(out_path), dpi=150)
        print(f"    Saved spectrogram → {Path(out_path).name}")
    plt.close(fig)

    # Compute spectral centroid correlation
    _, _, Sxx_gen = scipy_spectrogram(gen_audio, fs=sr, nperseg=2048, noverlap=1536)
    _, _, Sxx_gt = scipy_spectrogram(gt_audio, fs=sr, nperseg=2048, noverlap=1536)
    freqs = np.arange(Sxx_gen.shape[0]) * sr / 2 / Sxx_gen.shape[0]

    centroid_gen = np.sum(freqs[:, None] * Sxx_gen, axis=0) / (np.sum(Sxx_gen, axis=0) + 1e-10)
    centroid_gt = np.sum(freqs[:, None] * Sxx_gt, axis=0) / (np.sum(Sxx_gt, axis=0) + 1e-10)

    min_t = min(len(centroid_gen), len(centroid_gt))
    if min_t > 2:
        corr = np.corrcoef(centroid_gen[:min_t], centroid_gt[:min_t])[0, 1]
        print(f"    Spectral centroid correlation: {corr:.3f}")
        print(f"    Mean centroid — gen: {np.mean(centroid_gen):.0f} Hz, gt: {np.mean(centroid_gt):.0f} Hz")

    # Energy distribution comparison
    gen_energy = np.sum(Sxx_gen, axis=1)
    gt_energy = np.sum(Sxx_gt, axis=1)
    gen_energy /= gen_energy.sum() + 1e-10
    gt_energy /= gt_energy.sum() + 1e-10
    energy_kl = float(np.sum((gen_energy + 1e-10) * np.log((gen_energy + 1e-10) / (gt_energy + 1e-10))))
    print(f"    Frequency energy KL divergence: {energy_kl:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate from Megatron GPT-MoE on CPU")
    parser.add_argument("--checkpoint",
                        default="/work/runs/oneepoch_moe32k_muon/best/iter_0009000")
    parser.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--prompt-seconds", type=float, default=4.0)
    parser.add_argument("--gen-seconds", type=float, default=8.0)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--doc-indices", type=str, default=None,
                        help="Comma-separated doc indices to use (default: random)")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="Suffix for output directory name")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_dir = Path(args.checkpoint)
    dirname = "generated_cpu" + (f"_{args.output_suffix}" if args.output_suffix else "")
    out_dir = Path(args.output_dir) if args.output_dir else ckpt_dir.parent.parent / dirname
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load model ----
    print(f"Loading checkpoint from {ckpt_dir}...")
    model = load_megatron_checkpoint(str(ckpt_dir), device=args.device)

    # ---- Load dataset ----
    print(f"\nLoading dataset from {args.data_prefix}...")
    from megatron.core.datasets.indexed_dataset import IndexedDataset
    ds = IndexedDataset(args.data_prefix)
    n_docs = len(ds)
    print(f"  {n_docs:,} documents")

    # ---- Load DAC tokenizer ----
    print("Loading DAC tokenizer...")
    from src.tokenizer.dac_tokenizer import DACTokenizer
    tokenizer = DACTokenizer(device="cpu", n_codebooks=N_CB)
    print(f"  DAC {tokenizer.sample_rate} Hz")

    # ---- Select documents ----
    prompt_tokens = int(round(args.prompt_seconds * INTERLEAVED_PER_SEC / N_CB)) * N_CB
    gen_tokens = int(round(args.gen_seconds * INTERLEAVED_PER_SEC / N_CB)) * N_CB
    min_doc_len = prompt_tokens + gen_tokens + N_CB

    if args.doc_indices:
        doc_ids = [int(x) for x in args.doc_indices.split(",")]
    else:
        candidates = []
        print(f"  Scanning for documents with >= {min_doc_len} tokens...")
        for i in range(min(n_docs, 10000)):
            doc_len = len(ds[i])
            if doc_len >= min_doc_len:
                candidates.append((i, doc_len))
        print(f"  {len(candidates)} qualifying documents (of first 10K)")
        if len(candidates) < args.n_samples:
            print("Not enough long documents! Try shorter prompt/gen.")
            return
        chosen = np.random.choice(len(candidates), size=args.n_samples, replace=False)
        doc_ids = [candidates[c][0] for c in chosen]

    print(f"\n{'='*60}")
    print(f"Prompt: {prompt_tokens} tokens ({args.prompt_seconds:.1f}s)")
    print(f"Generate: {gen_tokens} tokens ({args.gen_seconds:.1f}s)")
    print(f"Documents: {doc_ids}")
    print(f"Output: {out_dir}/")
    print(f"{'='*60}")

    # ---- Generate ----
    for idx, doc_id in enumerate(doc_ids):
        doc_tokens = np.array(ds[doc_id], dtype=np.int64)
        print(f"\n--- Sample {idx} (doc {doc_id}, {len(doc_tokens)} tokens, "
              f"{len(doc_tokens)/INTERLEAVED_PER_SEC:.1f}s) ---")

        prompt = doc_tokens[:prompt_tokens]
        ground_truth = doc_tokens[prompt_tokens:prompt_tokens + gen_tokens]

        prompt_t = torch.tensor(prompt, dtype=torch.long).unsqueeze(0)
        print(f"  Generating {gen_tokens} tokens on {args.device}...")
        output = generate(model, prompt_t, gen_tokens,
                          temperature=args.temperature, top_k=args.top_k)
        full_tokens = output[0].cpu().numpy()
        gen_out = full_tokens[prompt_tokens:]

        compare_tokens(gen_out, ground_truth, N_CB)

        # ---- Decode to WAV ----
        print("  Decoding audio...")
        sr = tokenizer.sample_rate

        prompt_audio = tokenizer.decode_tokens_to_audio(
            prompt.astype(np.int32), n_codebooks=N_CB, sep_token=SEP_TOKEN)
        gen_audio = tokenizer.decode_tokens_to_audio(
            full_tokens.astype(np.int32), n_codebooks=N_CB, sep_token=SEP_TOKEN)
        gt_audio = tokenizer.decode_tokens_to_audio(
            np.concatenate([prompt, ground_truth]).astype(np.int32),
            n_codebooks=N_CB, sep_token=SEP_TOKEN)

        stem = f"doc{doc_id:06d}"
        for name, audio in [("prompt", prompt_audio), ("generated", gen_audio), ("groundtruth", gt_audio)]:
            path = out_dir / f"{name}_{idx:02d}_{stem}.wav"
            sf.write(str(path), audio, sr)
            dur = len(audio) / sr
            print(f"    {name:12s} → {path.name} ({dur:.1f}s)")

        # ---- Analysis ----
        print("\n  Self-perplexity:")
        self_perplexity(model, full_tokens, label="generated")
        gt_full = np.concatenate([prompt, ground_truth])
        self_perplexity(model, gt_full, label="ground truth")

        token_distribution_analysis(
            gen_out, ground_truth, N_CB,
            out_path=out_dir / f"distributions_{idx:02d}_{stem}.png")

        print("\n  Spectrogram comparison:")
        spectrogram_comparison(
            gen_audio, gt_audio, sr,
            out_path=out_dir / f"spectrogram_{idx:02d}_{stem}.png",
            prompt_seconds=args.prompt_seconds)

    print(f"\nDone! Files in {out_dir}/")


if __name__ == "__main__":
    main()
