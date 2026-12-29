#!/usr/bin/env python3
"""⚠️ DEPRECATED / BUGGY — DO NOT USE FOR QUALITY CONCLUSIONS. ⚠️

Generate humpback audio from a Megatron-Bridge Nemotron-H (hybrid Mamba2 +
Attention + MoE) checkpoint on CPU by hand-rebuilding the architecture in pure
PyTorch (no Megatron dependency).

!!! This reconstruction has a forward-pass BUG. On 2026-12-29 it was shown to
    score real held-out data at ppl ~44,000 while the REAL Megatron model scores
    the same data at ~170 (matching training val 172). It also produced bogus
    "steady-state / horizontal-band" spectrograms that falsely suggested the best
    checkpoint (ppl 169.5) could not generate whale audio. In fact the real model
    generates genuine whale audio (bigram diversity 0.97–0.99 ≈ real data).

    USE `scripts/eval_generate_megatron.py` INSTEAD — it loads the actual trained
    model via the recipe + Megatron's dist-checkpoint loader, so the forward pass
    (Mamba2 scan, RoPE, gated RMSNorm, shared-expert MoE) matches training exactly.
    See docs/megatron_student_handoff.md (2026-12-29).

    This file is kept only as a record of the mistake; its outputs are not
    trustworthy. The bug is in the hand-rolled Mamba2/RoPE/MoE forward pass and was
    never isolated (superseded rather than fixed).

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
# Helpers
# ---------------------------------------------------------------------------

def rms_norm(x, weight, eps=1e-6):
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return x / rms * weight


def apply_rope(x, pos_offset, n_heads, kv_channels):
    """Apply rotary position embeddings. x: [B, S, n_heads*kv_ch]."""
    B, S, _ = x.shape
    x = x.view(B, S, n_heads, kv_channels)
    positions = torch.arange(pos_offset, pos_offset + S, device=x.device, dtype=x.dtype)
    dim = kv_channels
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) / dim))
    angles = positions.unsqueeze(1) * freqs.unsqueeze(0)  # [S, dim//2]
    cos_a = torch.cos(angles)  # [S, dim//2]
    sin_a = torch.sin(angles)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    cos_a = cos_a.unsqueeze(0).unsqueeze(2)  # [1, S, 1, dim//2]
    sin_a = sin_a.unsqueeze(0).unsqueeze(2)
    out1 = x1 * cos_a - x2 * sin_a
    out2 = x1 * sin_a + x2 * cos_a
    out = torch.stack([out1, out2], dim=-1).flatten(-2)
    return out.view(B, S, n_heads * kv_channels)


# ---------------------------------------------------------------------------
# Model layers
# ---------------------------------------------------------------------------

class Mamba2Layer(nn.Module):
    def __init__(self, hidden, n_heads, d_state, conv_kernel=4):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.d_head = hidden // n_heads
        self.d_state = d_state
        self.conv_kernel = conv_kernel

        self.ln_weight = nn.Parameter(torch.empty(hidden))
        self.W_x = nn.Linear(hidden, hidden, bias=False)
        self.W_z = nn.Linear(hidden, hidden, bias=False)
        self.W_B = nn.Linear(hidden, n_heads * d_state, bias=False)
        self.W_C = nn.Linear(hidden, n_heads * d_state, bias=False)
        self.W_dt = nn.Linear(hidden, n_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.empty(n_heads))
        self.A_log = nn.Parameter(torch.empty(n_heads))
        self.D = nn.Parameter(torch.empty(n_heads))

        self.conv_x_weight = nn.Parameter(torch.empty(hidden, 1, conv_kernel))
        self.conv_x_bias = nn.Parameter(torch.empty(hidden))
        self.conv_B_weight = nn.Parameter(torch.empty(n_heads * d_state, 1, conv_kernel))
        self.conv_B_bias = nn.Parameter(torch.empty(n_heads * d_state))
        self.conv_C_weight = nn.Parameter(torch.empty(n_heads * d_state, 1, conv_kernel))
        self.conv_C_bias = nn.Parameter(torch.empty(n_heads * d_state))

        self.norm_weight = nn.Parameter(torch.empty(hidden))
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, inp, ssm_state=None, conv_state=None, prefill=True):
        """
        inp: [B, S, H]
        ssm_state: [B, n_heads, d_head, d_state] or None
        conv_state: dict with keys 'x','B','C' each [B, channels, kernel-1] or None
        Returns: output [B, S, H], new_ssm_state, new_conv_state
        """
        B, S, H = inp.shape
        h = rms_norm(inp, self.ln_weight)

        x = self.W_x(h)   # [B, S, hidden]
        z = self.W_z(h)   # [B, S, hidden]
        Bv = self.W_B(h)  # [B, S, n_heads*d_state]
        Cv = self.W_C(h)  # [B, S, n_heads*d_state]
        dt = self.W_dt(h) + self.dt_bias  # [B, S, n_heads]

        # Causal conv1d
        x, conv_x = self._causal_conv(x, self.conv_x_weight, self.conv_x_bias,
                                       conv_state['x'] if conv_state else None)
        Bv, conv_B = self._causal_conv(Bv, self.conv_B_weight, self.conv_B_bias,
                                        conv_state['B'] if conv_state else None)
        Cv, conv_C = self._causal_conv(Cv, self.conv_C_weight, self.conv_C_bias,
                                        conv_state['C'] if conv_state else None)
        new_conv_state = {'x': conv_x, 'B': conv_B, 'C': conv_C}

        x = F.silu(x)
        dt = F.softplus(dt)  # [B, S, n_heads]

        # SSM scan
        A = -torch.exp(self.A_log)  # [n_heads]
        y, new_ssm_state = self._selective_scan(x, Bv, Cv, dt, A, ssm_state)

        # Skip connection: y += D * x (per head, broadcast over d_head)
        D_expanded = self.D.unsqueeze(-1).expand(-1, self.d_head).reshape(1, 1, H)
        y = y + D_expanded * x

        y = rms_norm(y, self.norm_weight) * F.silu(z)
        out = self.out_proj(y)
        return inp + out, new_ssm_state, new_conv_state

    def _causal_conv(self, x, weight, bias, past_buf):
        """Depthwise causal conv1d. x: [B, S, C], weight: [C, 1, K]."""
        B, S, C = x.shape
        K = self.conv_kernel

        if past_buf is not None:
            x_padded = torch.cat([past_buf.transpose(1, 2), x], dim=1)  # [B, past+S, C]
        else:
            x_padded = F.pad(x, (0, 0, K - 1, 0))  # [B, K-1+S, C]

        # Save last K-1 steps as new buffer
        new_buf = x_padded[:, -(K - 1):, :].transpose(1, 2).contiguous()  # [B, C, K-1]

        # Depthwise conv: groups=C
        x_conv = x_padded.transpose(1, 2)  # [B, C, padded_len]
        out = F.conv1d(x_conv, weight, bias, groups=C)  # [B, C, S]
        out = out.transpose(1, 2)  # [B, S, C]

        return out, new_buf

    def _selective_scan(self, x, Bv, Cv, dt, A, ssm_state):
        """
        x: [B, S, hidden], Bv/Cv: [B, S, n_heads*d_state], dt: [B, S, n_heads]
        A: [n_heads], ssm_state: [B, n_heads, d_head, d_state] or None
        """
        B, S, _ = x.shape
        nh, dh, ds = self.n_heads, self.d_head, self.d_state

        x = x.view(B, S, nh, dh)
        Bv = Bv.view(B, S, nh, ds)
        Cv = Cv.view(B, S, nh, ds)

        if ssm_state is None:
            state = torch.zeros(B, nh, dh, ds, device=x.device, dtype=x.dtype)
        else:
            state = ssm_state.clone()

        y = torch.zeros(B, S, nh, dh, device=x.device, dtype=x.dtype)

        for t in range(S):
            dt_t = dt[:, t, :]  # [B, nh]
            decay = torch.exp(A.unsqueeze(0) * dt_t)  # [B, nh]
            decay = decay.unsqueeze(-1).unsqueeze(-1)  # [B, nh, 1, 1]

            x_t = x[:, t, :, :]      # [B, nh, dh]
            B_t = Bv[:, t, :, :]     # [B, nh, ds]
            C_t = Cv[:, t, :, :]     # [B, nh, ds]

            # outer(dt*x, B): [B, nh, dh, ds]
            dtx = (dt_t.unsqueeze(-1) * x_t)  # [B, nh, dh]
            update = dtx.unsqueeze(-1) * B_t.unsqueeze(-2)  # [B, nh, dh, ds]

            state = decay * state + update
            y_t = torch.einsum('bnds,bns->bnd', state, C_t)  # [B, nh, dh]
            y[:, t] = y_t

        y = y.reshape(B, S, self.hidden)
        return y, state


class AttentionLayer(nn.Module):
    """GQA attention: more Q heads than KV heads."""
    def __init__(self, hidden, n_q_heads, n_kv_heads, head_dim):
        super().__init__()
        self.hidden = hidden
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_dim = n_q_heads * head_dim
        self.kv_dim = n_kv_heads * head_dim
        self.heads_per_group = n_q_heads // n_kv_heads

        self.ln_weight = nn.Parameter(torch.empty(hidden))
        self.qkv = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.q_dim, hidden, bias=False)

    def forward(self, x, pos_offset=0, kv_cache=None, use_cache=False):
        B, S, H = x.shape
        h = rms_norm(x, self.ln_weight)
        qkv_out = self.qkv(h)

        q_raw = qkv_out[..., :self.q_dim]
        k_raw = qkv_out[..., self.q_dim:self.q_dim + self.kv_dim]
        v_raw = qkv_out[..., self.q_dim + self.kv_dim:]

        q_raw = apply_rope(q_raw, pos_offset, self.n_q_heads, self.head_dim)
        k_raw = apply_rope(k_raw, pos_offset, self.n_kv_heads, self.head_dim)

        q = q_raw.view(B, S, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = k_raw.view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v_raw.view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v) if use_cache else None

        # Expand KV heads for GQA
        if self.heads_per_group > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.heads_per_group, -1, -1)
            k = k.reshape(B, self.n_q_heads, -1, self.head_dim)
            v = v.unsqueeze(2).expand(-1, -1, self.heads_per_group, -1, -1)
            v = v.reshape(B, self.n_q_heads, -1, self.head_dim)

        T = k.shape[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        attn = attn + mask[T - S:T, :T]
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, self.q_dim)
        return x + self.proj(out), new_cache


class MoEMLPLayer(nn.Module):
    def __init__(self, hidden, ffn_hidden, shared_ffn_hidden, n_experts, top_k=2):
        super().__init__()
        self.hidden = hidden
        self.n_experts = n_experts
        self.top_k = top_k
        self.ln_weight = nn.Parameter(torch.empty(hidden))
        self.router_weight = nn.Parameter(torch.empty(n_experts, hidden))
        self.router_bias = nn.Parameter(torch.empty(n_experts))

        self.expert_fc1 = nn.ParameterList([
            nn.Parameter(torch.empty(ffn_hidden, hidden)) for _ in range(n_experts)])
        self.expert_fc2 = nn.ParameterList([
            nn.Parameter(torch.empty(hidden, ffn_hidden)) for _ in range(n_experts)])

        self.shared_fc1 = nn.Linear(hidden, shared_ffn_hidden, bias=False)
        self.shared_fc2 = nn.Linear(shared_ffn_hidden, hidden, bias=False)

    def forward(self, x):
        B, S, H = x.shape
        h = rms_norm(x, self.ln_weight)
        h_flat = h.reshape(-1, H)

        # Route to top-k experts
        logits = F.linear(h_flat, self.router_weight, self.router_bias)
        weights, indices = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)

        expert_out = torch.zeros_like(h_flat)
        for k in range(self.top_k):
            expert_idx = indices[:, k]
            w = weights[:, k].unsqueeze(-1)
            for e_id in range(self.n_experts):
                mask = expert_idx == e_id
                if mask.any():
                    fc1_out = F.silu(F.linear(h_flat[mask], self.expert_fc1[e_id]))
                    fc2_out = F.linear(fc1_out, self.expert_fc2[e_id])
                    expert_out[mask] += w[mask] * fc2_out

        # Shared expert (always active)
        shared_out = self.shared_fc2(F.silu(self.shared_fc1(h_flat)))
        expert_out = expert_out + shared_out

        return x + expert_out.reshape(B, S, H)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class NemotronH(nn.Module):
    def __init__(self, vocab, max_seq, hidden, layer_types, n_ssm_heads, n_q_heads,
                 n_kv_heads, head_dim, d_state, ffn_hidden, shared_ffn_hidden,
                 n_experts, top_k):
        super().__init__()
        self.word_emb = nn.Embedding(vocab, hidden)
        self.output_weight = nn.Parameter(torch.empty(vocab, hidden))
        self.final_norm_weight = nn.Parameter(torch.empty(hidden))
        self.max_seq = max_seq
        self.hidden = hidden
        self.layer_types = layer_types

        self.layers = nn.ModuleList()
        for lt in layer_types:
            if lt == 'mamba':
                self.layers.append(Mamba2Layer(hidden, n_ssm_heads, d_state))
            elif lt == 'attention':
                self.layers.append(AttentionLayer(hidden, n_q_heads, n_kv_heads, head_dim))
            elif lt == 'moe_mlp':
                self.layers.append(MoEMLPLayer(hidden, ffn_hidden, shared_ffn_hidden,
                                               n_experts, top_k))

    def forward(self, input_ids, state=None, use_cache=False, pos_offset=0):
        """
        state: list of per-layer state dicts, or None.
          - mamba: {'ssm': tensor, 'conv': dict}
          - attention: {'kv': (k, v)} or None
          - moe_mlp: None
        """
        B, S = input_ids.shape
        x = self.word_emb(input_ids)

        new_state = []
        for i, (layer, lt) in enumerate(zip(self.layers, self.layer_types)):
            layer_state = state[i] if state is not None else None

            if lt == 'mamba':
                ssm_s = layer_state['ssm'] if layer_state else None
                conv_s = layer_state['conv'] if layer_state else None
                x, new_ssm, new_conv = layer(x, ssm_state=ssm_s, conv_state=conv_s)
                new_state.append({'ssm': new_ssm, 'conv': new_conv} if use_cache else None)

            elif lt == 'attention':
                kv_c = layer_state['kv'] if layer_state else None
                x, new_kv = layer(x, pos_offset=pos_offset, kv_cache=kv_c,
                                  use_cache=use_cache)
                new_state.append({'kv': new_kv} if use_cache else None)

            elif lt == 'moe_mlp':
                x = layer(x)
                new_state.append(None)

        x = rms_norm(x, self.final_norm_weight)
        logits = F.linear(x, self.output_weight)
        return logits, new_state if use_cache else None


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_nemotron_h_checkpoint(ckpt_dir: str, device: str = "cpu") -> NemotronH:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = FileSystemReader(ckpt_dir)
    metadata = reader.read_metadata()

    # Only load model weights (skip optimizer state)
    state_dict = {}
    for key, meta in metadata.state_dict_metadata.items():
        if isinstance(meta, TensorStorageMetadata):
            if key.startswith('chained_') or key.startswith('common'):
                continue
            state_dict[key] = torch.empty(meta.size, dtype=meta.properties.dtype)

    dcp.load(state_dict, storage_reader=reader, no_dist=True)

    # Determine layer types from checkpoint keys
    layer_indices = set()
    for key in state_dict:
        if key.startswith('decoder.layers.'):
            idx = int(key.split('.')[2])
            layer_indices.add(idx)

    n_layers = max(layer_indices) + 1
    layer_types = []
    for i in range(n_layers):
        prefix = f'decoder.layers.{i}.'
        keys = [k for k in state_dict if k.startswith(prefix)]
        if any('mixer' in k for k in keys):
            layer_types.append('mamba')
        elif any('self_attention' in k for k in keys):
            layer_types.append('attention')
        elif any('mlp' in k for k in keys):
            layer_types.append('moe_mlp')

    # Infer architecture
    wemb = state_dict['embedding.word_embeddings.weight']
    vocab, hidden = wemb.shape

    # Find first attention layer for head count
    first_attn = next(i for i, lt in enumerate(layer_types) if lt == 'attention')
    qkv_w = state_dict[f'decoder.layers.{first_attn}.self_attention.linear_qkv.weight']
    proj_w = state_dict[f'decoder.layers.{first_attn}.self_attention.linear_proj.weight']
    qkv_dim = qkv_w.shape[0]  # 768
    q_dim = proj_w.shape[1]   # 512 (= n_q_heads * head_dim)

    # Find first mamba layer for SSM params
    first_mamba = next(i for i, lt in enumerate(layer_types) if lt == 'mamba')
    B_w = state_dict[f'decoder.layers.{first_mamba}.mixer.in_proj.weight.B']
    A_log = state_dict[f'decoder.layers.{first_mamba}.mixer.A_log']
    n_ssm_heads = A_log.shape[0]  # 8
    d_state = B_w.shape[0] // n_ssm_heads  # 1024/8 = 128

    # GQA: qkv_dim = q_dim + 2*kv_dim, so kv_dim = (qkv_dim - q_dim) / 2
    kv_dim = (qkv_dim - q_dim) // 2  # (768 - 512) / 2 = 128
    # head_dim: infer from hidden / n_ssm_heads (SSM and attn share n_heads for head_dim)
    head_dim = hidden // n_ssm_heads  # 512 / 8 = 64
    n_q_heads = q_dim // head_dim   # 512 / 64 = 8
    n_kv_heads = kv_dim // head_dim  # 128 / 64 = 2

    # Find first MoE layer for expert params
    first_mlp = next(i for i, lt in enumerate(layer_types) if lt == 'moe_mlp')
    expert_fc1 = state_dict[f'decoder.layers.{first_mlp}.mlp.experts.experts.linear_fc1.weight']
    n_experts = expert_fc1.shape[0]  # 4
    ffn_hidden = expert_fc1.shape[1]  # 512
    shared_fc1 = state_dict[f'decoder.layers.{first_mlp}.mlp.shared_experts.linear_fc1.weight']
    shared_ffn_hidden = shared_fc1.shape[0]  # 3712

    mamba_count = sum(1 for lt in layer_types if lt == 'mamba')
    attn_count = sum(1 for lt in layer_types if lt == 'attention')
    mlp_count = sum(1 for lt in layer_types if lt == 'moe_mlp')

    print(f"Architecture: vocab={vocab} hidden={hidden} layers={n_layers} "
          f"(mamba={mamba_count} attn={attn_count} mlp={mlp_count})")
    print(f"  SSM: heads={n_ssm_heads} d_state={d_state}")
    print(f"  Attn: q_heads={n_q_heads} kv_heads={n_kv_heads} head_dim={head_dim} (GQA)")
    print(f"  MoE: {n_experts} experts (ffn={ffn_hidden}) + shared (ffn={shared_ffn_hidden})")

    model = NemotronH(vocab, 8192, hidden, layer_types, n_ssm_heads, n_q_heads,
                      n_kv_heads, head_dim, d_state, ffn_hidden, shared_ffn_hidden,
                      n_experts, top_k=2)

    # Load weights
    with torch.no_grad():
        model.word_emb.weight.copy_(wemb.float())
        model.output_weight.copy_(state_dict['output_layer.weight'].float())
        model.final_norm_weight.copy_(state_dict['decoder.final_norm.weight'].float())

        for i in range(n_layers):
            lt = layer_types[i]
            layer = model.layers[i]

            if lt == 'mamba':
                p = f'decoder.layers.{i}.mixer'
                layer.ln_weight.copy_(state_dict[f'{p}.in_proj.layer_norm_weight'].float())
                layer.W_x.weight.copy_(state_dict[f'{p}.in_proj.weight.x'].float())
                layer.W_z.weight.copy_(state_dict[f'{p}.in_proj.weight.z'].float())
                layer.W_B.weight.copy_(state_dict[f'{p}.in_proj.weight.B'].float())
                layer.W_C.weight.copy_(state_dict[f'{p}.in_proj.weight.C'].float())
                layer.W_dt.weight.copy_(state_dict[f'{p}.in_proj.weight.dt'].float())
                layer.dt_bias.copy_(state_dict[f'{p}.dt_bias'].float())
                layer.A_log.copy_(state_dict[f'{p}.A_log'].float())
                layer.D.copy_(state_dict[f'{p}.D'].float())
                layer.conv_x_weight.copy_(state_dict[f'{p}.conv1d.weight.x'].float())
                layer.conv_x_bias.copy_(state_dict[f'{p}.conv1d.bias.x'].float())
                layer.conv_B_weight.copy_(state_dict[f'{p}.conv1d.weight.B'].float())
                layer.conv_B_bias.copy_(state_dict[f'{p}.conv1d.bias.B'].float())
                layer.conv_C_weight.copy_(state_dict[f'{p}.conv1d.weight.C'].float())
                layer.conv_C_bias.copy_(state_dict[f'{p}.conv1d.bias.C'].float())
                layer.norm_weight.copy_(state_dict[f'{p}.norm.weight'].float())
                layer.out_proj.weight.copy_(state_dict[f'{p}.out_proj.weight'].float())

            elif lt == 'attention':
                p = f'decoder.layers.{i}.self_attention'
                layer.ln_weight.copy_(
                    state_dict[f'{p}.linear_qkv.layer_norm_weight'].float())
                layer.qkv.weight.copy_(state_dict[f'{p}.linear_qkv.weight'].float())
                layer.proj.weight.copy_(state_dict[f'{p}.linear_proj.weight'].float())

            elif lt == 'moe_mlp':
                p = f'decoder.layers.{i}'
                layer.ln_weight.copy_(
                    state_dict[f'{p}.pre_mlp_layernorm.weight'].float())
                layer.router_weight.copy_(
                    state_dict[f'{p}.mlp.router.weight'].float())
                layer.router_bias.copy_(
                    state_dict[f'{p}.mlp.router.expert_bias'].float())
                for e in range(n_experts):
                    layer.expert_fc1[e].copy_(
                        state_dict[f'{p}.mlp.experts.experts.linear_fc1.weight'][e].float())
                    layer.expert_fc2[e].copy_(
                        state_dict[f'{p}.mlp.experts.experts.linear_fc2.weight'][e].float())
                layer.shared_fc1.weight.copy_(
                    state_dict[f'{p}.mlp.shared_experts.linear_fc1.weight'].float())
                layer.shared_fc2.weight.copy_(
                    state_dict[f'{p}.mlp.shared_experts.linear_fc2.weight'].float())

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

    logits, state = model(ids, use_cache=True, pos_offset=0)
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

        logits, state = model(next_id, state=state, use_cache=True,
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
    fig.suptitle("Mel-scale Spectrogram: Generated vs Ground Truth (Nemotron-H)", fontsize=13)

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
    parser = argparse.ArgumentParser(description="Generate from Nemotron-H on CPU")
    parser.add_argument("--checkpoint",
                        default="/work/runs/oneepoch_hybrid_muon_8k/best/iter_0024000")
    parser.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--prompt-seconds", type=float, default=2.0)
    parser.add_argument("--gen-seconds", type=float, default=2.0)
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
    model = load_nemotron_h_checkpoint(str(ckpt_dir), device=args.device)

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
