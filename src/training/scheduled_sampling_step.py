"""Scheduled-sampling forward step for the Megatron/Nemotron training track.

Direction 2 of docs/exposure_bias_experiments.md. A drop-in replacement for
Megatron-Bridge's ``gpt_step.forward_step`` that attacks exposure bias: during
training, with probability ``p`` it feeds the model its OWN predicted token
instead of the ground-truth token, so the model learns to recover from its own
mistakes (which is what free-running generation requires).

It uses the standard two-pass approximation (Mihaylova & Martins, "Scheduled
Sampling for Transformers", 2019) — no sequential rollout:

  1. Pass 1 (no_grad): teacher-forced forward -> logits; sample a token per
     position.
  2. Mix: build a new input where each position is, with prob ``p``, the model's
     own sampled token, else the ground-truth token (position 0 and non-loss
     positions always keep ground truth).
  3. Pass 2 (with grad): forward on the mixed input -> the usual next-token loss
     against the REAL targets. Only this pass is backpropagated.

Wire it in without editing the recipe or entrypoint::

    torchrun --nproc_per_node=1 scripts/train_megatron.py <config> \
        --forward-step src.training.scheduled_sampling_step:forward_step

Config via env vars (see docs/exposure_bias_experiments.md):
    SCHED_SAMP_START_P (0.0), SCHED_SAMP_END_P (0.15), SCHED_SAMP_RAMP_ITERS (1500),
    SCHED_SAMP_TEMP (1.0), SCHED_SAMP_FINE_FROM (-1), SCHED_SAMP_LOG_EVERY (200).

Direction 2b (block / multi-step rollout) is enabled by setting
``SCHED_SAMP_BLOCK_K`` > 0. Instead of replacing positions independently, each
activated iteration generates a *contiguous* run of K tokens autoregressively
from the model's OWN samples (each sampled token conditions on the previously
sampled ones), splices that drifted block into the input, and trains pass 2 to
predict the true continuation. This exposes the model to a SUSTAINED
self-generated context — the actual free-running failure mode — which the
single-step two-pass never does.

    SCHED_SAMP_BLOCK_K (0 = single-step mode; >0 = block rollout, e.g. 16-64),
    SCHED_SAMP_BLOCKS_PER_SEQ (1): number of rollout blocks spliced per sequence.
In block mode ``p`` is the per-iteration probability of activating a rollout
(so most iterations stay cheap teacher forcing); non-activated iters cost one
pass, activated iters cost ~K extra no_grad forwards.

At p==0 this is bit-identical to teacher forcing, so an early smoke run matches the
vanilla loss. Validated for the single-GPU / no-packing / no-CP / no-pipeline path
(how this model trained). This module imports nothing from the custom trainer.
"""

import logging
import os
from functools import partial
from typing import Iterable

import torch

logger = logging.getLogger(__name__)

# Reuse the vendored GPT-step machinery so batch fetching, loss construction and
# packed/CP handling stay identical to the stock path.
from megatron.bridge.training.gpt_step import (  # noqa: E402
    get_batch,
    _create_loss_function,
)
from megatron.core.utils import get_model_config  # noqa: E402


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class _Cfg:
    """Scheduled-sampling knobs, read once from the environment."""

    def __init__(self) -> None:
        self.start_p = _env_float("SCHED_SAMP_START_P", 0.0)
        self.end_p = _env_float("SCHED_SAMP_END_P", 0.15)
        self.ramp_iters = max(1, _env_int("SCHED_SAMP_RAMP_ITERS", 1500))
        self.temp = max(1e-4, _env_float("SCHED_SAMP_TEMP", 1.0))
        self.fine_from = _env_int("SCHED_SAMP_FINE_FROM", -1)
        self.log_every = max(1, _env_int("SCHED_SAMP_LOG_EVERY", 200))
        self.block_k = max(0, _env_int("SCHED_SAMP_BLOCK_K", 0))
        self.blocks_per_seq = max(1, _env_int("SCHED_SAMP_BLOCKS_PER_SEQ", 1))

    def p_at(self, step: int) -> float:
        frac = min(1.0, max(0.0, step / self.ramp_iters))
        return self.start_p + (self.end_p - self.start_p) * frac


_CFG = _Cfg()
_LOGGED_AT = -1


def _current_step(state) -> int:
    try:
        return int(state.train_state.step)
    except Exception:
        return 0


def _snapshot_aux_tracker():
    """Clone the MoE aux-loss logging tracker so pass 1's contribution can be
    discarded afterward (the real aux loss flows only from pass 2's graph).
    Returns an opaque token for _restore_aux_tracker, or None if unavailable."""
    try:
        from megatron.core.transformer.moe.moe_utils import get_moe_metrics_tracker

        metrics = get_moe_metrics_tracker().metrics
        return {name: entry.values.detach().clone() for name, entry in metrics.items()}
    except Exception:
        return None


def _restore_aux_tracker(snapshot) -> None:
    if snapshot is None:
        return
    try:
        from megatron.core.transformer.moe.moe_utils import get_moe_metrics_tracker

        for name, entry in get_moe_metrics_tracker().metrics.items():
            if name in snapshot:
                entry.values.copy_(snapshot[name])
            else:
                # Entry created during pass 1 only — zero its contribution.
                entry.values.zero_()
    except Exception:
        pass


def _as_bsv(logits: torch.Tensor, b: int, s: int) -> torch.Tensor:
    """Return logits as [b, s, vocab] regardless of the model's output orientation."""
    if logits.dim() != 3:
        raise ValueError(f"expected 3D logits, got shape {tuple(logits.shape)}")
    if logits.shape[0] == b and logits.shape[1] == s:
        return logits
    if logits.shape[0] == s and logits.shape[1] == b:
        return logits.transpose(0, 1).contiguous()
    # Fallback: assume vocab is the last dim and the first two are (b, s) already.
    return logits


def _sample_next(logits_bsv: torch.Tensor, temp: float) -> torch.Tensor:
    """Sample one token per position from [b, s, vocab] -> [b, s] int64.
    ``sampled[:, i]`` is the model's prediction for the token at position i+1."""
    b, s, v = logits_bsv.shape
    probs = torch.softmax(logits_bsv.float().reshape(-1, v) / temp, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1).reshape(b, s)
    return sampled.to(torch.int64)


def _build_mixed_tokens(tokens, loss_mask, sampled, p, fine_from):
    """Replace, with prob ``p``, each input token (pos>=1) by the model's own
    sampled prediction of it. Position 0 and non-loss positions keep ground truth.
    ``fine_from`` >= 0 restricts replacement to positions whose codebook index
    ((pos-1) % 9) is >= fine_from (targets fine-codebook drift)."""
    b, s = tokens.shape
    device = tokens.device
    mixed = tokens.clone()
    if s < 2 or p <= 0.0:
        return mixed

    # Candidate target positions j in [1, s-1]; the predictor for j is sampled[j-1].
    draw = (torch.rand(b, s - 1, device=device) < p)
    if loss_mask is not None:
        draw = draw & (loss_mask[:, 1:] > 0)
    if fine_from >= 0:
        # codebook index of position j (0-based), accounting for the leading SEP.
        pos = torch.arange(1, s, device=device)
        cb = ((pos - 1) % 9)
        draw = draw & (cb.unsqueeze(0) >= fine_from)

    mixed[:, 1:] = torch.where(draw, sampled[:, :-1], tokens[:, 1:])
    return mixed


def _pick_shared_start(s, k, loss_mask, device):
    """Pick ONE block start (shared across the batch) so the rollout costs exactly
    ``k`` forwards. The block occupies input positions [start, start+k) inside
    [1, s). With a ``loss_mask`` we retry a few times for a window fully inside the
    loss region of every sequence, falling back to a plain draw. Returns an int, or
    -1 if no valid window exists."""
    hi = s - k  # inclusive upper bound so start+k <= s
    if hi < 1:
        return -1
    for _ in range(8):
        start = int(torch.randint(1, hi + 1, (), device=device).item())
        if loss_mask is None:
            return start
        if bool((loss_mask[:, start : start + k] > 0).all().item()):
            return start
    return start  # best-effort; masked positions are skipped at splice time


def _rollout_block_tokens(model, forward_args, tokens, loss_mask, k, n_blocks, temp):
    """Autoregressively generate ``n_blocks`` contiguous blocks of ``k`` self-sampled
    tokens and splice them into a copy of ``tokens``. Within a block, each position j
    is filled from the model's sample at logits position j-1, conditioned on
    everything already placed (ground truth + previously generated block tokens) —
    i.e. a SUSTAINED self-generated drift, not independent single-step replacement.

    Each block uses ONE start shared across the batch, so cost is exactly k forwards
    per block (n_blocks*k total), bounded and predictable. Runs under no_grad;
    returns the mixed input [b, s]."""
    b, s = tokens.shape
    device = tokens.device
    mixed = tokens.clone()
    if s < 2 or k <= 0:
        return mixed

    args = dict(forward_args)
    for _ in range(n_blocks):
        start = _pick_shared_start(s, k, loss_mask, device)
        if start < 0:
            break
        for pos in range(start, min(start + k, s)):
            args["input_ids"] = mixed
            logits = model(labels=None, **args)
            logits_bsv = _as_bsv(logits, b, s)
            sampled_col = _sample_next(logits_bsv[:, pos - 1 : pos, :], temp)[:, 0]  # [b]
            if loss_mask is not None:
                keep = loss_mask[:, pos] > 0
                mixed[:, pos] = torch.where(keep, sampled_col, mixed[:, pos])
            else:
                mixed[:, pos] = sampled_col
            del logits, logits_bsv, sampled_col
    return mixed


def forward_step(
    state,
    data_iterator: Iterable,
    model,
    return_schedule_plan: bool = False,
) -> tuple[torch.Tensor, partial]:
    """Two-pass scheduled-sampling forward step. See module docstring."""
    global _LOGGED_AT

    if return_schedule_plan:
        raise NotImplementedError(
            "scheduled_sampling_step does not support return_schedule_plan "
            "(MoE-EP comm overlap). Disable overlap_moe_expert_parallel_comm."
        )

    config = get_model_config(model)
    use_mtp = (getattr(config, "mtp_num_layers", None) or 0) > 0
    from megatron.bridge.training.utils.pg_utils import get_pg_collection
    from megatron.bridge.training.utils.flop_utils import (
        get_model_chunk_vp_stage,
        accumulate_flops_metadata,
    )

    pg_collection = get_pg_collection(model)
    vp_stage = get_model_chunk_vp_stage(model)

    tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_metadata = get_batch(
        data_iterator, state.cfg, use_mtp, pg_collection=pg_collection, vp_stage=vp_stage
    )

    if packed_seq_metadata is not None and any(
        packed_seq_metadata.get(k) is not None
        for k in ("packed_seq_params", "cu_seqlens_q", "cu_seqlens")
    ):
        raise NotImplementedError(
            "scheduled_sampling_step is validated for unpacked batches only; "
            "the batch carries packed-sequence metadata."
        )

    # FLOPs accounting (best-effort; logging only — never break training on it).
    try:
        cp_size = pg_collection.cp.size()
        flops_tokens = tokens if tokens is not None else labels
        full_seq_len = flops_tokens.shape[1] * cp_size if flops_tokens is not None else None
        accumulate_flops_metadata(
            state,
            flops_tokens,
            vp_stage=vp_stage,
            config_seq_len=full_seq_len,
            context_parallel_size=cp_size,
        )
    except Exception as exc:  # pragma: no cover - diagnostics only
        logger.debug("scheduled_sampling: FLOPs accounting skipped: %s", exc)

    step = _current_step(state)
    p = _CFG.p_at(step)

    # Scheduled sampling applies to TRAINING only. During validation the model is
    # in eval() mode and we must report pure teacher-forced loss (correct ppl and
    # best-checkpoint selection), so force p=0 there.
    if not getattr(model, "training", True):
        p = 0.0

    block_mode = _CFG.block_k > 0
    # In block mode, p is the per-iteration probability of activating a rollout.
    activate_block = False
    if block_mode and p > 0.0 and getattr(model, "training", True):
        activate_block = bool(torch.rand((), device=tokens.device).item() < p)

    if p > 0.0 and step != _LOGGED_AT and step % _CFG.log_every == 0:
        _LOGGED_AT = step
        if block_mode:
            logger.info(
                "scheduled_sampling[block]: step=%d p=%.3f temp=%.2f K=%d blocks/seq=%d active=%s",
                step, p, _CFG.temp, _CFG.block_k, _CFG.blocks_per_seq, activate_block,
            )
        else:
            logger.info(
                "scheduled_sampling: step=%d p=%.3f temp=%.2f fine_from=%d",
                step, p, _CFG.temp, _CFG.fine_from,
            )

    forward_args = {
        "input_ids": tokens,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
    }

    do_mix = (
        tokens is not None and tokens.dim() == 2 and tokens.shape[1] >= 2
        and (activate_block if block_mode else p > 0.0)
    )
    if do_mix:
        # Pass 1: generate the model's own tokens (no graph, no aux-loss pollution).
        aux_snapshot = _snapshot_aux_tracker()
        with torch.no_grad():
            if block_mode:
                mixed = _rollout_block_tokens(
                    model, forward_args, tokens, loss_mask,
                    _CFG.block_k, _CFG.blocks_per_seq, _CFG.temp,
                )
            else:
                logits = model(labels=None, **forward_args)
                b, s = tokens.shape
                logits_bsv = _as_bsv(logits, b, s)
                sampled = _sample_next(logits_bsv, _CFG.temp)
                mixed = _build_mixed_tokens(tokens, loss_mask, sampled, p, _CFG.fine_from)
                del logits, logits_bsv, sampled
        _restore_aux_tracker(aux_snapshot)
        forward_args["input_ids"] = mixed

    # Pass 2 (with grad): loss against the REAL labels using the mixed input.
    output_tensor = model(labels=labels, loss_mask=loss_mask, **forward_args)

    loss_function = _create_loss_function(
        loss_mask,
        check_for_nan_in_loss=state.cfg.rerun_state_machine.check_for_nan_in_loss,
        check_for_spiky_loss=state.cfg.rerun_state_machine.check_for_spiky_loss,
    )
    return output_tensor, loss_function


__all__ = ["forward_step"]
