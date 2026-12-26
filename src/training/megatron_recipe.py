"""Build a Megatron-Bridge ConfigContainer from a Project DoLittle YAML config.

Part of the opt-in Megatron/Nemotron training track
(docs/rfcs/megatron-nemotron-track-rfc.md). This module is deliberately isolated
from the custom model and trainer: it is only imported by
scripts/train_megatron.py and never by scripts/train.py or src/training/trainer.py.

It maps a YAML config (see configs/megatron/*.yaml) onto Megatron-Bridge objects:
one of three backbones (``nemotron_dense``, ``gpt_moe``, ``nemotron_h_nano``),
a parallelism layout (TP/PP/CP/EP), and a precision recipe (bf16 / fp8 / nvfp4).

API-version note: validated against megatron-bridge 0.7.1 (NGC pytorch:25.09,
Transformer Engine 2.7) on 2026-12-02. Confirmed there: GPTModelProvider lives at
``megatron.bridge.models``; the GPT pretraining dataset config is
``GPTDatasetConfig``; precision recipes resolve through
``megatron.bridge.training.mixed_precision.MIXED_PRECISION_RECIPES``; ``pretrain``
is at ``megatron.bridge.training.pretrain``. All Megatron-Bridge imports are kept
lazy so this module imports and unit-tests (parsing, dispatch) without the
framework present.
"""

from __future__ import annotations

from typing import Any


# Friendly precision name -> Megatron-Bridge named mixed-precision recipe.
# Hopper (H100) supports bf16 and fp8; nvfp4 requires Blackwell (see RFC).
_PRECISION_RECIPES = {
    "bf16": "bf16_mixed",
    "fp8": "bf16_with_fp8_current_scaling_mixed",
    "nvfp4": "bf16_with_nvfp4_mixed",
}

_BACKBONES = ("nemotron_dense", "gpt_moe", "nemotron_h_nano")


def _resolve_precision(precision: dict | None):
    """Return a Megatron-Bridge ``MixedPrecisionConfig`` for the requested mode.

    Accepts a friendly name (bf16/fp8/nvfp4) via ``precision.mode`` or a raw
    Megatron-Bridge recipe name via ``precision.recipe``. Resolves through
    ``MIXED_PRECISION_RECIPES`` (validated against megatron-bridge 0.7.1).

    ``precision.overrides`` (a dict) is applied as attribute overrides on the
    resulting MixedPrecisionConfig. Example — disable NVFP4's Random Hadamard
    Transform (needed in some TE builds where the columnwise-RHT path lacks an
    RHT matrix): ``overrides: {fp4_recipe_attrs: {disable_rht: true}}``.
    """
    from megatron.bridge.training.mixed_precision import MIXED_PRECISION_RECIPES

    precision = precision or {}
    if precision.get("recipe"):
        name = precision["recipe"]
    else:
        mode = precision.get("mode", "bf16")
        if mode not in _PRECISION_RECIPES:
            raise ValueError(
                f"Unknown precision.mode {mode!r}; expected one of {sorted(_PRECISION_RECIPES)} "
                f"or set precision.recipe to a Megatron-Bridge recipe name directly."
            )
        name = _PRECISION_RECIPES[mode]

    recipe = MIXED_PRECISION_RECIPES[name]
    mp = recipe() if callable(recipe) else recipe
    for key, val in (precision.get("overrides") or {}).items():
        setattr(mp, key, val)
    return mp


def _parallelism_kwargs(cfg: dict) -> dict:
    """Extract TP/PP/CP/EP from the ``parallelism`` section (defaults = 1)."""
    p = cfg.get("parallelism", {}) or {}
    return dict(
        tensor_model_parallel_size=p.get("tensor_model_parallel_size", 1),
        pipeline_model_parallel_size=p.get("pipeline_model_parallel_size", 1),
        context_parallel_size=p.get("context_parallel_size", 1),
        expert_model_parallel_size=p.get("expert_model_parallel_size", 1),
    )


def _gpt_model_provider(cfg: dict, moe: bool):
    """Build a GPTModelProvider for the dense or MoE backbone."""
    from megatron.bridge.models import GPTModelProvider

    m = cfg["model"]
    kwargs: dict[str, Any] = dict(
        num_layers=m["num_layers"],
        hidden_size=m["hidden_size"],
        num_attention_heads=m["num_attention_heads"],
        seq_length=m["seq_length"],
        vocab_size=m["vocab_size"],
        **_parallelism_kwargs(cfg),
    )
    if "ffn_hidden_size" in m:
        kwargs["ffn_hidden_size"] = m["ffn_hidden_size"]
    if moe:
        # Megatron-Core MoE fields (mirrors the custom model's expert routing).
        kwargs.update(
            num_moe_experts=m["num_moe_experts"],
            moe_router_topk=m.get("moe_router_topk", 2),
            # Load-balancing aux loss. Megatron-Core defaults this to 0.0, which
            # leaves the router unregularized and lets expert routing drift /
            # collapse over a long run (seen as a slow train-loss rise with no
            # instability signature). A small coeff keeps experts balanced.
            moe_aux_loss_coeff=m.get("moe_aux_loss_coeff", 1e-2),
        )
        if "moe_ffn_hidden_size" in m:
            kwargs["moe_ffn_hidden_size"] = m["moe_ffn_hidden_size"]
    # Any remaining model.* key is passed through verbatim, so configs can set
    # e.g. activation recompute (recompute_granularity/method/num_layers) needed
    # to fit long context, or other TransformerConfig fields, without code edits.
    _consumed = set(kwargs) | {"recipe"}
    for attr, val in m.items():
        if attr not in _consumed:
            kwargs[attr] = val
    return GPTModelProvider(**kwargs)


def _nemotron_h_container(cfg: dict):
    """Build a ConfigContainer from a Nemotron-H (hybrid Mamba) preset recipe.

    The nemotronh recipes are hardware/size *presets* (e.g.
    ``nemotron_3_nano_pretrain_config``) that return a fully-built ConfigContainer
    and take no required args — they do NOT accept parallelism kwargs. So we call
    the chosen preset, then apply our vocab/context/parallelism as attribute
    overrides. Pick the preset via ``model.recipe`` in the YAML; default to the
    base Nano. The hybrid Mamba layers additionally require the mamba-ssm /
    causal-conv1d / fast-hadamard-transform CUDA kernels to build at provide()/
    pretrain() time (see docs/megatron_training.md).
    """
    from megatron.bridge.recipes import nemotronh as _nh

    candidates = [
        name for name in dir(_nh)
        if name.endswith("pretrain_config") and callable(getattr(_nh, name))
    ]
    if not candidates:
        raise RuntimeError(
            "No *pretrain_config helper found in megatron.bridge.recipes.nemotronh; "
            "check the installed Megatron-Bridge version."
        )

    requested = (cfg.get("model") or {}).get("recipe") or cfg.get("recipe")
    if requested:
        if requested not in candidates:
            raise ValueError(
                f"recipe {requested!r} not in megatron.bridge.recipes.nemotronh; "
                f"available: {sorted(candidates)}"
            )
        name = requested
    else:
        # Prefer the base Nano preset; else any 'nano'; else the first available.
        name = next((c for c in candidates if c == "nemotron_3_nano_pretrain_config"),
                    next((c for c in candidates if "nano" in c), candidates[0]))

    container = getattr(_nh, name)()  # preset -> ConfigContainer, no required args

    # Apply what the preset can't know about, as attribute overrides. Besides
    # vocab/seq, any other model.* key is applied verbatim onto the provider, so
    # the cluster-scale Nano preset can be shrunk to fit smaller setups (e.g.
    # narrow hidden_size / fewer num_moe_experts) for single-GPU testing. Note:
    # changing num_layers also requires a matching hybrid_layer_pattern.
    m = cfg["model"]
    for attr, val in m.items():
        if attr == "recipe":
            continue
        setattr(container.model, attr, val)
    for attr, val in _parallelism_kwargs(cfg).items():
        setattr(container.model, attr, val)
    return container


def build_config(cfg: dict):
    """Build and return a Megatron-Bridge ConfigContainer from a parsed YAML dict."""
    backbone = cfg.get("backbone")
    if backbone not in _BACKBONES:
        raise ValueError(f"backbone must be one of {_BACKBONES}, got {backbone!r}")

    from megatron.bridge.training.config import (
        CheckpointConfig,
        ConfigContainer,
        DistributedInitConfig,
        GPTDatasetConfig,
        LoggerConfig,
        OptimizerConfig,
        SchedulerConfig,
        TokenizerConfig,
        TrainingConfig,
    )

    t = cfg.get("training", {})
    data_path = cfg["data"]["data_path"]
    seq_len = cfg["model"]["seq_length"]
    output_dir = cfg.get("output", {}).get("dir", f"runs/megatron_{backbone}")

    def _dataset():
        # Single exported prefix -> blend with weight 1.0. The flattened whale
        # tokens carry their own SEP/gap boundaries, so a NullTokenizer sized to
        # the vocab supplies the eod id GPTDataset needs (no text tokenizer).
        # NOTE: the tokenizer wiring below is the one part not yet validated end
        # to end against pretrain(); see docs/megatron_training.md.
        return GPTDatasetConfig(
            random_seed=cfg.get("training", {}).get("seed", 1234),
            sequence_length=seq_len,
            seq_length=seq_len,
            dataloader_type=cfg["data"].get("dataloader_type", "single"),
            blend=([data_path], [1.0]),
            split=cfg["data"].get("split", "99,1,0"),
            # GPTDataset packing flags: our flattened stream carries its own
            # SEP/gap boundaries, so we don't reset position/attention per doc.
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        )

    def _tokenizer():
        return TokenizerConfig(
            tokenizer_type="NullTokenizer",
            vocab_size=cfg["model"]["vocab_size"],
        )

    train_cfg = TrainingConfig(
        train_iters=t.get("train_iters", 10000),
        micro_batch_size=t.get("micro_batch_size", 1),
        global_batch_size=t.get("global_batch_size", 32),
        eval_interval=t.get("eval_interval", 2000),
    )

    def _checkpoint():
        # Periodic dist-checkpoints so long runs are resumable. most_recent_k
        # bounds how many iter_* dirs are kept (-1 = keep all). The best-by-val
        # checkpoint is preserved separately by scripts/megatron_keep_best.py,
        # so a small most_recent_k here is safe.
        #
        # Optional resume/warmstart via a `resume:` config section:
        #   resume.finetune: true + resume.pretrained_checkpoint: <dir> loads
        #   model weights only (fresh optimizer, scheduler and iteration=0) so a
        #   changed lr/gbs regime actually takes effect and the old optimizer
        #   momentum is not inherited. resume.load (+ load_optim) is a plain
        #   resume that restores optimizer/schedule/iteration instead.
        r = cfg.get("resume") or {}
        kwargs = dict(
            save=output_dir,
            save_interval=t.get("save_interval", 1000),
            most_recent_k=t.get("most_recent_k", -1),
        )
        if r.get("finetune"):
            kwargs["finetune"] = True
        if r.get("pretrained_checkpoint"):
            kwargs["pretrained_checkpoint"] = r["pretrained_checkpoint"]
        if r.get("load"):
            kwargs["load"] = r["load"]
        if "load_optim" in r:
            kwargs["load_optim"] = bool(r["load_optim"])
        return CheckpointConfig(**kwargs)

    lr = float(t.get("lr", 3e-4))
    min_lr = float(t.get("min_lr", lr * 0.1))
    wd = float(t.get("weight_decay", 0.1))
    warmup = int(t.get("warmup_iters", max(1, t.get("train_iters", 10000) // 100)))

    def _optimizer():
        opt = str(t.get("optimizer", "adam")).lower()
        kw = dict(
            optimizer=opt, lr=lr, min_lr=min_lr, weight_decay=wd,
            adam_beta1=0.9, adam_beta2=0.95, bf16=True,
            use_distributed_optimizer=t.get("use_distributed_optimizer", True),
        )
        if opt == "muon" and "muon_momentum" in t:
            kw["muon_momentum"] = float(t["muon_momentum"])
        return OptimizerConfig(**kw)

    def _scheduler():
        return SchedulerConfig(
            lr_decay_style="cosine",
            lr_decay_iters=t.get("train_iters", 10000),
            lr_warmup_iters=warmup,
            start_weight_decay=wd, end_weight_decay=wd,
            weight_decay_incr_style="constant",
        )

    if backbone == "nemotron_h_nano":
        container = _nemotron_h_container(cfg)
        container.dataset = _dataset()
        container.tokenizer = _tokenizer()
        container.train = train_cfg
        container.checkpoint = _checkpoint()
        container.mixed_precision = _resolve_precision(cfg.get("precision"))
        # The recipe preset ships its own optimizer+scheduler (incl. its own LR).
        # Make the YAML authoritative over optimizer AND LR/schedule, overriding the
        # preset's values IN PLACE (keeping its other tuned optimizer fields). Each
        # knob is applied only when explicitly set in the config, so a YAML that omits
        # it keeps the recipe default. Without this, training.lr was silently ignored
        # on the hybrid path and runs used the preset LR (~1.6e-3, not the configured
        # value) — the same mechanism that would swallow optimizer: muon.
        if t.get("optimizer"):
            container.optimizer.optimizer = str(t["optimizer"]).lower()
            if container.optimizer.optimizer == "muon" and "muon_momentum" in t:
                container.optimizer.muon_momentum = float(t["muon_momentum"])
        if "lr" in t:
            container.optimizer.lr = lr
        if "min_lr" in t:
            container.optimizer.min_lr = min_lr
        if "weight_decay" in t:
            container.optimizer.weight_decay = wd
        # Schedule shape: apply when the config expresses intent to control it.
        if any(k in t for k in ("lr", "warmup_iters", "train_iters", "lr_decay_style")):
            container.scheduler.lr_decay_style = t.get("lr_decay_style", "cosine")
            container.scheduler.lr_decay_iters = int(t.get("train_iters", container.scheduler.lr_decay_iters))
            container.scheduler.lr_warmup_iters = warmup
        _apply_cuda_graph_requirements(container)
        return container

    moe = backbone == "gpt_moe"
    model_provider = _gpt_model_provider(cfg, moe=moe)

    container = ConfigContainer(
        model=model_provider,
        train=train_cfg,
        dataset=_dataset(),
        optimizer=_optimizer(),
        scheduler=_scheduler(),
        logger=LoggerConfig(log_interval=t.get("log_interval", 10)),
        tokenizer=_tokenizer(),
        checkpoint=_checkpoint(),
        dist=DistributedInitConfig(),
        mixed_precision=_resolve_precision(cfg.get("precision")),
    )
    _apply_cuda_graph_requirements(container)
    return container


def _apply_cuda_graph_requirements(container) -> None:
    """Satisfy full-iteration CUDA-graph prerequisites that live outside model config.

    ``cuda_graph_impl='full_iteration'`` (needed to use full activation recompute on
    the hybrid for long context) requires NaN-in-loss checking to be off. Set it so
    the single ``model.cuda_graph_impl`` knob is sufficient from a config.
    """
    if getattr(container.model, "cuda_graph_impl", "none") != "full_iteration":
        return
    rerun = getattr(container, "rerun_state_machine", None)
    if rerun is not None and hasattr(rerun, "check_for_nan_in_loss"):
        rerun.check_for_nan_in_loss = False
