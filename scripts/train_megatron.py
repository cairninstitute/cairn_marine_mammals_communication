#!/usr/bin/env python3
"""Entrypoint for the Megatron/Nemotron training track.

Mirrors scripts/train.py's CLI shape but drives Megatron-Bridge instead of the
custom trainer. Run inside the supported NeMo container (nvcr.io/nvidia/nemo:26.10;
see docs/megatron_training.md) under torchrun — even a single process, because
Megatron-Bridge's pretrain() requires torch.distributed to be initialized. For
multi-node, use scripts/launch_slurm.sh.

    # single GPU (smoke test) — torchrun, not plain python
    torchrun --nproc_per_node=1 scripts/train_megatron.py configs/megatron/nemotron_dense_small.yaml

    # one node, 8 GPUs
    torchrun --nproc_per_node=8 scripts/train_megatron.py \
        configs/megatron/gpt_moe_large.yaml

This script never imports the custom model, trainer, or the DDP helpers in
src/training/distributed.py; the two training tracks stay fully separate.
"""

import argparse
import importlib

import yaml

from src.training.megatron_recipe import build_config

# Plausible locations for the default GPT forward step across Megatron-Bridge
# versions. The RFC's verification plan includes confirming this against the
# installed version; --forward-step lets you override without editing code.
_FORWARD_STEP_CANDIDATES = (
    "megatron.bridge.training.gpt_step:forward_step",
    "megatron.bridge.training.forward_step:forward_step",
    "megatron.bridge.recipes.utils.forward_step:forward_step",
)


def _resolve_forward_step(override: str | None):
    paths = [override] if override else list(_FORWARD_STEP_CANDIDATES)
    errors = []
    for path in paths:
        module_name, _, attr = path.partition(":")
        try:
            module = importlib.import_module(module_name)
            return getattr(module, attr)
        except (ImportError, AttributeError) as exc:
            errors.append(f"  {path}: {exc}")
    raise ImportError(
        "Could not resolve a Megatron-Bridge forward_step function. Tried:\n"
        + "\n".join(errors)
        + "\nPass --forward-step module.path:function for your installed version."
    )


def main():
    parser = argparse.ArgumentParser(description="Train a Megatron/Nemotron backbone on whale tokens")
    parser.add_argument("config", type=str, help="Path to a configs/megatron/*.yaml file")
    parser.add_argument(
        "--forward-step",
        type=str,
        default=None,
        help="Override the forward-step function as module.path:function",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"Config: {args.config}")
    print(f"Backbone: {cfg.get('backbone')}  scale: {cfg.get('scale')}")

    container = build_config(cfg)
    forward_step = _resolve_forward_step(args.forward_step)

    if (cfg.get("precision") or {}).get("disable_rht"):
        _disable_nvfp4_rht()

    # Validated location in megatron-bridge 0.7.1.
    from megatron.bridge.training.pretrain import pretrain

    pretrain(container, forward_step)


def _disable_nvfp4_rht():
    """Opt-in NVFP4 workaround for consumer Blackwell (SM120/121) on TE < 2.22.

    TE's columnwise Random Hadamard Transform path drops the RHT matrix on
    SM120/121 (TE #3325 regression, fixed in #3669 / TE >= 2.22), aborting NVFP4
    training with `rht_matrix != nullptr`. Megatron-Core hardcodes
    `NVFP4BlockScaling()`, so RHT cannot be disabled from config — subclass it to
    default `disable_rht=True` (the path TE 2.22 prescribes for SM12x anyway).
    Enabled by `precision.disable_rht: true`. No-op / unneeded on datacenter
    Blackwell (SM100) and on TE >= 2.22. See docs/megatron_training.md.
    """
    import transformer_engine.common.recipe as _r

    orig = _r.NVFP4BlockScaling
    if getattr(orig, "_dolittle_rht_disabled", False):
        return

    class _NVFP4NoRHT(orig):
        _dolittle_rht_disabled = True

        def __init__(self, *a, **k):
            k.setdefault("disable_rht", True)
            super().__init__(*a, **k)

    # Masquerade as the original so checkpoint pickling resolves it: pickle looks
    # up __module__.__qualname__, and we replace that attribute below to point here.
    _NVFP4NoRHT.__name__ = orig.__name__
    _NVFP4NoRHT.__qualname__ = getattr(orig, "__qualname__", orig.__name__)
    _NVFP4NoRHT.__module__ = orig.__module__
    _r.NVFP4BlockScaling = _NVFP4NoRHT
    print("NVFP4: disable_rht=True (SM120/121 + TE<2.22 workaround)")


if __name__ == "__main__":
    main()
