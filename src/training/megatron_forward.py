"""Compat shim to obtain Megatron-Bridge's GPT ``forward_step``.

Part of the opt-in Megatron/Nemotron track. In a clean Megatron-Bridge install
you can use ``megatron.bridge.training.gpt_step:forward_step`` directly (that is
``train_megatron.py``'s default). Some NGC containers ship an ``nvidia-modelopt``
whose version is skewed against the container's ``transformers``, which breaks
``megatron.bridge.training.post_training.distillation`` at import time — and
``gpt_step`` imports that module only for knowledge distillation, which this
track does not use.

This module stubs that distillation submodule (if it is not importable) so the
real ``gpt_step.forward_step`` loads, then re-exports it. Point the entrypoint at
it only when you hit that container skew:

    python scripts/train_megatron.py <config> \
        --forward-step src.training.megatron_forward:forward_step
"""

import importlib
import sys
import types


def _ensure_distillation_importable() -> None:
    mod = "megatron.bridge.training.post_training.distillation"
    try:
        importlib.import_module(mod)
    except Exception:
        # Distillation (modelopt) is unused here; install a minimal stub so
        # gpt_step's `from ...distillation import loss_func_kd` succeeds.
        stub = types.ModuleType(mod)
        stub.loss_func_kd = None
        sys.modules[mod] = stub


_ensure_distillation_importable()

from megatron.bridge.training.gpt_step import forward_step  # noqa: E402

__all__ = ["forward_step"]
