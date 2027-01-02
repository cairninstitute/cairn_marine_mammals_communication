#!/usr/bin/env python3
"""Test whether building the model with flash_decode / flash backend makes the
inference_context (KV-cache) prefill causally correct."""
import argparse, sys
import numpy as np
import torch

sys.path.insert(0, "/work")


def build_with_overrides(config_path, checkpoint_dir, flash_decode, backend):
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
    if flash_decode:
        provider.flash_decode = True
    if backend is not None:
        provider.attention_backend = getattr(AttnBackend, backend)
    if hasattr(provider, "finalize"):
        provider.finalize()
    if getattr(provider, "kv_channels", None) is None:
        provider.kv_channels = provider.hidden_size // provider.num_attention_heads
    if getattr(provider, "num_query_groups", None) is None:
        provider.num_query_groups = provider.num_attention_heads
    provider.perform_initialization = False
    if getattr(provider, "init_method", None) is None:
        provider.init_method = lambda w: w
    if getattr(provider, "output_layer_init_method", None) is None:
        provider.output_layer_init_method = lambda w: w

    model = provider.provide(pre_process=True, post_process=True).cuda().eval()
    loaded = dist_checkpointing.load(model.sharded_state_dict(), checkpoint_dir)
    model.load_state_dict(loaded, strict=False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    ap.add_argument("--doc", type=int, default=666)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--flash-decode", action="store_true")
    ap.add_argument("--backend", default=None, help="flash|fused|unfused|local|auto")
    args = ap.parse_args()

    model = build_with_overrides(args.config, args.checkpoint, args.flash_decode, args.backend)
    cfg = model.config
    print(f"flash_decode={getattr(cfg,'flash_decode',None)} backend={getattr(cfg,'attention_backend',None)}", flush=True)

    from megatron.core.datasets.indexed_dataset import IndexedDataset
    ds = IndexedDataset(args.data_prefix)
    doc = np.array(ds[args.doc], dtype=np.int64)
    L = args.prompt_len
    ids = torch.tensor(doc[:L], dtype=torch.long, device="cuda").unsqueeze(0)
    pos = torch.arange(L, device="cuda").unsqueeze(0)

    with torch.inference_mode():
        gt = model(ids, pos, None).float()[0, -1]

    from megatron.core.inference.contexts.static_context import StaticInferenceContext
    ctx = StaticInferenceContext(max_batch_size=1, max_sequence_length=L + 8)
    with torch.inference_mode():
        out = model(ids, pos, None, inference_context=ctx, runtime_gather_output=True).float()[0, -1]

    d = (out - gt).abs().max().item()
    print(f"prefill vs plain: max|diff|={d:.4f} argmax_match={int(out.argmax().item()==gt.argmax().item())} "
          f"(gt={gt.argmax().item()} got={out.argmax().item()})", flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
