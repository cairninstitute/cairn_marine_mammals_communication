#!/usr/bin/env python3
"""Isolate whether the inference_context (KV-cache) attention path is causal.
Compares the LAST-token logits of a plain forward (ground truth, no inference_context)
against a prefill forward WITH a fresh StaticInferenceContext, under several configs.
"""
import argparse, sys
import numpy as np
import torch

sys.path.insert(0, "/work")
from scripts.eval_generate_megatron import build_real_model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    ap.add_argument("--doc", type=int, default=666)
    ap.add_argument("--prompt-len", type=int, default=64)
    args = ap.parse_args()

    model = build_real_model(args.config, args.checkpoint)
    from megatron.core.datasets.indexed_dataset import IndexedDataset
    ds = IndexedDataset(args.data_prefix)
    doc = np.array(ds[args.doc], dtype=np.int64)
    L = args.prompt_len
    ids = torch.tensor(doc[:L], dtype=torch.long, device="cuda").unsqueeze(0)
    pos = torch.arange(L, device="cuda").unsqueeze(0)

    cfg = model.config
    print(f"attention_backend={getattr(cfg,'attention_backend',None)} "
          f"flash_decode={getattr(cfg,'flash_decode',None)} "
          f"fp8={getattr(cfg,'fp8',None)}", flush=True)

    @torch.inference_mode()
    def plain():
        return model(ids, pos, None).float()[0, -1]

    gt = plain()

    from megatron.core.inference.contexts.static_context import StaticInferenceContext

    def prefill(with_mask, materialize_last):
        ctx = StaticInferenceContext(max_batch_size=1, max_sequence_length=L + 8)
        try:
            ctx.config.materialize_only_last_token_logits = materialize_last
        except Exception:
            pass
        mask = None
        if with_mask:
            mask = torch.tril(torch.ones(L, L, device="cuda", dtype=torch.bool)).view(1, 1, L, L)
            mask = ~mask  # Megatron convention: True = masked out
        with torch.inference_mode():
            out = model(ids, pos, mask, inference_context=ctx, runtime_gather_output=True).float()
        return out[0, -1]

    for with_mask in (False, True):
        for mat in (False, True):
            try:
                o = prefill(with_mask, mat)
                d = (o - gt).abs().max().item()
                same = int(o.argmax().item() == gt.argmax().item())
                print(f"prefill mask={with_mask} materialize_last={mat}: "
                      f"max|diff|={d:.4f} argmax_match={same} "
                      f"(gt_argmax={gt.argmax().item()} got={o.argmax().item()})", flush=True)
            except Exception as e:
                print(f"prefill mask={with_mask} materialize_last={mat}: ERROR {type(e).__name__}: {e}", flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
