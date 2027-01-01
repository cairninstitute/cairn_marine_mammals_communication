#!/usr/bin/env python3
"""Teacher-forced KV-cache correctness check (no compounding).
Feeds identical ground-truth tokens through (a) the plain full forward and
(b) prefill + single-token decode with a StaticInferenceContext, and compares
the per-position next-token logits. Isolates whether the DECODE path is correct,
independent of sampling divergence. Uses attention_backend=flash."""
import argparse, sys
import numpy as np
import torch

sys.path.insert(0, "/work")
from analysis._kvcache_flashdecode import build_with_overrides
from megatron.core.inference.contexts.static_context import StaticInferenceContext
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    ap.add_argument("--doc", type=int, default=666)
    ap.add_argument("--prompt-len", type=int, default=300)
    ap.add_argument("--n-steps", type=int, default=64)
    ap.add_argument("--backend", default="flash")
    args = ap.parse_args()

    model = build_with_overrides(args.config, args.checkpoint, flash_decode=False, backend=args.backend)
    print(f"backend={model.config.attention_backend}", flush=True)

    from megatron.core.datasets.indexed_dataset import IndexedDataset
    ds = IndexedDataset(args.data_prefix)
    doc = np.array(ds[args.doc], dtype=np.int64)
    P = args.prompt_len
    N = args.n_steps
    L = P + N
    full = torch.tensor(doc[:L], dtype=torch.long, device="cuda").unsqueeze(0)
    pos = torch.arange(L, device="cuda").unsqueeze(0)

    # Ground truth: plain forward over the whole sequence.
    with torch.inference_mode():
        gt_logits = model(full, pos, None).float()[0]  # [L, vocab]

    # Cached: prefill [0:P], then decode GT tokens one at a time.
    ctx = StaticInferenceContext(max_batch_size=1, max_sequence_length=L + 4)
    wrapper = GPTInferenceWrapper(model, ctx)
    wrapper.prep_model_for_inference()

    diffs = []
    arg_match = []
    with torch.inference_mode():
        # prefill
        inp = {"tokens": full[:, :P], "position_ids": pos[:, :P], "attention_mask": None}
        out = wrapper.run_one_forward_step(inp).float()  # increments offset by P
        last = out[0, -1]  # predicts position P
        diffs.append((last - gt_logits[P - 1]).abs().max().item())
        arg_match.append(int(last.argmax().item() == gt_logits[P - 1].argmax().item()))
        ctx.enable_decode_mode()
        # decode: feed GT token at each position P..L-2, predict next
        for i in range(P, L - 1):
            inp = {"tokens": full[:, i:i + 1], "position_ids": pos[:, i:i + 1], "attention_mask": None}
            out = wrapper.run_one_forward_step(inp).float()
            last = out[0, -1]  # predicts position i+1
            diffs.append((last - gt_logits[i]).abs().max().item())
            arg_match.append(int(last.argmax().item() == gt_logits[i].argmax().item()))

    diffs = np.array(diffs)
    print(f"\nTEACHER-FORCED cache vs plain ({len(diffs)} positions, P={P}):", flush=True)
    print(f"  max|diff| over all positions: {diffs.max():.5f}", flush=True)
    print(f"  mean|diff|: {diffs.mean():.5f}", flush=True)
    print(f"  argmax match: {sum(arg_match)}/{len(arg_match)}", flush=True)
    print(f"  per-step max|diff| first 10: {[f'{d:.4f}' for d in diffs[:10]]}", flush=True)
    worst = int(diffs.argmax())
    print(f"  worst position: step {worst} (diff {diffs[worst]:.4f})", flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
