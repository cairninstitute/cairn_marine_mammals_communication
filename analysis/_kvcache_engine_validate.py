#!/usr/bin/env python3
"""Validate a KV-cached generator built on Megatron's StaticInferenceEngine path
against the slow full-recompute generate(), using GREEDY decoding (token-identical
check). If greedy tokens match, the KV cache is causally correct and we can wire the
fast path into eval_generate_megatron.py.

Run inside nemo26 under torchrun:
  torchrun --nproc_per_node=1 analysis/_kvcache_engine_validate.py \
    --checkpoint runs/oneepoch_moe32k_muon/best/iter_0009000 \
    --config configs/megatron/gpt_moe_oneepoch32k_muon_6e4.yaml --doc 666
"""
import argparse
import collections
import sys
import numpy as np
import torch

sys.path.insert(0, "/work")
from scripts.eval_generate_megatron import forward_logits, _sample_next_token
from analysis._kvcache_flashdecode import build_with_overrides

N_CB = 9


class StubTok:
    """Minimal tokenizer for TextGenerationController (raw DAC token ids, no text)."""
    eod = -1  # never appears in DAC tokens (0..9218) -> no early stop

    def detokenize(self, tokens, *a, **k):
        return ""

    def decode(self, tokens, *a, **k):
        return ""


def build_controller(model, max_seq_len, temp, topk, top_p, rep_penalty, rep_window):
    from megatron.core.inference.contexts.static_context import StaticInferenceContext
    from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
        GPTInferenceWrapper,
    )
    from megatron.core.inference.text_generation_controllers.text_generation_controller import (
        TextGenerationController,
    )

    ctx = StaticInferenceContext(max_batch_size=1, max_sequence_length=max_seq_len)
    wrapper = GPTInferenceWrapper(model, ctx)

    class RepPenController(TextGenerationController):
        def set_cfg(self, prompt_tokens):
            self._temp = temp
            self._topk = topk
            self._top_p = top_p
            self._rep_penalty = rep_penalty
            self._rep_window = rep_window
            self._running = list(int(t) for t in prompt_tokens)  # prompt + generated

        def sample_from_logits(self, last_token_logits, sampling_params=None,
                               vocab_size=None, generation_started=None,
                               top_n_logprobs_dict=None, logits=None, **kw):
            # last_token_logits: [batch=1, vocab]
            win = self._running[-self._rep_window:] if self._rep_window > 0 else self._running
            recent = torch.tensor(win, device=last_token_logits.device, dtype=torch.long)
            tok = _sample_next_token(last_token_logits, recent, self._temp, self._topk,
                                     self._top_p, self._rep_penalty, self._rep_window)  # [1,1]
            self._running.append(int(tok.item()))
            return tok.view(-1)  # [batch]

    return RepPenController(wrapper, StubTok())


@torch.no_grad()
def gen_cached(controller, prompt, n_new):
    from collections import OrderedDict
    from megatron.core.inference.inference_request import InferenceRequest, Status
    from megatron.core.inference.sampling_params import SamplingParams

    controller.set_cfg(prompt)
    sp = SamplingParams(num_tokens_to_generate=n_new, termination_id=-1)
    req = InferenceRequest(
        request_id=0, prompt="", prompt_tokens=list(int(t) for t in prompt),
        sampling_params=sp, arrival_time=0.0, status=Status.ACTIVE_BUT_NOT_GENERATING_TOKENS,
        tpot=None,
    )
    out = controller.generate_all_output_tokens_static_batch(OrderedDict({0: req}))
    r = out[0]
    gen = r.generated_tokens
    if torch.is_tensor(gen):
        gen = gen.cpu().numpy().tolist()
    return list(gen)


@torch.no_grad()
def gen_slow_greedy(model, prompt, n_new):
    ids = torch.tensor(prompt, dtype=torch.long, device="cuda").unsqueeze(0)
    for _ in range(n_new):
        logits = forward_logits(model, ids)[:, -1, :]
        tok = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, tok], dim=1)
    return ids[0, len(prompt):].cpu().numpy().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-prefix", default="/work/data/megatron/humpback_full")
    ap.add_argument("--doc", type=int, default=666)
    ap.add_argument("--prompt-len", type=int, default=300)
    ap.add_argument("--n-new", type=int, default=48)
    args = ap.parse_args()

    model = build_with_overrides(args.config, args.checkpoint, flash_decode=False, backend="flash")
    print(f"built with backend={model.config.attention_backend}", flush=True)
    from megatron.core.datasets.indexed_dataset import IndexedDataset
    ds = IndexedDataset(args.data_prefix)
    doc = np.array(ds[args.doc], dtype=np.int64)
    prompt = doc[: args.prompt_len].tolist()

    print(f"[slow greedy] {args.n_new} tokens...", flush=True)
    slow = gen_slow_greedy(model, prompt, args.n_new)

    print(f"[cached greedy] {args.n_new} tokens...", flush=True)
    ctrl = build_controller(model, len(prompt) + args.n_new + 4,
                            temp=1.0, topk=1, top_p=0.0, rep_penalty=1.0, rep_window=0)
    cached = gen_cached(ctrl, prompt, args.n_new)

    n = min(len(slow), len(cached))
    slow, cached = slow[:n], cached[:n]
    match = sum(int(a == b) for a, b in zip(slow, cached))
    first_div = next((i for i, (a, b) in enumerate(zip(slow, cached)) if a != b), None)
    print(f"\nRESULT: {match}/{n} greedy tokens identical", flush=True)
    print(f"  first divergence at step: {first_div}", flush=True)
    print(f"  slow[:12]   = {slow[:12]}", flush=True)
    print(f"  cached[:12] = {cached[:12]}", flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
