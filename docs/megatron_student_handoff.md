# Megatron/Nemotron Training — Learnings & Student Handoff

**Living document — last updated: 2026-12-24.** Captures LR choices, optimizer
results, memory/fit findings, which configs are pipecleaned, and the recommended
order for students to run on 8×H100 (80 GB). Updated as new results arrive; see
the Changelog at the bottom.

> Audience: students training these models on a larger system (8×H100 80 GB).
> All development/validation so far was on a single RTX 5070 Ti (16 GB, sm_120),
> which is why some configs are "shrunk" or "single-GPU validated only" — see the
> status table before picking a config.

---

## 0. Known-good generation recipe (READ THIS BEFORE GENERATING)

**Our validated, reproducible good whale-audio generation.** If a generation "drifts"
or "collapses to a steady tone," **first check you used the exact checkpoint and flags
below** — two silent mismatches (wrong checkpoint, wrong `--top-k`) once produced a
completely false "the model is drift-prone / high-variance" conclusion (2026-12-31).
It was the harness, not the model.

| Thing | Exact value | Why it matters |
|---|---|---|
| **Checkpoint** | `runs/oneepoch_moe32k_muon/**best/iter_0009000**` | the **best-by-val** ckpt. NOT the final `iter_0009766` — different weights, generates worse. |
| Config | `configs/megatron/gpt_moe_oneepoch32k_muon_6e4.yaml` | the 32K gpt_moe deliverable |
| Sampling = **config-C** | `--temperature 1.1 --top-k 0 --top-p 0.97 --rep-penalty 1.4 --rep-window 135` | config-C is **pure nucleus**. You MUST pass `--top-k 0` explicitly — the script default is `80`, which silently narrows every step and degrades output. |
| Prompt → gen | `--prompt-seconds 2 --gen-seconds 8` | ~2.4k-tok context total; well under the OOM/position limits |

One-liner (inside the `nemo26` container, `cd /work`):
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=1 \
  scripts/eval_generate_megatron.py generate \
  --checkpoint runs/oneepoch_moe32k_muon/best/iter_0009000 \
  --config configs/megatron/gpt_moe_oneepoch32k_muon_6e4.yaml \
  --doc-indices 666 --prompt-seconds 2 --gen-seconds 8 \
  --temperature 1.1 --top-k 0 --top-p 0.97 --rep-penalty 1.4 --rep-window 135 \
  --out analysis/known_good_gen
```
Reproduction script: **`scripts/generate_known_good.sh`** (hardcodes all of the above).

**Reference result (2026-12-31, `analysis/prod_control_fixed/`, all @ 2s→8s):** doc **666**
reproduces the canonical good generation (discrete multi-call structure across the full 8s,
bigram 0.994); **365631** and **355321** — which falsely looked like tone-lock collapses
under the buggy harness — generate clean discrete upsweep calls with gaps (bigram 0.998/0.995);
**126822** matches the GT's song-like undulation (0.997). 4/5 survey traces clearly good;
the 5th (459419) doesn't collapse, it just under-produces this clip's unusual sustained
~3.3 kHz band. Committed spectrogram: `analysis/known_good_666_spectrogram.png`.

**Rule:** rank *training* by held-out ppl; rank *generation* by listening/spectrogram.
Exposure-bias drift is real with the wrong sampling, but the production path
(best ckpt + config-C) generates good audio.

### Fast KV-cached generation (`--fast`)

`eval_generate_megatron.py generate --fast` uses a KV cache (prefill + single-token
decode via Megatron's `StaticInferenceEngine` path) instead of recomputing the full
context every step. **~47 tok/s, flat with context length** (vs the slow path's
~17 tok/s early collapsing to ~1 tok/s past ~13k tokens, then OOM). This is what
makes long continuations (up to the model's 32768-position ≈ 42 s cap) and multi-draw
statistics practical. `FAST=1 scripts/generate_known_good.sh` enables it.

**Two non-obvious requirements (cost real debugging — don't rediscover them):**
1. **Attention backend must be `flash`** (the script forces this under `--fast`). The
   default `auto` (TE fused) backend returns **non-causal logits when a KV cache is
   attached** — prefill logits diverge from the plain forward by ~12 and an explicit
   causal mask is ignored. `flash`/`unfused` are bit-identical to the plain forward.
2. **Windowed repetition penalty isn't in Megatron's `SamplingParams`**, so we subclass
   `TextGenerationController.sample_from_logits` to apply config-C's sampling
   (`_sample_next_token`), tracking the running token window ourselves.

Validated: teacher-forced decode logits match the plain forward to bf16 precision
(mean |diff| ~0.16, ~91 % argmax; the misses are near-ties below the config-C sampling
noise floor), and `--fast` audio quality matches the slow known-good result. The slow
full-recompute path is kept as the correctness reference.

---

## 1. Environment (pin this)

- **Container:** `nvcr.io/nvidia/nemo:26.10` — ships matched megatron-bridge 0.7.1 /
  megatron-core 0.20.1 / TE 2.21, with mamba-ssm + causal-conv1d + fast-hadamard
  prebuilt. Older NeMo tags ship bridge 0.1.0rc4 (incompatible).
- **Entry point:** `torchrun --nproc_per_node=<N> scripts/train_megatron.py <config.yaml>`
  (SLURM: `scripts/launch_slurm.sh`). Resumes automatically from the latest
  checkpoint in the run dir.
- **Precision:** H100 → `fp8`. (nvfp4 needs `precision.disable_rht: true` only on
  sm_120 / consumer Blackwell — **not** needed on H100.)

## 2. Data

- **Corpus:** `data/megatron/humpback_full.{bin,idx}` — DAC 9-codebook tokens,
  **vocab 9219**, **~10.34B unique tokens** (9 docs; 20 GB .bin). Built by
  `scripts/export_megatron_dataset.py`.
- DAC = 9 interleaved codebooks at 86.13 timesteps/s → 9 tokens/timestep.
  **32768 tok ≈ 42 s audio; 8192 tok ≈ 10.6 s.**
- **One epoch (gbs 32):** ≈ **9,766 iters @ 32K** seq, ≈ **39,000 iters @ 8K** seq
  (same tokens, ¼ the context → 4× the iters).
- No special BOS/EOS/continuation tokens in this corpus — sequences are fixed
  windows; do not assume the model learns document boundaries.

## 3. Headline learnings

### Optimizer: **Muon beats Adam, decisively, on both architectures**
At matched LR, Muon (on 2D matrix params; Adam on scalars) converges far faster.
See §5 for numbers. **Recommendation: use Muon** (`optimizer: muon`,
`muon_momentum: 0.95`) — with Adam as a fallback if a multi-GPU muon path errors
(it's unvalidated at TP/EP scale; see §6).

### Learning rate & batch size
- **Global batch size matters more than it looks.** `gbs=4` with `lr=3e-4`
  **diverged** (train loss climbed, val blew up to ~6.5) on the 32K gpt_moe run,
  *twice*. **`gbs=32` fixed it** (8× less gradient noise, same VRAM since
  micro-batch stays 1). Use gbs ≥ 32.
- **LRs we've used:** gpt_moe @ 3e-4 (peak), min 3e-5, cosine, warmup 1000 (32K) /
  300 (8K probes) — stable at gbs 32. Larger batch tolerates the higher LR.
- **MoE router:** set `moe_aux_loss_coeff: 1e-2` (Megatron default is 0.0 =
  unregularized). The hybrid uses its own `seq_load_balancing_loss` instead
  (`load_balancing_loss` logs 0.0 on the hybrid — that is normal).

### ⚠️ Nemotron-H recipe LR gotcha (fixed in this repo)
The `nemotron_h_nano` backbone builds from a **recipe preset that ships its own
optimizer + scheduler** (peak LR ~1.6e-3). Earlier code returned that container
without applying the YAML's `lr`/`optimizer`, so **`training.lr` was silently
ignored on the hybrid path** (a config saying `lr: 2e-4` actually trained at
1.6e-3). **Fixed (commit e2a0cac):** the YAML is now authoritative over
`optimizer`, `lr`, `min_lr`, `weight_decay`, and schedule shape on the hybrid path.
If you fork/upgrade, re-check this — verify the logged LR matches your config.

### Memory / fit
- **gpt_moe** fits 8K and 32K. At 32K on a 16 GB card it needs
  `recompute_granularity: full` + `use_distributed_optimizer: false` +
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. On H100 (80 GB) this is not a
  constraint.
- **Nemotron-H (hybrid)** is memory-hungry: on the 16 GB card it only fits at 8K
  **after shrinking** (`num_moe_experts 8→4`, `mamba_num_heads 16→8`), and it does
  **not** fit at 32K at all there. **On H100 it fits full-size at 32K** via the
  full-recompute + `full_iteration` CUDA-graph path (`cuda_graph_impl:
  full_iteration`, `cuda_graph_modules: []`). Full recompute on the hybrid REQUIRES
  that CUDA-graph path (it asserts otherwise).

## 4. Throughput (single RTX 5070 Ti, gbs 32, reference only)

| model | seq | s/iter | one epoch |
|---|---|---|---|
| gpt_moe (adam or muon) | 8K | ~6.9 | ~3.2 d |
| gpt_moe | 32K | ~58.8 | ~6.6 d |
| nemotron_h (shrunk) | 8K | ~11.5 | ~5.3 d |

H100 throughput will differ (fp8, parallelism); treat these as relative only.

## 5. Results so far

**8K convergence probes** (seq 8192, gbs 32, 3000-iter; validation loss, ppl=exp):

| arm | optimizer | LR (peak) | val@500 | @1000 | @1500 | @3000 | notes |
|---|---|---|---|---|---|---|---|
| gpt_moe | adam | 3e-4 | 6.540 | 6.426 | 6.210 | **5.870** (ppl 354) | complete |
| gpt_moe | **muon** | 3e-4 | 6.341 | 5.820 | 5.617 | **5.461** (ppl 235) | complete — **optimizer winner** |
| nemotron_h* | adam | 1.6e-3† | 6.161 | 5.640 | — | — | stopped ~iter 1300 |
| nemotron_h* | **muon** | 1.6e-3† | 5.836 | 5.550 | 5.457 | **5.315** (ppl 203) | **complete** — monotonic 342→257→234→222→209→**203**; edges old best 204‡ |

\* shrunk hybrid (experts 4 / mamba heads 8) to fit 16 GB — **not** the full nano-H.
† hybrid probes ran at the recipe's 1.6e-3 (the gotcha above); a lower-LR (3e-4)
re-run for apples-to-apples vs gpt_moe is a pending follow-up.
‡ **ppl across context lengths is NOT comparable**: the old best is a 32K model
(more context ⇒ easier next-token ⇒ lower ppl). That an **8K** hybrid edges it (203
vs 204) is notable *despite* the shorter-context disadvantage — but the hybrid is a
larger/different (shrunk) arch at 5× LR, so this is a promising signal, not a
like-for-like win. See §5.1.

Reads: muon beats adam **within each architecture at matched LR** — gpt_moe (ppl
235 vs 354) and hybrid (val@500 5.836 vs 6.161; @1000 5.550 vs 5.640; adam was
stopped ~1300 so there's no adam@3000 to compare the muon endpoint against, but
muon led at every matched eval). The two architectures descend differently: on
gpt_moe muon *widened* its lead; on hybrid muon took a big *early* lead that adam's
steeper mid-slope briefly narrowed (gap 0.325 @500 → 0.090 @1000) before muon ran
on to a clean **monotonic** finish (ppl 234→222→209→**203** over iters 1500–3000),
grad norm falling to ~0.08 — extremely stable the whole way. Cross-architecture
numbers are **not** comparable (different model sizes + the hybrid's 5× LR + the
shrink).

**32K (deliverable track, single card):** gpt_moe adam @ 3e-4 (v3) — val 6.539 →
6.406 → 6.125 (ppl 457) at iter 1500; **paused** mid-descent (accelerating, slope
had doubled post-warmup).

**32K muon LR probes (1000-iter each, gbs 32, eval@250):** two arms to pick the
week-run LR — both muon, fit confirmed (~11 GB of 16, 58 s/iter, no OOM):

| arm | LR (peak) | val@250 | @500 | @750 | @1000 | notes |
|---|---|---|---|---|---|---|
| Arm A | 3e-4 | 6.505 | 6.231 | 5.879 | **5.758** (ppl 317) | clean |
| **Arm B** | **6e-4** | 6.473 | 6.122 | 5.757 | **5.649** (ppl 284) | **winner — better at all 4 evals** |

6e-4 beat 3e-4 at **every** matched eval (−0.033, −0.109, −0.122, −0.108), with a
durable ~0.10 train-loss lead through LR decay and clean grads (one transient
warmup spike at iter 75 that fully recovered by iter 100; 0 NaN). Arm B@750 (5.757)
already matched Arm A@1000 (5.758). Both decisively beat v3 adam at matched tokens
(~0.6+ lower), re-confirming muon at 32K. **Chosen LR = 6e-4.**

**→ One-epoch 32K deliverable LAUNCHED 2026-12-17 ~20:28 UTC** —
`gpt_moe_oneepoch32k_muon_6e4.yaml`, muon, lr 6e-4, 9766 iters (~6.6 days),
`runs/oneepoch_moe32k_muon`, eval/save every 500, most_recent_k 3 + keep_best
sidecar. Targets the old best (ppl 204 / val 5.317).

**Status (2026-12-18 ~05:13 UTC):** healthy at iter ~520/9766, step time stable
~57 s/iter, 0 NaN/OOM, grad norms ~0.2. First eval **val@500 = 6.305 (ppl 547)** —
higher than the probes at iter 500 (Arm A 6.231 / Arm B 6.122) only because the
deliverable uses a longer warmup (1000 iters vs the probes' 300), so it's still
mid-warmup at iter 500 (LR 3e-4 of the 6e-4 peak); it accelerates past iter 1000.
ETA full epoch ~Dec 24. Monitored by a session cron (30-min settling cadence,
stepping down to 2 h once stable; refreshes the graph each new eval, auto-restarts
from last checkpoint on failure).

![Validation loss vs. tokens consumed](../analysis/probe_curves/probe_curves_tokens.png)

*Figure: val loss vs. **tokens** (not iterations) for the four 8K probe arms, the
32K v3 adam run, both 32K muon LR probes (3e-4 dashed / 6e-4 dotted), and the 32K
muon **week-run deliverable** (6e-4, thick solid — extends as evals land every 500
iters), with the old-best reference (5.317). The token axis is required because
32K sees 4× tokens/iter — the 32K evals reach further right than the 8K probes.
The warmstart 32K run is excluded (not from random init). **Cross-context loss is
not strictly comparable** (32K has a structural edge), so the 32K curves' position
relative to the 8K curves is directional only.
Regenerate with `python3 analysis/probe_curves/plot_curves_tokens.py`. The
iteration-axis 8K-only comparison lives in `analysis/probe_curves/probe_curves.png`.*

### 5.1 vs. best-ever model (ppl 204) — the target to beat

Best model ever trained on this data: **ppl 204 (val 5.317)** — the original 32K
gpt_moe run at iter ~36k (well into training). Current standings:

| run | context | best ppl so far | vs 204 | note |
|---|---|---|---|---|
| **old best** | 32K | **204** | — | ~36k iters, well-trained |
| gpt_moe-muon | 8K | **235** | +31 | after only 3000 iters |
| **hybrid-muon** | 8K | **203** | **−1** | **complete (3000 iters)** — first run to cross 204, at 8K ‡ |
| gpt_moe-muon-6e4 | 32K | 284 | +80 | after only **1000** iters (probe B); week run from here |
| **32K muon week run** | 32K | **185** | **−19** | ✅ **COMPLETE** — 6e-4, one epoch (9766 iters); final val@9766 5.2205, best periodic ckpt iter_9000 (186.2) |
| v3 gpt_moe (paused) | 32K | 457 | +253 | only iter 1500, mid-descent |

**hybrid-muon crossed 204** (ppl 203 at iter 3000) — the first model to do so, and at
**8K** context (a structural ppl *disadvantage* vs the 32K old best), though with a
larger/different shrunk arch at 5× LR, so it's a strong signal rather than a clean
like-for-like win. gpt_moe-muon reached **235 in just 3000 iters** (~12× less
training, ¼ the context). Together: strong evidence a **full-epoch muon run at 32K**
clears 204 comfortably — which is exactly the deliverable now in flight.

> ⚠️ **Perplexity is NOT directly comparable across context lengths.** The old best
> is a 32K (42 s) model; the probes are 8K (10 s). More context makes next-token
> prediction easier, so a 32K model has a structural ppl advantage. That the 8K
> gpt_moe-muon is already near 204 suggests whale-song tokens are largely
> predictable from ~10 s of local context. **To beat 204 directly, run muon at 32K**
> (muon's ~3× efficiency + the 32K context advantage). The 8K models are a separate,
> shorter-context product and will sit somewhat higher by nature.

*(This table is updated as probe/training results land — see Changelog.)*

## 6. Pipecleaned configurations (status)

| config | target | status |
|---|---|---|
| `gpt_moe_small_probe_{adam,muon}` | 16 GB / 8K | ✅ ran to completion |
| `nemotron_h_small_probe_{adam,muon}` | 16 GB / 8K (shrunk) | ✅ complete (muon final ppl 203 — crossed old best 204) |
| `gpt_moe_oneepoch32k_v3` | 16 GB / 32K | ✅ trains (paused iter 1500) |
| `gpt_moe_h100x8[_muon]` | 8×H100 / 32K | ⚠️ dry-build only — **needs H100 validation** |
| `nemotron_h_nano_h100x8[_muon]` | 8×H100 / 32K | ⚠️ dry-build only — **needs H100 validation** |
| `gpt_moe_H100_1node_max[_muon]` | 8×H100 / 32K, 64 experts | ⚠️ dry-build only — **needs H100 validation** |
| `nemotron_h_nano_H100_1node_max[_muon]` | 8×H100 / 32K, full hybrid | ⚠️ dry-build only — **least-tested combo** |

"dry-build" = `build_config` constructs the container with the right
optimizer/LR/parallelism on CPU; it does **not** verify the model fits, fp8 works,
or the CUDA-graph/parallel paths run. That validation is the first thing to do on
the H100s (§7).

**The shrunk `*_probe_*` configs are 16 GB-only. Students should not use them.**

## 7. Recommended run order on 8×H100 (80 GB)

The sequence below is **engineering-ordered** (prove the pipeline on the simplest
model first), but the **highest-value target is the full-size hybrid-muon** (step 3):
the shrunk 8K hybrid-muon already *crossed our all-time best* (ppl 203 vs 204), and
the full-size hybrid **only fits on 8×H100** — we cannot run it on the 16 GB card.
gpt_moe-muon (step 2) is our single-GPU deliverable, so on H100 it's mainly the
high-confidence baseline to corroborate while you validate the pipeline.

1. **Smoke test (pipeline validation).** Run `gpt_moe_h100x8_muon` for a few
   hundred iters (Ctrl-C / small `train_iters`) to confirm: launches on 8 GPUs,
   data loads, fp8 runs, grad norm sane, a checkpoint saves and resumes, logged LR
   matches the config. Fix any parallelism/fp8 issue here before long runs.
2. **gpt_moe + muon, full epoch** (`gpt_moe_h100x8_muon`) — highest-confidence
   model (proven optimizer winner, fits comfortably); our single-GPU 32K deliverable
   and your baseline to corroborate.
3. **nemotron_h + muon, full epoch** (`nemotron_h_nano_h100x8_muon`) — **the priority
   deliverable for your hardware.** The full-size hybrid at 32K: most promising model
   we've seen (8K hybrid-muon beat the old best), and the one the single-GPU system
   can't run. If it OOMs, add the recompute + `full_iteration` CUDA-graph lines noted
   in the config header.
4. **Max-size variants** (`*_H100_1node_max_muon`) once the base runs are stable —
   64-expert gpt_moe and full-size hybrid. The `nemotron_h` 1node_max muon variant
   (muon + hybrid + full-iteration CUDA graph + EP4) is the **least-tested
   combination** — validate carefully; fall back to adam or `use_distributed_optimizer:
   false` if muon errors under TP/EP.

For each: muon is the default; if a muon multi-GPU path errors, switch
`optimizer: adam` (or drop `use_distributed_optimizer`) to unblock, and report it.

## 8. Open follow-ups

- **QUEUED (after the week-long 32K run):** one-epoch 8K muon run(s) — gpt_moe and/or
  hybrid. Both warmstart from their iter_3000 probe checkpoints (confirmed = best-by-val;
  kept at `runs/probe8k_{gpt_moe,nemotron_h}_muon/iter_0003000`). Plain resume is NOT
  possible (schedule-extension trips the scheduler-consistency assertion) — must use
  `finetune: true` (weights only, fresh optim/scheduler). hybrid config ready:
  `nemotron_h_small_muon_oneepoch8k.yaml` (lr **1.6e-3** to match the ppl-203 regime,
  ~36,444 iters ≈ 4.9 days); a gpt_moe twin is a trivial add. Blocked only by single-GPU
  contention with the 32K deliverable.
- Lower-LR (3e-4) re-run of the hybrid probes for apples-to-apples vs gpt_moe
  (plumbing now supports it).
- Resume the paused gpt_moe 32K v3 (adam) or restart 32K with muon — TBD.

## Changelog
- **2026-12-31 (KNOWN-GOOD GENERATION RECIPE + FAST KV-CACHE — see §0):** Root-caused a
  false "32K gpt_moe is drift-prone / high-variance" conclusion to a test-harness bug (wrong
  checkpoint `iter_0009766` instead of `best/iter_0009000`, and `top-k 80` instead of config-C's
  `top-k 0`). The true recipe reproduces good audio on 5 traces. Pinned it in §0 +
  `scripts/generate_known_good.sh`. Then implemented **fast KV-cached generation** (`--fast`):
  ~47 tok/s flat with context (vs slow path's O(n²) collapse + OOM), by building with the
  `flash` attention backend (the default `auto`/TE-fused backend is non-causal with a KV cache)
  and subclassing the controller's sampler for config-C's windowed repetition penalty.
  Validated to bf16 precision vs the slow path; audio quality matches.
- **2026-12-31 (SCHEDULED-SAMPLING BLOCK ROLLOUT, Direction 2b — NEGATIVE/mixed; see `docs/exposure_bias_experiments.md`):**
  Extended `src/training/scheduled_sampling_step.py` with a block/multi-step rollout
  (`SCHED_SAMP_BLOCK_K>0`): an activated iteration generates a contiguous K-token block
  **autoregressively from the model's own samples** (sustained drift), splices it in, and
  trains pass-2 against the true labels. Fine-tuned the 169.5 hybrid (`..._block.yaml`,
  K=32, temp 0.6, 2000 iters, fresh dir `runs/finetune_schedsamp_hybrid_8k_block`).
  **Teacher-forcing ppl held at baseline the whole run (no +10 tax the single-step runs
  paid)** — val 168.9–174.1, guardrail ≈ pre-finetune. But generation is still
  doc-dependent: doc 666 locks to a sustained ~1000 Hz tone, doc 1665 drifts to a ~600 Hz
  band, doc 3589 is *better* than baseline. NET: best-behaved of the 3 scheduled-sampling
  variants but does NOT reliably fix drift (tone-locks on 2/3 docs). Caveat: K=32 ≈ 0.4 s
  is well below the ~1 s collapse timescale (large K intractable on 16 GB w/o a KV-cached
  generator). **Stopping the scheduled-sampling line; production path = 32K gpt_moe +
  config-C sampling.**
- **2026-12-30 (SCHEDULED-SAMPLING FINE-TUNE — NEGATIVE, two attempts; see `docs/exposure_bias_experiments.md`):**
  Direction 2 (exposure bias): single-step two-pass scheduled sampling (`src/training/scheduled_sampling_step.py`)
  fine-tuned on the 169.5 hybrid (`runs/_warmstart_schedsamp_src`, lr 2e-5, 3000 iters, p ramp 0→0.15).
  **Attempt 1 (sampling temp 1.0):** under MILD sampling the model collapsed to clean steady tones
  (locked ~700/1600 Hz bands) — WORSE than the baseline — and val ppl rose ~10 (169.5 → ~180). **Attempt 2
  (temp 0.6, "recommendation #1"):** fixed the clean-tone lock-in (final val 178.9) but still did NOT beat
  the pre-finetune baseline — mild/config-C spectrograms still drift into a persistent low band. Conclusion:
  single-step two-pass replaces positions *independently* and never exposes the model to a SUSTAINED
  self-generated (drifted) context, so it doesn't address the drift. Both runs trained cleanly (0 NaN).
  Existing deliverable checkpoints untouched. Next: block / multi-step rollout (Direction 2b).
- **2026-12-29 (PERPLEXITY ≠ GENERATION QUALITY — 32K gpt_moe beats 169.5 hybrid as a generator):**
  Head-to-head using identical config-C sampling (temp 1.1, top-p 0.97, rep-penalty 1.4, window 135;
  2s prompt → 8s free-run) on multi-call docs 666/1665/3589. Compared the **8K hybrid** (nemotron_h,
  best held-out ppl **169.5**, `runs/oneepoch_hybrid_muon_8k/best/iter_0036000`) against the **32K
  gpt_moe** (ppl ~186, `runs/oneepoch_moe32k_muon`). BOTH now generate genuine discrete multi-call
  structure, and bigram diversity is a wash (hybrid ~0.995, gpt_moe ~0.994). But the SPECTROGRAM shows a
  consistent back-half gap: the hybrid produces crisp calls in the first ~4s then **accumulates a
  persistent low-frequency band (~0–500 Hz) and gets mushier from ~5s on** (a mild return of the
  steady-tone attractor), while the 32K gpt_moe holds discrete call/gap structure cleanly across the full
  8s. **So the better teacher-forcing perplexity (169.5) did NOT yield the better generator** — the 32K
  gpt_moe does, plausibly because its 4× longer context keeps it anchored to multi-call structure during
  long free-running generation. TAKEAWAY: for actual whale-audio synthesis prefer the 32K gpt_moe despite
  its worse ppl; use held-out ppl for ranking training, not for ranking generation quality. WAVs +
  spectrograms: hybrid in `analysis/sweep_C_hybrid/`, gpt_moe in `analysis/sweep_C_combo/` (doc 666).
  (Not yet quantified beyond eyeball — a 0–500 Hz energy-vs-time curve or an 8s call-count would make it
  rigorous.)
- **2026-12-29 (MULTI-CALL GENERATION WORKS — it's a SAMPLING choice):** Tested whether the best 32K
  gpt_moe checkpoint reproduces the data's multi-call structure (real clips have ~8-9 discrete
  harmonic-stack calls separated by quiet gaps over ~10s). With the DEFAULT conservative sampling
  (temp 0.85, top-k 80) the real model COLLAPSES into a steady tone within ~1s of free-running
  generation (0 calls) — a low-entropy autoregressive attractor (classic exposure-bias drift: a
  sustained tone is the most self-predictable continuation). This is a sampling artifact, NOT a
  model/capacity limit: teacher-forcing ppl stays ~170, and better sampling fixes it. Sweep on doc 666
  (8s gen): nucleus alone (temp 1.0, top-p 0.95) stops the collapse but under-produces calls (sparse);
  **temp 1.1 + top-p 0.97 + repetition-penalty 1.4 over a 135-token window restores the full discrete
  multi-call structure matching the data** (bigram diversity 0.99 vs 0.90 baseline). RECOMMENDATION for
  generation/demos: use nucleus + a repetition penalty, not low-temp top-k. `scripts/eval_generate_megatron.py`
  now supports `--top-p`, `--rep-penalty`, `--rep-window`. (Longer-horizon robustness could also be
  improved by a codebook-delay pattern instead of the flat 9-way interleave, or scheduled-sampling
  fine-tuning — not yet tried.)
- **2026-12-29 (GENERATION VERIFIED GOOD — earlier "horizontal-band" finding was a RECONSTRUCTION BUG,
  NOT the model):** Debugged the best checkpoint's generation on GPU with the REAL Megatron model
  (`scripts/eval_generate_megatron.py`, built via the training recipe + Megatron dist-checkpoint loader).
  **The model generates genuine whale audio.** Teacher-forcing on held-out docs reproduces training ppl
  (~108–264 across docs, mean ~170, matching val 172); generated audio matches each clip's character
  (low-frequency moan, quiet tonal, or steady 1500 Hz tone); generated bigram diversity 0.97–0.99 (≈ real
  data's 0.99); per-codebook loss shows correct DAC residual structure (coarse cb0 ~2.3 → fine cb8 ~5.7).
  ⚠️ **The pure-PyTorch CPU reconstruction scripts (`scripts/generate_*_cpu.py`) are BUGGY and DEPRECATED** —
  they hand-rebuilt Mamba2/RoPE/MoE from scratch and scored real data at ppl ~44,000 (vs the model's true
  ~170), producing the bogus "steady-state horizontal-band" spectrograms. That was an inference artifact,
  not a model/capacity/sampling limitation. **Do inference through the real Megatron model, never the CPU
  reconstruction.** (Retracts the capacity-limit claim in the prior version of this entry.)
- **2026-12-29 (8K HYBRID ONE-EPOCH COMPLETE — NEW ALL-TIME BEST):** `runs/oneepoch_hybrid_muon_8k`
  finished iter 36444/36444 (one epoch, ~9.55B train tokens, 0 NaN throughout). **Final full-val@36444
  = 5.1480 (ppl 172.1)**; best periodic checkpoint `iter_0036000` = **val 5.1338 (ppl 169.5)**, kept in
  `best/`. **New all-time best — ~35 ppl under the old best (204), and 16 ppl under the 32K muon
  deliverable (185).** The nemotron_h hybrid (Mamba2 + attention + MoE) warmstart from
  `probe8k_nemotron_h_muon/iter_3000` (ppl 203) descended steadily: 216→206→201→195→192→186→
  (noise 190)→185→184→180→(noise 182)→178→177→177→173→(noise 176)→174→**169**. Eval noise ±2-3 ppl
  throughout; best-so-far envelope clean. GPU now free; queue: gpt_moe 8K one-epoch twin; 3e-4 hybrid
  probe re-run. (NOTE: generation of this checkpoint later VERIFIED GOOD on GPU — see entry above.)
- **2026-12-24 (32K DELIVERABLE COMPLETE → 8K hybrid auto-launched):** `runs/oneepoch_moe32k_muon`
  finished iter 9766/9766. **Final val@9766 = 5.2205 (ppl 185.0)** on the full validation
  set — also the best eval; best periodic checkpoint `iter_0009000` (ppl 186.2, kept in
  `best/`). **~19 ppl under the old best (204)** — a decisive, clean win (0 NaN throughout;
  grad norm fell to ~0.05). Trajectory: steady descent with a brief plateau ~iter 7000–7500
  then a final-anneal dip; landed at the low end of the 180–186 projection. On completion the
  lifecycle monitor freed the GPU and auto-launched the queued **8K hybrid one-epoch run**
  (`nemotron_h_small_muon_oneepoch8k.yaml` → `runs/oneepoch_hybrid_muon_8k`, warmstart from
  `probe8k_nemotron_h_muon/iter_3000`, lr 1.6e-3, 36,444 iters ≈ 4.9 days, eval/save@2000).
- **2026-12-18 (week run first eval):** 32K muon deliverable healthy at iter ~520,
  ~57 s/iter, 0 NaN. First eval val@500 = 6.305 (ppl 547) — higher than probes @500
  due to the longer 1000-iter warmup (still ramping LR); accelerates after iter 1000.
  Graph updated with the week-run series; ETA full epoch ~Dec 24.
- **2026-12-17 (WEEK RUN LAUNCHED):** 32K muon LR probes done — 6e-4 (Arm B) beat 3e-4
  (Arm A) at all 4 evals (val@1000 5.649/ppl 284 vs 5.758/ppl 317), clean. Chosen LR=6e-4.
  One-epoch 32K deliverable launched ~20:28 UTC (`gpt_moe_oneepoch32k_muon_6e4.yaml`,
  9766 iters, ~6.6 days, `runs/oneepoch_moe32k_muon`, eval/save@500). 32K probe dirs
  deleted; 8K muon probes trimmed to iter_3000 (best). §5/§5.1 + graph updated.
- **2026-12-16 (hybrid-muon COMPLETE):** full 8K muon series 342→257→234→222→209→**203**
  (val 5.315 @ iter 3000). First run to cross the old best (204), at 8K context, grad
  norm falling to ~0.08 — clean monotonic descent, no instability. Caveats: shrunk/larger
  hybrid arch at 5× LR, and 8K-vs-32K ppl not comparable (‡). §5/§5.1 finalized; backstop
  monitor retired. Corroborates the 32K-muon deliverable (probes + week run already in flight).
- **2026-12-16 (eval 4-5):** hybrid-muon val@2000 = 5.402 (ppl 222), @2500 = 5.343
  (**ppl 209**) — now ties the warmstart-32K best and is only +5 ppl from the all-time
  best (204), at 8K context and still descending (grad norm ~0.08, very stable). One
  eval (iter 3000) remains. Strong corroboration for the 32K muon direction.
- **2026-12-15 (token-axis figure):** Added §5 figure — val loss vs. tokens for the
  4 8K probe arms + 32K v3 + old-best reference. New script
  `analysis/probe_curves/plot_curves_tokens.py`. Token axis required to co-plot 8K
  and 32K fairly (32K = 4× tokens/iter); warmstart 32K excluded.
- **2026-12-15 (eval 3):** hybrid-muon val@1500 = 5.457 (ppl 234) — already below
  gpt_moe-muon's final @3000 (5.461/ppl 235) at half the iters, and the lowest ppl
  of any current run. Slope flattening as LR decays; grad norm ~0.12 (very stable).
  Still above old best 204, and still confounded by 5× LR + larger model.
- **2026-12-15 (best-ever anchor):** Added §5.1 comparing current runs to the
  best-ever model (ppl 204, 32K). gpt_moe-muon 8K at ppl 235 after 3000 iters;
  context-length caveat noted (beat 204 via a muon 32K run).
- **2026-12-15 (eval 2):** hybrid-muon val@1000 = 5.550 (ppl 257) vs hybrid-adam
  5.640 (ppl 281) — muon still ahead but gap narrowing (0.325→0.090); muon much
  more stable (grad norm ~0.15). Hybrid muon advantage is modest vs gpt_moe's
  decisive one.
- **2026-12-15:** Created. 8K gpt_moe adam/muon complete (muon wins, ppl 235 vs
  354); hybrid adam stopped ~1300, hybrid muon running (muon ahead at 500: 5.836 vs
  6.161). Fixed nemotron_h LR/optimizer plumbing (e2a0cac). Added muon variants of
  the 4 student H100 configs. 32K v3 paused at iter 1500 (val 6.125).
