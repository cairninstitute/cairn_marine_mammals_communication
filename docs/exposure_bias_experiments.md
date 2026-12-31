# Exposure-bias experiments — design doc

**Status:** Direction 2 (scheduled-sampling fine-tuning) implemented and ready to
run; Direction 1 (codebook-delay / parallel-codebook model) scoped only.
**Created:** 2026-12-29.

## Background — the problem we're attacking

The trained whale-song models reproduce the data well under teacher forcing
(held-out ppl ~170–185) but, in long free-running generation, they drift into a
low-entropy attractor — a steady tone — instead of producing the data's discrete
multi-call structure. Better sampling (temperature 1.1 + top-p 0.97 + repetition
penalty 1.4 over a 135-token window, "config C") restores multi-call structure,
but this is a *decoding-time patch*: it papers over the drift rather than removing
it. The 8K hybrid in particular still accumulates a low-frequency band and softens
in the back half of an 8 s generation even with config C, while the 32K gpt_moe
holds structure better (its 4× longer context keeps it anchored).

The root cause is **exposure bias**: training only ever shows the model
ground-truth history (teacher forcing), so it is never asked to recover from its
own mistakes. At generation time small errors compound and the sequence slides
into the most self-predictable continuation — a sustained tone.

Two directions were proposed to attack this at the source. This doc scopes both
and documents the chosen first experiment (Direction 2).

---

## How tokens flow today (shared context for both directions)

- DAC audio → 9 codebooks at ~86 Hz. `src/data/dataset.py::_extract_1d`
  (lines ~373–381) interleaves them into a **flat, frame-major, single-token
  stream** with per-codebook offsets:
  `[SEP, t0c0, t0c1, …, t0c8, t1c0, …, t1c8, …]`, each codebook `c` offset by
  `c*1024`. ~775 tokens/s of audio.
- `scripts/export_megatron_dataset.py` concatenates one document per clip into
  Megatron's `.bin/.idx` indexed format.
- Training is a standard teacher-forced GPT step: Megatron-Bridge's
  `gpt_step.forward_step` (re-exported via `src/training/megatron_forward.py`),
  pluggable through `scripts/train_megatron.py --forward-step module:function`.
- Generation (`scripts/eval_generate_megatron.py`) decodes the flat stream one
  token at a time.

---

## Direction 1 — codebook-delay pattern (scoped only, NOT implemented)

### What it really means here

A "delay pattern" (MusicGen / RQ-Transformer style) only *reduces the
autoregressive burden* if the model predicts **multiple codebooks in parallel per
step**. In our flat single-token-per-step stream, the number of AR steps equals
the token count regardless of ordering, so a delay applied to the flat stream
would not shorten the rollout or reduce drift. To get the benefit we would have to
move off the single-stream GPT abstraction to a **parallel multi-codebook model**:

- **(1a) MusicGen-style delayed parallel heads** — one transformer step per audio
  *frame* (not per token), predicting all 9 codebooks at once, with codebook `k`
  delayed by `k` frames so finer codebooks condition on already-decoded coarser
  ones. Sequence length drops ~9× (≈7752 → ≈870 tokens for 10 s) — the real drift
  reduction.
- **(1b) RQ-Transformer** — a temporal transformer over frames plus a small depth
  transformer over the 9 codebooks within each frame.

### What (1a) would touch

- **Data:** rewrite `_extract_1d` (or add an export path) to emit a `(T, 9)`
  delayed layout with per-codebook blank/pad tokens for the delay triangle.
  Megatron's `GPTDataset`/`.bin/.idx` assume a flat 1-D stream, so this likely
  means **bypassing GPTDataset** with a custom dataset yielding `(T, 9)` tensors.
- **Model:** Megatron-core `GPTModel` has a single embedding + single output
  layer. Parallel codebooks need **9 input embeddings summed per frame** and
  **9 output projections**, with a delay-aware loss (sum of 9 cross-entropies,
  masking the delay padding). That is a custom model provider or a backbone fork —
  it no longer fits the stock `gpt_moe`/`nemotron_h` recipes.
- **Training:** custom loss/forward step (standard GPT loss no longer applies).
- **Generation:** a delayed-parallel decode loop in `eval_generate_megatron.py`
  (sample 9 codebooks/step, un-delay, handle ramp-in/out).
- **No warm-start:** the token representation changes → **retrain from scratch**.
  This is a new model family, not a fine-tune.

### Verdict

Weeks of work, high risk, and it partly leaves the Megatron-Bridge convenience
this whole track is built on. Open it only if Direction 2 under-delivers *and*
there is appetite for a MusicGen-style rebuild — ideally on the H100 cluster given
the from-scratch retrain.

---

## Direction 2 — scheduled-sampling fine-tuning (CHOSEN, implemented)

### The idea

During training, with probability `p`, feed the model its **own predicted token**
instead of the ground-truth token, so it learns to recover from its own mistakes —
directly reducing exposure bias.

Classic scheduled sampling needs a sequential autoregressive rollout during
training, which would destroy the parallel-forward efficiency that makes
transformer training viable. We use the standard **two-pass approximation**
(Mihaylova & Martins, *Scheduled Sampling for Transformers*, 2019):

1. **Pass 1** (`torch.no_grad`): a normal teacher-forced forward → logits. Sample
   a token at each position (temperature-controlled).
2. **Mix:** build a new input where each position is, with probability `p`, the
   model's own sampled token from pass 1, else the ground-truth token. Position 0
   (the SEP) and any non-loss positions are always kept as ground truth.
3. **Pass 2** (with grad): forward on the mixed input → the usual next-token loss
   against the **real** targets. Only this pass is backpropagated.

Cost: ~2× forward per step, no sequential rollout. `p` ramps from `start_p` up to
`end_p` over `ramp_iters`; at `p = 0` the step is bit-identical to teacher forcing
(so an early-iteration smoke run matches the vanilla loss).

### What it touches in this repo

- **New file `src/training/scheduled_sampling_step.py`** — a custom
  `forward_step(state, data_iterator, model, return_schedule_plan=False)` matching
  the `gpt_step.forward_step` signature. It reuses the vendored `get_batch`,
  `_create_loss_function`, and FLOPs accounting from `gpt_step`, inserting the
  two-pass logic in the middle. Wired in via the existing
  `--forward-step src.training.scheduled_sampling_step:forward_step` hook —
  **no changes to `train_megatron.py` or the recipe.**
- **Config knobs via environment variables** (the custom step reads them; the
  recipe does not plumb a `scheduled_sampling:` YAML block):
  | env var | default | meaning |
  |---|---|---|
  | `SCHED_SAMP_START_P` | `0.0` | mixing prob at step 0 |
  | `SCHED_SAMP_END_P` | `0.15` | mixing prob after ramp |
  | `SCHED_SAMP_RAMP_ITERS` | `1500` | linear ramp length (iters) |
  | `SCHED_SAMP_TEMP` | `1.0` | pass-1 sampling temperature |
  | `SCHED_SAMP_FINE_FROM` | `-1` | if ≥0, only mix positions whose codebook index `(pos-1)%9 ≥` this (target fine-codebook drift); `-1` = mix all |
  | `SCHED_SAMP_LOG_EVERY` | `200` | how often (iters) the step prints its current `p` |
- **Data / model / generation:** unchanged.
- **Run as fine-tuning** warm-started from the existing best checkpoint
  (`finetune: true`, fresh optimizer), low LR, a few thousand iters.

### Correctness details handled in the implementation

- **MoE aux-loss tracker:** pass 1 would otherwise pollute the aux-loss *logging*
  tracker (the real aux loss only flows from pass 2's graph). The step snapshots
  the tracker before pass 1 and restores it after, so logging is unaffected. All
  tracker manipulation is wrapped in `try/except` — if the MCore API drifts it
  degrades to a cosmetic logging inflation, never a training break.
- **No autograd graph in pass 1** (`torch.no_grad`), so only pass 2 is
  backpropagated and the no-pipeline scheduler sees exactly one differentiable
  forward.
- **Single-GPU / no packing / no CP / no pipeline** is the validated path (matches
  how this model trained). The step raises if asked for a schedule plan
  (`return_schedule_plan=True`, which requires MoE-EP comm overlap we don't use).

### Which checkpoint, and checkpoint safety

First target: the **8K hybrid** (`runs/oneepoch_hybrid_muon_8k`, best
`iter_0036000`, ppl 169.5). Rationale: it shows the most drift (most to gain),
iterates ~5× faster than the 32K gpt_moe, and it is our best-perplexity model — if
scheduled sampling fixes its generation, it becomes the best model on both axes.

**Existing checkpoints are left untouched.** The fine-tune:
- warm-starts (weights only) from a **read-only symlinked copy** of the best
  checkpoint at `runs/_warmstart_schedsamp_src/` (symlinks the real
  `iter_0036000`; adds only a `latest_checkpointed_iteration.txt` pointer), so the
  original `best/` dir is never written;
- writes all new checkpoints to a **fresh output dir**
  `runs/finetune_schedsamp_hybrid_8k/` — it never resumes into or overwrites any
  existing run dir.

### Config

`configs/megatron/nemotron_h_small_schedsamp_finetune8k.yaml` — identical model
block to `nemotron_h_small_muon_oneepoch8k.yaml`; low LR (2e-5), short run
(3000 iters), `finetune: true` from the warm-start source, output to the fresh
dir. Launch command + env vars are in that file's header.

### Success metric

Re-run the config-C head-to-head generation and the drift measurement (0–500 Hz
energy over time, discrete call count over 8 s): does free-running generation hold
multi-call structure **at lower temperature / weaker repetition penalty** than it
needs today? Less reliance on aggressive sampling to avoid the attractor = win.
Guardrail: held-out teacher-forcing ppl should not regress materially (scheduled
sampling trades a little teacher-forced ppl for generation robustness; watch it).

---

## Results — single-step two-pass: NEGATIVE (two attempts, 2026-12-30/31)

Two fine-tunes of the 8K hybrid best (ppl 169.5), identical except the pass-1
sampling temperature. Both 3000 iters, lr 2e-5, p ramp 0→0.15 over 1500,
warmstart from the read-only symlink, fresh output dirs (originals untouched).

| | attempt 1 (temp 1.0) | attempt 2 (temp 0.6, "low-temp retry") |
|---|---|---|
| run dir | `runs/finetune_schedsamp_hybrid_8k` | `runs/finetune_schedsamp_hybrid_8k_lt` |
| config | `nemotron_h_small_schedsamp_finetune8k.yaml` | `..._lowtemp.yaml` |
| final val ppl | 179.6 | 178.9 |
| teacher-forcing mean (3203/1780/9843) | ~189 | ~187 (pre-finetune ~178) |
| gen outputs | `analysis/sweep_C_hybrid_schedsamp/` | `analysis/sweep_C_hybrid_schedsamp_lt/` |

**What happened (generation, 2 s prompt + 8 s, docs 666/1665/3589):**
- **Attempt 1 (temp 1.0):** under MILD sampling the model **collapsed to clean
  steady tones** (doc 666: two locked bands ~700/1600 Hz) — *worse* than the
  un-fine-tuned original under mild (which only drifts to a low band). Under
  config-C ≈ pre-finetune.
- **Attempt 2 (temp 0.6):** *fixed* the clean-tone lock-in (mild/666 no longer
  locks), but did **not beat the original baseline** — mild still drifts to a
  low-frequency band (doc 3589: sustained ~1000 Hz band from 2.5 s), and under
  config-C it is actually *worse* than pre-finetune (persistent low band from 3 s).
- Bigram diversity was a wash throughout (~0.97–0.997); it does not capture the
  drift, so spectrograms were the judge.

**Conclusion:** single-step two-pass scheduled sampling does **not** solve the
drift at p=0.15 / 3000 iters; it costs ~+10 teacher-forcing ppl for no generation
gain. Temperature of the pass-1 sample is not the lever.

**Likely root limitation:** the single-step two-pass replaces positions
*independently*, so the model never sees a *sustained* self-generated (drifted)
context — which is exactly the failure mode. To expose sustained drift you need a
**block / multi-step rollout**: generate a run of K tokens autoregressively (from
the model's own samples), splice that block into the input, and train to predict
the true continuation. That is the next experiment (see below). The 32K gpt_moe +
config-C sampling remains the production generation path meanwhile.

## Direction 2b — block / multi-step rollout (next experiment)

Extend `scheduled_sampling_step.py` so that, with probability `p`, a contiguous
**block** of length K is replaced by the model's own autoregressive continuation
(K sequential sampled steps, each conditioned on the previous sample), rather than
independent per-position replacement. This shows the model its own compounding
drift and trains recovery from it. Cost: K extra forward passes per block (more
than the 1.3× of the single-step version), so keep K modest (e.g. 16–64) and the
block count per sequence small. Env additions (planned): `SCHED_SAMP_BLOCK_K`
(block length; 0 = current single-step behavior), `SCHED_SAMP_BLOCKS_PER_SEQ`.
Low pass-1 temp (0.6) carried over, since it at least removed the clean-tone lock.

## Results — block / multi-step rollout (Direction 2b): NEGATIVE (mixed/doc-dependent)

Implemented and run (2026-12-30 → 12-31). `scheduled_sampling_step.py` gained a
block mode: when `SCHED_SAMP_BLOCK_K > 0`, an activated iteration generates a
contiguous K-token block **autoregressively from the model's own samples** (each
token conditioned on the previously generated ones — a *sustained* self-generated
drift), splices it into the input, and runs pass 2 against the true labels. One
start shared across the batch per block bounds the cost to exactly K no-grad
forwards per block. In block mode `p` is the per-iteration activation probability,
so most iterations stay cheap teacher forcing.

**Run:** warmstart from the 169.5 hybrid best, fresh dir
`runs/finetune_schedsamp_hybrid_8k_block`, lr 2e-5, 2000 iters, gbs 32, muon;
`SCHED_SAMP_TEMP=0.6 BLOCK_K=32 BLOCKS_PER_SEQ=1`, p ramp 0→0.3 over 1500. Clean
(0 NaN), ~13.5 h. Config `nemotron_h_small_schedsamp_finetune8k_block.yaml`; test
driver `analysis/_schedsamp_test_block.sh`; outputs
`analysis/sweep_C_hybrid_schedsamp_block/`. Tested the **final** `iter_0002000`.

**Teacher-forcing ppl held at baseline the whole run** (val 171.7→168.9→174.1→172.3
@500/1000/1500/2000; guardrail docs 3203/1780/9843 = 162.4/262.4/107.3 ≈
pre-finetune 163.4/263.8/108.0). This is the one clear improvement over the
single-step runs — **no +10 ppl tax.**

**Generation (mild sampling, docs 666/1665/3589):**
- **doc 666:** strong **sustained locked ~1000 Hz tone** 4.5–9 s — a lock-in, ≈ or
  worse than the baseline's diffuse low band.
- **doc 1665:** sustained ~600 Hz band in the back half (moderate drift; the ground
  truth here is itself a low-frequency, quiet clip).
- **doc 3589:** **better** than baseline — richer harmonic back-half calls, weaker
  lock than `orig_mild`'s ~700 Hz band.
- **config-C / 666:** the aggressive sampling breaks the strong tone but leaves a
  persistent low band + scattered events, ≈ pre-finetune.
- Bigram diversity a wash (~0.98–0.995), as before.

**Conclusion:** block rollout at K=32 does **not** reliably fix the drift — it is the
best-behaved of the three scheduled-sampling variants (no ppl penalty, helps 1 of 3
docs) but still tone-locks on the other two. **Caveat:** K=32 ≈ 0.4 s is well below
the ~1 s / ~774-token timescale at which collapse actually sets in; K sequential
full forwards is intractable much longer on a 16 GB card without a KV-cached
generator, so this rules out the *cheap* version, not block rollout at large K.

**Overall (all three attempts): scheduled sampling — single-step temp 1.0,
single-step temp 0.6, and block K=32 — does not reliably solve the autoregressive
drift here. Stopping this line.** The production generation path remains the 32K
gpt_moe + config-C sampling.
