# RFC: A Megatron/Nemotron training track for Project DoLittle

| Field | Value |
| :---- | :---- |
| Author | Ken Janik (CAIRN Institute) |
| Date | 2026-12-02 |
| Status | proposed |
| Decision Date | TBD [team] / TBD [partner] |
| Deciders | team members + project partner |
| Superseded By | — |

## Problem and Context

Project DoLittle trains a generative "audio language model" on humpback whale
recordings. Raw SanctSound hydrophone audio is turned into discrete tokens by
the Descript Audio Codec (DAC): each ~11.6 ms frame becomes 9 tokens, one per
residual-vector-quantization (RVQ) codebook. The current model **flattens** the
9 codebooks into a single stream (775 tokens/sec; a 13 s window is 10,240
tokens) and predicts the next token with a custom PyTorch decoder
(`src/model/transformer.py`), trained on one GPU by `src/training/trainer.py`.

The [parallelization RFC](paralleization-rfc.md) addresses the single-GPU
bottleneck by choosing **Option A** — add PyTorch DistributedDataParallel (DDP)
to the existing model (PR #1) — with an optional MusicGen *delay pattern* and
Meta's AudioCraft as a fallback. That decision is about scaling the **custom
model** the team owns.

This RFC is about a **separate, additive question**: should the project also
have a training track built on NVIDIA's production stack
([Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) over
Megatron-Core and Transformer Engine), so that experiments can use

- **multiple parallelism modes** beyond DDP data-parallel — tensor (TP),
  pipeline (PP), context (CP), and expert (EP) parallelism; and
- **low-precision compute** — FP8 on the team's H100 (Hopper) nodes, and
  NVFP4/FP8 on Blackwell (B200/GB200) when available —

on a stock **Nemotron/Megatron** backbone, from scratch, over the existing whale
tokens?

This is **not** a proposal to replace Option A. The DDP path remains the way to
scale and extend the released custom model (NSA compressed attention, Muon,
MoE bias routing — none of which exist in Megatron-Core). The Megatron track is
a parallel exploration whose purpose is to answer: *does a production-grade
parallel + low-bit stack on a standard architecture train the whale data faster
or further than the custom model can, and is it worth maintaining?*

**If we do nothing here,** the project keeps exactly one training codebase
(custom + DDP). That is a fine outcome if the DDP path meets the team's
throughput and quality goals this term; this RFC only adds an option to compare
against, not an obligation.

## Non-goals

- Replacing the custom model, its checkpoints, configs, or evaluation scripts.
- Touching `scripts/train.py`, `src/training/trainer.py`, or the DDP helpers in
  PR #1's `src/training/distributed.py`. The two tracks stay physically
  separate — a new entrypoint, a new recipe module, new configs, new docs.
- The MusicGen delay pattern. This track targets the **current flattened**
  9-codebook stream only; a delay pattern would require per-codebook
  embedding/output heads that a stock Megatron GPT backbone does not provide
  (the same surgery the parallelization RFC budgets at ~1–2 weeks). If the team
  adopts the delay pattern, this track's export format would need to be
  revisited; that is explicitly out of scope here.

## Options

### Option A: Megatron-Bridge (recommended)

Add an optional dependency group and a self-contained track:

- `scripts/export_megatron_dataset.py` — re-exports the existing tokenized audio
  to the Megatron indexed (`.bin`/`.idx`) format, reproducing the data logic
  already in `src/data/dataset.py`: 9-codebook interleaving with per-codebook
  `+1024` offsets, `SEP`/gap boundary tokens, detector-score filtering, and
  adjacency-aware concatenation. Runs on CPU; no framework or GPU needed.
- `configs/megatron/` — six YAMLs (three backbones × {small, large}) in the
  existing `configs/` style, selecting `vocab_size: 9219`, the context length,
  a `precision` block (`bf16` | `fp8` | `nvfp4`), and parallelism dims.
- `src/training/megatron_recipe.py` — maps a YAML to a Megatron-Bridge recipe
  and `MixedPrecisionConfig`.
- `scripts/train_megatron.py` — entrypoint mirroring the current CLI.
- `scripts/launch_slurm.sh` — multi-node launcher that runs inside the supported
  NeMo container via pyxis (no cluster-side installs).

**Supported runtime:** the NeMo container `nvcr.io/nvidia/nemo:26.10`, which ships
the matched, prebuilt stack (megatron-bridge 0.7.1, megatron-core 0.20.1,
Transformer Engine 2.21, and the Nemotron-H Mamba kernels). Setup, config
reference, and SLURM usage are in `docs/megatron_training.md`.

**Backbones (all three supported):** `nemotron_dense` (plain decoder, simplest
to run and debug, long context via CP), `gpt_moe` (Megatron-Core MoE, mirrors
the existing expert-routing design, EP + CP), and `nemotron_h_nano` (hybrid
Mamba2 + attention + MoE; best fit for the 128K-context goal via linear
scaling). Each ships a **small** config (~85M–350M, parallelism dims = 1, runs
at today's scale) and a **large** config (1B+, where TP/PP/EP/CP pay off).

- **Benefits:** Battle-tested parallelism (TP/PP/CP/EP + FSDP/HSDP) and TE
  low-precision (FP8 on Hopper; NVFP4 on Blackwell) without writing kernels.
  SLURM/k8s launchers and distributed checkpointing included. Keeps the existing
  token files — only a one-time re-export is needed.
- **Costs:** Heavy optional dependency (megatron-core, transformer-engine,
  megatron-bridge). Uses a stock architecture, so the custom NSA/Muon/MoE-bias
  work does **not** carry over. At the current ~85M scale, TP/PP/EP are pure
  overhead — the value only appears once the backbone is scaled up. NVFP4 is
  unverifiable on the team's H100 cluster (needs Blackwell).
- **Right choice when:** the team wants a production parallel + low-bit baseline
  on a standard architecture to benchmark the custom model against, and is
  willing to carry the dependency.

### Option B: Legacy NeMo

Same Megatron-Core capabilities via the older NeMo framework. Set aside:
Megatron-Bridge supersedes it for new work and has a cleaner recipe/config
surface and direct HF↔Megatron checkpoint conversion.

### Option C: Do nothing (keep only the custom + DDP track)

Keep one codebase. Right choice if the DDP path meets the term's goals; the cost
is no production-stack comparison and no FP8/FP4 compute path.

## Analysis

**Hardware reality.** The team's Oregon State CoE HPC nodes are 8× H100
(Hopper, 80 GB, full cards). Per NVIDIA's low-precision guidance, **FP8 runs on
Hopper; NVFP4/FP4 requires Blackwell** and Transformer Engine ≥ 2.7. So on the
current cluster the realistic low-bit win is **FP8**. This track still carries a
full `nvfp4` recipe and a Blackwell launcher (per project direction), clearly
gated and documented as unvalidated on OSU HPC, so the capability is ready the
day Blackwell hardware is.

**Parallelism value vs scale.** DDP (Option A of the parallelization RFC)
already extracts near-linear data-parallel speedup at the current model size.
TP/PP/EP/CP matter when a single model no longer fits one GPU or when sequence
length dominates — i.e. the 1B+ `large` configs and 128K context. The `small`
configs exist so the track is runnable and testable today with all parallelism
dims at 1.

**Comparability.** To keep results directly comparable to the DDP baseline, this
track adopts the parallelization RFC's acceptance metrics: steps/sec and
**audio-seconds trained per GPU-hour**, and a correctness check (same global
batch and seed → training loss agreeing within run-to-run noise). Per-token
perplexity is compared only within the same token format.

**Maintainability.** Two tracks is a real cost. This is mitigated by physical
separation (no shared code paths beyond one additive `pyproject.toml` group) and
by treating the Megatron track as an experiment with an explicit kill criterion
(below), not a second production system by default.

## Recommendation and Verification Plan

Adopt **Option A** as an opt-in experimental track, kept physically separate
from the custom + DDP path.

**Milestone 1 — runs at all (no cluster needed for steps 1–2):**

1. *Export:* `export_megatron_dataset.py` reproduces the token stream — a
   round-trip test confirms the Megatron-indexed tokens for a sample match what
   `AudioTokenDataset` yields for the same files (interleaving, offsets,
   `SEP`/gap, score filter).
2. *Dry build:* each of the six configs instantiates a model and takes one
   forward/backward step on a single GPU in BF16.
3. *FP8 on H100:* the `fp8` precision path trains stably for ≥ 1,000 steps on
   one H100 node; record audio-seconds/GPU-hour vs the BF16 run.

**Milestone 2 — parallel + low-bit:**

4. *Multi-node:* a `large` config trains across ≥ 2 nodes with TP/PP/EP as
   configured; distributed checkpoints save and resume.
5. *Comparison:* train a `small` Megatron config and the custom+DDP baseline for
   equal GPU-hours on the same split; compare NLL per second of audio.
6. *NVFP4:* when Blackwell hardware is available, validate the `nvfp4` recipe
   for numerical stability against the FP8/BF16 runs.

**Kill criterion:** if, at equal GPU-hours, no Megatron backbone beats the
custom+DDP baseline on NLL-per-second, and no team member is relying on the
production stack's features, retire this track and keep one codebase.

## Constraints

- **CAIRN code, Apache 2.0.** Keep the LICENSE and NOTICE; mark changed files.
  All new files are additive.
- **Dependencies.** megatron-core / megatron-bridge (Apache 2.0) and
  Transformer Engine (Apache 2.0) are license-compatible; add them to NOTICE.
- **Dataset terms.** Unchanged — the export reads the same tokens under the same
  terms; no new data is introduced.
- **From scratch.** No pretrained Nemotron weights are used (text vocab, wrong
  domain); the backbone is a config, not a checkpoint. CC-BY-NC weight terms do
  not apply.

## Delegation and Validation

- **Drafted with AI (Claude, Anthropic):** reading the repo's training/data code
  and PR #1 to scope the separation boundary; confirming the current
  Megatron-Bridge / Transformer Engine precision support and the Hopper-vs-
  Blackwell FP8/FP4 split against NVIDIA docs; this draft.
- **To validate by hand before acceptance:** the audio-seconds/GPU-hour
  arithmetic once real runs exist; the Megatron-Bridge recipe API against the
  installed version; the FP8-on-H100 stability claim.

## Decision

Proposed, 2026-12-02. Pending team and project-partner review.
