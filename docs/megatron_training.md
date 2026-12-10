# Megatron/Nemotron training track

An **opt-in, experimental** training track built on NVIDIA
[Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) (over
Megatron-Core and Transformer Engine). It adds multiple parallelism modes
(tensor / pipeline / context / expert) and low-precision compute (FP8, NVFP4) on
stock Nemotron / Megatron backbones, trained from scratch on the existing whale
tokens.

This track is **separate from and complementary to** the custom model and its
DistributedDataParallel path (see [the parallelization RFC](rfcs/paralleization-rfc.md),
PR #1). It does not modify or import `scripts/train.py`, `src/training/trainer.py`,
or `src/training/distributed.py`. The rationale, options, and kill criterion are
in [the track RFC](rfcs/megatron-nemotron-track-rfc.md). **It is proposed, not
accepted** — circulate the RFC before relying on this.

## When to use which track

| Goal | Track |
| :--- | :--- |
| Scale/extend the released custom model (NSA, Muon, MoE bias routing) | Custom + DDP (PR #1) |
| TP/PP/EP parallelism or FP8/FP4 compute on a standard architecture | This track |

## Hardware and precision

Low-precision compute is gated by GPU generation (Transformer Engine):

| `precision.mode` | Recipe | Runs on |
| :--- | :--- | :--- |
| `bf16` (default) | `bf16_mixed` | any CUDA GPU |
| `fp8` | `bf16_with_fp8_current_scaling_mixed` | **Hopper (H100) or newer** |
| `nvfp4` | `bf16_with_nvfp4_mixed` | **datacenter Blackwell (B200/GB200, SM100); consumer Blackwell (SM120/121) needs TE ≥ 2.22** — see "Precision: measured results & NVFP4 status" |

The team's Oregon State CoE HPC nodes are 8× H100 (Hopper), so the realistic
low-bit path there is **FP8**. The `nvfp4` configs are included and ready, but
**cannot be validated on H100** — they become usable the day Blackwell hardware
is available, with no code change.

## Student quickstart — what to run on an 8×H100 (80 GB) node

Prereq (once, inside the container): export the data —
`python scripts/export_megatron_dataset.py <an audio config> --output-prefix data/megatron/<name>`,
then point each config's `data.data_path` at that prefix. Every run below is:
`sbatch --nodes=1 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/<config>.yaml`.

**Try in this order:**

*① Smoke-test the pipeline first (tiny, minutes):*

| Config | Arch | ~Size | Seq | Prec | Parallelism |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `nemotron_dense_small` | dense | 98 M | 8K | bf16 | DP8 ← **start here** |
| `gpt_moe_small` | MoE | 155 M | 8K | bf16 | DP8 |
| `nemotron_h_nano_small` | hybrid | ~250 M | 8K | bf16 | DP8 |

*② Real models @ 32K, fp8:*

| Config | Arch | ~Size | Parallelism (world=8) |
| :--- | :--- | ---: | :--- |
| `nemotron_dense_large` | dense | 1.2 B | TP2/CP4 |
| `gpt_moe_h100x8` | MoE | ~3.6 B (16 exp) | TP2/CP2/EP2 |
| `nemotron_h_nano_h100x8` | hybrid | Nano preset (sharded) | TP2/CP2/EP2 |

*③ Max size for one node @ 32K, fp8 (fit is estimated — reduce size / raise sharding if OOM):*

| Config | Arch | ~Size | Parallelism |
| :--- | :--- | ---: | :--- |
| `nemotron_dense_H100_1node_max` | dense | ~6.5 B | TP8 |
| `gpt_moe_H100_1node_max` | MoE | ~13 B total | EP8/DP8 |
| `nemotron_h_nano_H100_1node_max` | hybrid | full Nano preset | TP2/EP4 |

**Multi-node only** (EP8 exceeds one node): `gpt_moe_large` → `--nodes=8`;
`nemotron_h_nano_large` → `--nodes=4`.

Start with `nemotron_dense_small` (DP-only, lowest risk) to shake out the
pyxis + container + data path, then work down the tiers. Sizes for the non-`small`
configs are estimates; the multi-GPU/SLURM paths are correct-by-construction but
have only been validated single-GPU. Hopper → bf16/fp8 (NVFP4 is Blackwell-only).

## Setup (full stack)

### Route A — NeMo container (recommended; everything prebuilt, zero dependency work)

Use **`nvcr.io/nvidia/nemo:26.10`**. It ships exactly the stack this code targets,
all matched by NVIDIA and already compiled — no pip installs, no `nvcc` builds:

| Component | Version in `nemo:26.10` |
| :--- | :--- |
| `megatron-bridge` | 0.7.1 (matches `megatron_recipe.py`) |
| `megatron-core` | 0.20.1 |
| `transformer-engine` | 2.21.0 |
| `mamba-ssm` / `causal-conv1d` / `fast-hadamard-transform` | 2.3.1 / 1.7.0 / 1.1.0 (Nemotron-H kernels) |
| `nvidia-modelopt`, `megatron-energon` | present, compatible |

```bash
docker run --gpus all -it --rm --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$PWD":/work -w /work -e PYTHONPATH=/work \
    nvcr.io/nvidia/nemo:26.10 bash
# inside — nothing to install:
torchrun --nproc_per_node=1 scripts/train_megatron.py configs/megatron/nemotron_dense_small.yaml
```

Requires the NVIDIA Container Toolkit on the host so `--gpus all` exposes the GPU.
On SLURM, use enroot/pyxis (`--container-image=nvcr.io#nvidia/nemo:26.10`).

**Pin to this tag.** The bundled `megatron-bridge` version moves with the NeMo
tag, and this code targets the `0.7.1` API — older tags (e.g. `25.09` ships
`0.1.0rc4`) will not work without code changes. If you move tags, re-check the
versions above.

### Routes B–D — bare metal (only if you can't use the NeMo container)

These build the source-only CUDA packages (TE, and for Nemotron-H mamba-ssm /
causal-conv1d / fast-hadamard-transform) yourself, so a **CUDA toolkit is
required**.

> ⚠️ The PyPI `nvidia-cuda-nvcc-cu12` wheel ships only `ptxas`, **not** the
> `nvcc` driver — pip wheels alone cannot build these. `scripts/setup_cuda_toolkit.sh`
> detects `nvcc`, sets `CUDA_HOME` + the Blackwell arch, verifies a compile, and
> aborts loudly if only `ptxas` is present. Note `fast-hadamard-transform`'s PyPI
> sdist fails to build — another reason to prefer the NeMo container.

A plain NGC `pytorch` container (`nvcr.io/nvidia/pytorch:<tag>`) has `nvcc` + TE
but needs `pip install megatron-bridge megatron-core` and the modelopt/Makefile
workarounds in "Reproduction gotchas" below.

### Route B — conda / micromamba (no root, bare metal)

```bash
micromamba install -c nvidia cuda-nvcc=12.8 cuda-cudart-dev cuda-cccl libcublas-dev
source scripts/setup_cuda_toolkit.sh      # finds nvcc, exports CUDA_HOME, verifies
pip install -e '.[megatron]'
```

### Route C — CUDA runfile to a user path (no root)

```bash
sh cuda_12.8.*_linux.run --toolkit --silent --toolkitpath="$HOME/cuda-12.8"
export CUDA_HOME="$HOME/cuda-12.8"
source scripts/setup_cuda_toolkit.sh
pip install -e '.[megatron]'
```

### Route D — system toolkit (needs root)

Install the distro CUDA toolkit (apt/yum) matching `torch.version.cuda`, then run
`source scripts/setup_cuda_toolkit.sh` and `pip install -e '.[megatron]'`.

Pick the CUDA version to match your torch build: `python -c "import torch;print(torch.version.cuda)"`.
On Blackwell the script sets `TORCH_CUDA_ARCH_LIST=12.0` / `CUDA_ARCHITECTURES=120`
so TE and the mamba kernels build for sm_120.

All commands below assume you are **inside the NeMo container** (Route A) — either
an interactive `docker run … nvcr.io/nvidia/nemo:26.10 bash` (single node) or via
`scripts/launch_slurm.sh`, which starts the container for you (SLURM). Nothing to
install.

## 1. Export the data (CPU; needs `megatron-core`, already in the container)

Megatron reads an indexed `.bin`/`.idx` dataset. Export reuses `AudioTokenDataset`,
so the tokens are identical to what the custom trainer sees (9-codebook
interleaving, +1024 per-codebook offsets, SEP/gap tokens, detector-score filter,
adjacency-aware concat). One Megatron *document* is emitted per concat-group;
Megatron handles sequence packing (no overlapping windows — matching the
parallelization RFC's recommendation).

```bash
# inside the NeMo container, from the repo root (PYTHONPATH=/work)
python scripts/export_megatron_dataset.py \
    configs/audio_medium_nsa_moe_sanctsound_humpback_dac_9cb_128k.yaml \
    --output-prefix data/megatron/sanctsound_humpback_dac_9cb
```

Any existing audio config works as the data source — only its `data` section and
`model.vocab_size` are read. Run once; then point a megatron config's
`data.data_path` at the output prefix.

## 2. Train

Backbones: `nemotron_dense` (plain decoder), `gpt_moe` (Megatron-Core MoE),
`nemotron_h_nano` (hybrid Mamba+attention+MoE). Each has a `small` config
(~85–155M, single-GPU, BF16) and a `large` config (~1B+, long context, FP8,
multi-GPU).

```bash
# single GPU, inside the container (torchrun even for 1 proc — pretrain() needs torch.distributed)
torchrun --nproc_per_node=1 scripts/train_megatron.py configs/megatron/nemotron_dense_small.yaml

# one 8-GPU node, inside the container (use an 8-GPU-fit config — see the 8×H100 table)
torchrun --nproc_per_node=8 scripts/train_megatron.py configs/megatron/gpt_moe_h100x8.yaml

# multi-node via SLURM — launcher starts the NeMo container for you (no interactive shell).
# gpt_moe_large is EP8 → needs 64 GPUs (8 nodes); match --nodes to the config.
sbatch --nodes=8 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/gpt_moe_large.yaml
```

## Available configurations

Six configs ship in `configs/megatron/` (3 backbones × 2 scales). All use
`vocab_size: 9219` (the flattened DAC stream). `small` = single-GPU-friendly,
BF16; `large` = cluster-scale, 32K context, FP8.

| Config | Layers × hidden (heads, ffn) | Seq len | MoE | Parallelism TP/PP/CP/EP (min GPUs) | Precision | ~Params | Tested |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | :--- |
| `nemotron_dense_small` | 12 × 768 (12, 3072) | 8192 | — | 1/1/1/1 (1) | bf16 | 98M* | ✅ full pretrain |
| `nemotron_dense_large` | 24 × 2048 (16, 8192) | 32768 | — | 2/1/4/1 (8) | fp8 | ~1.2B | ❌ |
| `gpt_moe_small` | 12 × 768 (12, 3072) | 8192 | 8 experts, top-2 | 1/1/1/1 (1) | bf16 | 155M* | ✅ full pretrain |
| `gpt_moe_large` | 24 × 2048 (16, 8192) | 32768 | 16 experts, top-2 | 2/1/4/8 (≥64) | fp8 | several B | ❌ |
| `nemotron_h_nano_small` | Nano recipe (Mamba+attn+MoE); 52 × 2688, 128 exp | 8192 | recipe | 1/1/1/1 (1) | bf16 | >10B | ⚠ builds; run on cluster |
| `nemotron_h_nano_large` | Nano recipe | 32768 | recipe | 2/1/2/8 (≥16) | fp8 | >10B | ⚠ builds; run on cluster |

\* measured; `large` figures are estimates. For `nemotron_h_nano`, depth/width come
from the Megatron-Bridge Nano recipe (52 layers, 128 experts — a cluster-scale
model); only `vocab_size` and `seq_length` are overridden. "⚠ builds" = the config
constructs a real `HybridModelProvider` and the Mamba kernels are present in
`nemo:26.10`, but the preset is too large to train on one 16 GB GPU — run it on
the multi-GPU cluster. See "Validated in the supported container" below.

## Configuration reference

A config is one YAML in `configs/megatron/`. To change a run you **edit the YAML**
(or copy one to a new name) — `scripts/train_megatron.py` and
`scripts/launch_slurm.sh` only take a config path; they read everything else from
the file. Fields map directly onto `src/training/megatron_recipe.py`.

```yaml
backbone: nemotron_dense      # nemotron_dense | gpt_moe | nemotron_h_nano
scale: small                  # label only (small|large); dimensions come from model:

model:
  vocab_size: 9219            # flattened DAC vocab — keep at 9219
  seq_length: 8192            # tokens per sample (≈ seq/775 s of audio)
  num_layers: 12
  hidden_size: 768
  num_attention_heads: 12     # must divide hidden_size
  ffn_hidden_size: 3072
  # gpt_moe only:
  num_moe_experts: 8
  moe_router_topk: 2
  moe_ffn_hidden_size: 768
  # nemotron_h_nano: omit the width fields — the recipe supplies them;
  # only vocab_size and seq_length are overridden.

parallelism:                  # see "Parallelism & SLURM" below for the sizing rule
  tensor_model_parallel_size: 1       # TP: split each layer across GPUs
  pipeline_model_parallel_size: 1     # PP: split layers into stages
  context_parallel_size: 1            # CP: split the sequence (long context)
  expert_model_parallel_size: 1       # EP: shard MoE experts (gpt_moe/H only)

precision:
  mode: bf16                  # bf16 (any GPU) | fp8 (Hopper+) | nvfp4 (Blackwell)
  # or: recipe: <megatron-bridge recipe name>   # raw override, bypasses mode
  # disable_rht: true         # nvfp4 only: needed on consumer Blackwell SM120/121
  #                           # with TE < 2.22 (see "NVFP4 on consumer Blackwell")
  # overrides: {...}          # set any MixedPrecisionConfig attribute directly

training:
  train_iters: 20000
  micro_batch_size: 1         # sequences per GPU per step
  global_batch_size: 32       # total per optimizer step (see batch rule below)
  lr: 3.0e-4                  # optional; defaults lr=3e-4, min_lr=lr*0.1, wd=0.1
  warmup_iters: 200           # optional; default = train_iters // 100
  weight_decay: 0.1           # optional
  seed: 1234                  # optional

data:
  data_path: data/megatron/sanctsound_humpback_dac_9cb   # export prefix (no .bin/.idx)
  split: "99,1,0"             # optional train,val,test %; use "100,0,0" for tiny sets
  dataloader_type: single     # optional

output:
  dir: runs/megatron_nemotron_dense_small
```

Only `backbone`, `model.vocab_size`, `model.seq_length`, `data.data_path`, and the
`parallelism`/`precision` blocks are commonly edited. Everything with "optional"
has a working default in `megatron_recipe.py`.

To make a variant, copy a shipped config and edit it — no code changes needed:

```bash
cp configs/megatron/nemotron_dense_small.yaml configs/megatron/my_dense_tp4.yaml
# edit in my_dense_tp4.yaml:
#   precision.mode: fp8                          # H100+
#   parallelism.tensor_model_parallel_size: 4    # others stay 1
#   data.data_path: data/megatron/<your_export>
GPUS_PER_NODE=4 sbatch --nodes=1 --gres=gpu:4 scripts/launch_slurm.sh configs/megatron/my_dense_tp4.yaml
```

## Parallelism & SLURM

Parallelism is **not** a launcher flag — it lives in the config's `parallelism:`
block. The launcher only decides how many GPUs exist; the YAML decides how they
are used. They must agree:

```
world_size = (--nodes) × GPUS_PER_NODE = TP × PP × CP × DP
```

- `DP` (data parallel) is **implicit**: `DP = world_size / (TP × PP × CP)`. It
  must be a whole number ≥ 1.
- For MoE, `EP` (expert parallel) must **divide `DP`**.
- `global_batch_size` must be divisible by `DP × micro_batch_size` (the remainder
  becomes gradient-accumulation steps).

`scripts/launch_slurm.sh` takes `--nodes`/`--gres` from `sbatch` and
`GPUS_PER_NODE` from the environment (default 8), starts the NeMo container
(`NEMO_IMAGE`, default `nvcr.io#nvidia/nemo:26.10`) on each node via pyxis,
mounts the repo at `/work`, and runs one `torchrun` per node. Nothing is
installed on the cluster. To run the *same* model at a *different* parallelism,
edit the YAML's `parallelism:` block and resubmit — no launcher change.

Worked examples (8 GPUs/node):

```bash
# 1 node, 8 GPUs, pure tensor parallel  → set TP=8, PP=CP=EP=1, DP=1
#   parallelism: {tensor_model_parallel_size: 8, ...: 1}
sbatch --nodes=1 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/nemotron_dense_large.yaml

# 1 node, 8 GPUs, data parallel only    → TP=PP=CP=EP=1, DP=8
#   parallelism: {all sizes: 1}   (global_batch_size must be divisible by 8)
sbatch --nodes=1 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/nemotron_dense_small.yaml

# 2 nodes, 16 GPUs, TP=4 × PP=2 → DP=2
#   parallelism: {tensor_model_parallel_size: 4, pipeline_model_parallel_size: 2}
sbatch --nodes=2 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/nemotron_dense_large.yaml

# 2 nodes, 16 GPUs, MoE with TP=2 × CP=2 → DP=4, then EP=4
#   parallelism: {tensor_model_parallel_size: 2, context_parallel_size: 2,
#                 expert_model_parallel_size: 4}
sbatch --nodes=2 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/gpt_moe_large.yaml

# fewer than 8 GPUs/node: override GPUS_PER_NODE
GPUS_PER_NODE=4 sbatch --nodes=1 --gres=gpu:4 scripts/launch_slurm.sh <config>

# different container tag / prebuilt .sqsh:
NEMO_IMAGE=/shared/images/nemo_26.10.sqsh sbatch --nodes=2 --gres=gpu:8 scripts/launch_slurm.sh <config>
```

### Single 8×H100 (80 GB) node — run every architecture

Hopper → use **bf16 or fp8** (NVFP4 is Blackwell-only). First export the data once
(inside the container), then submit any of these on one 8-GPU node. Each config's
`parallelism` already satisfies `world_size = 8 = TP×PP×CP×DP` with `EP | DP`:

| Config | Parallelism (TP/PP/CP/EP → DP) | Precision | sbatch |
| :--- | :--- | :--- | :--- |
| `nemotron_dense_small` | 1/1/1/1 → DP8 | bf16 | `sbatch --nodes=1 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/nemotron_dense_small.yaml` |
| `gpt_moe_small` | 1/1/1/1 → DP8 | bf16 | `… configs/megatron/gpt_moe_small.yaml` |
| `nemotron_h_nano_small` | 1/1/1/1 → DP8 | bf16 | `… configs/megatron/nemotron_h_nano_small.yaml` |
| `nemotron_dense_large` | 2/1/4/1 → DP1 | fp8 | `… configs/megatron/nemotron_dense_large.yaml` |
| `gpt_moe_h100x8` | 2/1/2/2 → DP2 | fp8 | `… configs/megatron/gpt_moe_h100x8.yaml` |
| `nemotron_h_nano_h100x8` | 2/1/2/2 → DP2 | fp8 | `… configs/megatron/nemotron_h_nano_h100x8.yaml` |

(`sbatch --nodes=1 --gres=gpu:8` prefix on all; `GPUS_PER_NODE` defaults to 8.)

**Max-size single-node variants** (one per architecture, 32K, fp8, sized to use the
full 8×80 GB node): `nemotron_dense_H100_1node_max` (~6.5 B, TP8), `gpt_moe_H100_1node_max`
(64 experts, EP8/DP8, ~13 B total), `nemotron_h_nano_H100_1node_max` (full Nano preset,
TP2/EP4, + full-iteration CUDA graph). These push model size as far as the node allows
and use full activation recompute. **Their exact fit is estimated, not validated** — if a
run OOMs, reduce `num_layers`/`hidden_size`/`num_moe_experts` or increase sharding
(TP/EP/PP). Submit like the others:
`sbatch --nodes=1 --gres=gpu:8 scripts/launch_slurm.sh configs/megatron/<name>.yaml`.

**Not single-node:** the shipped `gpt_moe_large` (EP8 → needs **64 GPUs** / 8 nodes)
and `nemotron_h_nano_large` (EP8 → **32 GPUs** / 4 nodes) are cluster-scale targets.
For one 8×H100 node use the `*_h100x8` variants above; for multi-node, submit the
`*_large` configs with matching `--nodes`.

> **Unvalidated:** these multi-GPU/SLURM paths are correct-by-construction (the
> parallelism math fits 8 GPUs) but have only been run single-GPU here — the first
> 8×H100 submit is the real test. Start with `nemotron_dense_small` (DP-only,
> lowest risk) to shake out the pyxis+container+data path before the TP/CP/EP ones.

### Running on SLURM without pyxis

`launch_slurm.sh` uses pyxis (`--container-image`/`--container-mounts`), standard
on NVIDIA HPC. If your cluster lacks it, run the container yourself per node with
enroot or Singularity/Apptainer and invoke the same `torchrun … scripts/train_megatron.py`
inside it. Minimal Apptainer example (one node):

```bash
apptainer exec --nv --bind "$PWD":/work --pwd /work \
    docker://nvcr.io/nvidia/nemo:26.10 \
    bash -c 'PYTHONPATH=/work torchrun --nproc_per_node=8 \
             scripts/train_megatron.py configs/megatron/gpt_moe_large.yaml'
```

The shipped `large` configs already set non-trivial parallelism:
`nemotron_dense_large` uses TP2/CP4 (TP·PP·CP = 8, so 8 GPUs → DP=1), while
`gpt_moe_large` adds EP8, which requires DP divisible by 8 → **≥ 64 GPUs**
(8 nodes). These are cluster-scale targets; drop EP (and TP/CP) to fit whatever
you actually request — e.g. set `expert_model_parallel_size` to a value that
divides your DP, or 1 to disable expert parallelism.

## Verification (from the RFC)

1. **Export round-trip** — exported tokens for a sample match `AudioTokenDataset`.
2. **Dry build** — each config takes one fwd/bwd step on one GPU in BF16.
3. **FP8 on H100** — stable ≥ 1,000 steps; record audio-seconds/GPU-hour.
4. **Multi-node** — a `large` config across ≥ 2 nodes; checkpoints save/resume.
5. **Comparison** — equal GPU-hours vs the custom+DDP baseline; compare NLL/sec.
6. **NVFP4** — validate on Blackwell when available.

## Validated run (2026-12-02, NGC pytorch:25.09, RTX 5070 Ti / Blackwell)

Confirmed on real Blackwell hardware via Route A (container, TE 2.7.0 prebuilt):

- Data export + round-trip (`.bin/.idx` ↔ `AudioTokenDataset`): **exact**.
- `build_config()` builds a real `ConfigContainer` for the **dense** and
  **gpt_moe** backbones (`GPTModelProvider` + `MixedPrecisionConfig` +
  `GPTDatasetConfig` + `NullTokenizer`).
- A **5-step FP8 train loop** (fwd+bwd+optimizer) ran through megatron-bridge's
  `GPTModelProvider` on the exported tokens (`fp8="hybrid"`, `tensorwise`).
- **Full `pretrain()` ran end to end** via `torchrun --nproc_per_node=1
  scripts/train_megatron.py`: the real `GPTDataset` built **186 samples** from the
  exported `.bin/.idx`, trained 5 iters with the FP8 distributed optimizer
  (`fp8_param_gather=True`), and saved a `torch_dist` checkpoint at iter 5. This
  exercises the real dataloader/sampler/`forward_step` path (on synthetic tokens
  — swap in a real whale-token export to make it a real run).
- **Both GPT backbones trained at their shipped `small` dimensions** (12 layers /
  768-dim, seq 8192), single-GPU, full `pretrain()`, RC=0, checkpoint saved:
  `nemotron_dense_small` (98.4M params) and `gpt_moe_small` (155.2M params,
  8 experts, EP=1). `nemotron_h_nano` and the `large` configs (multi-GPU,
  32K-context) remain unrun here.

Reproduction gotchas found in this container (NGC 25.09; newer containers may
need fewer):

- **Upgrade modelopt:** the container ships `nvidia-modelopt` 0.33, but
  megatron-bridge 0.7.1's `gpt_step`/`eval` need ≥ 0.48 — `pip install -U --no-deps
  nvidia-modelopt`. (If you can't, `--forward-step src.training.megatron_forward:forward_step`
  stubs the distillation import for `gpt_step` only.)
- **Dataset helpers Makefile:** the pip `megatron-core` wheel ships the prebuilt
  `helpers_cpp*.so` but not the `Makefile` that `initialize_megatron` runs; drop a
  standard datasets `Makefile` in `megatron/core/datasets/` so `make` is a no-op.
- **Tiny val splits churn:** with a very small dataset, a 1% validation split makes
  `GPTDataset` spin building eval samples; for smoke tests use `split: "100,0,0"`.
  Real whale data (hundreds of thousands of files) does not hit this.
- **TE path shim:** megatron-core 0.20.1 imports `transformer_engine.pytorch.quantized_tensor`,
  which TE 2.7.0 moved to `...pytorch.tensor.quantized_tensor`. If you hit this,
  add a one-line compat module re-exporting `QuantizedTensor`.
- **Skip the broken Mamba build for dense/MoE:** `pip install --no-deps megatron-bridge`
  then add its pure-Python deps (`hydra-core omegaconf datasets accelerate
  transformers`), avoiding `fast-hadamard-transform`'s source build.
- **Nemotron-H** additionally needs `megatron-energon` and the Mamba/causal-conv1d
  kernels (which require a working `nvcc`); use a container/toolchain where those
  build.
- **Standalone model build** (outside `pretrain()`): call `provider.finalize()`,
  set `provider._pg_collection = ProcessGroupCollection.use_mpu_process_groups()`,
  and set `gradient_accumulation_fusion=False` (the DDP wrapper otherwise supplies
  `main_grad`). `pretrain()` handles all three for you.

## Validated in the supported container (`nemo:26.10`, RTX 5070 Ti / Blackwell)

Re-run in the recommended NeMo container with **no installs, no builds, and none
of the pytorch-container workarounds** (modelopt upgrade / Makefile / TE shim /
`--forward-step` were all unnecessary):

- `build_config()` builds a real ConfigContainer for **all three** backbones —
  `nemotron_dense` and `gpt_moe` (`GPTModelProvider`) and `nemotron_h_nano`
  (`HybridModelProvider`, full Nano preset: 52 layers, 128 experts).
- Full `pretrain()` of `nemotron_dense_small` (98.4M) and `gpt_moe_small`
  (155.2M, 8 experts) at shipped dims — RC=0, `torch_dist` checkpoints saved.
- The Mamba kernels (`mamba-ssm`, `causal-conv1d`, `fast-hadamard-transform`) are
  present and import.

**Nemotron-H training was not run on this single 16 GB card:** the Nano preset is
cluster-scale (52 layers / 128 experts, well over 10B params), and shrinking a
preset to single-GPU size fights its internal MoE/hybrid-pattern invariants.
Run it at preset scale on the multi-GPU cluster (it is the long-context backbone
this track exists for). Everything needed for that is present and matched in
`nemo:26.10`.

## Precision: measured results & NVFP4 status

Real-data runs of `nemotron_dense_small` (98.4M, seq 8192) on 2,668 real humpback
files (55.9M tokens), single RTX 5070 Ti, 200 iters, same seed — in `nemo:26.10`:

| precision | steady-state | speedup | loss (iter10 → iter200) |
| :--- | ---: | ---: | :--- |
| bf16 | 1190 ms/iter | 1.00× | 9.017 → 7.576 |
| fp8  | 1042 ms/iter | 1.14× | 9.017 → 7.649 |
| nvfp4 (RHT off) | 1028 ms/iter | 1.16× | 9.016 → 7.551 |

All three learn the real distribution (loss falling from ~9.13 = `ln(9219)`, vs a
flat ~9.17 on synthetic random tokens). **FP8 is ~1.14× faster, NVFP4 ~1.16×, both
with loss on par with bf16** (within ±0.07). The speedup grows with model size; at
this 98M scale it is already positive.

### NVFP4 on consumer Blackwell (SM120/121) — needs RHT disabled

NVFP4 with RHT **enabled** aborts on SM120/121 in `nemo:26.10` (TE 2.21):
`quantize_transpose_nvfp4.cuh ... Assertion failed: rht_matrix != nullptr`. This is
a known NVIDIA Transformer Engine bug — the scale-type dispatch wrapper (TE #3325)
drops the RHT matrix on the SM120/121 path (#3300) — **fixed upstream in TE PR
[#3669](https://github.com/NVIDIA/TransformerEngine/pull/3669), shipping in TE ≥ 2.22**
(not yet in any released NGC container; even `pytorch:26.11` ships TE 2.21).

**Workaround that works today (used for the NVFP4 row above):** disable RHT, which
is what TE 2.22's support matrix prescribes for SM12x anyway. Set in the config:

```yaml
precision: {mode: nvfp4, disable_rht: true}
```

`train_megatron.py` then subclasses `NVFP4BlockScaling` to default `disable_rht=True`
before training (Megatron-Core hardcodes `NVFP4BlockScaling()`, so it cannot be set
purely from config). Opt-in, off by default, and a no-op where unneeded.

**Who needs this:**
- **H100 cluster: N/A** — Hopper uses FP8, not NVFP4.
- **Datacenter Blackwell (SM100, B200/GB200): try `nvfp4` without `disable_rht`
  first** — this bug is SM12x-specific, so RHT-enabled NVFP4 likely works on SM100.
- **Consumer Blackwell (SM120/121, RTX 50-series): set `disable_rht: true`** (or use
  a future TE ≥ 2.22 build for RHT-enabled NVFP4).

`precision.overrides` (sets arbitrary `MixedPrecisionConfig` attributes) cannot fix
this on its own, because the recipe is constructed inside Megatron-Core, not from
that config — hence the dedicated `disable_rht` flag.

### Cross-model smoke results — low precision is GEMM-shape dependent

Single RTX 5070 Ti, real humpback data, seq 2048, 60 iters, same seed. Throughput
is relative to bf16 (>1 = faster); all precisions that ran reached matching loss.

| model | params | bf16 | fp8 | nvfp4 |
| :--- | ---: | ---: | ---: | ---: |
| dense | 98M (seq 8192) | 1.00× | 1.14× | 1.16× |
| dense | 487M | 1.00× | 1.09× | 1.26× |
| gpt_moe (8 experts) | 155M | 1.00× | 0.91× | 0.56× |
| nemotron_h (Mamba hybrid) | 258M | 1.00× | 0.84× | ✗ GEMM unsupported |

**Takeaway: low precision only speeds up large dense GEMMs.** NVFP4 scales up with
dense size (1.16× → 1.26×) but is *slower* on the small-expert MoE and fails on the
narrow hybrid — quantization/dispatch overhead dominates small GEMMs, and NVFP4 is
the most shape-sensitive (needs aligned dims). FP8 ran everywhere but only wins on
large dense. At real cluster scale (large expert/attention GEMMs) the balance shifts
toward low precision, but "faster" is never automatic — it depends on GEMM size.
These are tiny smoke configs (seq 2048, 60 iters), not representative of convergence.

**Nemotron-H on consumer Blackwell (SM120/121)** additionally needs, in the config's
`model:` block: `moe_token_dispatcher_type: alltoall` and
`moe_flex_dispatcher_backend: null` (the default HybridEP flex backend is unsupported
on SM12x). Any `model.*` key in a config is now applied to the provider, so the
cluster-scale Nano preset can be shrunk (narrow `hidden_size`, fewer
`num_moe_experts`) to fit a single GPU for testing.

### Long context (32K) on 16 GB

Smoke runs at seq 32768 (real humpback data, full activation recompute, single
RTX 5070 Ti):

| architecture | fits 32K on 16 GB? | notes |
| :--- | :--- | :--- |
| dense | ✅ | 345M bf16 @ ~19.5 s/iter; size-matched 16L: nvfp4 1.13× bf16, loss 8.66 |
| gpt_moe | ✅ | 12L/768 8-expert: bf16 7.2 s/iter, nvfp4 7.0 s (1.03×), loss 8.66 |
| nemotron_h (hybrid) | ❌ | activation/capture-bound — see below |

Long context needs activation recompute. For dense/MoE, set in the config `model:`
block: `recompute_granularity: full`, `recompute_method: uniform`,
`recompute_num_layers: 1`. Also set `training.use_distributed_optimizer: false` on
a single GPU (no benefit, and its reduce-scatter buffers waste memory), and export
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**Nemotron-H at 32K does not fit a 16 GB card.** `full` recompute on the hybrid
requires `cuda_graph_impl: full_iteration` (setting it also auto-disables NaN-in-loss
checking and needs `cuda_graph_modules: []`), but that captures the whole fwd+bwd
iteration into one graph and OOMs *at capture* — it's a throughput feature, not a
memory one. `selective` recompute only covers attention (useless for a Mamba-heavy
stack). So neither no-recompute (OOM) nor full-recompute (CUDA-graph capture OOM)
fits, even at ~108M params. Run the hybrid at long context on the multi-GPU cluster
(more VRAM), where Mamba's linear scaling pays off; on 16 GB it runs only at short
context (validated at seq 2048, bf16/fp8).

### Getting TE ≥ 2.22 (for RHT-enabled NVFP4 on SM12x)

No released NGC container ships it yet. Options: pull the rolling `nvcr.io/nvidia/nemo:dev`
tag (may bundle a TE dev build with #3669; moving target), or build Transformer
Engine from source (main branch) against the container's torch. Not required for
datacenter Blackwell or for the `disable_rht` path above.

## Version caveat

Megatron-Bridge's config API (field names on `ConfigContainer`,
`GPTModelProvider`, `MixedPrecisionConfig`, and the Nemotron-H recipe symbol)
moves between releases. `src/training/megatron_recipe.py` targets the field
names documented at the time of writing and resolves the Nemotron-H recipe and
the `forward_step` function defensively. Confirm these against your installed
version before the first real run (RFC verification item). `train_megatron.py`
accepts `--forward-step module.path:function` to override without editing code.

## What does not carry over

The custom NSA compressed attention, the Muon optimizer, and DeepSeek-style MoE
bias routing are not part of Megatron-Core. This track uses stock attention,
Megatron's distributed optimizer, and standard MoE routing. The custom model
remains the home for that research.
