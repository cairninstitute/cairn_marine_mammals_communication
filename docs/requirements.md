Problem Statement:
We cannot talk to whales or other marine life. As hard as our human vocal cords try, they simply stare vacantly back at us. The evidence is clear: have you tried talking to a whale? Checkmate.

But we truly lack communication with marine life. We know that these animals are intelligent. They can be trained, they can love, they can grieve, and they live completely differently from humans. 
Our work, training a machine learning model to approximate the communication of these animals, will get us closer to understanding them. 
Before, we could only play back audio that had previously been captured or recorded. 
With this project, we will be able to create fresh calls and pave the way for a future where we may conduct true conversations with marine life.
Every extra second we can generate is another second of a conversation.

Functional:
Must produce an audio file.
The produced audio file should fit within the upper and lower bounds of our hydrophone data.


Non-Functional:
Generated whale sounds should sound like whale sounds.
Generating the audio file should take less than 5 minutes to generate.
The generated audio file should be at least 3 seconds; our current goal is 15 seconds.
Passes the grade_audio_quality.py file with a C, preferably an A.


Constraints:
Must be able to run on the OSU HPC Cluster
All data needs to be in one place to run

# Requirements

## Problem statement

No one can hold a conversation with a whale. All we can do is play back calls that someone has already recorded. Marine mammals are intelligent and social, and they communicate in ways we barely understand. A model that can produce *new* calls that stay true to real ones is a step toward studying that communication, and in the long run toward interacting with it.

Project DoLittle trains autoregressive audio language models on humpback whale song from NOAA's SanctSound hydrophones. The audio is compressed into tokens by a 9-codebook Descript Audio Codec (DAC). We inherited the code, a tokenized dataset and three released checkpoints (10k, 32k and 128k context) from the CAIRN Institute. This term's goal is **recreation first, then expansion**:

1. **Recreate:** run the inherited pipeline end to end on infrastructure the team controls (OSU HPC), and generate whale audio from a model we trained ourselves.
2. **Expand:** improve the model so its continuations are longer and keep the structure of real song. Today the audio sounds whale-like, but the call pattern is wrong.

Users: bioacoustics researchers and open-source ML engineers who want a humpback vocal model they can reproduce, fine-tune, probe and generate from.

## Functional requirements

| ID | Requirement | Acceptance criterion / test |
|---|---|---|
| F1 | Given a checkpoint and a prompt (a tokenized `.npy` file, or one chosen by score from `chunk_scores.csv`), the system generates a continuation and writes it as a WAV file. | `scripts/generate_dac_9cb_unified.py --decode-audio generated` writes one readable `generated_*.wav` per prompt (44.1 kHz mono). Script `--help`: `tests/test_scripts.py`. Checkpoint load path: CI "Walking Skeleton" step. |
| F2 | Generated audio stays inside the frequency band of the training data. | At least 90% of the spectral energy of each `generated_*.wav` falls between 80 Hz and 20 kHz, the band applied in preprocessing (`process_sanctsound_humpback.py`). Measured with `scripts/analyze_generation_quality.py`. |
| F3 | Train a model from scratch, fine-tune it (`--init-from`) or resume it exactly (`--resume-from`) from a released config, on 1 GPU or on N GPUs with `torchrun`. | `tests/test_training.py`, `tests/test_distributed.py`, and the `pytest -m slow` toy run of `scripts/train.py` in CI. |
| F4 | Rebuild the tokenized dataset from raw SanctSound FLAC files. | `download_sanctsound.py` followed by `process_sanctsound_humpback.py --codec dac` on one HI01 deployment produces `.npy` files plus a `chunk_scores.csv` that the trainer loads without errors. Manual (needs network access and the `dataset` extra). |
| F5 | Inspect a checkpoint's architecture and weights from the `.pt` file alone. | `describe_checkpoint.py --json` and `analyze_checkpoint_weights.py`: CI "Walking Skeleton" step. |
| F6 | Evaluate a checkpoint on a held-out split that does not leak between train and validation, and compare a generated continuation with the real one. | `tests/test_eval_continuation.py`: grouped split by recording, per-codebook perplexity, spectral comparison of continuation vs. ground truth. |
| F7 | Grade any directory of WAV/FLAC with the acoustic-quality heuristic. | `grade_audio_quality.py --audio-dir … --output-csv …` writes one row per segment with a score from 0 to 1 and a grade from A to F. |

## Non-functional requirements

| ID | Requirement | Acceptance criterion |
|---|---|---|
| N1 | **Length.** A continuation is at least 3 s long. The target is 15 s. | Duration of `generated_*.wav` as reported by `analyze_generation_quality.py`: ≥ 3.0 s now, ≥ 15.0 s target. |
| N2 | **Speed.** Generating one continuation takes under 10 minutes. | Wall-clock time of `generate_dac_9cb_unified.py --n-samples 1 --max-new-seconds 15` with the 32k checkpoint on eight HPC GPUs, including DAC decode but excluding the one-time codec weight download. |
| N3 | **Acoustic quality.** Generated audio scores C or better on the grader. A is preferred. | Median segment grade from `grade_audio_quality.py` ≥ C (composite score ≥ 0.4). Target: A (≥ 0.8). |
| N4 | **Sounds like a whale.** | Blind listening check: a team member hears generated clips mixed with real SanctSound clips of the same length and marks each one. Passing rate 60%. Before any public release, the partner or a domain expert does the same check. |
| N5 | **Reproducible.** A teammate can go from a clean clone to generated audio using only the README. | A second team member follows the README on HPC and generates audio without asking for help. |
| N6 | **No large artifacts in Git.** | `.gitignore` excludes audio, `data/`, `runs/` and checkpoints. Also checked in the PR checklist. |

## Constraints

These are limits we did not choose.

- **Compute:** training and generation run on Oregon State's College of Engineering HPC cluster (Slurm). The default home quota is 25 GB per ENGR account, so the team works from its ~1 TB TEACH allocation, granted 2026-10-01. The project has to fit within that allocation.
- **Codec:** DAC 44 kHz, 9 codebooks. The token format and the 9,219-token vocabulary are fixed by the released dataset and checkpoints.
- **Publishing:** models and datasets are published under CAIRN's Hugging Face organization and need CAIRN's approval.
- **Schedule:** academic term. Fall is for recreation, and expansion continues into winter and spring.

## Success metrics

| Metric | Current | Target (end of term) |
|---|---|---|
| Team-trained checkpoint generates audio (F1) | Yes, with the whale call pattern off (Dec 2026) | Yes, on HPC, documented |
| Continuation length (N1) | Can be met. (Dec 2026) | ≥ 15 s |
| Median grader grade (N3) | In progress. | ≥ C, aiming for A |
| Held-out validation loss on the grouped split (F6) | Not yet measured. The inherited 80/20 split leaks. | Measured, and better than the released 32k baseline on the same split |
| Time to one training epoch on HPC | ~4 days (estimate). The sbatch error found recently changes this, so it is being re-measured | 2 Days would be ideal, but will be re-evaluated after the sbatch fix and re-measurement |
| CI green on `master` | Yes | Yes, with a required status check |

## Non-goals

- Translating whale calls or assigning meaning to them.
- Species other than humpback this term. Orcas and sperm whales remain future work.
- Real-time or online inference, or a hosted API.
- Classifying or detecting calls in field recordings.
- Changing the codec or re-tokenizing the dataset.
- Publishing new artifacts to Hugging Face before CAIRN approves.

## Open questions

1. Which frequency band defines "inside the bounds of our hydrophone data" (F2): the 80 Hz–20 kHz preprocessing band, or the 20 Hz–4 kHz humpback band in the evaluation harness? What fraction of the energy has to fall inside it?
2. `grade_audio_quality.py` documents itself as a signal-quality heuristic, **not** a whale detector. Is "≥ C" the right bar for whale-likeness, or should RFC-001's automated evaluation (Tiernan) replace it once it is built?
3. What is the pass rate for the blind listening check (N4), and who is the domain expert for release reviews?
4. Should the 5-minute generation limit (N2) apply at 3 s or at 15 s of output, and on which GPU?
5. Which model is the term's main line: the 32k SWA+MoE re-trained with the attention-mask fix, or a new codebook sequencing (delay pattern RFC)?
