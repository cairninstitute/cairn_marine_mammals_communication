# Risk register

The one risk register for Project DoLittle. It covers business, technical and team risks, ranked from highest to lowest. Each risk has an owner. The owners update this file between checkpoints.

Last updated: 12/5/26

| Rank | Risk | Type | Owner | Mitigation |
|---|---|---|---|---|
| 1 | One training epoch on HPC takes about 4 days, too long to iterate within the term. A new error found in the sbatch files changes that estimate, so the real epoch time is not yet known. | Technical | Ciaran | Fix the sbatch error, then re-measure epoch time and GPU use. Use multi-GPU training (`docs/multi_gpu_training.md`) to cut the time further. |
| 2 | Every released checkpoint was trained with a misaligned sliding-window mask, so baseline results do not reflect what the architecture can do. | Technical | Ciaran | Fix on `swa-mask-fix`, guarded by `test_sliding_window_matches_reference_mask`. Retrain or fine-tune the 32k model after the merge. Compare only runs trained with the fixed mask. |
| 3 | Generated audio sounds whale-like, but the call pattern is wrong, and the 128k model produces noise. The model does not yet capture song structure. | Technical | Ciaran | Codebook-sequencing RFC (delay pattern, for ~9× more audio per context). Re-test 128k after the mask fix. |
| 4 | `train.py` splits windows 80/20 at random, so neighbouring windows from one recording appear in both train and validation. Reported validation losses are optimistic and cannot be compared with each other. | Technical | Tiernan | Switch training and evaluation to the grouped split in `evaluation_continuation.py`. Re-baseline the released 32k model on it. |
| 5 | The only automated quality check, `grade_audio_quality.py`, is a signal heuristic and not a whale detector. A model can score well while producing hum or loops. | Technical | Tiernan | RFC-001 automated evaluation (band energy, loop/silence detection, FAD). Keep the listening check in the Definition of Done. |
| 6 | Some code and docs referenced by the inherited repo exist only in CAIRN's private research repo (for example the historical tokenization and comparison scripts). | Team | Ciaran | Ask the partner for the missing files, and record which gaps block work. |
| 7 | Branch protection is not enabled on `master`, so PRs can merge without green CI or a review. | Team | Mcerleac (repo admin) | Require the `CI / test` check and 1 approval in Settings → Branches. |
| 8 | Work on a new model architecture could take time away from recreating the existing models, which is this term's first goal. | Team | Adam | Time-box new-architecture work. Recreation milestones come first, and if a new model overruns, fall back to the previous one. |
| 9 | Four people, one term. Setup knowledge (HPC jobs, data layout) sits with individuals. | Team | Wren | Keep the HPC quickstart current. Every procedure goes in the README or `docs/` through a PR. |

## External prerequisites

| Prerequisite | Needed for | Asked of | Asked by | Date asked | Status |
|---|---|---|---|---|---|
| GPU with > 16 GB VRAM (OSU HPC access) | Training | OSU HPC | Team | 2026-10-23 | Done |
| ~1 TB TEACH storage allocation | Storing the dataset and checkpoints on HPC | OSU COE IT / HPC | Team | 2026-10-01 | Done |
| Partner review of the parallelization RFC | Confirming the training approach | Ken Janik (CAIRN) | Adam | 2026-11-22 | Approved |
| CAIRN sign-off on codebook sequencing | Changing the model format | CAIRN | Ciaran | Not yet asked | Not started |
| Access to files in CAIRN's private repo | Filling gaps in docs and scripts | Ken Janik (CAIRN) | Ciaran | Not yet asked | Not started |
| Approval and access to publish on CAIRN's Hugging Face | Release | Ken Janik (CAIRN) | Adam | 2026-11-22 | Asked, waiting for a reply |
| Branch protection on `master` | Enforcing the Definition of Done | Mcerleac (repo admin) | Team | 2026-12-5 | Not done |

## Staging and rollback

| Item | Plan | Date |
|---|---|---|
| Staging | Before merging any change to data, model or checkpoint code, run the pipeline on one small SanctSound file on HPC (tokenize → 100 training steps → generate). | By week 10 |
| Rollback | Revert the merge commit on `master`. Tag known-good versions (`v0.1.x`) so anyone can return to one. | By week 10 |
