# Contributing Guide

How to set up, code, test, review and release so that every contribution meets our Definition of Done.

We are building on CAIRN's existing work, so every change should add to the codebase without breaking what already runs. Do not push code that fails the unit tests. Every change is reviewed by at least one other team member before it merges.

## Code of Conduct

Be respectful and constructive in issues, reviews and chat. When several people report the same problem, collect the reports in one issue or thread so the team has a single place to work from.

## Getting Started

For a clean clone to a running system, follow the [README](README.md). This section covers only what a contributor needs on top of that.

**Prerequisites**
- Linux or macOS, or Windows through WSL2. Dataset preprocessing is Linux-only because it reads `/proc` and loads `libc.so.6`.
- Python 3.10 or newer. CI uses 3.11.
- Git.
- A CUDA GPU for real training and generation. Tests and linting run on a CPU.
- Disk space: the tokenized dataset alone is 28 GB+, so work with real data on OSU HPC storage.

**Development dependencies**

```bash
git clone https://github.com/Mcerleac/cairn_marine_mammals_communication.git
cd cairn_marine_mammals_communication
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,test]"                 # pytest, ruff, jupyter
# Optional: CPU-only torch keeps laptop installs small
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Install extras only when your task needs them:

| Extra | Install it when you |
|---|---|
| `training` | train on a GPU (CUDA, 8-bit Adam) |
| `audio-codec` | encode or decode audio. The first use downloads ~574 MB of DAC weights |
| `dataset` | download or preprocess SanctSound audio |

**Environment variables and secrets**

None are required. For multi-GPU runs, `torchrun` sets `WORLD_SIZE`, `RANK` and `LOCAL_RANK` itself. If a secret is ever needed (for example a Hugging Face token for publishing), read it from the environment or from `huggingface-cli login`. Keep it in your shell profile or `~/.cache`, never in a file in the repo.

**Local services and data**

There are no local services. Datasets and checkpoints live on the team's HPC storage and are fetched from Hugging Face, never from Git. See [`docs/release_artifacts.md`](docs/release_artifacts.md) for the expected layout and [`docs/multi_gpu_training.md`](docs/multi_gpu_training.md) for Slurm and `torchrun`.

**Running things locally**

The README has the commands for generating audio, training, rebuilding the dataset and inspecting checkpoints. All scripts run from the repo root with `PYTHONPATH=.`.

## Branching & Workflow

- **Default branch:** `master`. Nobody pushes to it directly. Every change lands through a pull request.
- **Workflow:** short-lived feature branches off `master`, merged back through a PR.
- **Branch naming:** `<type>/<short-topic>` in lowercase with hyphens. The type is one of `feat`, `fix`, `docs`, `test`, `ci` or `exp`.
  Example: `fix/swa-mask-alignment`
- **Keeping up to date:** merge `master` into your branch. Rebase only branches that no one else is working on.

## Issues & Planning

- Bugs, tasks and feature requests go in **GitHub Issues** on this repo, and each one is closed by the PR that resolves it.
- Sprint planning is tracked in `docs/board.txt`. If GitHub Issues is unavailable, add the item to the board and move it to an issue later.
- Design decisions that are hard to reverse get an RFC in `docs/rfcs/`.

## Commit Messages

We use [Conventional Commits](https://www.conventionalcommits.org/): `type(scope): imperative summary`. The summary is at most 72 characters. Add an optional body that explains *why*, and reference issues with `Refs #<n>` or `Closes #<n>`.

Example: `fix(model): align sliding-window mask with generation`

Commit often, and keep each commit to one change. If the message is hard to keep short, the commit is probably too big.

## Code Style, Linting & Formatting

- **Linter:** [ruff](https://docs.astral.sh/ruff/), configured in `pyproject.toml` under `[tool.ruff.lint]`. For now it only flags real bugs, such as syntax errors and undefined names. Unused-import checks (`F401`) will be added after the model-architecture work lands.
- **Formatter:** none yet. Match the style of the file you are editing.

```bash
ruff check src scripts tests         # check
ruff check src scripts tests --fix   # auto-fix
```

## Testing

Run the same checks CI runs before you push:

```bash
ruff check src scripts tests          # lint
python -m compileall -q src scripts   # syntax-check every script
pytest                                # unit tests, CPU, ~20 s
pytest -m slow                        # end-to-end train.py on a toy config, ~1 min
```

Tests live in `tests/`. They use toy-sized models (2 layers, 32 dimensions) and fake token files, so they run on a CPU in seconds without a GPU, real data or checkpoints. They exercise the same code paths as real training.

**What's covered:**
- every YAML in `configs/` is valid
- model forward and backward passes, causality and the KV cache for the dense, SWA+MoE and NSA variants
- dataset windowing, interleaving and SEP handling
- multi-GPU (DDP) setup
- a short training run, plus checkpoint save, reload and resume
- the continuation-evaluation harness
- every script's `--help`

Add or update a test whenever you change `src/` or add a config. Known bugs are marked `@pytest.mark.xfail(strict=True)`. Remove the marker when you fix one.

**Audio quality.** Generated audio is also graded with `scripts/grade_audio_quality.py`. It scores segments on spectral flatness, spectral centroid and bandwidth, RMS, crest factor and energy variation, then maps a composite 0–1 score to a grade from A (excellent) to F (unusable). This is a signal-quality heuristic, not a whale detector, so it is always paired with listening (see the Definition of Done).

## Definition of Done

A change merges only when every check below passes. Gates that aren't automated yet say who enforces them.

| Check | Enforced by |
|---|---|
| Lint passes | CI step `Lint` (`ruff check`) |
| All scripts compile | CI step `Syntax-check all scripts` |
| Unit tests pass, and tests were added or updated for changes to `src/` or configs | CI step `Unit tests` (`pytest`) plus the reviewer |
| End-to-end toy training passes | CI step `pytest -m slow` |
| Checkpoint CLIs still run | CI step `End-to-End Walking Skeleton CLI Smoke Test` |
| One teammate approved | GitHub review. Branch protection still needs to be turned on (see CI/CD) |
| Docs updated if behaviour, a CLI, a config or a file format changed | PR checklist plus the reviewer |
| No secrets or large files committed | `.gitignore` plus the PR checklist |
| **Model or generation changes:** a generated sample grades C or better with `grade_audio_quality.py`, and a second teammate has listened to it. Results go in the PR | Manual. Automated evaluation is planned in RFC-001 (owner: Tiernan) |
| **Releases:** a domain expert reviews the audio against real recordings of the species before anything is published | Manual, with partner sign-off |

Never make a test pass by weakening it, for example by hard-coding a result to `True`.

## Contribution Norm

**Floor:** every contributor lands at least one piece of accepted work per sprint.

If all your work for a sprint lands as PRs, nothing else applies. Otherwise, each kind of work lives here:

| Kind of work | Lives in | Accepted when |
|---|---|---|
| Code | This repo, through a PR | The PR is merged into `master` with CI green and one approval |
| Documentation | This repo, through a PR | A teammate reviews it and it is merged into `master` |
| Design decisions | RFCs in `docs/rfcs/` | The team reviews it, and the project partner (CAIRN) approves decisions that affect a release |
| Experiments and analysis | `docs/` or `analysis/`, through a PR | Another teammate reproduces the experiment and confirms the analysis |
| Datasets | Hugging Face under `cairninstitute`. Processing code goes in this repo | The dataset is complete, with its source, license and token stats, and CAIRN approves publication. The processing code is merged |
| Models and checkpoints | Hugging Face under `cairninstitute`. Configs go in this repo | The config PR is merged and CAIRN approves publication |
| Risks and external prerequisites | `docs/risks.md` | The owner updates it between checkpoints |

## Pull Requests & Reviews

**PR template**

```markdown
## Summary
What changed and why. Closes #<issue>

## Type
- [ ] Code  - [ ] Docs  - [ ] Config  - [ ] Data pipeline  - [ ] CI/tooling

## How tested
Commands run and their results (e.g. `pytest`, a tiny training run, a generated sample and its grade)

## Checklist
- [ ] Linked to an issue
- [ ] Tests added or updated (or N/A, with the reason)
- [ ] Docs/README updated for CLI, config or data-format changes
- [ ] No secrets, tokens, raw audio, checkpoints or `.npy` data committed
- [ ] New data sources attributed in NOTICE / DATASET_TERMS.md
- [ ] Checkpoint/tokenizer format unchanged, or the backward-compatibility impact noted
```

**Reviewer expectations**
- Check correctness, tests, readability and reproducibility, and read any new or updated docs.
- Review within **3 business days**. If no one has picked up a PR after 2 days, ask in the team channel.
- Give feedback that is polite, specific and actionable.

**Approval rules**
- **1 approval** from a teammate is required.
- Authors cannot approve their own PRs.
- All conversations must be resolved before merging.
- Merge with **squash and merge**, then delete the branch.

## CI/CD

GitHub Actions: [`.github/workflows/ci.yml`](.github/workflows/ci.yml). It runs on every PR and every push to `master`, on a CPU only, in about 5 minutes. The steps are ruff, compiling all scripts, `pytest`, `pytest -m slow`, and a smoke test of the checkpoint CLIs. Every step must pass before a PR merges. Logs and re-runs are in the repo's **Actions** tab.

Real training runs and audio-quality checks stay manual (see Testing and Definition of Done).

**Admin TODO:** in the repo's Settings → Branches, make the `CI / test` check and 1 approval required on `master`.

## Security & Secrets

- Never commit secrets: no tokens, passwords or keys in code, configs or notebooks.
- Load checkpoints only from the team or CAIRN. `.pt` files can run code when loaded.
- **Reporting a vulnerability:** do not open a public issue or PR. Message a team member directly. If no one replies within two weeks, open a minimal public issue that leaves out the exploit details.

## Documentation Expectations

- Update the README for any change to setup or to how a CLI is used.
- Update `docs/design.md` for any change to the token contract, the checkpoint format, interfaces or deployment.
- Update `docs/requirements.md` and `docs/risks.md` when scope or risks change.
- Write docstrings for public functions and scripts. Comments should explain *why*, not *what*.
- There is no CHANGELOG yet. PR descriptions, written with the template above, serve as the change record.

## Release Process

**Versioning**
- **Code:** `MAJOR.MINOR.PATCH`, currently `0.1.0` in `pyproject.toml`. The version is bumped by hand.
- **Datasets:** `mmc-<animal>-dac9-<num>.tar`, for example `mmc-humpback-dac9-00000.tar`.
- **Models:** `<context>-v<N>`, for example `10k-v2`.

**Packaging:** `pyproject.toml` defines a buildable package with a setuptools backend: `cairn-marine-mammals-communication`, which includes the `src*` packages and the `training`, `audio-codec`, `dataset`, `test` and `dev` extras. `pip install -e .` and `python -m build` both work.

**Not set up yet:** git tags, changelog generation, automated publishing and formal artifact versioning. Until they are:
- Tag known-good commits on `master` as `v0.1.x`.
- Roll back by reverting the merge commit and returning to the last tag.
- Publish to Hugging Face only after CAIRN approves.

## Support & Contact

- **Team questions:** ask in the team channel (**TODO(team):** name it). Expect an answer within 1 business day.
- **Questions about the research and the inherited codebase:** contact Ken Janik at CAIRN (ken.janik@gmail.com). Expect a reply within about a week, and copy the team.
