# Project Nine: does the image earn its place?

Course project (CP8321). We fine-tune Qwen2.5-VL-3B-Instruct with LoRA to write chest X-ray report impressions from the findings (IU-Xray / Open-i). We compare input arms with and without the image, and score the outputs with RadEval.

- **For agents (and anyone placing a file):** read `CLAUDE.md` in this repo. It is the full "where does this file go" guide, with the exact test and lint commands.
- **How we work:** Claude writes the code on a laptop and pushes it here. The user pulls it on the GPU server and runs one-line commands. Results come back through a separate private results repo.

## The three repos
| Repo | What it holds | Where it lives |
|---|---|---|
| **This repo** (code) | code, configs, tests, docs, lock files | laptop; GitHub (private); `code/` on the server (read-only key) |
| **Results repo** | small files from each finished run or analysis, with SHA-256 manifests; never checkpoints | `results/` on the server (write key); pulled on the laptop |
| **Laptop notes** | research, plans, decisions, reports | laptop only, never pushed |

## The server folder (short version)
```
/data/DLproject/
├── README.md     short pointer to this file
├── env.sh        settings (paths and caches); no secrets
├── secrets/      the W&B key (owner-only); never in git
├── code/         this repo
├── results/      the results repo
├── data/         raw dataset (never edited) and processed/ (frozen, versioned inputs)
├── models/       base model weights at a pinned revision, with hash files
├── envs/         two Python environments: train and score
├── tools/        uv and its Pythons
├── cache/        tool caches (safe to delete)
├── runs/         one folder per job: never overwritten, never deleted
├── analysis/     results that combine several runs
└── scratch/      throwaway checks; never cited
```
The full tree, with what goes where and how files are named, is in `CLAUDE.md`.

## How a run flows
1. Pull the code: `cd /data/DLproject/code && git pull` (never while a run is going).
2. Start the job with one line in tmux. It creates `runs/<run ID>/` and refuses to start if that folder exists.
3. When it's done, push its small files: `bash scripts/push_results.sh <run ID>`.
4. On the laptop, pull the results repo and check the manifest.

**Run IDs** look like `pilot-train-Bt-s9000-lr2e-4-20261123-141502-a3f91c`: phase, stage, arm, seed, what varies, start time, and a short config hash.

## Environments
| Environment | Files | Python | Key pins | Where |
|---|---|---|---|---|
| **train** (training, generation) | `pyproject.toml`, `uv.lock` | 3.11 (uv-managed) | torch 2.8.0 + torchvision 0.23.0 (cu126 index), transformers 4.57.6, TRL 0.25.0, PEFT 0.17.1, accelerate 1.10.1, wandb ≥ 0.22.3; attention = sdpa | server `envs/train`; CI |
| **score** (RadEval) | `score/pyproject.toml`, `score/uv.lock` (added at M5) | 3.11 | transformers 5.6.2 | server `envs/score` |

- The lock covers Linux x86_64 only. On the server: `UV_PROJECT_ENVIRONMENT=/data/DLproject/envs/train uv sync --locked` (the exact S5b line comes with the bring-up commands).
- `uv sync --locked` fails if `uv.lock` no longer matches `pyproject.toml`, so a stale lock never installs.

## Tests and checks
- Commands: `CLAUDE.md` "Commands".
- **CI** (GitHub Actions):
  - `ci` / `fast`: every push; Ruff plus the CPU tests on `ubuntu-latest`, installed from the lock;
  - `server-mimic`: an `ubuntu:20.04` container as root (the server's glibc 2.31), with the server folders; install, import check, CPU tests. Runs when a lock, a pyproject or a CI file changes, or by hand.
- CI can't catch A100/bf16 numerics, NFS, network reach or the driver. Those stay with the server checks (P1, P4–P6).

## Modules
| Path | What it holds | Milestone |
|---|---|---|
| `src/vlsft/` | the package (its top-level import never loads torch) | S0 |
| `src/vlsft/config.py` | config loader + status validator: labelled research keys, pilot banner, `requires_decided`, `???` fails when read | M0 |
| `src/vlsft/runs.py` | run and analysis IDs (≤ 64 characters, UTC), fail-if-exists job folders, `STATUS`, `SOURCES` | M0 |
| `src/vlsft/manifest.py` | the job manifest (no environment dump), `keys_read`, manifest diff and re-run list, secret-redacting log | M0 |
| `src/vlsft/seeds.py` | seeds per purpose (D-087, D-089, D-158) and one `SeedSequence` stream per named use | M0 |
| `src/vlsft/placeholders.py` | `placeholders.md` per run, `PLACEHOLDERS.md` for the repo, union for reports | M0 |
| `src/vlsft/schema.py` | generation→scoring JSONL schema v1; run-ID variant codes ↔ input conditions | M0 |
| `src/vlsft/paths.py` | the server folder constant, the tree parser, `--make-skeleton` | M0 |
| `src/vlsft/summary.py` | the P-check summary block and exit code; provisional-threshold verdicts | M0 |
| `src/vlsft/frozen.py` | frozen inputs (`data/processed/<name>-v<N>/`) and model hash files | M0 |
| `src/vlsft/check_results.py` | laptop check of a pulled results folder | M0 |
| `configs/base.yaml`, `configs/arms/{Bt,A1}.yaml` | shared keys, and the arm-specific keys per arm (D-070) | M0 |
| `scripts/push_results.sh` | server: push one finished job's allow-listed files to the results repo | M0 |
| `PLACEHOLDERS.md` | generated list of every non-final config value, per arm | M0 |
| `tests/` | pytest tests, with markers `gpu`, `slow`, `radeval`, `train_env` | S0, M0 |

_Each milestone adds its modules here._

## Rules that protect results
- Nothing on the server is ever overwritten. A change means a new folder or a new `-v<N>` version.
- Every job records its commit, config, seeds, environment and input hashes in its own folder.
- Secrets never enter any repo.
