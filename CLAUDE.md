# Where files go (agent guide for the code repo)

<!-- Copied from the DLProject draft planning/server_skeleton/CLAUDE.md at S0 (2026-11-22, D-144). This file is now the source.
     No usernames or user-specific paths in this file: this repo is pushed to GitHub. -->

Read this before writing code that saves a file, or a server command that creates one.
Claude never runs server commands. Claude writes one-line commands and the user pastes them, one line at a time, inside the container.

## Hard rules
- **Never overwrite.** Every job writes a **new** folder, created fail-if-exists (`exist_ok=False`). Container files are owned by root and can't be cleaned from outside.
- **Never edit** raw data (`data/open-i-790f3151/`), frozen inputs (`data/processed/*`) or model weights (`models/*`). A change means a new version folder.
- **Never delete** a run folder, failed runs included. Deleting anything happens only inside the container, and only when the user says so.
- **Paths:**
  - the server root comes from **one config key** (name set in M0; default `/data/DLproject`);
  - never write `~` (it means `/root` in the container);
  - never write a username or a host-side path.
- **No secrets** in code, configs, logs or any repo. The W&B key lives only in `secrets/wandb.env`.
- **Outputs never go inside `code/`.** `WANDB_DIR` and every cache point outside it (`env.sh`).
- **File locks (D-173):** anything that takes a file lock runs on `/opt/dlproject`, never on `/data` or `/root` (NFS; locks never return).
  - Every server command and launch script sets `UV_PROJECT_ENVIRONMENT=/opt/dlproject/envs/train` (or `envs/score`), and never relies on plain `python` (the user's shell may have another venv active).
  - **Never use, activate, change or install into an existing virtual environment** (e.g. `/data/venv-knob`, which belongs to another project). Always our own uv environments under `/opt/dlproject/envs/`; build a new one when needed. uv's warning that it ignores `VIRTUAL_ENV=/data/venv-knob` is expected. The user, 2026-11-23: "we don't touch the VNV, the virtual environments that already exist. We will always make new virtual environments because the other virtual environments that already exist are going to be used for a different project."
  - Never point `TMPDIR` at `/data` or `/root`; never `hf … local_dir=` onto `/data`; no `file://` rendezvous on `/data`.
  - Tests on the server run from `scratch/` with `uv run --project /data/DLproject/code`, `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`, so nothing is written under `code/`.
- **Long work** runs as a script in this repo, started by one pasted line in tmux. Never use multi-line pastes.
- **No `git pull` in `code/` while a run is going.** The manifest records the commit.

## The server tree
<!-- TREE-START: the drift test compares this block with the folder constant in the code -->
```
/data/DLproject/                     # the project root (root-owned; nothing overwritten)
├── README.md                        # short pointer for people (skeleton step)
├── env.sh                           # exports only, no secrets; written once; sources secrets/wandb.env
├── env.local.sh                     # D-173: write-once; points every lock-taking path at /opt/dlproject
├── secrets/                         # mode 700: wandb.env. Never in git.
├── code/                            # clone of THIS repo (read-only deploy key). Code only.
├── results/                         # clone of the results repo (write key). Written only by scripts/push_results.sh
├── data/
│   ├── open-i-790f3151/             # raw dataset, pinned HF commit. Never edited.
│   ├── open-i-790f3151.sha256       # its published hashes
│   └── processed/<name>-v<N>/       # frozen, versioned inputs + SHA256SUMS + SOURCE
├── models/
│   ├── Qwen2.5-VL-3B-Instruct/      # base weights, pinned revision
│   ├── Qwen2.5-VL-3B-Instruct.sha256
│   ├── scorers-v1/                  # RadEval's scorer models (M5, D-172), versioned, + scorers-v1.sha256
│   └── <name>-<rev8>/               # any further model (e.g. nltk-punkt_tab-4f15a3d8), + <name>-<rev8>.sha256
├── envs/{train,score}/              # retired by D-173 (file locks hang on NFS): unused, see /opt/dlproject
├── tools/                           # retired by D-173: unused (uv's Python is on /opt/dlproject)
├── cache/{hf,uv,xdg,torch,pip,triton,wandb}/   # retired by D-173: unused (caches are on /opt/dlproject)
├── runs/<run ID>/                   # one folder per job. Fail-if-exists. Never deleted.
├── analysis/<analysis ID>/          # results that read several runs
└── scratch/<ID>/                    # ad-hoc checks that feed nothing. Never cited, never pushed.
```
<!-- TREE-END -->

**The container's local disk** (D-173): everything that takes file locks. File locks never return on the NFS `/data` and `/root`, so uv, its Python, both environments and every lock-taking cache live here. It is lost if the container is re-created; the environments are rebuilt from `uv.lock`.
<!-- LOCAL-TREE-START: the drift test compares this block with LOCAL_TREE in the code -->
```
/opt/dlproject/                      # container-local disk (D-173); nothing here is a result
├── envs/{train,score}/              # the two uv environments (UV_PROJECT_ENVIRONMENT, set per command)
├── tools/
│   └── python/                      # uv-managed Python 3.11 (UV_PYTHON_INSTALL_DIR)
├── cache/{uv,hf,xdg,nv,torch,pip,triton,wandb}/   # lock-taking caches (env.local.sh); safe to delete
├── wandb/                           # WANDB_DIR; per-run W&B files still go to the run folder on /data
├── models/                          # verified copies of scorer folders read at scoring time (lock-taking loaders; P2)
└── test-assets/                     # U4a test assets + NLTK punkt_tab copy for tests (re-fetchable; M1)
```
<!-- LOCAL-TREE-END -->

**Names that differ from common templates:**
- `models/` holds **base** weights only. Trained adapters live in `runs/<train ID>/checkpoints/`.
- `results/` is a git clone of **small** files, never checkpoints.
- There is no `data/raw/`. `data/open-i-790f3151/` plays that role.

## Placement table
| I have … | It goes in … | Named … | In git? | May overwrite? | Created by |
|---|---|---|---|---|---|
| code, configs, tests, docs, `uv.lock` | this repo | repo layout | this repo | via commits only (laptop) | Claude |
| a human decision a job needs (e.g. near-duplicate hand-look verdicts) | this repo, as a small data file under `configs/` | `<what>-v<N>.csv` | this repo | no: a new version | the user decides, Claude commits |
| raw dataset | `data/open-i-790f3151/` | pinned commit in the name | no | **never** | the download steps |
| frozen derived input (split, cohort table, monitor IDs, N6 subset, audit files) | `data/processed/<name>-v<N>/` | `split-v1`, `n6-v1`, … | no; hash in every manifest | **never**; a new `-v<N+1>` instead | one copy line, after the user's sign-off |
| model weights | `models/<name>/` or `models/<name>-<rev8>/` + `.sha256` | HF name (+ revision) | no | **never** | the download step |
| one job's outputs (training, a generation pass, a scoring pass, a P-check) | `runs/<run ID>/` | run-ID rule below | small files → results repo | **never** | the job's code |
| a result that reads several runs (P7 table, P8/P9 reports, 5-seed analysis) | `analysis/<analysis ID>/` | analysis-ID rule below | small files → results repo | **never** | the analysis code |
| a throwaway check that feeds no gate, config value or number | `scratch/<YYYYMMDD-HHMMSS>-<what>/` | free | no | may be deleted on the user's say | the user or the code |
| tool caches, uv environments, uv's Python | `/opt/dlproject/` (container-local, D-173) | the tool's own | no | the tools manage them | `env.local.sh`; `UV_PROJECT_ENVIRONMENT` per command |
| the W&B key | `secrets/wandb.env` | — | **never** | no | runbook step B2 |

**Not scratch:** every pilot check (P0–P9), the same-seed-twice check, and any dry run whose timing feeds the launch estimate. These are real runs in `runs/`.

## Names
- **Run ID:** `<phase>-<stage>-<arm>-s<seed>-<variant>-<YYYYMMDD-HHMMSS>-<cfg6>`, **at most 64 characters**. The ID builder refuses longer IDs.
  - `phase`: `pilot`, `fixes`, `main`, `run2`, `abl<A#>` (e.g. `ablA2`), or `x<tag>` for extra runs between phases.
  - `stage`: `prep`, `train`, `gen`, `score`. A pilot check uses its own tag (`p1`, `p5`, `p6`, `ssd`).
  - `arm`: the arm label (e.g. `Bt`, `A1`).
  - `variant`: what differs, using `[A-Za-z0-9-]` only. Examples:
    - `lr2e-4`, `cosine`, `base`;
    - for passes: the condition (`img`, `noimg`, `mism`, `flip`) plus the checkpoint step (`c1400`);
    - an intentional repeat adds `-r2`.
  - `cfg6`: the first 6 hex characters of the SHA-256 of the resolved config, computed **before** the run ID is added to it.
  - Example: `pilot-train-Bt-s9000-lr2e-4-20261123-141502-a3f91c`.
  - The run ID is also the W&B run name. The phase goes to W&B `group` and the stage to `job_type` (plan v6.4 box); the arm goes to the run's tags.
- **Analysis ID:** `<phase>-<what>-<YYYYMMDD-HHMMSS>`, e.g. `pilot-p7cmp-20261124-101500`. It has a `SOURCES` file listing every run ID it read.
- **Frozen input:** `<name>-v<N>`. It holds a `SOURCE` file (the run ID that made it) and `SHA256SUMS`. Configs pin the name, the version and the expected hash. Loading checks the hash and stops on a mismatch.

## What a job folder holds
- **Manifest:**
  - `config.resolved.yaml` (every value with its status);
  - `placeholders.md`;
  - `code.txt` (commit + diff);
  - `env.txt` (`pip freeze`, CUDA, GPU);
  - `seeds.json`;
  - the hashes of every input it read (frozen inputs, model);
  - `parent_run` and `checkpoint` for a generation or scoring pass.
- **Outputs:**
  - `log.txt`, `metrics.jsonl`;
  - `STATUS` (`running` / `done` / `failed: <reason>`);
  - `checkpoints/` (training only; every half-epoch checkpoint is kept);
  - `generations.jsonl` (generation passes);
  - scores (scoring passes, written by the RadEval environment);
  - W&B's local files (`dir=<run folder>`).
- **A failed job keeps its folder.** Its re-run gets a new ID.

## How a result travels
1. The user pastes one launch line in tmux, in the container.
2. The job creates `runs/<run ID>/` (fail-if-exists) and writes its manifest first.
3. When it finishes, `STATUS` reads `done` (or `failed: …`).
4. The user pastes `bash scripts/push_results.sh <run ID>`. That copies the small files (never `checkpoints/`) into `results/runs/<run ID>/` with a SHA-256 manifest, then commits and pushes. Analyses go to `results/analysis/<analysis ID>/` the same way.
5. On the laptop, Claude pulls the results repo and checks the manifest. Notes, reports and the claim ledger live in the laptop notes, not on the server.

## Git across the three repos
- **This repo** (private GitHub; `code/` on the server):
  - holds code, configs, tests, docs and lock files;
  - **never** data, weights, run outputs, secrets, `.env` or environments.
- **Results repo** (private GitHub; `results/` on the server):
  - holds small run and analysis files with SHA-256 manifests;
  - **never** checkpoints (GitHub blocks files over 100 MiB) or secrets.
- **Laptop notes repo:**
  - local only, never pushed;
  - ignores `code/` and the laptop results clone.

## Who creates what
- **The skeleton line** creates:
  - `runs/`, `analysis/`, `scratch/`;
  - `data/processed/`, `models/`;
  - and, on the local disk, `/opt/dlproject`'s folders (D-173; `python -m vlsft.paths --make-local /opt/dlproject`);
  - `README.md`.
- **The set-up runbook** creates `secrets/` (B1), `results/` (C5) and `code/` (D5). The skeleton never creates these three: those steps stop if the folder exists.
- **The dataset steps** create `data/open-i-790f3151/` and its `.sha256` file.
- **`env.sh`** is written once, never overwritten.
- **The code** creates every `runs/`, `analysis/` and `data/processed/` sub-folder, always fail-if-exists.

## Commands
- **Never `uv sync` or `uv run` this project on the laptop.** It would install torch (DLProject rule 3). The lock covers Linux x86_64 only, so a laptop sync stops with "not compatible with the lockfile's supported environments".
- **Laptop tests (light; no training stack; M1 adds the data wheels, D-174 §4.7):**
  `uv run --isolated --no-project --python 3.11 --with pytest==9.2.0 --with hypothesis==6.170.17 --with pyyaml==6.0.4 --with numpy==2.4.6 --with scipy==1.17.1 --with pillow==13.0.0 --with pyarrow==26.0.1 --with scikit-learn==1.9.1 --with imagehash==4.3.2 --with pywavelets==1.9.0 -- pytest -m "not gpu and not slow and not radeval and not train_env and not hf_light"`
- **Laptop `hf_light` tests** (transformers without torch; the U4a assets fetched once with `python scripts/fetch_test_assets.py tests/assets/hf_test_assets.json <assets folder>`): the same command plus `--with transformers==4.57.6 --with tokenizers==0.22.2 --with jinja2==3.1.6 --with huggingface-hub==0.36.2 --with safetensors==0.8.0`, the environment variable `VLSFT_TEST_ASSETS=<assets folder>`, and `-m hf_light`.
- **Laptop lint:** `uvx ruff@0.17.6 check .` and `uvx ruff@0.17.6 format --check .`
- **Laptop lock checks:** `uv lock --check`, then `uv sync --locked --dry-run --python-platform x86_64-manylinux_2_31` (installs nothing).
- **Pre-commit (once per clone):** `uvx pre-commit install`. It runs Ruff and the file checks, including `detect-private-key`, on every commit.
- **CI and server tests:** `uv run --locked pytest -m "not gpu and not slow and not radeval"` (CI `fast` and `server-mimic`); GPU tests: `uv run --locked pytest -m gpu` (server only).
- **Test assets** (CI and server): `VLSFT_TEST_ASSETS` points at the fetched U4a files; with `VLSFT_REQUIRE_TEST_ASSETS=1` (CI) a missing asset fails instead of skipping. On the server they live on the local disk, `/opt/dlproject/test-assets` (D-173).
- **pytest markers:** `gpu`, `slow`, `radeval`, `train_env` (needs torch/transformers), `hf_light` (transformers + tokenizers + jinja2 and the test assets, no torch). `--strict-markers` is on; a skipped test is reported as skipped.
- The folder constant (`src/vlsft/paths.py`) and this tree are checked against each other by `tests/test_paths.py` (CI `fast`). Change both together.
- **Placeholder list:** after any config change, regenerate `PLACEHOLDERS.md` (a test fails if it is stale): `PYTHONPATH=src` + the laptop command with `-- python -m vlsft.placeholders --write PLACEHOLDERS.md`.
