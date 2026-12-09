# `DLProjectGEM` (`vlsft`) on DRAC — Fir (`fir.alliancecan.ca`) Runbook

Isolated DRAC/Fir copy of the main-run codebase (`code-drac/`, branch `drac-main` from `origin/gem-main` `4c36697`). The university-server checkout (`code/`) remains 100% untouched.

## Why Fir (`fir.alliancecan.ca`)?
- **640 × NVIDIA H100-80GB SXM5** GPUs (2.4× Rorqual) + MIG slices (`nvidia_h100_80gb_hbm3_3g.40gb:1` = 40 GB).
- **Independent fair-share (`LevelFS`)** and separate `/project` (1 TB) & `/scratch` (20 TB) quotas from `TRM-MeSH` on Rorqual.
- **Fir GPU-node CPU limit:** 48 AMD EPYC 9454 cores / 4 H100s → **max 12 CPUs per full H100**, **max 4 CPUs per `3g.40gb` MIG slice**.

---

## Stage 0 — Activate Fir & Configure SSH (Run on THIS Laptop)

1. In [ccdb.alliancecan.ca](https://ccdb.alliancecan.ca) → **Resources → Access Systems → Fir → "I request access"**. Wait ~20–60 min for async directory/Slurm sync.
2. Add a `Host fir` stanza to `C:\Users\<you>\.ssh\config` (no `ControlMaster` on Windows OpenSSH):
   ```sshconfig
   Host fir
       HostName fir.alliancecan.ca
       User <your_ccdb_username>
       IdentityFile ~/.ssh/id_ed25519
       IdentitiesOnly yes
       ServerAliveInterval 60
       ServerAliveCountMax 3
   ```
3. Connect (`ssh fir`, approve Duo Push) and confirm your prompt shows `~` (e.g. `[anjani@fir-l1 ~]$`), NOT `/` with `Could not chdir to home directory`.

---

## Stage 1.1 — Login-Node Discovery (0 GPU Cost, Read-Only)

**Run on FIR login node** (paste the full output back to your agent before submitting any job):
```bash
(
  set -u
  hostname && date -u +%Y-%m-%dT%H:%M:%SZ
  sacctmgr show user "$USER" withassoc format=User,Account%25,DefaultAccount%25,QOS%30
  sinfo -o "%P %a %l %D %G %m %c" | grep -iE "PARTITION|h100|gpu|3g\.40gb" || true
  sshare -u "$USER" || true
  diskusage_report || true
  ls -ld /home/"$USER" /scratch/"$USER" /project/*/"$USER" 2>&1 || true
  module reset >/dev/null 2>&1 && module load StdEnv/2023 gcc/12.3 python/3.11 >/dev/null 2>&1
  python --version && which virtualenv && pip --version
)
```
> **Stop gate:** Verify your exact Slurm account (`def-glaucia` vs `def-glaucia_gpu`/`_cpu`) and live `sinfo` MIG GRES specifier (`nvidia_h100_80gb_hbm3_3g.40gb` vs `3g.40gb`). Update `#SBATCH --account` if split.

---

## Stage 1.2 — Clone Repos, Stage Assets & Run CPU Gate

1. **On THIS laptop:** Push `code-drac`'s `drac-main` branch to GitHub (`git -C code-drac push -u origin drac-main`).
2. **On FIR login node:** Create repo-scoped Deploy Keys (`~/.ssh/id_ed25519_vlsft_code` read-only for `Vision-Lang-SFT`, `~/.ssh/id_ed25519_vlsft_results` read/write for the `results` repo), add `Host github-vlsft-code` & `Host github-vlsft-results` in `~/.ssh/config`, then clone into `/project/def-<pi>/$USER/dlproject/`:
   ```bash
   (
     set -euo pipefail
     export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"
     mkdir -p "$PROJECT_DIR" && chmod g+s "$PROJECT_DIR"
     cd "$PROJECT_DIR"
     git clone -b drac-main git@github-vlsft-code:SirivellaAnjani/Vision-Lang-SFT.git code-drac
     git clone git@github-vlsft-results:<YOUR_RESULTS_REPO>.git results
     git -C results checkout -B drac-main
   )
   ```
3. **On FIR login node (inside `tmux`, record `hostname` first):** Stage Open-i, Qwen2.5-VL-3B-Instruct, GREEN-RadLlama2-7b, NLTK `punkt_tab`, and both offline wheelhouses (`wheelhouse_train`, `wheelhouse_score`):
   ```bash
   hostname && tmux new -s stage
   # Inside tmux:
   ( set -euo pipefail; export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"; bash "${PROJECT_DIR}/code-drac/slurm/01_stage_assets_login.sh" )
   ```
   *(Run again with `STAGE_SCORERS=1` before Stage V scoring to stage RadEval `scorers-v1` + `scorers-v1.sha256`.)*
4. **On FIR login node:** Submit the CPU verification + P0 frozen-data bootstrap job:
   ```bash
   (
     set -euo pipefail
     export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"
     JID=$(sbatch --parsable "${PROJECT_DIR}/code-drac/slurm/02_cpu_verify_and_p0.sbatch")
     echo "CPU_P0_JOB=${JID%%;*}"
   )
   ```
   > **Stop gate:** Confirm `02_cpu_verify_and_p0` prints `ALL GREEN` — unit tests pass, Qwen2.5-VL-3B verified, and `split-v1`, `monitor_ids-v1`, `medoid-v1` match `configs/base.yaml`'s SHA-256 hashes bit-for-bit.

---

## Stage 1.3 — Air-Gapped GPU Smoke Test

**Run on FIR login node:**
```bash
(
  set -euo pipefail
  export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"
  JID=$(sbatch --parsable "${PROJECT_DIR}/code-drac/slurm/03_gpu_smoke.sbatch")
  echo "GPU_SMOKE_JOB=${JID%%;*}"
)
```
> **Stop gate:** Confirm `03_gpu_smoke` prints `H100 BF16 smoke OK`, `config OK` for A1 & Bt, 2-step `smoke_e2e.py` pass, and `/project` `sha256sum -c` archive pass.

---

## Main Run — Automated Parallel Launch (Training + F5 NLL + Chained Stage V)

**Recommended: One-command automated pipeline (`launch_main_pipeline.sh`):**
- Pins `VLSFT_CODE_PIN` once at submission time (refuses dirty tree).
- Launches all **11 main training + F5 NLL tasks in parallel** on identical `h100:1` (`--time=02:55:00`, fastest `b1 <=3h` backfill; hardware-symmetric across A1 & Bt).
- Runs `05b_donor_maps_cpu.sbatch` in parallel on CPU.
- Auto-chains Stage V (`05_main_gen_stage.sbatch`, `STAGE=V`) via `--dependency=afterok:<ARR_ID> --kill-on-invalid-dep=yes` if `scorers-v1` is staged.
- Saves all Job IDs atomically to `${PROJECT_DIR}/logs/latest_main_jobs.sh`.

```bash
(
  set -euo pipefail
  export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"
  # Optional: export MAIL_USER=you@university.edu
  bash "${PROJECT_DIR}/code-drac/slurm/launch_main_pipeline.sh"
)
```
*(To launch training only without auto-chaining Stage V yet: `CHAIN_STAGE_V=0 bash .../launch_main_pipeline.sh`.)*

- Monitor live queue + estimated start times:
  `squeue -u "$USER" -o '%.12i %.18j %.8T %.10M %.10l %.19S %R'`
- Check completed tasks & efficiency:
  `sacct -j <JOB_ID> --format=JobID,JobName%18,State,ExitCode,Elapsed,MaxRSS,AllocTRES`
- Verify all 11 × 10 archived checkpoints, zero `+computecanada` wheel leakage, identical GPU SKU/commit, and A100-vs-H100 scientific parity:
  ```bash
  (
    set -euo pipefail
    export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"
    python "${PROJECT_DIR}/code-drac/scripts/drac_verify_main_runs.py" \
      --runs-dir "${PROJECT_DIR}/archive/runs" --check-sha256
  )
  ```
- Push small training + F5 files to `results` (`drac-main` branch) from **FIR login node**:
  ```bash
  ( set -euo pipefail; export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"; bash "${PROJECT_DIR}/code-drac/slurm/06_push_results_login.sh" )
  ```

---

## Stage V & Stage T — Generation, RadEval Scoring, D-231 & D-255

1. **Before Stage V scoring:** Stage `scorers-v1` on the login node if not done yet (`STAGE_SCORERS=1 bash code-drac/slurm/01_stage_assets_login.sh`).
2. **Stage V (generation + A1 scoring + D-231 read):**
   ```bash
   (
     set -euo pipefail
     export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"
     JID=$(sbatch --parsable --export=ALL,STAGE=V "${PROJECT_DIR}/code-drac/slurm/05_main_gen_stage.sbatch")
     echo "STAGE_V_JOB=${JID%%;*}"
   )
   ```
   Then run `06_push_results_login.sh` on the login node and verify the Stage V report + D-231 read before opening Stage T.
3. **Stage T (after F6 tag is frozen):**
   - Run `05b_donor_maps_cpu.sbatch` (`vlsft.donor_maps`), note `<DONOR_MAP_ID>`.
   - Submit Stage T:
     ```bash
     (
       set -euo pipefail
       export PROJECT_DIR="/project/def-glaucia/${USER}/dlproject"
       JID=$(sbatch --parsable --export=ALL,STAGE=T,EXTRA_GEN_ARGS="--f6-tag <F6_40HEX> --v-from <V_ANALYSIS_ID> --donor-map <DONOR_MAP_ID>" "${PROJECT_DIR}/code-drac/slurm/05_main_gen_stage.sbatch")
       echo "STAGE_T_JOB=${JID%%;*}"
     )
     ```
   - Push finished Stage T runs & analysis from the login node via `06_push_results_login.sh`.
