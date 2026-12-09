#!/usr/bin/env bash
# Stage 1.1: Read-only login-node discovery on Fir (0 GPU cost).
# Paste on the FIR login node once your prompt shows `[<user>@fir-l<N> ~]$` (NOT `/`).
# Paste the full output back to your agent BEFORE submitting any Slurm job so exact
# #SBATCH --account names, GRES MIG strings, and quotas are locked to live cluster state.

(
  set -u
  echo "=== HOST & DATE ==="
  hostname && date -u +%Y-%m-%dT%H:%M:%SZ
  echo "=== MODULES ==="
  module list 2>&1 || true
  echo "=== SLURM ACCOUNTS (sacctmgr) ==="
  sacctmgr show user "$USER" withassoc format=User,Account%25,DefaultAccount%25,QOS%30
  echo "=== GPU PARTITIONS & GRES (sinfo) ==="
  sinfo -o "%P %a %l %D %G %m %c" | grep -iE "PARTITION|h100|gpu|3g\.40gb" || true
  echo "=== FAIR-SHARE (sshare) ==="
  sshare -a -A def-glaucia_cpu,def-glaucia_gpu 2>/dev/null | grep -iE "Account|def-glaucia" || true
  echo "=== STORAGE QUOTAS (diskusage_report) ==="
  diskusage_report || true
  echo "=== DIRECTORY CHECK ==="
  ls -ld /home/"$USER" /scratch/"$USER" /project/*/"$USER" 2>&1 || true
  echo "=== MODULE SPIDER (python/3.11 & cuda) ==="
  module spider python/3.11 2>&1 | head -n 30 || true
  module spider cuda 2>&1 | head -n 30 || true
  echo "=== PYTHON 3.11 VERSION & VIRTUALENV CHECK ==="
  module reset >/dev/null 2>&1 && module load StdEnv/2023 gcc/12.3 python/3.11 >/dev/null 2>&1
  python --version && which virtualenv && pip --version
  echo "=== ALLIANCE WHEELS CHECK ==="
  avail_wheels torch torchvision transformers numpy scipy pyarrow --all-version 2>&1 | head -n 60 || true
)
