#!/bin/bash
# Public data, fully automatic: ChestMNIST pilot file, DenseNet weights, NIH ChestX-ray14 (~45 GB, 12 archives, MD5-checked).
#SBATCH --partition=research-cpu
#SBATCH --job-name=qcxr-download
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=08:00:00
#SBATCH --output=logs/download_%j.out
module load gnu12 openmpi4 2>/dev/null || true      # Babbage/Hamilton: MPI lives behind the compiler module
set -euo pipefail
MPIRUN=${MPIRUN:-srun --mpi=pmix}                   # if pmix is not listed by `srun --mpi=list`: export MPIRUN="mpiexec"
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
cd "$SLURM_SUBMIT_DIR/src"
python3 download_data.py open --dest "${DATA:-$HOME/qcxr_data}"
