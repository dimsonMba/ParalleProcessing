#!/bin/bash
#SBATCH --partition=research-gpu
#SBATCH --job-name=qcxr-extract
#SBATCH --nodes=4                 # c11-14: 2x 2080Ti each -> 8 ranks, one per GPU (pilot: sbatch -N 1 is plenty)
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/extract_%j.out
module load gnu12 openmpi4 2>/dev/null || true      # Babbage/Hamilton: MPI lives behind the compiler module
set -euo pipefail
MPIRUN=${MPIRUN:-srun --mpi=pmix}                   # if pmix is not listed by `srun --mpi=list`: export MPIRUN="mpiexec"
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
cd "$SLURM_SUBMIT_DIR/src"
# one rank per GPU; each rank takes a strided shard of the image index and rank 0 merges
srun python3 extract_features.py --images "$QCXR_DATA/images.npy" --out "$QCXR_DATA/feat_${ENCODER:-densenet}" \
     --encoder "${ENCODER:-densenet}" --weights "$W" --batch 256 --threads "$SLURM_CPUS_PER_TASK"
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK python3 reduce.py --feats "$QCXR_DATA/feat_${ENCODER:-densenet}/features.npy" \
     --split "$QCXR_DATA/split.npy" --out "$QCXR_DATA/pca64.npy"
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,AveCPU,TRESUsageInMax%60 || true
