#!/bin/bash
#SBATCH --partition=research-cpu
#SBATCH --job-name=qcxr-array
#SBATCH --array=0-63%32           # 64 array elements, at most 32 running at once
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/array_%A_%a.out
module load gnu12 openmpi4 2>/dev/null || true      # Babbage/Hamilton: MPI lives behind the compiler module
set -euo pipefail
MPIRUN=${MPIRUN:-srun --mpi=pmix}                   # if pmix is not listed by `srun --mpi=list`: export MPIRUN="mpiexec"
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
cd "$SLURM_SUBMIT_DIR/src"
/usr/bin/time -v python3 sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" --feats "$QCXR_DATA/feat_densenet/features.npy" \
     --out ../results/sweep_full --conditions pneumothorax effusion edema atelectasis --seeds 20 --threads "$SLURM_CPUS_PER_TASK" \
     --array-index "$SLURM_ARRAY_TASK_ID" --array-size 64
sacct -j "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" --format=JobID,Elapsed,MaxRSS,AveCPU,TotalCPU || true
