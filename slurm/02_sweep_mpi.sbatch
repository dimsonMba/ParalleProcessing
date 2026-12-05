#!/bin/bash
#SBATCH --partition=research-cpu
#SBATCH --job-name=qcxr-sweep
#SBATCH --nodes=4                 # Babbage
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00          # v2 grids: about 4x the v1 work (v1 took 64 min)
#SBATCH --output=logs/sweep_%j.out
module load gnu12 openmpi4 2>/dev/null || true      # Babbage/Hamilton: MPI lives behind the compiler module
set -euo pipefail
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket' || true   # record cores vs hardware threads
MPIRUN=${MPIRUN:-srun --mpi=pmix}                   # if pmix is not listed by `srun --mpi=list`: export MPIRUN="mpiexec"
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
cd "$SLURM_SUBMIT_DIR/src"
$MPIRUN python3 sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" --feats "$QCXR_DATA/feat_densenet/features.npy" \
     --out ../results/${OUT:-sweep_v2} --grid ${GRID:-v2} --conditions pneumothorax effusion edema atelectasis --seeds 20 \
     --schedule dynamic --threads 1             # GRID=v1 OUT=sweep_full reproduces Phase 1 (job 91907)
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,AveCPU,NTasks || true
