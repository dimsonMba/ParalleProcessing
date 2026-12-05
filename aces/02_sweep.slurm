#!/bin/bash
#SBATCH --job-name=qcxr-sweep
#SBATCH --partition=cpu
#SBATCH --time=04:00:00          # expected ~2 h; if killed, resubmit unchanged (finished tasks are skipped)
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=96        # 192 MPI ranks: 1 master + 191 workers
#SBATCH --cpus-per-task=1
#SBATCH --mem=480G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>   # uncomment if you have more than one allocation
# Level 2: MPI master-worker sweep, 4 findings x 5 sizes x 3 qubit counts x 20 seeds = 1,200 tasks.
# Usage:  sbatch aces/02_sweep.slurm                                  # v2 grids on the 28 px data -> results/sweep_v2
#         sbatch --export=ALL,GRID=v1,OUT=sweep_v1_aces aces/02_sweep.slurm   # reproduce Phase 1 on ACES
#         sbatch --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224,OUT=sweep_nih224 aces/02_sweep.slurm
#         v3 grids, only the models whose grids changed (others reuse the v2 run; same training samples):
#         sbatch --export=ALL,GRID=v3,OUT=sweep_v3,MODELS=svm_rbf:qsvm_z:qsvm_zz:vqc_z:vqc_zz aces/02_sweep.slurm
# A job killed at the time limit can be resubmitted unchanged: finished tasks are skipped.
set -euo pipefail
source aces/common.sh
cd src
mpirun -np "$SLURM_NTASKS" python sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" \
     --feats "$QCXR_DATA/feat_densenet/features.npy" --out "../results/${OUT:-sweep_v2}" --grid "${GRID:-v2}" \
     --conditions pneumothorax effusion edema atelectasis --seeds 20 --schedule dynamic --threads 1 ${MODELS:+--models ${MODELS//:/ }}
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,AveCPU,NTasks || true
