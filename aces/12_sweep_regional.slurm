#!/bin/bash
#SBATCH --job-name=qcxr-regional
#SBATCH --partition=cpu
#SBATCH --time=04:00:00          # resubmit unchanged if killed; finished tasks are skipped
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --mem=480G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>
# Phase 2, Step 4: regional zone kernels and the left-right symmetry circuit, each with its matched classical
# control (docs/phase2_architectures.md). svm_rbf and qsvm_zz are included so paired comparisons share samples.
# Needs 01_extract.slurm with ZONES=1 on the 224 px data, and a look at 11_concentration.slurm's output first.
# A job killed at the time limit can be resubmitted unchanged: finished tasks are skipped.
set -euo pipefail
# 224 px only. Not ${QCXR_DATA:-...}: a login shell that sourced common.sh carries QCXR_DATA=pilot into sbatch.
export QCXR_DATA=${QCXR_DATA_224:-$SCRATCH/qcxr_data/nih224}
source aces/common.sh
cd src
mpirun -np "$SLURM_NTASKS" python sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" \
     --zones "$QCXR_DATA/pca_zones.npy" --halves "$QCXR_DATA/pca_halves.npy" \
     --out ../results/sweep_phase2_regional --grid v2 --conditions pneumothorax effusion edema atelectasis \
     --seeds 20 --schedule dynamic --threads 1 \
     --models svm_rbf qsvm_zz rqk_z_sum rqk_zz_sum rqk_zz_prod rrbf_sum rrbf_prod lrq_z lrq_zz lrc_rbf lrc_cos
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,AveCPU,NTasks || true
