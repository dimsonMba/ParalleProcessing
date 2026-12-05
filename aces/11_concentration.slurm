#!/bin/bash
#SBATCH --job-name=qcxr-concentration
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>
# Rule before any big run: measure kernel concentration on the new features. If two different X-rays all score
# near 0 for a design, that design is not worth the sweep. Read results/kernel_concentration_phase2.json first.
set -euo pipefail
# 224 px only. Not ${QCXR_DATA:-...}: a login shell that sourced common.sh carries QCXR_DATA=pilot into sbatch.
export QCXR_DATA=${QCXR_DATA_224:-$SCRATCH/qcxr_data/nih224}
source aces/common.sh
cd src
OMP_NUM_THREADS=4 python concentration_check.py --zones "$QCXR_DATA/pca_zones.npy" --halves "$QCXR_DATA/pca_halves.npy" \
     --z "$QCXR_DATA/pca64.npy" --split "$QCXR_DATA/split.npy" --n 300 --qubits 4 6 8 \
     --out ../results/kernel_concentration_phase2.json
cat ../results/kernel_concentration_phase2.json
