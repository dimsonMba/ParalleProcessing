#!/bin/bash
#SBATCH --job-name=qcxr-extract
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=2                 # one rank per GPU
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:2           # if rejected: gpu:a30:2, or gpu:h100:1 with --ntasks=1
#SBATCH --mem=128G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>   # uncomment if you have more than one allocation
# Level 1: data-parallel DenseNet-121 inference, each rank takes a strided shard; then PCA (threaded BLAS).
# Usage (from $SCRATCH/qcxr):  sbatch aces/01_extract.slurm                        # 28 px pilot data
#                              sbatch --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224 aces/01_extract.slurm
#   Phase 2 regional models (224 px only: DenseNet gives a 7x7 map there):
#                              sbatch --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224,ZONES=1 aces/01_extract.slurm
set -euo pipefail
source aces/common.sh
cd src
srun python extract_features.py --images "$QCXR_DATA/images.npy" --out "$QCXR_DATA/feat_densenet" \
     --encoder densenet --weights "$W" --batch 256 --threads "$SLURM_CPUS_PER_TASK" ${ZONES:+--zones}
OMP_NUM_THREADS=16 python reduce.py --feats "$QCXR_DATA/feat_densenet/features.npy" --split "$QCXR_DATA/split.npy" \
     --out "$QCXR_DATA/pca64.npy"
if [[ -n "${ZONES:-}" ]]; then                   # per-zone PCA and a shared left/right PCA, training pool only
  for MODE in zones halves; do
    OMP_NUM_THREADS=16 python reduce.py --feats "$QCXR_DATA/feat_densenet/features_zones.npy" --split "$QCXR_DATA/split.npy" \
         --out "$QCXR_DATA/pca_$MODE.npy" --k 16 --mode $MODE
  done
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
