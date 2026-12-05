#!/bin/bash
#SBATCH --job-name=qcxr-extract-cpu
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=8                  # 8 data-parallel ranks, each with its own strided shard of the images
#SBATCH --cpus-per-task=12          # 12 PyTorch threads per rank: 96 cores in all
#SBATCH --mem=200G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>
# CPU version of 01_extract.slurm, for when the GPU queue is long. Same outputs, same Level-1 data parallelism
# (ranks x threads instead of one rank per GPU). About 20k images: expect well under an hour, ~30 SUs (at most 96).
# Usage:  sbatch aces/01_extract_cpu.slurm                                            # 28 px pilot data
#         sbatch --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224,ZONES=1 aces/01_extract_cpu.slurm
set -euo pipefail
source aces/common.sh
OUTF="$QCXR_DATA/feat_densenet"
mkdir -p "$OUTF"; rm -f "$OUTF"/log_*.json "$OUTF"/shard_*.npz      # stale shards would confuse the merge
cd src
srun python extract_features.py --images "$QCXR_DATA/images.npy" --out "$OUTF" \
     --encoder densenet --weights "$W" --batch 64 --threads "$SLURM_CPUS_PER_TASK" ${ZONES:+--zones}
OMP_NUM_THREADS=32 python reduce.py --feats "$OUTF/features.npy" --split "$QCXR_DATA/split.npy" --out "$QCXR_DATA/pca64.npy"
if [[ -n "${ZONES:-}" ]]; then
  for MODE in zones halves; do
    OMP_NUM_THREADS=32 python reduce.py --feats "$OUTF/features_zones.npy" --split "$QCXR_DATA/split.npy" \
         --out "$QCXR_DATA/pca_$MODE.npy" --k 16 --mode $MODE
  done
fi
python -c "import json,glob;L=[json.load(open(p)) for p in glob.glob('$OUTF/log_*.json')];print('ranks',len(L),'images',sum(l['n'] for l in L),'max s',max(l['seconds'] for l in L))"
