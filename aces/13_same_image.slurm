#!/bin/bash
#SBATCH --job-name=qcxr-same-image
#SBATCH --partition=cpu
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=8                  # 8 data-parallel extraction ranks, 12 PyTorch threads each (as 01_extract_cpu)
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>
# Same-image resolution check, step 1: shrink the 224 px NIH set to 28 px (8x8 area means), keep its split and
# labels, and extract DenseNet features + PCA exactly as for 224 px. Step 2 is the usual sweep on the result:
#   J=$(sbatch --parsable aces/13_same_image.slurm)
#   sbatch --dependency=afterok:$J --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224_28,OUT=sweep_nih224_28 aces/02_sweep.slurm
set -euo pipefail
source aces/common.sh
SRC=${QCXR_DATA_224:-$SCRATCH/qcxr_data/nih224}
export QCXR_DATA=$SCRATCH/qcxr_data/nih224_28       # pinned: a login-shell QCXR_DATA must not redirect it
cd src
python downsample.py --src "$SRC" --dst "$QCXR_DATA" --size 28
OUTF="$QCXR_DATA/feat_densenet"
mkdir -p "$OUTF"; rm -f "$OUTF"/log_*.json "$OUTF"/shard_*.npz
srun python extract_features.py --images "$QCXR_DATA/images.npy" --out "$OUTF" \
     --encoder densenet --weights "$W" --batch 64 --threads "$SLURM_CPUS_PER_TASK"
OMP_NUM_THREADS=32 python reduce.py --feats "$OUTF/features.npy" --split "$QCXR_DATA/split.npy" --out "$QCXR_DATA/pca64.npy"
python -c "import json,glob;L=[json.load(open(p)) for p in glob.glob('$OUTF/log_*.json')];print('ranks',len(L),'images',sum(l['n'] for l in L),'max s',max(l['seconds'] for l in L))"
python -c "import numpy as np;a=np.load('$SRC/split.npy');b=np.load('$QCXR_DATA/split.npy');l=np.load('$SRC/labels.npy');m=np.load('$QCXR_DATA/labels.npy');z=np.load('$QCXR_DATA/pca64.npy');print('same split',(a==b).all(),'same labels',(l==m).all(),'pca64',z.shape)"
