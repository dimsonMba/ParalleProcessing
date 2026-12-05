#!/bin/bash
#SBATCH --job-name=qcxr-nih224
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --mem=240G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>   # uncomment if you have more than one allocation
# Phase 2, Step 1: NIH ChestX-ray14 at 224 px with Phase 1's pool rules (after `bash aces/download_login.sh nih`).
# Then: sbatch --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224 aces/01_extract.slurm
#       sbatch --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224,OUT=sweep_nih224 aces/02_sweep.slurm
set -euo pipefail
source aces/common.sh
NIH=${NIH:-$SCRATCH/qcxr_data/nih}
OUT224=${OUT224:-$SCRATCH/qcxr_data/nih224}
[[ -f "$NIH/test_list.txt" ]] || { echo "missing $NIH/test_list.txt (official patient split); see RUN_ON_ACES.md"; exit 1; }
cd src
mkdir -p ../manifests "$OUT224"
python datasets_cxr.py nih --root "$NIH" --out ../manifests/nih.csv
python select_pool.py --manifest ../manifests/nih.csv --out ../manifests/nih_pool.csv
mpirun -np "$SLURM_NTASKS" python preprocess_parallel.py --manifest ../manifests/nih_pool.csv --out "$OUT224" \
     --size 224 --threads 1 --natural_prev ../manifests/nih_pool.prev.json
python -c "import json,glob;L=[json.load(open(p)) for p in glob.glob('$OUT224/prep_log_*.json')];print('images',sum(l['n'] for l in L),'errors',sum(l['errors'] for l in L))"
