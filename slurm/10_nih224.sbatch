#!/bin/bash
#SBATCH --partition=research-cpu
#SBATCH --job-name=qcxr-nih224
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --time=02:00:00
#SBATCH --output=logs/nih224_%j.out
# Phase 2, Step 1: NIH ChestX-ray14 at 224 px with Phase 1's pool rules.
# Before this job, on the login node (about 45 GB, MD5-checked, resumable):
#     cd src && python3 download_data.py nih --dest $HOME/qcxr_data/nih
# Then:
#     J=$(sbatch --parsable slurm/10_nih224.sbatch)                                       # manifest, pool, resize (CPU)
#     J2=$(sbatch --parsable --dependency=afterok:$J --export=ALL,QCXR_DATA=$HOME/qcxr_data/nih224 slurm/01_extract.sbatch)
#     sbatch --dependency=afterok:$J2 --export=ALL,QCXR_DATA=$HOME/qcxr_data/nih224,OUT=sweep_nih224 slurm/02_sweep_mpi.sbatch
module load gnu12 openmpi4 2>/dev/null || true
set -euo pipefail
MPIRUN=${MPIRUN:-srun --mpi=pmix}
NIH=${NIH:-$HOME/qcxr_data/nih}
OUT=${OUT224:-$HOME/qcxr_data/nih224}
cd "$SLURM_SUBMIT_DIR/src"
mkdir -p ../manifests "$OUT"
python3 datasets_cxr.py nih --root "$NIH" --out ../manifests/nih.csv           # official patient-level split
python3 select_pool.py --manifest ../manifests/nih.csv --out ../manifests/nih_pool.csv
$MPIRUN python3 preprocess_parallel.py --manifest ../manifests/nih_pool.csv --out "$OUT" --size 224 --threads 1 \
     --natural_prev ../manifests/nih_pool.prev.json
python3 -c "import json,glob;L=[json.load(open(p)) for p in glob.glob('$OUT/prep_log_*.json')];print('images',sum(l['n'] for l in L),'errors',sum(l['errors'] for l in L))"
