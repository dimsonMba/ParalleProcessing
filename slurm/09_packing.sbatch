#!/bin/bash
#SBATCH --partition=research-cpu
#SBATCH --job-name=qcxr-packing
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=32
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=logs/packing_%j.out
# Node packing: Phase 1 tasks ran ~2x slower on full nodes. Is that hyper-threading (32 "CPUs" = 16 cores x 2)
# or shared memory bandwidth? Same 64-rank sweep, packed 32 per node on 2 nodes vs spread 16 per node on 4 nodes.
# Compare mean t_task in results/pack_32 vs results/pack_16 (python3 analyze_packing.py).
module load gnu12 openmpi4 2>/dev/null || true
set -euo pipefail
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
cd "$SLURM_SUBMIT_DIR/src"
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA' || true
for PPN in 16 32; do
  NODES=$((64 / PPN))
  rm -rf ../results/pack_$PPN
  srun --mpi=pmix -N $NODES -n 64 --ntasks-per-node=$PPN --cpu-bind=cores python3 sweep.py --data "$QCXR_DATA" \
       --z "$QCXR_DATA/pca64.npy" --out ../results/pack_$PPN --conditions effusion pneumothorax --seeds 20 \
       --n_pos 100 500 --qubits 8 --models svm_rbf qsvm_z qsvm_zz vqc_z --grid v1 --no-scores
done
python3 analyze_packing.py
