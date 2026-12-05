#!/bin/bash
#SBATCH --partition=research-cpu
#SBATCH --job-name=qcxr-scaling
#SBATCH --nodes=4                 # Babbage
#SBATCH --ntasks-per-node=16
#SBATCH --exclusive
#SBATCH --time=10:00:00          # whole job ~5 h; or run the parts separately: sbatch 04_scaling.sbatch kernel | sweep
#SBATCH --output=logs/scaling_%j.out
module load gnu12 openmpi4 2>/dev/null || true      # Babbage/Hamilton: MPI lives behind the compiler module
set -euo pipefail
MPIRUN=${MPIRUN:-srun --mpi=pmix}                   # if pmix is not listed by `srun --mpi=list`: export MPIRUN="mpiexec"
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
PART=${1:-all}
cd "$SLURM_SUBMIT_DIR/src"
N=600                              # strong scaling: fixed problem (180k kernel entries), growing ranks
if [[ $PART == all || $PART == kernel ]]; then
for P in 1 2 4 8 16 32 64; do
  $MPIRUN -n $P python3 bench_kernel.py --mode pair_mpi --z "$QCXR_DATA/pca64.npy" --n $N --label strong --out ../results/bench_kernel_cluster.jsonl
done
for P in 1 2 4 8 16 32 64; do       # weak scaling: entries per rank constant -> n grows as sqrt(P)
  NW=$(python3 -c "import math;print(int(round(300*math.sqrt($P))))")
  $MPIRUN -n $P python3 bench_kernel.py --mode pair_mpi --z "$QCXR_DATA/pca64.npy" --n $NW --label weak --out ../results/bench_kernel_cluster.jsonl
done
fi
if [[ $PART == all || $PART == sweep ]]; then
# Sweep strong scaling. Phase 1 used 48 uneven tasks, so at 64 ranks most workers had nothing to do.
# Here: 720 cheap tasks (4 findings x 3 sizes x 3 qubit counts x 20 seeds, ~10 s each), >= 11 tasks per worker.
for P in 1 2 4 8 16 32 64; do
  rm -rf ../results/scal_sweep_$P
  $MPIRUN -n $P python3 sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" --out ../results/scal_sweep_$P \
       --conditions pneumothorax effusion edema atelectasis --seeds 20 --n_pos 25 100 500 --qubits 4 6 8 \
       --models logreg svm_rbf qsvm_z qsvm_zz --grid v1 --no-scores
done
fi
python3 plot_cluster_scaling.py || true
