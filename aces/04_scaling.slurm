#!/bin/bash
#SBATCH --job-name=qcxr-scaling
#SBATCH --partition=cpu
#SBATCH --time=00:45:00          # submit_scaling.sh raises this for P <= 4
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>
# One scaling measurement on P = $SLURM_NTASKS ranks. Submit one job per P with aces/submit_scaling.sh, so a
# 1-rank run does not hold two idle nodes. Usage: sbatch --ntasks=P [--nodes=N] aces/04_scaling.slurm kernel|weak|sweep
set -euo pipefail
source aces/common.sh
P=$SLURM_NTASKS
cd src
case "$1" in
  kernel)   # strong: fixed 600-image Gram matrix, 180,300 one-circuit entries (ZZ map, 8 qubits)
    mpirun -np $P python bench_kernel.py --mode pair_mpi --z "$QCXR_DATA/pca64.npy" --n 600 --label strong \
         --out ../results/bench_kernel_aces.jsonl ;;
  weak)     # entries per rank constant: n grows as sqrt(P)
    NW=$(python -c "import math;print(int(round(300*math.sqrt($P))))")
    mpirun -np $P python bench_kernel.py --mode pair_mpi --z "$QCXR_DATA/pca64.npy" --n $NW --label weak \
         --out ../results/bench_kernel_aces.jsonl ;;
  sweep)    # strong: 360 cheap tasks (Phase 1 used only 48 uneven ones)
    rm -rf ../results/aces_scal_sweep_$P
    mpirun -np $P python sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" --out ../results/aces_scal_sweep_$P \
         --conditions pneumothorax effusion --seeds 20 --n_pos 25 100 500 --qubits 4 6 8 \
         --models logreg svm_rbf qsvm_z qsvm_zz --grid v1 --no-scores ;;
  *) echo "usage: sbatch --ntasks=P aces/04_scaling.slurm kernel|weak|sweep"; exit 1 ;;
esac
