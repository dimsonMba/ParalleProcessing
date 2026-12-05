#!/bin/bash
#SBATCH --job-name=qcxr-packing
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --mem=480G
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>   # uncomment if you have more than one allocation
# Node packing: does a task run slower when every core of a node is busy (shared memory bandwidth, lower turbo)?
# Same 96-rank sweep, packed 96 per node on 1 node vs spread 48 per node on 2 nodes; compare mean t_task.
set -euo pipefail
source aces/common.sh
cd src
for PPN in 48 96; do
  rm -rf ../results/pack_$PPN
  mpirun -np 96 -npernode $PPN --bind-to core python sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" \
       --out ../results/pack_$PPN --conditions effusion pneumothorax --seeds 20 --n_pos 100 500 --qubits 8 \
       --models svm_rbf qsvm_z qsvm_zz vqc_z --grid v1 --no-scores
done
python - <<'PY'
import glob, json, statistics
r = {}
for ppn in (48, 96):
    t = {j["task"]: j["t_task"] for p in glob.glob(f"../results/pack_{ppn}/rank_*.jsonl") for j in map(json.loads, open(p)) }
    r[ppn] = statistics.mean(t.values()); print(f"{ppn} ranks/node: {len(t)} tasks, mean t_task {r[ppn]:.1f} s")
print(f"slowdown packed/spread: {r[96] / r[48]:.2f}x")
PY
