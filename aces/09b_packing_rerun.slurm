#!/bin/bash
#SBATCH --job-name=qcxr-packing2
#SBATCH --partition=cpu
#SBATCH --time=00:25:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --mem=480G
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>   # uncomment if you have more than one allocation
# Rerun of 09_packing.slurm. The first run (job 2463167) put the spread run first and found it 2.5x slower,
# all in the VQC fits. Here the order is packed -> spread -> packed, so a first-run effect shows up as the
# two packed runs disagreeing. Results go to new folders; the first run's pack_48 / pack_96 are kept.
set -euo pipefail
source aces/common.sh
# same data as job 2463167 (224 px; its rows have n_test 5000). Pinned so a login-shell QCXR_DATA cannot change it.
export QCXR_DATA=${QCXR_DATA_224:-$SCRATCH/qcxr_data/nih224}
cd src
run() {   # $1 = ranks per node, $2 = output folder
  rm -rf ../results/$2
  echo "== $2: $1 ranks per node, start $(date +%T)"
  mpirun -np 96 -npernode $1 --bind-to core --report-bindings python sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" \
       --out ../results/$2 --conditions effusion pneumothorax --seeds 20 --n_pos 100 500 --qubits 8 \
       --models svm_rbf qsvm_z qsvm_zz vqc_z --grid v1 --no-scores
}
run 96 pack2_96a
run 48 pack2_48
run 96 pack2_96b
python - <<'PY'
import glob, json, statistics as s
for name in ("pack2_96a", "pack2_48", "pack2_96b"):
    rows = [json.loads(l) for p in glob.glob(f"../results/{name}/rank_*.jsonl") for l in open(p) if l.strip()]
    fit = {m: s.mean(r["t_fit"] for r in rows if r["model"] == m) for m in sorted({r["model"] for r in rows})}
    hosts = {}
    for r in rows: hosts.setdefault(r["host"], []).append(r["t_task"])
    print(f"{name}: {len(rows)} fits, mean t_task {s.mean(r['t_task'] for r in rows):.1f} s,",
          "t_fit", {m: round(v, 1) for m, v in fit.items()}, "by host", {h: round(s.mean(v), 1) for h, v in hosts.items()})
PY
