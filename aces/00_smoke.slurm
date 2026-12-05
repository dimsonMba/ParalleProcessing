#!/bin/bash
#SBATCH --job-name=qcxr-smoke
#SBATCH --partition=cpu
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<your ACES project number>
# Run this FIRST: about 3 SUs (8 cores x 20 min at most). It checks the environment, MPI and a tiny sweep on the
# real pilot data, so a mistake costs 3 SUs here instead of hundreds in 02_sweep.slurm. It must end with SMOKE OK.
set -euo pipefail
source aces/common.sh
# rank detection: srun tasks must see distinct ranks, a plain python call must be serial
srun -n 2 python -c "import sys; sys.path.insert(0, 'src'); from common import rank_and_world as r; print('srun rank', r())"
python -c "import sys; sys.path.insert(0, 'src'); from common import rank_and_world as r; assert r() == (0, 1), r(); print('serial ok')"
mpirun -np 2 python -c "import sys; sys.path.insert(0, 'src'); from common import rank_and_world as r; print('mpirun rank', r())"
timeout 600 python -m pytest -q -x tests          # a hang fails in 10 min, not at the job limit
cd src
rm -rf ../results/smoke
mpirun -np "$SLURM_NTASKS" python sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" \
     --feats "$QCXR_DATA/feat_densenet/features.npy" --out ../results/smoke --grid v2 --conditions effusion \
     --seeds 1 --n_pos 25 --qubits 4 6 8 --vqc-steps 5 --schedule dynamic --threads 1 \
     --models logreg svm_rbf qsvm_z qsvm_zz vqc_z linear_probe
python -c "import glob,json;r=[json.loads(l) for p in glob.glob('../results/smoke/rank_*.jsonl') for l in open(p)];print(len(r),'model fits');assert len(r)>=13"
echo "SMOKE OK"
