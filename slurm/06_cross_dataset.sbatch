#!/bin/bash
# Train on CheXpert, test on another labeled dataset (NIH full resolution, MIMIC-CXR-JPG, ...).
# Prepare the other dataset the same way (datasets_cxr.py + preprocess_parallel.py + extract_features.py), then:
#SBATCH --partition=research-cpu
#SBATCH --job-name=qcxr-cross
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=04:00:00
#SBATCH --output=logs/cross_%j.out
module load gnu12 openmpi4 2>/dev/null || true      # Babbage/Hamilton: MPI lives behind the compiler module
set -euo pipefail
MPIRUN=${MPIRUN:-srun --mpi=pmix}                   # if pmix is not listed by `srun --mpi=list`: export MPIRUN="mpiexec"
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
A=${A:-$HOME/qcxr_data/chexpert224}; B=${B:-$HOME/qcxr_data/nih224}
cd "$SLURM_SUBMIT_DIR/src"
python3 apply_pca.py --feats "$B/feat_densenet/features.npy" --params "$A/pca64_params.npz" --out "$B/pca64_fromA.npy"
$MPIRUN python3 sweep.py --data "$A" --z "$A/pca64.npy" --feats "$A/feat_densenet/features.npy" \
     --test_data "$B" --test_z "$B/pca64_fromA.npy" --test_feats "$B/feat_densenet/features.npy" --test_split all \
     --out ../results/cross_$(basename "$A")_to_$(basename "$B") --conditions pneumothorax effusion edema atelectasis \
     --qubits 8 --seeds 10 --models logreg svm_rbf mlp qsvm_z pqk_z vqc_z dl_transfer dl_cnn
