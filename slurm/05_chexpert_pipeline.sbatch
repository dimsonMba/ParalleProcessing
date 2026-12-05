#!/bin/bash
# CheXpert end to end on the cluster. Submit in stages with dependencies:
#   After signing in at aimi.stanford.edu and accepting the agreement:
#     - download train_cheXbert.csv (23 MB) to the cluster
#     - copy the download link of CheXpert-v1.0.zip (471 GB) -- the zip itself is NOT downloaded
#   export CHEXPERT_ZIP_URL="<link>"  LABELS=$HOME/data/train_cheXbert.csv
#   J0=$(sbatch --parsable slurm/05_chexpert_pipeline.sbatch download)
#   J1=$(sbatch --parsable --dependency=afterok:$J0 slurm/05_chexpert_pipeline.sbatch prep)
#   J2=$(sbatch --parsable --dependency=afterok:$J1 slurm/05_chexpert_pipeline.sbatch features)
#   J3=$(sbatch --parsable --dependency=afterok:$J2 slurm/05_chexpert_pipeline.sbatch sweep)
#        sbatch --dependency=afterok:$J3 slurm/05_chexpert_pipeline.sbatch explain
# Babbage layout (MTSU HPC intro docs): research-cpu = c1-10 (32 threads, 64 GB); research-gpu = c11-14 (2x 2080Ti)
# + c17-21 (1x A5000). The GPU stage overrides the partition:  sbatch -p research-gpu --gres=gpu:2 ... features
# Disk: only the selected images are fetched out of the remote zip (~35k images, ~75 GB transferred, ~2 GB stored).
#SBATCH --job-name=qcxr-chexpert
#SBATCH --partition=research-cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=2
#SBATCH --time=24:00:00
#SBATCH --output=logs/chexpert_%x_%j.out
module load gnu12 openmpi4 2>/dev/null || true      # Babbage/Hamilton: MPI lives behind the compiler module
set -euo pipefail
MPIRUN=${MPIRUN:-srun --mpi=pmix}                   # if pmix is not listed by `srun --mpi=list`: export MPIRUN="mpiexec"
QCXR_DATA=${QCXR_DATA:-$HOME/qcxr_data/pilot}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
STAGE=${1:?stage: download | prep | features | sweep | explain}
LABELS=${LABELS:-$HOME/data/train_cheXbert.csv}
OUT=${OUT:-$HOME/qcxr_data/chexpert224}
W=${W:-$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}   # MIMIC-only encoder: never saw CheXpert
cd "$SLURM_SUBMIT_DIR/src"; mkdir -p ../manifests ../logs
case $STAGE in
  download)  # encoder weights; check the labels file and zip link are in place
    python3 download_data.py weights --dest "$(dirname "$W")"
    test -f "$LABELS" || { echo "missing $LABELS (download train_cheXbert.csv from aimi.stanford.edu)"; exit 1; }
    : "${CHEXPERT_ZIP_URL:?export CHEXPERT_ZIP_URL first}" ;;
  prep)      # pick the study subset from the labels, then every MPI rank streams its share of JPEGs out of the
             # remote zip (HTTP range requests), resizes to 224 px and writes into one shared array. Add --all for every image.
    $MPIRUN python3 chexpert_remote.py --labels "$LABELS" --zip "$CHEXPERT_ZIP_URL" --out "$OUT" --size 224 --uncertain zeros ;;
  features)  # one rank per GPU (override the node/task layout on the command line), then threaded PCA
    srun --ntasks-per-node=${GPUS_PER_NODE:-2} --gpus-per-task=1 python3 extract_features.py --images "$OUT/images.npy" \
         --out "$OUT/feat_densenet" --weights "$W" --batch 256 --threads "$SLURM_CPUS_PER_TASK"
    OMP_NUM_THREADS=16 python3 reduce.py --feats "$OUT/feat_densenet/features.npy" --split "$OUT/split.npy" --out "$OUT/pca64.npy" ;;
  sweep)     # full grid: 4 findings x 5 rarity levels x 4 qubit sizes x 20 seeds, PCA and label-aware PLS
    for R in pca pls; do
      $MPIRUN python3 sweep.py --data "$OUT" --z "$OUT/pca64.npy" --feats "$OUT/feat_densenet/features.npy" \
           --out ../results/chexpert_${R} --reduce $R --conditions pneumothorax effusion edema atelectasis --qubits 4 6 8 12 --seeds 20 --max_test 10000 \
           --models logreg svm_rbf mlp qsvm_z qsvm_zz pqk_z pqk_zz vqc_z vqc_reup_z logreg_pca64 dl_transfer dl_cnn
    done ;;
  explain)   # heatmaps + quantum-vs-classical attribution for each finding
    for C in pneumothorax effusion edema atelectasis; do
      python3 explain.py --cond $C --n_pos 500 --qubits 8 --data "$OUT" --z "$OUT/pca64.npy" --weights "$W" --out ../figs/chexpert --res ../results
    done ;;
esac
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,AveCPU,TotalCPU || true
