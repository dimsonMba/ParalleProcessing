#!/bin/bash
# Downloads, on an ACES LOGIN node (compute nodes are offline). Usage from $SCRATCH/qcxr:
#   bash aces/download_login.sh pilot     # ChestMNIST (~80 MB) + DenseNet weights (~30 MB): enough for the v2 rerun
#   bash aces/download_login.sh nih       # NIH ChestX-ray14 full resolution: ~45 GB of disk in $SCRATCH (1 TB quota)
# The NIH step resumes if interrupted; run it inside `screen` or `tmux` so a closed browser tab does not stop it.
# Archives are deleted after extraction, so peak disk use is about 45 GB + one archive (~4 GB).
set -euo pipefail
source aces/modules.sh
source "$SCRATCH/envs/qcxr/bin/activate"
cd src
case "${1:-pilot}" in
  pilot)
    python download_data.py chestmnist --dest "$SCRATCH/qcxr_data"
    python download_data.py weights --dest "$SCRATCH/weights"
    mkdir -p "$SCRATCH/qcxr_data/pilot"
    python make_pool.py --npz "$SCRATCH/qcxr_data/chestmnist.npz" --out "$SCRATCH/qcxr_data/pilot" ;;
  nih)
    python download_data.py nih --dest "$SCRATCH/qcxr_data/nih"
    echo "Now upload NIH's official train_val_list.txt and test_list.txt into $SCRATCH/qcxr_data/nih (see RUN_ON_ACES.md)." ;;
  *) echo "usage: bash aces/download_login.sh pilot|nih"; exit 1 ;;
esac
