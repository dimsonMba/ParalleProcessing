#!/bin/bash
# Submit the whole scaling study as right-sized jobs (run on the login node, from $SCRATCH/qcxr).
#   bash aces/submit_scaling.sh            # kernel strong + weak + sweep, P = 1 ... 192
# P <= 96 fits on one 96-core node; 192 uses two nodes and crosses the InfiniBand network.
# --exclusive keeps other users' jobs off the node so timings are clean; it costs the whole node's SUs, so it is
# used only for P >= 48. Drop it below to save SUs, or add it everywhere for the cleanest numbers.
set -euo pipefail
for KIND in kernel weak sweep; do
  for P in 1 2 4 8 16 32 64 96 192; do
    if   [[ $P -gt 96 ]]; then OPTS="--nodes=2 --ntasks-per-node=96 --exclusive"
    elif [[ $P -ge 48 ]]; then OPTS="--nodes=1 --exclusive"
    else                       OPTS="--nodes=1"; fi
    # time limit = expected run time with margin, so a stuck job cannot burn SUs (sweep at P=1 takes ~2.5 h)
    case $P in 1) T=03:00:00 ;; 2) T=01:45:00 ;; 4) T=01:00:00 ;; *) T=00:45:00 ;; esac
    [[ $KIND != sweep && $P -le 4 ]] && T=00:45:00
    sbatch --ntasks=$P $OPTS --time=$T --job-name=scal-$KIND-$P aces/04_scaling.slurm $KIND
  done
done
squeue -u "$USER"
