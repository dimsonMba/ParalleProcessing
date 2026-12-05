#!/bin/bash
cd "$(dirname "$0")/src"
M="mpiexec --allow-run-as-root"
for C in effusion pneumothorax; do
  $M -n 2 python3 sweep.py --out ../results/sweep_$C --conditions $C --seeds 8 > ../logs/sweep_$C.log 2>&1
  echo "SWEEP_DONE $C"
done
../run_local_scaling.sh > ../logs/local_scaling.log 2>&1
echo ALL_FINISHED
