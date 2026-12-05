#!/bin/bash
# Quick "best shot for quantum" check on the pilot data (effusion, 8 and 12 qubits).
cd "$(dirname "$0")/src"
M="mpiexec --allow-run-as-root -n 2"
COMMON="--conditions effusion --n_pos 25 100 500 --seeds 4"
$M python3 sweep.py --out ../results/best_pca8  $COMMON --qubits 8  --reduce pca --models logreg svm_rbf mlp qsvm_z pqk_z pqk_zz vqc_z vqc_reup_z > ../logs/best_pca8.log 2>&1;  echo DONE pca8
$M python3 sweep.py --out ../results/best_pls8  $COMMON --qubits 8  --reduce pls --models logreg svm_rbf mlp qsvm_z pqk_z pqk_zz vqc_z vqc_reup_z > ../logs/best_pls8.log 2>&1;  echo DONE pls8
$M python3 sweep.py --out ../results/best_pls12 $COMMON --qubits 12 --reduce pls --models logreg svm_rbf mlp qsvm_z pqk_z pqk_zz > ../logs/best_pls12.log 2>&1; echo DONE pls12
echo BEST_FINISHED
