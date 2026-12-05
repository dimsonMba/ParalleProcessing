#!/bin/bash
# Local (2-core) scaling measurements. On the cluster use slurm/04_scaling.sbatch instead.
set -u; cd "$(dirname "$0")/src"
M="mpiexec --allow-run-as-root"
W=/home/claude/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt
rm -f ../results/bench_kernel.jsonl ../results/bench_sim.jsonl ../results/bench_extract.jsonl ../results/bench_pca.jsonl; rm -rf ../results/scal_*
for t in 1 2; do OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t python3 reduce.py --feats ../data/feat_densenet_mimic/features.npy --split ../data/split.npy --out ../data/pca64.npy >> ../results/bench_pca.jsonl; done
for rep in 1 2; do for P in 1 2; do $M -n $P python3 bench_kernel.py --mode pair_mpi --n 200 --label strong; done; done
$M -n 1 python3 bench_kernel.py --mode pair_mpi --n 140 --label weak
$M -n 2 python3 bench_kernel.py --mode pair_mpi --n 198 --label weak
python3 bench_kernel.py --mode pair_joblib --workers 2 --n 200 --label strong
$M -n 1 python3 bench_kernel.py --mode pair_mpi --device default.qubit --n 60 --label device
for rep in 1 2 3; do for T in 1 2; do python3 bench_kernel.py --mode states --n 4000 --threads $T --label large; done; done
python3 bench_sim.py
for P in 1 2; do $M -n $P python3 sweep.py --out ../results/scal_sweep_dyn_$P --seeds 4 --n_pos 100 --schedule dynamic --models logreg svm_rbf mlp qsvm_z qsvm_zz vqc_z vqc_zz; done
$M -n 2 python3 sweep.py --out ../results/scal_sweep_static_2 --seeds 4 --n_pos 100 --schedule static --models logreg svm_rbf mlp qsvm_z qsvm_zz vqc_z vqc_zz
for P in 1 2; do $M -n $P python3 extract_features.py --images ../data/images.npy --out ../results/scal_extract_$P --weights $W --limit 384 --batch 32 --threads 1 >> ../results/bench_extract.jsonl; done
python3 extract_features.py --images ../data/images.npy --out ../results/scal_extract_t2 --weights $W --limit 384 --batch 32 --threads 2 >> ../results/bench_extract.jsonl
rm -rf ../results/scal_extract_*
echo ALLDONE
