# qcxr — Can quantum machine learning beat deep learning on rare chest X-ray findings?

Question: under which rare-data conditions, if any, does a quantum kernel SVM or variational quantum
classifier beat tuned classical models and deep-learning baselines on the same chest X-rays?
Built as a parallel system (MPI + shared memory + batched/GPU simulation + Slurm arrays).

## Data (all public)
| What | Link | Used for |
|---|---|---|
| ChestMNIST (NIH ChestX-ray14 at 28x28, MedMNIST v2) | https://zenodo.org/records/10519652 (official); mirror used: https://github.com/rsm-13/classifying-chestMNIST/blob/main/chestmnist.npz (MD5 02c8a6516a18b556561a56cbdd36c4a8, matches official) | images + 14 labels, official patient-level splits |
| NIH ChestX-ray14 full resolution | https://nihcc.app.box.com/v/ChestXray-NIHCC | next step |
| DenseNet-121 trained on MIMIC-CXR (TorchXRayVision) | https://github.com/mlmed/torchxrayvision/releases/download/v1/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt | frozen image encoder |
| MIMIC-CXR-JPG v2.1.0 (credentialed) | https://physionet.org/content/mimic-cxr-jpg/2.1.0/ | full study |

## Pipeline
    images -> extract_features.py (data-parallel ranks, 1 per GPU) -> reduce.py (threaded PCA)
           -> sweep.py (MPI master-worker | scatter/gather | Slurm array): per task, all 10 models
           -> analyze.py / plot_scaling.py (tables + figures) -> deck/deck_data.py -> deck/build_deck.js

| File | Role | Parallelism |
|---|---|---|
| `src/make_pool.py` | 15,394-image training pool + fixed 5,000-image test set | - |
| `src/extract_features.py` | DenseNet-121 / SigLIP embeddings | strided shards per rank (torchrun / srun / mpiexec), GPU per rank |
| `src/reduce.py` | standardise + PCA-64 on the train pool | multithreaded BLAS/LAPACK |
| `src/qkernel.py` | Z / ZZ feature maps; circuit-per-entry kernel (PennyLane); batched statevector kernel (NumPy/CuPy) | batched, GPU via `xp=cupy` |
| `src/models.py` | logreg, RBF-SVM, MLP, QSVM (Z/ZZ), VQC (Z/ZZ), DL transfer (DenseNet 1,024-d + NN head), DL CNN from scratch | torch on CPU/CUDA |
| `src/sweep.py` | condition x positives x seed x qubits grid | mpi4py non-blocking master-worker with prefetch, scatter/gather, job arrays |
| `src/bench_kernel.py`, `src/bench_sim.py` | Gram-matrix strong/weak scaling; simulator throughput | MPI rows, joblib pool, BLAS |
| `slurm/*.sbatch` | extraction, MPI sweep, job array, scaling study | Slurm (partition / node counts are placeholders) |
| `tests/test_quantum.py` | fast simulators == PennyLane circuits (1e-10) | - |

## Cluster setup notes
- **Step-by-step run guide for Babbage: `RUN_ON_BABBAGE.md`.**
- Python 3.9 (Hamilton/Babbage default): `pip install -r requirements.txt` pins `autoray<0.7`, which PennyLane 0.37 needs.
  If a newer Python module exists (`module avail python`), Python 3.10+ avoids the pin.
- Keep the folder name free of spaces (`mv "qcxr 2" qcxr`); `__MACOSX/` from a Mac unzip can be deleted.

## Reproduce (2 CPU cores, about 2.5 h)
    pip install -r requirements.txt          # + an MPI runtime
    cd src
    python make_pool.py --npz chestmnist.npz --out ../data
    mpiexec -n 2 python extract_features.py --images ../data/images.npy --out ../data/feat_densenet_mimic --weights <mimic_ch densenet .pt>
    python reduce.py --feats ../data/feat_densenet_mimic/features.npy --split ../data/split.npy --out ../data/pca64.npy
    cd .. && ./run_all.sh                    # both sweeps, then ./run_local_scaling.sh
    cd src && python analyze.py --cond effusion pneumothorax && python plot_scaling.py

## Downloading the data: `src/download_data.py`
| Command | What it gets | Automatic? |
|---|---|---|
| `python download_data.py open --dest ~/qcxr_data` | ChestMNIST + DenseNet weights + NIH ChestX-ray14 (~45 GB) | Yes (MD5-checked, resumable) |
| `mpiexec -n 32 python chexpert_remote.py --labels train_cheXbert.csv --zip "$CHEXPERT_ZIP_URL" --out <dir>` | CheXpert study subset (~35k images) streamed out of the 471 GB zip: ~75 GB transferred, ~2 GB stored | After a one-time sign-up: accept the agreement at https://aimi.stanford.edu/datasets/chexpert-chest-x-rays, download train_cheXbert.csv (23 MB), copy the zip's link |
| `python download_data.py chexpert --dest ~/qcxr_data --url "$CHEXPERT_URL"` | the whole CheXpert zip (471 GB) | same sign-up; only if you have the space |
| `python download_data.py mimic --dest ~/qcxr_data/mimic --user <name>` | MIMIC-CXR-JPG | Needs a credentialed PhysioNet account |
On the cluster: `sbatch slurm/00_download_open.sbatch`, and the `download` stage of `slurm/05_chexpert_pipeline.sbatch`.

## CheXpert run book (supervised + explainable, on the cluster)
1. Download `train_cheXbert.csv` (23 MB) from the AIMI page, `export CHEXPERT_ZIP_URL="<zip link>"`,
   then `sbatch slurm/05_chexpert_pipeline.sbatch download` (weights + checks).
2. `... prep` → manifest (patient-level split, uncertain labels as 0, radiologist validation set) and
   MPI ranks stream only the selected JPEGs out of the remote zip, resize and write one 224 px array.
3. `... features` → one rank per GPU DenseNet-121 features (MIMIC-only weights, never saw CheXpert) + PCA.
4. `... sweep` → 4 findings × 5 rarity levels × qubits 4/6/8/12 × 20 seeds, PCA and label-aware PLS,
   classical + quantum (fidelity, projected, variational, re-uploading) + deep-learning models.
5. `... explain` → Grad-CAM + quantum-vs-classical attribution maps per finding.
6. `slurm/06_cross_dataset.sbatch` → train on CheXpert, test on NIH / MIMIC-CXR (prepare them with
   `datasets_cxr.py nih|mimic` + steps 2–3).
7. `python analyze.py ...` for tables and figures.

| New file | Role |
|---|---|
| `src/download_data.py` | resumable, checksum-verified downloads for every dataset and the encoder |
| `src/chexpert_remote.py` | read CheXpert images straight out of the remote 471 GB zip with HTTP range requests, in parallel |
| `src/datasets_cxr.py` | manifests for CheXpert, NIH, MIMIC-CXR-JPG, ChestMNIST with shared label names |
| `src/preprocess_parallel.py` | MPI/thread-parallel JPEG decode + resize into a shared memmap |
| `src/apply_pca.py` | project another dataset with this dataset's PCA (cross-dataset tests) |
| `src/explain.py` | Grad-CAM, permutation importance per qubit input, image-space attribution for quantum and classical models, mask agreement (SIIM) |
| `tests/make_chexpert_fixture.py` | synthetic CheXpert-format folder for testing (not research data) |

New sweep options: `--reduce pls`, models `pqk_z/pqk_zz` (projected quantum kernel), `vqc_reup_z`
(data re-uploading), qubits above 8 (chunked complex64 kernels), `--test_data/--test_z` (cross-dataset),
`--max_test`.

## Not yet run
SigLIP encoder, CUDA / CuPy / lightning.gpu paths, Slurm scripts, more than 2 ranks, real CheXpert / MIMIC-CXR / NIH full-resolution files (the CheXpert path is tested on a synthetic fixture only).
