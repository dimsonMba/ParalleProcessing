# Quantum versus classical classifiers for rare chest X-ray findings, at HPC scale

Code, cluster scripts, results and paper for a parallel-processing study (MTSU, fall 2026). It asks whether
quantum kernel SVMs (QSVM) and variational quantum classifiers (VQC) beat tuned classical models when
positive examples are rare. All models get the same inputs and the same tuning and scoring protocol.

**Findings.** On 28 px images, none of 240 paired comparisons favored a quantum model after Holm correction:
64 favored the classical model and 179 were equivalent within ±0.02 AUPRC. On 224 px images the counts were
0, 38 and 177. Wider tuning grids (v3) left the verdict unchanged. The study fit 33,200 models on 192 MPI ranks,
with a master-worker scheduler keeping 85–88% of workers busy. A distributed Gram matrix sped up 44.6× on
64 ranks, but caching statevectors was about 10^5 times faster. The full write-up is in `paper/main.pdf`.

Repository: https://github.com/dimsonMba/ParalleProcessing

## Layout
| Path | Contents |
|---|---|
| `src/` | the pipeline: data pool, feature extraction, PCA, models, MPI sweep, statistics, analysis |
| `tests/` | pytest suite: quantum simulators match PennyLane, statistics, sweep, downsampling |
| `aces/` | Slurm scripts and the step-by-step runbook for the TAMU ACES cluster (`aces/RUN_ON_ACES.md`) |
| `slurm/` | earlier generic Slurm scripts (Babbage cluster, phase 1) |
| `results/` | per-fit results of every sweep (`rank_*.jsonl`), benchmarks, scaling runs; per-image scores are not included |
| `logs/` | Slurm logs of the runs used in the paper |
| `paper/` | LaTeX source (IEEEtran), references, generated tables, figures and numbers, and the PDF |
| `docs/` | design notes and the phase-1 README |
| `deck/`, `figs/` | phase-1 slide deck and figures |

## Pipeline
```
images ─► make_pool.py / downsample.py ─► extract_features.py (DenseNet-121, one rank per shard)
       ─► reduce.py (PCA-64) ─► sweep.py (MPI master-worker, 1,200 tasks × 10+ models)
       ─► analyze_paper.py (paired tests, tables, figures, numbers.tex) ─► paper/main.tex
```
Key modules:
- `qkernel.py`: the Z and ZZ feature maps, with a circuit-per-entry kernel (PennyLane) and a batched statevector kernel.
- `models.py`: all classifiers and their tuning grids (`--grid v1|v2|v3`).
- `stats.py`: Wilcoxon, TOST, Holm and bootstrap tests.
- `bench_kernel.py`: the strong- and weak-scaling benchmark.

## Data (public, not included)
- ChestMNIST (NIH ChestX-ray14 at 28×28, MedMNIST v2): https://zenodo.org/records/10519652
- NIH ChestX-ray14 at full resolution: https://nihcc.app.box.com/v/ChestXray-NIHCC
- DenseNet-121 encoder trained on MIMIC-CXR (TorchXRayVision): `src/download_data.py open` fetches it with the data.

## Running
Install the dependencies:

```
pip install -r requirements.txt        # plus an MPI runtime (Open MPI or MPICH)
```

Run the tests:

```
python -m pytest tests -q
```

To rerun the experiments on a Slurm cluster, follow `aces/RUN_ON_ACES.md`. It covers environment setup, data download,
feature extraction, the sweeps (`aces/02_sweep.slurm`), the scaling study, and the same-image resolution check.

To regenerate every number, table and figure in the paper from `results/` and `logs/`, then build the PDF:
```
python src/analyze_paper.py --res results --logs logs --out paper
tectonic paper/main.tex
```

## Notes
- Nothing in the paper is typed by hand: every number comes from `paper/generated/numbers.tex`, which
  `analyze_paper.py` writes.
- Fits are paired across models and sweeps because each training sample depends only on the finding, the
  number of positives and the seed.

## License
MIT, see `LICENSE`. The datasets and encoder weights keep their own licenses and are not part of this repository.
