# Phase 2, Step 4: designs that use radiograph structure

Phase 1 fed whole-image PCA features into generic feature maps and found no quantum advantage. The Phase 2
designs give the circuit an input that has anatomical structure. Each one has a **classical control**
that sees exactly the same inputs, uses the same combination rule and is tuned over the same number of
settings. If a quantum design wins, the circuit helped; better inputs alone cannot explain it, because
the control has them too.

All models use the protocol from `models.py`: bandwidth and C picked by 3-fold CV on average precision,
out-of-fold Platt scaling, prior shift and threshold, then one score on the test set. The quantum designs
search `qsvm_scales()` x `QSVM_C`. The controls search `rbf_gammas()` x `QSVM_C`, where `rbf_gammas` has as
many entries as `qsvm_scales` in both grids (v2: 6 x 3 = 18 settings, v1: 4 x 3 = 12). The test
`test_controls_have_equal_settings_counts` checks these counts with `models.n_settings`.

## Inputs: lung zones and halves

`extract_features.py --zones` keeps DenseNet-121's last feature map (1024 x 7 x 7 at 224 px) and
averages it over 6 zones (`zones.py`):

| band \ side | image left | image right |
|---|---|---|
| upper (rows 0-1) | 0 `upper_left` | 1 `upper_right` |
| middle (rows 2-4) | 2 `middle_left` | 3 `middle_right` |
| lower (rows 5-6) | 4 `lower_left` | 5 `lower_right` |

Band edges are `round(i*7/3)`. Column 3, the midline (spine and mediastinum), belongs to neither half, so
the halves are columns 0-2 and 4-6 and have the same width. The script writes `features_zones.npy`
(N, 6, 1024) and `features_zones.json` (the zone slices). `features.npy` does not change. "Left" means the
left of the image, which is the patient's right on a PA film.

`reduce.py` adds two modes. Both are fitted on the training pool (`split == 0`) only:

- `--mode zones`: one PCA per zone. Output (N, 6, k), unit training-pool variance per PC.
- `--mode halves`: averages the zones into a left and a right half (weighted by cell count, so each
  equals the mean over every cell of that half), then fits **one** PCA on both halves stacked. Output
  (N, 2, k). With a shared PCA, PC *i* means the same thing on both sides, which a left-right comparison
  needs. Separate PCAs per side would make that comparison meaningless.

Without `--mode`, `reduce.py` does what it did in Phase 1.

```bash
python extract_features.py --images $D/images.npy --out $D/feat_densenet --zones
python reduce.py --feats $D/feat_densenet/features_zones.npy --split $D/split.npy --out $D/pca_zones.npy --k 16 --mode zones
python reduce.py --feats $D/feat_densenet/features_zones.npy --split $D/split.npy --out $D/pca_halves.npy --k 16 --mode halves
```

In the sweep, task qubit count `d` means **d qubits per zone** for design 1 (six d-qubit circuits) and
**d qubits per half** for design 2. The model reads the first `d` PCs of each zone or half.

## Design 1: regional quantum kernel (`rqk_{z,zz}_{sum,prod}`)

Each zone gets its own small fidelity kernel, k_j(x, x') = |<phi(s x'_j)|phi(s x_j)>|^2, with the Z or ZZ
map from Phase 1 (reps = 2, d qubits). The zone kernels are combined in one of two ways:

- `sum`: the mean of the 6 zone kernels. Each zone adds evidence on its own, and a finding in one zone
  still moves the kernel when the other five zones look normal.
- `prod`: the product. This is the fidelity kernel of the 6d-qubit product state with no entangling
  gate between zones. It is more expressive but concentrates faster, because it multiplies six numbers
  below 1.

**Control `rrbf_{sum,prod}`**: an RBF kernel exp(-gamma ||x_j - x'_j||^2) per zone on the same zone PCs,
combined by the same rule, with gamma in `rbf_gammas(d)`. `rrbf_prod` equals an ordinary RBF on the
concatenated zones (tested).

Caveat: the Z map is a product of one-qubit kernels (`z_kernel_closed_form`), so `rqk_z_*` is classical
in the same way as before. Only `rqk_zz_*` tests anything quantum. `rqk_z_*` is kept to show how much
the regional input alone changes the result.

## Design 2: left-right symmetry circuit (`lrq_{z,zz}`)

Many findings (effusion, pneumothorax, consolidation) affect one side. The design encodes the left-half
vector L and the right-half vector R of the same image, using the same map and the same shared PCs, and
computes:

- **symmetry score** s(x) = |<phi(s R)|phi(s L)>|^2, the fidelity between the two half-states of one image.
  It is 1 for a perfectly symmetric image and smaller as the halves diverge.
- **standard kernel** K_std(x, x') = k(L, L') k(R, R'), the fidelity kernel of phi(L) (x) phi(R).

The SVM kernel is K = (1 - w) K_std + w K_sym, where K_sym(x, x') = exp(-(s - s')^2 / 2 sigma^2),
sigma is the standard deviation of s on the training sample, and w = `SYM_WEIGHT` = 0.5 is fixed, not
tuned, so the budget stays at 18 settings. Each record also stores `sym_auprc_train`, the training AP of
-s alone, which shows whether the symmetry score carries signal.

**Control `lrc_{rbf,cos}`**: the same halves and the same combination. K_std = exp(-gamma(||L-L'||^2 +
||R-R'||^2)) with gamma in `rbf_gammas(2d)`. The symmetry score is either exp(-gamma ||L - R||^2) (`rbf`,
the direct counterpart of the fidelity) or cos(L, R) (`cos`, which does not depend on gamma). Both search
the same 18 settings.

Caveat: as in design 1, `lrq_z` has a closed form (its symmetry score is a product of one-qubit
fidelities), so `lrq_zz` is the real test.

## Running them

The models are registered in `sweep.py` (`--models rqk_zz_sum lrq_zz rrbf_sum lrc_rbf ...`). Two new
inputs, `--zones` and `--halves`, are loaded only when such a model is requested. `--grid v2` is still
the default. `--reduce` does not apply to these models, so their records carry `reduce=zone_pca` or
`halves_pca`. `--test_data` (cross-dataset) is refused for them for now. `MODEL_SECONDS` holds
**guessed** costs, about 2x `qsvm_*` for the zone models and 1.5x for the left-right models; replace them
with measured means after the first ACES run.

## Concentration check, before any big run

```bash
python concentration_check.py --zones $D/pca_zones.npy --halves $D/pca_halves.npy --z $D/pca64.npy \
    --split $D/split.npy --n 300 --qubits 4 6 8 --out ../results/kernel_concentration_phase2.json
```

For every design, qubit count and grid bandwidth, the script reports the mean and std of the off-diagonal
Gram entries on a training-pool subsample, the same statistic as `results/kernel_concentration.json`. For
the left-right designs it also reports the mean and std of the symmetry score. A design whose
off-diagonal std is near 0 at every grid point, or whose symmetry score is constant, will not learn
anything; drop it or widen its grid before spending cluster time. `--synthetic` runs it without data.

## Jobs needed on ACES

These are for the session that maintains `aces/`. The jobs should follow the existing scripts
(`source aces/common.sh`, `cd src`, same partitions and log paths). Nothing in `aces/` was changed here.

1. **Zone extraction.** This is `01_extract.slurm` with `--zones` added to the `extract_features.py`
   line, plus two extra `reduce.py` calls after the flat PCA:
   ```bash
   srun python extract_features.py ... --zones
   OMP_NUM_THREADS=16 python reduce.py --feats "$QCXR_DATA/feat_densenet/features_zones.npy" --split "$QCXR_DATA/split.npy" \
        --out "$QCXR_DATA/pca_zones.npy" --k 16 --mode zones
   OMP_NUM_THREADS=16 python reduce.py --feats "$QCXR_DATA/feat_densenet/features_zones.npy" --split "$QCXR_DATA/split.npy" \
        --out "$QCXR_DATA/pca_halves.npy" --k 16 --mode halves
   ```
   It works only on the 224 px data (`QCXR_DATA=$SCRATCH/qcxr_data/nih224`), where DenseNet gives a 7x7
   map. `--zones` adds 6 x 1024 float32 = 24 KB per image to rank 0's merge, about 0.7 GB per 30k images,
   which fits in the job's 128G. The GPU time is the same as without `--zones`. A cheap option is a
   `ZONES=1` switch in `01_extract.slurm`.
2. **Concentration check** (one core, a few seconds to minutes). Run it on a login node or in a 1-task
   job after step 1, and look at the result **before** step 3:
   ```bash
   python concentration_check.py --zones "$QCXR_DATA/pca_zones.npy" --halves "$QCXR_DATA/pca_halves.npy" \
        --z "$QCXR_DATA/pca64.npy" --split "$QCXR_DATA/split.npy" --n 300 --qubits 4 6 8 \
        --out ../results/kernel_concentration_phase2.json
   ```
3. **Phase 2 sweep.** This is `02_sweep.slurm` (mpirun, dynamic schedule, `--threads 1`) with the extra
   inputs and the new models:
   ```bash
   mpirun -np "$SLURM_NTASKS" python sweep.py --data "$QCXR_DATA" --z "$QCXR_DATA/pca64.npy" \
        --zones "$QCXR_DATA/pca_zones.npy" --halves "$QCXR_DATA/pca_halves.npy" \
        --out ../results/sweep_phase2_regional --grid v2 --conditions pneumothorax effusion edema atelectasis \
        --seeds 20 --schedule dynamic --threads 1 \
        --models svm_rbf qsvm_zz rqk_z_sum rqk_zz_sum rqk_zz_prod rrbf_sum rrbf_prod lrq_z lrq_zz lrc_rbf lrc_cos
   ```
   Memory per rank: each zone or half kernel is built one zone at a time. The peak is a few (n_train x
   n_test) float64 matrices plus 2^d-amplitude state batches (rows chunked by 1024), which stays well
   under the 2.5 GB per rank that 480G over 192 ranks allows, for test sets up to about 10k images.
   (`--max_test` caps the test set if needed.) From the guessed costs, the Phase 2 models add about 1.5-2x
   the Phase 1 QSVM time per task. The 8-hour limit and resubmit-to-resume behaviour stay as they are.
   `qsvm_zz` and `svm_rbf` are included so the paired comparisons run on the same tasks and samples.

Tests: `tests/test_phase2.py` (synthetic data only). They cover zone indices and pooling, the shapes
written by `extract_features --zones` (with a stand-in encoder), per-zone and shared PCA fitted on the
training pool only, PSD kernels, the zone kernel and the symmetry score against PennyLane overlap
circuits at 4 qubits, equal settings counts, the run functions, the concentration script, and a tiny
array-mode sweep.
