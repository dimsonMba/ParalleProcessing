# Running qcxr on ACES (Texas A&M HPRC)

ACES facts these scripts rely on (HPRC user guide, read 2026-12-03):
- `cpu` partition: Intel Xeon 8468 Sapphire Rapids, 2 × 48 = **96 cores per node**, 488 GB usable memory per node, up to 64 nodes and 3 days per job. ([Hardware](https://hprc.tamu.edu/kb/User-Guides/ACES/Hardware/), [Batch](https://hprc.tamu.edu/kb/User-Guides/ACES/Batch/))
- `gpu` partition: H100 (and A30) cards, requested with `--gres=gpu:h100:N`, up to 2 days.
- `$SCRATCH`: **1 TB and 250,000 files**, not backed up. `$HOME`: 10 GB. ([File systems](https://hprc.tamu.edu/kb/User-Guides/ACES/Filesystems_and_Files/))
- MPI: load an OpenMPI module and launch with `mpirun`. ([Compiling and running](https://hprc.tamu.edu/kb/User-Guides/ACES/Compile/))
- 1 SU = 1 core-hour on CPUs. GPU rates are on the ACES Account Management System page.

Storage is not a problem: NIH full resolution needs about 45 GB of the 1 TB scratch quota and about 112,000 files of the 250,000.
The jobs never need that much *memory*: the 224 px pool is about 1 GB as one array.

Everything below runs from `$SCRATCH/qcxr`.

## 0. Upload (5 min)

The upload file is `qcxr-aces.zip`. It holds the code, tests and ACES scripts, but no data or results.
1. ACES Shell Access: `mkdir -p $SCRATCH/qcxr`. Then ACES OnDemand portal (portal-aces.hprc.tamu.edu) → **Files** → go to `/scratch/user/<your id>/qcxr/` → **Upload** `qcxr-aces.zip`.
2. **Clusters → ACES Shell Access**, then:

```bash
cd $SCRATCH/qcxr && unzip -o qcxr-aces.zip
```

## 1. Environment, one time (15 min, login node)

```bash
bash aces/setup_env.sh
```

It ends with the test suite (`16 passed`, or more once the regional-kernel work is merged).
If `module load` fails, run `module spider OpenMPI` and `module spider Python` and put a matching pair (same GCCcore) in `aces/modules.sh`.

## 2. Data (login node; compute nodes are offline)

```bash
bash aces/download_login.sh pilot
```

This fetches ChestMNIST and the DenseNet weights (about 110 MB, checksum-verified), then builds the same pool as Phase 1.

For Phase 2 Step 1 (full-resolution NIH, about 45 GB), start it inside `tmux` so it survives a closed tab:

```bash
tmux new -s nih
```

```bash
bash aces/download_login.sh nih
```

NIH's official patient-level split is not in the bulk archives. From https://nihcc.app.box.com/v/ChestXray-NIHCC, download
`train_val_list.txt` and `test_list.txt` in your browser and upload both into `$SCRATCH/qcxr_data/nih/`.
`aces/10_nih224.slurm` refuses to run without `test_list.txt`, so the split always matches Phase 1's.

## 3. SU budget (read before submitting)

1 SU = 1 core-hour, charged for the cores a job holds times its run time. Every job has a time limit close to its
expected run time, so a stuck job stops early; the "most" column is that hard ceiling.

| Job | Run time | Expected SUs | Most SUs |
|---|---|---|---|
| `00_smoke.slurm` (run first, after extraction) | < 20 min | ~2 | 3 |
| `01_extract.slurm` (28 px), 2 H100 | ~10 min | small (GPU rate on the AMS page) | 30 min of 2 GPUs |
| `02_sweep.slurm` v2 rerun, 192 cores | ~2 h | ~350 | 768 per submission |
| scaling study (27 small jobs) | ~3 h, in parallel | ~150 | ~1,000 |
| `09_packing.slurm` | ~30 min | ~80 | 192 |
| **Paper essentials (above)** | | **~600** | |
| `10_nih224.slurm` + 224 px extraction | ~45 min | ~50 + GPU minutes | 96 + GPU |
| `02_sweep.slurm` on 224 px | ~2 h | ~350 | 768 |
| `11_concentration.slurm` | minutes | ~1 | 2 |
| `12_sweep_regional.slurm` | ~3–4 h | ~600–800 (guessed) | 768 per submission |
| **Everything** | | **~1,800** | ~4,500 |

The account had 214,111 SUs left on 2026-12-03, so everything is under 1% of it (worst case about 2%).
The allocation is shared with the PI's group, so run the paper essentials first and the Phase 2 jobs only after
the smoke test and the v2 rerun look right. Run times exclude queue waits; the cluster was 89% busy that day.

## 4. Jobs, in order

| # | Command | What it does | Estimate |
|---|---|---|---|
| 1 | `J1=$(sbatch --parsable aces/01_extract.slurm)` | DenseNet features + PCA on the 28 px pool, 2 H100s | minutes |
| 1b | `sbatch --dependency=afterok:$J1 aces/00_smoke.slurm` | tests + a tiny real sweep; log must end with `SMOKE OK`. **Wait for it before job 2.** | < 20 min, ~2 SUs |
| 2 | `sbatch aces/02_sweep.slurm` | **v2 rerun**: widened equal grids, tuned VQC, linear probe, saved scores; 192 ranks | ~2 h, ~350 SUs |
| 3 | `bash aces/submit_scaling.sh` (after job 1) | strong/weak Gram-matrix scaling + 360-task sweep scaling, P = 1…192, one right-sized job per P | ~200 SUs total |
| 4 | `sbatch --dependency=afterok:$J1 aces/09_packing.slurm` | 96 ranks packed on 1 node vs 48 per node on 2 | ~1 h, ~100–200 SUs |
| 5 | `J5=$(sbatch --parsable aces/10_nih224.slurm)` (after the NIH download) | manifest, Phase 1 pool rules, MPI resize to 224 px | < 1 h, < 100 SUs |
| 6 | `J6=$(sbatch --parsable --dependency=afterok:$J5 --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224,ZONES=1 aces/01_extract.slurm)` | features at the encoder's native 224 px, plus 6 lung-zone and left/right features | minutes |
| 7 | `sbatch --dependency=afterok:$J6 --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224,OUT=sweep_nih224 aces/02_sweep.slurm` | the race at 224 px | ~2 h, ~350 SUs |

| 8 | `sbatch --dependency=afterok:$J6 aces/11_concentration.slurm` | kernel concentration of every Phase 2 design on the new features; **read it before job 9** | minutes, ~1 SU |
| 9 | `sbatch aces/12_sweep_regional.slurm` | regional zone kernels and the left-right circuit vs their classical controls | ~3–4 h, ~600–800 SUs (guessed costs) |
| 10 | `J10=$(sbatch --parsable aces/13_same_image.slurm)` | same-image check: the 224 px set shrunk to 28 px, same split and labels; features + PCA | ~15 min, ~20 SUs |
| 11 | `sbatch --time=01:30:00 --dependency=afterok:$J10 --export=ALL,QCXR_DATA=$SCRATCH/qcxr_data/nih224_28,OUT=sweep_nih224_28 aces/02_sweep.slurm` | the 224 px sweep repeated on the shrunk images | ~20–40 min, ~60–120 SUs |

SU figures are estimates from the Babbage timings (130 core-hours of work in the v1 sweep, about 330 with the v2 grids);
Sapphire Rapids cores are probably faster. `seff <jobid>` after each job gives the real numbers.

- `squeue -u $USER` shows the queue; logs are in `logs/<job name>-<jobid>.out`.
- A sweep killed at the time limit can be **resubmitted unchanged**: finished tasks are skipped.
- If a GPU job is rejected, change `--gres=gpu:h100:2` to `gpu:a30:2`, or to `gpu:h100:1` with `--ntasks=1`, in `aces/01_extract.slurm`.
- With more than one ACES allocation, uncomment the `--account` line in the job scripts.

## 5. Bring results back

From the portal's **Files** page, download `results/` (the `sweep_*` folders, `bench_kernel_aces.jsonl`,
`aces_scal_sweep_*`, `pack_*`) and the `logs/` folder, and put them in `qcxr_phase2/results/` locally.
`src/analyze_paper.py` then regenerates every table, figure and number in the paper.
`sweep_v2/scores/` is about 250 MB; it enables the test-set bootstrap.
