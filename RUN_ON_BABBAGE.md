# Running qcxr on Babbage, step by step

What you get at the end:
- the full experiment: 4 findings × 5 rarity levels × 4, 6, 8 qubits × 20 repeats, run with MPI on 128 cores
- a real scaling study on 1 → 64 MPI ranks, with speedup, efficiency and an Amdahl fit
- heatmaps (explainability) and all tables and figures

Time: about 30 minutes of your typing, plus queue time and about 5–8 hours of jobs, mostly unattended.

Everything below is typed in a terminal on Babbage. Lines starting with `#` are comments; you don't type them.

---

## Step 1. Copy the project to Babbage and unpack it

On your own computer:

```bash
scp qcxr_babbage.tar.gz <your_username>@<babbage login address>:~
```

Then log in to Babbage and run:

```bash
cd ~
tar -xzf qcxr_babbage.tar.gz          # creates the folder ~/qcxr
cd ~/qcxr
mkdir -p logs
```

**Note:** `.tar.gz` is unpacked with `tar -xzf`, not `unzip`. Keep the folder name free of spaces: `qcxr`, not `qcxr 2`.

## Step 2. Set up Python and MPI (once)

```bash
module load gnu12 openmpi4
python3 --version                                   # 3.9 is fine
pip3 install --user -r requirements.txt             # takes a few minutes; skip it if Babbage shares your Hamilton home folder
python3 -m pytest tests -q                          # must say: 5 passed
python3 -c "from mpi4py import MPI; print('MPI ok', MPI.Get_library_version()[:30])"
```

If `pytest` complains about `autoray`, run `pip3 install --user "autoray<0.7"` and try again.

## Step 3. Tell the job scripts how to start MPI (once)

```bash
srun --mpi=list
```

- If `pmix` is in that list, there is nothing to do.
- If `pmix` is **not** listed, run this, and also add the same line to the end of `~/.bashrc` so it sticks:

  ```bash
  export MPIRUN="mpiexec"
  ```

## Step 4. Download the data and the model weights (on the login node, about 2 minutes)

```bash
export QCXR_DATA=$HOME/qcxr_data/pilot
export W=$HOME/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt
mkdir -p $QCXR_DATA
cd ~/qcxr/src
python3 download_data.py chestmnist --dest $HOME/qcxr_data     # 28 px NIH chest X-rays (~80 MB, checksum-verified)
python3 download_data.py weights    --dest $HOME/weights        # DenseNet-121 trained on MIMIC only (~30 MB)
python3 make_pool.py --npz $HOME/qcxr_data/chestmnist.npz --out $QCXR_DATA   # same pool as the pilot (seed 0)
```

Put the two `export` lines at the end of `~/.bashrc` too, so every new login and every job knows where the data is.

**Check:** `ls $QCXR_DATA` shows `images.npy labels.npy split.npy pool_info.json`.

## Step 5. Submit the jobs (all at once, they wait for each other)

```bash
cd ~/qcxr
J1=$(sbatch --parsable -N 1 slurm/01_extract.sbatch)                       # GPU: DenseNet features + PCA (~10 min)
J2=$(sbatch --parsable --dependency=afterok:$J1 slurm/02_sweep_mpi.sbatch) # 4 nodes x 32 = 128 MPI ranks: main experiment
J3=$(sbatch --parsable --dependency=afterok:$J1 slurm/04_scaling.sbatch)   # scaling study, 1 -> 64 ranks (~5 h)
echo $J1 $J2 $J3
```

What each job does, and where the parallelism is:

| Job | What it does | Parallelism |
|---|---|---|
| `01_extract` | turns every X-ray into 1,024 numbers with DenseNet, then PCA | data-parallel: one MPI rank per GPU, each takes every k-th image; threaded BLAS for PCA |
| `02_sweep_mpi` | trains and grades every model (classical, quantum, deep learning) | MPI master-worker with non-blocking messages: a coordinator hands out jobs, workers ask for more |
| `04_scaling` | times the quantum kernel and the sweep on 1, 2, 4 … 64 ranks | strong scaling (same problem, more ranks) and weak scaling (problem grows with the ranks) |

## Step 6. Watch the jobs

```bash
squeue -u $USER                    # ST column: PD = waiting, R = running; nothing listed = finished
tail -f logs/extract_*.out         # Ctrl+C stops watching (not the job)
tail -f logs/sweep_*.out
sacct -j $J2 --format=JobID,State,Elapsed,MaxRSS     # after a job ends: did it finish, how long, how much memory
```

**Check after `01_extract`:** `ls $QCXR_DATA` now also shows `pca64.npy` and `feat_densenet/`.

If a job stays in `PD` for a long time, run `squeue -u $USER -o "%.10i %.20j %.8T %.20R"` to see the reason. If it says `Resources`, the cluster is busy. You can cancel it with `scancel <id>` and resubmit on fewer nodes, for example `sbatch -N 1 slurm/02_sweep_mpi.sbatch` (32 ranks; slower but starts sooner).

If the scaling job is refused for being too long, run it in two parts:

```bash
sbatch slurm/04_scaling.sbatch kernel
sbatch slurm/04_scaling.sbatch sweep
```

## Step 7. Heatmaps (explainability), after `01_extract` has finished

```bash
cd ~/qcxr/src
for C in effusion pneumothorax; do
  srun -p research-cpu -n 1 -c 8 --time=01:00:00 python3 explain.py --cond $C --n_pos 500 --qubits 8 \
       --data $QCXR_DATA --z $QCXR_DATA/pca64.npy --weights $W
done
```

Output: `figs/explain_maps_<finding>.png` and `results/explain_<finding>.json`.

## Step 8. Make the tables and figures, after `02_sweep_mpi` and `04_scaling` have finished

```bash
cd ~/qcxr/src
python3 analyze.py --cond pneumothorax effusion edema atelectasis --sweep ../results/sweep_full --data $QCXR_DATA
python3 plot_cluster_scaling.py
```

- `analyze.py` prints the head-to-head counts (how often quantum clearly won or lost) and writes `figs/perf_*`, `figs/headline_*` and `results/summary_*.csv`.
- `plot_cluster_scaling.py` prints the speedup at 64 ranks and the Amdahl serial fraction, and writes `figs/cluster_scaling.png`.

## Step 9. Bring the results home

On your own computer:

```bash
scp -r <your_username>@<babbage login address>:~/qcxr/results ./qcxr_results
scp -r <your_username>@<babbage login address>:~/qcxr/figs    ./qcxr_figs
```

Send me the `results` folder (or zip it), and I'll update the deck with the 4-finding, 20-repeat, 64-core numbers.

---

## If something goes wrong

| Message | Fix |
|---|---|
| `There are not enough slots available` | You asked MPI for more processes than the job has. In an interactive test, ask for them first: `srun -p research-cpu -N 1 -n 16 --pty bash`. |
| `mpi4py ... cannot load MPI library` / `libmpi.so not found` | `module load gnu12 openmpi4` (the job scripts already do this). |
| `srun: error: ... pmix` or `PMIX ERROR` | `export MPIRUN="mpiexec"`, then resubmit. |
| `AttributeError ... autoray` | `pip3 install --user "autoray<0.7"` |
| `python: command not found` | Use `python3`; the scripts already do. |
| `no results for edema in ../results/sweep_full` | The sweep hasn't finished, or failed. Check `logs/sweep_*.out`. |
| Job ends with `TIMEOUT` | Resubmit the same command. The sweep skips work it has already saved, so it continues where it stopped. |
| GPU job: `CUDA not available` | Check the GPU nodes are up with `sinfo -p research-gpu`, then resubmit `01_extract` with `--gres=gpu:2` added after `sbatch`. |

## Later: the CheXpert version (full-size X-rays)

The steps are at the top of `slurm/05_chexpert_pipeline.sbatch`. In short:

1. Sign in at aimi.stanford.edu and accept the agreement.
2. Download `train_cheXbert.csv` (23 MB) to Babbage, and copy the link of `CheXpert-v1.0.zip`. Don't download the zip itself.
3. `export CHEXPERT_ZIP_URL="<link>" LABELS=$HOME/data/train_cheXbert.csv`
4. Submit the stages `download → prep → features → sweep → explain`, chained with `--dependency=afterok`. The exact lines are at the top of that file.

MPI ranks pull only the ~35,000 images the study needs straight out of the 471 GB zip, so about 2 GB ends up on disk.
