"""Shared configuration, rank discovery and metrics for the hybrid quantum-classical CXR study."""
from __future__ import annotations

import os
import resource
import socket
import time
from contextlib import contextmanager

import numpy as np

# ChestMNIST / NIH ChestX-ray14 label order. For MIMIC-CXR swap in the CheXpert label columns.
LABELS = ["atelectasis", "cardiomegaly", "effusion", "infiltration", "mass", "nodule", "pneumonia",
          "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis", "pleural_thickening", "hernia"]
CONDITIONS = ["pneumothorax", "effusion", "edema", "atelectasis"]   # pilot order from the project brief
N_POS_GRID = [25, 50, 100, 250, 500]
QUBIT_GRID = [4, 6, 8]


def rank_and_world() -> tuple[int, int]:
    """Rank / world size under mpirun/mpiexec, torchrun or srun (first one that is set wins).

    MPI launcher variables must come first: inside an sbatch script, every process started by mpirun inherits
    the batch step's SLURM_PROCID=0 and SLURM_NTASKS, so trusting Slurm first makes every rank think it is
    rank 0 (all of them then recreate shared output files). SLURM_PROCID is only per-task under srun, so it is
    paired with SLURM_STEP_NUM_TASKS, which srun sets for its tasks but the batch script itself does not have:
    a plain `python` call inside an sbatch job (e.g. pytest) is then a single process, not rank 0 of SLURM_NTASKS."""
    for r, w in (("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"), ("PMI_RANK", "PMI_SIZE"),
                 ("PMIX_RANK", "OMPI_COMM_WORLD_SIZE"), ("RANK", "WORLD_SIZE"), ("SLURM_PROCID", "SLURM_STEP_NUM_TASKS")):
        if r in os.environ and w in os.environ:
            return int(os.environ[r]), int(os.environ[w])
    return 0, 1


def host() -> str:
    return socket.gethostname()


def max_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = store.get(key, 0.0) + time.perf_counter() - t0


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def all_metrics(y: np.ndarray, score: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                                 recall_score, roc_auc_score)
    pred = (prob >= thr).astype(int)
    return dict(auprc=float(average_precision_score(y, score)),
                auroc=float(roc_auc_score(y, score)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                brier=float(brier_score_loss(y, prob)),
                ece=expected_calibration_error(y, prob))
