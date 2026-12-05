"""rank_and_world must trust the MPI launcher over inherited Slurm batch variables (ACES bug, job 2460044)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from common import rank_and_world

ALL = ["OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "PMI_RANK", "PMI_SIZE", "PMIX_RANK", "RANK", "WORLD_SIZE",
       "SLURM_PROCID", "SLURM_NTASKS", "SLURM_STEP_NUM_TASKS"]


def _env(monkeypatch, **kv):
    for k in ALL:
        monkeypatch.delenv(k, raising=False)
    for k, v in kv.items():
        monkeypatch.setenv(k, str(v))


def test_mpirun_inside_sbatch_uses_mpi_rank(monkeypatch):
    _env(monkeypatch, SLURM_PROCID=0, SLURM_NTASKS=96, OMPI_COMM_WORLD_RANK=5, OMPI_COMM_WORLD_SIZE=96)
    assert rank_and_world() == (5, 96)


def test_srun_uses_slurm(monkeypatch):
    _env(monkeypatch, SLURM_PROCID=3, SLURM_NTASKS=8, SLURM_STEP_NUM_TASKS=8)
    assert rank_and_world() == (3, 8)


def test_plain_python_in_batch_script_is_serial(monkeypatch):
    # ACES job 2460070: pytest inside an 8-task sbatch job saw SLURM_NTASKS=8 and waited for 7 phantom ranks
    _env(monkeypatch, SLURM_PROCID=0, SLURM_NTASKS=8)
    assert rank_and_world() == (0, 1)


def test_torchrun(monkeypatch):
    _env(monkeypatch, RANK=1, WORLD_SIZE=2, SLURM_PROCID=0, SLURM_NTASKS=1)
    assert rank_and_world() == (1, 2)


def test_serial(monkeypatch):
    _env(monkeypatch)
    assert rank_and_world() == (0, 1)
