#!/bin/bash
# One-time environment setup on an ACES LOGIN node (login nodes have internet; compute nodes do not).
# Usage, from $SCRATCH/qcxr:   bash aces/setup_env.sh
set -euo pipefail
source aces/modules.sh
python --version; mpirun --version | head -1
ENV_DIR="$SCRATCH/envs/qcxr"
# Safe to rerun. venv copies read-only files (Activate.ps1) from the Python module, so creating the same
# folder twice fails with "Permission denied". Reuse a working env; remove a half-built one first.
if [[ -x "$ENV_DIR/bin/python" ]] && "$ENV_DIR/bin/python" -c "import sys" 2>/dev/null; then
  echo "Reusing $ENV_DIR"
else
  [[ -e "$ENV_DIR" ]] && { chmod -R u+w "$ENV_DIR"; rm -rf "$ENV_DIR"; }
  python -m venv "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
# mpi4py is compiled against the loaded OpenMPI, not taken as a wheel with its own MPI.
MPICC=mpicc pip install --no-binary=mpi4py --no-cache-dir mpi4py
pip install -r requirements.txt
python -c "import mpi4py, torch, pennylane, sklearn; from mpi4py import MPI; print('mpi4py', mpi4py.__version__, MPI.Get_library_version().split(chr(10))[0][:40]); print('torch', torch.__version__, 'pennylane', pennylane.__version__)"
python -m pytest -q tests
echo "Env ready: $ENV_DIR"
