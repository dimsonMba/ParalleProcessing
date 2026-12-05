# Sourced by every ACES job script (run from $SCRATCH/qcxr).
source aces/modules.sh
source "$SCRATCH/envs/qcxr/bin/activate"
export QCXR_DATA=${QCXR_DATA:-$SCRATCH/qcxr_data/pilot}
export W=${W:-$SCRATCH/weights/mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs results
echo "job $SLURM_JOB_ID on $(hostname): $SLURM_JOB_NUM_NODES node(s), $SLURM_NTASKS task(s), partition $SLURM_JOB_PARTITION"
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket' || true
