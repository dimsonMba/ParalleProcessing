# Modules for qcxr on ACES (TAMU HPRC). Sourced by setup_env.sh and common.sh, so names live in one place.
# foss = GCC + OpenMPI + OpenBLAS (HPRC: "Do NOT mix modules from different toolchains").
# foss/2024a pairs with Python/3.12.3 (both GCCcore 13.3.0); foss/2023b with Python/3.11.5 is the fallback.
# If both fail: `module spider OpenMPI` and `module spider Python`, then pick a matching GCCcore pair.
module purge
module load foss/2024a Python/3.12.3 2>/dev/null || module load foss/2023b Python/3.11.5
