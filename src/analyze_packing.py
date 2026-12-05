"""Compare per-task time with 16 vs 32 MPI ranks per node (slurm/09_packing.sbatch)."""
import glob, json, statistics
res = {}
for ppn in (16, 32):
    rows = [json.loads(l) for p in glob.glob(f"../results/pack_{ppn}/rank_*.jsonl") for l in open(p) if l.strip()]
    t = {r["task"]: r["t_task"] for r in rows}
    res[ppn] = statistics.mean(t.values()) if t else float("nan")
    print(f"{ppn} ranks/node: {len(t)} tasks, mean t_task {res[ppn]:.1f} s")
print(f"slowdown packed/spread: {res[32] / res[16]:.2f}x")
