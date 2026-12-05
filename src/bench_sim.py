"""Simulator throughput: circuits/s for the 2-rep ZZ overlap circuit on each available backend.
On a GPU node also pass --devices lightning.gpu (needs pennylane-lightning-gpu / cuQuantum)."""
import argparse, json, time
import numpy as np
import qkernel
ap = argparse.ArgumentParser()
ap.add_argument("--devices", nargs="+", default=["default.qubit", "lightning.qubit"])
ap.add_argument("--qubits", nargs="+", type=int, default=[4, 8, 12, 16, 20])
ap.add_argument("--out", default="../results/bench_sim.jsonl"); ap.add_argument("--seconds", type=float, default=4.0)
a = ap.parse_args()
rng = np.random.default_rng(0)
for n in a.qubits:
    X = rng.normal(size=(64, n)) * 0.5
    for dev in a.devices:
        qkernel.pair_circuit_entry(X[0], X[1], "zz", 2, dev); t0 = time.perf_counter(); c = 0
        while time.perf_counter() - t0 < a.seconds:
            qkernel.pair_circuit_entry(X[c % 64], X[(c + 7) % 64], "zz", 2, dev); c += 1
        rec = dict(device=dev, qubits=n, style="one circuit per call", circuits_per_s=c / (time.perf_counter() - t0))
        open(a.out, "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
    B = 256 if n <= 16 else 16                                # batched closed-form simulator (statevectors/s)
    Xb = rng.normal(size=(B, n)) * 0.5; t0 = time.perf_counter(); c = 0
    while time.perf_counter() - t0 < a.seconds / 2:
        qkernel.states_fast(Xb, "zz", 2); c += B
    rec = dict(device=f"batched numpy (B={B})", qubits=n, style="batched statevectors", circuits_per_s=c / (time.perf_counter() - t0))
    open(a.out, "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
