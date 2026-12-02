"""Benchmark one saved index inside the current (edge-profile) process.

Measures: RSS before/after load, load time, per-query latency (batch size 1, like a
user typing one query), CPU time per query, and peak memory of the cgroup.
Prints one JSON line. Usage: python src/bench_index.py <variant> <N> <profile> [n_queries]
"""
import json
import os
import sys
import time

import numpy as np


def rss_mb(field="VmRSS"):
    for line in open("/proc/self/status"):
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024
    return None


def cgroup_peak_mb():
    try:
        cg = open("/proc/self/cgroup").read().strip().split("::")[-1]
        return int(open(f"/sys/fs/cgroup{cg}/memory.peak").read()) / 2**20
    except (OSError, ValueError):
        return None


variant, n, profile = sys.argv[1], int(sys.argv[2]), sys.argv[3]
n_queries = int(sys.argv[4]) if len(sys.argv) > 4 else 300
override = sys.argv[5] if len(sys.argv) > 5 else ""     # e.g. "nprobe=64,quantizer_efSearch=128"

import faiss  # noqa: E402  (imported after argv so import cost is inside the measurement)

from common import EMB, IDX, apply_params, evaluable  # noqa: E402

threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
faiss.omp_set_num_threads(threads)
Q = np.load(EMB / "dev_questions.npy")[evaluable(n)[:n_queries]]
base_rss = rss_mb()

t0 = time.perf_counter()
index = faiss.read_index(str(IDX / f"{variant}_{n}.faiss"))
apply_params(index, variant)
if override:
    faiss.ParameterSpace().set_index_parameters(index, override)
load_s = time.perf_counter() - t0
loaded_rss = rss_mb()

for q in Q[:20]:                        # warm-up
    index.search(q[None], 100)
lat = []
c0 = time.process_time()
for q in Q:
    t = time.perf_counter()
    index.search(q[None], 100)
    lat.append((time.perf_counter() - t) * 1000)
cpu_ms = (time.process_time() - c0) * 1000 / len(Q)
lat = np.array(lat)

if override:   # sweep run: also save top-100 for every evaluable question, scored later on the full machine
    from common import RES  # noqa: E402
    sweep = RES / "sweep"
    sweep.mkdir(exist_ok=True)
    allq = np.load(EMB / "dev_questions.npy")[evaluable(n)]
    _, I = index.search(allq, 100)
    np.save(sweep / f"{variant}_{n}_{override.replace(',', '_').replace('=', '-')}.npy", I.astype(np.int32))

print(json.dumps({
    "variant": variant, "n": n, "profile": profile, "threads": threads, "status": "ok", "params": override,
    "queries": len(Q), "load_s": round(load_s, 3),
    "rss_base_mb": round(base_rss, 1), "rss_loaded_mb": round(loaded_rss, 1),
    "index_ram_mb": round(loaded_rss - base_rss, 1),
    "peak_rss_mb": round(rss_mb("VmHWM"), 1), "cgroup_peak_mb": cgroup_peak_mb(),
    "lat_p50_ms": round(float(np.percentile(lat, 50)), 3),
    "lat_p95_ms": round(float(np.percentile(lat, 95)), 3),
    "lat_mean_ms": round(float(lat.mean()), 3),
    "cpu_ms_per_query": round(cpu_ms, 3),
}))
