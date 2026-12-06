"""Stand-in 1M-passage FAISS indexes for the Docker edge benchmark (memory, disk, latency only).

The real indexes (data/indexes/<variant>_1000000.faiss) live in the full data/ folder. Until they are
available, this builds same-type, same-size indexes from synthetic vectors drawn per dimension with the
mean and spread of 2,000 real DPR passage vectors (results/kaggle_smoke/smoke_fp32.npy). Index size and
RAM depend only on type and count, so they match the real ones; latency is approximate; accuracy is NOT
measured on these. Factory strings and search settings come from src/common.py.
Output: data/edge_indexes/<variant>_1000000_synthetic.faiss
Usage: python edge/build_synthetic_indexes.py [variant ...]   (default: flat_fp32 pq96 hnsw_int8 qhnsw_pq96)
"""
import sys
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import D, VARIANTS, factory_string  # noqa: E402

N = 1_000_000
OUT = ROOT / "data" / "edge_indexes"
OUT.mkdir(parents=True, exist_ok=True)
faiss.omp_set_num_threads(16)

real = np.load(ROOT / "results" / "kaggle_smoke" / "smoke_fp32.npy")
mu, sd = real.mean(0), real.std(0)
rng = np.random.default_rng(0)
X = np.empty((N, D), dtype=np.float32)
for s in range(0, N, 100_000):
    X[s:s + 100_000] = mu + sd * rng.standard_normal((100_000, D), dtype=np.float32)

for v in sys.argv[1:] or ["flat_fp32", "pq96", "hnsw_int8", "qhnsw_pq96"]:
    t0 = time.time()
    f = factory_string(v, N)
    index = faiss.index_factory(D, f, faiss.METRIC_INNER_PRODUCT)
    if not index.is_trained:
        index.train(X[rng.choice(N, 256_000, replace=False)])
    index.add(X)
    path = OUT / f"{v}_{N}_synthetic.faiss"
    faiss.write_index(index, str(path))
    print(f"{v:11s} {f:26s} {path.stat().st_size / 2**20:8.1f} MB  params='{VARIANTS[v][1]}'  {time.time() - t0:.0f}s",
          flush=True)
    del index
