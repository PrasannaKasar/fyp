"""Build real FAISS indexes for one subset size from the rebuilt embeddings (same settings as
src/build_indexes.py: factory strings and search parameters from src/common.py, training sample of at
most 256,000 vectors with seed 0). Output: data/indexes/<variant>_<N>.faiss and ids_<N>.npy, the paths
edge/eval_accuracy.py and the Docker benchmark read.
Usage: python edge/build_real_index.py 100000 qhnsw_pq96 [more variants]
"""
import sys
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import D, EMB, IDX, factory_string, subset_ids  # noqa: E402

n = int(sys.argv[1])
variants = sys.argv[2:] or ["qhnsw_pq96"]
IDX.mkdir(parents=True, exist_ok=True)
faiss.omp_set_num_threads(16)
done = np.load(EMB / "passages_1000000_done.npy")
all_ids = np.load(EMB / "passages_1000000_ids.npy")
pos_of = {int(p): k for k, p in enumerate(all_ids)}
ids = subset_ids(n)
rows_k = np.array([pos_of[int(p)] for p in ids])
assert done[rows_k].all(), "subset not fully embedded yet"
P = np.ascontiguousarray(np.load(EMB / "passages_1000000.npy", mmap_mode="r")[rows_k])
np.save(IDX / f"ids_{n}.npy", ids)
for v in variants:
    t0 = time.time()
    f = factory_string(v, n)
    index = faiss.index_factory(D, f, faiss.METRIC_INNER_PRODUCT)
    if not index.is_trained:
        rng = np.random.default_rng(0)
        index.train(P[rng.choice(n, size=min(n, 256_000), replace=False)])
    index.add(P)
    path = IDX / f"{v}_{n}.faiss"
    faiss.write_index(index, str(path))
    print(f"{v} {f} N={n:,}: {path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s", flush=True)
