"""Build every index variant at every corpus size, save it, and measure its retrieval accuracy.

Run on the full machine (no edge profile). Output: data/indexes/<variant>_<N>.faiss,
results/index_build.json (build time, file size, bytes/vector, accuracy).
Usage: python src/build_indexes.py [variant ...]
"""
import json
import sys
import time

import faiss
import numpy as np

from common import (D, EMB, IDX, RES, SIZES, SUB, VARIANTS, apply_params, evaluable,
                    factory_string, has_answer, load_questions, norm_tokens, read_tsv, subset_ids)

KS = [1, 5, 20, 100]
IDX.mkdir(parents=True, exist_ok=True)
RES.mkdir(exist_ok=True)
variants = sys.argv[1:] or list(VARIANTS)
faiss.omp_set_num_threads(16)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


V = np.load(EMB / "passages_1000000.npy", mmap_mode="r")
all_ids = np.load(EMB / "passages_1000000_ids.npy")
pos_of = {int(p): k for k, p in enumerate(all_ids)}
rows = read_tsv(SUB / "passages_1000000.tsv")
qs, Q = load_questions()
ans_tok = [[norm_tokens(a) for a in q["answers"]] for q in qs]
tok_cache = {}

out_path = RES / "index_build.json"
results = json.load(open(out_path)) if out_path.exists() else []
done = {(r["variant"], r["n"]) for r in results}

for n in SIZES:
    ids = subset_ids(n)
    rows_k = np.array([pos_of[int(p)] for p in ids])
    P = np.ascontiguousarray(V[rows_k])
    ev = evaluable(n)
    for v in variants:
        if (v, n) in done:
            continue
        f = factory_string(v, n)
        t0 = time.time()
        index = faiss.index_factory(D, f, faiss.METRIC_INNER_PRODUCT)
        if not index.is_trained:
            rng = np.random.default_rng(0)
            train = P[rng.choice(n, size=min(n, 256_000), replace=False)]
            index.train(train)
        index.add(P)
        build_s = time.time() - t0
        path = IDX / f"{v}_{n}.faiss"
        faiss.write_index(index, str(path))
        np.save(IDX / f"ids_{n}.npy", ids)

        apply_params(index, v)
        t0 = time.time()
        _, I = index.search(Q[ev], max(KS))
        search_s = time.time() - t0
        ans_hit = np.zeros(I.shape, dtype=bool)
        pos_hit = np.zeros(I.shape, dtype=bool)
        for r, qi in enumerate(ev):
            positives = set(qs[qi]["positives"])
            for j, local in enumerate(I[r]):
                if local < 0:
                    continue
                k = int(rows_k[local])
                if k not in tok_cache:
                    tok_cache[k] = norm_tokens(rows[k][1])
                ans_hit[r, j] = has_answer(tok_cache[k], ans_tok[qi])
                pos_hit[r, j] = int(ids[local]) in positives
        size = path.stat().st_size
        res = {"variant": v, "n": n, "factory": f, "params": VARIANTS[v][1], "build_s": round(build_s, 1),
               "file_bytes": size, "bytes_per_vector": round(size / n, 1),
               "batch_search_s_16threads": round(search_s, 2), "questions": len(ev)}
        for k in KS:
            res[f"answer@{k}"] = round(100 * ans_hit[:, :k].any(1).mean(), 2)
            res[f"positive@{k}"] = round(100 * pos_hit[:, :k].any(1).mean(), 2)
        results.append(res)
        json.dump(results, open(out_path, "w"), indent=2)
        log(f"{v:11s} N={n:>9,}: {size/1e6:8.1f} MB ({res['bytes_per_vector']:6.1f} B/vec) build {build_s:6.1f}s "
            f"| ans@1={res['answer@1']:5.1f} ans@20={res['answer@20']:5.1f} ans@100={res['answer@100']:5.1f}")
        del index
log("done")
