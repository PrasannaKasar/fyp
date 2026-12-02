"""Accuracy of fp32 / int8 / fp16 query encoders (vectors from the Kaggle kernel) on the 100k corpus.

Passage vectors are the same for every variant; only the question encoder changes.
Output: results/encoder_accuracy.json
"""
import json

import numpy as np

from common import EMB, RES, ROOT, SUB, evaluable, has_answer, load_questions, norm_tokens, read_tsv, subset_ids

KDIR = ROOT / "results" / "kaggle_encoder"
N = 100_000
qs, _ = load_questions()
ev = evaluable(N)
ids = subset_ids(N)
all_ids = np.load(EMB / "passages_1000000_ids.npy")
pos_of = {int(p): k for k, p in enumerate(all_ids)}
rows_k = np.array([pos_of[int(p)] for p in ids])
P = np.ascontiguousarray(np.load(EMB / "passages_1000000.npy", mmap_mode="r")[rows_k])
rows = read_tsv(SUB / "passages_1000000.tsv")
ans_tok = [[norm_tokens(a) for a in q["answers"]] for q in qs]
info = json.load(open(KDIR / "encoder_info.json"))
tok_cache = {}

ref = np.load(KDIR / "dev_questions_fp32.npy")
results = []
for v in ["fp32", "fp16", "int8"]:
    Q = np.load(KDIR / f"dev_questions_{v}.npy")
    cos = (Q * ref).sum(1) / (np.linalg.norm(Q, axis=1) * np.linalg.norm(ref, axis=1))
    top = np.zeros((len(ev), 100), dtype=np.int64)
    for s in range(0, len(ev), 512):
        sc = Q[ev[s:s + 512]] @ P.T
        part = np.argpartition(-sc, 100, axis=1)[:, :100]
        top[s:s + 512] = np.take_along_axis(part, np.argsort(-np.take_along_axis(sc, part, 1), axis=1), 1)
    hit = np.zeros(top.shape, dtype=bool)
    for r, qi in enumerate(ev):
        for j, local in enumerate(top[r]):
            k = int(rows_k[local])
            if k not in tok_cache:
                tok_cache[k] = norm_tokens(rows[k][1])
            hit[r, j] = has_answer(tok_cache[k], ans_tok[qi])
    res = {"variant": v, "n": N, "questions": len(ev), **info[v],
           "cosine_vs_fp32_min": round(float(cos.min()), 5), "cosine_vs_fp32_mean": round(float(cos.mean()), 5)}
    for k in (1, 5, 20, 100):
        res[f"answer@{k}"] = round(100 * hit[:, :k].any(1).mean(), 2)
    results.append(res)
    print(json.dumps(res))
json.dump(results, open(RES / "encoder_accuracy.json", "w"), indent=2)
