"""Assemble v2 passage vectors and measure exact (flat) retrieval accuracy at each subset size.

Metrics, on the questions evaluable at that size:
  answer@k   - a top-k passage contains an answer string (DPR-style token match)
  positive@k - a top-k passage is one of the question's labelled positives
"""
import csv
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)
root = Path(__file__).resolve().parent.parent
sub = root / "data" / "subsets_v2"
e1 = root / "data" / "embeddings"
e2 = root / "data" / "embeddings_v2"
SIZES = [1_000, 10_000, 100_000, 1_000_000]
KS = [1, 5, 20, 100]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        return [row for row in r]


rows = read_tsv(sub / "passages_1000000.tsv")
ids = np.array([int(r[0]) for r in rows], dtype=np.int32)

# ---- assemble vectors in passages_1000000.tsv order ----
vec_path = e2 / "passages_1000000.npy"
if not vec_path.exists():
    pos = {int(p): k for k, p in enumerate(ids)}
    V = np.lib.format.open_memmap(vec_path, mode="w+", dtype=np.float32, shape=(len(ids), 768))
    filled = np.zeros(len(ids), dtype=bool)
    for s in range(10):
        sid = np.load(e1 / f"shard_{s:04d}_ids.npy")
        sv = np.load(e1 / f"shard_{s:04d}.npy", mmap_mode="r")
        src = [j for j, p in enumerate(sid) if int(p) in pos]
        dst = [pos[int(sid[j])] for j in src]
        V[dst] = sv[src]
        filled[dst] = True
    mid = np.load(e2 / "missing_ids.npy")
    mv = np.load(e2 / "missing_passages.npy")
    dst = [pos[int(p)] for p in mid]
    V[dst] = mv
    filled[dst] = True
    assert filled.all(), f"{(~filled).sum()} passages without vectors"
    V.flush()
    del V
    np.save(e2 / "passages_1000000_ids.npy", ids)
    log("assembled", vec_path)
V = np.load(vec_path, mmap_mode="r")
assert np.isfinite(V[:: 997]).all()


# ---- DPR-style answer matching ----
def norm_tokens(s):
    s = unicodedata.normalize("NFD", s).lower()
    return re.findall(r"\w+", s)


def has_answer(passage_tokens, answers_tokens):
    for a in answers_tokens:
        n = len(a)
        if n == 0:
            continue
        for i in range(len(passage_tokens) - n + 1):
            if passage_tokens[i:i + n] == a:
                return True
    return False


qs = json.load(open(sub / "dev_questions.json"))
Q = np.load(e2 / "dev_questions.npy")
ans_tok = [[norm_tokens(a) for a in q["answers"]] for q in qs]
tok_cache = {}

results = {}
for N in SIZES:
    n_ids = {int(r[0]) for r in read_tsv(sub / f"passages_{N}.tsv")}
    sel = np.array([k for k, p in enumerate(ids) if int(p) in n_ids])
    P = np.ascontiguousarray(V[sel])
    ev = json.load(open(sub / f"evaluable_questions_{N}.json"))
    t0 = time.time()
    top = np.zeros((len(ev), max(KS)), dtype=np.int64)
    for s in range(0, len(ev), 256):
        qi = ev[s:s + 256]
        sc = Q[qi] @ P.T
        part = np.argpartition(-sc, max(KS), axis=1)[:, :max(KS)]
        o = np.argsort(-np.take_along_axis(sc, part, 1), axis=1)
        top[s:s + 256] = sel[np.take_along_axis(part, o, 1)]
    search_s = time.time() - t0
    ans_hit = np.zeros((len(ev), max(KS)), dtype=bool)
    pos_hit = np.zeros((len(ev), max(KS)), dtype=bool)
    for n, qi in enumerate(ev):
        positives = set(qs[qi]["positives"])
        for j, k in enumerate(top[n]):
            if k not in tok_cache:
                tok_cache[k] = norm_tokens(rows[k][1])
            ans_hit[n, j] = has_answer(tok_cache[k], ans_tok[qi])
            pos_hit[n, j] = int(ids[k]) in positives
    res = {"questions": len(ev), "exact_search_seconds": round(search_s, 2)}
    for k in KS:
        res[f"answer@{k}"] = round(100 * ans_hit[:, :k].any(1).mean(), 2)
        res[f"positive@{k}"] = round(100 * pos_hit[:, :k].any(1).mean(), 2)
    results[N] = res
    log(f"N={N:,} ({len(ev)} q): " + "  ".join(f"ans@{k}={res[f'answer@{k}']}" for k in KS)
        + " | " + "  ".join(f"pos@{k}={res[f'positive@{k}']}" for k in KS))

(root / "results").mkdir(exist_ok=True)
json.dump(results, open(root / "results" / "flat_accuracy_v2.json", "w"), indent=2)
log("saved results/flat_accuracy_v2.json")
