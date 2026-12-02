"""Check the Kaggle embeddings, then sanity-check retrieval accuracy on the 100k subset."""
import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)
root = Path(__file__).resolve().parent.parent
emb = root / "data" / "embeddings"
sub = root / "data" / "subsets"

# ---- structural checks ----
vecs, ids = [], []
for s in range(10):
    v = np.load(emb / f"shard_{s:04d}.npy", mmap_mode="r")
    i = np.load(emb / f"shard_{s:04d}_ids.npy")
    assert v.shape == (100_000, 768) and v.dtype == np.float32, (s, v.shape, v.dtype)
    assert i.shape == (100_000,)
    assert np.isfinite(v).all(), f"non-finite values in shard {s}"
    vecs.append(v)
    ids.append(i)
ids = np.concatenate(ids)
print("shards ok: 10 x (100000, 768) float32, all finite")

tsv = sub / "passages_1000000.tsv"
rows = []
with open(tsv, encoding="utf-8", newline="") as f:
    r = csv.reader(f, delimiter="\t")
    next(r)
    for row in r:
        rows.append(row)
tsv_ids = np.array([int(x[0]) for x in rows], dtype=np.int32)
assert len(tsv_ids) == 1_000_000 and (tsv_ids == ids).all(), "ids do not match passages_1000000.tsv order"
print("ids match passages_1000000.tsv row for row; unique:", len(set(ids.tolist())))

q = np.load(emb / "questions.npy")
assert q.shape == (3610, 768) and np.isfinite(q).all()
print("questions:", q.shape)

norms = np.concatenate([np.linalg.norm(v[:5000], axis=1) for v in vecs])
print(f"passage vector norms (first 5k of each shard): min {norms.min():.1f} mean {norms.mean():.1f} max {norms.max():.1f}")

# ---- sanity retrieval on the 100k subset ----
with open(sub / "passages_100000.tsv", encoding="utf-8", newline="") as f:
    r100 = csv.reader(f, delimiter="\t")
    next(r100)
    ids100 = [int(x[0]) for x in r100]
row_of = {int(p): k for k, p in enumerate(ids.tolist())}
sel = np.array([row_of[p] for p in ids100])
P = np.concatenate([np.asarray(v) for v in vecs])[sel]          # 100k x 768
texts = [rows[k][2] + " " + rows[k][1] for k in sel]            # title + text
texts_l = [t.lower() for t in texts]

questions = []
with open(root / "data" / "nq-test.qa.csv", encoding="utf-8") as f:
    for row in csv.reader(f, delimiter="\t"):
        questions.append((row[0], ast.literal_eval(row[1])))
evaluable = json.load(open(sub / "evaluable_questions_100000.json"))

top = np.zeros((len(evaluable), 100), dtype=np.int64)
for s in range(0, len(evaluable), 256):
    qi = evaluable[s:s + 256]
    sc = q[qi] @ P.T
    part = np.argpartition(-sc, 100, axis=1)[:, :100]
    o = np.argsort(-np.take_along_axis(sc, part, 1), axis=1)
    top[s:s + 256] = np.take_along_axis(part, o, 1)


def hit(qi, p):
    t = texts_l[p]
    return any(a.lower() in t for a in questions[qi][1])


for k in (1, 5, 20, 100):
    acc = np.mean([any(hit(qi, p) for p in top[n, :k]) for n, qi in enumerate(evaluable)])
    print(f"100k subset, {len(evaluable)} evaluable questions: top-{k} answer-in-passage accuracy = {acc*100:.1f}%")

for n in (0, 1, 2):
    qi = evaluable[n]
    p = top[n, 0]
    print(f"\nQ: {questions[qi][0]}   (answers: {questions[qi][1]})")
    print(f"top-1: [{rows[sel[p]][2]}] {rows[sel[p]][1][:200]}...")
