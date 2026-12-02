"""Nested corpus subsets built from labelled positives (Tevatron NQ dev).

v1 picked "gold" passages by answer-string match, which often missed the passage
that actually answers the question. v2 uses the labelled positive passages from
Tevatron/wikipedia-nq (same passage ids as DPR's psgs_w100).

Subset N = positives of dev questions taken in a seeded question order (at most
POS_PER_Q per question, in the order the dataset lists them) up to N // 2
passages, then random passages up to N. The random order uses the same seed as
v1 so most passages (and their embeddings) are shared with v1.
"""
import csv
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

SEED = 42
SIZES = [1_000, 10_000, 100_000, 1_000_000]
POS_PER_Q = 3
TOTAL = 21_015_324

csv.field_size_limit(sys.maxsize)
root = Path(__file__).resolve().parent.parent
data = root / "data"
out = data / "subsets_v2"
out.mkdir(exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


dev = [json.loads(l) for l in gzip.open(data / "tevatron" / "nq-dev.jsonl.gz", "rt", encoding="utf-8")]
questions = [{"qid": q["query_id"], "question": q["query"], "answers": q["answers"],
              "positives": [int(p["docid"]) for p in q["positive_passages"]]} for q in dev]
json.dump(questions, open(out / "dev_questions.json", "w"))
log("dev questions:", len(questions))

order = list(range(len(questions)))
random.Random(SEED + 1).shuffle(order)

kept = {qi: questions[qi]["positives"][:POS_PER_Q] for qi in order}
pos_order, seen = [], set()
for qi in order:
    for pid in kept[qi]:
        if pid not in seen:
            seen.add(pid)
            pos_order.append(pid)

perm = np.random.default_rng(SEED).permutation(TOTAL)[: SIZES[-1] + 50_000] + 1

tier, summary, prev = {}, {}, set()
for ti, N in enumerate(SIZES):
    pos_ids = pos_order[: N // 2]
    ids, have = list(pos_ids), set(pos_ids)
    for pid in perm:
        if len(ids) >= N:
            break
        pid = int(pid)
        if pid not in have:
            ids.append(pid)
            have.add(pid)
    assert len(ids) == N and prev <= have
    for pid in have - prev:
        tier[pid] = ti
    prev = have
    evaluable = [qi for qi in order if all(p in have for p in kept[qi])]
    json.dump(evaluable, open(out / f"evaluable_questions_{N}.json", "w"))
    summary[N] = {"positive_passages": len(pos_ids), "random_passages": N - len(pos_ids),
                  "evaluable_questions": len(evaluable)}
    log(f"N={N:,}: positives={len(pos_ids):,} random={N-len(pos_ids):,} evaluable={len(evaluable):,}")

files = [open(out / f"passages_{N}.tsv", "w", encoding="utf-8", newline="") for N in SIZES]
writers = [csv.writer(fh, delimiter="\t", lineterminator="\n") for fh in files]
for w in writers:
    w.writerow(["id", "text", "title"])
with gzip.open(data / "psgs_w100.tsv.gz", "rt", encoding="utf-8", newline="") as f:
    r = csv.reader(f, delimiter="\t")
    next(r)
    for row in r:
        t = tier.get(int(row[0]))
        if t is not None:
            for w in writers[t:]:
                w.writerow(row)
for fh in files:
    fh.close()

# which passages of the 1M subset are not yet embedded (v1 embeddings)?
old = np.concatenate([np.load(data / "embeddings" / f"shard_{s:04d}_ids.npy") for s in range(10)])
missing = sorted(set(tier) - set(old.tolist()))
np.save(out / "missing_ids.npy", np.array(missing, dtype=np.int32))
log(f"passages in 1M v2 subset not in v1 embeddings: {len(missing):,}")

json.dump({"seed": SEED, "positives_per_question": POS_PER_Q, "source": "Tevatron/wikipedia-nq nq-dev",
           "dev_questions": len(questions), "subsets": summary, "missing_embeddings": len(missing)},
          open(out / "subsets_meta.json", "w"), indent=2)
log("done")
