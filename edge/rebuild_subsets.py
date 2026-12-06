"""Rebuild the nested v2 corpus subsets (1k / 10k / 100k / 1M) exactly as src/make_subsets_v2.py did.

Same seeds, same question order, same positive selection and the same random fill, so the subsets are
identical to the ones the baseline results were measured on. Differences from the original script:
it reads the questions from kaggle_dataset_dev/dev_questions.json (the file make_subsets_v2.py itself
wrote from Tevatron NQ dev, same order and fields) instead of the Tevatron download, and it does not
need the old Kaggle embedding shards (the original only used them to list passages missing embeddings).
Check: evaluable questions must be 255 / 2,572 / 6,489 / 6,489 (results/flat_accuracy_v2.json).

Needs data/psgs_w100.tsv.gz. Output: data/subsets_v2/{passages_N.tsv, evaluable_questions_N.json,
dev_questions.json, subsets_meta.json}
"""
import csv
import gzip
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SEED = 42
SIZES = [1_000, 10_000, 100_000, 1_000_000]
POS_PER_Q = 3
TOTAL = 21_015_324
EXPECTED_EVALUABLE = {1_000: 255, 10_000: 2_572, 100_000: 6_489, 1_000_000: 6_489}

csv.field_size_limit(sys.maxsize)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "subsets_v2"
OUT.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


src = ROOT / "kaggle_dataset_dev" / "dev_questions.json"
questions = json.load(open(src))
shutil.copy(src, OUT / "dev_questions.json")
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
    assert len(evaluable) == EXPECTED_EVALUABLE[N], (N, len(evaluable))
    json.dump(evaluable, open(OUT / f"evaluable_questions_{N}.json", "w"))
    summary[N] = {"positive_passages": len(pos_ids), "random_passages": N - len(pos_ids),
                  "evaluable_questions": len(evaluable)}
    log(f"N={N:,}: positives={len(pos_ids):,} random={N - len(pos_ids):,} evaluable={len(evaluable):,} (matches)")

files = [open(OUT / f"passages_{N}.tsv", "w", encoding="utf-8", newline="") for N in SIZES]
writers = [csv.writer(fh, delimiter="\t", lineterminator="\n") for fh in files]
for w in writers:
    w.writerow(["id", "text", "title"])
counts = [0] * len(SIZES)
t0 = time.time()
with gzip.open(DATA / "psgs_w100.tsv.gz", "rt", encoding="utf-8", newline="") as f:
    r = csv.reader(f, delimiter="\t")
    next(r)
    for n, row in enumerate(r, 1):
        t = tier.get(int(row[0]))
        if t is not None:
            for k in range(t, len(SIZES)):
                writers[k].writerow(row)
                counts[k] += 1
        if n % 3_000_000 == 0:
            log(f"streamed {n:,} passages ({time.time() - t0:.0f}s)")
for fh in files:
    fh.close()
for N, c in zip(SIZES, counts):
    assert c == N, (N, c)
json.dump({"seed": SEED, "positives_per_question": POS_PER_Q, "source": str(src.relative_to(ROOT)),
           "dev_questions": len(questions), "subsets": summary}, open(OUT / "subsets_meta.json", "w"), indent=2)
log("done; all subset sizes and evaluable counts match the baseline")
