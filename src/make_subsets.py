"""Build nested corpus subsets of the DPR Wikipedia passages (psgs_w100).

Pass 1 streams the passage file and finds "gold" passages: passages whose text
contains an answer string for an NQ test question (lower-cased, word-boundary
match, answers shorter than MIN_ANS_LEN characters ignored). For each question
at most GOLD_PER_Q gold passages are kept, chosen uniformly by reservoir sampling.

Subset N = gold passages of the first questions (in a seeded question order) up to
N // 2 passages, then random passages up to N. Subsets are nested
(subset 1k is inside 10k, and so on). For each subset we also record which
questions have all their kept gold passages inside it ("evaluable" questions).

Pass 2 streams the file again and writes passages_<N>.tsv for each N.
"""
import ast
import csv
import gzip
import json
import random
import sys
import time
from pathlib import Path

import ahocorasick
import numpy as np

SEED = 42
SIZES = [1_000, 10_000, 100_000, 1_000_000]
GOLD_PER_Q = 3
MIN_ANS_LEN = 3
TOTAL = 21_015_324

root = Path(__file__).resolve().parent.parent
data = root / "data"
out = data / "subsets"
out.mkdir(exist_ok=True)
psgs = data / "psgs_w100.tsv.gz"

csv.field_size_limit(sys.maxsize)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def is_word_char(c):
    return c.isalnum()


# ---------- questions -> patterns ----------
questions = []
with open(data / "nq-test.qa.csv", encoding="utf-8") as f:
    for row in csv.reader(f, delimiter="\t"):
        questions.append((row[0], ast.literal_eval(row[1])))
log("questions:", len(questions))

pattern_to_q = {}
for qi, (_, answers) in enumerate(questions):
    for a in answers:
        a = a.lower().strip()
        if len(a) >= MIN_ANS_LEN:
            pattern_to_q.setdefault(a, set()).add(qi)
log("unique answer patterns:", len(pattern_to_q))
no_pattern = sum(1 for _, ans in questions if not any(len(a.strip()) >= MIN_ANS_LEN for a in ans))
log("questions with no usable answer string:", no_pattern)

A = ahocorasick.Automaton()
for p, qs in pattern_to_q.items():
    A.add_word(p, (len(p), tuple(qs)))
A.make_automaton()

# ---------- pass 1: find gold passages ----------
cache = out / "gold.json"
if cache.exists():
    gold = {int(k): v for k, v in json.load(open(cache)).items()}
    log("loaded cached gold for", len(gold), "questions")
else:
    rng = random.Random(SEED)
    gold = {}      # qi -> reservoir of passage ids
    seen = {}      # qi -> number of matching passages so far
    t0 = time.time()
    with gzip.open(psgs, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for n, row in enumerate(reader, 1):
            pid, text = int(row[0]), row[1].lower()
            hit = set()
            for end, (plen, qs) in A.iter(text):
                start = end - plen + 1
                if start > 0 and is_word_char(text[start - 1]):
                    continue
                if end + 1 < len(text) and is_word_char(text[end + 1]):
                    continue
                hit.update(qs)
            for qi in hit:
                c = seen.get(qi, 0) + 1
                seen[qi] = c
                res = gold.setdefault(qi, [])
                if len(res) < GOLD_PER_Q:
                    res.append(pid)
                else:
                    j = rng.randrange(c)
                    if j < GOLD_PER_Q:
                        res[j] = pid
            if n % 1_000_000 == 0:
                log(f"pass 1: {n:,} passages, {len(gold)} questions with gold, {time.time()-t0:.0f}s")
    json.dump(gold, open(cache, "w"))
    log("pass 1 done; questions with >=1 gold passage:", len(gold))

# ---------- choose subsets ----------
qrng = random.Random(SEED + 1)
order = [q for q in range(len(questions)) if q in gold]
qrng.shuffle(order)

# gold passages in question order (deduplicated), remembering which question each belongs to
gold_order, owner = [], {}
for qi in order:
    for pid in gold[qi]:
        if pid not in owner:
            owner[pid] = qi
            gold_order.append(pid)

perm = np.random.default_rng(SEED).permutation(TOTAL)[: SIZES[-1] + 20_000] + 1  # passage ids are 1..TOTAL

tier = {}          # passage id -> index of smallest subset containing it
summary = {}
prev_ids = set()
for ti, N in enumerate(SIZES):
    g_budget = N // 2
    gold_ids = gold_order[:g_budget]
    ids = list(gold_ids)
    have = set(ids)
    for pid in perm:
        if len(ids) >= N:
            break
        pid = int(pid)
        if pid not in have:
            ids.append(pid)
            have.add(pid)
    assert len(ids) == N and prev_ids <= have, f"subset {N} not nested or wrong size"
    for pid in have - prev_ids:
        tier[pid] = ti
    prev_ids = have
    # questions whose kept gold passages are all inside this subset
    evaluable = [qi for qi in order if all(p in have for p in gold[qi])]
    summary[N] = {"passages": N, "gold_passages": len(gold_ids), "random_passages": N - len(gold_ids),
                  "evaluable_questions": len(evaluable)}
    json.dump(evaluable, open(out / f"evaluable_questions_{N}.json", "w"))
    log(f"N={N:,}: gold={len(gold_ids):,} random={N-len(gold_ids):,} evaluable questions={len(evaluable):,}")

# ---------- pass 2: write subset files ----------
files = [open(out / f"passages_{N}.tsv", "w", encoding="utf-8", newline="") for N in SIZES]
writers = [csv.writer(fh, delimiter="\t", lineterminator="\n") for fh in files]
for w in writers:
    w.writerow(["id", "text", "title"])
with gzip.open(psgs, "rt", encoding="utf-8", newline="") as f:
    reader = csv.reader(f, delimiter="\t")
    next(reader)
    for row in reader:
        t = tier.get(int(row[0]))
        if t is not None:
            for w in writers[t:]:
                w.writerow(row)
for fh in files:
    fh.close()

json.dump({"seed": SEED, "gold_per_question": GOLD_PER_Q, "min_answer_len": MIN_ANS_LEN,
           "questions_total": len(questions), "questions_with_gold": len(gold),
           "questions_without_usable_answer_string": no_pattern, "subsets": summary},
          open(out / "subsets_meta.json", "w"), indent=2)
log("done")
