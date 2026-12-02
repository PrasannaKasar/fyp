"""Stats for Tevatron NQ dev, and check its passage ids/titles against psgs_w100."""
import csv, gzip, json, sys
from pathlib import Path
csv.field_size_limit(sys.maxsize)
root = Path(__file__).resolve().parent.parent
qs = [json.loads(l) for l in gzip.open(root / "data/tevatron/nq-dev.jsonl.gz", "rt")]
npos = [len(q["positive_passages"]) for q in qs]
nneg = [len(q["negative_passages"]) for q in qs]
print("questions:", len(qs), "| with >=1 positive:", sum(n > 0 for n in npos))
print("positives per q: min %d mean %.1f max %d | negatives per q: mean %.1f" % (min(npos), sum(npos)/len(npos), max(npos), sum(nneg)/len(nneg)))
want = {}
for q in qs:
    for p in q["positive_passages"]:
        want[int(p["docid"])] = p["title"]
print("unique positive passages:", len(want))
ok = bad = 0
examples = []
with gzip.open(root / "data/psgs_w100.tsv.gz", "rt", encoding="utf-8", newline="") as f:
    r = csv.reader(f, delimiter="\t"); next(r)
    for row in r:
        pid = int(row[0])
        if pid in want:
            if row[2] == want[pid]: ok += 1
            else:
                bad += 1
                if len(examples) < 3: examples.append((pid, row[2], want[pid]))
print(f"positive ids found with matching title: {ok} | title mismatch: {bad} | missing: {len(want)-ok-bad}")
for e in examples: print("mismatch:", e)
