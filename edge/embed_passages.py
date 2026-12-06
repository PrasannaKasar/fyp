"""Embed the rebuilt passage subsets with the DPR context encoder on CPU (FP32), resumably.

Writes data/embeddings_v2/passages_1000000.npy (1M x 768 float32, rows in passages_1000000.tsv order)
and passages_1000000_ids.npy, the layout src/common.py and edge/eval_accuracy.py read. Rows are filled
for the passages of the requested subset; a done-mask (passages_1000000_done.npy) lets the run resume
and later be extended to the full 1M. Also writes data/embeddings_v2/dev_questions.npy (FP32 question
vectors; the Kaggle FP32 vectors, verified identical to local encoding, cosine 1.00000).
Input format as in the DPR paper: "title [SEP] text", max 256 tokens.
Usage: python edge/embed_passages.py 100000        (then 1000000 to extend)
"""
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DPRContextEncoder, DPRContextEncoderTokenizerFast
from transformers.utils import logging

logging.set_verbosity_error()
csv.field_size_limit(sys.maxsize)
ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "data" / "subsets_v2"
EMB = ROOT / "data" / "embeddings_v2"
EMB.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
NAME = "facebook/dpr-ctx_encoder-single-nq-base"
CHUNK, BATCH = 4096, 32
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 16)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        return [row for row in r]


rows = read_tsv(SUB / "passages_1000000.tsv")
ids = np.array([int(r[0]) for r in rows], dtype=np.int32)
np.save(EMB / "passages_1000000_ids.npy", ids)
want = {int(r[0]) for r in read_tsv(SUB / f"passages_{N}.tsv")}
vec_path, done_path = EMB / "passages_1000000.npy", EMB / "passages_1000000_done.npy"
V = (np.load(vec_path, mmap_mode="r+") if vec_path.exists()
     else np.lib.format.open_memmap(vec_path, mode="w+", dtype=np.float32, shape=(len(ids), 768)))
done = np.load(done_path) if done_path.exists() else np.zeros(len(ids), dtype=bool)
todo = np.array([k for k, p in enumerate(ids) if int(p) in want and not done[k]], dtype=np.int64)
shutil.copy(ROOT / "results" / "kaggle_encoder" / "dev_questions_fp32.npy", EMB / "dev_questions.npy")
log(f"subset {N:,}: {len(want):,} passages, {int(done.sum()):,} rows already done, {len(todo):,} to embed")

tok = DPRContextEncoderTokenizerFast.from_pretrained(NAME)
model = DPRContextEncoder.from_pretrained(NAME).eval()
todo = todo[np.argsort([len(rows[k][1]) + len(rows[k][2]) for k in todo], kind="stable")]  # less padding
t0, n0 = time.time(), 0
with torch.inference_mode():
    for c in range(0, len(todo), CHUNK):
        part = todo[c:c + CHUNK]
        out = np.empty((len(part), 768), dtype=np.float32)
        for b in range(0, len(part), BATCH):
            ks = part[b:b + BATCH]
            enc = tok([rows[k][2] for k in ks], [rows[k][1] for k in ks], max_length=256, truncation=True,
                      padding=True, return_tensors="pt")
            out[b:b + len(ks)] = model(**enc).pooler_output.numpy()
        V[part] = out
        V.flush()
        done[part] = True
        np.save(done_path, done)
        n0 += len(part)
        rate = n0 / (time.time() - t0)
        log(f"{n0:,}/{len(todo):,} passages  {rate:.1f}/s  eta {(len(todo) - n0) / rate / 60:.0f} min")
assert all(done[k] for k, p in enumerate(ids) if int(p) in want)
log("done")
