"""Embed (on CPU, fp32) the v2 passages missing from the v1 Kaggle embeddings, and the NQ dev questions.

Writes data/embeddings_v2/: missing_passages.npy + missing_ids.npy, dev_questions.npy
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (DPRContextEncoder, DPRContextEncoderTokenizerFast,
                          DPRQuestionEncoder, DPRQuestionEncoderTokenizerFast)

csv.field_size_limit(sys.maxsize)
root = Path(__file__).resolve().parent.parent
sub = root / "data" / "subsets_v2"
out = root / "data" / "embeddings_v2"
out.mkdir(exist_ok=True)
torch.set_num_threads(16)


@torch.inference_mode()
def embed(model, tok, texts, titles=None, max_len=256, batch=64):
    order = np.argsort([len(t) for t in texts])
    vecs = np.zeros((len(texts), 768), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(texts), batch):
        idx = order[s:s + batch]
        args = ([titles[i] for i in idx], [texts[i] for i in idx]) if titles is not None else ([texts[i] for i in idx],)
        enc = tok(*args, max_length=max_len, truncation=True, padding=True, return_tensors="pt")
        vecs[idx] = model(**enc).pooler_output.numpy()
        if (s // batch) % 20 == 0:
            print(f"  {s + len(idx):,}/{len(texts):,} in {time.time()-t0:.0f}s", flush=True)
    return vecs


q_name = "facebook/dpr-question_encoder-single-nq-base"
qs = json.load(open(sub / "dev_questions.json"))
q_model = DPRQuestionEncoder.from_pretrained(q_name).eval()
q_tok = DPRQuestionEncoderTokenizerFast.from_pretrained(q_name)
qv = embed(q_model, q_tok, [q["question"] for q in qs], max_len=64, batch=128)
np.save(out / "dev_questions.npy", qv)
print("dev questions:", qv.shape, flush=True)
del q_model

missing = set(np.load(sub / "missing_ids.npy").tolist())
rows = []
with open(sub / "passages_1000000.tsv", encoding="utf-8", newline="") as f:
    r = csv.reader(f, delimiter="\t")
    next(r)
    for row in r:
        if int(row[0]) in missing:
            rows.append(row)
assert len(rows) == len(missing)
c_name = "facebook/dpr-ctx_encoder-single-nq-base"
c_model = DPRContextEncoder.from_pretrained(c_name).eval()
c_tok = DPRContextEncoderTokenizerFast.from_pretrained(c_name)
pv = embed(c_model, c_tok, [r[1] for r in rows], [r[2] for r in rows])
np.save(out / "missing_passages.npy", pv)
np.save(out / "missing_ids.npy", np.array([int(r[0]) for r in rows], dtype=np.int32))
print("missing passages:", pv.shape, flush=True)
