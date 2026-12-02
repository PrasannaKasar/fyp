"""Embed DPR passages (and NQ test questions) on a Kaggle GPU.

Input dataset:  prasannakasar/fyp-dpr-passages  (passages_1000000.tsv, nq-test.qa.csv)
Output (/kaggle/working): shard_XXXX.npy (float32 [n,768]), shard_XXXX_ids.npy (int32),
                          questions.npy (float32 [3610,768]), timing.json

The passage file is split into shards of SHARD_SIZE rows. A run embeds shards
[SHARD_START, SHARD_END). If a session times out, rerun with a later SHARD_START.
MODE "smoke" times fp32 vs fp16 on a small sample and embeds nothing else.
"""
import ast
import csv
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (DPRContextEncoder, DPRContextEncoderTokenizerFast,
                          DPRQuestionEncoder, DPRQuestionEncoderTokenizerFast)

# ---- edited by scripts before each push ----
MODE = "full"         # "smoke" or "full"
SHARD_START = 0
SHARD_END = 10        # exclusive; 10 shards = 1M passages
PRECISION = "fp16"    # "fp32" or "fp16" (autocast) for full mode
# --------------------------------------------
SHARD_SIZE = 100_000
BATCH = 256
MAX_LEN = 256
SMOKE_N = 2_000

csv.field_size_limit(sys.maxsize)
out = Path("/kaggle/working")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)
print("torch", torch.__version__, flush=True)

found = glob.glob("/kaggle/input/**/passages_1000000.tsv", recursive=True)
if not found:
    print("input tree:", glob.glob("/kaggle/input/**", recursive=True)[:50], flush=True)
    raise SystemExit("passages_1000000.tsv not found under /kaggle/input")
src = Path(found[0]).parent
print("input dir:", src, flush=True)

ctx_name = "facebook/dpr-ctx_encoder-single-nq-base"
q_name = "facebook/dpr-question_encoder-single-nq-base"


def read_rows(start, end):
    rows = []
    with open(src / "passages_1000000.tsv", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for i, r in enumerate(reader):
            if i >= end:
                break
            if i >= start:
                rows.append((int(r[0]), r[1], r[2]))
    return rows


@torch.inference_mode()
def embed(model, tok, texts, titles=None, precision="fp32", max_len=MAX_LEN, batch=BATCH):
    order = np.argsort([len(t) for t in texts])            # similar lengths -> less padding
    vecs = np.zeros((len(texts), 768), dtype=np.float32)
    for s in range(0, len(texts), batch):
        idx = order[s:s + batch]
        args = ([titles[i] for i in idx], [texts[i] for i in idx]) if titles is not None else ([texts[i] for i in idx],)
        enc = tok(*args, max_length=max_len, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(precision == "fp16" and dev.type == "cuda")):
            v = model(**enc).pooler_output
        vecs[idx] = v.float().cpu().numpy()
    return vecs


ctx_tok = DPRContextEncoderTokenizerFast.from_pretrained(ctx_name)
ctx_model = DPRContextEncoder.from_pretrained(ctx_name).to(dev).eval()
timing = {"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
          "torch": torch.__version__, "mode": MODE}

if MODE == "smoke":
    rows = read_rows(0, SMOKE_N)
    texts, titles = [r[1] for r in rows], [r[2] for r in rows]
    embed(ctx_model, ctx_tok, texts[:256], titles[:256], "fp32")      # warm-up
    res = {}
    for prec in ("fp32", "fp16"):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        res[prec] = embed(ctx_model, ctx_tok, texts, titles, prec)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        timing[f"{prec}_passages_per_s"] = len(texts) / dt
        print(f"{prec}: {len(texts)} passages in {dt:.1f}s = {len(texts)/dt:.0f}/s", flush=True)
    a, b = res["fp32"], res["fp16"]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    timing["fp16_vs_fp32_min_cosine"] = float(cos.min())
    timing["fp16_vs_fp32_mean_cosine"] = float(cos.mean())
    # does fp16 change which passage is the top-1 neighbour of each vector (excluding itself)?
    sa, sb = a[:500] @ a.T, b[:500] @ b.T
    np.fill_diagonal(sa[:, :500], -1e9); np.fill_diagonal(sb[:, :500], -1e9)
    timing["fp16_top1_agreement"] = float((sa.argmax(1) == sb.argmax(1)).mean())
    timing["est_hours_1M_fp32"] = 1e6 / timing["fp32_passages_per_s"] / 3600
    timing["est_hours_1M_fp16"] = 1e6 / timing["fp16_passages_per_s"] / 3600
    np.save(out / "smoke_fp32.npy", a)
    print(json.dumps(timing, indent=2), flush=True)
else:
    # questions first (small)
    q_tok = DPRQuestionEncoderTokenizerFast.from_pretrained(q_name)
    q_model = DPRQuestionEncoder.from_pretrained(q_name).to(dev).eval()
    qs = []
    with open(src / "nq-test.qa.csv", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            qs.append(r[0])
    qv = embed(q_model, q_tok, qs, None, "fp32", max_len=64, batch=128)
    np.save(out / "questions.npy", qv)
    print("questions embedded:", qv.shape, flush=True)
    del q_model

    t_all = time.time()
    done = 0
    for sh in range(SHARD_START, SHARD_END):
        t0 = time.time()
        rows = read_rows(sh * SHARD_SIZE, (sh + 1) * SHARD_SIZE)
        if not rows:
            break
        v = embed(ctx_model, ctx_tok, [r[1] for r in rows], [r[2] for r in rows], PRECISION)
        np.save(out / f"shard_{sh:04d}.npy", v)
        np.save(out / f"shard_{sh:04d}_ids.npy", np.array([r[0] for r in rows], dtype=np.int32))
        done += len(rows)
        print(f"shard {sh}: {len(rows)} passages in {time.time()-t0:.0f}s "
              f"(total {done} in {time.time()-t_all:.0f}s)", flush=True)
    timing.update(precision=PRECISION, shards=[SHARD_START, SHARD_END], passages=done,
                  seconds=time.time() - t_all)
    print(json.dumps(timing, indent=2), flush=True)

json.dump(timing, open(out / "timing.json", "w"), indent=2)
