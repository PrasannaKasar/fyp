"""Query-encoder (DPR question BERT) precision benchmark.

Variants: fp32 (baseline), fp16 (half-precision weights), int8 (PyTorch dynamic
quantization of all Linear layers: weights stored as int8 with a per-channel scale,
activations quantized on the fly).

Modes:
  accuracy             encode all NQ dev questions with every variant (full machine), then
                       measure retrieval accuracy with exact search on the 100k corpus.
  latency <variant>    run inside an edge profile: model load time, RAM, per-query
                       latency (batch 1) and CPU time per query. Prints one JSON line.
"""
import io
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizerFast

from common import EMB, RES, SUB, evaluable, has_answer, load_questions, norm_tokens, read_tsv, subset_ids

NAME = "facebook/dpr-question_encoder-single-nq-base"
VARIANTS = ["fp32", "fp16", "int8"]


def rss_mb(field="VmRSS"):
    for line in open("/proc/self/status"):
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024


def load(variant):
    m = DPRQuestionEncoder.from_pretrained(NAME).eval()
    if variant == "fp16":
        m = m.half()
    elif variant == "int8":
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
    return m


def model_bytes(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell()


@torch.inference_mode()
def encode(m, tok, texts, batch=64):
    out = []
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], max_length=64, truncation=True, padding=True, return_tensors="pt")
        out.append(m(**enc).pooler_output.float().numpy())
    return np.concatenate(out)


MODELS = EMB.parent / "models"
mode = sys.argv[1]
tok = DPRQuestionEncoderTokenizerFast.from_pretrained(NAME)

if mode == "prepare":
    # save each precision as a ready-to-load model file, as an app would ship it
    MODELS.mkdir(exist_ok=True)
    for v in VARIANTS:
        path = MODELS / f"dpr_question_{v}.pt"
        torch.save(load(v), path)
        print(v, path, round(path.stat().st_size / 2**20, 1), "MB", flush=True)

elif mode == "accuracy":
    torch.set_num_threads(16)
    qs, _ = load_questions()
    n = 100_000
    ev = evaluable(n)
    ids = subset_ids(n)
    V = np.load(EMB / "passages_1000000.npy", mmap_mode="r")
    all_ids = np.load(EMB / "passages_1000000_ids.npy")
    pos_of = {int(p): k for k, p in enumerate(all_ids)}
    rows_k = np.array([pos_of[int(p)] for p in ids])
    P = np.ascontiguousarray(V[rows_k])
    rows = read_tsv(SUB / "passages_1000000.tsv")
    ans_tok = [[norm_tokens(a) for a in q["answers"]] for q in qs]
    texts = [qs[i]["question"] for i in ev]
    ref = None
    results = []
    for v in VARIANTS:
        m = load(v)
        t0 = time.time()
        Qv = encode(m, tok, texts)
        enc_s = time.time() - t0
        np.save(EMB / f"dev_questions_{v}_{n}.npy", Qv)
        if ref is None:
            ref = Qv
        cos = (Qv * ref).sum(1) / (np.linalg.norm(Qv, axis=1) * np.linalg.norm(ref, axis=1))
        sc = Qv @ P.T
        top = np.argsort(-sc, axis=1)[:, :100]
        hit = np.array([[has_answer(norm_tokens(rows[rows_k[j]][1]), ans_tok[qi]) for j in top[r]]
                        for r, qi in enumerate(ev)])
        res = {"variant": v, "n": n, "questions": len(ev), "model_bytes": model_bytes(m),
               "encode_all_s_16threads": round(enc_s, 1),
               "cosine_vs_fp32_min": round(float(cos.min()), 5), "cosine_vs_fp32_mean": round(float(cos.mean()), 5)}
        for k in (1, 5, 20, 100):
            res[f"answer@{k}"] = round(100 * hit[:, :k].any(1).mean(), 2)
        results.append(res)
        print(json.dumps(res), flush=True)
    json.dump(results, open(RES / "encoder_accuracy.json", "w"), indent=2)

elif mode == "latency":
    v, profile = sys.argv[2], sys.argv[3]
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    qs, _ = load_questions()
    texts = [q["question"] for q in qs[:300]]
    base = rss_mb()
    t0 = time.perf_counter()
    m = torch.load(MODELS / f"dpr_question_{v}.pt", weights_only=False).eval()   # our own saved file
    load_s = time.perf_counter() - t0
    loaded = rss_mb()
    for t in texts[:20]:
        encode(m, tok, [t])
    lat = []
    c0 = time.process_time()
    for t in texts:
        s = time.perf_counter()
        encode(m, tok, [t])
        lat.append((time.perf_counter() - s) * 1000)
    lat = np.array(lat)
    print(json.dumps({"variant": v, "profile": profile, "threads": threads, "status": "ok",
                      "load_s": round(load_s, 2), "model_ram_mb": round(loaded - base, 1),
                      "peak_rss_mb": round(rss_mb("VmHWM"), 1), "model_bytes": model_bytes(m),
                      "lat_p50_ms": round(float(np.percentile(lat, 50)), 2),
                      "lat_p95_ms": round(float(np.percentile(lat, 95)), 2),
                      "cpu_ms_per_query": round((time.process_time() - c0) * 1000 / len(texts), 2)}))
