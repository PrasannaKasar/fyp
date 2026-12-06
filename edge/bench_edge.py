"""End-to-end retrieval benchmark run INSIDE a Docker "edge device" container.

One query = tokenize -> encode (question encoder) -> search the index (top-100), batch size 1,
like a user typing one question. Prints one JSON line.
Encoders:  onnx:<variant>  -> /data/models_onnx/<variant>/model.onnx   (onnxruntime, no torch)
           torch:<fp32|int8> -> /data/models_torch/dpr_question_<v>.pt   (full PyTorch module)
           none
Index:     path under /data, or none. Search params as in src/common.py (passed with --params).
Memory: process RSS after each stage, peak RSS (VmHWM), and the container cgroup's memory.peak.
Usage (in container): python /app/bench_edge.py --encoder onnx:int8_mixed2 --index edge_indexes/x.faiss
                      --params nprobe=32,quantizer_efSearch=64 --threads 1 --queries 300
"""
import argparse
import json
import os
import time


def rss_mb(field="VmRSS"):
    for line in open("/proc/self/status"):
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024


def cgroup_peak_mb():
    try:
        return int(open("/sys/fs/cgroup/memory.peak").read()) / 2**20
    except (OSError, ValueError):
        return None


ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="none")
ap.add_argument("--index", default="none")
ap.add_argument("--params", default="")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--queries", type=int, default=300)
ap.add_argument("--data", default="/data")
ap.add_argument("--questions", default="/questions/dev_questions.json")
a = ap.parse_args()

import numpy as np  # noqa: E402

texts = [q["question"] for q in json.load(open(a.questions))][:a.queries + 20]
rss = {"start": rss_mb()}
stage_s = {}

# ---------------- encoder ----------------
t0 = time.perf_counter()
encode = None
kind, _, variant = a.encoder.partition(":")
if kind != "none":
    from tokenizers import Tokenizer
    tok_path = f"{a.data}/models_onnx/fp32/tokenizer.json"
    tok = Tokenizer.from_file(tok_path)
    tok.enable_truncation(64)

    def feed(t):
        e = tok.encode(t)
        return {"input_ids": np.array([e.ids], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids], dtype=np.int64)}

if kind == "onnx":
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(f"{a.data}/models_onnx/{variant}/model.onnx", so, providers=["CPUExecutionProvider"])

    def encode(t):
        return sess.run(None, feed(t))[0].astype(np.float32)
elif kind == "torch":
    import torch
    torch.set_num_threads(a.threads)
    model = torch.load(f"{a.data}/models_torch/dpr_question_{variant}.pt", weights_only=False).eval()

    def encode(t):
        with torch.inference_mode():
            f = {k: torch.from_numpy(v) for k, v in feed(t).items()}
            return model(**f).pooler_output.float().numpy()
stage_s["encoder_load"] = time.perf_counter() - t0
rss["encoder_loaded"] = rss_mb()

# ---------------- index ----------------
t0 = time.perf_counter()
index = None
if a.index != "none":
    import faiss
    faiss.omp_set_num_threads(a.threads)
    index = faiss.read_index(f"{a.data}/{a.index}")
    if a.params:
        faiss.ParameterSpace().set_index_parameters(index, a.params)
stage_s["index_load"] = time.perf_counter() - t0
rss["index_loaded"] = rss_mb()

# ---------------- queries ----------------
rng = np.random.default_rng(0)
enc_ms, search_ms, total_ms = [], [], []
for i, t in enumerate(texts):
    t0 = time.perf_counter()
    q = encode(t) if encode else rng.standard_normal((1, 768), dtype=np.float32)
    t1 = time.perf_counter()
    if index is not None:
        index.search(q, 100)
    t2 = time.perf_counter()
    if i >= 20:                                     # first 20 = warm-up
        enc_ms.append((t1 - t0) * 1000)
        search_ms.append((t2 - t1) * 1000)
        total_ms.append((t2 - t0) * 1000)


def pct(x, p):
    return round(float(np.percentile(x, p)), 2) if x else None


print(json.dumps({
    "encoder": a.encoder, "index": a.index, "params": a.params, "threads": a.threads, "status": "ok",
    "queries": len(total_ms), "encoder_load_s": round(stage_s["encoder_load"], 2),
    "index_load_s": round(stage_s["index_load"], 2),
    "rss_start_mb": round(rss["start"], 1),
    "encoder_ram_mb": round(rss["encoder_loaded"] - rss["start"], 1),
    "index_ram_mb": round(rss["index_loaded"] - rss["encoder_loaded"], 1),
    "peak_rss_mb": round(rss_mb("VmHWM"), 1), "cgroup_peak_mb": cgroup_peak_mb(),
    "encode_p50_ms": pct(enc_ms, 50), "search_p50_ms": pct(search_ms, 50),
    "total_p50_ms": pct(total_ms, 50), "total_p95_ms": pct(total_ms, 95),
    "cpu_count_seen": len(os.sched_getaffinity(0)),
}))
