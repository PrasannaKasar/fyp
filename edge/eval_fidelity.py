"""How closely does each quantized question encoder reproduce the FP32 encoder?

Encodes all 6,489 NQ dev questions with every ONNX variant in data/models_onnx/ and compares them
with the FP32 question vectors (results/kaggle_encoder/dev_questions_fp32.npy). Also scores the two
PyTorch baselines already measured on Kaggle (fp16: 0 points lost, int8: -6 points top-1 at 100k), so
the proxy numbers can be read against known accuracy.

Metrics (no passage corpus needed):
  cos_mean / cos_p1      cosine to the FP32 vector (mean, 1st percentile)
  top1_agree             same top-1 passage as FP32 among 2,000 real DPR passage vectors
  top10_overlap          shared passages in the top-10 lists (out of 10), same pool
Question vectors are saved to data/edge_vectors/<variant>.npy for the real accuracy run later.
Output: results/edge_int8/fidelity.json
Usage: python edge/eval_fidelity.py [variant ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models_onnx"
VEC = ROOT / "data" / "edge_vectors"
OUT = ROOT / "results" / "edge_int8"
VEC.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

texts = [q["question"] for q in json.load(open(ROOT / "kaggle_dataset_dev" / "dev_questions.json"))]
KAG = ROOT / "results" / "kaggle_encoder"
ref = np.load(KAG / "dev_questions_fp32.npy")
P = np.load(ROOT / "results" / "kaggle_smoke" / "smoke_fp32.npy")          # 2,000 real DPR passage vectors
ref_rank = np.argsort(-(ref @ P.T), axis=1)[:, :10]


def encode(variant, batch=64):
    d = MODELS / variant
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    tok.enable_truncation(64)
    tok.enable_padding()
    sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    out = []
    for s in range(0, len(texts), batch):
        enc = tok.encode_batch(texts[s:s + batch])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
        out.append(sess.run(None, feed)[0])
    return np.concatenate(out).astype(np.float32)


def score(name, Q, extra=None):
    cos = (Q * ref).sum(1) / np.linalg.norm(Q, axis=1) / np.linalg.norm(ref, axis=1)
    rank = np.argsort(-(Q @ P.T), axis=1)[:, :10]
    overlap = np.mean([len(set(a) & set(b)) for a, b in zip(rank, ref_rank)])
    r = {"variant": name, "cos_mean": round(float(cos.mean()), 5), "cos_p1": round(float(np.percentile(cos, 1)), 5),
         "cos_min": round(float(cos.min()), 5), "top1_agree": round(float((rank[:, 0] == ref_rank[:, 0]).mean() * 100), 2),
         "top10_overlap": round(float(overlap), 2), **(extra or {})}
    print(json.dumps(r), flush=True)
    return r


results = [score("pytorch_fp16 (known: 0 pts lost)", np.load(KAG / "dev_questions_fp16.npy")),
           score("pytorch_int8_dyn (known: -6.0 pts top-1)", np.load(KAG / "dev_questions_int8.npy"))]
variants = sys.argv[1:] or sorted(p.name for p in MODELS.iterdir() if p.is_dir())
for v in variants:
    t0 = time.time()
    Q = encode(v)
    np.save(VEC / f"{v}.npy", Q)
    size = (MODELS / v / "model.onnx").stat().st_size
    results.append(score(f"onnx_{v}", Q, {"model_mb": round(size / 2**20, 1), "encode_all_s": round(time.time() - t0, 1)}))
json.dump(results, open(OUT / "fidelity.json", "w"), indent=2)
