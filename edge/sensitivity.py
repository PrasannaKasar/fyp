"""Per-layer INT8 sensitivity of the DPR question encoder (ONNX Runtime dynamic, per-channel).

Quantizes ONE weight MatMul (or the embedding Gathers) at a time, leaves everything else FP32, and
measures the cosine loss against the FP32 encoder on NQ *test* questions, so the choice of layers to
keep in FP32 is not tuned on the NQ dev questions used for evaluation.
Output: results/edge_int8/sensitivity.json  (sorted, most damaging first)
Usage: python edge/sensitivity.py [n_questions]
"""
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models_onnx"
PRE = MODELS / "fp32_pre.onnx"
OUT = ROOT / "results" / "edge_int8"
OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

qs = [r[0] for r in csv.reader(open(ROOT / "kaggle_dataset" / "nq-test.qa.csv", encoding="utf-8"), delimiter="\t")]
qs = [qs[i] for i in np.random.default_rng(1).choice(len(qs), N, replace=False)]
tok = Tokenizer.from_file(str(MODELS / "fp32" / "tokenizer.json"))
tok.enable_truncation(64)
tok.enable_padding()
feeds = []
for s in range(0, N, 50):
    enc = tok.encode_batch(qs[s:s + 50])
    feeds.append({"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                  "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                  "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)})


def encode(path):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, f)[0] for f in feeds])


ref = encode(PRE)
g = onnx.load(str(PRE), load_external_data=False).graph
inits = {i.name for i in g.initializer}
matmuls = [n.name for n in g.node if n.op_type == "MatMul" and any(i in inits for i in n.input)]
embeds = [n.name for n in g.node if n.op_type == "Gather" and "embeddings" in n.name and n.input[0] in inits]
groups = [(m.split("/encoder/")[1].replace("/MatMul", ""), [m]) for m in matmuls] + [("embeddings (all)", embeds)]

results = []
with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
    for label, nodes in groups:
        t0 = time.time()
        p = Path(tmp) / "one.onnx"
        quantize_dynamic(str(PRE), str(p), weight_type=QuantType.QInt8, per_channel=True,
                         nodes_to_quantize=nodes, op_types_to_quantize=["MatMul", "Gather"])
        Q = encode(p)
        cos = (Q * ref).sum(1) / np.linalg.norm(Q, axis=1) / np.linalg.norm(ref, axis=1)
        r = {"layer": label, "nodes": nodes, "cos_loss": round(float(1 - cos.mean()), 6)}
        results.append(r)
        print(f"{label:40s} cos loss {r['cos_loss']:.5f}  ({time.time() - t0:.0f}s)", flush=True)
results.sort(key=lambda r: -r["cos_loss"])
json.dump(results, open(OUT / "sensitivity.json", "w"), indent=2)
print("\nmost sensitive:")
for r in results[:12]:
    print(f"  {r['layer']:40s} {r['cos_loss']:.5f}")
print(f"sum of single-layer losses: {sum(r['cos_loss'] for r in results):.4f}")
