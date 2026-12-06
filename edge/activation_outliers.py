"""Which tokens produce the activation outliers that break INT8? (DPR question encoder, FP32 PyTorch)

For every BERT layer, records the input of each weight MatMul (= what dynamic INT8 must map to 8 bits)
on NQ *test* questions, and reports per layer and per input:
  max_abs        largest |activation| seen
  p999_abs       99.9th percentile of |activation|
  outlier_ratio  max_abs / p999_abs   (how much one extreme value stretches the INT8 scale)
and which token positions hold the per-question maximum of the FFN-output input
([CLS], [SEP], punctuation, or a word).
Output: results/edge_int8/activation_outliers.json
Usage: python edge/activation_outliers.py [n_questions]
"""
import collections
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizerFast
from transformers.utils import logging

warnings.filterwarnings("ignore")
logging.set_verbosity_error()
ROOT = Path(__file__).resolve().parent.parent
NAME = "facebook/dpr-question_encoder-single-nq-base"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 500

qs = [r[0] for r in csv.reader(open(ROOT / "kaggle_dataset" / "nq-test.qa.csv", encoding="utf-8"), delimiter="\t")]
qs = [qs[i] for i in np.random.default_rng(2).choice(len(qs), N, replace=False)]
tok = DPRQuestionEncoderTokenizerFast.from_pretrained(NAME)
model = DPRQuestionEncoder.from_pretrained(NAME).eval()
layers = model.question_encoder.bert_model.encoder.layer
WHERE = {"attention.self.query": lambda l: l.attention.self.query,      # input = layer input (post-LayerNorm)
         "attention.output.dense": lambda l: l.attention.output.dense,  # input = attention context
         "intermediate.dense": lambda l: l.intermediate.dense,          # input = post-LayerNorm
         "output.dense": lambda l: l.output.dense}                      # input = GELU output (3072-d)

store = collections.defaultdict(list)     # (layer, where) -> list of per-question [tokens, features] |x|
token_of_max = collections.defaultdict(collections.Counter)
mask_now = {}


def hook(key):
    def f(_m, inp):
        x = inp[0][0].abs()                            # batch of 1: [tokens, features]
        store[key].append(x.numpy().copy())
    return f


hooks = [w(layers[i]).register_forward_pre_hook(hook((i, name))) for i in range(len(layers)) for name, w in WHERE.items()]
with torch.inference_mode():
    for q in qs:
        enc = tok(q, max_length=64, truncation=True, return_tensors="pt")
        n0 = {k: len(v) for k, v in store.items()}
        model(**enc)
        toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
        for i in range(len(layers)):
            x = store[(i, "output.dense")][-1]
            t = toks[int(x.max(1).argmax())]
            kind = t if t in ("[CLS]", "[SEP]") else ("punctuation" if not any(c.isalnum() for c in t) else "word")
            token_of_max[i][kind] += 1
for h in hooks:
    h.remove()

out = []
for i in range(len(layers)):
    for name in WHERE:
        a = np.concatenate([x.ravel() for x in store[(i, name)]])
        mx, p = float(a.max()), float(np.percentile(a, 99.9))
        out.append({"layer": i, "input_of": name, "max_abs": round(mx, 2), "p999_abs": round(p, 3),
                    "outlier_ratio": round(mx / p, 1)})
res = {"questions": N, "source": "NQ test questions", "per_layer": out,
       "ffn_output_max_token": {i: dict(c) for i, c in token_of_max.items()}}
dest = ROOT / "results" / "edge_int8" / "activation_outliers.json"
json.dump(res, open(dest, "w"), indent=2)
for r in out:
    if r["input_of"] == "output.dense":
        print(f"layer {r['layer']:2d} FFN-out input: max {r['max_abs']:7.2f}  p99.9 {r['p999_abs']:6.3f}  "
              f"ratio {r['outlier_ratio']:6.1f}  max-token {dict(token_of_max[r['layer']])}")
print("saved", dest)
