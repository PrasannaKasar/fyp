"""Encode NQ dev questions with the DPR question encoder at fp32, fp16 and int8 (CPU).

int8 = PyTorch dynamic quantization of all Linear layers (CPU-only), which is how the
encoder would run on a phone-class CPU. Runs on a Kaggle CPU session.
Output: dev_questions_<variant>.npy (float32 [6489,768]), encoder_info.json
"""
import glob
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizerFast

NAME = "facebook/dpr-question_encoder-single-nq-base"
out = Path("/kaggle/working")
src = glob.glob("/kaggle/input/**/dev_questions.json", recursive=True)[0]
texts = [q["question"] for q in json.load(open(src))]
print("questions:", len(texts), "| torch", torch.__version__, "| threads", torch.get_num_threads(), flush=True)
tok = DPRQuestionEncoderTokenizerFast.from_pretrained(NAME)


def load(v):
    m = DPRQuestionEncoder.from_pretrained(NAME).eval()
    if v == "fp16":
        m = m.half()
    elif v == "int8":
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
    return m


@torch.inference_mode()
def encode(m, batch=64):
    vecs = []
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], max_length=64, truncation=True, padding=True, return_tensors="pt")
        vecs.append(m(**enc).pooler_output.float().numpy())
    return np.concatenate(vecs)


info = {}
for v in ["fp32", "int8", "fp16"]:          # fp16 last: slowest on CPU
    m = load(v)
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    t0 = time.time()
    Q = encode(m)
    dt = time.time() - t0
    np.save(out / f"dev_questions_{v}.npy", Q)
    info[v] = {"model_bytes": buf.tell(), "encode_s": round(dt, 1), "questions_per_s": round(len(texts) / dt, 1)}
    print(v, info[v], flush=True)
    json.dump(info, open(out / "encoder_info.json", "w"), indent=2)
