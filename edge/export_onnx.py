"""Export the DPR question encoder to ONNX (FP32) and save its tokenizer next to it.

Output: data/models_onnx/fp32/model.onnx + tokenizer.json (loadable with the light `tokenizers`
package, so the edge runtime needs neither torch nor transformers).
Then checks the ONNX output against PyTorch on a few real NQ dev questions.
Usage: python edge/export_onnx.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizerFast

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
NAME = "facebook/dpr-question_encoder-single-nq-base"
OUT = ROOT / "data" / "models_onnx" / "fp32"
OUT.mkdir(parents=True, exist_ok=True)


class Encoder(torch.nn.Module):
    """Returns only the 768-d question vector (the [CLS] state, DPR's pooler_output)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask,
                      token_type_ids=token_type_ids).pooler_output


tok = DPRQuestionEncoderTokenizerFast.from_pretrained(NAME)
model = Encoder(DPRQuestionEncoder.from_pretrained(NAME).eval())
tok.backend_tokenizer.save(str(OUT / "tokenizer.json"))

# reference vectors from PyTorch, computed BEFORE export (the legacy exporter changes the
# in-memory model's state, so a reference taken afterwards is wrong)
qs = [q["question"] for q in json.load(open(ROOT / "kaggle_dataset_dev" / "dev_questions.json"))[:64]]
enc = tok(qs, max_length=64, truncation=True, padding=True, return_tensors="np")
with torch.inference_mode():
    pt_v = model(*(torch.from_numpy(enc[n]) for n in ["input_ids", "attention_mask", "token_type_ids"])).numpy()

sample = tok(["who sings does he love me with reba", "when is the next deadpool movie"],
             max_length=64, truncation=True, padding=True, return_tensors="pt")
args = (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"])
names = ["input_ids", "attention_mask", "token_type_ids"]
torch.onnx.export(
    model, args, str(OUT / "model.onnx"), input_names=names, output_names=["q_vec"],
    dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "q_vec": {0: "batch"}},
    opset_version=17, dynamo=False,
)

# ---- check ONNX == PyTorch on real questions ----
import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(str(OUT / "model.onnx"), providers=["CPUExecutionProvider"])
onnx_v = sess.run(None, {n: enc[n].astype(np.int64) for n in names})[0]
cos = (onnx_v * pt_v).sum(1) / np.linalg.norm(onnx_v, axis=1) / np.linalg.norm(pt_v, axis=1)
size = (OUT / "model.onnx").stat().st_size + sum(p.stat().st_size for p in OUT.glob("*.data"))
print(f"exported {OUT/'model.onnx'} ({size/2**20:.1f} MB); ONNX vs PyTorch cosine min {cos.min():.6f}, "
      f"max abs diff {np.abs(onnx_v - pt_v).max():.2e}")
