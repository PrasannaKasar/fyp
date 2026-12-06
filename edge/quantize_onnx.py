"""Make INT8 versions of the ONNX question encoder with ONNX Runtime.

Variants (data/models_onnx/<variant>/model.onnx, tokenizer.json copied alongside):
  int8_dyn       dynamic quantization, per-tensor weights   (same idea as the PyTorch INT8 baseline)
  int8_dyn_pc    dynamic quantization, per-channel weights
  int8_static    static QDQ quantization, per-channel weights, activations calibrated on
                 NQ *test* questions (a different split from the NQ dev questions we evaluate on)
  int8_mixed<K>  dynamic per-channel, but the K most damaging layers (results/edge_int8/sensitivity.json,
                 from edge/sensitivity.py) stay FP32: mixed precision
  int8_static_<tag>     static, with the MatMuls given in --skip kept FP32

Usage: python edge/quantize_onnx.py [variant ...]      (default: int8_dyn int8_dyn_pc int8_static)
       python edge/quantize_onnx.py --skip "name1,name2" --tag skip4
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models_onnx"
FP32 = MODELS / "fp32"
N_CALIB = 512


def out_dir(name):
    d = MODELS / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(FP32 / "tokenizer.json", d / "tokenizer.json")
    return d


def preprocessed():
    """Shape inference + graph optimisation that ONNX Runtime recommends before quantizing."""
    p = MODELS / "fp32_pre.onnx"
    if not p.exists():
        quant_pre_process(str(FP32 / "model.onnx"), str(p), skip_symbolic_shape=True)
    return p


class TestQuestions(CalibrationDataReader):
    """Calibration batches from NQ test questions (not the dev questions used for evaluation)."""

    def __init__(self, n=N_CALIB, batch=32):
        qs = [r[0] for r in csv.reader(open(ROOT / "kaggle_dataset" / "nq-test.qa.csv", encoding="utf-8"),
                                       delimiter="\t")]
        rng = np.random.default_rng(0)
        qs = [qs[i] for i in rng.choice(len(qs), n, replace=False)]
        tok = Tokenizer.from_file(str(FP32 / "tokenizer.json"))
        tok.enable_truncation(64)
        tok.enable_padding()
        self.batches = []
        for s in range(0, n, batch):
            enc = tok.encode_batch(qs[s:s + batch])
            self.batches.append({
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
            })
        self.it = iter(self.batches)

    def get_next(self):
        return next(self.it, None)


def build(variant, skip=()):
    d = out_dir(variant)
    target = str(d / "model.onnx")
    if variant == "int8_dyn":
        quantize_dynamic(str(preprocessed()), target, weight_type=QuantType.QInt8, per_channel=False)
    elif variant == "int8_dyn_pc":
        quantize_dynamic(str(preprocessed()), target, weight_type=QuantType.QInt8, per_channel=True)
    elif variant.startswith("int8_mixed"):
        # dynamic per-channel INT8, except the K most sensitive layers (from edge/sensitivity.py) stay FP32
        k = int(variant.removeprefix("int8_mixed"))
        ranked = json.load(open(ROOT / "results" / "edge_int8" / "sensitivity.json"))
        skip = [n for r in ranked[:k] for n in r["nodes"]]
        quantize_dynamic(str(preprocessed()), target, weight_type=QuantType.QInt8, per_channel=True,
                         nodes_to_exclude=skip)
    elif variant.startswith("int8_static"):
        quantize_static(str(preprocessed()), target, TestQuestions(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=["MatMul"],
                        nodes_to_exclude=list(skip),
                        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
    else:
        raise SystemExit(f"unknown variant {variant}")
    print(f"{variant:22s} {Path(target).stat().st_size / 2**20:7.1f} MB  ({len(skip)} MatMuls kept FP32)", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--skip" in args:
        skip = args[args.index("--skip") + 1].split(",")
        tag = args[args.index("--tag") + 1]
        build(f"int8_static_{tag}", skip)
    else:
        for v in args or ["int8_dyn", "int8_dyn_pc", "int8_static"]:
            build(v)
