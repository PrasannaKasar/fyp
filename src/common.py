"""Shared paths, index variants and evaluation helpers."""
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)
ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "data" / "subsets_v2"
EMB = ROOT / "data" / "embeddings_v2"
IDX = ROOT / "data" / "indexes"
RES = ROOT / "results"
SIZES = [1_000, 10_000, 100_000, 1_000_000]
D = 768

# name -> (faiss index_factory string, search params, short description)
# Search params follow common defaults; the AAAI-26 paper does not list its QHNSW settings.
VARIANTS = {
    "flat_fp32":  ("Flat", "", "exact search, float32 (DPR baseline storage)"),
    "flat_fp16":  ("SQfp16", "", "exact search, 16-bit float per dimension"),
    "flat_int8":  ("SQ8", "", "exact search, 8-bit int per dimension (per-dim min/max mapping)"),
    "flat_int4":  ("SQ4", "", "exact search, 4-bit int per dimension"),
    "pq96":       ("PQ96", "", "product quantization, 96 bytes/vector"),
    "hnsw_fp32":  ("HNSW32,Flat", "efSearch=128", "HNSW graph over float32 vectors (DPR paper setup, smaller M)"),
    "hnsw_int8":  ("HNSW32,SQ8", "efSearch=128", "HNSW graph over int8 vectors"),
    "qhnsw_pq96": ("IVF{nlist}_HNSW32,PQ96", "nprobe=32,quantizer_efSearch=64",
                   "IVF with HNSW coarse quantizer + PQ96 (paper 2's QHNSW)"),
}


def factory_string(variant, n):
    f = VARIANTS[variant][0]
    if "{nlist}" in f:
        nlist = int(min(16384, max(64, 4 * np.sqrt(n))))   # ~4*sqrt(N) lists
        f = f.format(nlist=nlist)
    return f


def apply_params(index, variant):
    import faiss
    params = VARIANTS[variant][1]
    if params:
        faiss.ParameterSpace().set_index_parameters(index, params)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        return [row for row in r]


def subset_ids(n):
    return np.array([int(r[0]) for r in read_tsv(SUB / f"passages_{n}.tsv")], dtype=np.int64)


def norm_tokens(s):
    return re.findall(r"\w+", unicodedata.normalize("NFD", s).lower())


def has_answer(passage_tokens, answers_tokens):
    for a in answers_tokens:
        n = len(a)
        for i in range(len(passage_tokens) - n + 1):
            if n and passage_tokens[i:i + n] == a:
                return True
    return False


def load_questions():
    return json.load(open(SUB / "dev_questions.json")), np.load(EMB / "dev_questions.npy")


def evaluable(n):
    return json.load(open(SUB / f"evaluable_questions_{n}.json"))
