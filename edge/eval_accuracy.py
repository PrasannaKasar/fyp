"""Real retrieval accuracy of each quantized question encoder (needs the full data/ folder).

Uses the question vectors saved by edge/eval_fidelity.py (data/edge_vectors/<variant>.npy, all 6,489 NQ
dev questions in dev_questions.json order) and the real passage vectors / texts of the v2 subsets, exactly
like src/eval_encoder_kaggle.py: exact inner-product search, DPR-style answer match, k = 1, 5, 20, 100.
Optionally also searches a saved FAISS index (e.g. qhnsw_pq96) to score the full quantized pipeline.
Output: results/edge_int8/accuracy_<N>[_<index>].json
Usage: python edge/eval_accuracy.py [N] [index_variant]      e.g.  python edge/eval_accuracy.py 100000
                                                                   python edge/eval_accuracy.py 1000000 qhnsw_pq96
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import (EMB, IDX, RES, SUB, apply_params, evaluable, has_answer, load_questions,  # noqa: E402
                    norm_tokens, read_tsv, subset_ids)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
index_variant = sys.argv[2] if len(sys.argv) > 2 else None
VEC = ROOT / "data" / "edge_vectors"
KS = (1, 5, 20, 100)

qs, _ = load_questions()
ev = evaluable(N)
ids = subset_ids(N)
all_ids = np.load(EMB / "passages_1000000_ids.npy")
pos_of = {int(p): k for k, p in enumerate(all_ids)}
rows_k = np.array([pos_of[int(p)] for p in ids])
rows = read_tsv(SUB / "passages_1000000.tsv")
ans_tok = [[norm_tokens(a) for a in q["answers"]] for q in qs]
tok_cache = {}

if index_variant:
    import faiss
    index = faiss.read_index(str(IDX / f"{index_variant}_{N}.faiss"))
    apply_params(index, index_variant)
    search = lambda Q: index.search(Q, 100)[1]                              # noqa: E731
else:
    P = np.ascontiguousarray(np.load(EMB / "passages_1000000.npy", mmap_mode="r")[rows_k])

    def search(Q):
        top = np.zeros((len(Q), 100), dtype=np.int64)
        for s in range(0, len(Q), 512):
            sc = Q[s:s + 512] @ P.T
            part = np.argpartition(-sc, 100, axis=1)[:, :100]
            top[s:s + 512] = np.take_along_axis(part, np.argsort(-np.take_along_axis(sc, part, 1), axis=1), 1)
        return top

# variants: the Kaggle PyTorch vectors as references, then every saved ONNX variant
sources = {"pytorch_fp32": ROOT / "results/kaggle_encoder/dev_questions_fp32.npy",
           "pytorch_int8_dyn": ROOT / "results/kaggle_encoder/dev_questions_int8.npy"}
sources.update({f"onnx_{p.stem}": p for p in sorted(VEC.glob("*.npy"))})
ref_hits = None
results = []
for name, path in sources.items():
    Q = np.load(path)[ev].astype(np.float32)
    top = search(Q)
    hit = np.zeros(top.shape, dtype=bool)
    for r, qi in enumerate(ev):
        for j, local in enumerate(top[r]):
            if local < 0:
                continue
            k = int(rows_k[local])
            if k not in tok_cache:
                tok_cache[k] = norm_tokens(rows[k][1])
            hit[r, j] = has_answer(tok_cache[k], ans_tok[qi])
    res = {"encoder": name, "n": N, "index": index_variant or "exact", "questions": len(ev)}
    for k in KS:
        res[f"answer@{k}"] = round(100 * hit[:, :k].any(1).mean(), 2)
    # paired comparison with FP32 at top-1 (McNemar counts): b = FP32 right & this wrong, c = the reverse
    h1 = hit[:, 0]
    if ref_hits is None:
        ref_hits = h1
    b, c = int((ref_hits & ~h1).sum()), int((~ref_hits & h1).sum())
    res.update(lost_vs_fp32=b, gained_vs_fp32=c,
               mcnemar_chi2=round((abs(b - c) - 1) ** 2 / (b + c), 2) if b + c else 0.0)
    results.append(res)
    print(json.dumps(res), flush=True)
out = RES / "edge_int8" / f"accuracy_{N}{'_' + index_variant if index_variant else ''}.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(results, open(out, "w"), indent=2)
print("saved", out)
