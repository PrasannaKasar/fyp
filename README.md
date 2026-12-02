# Quantized dense retrieval on edge devices (B.Tech FYP)

Measures how FP32 DPR retrieval scales with corpus size on emulated edge devices, and what quantization (index and query encoder) buys. Start with `docs/PROJECT_RECAP.md`, then `results/SUMMARY.md`.

- `src/` – subset building, embedding, index building, edge benchmarks, sweeps, figures
- `scripts/run_profile.sh` – RAM/CPU-capped device profiles (systemd-run + taskset)
- `kaggle_kernels/`, `kaggle_dataset*/` – Kaggle GPU/CPU kernels and dataset metadata
- `results/` – raw measurements, logs, figures, write-ups
- `dback/` – code of the second paper (github.com/cgmta/dback), included for reference
- `*.pdf`, `*.pptx` – the two papers and the project slides

## Not in the repo (too large; regenerate)

`data/` (about 24 GB: passages, embeddings, FAISS indexes, saved encoders) and the 648 MB `kaggle_dataset/passages_1000000.tsv`.
Recreate with: `src/make_subsets_v2.py` (needs `psgs_w100.tsv.gz` and the Tevatron `nq-dev.jsonl.gz`), the Kaggle embed kernel, `src/embed_local.py`, `src/eval_flat_v2.py`, `src/build_indexes.py`, `src/bench_encoder.py prepare`.
Python env: Python 3.12; torch, transformers, faiss-cpu, onnxruntime, kaggle, pyahocorasick, matplotlib, rank-bm25, psutil.
