# Quantized Dense Retrieval on Edge Devices: Project Recap

2026-12-02 (copy of the shared recap doc; full details in `results/SUMMARY.md`)

FP32 dense retrieval (DPR) does not fit on small devices at realistic corpus sizes, and quantization fixes most of that. We measured it on up to 1M Wikipedia passages with emulated edge devices; the one loss quantization has not yet solved is the query encoder and the PQ index.

## Goal

1. Implement the base paper (DPR, Karpukhin 2020) and the improved paper (Tan et al., AAAI-26, gradient optimization of target embeddings for quantized indexes), and compare their metrics.
2. Find our own technique that improves on the second paper.
3. Show that memory and latency grow linearly with passages and tokens, and find the accuracy vs latency midpoint (professor's requests).

## Setup

- **Corpus:** DPR Wikipedia passages (21M total). Nested subsets of 1k, 10k, 100k and 1M.
- **Questions:** Natural Questions dev set, 6,489 questions with labelled correct passages (Tevatron/wikipedia-nq). Our first answer-string subsets were broken (51.8% top-20), so we rebuilt them from labelled positives (now 97.7% top-20 at 100k).
- **Models:** pretrained DPR question and passage encoders (768-dim, dot product), no training yet.
- **Embedding:** 1M passages encoded on Kaggle's free T4 GPU in about 56 minutes (fp16 compute); the rest on CPU.
- **Edge devices:** emulated on a laptop with RAM caps and pinned cores (systemd-run + taskset): IoT 512 MB / 1 core, Raspberry Pi 4 4 GB / 4 cores, phone 6 GB / 8 cores.
- **Indexes (FAISS):** Flat FP32, FP16, INT8, INT4, PQ96, HNSW FP32, HNSW INT8, and QHNSW (IVF + HNSW + PQ96, the second paper's index).

## Result 1: cost grows linearly with corpus size

At FP32, an index costs 3,072 bytes per passage and exact search time scales with it. At the papers' 21M passages the FP32 index would be about 64 GB (calculated, not measured). Accuracy also falls as the corpus grows.

| Passages | FP32 index (MB) | Exact search p50 (ms) | Top-1 (%) | Top-20 (%) |
| --- | --- | --- | --- | --- |
| 1k | 3.1 | 0.08 | 98.0 | 99.6 |
| 10k | 30.7 | 0.95 | 92.0 | 99.4 |
| 100k | 307 | 11.1 | 83.7 | 97.7 |
| 1M | 3,072 | 112 | 73.7 | 95.3 |

## Result 2: which indexes fit which device (1M passages)

On the 512 MB device only INT4, PQ and QHNSW run; everything else is killed for running out of memory. Latency is per query, one query at a time, on the phone profile.

| Index | Size (MB) | 512 MB IoT | p50 latency (ms) | Top-1 (%) |
| --- | --- | --- | --- | --- |
| Flat FP32 | 3,072 | out of memory | 112 | 73.7 |
| Flat FP16 | 1,536 | out of memory | 96 | 73.7 |
| Flat INT8 | 768 | out of memory | 122 | 73.7 |
| Flat INT4 | 384 | runs (>80% of RAM) | 152 | 72.3 |
| PQ96 | 97 | runs | 20 | 62.7 |
| HNSW FP32 | 3,344 | out of memory | 0.69 | 71.9 |
| HNSW INT8 | 1,040 | out of memory | 0.49 | 71.7 |
| QHNSW PQ96 | 118 | runs | 0.30 | 55.6 |

- **INT8 storage is free:** a quarter of the memory with identical accuracy.
- **INT4** costs 1.4 points; **PQ96** (32x smaller) costs 11 points.
- **Compression alone does not speed up exact search on a CPU.** Speed comes from HNSW or IVF structure.

## Result 3: accuracy vs latency (the "midpoint")

HNSW has a clear knee at efSearch 64 to 128, where extra time buys little accuracy. QHNSW tops out near 63% top-1 at 1M passages however long it searches, so that ceiling is PQ's loss, which is exactly what the second paper's training targets.

| Setting | Fastest | Default | Most accurate |
| --- | --- | --- | --- |
| HNSW INT8 (efSearch 16 / 128 / 512) | 0.13 ms, 63.2% | 0.50 ms, 71.7% | 1.72 ms, 73.1% |
| QHNSW PQ96 (nprobe 1 / 32 / 512) | 0.13 ms, 25.0% | 0.32 ms, 55.6% | 3.94 ms, 63.4% |

## Result 4: query encoder (BERT) precision

The INT8 query encoder is now the largest accuracy loss in the pipeline, while the INT8 index loses nothing. Latency is on the Pi 4 profile; accuracy is at 100k passages.

| Encoder | Size (MB) | Latency (ms) | Top-1 (%) | Fits 512 MB? |
| --- | --- | --- | --- | --- |
| FP32 | 415 | 19.4 | 83.7 | no |
| FP16 | 208 | 53.0 | 83.7 | no |
| INT8 (PyTorch dynamic) | 173 | 14.4 | 77.7 | no |

- FP16 is 2.7x slower on a CPU (no fast FP16 maths); it saves memory, not time.
- INT8 is 1.3 to 1.9x faster and 2.4x smaller but loses 6 points.
- Even INT8 BERT peaks near 647 MB under PyTorch (the runtime alone is about 380 MB), so a 512 MB device needs a lighter runtime such as ONNX Runtime.

## Caveats

- **Latency is relative.** All runs used one laptop's cores; the profiles cap RAM and core count, not core speed. Do not quote them as real Pi or phone timings.
- **Do not compare our accuracy with the papers'.** Ours is higher: smaller corpus (at most 1M vs 21M) and NQ dev instead of test.
- **Our own choices:** QHNSW settings (IVF lists about 4 times the square root of N, nprobe 32, PQ96) and HNSW M=32; the second paper does not list its own.
- **PQ at 1k and 10k is undertrained;** only 100k and 1M PQ results are meaningful.
- **The INT8 encoder uses the simplest method;** better ones exist.
- **Passage vectors:** 98.8% were encoded with fp16 compute on GPU; measured cosine similarity to CPU fp32 is 0.9999996.

## Still to do

1. Ask the professor what "mapping methods" and "token selection" mean, and whether FP16 is acceptable as the 16-bit point or true INT16 is required.
2. Reproduce the second paper's training (needs the 1.36 GB NQ train file and several Kaggle GPU hours).
3. Choose our own contribution:
    - **A. Recover PQ/QHNSW accuracy:** reproduce the paper at 1M, then extend to edge settings (smaller codes, INT8 encoder).
    - **B. Better INT8 query encoder:** static calibration, keeping sensitive layers in FP32, quantization-aware training, distillation, or ONNX Runtime. Biggest current loss, not covered by the second paper.
    - **C. Budget-aware selector:** given a device's RAM and latency budget, pick the index, encoder and search setting on the Pareto front. Matches the professor's "midpoint" idea.

## Where things are

Full write-up `results/SUMMARY.md`, device tables `results/feasibility_tables.md`, raw data `results/*.jsonl`, and five graphs in `results/figures/`.
