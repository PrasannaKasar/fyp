# Results summary — overnight run (2026-12-01)

Corpus: DPR Wikipedia passages, nested subsets of 1k / 10k / 100k / 1M.
Questions: NQ **dev** (6,489, with labelled correct passages from Tevatron/wikipedia-nq).
Models: pretrained DPR single-NQ question/passage encoders (no training).
Edge devices: emulated on this laptop with cgroup RAM caps + pinned cores
(`iot-512m` = 512 MB/1 core, `pi4-4g` = 4 GB/4 cores, `phone-6g` = 6 GB/8 cores).

Figures: `results/figures/` · Raw data: `results/*.json*` · Device tables: `results/feasibility_tables.md`

## 1. Scaling (why quantization is needed)

| Passages | FP32 index size | Exact-search latency (phone profile) | Top-1 | Top-20 |
|---|---|---|---|---|
| 1k | 3.1 MB | 0.08 ms | 98.0% | 99.6% |
| 10k | 30.7 MB | 0.95 ms | 92.0% | 99.4% |
| 100k | 307 MB | 11.1 ms | 83.7% | 97.7% |
| 1M | 3,072 MB | 112 ms | 73.7% | 95.3% |

- Memory and exact-search time both grow **linearly** with the number of passages (3,072 bytes per passage at FP32).
- Our calculation, not measured: the paper-scale 21M corpus would need ~64 GB at FP32, ~16 GB at INT8, ~2 GB with PQ96.
- (Figures 1 and 5.)

## 2. Which indexes fit on which device (1M passages)

| Index | Size | IoT 512 MB | Pi 4 (4 GB) | Phone (6 GB) | Top-1 |
|---|---|---|---|---|---|
| Flat FP32 (DPR storage) | 3,072 MB | **killed (out of memory)** | 138 ms | 112 ms | 73.7% |
| Flat FP16 | 1,536 MB | **killed** | 97 ms | 96 ms | 73.7% |
| Flat INT8 | 768 MB | **killed** | 133 ms | 122 ms | 73.7% |
| Flat INT4 | 384 MB | 153 ms ⚠ >80% RAM | 162 ms | 152 ms | 72.3% |
| PQ96 | 97 MB | 20 ms | 21 ms | 20 ms | 62.7% |
| HNSW FP32 (DPR paper's index type) | 3,344 MB | **killed** | 0.70 ms | 0.69 ms | 71.9% |
| HNSW INT8 | 1,040 MB | **killed** | 0.53 ms | 0.49 ms | 71.7% |
| QHNSW PQ96 (paper 2's index) | 118 MB | 0.31 ms | 0.30 ms | 0.30 ms | 55.6% |

Latency = median per query, one query at a time. Memory = peak process RSS.

## 3. Precision of the stored vectors (professor's FP32/16-bit/INT8 graph, Figure 2)

- **INT8 is free:** ¼ of FP32's memory, identical accuracy.
- **INT4:** ⅛ of the memory for −1.4 points top-1.
- **PQ96:** 1/32 of the memory for −11 points top-1.
- **Compression does not make exact search faster on a CPU.** INT8/INT4 are slightly *slower* (decoding cost). Speed comes from the search structure (HNSW/IVF), not from precision.

## 4. Accuracy vs latency trade-off (professor's "midpoint", Figure 4)

| | Fastest setting | Default | Most accurate |
|---|---|---|---|
| HNSW INT8 (efSearch) | 16: 0.13 ms, 63.2% | 128: 0.50 ms, 71.7% | 512: 1.72 ms, 73.1% |
| QHNSW PQ96 (nprobe) | 1: 0.13 ms, 25.0% | 32: 0.32 ms, 55.6% | 512: 3.94 ms, 63.4% |

- The knee of the HNSW curve is around efSearch 64–128, where more time buys little accuracy.
- **QHNSW tops out at ~63% top-1 however long it searches.** The loss is from PQ compression, not from our search settings. This is exactly the loss paper 2's training method targets.

## 5. Query encoder (BERT) precision (Figure 3)

| Encoder | Model size | Latency Pi 4 / phone | Top-1 (100k) | Fits 512 MB? |
|---|---|---|---|---|
| FP32 | 415 MB | 19.4 / 15.4 ms | 83.7% | no (killed) |
| FP16 | 208 MB | 53.0 / 39.1 ms | 83.7% | no (killed) |
| INT8 (PyTorch dynamic) | 173 MB | 14.4 / 8.3 ms | **77.7%** | no (killed) |

- **FP16 is 2.7× slower on a CPU.** Laptop- and phone-class CPUs lack fast FP16 maths. 16-bit helps memory, not speed.
- **INT8 is 1.3–1.9× faster and 2.4× smaller, but loses 6 points top-1.** This is now the largest accuracy loss in the whole pipeline (INT8 *index* loses 0).
- Even INT8 BERT peaks at ~647 MB under PyTorch: the PyTorch runtime itself costs ~380 MB. A 512 MB device would need a lighter runtime (e.g. ONNX Runtime) or a smaller model.

## Caveats (state these when presenting)

1. **Latency:**
   - All latencies come from this laptop's cores.
   - The profiles cap RAM and core count, but not core speed.
   - Searching one query at a time is mostly single-threaded, so the three profiles show similar latency.
   - Treat latencies as relative comparisons, not real Pi or phone timings.
2. **Accuracy:**
   - Our accuracy is higher than the papers' because the corpus is ≤1M passages (vs 21M) and we use NQ dev, not test.
   - Compare variants against each other, not against the papers.
3. **Passage vectors:** 98.8% were encoded on Kaggle's GPU with FP16 compute (stored as FP32); 1.2% on CPU in FP32. Measured difference: cosine 0.9999996.
4. **Settings:** QHNSW settings (IVF lists ≈ 4·√N, nprobe 32, PQ96) and HNSW M=32 are our choices; paper 2 does not list its own.
5. **PQ training data:** PQ at 1k/10k passages was trained on too few vectors (FAISS warned). Only 100k and 1M PQ results are meaningful.
6. **INT8 encoder method:** the INT8 encoder uses the simplest method (PyTorch dynamic quantization). Better INT8 methods exist and should be tried.
7. **Memory metric:** the cgroup memory peak counts reclaimable file cache, so we use process RSS as the memory a device really needs.

## Open questions for you / the professor

1. "Mapping methods" — index structures (Flat/IVF/PQ/HNSW) or float→int mapping (scale, zero-point, per-channel)?
2. "Token selection" — top-k negative selection (paper 2) or token pruning in BERT?
3. Is FP16 acceptable as the 16-bit point, or is true INT16 required?

## Candidate directions for your own contribution (goal 2), suggested by the data

- **A. Recover PQ/QHNSW accuracy:**
  - Reproduce paper 2's training at 1M scale on Kaggle (needs the 1.36 GB NQ train file and several GPU hours).
  - Then extend it to edge settings (smaller codes, INT8 encoder).
- **B. Better INT8 query encoder:**
  - Options: static calibration, keeping sensitive layers in FP32, quantization-aware training, or distillation into a smaller model.
  - The encoder is the biggest accuracy loss right now and is not addressed by paper 2.
- **C. Budget-aware selector:** given a device's RAM and latency budget, automatically pick the index/encoder/search setting on the Pareto front (professor's "midpoint" model).
