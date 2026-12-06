# INT8 query encoder for edge devices (our extension of paper 2)

Paper 2 (Tan et al., AAAI-26) shrinks the **index** with QHNSW (IVF + HNSW + PQ) but leaves the
**query encoder** as full-size FP32 BERT. Our earlier measurements showed the encoder was then the
problem. PyTorch dynamic INT8 lost 6 points top-1 (83.7% → 77.7% at 100k), and no encoder fitted a
512 MB device, because the PyTorch runtime alone takes about 380 MB.

This folder adds:
1. **ONNX Runtime INT8 encoder** with **sensitivity-guided mixed precision**: keep only the 2 most
   damaging of the 72 weight matrices in FP32.
2. **Docker edge devices** with RAM and CPU caps that run the whole pipeline (tokenize → encode → search
   a 1M-passage index).

Run everything with the project venv (`venv/bin/python`) from the repo root, `/home/karan/Desktop/fyp`.

## Pipeline

```
edge/export_onnx.py            PyTorch DPR question encoder -> data/models_onnx/fp32/{model.onnx,tokenizer.json}
edge/quantize_onnx.py          -> int8_dyn, int8_dyn_pc, int8_static (calibrated on NQ *test* questions)
edge/sensitivity.py            quantize one layer at a time, cosine loss on NQ test questions -> results/edge_int8/sensitivity.json
edge/quantize_onnx.py int8_mixed2   dynamic per-channel INT8, top-2 sensitive layers kept FP32
edge/eval_fidelity.py          all 6,489 NQ dev questions: cosine / ranking agreement vs FP32 -> results/edge_int8/fidelity.json
                               (also saves question vectors to data/edge_vectors/ for eval_accuracy.py)
edge/build_synthetic_indexes.py  1M stand-in indexes (same type/size as the real ones) -> data/edge_indexes/
edge/docker/build.sh           images fyp-edge:ort (ONNX Runtime + FAISS, no torch) and fyp-edge:torch (baseline)
edge/run_docker_bench.py       12 pipelines x 3 devices in capped containers -> results/edge_int8/docker_bench.jsonl
edge/eval_accuracy.py          REAL top-k accuracy (see "Real accuracy at 100k")
edge/rebuild_subsets.py        rebuild data/subsets_v2 from psgs_w100.tsv.gz (same seeds as make_subsets_v2)
edge/embed_passages.py         embed a subset with the FP32 DPR ctx encoder on CPU (resumable)
edge/build_real_index.py       build real FAISS indexes from the rebuilt embeddings
```

```bash
cd /home/karan/Desktop/fyp
venv/bin/python edge/export_onnx.py
venv/bin/python edge/quantize_onnx.py
venv/bin/python edge/sensitivity.py
venv/bin/python edge/quantize_onnx.py int8_mixed1 int8_mixed2 int8_mixed3
venv/bin/python edge/eval_fidelity.py
venv/bin/python edge/build_synthetic_indexes.py
edge/docker/build.sh
venv/bin/python edge/run_docker_bench.py            # or: ... run_docker_bench.py iot-512m
```

Extra Python packages (in venv): `onnx`, `onnxruntime`, `onnxscript`. Docker 29 is required, and your
user must be in the `docker` group.

## Results (2026-12-03)

### 1. Which layers break INT8? (`sensitivity.json`)

Quantizing one weight matrix at a time shows that the INT8 error is concentrated in **2 of 72 matrices**:
the feed-forward output projections of BERT layers 10 and 9. Their input is the GELU output, which has
large outliers. Those two cause about 89% of the total loss (sum of single-layer cosine losses 0.038;
layer 10 0.022 and layer 9 0.012). The next layer is 15× smaller.

### 2. Encoder fidelity vs FP32, all 6,489 NQ dev questions (`fidelity.json`)

There is no passage corpus here, so these are proxies for accuracy. The two PyTorch rows have **known**
real accuracy and act as anchors: FP16 lost 0 points and PyTorch INT8 lost 6.0 points top-1.

| Encoder | Size | Cosine to FP32 (mean / 1st pct) | Same top-1 as FP32* | Top-10 overlap* |
|---|---|---|---|---|
| FP32 (ONNX = PyTorch, verified) | 416 MB | 1.000 / 1.000 | 100% | 10.0 |
| PyTorch FP16 (known: −0 pts) | 208 MB | 1.000 / 1.000 | 99.9% | 10.0 |
| PyTorch INT8 dynamic (**known: −6.0 pts**) | 173 MB | 0.926 / 0.893 | 50.2% | 6.4 |
| ONNX INT8 dynamic | 105 MB | 0.943 / 0.910 | 57.7% | 7.0 |
| ONNX INT8 dynamic per-channel | 105 MB | 0.953 / 0.920 | 63.3% | 7.4 |
| ONNX INT8 static (MinMax calibration) | 173 MB | 0.865 / 0.822 | 28.7% | 4.6 |
| ONNX INT8 mixed1 (1 layer FP32) | 112 MB | 0.982 / 0.965 | 75.1% | 8.3 |
| **ONNX INT8 mixed2 (2 layers FP32) — ours** | **118.5 MB** | **0.995 / 0.992** | **85.3%** | **9.0** |
| ONNX INT8 mixed3 (3 layers FP32) | 125 MB | 0.996 / 0.994 | 87.8% | 9.1 |

\* Among 2,000 real DPR passage vectors (`results/kaggle_smoke/smoke_fp32.npy`). These passages are mostly
unrelated to the questions, so top-1 margins are small and this ranking test is **stricter** than real
retrieval. FP16, which is known lossless, still scores 99.9%.

Static INT8 is the worst option. Calibrated activation ranges are wrecked by the same outliers, so
dynamic (per-query) activation scaling is the right choice for BERT here.

### 3. Docker edge devices, full pipeline at 1M passages (`docker_bench.jsonl`)

Each query is tokenize + encode + search top-100, batch 1, 300 NQ dev questions after 20 warm-up queries.
Memory is the process peak RSS. "OOM" means the container was killed for exceeding its RAM.
Storage = runtime image + encoder file + index file.

| Pipeline | IoT 512 MB / 1 core | Pi-4 class 4 GB / 4 cores | Phone 6 GB / 8 cores | Storage |
|---|---|---|---|---|
| DPR baseline: PyTorch FP32 + Flat FP32 | **OOM** | 3,742 MB · 177 ms | 3,743 MB · 132 ms | 5.3 GB |
| Paper 2 index: PyTorch FP32 + QHNSW-PQ96 | **OOM** | 926 MB · 24.6 ms | 924 MB · 19.3 ms | 2.4 GB |
| Old INT8: PyTorch INT8 + QHNSW-PQ96 | **OOM** | 703 MB · 13.6 ms | 702 MB · 12.6 ms | 2.2 GB |
| ONNX FP32 + QHNSW-PQ96 | **OOM** | 741 MB · 16.0 ms | 740 MB · 13.9 ms | 1.1 GB |
| **Ours: ONNX INT8-mixed2 + QHNSW-PQ96** | **332 MB · 11.8 ms ✅** | **331 MB · 8.5 ms** | **331 MB · 7.7 ms** | **0.78 GB** |
| Ours: ONNX INT8-mixed2 + PQ96 (flat) | 397 MB · 34.6 ms ✅ | 395 MB · 35.9 ms | 397 MB · 38.0 ms | 0.76 GB |
| Ours: ONNX INT8-mixed2 + HNSW-INT8 | **OOM** | 1,297 MB · 8.2 ms | 1,298 MB · 6.7 ms | 1.7 GB |

Encoder alone, peak RSS: PyTorch FP32 798 MB, PyTorch INT8 652 MB, ONNX FP32 717 MB,
**ONNX INT8-mixed2 294 MB**. At 512 MB, every PyTorch configuration and ONNX FP32 are killed.

Runtime images: `fyp-edge:ort` 551 MB vs `fyp-edge:torch` 1.91 GB, unpacked on disk (`docker image ls`).
The Storage column uses these unpacked sizes. Note that `storage_mb.runtime_image` in
`docker_bench.jsonl` holds Docker's *compressed* content size instead (126 / 392 MB).

**Headline:** compared with the old PyTorch INT8 pipeline on the same paper-2 index, ours uses
**53% less RAM** (331 vs 703 MB), is **1.6× faster** (8.5 vs 13.6 ms on the Pi-4 profile), needs
**64% less storage** (0.79 vs 2.21 GB), and is **the only configuration that runs on the 512 MB device**. Its question vectors
are also far closer to FP32 (cosine 0.995 vs 0.926).

### Caveats

- **Accuracy is measured at 100k, not 1M.** Embedding the 1M corpus on this CPU would take ~14 h more.
- **The 1M indexes here are synthetic stand-ins.** RAM and storage are exact for the index type (sizes match
  the real indexes to the byte count per vector). Search latency is approximate. No accuracy is measured on them.
- **Latency is relative.** Containers cap RAM and core count, not core speed or CPU architecture. This laptop
  is x86, with the CPU at about 74 °C idle. Treat milliseconds as comparisons between rows, not Pi or phone timings.
- **Disk is measured, not enforced.** Docker cannot cap container disk on ext4.
- Layer selection used NQ **test** questions and static calibration used NQ test questions, so the dev-set
  evaluation is not tuned on itself.

## Real accuracy at 100k

The passage data was rebuilt on this machine (2026-12-04): `rebuild_subsets.py` (identical subsets, 6,489
evaluable questions), `embed_passages.py 100000 6` (~2.5 h on CPU), `build_real_index.py 100000 qhnsw_pq96
flat_fp32`, then `eval_accuracy.py 100000` and `eval_accuracy.py 100000 qhnsw_pq96`. The rebuild reproduces
the baseline: FP32 83.66% top-1 exact (was 83.65), PyTorch INT8 77.73 (77.72), FP32 on QHNSW 73.17 (73.1).

| Encoder | Exact @1 / @20 / @100 | QHNSW-PQ96 @1 / @20 / @100 |
|---|---|---|
| PyTorch FP32 | 83.66 / 97.66 / 98.88 | 73.17 / 90.55 / 92.66 |
| PyTorch INT8 dynamic | 77.73 / 96.02 / 97.89 | 49.79 / 72.92 / 77.35 |
| ORT INT8 per-tensor | 79.61 / 96.73 / 98.29 | 55.94 / 77.07 / 81.01 |
| ORT INT8 per-channel | 81.15 / 96.95 / 98.49 | 59.86 / 80.64 / 83.93 |
| ORT INT8 static | 58.58 / 89.78 / 95.44 | 31.93 / 58.48 / 66.33 |
| **INT8-mixed2 (ours)** | **82.92 / 97.58 / 98.83** | **72.25 / 90.09 / 92.13** |
| INT8-mixed3 | 83.14 / 97.61 / 98.81 | 72.23 / 89.97 / 92.11 |
| INT8-mixed4 | 83.03 / 97.53 / 98.88 | 72.54 / 90.40 / 92.42 |

Ours loses 0.74 points top-1 exact and 0.92 on QHNSW (McNemar χ² 15.1 / 15.7: significant but small).
The compressed index amplifies encoder error: PyTorch INT8 loses 5.9 points exact but 23.4 on QHNSW.
Full results: `results/edge_int8/accuracy_100000*.json`.

## Still to do

1. **Accuracy at 1M (not planned).** `embed_passages.py 1000000 6` resumes from the 100k rows (~14 h on CPU),
   then `build_real_index.py 1000000 qhnsw_pq96` and `eval_accuracy.py 1000000 qhnsw_pq96`.
2. Point `run_docker_bench.py` at the real indexes (replace `IDX` with `indexes/{}_1000000.faiss`) to get
   real search latency.
3. Optional: quantization-aware fine-tuning inside paper 2's training loop (`dback/`, GPU).
