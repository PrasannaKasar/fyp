# PROJECT_ANALYSIS — Quantized Dense Retrieval on Edge Devices (B.Tech FYP)

Analysis date: 2026-12-03 · Analysed commit: `ed5135b` · Analysis environment: `venv/` (Python 3.14.4, CPU-only, 22 cores, 14 GB RAM, no GPU)

Every claim in this document is labelled. **[Verified]** means I ran it or confirmed it in the code or data. **[Potential]** means a reasoned concern that I did not measure.

---

## 1. Project overview and objectives

The project measures how **dense passage retrieval (DPR)** behaves when it has to run on resource-limited "edge" devices, and how much **quantization** helps. There are two kinds of quantization:

- **Index-side:** compressing the stored passage vectors with FP16, INT8, INT4 or product quantization, and using approximate graph/IVF search structures.
- **Query-side:** compressing the BERT question encoder to FP16 or INT8.

Stated goals (from `docs/PROJECT_RECAP.md`):

1. Reproduce the base paper (DPR, Karpukhin et al. 2020) and the improved paper (Tan et al., AAAI-26, "gradient optimization of target embeddings for quantized indexes", code in `dback/`), and compare their metrics.
2. Find an original technique that improves on paper 2.
3. Show that memory and latency grow linearly with corpus size, and find the accuracy-vs-latency "midpoint".

**What is actually implemented today:** an inference-only **benchmarking study**. It uses the pretrained DPR encoders, nested Wikipedia corpus subsets (1k to 1M passages), 8 FAISS index variants, 3 query-encoder precisions, emulated edge devices, and a search-parameter sweep. **No model is trained.** Paper 2's training (`dback/`) is included only as reference code and has not been run.

---

## 2. Repository structure

```
fyp/
├── README.md                     short orientation + how to regenerate data/
├── docs/PROJECT_RECAP.md         narrative recap of goals, setup, results, caveats
├── src/                          the project's own pipeline (15 scripts, ~1.1k LOC)
│   ├── common.py                 shared paths, SIZES, the 8 index VARIANTS, DPR answer-matching helpers
│   ├── make_subsets.py           (v1, legacy) answer-string "gold" subsets from NQ-test via Aho-Corasick
│   ├── make_subsets_v2.py        (v2, current) subsets from Tevatron NQ-dev labelled positives
│   ├── check_tevatron_dev.py     sanity: Tevatron positive ids/titles vs psgs_w100
│   ├── verify_embeddings.py      (v1, legacy) structural checks of Kaggle shards + 100k sanity retrieval
│   ├── embed_local.py            CPU fp32 embedding: NQ-dev questions + v2 passages missing from v1 shards
│   ├── eval_flat_v2.py           assembles 1M passage matrix; exact-search accuracy at every size
│   ├── build_indexes.py          builds all 8 FAISS variants × 4 sizes, writes index_build.json (size/accuracy)
│   ├── bench_index.py            one index, inside an edge profile: load time, RSS, per-query latency
│   ├── run_edge_bench.py         driver: bench_index for every (profile, variant, N) → edge_bench.jsonl
│   ├── run_sweep.py              driver: efSearch / nprobe sweeps → sweep.jsonl (+ top-100 ids in results/sweep/)
│   ├── bench_encoder.py          query encoder: prepare (save fp32/fp16/int8), accuracy, latency modes
│   ├── run_encoder_bench.py      driver: encoder latency for every (profile, precision) → encoder_bench.jsonl
│   ├── eval_encoder_kaggle.py    encoder accuracy from Kaggle-encoded question vectors → encoder_accuracy.json
│   └── make_figures.py           5 PNG figures from results/
├── scripts/run_profile.sh        edge-device emulation: systemd-run cgroup RAM cap + taskset core pinning
├── kaggle_kernels/
│   ├── embed/embed_kernel.py     GPU (T4) passage + question embedding, sharded, fp16 autocast
│   └── encoder/encoder_kernel.py CPU encoding of 6,489 dev questions at fp32/int8/fp16
├── kaggle_dataset/               Kaggle dataset metadata + nq-test.qa.csv (3,610 NQ-test Q/A, used by v1)
├── kaggle_dataset_dev/           Kaggle dataset metadata + dev_questions.json (6,489 NQ-dev Q/A/positives)
├── results/                      committed measurements (≈173 MB)
│   ├── SUMMARY.md, feasibility_tables.md        write-ups
│   ├── flat_accuracy_v2.json, index_build.json   accuracy per size / per index
│   ├── edge_bench.jsonl (96 runs), sweep.jsonl (44), encoder_bench.jsonl (9), encoder_accuracy.json
│   ├── *.log                                     run logs
│   ├── sweep/*.npy                               top-100 ids per sweep setting (44 × 2.6 MB)
│   ├── kaggle_encoder/*.npy                      6,489×768 question vectors at fp32/fp16/int8
│   ├── kaggle_smoke/                             fp16-vs-fp32 GPU smoke test (2,000 passage vectors)
│   └── figures/1..5_*.png
├── dback/                        paper 2's official code (github.com/cgmta/dback), reference only
│   ├── train.py / train_ms.py    Hydra + DDP training loop (NQ/Trivia, MS MARCO)
│   ├── model/model.py            EmbModel/DbackModel: q-encoder + trainable cached ctx embeddings
│   ├── model/retriever.py        FAISS QHNSW retrieval, negative sampling, index rebuilds
│   ├── utils/*.py, conf/*.yaml   embedding, FAISS building, validation, configs
├── dense_passage_retrieval_paper.pdf, QUNATIZATION PAPER.pdf, dback/paper.pdf, FYP_*.pptx
└── .gitignore                    ignores .venv/, data/, kaggle_dataset/passages_*.tsv, kaggle.json …
```

**Not in the repo (regenerable, ~24 GB):** the `data/` directory (subset TSVs, embeddings, FAISS indexes, saved encoders) and `kaggle_dataset/passages_1000000.tsv` (648 MB).

---

## 3. ML algorithms and concepts used

| Concept | Where | Notes |
|---|---|---|
| **Dual-encoder dense retrieval (DPR)** | all | Two BERT-base encoders (`facebook/dpr-question_encoder-single-nq-base`, `facebook/dpr-ctx_encoder-single-nq-base`). The 768-d `[CLS]` vector (`pooler_output`) is the embedding. Score = **inner product**. |
| Passage input format | `embed_kernel.py`, `embed_local.py` | Tokenizer pair `(title, text)` gives `[CLS] title [SEP] text [SEP]`, max 256 tokens, as in DPR. Questions use max 64 tokens. |
| **Exact MIPS** | `eval_flat_v2.py`, `IndexFlat` | Brute-force inner product, top-k via `argpartition`. |
| **Scalar quantization** (SQfp16 / SQ8 / SQ4) | `common.VARIANTS` | FAISS per-dimension trained min/max mapping to 16/8/4 bits; exact (non-graph) scan. |
| **Product quantization** (PQ96) | `pq96` | 768-d split into 96 sub-vectors of 8 dims, each coded with 8 bits (256 centroids), so 96 B per vector. Asymmetric distance computation. |
| **HNSW graph** (M=32) | `hnsw_fp32`, `hnsw_int8` | Approximate nearest-neighbour graph over FP32 or SQ8 vectors; `efSearch` trades accuracy for latency. |
| **IVF + HNSW coarse quantizer + PQ ("QHNSW")** | `qhnsw_pq96` | `IVF{≈4√N}_HNSW32,PQ96`. `nprobe` lists are scanned and the coarse centroids are found with HNSW. |
| **Post-training dynamic INT8 quantization** | `bench_encoder.py`, `encoder_kernel.py` | `torch.ao.quantization.quantize_dynamic` on all `nn.Linear`: int8 weights, activations quantized on the fly. |
| FP16 weights / autocast | encoder, Kaggle embed | FP16 autocast on GPU for passage embedding; `.half()` encoder on CPU. |
| Evaluation: **top-k retrieval accuracy** | all eval scripts | `answer@k`: a top-k passage contains a normalised answer token sequence (DPR-style). `positive@k`: a top-k passage is a labelled positive. |
| Systems measurement | `bench_*`, `run_profile.sh` | cgroup-v2 RAM cap, CPU pinning, RSS/VmHWM, p50/p95 latency, thermal cool-down. |
| *(paper 2, not run)* **Gradient optimisation of cached target embeddings** | `dback/` | The question encoder **and** the cached passage embeddings (as an `nn.Parameter`) are trained with an NLL/contrastive loss over ~500 docs per query (temperature 8). Negatives are mined from a **quantized QHNSW index** that is rebuilt every 800 iterations. The goal is to make embeddings robust to PQ loss. |

---

## 4. End-to-end ML workflow

### 4.1 Execution order (the true dependency chain) [Verified from code]

```
           psgs_w100.tsv.gz (21M DPR Wikipedia passages, ~13 GB unzipped)    nq-test.qa.csv
                    │                                                           │
   (v1) make_subsets.py ──► data/subsets/passages_1000000.tsv ──(upload)──► Kaggle dataset fyp-dpr-passages
                                                                                │
                                         kaggle_kernels/embed (T4 GPU, fp16) ◄──┘
                                                │  10 shards × 100k: data/embeddings/shard_XXXX(.npy|_ids.npy)
   Tevatron nq-dev.jsonl.gz                     │
        │                                       ▼
   (v2) make_subsets_v2.py ──► data/subsets_v2/{passages_N.tsv, dev_questions.json,
        │                       evaluable_questions_N.json, missing_ids.npy (1M-v2 ids not in v1 shards)}
        ▼
   embed_local.py (CPU fp32) ──► data/embeddings_v2/{dev_questions.npy, missing_passages.npy, missing_ids.npy}
        ▼
   eval_flat_v2.py ──► data/embeddings_v2/passages_1000000(.npy|_ids.npy) + results/flat_accuracy_v2.json
        ▼
   build_indexes.py ──► data/indexes/<variant>_<N>.faiss + results/index_build.json
        ├──► run_edge_bench.py ──(run_profile.sh × bench_index.py)──► results/edge_bench.jsonl
        └──► run_sweep.py      ──(phone-6g × bench_index.py + scoring)──► results/sweep.jsonl, results/sweep/*.npy
   bench_encoder.py prepare ──► data/models/dpr_question_{fp32,fp16,int8}.pt
        └──► run_encoder_bench.py ──(run_profile.sh × bench_encoder.py latency)──► results/encoder_bench.jsonl
   kaggle_kernels/encoder (CPU) ──► results/kaggle_encoder/dev_questions_*.npy
        └──► eval_encoder_kaggle.py ──► results/encoder_accuracy.json
   make_figures.py ──► results/figures/*.png
```

**Important [Verified]:** `make_subsets_v2.py` (line 94) needs the **v1** Kaggle shards in `data/embeddings/`, and the Kaggle embed kernel embeds the **v1** `passages_1000000.tsv`. A from-scratch reproduction therefore also needs `make_subsets.py` (v1), the upload to Kaggle, and the Kaggle embed run. The README's "Recreate with" list leaves out the v1 step.

### 4.2 Stage by stage

1. **Data loading.** DPR Wikipedia passages (`id \t text \t title`, ids 1…21,015,324) are streamed from gzip with `csv`. Questions come from Tevatron/wikipedia-nq **dev** (6,489 questions with labelled positive passage ids).
2. **Corpus construction (sampling).** Four nested subsets N ∈ {1k, 10k, 100k, 1M}. Half of each subset (N/2) is the first ≤3 listed positives of the dev questions, taken in a seeded shuffled question order. The rest is uniformly random passages from a seeded permutation. "Evaluable" questions at size N are those whose kept positives are all inside the subset.
3. **Preprocessing / feature extraction.** There is no hand-crafted feature engineering. Features are DPR embeddings: tokenisation (BERT WordPiece, lower-case), truncation (256 tokens for passages, 64 for questions), length-sorted batching to reduce padding.
4. **Indexing.** `faiss.index_factory(768, factory, METRIC_INNER_PRODUCT)`. Trainable indexes (SQ, PQ, IVF) are trained on ≤256k vectors sampled from the subset itself, then every vector is added.
5. **Retrieval / inference.** A query vector goes to `index.search(q, k=100)`.
6. **Evaluation.** Answer matching uses the DPR-style normalised token-sequence match on passage text. Labelled-positive match is also recorded. Reported at k ∈ {1, 5, 20, 100}.
7. **Systems benchmarking.** Each index or encoder is loaded in a fresh process inside an emulated device. Metrics: per-query latency (batch size 1, 300 queries after 20 warm-up; 100 queries for 1M flat/PQ), RSS growth, VmHWM peak, cgroup peak, CPU time. OOM kills are recorded as infeasible.

---

## 5. Model architecture and implementation details

- **Encoders:** BERT-base (12 layers, hidden size 768, 12 heads, ~110M parameters each). DPR adds no projection (`projection_dim=0`), so the embedding is the final-layer `[CLS]` hidden state. Checkpoint size is about 415 MB FP32, 208 MB FP16 and 173 MB INT8-dynamic.
- **[Verified]** Loading with transformers 5.25 reports only `pooler.dense.{weight,bias}` as *unexpected* keys. These are unused because DPR takes `[CLS]` directly, so nothing is missing or randomly initialised. Local FP32 encoding of 512 dev questions matches the committed Kaggle vectors with **cosine 1.00000 (min and mean)**.
- **Index variants** (`src/common.py:22`):

| Name | FAISS factory | Search params | Bytes/vector |
|---|---|---|---|
| flat_fp32 | `Flat` | – | 3,072 |
| flat_fp16 | `SQfp16` | – | 1,536 |
| flat_int8 | `SQ8` | – | 768 |
| flat_int4 | `SQ4` | – | 384 |
| pq96 | `PQ96` | – | 96 (+codebook) |
| hnsw_fp32 | `HNSW32,Flat` | efSearch=128 | ≈3,344 |
| hnsw_int8 | `HNSW32,SQ8` | efSearch=128 | ≈1,040 |
| qhnsw_pq96 | `IVF{min(16384,max(64,4√N))}_HNSW32,PQ96` | nprobe=32, quantizer_efSearch=64 | ≈118 at 1M |

- **Paper 2 model (`dback/`, reference):** `DbackModel` wraps the question encoder plus `ctx_emb = nn.Parameter(batch_size·n_docs × 768)`. Each step:
  1. The retriever searches the QHNSW index with the current question vectors.
  2. Positives are inserted and negatives randomly sampled to `n_docs` per question.
  3. Cached embeddings are copied into `ctx_emb`.
  4. NLL over `q·ctxᵀ / T` is computed.
  5. AdamW updates both encoder and `ctx_emb` (separate learning rate, 1e-6).
  6. Updated rows are written back to the embedding cache, and the QHNSW index is rebuilt every `index_interval` steps.

  Training config: bf16, DDP/NCCL, CUDA, 20 epochs, `batch_size` 32 × `n_docs` 500.

---

## 6. Dataset details and preprocessing

| Data | Source | Size | In repo? |
|---|---|---|---|
| DPR Wikipedia passages `psgs_w100.tsv.gz` | dl.fbaipublicfiles.com/dpr/wikipedia_split | 21,015,324 passages (~4.5 GB gz / ~13 GB) | **No** |
| Tevatron NQ dev `nq-dev.jsonl.gz` | HF `Tevatron/wikipedia-nq` | 6,489 questions | **No** (the derived `kaggle_dataset_dev/dev_questions.json` is) |
| NQ test Q/A `nq-test.qa.csv` | DPR repo | 3,610 questions | Yes (`kaggle_dataset/`; v1 only) |
| Passage subsets 1k / 10k / 100k / 1M | `make_subsets_v2.py` | 1M TSV ≈ 648 MB | **No** |
| Passage embeddings (1M × 768 fp32) | Kaggle T4 + local CPU | ≈3 GB | **No** |
| Question embeddings at 3 precisions | Kaggle CPU kernel | 3 × 19 MB | Yes (`results/kaggle_encoder/`) |

Measured dataset facts [Verified]:
- `dev_questions.json`: 6,489 questions. Every question has ≥1 positive. Positives per question, capped at 5: 1 → 986, 2 → 1,053, 3 → 878, 4 → 593, ≥5 → 2,979.
- **2,803 of 6,489 questions (43%) have duplicate passage ids among their first 3 listed positives.** Example: qid 0 = `[11828866, 11828866, 15632586, …]`. So `POS_PER_Q = 3` often keeps only 1–2 unique positives (see §12).
- Evaluable questions per size (from `flat_accuracy_v2.json`): 1k → **255**, 10k → **2,572**, 100k → 6,489, 1M → 6,489.

Preprocessing: Unicode NFD + lower-case + `\w+` tokenisation for answer matching (`common.norm_tokens`). BERT tokenisation for the encoders. No normalisation of embedding vectors, as DPR uses raw inner product.

---

## 7. Training and evaluation methodology

- **Training:** none in `src/`. Pretrained DPR single-NQ checkpoints are used as-is. The only "training" is unsupervised FAISS quantizer training (SQ ranges, PQ codebooks, IVF centroids) on the indexed vectors themselves, which is standard practice and not leakage.
- **Split:** DPR was trained on the NQ **train** split. Evaluation uses NQ **dev**, so there is no train/test contamination of the encoder [Verified by design]. Paper 2's training would need NQ train (`coign/dback_nq`, 1.36 GB).
- **Metrics:** top-k answer recall (`answer@k`, the DPR paper's metric) and labelled-positive recall (`positive@k`) for k = 1, 5, 20, 100. Systems metrics: p50/p95/mean latency, CPU ms per query, load time, index RSS, peak RSS, cgroup peak. Feasibility means not OOM-killed and peak RSS ≤ 80% of the RAM cap.
- **Device emulation:** `iot-512m` (512 MB, 1 core), `pi4-4g` (4 GB, cores 0–3), `phone-6g` (6 GB, cores 0–7), all with `MemorySwapMax=0`.
- **Headline committed results** (from `results/SUMMARY.md`, consistent with the JSON files I checked):
  - FP32 exact top-1 is 98.0 / 92.0 / 83.7 / 73.7% at 1k / 10k / 100k / 1M.
  - At 1M: INT8 flat costs 0 points, INT4 −1.4, PQ96 −11.0, HNSW-INT8 −2.0, QHNSW-PQ96 −18.1.
  - Only INT4, PQ96 and QHNSW fit 512 MB.
  - INT8 query encoder: −6.0 points top-1 at 100k, 1.3–1.9× faster.

---

## 8. Dependencies and their purposes

There is no `requirements.txt` or `pyproject.toml` in the repo. The README lists packages informally. Actual imports in `src/` and `kaggle_kernels/` [Verified with grep]:

| Package | Used by | Purpose |
|---|---|---|
| `numpy` | everything | vectors, top-k, I/O |
| `torch` | encoders, Kaggle kernels | BERT inference, dynamic INT8 quantization, FP16 |
| `transformers` | encoders | DPR models and tokenizers |
| `faiss-cpu` | index scripts | all index types and search |
| `matplotlib` | `make_figures.py` | figures |
| `pyahocorasick` (`ahocorasick`) | `make_subsets.py` (v1 only) | multi-pattern answer matching over 21M passages |

**Listed in the README but never imported by `src/` [Verified]:** `onnxruntime`, `rank-bm25`, `psutil`, `kaggle`. The `kaggle` CLI is used out-of-band to push kernels and datasets. `psutil` is used only in `dback/`. `onnxruntime` and `rank-bm25` are unused today, possibly planned.

**`dback/` extra requirements (not installed):** `pyserini` (pulls Java/Lucene), `ray`, `hydra-core`, `omegaconf`, `datasets`, `wandb`, `psutil`, plus a CUDA GPU with NCCL.

**Installed in `venv/` (this analysis) [Verified]:** torch 2.15.0+cpu, transformers 5.25.1, tokenizers 0.23.3, huggingface_hub 2.5.0, safetensors 0.8.0, faiss-cpu 1.16.0, numpy 2.5.5, matplotlib 3.11.2, pyahocorasick 2.3.1. `pip check` reports no broken requirements. **No dependency conflicts.**

---

## 9. Virtual environment setup

The repo's own scripts expect **`.venv/`** (hardcoded in `run_edge_bench.py:51`, `run_sweep.py:62`, `run_encoder_bench.py:45`). This analysis created **`venv/`** as requested. To use the runner scripts unchanged, add a symlink (`ln -s venv .venv`) or edit those three lines.

```bash
cd /home/karan/Desktop/fyp
python3 -m venv venv                       # system python here is 3.14.4; README targets 3.12 (3.12+ is REQUIRED, see §12)
source venv/bin/activate
which python pip                            # must print .../fyp/venv/bin/python and .../fyp/venv/bin/pip
python -m pip install --upgrade pip
# CPU-only torch (no GPU on this machine; avoids the multi-GB CUDA wheels)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers faiss-cpu numpy matplotlib pyahocorasick
python -m pip check
ln -s venv .venv                            # optional: lets run_*.py find the interpreter
```

On Windows activate with `venv\Scripts\activate`. Note that `scripts/run_profile.sh` (systemd-run, taskset, cgroup v2) is Linux-only.

---

## 10. Exact commands to execute the project

Prerequisites: the `data/` inputs listed in §14. Run everything from `src/`, because the scripts import `common` as a sibling module, and use the venv interpreter.

```bash
cd /home/karan/Desktop/fyp/src
PY=../venv/bin/python

# 0. (from scratch only) v1 subsets -> Kaggle GPU embedding (see §4.1)
$PY make_subsets.py                         # needs data/psgs_w100.tsv.gz, data/nq-test.qa.csv
#   upload data/subsets/passages_1000000.tsv + nq-test.qa.csv as Kaggle dataset, then:
#   kaggle kernels push -p ../kaggle_kernels/embed   (download shard_*.npy into data/embeddings/)

# 1. v2 subsets from labelled positives
$PY check_tevatron_dev.py                   # optional sanity check
$PY make_subsets_v2.py                      # needs data/tevatron/nq-dev.jsonl.gz, data/psgs_w100.tsv.gz, data/embeddings/shard_*_ids.npy
# 2. embed dev questions + missing passages on CPU (downloads both DPR encoders, ~0.9 GB)
$PY embed_local.py
# 3. assemble 1M matrix + exact accuracy
$PY eval_flat_v2.py
# 4. all indexes × sizes
$PY build_indexes.py                        # or: build_indexes.py hnsw_int8 qhnsw_pq96
# 5. edge benchmarks (Linux + systemd user session; needs ../.venv -> ../venv)
$PY run_edge_bench.py                       # or: run_edge_bench.py iot-512m
$PY run_sweep.py
# 6. query encoder
$PY bench_encoder.py prepare
$PY run_encoder_bench.py
#   accuracy: either local  ->  $PY bench_encoder.py accuracy
#             or Kaggle CPU ->  kaggle kernels push -p ../kaggle_kernels/encoder ; then $PY eval_encoder_kaggle.py
#   (both write results/encoder_accuracy.json; the second overwrites the first)
# 7. figures
$PY make_figures.py
```

Manual single benchmark: `../scripts/run_profile.sh pi4-4g $PY bench_index.py hnsw_int8 1000000 pi4-4g 300 "efSearch=64"`.

All `run_*.py` drivers **resume**: they skip combinations already present in their `.jsonl`. Delete or rename a result file to re-measure.

---

## 11. CPU / GPU requirements and resource estimates

- **Everything in `src/` runs on CPU.** A GPU is only needed for practical speed in passage embedding (the Kaggle kernel) and for paper 2's training.
- Passage embedding throughput (committed `kaggle_smoke/timing.json`): T4 FP32 95 passages/s, T4 FP16 332 passages/s. 1M passages took ≈56 min on a T4. **[Potential]** CPU-only embedding of 1M passages would take many hours.
- **RAM [Potential, estimated from array sizes]:** `eval_flat_v2.py` and `build_indexes.py` at 1M hold the 1M-passage TSV as Python lists (≈1.5–2 GB), a 3 GB contiguous copy of the vectors, and the index (up to 3.3 GB for HNSW FP32). Expect roughly 8–10 GB peak, so the 14 GB machine is sufficient but tight with other apps open.
- **Disk:** about 24 GB for `data/`, ~4.5 GB for `psgs_w100.tsv.gz`, ~0.9 GB HF cache for both encoders, and ~0.8 GB for the saved encoder variants. The venv is 1.4 GB.
- **Edge profile hardware:** the `phone-6g` profile pins cores 0–7, so it needs ≥8 logical CPUs (this machine has 22). It also needs a cgroup-v2 systemd user session [Verified working here].
- **Paper 2 training:** CUDA GPU(s), the full 21M-passage embedding cache (~64 GB FP32, memory-mapped), NQ train data. It is far beyond this laptop.

---

## 12. Identified bugs, limitations and potential improvements

### 12.1 Verified issues

| # | Severity | Issue | Evidence |
|---|---|---|---|
| V1 | **High (methodology)** | **The QHNSW configuration is not paper 2's.** The docs say "paper 2 does not list its own settings", but paper 2's code here specifies them: `IndexIVFPQ(HNSWFlat(M=128, efConstruction=200, efSearch=128), nlist=4096, m=128, nbits=8)`, `nprobe=128` (64 in one util), training on 262,144 vectors. The project uses HNSW **M=32**, **PQ96** and **nprobe=32**. The project's own sweep shows nprobe=128 gives **61.4%** top-1 at 1M vs **55.6%** at the default nprobe=32, so the "QHNSW −18 points" headline understates paper 2's index by ~6 points, before even counting PQ128 vs PQ96. | `dback/utils/build_faiss.py:78-83`, `dback/model/retriever.py:68-75`, `dback/utils/context_embed_utils.py:171-174`; `results/sweep.jsonl` |
| V2 | **Medium (methodology)** | **The accuracy-vs-corpus-size curve compares different question sets.** Evaluable questions are 255 / 2,572 / 6,489 / 6,489 at 1k / 10k / 100k / 1M. Part of the 98.0 → 92.0 → 83.7% decline comes from evaluating different questions, not only from corpus growth. Also, at 1k and 10k half the corpus is gold positives. | `results/flat_accuracy_v2.json` |
| V3 | Medium | **Duplicate positives.** 43% of dev questions have duplicated ids within their first 3 positives, so `POS_PER_Q=3` plants fewer unique positives than intended, and "evaluable" is decided on fewer passages. It does not affect correctness of `positive@k` (sets are used), but it changes the corpus composition. | check on `kaggle_dataset_dev/dev_questions.json` |
| V4 | Medium | **Hardcoded `.venv` interpreter path** in three runner scripts, so they fail if the environment is named differently (as with the requested `venv/`). | `run_edge_bench.py:51`, `run_sweep.py:62`, `run_encoder_bench.py:45` |
| V5 | Medium | **Python ≥3.12 is required:** `run_edge_bench.py:68` nests double quotes inside an f-string (`f"...{(r["cgroup_peak_mb"] or 0)}..."`). That is legal only from Python 3.12 (PEP 701) and is a `SyntaxError` on 3.11 or older. | code; compiles on 3.14 |
| V6 | Medium | **Machine-specific thermal guard.** `thermal_zone7` is hardcoded. If the zone does not exist, `cpu_temp()` returns `None`, which is treated as 0 °C and silently skips the cool-down. On this machine the CPU idles at **74 °C** (> `COOL_C=60`), so every run would wait the full 180 s and then benchmark hot anyway. | `run_edge_bench.py:23`, `run_sweep.py:16`, `run_encoder_bench.py:15`; measured temperature |
| V7 | Medium | **INT8 encoder accuracy depends on the platform.** Re-running dynamic INT8 quantization locally gives question vectors with mean cosine **0.987** (min 0.967) to the Kaggle INT8 vectors, while FP32 matches exactly. The −6.0-point INT8 result is tied to the Kaggle CPU and torch build, and the CPU kernels used on a real ARM device would differ again. | `check_encoder_repro.py` run (§13) |
| V8 | Low | **Two scripts write the same output** `results/encoder_accuracy.json` (`bench_encoder.py accuracy`, `eval_encoder_kaggle.py`) with different fields and timings. The last run silently wins. | code |
| V9 | Low | **The README's reproduction recipe is incomplete:** v2 depends on the v1 Kaggle shards (see §4.1). | `make_subsets_v2.py:94` |
| V10 | Low | **Deprecated API:** `torch.ao.quantization.quantize_dynamic` gives a DeprecationWarning ("will be removed", migrate to `torchao`), and quantized-tensor constructors warn too. It still works on torch 2.15. | probe run |
| V11 | Low | **Hardcoded thread counts** (`torch.set_num_threads(16)`, `faiss.omp_set_num_threads(16)`), the Kaggle username (`prasannakasar/...`) in metadata, and all paths derived from the repo root with no CLI or config. | code |
| V12 | Low | **Legacy v1 scripts** (`make_subsets.py`, `verify_embeddings.py`) still read `data/subsets` and `data/nq-test.qa.csv`. `verify_embeddings.py` uses a *substring* answer match, which is inconsistent with the token match used elsewhere. | code |
| V13 | Info | `torch.load(..., weights_only=False)` in `bench_encoder.py:117` unpickles full model objects. It is safe only for self-produced files (an arbitrary-code-execution vector if a `.pt` file were swapped). | code |
| V14 | Info | The README lists `onnxruntime`, `rank-bm25`, `psutil`, `kaggle` as environment packages, but none are imported by `src/`. | grep |
| V15 | Info | Transformers 5.x on first `from_pretrained` downloaded **836 MB** for the question encoder alone (both weight formats appear to be fetched). | HF cache size |

### 12.2 Potential concerns (not measured)

- **HNSW with inner product.** The DPR paper converts MIPS to L2 by adding one dimension before building HNSW. FAISS HNSW with `METRIC_INNER_PRODUCT` is not a metric-space graph and can lose recall. The ~1.8-point HNSW-FP32 loss at ef=128 may be partly due to this. Worth testing DPR's L2 transform.
- **No statistical significance.** With 6,489 questions the 95% CI on ~73% top-1 is about ±1.1 points, and at 1k (255 questions) about ±1.7. Small differences such as INT4 −1.4 or HNSW INT8 vs FP32 −0.2 need a paired test (McNemar) on per-question hits.
- **Answer matcher drops punctuation tokens** (`\w+`), whereas DPR's `SimpleTokenizer` keeps them. This could slightly inflate `answer@k` relative to the paper's protocol.
- **Latency realism** (acknowledged by the authors): only RAM and core count are capped, not core speed, ISA or memory bandwidth. x86 AVX2/AVX-512 kernels behave very differently from ARM NEON, and FP16 speed on ARMv8.2+ phones differs from x86.
- **Unequal sample sizes:** 1M flat and PQ use 100 latency queries while others use 300, so p95 is noisier for those cells.
- **PQ training sample** is drawn from the same vectors that are indexed. That is fine for a benchmark, but on a device whose corpus grows, codebooks trained once may drift.
- **Memory peak during evaluation** (§11) could OOM on machines with ≤8 GB.
- **No error handling** for missing inputs. Scripts fail with raw `FileNotFoundError` or `KeyError` instead of saying which pipeline step to run first.

### 12.3 Recommended improvements (in priority order)

1. **Re-run QHNSW with paper 2's exact settings** (HNSW128 quantizer with efConstruction=200, nlist=4096, PQ128×8, nprobe=128) as the "paper 2 baseline", and keep PQ96 as an edge variant. Correct the "paper 2 does not list its settings" statement in `SUMMARY.md` and `PROJECT_RECAP.md`.
2. Report the size-scaling curve **on a fixed question set**, for example the 255 questions evaluable at every size, alongside the current numbers.
3. Deduplicate positives (`list(dict.fromkeys(...))[:POS_PER_Q]`) before planting.
4. Add **OPQ** (`OPQ96,PQ96` / `IVF…,OPQ…`) and **refinement re-ranking** (`…,RFlat` or SQ8 re-rank of the top 100). These are cheap ways to recover PQ accuracy before attempting paper 2's training.
5. Encoder: evaluate static INT8 (calibrated) and ONNX Runtime INT8 (also reduces the ~380 MB PyTorch runtime overhead that blocks the 512 MB device), mixed precision with sensitive layers in FP32, and a distilled smaller encoder. Pin and record the CPU, ISA and torch version with every INT8 result.
6. Add a `requirements.txt` with pinned versions, make the interpreter path `sys.executable` instead of `.venv/bin/python`, make the thermal zone and threshold configurable, and add a small `--smoke` size option (the scaled-down run in §13 shows the pipeline works end to end at small N).
7. Add per-question hit arrays to the results and a McNemar or bootstrap CI script.

---

## 13. Execution and testing results (this analysis)

All Python ran with `/home/karan/Desktop/fyp/venv/bin/python`. **No repository file was modified** (`git status` is clean, apart from this new document). Smoke tests ran in a scratch copy: `/tmp/claude-1000/-home-karan-Desktop/c4a934c7-d36a-4cce-9182-28e756169d32/scratchpad/fyp_smoke/`.

| Test | Result |
|---|---|
| `pip check` | ✅ No broken requirements |
| `py_compile` on all 15 `src/*.py` + 2 Kaggle kernels | ✅ 17/17 compile on Python 3.14 |
| Every index variant: factory, train, add, search, `ParameterSpace` params, IP metric (20k random vectors) | ✅ all 8 OK, no `-1` ids in top-100 |
| HNSW `efSearch < k` behaviour | ✅ not clamped: ef=16 → recall@1 0.94, ef=100 → 1.00. The sweep's ef=16/32/64 points are real settings. |
| `torch.ao.quantization.quantize_dynamic`, FP16-on-CPU forward, `DPRQuestionEncoder` / `DPRContextEncoder` (tiny random config) | ✅ work; deprecation warnings (V10) |
| Edge wrapper `run_profile.sh iot-512m` | ✅ cgroup `memory.max` = 536,870,912, pinned to CPU {0}, OMP=1. A 700 MB allocation is killed with exit **137** (the drivers record this as `oom`). |
| **Scaled-down end-to-end pipeline** using the repo's scripts unmodified apart from sizes (1k/10k/100k/1M → 500/2k/5k/20k, `TOTAL` → 60k, cool-down disabled) | ✅ see below |
| ↳ `make_subsets_v2.py` | ✅ 4 nested subsets; 139/548/1,392/5,497 evaluable questions; 15,038 "missing" ids |
| ↳ `eval_flat_v2.py` | ✅ assembled matrix from v1 shards + missing vectors (`assert filled.all()` passed); `answer@k` and `positive@k` produced |
| ↳ `build_indexes.py` | ✅ 32/32 indexes built and scored (FAISS under-training warnings at small N, as expected) |
| ↳ `run_edge_bench.py` (3 profiles × 8 variants × 4 sizes) | ✅ **96/96 runs `ok`** in 40 s |
| ↳ `run_sweep.py` | ✅ 44/44 settings measured and scored |
| ↳ `eval_encoder_kaggle.py` (real committed Kaggle question vectors) | ✅ executes; accuracy meaningless here because passages are synthetic |
| ↳ `bench_encoder.py prepare` (real DPR question encoder) | ✅ fp32/fp16/int8 `.pt` saved (int8 = 172.5 MB) |
| ↳ `run_encoder_bench.py` (real model) | ✅ 9/9 runs. iot-512m: **OOM for all 3** (matches the committed result). Pi4 p50: fp32 34.6 ms, fp16 66.8 ms, int8 19.3 ms. Phone p50: 21.5 / 40.0 / 11.3 ms. Peak RSS 898 / 687 / 752 MB. |
| ↳ `make_figures.py` | ✅ all 5 figures rendered |
| **Reproducibility check vs committed Kaggle vectors** (512 real NQ-dev questions) | ✅ FP32 cosine **1.00000** min/mean. ⚠ INT8 cosine to Kaggle INT8 = mean 0.987, min 0.967 (V7). |

Comparison with committed encoder results: the ordering is identical (int8 < fp32 < fp16 latency; all OOM at 512 MB). Absolute latencies are about 1.4–1.8× higher here and peak RSS about 100 MB higher. Likely causes: the CPU was at ~74 °C with cool-down disabled, and newer torch/Python (2.15/3.14 vs the original 3.12 environment). This supports the authors' caveat that latencies are relative.

**Not executed (and why):**
- The full-scale 1M pipeline: the inputs (`data/`, ~24 GB plus the 4.5 GB passage dump) are not in the repo.
- `embed_local.py`: needs the DPR context encoder (another ~440–840 MB download) and full passage data; it was emulated in the smoke test.
- The Kaggle kernels: they need the Kaggle account and credentials.
- `verify_embeddings.py` and `make_subsets.py`: v1 legacy, and they need the full v1 data.
- `dback/` training: needs a CUDA GPU, pyserini, ray, hydra and the 21M embedding cache.

---

## 14. Missing dependencies and external prerequisites

| Prerequisite | Needed by | How to get |
|---|---|---|
| `data/psgs_w100.tsv.gz` (~4.5 GB) | make_subsets(_v2), check_tevatron_dev | `wget https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz` |
| `data/tevatron/nq-dev.jsonl.gz` | make_subsets_v2, check_tevatron_dev | HF dataset `Tevatron/wikipedia-nq`, dev split |
| `data/nq-test.qa.csv` | make_subsets (v1), verify_embeddings | copy of `kaggle_dataset/nq-test.qa.csv` |
| `data/embeddings/shard_000{0..9}{,_ids}.npy` (v1, ~3 GB) | make_subsets_v2, eval_flat_v2 | Kaggle embed kernel output |
| DPR encoders `facebook/dpr-question_encoder-single-nq-base`, `facebook/dpr-ctx_encoder-single-nq-base` | embed_local, bench_encoder, Kaggle kernels | auto-download from the HF Hub (question encoder now cached locally, 836 MB) |
| Kaggle account + `~/.kaggle/kaggle.json`, `kaggle` CLI | Kaggle kernels/datasets | not installed in venv (`pip install kaggle` if needed) |
| Linux + systemd user session + cgroup v2 + `taskset`, ≥8 CPUs | run_profile.sh and drivers | present on this machine ✅ |
| Python ≥ 3.12 | run_edge_bench.py (V5) | system has 3.14.4 ✅ |
| `.venv` interpreter path | run_*.py drivers (V4) | `ln -s venv .venv` |
| For `dback/`: CUDA GPU, `pyserini` (+Java), `ray`, `hydra-core`, `datasets`, `wandb`, NQ train (`coign/dback_nq`), 21M passage embeddings | paper 2 reproduction | not set up |
| Environment variables | none required | optional: `HF_HUB_OFFLINE=1` (set by run_encoder_bench), `HF_TOKEN` for faster HF downloads |
