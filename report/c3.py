"""Chapter 3: Proposed Solution and System Architecture."""


def build(R, root):
    F = root / "report" / "figures"
    R.chapter_heading("Proposed Solution and System Architecture")

    R.section("Objective")
    R.para("The objective is a dense retrieval pipeline whose *every* component fits an edge device: a compressed "
           "passage index, a compressed question encoder and a runtime light enough to execute it, together within "
           "512 MB of RAM, with a question encoder that stays as close as possible to the FP32 original.")

    R.section("Rationale")
    R.para("The baseline study of Chapter 4 showed that the quantized QHNSW index already solves the index side: "
           "118 MB at one million passages instead of 3,072 MB. What remained was the query side, which consists of "
           "two parts. The first is the encoder’s weights: 415 MB in FP32. The second is less obvious: the "
           "PyTorch runtime that executes them occupies about 380 MB before any model is loaded. Quantizing the "
           "weights to INT8 inside PyTorch therefore cannot reach 512 MB, and the simple per-tensor dynamic method "
           "loses 6 points of top-1 accuracy.")
    R.para("The proposed solution follows from these two observations. The encoder is exported to the ONNX format "
           "and executed by ONNX Runtime, which needs only a few tens of megabytes. It is quantized with a "
           "post-training method, because the released DPR encoder can be quantized without access to its training "
           "pipeline or a GPU, and the method is chosen by measurement: the mapping that keeps the question vectors "
           "closest to FP32, with the few layers that cannot be mapped to INT8 identified and kept in FP32. The index "
           "is the QHNSW index of [@tan], so the result extends that paper to the query side.")

    R.section("Research Questions")
    R.bullets([
        "**RQ1.** How do memory, latency and accuracy of FP32 dense retrieval scale with the number of passages, and "
        "which index types are feasible on devices with 512 MB, 4 GB and 6 GB of RAM?",
        "**RQ2.** What does each index mapping method (FP16, INT8, INT4, PQ, HNSW, QHNSW) cost in accuracy, and what "
        "accuracy–latency trade-off do the approximate indexes offer?",
        "**RQ3.** Which INT8 mapping of the question encoder (per-tensor, per-channel, static, mixed precision) stays "
        "closest to FP32?",
        "**RQ4.** Which layers, and which tokens, cause the INT8 error?",
        "**RQ5.** Does the complete pipeline with an INT8 encoder and a QHNSW index fit and run on a 512 MB device, "
        "and how does it compare with the DPR and quantized-index pipelines?",
    ])

    R.section("Design Principles")
    R.bullets([
        "**Measure, do not assume.** Feasibility is decided by running the pipeline inside a hard memory limit, not "
        "by adding up file sizes.",
        "**Traceability.** Every number in this report is read from a results file produced by a script in the "
        "repository; Appendix I lists the commands.",
        "**No tuning on the evaluation set.** Calibration data and the choice of FP32 layers use NQ *test* "
        "questions; all reported fidelity numbers use the 6,489 NQ *development* questions.",
        "**Report what is not measured.** Accuracy is measured only where the real passage vectors exist (the rebuilt "
        "100k corpus); synthetic stand-ins are used only where they cannot affect the reported quantity.",
    ])

    R.section("Success Criteria")
    R.para("Table 3.1 lists the criteria set for the extension, with the outcome measured in Chapter 7.", keep=True)
    R.table("Success criteria for the proposed pipeline and their outcome.",
            ["Criterion", "Target", "Measured", "Met"],
            [["Complete pipeline runs on 512 MB device (1M passages)", "No OOM, peak < 80% of RAM",
              "331 MB peak (65%)", "Yes"],
             ["Encoder fidelity to FP32", "Mean cosine ≥ 0.99", "0.995", "Yes"],
             ["Better than PyTorch INT8 baseline", "Higher cosine, lower RAM", "0.995 vs 0.926; 331 vs 703 MB",
              "Yes"],
             ["Encoder size", "≤ 150 MB", "118.5 MB", "Yes"],
             ["Latency per query (4-core profile)", "Below FP32 encoder pipeline", "8.5 vs 24.6 ms", "Yes"],
             ["Top-1 accuracy loss vs FP32 encoder (100k)", "≤ 1 point", "0.74 exact; 0.92 QHNSW", "Yes"]],
            widths_mm=[56, 38, 46, 20])

    R.section("System Architecture")
    R.para("Figure 3.1 shows the architecture. It has an offline part, run once on a workstation or GPU, and an "
           "on-device part that answers questions.", keep=True)
    R.figure(F / "d4_system_architecture.png", "Architecture of the proposed system: the passage index and the "
             "quantized question encoder are prepared offline and deployed to the edge device.", 155)
    R.para("**Offline.** The Wikipedia passages are encoded once with the DPR passage encoder, on a Kaggle T4 GPU "
           "with FP16 arithmetic in our setup, giving one 768-dimensional FP32 vector per passage. A FAISS QHNSW "
           "index is trained on a sample of these vectors (IVF centroids and PQ codebooks) and filled with all of "
           "them. Separately, the DPR question encoder is exported from PyTorch to ONNX, verified against PyTorch, "
           "and quantized to INT8 with mixed precision.")
    R.para("**On the device.** A question is tokenised with a stand-alone tokenizer (no PyTorch or Transformers "
           "library), encoded by the INT8 mixed-precision encoder in ONNX Runtime into a 768-dimensional vector, and "
           "searched in the QHNSW index, which returns the identifiers of the top-k passages. Only three files are "
           "deployed: the tokenizer description (0.7 MB), the encoder (118.5 MB) and the index (118 MB at one "
           "million passages).")

    R.section("Components")
    R.table("Components of the system and their responsibilities.",
            ["Component", "Responsibility", "Implementation"],
            [["Corpus builder", "Nested 1k–1M passage subsets containing labelled positives",
              "src/make_subsets_v2.py"],
             ["Passage encoder", "Passage vectors (offline)", "Kaggle kernel, src/embed_local.py"],
             ["Index builder", "8 FAISS variants per corpus size, accuracy", "src/build_indexes.py"],
             ["Device emulator", "RAM cap and CPU pinning", "scripts/run_profile.sh, Docker"],
             ["Benchmarks", "Latency, memory, sweeps", "src/bench_index.py, src/run_sweep.py"],
             ["Encoder exporter", "PyTorch → ONNX, verified", "edge/export_onnx.py"],
             ["Quantizer", "INT8 variants, mixed precision", "edge/quantize_onnx.py"],
             ["Analysis", "Layer sensitivity, activation outliers", "edge/sensitivity.py, "
              "edge/activation_outliers.py"],
             ["Edge benchmark", "End-to-end runs in capped containers", "edge/bench_edge.py, "
              "edge/run_docker_bench.py"]],
            widths_mm=[34, 64, 62])

    R.section("Repository Organisation")
    R.para("The project repository is organised as shown in Table 3.3. Large regenerable data (passage subsets, "
           "embeddings, indexes, exported models; about 30 GB) is kept in a data/ folder outside version control.",
           keep=True)
    R.table("Repository layout.",
            ["Folder", "Contents"],
            [["src/", "Baseline pipeline: subsets, embedding, evaluation, index building, edge benchmarks, sweeps, "
              "figures"],
             ["scripts/", "Device profiles (systemd-run memory cap and taskset core pinning)"],
             ["kaggle_kernels/", "GPU passage-embedding kernel and CPU encoder-precision kernel"],
             ["edge/", "This extension: ONNX export, INT8 quantization, sensitivity and outlier analysis, Docker "
              "images and benchmarks"],
             ["results/", "All measurements (JSON and JSON Lines), logs and figures"],
             ["dback/", "Released code of Tan et al. [@tan], kept for reference"],
             ["report/", "Source of this report"]],
            widths_mm=[30, 130])
