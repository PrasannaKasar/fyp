"""Chapter 8: Summary and Conclusions."""


def build(R, root):
    R.chapter_heading("Summary and Conclusions")

    R.section("Summary of the Work")
    R.para("This project set out to run a complete dense retrieval pipeline on an edge device. We reproduced Dense "
           "Passage Retrieval on nested Wikipedia corpora of one thousand to one million passages with the 6,489 "
           "questions of the Natural Questions development set, built eight index variants covering scalar "
           "quantization, product quantization, HNSW graphs and the QHNSW index of Tan et al., and measured their "
           "size, accuracy and latency on emulated devices with 512 MB, 4 GB and 6 GB of RAM. The measurements showed "
           "that once the index is quantized, the full-precision query encoder and the runtime that executes it "
           "become the obstacle. We therefore moved the encoder to ONNX Runtime, compared INT8 mapping methods, "
           "located the source of the INT8 error by a per-layer sensitivity scan and an activation analysis, built "
           "an INT8 mixed-precision encoder that keeps only two of its 72 weight matrices in FP32, and evaluated the "
           "complete pipeline in memory-capped Docker containers.")

    R.section("Conclusions")
    R.bullets([
        "FP32 dense retrieval scales linearly in memory (3,072 bytes per passage) and almost linearly in exact-search "
        "time; at one million passages the DPR pipeline peaks at 3.7 GB and cannot run on a 512 MB device.",
        "Index storage can be quantized to INT8 with no loss of accuracy and to INT4 for 1.4 points of top-1; "
        "product quantization (PQ96) costs 11 points and the QHNSW index 18 points at our settings, a loss "
        "concentrated at small k and set by PQ rather than by the search settings.",
        "Compression alone does not speed up exhaustive search on a CPU; speed comes from the HNSW and IVF search "
        "structures, which bring query time below one millisecond.",
        "Quantizing only the index is not enough for edge devices: with the QHNSW index the pipeline still peaks at "
        "926 MB with an FP32 encoder and at 703 MB with a PyTorch INT8 encoder, partly because the PyTorch runtime "
        "alone occupies about 380 MB.",
        "Uniform INT8 quantization of the DPR question encoder is limited by two layers. The FFN output projections "
        "of layers 9 and 10 cause 89 per cent of the INT8 error because their input contains outliers up to 78 "
        "times the 99.9th percentile, carried by the [SEP] token in 94 per cent of questions, consistent with "
        "earlier findings on BERT.",
        "Dynamic, per-query activation scaling with per-channel weight scales is the best INT8 mapping for this "
        "encoder; static calibration is the worst. Keeping the two outlier layers in FP32 raises the mean cosine "
        "similarity to FP32 from 0.953 to 0.995 for 13 MB.",
        "The proposed pipeline, an INT8-mixed2 encoder on ONNX Runtime with a QHNSW index over one million passages, "
        "is the only configuration tested that runs on the 512 MB device. It peaks at 331 MB and, compared with the "
        "PyTorch INT8 pipeline, uses 53 per cent less RAM and 64 per cent less storage and is 1.6 times faster.",
        "Its retrieval accuracy stays within one point of the FP32 encoder on the rebuilt 100k corpus: 82.9 against "
        "83.7 per cent top-1 with exact search and 72.3 against 73.2 per cent on the QHNSW index. On that index "
        "the PyTorch INT8 encoder falls to 49.8 per cent, so the compressed index amplifies encoder error and "
        "mixed precision is what makes an INT8 encoder usable with it.",
    ], numbered=True)

    R.section("Scope for Future Work")
    R.bullets([
        "**Measure accuracy at one million passages.** Embed the remaining 900,000 passages of the rebuilt corpus "
        "(the embedding script resumes where the 100k run stopped) and evaluate on the real 1M QHNSW index.",
        "**Use the real indexes and the paper’s settings** (128-byte PQ codes, 128 HNSW links, nprobe 128) on the "
        "edge devices, to measure real search latency and the gain of wider search within 512 MB.",
        "**Make every layer INT8.** Remove the [SEP] outliers that force two layers to stay in FP32, for example by "
        "SmoothQuant-style rescaling, per-token activation scales or clipping, and evaluate the effect on retrieval.",
        "**Combine with the training of Tan et al.** Reproduce the quantized-index training on a GPU and add "
        "simulated INT8 quantization of the question encoder to the same loop, so that encoder and index are "
        "trained together for edge deployment.",
        "**Smaller codes and better PQ.** Evaluate OPQ rotations and 32- or 64-byte codes, which would allow larger "
        "corpora within the same memory.",
        "**Physical devices and a budget-aware selector.** Repeat the measurements on an ARM board and a phone, and "
        "build a selector that, given a device’s RAM and latency budget, picks the index, encoder and search "
        "setting on the accuracy–cost Pareto front.",
    ])
