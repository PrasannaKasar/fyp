"""Chapter 4: Methodology I, baseline reproduction and index quantization."""


from omml import omath, v, t, b, sub, sup, subsup, frac, d, nary, rad, hat  # noqa: E402

def build(R, root):
    F = root / "report" / "figures"
    R.chapter_heading("Methodology I: Baseline Reproduction and Index Quantization")
    R.para("This chapter describes how DPR retrieval was reproduced on corpora of increasing size, how the index "
           "variants were built and evaluated, and how edge devices were first emulated. Figure 4.1 shows the "
           "pipeline; each box is a script in the src/ folder of the repository.", keep=True)
    R.figure(F / "d5_baseline_pipeline.png", "Measurement pipeline of the baseline study.", 150)

    R.section("Corpus Construction")
    R.para("Encoding all 21 million passages was neither necessary nor affordable, so we built four *nested* "
           "subsets of the DPR Wikipedia passage file (psgs_w100) with 1,000, 10,000, 100,000 and 1,000,000 passages: "
           "every smaller subset is contained in every larger one, so results at different sizes differ only by the "
           "added passages. A subset is useful only if it contains the passages that answer the evaluation "
           "questions, so half of each subset is reserved for such passages and the rest is filled with passages "
           "drawn uniformly at random from the full collection.")
    R.subsection("First Attempt: Answer-String Subsets")
    R.para("The first version used the 3,610 NQ test questions, which come with answer strings but not with "
           "labelled passages. An Aho–Corasick automaton over all answer strings scanned the 21 million passages "
           "and, for each question, kept up to three passages that contained one of its answers as whole words, "
           "chosen by reservoir sampling. The sanity check exposed the flaw: exact retrieval on the 100k subset "
           "reached only 51.8 per cent top-20 accuracy, far below DPR’s published numbers. A passage that "
           "contains the string “1997” or a common name is rarely the passage that answers the question, so "
           "the subsets mostly lacked the relevant passages.")
    R.subsection("Labelled-Positive Subsets")
    R.para("The second version uses the NQ development set as packaged by Tevatron [@tevatron], whose 6,489 questions "
           "each list labelled positive passages by their DPR passage identifier. Questions are shuffled with a fixed "
           "seed, the first three listed positives of each question are added in that order until half of the "
           "subset is filled, and the rest is drawn from a fixed random permutation of all passage identifiers, so "
           "most random passages coincide with those of the first version and their embeddings could be reused. A "
           "question is *evaluable* at size N when all its kept positives are inside the subset. Table 4.1 lists the "
           "result; with labelled positives, exact retrieval on the 100k subset reaches 97.7 per cent top-20.",
           keep=True)
    R.table("Nested corpus subsets and evaluable questions.",
            ["Subset", "Passages", "Evaluable questions", "FP32 index size"],
            [["1k", "1,000", "255", "3.1 MB"], ["10k", "10,000", "2,572", "30.7 MB"],
             ["100k", "100,000", "6,489", "307 MB"], ["1M", "1,000,000", "6,489", "3,072 MB"]],
            widths_mm=[25, 35, 45, 40], align="lrrr")
    R.para("At 1k and 10k passages the positive budget (500 and 5,000 passages) cannot hold the positives of every "
           "question, so fewer questions are evaluable; from 100k upwards all 6,489 are. This matters when results "
           "at different sizes are compared (Section 7.8).")

    R.section("Passage and Question Embedding")
    R.para("Passages were encoded with the DPR context encoder (facebook/dpr-ctx_encoder-single-nq-base) as "
           "“title [SEP] text”, truncated to 256 tokens, and questions with the DPR question encoder "
           "(facebook/dpr-question_encoder-single-nq-base), truncated to 64 tokens. Inputs were sorted by length "
           "before batching to reduce padding. The one-million-passage subset was encoded on Kaggle’s free "
           "NVIDIA T4 GPU in ten shards of 100,000 passages.")
    R.para("A smoke test on 2,000 passages decided the precision. FP32 encoding ran at 94.7 passages per second and "
           "FP16 autocast at 332 passages per second, which would take 2.9 and 0.84 hours respectively for one "
           "million passages. The FP16 vectors had a minimum cosine similarity of 0.9999996 to the FP32 vectors, and "
           "the nearest neighbour of 99.8 per cent of vectors was unchanged. FP16 compute (with FP32 storage) was "
           "therefore used, and the full encoding took about 56 minutes. Passages of the second subset version that "
           "were not in the first version (1.2 per cent) and all question vectors were encoded on a CPU in FP32.")

    R.section("Evaluation Metrics")
    R.para("Two retrieval metrics are reported for k = 1, 5, 20 and 100 on the evaluable questions Q:")
    R.bullets([
        "**answer@k** (top-k accuracy), DPR’s metric: a question counts as answered if at least one of the "
        "first k retrieved passages contains one of its answer strings as a token sequence, after Unicode NFD "
        "normalisation and lower-casing;",
        "**positive@k**: at least one of the first k passages is one of the question’s labelled positives.",
    ])
    R.equation(omath(t("answer@"), v("k"), t(" = "), frac(t("1"), d(v("Q"), "|", "|")), nary("∑", [v("q"), t(" ∈ "), v("Q")], "", [b("1"), d([t("∃ "), v("p"), t(" ∈ top-"), v("k"), d(v("q")), t(" : "), v("p"), t(" contains an answer of "), v("q")], "[", "]")])))
    R.para("Unless stated otherwise, “top-1” and “top-20” in this report mean answer@1 and "
           "answer@20. Latency is the median (p50) and 95th percentile (p95) time for one query searched alone "
           "(batch size 1, k = 100), the situation of a user typing one question.")

    R.section("Index Variants")
    R.para("Eight FAISS [@faiss_lib] index variants, all using the inner-product metric, were built for every subset "
           "size (Table 4.2). Trainable indexes (SQ ranges, PQ codebooks, IVF centroids) were trained on at most "
           "256,000 vectors sampled from the subset. The number of IVF lists of the QHNSW index grows with the corpus "
           "as", keep=True)
    R.equation(omath(t("nlist = min"), d([t("16384, max"), d([t("64, 4"), rad(v("N"))])])))
    R.table("Index variants: FAISS factory string, search setting and storage per vector.",
            ["Variant", "FAISS factory", "Search setting", "Bytes / vector"],
            [["flat_fp32", "Flat", "exact", "3,072"], ["flat_fp16", "SQfp16", "exact", "1,536"],
             ["flat_int8", "SQ8", "exact", "768"], ["flat_int4", "SQ4", "exact", "384"],
             ["pq96", "PQ96", "exact over codes", "96.8"],
             ["hnsw_fp32", "HNSW32,Flat", "efSearch = 128", "3,344"],
             ["hnsw_int8", "HNSW32,SQ8", "efSearch = 128", "1,040"],
             ["qhnsw_pq96", "IVF{nlist}_HNSW32,PQ96", "nprobe = 32, quantizer efSearch = 64", "118 (1M)"]],
            widths_mm=[28, 46, 56, 30], align="lllr")
    R.para("The flat_fp32 variant is DPR’s storage; hnsw_fp32 is the graph index DPR used for fast search; "
           "qhnsw_pq96 is the index type of Tan et al. [@tan]. Because the paper did not state its index settings, we "
           "chose HNSW with 32 links, PQ with 96 bytes and nprobe 32. The released code of the paper, inspected "
           "later, uses 128 links, 4,096 lists, 128-byte codes and nprobe 128; the consequences are discussed in "
           "Section 7.8. PQ at 1k and 10k passages is trained on fewer vectors than FAISS recommends (39 per centroid), "
           "so only the 100k and 1M PQ results are meaningful.")

    R.section("Edge Device Emulation with Control Groups")
    R.para("In the baseline study, edge devices were emulated directly with Linux control groups: each benchmark "
           "ran as a systemd transient scope with a memory limit and swap disabled, pinned to a fixed set of cores "
           "with taskset, with the thread count of the numerical libraries set to the number of cores (Table 4.3). "
           "A process that exceeds its limit is killed by the kernel with exit status 137, which is recorded as "
           "“out of memory” (infeasible).", keep=True)
    R.table("Emulated device profiles.",
            ["Profile", "Represents", "RAM limit", "CPU cores", "Threads"],
            [["iot-512m", "IoT-class board", "512 MB", "1 (core 0)", "1"],
             ["pi4-4g", "Raspberry Pi 4-class board", "4 GB", "4 (cores 0–3)", "4"],
             ["phone-6g", "Mid-range phone", "6 GB", "8 (cores 0–7)", "8"]],
            widths_mm=[26, 52, 26, 32, 20])
    R.para("Each benchmark loads one saved index in a fresh process, sets its search parameters, runs 20 warm-up "
           "queries and then 300 timed queries one at a time (100 for the slow exact and PQ indexes at one million "
           "passages). It records the resident memory before and after loading, the peak resident set size (VmHWM), "
           "the control group’s peak memory and the CPU time per query. Peak RSS is used to judge feasibility, "
           "because the control-group peak also counts reclaimable file cache; a configuration is considered "
           "comfortable when its peak RSS stays below 80 per cent of the device RAM. Before each run the driver "
           "waits, for up to three minutes, until the CPU package temperature is below 60 °C, so that thermal "
           "throttling from the previous run does not inflate latency. Results are appended to a JSON Lines file "
           "and finished combinations are skipped when a run is resumed.")

    R.section("Accuracy–Latency Sweeps")
    R.para("Approximate indexes trade accuracy for speed through their search settings. For the HNSW variants "
           "efSearch took the values 16, 32, 64, 128, 256 and 512; for QHNSW nprobe took the values 1 to 512 in "
           "powers of two, with the HNSW quantizer’s efSearch set to max(64, 2·nprobe). Each setting was "
           "timed inside the phone profile; the top-100 results for all evaluable questions were saved and scored "
           "afterwards on the full machine, so that scoring cost does not enter the measurement.")

    R.section("Query Encoder Precision Baseline")
    R.para("The query encoder was evaluated at three precisions with the standard PyTorch tools: FP32; FP16, by "
           "converting all weights to half precision; and INT8, by PyTorch dynamic quantization of all linear layers "
           "(per-tensor INT8 weights, activations quantized at run time). All 6,489 development questions were "
           "encoded at each precision on a Kaggle CPU session, and retrieval accuracy was measured with exact search "
           "on the 100k corpus, so that only the encoder differs between the three runs. Latency, model memory and "
           "peak memory were measured inside the three device profiles by loading each precision from a saved "
           "model file, as an application would ship it. These baseline results (Section 7.4) motivated the work of "
           "Chapter 5.")
