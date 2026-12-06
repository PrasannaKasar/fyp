"""Chapter 7: Results and Discussion."""


def build(R, root):
    RF = root / "results" / "figures"
    EF = root / "results" / "edge_int8" / "figures"
    R.chapter_heading("Results and Discussion")
    R.para("This chapter presents the results in the order of the research questions of Section 3.3: scaling of "
           "FP32 retrieval (RQ1), index mapping methods and their trade-offs (RQ1, RQ2), the query-encoder baseline, "
           "the INT8 encoder (RQ3, RQ4) and the edge-device results (RQ5), followed by the comparison of the three "
           "approaches, the limitations of the study and the lessons learned.")

    # ------------------------------------------------------------------ 7.1
    R.section("Scaling of FP32 Dense Retrieval")
    R.para("Table 7.1 gives the size, exact-search latency and accuracy of the FP32 flat index for the four subsets "
           "(source: results/flat_accuracy_v2.json, index_build.json, edge_bench.jsonl).", keep=True)
    R.table("FP32 exact retrieval by corpus size (latency on the phone profile).",
            ["Passages", "Questions", "Index size", "p50 latency", "Top-1", "Top-20", "Top-100", "Positive@1"],
            [["1k", "255", "3.1 MB", "0.08 ms", "98.0%", "99.6%", "100.0%", "98.0%"],
             ["10k", "2,572", "30.7 MB", "0.95 ms", "92.0%", "99.4%", "99.7%", "90.4%"],
             ["100k", "6,489", "307 MB", "11.1 ms", "83.7%", "97.7%", "98.9%", "81.3%"],
             ["1M", "6,489", "3,072 MB", "112 ms", "73.7%", "95.3%", "97.7%", "69.9%"]],
            widths_mm=[18, 20, 22, 22, 18, 18, 20, 22], align="lrrrrrrr", size=9.5)
    R.para("Memory grows exactly linearly with the number of passages, 3,072 bytes per passage, and exact-search time "
           "grows almost linearly, by a factor of about 10 per tenfold increase in passages (Figure 7.1). "
           "Extrapolating, the 21-million-passage corpus of the papers would need about 64 GB in FP32, 16 GB in INT8 "
           "and 2 GB with PQ96 (calculated, not measured). Accuracy falls as the corpus grows, because every added "
           "passage is a potential distractor: top-1 drops from 92.0 per cent at 10k to 73.7 per cent at one million "
           "passages, while top-20 stays above 95 per cent.", keep=True)
    R.figure(RF / "5_fp32_scaling.png", "FP32 exact-search accuracy (left) and latency (right) against corpus size.",
             155)
    R.para("Figure 7.2 places the index size of each storage precision against the RAM of the three devices. At one "
           "million passages, FP32 storage alone fills three quarters of the 4 GB device and is far beyond the 512 MB "
           "device, which answers the first half of RQ1: FP32 dense retrieval does not scale to edge devices.",
           keep=True)
    R.figure(RF / "1_index_memory_vs_corpus.png", "Index size against corpus size for each storage precision, with "
             "the RAM of the three devices.", 140)

    # ------------------------------------------------------------------ 7.2
    R.section("Index Mapping Methods at One Million Passages")
    R.para("Table 7.2 compares the eight index variants at one million passages: size, accuracy and median latency "
           "on the three device profiles, where “OOM” means the process was killed for exceeding the "
           "device memory (source: index_build.json, edge_bench.jsonl).", keep=True)
    R.table("Index variants at one million passages.",
            ["Index", "Size", "Top-1", "Top-20", "Top-100", "IoT 512 MB", "Pi 4 GB", "Phone 6 GB"],
            [["Flat FP32", "3,072 MB", "73.7%", "95.3%", "97.7%", "OOM", "138 ms", "112 ms"],
             ["Flat FP16", "1,536 MB", "73.7%", "95.3%", "97.7%", "OOM", "97 ms", "96 ms"],
             ["Flat INT8", "768 MB", "73.7%", "95.3%", "97.7%", "OOM", "133 ms", "122 ms"],
             ["Flat INT4", "384 MB", "72.3%", "94.9%", "97.5%", "153 ms*", "162 ms", "152 ms"],
             ["PQ96", "97 MB", "62.7%", "92.2%", "96.5%", "20 ms", "21 ms", "20 ms"],
             ["HNSW FP32", "3,344 MB", "71.9%", "92.6%", "95.0%", "OOM", "0.70 ms", "0.69 ms"],
             ["HNSW INT8", "1,040 MB", "71.7%", "92.4%", "95.0%", "OOM", "0.53 ms", "0.49 ms"],
             ["QHNSW-PQ96", "118 MB", "55.6%", "82.0%", "86.6%", "0.31 ms", "0.30 ms", "0.30 ms"]],
            widths_mm=[24, 20, 16, 17, 19, 22, 20, 22], align="lrrrrrrr", size=9.5,
            source="* runs, but peak memory (410 MB) is above 80 per cent of the device RAM.")
    R.figure(RF / "2_index_precision_1M.png", "Size, latency and top-1 accuracy of the exhaustive-search index "
             "variants at one million passages.", 160)
    R.para("Four observations follow. First, **INT8 storage is free**: scalar INT8 quantization reduces the index "
           "to a quarter with identical accuracy at every k, and FP16 likewise. Second, INT4 costs 1.4 points of "
           "top-1 for an eighth of the memory, and PQ96 costs 11.0 points for a thirty-second. The loss is "
           "concentrated at small k: at top-100, PQ96 is only 1.2 points below FP32, so the correct passage is "
           "usually still retrieved but ranked lower. Third, **compression does not make exact search faster on a "
           "CPU**: INT8 and INT4 scans are slightly slower than FP32 because every code must be decoded, and only "
           "PQ’s table look-ups are faster. Speed comes from the search structure, HNSW or IVF, which brings "
           "latency below one millisecond. Fourth, on the 512 MB device only INT4, PQ96 and QHNSW-PQ96 run at all, "
           "and only the latter two with comfortable headroom.")

    # ------------------------------------------------------------------ 7.3
    R.section("Accuracy–Latency Trade-off")
    R.para("Figure 7.4 plots, for each search setting of the sweep, the latency and top-1 accuracy at one million "
           "passages on the phone profile (source: sweep.jsonl). Table 7.3 lists selected points.", keep=True)
    R.figure(RF / "4_accuracy_vs_latency_1M.png", "Accuracy against latency at one million passages; each point is "
             "one search setting.", 125)
    R.table("Selected points of the accuracy–latency sweep at one million passages (phone profile).",
            ["Index", "Setting", "p50 latency", "Top-1", "Top-20", "Top-100"],
            [["HNSW INT8", "efSearch 16", "0.13 ms", "63.2%", "82.1%", "85.4%"],
             ["HNSW INT8", "efSearch 64", "0.30 ms", "70.0%", "90.3%", "92.9%"],
             ["HNSW INT8", "efSearch 128", "0.50 ms", "71.7%", "92.4%", "95.0%"],
             ["HNSW INT8", "efSearch 512", "1.72 ms", "73.1%", "94.4%", "96.9%"],
             ["QHNSW-PQ96", "nprobe 1", "0.13 ms", "25.0%", "42.5%", "49.1%"],
             ["QHNSW-PQ96", "nprobe 32", "0.32 ms", "55.6%", "82.0%", "86.6%"],
             ["QHNSW-PQ96", "nprobe 128", "1.00 ms", "61.4%", "89.6%", "93.5%"],
             ["QHNSW-PQ96", "nprobe 512", "3.94 ms", "63.4%", "92.4%", "96.1%"]],
            widths_mm=[32, 30, 26, 22, 22, 24], align="llrrrr", size=9.5)
    R.para("The HNSW curves have a clear knee between efSearch 64 and 128: beyond it, doubling the search time buys "
           "less than one point. The QHNSW curve rises steeply up to nprobe 32 and then levels off near 63 per cent "
           "however long it searches, ten points below the HNSW indexes. This ceiling is the loss of product "
           "quantization itself, not of the search settings, and it is exactly the loss that the training method "
           "of Tan et al. targets. The sweep also shows that our default nprobe of 32 is on the steep part of the "
           "curve: nprobe 128, the value in the paper’s code, gains 5.8 points of top-1 for 0.7 ms more.")

    # ------------------------------------------------------------------ 7.4
    R.section("Query Encoder Precision Baseline")
    R.para("With the index compressed, attention turns to the encoder. Table 7.4 gives the PyTorch baseline: model "
           "size, latency and peak memory in the device profiles, and retrieval accuracy at 100k passages with exact "
           "search (source: encoder_bench.jsonl, encoder_accuracy.json).", keep=True)
    R.table("PyTorch query encoder at three precisions.",
            ["Encoder", "Size", "Pi 4 GB", "Phone", "Peak RAM", "512 MB?", "Top-1", "Top-20", "Cosine"],
            [["FP32", "415 MB", "19.4 ms", "15.4 ms", "795 MB", "OOM", "83.7%", "97.7%", "1.000"],
             ["FP16", "208 MB", "53.0 ms", "39.1 ms", "582 MB", "OOM", "83.7%", "97.7%", "1.000"],
             ["INT8 (dynamic)", "173 MB", "14.4 ms", "8.3 ms", "647 MB", "OOM", "77.7%", "96.0%", "0.926"]],
            widths_mm=[24, 16, 18, 17, 19, 16, 17, 17, 16], align="lrrrrcrrr", size=9.5)
    R.figure(RF / "3_encoder_precision.png", "Model size, encode latency (Pi 4 profile) and top-1 accuracy (100k "
             "passages) of the PyTorch query encoder.", 160)
    R.para("FP16 keeps accuracy but is 2.7 times *slower* on a CPU, which lacks fast half-precision arithmetic: it "
           "saves memory, not time. INT8 is 1.3 to 1.9 times faster and 2.4 times smaller, but it loses 6.0 points "
           "of top-1 accuracy, which makes the query encoder the largest source of accuracy loss in the pipeline, "
           "larger than the INT8 index (0 points). None of the three fits the 512 MB device: even the INT8 encoder "
           "peaks at 647 MB, of which about 380 MB is the PyTorch runtime itself.")

    # ------------------------------------------------------------------ 7.5
    R.section("The INT8 Mixed-Precision Encoder")
    R.subsection("Comparison of Mapping Methods")
    R.para("Table 7.5 compares the INT8 variants over all 6,489 development questions (source: "
           "results/edge_int8/fidelity.json); Figure 7.6 shows the mean cosine similarity.", keep=True)
    R.table("Fidelity of the encoder variants to FP32.",
            ["Encoder", "Size", "Mean cos", "1st pct cos", "Min cos", "Same top-1", "Top-10 overlap"],
            [["PyTorch FP16 (known: −0 pts)", "208 MB", "1.000", "1.000", "1.000", "99.9%", "9.99"],
             ["PyTorch INT8 (known: −6.0 pts)", "173 MB", "0.926", "0.893", "0.860", "50.2%", "6.40"],
             ["ONNX FP32", "416 MB", "1.000", "1.000", "1.000", "100.0%", "10.00"],
             ["ONNX INT8 per-tensor", "105 MB", "0.943", "0.910", "0.888", "57.7%", "6.99"],
             ["ONNX INT8 per-channel", "105 MB", "0.953", "0.920", "0.893", "63.3%", "7.39"],
             ["ONNX INT8 static", "173 MB", "0.865", "0.822", "0.789", "28.7%", "4.55"],
             ["ONNX INT8-mixed1", "112 MB", "0.982", "0.965", "0.944", "75.1%", "8.32"],
             ["**ONNX INT8-mixed2 (ours)**", "**118.5 MB**", "**0.995**", "**0.992**", "**0.986**", "**85.3%**",
              "**8.96**"],
             ["ONNX INT8-mixed3", "125 MB", "0.996", "0.994", "0.990", "87.8%", "9.10"]],
            widths_mm=[48, 19, 17, 19, 17, 20, 20], align="lrrrrrr", size=9.5)
    R.figure(EF / "c_encoder_fidelity.png", "Mean cosine similarity of the INT8 encoders to the FP32 question "
             "vectors.", 150)
    R.para("Per-channel weight scales beat per-tensor scales (0.953 against 0.943), and both ONNX dynamic variants "
           "already beat the PyTorch baseline while being 40 per cent smaller. Static quantization is clearly the "
           "worst (0.865): its activation ranges, fixed in advance, cannot accommodate the extreme values described "
           "below, so it is dynamic, per-query scaling that suits this encoder. Even the best uniform INT8 variant "
           "remains far from FP32, which points to a localised cause.")

    R.subsection("Layer Sensitivity")
    R.para("The sensitivity scan (Figure 7.7, source: sensitivity.json) shows that the error is concentrated in two "
           "of the 72 weight matrices: the FFN output projections of layer 10 (cosine loss 22.2 × 10⁻³) "
           "and layer 9 (11.9 × 10⁻³). Together they account for 89 per cent of the sum of all "
           "single-layer losses (0.038). The third item, layer 2’s FFN output, is 15 times smaller, and every "
           "other matrix costs less than 0.3 × 10⁻³.", keep=True)
    R.figure(EF / "a_layer_sensitivity.png", "Cosine loss when only one layer is INT8: the ten most damaging of the "
             "72 weight matrices and the embedding group.", 150)

    R.subsection("Activation Outliers and the [SEP] Token")
    R.para("The activation analysis explains why (Figure 7.8, source: activation_outliers.json). At the input of the "
           "FFN output projection, the outlier ratio is between 4 and 6 in most layers but reaches 25 in layer 2, 13 "
           "in layer 8, 45 in layer 9 and 78 in layer 10, the same layers, in the same order, as the sensitivity "
           "ranking, although the two analyses were computed independently. At the other three sites the ratio never "
           "exceeds 9.4. In layer 10 the largest value is 143.7, which makes the dynamic INT8 step "
           "s = 143.7 / 127 ≈ 1.13, while 99.9 per cent of the values are below 1.85: almost all values are "
           "represented by about two of the 255 levels.", keep=True)
    R.figure(EF / "b_activation_outliers.png", "Outlier ratio (largest value divided by the 99.9th percentile) at the "
             "input of each layer’s FFN output projection.", 150)
    R.para("In layers 9 and 10 the largest value sits on the **[SEP] token** in 94 per cent of the questions (469 and "
           "470 of 500), with punctuation in most of the remainder; in layers 2 to 6 it is on [SEP] in every "
           "question. This agrees with Bondarenko et al. [@bondarenko], who traced the failure of 8-bit BERT "
           "quantization to structured outliers on the [SEP] token in the feed-forward blocks of later layers. Our "
           "result shows the same mechanism in a *retrieval* encoder and locates it precisely, which turns a general "
           "observation into a concrete recipe: keep exactly these two layers in FP32.")

    R.subsection("Choice of the Number of FP32 Layers")
    R.para("Keeping one layer in FP32 raises the mean cosine from 0.953 to 0.982; keeping two raises it to 0.995, "
           "and the worst question improves from 0.893 to 0.986. A third layer adds only 0.001 for another 6.8 MB, "
           "and the fourth item of the ranking is the embedding group, which would add 68 MB. INT8-mixed2 is "
           "therefore the chosen encoder: 118.5 MB, 3.5 times smaller than FP32, with 70 of its 72 weight matrices "
           "in INT8. Encoding all development questions takes 27.5 s against 58.0 s for ONNX FP32 on the host, about "
           "twice as fast.")

    # ------------------------------------------------------------------ 7.6
    R.section("Results on the Simulated Edge Devices")
    R.para("Table 7.6 gives the peak memory and median time per query of every pipeline in the Docker devices "
           "(source: results/edge_int8/docker_bench.jsonl).", keep=True)
    R.table("Complete pipelines at one million passages in the Docker devices (peak RAM, median time per query).",
            ["Pipeline", "IoT 512 MB / 1 core", "Pi 4 GB / 4 cores", "Phone 6 GB / 8 cores"],
            [["DPR baseline (FP32 + Flat FP32)", "OOM", "3,742 MB · 177.2 ms", "3,743 MB · 132.0 ms"],
             ["Quantized index (FP32 + QHNSW)", "OOM", "926 MB · 24.6 ms", "924 MB · 19.3 ms"],
             ["Old INT8 (PyTorch INT8 + QHNSW)", "OOM", "703 MB · 13.6 ms", "702 MB · 12.6 ms"],
             ["ONNX FP32 + QHNSW", "OOM", "741 MB · 16.0 ms", "740 MB · 13.9 ms"],
             ["**Ours (INT8-mixed2 + QHNSW)**", "**332 MB · 11.8 ms**", "**331 MB · 8.5 ms**",
              "**331 MB · 7.7 ms**"],
             ["Ours + PQ96 (exhaustive)", "397 MB · 34.6 ms", "395 MB · 35.9 ms", "397 MB · 38.0 ms"],
             ["Ours + HNSW INT8", "OOM", "1,297 MB · 8.2 ms", "1,298 MB · 6.7 ms"]],
            widths_mm=[58, 32, 35, 35], align="lccc", size=9.5)
    R.figure(EF / "d_docker_peak_ram.png", "Peak RAM of the complete pipelines at one million passages, with the "
             "512 MB device limit.", 145)
    R.para("**Only the pipelines with the INT8-mixed2 encoder and a compressed index run on the 512 MB device.** "
           "With the QHNSW index the proposed pipeline peaks at 331 MB, 65 per cent of the device memory, and answers "
           "a question in 11.8 ms on a single core. Every pipeline with a PyTorch encoder is killed, and so is the "
           "ONNX FP32 encoder, whose 416 MB of weights alone leave no room. Against the old INT8 pipeline on the same "
           "index, the proposed pipeline uses 53 per cent less RAM (331 against 703 MB) and is 1.6 times faster "
           "(8.5 against 13.6 ms on the 4-core profile); against the DPR baseline it uses 11 times less RAM and is 21 "
           "times faster.", keep=True)
    R.figure(EF / "e_docker_latency.png", "Median time per query (tokenise, encode and search) on the 4 GB / "
             "4-core profile.", 140)
    R.para("Table 7.7 isolates the encoders. ONNX Runtime with INT8-mixed2 peaks at 294 MB against 652 MB for "
           "PyTorch INT8, and is the only encoder that runs on the 512 MB device at all. The encoder, not the index, "
           "dominates the time per query in every compressed pipeline: 6.7 of the 8.5 ms on the 4-core profile.",
           keep=True)
    R.table("Encoders alone in the Docker devices (peak RAM, median encode time).",
            ["Encoder", "IoT 512 MB", "Pi 4 GB", "Phone 6 GB"],
            [["PyTorch FP32", "OOM", "798 MB · 23.0 ms", "798 MB · 17.0 ms"],
             ["PyTorch INT8", "OOM", "652 MB · 11.4 ms", "653 MB · 10.3 ms"],
             ["ONNX FP32", "OOM", "717 MB · 14.7 ms", "716 MB · 12.0 ms"],
             ["ONNX INT8 per-channel", "283 MB · 9.3 ms", "284 MB · 6.2 ms", "285 MB · 5.4 ms"],
             ["ONNX INT8-mixed2", "295 MB · 10.4 ms", "294 MB · 6.4 ms", "292 MB · 5.4 ms"]],
            widths_mm=[46, 38, 38, 38], align="lccc", size=9.5)
    R.para("Storage follows the same pattern (Table 7.8). The proposed pipeline needs 0.79 GB on the device, "
           "against 2.21 GB for the old INT8 pipeline (64 per cent less) and 5.4 GB for the DPR baseline; most of the "
           "saving comes from replacing the 1.91 GB PyTorch runtime with the 551 MB ONNX Runtime image.", keep=True)
    R.table("Storage needed on the device.",
            ["Pipeline", "Runtime image", "Encoder", "Index", "Total"],
            [["DPR baseline", "1,910 MB", "436 MB", "3,072 MB", "5.42 GB"],
             ["Quantized index", "1,910 MB", "436 MB", "118 MB", "2.46 GB"],
             ["Old INT8", "1,910 MB", "181 MB", "118 MB", "2.21 GB"],
             ["**Ours**", "**551 MB**", "**124 MB**", "**118 MB**", "**0.79 GB**"]],
            widths_mm=[42, 32, 26, 28, 26], align="lrrrr", size=9.5,
            source="Decimal megabytes (10⁶ bytes); the runtime image is the unpacked Docker image. Elsewhere, model sizes "
                   "are given in MiB, as in the result files (118.5 MiB = 124 MB).")

    # ------------------------------------------------------------------ 7.7
    R.section("Comparison of the Three Approaches")
    R.para("Table 7.9 brings the three approaches together, with the mapping and selection choices of each.",
           keep=True)
    R.table("DPR, the quantized-index method and the proposed pipeline at one million passages.",
            ["Aspect", "DPR [@dpr]", "Quantized index [@tan]", "Ours"],
            [["Encoder mapping", "None (FP32)", "None (FP32)", "INT8 per-channel, 2 of 72 layers FP32"],
             ["Index mapping", "None (Flat FP32)", "IVF + HNSW + PQ", "IVF + HNSW + PQ"],
             ["Token / target selection", "[CLS] vector; in-batch and BM25 negatives",
              "Top-k negatives from the quantized index", "Per-query scale over all tokens; [SEP]-outlier layers "
              "kept FP32"],
             ["Peak RAM", "3,742 MB", "926 MB", "331 MB"],
             ["Runs on 512 MB device", "No", "No", "Yes"],
             ["Time per query (4 cores)", "177 ms", "24.6 ms", "8.5 ms"],
             ["Storage", "5.4 GB", "2.5 GB", "0.79 GB"],
             ["Top-1 / 20 / 100 accuracy (1M)", "73.7 / 95.3 / 97.7%", "55.6 / 82.0 / 86.6%", "Not measured"],
             ["Top-1 / 20 / 100 accuracy (100k)", "83.7 / 97.7 / 98.9%", "73.2 / 90.6 / 92.7%",
              "72.3 / 90.1 / 92.1%"]],
            widths_mm=[34, 40, 42, 44], size=9.5)
    R.para("The memory, speed and storage columns are measured at one million passages. Accuracy is measured on "
           "the rebuilt 100k corpus (Section 5.8), where the vectors of all 100,000 passages exist; the 100k row "
           "uses the same index types as the 1M row (flat FP32 for DPR, QHNSW-PQ96 for the other two). Table 7.10 "
           "gives the accuracy of every encoder variant with exact search and with the QHNSW index.", keep=True)
    acc = [
        ("PyTorch FP32 (reference)", "83.66", "97.66", "98.88", "—", "73.17", "90.55", "92.66", "—"),
        ("PyTorch INT8 dynamic", "77.73", "96.02", "97.89", "199.0", "49.79", "72.92", "77.35", "1270.5"),
        ("ORT INT8 per-tensor", "79.61", "96.73", "98.29", "117.7", "55.94", "77.07", "81.01", "902.8"),
        ("ORT INT8 per-channel", "81.15", "96.95", "98.49", "57.7", "59.86", "80.64", "83.93", "649.9"),
        ("ORT INT8 static", "58.58", "89.78", "95.44", "1324.9", "31.93", "58.48", "66.33", "2447.2"),
        ("INT8-mixed1", "82.43", "97.38", "98.78", "22.3", "68.45", "87.47", "90.20", "181.7"),
        ("**INT8-mixed2 (ours)**", "**82.92**", "**97.58**", "**98.83**", "15.1", "**72.25**", "**90.09**",
         "**92.13**", "15.7"),
        ("INT8-mixed3", "83.14", "97.61", "98.81", "9.1", "72.23", "89.97", "92.11", "20.1"),
        ("INT8-mixed4", "83.03", "97.53", "98.88", "13.2", "72.54", "90.40", "92.42", "8.0"),
    ]
    R.table("Retrieval accuracy (%) of every encoder at 100k passages, 6,489 NQ development questions; χ² is "
            "McNemar’s statistic for top-1 against the FP32 encoder.",
            ["Encoder", "Exact @1", "@20", "@100", "χ²", "QHNSW @1", "@20", "@100", "χ²"],
            [list(r) for r in acc], widths_mm=[40, 16, 14, 14, 15, 17, 14, 14, 16], align="lrrrrrrrr", size=9)
    R.para("INT8-mixed2 loses 0.74 points of top-1 accuracy with exact search (82.92 against 83.66 per cent: 97 "
           "questions lost and 49 gained) and 0.92 points on the QHNSW index (72.25 against 73.17 per cent). Both "
           "losses meet the one-point criterion of Table 3.1. They are statistically significant (χ² of 15.1 and "
           "15.7, above 3.84), so the encoder is close to FP32 but not identical, and at top-20 and top-100 the "
           "difference shrinks to 0.1 to 0.5 points.")
    R.para("The most important result is how the index changes the cost of encoder error. With exact search, the "
           "PyTorch INT8 encoder loses 5.9 points; on the QHNSW index it loses 23.4 points (49.79 against 73.17 "
           "per cent), and the uniform ORT variants lose 13 to 17 points. A compressed index searches only a few of "
           "its IVF lists and compares PQ approximations, so a slightly displaced question vector can select the "
           "wrong lists and miss the answer completely. The ranking of the encoders follows their fidelity "
           "(Table 7.5) closely, from static calibration at the bottom to the mixed-precision variants at the top, "
           "which confirms cosine similarity as a useful proxy. Keeping two layers in FP32 removes almost all of the "
           "amplified loss: the INT8 encoder becomes usable with the compressed index only in its mixed-precision "
           "form. INT8-mixed3 and INT8-mixed4 are within 0.3 points of INT8-mixed2, so the choice of two FP32 "
           "layers made from fidelity alone (Section 7.5) is confirmed by accuracy.")

    # ------------------------------------------------------------------ 7.8
    R.section("Limitations and Threats to Validity")
    R.bullets([
        "**Latency is relative.** All runs used one x86 laptop. The device simulations limit memory and the number "
        "of cores, not core speed, instruction set or memory bandwidth, and the host has hybrid performance and "
        "efficiency cores. Times should be read as comparisons between rows, not as phone or Raspberry Pi timings. "
        "The Docker runs were made without the temperature control of the baseline drivers, with the CPU at about "
        "74 °C, so their absolute times are higher than the baseline’s (for example 23.0 against 19.4 ms "
        "for the PyTorch FP32 encoder on the 4-core profile), while the ordering is unchanged.",
        "**Stand-in indexes.** The one-million-passage indexes in the Docker runs are synthetic stand-ins of exactly "
        "the right type and size. Memory and storage are therefore exact, search time is approximate and accuracy "
        "is not measured on them.",
        "**Accuracy at 100k, not 1M.** Accuracy was measured on the rebuilt 100k corpus; the 1M corpus would need "
        "about 14 more hours of CPU embedding. Absolute accuracy falls as the corpus grows, so the 1M numbers of "
        "the pipeline would be lower than the 100k ones, as they are for the two reference approaches.",
        "**Index settings differ from the paper’s code.** Our QHNSW uses 32 HNSW links, PQ96 and nprobe 32; the "
        "released code of [@tan] uses 128 links, 4,096 lists, 128-byte codes and nprobe 128. Our numbers for the "
        "quantized index are therefore conservative: nprobe 128 alone adds 5.8 points of top-1 (Section 7.3).",
        "**The training method of [@tan] was not reproduced.** The quantized-index row reports its index with the "
        "released DPR encoder; the paper reports about 5 points more top-1 after its training.",
        "**Corpus and question set.** Our corpora have at most one million passages and use the NQ development set, "
        "so our accuracies are higher than the papers’ 21-million-passage test-set numbers and should be "
        "compared only with each other. Accuracies at 1k and 10k use smaller sets of evaluable questions (255 and "
        "2,572) than at 100k and 1M (6,489), so part of the drop with corpus size reflects different questions. In "
        "43 per cent of the questions the first three listed positives contain duplicate identifiers, so fewer "
        "distinct positives were planted than intended.",
        "**Answer matching.** Our tokeniser keeps only word characters, while DPR’s also keeps punctuation "
        "tokens, which may make answer@k slightly more lenient.",
        "**INT8 numerics depend on the platform.** Re-running PyTorch dynamic INT8 on the host gave question vectors "
        "with a mean cosine of 0.987 to the Kaggle INT8 vectors, while FP32 matched exactly. INT8 results may differ "
        "slightly on ARM processors with different kernels.",
    ])

    R.section("Lessons Learned")
    R.bullets([
        "**Check that the evaluation data can answer the questions.** The first corpus looked reasonable and gave "
        "51.8 per cent top-20; only labelled positives produced a meaningful benchmark (97.7 per cent).",
        "**Measure feasibility inside a hard limit.** File sizes suggested that the PyTorch INT8 encoder (173 MB) "
        "and the QHNSW index (118 MB) would fit 512 MB; the runtime’s own 380 MB made it fail.",
        "**Find where the error comes from before choosing a method.** Uniform INT8 variants differed by a few "
        "hundredths of cosine; one scan located the problem in two layers, and keeping them in FP32 gained more "
        "than every change of mapping method together.",
        "**Verify every conversion against the original.** The ONNX export check first failed because of the "
        "reference, not the export; a check that compares against an independent source (the Kaggle vectors) "
        "settles such doubts.",
        "**State what is not yet measured.** Reporting accuracy as pending until the corpus was rebuilt, with the "
        "bounds that were known, was more "
        "useful than an estimate presented as a result.",
    ])
