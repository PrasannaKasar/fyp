"""Chapter 1: Introduction."""

PENDING = "**[PENDING]**"


def build(R, root):
    R.chapter_heading("Introduction")

    R.section("Background and Context")
    R.para("Open-domain question answering (QA) asks a system to answer a factual question, such as “who got "
           "the first Nobel prize in physics”, using a large collection of documents rather than a single given "
           "paragraph. Practical systems work in two stages: a *retriever* first selects a handful of passages that "
           "are likely to contain the answer, and a *reader* or a language model then extracts or generates the "
           "answer from them. The retriever therefore decides what the rest of the system can ever see, and it must "
           "search millions of passages for every question.")
    R.para("For many years retrieval was performed with sparse, term-based methods such as TF-IDF and BM25 [@bm25]. "
           "Dense Passage Retrieval (DPR) [@dpr] showed that two BERT encoders [@bert], trained on question–passage "
           "pairs, can instead map every question and every passage to a 768-dimensional vector, and that a simple "
           "inner-product search over these vectors outperforms BM25 by 9 to 19 points of top-20 accuracy on "
           "standard QA benchmarks. Dense retrieval has since become the default first stage of QA and of "
           "retrieval-augmented generation.")
    R.para("Dense retrieval has a cost that sparse retrieval does not. Every passage is stored as 768 floating-point "
           "numbers, 3,072 bytes in FP32, and every question must be passed through a 110-million-parameter BERT "
           "encoder before the search can begin. For the 21 million Wikipedia passages used by DPR, the index alone "
           "is about 64 GB. Such a system belongs in a data centre. A growing class of applications, however, needs "
           "retrieval to run on the device itself: assistants that must work offline, systems whose documents may "
           "not leave the device for privacy reasons, and low-cost hardware in the field. These devices offer "
           "between a few hundred megabytes and a few gigabytes of RAM and a handful of CPU cores.")
    R.para("Quantization is the standard way to shrink a neural system: numbers stored in 32 bits are mapped to 16, "
           "8 or 4 bits, or whole vectors are mapped to short codes. Applied to the passage index, it is the subject "
           "of a recent paper by Tan et al. [@tan], which builds a quantized QHNSW index and proposes a training method "
           "that recovers the accuracy lost to quantization. This project starts from these two papers, DPR as the "
           "base paper and Tan et al. as the improved paper, and asks what it takes to run the *complete* retrieval "
           "pipeline on an edge device.")

    R.section("Problem Statement")
    R.para("Given a dense retrieval pipeline consisting of a BERT question encoder and an index over up to one "
           "million Wikipedia passages, the problem is to make the whole pipeline, encoder and index together, fit "
           "and run within the memory of an edge device as small as 512 MB, while losing as little retrieval "
           "accuracy as possible, and to measure honestly what each quantization step costs and buys in memory, "
           "storage, latency and accuracy.")

    R.section("Motivation")
    R.para("Our first measurements made the problem concrete. At one million passages the DPR pipeline, with an FP32 "
           "encoder and an exact FP32 index, peaks at 3.7 GB of RAM and is killed on a 512 MB device. Replacing the "
           "index with the quantized QHNSW index of Tan et al. reduces the index from 3,072 MB to 118 MB, but the "
           "pipeline still peaks at 926 MB, because the query encoder is still full-precision BERT. Quantizing the "
           "encoder with the simplest available method, PyTorch dynamic INT8, costs 6.0 points of top-1 accuracy, the "
           "largest single loss in the pipeline, and the PyTorch runtime alone occupies about 380 MB, so even the "
           "INT8 encoder does not fit 512 MB. Index quantization, the focus of the literature, had moved the "
           "bottleneck to the query side, which neither reference paper addresses.")

    R.section("Aim and Objectives")
    R.para("The aim of the project is to reproduce dense retrieval and its quantized-index extension, quantify "
           "their behaviour on emulated edge devices, and extend them with a quantized query encoder so that the "
           "complete pipeline runs on a 512 MB device. The specific objectives are:")
    R.bullets([
        "reproduce DPR retrieval on nested Wikipedia subsets of 1k, 10k, 100k and 1M passages and show how memory, "
        "latency and accuracy scale with corpus size;",
        "build and evaluate eight index variants covering the mapping methods used in practice (FP16, INT8 and INT4 "
        "scalar quantization, product quantization, HNSW graphs and the QHNSW index of [@tan]);",
        "emulate three classes of edge device and determine which configurations are feasible on each;",
        "characterise the accuracy–latency trade-off of the approximate indexes through search-parameter "
        "sweeps;",
        "design an INT8 query encoder that keeps close to FP32 quality, by identifying which layers and which "
        "tokens make INT8 fail;",
        "run the complete pipeline inside memory-capped Docker containers and compare it with the DPR and "
        "quantized-index baselines.",
    ], numbered=True)

    R.section("Scope of the Work")
    R.para("The work uses the publicly released DPR encoders trained on Natural Questions (NQ) [@nq] and does not "
           "retrain them. Corpora are subsets of the DPR Wikipedia passage collection of at most one million "
           "passages, and evaluation uses the 6,489 questions of the NQ development set with their labelled positive "
           "passages. Edge devices are emulated on a laptop by limiting memory and CPU cores; no physical phone or "
           "single-board computer was used, so latencies are relative comparisons. The training method of [@tan] is "
           "described and its index is reproduced, but its training was not re-run within the time and GPU budget "
           "of the project. Retrieval accuracy of the proposed encoder is measured on the rebuilt 100,000-passage "
           "corpus; at one million passages only memory, storage and latency are measured (Section 7.7).")

    R.section("Contributions")
    R.bullets([
        "**A measured scaling and feasibility study** of DPR retrieval from one thousand to one million passages, "
        "covering eight index types on three emulated devices, with every number traceable to a results file.",
        "**An INT8 mixed-precision query encoder** on ONNX Runtime (118.5 MB) whose question vectors keep a mean "
        "cosine similarity of 0.995 to FP32, compared with 0.926 for the PyTorch INT8 baseline.",
        "**A layer- and token-level explanation of the INT8 error:** two of 72 weight matrices cause 89 per cent of "
        "it, because a single token, [SEP], produces activations up to 78 times the 99.9th percentile in those "
        "layers. This agrees with earlier observations on BERT [@bondarenko] and is shown here for a retrieval encoder.",
        "**A reproducible Docker edge simulation** in which the proposed pipeline is the only configuration tested "
        "that runs within 512 MB, peaking at 331 MB with one million passages.",
    ])

    R.section("Summary of Results")
    R.para("Table 1.1 summarises the three approaches compared in this report at one million passages. All three "
           "were measured in the same Docker edge containers; the accuracy of the DPR and quantized-index rows comes "
           "from our evaluation on the NQ development set (Chapter 7).", keep=True)
    R.table("Headline comparison at one million passages (latency on the 4 GB / 4-core profile).",
            ["Measure", "DPR baseline", "Quantized index", "Ours"],
            [["Query encoder", "FP32 BERT", "FP32 BERT", "INT8 mixed precision"],
             ["Index", "Flat FP32", "QHNSW-PQ96", "QHNSW-PQ96"],
             ["Peak RAM", "3,742 MB", "926 MB", "331 MB"],
             ["Runs on 512 MB device", "No (OOM)", "No (OOM)", "Yes"],
             ["Time per query", "177 ms", "24.6 ms", "8.5 ms"],
             ["Storage (runtime + model + index)", "5.4 GB", "2.5 GB", "0.79 GB"],
             ["Top-1 / top-20 accuracy", "73.7% / 95.3%", "55.6% / 82.0%", "Not measured at 1M"],
             ["Top-1 / top-20 at 100k (same index type)", "83.7% / 97.7%", "73.2% / 90.6%", "72.3% / 90.1%"]],
            widths_mm=[52, 36, 36, 36])

    R.section("Organisation of the Report")
    R.para("Chapter 2 reviews the background and literature on dense retrieval, vector compression and transformer "
           "quantization and identifies the gaps this work addresses. Chapter 3 states the proposed solution and the "
           "system architecture. Chapter 4 describes the reproduction of DPR and the index quantization study, "
           "Chapter 5 the design of the INT8 mixed-precision encoder, and Chapter 6 the Docker edge simulation, the "
           "technology stack and the experimental setup. Chapter 7 presents and discusses all results, including "
           "limitations and threats to validity, and Chapter 8 summarises the conclusions and future work. "
           "Appendix I lists the commands that reproduce every result and Appendix II the detailed result tables.")
