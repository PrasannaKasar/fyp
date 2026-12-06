"""Chapter 2: Literature Review."""


from omml import omath, v, t, b, sub, sup, subsup, frac, d, nary, rad, hat  # noqa: E402

def build(R, root):
    F = root / "report" / "figures"
    R.chapter_heading("Literature Review")
    R.para("This chapter first explains the concepts the rest of the report relies on: dense retrieval, the parts "
           "of BERT that matter for quantization, the mathematics of quantization and the index structures used for "
           "vector search. It then reviews the two papers this project builds on, surveys related work in three "
           "groups, and closes with the gaps that motivate our work.")

    R.section("Background Concepts")
    R.subsection("Dense Retrieval")
    R.para("A dense retriever maps a question q and a passage p to vectors with two encoders E_{Q} and E_{P} and scores "
           "their relevance by the inner product of the vectors [@dpr]:", keep=True)
    R.equation(omath(t("sim"), d([v("q"), t(", "), v("p")]), t(" = "), sub(v("E"), v("Q")), d(v("q")), t(" · "), sub(v("E"), v("P")), d(v("p"))))
    R.para("Passages are encoded once, offline, and stored in an index. At query time only the question is encoded, "
           "and the k passages with the largest inner product are returned. This is maximum inner product search "
           "(MIPS). The encoders are trained so that a question scores its positive passage p^{+} above a set of "
           "negative passages p^{−}_{1} … p^{−}_{n}, by minimising the negative log-likelihood of the "
           "positive:", keep=True)
    R.equation(omath(v("L"), t(" = −log "), d(frac(sup(v("e"), [t("sim"), d([v("q"), t(","), sup(v("p"), t("+"))])]), [sup(v("e"), [t("sim"), d([v("q"), t(","), sup(v("p"), t("+"))])]), t(" + "), nary("∑", v("j"), "", sup(v("e"), [t("sim"), d([v("q"), t(","), subsup(v("p"), v("j"), t("−"))])]))]), "[", "]")))
    R.para("Which negatives the loss sees is a design choice of its own, a kind of *target selection*: DPR uses the "
           "other passages of the same training batch plus one BM25 hard negative, while later work selects "
           "negatives from an index built over the model’s own embeddings [@ance, @tan].")

    R.subsection("BERT and Its Tokens")
    R.para("Both DPR encoders are BERT-base models [@bert]: a stack of 12 transformer blocks [@transformer] with "
           "hidden size 768. Each block has a multi-head self-attention sub-layer, with query, key, value and output "
           "projections, and a feed-forward network (FFN) that expands the 768-dimensional state to 3,072 dimensions, "
           "applies the GELU activation and projects it back to 768. Each block therefore contains six weight "
           "matrices, 72 in the whole encoder, and these matrices hold almost all of its 110 million parameters.")
    R.para("BERT adds special tokens to every input. A **[CLS]** token is placed at the start and a **[SEP]** token "
           "at the end of each text segment. DPR uses the final hidden state of the [CLS] token as the vector of the "
           "whole question or passage; this choice of a single token to represent a text is DPR’s *token "
           "selection*. A passage is encoded as “title [SEP] text”, truncated to 256 tokens, and a "
           "question to 64 tokens in our setup. The [SEP] token, which carries no meaning of its own, plays an "
           "important role in Chapter 5, because it is where BERT concentrates extreme activation values [@bondarenko].")

    R.subsection("Quantization Fundamentals")
    R.para("Quantization maps a real value x to an integer code q with a scale s (the step size) and a zero-point z, "
           "and reconstructs an approximation x̂ from it [@jacob, @nagel]:", keep=True)
    R.equation(omath(v("q"), t(" = clamp"), d([t("round"), d(frac(v("x"), v("s"))), t(" + "), v("z"), t(", "), sub(v("q"), t("min")), t(", "), sub(v("q"), t("max"))]), t(",      "), hat(v("x")), t(" = "), v("s"), t(" · "), d([v("q"), t(" − "), v("z")])))
    R.para("For signed 8-bit integers q lies in [−128, 127]. *Symmetric* quantization fixes z = 0 and chooses "
           "the scale from the largest magnitude that must be represented:", keep=True)
    R.equation(omath(v("s"), t(" = "), frac([t("max "), d(v("x"), "|", "|")], t("127"))))
    R.para("Every value is then rounded to the nearest of 255 levels spaced s apart, so the rounding error of any "
           "value is at most s/2. The quality of the mapping depends entirely on how s is chosen, and several "
           "*mapping methods* differ only in that choice:")
    R.bullets([
        "**Granularity.** A *per-tensor* scale uses one s for a whole weight matrix; a *per-channel* scale uses one "
        "s for each output channel (row) of the matrix, so a row with small weights is not forced onto the coarse "
        "grid of a row with large ones.",
        "**Static versus dynamic activation scales.** Weights are known in advance, but activations depend on the "
        "input. *Static* quantization fixes activation scales beforehand from a calibration set; *dynamic* "
        "quantization computes them at run time from the actual values of each input.",
        "**Mixed precision.** Layers that are too sensitive to be quantized are kept in a higher precision such as "
        "FP16 or FP32, at the cost of some memory.",
        "**Post-training versus quantization-aware training.** Post-training quantization (PTQ) converts a "
        "trained model directly; quantization-aware training (QAT) simulates quantization during training so the "
        "weights adapt to it.",
    ])
    R.para("A single extreme value is the classic failure of this scheme: if one activation is a hundred times "
           "larger than the rest, s becomes a hundred times coarser and nearly all other values collapse into a few "
           "levels. Section 2.4.3 reviews how this has been observed in transformers.")

    R.subsection("Vector Search and Index Mapping Methods")
    R.para("An index decides how passage vectors are stored and searched. Two families of mapping methods are used, "
           "and the indexes studied in this project combine them:")
    R.bullets([
        "**Flat (exact) search** stores every vector in full and compares the query with all of them. It is exact "
        "but its cost grows linearly with the corpus.",
        "**Scalar quantization (SQ)** stores every dimension as FP16, INT8 or INT4 using per-dimension minimum and "
        "maximum values, giving 2×, 4× or 8× compression with exact (exhaustive) search.",
        "**Product quantization (PQ)** [@pq] splits a vector into M sub-vectors and replaces each with the index of "
        "its nearest centroid in a codebook of K learned centroids. With M = 96 and K = 256 a 768-dimensional vector "
        "becomes 96 bytes, a 32× compression. Distances are computed from look-up tables without decoding "
        "(asymmetric distance computation).",
        "**Inverted file (IVF)** clusters the vectors into nlist lists with k-means; a query visits only the nprobe "
        "lists whose centroids are closest, which reduces the work but not the memory.",
        "**HNSW** [@hnsw] links each vector to M near neighbours in a layered graph; a query walks the graph "
        "greedily, keeping a candidate list of size efSearch, which gives sub-millisecond search at the cost of "
        "storing the graph.",
    ])
    R.para("The QHNSW index of [@tan] combines all three ideas: IVF lists that hold PQ codes, with an HNSW graph over "
           "the IVF centroids to find the nprobe lists quickly. Figure 2.1 shows its search path.", keep=True)
    R.figure(F / "d2_qhnsw.png", "Search in a QHNSW index: HNSW finds the closest IVF lists, whose product-quantized "
             "codes are then scanned.", 150)

    R.section("Base Paper: Dense Passage Retrieval")
    R.para("Karpukhin et al. [@dpr] introduced DPR to replace sparse retrieval in open-domain QA. Two independent "
           "BERT-base encoders map questions and passages to 768-dimensional [CLS] vectors (Figure 2.2). The "
           "encoders are trained on question–passage pairs with in-batch negatives: for a batch of B questions, "
           "the positive passages of the other B − 1 questions serve as negatives, so B² scores are computed "
           "with one matrix product. One BM25 hard negative per question is added. Wikipedia is split into "
           "21,015,324 passages of 100 words, each prefixed by its article title.", keep=True)
    R.figure(F / "d1_dpr_dual_encoder.png", "The DPR dual encoder: questions and passages are encoded separately "
             "and compared by inner product.", 150, source="(after Karpukhin et al. [@dpr])")
    R.para("On Natural Questions, DPR reached 78.4 per cent top-20 and 85.4 per cent top-100 retrieval accuracy on "
           "the test set, 9 to 19 points above BM25 across datasets. For search it used FAISS [@faiss_gpu] with an "
           "exact flat index and an HNSW index over FP32 vectors. **No quantization is used anywhere in DPR**: every "
           "weight, activation and passage vector is a 32-bit float, and its index for the full corpus is about "
           "64 GB. This makes it the accuracy reference for our work and, at the same time, the clearest example of "
           "why dense retrieval does not fit edge devices.")

    R.section("Improved Paper: Gradient Optimisation of Target Embeddings for Quantized Indexes")
    R.para("Tan et al. [@tan] (AAAI-26) start from the observation that a quantized index makes retrieval fast and "
           "small but less accurate, because the encoders were trained for exact search. Their system stores the "
           "passages in a QHNSW index and trains the dual encoder so that it performs well *on that quantized index* "
           "(Figure 2.3). Three components make this practical:", keep=True)
    R.bullets([
        "**Direct gradient updates to cached target embeddings.** Instead of re-encoding the corpus after every "
        "update of the passage encoder, the passage embeddings are kept in a memory buffer, initialised by a "
        "pre-trained encoder, and updated directly by back-propagation.",
        "**Similarity-based large-scale negative sampling.** For each question the top-k most similar passages are "
        "retrieved through the quantized index, together with the top-k results of the other questions in the "
        "batch, and used as negatives. This target selection exposes training to exactly the near-misses that "
        "quantization causes and approximates the softmax over the whole corpus.",
        "**Periodic index rebuilding.** The QHNSW index is rebuilt from the updated embeddings at a fixed interval, "
        "every 800 steps in the released configuration.",
    ])
    R.figure(F / "d3_paper2_training.png", "Training loop of the quantized-index method: negatives are selected "
             "through the QHNSW index and gradients update the cached passage embeddings.", 150,
             source="(after Tan et al. [@tan])")
    R.para("The paper reports that the QHNSW index is more than 25 times smaller than a flat index and that the "
           "method improves top-1 recall on the QHNSW index by about 5 points on Natural Questions, with gains on "
           "TriviaQA and MS MARCO. The released code fixes the index configuration: an IVF index with 4,096 lists, "
           "an HNSW coarse quantizer with 128 links per node (efConstruction 200, efSearch 128) and PQ with 128 "
           "sub-quantizers of 8 bits (128 bytes per vector), searched with nprobe 128. Training runs on GPUs in "
           "bfloat16 with the full 21-million-passage embedding cache. The method quantizes only the *index*; the "
           "question encoder remains a full-precision BERT.")

    R.section("Survey of Related Work")
    R.subsection("Dense Retrievers and Negative Selection")
    R.para("**ANCE** (Xiong et al. [@ance]) observed that in-batch negatives are too easy and selected hard negatives "
           "from an approximate nearest-neighbour index built over the model’s own, periodically refreshed, "
           "corpus embeddings. Tan et al. apply the same idea to a quantized index. *Relevance:* negative selection "
           "through an index is the training-side counterpart of the index quantization studied here.")
    R.para("**RocketQA** (Qu et al. [@rocketqa]) introduced cross-batch negatives, which share negatives across GPUs, "
           "denoised hard negatives using a cross-encoder, and data augmentation. *Relevance:* the cross-batch "
           "top-k negatives of Tan et al. follow this line.")
    R.para("**ColBERT** (Khattab and Zaharia [@colbert]) keeps one vector per token and scores a passage by a "
           "late interaction between all question and passage token vectors. It is more accurate than single-vector "
           "retrieval but stores tens of vectors per passage. *Relevance:* it is the opposite end of the "
           "memory–accuracy spectrum from the single [CLS] vector used here.")

    R.subsection("Vector Compression and Approximate Search")
    R.para("**Product quantization** (Jégou et al. [@pq]) decomposes the vector space into a Cartesian product "
           "of low-dimensional subspaces, quantizes each separately and estimates distances with asymmetric distance "
           "computation; combined with an inverted file it enabled billion-scale search. *Relevance:* PQ is the "
           "compression inside the QHNSW index. **Optimized PQ** (Ge et al. [@opq]) learns a rotation that balances "
           "the variance across subspaces and reduces the quantization distortion. *Relevance:* a cheap way to "
           "recover PQ accuracy that we list as future work.")
    R.para("**HNSW** (Malkov and Yashunin [@hnsw]) builds a hierarchy of proximity graphs with logarithmic search "
           "complexity and is among the fastest approximate search methods in practice. *Relevance:* used both as a "
           "stand-alone index and as the coarse quantizer of QHNSW. **FAISS** (Johnson et al. [@faiss_gpu]; Douze et "
           "al. [@faiss_lib]) provides efficient implementations of all these structures on CPU and GPU through a "
           "composable “index factory”. *Relevance:* every index in this project is a FAISS index. "
           "**ScaNN** (Guo et al. [@scann]) introduced anisotropic vector quantization, which penalises the error "
           "component parallel to the data point more heavily because it matters most for inner products. "
           "*Relevance:* shows that the quantization objective should match the inner-product search used by DPR.")
    R.para("**JPQ** (Zhan et al. [@jpq]) trains the query encoder and the PQ centroids jointly with a ranking-oriented "
           "loss, so the compressed index is optimised for retrieval rather than for reconstruction. **RepCONC** "
           "(Zhan et al. [@repconc]) learns discrete passage representations through constrained clustering. "
           "*Relevance:* both make the *index* quantization-aware, as Tan et al. do; none of them quantizes the "
           "query encoder. **BPR** (Yamada et al. [@bpr]) learns binary hash codes on top of DPR, shrinking the "
           "Wikipedia index from about 65 GB to 2 GB and re-ranking candidates with the continuous question vector. "
           "*Relevance:* the most aggressive index compression for DPR, again leaving the encoder untouched.")

    R.subsection("Quantization and Compression of Transformers")
    R.para("**Integer-arithmetic-only inference** (Jacob et al. [@jacob]) defined the affine quantization scheme of "
           "Section 2.1.3 and the training procedure that simulates it, and became the basis of mobile inference "
           "frameworks. The **white paper** of Nagel et al. [@nagel] summarises current practice: per-channel weight "
           "quantization, the choice between static and dynamic activation ranges, and when post-training "
           "quantization suffices. *Relevance:* these define the mapping methods compared in Chapter 5.")
    R.para("**Q8BERT** (Zafrir et al. [@q8bert]) applied 8-bit quantization-aware training to BERT during "
           "fine-tuning and reported accuracy close to FP32 on GLUE and SQuAD. **I-BERT** (Kim et al. [@ibert]) went "
           "further and approximated GELU, softmax and LayerNorm with integer arithmetic so that the whole model "
           "runs without floating point. *Relevance:* both require training or re-implementation of the model; this "
           "project uses post-training quantization of an existing retriever.")
    R.para("**BERT busters** (Kovaleva et al. [@busters]) found a small number of outlier dimensions in BERT’s "
           "LayerNorm outputs whose removal destroys the model’s performance. **Bondarenko et al.** "
           "[@bondarenko] showed that standard 8-bit post-training quantization of BERT’s activations fails "
           "because the activations around the feed-forward blocks of the later layers contain a few very large "
           "outliers, strongly associated with the [SEP] token. They proposed per-embedding-group quantization, "
           "mixed precision for the problematic activations and quantization-aware training. *Relevance:* this is "
           "the mechanism we observe in the DPR question encoder (Section 7.5); our contribution is to locate it in a "
           "retrieval encoder, at layers 9 and 10, and to use it to choose which layers stay in FP32.")
    R.para("**LLM.int8()** (Dettmers et al. [@llmint8]) found emergent outlier features in large language models and "
           "kept those feature dimensions in 16-bit while multiplying the rest in INT8. **SmoothQuant** (Xiao et al. "
           "[@smoothquant]) moves the difficulty of quantizing activation outliers into the weights with a "
           "per-channel scaling, enabling 8-bit weights and activations. *Relevance:* both are outlier-aware mapping "
           "methods; a SmoothQuant-style rescaling is a candidate for removing the remaining FP32 layers.")
    R.para("**Distillation** produces smaller encoders instead of lower-precision ones. **DistilBERT** (Sanh et al. "
           "[@distilbert]) halves the number of layers, giving a model 40 per cent smaller and 60 per cent faster that "
           "keeps 97 per cent of BERT’s language-understanding performance. **TinyBERT** (Jiao et al. "
           "[@tinybert]) distils attention and hidden states in two stages into a 4-layer model 7.5 times smaller "
           "and 9.4 times faster, and **MobileBERT** (Sun et al. [@mobilebert]) uses bottleneck layers to obtain a "
           "model 4.3 times smaller and 5.5 times faster than BERT-base. *Relevance:* distillation is complementary "
           "to quantization but requires training, which the encoder of a released retriever does not allow without "
           "its training pipeline.")

    R.subsection("Datasets and Tooling")
    R.para("**Natural Questions** (Kwiatkowski et al. [@nq]) consists of real anonymised Google search queries "
           "annotated with answers from Wikipedia; DPR’s open-domain version provides questions and short "
           "answers. **Tevatron** (Gao et al. [@tevatron]) packages the NQ training and development sets with labelled "
           "positive and negative passage identifiers in DPR’s Wikipedia numbering, which we use to build "
           "corpora that contain the correct passages. **ONNX Runtime** [@onnxrt] is a cross-platform inference engine "
           "for models in the ONNX format, with INT8 quantization tools and small native builds for mobile "
           "devices, and **Docker** [@docker] provides process isolation and resource limits through Linux control "
           "groups, which we use to emulate edge devices.")

    R.section("Comparative Summary")
    R.para("Table 2.1 summarises what each line of work compresses and what it leaves at full size.", keep=True)
    R.table("What related work compresses, and what it leaves at full precision.",
            ["Work", "Compresses", "Leaves full size", "Needs training"],
            [["DPR [@dpr]", "Nothing", "Encoder and index", "–"],
             ["Tan et al. [@tan]", "Index (QHNSW, PQ)", "Query encoder", "Yes, GPUs"],
             ["JPQ / RepCONC [@jpq, @repconc]", "Index (PQ codes)", "Query encoder", "Yes"],
             ["BPR [@bpr]", "Index (binary codes)", "Query encoder", "Yes"],
             ["PQ / OPQ / HNSW / ScaNN", "Index", "Model (not addressed)", "No"],
             ["Q8BERT / I-BERT", "Encoder (INT8)", "–", "Yes"],
             ["Bondarenko et al. [@bondarenko]", "Encoder (W8A8 + mixed)", "Outlier activations", "Optional"],
             ["LLM.int8() / SmoothQuant", "LLM weights and activations", "Outlier features", "No"],
             ["Distil- / Tiny- / MobileBERT", "Encoder depth or width", "–", "Yes (distillation)"],
             ["**This work**", "Encoder (INT8 mixed) + index", "2 of 72 layers", "No"]],
            widths_mm=[48, 42, 40, 30])

    R.section("Literature Gaps")
    R.para("The survey leaves four gaps that this project addresses:")
    R.bullets([
        "**The query encoder is ignored by quantized-index work.** DPR, Tan et al., JPQ, RepCONC and BPR all keep a "
        "full-precision BERT on the query side. Once the index is compressed, that encoder dominates memory, so "
        "none of these systems fits a 512 MB device.",
        "**Encoder quantization studies do not target retrieval.** Transformer quantization is evaluated on "
        "classification and reading-comprehension benchmarks. Which layers and tokens of a *retrieval* encoder "
        "break under INT8, and what that costs in retrieval quality, is not reported.",
        "**Feasibility on real memory budgets is not measured end to end.** Papers report index sizes and "
        "latencies, not whether the whole pipeline, including the runtime that executes the encoder, runs within a "
        "fixed device memory limit.",
        "**Mapping and selection choices are rarely compared under one setup.** Per-tensor, per-channel, static "
        "and dynamic mappings, and index-side versus encoder-side quantization, are evaluated in different papers "
        "on different data.",
    ], numbered=True)
