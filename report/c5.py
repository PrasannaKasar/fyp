"""Chapter 5: Methodology II, the INT8 mixed-precision query encoder."""


from omml import omath, v, t, b, sub, sup, subsup, frac, d, nary, rad, hat  # noqa: E402

def build(R, root):
    F = root / "report" / "figures"
    R.chapter_heading("Methodology II: The INT8 Mixed-Precision Query Encoder")
    R.para("This chapter describes how the DPR question encoder was moved to ONNX Runtime, which INT8 mappings were "
           "compared, how the layers and tokens responsible for the INT8 error were identified, and how the "
           "mixed-precision encoder was built. Figure 5.1 summarises the workflow; the code is in the edge/ folder "
           "of the repository.", keep=True)
    R.figure(F / "d6_int8_workflow.png", "Workflow for building and evaluating the INT8 mixed-precision encoder.",
             155)

    R.section("Exporting the Encoder to ONNX")
    R.para("The PyTorch DPR question encoder was wrapped in a module that takes the three BERT inputs (token "
           "identifiers, attention mask and token types) and returns only the 768-dimensional question vector, the "
           "final [CLS] state. It was exported with ONNX opset 17 and dynamic batch and sequence dimensions, so one "
           "file serves any question length. The tokenizer was saved as a stand-alone tokenizer.json file that the "
           "light `tokenizers` library reads, so the device needs neither PyTorch nor the Transformers library. "
           "The exported FP32 model is 415.7 MB.")
    R.subsection("Verification")
    R.para("An export is only useful if it computes the same function. On 64 real development questions the ONNX "
           "model matched PyTorch with a minimum cosine similarity of 1.000000 and a largest absolute difference of "
           "1.9 × 10⁻⁶. The first verification run, however, reported a minimum cosine of only 0.9465. "
           "Investigation showed that the ONNX file was correct and the *reference* was wrong: the reference vectors "
           "had been computed from the in-memory PyTorch model *after* the export call, and the exporter leaves that "
           "model in a modified state. Computing the reference before exporting fixed the check. As a second, "
           "independent check, 512 questions encoded locally in FP32 matched the vectors produced on Kaggle for the "
           "baseline study with cosine 1.00000, confirming that the model loads identically under the newer "
           "library versions (only the unused pooler weights are reported as unexpected).")

    R.section("INT8 Mapping Methods Compared")
    R.para("All variants map values to signed 8-bit integers with the symmetric mapping of Equations 2.3 and 2.4, "
           "with z = 0 and q = round(x / s), and differ in how the scale s is chosen (Table 5.1). Before quantization the graph "
           "was passed through ONNX Runtime’s pre-processing (shape inference and graph optimisation); its "
           "optional symbolic shape inference failed on this graph and was skipped.", keep=True)
    R.table("INT8 variants of the question encoder.",
            ["Variant", "Weight scale", "Activation scale", "Kept in FP32"],
            [["PyTorch INT8 (baseline)", "per tensor", "dynamic, per query", "embeddings"],
             ["int8_dyn", "per tensor", "dynamic, per query", "–"],
             ["int8_dyn_pc", "per output channel", "dynamic, per query", "–"],
             ["int8_static", "per output channel", "static, calibrated (MinMax)", "embeddings"],
             ["int8_mixed1/2/3", "per output channel", "dynamic, per query", "top 1/2/3 sensitive layers"]],
            widths_mm=[42, 34, 46, 38])
    R.para("For the static variant, activation ranges were calibrated on 512 questions sampled from the NQ *test* "
           "set, a different split from the development questions used for evaluation, and only the matrix "
           "multiplications were quantized. The ONNX Runtime dynamic variants also quantize the word-embedding table, "
           "which PyTorch dynamic quantization leaves in FP32; this is why they are 105 MB instead of 173 MB.")

    R.section("Measuring Fidelity Without the Passage Corpus")
    R.para("True retrieval accuracy requires the passage vectors and texts of the evaluation corpus, which were not "
           "available on the machine used for this part of the work (Section 7.7). The encoders were therefore "
           "compared by how closely their question vectors reproduce the FP32 vectors, over all 6,489 development "
           "questions:", keep=True)
    R.equation(omath(t("cos"), d([hat(v("q")), t(", "), v("q")]), t(" = "), frac([hat(v("q")), t(" · "), v("q")], [d(hat(v("q")), "‖", "‖"), t(" "), d(v("q"), "‖", "‖")])))
    R.para("where q is the FP32 vector and q̂ the quantized one. Two ranking measures complement it: whether the "
           "quantized vector retrieves the same top-1 passage as the FP32 vector, and how many of the FP32 top-10 "
           "passages it shares, both over a pool of 2,000 real DPR passage vectors kept from the embedding smoke test. "
           "Because these passages are mostly unrelated to the questions, their scores are close together, which "
           "makes this ranking test stricter than real retrieval. The measures are anchored by the two PyTorch "
           "encoders whose real accuracy is known from the baseline: FP16, which lost no accuracy, and INT8, which "
           "lost 6.0 points of top-1.")

    R.section("Layer Sensitivity Analysis")
    R.para("To find which parts of the encoder cannot be represented in INT8, each weight matrix was quantized on "
           "its own while everything else stayed in FP32:", keep=True)
    R.bullets([
        "list the 72 weight matrix multiplications of the encoder (query, key, value and attention output, FFN "
        "input and FFN output, for each of the 12 layers), plus the embedding look-ups as one group;",
        "for each item, build a model in which only that item is quantized (dynamic, per-channel INT8);",
        "encode 400 NQ test questions and compute the cosine loss against the FP32 model (Equation 5.2),",
        "rank the items by their loss.",
    ], numbered=True)
    R.equation(omath(t("loss"), d(v("ℓ")), t(" = 1 − "), frac(t("1"), d(v("Q"), "|", "|")), nary("∑", [v("q"), t(" ∈ "), v("Q")], "", [t("cos"), d([sub(hat(v("q")), v("ℓ")), t(", "), v("q")])])))
    R.para("where ℓ is the item being quantized, Q the set of test questions, q the FP32 vector of a question and "
           "q̂_{ℓ} its vector with only item ℓ in INT8. Using test rather than development questions keeps the later "
           "evaluation honest: the choice of FP32 "
           "layers is not tuned on the questions it is evaluated on.", indent=False)

    R.section("Activation Outlier and Token Analysis")
    R.para("Dynamic INT8 picks each activation scale from all values of the current input, s = max|x| / 127, so a "
           "single extreme value coarsens the grid for every other value (Figure 5.2). To find such values, the "
           "inputs of four matrix multiplications in every layer (attention query, attention output, FFN input and "
           "FFN output) were recorded for 500 NQ test questions with the FP32 PyTorch model, and for each input the "
           "outlier ratio was computed:", keep=True)
    R.equation(omath(t("outlier ratio = "), frac([t("max "), d(v("x"), "|", "|")], [sub(v("P"), t("99.9")), d(d(v("x"), "|", "|"))])))
    R.figure(F / "d8_int8_outlier_mapping.png", "Why one outlier breaks INT8: the scale is set by the largest value, "
             "so the remaining values share only a few levels (schematic).", 150)
    R.para("A ratio near 1 to 5 is harmless; a ratio of 50 means that 99.9 per cent of the values occupy only about a "
           "fiftieth of the INT8 range. For the FFN-output input of every layer we also recorded which token held "
           "the largest value in each question, grouped as [CLS], [SEP], punctuation or word. This token-level view "
           "is the *token selection* aspect of the encoder: dynamic quantization selects the scale from the tokens "
           "of each query, so the token that carries the largest value decides the precision of all the others.")

    R.section("Building the Mixed-Precision Encoder")
    R.para("The mixed-precision encoders int8_mixedK apply dynamic per-channel INT8 to every weight matrix except "
           "the K most damaging items of the sensitivity ranking, which stay in FP32. Each FFN matrix kept in FP32 "
           "adds about 6.7 MB to the model. K = 1, 2, 3 and 4 were built; K = 2 was selected as the best trade-off "
           "(Section 7.5) and is called **INT8-mixed2** in the rest of the report.")

    R.section("Accuracy Evaluation Protocol")
    R.para("Fidelity measures how close the encoder stays to FP32; the final criterion is retrieval accuracy. The "
           "question vectors of every variant are saved, and an evaluation script scores them with exactly the "
           "procedure of the baseline (exact search and the QHNSW index on the 100k corpus), "
           "reporting answer@1, 5, 20 and 100. For each encoder it also counts the questions that FP32 answers and "
           "the encoder misses (b) and the reverse (c), and applies McNemar’s test for paired outcomes:",
           keep=True)
    R.equation(omath(sup(v("χ"), t("2")), t(" = "), frac(sup(d([d([v("b"), t(" − "), v("c")], "|", "|"), t(" − 1")]), t("2")), [v("b"), t(" + "), v("c")])))
    R.para("A value above 3.84 indicates a difference that is significant at the 5 per cent level.")
    R.para("The passage data of the baseline was not in the repository, so the 100k corpus was rebuilt: the same "
           "subset script with the same seeds was run on the 4.5 GB DPR passage file, giving identical subset sizes "
           "and 6,489 evaluable questions, and the 100,000 passages were re-embedded with the FP32 DPR context "
           "encoder on the CPU (about 2.5 hours at 11 to 20 passages per second). The rebuild is checked by "
           "reproducing the baseline: the FP32 encoder scores 83.66 per cent top-1 with exact search (baseline "
           "83.65), the PyTorch INT8 encoder 77.73 (77.72) and the FP32 encoder on the QHNSW index 73.17 (73.1).")
