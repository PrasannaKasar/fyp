"""Appendices (Roman numerals, before the references as the guidelines require) and references (IEEE)."""
import json

REFS = {
    "dpr": 'V. Karpukhin, B. Oğuz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen and W.-t. Yih, “Dense passage '
           'retrieval for open-domain question answering,” in *Proc. Conf. Empirical Methods in Natural Language '
           'Processing (EMNLP)*, 2020, pp. 6769–6781.',
    "tan": 'C. Tan, Y. Shao, H. Huo and T. Fang, “Improving the accuracy of dense retrieval on the quantized '
           'indexes via gradient optimization of the target embeddings,” in *Proc. 40th AAAI Conf. Artificial '
           'Intelligence (AAAI-26)*, 2026. Code: https://github.com/cgmta/dback',
    "bert": 'J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, “BERT: Pre-training of deep bidirectional '
            'transformers for language understanding,” in *Proc. NAACL-HLT*, 2019, pp. 4171–4186.',
    "transformer": 'A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. '
                   'Polosukhin, “Attention is all you need,” in *Advances in Neural Information Processing '
                   'Systems (NeurIPS)*, 2017.',
    "nq": 'T. Kwiatkowski et al., “Natural Questions: A benchmark for question answering research,” '
          '*Trans. Association for Computational Linguistics*, vol. 7, pp. 452–466, 2019.',
    "bm25": 'S. Robertson and H. Zaragoza, “The probabilistic relevance framework: BM25 and beyond,” '
            '*Foundations and Trends in Information Retrieval*, vol. 3, no. 4, pp. 333–389, 2009.',
    "pq": 'H. Jégou, M. Douze and C. Schmid, “Product quantization for nearest neighbor search,” *IEEE '
          'Trans. Pattern Analysis and Machine Intelligence*, vol. 33, no. 1, pp. 117–128, 2011.',
    "opq": 'T. Ge, K. He, Q. Ke and J. Sun, “Optimized product quantization,” *IEEE Trans. Pattern Analysis '
           'and Machine Intelligence*, vol. 36, no. 4, pp. 744–755, 2014.',
    "hnsw": 'Y. A. Malkov and D. A. Yashunin, “Efficient and robust approximate nearest neighbor search using '
            'hierarchical navigable small world graphs,” *IEEE Trans. Pattern Analysis and Machine '
            'Intelligence*, vol. 42, no. 4, pp. 824–836, 2020.',
    "faiss_gpu": 'J. Johnson, M. Douze and H. Jégou, “Billion-scale similarity search with GPUs,” *IEEE '
                 'Trans. Big Data*, vol. 7, no. 3, pp. 535–547, 2021.',
    "faiss_lib": 'M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini '
                 'and H. Jégou, “The Faiss library,” arXiv:2401.08281, 2024.',
    "scann": 'R. Guo, P. Sun, E. Lindgren, Q. Geng, D. Simcha, F. Chern and S. Kumar, “Accelerating large-scale '
             'inference with anisotropic vector quantization,” in *Proc. 37th Int. Conf. Machine Learning '
             '(ICML)*, 2020.',
    "ance": 'L. Xiong, C. Xiong, Y. Li, K.-F. Tang, J. Liu, P. Bennett, J. Ahmed and A. Overwijk, “Approximate '
            'nearest neighbor negative contrastive learning for dense text retrieval,” in *Proc. Int. Conf. '
            'Learning Representations (ICLR)*, 2021.',
    "rocketqa": 'Y. Qu, Y. Ding, J. Liu, K. Liu, R. Ren, W. X. Zhao, D. Dong, H. Wu and H. Wang, “RocketQA: An '
                'optimized training approach to dense passage retrieval for open-domain question answering,” in '
                '*Proc. NAACL-HLT*, 2021.',
    "colbert": 'O. Khattab and M. Zaharia, “ColBERT: Efficient and effective passage search via contextualized '
               'late interaction over BERT,” in *Proc. 43rd Int. ACM SIGIR Conf.*, 2020, pp. 39–48.',
    "jpq": 'J. Zhan, J. Mao, Y. Liu, J. Guo, M. Zhang and S. Ma, “Jointly optimizing query encoder and product '
           'quantization to improve retrieval performance,” in *Proc. 30th ACM Int. Conf. Information and '
           'Knowledge Management (CIKM)*, 2021.',
    "repconc": 'J. Zhan, J. Mao, Y. Liu, J. Guo, M. Zhang and S. Ma, “Learning discrete representations via '
               'constrained clustering for effective and efficient dense retrieval,” in *Proc. 15th ACM Int. '
               'Conf. Web Search and Data Mining (WSDM)*, 2022.',
    "bpr": 'I. Yamada, A. Asai and H. Hajishirzi, “Efficient passage retrieval with hashing for open-domain '
           'question answering,” in *Proc. 59th Annual Meeting of the ACL (Short Papers)*, 2021.',
    "jacob": 'B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam and D. Kalenichenko, “Quantization '
             'and training of neural networks for efficient integer-arithmetic-only inference,” in *Proc. IEEE '
             'Conf. Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 2704–2713.',
    "nagel": 'M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen and T. Blankevoort, “A white '
             'paper on neural network quantization,” arXiv:2106.08295, 2021.',
    "q8bert": 'O. Zafrir, G. Boudoukh, P. Izsak and M. Wasserblat, “Q8BERT: Quantized 8bit BERT,” in *Proc. '
              '5th Workshop on Energy Efficient Machine Learning and Cognitive Computing (EMC²), NeurIPS*, 2019.',
    "ibert": 'S. Kim, A. Gholami, Z. Yao, M. W. Mahoney and K. Keutzer, “I-BERT: Integer-only BERT '
             'quantization,” in *Proc. 38th Int. Conf. Machine Learning (ICML)*, 2021.',
    "busters": 'O. Kovaleva, S. Kulshreshtha, A. Rogers and A. Rumshisky, “BERT busters: Outlier dimensions that '
               'disrupt transformers,” in *Findings of the Association for Computational Linguistics: ACL-IJCNLP*, '
               '2021.',
    "bondarenko": 'Y. Bondarenko, M. Nagel and T. Blankevoort, “Understanding and overcoming the challenges of '
                  'efficient transformer quantization,” in *Proc. Conf. Empirical Methods in Natural Language '
                  'Processing (EMNLP)*, 2021.',
    "llmint8": 'T. Dettmers, M. Lewis, Y. Belkada and L. Zettlemoyer, “LLM.int8(): 8-bit matrix multiplication for '
               'transformers at scale,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.',
    "smoothquant": 'G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth and S. Han, “SmoothQuant: Accurate and '
                   'efficient post-training quantization for large language models,” in *Proc. 40th Int. Conf. '
                   'Machine Learning (ICML)*, 2023.',
    "distilbert": 'V. Sanh, L. Debut, J. Chaumond and T. Wolf, “DistilBERT, a distilled version of BERT: '
                  'smaller, faster, cheaper and lighter,” arXiv:1910.01108, 2019.',
    "tinybert": 'X. Jiao, Y. Yin, L. Shang, X. Jiang, X. Chen, L. Li, F. Wang and Q. Liu, “TinyBERT: Distilling '
                'BERT for natural language understanding,” in *Findings of the Association for Computational '
                'Linguistics: EMNLP*, 2020.',
    "mobilebert": 'Z. Sun, H. Yu, X. Song, R. Liu, Y. Yang and D. Zhou, “MobileBERT: A compact task-agnostic BERT '
                  'for resource-limited devices,” in *Proc. 58th Annual Meeting of the ACL*, 2020.',
    "tevatron": 'L. Gao, X. Ma, J. Lin and J. Callan, “Tevatron: An efficient and flexible toolkit for dense '
                'retrieval,” arXiv:2203.05765, 2022.',
    "onnxrt": 'ONNX Runtime developers, “ONNX Runtime: cross-platform, high performance ML inferencing and '
              'training accelerator.” [Online]. Available: https://onnxruntime.ai (accessed Dec. 2026).',
    "docker": 'D. Merkel, “Docker: Lightweight Linux containers for consistent development and deployment,” '
              '*Linux Journal*, vol. 2014, no. 239, 2014.',
    "pytorch": 'A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in '
               '*Advances in Neural Information Processing Systems (NeurIPS)*, 2019.',
    "hftransformers": 'T. Wolf et al., “Transformers: State-of-the-art natural language processing,” in '
                      '*Proc. EMNLP: System Demonstrations*, 2020, pp. 38–45.',
}


def build(R, root):
    res = root / "results"
    R.appendix_heading("I", "Reproducing the Results")
    R.para("All commands are run from the repository root with the project virtual environment. Large inputs (the DPR "
           "passage file psgs_w100.tsv.gz and the Tevatron NQ development file) are placed in data/ first; the "
           "passage embeddings of the one-million subset are produced by the Kaggle kernel in kaggle_kernels/embed.",
           indent=False)
    R.code("""# environment
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers faiss-cpu numpy matplotlib pyahocorasick onnx onnxruntime

# baseline study (src/, run from src/)
python make_subsets_v2.py          # nested 1k-1M subsets from labelled positives
python embed_local.py              # question vectors + passages missing from the Kaggle shards
python eval_flat_v2.py             # exact-search accuracy at every size
python build_indexes.py            # 8 index variants x 4 sizes
python run_edge_bench.py           # cgroup device profiles
python run_sweep.py                # efSearch / nprobe sweeps
python bench_encoder.py prepare && python run_encoder_bench.py
python eval_encoder_kaggle.py      # encoder accuracy from the Kaggle vectors
python make_figures.py

# INT8 mixed-precision encoder (edge/, run from the repository root)
python edge/export_onnx.py
python edge/quantize_onnx.py
python edge/sensitivity.py
python edge/quantize_onnx.py int8_mixed1 int8_mixed2 int8_mixed3
python edge/eval_fidelity.py
python edge/activation_outliers.py

# Docker edge simulation
python edge/build_synthetic_indexes.py
edge/docker/build.sh
python edge/run_docker_bench.py
python edge/make_figures.py

# real accuracy on the rebuilt 100k corpus
python edge/rebuild_subsets.py
python edge/embed_passages.py 100000 6
python edge/build_real_index.py 100000 qhnsw_pq96 flat_fp32
python edge/eval_accuracy.py 100000
python edge/eval_accuracy.py 100000 qhnsw_pq96""")

    R.appendix_heading("II", "Detailed Results")
    R.para("**Index variants at 100,000 passages** (source: index_build.json and edge_bench.jsonl; latency is the "
           "median on each cgroup profile).", indent=False, keep=True)
    R.table("Index variants at 100,000 passages.",
            ["Index", "Size", "Top-1", "Top-20", "Top-100", "IoT 512 MB", "Pi 4 GB", "Phone 6 GB"],
            [["Flat FP32", "307.2 MB", "83.7%", "97.7%", "98.9%", "14.52 ms", "16.56 ms", "11.13 ms"],
             ["Flat FP16", "153.6 MB", "83.7%", "97.6%", "98.9%", "9.58 ms", "10.10 ms", "10.39 ms"],
             ["Flat INT8", "76.8 MB", "83.7%", "97.7%", "98.9%", "9.08 ms", "10.36 ms", "14.45 ms"],
             ["Flat INT4", "38.4 MB", "82.9%", "97.5%", "98.8%", "15.16 ms", "15.86 ms", "17.33 ms"],
             ["PQ96", "10.4 MB", "77.8%", "96.7%", "98.5%", "2.06 ms", "2.11 ms", "2.18 ms"],
             ["HNSW FP32", "334.4 MB", "82.9%", "96.7%", "97.9%", "0.56 ms", "0.55 ms", "0.54 ms"],
             ["HNSW INT8", "104.0 MB", "83.0%", "96.7%", "97.9%", "0.42 ms", "0.39 ms", "0.39 ms"],
             ["QHNSW-PQ96", "15.4 MB", "73.1%", "90.9%", "92.7%", "0.15 ms", "0.16 ms", "0.16 ms"]],
            widths_mm=[24, 21, 16, 17, 18, 22, 20, 22], align="lrrrrrrr", size=9.5)
    sens = json.load(open(res / "edge_int8" / "sensitivity.json"))[:15]
    R.para("**Layer sensitivity, fifteen most damaging items of 73** (source: edge_int8/sensitivity.json; cosine loss "
           "when only this item is INT8).", indent=False, keep=True)
    R.table("Most sensitive layers of the DPR question encoder.",
            ["Rank", "Layer", "Cosine loss (×10⁻³)"],
            [[str(i + 1), s["layer"].replace("layer.", "layer ").replace("/", " / "), f"{s['cos_loss'] * 1000:.2f}"]
             for i, s in enumerate(sens)],
            widths_mm=[16, 90, 40], align="clr", size=9.5)
    out = json.load(open(res / "edge_int8" / "activation_outliers.json"))
    by = {}
    for r in out["per_layer"]:
        by.setdefault(r["layer"], {})[r["input_of"]] = r["outlier_ratio"]
    R.para("**Outlier ratio per layer and site** (max |x| / 99.9th percentile of |x|, 500 NQ test questions; "
           "source: edge_int8/activation_outliers.json).", indent=False, keep=True)
    R.table("Activation outlier ratios at the inputs of the four matrix multiplications of each layer.",
            ["Layer", "Attention query", "Attention output", "FFN input", "FFN output"],
            [[str(l), f"{by[l]['attention.self.query']:.1f}", f"{by[l]['attention.output.dense']:.1f}",
              f"{by[l]['intermediate.dense']:.1f}", f"{by[l]['output.dense']:.1f}"] for l in sorted(by)],
            widths_mm=[18, 34, 34, 30, 30], align="crrrr", size=9.5)

    # references
    R.unnumbered_heading("References")
    for i, key in enumerate(R.cite_order, 1):
        p = R.doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.15
        pf.space_after = 6
        from docx.shared import Mm, Pt
        pf.space_after = Pt(6)
        pf.left_indent = Mm(10)
        pf.first_line_indent = Mm(-10)
        pf.alignment = 3
        R._runs(p, f"[{i}] " + REFS[key], size=11)
