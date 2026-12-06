"""Architecture / concept diagrams for the report (matplotlib). Output: report/figures/*.png

Designed to read in black-and-white print: black text, outlined boxes, light fills.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 11, "figure.dpi": 220})
FILL = {"plain": "#FFFFFF", "enc": "#DCE6F5", "idx": "#F6E1D0", "ours": "#F9D9BE", "grey": "#ECEBE7", "data": "#E8F0E4"}


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub=None, kind="plain", lw=1.2, ls="-", fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec="black", lw=lw, ls=ls))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=fs - 2, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold",
                linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, text=None, style="-|>", ls="-", rad=0.0, fs=9, tx=0, ty=0.12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13, lw=1.1,
                                 color="black", ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, ha="center", va="bottom", fontsize=fs, style="italic")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


# 1. DPR dual encoder
fig, ax = canvas(10, 3.6)
box(ax, 0.1, 2.25, 2.0, 0.95, "Question", "≤ 64 tokens")
box(ax, 2.6, 2.25, 2.1, 0.95, "Question encoder", "BERT-base (FP32)", "enc")
box(ax, 5.2, 2.25, 1.9, 0.95, "Query vector q", "768-d, [CLS] state")
box(ax, 0.1, 0.35, 2.0, 0.95, "Passage", "title [SEP] text, ≤ 256")
box(ax, 2.6, 0.35, 2.1, 0.95, "Passage encoder", "BERT-base, offline", "enc")
box(ax, 5.2, 0.35, 1.9, 0.95, "Index of vectors p", "3,072 B / passage", "idx")
box(ax, 7.7, 1.25, 2.2, 1.1, "Similarity search", "score s(q,p) = q \u00b7 p\nreturn top-k", "plain")
for y in (2.72, 0.82):
    arrow(ax, 2.1, y, 2.6, y)
    arrow(ax, 4.7, y, 5.2, y)
arrow(ax, 7.1, 2.72, 7.7, 2.05)
arrow(ax, 7.1, 0.82, 7.7, 1.55)
save(fig, "d1_dpr_dual_encoder.png")

# 2. Index structures: IVF + HNSW coarse quantizer + PQ codes (QHNSW)
fig, ax = canvas(10, 3.9)
box(ax, 0.1, 1.45, 1.7, 1.0, "Query q", "768 × FP32", "enc")
box(ax, 2.3, 1.2, 2.3, 1.5, "HNSW over\ncentroids", "finds nprobe nearest\nof nlist IVF centroids", "grey")
for i, (y, lab) in enumerate([(2.85, "list 17"), (1.95, "list 342"), (1.05, "list 2,980")]):
    box(ax, 5.3, y, 2.1, 0.62, lab, None, "idx", fs=10)
    arrow(ax, 4.6, 1.95, 5.3, y + 0.31)
box(ax, 5.3, 0.1, 2.1, 0.62, "… other lists skipped", None, "plain", ls="--", fs=9.5)
box(ax, 8.0, 1.2, 1.9, 1.5, "Scan PQ codes", "96 B per vector\nasymmetric distance\n→ top-k", "ours")
for y in (3.16, 2.26, 1.36):
    arrow(ax, 7.4, y, 8.0, 1.95)
arrow(ax, 1.8, 1.95, 2.3, 1.95)
ax.text(5.0, 3.72, "IVF lists hold product-quantized codes; HNSW makes the coarse step fast", ha="center",
        fontsize=10, style="italic")
save(fig, "d2_qhnsw.png")

# 3. Paper 2 training loop
fig, ax = canvas(10, 3.4)
ax.set_ylim(0, 3.9)
box(ax, 0.1, 1.6, 1.9, 1.1, "Question batch", None, "plain")
box(ax, 2.5, 1.6, 2.0, 1.1, "Question encoder", "trainable", "enc")
box(ax, 5.0, 1.6, 2.2, 1.1, "QHNSW search", "top-k per query +\ncross-batch top-k", "idx")
box(ax, 7.7, 1.6, 2.2, 1.1, "Contrastive loss", "positives vs selected\nnegatives (T = 8)", "plain")
box(ax, 4.2, 0.05, 3.3, 0.95, "Cached passage embeddings", "updated directly by gradients", "ours")
arrow(ax, 2.0, 2.15, 2.5, 2.15)
arrow(ax, 4.5, 2.15, 5.0, 2.15)
arrow(ax, 7.2, 2.15, 7.7, 2.15)
arrow(ax, 8.8, 1.6, 7.5, 0.55, "gradient", rad=-0.2, ty=-0.25, tx=1.15)
arrow(ax, 5.2, 1.0, 5.6, 1.6, "rebuild every 800 steps", ls="--", fs=8.5, tx=-1.4, ty=-0.05)
arrow(ax, 8.8, 2.7, 3.5, 2.7, "gradient to encoder", rad=0.18, ty=0.66)
save(fig, "d3_paper2_training.png")

# 4. Our system architecture: offline + edge
fig, ax = canvas(10.5, 5.4)
ax.add_patch(FancyBboxPatch((0.05, 3.15), 10.35, 2.15, boxstyle="round,pad=0.02,rounding_size=0.1", fc="none",
                            ec="black", lw=1, ls="--"))
ax.text(0.25, 5.05, "OFFLINE (GPU / workstation, done once)", fontsize=10, fontweight="bold")
box(ax, 0.3, 3.4, 2.0, 1.25, "Wikipedia passages", "psgs_w100 subset\n(1k … 1M)", "data")
box(ax, 2.85, 3.4, 2.2, 1.25, "Passage encoder", "DPR ctx, FP16 on\nKaggle T4 GPU", "enc")
box(ax, 5.6, 3.4, 2.0, 1.25, "Embeddings", "1M × 768 FP32", "data")
box(ax, 8.15, 3.4, 2.05, 1.25, "Index build", "FAISS QHNSW-PQ96\n(train IVF + PQ)", "idx")
for x1, x2 in ((2.3, 2.85), (5.05, 5.6), (7.6, 8.15)):
    arrow(ax, x1, 4.02, x2, 4.02)
box(ax, 0.3, 1.75, 2.3, 0.95, "Question encoder", "DPR, FP32 (PyTorch)", "enc")
box(ax, 3.1, 1.75, 2.6, 0.95, "ONNX export + INT8", "sensitivity-guided\nmixed precision", "ours")
arrow(ax, 2.6, 2.22, 3.1, 2.22)
ax.add_patch(FancyBboxPatch((0.05, 0.05), 10.35, 1.45, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#FBF6F0",
                            ec="black", lw=1.6))
ax.text(0.25, 1.27, "EDGE DEVICE (512 MB RAM, 1 core)", fontsize=10, fontweight="bold")
box(ax, 0.3, 0.2, 1.6, 0.85, "Question", None, "plain", fs=10)
box(ax, 2.3, 0.2, 1.7, 0.85, "Tokenizer", "≤ 64 tokens", "plain", fs=10)
box(ax, 4.4, 0.2, 2.25, 0.85, "INT8-mixed2 encoder", "ONNX Runtime, 118.5 MB", "ours", fs=10)
box(ax, 7.05, 0.2, 1.9, 0.85, "QHNSW-PQ96", "118 MB, 1M", "idx", fs=10)
box(ax, 9.25, 0.2, 1.0, 0.85, "Top-k", None, "plain", fs=10)
for x1, x2 in ((1.9, 2.3), (4.0, 4.4), (6.65, 7.05), (8.95, 9.25)):
    arrow(ax, x1, 0.62, x2, 0.62)
arrow(ax, 4.4, 1.75, 5.5, 1.05, "deploy", ty=-0.05, tx=0.45)
arrow(ax, 9.2, 3.4, 8.0, 1.05, "deploy", ty=0.0, tx=0.45)
save(fig, "d4_system_architecture.png")

# 5. Baseline measurement pipeline (repo src/)
fig, ax = canvas(10.5, 4.2)
steps = [("make_subsets_v2", "nested 1k–1M\nsubsets"), ("Kaggle embed\n+ embed_local", "passage &\nquestion vectors"),
         ("eval_flat_v2", "exact-search\naccuracy"), ("build_indexes", "8 variants\n× 4 sizes"),
         ]
for i, (t, s) in enumerate(steps):
    box(ax, 0.1 + i * 2.65, 2.55, 2.2, 1.4, t, s, "data" if i < 2 else "idx", fs=10)
    if i:
        arrow(ax, 0.1 + i * 2.65 - 0.45, 3.25, 0.1 + i * 2.65, 3.25)
box(ax, 0.6, 0.2, 2.6, 1.4, "run_edge_bench", "bench_index in\n3 device profiles", "grey", fs=10)
box(ax, 3.9, 0.2, 2.6, 1.4, "run_sweep", "efSearch / nprobe\naccuracy–latency", "grey", fs=10)
box(ax, 7.2, 0.2, 3.1, 1.4, "bench_encoder /\neval_encoder_kaggle", "FP32 / FP16 / INT8\nquery encoder", "enc", fs=10)
arrow(ax, 8.9, 2.55, 1.9, 1.6, rad=0.0)
arrow(ax, 8.9, 2.55, 5.2, 1.6)
ax.text(0.1, 4.05, "results/*.json(l) → make_figures → results/figures", fontsize=9.5, style="italic")
save(fig, "d5_baseline_pipeline.png")

# 6. INT8 workflow
fig, ax = canvas(10.5, 2.6)
w = [("Export", "PyTorch → ONNX\ncheck cos = 1.000"), ("Quantize", "per-tensor, per-\nchannel, static"),
     ("Sensitivity scan", "1 of 72 layers INT8\nat a time"), ("Mixed precision", "top-2 layers FP32\n70 layers INT8"),
     ("Evaluate", "fidelity (6,489 q)\nDocker edge runs")]
for i, (t, s) in enumerate(w):
    box(ax, 0.05 + i * 2.1, 0.6, 1.8, 1.55, t, s, "ours" if i == 3 else "enc", fs=10)
    if i:
        arrow(ax, 0.05 + i * 2.1 - 0.3, 1.37, 0.05 + i * 2.1, 1.37)
ax.text(5.25, 0.18, "layer choice on NQ test questions; evaluation on NQ dev questions", ha="center", fontsize=9.5,
        style="italic")
save(fig, "d6_int8_workflow.png")

# 7. Docker edge simulation
fig, ax = canvas(10.5, 4.3)
ax.add_patch(FancyBboxPatch((0.05, 0.05), 10.35, 4.15, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#F7F7F5",
                            ec="black", lw=1.2))
ax.text(0.25, 3.9, "Host laptop: x86-64, 22 logical CPUs, 14 GB RAM, Docker 29 (cgroup v2)", fontsize=10,
        fontweight="bold")
devs = [("iot-512m", "--memory 512m\n--cpuset-cpus 0", "ours"), ("pi4-4g", "--memory 4g\n--cpuset-cpus 0-3", "enc"),
        ("phone-6g", "--memory 6g\n--cpuset-cpus 0-7", "enc")]
for i, (t, s, k) in enumerate(devs):
    box(ax, 0.3 + i * 3.4, 1.85, 3.0, 1.7, t, s + "\n--memory-swap = --memory", k, fs=10)
box(ax, 0.3, 0.3, 4.8, 1.2, "Read-only mounts", "data/ (models, indexes)\nNQ dev questions", "data", fs=10)
box(ax, 5.4, 0.3, 4.8, 1.2, "Recorded per run", "peak RSS, cgroup peak, p50/p95 latency\nexit 137 → “out of memory”",
    "grey", fs=10)
save(fig, "d7_docker_setup.png")

# 8. INT8 mapping illustration
fig, ax = plt.subplots(figsize=(10, 3.0))
import numpy as np  # noqa: E402

rng = np.random.default_rng(3)
vals = np.concatenate([rng.normal(0, 0.6, 400), [143.7 / 12]])
ax.set_xlim(-3.2, 13)
ax.set_ylim(-1.2, 1.6)
ax.axis("off")
ax.plot([-3, 12.5], [0.6, 0.6], color="black", lw=1)
ax.scatter(vals[:-1], np.full(400, 0.6), s=6, color="#2563C9", alpha=0.35, zorder=3)
ax.scatter([vals[-1]], [0.6], s=60, color="#C55A14", zorder=4)
ax.text(vals[-1], 0.95, "one [SEP] outlier", ha="center", fontsize=10, color="black")
ax.text(-3.1, 1.25, "FP32 activations of one query (schematic)", fontsize=10, fontweight="bold")
step = vals[-1] / 9
for k in range(-3, 10):
    ax.plot([k * step, k * step], [-0.55, -0.25], color="black", lw=1)
ax.plot([-3, 12.5], [-0.4, -0.4], color="black", lw=1)
ax.text(-3.1, 0.0, "INT8 grid, s = max|x| / 127 (coarsened here for display)", fontsize=10, fontweight="bold")
ax.annotate("", xy=(0.0, -0.85), xytext=(-1.8, -0.85), arrowprops=dict(arrowstyle="<->", lw=1))
ax.text(-0.9, -1.15, "almost all values fall in ~2 levels", ha="center", fontsize=10, style="italic")
save(fig, "d8_int8_outlier_mapping.png")
print(sorted(p.name for p in OUT.glob("*.png")))
