"""Figures for the professor's questions, from the results/ files. Output: results/figures/*.png

Skips a figure if its input file is not there yet.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RES  # noqa: E402

FIG = RES / "figures"
FIG.mkdir(exist_ok=True)
# reference categorical palette (dataviz skill), fixed order, light surface
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12, "figure.dpi": 150,
})
LABEL = {"flat_fp32": "FP32", "flat_fp16": "FP16", "flat_int8": "INT8", "flat_int4": "INT4", "pq96": "PQ (96 B)",
         "hnsw_fp32": "HNSW FP32", "hnsw_int8": "HNSW INT8", "qhnsw_pq96": "QHNSW (PQ96)"}


def load_jsonl(name):
    p = RES / name
    return [json.loads(l) for l in open(p)] if p.exists() else []


def bar_panel(ax, labels, values, title, fmt, color):
    bars = ax.bar(labels, values, color=color, width=0.6, edgecolor="white", linewidth=2)
    for b, v in zip(bars, values):
        ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points", color=INK, fontsize=10)
    ax.set_title(title, loc="left", color=INK)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)


build = json.load(open(RES / "index_build.json")) if (RES / "index_build.json").exists() else []
bench = load_jsonl("edge_bench.jsonl")

# 1) Index memory vs corpus size, with device RAM lines
if build:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, v in enumerate(["flat_fp32", "flat_fp16", "flat_int8", "flat_int4", "pq96"]):
        pts = sorted((r["n"], r["file_bytes"] / 1e6) for r in build if r["variant"] == v)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=C[i], lw=2, marker="o", ms=6, label=LABEL[v])
        ax.annotate(LABEL[v], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=10)
    for mb, name in [(512, "512 MB IoT device"), (4096, "4 GB Raspberry Pi 4"), (6144, "6 GB phone")]:
        ax.axhline(mb, color=INK2, lw=1, ls="--")
        ax.annotate(name, (850, mb), xytext=(0, 3), textcoords="offset points", ha="left", color=INK2,
                    fontsize=9)
    ax.set(xscale="log", yscale="log", xlabel="Passages in corpus", ylabel="Index size (MB)")
    ax.set_title("Index memory grows linearly with corpus size", loc="left", color=INK)
    ax.set_xlim(800, 3_000_000)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "1_index_memory_vs_corpus.png")
    plt.close(fig)

# 2) Index precision at 1M passages: size / latency / accuracy (small multiples, one measure each)
if build and bench:
    vs = ["flat_fp32", "flat_fp16", "flat_int8", "flat_int4", "pq96"]
    b = {r["variant"]: r for r in build if r["n"] == 1_000_000}
    lat = {r["variant"]: r for r in bench if r["n"] == 1_000_000 and r["profile"] == "phone-6g" and r["status"] == "ok"}
    labels = [LABEL[v] for v in vs]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    bar_panel(axs[0], labels, [b[v]["file_bytes"] / 1e6 for v in vs], "Index size (MB)", lambda x: f"{x:,.0f}", C[0])
    bar_panel(axs[1], labels, [lat[v]["lat_p50_ms"] for v in vs], "Search latency per query, p50 (ms)",
              lambda x: f"{x:.0f}", C[0])
    bar_panel(axs[2], labels, [b[v]["answer@1"] for v in vs], "Top-1 accuracy (%)", lambda x: f"{x:.1f}", C[0])
    axs[2].set_ylim(0, 100)
    fig.suptitle("Index precision at 1M passages (exact search; latency on the 6 GB / 8-core phone profile)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "2_index_precision_1M.png")
    plt.close(fig)

# 3) Query encoder precision: size / latency / accuracy
enc_acc = json.load(open(RES / "encoder_accuracy.json")) if (RES / "encoder_accuracy.json").exists() else []
enc_lat = [r for r in load_jsonl("encoder_bench.jsonl") if r["status"] == "ok" and r["profile"] == "pi4-4g"]
if enc_acc and enc_lat:
    vs = ["fp32", "fp16", "int8"]
    a = {r["variant"]: r for r in enc_acc}
    lt = {r["variant"]: r for r in enc_lat}
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    labels = [v.upper() for v in vs]
    bar_panel(axs[0], labels, [lt[v]["model_bytes"] / 2**20 for v in vs], "Model size (MB)", lambda x: f"{x:.0f}", C[1])
    bar_panel(axs[1], labels, [lt[v]["lat_p50_ms"] for v in vs], "Encode latency per query, p50 (ms)",
              lambda x: f"{x:.1f}", C[1])
    bar_panel(axs[2], labels, [a[v]["answer@1"] for v in vs], "Top-1 accuracy (%), 100k corpus",
              lambda x: f"{x:.1f}", C[1])
    axs[2].set_ylim(0, 100)
    fig.suptitle("Query encoder (DPR question BERT) precision (latency on the 4 GB / 4-core Pi 4 profile)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "3_encoder_precision.png")
    plt.close(fig)

# 4) Accuracy vs latency trade-off (sweep), 1M passages
sweep = [r for r in load_jsonl("sweep.jsonl") if r.get("status") == "ok" and r["n"] == 1_000_000]
if sweep:
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, v in enumerate(["hnsw_fp32", "hnsw_int8", "qhnsw_pq96"]):
        pts = [(r["lat_p50_ms"], r["answer@1"]) for r in sweep if r["variant"] == v]   # in setting order
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=C[i], lw=2, marker="o", ms=7, mec="white", mew=1.5, label=LABEL[v])
        dy = {"hnsw_fp32": 9, "hnsw_int8": -11, "qhnsw_pq96": 0}[v]
        ax.annotate(LABEL[v], (xs[-1], ys[-1]), xytext=(6, dy), textcoords="offset points", va="center",
                    color=INK, fontsize=10)
    flat = [r for r in build if r["n"] == 1_000_000 and r["variant"] == "flat_fp32"]
    flat_lat = [r for r in bench if r["n"] == 1_000_000 and r["variant"] == "flat_fp32"
                and r["profile"] == "phone-6g" and r["status"] == "ok"]
    if flat and flat_lat:
        ax.scatter([flat_lat[0]["lat_p50_ms"]], [flat[0]["answer@1"]], color=INK2, s=60, zorder=3)
        ax.annotate("Exact FP32 (reference)", (flat_lat[0]["lat_p50_ms"], flat[0]["answer@1"]),
                    xytext=(0, -14), textcoords="offset points", ha="center", color=INK2, fontsize=9)
    ax.set(xscale="log", xlabel="Search latency per query, p50 (ms, log scale)", ylabel="Top-1 accuracy (%)")
    ax.set_title("Accuracy vs latency at 1M passages: each point is one search setting", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "4_accuracy_vs_latency_1M.png")
    plt.close(fig)

# 5) Exact-search accuracy and latency vs corpus size (FP32) - two charts, one measure each
if build and bench:
    pts = sorted((r["n"], r["answer@1"], r["answer@20"]) for r in build if r["variant"] == "flat_fp32")
    lat = sorted((r["n"], r["lat_p50_ms"]) for r in bench if r["variant"] == "flat_fp32"
                 and r["profile"] == "phone-6g" and r["status"] == "ok")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    xs = [p[0] for p in pts]
    axs[0].plot(xs, [p[1] for p in pts], color=C[0], lw=2, marker="o", ms=6, label="Top-1")
    axs[0].plot(xs, [p[2] for p in pts], color=C[1], lw=2, marker="o", ms=6, label="Top-20")
    for s, (lab, idx) in enumerate([("Top-1", 1), ("Top-20", 2)]):
        axs[0].annotate(lab, (xs[-1], pts[-1][idx]), xytext=(6, 0), textcoords="offset points", va="center",
                        color=INK, fontsize=10)
    axs[0].set(xscale="log", xlabel="Passages in corpus", ylabel="Accuracy (%)", ylim=(50, 101))
    axs[0].set_title("FP32 exact-search accuracy falls as the corpus grows", loc="left", color=INK)
    axs[0].legend(frameon=False, loc="lower left")
    axs[1].plot([p[0] for p in lat], [p[1] for p in lat], color=C[0], lw=2, marker="o", ms=6)
    axs[1].set(xscale="log", yscale="log", xlabel="Passages in corpus", ylabel="Latency per query, p50 (ms)")
    axs[1].set_title("FP32 exact-search latency grows linearly", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "5_fp32_scaling.png")
    plt.close(fig)

print("figures:", sorted(p.name for p in FIG.glob("*.png")))
