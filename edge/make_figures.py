"""Figures for the INT8 edge work, from results/edge_int8/*.json(l). Output: results/edge_int8/figures/*.png

Palette (validated with the dataviz checker on surface #F7F5F0): blue #2563C9 = baselines / other,
orange #C55A14 = ours or the problem layers, gray = muted context. Every highlighted mark is also
labelled in text, so colour never carries meaning alone.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "edge_int8"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY = "#2563C9", "#C55A14", "#B7BDC8"
SURF, INK, INK2, GRID = "#F7F5F0", "#14213D", "#5A6478", "#E3E0D8"
plt.rcParams.update({
    "font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "figure.dpi": 200, "savefig.facecolor": SURF,
    "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.axisbelow": True,
})


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


def hbar(ax, labels, values, colors, fmt):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.62, edgecolor=SURF, linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    for yi, v in zip(y, values):
        ax.annotate(fmt(v), (v, yi), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=14)


# 1) sensitivity: top 10 of 72 weight MatMuls
sens = json.load(open(RES / "sensitivity.json"))[:10]
lab = [s["layer"].replace("/attention/self/", " attn ").replace("/", " ").replace("layer.", "Layer ")
       .replace("output dense", "FFN output").replace("intermediate dense", "FFN input") for s in sens]
vals = [s["cos_loss"] * 1000 for s in sens]
fig, ax = plt.subplots(figsize=(11, 5.6))
hbar(ax, lab, vals, [ORANGE] * 2 + [GRAY] * 8, lambda v: f"{v:.2f}")
ax.set_xlabel("Cosine loss when only this layer is INT8 (×10⁻³)")
ax.margins(x=0.12)
finish(fig, "a_layer_sensitivity.png")

# 2) outlier ratio of the FFN-output input per layer
out = json.load(open(RES / "activation_outliers.json"))
ffn = [r for r in out["per_layer"] if r["input_of"] == "output.dense"]
fig, ax = plt.subplots(figsize=(11, 5.2))
xs = [r["layer"] for r in ffn]
ys = [r["outlier_ratio"] for r in ffn]
cols = [ORANGE if x in (9, 10) else BLUE for x in xs]
ax.bar(xs, ys, color=cols, width=0.66, edgecolor=SURF, linewidth=2)
for x, y in zip(xs, ys):
    ax.annotate(f"{y:.0f}×", (x, y), xytext=(0, 4), textcoords="offset points", ha="center", color=INK, fontsize=13)
ax.set_xticks(xs, [f"L{x}" for x in xs])
ax.set_xlabel("BERT layer (input of the FFN output projection)")
ax.set_ylabel("Largest value ÷ 99.9th percentile")
ax.grid(axis="x", visible=False)
finish(fig, "b_activation_outliers.png")

# 3) encoder fidelity (cosine to FP32): dot plot, no zero baseline needed
fid = {r["variant"]: r for r in json.load(open(RES / "fidelity.json"))}
rows = [("PyTorch INT8 (old, −6 pts)", "pytorch_int8_dyn (known: -6.0 pts top-1)", BLUE),
        ("ONNX INT8 static, calibrated", "onnx_int8_static", BLUE),
        ("ONNX INT8 dynamic", "onnx_int8_dyn", BLUE),
        ("ONNX INT8 dynamic, per-channel", "onnx_int8_dyn_pc", BLUE),
        ("Ours: INT8 mixed2 (2 layers FP32)", "onnx_int8_mixed2", ORANGE)]
fig, ax = plt.subplots(figsize=(11, 4.8))
for i, (name, key, c) in enumerate(rows[::-1]):
    v = fid[key]["cos_mean"]
    ax.plot([0.85, v], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter([v], [i], s=180, color=c, zorder=3, edgecolor=SURF, linewidth=2)
    left = v > 0.99
    ax.annotate(f"{v:.3f}", (v, i), xytext=(-14 if left else 12, 0), textcoords="offset points", va="center",
                ha="right" if left else "left", color=INK, fontsize=14, fontweight="bold" if left else "normal")
ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
ax.axvline(1.0, color=INK2, lw=1.5, ls="--")
ax.annotate("FP32 = 1.000", (1.0, len(rows) - 0.6), xytext=(-6, 0), textcoords="offset points", ha="right",
            color=INK2, fontsize=13)
ax.set_xlim(0.85, 1.025)
ax.set_xlabel("Mean cosine similarity to FP32 (6,489 NQ dev questions)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
finish(fig, "c_encoder_fidelity.png")

# 4) + 5) Docker: peak RAM and latency, Pi-4 profile, plus IoT feasibility in the labels
bench = [json.loads(l) for l in open(RES / "docker_bench.jsonl")]
order = [("DPR baseline\n(FP32 + Flat FP32)", "DPR baseline: torch_fp32 + flat_fp32"),
         ("Quantization paper\n(FP32 + QHNSW)", "paper2 index: torch_fp32 + qhnsw_pq96"),
         ("Old INT8\n(PyTorch INT8 + QHNSW)", "old INT8: torch_int8 + qhnsw_pq96"),
         ("Ours\n(INT8-mixed2 + QHNSW)", "ours: onnx_int8_mixed2 + qhnsw_pq96")]
get = lambda dev, p: next(r for r in bench if r["device"] == dev and r["pipeline"] == p)  # noqa: E731
labels = [o[0] for o in order]
ram = [get("pi4-4g", p)["peak_rss_mb"] for _, p in order]
lat = [get("pi4-4g", p)["total_p50_ms"] for _, p in order]
iot = ["fits 512 MB" if get("iot-512m", p)["status"] == "ok" else "out of memory at 512 MB" for _, p in order]
cols = [BLUE] * 3 + [ORANGE]

fig, ax = plt.subplots(figsize=(11, 6.2))
y = list(range(len(labels)))[::-1]
ax.barh(y, ram, color=cols, height=0.62, edgecolor=SURF, linewidth=2)
ax.set_yticks(y, [f"{l}\n[{t}]" for l, t in zip(labels, iot)])
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
for yi, v in zip(y, ram):
    ax.annotate(f"{v:,.0f} MB", (max(v, 560), yi), xytext=(8, 0), textcoords="offset points", va="center",
                color=INK, fontsize=14)
ax.axvline(512, color=INK, lw=1.5, ls="--")
ax.text(560, 0.5, "← 512 MB IoT device RAM", color=INK, fontsize=13, va="center")
ax.set_xlabel("Peak RAM of the whole pipeline (MB), 1M passages")
ax.margins(x=0.15)
finish(fig, "d_docker_peak_ram.png")

fig, ax = plt.subplots(figsize=(11, 5.2))
hbar(ax, labels, lat, cols, lambda v: f"{v:.1f} ms")
ax.set_xlabel("Time per query, p50 (ms): tokenize + encode + search, 4 GB / 4-core profile")
ax.margins(x=0.12)
finish(fig, "e_docker_latency.png")
print(sorted(p.name for p in FIG.glob("*.png")))
