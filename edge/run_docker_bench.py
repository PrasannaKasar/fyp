"""Run bench_edge.py for every (device, pipeline) inside RAM/CPU-capped Docker containers.

Devices (same budgets as scripts/run_profile.sh):
  iot-512m  512 MB RAM, 1 core   |  pi4-4g  4 GB, 4 cores  |  phone-6g  6 GB, 8 cores
Each container: --memory = --memory-swap (no swap), --cpuset-cpus pinned, --network none,
data mounted read-only. A container killed for exceeding its RAM (exit 137) is recorded as "oom".
Storage footprint = runtime image + encoder files + index file (Docker cannot cap disk on ext4, so
disk is measured, not enforced).
Results append to results/edge_int8/docker_bench.jsonl; finished (device, pipeline) pairs are skipped.
Usage: python edge/run_docker_bench.py [device ...]       (needs docker; images from edge/docker/build.sh)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "edge_int8" / "docker_bench.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

DEVICES = {"iot-512m": ("512m", "0", 1), "pi4-4g": ("4g", "0-3", 4), "phone-6g": ("6g", "0-7", 8)}
IDX = "edge_indexes/{}_1000000_synthetic.faiss"
P_HNSW, P_QHNSW = "efSearch=128", "nprobe=32,quantizer_efSearch=64"

# name -> (image, encoder, index, search params)
PIPELINES = {
    # encoders alone
    "enc:torch_fp32":            ("torch", "torch:fp32", "none", ""),
    "enc:torch_int8":            ("torch", "torch:int8", "none", ""),
    "enc:onnx_fp32":             ("ort", "onnx:fp32", "none", ""),
    "enc:onnx_int8_dyn_pc":      ("ort", "onnx:int8_dyn_pc", "none", ""),
    "enc:onnx_int8_mixed2":      ("ort", "onnx:int8_mixed2", "none", ""),
    # full pipelines, 1M passages
    "DPR baseline: torch_fp32 + flat_fp32":     ("torch", "torch:fp32", IDX.format("flat_fp32"), ""),
    "paper2 index: torch_fp32 + qhnsw_pq96":    ("torch", "torch:fp32", IDX.format("qhnsw_pq96"), P_QHNSW),
    "old INT8: torch_int8 + qhnsw_pq96":        ("torch", "torch:int8", IDX.format("qhnsw_pq96"), P_QHNSW),
    "ours: onnx_int8_mixed2 + qhnsw_pq96":      ("ort", "onnx:int8_mixed2", IDX.format("qhnsw_pq96"), P_QHNSW),
    "ours: onnx_int8_mixed2 + pq96":            ("ort", "onnx:int8_mixed2", IDX.format("pq96"), ""),
    "ours: onnx_int8_mixed2 + hnsw_int8":       ("ort", "onnx:int8_mixed2", IDX.format("hnsw_int8"), P_HNSW),
    "onnx_fp32 + qhnsw_pq96":                   ("ort", "onnx:fp32", IDX.format("qhnsw_pq96"), P_QHNSW),
}


def image_mb(tag):
    out = subprocess.run(["docker", "image", "inspect", "-f", "{{.Size}}", f"fyp-edge:{tag}"],
                         capture_output=True, text=True).stdout.strip()
    return round(int(out) / 2**20, 1) if out else None


def encoder_mb(enc):
    kind, _, v = enc.partition(":")
    if kind == "onnx":
        return (DATA / "models_onnx" / v / "model.onnx").stat().st_size / 2**20
    if kind == "torch":
        return (DATA / "models_torch" / f"dpr_question_{v}.pt").stat().st_size / 2**20
    return 0.0


done = set()
if OUT.exists():
    done = {(r["device"], r["pipeline"]) for r in map(json.loads, open(OUT))}
images = {t: image_mb(t) for t in ("ort", "torch")}

for device in sys.argv[1:] or list(DEVICES):
    mem, cpus, threads = DEVICES[device]
    for name, (image, enc, index, params) in PIPELINES.items():
        if (device, name) in done:
            continue
        cmd = ["docker", "run", "--rm", "--network", "none", f"--memory={mem}", f"--memory-swap={mem}",
               f"--cpuset-cpus={cpus}", "-e", f"OMP_NUM_THREADS={threads}", "-e", f"MKL_NUM_THREADS={threads}",
               "-v", f"{DATA}:/data:ro", "-v", f"{ROOT / 'kaggle_dataset_dev'}:/questions:ro",
               f"fyp-edge:{image}", "python", "/app/bench_edge.py", "--encoder", enc, "--index", index,
               "--params", params, "--threads", str(threads)]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("{")), None)
        if p.returncode == 0 and line:
            r = json.loads(line)
        else:
            r = {"status": "oom" if p.returncode == 137 else f"error({p.returncode})",
                 "stderr_tail": p.stderr[-300:]}
        idx_mb = (DATA / index).stat().st_size / 2**20 if index != "none" else 0.0
        r.update(device=device, pipeline=name, image=image, ram_cap=mem, cpus=cpus,
                 storage_mb={"runtime_image": images[image], "encoder": round(encoder_mb(enc), 1),
                             "index": round(idx_mb, 1),
                             "total": round(images[image] + encoder_mb(enc) + idx_mb, 1)},
                 wall_s=round(time.time() - t0, 1))
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        show = (f"peak {r['peak_rss_mb']:7.1f} MB | total p50 {r['total_p50_ms']:8.2f} ms "
                f"(enc {r['encode_p50_ms']}, search {r['search_p50_ms']})" if r["status"] == "ok" else r["status"])
        print(f"{time.strftime('%H:%M:%S')} {device:9s} {name:42s} {show}", flush=True)
