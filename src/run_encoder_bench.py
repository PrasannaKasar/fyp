"""Run bench_encoder.py latency mode for every (profile, encoder precision) inside scripts/run_profile.sh.

Same cool-down and OOM handling as run_edge_bench.py. Results append to results/encoder_bench.jsonl.
"""
import json
import os
import subprocess
import time

from common import RES, ROOT

PROFILES = ["iot-512m", "pi4-4g", "phone-6g"]
RAM_MB = {"iot-512m": 512, "pi4-4g": 4096, "phone-6g": 6144}
VARIANTS = ["fp32", "fp16", "int8"]
TEMP = "/sys/class/thermal/thermal_zone7/temp"   # x86_pkg_temp on this laptop
COOL_C, MAX_WAIT_S = 60, 180
out = RES / "encoder_bench.jsonl"


def cpu_temp():
    try:
        return int(open(TEMP).read()) / 1000
    except OSError:
        return None


def cool_down():
    t0 = time.time()
    while (cpu_temp() or 0) > COOL_C and time.time() - t0 < MAX_WAIT_S:
        time.sleep(5)
    return round(time.time() - t0)


done = set()
if out.exists():
    done = {(r["profile"], r["variant"]) for r in map(json.loads, open(out))}
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error")

for profile in PROFILES:
    for v in VARIANTS:
        if (profile, v) in done:
            continue
        waited = cool_down()
        temp_before = cpu_temp()
        cmd = [str(ROOT / "scripts" / "run_profile.sh"), profile, str(ROOT / ".venv" / "bin" / "python"),
               "-W", "ignore", str(ROOT / "src" / "bench_encoder.py"), "latency", v, profile]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "src", env=env)
        line = next((l for l in p.stdout.splitlines() if l.startswith("{")), None)
        if p.returncode == 0 and line:
            r = json.loads(line)
            r["fits_80pct_ram"] = r["peak_rss_mb"] <= 0.8 * RAM_MB[profile]
        else:
            status = "oom" if p.returncode in (137, -9) else f"error({p.returncode})"
            r = {"variant": v, "profile": profile, "status": status, "stderr_tail": p.stderr[-400:]}
        r.update(wall_s=round(time.time() - t0, 1), cpu_temp_before_c=temp_before,
                 cpu_temp_after_c=cpu_temp(), cooldown_wait_s=waited)
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        show = (f"p50={r['lat_p50_ms']}ms p95={r['lat_p95_ms']}ms model_ram={r['model_ram_mb']}MB "
                f"peak={r['peak_rss_mb']}MB" if r["status"] == "ok" else r["status"])
        print(time.strftime("%H:%M:%S"), f"{profile:9s} encoder {v:5s}: {show}", flush=True)
