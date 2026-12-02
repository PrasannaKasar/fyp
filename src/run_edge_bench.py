"""Run bench_index.py for every (profile, variant, N) inside scripts/run_profile.sh.

A run killed for exceeding the profile's RAM cap is recorded as status "oom" (infeasible).
Results append to results/edge_bench.jsonl; finished combinations are skipped on rerun.
Usage: python src/run_edge_bench.py [profile ...]
"""
import json
import subprocess
import sys
import time

from common import IDX, RES, ROOT, SIZES, VARIANTS

PROFILES = sys.argv[1:] or ["iot-512m", "pi4-4g", "phone-6g"]
RAM_MB = {"iot-512m": 512, "pi4-4g": 4096, "phone-6g": 6144}
out = RES / "edge_bench.jsonl"
done = set()
if out.exists():
    for line in open(out):
        r = json.loads(line)
        done.add((r["profile"], r["variant"], r["n"]))

TEMP = "/sys/class/thermal/thermal_zone7/temp"   # x86_pkg_temp on this laptop
COOL_C, MAX_WAIT_S = 60, 180


def cpu_temp():
    try:
        return int(open(TEMP).read()) / 1000
    except OSError:
        return None


def cool_down():
    """Wait until the CPU is below COOL_C so a hot (throttled) CPU does not inflate latency."""
    t0 = time.time()
    while (cpu_temp() or 0) > COOL_C and time.time() - t0 < MAX_WAIT_S:
        time.sleep(5)
    return round(time.time() - t0)


for profile in PROFILES:
    for n in SIZES:
        for v in VARIANTS:
            if (profile, v, n) in done or not (IDX / f"{v}_{n}.faiss").exists():
                continue
            waited = cool_down()
            temp_before = cpu_temp()
            # slow exact search on big corpora: fewer queries keeps the run short
            nq = 100 if (n >= 1_000_000 and v.startswith(("flat", "pq"))) else 300
            cmd = [str(ROOT / "scripts" / "run_profile.sh"), profile, str(ROOT / ".venv" / "bin" / "python"),
                   str(ROOT / "src" / "bench_index.py"), v, str(n), profile, str(nq)]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "src")
            line = next((l for l in p.stdout.splitlines() if l.startswith("{")), None)
            if p.returncode == 0 and line:
                r = json.loads(line)
                r["fits_80pct_ram"] = r["peak_rss_mb"] <= 0.8 * RAM_MB[profile]   # RSS; cgroup peak also counts reclaimable file cache
            else:
                status = "oom" if p.returncode in (137, -9) else f"error({p.returncode})"
                r = {"variant": v, "n": n, "profile": profile, "status": status,
                     "stderr_tail": p.stderr[-300:]}
            r["wall_s"] = round(time.time() - t0, 1)
            r.update(cpu_temp_before_c=temp_before, cpu_temp_after_c=cpu_temp(), cooldown_wait_s=waited)
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            show = (f"p50={r['lat_p50_ms']}ms p95={r['lat_p95_ms']}ms ram={r['index_ram_mb']}MB "
                    f"peak={(r["cgroup_peak_mb"] or 0):.0f}MB" if r["status"] == "ok" else r["status"])
            print(time.strftime("%H:%M:%S"), f"{profile:9s} {v:11s} N={n:>9,}: {show}", flush=True)
