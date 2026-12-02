"""Accuracy vs latency sweep over search settings (the "midpoint" / Pareto question).

For each (variant, N, setting): run bench_index.py inside the phone-6g profile (latency +
saved top-100 for all evaluable questions), then score accuracy on the full machine.
Output: results/sweep.jsonl (one line per setting, latency and accuracy together).
"""
import json
import subprocess
import time

import numpy as np

from common import EMB, RES, ROOT, SUB, evaluable, has_answer, load_questions, norm_tokens, read_tsv, subset_ids

PROFILE = "phone-6g"
TEMP = "/sys/class/thermal/thermal_zone7/temp"
COOL_C, MAX_WAIT_S = 60, 180
SETTINGS = {
    "qhnsw_pq96": [f"nprobe={p},quantizer_efSearch={max(64, 2 * p)}" for p in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)],
    "hnsw_fp32": [f"efSearch={e}" for e in (16, 32, 64, 128, 256, 512)],
    "hnsw_int8": [f"efSearch={e}" for e in (16, 32, 64, 128, 256, 512)],
}
SIZES = [100_000, 1_000_000]
out = RES / "sweep.jsonl"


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
    done = {(r["variant"], r["n"], r["params"]) for r in map(json.loads, open(out))}

qs, _ = load_questions()
ans_tok = [[norm_tokens(a) for a in q["answers"]] for q in qs]
rows = read_tsv(SUB / "passages_1000000.tsv")
all_ids = np.load(EMB / "passages_1000000_ids.npy")
pos_of = {int(p): k for k, p in enumerate(all_ids)}
tok_cache = {}

for n in SIZES:
    ids = subset_ids(n)
    rows_k = np.array([pos_of[int(p)] for p in ids])
    ev = evaluable(n)
    for v, settings in SETTINGS.items():
        for prm in settings:
            if (v, n, prm) in done:
                continue
            waited = cool_down()
            temp_before = cpu_temp()
            cmd = [str(ROOT / "scripts" / "run_profile.sh"), PROFILE, str(ROOT / ".venv" / "bin" / "python"),
                   str(ROOT / "src" / "bench_index.py"), v, str(n), PROFILE, "300", prm]
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "src")
            line = next((l for l in p.stdout.splitlines() if l.startswith("{")), None)
            if p.returncode != 0 or not line:
                r = {"variant": v, "n": n, "params": prm, "status": f"error({p.returncode})",
                     "stderr_tail": p.stderr[-300:]}
            else:
                r = json.loads(line)
                I = np.load(RES / "sweep" / f"{v}_{n}_{prm.replace(',', '_').replace('=', '-')}.npy")
                hit = np.zeros(I.shape, dtype=bool)
                for qrow, qi in enumerate(ev):
                    for j, local in enumerate(I[qrow]):
                        if local < 0:
                            continue
                        k = int(rows_k[local])
                        if k not in tok_cache:
                            tok_cache[k] = norm_tokens(rows[k][1])
                        hit[qrow, j] = has_answer(tok_cache[k], ans_tok[qi])
                for k in (1, 5, 20, 100):
                    r[f"answer@{k}"] = round(100 * hit[:, :k].any(1).mean(), 2)
            r.update(cpu_temp_before_c=temp_before, cooldown_wait_s=waited)
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            show = (f"p50={r['lat_p50_ms']}ms ans@1={r['answer@1']} ans@20={r['answer@20']}"
                    if r["status"] == "ok" else r["status"])
            print(time.strftime("%H:%M:%S"), f"{v:11s} N={n:>9,} {prm:32s}: {show}", flush=True)
