#!/usr/bin/env python3
"""Official decode @245,760 ctx measurement (legacy bench protocol):
245,760-token deterministic prompt, 512 output tokens, C1, 3 runs,
decode t/s from server /metrics inter_token delta (median)."""
import json
import time
import urllib.request

PORT = "18080"
BASE = f"http://127.0.0.1:{PORT}"
CTX = 245760
OUT = 512
RUNS = 3


def get_metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=30) as r:
        return r.read().decode()


def itl_sum(mtext):
    tot = 0.0
    for line in mtext.splitlines():
        if line.startswith("vllm:inter_token_latency_seconds_sum"):
            tot += float(line.split()[-1])
    return tot


def run_once(k):
    prompt = [1000 + (i % 90000) for i in range(CTX)]
    body = json.dumps({"prompt": prompt, "max_tokens": OUT,
                       "temperature": 0, "ignore_eos": True}).encode()
    # write to file: 245K-token JSON is ~1.3 MB > curl's 128KB arg cap
    with open(f"/tmp/official245k-{k}.json", "wb") as f:
        f.write(body)
    m0 = get_metrics()
    t0 = time.time()
    req = urllib.request.Request(BASE + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    wall = time.time() - t0
    m1 = get_metrics()
    itl = itl_sum(m1) - itl_sum(m0)
    n = d["usage"]["completion_tokens"]
    tps = (n - 1) / itl if itl > 0 else float("nan")
    return {"run": k, "completion": n, "itl_sum_s": round(itl, 3),
            "wall_s": round(wall, 2), "decode_tps": round(tps, 2)}


res = [run_once(k) for k in range(1, RUNS + 1)]
tps_list = sorted(r["decode_tps"] for r in res if r["completion"] > OUT - 8)
med = tps_list[len(tps_list) // 2]
print(json.dumps(res, indent=1))
print(f"OFFICIAL decode@245K median = {med:.2f} t/s  (star lines: 60/120/180/240)")
