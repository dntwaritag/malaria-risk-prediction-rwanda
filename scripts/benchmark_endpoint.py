"""Latency and cost benchmark for the scoring API (local server or the deployed endpoint).

    python scripts/benchmark_endpoint.py --url http://127.0.0.1:8080 --label local
    python scripts/benchmark_endpoint.py --url https://<id>.execute-api.eu-west-1.amazonaws.com --label aws --memory-mb 1024 --cold

Measures: /health, /api/clusters, and /api/score for 1 and 100 records (sequential requests, p50/p95/p99), the first
request as a cold-start sample (``--cold``: run after the service has been idle for 15+ minutes), and a cost estimate
for AWS Lambda + API Gateway from the measured mean duration. Writes reports/latency_benchmark_<label>.json.
Prices are list prices and must be checked against the current AWS price list for your region.
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

import httpx

LAMBDA_GB_SECOND = 0.0000166667      # USD per GB-second (x86)
LAMBDA_PER_MILLION = 0.20            # USD per million requests
APIGW_HTTP_PER_MILLION = 1.00        # USD per million requests (list price, first 300M; some regions are higher)


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def timeit(fn, n):
    out = []
    for _ in range(n):
        t = time.perf_counter(); r = fn(); out.append((time.perf_counter() - t) * 1000)
        assert r.status_code == 200, (r.status_code, r.text[:200])
    return {"n": n, "p50_ms": round(pct(out, 50), 1), "p95_ms": round(pct(out, 95), 1), "p99_ms": round(pct(out, 99), 1),
            "mean_ms": round(st.mean(out), 1), "max_ms": round(max(out), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--label", default="run"); ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--memory-mb", type=int, default=1024); ap.add_argument("--cold", action="store_true")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.url.rstrip("/"), timeout=60)
    res = {"url_label": a.label, "note": "sequential requests from one client; network time included"}
    if a.cold:
        t = time.perf_counter(); r = c.get("/health"); res["first_request_cold_ms"] = round((time.perf_counter() - t) * 1000, 1); res["first_request_status"] = r.status_code
    tpl = c.get("/api/template.csv").text.strip().splitlines()
    cols = tpl[0].split(","); row = tpl[1].split(",") if len(tpl) > 1 else ["1"] * len(cols)
    rec = {k: (float(v) if v not in ("", None) else None) for k, v in zip(cols, row)}
    one = {"records": [rec]}; hundred = {"records": [rec] * 100}
    timeit(lambda: c.get("/health"), 3)  # warm-up
    res["health"] = timeit(lambda: c.get("/health"), a.n)
    res["clusters"] = timeit(lambda: c.get("/api/clusters"), a.n)
    res["score_1_record"] = timeit(lambda: c.post("/api/score", json=one), a.n)
    res["score_100_records"] = timeit(lambda: c.post("/api/score", json=hundred), max(10, a.n // 5))
    mean_s = res["score_1_record"]["mean_ms"] / 1000
    gb = a.memory_mb / 1024
    per_req = mean_s * gb * LAMBDA_GB_SECOND + LAMBDA_PER_MILLION / 1e6 + APIGW_HTTP_PER_MILLION / 1e6
    res["cost_estimate"] = {"memory_mb": a.memory_mb, "basis": "mean /api/score latency (includes client network time, so slightly conservative)",
                            "usd_per_1000_requests": round(per_req * 1000, 5), "usd_per_million_requests": round(per_req * 1e6, 2),
                            "free_tier_note": "Lambda free tier (1M requests, 400,000 GB-s per month) covers light research use"}
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/latency_benchmark_{a.label}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
