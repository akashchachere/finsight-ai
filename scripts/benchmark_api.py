"""Measure API latency (p50/p95) so your resume can quote a real number.
    uvicorn api.main:app &   then   python -m scripts.benchmark_api [--n 50]
"""
import argparse
import statistics
import time

import requests

from dashboards.api_client import API_URL


def timed(url, n):
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        ms.append((time.perf_counter() - t) * 1000)
    ms.sort()
    return statistics.median(ms), ms[int(0.95 * (len(ms) - 1))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    n = ap.parse_args().n
    sym = requests.get(f"{API_URL}/stocks", params={"limit": 1}, timeout=30).json()[0]["symbol"]
    endpoints = ["/health", "/stocks", f"/stocks/{sym}", f"/stocks/{sym}/prices?limit=250",
                 f"/stocks/{sym}/analytics?days=250", "/market/overview", f"/predict/{sym}", "/anomalies"]
    print(f"{n} sequential requests per endpoint against {API_URL}\n")
    print(f"| {'endpoint':<40} | p50 ms | p95 ms |\n|{'-' * 42}|--------|--------|")
    for e in endpoints:
        p50, p95 = timed(API_URL + e, n)
        print(f"| {e:<40} | {p50:6.1f} | {p95:6.1f} |")
