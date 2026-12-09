"""The 'k6-style' tester: the thing the break-it demo shows to be misleading.

It does what a default HTTP load test does with an LLM endpoint:
  * treats one request as one opaque HTTP call,
  * reads the whole body, then reports http_req_duration (total) and http_req_waiting (TTFB),
  * judges pass/fail on a single latency percentile threshold.
It has no idea tokens exist.
"""
from __future__ import annotations

import asyncio
import time

import httpx
import numpy as np

from .loadgen import Workload


async def naive_closed_loop(
    base_url: str, model: str, concurrency: int, duration_s: float, workload: Workload, threshold_s: float
) -> dict:
    durations: list[float] = []
    waiting: list[float] = []
    body_bytes: list[int] = []
    errors = 0
    t0 = time.perf_counter()
    deadline = t0 + duration_s

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency + 2)) as client:

        async def worker() -> None:
            nonlocal errors
            while time.perf_counter() < deadline:
                _, prompt, mt = workload.next()
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": mt,
                    "temperature": 0,
                    "stream": True,
                }
                t_start = time.perf_counter()
                try:
                    async with client.stream("POST", f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=300) as r:
                        t_hdr = time.perf_counter()
                        body = await r.aread()  # k6 reads the body and does not look inside
                        t_end = time.perf_counter()
                        if r.status_code != 200:
                            errors += 1
                            continue
                except Exception:  # noqa: BLE001
                    errors += 1
                    continue
                waiting.append(t_hdr - t_start)
                durations.append(t_end - t_start)
                body_bytes.append(len(body))

        await asyncio.gather(*(worker() for _ in range(concurrency)))

    wall = time.perf_counter() - t0
    d = np.asarray(durations)
    w = np.asarray(waiting)
    corr = float(np.corrcoef(d, body_bytes)[0, 1]) if len(d) > 2 else float("nan")
    p95 = float(np.percentile(d, 95)) if d.size else float("nan")
    return dict(
        n_requests=int(d.size),
        errors=errors,
        rps=d.size / wall,
        duration_avg=float(d.mean()) if d.size else float("nan"),
        duration_p95=p95,
        waiting_p95=float(np.percentile(w, 95)) if w.size else float("nan"),  # k6 http_req_waiting
        duration_vs_output_size_corr=corr,
        threshold_s=threshold_s,
        verdict="PASS" if p95 <= threshold_s else "FAIL",
    )
