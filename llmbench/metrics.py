"""Metrics computed from raw per-token timestamps.

Everything in here is pure: feed it timestamps, get numbers. No network.

Definitions (all in seconds):
  TTFT  time to first token      = first_token_time - send_time
  ITL   inter-token latency      = gaps between consecutive tokens (pooled over requests for P99)
  TPOT  time per output token    = (last_token - first_token) / (n_tokens - 1)
  E2E   end-to-end latency       = last_token_time - send_time
  Goodput  requests/s that met BOTH the TTFT and the TPOT SLO (throughput counts everything)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NAN = float("nan")


@dataclass
class SLO:
    ttft_s: float = 1.0
    tpot_s: float = 0.1
    attainment: float = 0.95  # fraction of requests that must meet the SLO for a config to "pass"


@dataclass
class RequestRecord:
    t_send: float
    token_times: list[float] = field(default_factory=list)
    t_headers: float | None = None
    t_end: float | None = None
    n_out_reported: int | None = None  # server-reported completion_tokens, if any
    ok: bool = True
    error: str | None = None
    max_tokens: int = 0
    prompt_id: int = 0


def request_metrics(rec: RequestRecord) -> dict:
    """Per-request metrics from raw timestamps."""
    tt = np.asarray(rec.token_times, dtype=float)
    n = len(tt)
    if n == 0:
        return dict(ttft=NAN, tpot=NAN, e2e=NAN, itl=np.array([]), n_out=0)
    ttft = float(tt[0] - rec.t_send)
    itl = np.diff(tt)
    tpot = float((tt[-1] - tt[0]) / (n - 1)) if n > 1 else NAN
    e2e = float(tt[-1] - rec.t_send)
    return dict(ttft=ttft, tpot=tpot, e2e=e2e, itl=itl, n_out=n)


def meets_slo(rec: RequestRecord, slo: SLO) -> bool:
    if not rec.ok:
        return False
    m = request_metrics(rec)
    if m["n_out"] == 0 or m["ttft"] > slo.ttft_s:
        return False
    # a 1-token reply has no TPOT; it can only fail on TTFT
    return bool(np.isnan(m["tpot"]) or m["tpot"] <= slo.tpot_s)


def pct(values, q: float) -> float:
    a = np.asarray([v for v in values if v == v], dtype=float)  # drop NaN
    return float(np.percentile(a, q)) if a.size else NAN


def summarize(records: list[RequestRecord], wall_s: float, slo: SLO) -> dict:
    """Aggregate a run. `wall_s` is start-of-load to last completion (drain included)."""
    per = [request_metrics(r) for r in records]
    pooled_itl = np.concatenate([m["itl"] for m in per]) if per else np.array([])
    n_total = len(records)
    n_ok = sum(1 for r in records if r.ok and r.token_times)
    slo_ok = [r for r in records if meets_slo(r, slo)]
    tokens_all = sum(m["n_out"] for m in per)
    tokens_slo = sum(len(r.token_times) for r in slo_ok)
    wall = max(wall_s, 1e-9)
    return dict(
        n_requests=n_total,
        n_ok=n_ok,
        n_errors=n_total - n_ok,
        slo_attainment=(len(slo_ok) / n_total) if n_total else NAN,
        goodput_rps=len(slo_ok) / wall,
        throughput_rps=n_ok / wall,
        throughput_tok_s=tokens_all / wall,
        slo_tok_s=tokens_slo / wall,
        ttft_p50=pct([m["ttft"] for m in per], 50),
        ttft_p99=pct([m["ttft"] for m in per], 99),
        tpot_p50=pct([m["tpot"] for m in per], 50),
        tpot_p99=pct([m["tpot"] for m in per], 99),
        itl_p50=pct(pooled_itl, 50),
        itl_p99=pct(pooled_itl, 99),  # pooled over every gap of every request, not a mean of P99s
        e2e_p50=pct([m["e2e"] for m in per], 50),
        e2e_p99=pct([m["e2e"] for m in per], 99),
    )
