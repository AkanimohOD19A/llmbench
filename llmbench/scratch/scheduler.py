"""Toy simulator: static batching vs continuous batching.

Time model: one decode step for a batch of b sequences costs  base + per_seq * b  seconds,
and admitting a request costs `prefill` seconds. Every sequence in the batch emits one token per step.
  static     : wait for a batch, run until the LONGEST sequence finishes, only then admit more.
               Finished sequences keep their slot (and keep costing step time).
  continuous : after every step, finished sequences leave and waiting ones join immediately.
Output is a list of RequestRecord, so llmbench.metrics works on it unchanged.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from ..metrics import SLO, RequestRecord, summarize


@dataclass
class Req:
    id: int
    arrival: float
    out_len: int


def make_requests(n: int = 200, rate: float = 1.0, seed: int = 0, lengths=(16, 64, 256)) -> list[Req]:
    rng = random.Random(seed)
    t, out = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        out.append(Req(i, t, rng.choice(lengths)))
    return out


def simulate(
    reqs: list[Req], policy: str = "continuous", max_batch: int = 8, base: float = 0.02, per_seq: float = 0.002,
    prefill: float = 0.03,
) -> list[RequestRecord]:
    reqs = sorted(reqs, key=lambda r: r.arrival)
    recs = {r.id: RequestRecord(t_send=r.arrival, max_tokens=r.out_len) for r in reqs}
    pending = list(reqs)
    t = 0.0

    def step_cost(b: int) -> float:
        return base + per_seq * b

    if policy == "continuous":
        running: list[tuple[Req, int]] = []  # (req, tokens_left)
        while pending or running:
            while pending and pending[0].arrival <= t and len(running) < max_batch:
                r = pending.pop(0)
                t += prefill
                running.append((r, r.out_len))
            if not running:
                t = max(t, pending[0].arrival)
                continue
            t += step_cost(len(running))
            nxt = []
            for r, left in running:
                recs[r.id].token_times.append(t)
                if left - 1 > 0:
                    nxt.append((r, left - 1))
            running = nxt
    elif policy == "static":
        while pending:
            t = max(t, pending[0].arrival)
            batch = []
            while pending and pending[0].arrival <= t and len(batch) < max_batch:
                batch.append(pending.pop(0))
            t += prefill * len(batch)
            for step in range(max(r.out_len for r in batch)):
                t += step_cost(len(batch))  # padded: finished sequences still occupy the batch
                for r in batch:
                    if step < r.out_len:
                        recs[r.id].token_times.append(t)
    else:
        raise ValueError("policy must be 'static' or 'continuous'")

    for rec in recs.values():
        rec.t_end = rec.token_times[-1]
    return list(recs.values())


if __name__ == "__main__":
    slo = SLO(ttft_s=1.0, tpot_s=0.05)
    reqs = make_requests(rate=1.0)
    for policy in ("static", "continuous"):
        recs = simulate(reqs, policy)
        wall = max(r.t_end for r in recs)
        s = summarize(recs, wall, slo)
        print(
            f"{policy:10s} goodput={s['goodput_rps']:.2f} req/s  attainment={s['slo_attainment']:.0%}  "
            f"ttft_p99={s['ttft_p99']:.2f}s  tpot_p99={s['tpot_p99'] * 1000:.1f}ms"
        )
