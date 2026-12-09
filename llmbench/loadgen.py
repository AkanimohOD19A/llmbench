"""Workload and load generators (closed-loop concurrency sweep and open-loop Poisson arrivals)."""
from __future__ import annotations

import asyncio
import random
import time

import httpx

from .client import stream_chat
from .metrics import RequestRecord

PROMPTS = [
    "Explain how a hash map works.",
    "Write a short story about a lighthouse keeper.",
    "What are the main causes of inflation?",
    "Summarise the plot of Romeo and Juliet.",
    "Give me five tips for learning a new language.",
    "Describe the water cycle in detail.",
    "How does a bank reconcile its accounts?",
    "Write a Python function that reverses a linked list.",
    "What is the difference between TCP and UDP?",
    "Explain gradient descent to a beginner.",
    "List the pros and cons of remote work.",
    "Describe how a transformer model processes text.",
]


class Workload:
    """Seeded prompt + output-length sampler. Variable lengths are the point: they are what
    breaks naive latency numbers."""

    def __init__(self, seed: int = 0, max_tokens_choices: list[int] | None = None):
        self.rng = random.Random(seed)
        self.choices = max_tokens_choices or [16, 64, 256]

    def next(self) -> tuple[int, str, int]:
        pid = self.rng.randrange(len(PROMPTS))
        return pid, PROMPTS[pid], self.rng.choice(self.choices)


def _client(max_conn: int | None) -> httpx.AsyncClient:
    return httpx.AsyncClient(limits=httpx.Limits(max_connections=max_conn, max_keepalive_connections=max_conn))


async def warmup(base_url: str, model: str, n: int = 2) -> None:
    async with _client(4) as c:
        for _ in range(n):
            await stream_chat(c, base_url, model, "Say hello.", 8)


async def run_closed_loop(
    base_url: str, model: str, concurrency: int, duration_s: float, workload: Workload
) -> tuple[list[RequestRecord], float]:
    """`concurrency` workers each send a request, wait for it to finish, and send the next.
    Stops issuing at `duration_s`, then drains in-flight requests. Returns (records, wall_s)."""
    records: list[RequestRecord] = []
    t0 = time.perf_counter()
    deadline = t0 + duration_s

    async with _client(concurrency + 2) as client:

        async def worker() -> None:
            while time.perf_counter() < deadline:
                pid, prompt, mt = workload.next()
                records.append(await stream_chat(client, base_url, model, prompt, mt, pid))

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    return records, time.perf_counter() - t0


async def run_open_loop(
    base_url: str, model: str, rate_rps: float, duration_s: float, workload: Workload, seed: int = 0
) -> tuple[list[RequestRecord], float]:
    """Poisson arrivals at `rate_rps`, independent of how fast the server answers.
    Unlike closed loop, a slow server cannot slow the arrivals down (no coordinated omission)."""
    rng = random.Random(seed + 1)
    records: list[RequestRecord] = []
    tasks: list[asyncio.Task] = []
    t0 = time.perf_counter()

    async with _client(None) as client:

        async def one() -> None:
            pid, prompt, mt = workload.next()
            records.append(await stream_chat(client, base_url, model, prompt, mt, pid))

        next_t = 0.0
        while next_t < duration_s:
            delay = t0 + next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one()))
            next_t += rng.expovariate(rate_rps)
        await asyncio.gather(*tasks)
    return records, time.perf_counter() - t0
