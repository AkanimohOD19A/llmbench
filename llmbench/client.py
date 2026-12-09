"""Async streaming client for any OpenAI-compatible /v1/chat/completions endpoint.

Works unchanged against llama-server, Ollama (/v1), vLLM, and the built-in fake server.
It timestamps every streamed content chunk with time.perf_counter().
"""
from __future__ import annotations

import json
import time

import httpx

from .metrics import RequestRecord


async def stream_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    prompt_id: int = 0,
    timeout: float = 300.0,
) -> RequestRecord:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    rec = RequestRecord(t_send=time.perf_counter(), max_tokens=max_tokens, prompt_id=prompt_id)
    try:
        async with client.stream(
            "POST", f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=timeout
        ) as resp:
            rec.t_headers = time.perf_counter()
            if resp.status_code != 200:
                await resp.aread()
                rec.ok = False
                rec.error = f"HTTP {resp.status_code}"
            else:
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    usage = obj.get("usage")
                    if usage:
                        rec.n_out_reported = usage.get("completion_tokens")
                    for choice in obj.get("choices", []):
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            # NOTE: one SSE chunk is usually one token, but not guaranteed.
                            # Compare len(token_times) with n_out_reported to detect batching.
                            rec.token_times.append(time.perf_counter())
    except Exception as exc:  # noqa: BLE001 - a failed request is data, not a crash
        rec.ok = False
        rec.error = f"{type(exc).__name__}: {exc}"
    rec.t_end = time.perf_counter()
    if rec.ok and not rec.token_times:
        rec.ok = False
        rec.error = rec.error or "no tokens received"
    return rec
