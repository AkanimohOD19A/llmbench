"""A fake OpenAI-compatible streaming server that behaves like a batching LLM engine.

NOT a real model. It exists so the tool, the tests and CI can run in seconds with no GPU,
and so the break-it demo is reproducible. Behaviour:
  * `slots` requests decode at once; the rest wait in a queue (so TTFT grows past saturation).
  * each token takes base_itl * (1 + contention * (active - 1)) (more batch -> slower tokens).
  * output length is random up to max_tokens (variable-length output).
  * response headers are sent immediately, before the request even gets a slot.
"""
from __future__ import annotations

import asyncio
import json
import random
import socket
import threading
import time
from contextlib import contextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def make_app(
    slots: int = 4,
    base_ttft: float = 0.05,
    base_itl: float = 0.02,
    contention: float = 0.04,
    seed: int = 0,
) -> FastAPI:
    app = FastAPI()
    rng = random.Random(seed)
    sem = asyncio.Semaphore(slots)
    state = {"active": 0}

    def chunk(content: str | None = None, finish: str | None = None, usage: dict | None = None) -> str:
        obj = {"object": "chat.completion.chunk", "choices": []}
        if content is not None or finish is not None:
            obj["choices"] = [{"index": 0, "delta": {"content": content} if content else {}, "finish_reason": finish}]
        if usage is not None:
            obj["usage"] = usage
        return f"data: {json.dumps(obj)}\n\n"

    async def tokens(n: int):
        async with sem:
            state["active"] += 1
            try:
                await asyncio.sleep(base_ttft)
                for i in range(n):
                    await asyncio.sleep(base_itl * (1 + contention * (state["active"] - 1)))
                    yield f"tok{i} "
            finally:
                state["active"] -= 1

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        body = await request.json()
        max_tokens = int(body.get("max_tokens", 64))
        n = max(1, int(rng.uniform(0.2, 1.0) * max_tokens))

        if body.get("stream"):

            async def gen():
                yield ": connected\n\n"  # SSE comment: puts bytes on the wire at once, before any queueing
                async for t in tokens(n):
                    yield chunk(t)
                yield chunk(finish="stop")
                yield chunk(usage={"completion_tokens": n})
                yield "data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        text = "".join([t async for t in tokens(n)])
        return JSONResponse(
            {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": {"completion_tokens": n}}
        )

    @app.get("/health")
    async def health():
        return {"ok": True, "t": time.time()}

    return app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def run_fake_server(**params):
    """Start the fake server in a background thread; yields its base URL (ending in /v1)."""
    port = _free_port()
    config = uvicorn.Config(make_app(**params), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("fake server failed to start")
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
