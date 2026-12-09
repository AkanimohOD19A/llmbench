"""Tiny accuracy eval against an OpenAI-compatible endpoint (non-streaming, temperature 0).

Questions live in a JSONL file: {"q": "...", "a": "expected answer"}; alternatives are written "x|y".
Scoring: the expected answer must appear as a whole word/number in the reply (accents ignored), so "12"
does not match "112" and "bern" does not match "bernard". It is lenient about extra words around the answer.
Perplexity is NOT computed here: run llama.cpp's `llama-perplexity` and pass the number to the CLI.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import httpx


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9.]+", " ", s).strip(" .")


def matches(expected: str, reply: str) -> bool:
    """True if any '|'-separated alternative of `expected` appears in `reply` as whole words."""
    text = " " + _norm(reply) + " "
    for alt in expected.split("|"):
        a = _norm(alt)
        # not glued to other letters/digits, and not part of a decimal like 12.5 or 0.12
        if a and re.search(rf"(?<![a-z0-9])(?<![0-9]\.){re.escape(a)}(?![a-z0-9])(?!\.[0-9])", text):
            return True
    return False


async def eval_accuracy(base_url: str, model: str, questions_path: Path, max_tokens: int = 32) -> dict:
    qs = [json.loads(line) for line in Path(questions_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    correct, misses = 0, []
    async with httpx.AsyncClient(timeout=300) as client:
        for item in qs:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": item["q"] + " Reply with only the final answer."}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "seed": 0,
            }
            r = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
            reply = r.json()["choices"][0]["message"]["content"]
            if matches(item["a"], reply):
                correct += 1
            else:
                misses.append((item["q"], item["a"], reply.strip()[:70]))
    n = len(qs)
    return dict(n=n, correct=correct, accuracy=correct / n if n else float("nan"), misses=misses)
