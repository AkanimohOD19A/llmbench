"""Run the whole T4 benchmark unattended (Colab / Kaggle / any CUDA box).

    python t4_run.py                 # all variants, resumable: finished ones are skipped
    python t4_run.py --only vllm-awq-int4
    python t4_run.py --server-cmd "llmbench fake-server --port {port}" --only vllm-fp16   # dry run, no GPU

Per variant: start `vllm serve`, wait for /health, run the sweep, run the 50-question quiz, stop the server.
Everything lands in results-t4-<name>/ and data/quality-t4.csv; the end result is results-t4-all/report.html
and results-t4.zip. Logs are in logs/. A failed variant is logged and skipped, never fatal.
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORT = 8000
CONFIG = "bench.t4.yaml"
VARIANTS = [  # name must match bench.t4.yaml
    ("vllm-fp16", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("vllm-gptq-int8", "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8"),
    ("vllm-awq-int4", "Qwen/Qwen2.5-1.5B-Instruct-AWQ"),
]
# T4 = compute capability 7.5: no bfloat16, so float16. Short context keeps memory for the KV cache.
DEFAULT_SERVER = ("vllm serve {model} --served-model-name qwen --dtype half --max-model-len 4096 "
                  "--gpu-memory-utilization 0.85 --max-num-seqs {seqs} --port {port}")


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    Path("logs").mkdir(exist_ok=True)
    with open("logs/t4.log", "a") as f:
        f.write(line + "\n")


def llmbench(*args: str) -> list[str]:
    exe = shutil.which("llmbench")
    base = [exe] if exe else [sys.executable, "-c", "from llmbench.cli import app; app()"]
    return base + list(args)


def start_server(name: str, model: str, template: str, extra: str, seqs: int):
    cmd = template.format(model=model, port=PORT, seqs=seqs) + (" " + extra if extra else "")
    logf = open(f"logs/server-{name}.log", "w")
    proc = subprocess.Popen(shlex.split(cmd), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(300):  # up to 10 minutes: first run downloads the weights
        time.sleep(2)
        if proc.poll() is not None:
            tail = Path(f"logs/server-{name}.log").read_text()[-1500:]
            log(f"ERROR: server for {name} exited early. Last log lines:\n{tail}")
            return None
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            return proc
        except Exception:
            pass
    log(f"ERROR: server for {name} never became healthy")
    stop_server(proc)
    return None


def stop_server(proc) -> None:
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    time.sleep(8)  # let the GPU memory free up before the next model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="run just this variant name")
    ap.add_argument("--server-cmd", default=os.environ.get("VLLM_CMD", DEFAULT_SERVER),
                    help="command template with {model} and {port}")
    ap.add_argument("--extra", default=os.environ.get("VLLM_EXTRA", ""),
                    help="extra flags appended to the server command, e.g. '--enforce-eager'")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--tag", default="", help="name for a second run, e.g. hi: targets are then named <variant>-hi")
    ap.add_argument("--seqs", type=int, default=64, help="vLLM --max-num-seqs (most requests batched at once)")
    ap.add_argument("--no-quiz", action="store_true", help="skip the 50-question quiz")
    ap.add_argument("--force", action="store_true", help="re-run variants that already have results")
    a = ap.parse_args()
    a.tag = f"-{a.tag}" if a.tag else ""

    log("=== T4 run started ===")
    done = []
    for base, model in VARIANTS:
        if a.only and a.only != base:
            continue
        name = base + a.tag  # the target name in the yaml
        out = Path(f"results-t4-{name}")
        if (out / "results.csv").exists() and not a.force:
            log(f"{name}: results already exist, skipping (use --force to redo)")
            done.append(out)
            continue
        log(f"--- {name}: starting server ({model}) ---")
        proc = start_server(name, model, a.server_cmd, a.extra, a.seqs)
        if proc is None:
            continue
        try:
            r = subprocess.run(llmbench("run", a.config, "--target", name, "--out", str(out)),
                               stdout=open(f"logs/sweep-{name}.txt", "w"), stderr=subprocess.STDOUT)
            log(f"{name}: sweep finished (exit {r.returncode})")
            if not a.no_quiz:
                q = subprocess.run(llmbench("quality", name, f"http://127.0.0.1:{PORT}/v1", "data/questions.jsonl",
                                            "--model", "qwen", "--out", "data/quality-t4.csv"),
                                   capture_output=True, text=True)
                log(f"{name}: quiz finished (exit {q.returncode}) {q.stdout.strip().splitlines()[:1]}")
            if r.returncode == 0:
                done.append(out)
        finally:
            stop_server(proc)

    if done:
        subprocess.run(llmbench("merge", *map(str, done), "--config", a.config, "--out", f"results-t4{a.tag}-all"),
                       stdout=open("logs/merge.txt", "w"), stderr=subprocess.STDOUT)
        shutil.make_archive(f"results-t4{a.tag}", "zip", ".", f"results-t4{a.tag}-all")
        log(f"=== DONE: results-t4{a.tag}.zip (open results-t4{a.tag}-all/report.html) ===")
    else:
        log("=== nothing finished: see logs/server-*.log ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
