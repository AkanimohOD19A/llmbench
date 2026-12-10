# llmbench: an LLM inference benchmark lab

![smoke test](https://github.com/AkanimohOD19A/llmbench/actions/workflows/smoke.yml/badge.svg)

A streaming-aware load tester and benchmark matrix that answers one question:

> **Which engine and quantization meets my latency target at the lowest cost?**

Run `llmbench run bench.yaml` and get a CSV plus an HTML report: goodput-versus-concurrency curves per setup, the cheapest configuration that meets your SLO, and a quality-versus-quantization chart.

## What it found

All results use one model (Qwen2.5-1.5B-Instruct), one 4-thread CPU (Windows PC, no GPU) and one free Colab T4 GPU. They show the method working; they are not a general ranking. Prices are **notional** ($0.04/h CPU, $0.35/h T4), used to compare setups with each other, not real bills.

The "served well" standard (SLO) for the CPU and GPU runs: first word within 2 s, at most 0.2 s per word after that, and a setup passes when at least 95% of requests meet both.

### 1. A conventional load test misreports streamed latency

Same load (4 users, 60 s, llama.cpp on CPU), two testers:

| | Naive (k6-style) | Token-aware (llmbench) |
| --- | --- | --- |
| Time to first byte, p95 | 194 ms ("instant") | |
| Time to first token, p50 / p99 | | 0.77 s / 1.78 s |
| Whole-response time, avg / p95 | 19.6 s / 44.5 s | |
| Correlation of that time with answer length | 0.99 | |
| Requests meeting a strict SLO (1 s first word, 100 ms per word) | not visible | 0% |

The server sends headers before the first word exists, so the "first byte" is a handshake. The whole-response time mostly measures how long the answer is. Reproduce it with `llmbench lie-demo`.

### 2. Quantization on CPU (llama.cpp, overnight run, 5 interleaved rounds)

| Version | Users served well | Good requests/s | Cost per 1M good tokens (notional) | Perplexity (lower is better) | Quiz (50 questions) |
| --- | --- | --- | --- | --- | --- |
| Q4_K_M | 4 | 0.57 | $0.345 | 10.12 (+4.6% vs Q8) | 96% |
| Q5_K_M | 3 | 0.31 | $0.675 | 9.79 (+1.3% vs Q8) | 96% |
| Q8_0 | 1 | 0.17 | $1.203 | 9.67 (best of the three) | 96% |

- A repeat of Q4 at the end of the night matched the first Q4 run within about 6% up to 4 users, so the machine did not drift.
- Q4 held the standard up to 4 users, Q5 up to 3, Q8 only at 1. At 6 users all three collapsed (15% to 23% of requests served well).
- Perplexity separates the versions; a 50-question quiz does not (48/50 each, within noise).
- Unexplained: Q8 collapsed at 3 users (about 5% served well) in all five rounds, then recovered to 90% at 4 users. It repeated, so it is not random noise.
- Perplexity is relative to Q8, not to the unquantized model. 5 users was not tested, so Q4's true peak may lie between 4 and 6.

### 3. The same model on a free T4 GPU (vLLM)

| Version | Time per word, 1 user | Good requests/s at 128 users (best load tested) | Cost per 1M good tokens (notional) | Served well at 256 users | Quiz (50 questions) |
| --- | --- | --- | --- | --- | --- |
| 16-bit (FP16) | 18 ms | 38.7 | $0.058 | 38% | 96% |
| 8-bit (GPTQ-Int8) | 10 ms | 36.3 | $0.059 | 40% | 96% |
| 4-bit (AWQ) | 8 ms | 39.3 | $0.058 | 57% | 90% |

- Every GPU version held the standard up to 128 users (100% of requests served well). At 256 users it failed: the GPU kept finishing about 37 to 42 requests per second, but the queue pushed the wait for the first word past 2 s. The knee lies between 128 and 256 users; nothing was tested in between.
- At its best load the GPU served about 60 to 70 times more good requests per second than the CPU's best (36 to 39 vs 0.57), for about 9 times the notional hourly price. Per million good tokens that is about $0.058 vs $0.345.
- 4-bit is more than twice as fast as 16-bit with one user, but its lead shrinks to about 14% at 64 users and about 2% at 128, where all three cost about the same per good token. Why is untested.
- The 128 and 256 user points come from a second run with a larger batch cap (`--max-num-seqs 256`); the 64-user point matched the first run within about 2%.
- The 4-bit quiz score (45/50) is within noise of the others (the 95% ranges overlap); it is not evidence of a quality loss. Perplexity was **not** measured on the GPU.
- Engine and hardware changed together (llama.cpp on CPU, vLLM on GPU), so the speed-up cannot be attributed to the engine alone. It is also not tested whether the GPU or the single-process load generator is the limit near 40 requests/s.

## What it will not claim

- That any of this holds for other models or other machines.
- Real dollar costs.
- That vLLM, rather than the GPU, explains the GPU speed-up.
- Anything about GPU quality loss from perplexity (not measured).

## How it works

```
bench.yaml -> pretend customers (1..N at once) -> engine (OpenAI-compatible streaming API)
           -> per-token timestamps -> TTFT / TPOT / ITL / goodput -> results.csv + report.html
```

- **TTFT**: time to first token (the pause). **TPOT**: average time per output token after the first (the pace). **ITL**: gaps between tokens (pooled across requests for the P99).
- **Goodput**: requests per second that met both the TTFT and TPOT limits, as opposed to throughput, which counts everything served.
- Load is closed-loop (N users each sending the next request when the last finishes). Rounds are interleaved across concurrency levels and pooled, with best/worst round shown as error bars.
- Quality: perplexity from `llama-perplexity` on WikiText-2 (512 context), and a 50-question accuracy quiz reported with a Wilson 95% interval.

Built from scratch: the metrics, the streaming client, the load generator, a fake engine for testing, a symmetric/asymmetric INT8/INT4 quantizer (`llmbench/scratch/quant.py`) and a toy continuous-batching scheduler (`llmbench/scratch/scheduler.py`). The quantizer and scheduler are learning exercises; the measured quantizations come from llama.cpp, GPTQ and AWQ.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
llmbench run bench.smoke.yaml --out results-smoke      # ~40 s against the built-in fake engine, no model needed
llmbench lie-demo                                      # the break-it demo on the fake engine
```

The fake engine is a simulation for reproducibility, not a real model.

### Real CPU run (llama.cpp)

1. Download a `llama-server` release from llama.cpp and the GGUF files for Qwen2.5-1.5B-Instruct (Q4_K_M, Q5_K_M, Q8_0) into `models/`.
2. Start one server: `llama-server -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf -np 4 -c 4096 --port 8081`
3. Run: `llmbench run bench.night.yaml --target llamacpp-q4_k_m --out results-q4`
4. Quality: `llama-perplexity -m <gguf> -f data/wikitext-2-raw/wiki.test.raw -c 512 --chunks 160 -t 4`, then `llmbench quality llamacpp-q4_k_m http://127.0.0.1:8081/v1 data/questions.jsonl --perplexity <value> --out data/quality-night.csv`
5. `overnight.ps1` automates all of this for every version (Windows PowerShell).

WikiText-2 is not included; download the raw test split into `data/wikitext-2-raw/`.

### Real GPU run (free T4)

Open `llmbench_t4.ipynb` in Colab (T4 runtime), upload the project zip, and run the cells. `t4_run.py` starts vLLM for each version, runs the sweep and the quiz, and zips the results. `bench.t4.hi.yaml` pushes the load to 128 and 256 users.

## Results in this repo

`published/` holds the CSVs and HTML reports behind the numbers above: `overnight/` (CPU), `gpu-t4/` and `quality/`. Open a `report.html` in a browser.

## Layout

```
llmbench/            package: metrics, client, loadgen, fakeserver, naive, quality, report, cli
llmbench/scratch/    from-scratch quantizer and batching scheduler
bench.*.yaml         run configurations (smoke, cpu, night, t4, t4.hi)
t4_run.py            unattended GPU run
overnight.ps1        unattended CPU run (Windows)
data/questions.jsonl the 50-question quiz
tests/               pytest suite (metrics, quantizer, scheduler, smoke, quality, report)
```

## Notes

- On Windows, short sleeps are rounded to about 15.6 ms ticks, which distorts the fake engine's fast token timings; the smoke config uses slower tokens for that reason.
- The CI job runs the tests and the fake-engine smoke run on every push.

## Roadmap

- Loads between 128 and 256 users on the GPU to pin down the knee, and a check on whether the load generator limits it.
- Perplexity for the GPU versions with one consistent method.
- Same engine on both kinds of hardware, to separate engine from hardware.
- A "required load" setting so the report answers "cheapest setup at X users".

## Write-up

- Plain-language explainer: (link to the blog)
- Posts: "Your LLM load test is lying to you" and "Q4 vs Q8 on a $0 box: what you actually lose" (links to add).

## License

MIT. See [LICENSE](LICENSE).