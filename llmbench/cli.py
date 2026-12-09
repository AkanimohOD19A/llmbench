"""llmbench CLI:  llmbench run bench.yaml  ->  results.csv + raw.jsonl + report.html"""
from __future__ import annotations

import asyncio
import csv
import json
from contextlib import nullcontext
from pathlib import Path

import typer
import yaml

from .fakeserver import run_fake_server
from .loadgen import Workload, run_closed_loop, warmup
from .metrics import SLO, summarize
from .naive import naive_closed_loop
from .report import best_per_target, build_report, read_csv

app = typer.Typer(add_completion=False, help="Streaming-aware LLM load tester and benchmark matrix.")

FIELDS = [
    "target", "engine", "quant", "concurrency", "wall_s", "repeats", "goodput_rps_min", "goodput_rps_max", "n_requests", "n_ok", "n_errors", "slo_attainment",
    "goodput_rps", "throughput_rps", "throughput_tok_s", "slo_tok_s", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99",
    "itl_p50", "itl_p99", "e2e_p50", "e2e_p99", "cost_per_hour", "cost_per_1m_slo_tokens",
]


async def _sweep(cfg: dict, out: Path) -> list[dict]:
    slo = SLO(**cfg.get("slo", {}))
    wl_cfg = cfg.get("workload", {})
    duration = float(wl_cfg.get("duration_s", 20))
    rows: list[dict] = []
    with open(out / "raw.jsonl", "w") as raw:
        for t in cfg["targets"]:
            fake = t.get("kind") == "fake"
            ctx = run_fake_server(**t.get("fake", {})) if fake else nullcontext(t.get("base_url"))
            with ctx as base_url:
                model = t.get("model", "model")
                await warmup(base_url, model, int(wl_cfg.get("warmup_requests", 2)))
                repeats = int(wl_cfg.get("repeats", 1))
                runs: dict = {c: [] for c in cfg["concurrency"]}  # concurrency -> [(records, wall_s), ...]
                # Interleaved rounds (c1, c2, c4, c1, c2, c4, ...): slow drift (thermal throttling, background
                # apps) is spread over every level instead of biasing whichever level ran last.
                for rep in range(repeats):
                    for conc in cfg["concurrency"]:
                        # same seed for every level within a round (fair comparison), new seed each round
                        wl = Workload(int(wl_cfg.get("seed", 0)) + rep, wl_cfg.get("max_tokens"))
                        typer.echo(f"  {t['name']}  concurrency={conc}  round {rep + 1}/{repeats} ...")
                        recs, wall = await run_closed_loop(base_url, model, int(conc), duration, wl)
                        runs[conc].append((recs, wall))
                        for r in recs:
                            raw.write(json.dumps(dict(
                                target=t["name"], concurrency=conc, round=rep, ok=r.ok, error=r.error,
                                max_tokens=r.max_tokens, n_out_reported=r.n_out_reported,
                                ttft_offsets=[x - r.t_send for x in r.token_times],
                            )) + "\n")
                for conc in cfg["concurrency"]:
                    # pool every request from every round: more samples, so P99 means something
                    all_recs = [r for recs, _ in runs[conc] for r in recs]
                    wall = sum(w for _, w in runs[conc])
                    s = summarize(all_recs, wall, slo)
                    per_round = [summarize(recs, w, slo)["goodput_rps"] for recs, w in runs[conc]]
                    cph = t.get("cost_per_hour")
                    rows.append(dict(
                        target=t["name"], engine=t.get("engine", ""), quant=t.get("quant", ""), concurrency=conc,
                        wall_s=wall, repeats=repeats, goodput_rps_min=min(per_round), goodput_rps_max=max(per_round),
                        cost_per_hour=cph if cph is not None else "",
                        cost_per_1m_slo_tokens=(cph / (s["slo_tok_s"] * 3600) * 1e6) if cph and s["slo_tok_s"] > 0 else "",
                        **s,
                    ))
    return rows


@app.command()
def run(
    config: Path = typer.Argument(..., help="bench.yaml"),
    out: Path = typer.Option(Path("results"), "--out", "-o", help="output directory"),
    no_report: bool = typer.Option(False, help="write CSV only"),
    target: str = typer.Option(None, "--target", "-t", help="run only the target with this name"),
):
    """Run the concurrency sweep for every target and write CSV + HTML report."""
    cfg = yaml.safe_load(config.read_text())
    if target:
        cfg["targets"] = [t for t in cfg["targets"] if t["name"] == target]
        if not cfg["targets"]:
            names = [t["name"] for t in yaml.safe_load(config.read_text())["targets"]]
            raise typer.BadParameter(f"no target named {target!r}; choose one of: {', '.join(names)}")
    out.mkdir(parents=True, exist_ok=True)
    rows = asyncio.run(_sweep(cfg, out))
    csv_path = out / "results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    slo = SLO(**cfg.get("slo", {}))
    typer.echo(f"\nwrote {csv_path}")
    if not no_report:
        q = cfg.get("quality_csv")
        html = build_report(csv_path, out / "report.html", slo, Path(q) if q else None, cfg.get("title", "LLM Inference Benchmark"))
        typer.echo(f"wrote {html}")
    typer.echo("\nBest config per target (meets SLO):")
    for b in best_per_target(read_csv(csv_path), slo.attainment):
        if b["best"]:
            r = b["best"]
            cost = f"  ${r['cost_per_1m_slo_tokens']:.3f}/1M tok" if r.get("cost_per_1m_slo_tokens") else ""
            typer.echo(f"  {b['target']:24s} concurrency={int(r['concurrency'])} goodput={r['goodput_rps']:.2f} rps{cost}")
        else:
            typer.echo(f"  {b['target']:24s} never meets the SLO")


@app.command("merge")
def merge_cmd(
    dirs: list[Path] = typer.Argument(..., help="result folders, each containing results.csv"),
    config: Path = typer.Option(..., "--config", "-c", help="the yaml used for the runs (for SLO, title, quality)"),
    out: Path = typer.Option(Path("results-all"), "--out", "-o"),
):
    """Combine several `run` outputs (e.g. one per quant) into one CSV and one report."""
    cfg = yaml.safe_load(config.read_text())
    rows: list[dict] = []
    for d in dirs:
        with open(d / "results.csv", newline="") as f:
            rows.extend(csv.DictReader(f))
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    q = cfg.get("quality_csv")
    slo = SLO(**cfg.get("slo", {}))
    html = build_report(csv_path, out / "report.html", slo, Path(q) if q else None, cfg.get("title", "LLM Inference Benchmark"))
    typer.echo(f"merged {len(rows)} rows from {len(dirs)} folders -> {csv_path}\nwrote {html}")


@app.command("report")
def report_cmd(
    results_csv: Path,
    out_html: Path = Path("report.html"),
    ttft: float = 1.0,
    tpot: float = 0.1,
    attainment: float = 0.95,
    quality_csv: Path = typer.Option(None),
):
    """Rebuild the HTML report from an existing results.csv."""
    build_report(results_csv, out_html, SLO(ttft, tpot, attainment), quality_csv)
    typer.echo(f"wrote {out_html}")


@app.command("fake-server")
def fake_server(port: int = 8000, slots: int = 4):
    """Run the fake engine on a fixed port (handy for poking at it with curl)."""
    import uvicorn

    from .fakeserver import make_app

    uvicorn.run(make_app(slots=slots), host="127.0.0.1", port=port)


@app.command("lie-demo")
def lie_demo(
    base_url: str = typer.Option(None, help="OpenAI-compatible URL ending in /v1; omit to use the fake engine"),
    model: str = "model",
    concurrency: int = 8,
    duration: float = 20.0,
    naive_threshold_s: float = 6.0,
    ttft_slo: float = 1.0,
    tpot_slo: float = 0.1,
    seed: int = 0,
):
    """Same load, two testers: the naive k6-style one vs the token-aware one."""
    slo = SLO(ttft_slo, tpot_slo)

    async def go(url: str):
        real_recs, wall = await run_closed_loop(url, model, concurrency, duration, Workload(seed))
        naive = await naive_closed_loop(url, model, concurrency, duration, Workload(seed), naive_threshold_s)
        return summarize(real_recs, wall, slo), naive

    ctx = nullcontext(base_url) if base_url else run_fake_server()
    with ctx as url:
        real, naive = asyncio.run(go(url))
    typer.echo(f"\n=== same load: concurrency={concurrency}, {duration:.0f}s ===")
    typer.echo("\nNAIVE (k6-style, whole-response timing)")
    typer.echo(f"  http_req_waiting p95 (TTFB) : {naive['waiting_p95'] * 1000:8.1f} ms   <- 'first byte is instant!'")
    typer.echo(f"  http_req_duration avg / p95 : {naive['duration_avg']:.2f} s / {naive['duration_p95']:.2f} s")
    typer.echo(f"  threshold p95 < {naive_threshold_s}s       : {naive['verdict']}")
    typer.echo(f"  corr(duration, response size): {naive['duration_vs_output_size_corr']:.2f}   <- it is measuring output LENGTH")
    typer.echo("\nTOKEN-AWARE (llmbench)")
    typer.echo(f"  TTFT p50 / p99              : {real['ttft_p50']:.2f} s / {real['ttft_p99']:.2f} s")
    typer.echo(f"  TPOT p99                    : {real['tpot_p99'] * 1000:.1f} ms")
    typer.echo(f"  ITL p99 (pooled)            : {real['itl_p99'] * 1000:.1f} ms")
    typer.echo(f"  requests meeting SLO        : {real['slo_attainment']:.0%}  (TTFT<={ttft_slo}s, TPOT<={tpot_slo * 1000:.0f}ms)")
    typer.echo(f"  throughput vs goodput       : {real['throughput_rps']:.2f} vs {real['goodput_rps']:.2f} req/s")
    if base_url is None:
        typer.echo("\n(fake engine: a simulation for reproducibility, not a real model)")


@app.command("quality")
def quality_cmd(
    target: str,
    base_url: str,
    questions: Path,
    model: str = "model",
    perplexity: float = typer.Option(None, help="from llama-perplexity"),
    out: Path = Path("data/quality.csv"),
):
    """Run the accuracy eval and append a row to quality.csv (target, perplexity, accuracy, n)."""
    from .quality import eval_accuracy

    res = asyncio.run(eval_accuracy(base_url, model, questions))
    new = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["target", "perplexity", "accuracy", "n"])
        w.writerow([target, "" if perplexity is None else perplexity, res["accuracy"], res["n"]])
    typer.echo(f"{target}: accuracy {res['accuracy']:.1%} ({res['correct']}/{res['n']}) -> {out}")
    for q, a, got in res["misses"][:15]:
        typer.echo(f"  missed: {q}  expected={a!r}  got={got!r}")


if __name__ == "__main__":
    app()
