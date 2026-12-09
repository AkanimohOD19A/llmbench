"""CSV -> self-contained-ish HTML report (Plotly via CDN) and the 'cheapest config that meets SLO' table."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import plotly.graph_objects as go
from jinja2 import Template


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in ("target", "engine", "quant"):
                continue
            try:
                r[k] = float(v) if v != "" else None
            except ValueError:
                pass
    return rows


def best_per_target(rows: list[dict], attainment: float) -> list[dict]:
    """For each target: the lowest-cost row that meets the SLO attainment threshold
    (highest goodput if no cost was given). Targets that never meet it get best=None."""
    by_t: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_t[r["target"]].append(r)
    out = []
    for t, rs in by_t.items():
        ok = [r for r in rs if r["slo_attainment"] is not None and r["slo_attainment"] >= attainment]
        if not ok:
            out.append(dict(target=t, best=None))
            continue
        with_cost = [r for r in ok if r.get("cost_per_1m_slo_tokens")]
        best = min(with_cost, key=lambda r: r["cost_per_1m_slo_tokens"]) if with_cost else max(ok, key=lambda r: r["goodput_rps"])
        out.append(dict(target=t, best=best))
    return out


def _line_fig(rows, y, title, ylabel, ylog=False, yrange=None, err=None):
    fig = go.Figure()
    by_t: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_t[r["target"]].append(r)
    for t, rs in by_t.items():
        rs = sorted(rs, key=lambda r: r["concurrency"])
        trace = go.Scatter(x=[r["concurrency"] for r in rs], y=[r[y] for r in rs], mode="lines+markers", name=t)
        if err and all(r.get(err[0]) is not None and r.get(err[1]) is not None for r in rs):
            # error bars = best and worst single round, so run-to-run spread is visible
            trace.error_y = dict(type="data", symmetric=False,
                                 array=[max(r[err[1]] - r[y], 0) for r in rs],
                                 arrayminus=[max(r[y] - r[err[0]], 0) for r in rs])
        fig.add_trace(trace)
    fig.update_layout(title=title, xaxis_title="concurrency", yaxis_title=ylabel, template="plotly_white",
                      yaxis_type="log" if ylog else "linear", height=420, margin=dict(l=50, r=20, t=50, b=50))
    if yrange:
        fig.update_yaxes(range=yrange)
    return fig


def _quality_fig(qrows):
    """Perplexity (sensitive) and quiz accuracy with a 95% interval (coarse on purpose).
    A target without a perplexity (e.g. a vLLM variant, where llama-perplexity does not apply) still gets
    its accuracy point; the perplexity panel simply leaves it out."""
    from plotly.subplots import make_subplots

    latest: dict[str, dict] = {}
    for r in qrows:  # a re-run of the same target replaces the earlier row
        if r.get("accuracy") is not None:
            latest[r["target"]] = r
    rows = list(latest.values())
    if not rows:
        return None
    prow = [r for r in rows if r.get("perplexity") is not None]
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Perplexity on WikiText-2 (lower is better)", "Quiz accuracy, 95% interval (higher is better)"))
    if prow:
        best = min(r["perplexity"] for r in prow)
        fig.add_trace(go.Scatter(
            x=[r["target"] for r in prow], y=[r["perplexity"] for r in prow], mode="markers+text", marker=dict(size=13),
            text=[f"{r['perplexity']:.2f}" + ("" if r["perplexity"] == best else f" (+{(r['perplexity'] / best - 1) * 100:.1f}%)")
                  for r in prow], textposition="top center", showlegend=False), row=1, col=1)
    ints = [_wilson(r["accuracy"], int(r.get("n") or 0)) for r in rows]
    fig.add_trace(go.Scatter(
        x=[r["target"] for r in rows], y=[r["accuracy"] * 100 for r in rows], mode="markers+text", marker=dict(size=13),
        text=[f"{r['accuracy'] * 100:.0f}% (n={int(r.get('n') or 0)})" for r in rows], textposition="top center",
        error_y=dict(type="data", symmetric=False,
                     array=[(hi - r["accuracy"]) * 100 for (lo, hi), r in zip(ints, rows)],
                     arrayminus=[(r["accuracy"] - lo) * 100 for (lo, hi), r in zip(ints, rows)]),
        showlegend=False), row=1, col=2)
    fig.update_yaxes(title_text="perplexity", row=1, col=1)
    fig.update_yaxes(title_text="accuracy %", row=1, col=2)
    fig.update_layout(title="Quality vs quantization", template="plotly_white", height=440,
                      margin=dict(l=50, r=20, t=80, b=50))
    return fig


def _wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion: honest error bars for a small quiz."""
    if n <= 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0.0), min(c + h, 1.0)


PAGE = Template("""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }}</title>
<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{border-bottom:1px solid #ddd;padding:.4rem .5rem;text-align:right}
th:first-child,td:first-child{text-align:left}.muted{color:#666;font-size:.85rem}</style></head><body>
<h1>{{ title }}</h1>
<p class="muted">SLO: TTFT &le; {{ slo.ttft_s }}s and TPOT &le; {{ slo.tpot_s }}s; a config "meets SLO" when &ge; {{ (slo.attainment*100)|round|int }}% of requests do.</p>
<h2>Cheapest config that meets the SLO</h2>
<table><tr><th>target</th><th>concurrency</th><th>goodput req/s</th><th>SLO attainment</th><th>TTFT p99 s</th><th>TPOT p99 ms</th><th>$ / 1M SLO tokens</th></tr>
{% for b in best %}{% if b.best %}<tr><td>{{ b.target }}</td><td>{{ b.best.concurrency|int }}</td><td>{{ '%.2f'|format(b.best.goodput_rps) }}</td>
<td>{{ '%.0f'|format(b.best.slo_attainment*100) }}%</td><td>{{ '%.2f'|format(b.best.ttft_p99) }}</td><td>{{ '%.1f'|format(b.best.tpot_p99*1000) }}</td>
<td>{{ '%.3f'|format(b.best.cost_per_1m_slo_tokens) if b.best.cost_per_1m_slo_tokens else '-' }}</td></tr>
{% else %}<tr><td>{{ b.target }}</td><td colspan="6">never meets the SLO at the tested concurrencies</td></tr>{% endif %}{% endfor %}</table>
{% for f in figs %}{{ f|safe }}{% endfor %}
</body></html>""")


def build_report(results_csv: Path, out_html: Path, slo, quality_csv: Path | None = None, title: str = "LLM Inference Benchmark") -> Path:
    rows = read_csv(results_csv)
    figs = [
        _line_fig(rows, "goodput_rps", "Goodput vs concurrency", "goodput (SLO-meeting requests/s)",
                  err=("goodput_rps_min", "goodput_rps_max")),
        _line_fig(rows, "ttft_p99", "TTFT P99 vs concurrency", "seconds"),
        _line_fig(rows, "tpot_p99", "TPOT P99 vs concurrency", "seconds"),
        _line_fig(rows, "slo_attainment", "SLO attainment vs concurrency", "fraction of requests", yrange=[0, 1.05]),
    ]
    if quality_csv and Path(quality_csv).exists():
        qfig = _quality_fig(read_csv(Path(quality_csv)))
        if qfig is not None:
            figs.append(qfig)
    html_figs = [f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False) for i, f in enumerate(figs)]
    out_html.write_text(PAGE.render(title=title, slo=slo, best=best_per_target(rows, slo.attainment), figs=html_figs))
    return out_html
