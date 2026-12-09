import csv

from llmbench.cli import FIELDS
from llmbench.metrics import SLO
from llmbench.report import _quality_fig, _wilson, build_report, read_csv


def test_wilson_interval_is_sane():
    lo, hi = _wilson(0.96, 50)
    assert 0.85 < lo < 0.90 and 0.98 < hi <= 1.0  # a 96% on 50 questions is nowhere near exact
    assert _wilson(0.5, 0)[0] == 0.0


def test_quality_chart_uses_latest_row_per_target(tmp_path):
    q = tmp_path / "quality.csv"
    q.write_text("target,perplexity,accuracy,n\nq4,10.0,0.90,50\nq4,9.6,0.96,50\nq8,9.2,0.96,50\n")
    fig = _quality_fig(read_csv(q))
    assert list(fig.data[0].x) == ["q4", "q8"]
    assert list(fig.data[0].y) == [9.6, 9.2]  # the re-run (9.6) replaced the first q4 row


def test_report_builds_with_quality_panel(tmp_path):
    res = tmp_path / "results.csv"
    with open(res, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        for c in (1, 2):
            w.writerow(dict(target="t", engine="e", quant="q", concurrency=c, slo_attainment=1.0, goodput_rps=1.0 * c,
                            ttft_p99=0.1, tpot_p99=0.02, cost_per_1m_slo_tokens=0.5))
    q = tmp_path / "quality.csv"
    q.write_text("target,perplexity,accuracy,n\nt,9.5,0.96,50\n")
    out = build_report(res, tmp_path / "r.html", SLO(), q)
    html = out.read_text()
    assert "Perplexity on WikiText-2" in html and "Goodput vs concurrency" in html


def test_quality_chart_keeps_accuracy_only_rows(tmp_path):
    q = tmp_path / "quality.csv"
    q.write_text("target,perplexity,accuracy,n\ncpu-q4,9.6,0.96,50\ngpu-awq,,0.94,50\n")
    fig = _quality_fig(read_csv(q))
    assert list(fig.data[0].x) == ["cpu-q4"]            # perplexity panel: only targets that have one
    assert list(fig.data[1].x) == ["cpu-q4", "gpu-awq"]  # accuracy panel: every target
