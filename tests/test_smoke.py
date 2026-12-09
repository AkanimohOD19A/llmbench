import asyncio

from llmbench.fakeserver import run_fake_server
from llmbench.loadgen import Workload, run_closed_loop, run_open_loop, warmup
from llmbench.metrics import SLO, summarize
from llmbench.naive import naive_closed_loop


def test_closed_loop_against_fake_engine():
    with run_fake_server(slots=4, base_itl=0.003, base_ttft=0.01) as url:
        recs, wall = asyncio.run(run_closed_loop(url, "m", 4, 2.0, Workload(0, [8, 16])))
    s = summarize(recs, wall, SLO(1.0, 0.1))
    assert s["n_requests"] > 5 and s["n_errors"] == 0
    assert s["ttft_p50"] > 0 and s["tpot_p50"] > 0
    # server-reported token counts match the number of streamed chunks we timestamped
    assert all(r.n_out_reported == len(r.token_times) for r in recs)


def test_sweep_repeats_pool_requests_and_report_spread(tmp_path):
    from llmbench.cli import _sweep

    cfg = dict(
        slo=dict(ttft_s=1.0, tpot_s=0.1),
        workload=dict(duration_s=1.5, seed=0, max_tokens=[8], warmup_requests=1, repeats=2),
        concurrency=[1, 2],
        targets=[dict(name="fake", kind="fake", fake=dict(slots=2, base_itl=0.003, base_ttft=0.01))],
    )
    rows = asyncio.run(_sweep(cfg, tmp_path))
    assert [r["concurrency"] for r in rows] == [1, 2]
    for r in rows:
        assert r["repeats"] == 2
        assert r["goodput_rps_min"] <= r["goodput_rps"] + 1e-9 <= r["goodput_rps_max"] + 2e-9
    raw = [line for line in (tmp_path / "raw.jsonl").read_text().splitlines()]
    assert {__import__("json").loads(x)["round"] for x in raw} == {0, 1}


def test_open_loop_runs():
    with run_fake_server(slots=4, base_itl=0.003, base_ttft=0.01) as url:
        recs, _ = asyncio.run(run_open_loop(url, "m", rate_rps=5, duration_s=2.0, workload=Workload(0, [8])))
    assert len(recs) >= 3 and all(r.ok for r in recs)


def test_naive_tester_runs_and_sees_instant_first_byte():
    # Long-ish responses (>= 1 s each) so the whole-response time dwarfs timer jitter: Windows sleeps in
    # ~15.6 ms ticks and cold connections can add 100-300 ms, which made tiny responses a coin flip.
    with run_fake_server(slots=2, base_itl=0.02, base_ttft=0.02) as url:
        asyncio.run(warmup(url, "m", 3))  # cold first requests are slow on some machines
        res = asyncio.run(naive_closed_loop(url, "m", 6, 6.0, Workload(0, [48, 96]), threshold_s=10))
    assert res["n_requests"] > 3
    # Headers go out at once even while requests queue, so the 'first byte' time must be far
    # smaller than the whole-response time. Relative, not absolute: slow machines stay valid.
    assert res["waiting_p95"] < res["duration_p95"] / 2