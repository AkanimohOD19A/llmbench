import math

import numpy as np

from llmbench.metrics import SLO, RequestRecord, meets_slo, request_metrics, summarize


def rec(t_send, times, ok=True):
    return RequestRecord(t_send=t_send, token_times=times, t_end=times[-1] if times else None, ok=ok)


def test_basic_metrics_from_handmade_timestamps():
    # sent at 10.0; tokens at 10.5, 10.6, 10.8, 11.0
    m = request_metrics(rec(10.0, [10.5, 10.6, 10.8, 11.0]))
    assert math.isclose(m["ttft"], 0.5)
    assert math.isclose(m["tpot"], 0.5 / 3)  # (11.0-10.5)/(4-1)
    assert math.isclose(m["e2e"], 1.0)
    assert np.allclose(m["itl"], [0.1, 0.2, 0.2])


def test_single_token_has_no_tpot():
    m = request_metrics(rec(0.0, [0.3]))
    assert math.isclose(m["ttft"], 0.3)
    assert math.isnan(m["tpot"])


def test_slo_checks_ttft_and_tpot():
    slo = SLO(ttft_s=1.0, tpot_s=0.1)
    assert meets_slo(rec(0, [0.5, 0.55, 0.6]), slo)
    assert not meets_slo(rec(0, [1.5, 1.55, 1.6]), slo)  # slow first token
    assert not meets_slo(rec(0, [0.5, 0.8, 1.1]), slo)  # slow stream (300ms/token)
    assert not meets_slo(rec(0, [0.1, 0.2], ok=False), slo)


def test_goodput_counts_only_slo_meeting_requests():
    slo = SLO(ttft_s=1.0, tpot_s=0.1)
    good = rec(0, [0.2, 0.25, 0.3])
    bad = rec(0, [2.0, 2.05, 2.1])
    s = summarize([good, bad], wall_s=2.0, slo=slo)
    assert math.isclose(s["throughput_rps"], 1.0)  # both completed
    assert math.isclose(s["goodput_rps"], 0.5)  # only one met the SLO
    assert math.isclose(s["slo_attainment"], 0.5)


def test_itl_p99_is_pooled_not_averaged():
    # request A: 100 gaps of 0.01; request B: 1 gap of 1.0. Pooled p99 sits near the big gap tail.
    a = rec(0, list(np.cumsum([0.1] + [0.01] * 100)))
    b = rec(0, [0.1, 1.1])
    s = summarize([a, b], wall_s=5, slo=SLO())
    pooled = np.concatenate([np.diff(a.token_times), np.diff(b.token_times)])
    assert math.isclose(s["itl_p99"], float(np.percentile(pooled, 99)))


def test_errors_count_against_attainment():
    slo = SLO()
    s = summarize([rec(0, [0.1, 0.15]), rec(0, [], ok=False)], wall_s=1.0, slo=slo)
    assert s["n_errors"] == 1
    assert math.isclose(s["slo_attainment"], 0.5)
