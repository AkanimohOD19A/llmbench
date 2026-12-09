from llmbench.metrics import SLO, summarize
from llmbench.scratch.scheduler import make_requests, simulate


def test_all_tokens_are_emitted_under_both_policies():
    reqs = make_requests(n=50, rate=3.0)
    for policy in ("static", "continuous"):
        recs = simulate(reqs, policy)
        by_len = sorted(r.out_len for r in reqs)
        assert sorted(len(r.token_times) for r in recs) == by_len


def test_continuous_batching_beats_static_on_goodput_and_ttft():
    reqs = make_requests(n=200, rate=1.0)
    slo = SLO(ttft_s=1.0, tpot_s=0.05)
    out = {}
    for policy in ("static", "continuous"):
        recs = simulate(reqs, policy)
        out[policy] = summarize(recs, max(r.t_end for r in recs), slo)
    assert out["continuous"]["goodput_rps"] > out["static"]["goodput_rps"]
    assert out["continuous"]["ttft_p99"] < out["static"]["ttft_p99"]
