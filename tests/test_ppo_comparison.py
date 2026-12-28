from scripts.ppo_comparison import comparison, report, summarize


def test_real_shared_cutoff():
    cart = comparison(1)
    assert cart["same_initial_parameters"]
    assert 5.49 < cart["ratio"] < 5.51
    assert len(cart["common"]) == 6 and cart["common"][-1]["decisions"] == 33554432
    assert cart["jax2d"]["last"]["update"] == 256
    assert cart["nablaengine"]["last"]["update"] == 762
    assert cart["nablaengine"]["peak"]["update"] == 640
    assert cart["nablaengine"]["scheduled_final"] is None
    assert cart["nablaengine"]["end_streak"] == 12
    assert "5.50×" in report([cart])


def test_select_without_access_to_original_and_never_claim_a_streak_after_a_loss():
    rows = [
        dict(u=i, decisions=i*131072, seconds=i,
             original={"wins":wins, "return":wins/20},
             engine={"wins":20-wins, "return":1-wins/20})
        for i,wins in ((0,10),(1,20),(64,0),(128,0))
    ]
    result = summarize(dict(rows=rows, id="test", compile=1, call=130, jax="test"),
                       dict(source="nablaengine", history=[{}]*128),
                       dict(execution_estimate_usd=0.04, seconds=130))
    assert result["peak"]["update"] == 64 and result["peak"]["original"]["wins"] == 0
    assert result["first_perfect"]["update"] == 1
    assert result["end_streak"] == 0 and result["perfect_through_last"] is None
