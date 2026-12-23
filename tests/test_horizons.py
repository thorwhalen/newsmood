"""Returns over several sessions are scored as held positions, not as daily ones."""

import numpy as np
import pandas as pd
import pytest

from newsmood.backtest import backtest, backtest_walk_forward
from newsmood.models import evaluate_walk_forward, long_short_sharpe
from newsmood.targets import forward_returns

SESSIONS = 4000


@pytest.fixture(scope="module")
def returns():
    """Forward returns of a made-up price that drifts up, over 1, 5 and 20 sessions."""
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=SESSIONS)))
    prices = pd.DataFrame(
        {"Close": close}, index=pd.bdate_range("2005-01-03", periods=SESSIONS)
    )
    return forward_returns(prices, horizons=(1, 5, 20)).dropna()


def _always_long(y):
    return pd.Series(1.0, index=y.index)


@pytest.mark.parametrize("horizon", [5, 20])
def test_holding_scores_the_same_at_every_horizon(returns, horizon):
    daily, held = returns["ret_1d"], returns[f"ret_{horizon}d"]
    long = _always_long(daily)
    a = backtest(daily, long, sizing="sign", cost_bps=0.0).stats
    b = backtest(held, long, sizing="sign", cost_bps=0.0).stats
    assert b["sharpe"] == pytest.approx(a["sharpe"], rel=0.15)
    assert b["ann_vol"] == pytest.approx(a["ann_vol"], rel=0.15)
    assert np.log(b["final_equity"]) == pytest.approx(np.log(a["final_equity"]), rel=0.15)
    assert long_short_sharpe(held, long) == pytest.approx(b["sharpe"])


def test_each_part_pays_for_its_own_trades_only(returns):
    held = returns["ret_5d"]
    result = backtest(held, _always_long(held), sizing="sign", cost_bps=10.0)
    assert result.cost.tolist()[:6] == pytest.approx([0.001] * 5 + [0.0])
    assert result.cost.sum() == pytest.approx(0.005)
    assert len(result.equity) == len(held)
    # signs that alternate with the period of the horizon never change within a part
    blocks = pd.Series(np.resize([1.0, 1.0, 1.0, -1.0, -1.0], len(held)), index=held.index)
    assert backtest(held, blocks, sizing="sign").cost.sum() == pytest.approx(0.0005)
    assert long_short_sharpe(held, blocks, cost_bps=10) == pytest.approx(
        long_short_sharpe(held, blocks), abs=0.1
    )


def test_the_evaluation_and_its_backtest_know_the_horizon(returns):
    rng = np.random.default_rng(1)
    panel = returns[["ret_5d"]].iloc[:600].rename(columns={"ret_5d": "SPY_ret_5d"})
    panel["cos_a"] = panel["SPY_ret_5d"] + rng.normal(scale=0.01, size=len(panel))
    result = evaluate_walk_forward(panel, target="SPY_ret_5d", embargo=5, n_splits=3)
    unnamed = panel.rename(columns={"SPY_ret_5d": "target"})
    as_daily = evaluate_walk_forward(unnamed, target="target", embargo=5, n_splits=3)
    ratio = result.per_fold["sharpe"] / as_daily.per_fold["sharpe"]
    assert ratio.tolist() == pytest.approx([5**-0.5] * 3)

    one = backtest_walk_forward(result.predictions, cost_bps=0.0)
    other = backtest_walk_forward(as_daily.predictions, cost_bps=0.0)
    assert one.stats["sharpe"] == pytest.approx(other.stats["sharpe"] / 5**0.5)
    assert one.stats["final_equity"] < other.stats["final_equity"]


def test_a_selector_sees_the_callers_features_only(returns):
    panel = returns.iloc[:200].copy()
    panel["cos_a"] = np.random.default_rng(2).normal(size=len(panel))
    panel["cos_b"] = 1.0
    seen = []

    def selector(train, target):
        seen.append(list(train.columns))
        return [c for c in train.columns if c != target]

    evaluate_walk_forward(
        panel, target="ret_1d", feature_cols=["cos_a"], feature_selector=selector
    )
    assert seen and all(columns == ["cos_a", "ret_1d"] for columns in seen)
