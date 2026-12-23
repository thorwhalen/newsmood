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


def _signals(daily):
    """Positions that never change, that change each session, and that have some skill."""
    rng = np.random.default_rng(3)
    noise = rng.normal(scale=daily.std() * 4, size=len(daily))
    return {
        "constant": np.ones(len(daily)),
        "restless": rng.choice([-1.0, 1.0], size=len(daily)),
        "skilled": np.sign(daily.to_numpy() + noise),
    }


def _day_by_day(daily, positions, horizon, *, cost_bps):
    """P&L of each session when 1/horizon of the capital trades every session."""
    held = positions.rolling(horizon, min_periods=1).sum() / horizon
    trades = (positions - positions.shift(horizon, fill_value=0.0)).abs() / horizon
    return held * daily - trades * cost_bps / 1e4, trades


@pytest.mark.parametrize("cost_bps", [0.0, 10.0])
@pytest.mark.parametrize("signal", ["constant", "restless", "skilled"])
@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_figures_are_those_of_holding_day_by_day(returns, horizon, signal, cost_bps):
    daily = returns["ret_1d"]
    positions = pd.Series(_signals(daily)[signal], index=daily.index)
    pnl, trades = _day_by_day(daily, positions, horizon, cost_bps=cost_bps)
    result = backtest(
        returns[f"ret_{horizon}d"], positions, sizing="sign", cost_bps=cost_bps
    )
    stats = result.stats
    sharpe = pnl.mean() / pnl.std() * 252**0.5
    assert stats["sharpe"] == pytest.approx(sharpe, rel=0.1, abs=0.05)
    assert stats["ann_vol"] == pytest.approx(pnl.std() * 252**0.5, rel=0.1)
    assert stats["ann_return"] == pytest.approx((1 + pnl.mean()) ** 252 - 1, abs=0.005)
    downside = pnl[pnl < 0].std() * 252**0.5
    assert stats["sortino"] == pytest.approx(pnl.mean() * 252 / downside, rel=0.35, abs=0.1)
    assert np.log(stats["final_equity"]) == pytest.approx(pnl.sum(), abs=0.35)
    assert stats["total_cost"] == pytest.approx(trades.sum() * cost_bps / 1e4)
    assert stats["turnover"] == pytest.approx(trades.iloc[horizon:].mean())
    if cost_bps == 0:
        same = long_short_sharpe(returns[f"ret_{horizon}d"], positions)
        assert same == pytest.approx(stats["sharpe"])


def test_costs_of_the_quick_sharpe_are_those_of_each_part(returns):
    held = returns["ret_5d"]
    blocks = pd.Series(np.resize([1.0, 1.0, 1.0, -1.0, -1.0], len(held)), index=held.index)
    free, charged = (long_short_sharpe(held, blocks, cost_bps=c) for c in (0, 10))
    assert charged == pytest.approx(free, abs=0.01)  # no part ever changes its position


@pytest.mark.parametrize("horizon, sessions", [(5, 30), (5, 60), (20, 60)])
def test_a_short_sample_has_a_ratio_near_that_of_holding_day_by_day(
    returns, horizon, sessions
):
    daily = returns["ret_1d"]
    positions = pd.Series(_signals(daily)["restless"], index=daily.index)
    errors = []
    for start in range(0, SESSIONS - 100, 20):
        few = slice(start, start + sessions)
        pnl, _ = _day_by_day(daily[few], positions[few], horizon, cost_bps=0.0)
        sharpe = long_short_sharpe(returns[f"ret_{horizon}d"][few], positions[few])
        errors.append(sharpe - pnl.mean() / pnl.std() * 252**0.5)
    assert np.abs(errors).max() < 10 and np.std(errors) < 2.5


def test_a_missing_return_leaves_the_equity_as_it_is():
    y_true = pd.Series([0.1, 0.1, 0.1], index=[0, 1, 2])
    y_pred = pd.Series([1.0, 1.0], index=[0, 1])
    result = backtest(y_true, y_pred, sizing="sign", cost_bps=0.0)
    assert result.stats["final_equity"] == pytest.approx(1.21)


def test_the_evaluation_and_its_backtest_know_the_horizon(returns):
    rng = np.random.default_rng(1)
    panel = returns[["ret_5d"]].iloc[:600].rename(columns={"ret_5d": "SPY_ret_5d"})
    panel["cos_a"] = panel["SPY_ret_5d"] + rng.normal(scale=0.01, size=len(panel))
    result = evaluate_walk_forward(panel, target="SPY_ret_5d", embargo=5, n_splits=3)
    for fold, sharpe in enumerate(result.per_fold["sharpe"]):
        part = result.predictions.query("fold == @fold")
        assert sharpe == pytest.approx(
            long_short_sharpe(part["y_true"].rename("ret_5d"), part["y_pred"])
        )
    named = result.predictions.rename(columns={"y_true": "ret_5d"})
    named.attrs = {}
    told = backtest_walk_forward(result.predictions).stats
    assert told == backtest_walk_forward(named, y_true_col="ret_5d").stats
    named.attrs = {"horizon": 20}  # a name says more than what a frame carries along
    assert told == backtest_walk_forward(named, y_true_col="ret_5d").stats
    lost = named.rename(columns={"ret_5d": "y_true"})
    lost.attrs = {}
    assert backtest_walk_forward(lost).stats["final_equity"] > told["final_equity"]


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
