"""Tests for portfolio invariants and simulation correctness."""
from __future__ import annotations

import pytest
from hypothesis import given, settings, strategies as st

from src.agents.execution_agent import ExecutionLedgerAgent
from src.compliance import ComplianceGuardian
from src.market_sim import build_asset_universe, generate_50_clients, simulate_market_prices
from src.orchestrator import PortfolioOrchestrator
from src.schemas import (
    ComplianceStatus,
    OrderProposal,
    OrderSide,
    PortfolioState,
)


def test_zero_compliance_breaches_full_50_clients_2_years() -> None:
    """Invariant 1: Zero breaches across all 50 accounts over 504 trading days."""
    universe = build_asset_universe()
    clients = generate_50_clients(seed=42)
    prices = simulate_market_prices(num_days=504, seed=42)

    result = PortfolioOrchestrator(universe, clients).run(prices)

    assert result.global_metrics["total_compliance_breaches"] == 0
    assert (result.client_metrics["breaches"] == 0).all()
    assert result.global_metrics["total_runtime_sec"] < 180.0


def test_exact_conservation_of_value() -> None:
    """Invariant 2: Every executed trade satisfies NAV_before - NAV_after == fee + slippage."""
    universe = build_asset_universe()
    clients = generate_50_clients(seed=42)[:10]
    prices = simulate_market_prices(num_days=120, seed=42)

    result = PortfolioOrchestrator(universe, clients).run(prices, record_audit_log=True)
    assert len(result.audit_log) > 0

    for rec in result.audit_log:
        nav_delta = rec["nav_before"] - rec["nav_after"]
        expected_cost = rec["fee"] + rec["slippage_cost"]
        assert nav_delta == pytest.approx(expected_cost, abs=1e-4)


def test_zero_lookahead_bias() -> None:
    """Invariant 3: Altering future prices at t >= 30 produces identical states for t < 30."""
    universe = build_asset_universe()
    clients = generate_50_clients(seed=42)[:10]

    df_orig = simulate_market_prices(num_days=60, seed=42)
    df_perturbed = df_orig.copy()
    asset_cols = [c for c in df_perturbed.columns if c != "day"]
    df_perturbed.loc[30:, asset_cols] = df_perturbed.loc[30:, asset_cols] * 3.5

    res1 = PortfolioOrchestrator(universe, clients).run(df_orig, record_audit_log=True)
    res2 = PortfolioOrchestrator(universe, clients).run(df_perturbed, record_audit_log=True)

    for c in clients:
        assert res1.nav_history[c.client_id][:30] == res2.nav_history[c.client_id][:30]

    trades1 = [
        (r["client_id"], r["day"], r["symbol"], r["side"], round(r["executed_qty"], 8))
        for r in res1.audit_log if r["day"] < 30
    ]
    trades2 = [
        (r["client_id"], r["day"], r["symbol"], r["side"], round(r["executed_qty"], 8))
        for r in res2.audit_log if r["day"] < 30
    ]
    assert trades1 == trades2


@settings(max_examples=100, deadline=None)
@given(
    symbol=st.sampled_from([
        "NIFTY_ETF", "MIDCAP_ETF", "ENERGY_EQ", "GSEC_10Y", "GSEC_3Y",
        "CORP_AAA", "CORP_AA", "HY_BOND", "GOLD_ETF", "TBILL_LIQ",
    ]),
    side=st.sampled_from([OrderSide.BUY, OrderSide.SELL]),
    qty=st.floats(min_value=0.01, max_value=50_000.0, allow_nan=False, allow_infinity=False),
)
def test_property_based_compliance_firewall(symbol: str, side: OrderSide, qty: float) -> None:
    """Invariant 4: Randomized fuzz orders never violate cash floor, caps, or shorting rules."""
    universe = build_asset_universe()
    client = generate_50_clients(seed=42)[0]  # Strict Conservative client
    prices = {sym: 100.0 for sym in universe}
    state = PortfolioState(
        client_id=client.client_id,
        cash=client.initial_capital * 0.80,
        holdings={"GSEC_10Y": (client.initial_capital * 0.20) / 100.0},
        peak_nav=client.initial_capital,
    )
    guardian = ComplianceGuardian(universe)
    executor = ExecutionLedgerAgent(guardian)

    order = OrderProposal(
        order_id="FUZZ-1",
        client_id=client.client_id,
        day=1,
        symbol=symbol,
        side=side,
        quantity=qty,
        estimated_price=prices[symbol],
    )
    decision = guardian.evaluate(order, client, state, prices)

    if decision.status != ComplianceStatus.REJECTED:
        executor.execute(decision, state, prices)
        nav = state.nav(prices)
        assert state.cash >= -1e-6
        assert all(q >= -1e-9 for q in state.holdings.values())
        if side == OrderSide.BUY:
            assert state.cash / nav >= client.ips.min_cash_pct - 1e-4
            assert (state.holdings.get(symbol, 0.0) * prices[symbol]) / nav <= client.ips.max_single_asset_pct + 1e-4