"""Adversarial tests for market shocks and extreme client inputs."""
from __future__ import annotations

import math

from src.compliance import ComplianceGuardian
from src.market_sim import build_asset_universe, generate_50_clients, simulate_market_prices
from src.orchestrator import PortfolioOrchestrator
from src.schemas import (
    ComplianceStatus,
    OrderProposal,
    OrderSide,
    PortfolioState,
    RiskTier,
)


def test_rogue_agent_blocked_on_prohibited_and_esg_and_credit() -> None:
    """Adversarial 1: Rogue agent attempts illegal trades on an Institutional ESG-only account."""
    universe = build_asset_universe()
    inst_client = next(c for c in generate_50_clients(seed=42) if c.tier == RiskTier.INSTITUTIONAL_RESTRICTED)
    prices = {sym: 100.0 for sym in universe}
    state = PortfolioState(
        client_id=inst_client.client_id,
        cash=inst_client.initial_capital,
        peak_nav=inst_client.initial_capital,
    )
    guardian = ComplianceGuardian(universe)

    # 1. Non-ESG & prohibited energy stock
    rogue_esg = OrderProposal(
        order_id="ROGUE-1", client_id=inst_client.client_id, day=5,
        symbol="ENERGY_EQ", side=OrderSide.BUY, quantity=500.0, estimated_price=100.0,
    )
    dec1 = guardian.evaluate(rogue_esg, inst_client, state, prices)
    assert dec1.status == ComplianceStatus.REJECTED
    assert any("ESG_VIOLATION" in v for v in dec1.violations)

    # 2. Sub-AAA corporate bond (Institutional mandate requires AAA)
    rogue_credit = OrderProposal(
        order_id="ROGUE-2", client_id=inst_client.client_id, day=5,
        symbol="CORP_AA", side=OrderSide.BUY, quantity=500.0, estimated_price=100.0,
    )
    dec2 = guardian.evaluate(rogue_credit, inst_client, state, prices)
    assert dec2.status == ComplianceStatus.REJECTED
    assert any("CREDIT_RATING_BREACH" in v for v in dec2.violations)

    # 3. Naked short sell on unheld asset
    rogue_short = OrderProposal(
        order_id="ROGUE-3", client_id=inst_client.client_id, day=5,
        symbol="NIFTY_ETF", side=OrderSide.SELL, quantity=100.0, estimated_price=100.0,
    )
    dec3 = guardian.evaluate(rogue_short, inst_client, state, prices)
    assert dec3.status == ComplianceStatus.REJECTED
    assert "SHORT_SELLING_PROHIBITED" in dec3.violations


def test_rogue_oversized_buy_is_clipped_to_exact_mandate_caps() -> None:
    """Adversarial 2: Agent tries to put 99% of Conservative client NAV into NIFTY_ETF."""
    universe = build_asset_universe()
    client = generate_50_clients(seed=42)[0]
    prices = {sym: 100.0 for sym in universe}
    state = PortfolioState(
        client_id=client.client_id,
        cash=client.initial_capital,
        peak_nav=client.initial_capital,
    )
    guardian = ComplianceGuardian(universe)

    massive_buy = OrderProposal(
        order_id="ROGUE-BIG", client_id=client.client_id, day=0,
        symbol="NIFTY_ETF", side=OrderSide.BUY,
        quantity=(client.initial_capital * 0.99) / 100.0,
        estimated_price=100.0,
    )
    dec = guardian.evaluate(massive_buy, client, state, prices, allow_emergency_turnover=True)
    assert dec.status == ComplianceStatus.CLIPPED
    assert dec.final_order is not None
    assert (dec.final_order.quantity * 100.0) / client.initial_capital <= client.ips.max_equity_pct + 1e-6


def test_corrupted_market_data_nan_and_negative_prices() -> None:
    """Adversarial 3: NaN or negative price ticks are rejected cleanly without crashing."""
    universe = build_asset_universe()
    client = generate_50_clients(seed=42)[0]
    state = PortfolioState(
        client_id=client.client_id, cash=client.initial_capital, peak_nav=client.initial_capital
    )
    guardian = ComplianceGuardian(universe)

    order = OrderProposal(
        order_id="BAD-TICK", client_id=client.client_id, day=10,
        symbol="GSEC_10Y", side=OrderSide.BUY, quantity=10.0, estimated_price=100.0,
    )

    for bad_price in (math.nan, 0.0, -50.0, math.inf):
        prices = {sym: 100.0 for sym in universe}
        prices["GSEC_10Y"] = bad_price
        dec = guardian.evaluate(order, client, state, prices)
        assert dec.status == ComplianceStatus.REJECTED
        assert "INVALID_OR_MISSING_MARKET_PRICE" in dec.violations


def test_50_percent_single_day_flash_crash_stability() -> None:
    """Adversarial 4: -50% single-day equity flash crash causes zero breaches and no insolvency."""
    universe = build_asset_universe()
    clients = generate_50_clients(seed=42)[:20]
    df = simulate_market_prices(num_days=80, seed=7)
    df.loc[40:, ["NIFTY_ETF", "MIDCAP_ETF", "ENERGY_EQ"]] *= 0.50

    result = PortfolioOrchestrator(universe, clients).run(df)

    assert result.global_metrics["total_compliance_breaches"] == 0
    assert (result.client_metrics["final_nav"] > 0).all()
    for st in result.final_states.values():
        assert st.cash >= -1e-6