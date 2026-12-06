"""Multi-asset market simulator, stress shocks, and CSV loading."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.schemas import (
    AssetClass,
    AssetMetadata,
    ClientProfile,
    CreditRating,
    InvestmentPolicyStatement,
    RiskTier,
)


def build_asset_universe() -> Dict[str, AssetMetadata]:
    """10 realistic instruments spanning equities, fixed income, gold, and T-bills."""
    assets = [
        AssetMetadata(
            symbol="NIFTY_ETF", name="Large-Cap Equity Index ETF",
            asset_class=AssetClass.EQUITY, credit_rating=CreditRating.UNRATED,
            esg_compliant=True, sector="BROAD_EQUITY", bid_ask_spread_bps=4.0,
        ),
        AssetMetadata(
            symbol="MIDCAP_ETF", name="Mid-Cap Growth Equity ETF",
            asset_class=AssetClass.EQUITY, credit_rating=CreditRating.UNRATED,
            esg_compliant=True, sector="MIDCAP_EQUITY", bid_ask_spread_bps=8.0,
        ),
        AssetMetadata(
            symbol="ENERGY_EQ", name="Traditional Energy & Oil Equity",
            asset_class=AssetClass.EQUITY, credit_rating=CreditRating.UNRATED,
            esg_compliant=False, sector="FOSSIL_ENERGY", bid_ask_spread_bps=7.0,
        ),
        AssetMetadata(
            symbol="GSEC_10Y", name="10Y Sovereign Government Bond",
            asset_class=AssetClass.SOVEREIGN_BOND, credit_rating=CreditRating.AAA,
            esg_compliant=True, sector="SOVEREIGN", bid_ask_spread_bps=3.0,
        ),
        AssetMetadata(
            symbol="GSEC_3Y", name="3Y Short-Duration Sovereign Bond",
            asset_class=AssetClass.SOVEREIGN_BOND, credit_rating=CreditRating.AAA,
            esg_compliant=True, sector="SOVEREIGN", bid_ask_spread_bps=2.0,
        ),
        AssetMetadata(
            symbol="CORP_AAA", name="AAA Investment-Grade Corporate Bond",
            asset_class=AssetClass.CORPORATE_BOND, credit_rating=CreditRating.AAA,
            esg_compliant=True, sector="CORP_IG", bid_ask_spread_bps=6.0,
        ),
        AssetMetadata(
            symbol="CORP_AA", name="AA Corporate Bond Fund",
            asset_class=AssetClass.CORPORATE_BOND, credit_rating=CreditRating.AA,
            esg_compliant=True, sector="CORP_IG", bid_ask_spread_bps=10.0,
        ),
        AssetMetadata(
            symbol="HY_BOND", name="High-Yield Sub-Investment Grade Bond",
            asset_class=AssetClass.HIGH_YIELD_BOND, credit_rating=CreditRating.BB,
            esg_compliant=False, sector="HIGH_YIELD", bid_ask_spread_bps=25.0,
        ),
        AssetMetadata(
            symbol="GOLD_ETF", name="Physical Gold ETF",
            asset_class=AssetClass.GOLD, credit_rating=CreditRating.AAA,
            esg_compliant=True, sector="COMMODITIES", bid_ask_spread_bps=5.0,
        ),
        AssetMetadata(
            symbol="TBILL_LIQ", name="91-Day Sovereign T-Bill Liquid ETF",
            asset_class=AssetClass.CASH_EQUIVALENT, credit_rating=CreditRating.AAA,
            esg_compliant=True, sector="MONEY_MARKET", bid_ask_spread_bps=1.0,
        ),
    ]
    return {a.symbol: a for a in assets}


def generate_50_clients(seed: int = 42) -> List[ClientProfile]:
    """Generate 50 distinct client accounts with varied mandates, capital, and restrictions."""
    rng = np.random.default_rng(seed)
    clients: List[ClientProfile] = []

    tier_counts = [
        (RiskTier.CONSERVATIVE, 10),
        (RiskTier.MODERATE, 15),
        (RiskTier.GROWTH, 12),
        (RiskTier.AGGRESSIVE, 8),
        (RiskTier.INSTITUTIONAL_RESTRICTED, 5),
    ]

    idx = 1
    for tier, count in tier_counts:
        for _ in range(count):
            client_id = f"CLI_{idx:03d}"
            capital = float(np.round(rng.uniform(100_000, 5_000_000), 2))

            if tier == RiskTier.CONSERVATIVE:
                ips = InvestmentPolicyStatement(
                    risk_tolerance_score=int(rng.integers(1, 3)),
                    max_equity_pct=float(np.round(rng.uniform(0.15, 0.25), 2)),
                    min_cash_pct=float(np.round(rng.uniform(0.10, 0.15), 2)),
                    max_single_asset_pct=0.25,
                    max_drawdown_limit=0.07,
                    max_monthly_turnover_pct=0.25,
                    min_credit_rating=CreditRating.AA,
                    esg_only=bool(rng.random() < 0.3),
                    prohibited_asset_classes={AssetClass.HIGH_YIELD_BOND},
                )
            elif tier == RiskTier.MODERATE:
                ips = InvestmentPolicyStatement(
                    risk_tolerance_score=int(rng.integers(4, 6)),
                    max_equity_pct=float(np.round(rng.uniform(0.45, 0.55), 2)),
                    min_cash_pct=float(np.round(rng.uniform(0.05, 0.10), 2)),
                    max_single_asset_pct=0.30,
                    max_drawdown_limit=0.12,
                    max_monthly_turnover_pct=0.35,
                    min_credit_rating=CreditRating.A,
                    esg_only=bool(rng.random() < 0.35),
                    prohibited_asset_classes={AssetClass.HIGH_YIELD_BOND},
                )
            elif tier == RiskTier.GROWTH:
                ips = InvestmentPolicyStatement(
                    risk_tolerance_score=int(rng.integers(6, 8)),
                    max_equity_pct=float(np.round(rng.uniform(0.65, 0.75), 2)),
                    min_cash_pct=0.05,
                    max_single_asset_pct=0.35,
                    max_drawdown_limit=0.18,
                    max_monthly_turnover_pct=0.45,
                    min_credit_rating=CreditRating.BBB,
                    esg_only=bool(rng.random() < 0.25),
                )
            elif tier == RiskTier.AGGRESSIVE:
                ips = InvestmentPolicyStatement(
                    risk_tolerance_score=int(rng.integers(8, 11)),
                    max_equity_pct=float(np.round(rng.uniform(0.80, 0.90), 2)),
                    min_cash_pct=0.03,
                    max_single_asset_pct=0.40,
                    max_drawdown_limit=0.25,
                    max_monthly_turnover_pct=0.60,
                    min_credit_rating=CreditRating.BB,
                    esg_only=False,
                )
            else:  # INSTITUTIONAL_RESTRICTED
                ips = InvestmentPolicyStatement(
                    risk_tolerance_score=int(rng.integers(3, 6)),
                    max_equity_pct=0.35,
                    min_cash_pct=0.12,
                    max_single_asset_pct=0.20,
                    max_drawdown_limit=0.09,
                    max_monthly_turnover_pct=0.20,
                    min_credit_rating=CreditRating.AAA,
                    esg_only=True,
                    prohibited_assets={"ENERGY_EQ", "HY_BOND", "MIDCAP_ETF"},
                    prohibited_asset_classes={AssetClass.HIGH_YIELD_BOND},
                )

            clients.append(
                ClientProfile(
                    client_id=client_id,
                    name=f"{tier.value.title()} Account {idx}",
                    tier=tier,
                    initial_capital=capital,
                    ips=ips,
                )
            )
            idx += 1

    return clients


def simulate_market_prices(
    num_days: int = 504,
    seed: int = 42,
    csv_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate a 2-year (504 trading days) correlated multi-asset price series
    with regime shifts and stress events, OR load an external CSV for out-of-sample tests.
    """
    if csv_path is not None:
        df = pd.read_csv(Path(csv_path))
        return df

    rng = np.random.default_rng(seed)
    symbols = [
        "NIFTY_ETF", "MIDCAP_ETF", "ENERGY_EQ",
        "GSEC_10Y", "GSEC_3Y", "CORP_AAA", "CORP_AA", "HY_BOND",
        "GOLD_ETF", "TBILL_LIQ",
    ]
    n_assets = len(symbols)

    # Annualized expected returns and volatilities
    ann_mu = np.array([0.11, 0.14, 0.10, 0.065, 0.058, 0.072, 0.078, 0.095, 0.08, 0.052])
    ann_vol = np.array([0.17, 0.23, 0.25, 0.065, 0.030, 0.055, 0.075, 0.13, 0.14, 0.008])

    # Realistic cross-asset correlation matrix
    corr = np.eye(n_assets)
    # Equities strongly correlated
    for i in [0, 1, 2]:
        for j in [0, 1, 2]:
            if i != j:
                corr[i, j] = 0.78
    # Equities vs Sovereign Bonds slightly negative (flight-to-quality)
    for i in [0, 1, 2]:
        for j in [3, 4]:
            corr[i, j] = corr[j, i] = -0.20
    # High yield correlates with equities
    for i in [0, 1, 2]:
        corr[i, 7] = corr[7, i] = 0.55
    # Bonds correlate with each other
    for i in [3, 4, 5, 6]:
        for j in [3, 4, 5, 6]:
            if i != j:
                corr[i, j] = 0.70
    # Gold low/negative correlation with equities
    for i in [0, 1, 2]:
        corr[i, 8] = corr[8, i] = -0.10

    # Ensure positive semi-definite via Cholesky
    cov_daily = np.outer(ann_vol / np.sqrt(252), ann_vol / np.sqrt(252)) * corr
    chol = np.linalg.cholesky(cov_daily + np.eye(n_assets) * 1e-10)

    prices = np.zeros((num_days, n_assets), dtype=np.float64)
    prices[0] = np.array([220.0, 145.0, 95.0, 100.0, 100.0, 100.0, 100.0, 100.0, 65.0, 100.0])

    dt = 1.0 / 252.0
    for t in range(1, num_days):
        z = rng.standard_normal(n_assets)
        vol_mult = 1.0
        drift_adj = np.zeros(n_assets)

        # Regime 1: Equity Crash Shock (Days 160-190)
        if 160 <= t <= 190:
            vol_mult = 2.2
            drift_adj[0:3] = -0.0075   # Sharp equity drawdown
            drift_adj[7] = -0.0045     # High-yield credit spread widening
            drift_adj[3] = 0.0012      # Flight to sovereign safety
            drift_adj[8] = 0.0020      # Gold rally

        # Regime 2: Rapid Interest Rate Hike Shock (Days 320-355)
        elif 320 <= t <= 355:
            vol_mult = 1.5
            drift_adj[3] = -0.0025     # Long-duration bonds drop
            drift_adj[5:7] = -0.0018   # Corporate bonds soften
            drift_adj[0:2] = -0.0015   # Equity multiple compression

        shock = chol @ z * vol_mult
        daily_ret = (ann_mu - 0.5 * (ann_vol ** 2)) * dt + drift_adj + shock
        prices[t] = prices[t - 1] * np.exp(daily_ret)

    df = pd.DataFrame(prices, columns=symbols)
    df.insert(0, "day", np.arange(num_days))
    return df