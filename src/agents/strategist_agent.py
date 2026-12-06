"""Portfolio strategist agent."""
from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd

from src.compliance import FIXED_INCOME_CLASSES
from src.schemas import (
    AssetClass,
    AssetMetadata,
    ClientProfile,
    MarketRegime,
    MarketSnapshot,
)


class StrategistAgent:
    """
    Computes regime-aware, mandate-compliant target asset weights for a client
    using inverse-volatility risk parity inside each eligible asset bucket.
    """

    def __init__(self, universe: Dict[str, AssetMetadata], vol_window: int = 20) -> None:
        self.universe = universe
        self.vol_window = vol_window

    def _eligible_assets(self, client: ClientProfile) -> List[AssetMetadata]:
        ips = client.ips
        eligible: List[AssetMetadata] = []
        for asset in self.universe.values():
            if asset.symbol in ips.prohibited_assets:
                continue
            if asset.asset_class in ips.prohibited_asset_classes:
                continue
            if ips.esg_only and not asset.esg_compliant:
                continue
            if asset.asset_class in FIXED_INCOME_CLASSES and asset.credit_rating < ips.min_credit_rating:
                continue
            eligible.append(asset)
        return eligible

    def _trailing_vols(self, price_history: pd.DataFrame, day: int, symbols: List[str]) -> Dict[str, float]:
        causal_df = price_history.iloc[max(0, day - self.vol_window) : day + 1]
        vols: Dict[str, float] = {}
        for sym in symbols:
            if sym in causal_df.columns and len(causal_df) >= 5:
                arr = causal_df[sym].to_numpy(dtype=np.float64)
                rets = np.diff(np.log(np.maximum(arr, 1e-9)))
                v = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else 0.10
                vols[sym] = max(v, 0.01)
            else:
                vols[sym] = 0.10
        return vols

    def compute_target_weights(
        self,
        client: ClientProfile,
        snapshot: MarketSnapshot,
        price_history: pd.DataFrame,
        current_drawdown: float,
    ) -> Dict[str, float]:
        ips = client.ips
        eligible = self._eligible_assets(client)
        if not eligible:
            return {"CASH": 1.0}

        # Keep a small cash buffer (+1.5%) above min_cash_pct to absorb slippage/fees cleanly
        target_cash = min(0.95, ips.min_cash_pct + 0.015)

        # Regime-based equity scaling factor
        regime_eq_scale = {
            MarketRegime.LOW_VOL_BULL: 0.92,
            MarketRegime.NORMAL: 0.85,
            MarketRegime.HIGH_VOL: 0.65,
            MarketRegime.RATE_HIKE: 0.70,
            MarketRegime.CRISIS: 0.40,
        }[snapshot.regime]

        # Dynamic drawdown protection: de-risk as client approaches max_drawdown_limit
        if current_drawdown >= 0.70 * ips.max_drawdown_limit:
            regime_eq_scale *= 0.45
            target_cash = min(0.50, target_cash + 0.08)
        elif current_drawdown >= 0.50 * ips.max_drawdown_limit:
            regime_eq_scale *= 0.75

        investable = max(0.0, 1.0 - target_cash)
        # Keep 2% headroom under max_equity_pct so daily price drift doesn't immediately breach
        safe_eq_cap = max(0.0, ips.max_equity_pct * 0.96)
        target_eq_budget = min(investable, safe_eq_cap * regime_eq_scale)
        target_defensive_budget = max(0.0, investable - target_eq_budget)

        eq_assets = [a for a in eligible if a.asset_class == AssetClass.EQUITY]
        def_assets = [a for a in eligible if a.asset_class != AssetClass.EQUITY]

        vols = self._trailing_vols(price_history, snapshot.day, [a.symbol for a in eligible])
        weights: Dict[str, float] = {}

        # Allocate equity bucket via inverse-volatility weighting
        if eq_assets and target_eq_budget > 0.0:
            inv_v = {a.symbol: 1.0 / vols[a.symbol] for a in eq_assets}
            total_iv = sum(inv_v.values())
            for a in eq_assets:
                weights[a.symbol] = target_eq_budget * (inv_v[a.symbol] / total_iv)
        else:
            target_defensive_budget += target_eq_budget

        # Allocate defensive bucket (shift away from long duration during RATE_HIKE)
        if def_assets and target_defensive_budget > 0.0:
            scores: Dict[str, float] = {}
            for a in def_assets:
                base = 1.0 / vols[a.symbol]
                if snapshot.regime == MarketRegime.RATE_HIKE and a.symbol == "GSEC_10Y":
                    base *= 0.30
                elif snapshot.regime == MarketRegime.CRISIS and a.asset_class == AssetClass.HIGH_YIELD_BOND:
                    base *= 0.15
                elif snapshot.regime == MarketRegime.CRISIS and a.asset_class in (
                    AssetClass.SOVEREIGN_BOND,
                    AssetClass.GOLD,
                ):
                    base *= 1.50
                scores[a.symbol] = base

            total_s = sum(scores.values())
            for a in def_assets:
                weights[a.symbol] = target_defensive_budget * (scores[a.symbol] / total_s)

        # Enforce single-asset cap (with 2% safety margin) and push any excess into CASH
        safe_single_cap = ips.max_single_asset_pct * 0.96
        for sym in list(weights.keys()):
            if weights[sym] > safe_single_cap:
                weights[sym] = safe_single_cap

        allocated = sum(weights.values())
        weights["CASH"] = max(ips.min_cash_pct, 1.0 - allocated)
        return weights