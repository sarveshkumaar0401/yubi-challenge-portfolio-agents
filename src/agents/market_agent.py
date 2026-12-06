"""Market data agent."""
from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd

from src.schemas import MarketRegime, MarketSnapshot


class MarketRegimeAgent:
    """
    Strictly causal market observer.
    Classifies the daily market regime using only historical prices up to day t.
    """

    def __init__(
        self,
        equity_benchmark: str = "NIFTY_ETF",
        bond_benchmark: str = "GSEC_10Y",
        vol_window: int = 20,
    ) -> None:
        self.equity_benchmark = equity_benchmark
        self.bond_benchmark = bond_benchmark
        self.vol_window = vol_window

    def observe(self, price_history: pd.DataFrame, day: int) -> MarketSnapshot:
        """
        price_history: full or truncated DataFrame; sliced strictly to iloc[: day + 1]
        to prevent any look-ahead bias.
        """
        causal_df = price_history.iloc[: day + 1]
        row = causal_df.iloc[-1]
        prices: Dict[str, float] = {
            col: float(row[col]) for col in causal_df.columns if col != "day"
        }

        eq_col = self.equity_benchmark if self.equity_benchmark in causal_df.columns else next(iter(prices))
        eq_series = causal_df[eq_col].to_numpy(dtype=np.float64)

        # Rolling annualized equity volatility
        if len(eq_series) >= 5:
            window = eq_series[-(self.vol_window + 1) :]
            rets = np.diff(np.log(np.maximum(window, 1e-9)))
            ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else 0.15
        else:
            ann_vol = 0.15

        # Peak-to-trough equity drawdown up to day t
        running_peak = float(np.max(eq_series))
        eq_dd = max(0.0, (running_peak - float(eq_series[-1])) / running_peak) if running_peak > 0 else 0.0

        # Bond 20-day return to detect rapid rate-hike selloffs
        bond_ret_20d = 0.0
        if self.bond_benchmark in causal_df.columns and len(causal_df) >= 21:
            b_series = causal_df[self.bond_benchmark].to_numpy(dtype=np.float64)
            bond_ret_20d = float((b_series[-1] - b_series[-21]) / max(b_series[-21], 1e-9))

        # Regime classification
        if eq_dd >= 0.10 or ann_vol >= 0.30:
            regime = MarketRegime.CRISIS
        elif bond_ret_20d <= -0.03:
            regime = MarketRegime.RATE_HIKE
        elif ann_vol >= 0.22 or eq_dd >= 0.06:
            regime = MarketRegime.HIGH_VOL
        elif ann_vol <= 0.14 and eq_dd <= 0.02:
            regime = MarketRegime.LOW_VOL_BULL
        else:
            regime = MarketRegime.NORMAL

        return MarketSnapshot(
            day=day,
            prices=prices,
            regime=regime,
            annualized_equity_vol=ann_vol,
            equity_drawdown=eq_dd,
        )