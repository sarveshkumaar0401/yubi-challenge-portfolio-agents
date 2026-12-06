"""Portfolio risk agent."""
from __future__ import annotations

from typing import Dict, List, Optional
import uuid

from src.schemas import (
    ClientProfile,
    MarketRegime,
    MarketSnapshot,
    OrderProposal,
    OrderSide,
    PortfolioState,
)


class RiskMonitorAgent:
    """
    Tracks portfolio drift, regime transitions, and drawdown proximity.
    Emits SELL proposals before BUY proposals so cash settles cleanly.
    """

    def __init__(
        self,
        drift_threshold: float = 0.05,
        min_trade_notional: float = 100.0,
    ) -> None:
        self.drift_threshold = drift_threshold
        self.min_trade_notional = min_trade_notional

    def propose_rebalance(
        self,
        client: ClientProfile,
        state: PortfolioState,
        target_weights: Dict[str, float],
        snapshot: MarketSnapshot,
        prev_regime: Optional[MarketRegime],
    ) -> List[OrderProposal]:
        prices = snapshot.prices
        nav = state.nav(prices)
        if nav <= 0.0:
            return []

        current_weights = state.weights(prices)
        all_symbols = set(current_weights.keys()) | set(target_weights.keys())
        all_symbols.discard("CASH")

        # Determine if rebalance is needed
        is_initial_deploy = snapshot.day == 0
        regime_changed = prev_regime is not None and prev_regime != snapshot.regime
        max_drift = max(
            (abs(current_weights.get(sym, 0.0) - target_weights.get(sym, 0.0)) for sym in all_symbols),
            default=0.0,
        )
        dd_alert = (
            state.current_drawdown(prices) >= 0.70 * client.ips.max_drawdown_limit
            and max_drift >= 0.02
        )

        if not (
            is_initial_deploy
            or regime_changed
            or max_drift >= self.drift_threshold
            or dd_alert
        ):
            return []

        rationale = (
            "INITIAL_DEPLOY" if is_initial_deploy
            else "DRAWDOWN_PROTECTION" if dd_alert
            else f"REGIME_SHIFT:{snapshot.regime.value}" if regime_changed
            else f"DRIFT_REBALANCE:{max_drift:.3f}"
        )

        sells: List[OrderProposal] = []
        buys: List[OrderProposal] = []

        for sym in sorted(all_symbols):
            price = prices.get(sym, 0.0)
            if price <= 0.0:
                continue

            cur_w = current_weights.get(sym, 0.0)
            tgt_w = target_weights.get(sym, 0.0)
            diff_notional = (tgt_w - cur_w) * nav

            if abs(diff_notional) < self.min_trade_notional:
                continue

            qty = abs(diff_notional) / price
            order_id = f"{client.client_id}-D{snapshot.day}-{sym}-{uuid.uuid4().hex[:6]}"

            if diff_notional < 0:
                held = state.holdings.get(sym, 0.0)
                sell_qty = min(qty, held)
                if sell_qty * price >= self.min_trade_notional:
                    sells.append(
                        OrderProposal(
                            order_id=order_id,
                            client_id=client.client_id,
                            day=snapshot.day,
                            symbol=sym,
                            side=OrderSide.SELL,
                            quantity=sell_qty,
                            estimated_price=price,
                            rationale=rationale,
                        )
                    )
            else:
                buys.append(
                    OrderProposal(
                        order_id=order_id,
                        client_id=client.client_id,
                        day=snapshot.day,
                        symbol=sym,
                        side=OrderSide.BUY,
                        quantity=qty,
                        estimated_price=price,
                        rationale=rationale,
                    )
                )

        # Always execute SELLS before BUYS so proceeds fund subsequent purchases
        return sells + buys