"""Trade execution agent."""
from __future__ import annotations

from typing import Dict

from src.compliance import ComplianceGuardian
from src.schemas import (
    ComplianceDecision,
    ComplianceStatus,
    ExecutionReceipt,
    OrderSide,
    PortfolioState,
)


class ExecutionLedgerAgent:
    """
    Atomic trade settlement engine.
    Only accepts ComplianceGuardian-verified decisions and preserves exact accounting.
    """

    def __init__(self, guardian: ComplianceGuardian) -> None:
        self.guardian = guardian

    def execute(
        self,
        decision: ComplianceDecision,
        state: PortfolioState,
        prices: Dict[str, float],
    ) -> ExecutionReceipt:
        if decision.status == ComplianceStatus.REJECTED or decision.final_order is None:
            raise ValueError("ExecutionLedgerAgent refused an unapproved order")

        order = decision.final_order
        mid_price = prices[order.symbol]
        exec_price = self.guardian.execution_price_for(order.symbol, order.side, mid_price)
        qty = order.quantity
        notional = qty * exec_price
        fee = notional * self.guardian.fee_rate
        slippage_cost = qty * abs(exec_price - mid_price)

        nav_before = state.nav(prices)

        if order.side == OrderSide.BUY:
            total_debit = notional + fee
            if total_debit > state.cash + 1e-6:
                raise RuntimeError(f"Atomic settlement prevented negative cash for {order.client_id}")
            state.cash = max(0.0, state.cash - total_debit)
            state.holdings[order.symbol] = state.holdings.get(order.symbol, 0.0) + qty
        else:
            held = state.holdings.get(order.symbol, 0.0)
            if qty > held + 1e-9:
                raise RuntimeError(f"Atomic settlement prevented shorting for {order.client_id}")
            new_qty = max(0.0, held - qty)
            if new_qty <= 1e-12:
                state.holdings.pop(order.symbol, None)
            else:
                state.holdings[order.symbol] = new_qty
            state.cash += notional - fee

        state.monthly_traded_notional += notional
        state.total_fees_paid += fee
        state.total_slippage_paid += slippage_cost

        nav_after = state.nav(prices)

        return ExecutionReceipt(
            order_id=order.order_id,
            client_id=order.client_id,
            day=order.day,
            symbol=order.symbol,
            side=order.side,
            executed_qty=qty,
            execution_price=exec_price,
            fee=fee,
            slippage_cost=slippage_cost,
            nav_before=nav_before,
            nav_after=nav_after,
        )