"""Deterministic compliance guardian and hard invariants."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from src.schemas import (
    AssetClass,
    AssetMetadata,
    ClientProfile,
    ComplianceDecision,
    ComplianceStatus,
    OrderProposal,
    OrderSide,
    PortfolioState,
)


FIXED_INCOME_CLASSES = {
    AssetClass.SOVEREIGN_BOND,
    AssetClass.CORPORATE_BOND,
    AssetClass.HIGH_YIELD_BOND,
}


class ComplianceGuardian:
    """
    Deterministic, hard-invariant firewall between trading agents and execution.
    Guarantees zero mandate violations, zero shorting/leverage, and strict cash solvency.
    """

    def __init__(
        self,
        universe: Dict[str, AssetMetadata],
        fee_bps: float = 5.0,
        min_trade_notional: float = 50.0,
    ) -> None:
        self.universe = universe
        self.fee_rate = fee_bps / 10_000.0
        self.min_trade_notional = min_trade_notional

    def execution_price_for(self, symbol: str, side: OrderSide, mid_price: float) -> float:
        spread_bps = self.universe[symbol].bid_ask_spread_bps
        half_spread = (spread_bps / 10_000.0) * 0.5
        if side == OrderSide.BUY:
            return mid_price * (1.0 + half_spread)
        return mid_price * (1.0 - half_spread)

    def evaluate(
        self,
        order: OrderProposal,
        client: ClientProfile,
        state: PortfolioState,
        prices: Dict[str, float],
        allow_emergency_turnover: bool = False,
    ) -> ComplianceDecision:
        violations: List[str] = []
        ips = client.ips

        # 1. Market data & asset universe integrity check
        if order.symbol not in self.universe:
            return self._reject(order, ["UNKNOWN_ASSET_SYMBOL"])

        price = prices.get(order.symbol, math.nan)
        if not math.isfinite(price) or price <= 0.0:
            return self._reject(order, ["INVALID_OR_MISSING_MARKET_PRICE"])

        if not math.isfinite(order.quantity) or order.quantity <= 0.0:
            return self._reject(order, ["INVALID_ORDER_QUANTITY"])

        asset = self.universe[order.symbol]
        nav = state.nav(prices)
        if not math.isfinite(nav) or nav <= 0.0:
            return self._reject(order, ["INSOLVENT_PORTFOLIO_NAV"])

        exec_price = self.execution_price_for(order.symbol, order.side, price)

        # 2. SELL path: enforce no shorting + turnover ceiling
        if order.side == OrderSide.SELL:
            held = state.holdings.get(order.symbol, 0.0)
            if held <= 1e-9:
                return self._reject(order, ["SHORT_SELLING_PROHIBITED"])

            allowed_qty = min(order.quantity, held)
            if allowed_qty < order.quantity - 1e-9:
                violations.append("CLIPPED_TO_AVAILABLE_HOLDINGS_NO_SHORTING")

            if not allow_emergency_turnover:
                rem_turnover = max(0.0, ips.max_monthly_turnover_pct * nav - state.monthly_traded_notional)
                max_turn_qty = rem_turnover / exec_price
                if max_turn_qty < allowed_qty - 1e-9:
                    allowed_qty = max_turn_qty * (1.0 - 1e-6)
                    violations.append("CLIPPED_BY_MONTHLY_TURNOVER_CAP")

            if allowed_qty * price < self.min_trade_notional:
                violations.append("BELOW_MIN_TRADE_NOTIONAL_AFTER_CLIPPING")
                return self._reject(order, violations)

            return self._finalize(
                order, allowed_qty, exec_price, violations, client, state, prices,
                allow_emergency_turnover,
            )

        # 3. BUY path: hard suitability & eligibility checks
        if order.symbol in ips.prohibited_assets:
            violations.append(f"PROHIBITED_ASSET:{order.symbol}")
        if asset.asset_class in ips.prohibited_asset_classes:
            violations.append(f"PROHIBITED_ASSET_CLASS:{asset.asset_class.value}")
        if ips.esg_only and not asset.esg_compliant:
            violations.append(f"ESG_VIOLATION:{order.symbol}")
        if asset.asset_class in FIXED_INCOME_CLASSES and asset.credit_rating < ips.min_credit_rating:
            violations.append(
                f"CREDIT_RATING_BREACH:{asset.credit_rating.name}<{ips.min_credit_rating.name}"
            )

        if violations:
            return self._reject(order, violations)

        # 4. BUY path: exact algebraic clipping across all quantitative caps
        # Cost per unit (slippage + fee) reduces post-trade NAV by delta_per_unit
        gross_unit_cost = exec_price * (1.0 + self.fee_rate)
        delta_per_unit = max(0.0, gross_unit_cost - price)

        allowed_qty = order.quantity

        # 4a. Liquidity / minimum cash floor: Cash' >= min_cash_pct * NAV'
        m = ips.min_cash_pct
        cash_denom = gross_unit_cost * (1.0 - m) + m * price
        max_cash_qty = max(0.0, (state.cash - m * nav) / cash_denom)
        if max_cash_qty < allowed_qty - 1e-9:
            allowed_qty = max_cash_qty
            violations.append("CLIPPED_BY_MIN_CASH_FLOOR")

        # 4b. Single-asset concentration cap: V_sym' <= max_single_asset_pct * NAV'
        c = ips.max_single_asset_pct
        current_sym_val = state.holdings.get(order.symbol, 0.0) * price
        max_single_qty = max(0.0, (c * nav - current_sym_val) / (price + c * delta_per_unit))
        if max_single_qty < allowed_qty - 1e-9:
            allowed_qty = max_single_qty
            violations.append("CLIPPED_BY_SINGLE_ASSET_CAP")

        # 4c. Equity asset-class cap: V_eq' <= max_equity_pct * NAV'
        if asset.asset_class == AssetClass.EQUITY:
            e = ips.max_equity_pct
            current_eq_val = sum(
                qty * prices[sym]
                for sym, qty in state.holdings.items()
                if qty > 0.0 and self.universe[sym].asset_class == AssetClass.EQUITY
            )
            max_eq_qty = max(0.0, (e * nav - current_eq_val) / (price + e * delta_per_unit))
            if max_eq_qty < allowed_qty - 1e-9:
                allowed_qty = max_eq_qty
                violations.append("CLIPPED_BY_MAX_EQUITY_CAP")

        # 4d. Monthly turnover cap (bypassed only for initial funding or emergency de-risking)
        if not allow_emergency_turnover:
            rem_turnover = max(
                0.0,
                ips.max_monthly_turnover_pct * nav - state.monthly_traded_notional,
            )
            max_turn_qty = rem_turnover / exec_price
            if max_turn_qty < allowed_qty - 1e-9:
                allowed_qty = max_turn_qty
                violations.append("CLIPPED_BY_MONTHLY_TURNOVER_CAP")

        # Apply tiny floating-point safety margin when clipped
        if violations:
            allowed_qty *= (1.0 - 1e-6)

        if allowed_qty * price < self.min_trade_notional:
            violations.append("BELOW_MIN_TRADE_NOTIONAL_AFTER_CLIPPING")
            return self._reject(order, violations)

        return self._finalize(
            order, allowed_qty, exec_price, violations, client, state, prices,
            allow_emergency_turnover,
        )

    def _finalize(
        self,
        order: OrderProposal,
        allowed_qty: float,
        exec_price: float,
        violations: List[str],
        client: ClientProfile,
        state: PortfolioState,
        prices: Dict[str, float],
        allow_emergency_turnover: bool = False,
    ) -> ComplianceDecision:
        """Defense-in-depth: simulate exact post-trade state and assert every invariant."""
        post_ok, post_errors = self.verify_post_trade_invariants(
            order.symbol,
            order.side,
            allowed_qty,
            exec_price,
            client,
            state,
            prices,
            allow_emergency_turnover,
        )
        if not post_ok:
            return self._reject(order, violations + post_errors)

        was_clipped = allowed_qty < order.quantity - 1e-9
        final_order = order.model_copy(update={"quantity": float(allowed_qty)})
        status = ComplianceStatus.CLIPPED if was_clipped else ComplianceStatus.APPROVED
        return ComplianceDecision(
            status=status,
            original_order=order,
            final_order=final_order,
            violations=violations,
            notes="Verified post-trade invariants" if not was_clipped else "Projected onto feasible mandate region",
        )

    def verify_post_trade_invariants(
        self,
        symbol: str,
        side: OrderSide,
        qty: float,
        exec_price: float,
        client: ClientProfile,
        state: PortfolioState,
        prices: Dict[str, float],
        allow_emergency_turnover: bool = False,
    ) -> Tuple[bool, List[str]]:
        ips = client.ips
        errors: List[str] = []
        if not math.isfinite(qty) or qty <= 0.0:
            return False, ["INVALID_POST_TRADE_QUANTITY"]
        if not math.isfinite(exec_price) or exec_price <= 0.0:
            return False, ["INVALID_POST_TRADE_EXECUTION_PRICE"]
        if symbol not in self.universe or symbol not in prices:
            return False, ["UNKNOWN_POST_TRADE_ASSET"]

        fee = qty * exec_price * self.fee_rate
        holdings = dict(state.holdings)
        if side == OrderSide.BUY:
            cash_after = state.cash - qty * exec_price - fee
            holdings[symbol] = holdings.get(symbol, 0.0) + qty
        else:
            held = holdings.get(symbol, 0.0)
            if qty > held + 1e-9:
                return False, ["SHORT_SELLING_PROHIBITED"]
            cash_after = state.cash + qty * exec_price - fee
            holdings[symbol] = max(0.0, held - qty)

        if not math.isfinite(cash_after) or cash_after < -1e-8:
            errors.append("NEGATIVE_CASH_BALANCE")

        post_values: Dict[str, float] = {}
        for held_symbol, held_qty in holdings.items():
            if not math.isfinite(held_qty) or held_qty < -1e-9:
                errors.append(f"INVALID_HOLDING:{held_symbol}")
                continue
            if held_qty <= 0.0:
                continue
            held_price = prices.get(held_symbol)
            if held_price is None or not math.isfinite(held_price) or held_price <= 0.0:
                errors.append(f"INVALID_OR_MISSING_HOLDING_PRICE:{held_symbol}")
                continue
            if held_symbol not in self.universe:
                errors.append(f"UNKNOWN_HOLDING_ASSET:{held_symbol}")
                continue
            post_values[held_symbol] = held_qty * held_price

        post_nav = cash_after + sum(post_values.values())
        if not math.isfinite(post_nav) or post_nav <= 0.0:
            errors.append("INSOLVENT_POST_TRADE_NAV")
            return False, errors

        if cash_after < ips.min_cash_pct * post_nav - 1e-7:
            errors.append("MIN_CASH_FLOOR_BREACH")

        for held_symbol, value in post_values.items():
            if value > ips.max_single_asset_pct * post_nav + 1e-7:
                errors.append(f"SINGLE_ASSET_LIMIT_BREACH:{held_symbol}")

        equity_value = sum(
            value
            for held_symbol, value in post_values.items()
            if self.universe[held_symbol].asset_class == AssetClass.EQUITY
        )
        if equity_value > ips.max_equity_pct * post_nav + 1e-7:
            errors.append("MAX_EQUITY_LIMIT_BREACH")

        if not allow_emergency_turnover:
            traded_notional = state.monthly_traded_notional + qty * exec_price
            if traded_notional > ips.max_monthly_turnover_pct * state.nav(prices) + 1e-7:
                errors.append("MONTHLY_TURNOVER_LIMIT_BREACH")

        return not errors, errors

    @staticmethod
    def _reject(order: OrderProposal, violations: List[str]) -> ComplianceDecision:
        return ComplianceDecision(
            status=ComplianceStatus.REJECTED,
            original_order=order,
            final_order=None,
            violations=violations,
            notes="Order rejected by deterministic compliance checks",
        )