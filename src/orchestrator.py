"""Client portfolio simulation orchestrator."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.agents.execution_agent import ExecutionLedgerAgent
from src.agents.market_agent import MarketRegimeAgent
from src.agents.risk_agent import RiskMonitorAgent
from src.agents.strategist_agent import StrategistAgent
from src.compliance import FIXED_INCOME_CLASSES, ComplianceGuardian
from src.schemas import (
    AssetMetadata,
    ClientProfile,
    ComplianceDecision,
    ComplianceStatus,
    ExecutionReceipt,
    MarketRegime,
    OrderSide,
    PortfolioState,
)


@dataclass
class SimulationResult:
    client_metrics: pd.DataFrame
    global_metrics: Dict[str, Any]
    audit_log: List[Dict[str, Any]] = field(default_factory=list)
    final_states: Dict[str, PortfolioState] = field(default_factory=dict)
    nav_history: Dict[str, List[float]] = field(default_factory=dict)


class PortfolioOrchestrator:
    """
    Coordinates the 5-agent pipeline across all client accounts over the full horizon.
    """

    def __init__(
        self,
        universe: Dict[str, AssetMetadata],
        clients: List[ClientProfile],
        fee_bps: float = 5.0,
        drift_threshold: float = 0.05,
    ) -> None:
        self.universe = universe
        self.clients = clients
        self.market_agent = MarketRegimeAgent()
        self.strategist = StrategistAgent(universe)
        self.risk_monitor = RiskMonitorAgent(drift_threshold=drift_threshold)
        self.guardian = ComplianceGuardian(universe, fee_bps=fee_bps)
        self.executor = ExecutionLedgerAgent(self.guardian)

    def _audit_portfolio_invariants(
        self,
        client: ClientProfile,
        state: PortfolioState,
        prices: Dict[str, float],
    ) -> List[str]:
        """Independent end-of-day invariant verifier (zero-breach check)."""
        errors: List[str] = []
        ips = client.ips

        if state.cash < -1e-6:
            errors.append("NEGATIVE_CASH")

        for sym, qty in state.holdings.items():
            if qty < -1e-9:
                errors.append(f"SHORT_POSITION:{sym}")
            if qty > 1e-9:
                asset = self.universe[sym]
                if sym in ips.prohibited_assets:
                    errors.append(f"HELD_PROHIBITED_ASSET:{sym}")
                if asset.asset_class in ips.prohibited_asset_classes:
                    errors.append(f"HELD_PROHIBITED_CLASS:{asset.asset_class.value}")
                if ips.esg_only and not asset.esg_compliant:
                    errors.append(f"HELD_NON_ESG:{sym}")
                if asset.asset_class in FIXED_INCOME_CLASSES and asset.credit_rating < ips.min_credit_rating:
                    errors.append(f"HELD_LOW_CREDIT:{sym}")

        return errors

    def run(
        self,
        price_df: pd.DataFrame,
        record_audit_log: bool = False,
    ) -> SimulationResult:
        t_start = time.perf_counter()
        num_days = len(price_df)

        states: Dict[str, PortfolioState] = {
            c.client_id: PortfolioState(
                client_id=c.client_id,
                cash=c.initial_capital,
                peak_nav=c.initial_capital,
            )
            for c in self.clients
        }
        nav_history: Dict[str, List[float]] = {c.client_id: [] for c in self.clients}
        stats: Dict[str, Dict[str, int]] = {
            c.client_id: {"proposed": 0, "approved": 0, "clipped": 0, "rejected": 0, "breaches": 0}
            for c in self.clients
        }

        audit_log: List[Dict[str, Any]] = []
        decision_latencies_ms: List[float] = []
        prev_regime: Optional[MarketRegime] = None

        for day in range(num_days):
            snapshot = self.market_agent.observe(price_df, day)
            prices = snapshot.prices

            for client in self.clients:
                c_start = time.perf_counter()
                cid = client.client_id
                state = states[cid]

                # Reset monthly turnover counter every 21 trading days
                if day > 0 and day % 21 == 0:
                    state.monthly_traded_notional = 0.0

                current_nav = state.nav(prices)
                if current_nav > state.peak_nav:
                    state.peak_nav = current_nav

                dd = state.current_drawdown(prices)
                target_weights = self.strategist.compute_target_weights(
                    client, snapshot, price_df, dd
                )
                proposals = self.risk_monitor.propose_rebalance(
                    client, state, target_weights, snapshot, prev_regime
                )

                for prop in proposals:
                    stats[cid]["proposed"] += 1
                    bypass_turnover = (day == 0) or (
                        dd >= 0.70 * client.ips.max_drawdown_limit
                        and prop.side == OrderSide.SELL
                    )
                    decision: ComplianceDecision = self.guardian.evaluate(
                        prop, client, state, prices, allow_emergency_turnover=bypass_turnover
                    )

                    if decision.status == ComplianceStatus.REJECTED:
                        stats[cid]["rejected"] += 1
                    else:
                        if decision.status == ComplianceStatus.CLIPPED:
                            stats[cid]["clipped"] += 1
                        else:
                            stats[cid]["approved"] += 1

                        receipt: ExecutionReceipt = self.executor.execute(decision, state, prices)
                        if record_audit_log:
                            audit_log.append(receipt.model_dump())

                # End-of-day NAV & independent invariant verification
                eod_nav = state.nav(prices)
                if eod_nav > state.peak_nav:
                    state.peak_nav = eod_nav
                nav_history[cid].append(eod_nav)

                eod_errors = self._audit_portfolio_invariants(client, state, prices)
                if eod_errors:
                    stats[cid]["breaches"] += len(eod_errors)

                decision_latencies_ms.append((time.perf_counter() - c_start) * 1000.0)

            prev_regime = snapshot.regime

        total_runtime = time.perf_counter() - t_start

        # Compute per-client quantitative performance metrics
        rows: List[Dict[str, Any]] = []
        for client in self.clients:
            cid = client.client_id
            navs = np.asarray(nav_history[cid], dtype=np.float64)
            daily_rets = np.diff(navs) / np.maximum(navs[:-1], 1e-9)

            total_ret = (navs[-1] / client.initial_capital) - 1.0
            years = max(num_days / 252.0, 1e-6)
            cagr = (navs[-1] / client.initial_capital) ** (1.0 / years) - 1.0
            ann_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0)) if len(daily_rets) > 1 else 0.0
            rf_daily = 0.05 / 252.0
            excess = daily_rets - rf_daily
            sharpe = (
                float((np.mean(excess) / np.std(excess, ddof=1)) * np.sqrt(252.0))
                if len(excess) > 1 and np.std(excess, ddof=1) > 1e-12
                else 0.0
            )
            running_max = np.maximum.accumulate(navs)
            max_dd = float(np.max((running_max - navs) / np.maximum(running_max, 1e-9)))

            st = states[cid]
            rows.append(
                {
                    "client_id": cid,
                    "tier": client.tier.value,
                    "initial_nav": client.initial_capital,
                    "final_nav": float(navs[-1]),
                    "total_return_pct": total_ret * 100.0,
                    "cagr_pct": cagr * 100.0,
                    "ann_vol_pct": ann_vol * 100.0,
                    "sharpe": sharpe,
                    "max_drawdown_pct": max_dd * 100.0,
                    "proposed": stats[cid]["proposed"],
                    "approved": stats[cid]["approved"],
                    "clipped": stats[cid]["clipped"],
                    "rejected": stats[cid]["rejected"],
                    "fees_paid": st.total_fees_paid,
                    "breaches": stats[cid]["breaches"],
                }
            )

        metrics_df = pd.DataFrame(rows)
        lat_arr = np.asarray(decision_latencies_ms, dtype=np.float64)
        total_cycles = len(self.clients) * num_days

        global_metrics = {
            "num_clients": len(self.clients),
            "num_days": num_days,
            "total_client_days": total_cycles,
            "total_runtime_sec": round(total_runtime, 3),
            "throughput_cycles_per_sec": round(total_cycles / max(total_runtime, 1e-9), 1),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
            "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
            "total_aum_start": round(float(metrics_df["initial_nav"].sum()), 2),
            "total_aum_end": round(float(metrics_df["final_nav"].sum()), 2),
            "mean_cagr_pct": round(float(metrics_df["cagr_pct"].mean()), 2),
            "mean_sharpe": round(float(metrics_df["sharpe"].mean()), 3),
            "mean_max_drawdown_pct": round(float(metrics_df["max_drawdown_pct"].mean()), 2),
            "total_trades_proposed": int(metrics_df["proposed"].sum()),
            "total_trades_executed": int((metrics_df["approved"] + metrics_df["clipped"]).sum()),
            "total_trades_clipped": int(metrics_df["clipped"].sum()),
            "total_trades_rejected": int(metrics_df["rejected"].sum()),
            "total_compliance_breaches": int(metrics_df["breaches"].sum()),
        }

        return SimulationResult(
            client_metrics=metrics_df,
            global_metrics=global_metrics,
            audit_log=audit_log,
            final_states=states,
            nav_history=nav_history,
        )