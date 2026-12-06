"""CLI entrypoint and benchmark/metrics reporter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd

from src.market_sim import build_asset_universe, generate_50_clients, simulate_market_prices
from src.orchestrator import PortfolioOrchestrator


def compute_benchmark_metrics(
    price_df: pd.DataFrame,
    symbol: str = "NIFTY_ETF",
) -> Dict[str, float | str]:
    """Compute unmanaged Buy-and-Hold metrics for the market equity benchmark."""
    asset_cols = [column for column in price_df.columns if column != "day"]
    bench_sym = symbol if symbol in asset_cols else asset_cols[0]
    series = price_df[bench_sym].to_numpy(dtype=np.float64)

    num_days = len(series)
    years = max(num_days / 252.0, 1e-6)
    cagr = (series[-1] / series[0]) ** (1.0 / years) - 1.0

    daily_rets = np.diff(series) / np.maximum(series[:-1], 1e-9)
    ann_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0)) if len(daily_rets) > 1 else 0.0
    rf_daily = 0.05 / 252.0
    excess = daily_rets - rf_daily
    sharpe = (
        float((np.mean(excess) / np.std(excess, ddof=1)) * np.sqrt(252.0))
        if len(excess) > 1 and np.std(excess, ddof=1) > 1e-12
        else 0.0
    )

    running_max = np.maximum.accumulate(series)
    max_dd = float(np.max((running_max - series) / np.maximum(running_max, 1e-9)))

    return {
        "benchmark_symbol": bench_sym,
        "benchmark_cagr_pct": round(cagr * 100.0, 2),
        "benchmark_ann_vol_pct": round(ann_vol * 100.0, 2),
        "benchmark_sharpe": round(sharpe, 3),
        "benchmark_max_drawdown_pct": round(max_dd * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Yubi Wealth Autonomous Multi-Agent Portfolio Management System"
    )
    parser.add_argument("--days", type=int, default=504, help="Simulation horizon in trading days (default: 504 = 2 years)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic reproducibility")
    parser.add_argument("--market-csv", type=str, default=None, help="Optional path to external out-of-sample price CSV")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to write benchmark artifacts")
    args = parser.parse_args()

    universe = build_asset_universe()
    clients = generate_50_clients(seed=args.seed)
    price_df = simulate_market_prices(num_days=args.days, seed=args.seed, csv_path=args.market_csv)

    orchestrator = PortfolioOrchestrator(universe=universe, clients=clients)
    result = orchestrator.run(price_df)

    bench = compute_benchmark_metrics(price_df, symbol="NIFTY_ETF")
    gm = result.global_metrics
    gm.update(bench)
    gm["alpha_vs_benchmark_cagr_pct"] = round(
        gm["mean_cagr_pct"] - float(bench["benchmark_cagr_pct"]),
        2,
    )
    gm["drawdown_reduction_pct"] = round(
        float(bench["benchmark_max_drawdown_pct"]) - gm["mean_max_drawdown_pct"],
        2,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.client_metrics.to_csv(out_dir / "client_metrics.csv", index=False)
    with open(out_dir / "global_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(gm, f, indent=2)

    print("\n" + "=" * 72)
    print("  YUBI WEALTH - AUTONOMOUS MULTI-AGENT PORTFOLIO MANAGEMENT BENCHMARK")
    print("=" * 72)
    print(f"  Accounts Managed       : {gm['num_clients']} distinct client mandates")
    print(f"  Simulation Horizon     : {gm['num_days']} trading days ({gm['total_client_days']:,} client-days)")
    print(f"  Total Runtime          : {gm['total_runtime_sec']} s ({gm['throughput_cycles_per_sec']:,.1f} cycles/sec)")
    print(f"  Decision Latency       : p50={gm['latency_p50_ms']} ms | p95={gm['latency_p95_ms']} ms | p99={gm['latency_p99_ms']} ms")
    print("-" * 72)
    print(f"  Aggregate AUM (Start)  : ${gm['total_aum_start']:,.2f}")
    print(f"  Aggregate AUM (End)    : ${gm['total_aum_end']:,.2f}")
    print(f"  Managed Mean CAGR      : {gm['mean_cagr_pct']}% | Sharpe {gm['mean_sharpe']} | Max DD {gm['mean_max_drawdown_pct']}%")
    print(f"  Unmanaged {bench['benchmark_symbol']}    : {bench['benchmark_cagr_pct']}% | Sharpe {bench['benchmark_sharpe']} | Max DD {bench['benchmark_max_drawdown_pct']}%")
    print(f"  Relative Alpha / DD Cut: {gm['alpha_vs_benchmark_cagr_pct']:+.2f}% CAGR | {gm['drawdown_reduction_pct']:+.2f}% lower Max DD")
    print(f"  Orders (Prop/Exec/Clip/Rej): {gm['total_trades_proposed']} / {gm['total_trades_executed']} / {gm['total_trades_clipped']} / {gm['total_trades_rejected']}")
    print(f"  TOTAL COMPLIANCE BREACHES  : {gm['total_compliance_breaches']}")
    print("=" * 72)

    print("\nPerformance Summary by Client Risk Tier:")
    tier_summary = (
        result.client_metrics.groupby("tier")[["cagr_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct", "breaches"]]
        .mean()
        .round(2)
    )
    print(tier_summary.to_string())
    print(f"\nArtifacts written to: {out_dir.resolve()}\n")


if __name__ == "__main__":
    main()