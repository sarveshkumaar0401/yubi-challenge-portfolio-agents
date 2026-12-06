# Submission

Submission details will be added here.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 11, Python 3.13.5, single-threaded execution (50 clients × 504 days = 25,200 client-days, 5 bps fee, 1–25 bps asset spreads, seed=42).
* **Runtime & Throughput:** `15.04 s` total (`1,675.6 cycles/sec`); test suite `20.06 s` (8/8 passed).
* **Decision Latency:** `p50 = 0.5279 ms`, `p95 = 0.9839 ms`, `p99 = 1.2211 ms`.
* **Benchmark Outperformance:** Against the unmanaged `NIFTY_ETF` stress baseline (`-23.18%` CAGR, `49.10%` Max DD), the system achieved `-4.34%` mean CAGR and `13.58%` mean Max DD—delivering **`+18.84%` relative CAGR alpha** and **`35.52%` drawdown reduction**.
* **Compliance & Risk:** `0` breaches across 25,200 client-days. Tier max drawdowns aligned monotonically with risk mandates (Conservative `6.66%`, Institutional `7.21%`, Moderate `12.64%`, Growth `17.15%`, Aggressive `22.59%`).
* **Optimization Impact:** Fixing the drawdown churn loop cut runtime from `30.51 s` to `15.04 s` and reduced executed trades by 85% (`122,125` to `18,844`).
