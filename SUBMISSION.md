**Submission Header:** Problem 5 - Autonomous Portfolio Management System  
**Candidate Name:** Sarvesh Kumaar  
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE2133  
**GitHub Repository Link:** https://github.com/sarveshkumaar0401/yubi-challenge-portfolio-agents.git  
**Target Commit Hash:** eb4de5f2d2db69ee5042c006b92521905a97d2a3  

## 1. Problem Definition
This system continuously rebalances 50 client portfolios across shifting market regimes while guaranteeing zero regulatory or suitability violations. Unlike non-deterministic LLM decisions, it pairs regime-aware quantitative agents with a deterministic mathematical compliance firewall over a 504-day (2-year) horizon.

## 2. Solution Approach with Use Case
From a wealth-operations perspective, the system executes five sequential stages daily across 50 heterogeneous accounts (Conservative, Moderate, Growth, Aggressive, and Institutional-Restricted):
1. **Observe:** `MarketRegimeAgent` reads strictly causal price history up to day `t` to classify market stress (`CRISIS`, `RATE_HIKE`, `HIGH_VOL`, `NORMAL`, `LOW_VOL_BULL`).
2. **Allocate:** `StrategistAgent` filters eligible instruments per client Investment Policy Statement (IPS) and computes inverse-volatility target weights scaled by regime and drawdown proximity.
3. **Monitor:** `RiskMonitorAgent` evaluates drift (`>=5%`), regime shifts, and drawdown alerts, emitting `SELL` orders before `BUY` orders so cash settles prior to reinvestment.
4. **Enforce:** `ComplianceGuardian` validates every proposal against hard suitability and post-trade quantitative limits—approving, algebraically clipping, or rejecting orders.
5. **Settle:** `ExecutionLedgerAgent` executes approved trades atomically with bid-ask slippage and 5 bps fees, followed by an independent end-of-day audit.

**Key Trade-Off:** We chose a deterministic local multi-agent engine over per-tick LLM API calls to guarantee sub-millisecond latency, reproducibility, and zero external failure modes under the 3-minute cutoff.

## 3. User Interface Design
The CLI dashboard (`python -m src.main`) reports aggregate AUM, tier-level results, latency, and compliance counts. It exports `outputs/client_metrics.csv` and `outputs/global_benchmark.json` for BI or portal ingestion.

## 4. System Architecture & Technical Approach
* **Data Contracts:** Pydantic v2 frozen orders and decisions prevent malformed or mutated in-memory records.
* **Market Model:** Cholesky-correlated Geometric Brownian Motion covers 10 assets with equity-crash and rate-hike regimes, plus `--market-csv` out-of-sample ingestion.
* **Portfolio Formulation:** Inverse-volatility weights (`w_i ∝ 1 / σ_i`) use exact post-trade projection under cash-floor, single-asset, and equity caps, including slippage and fees.

## 5. Invariants, Concurrency & Edge Conditions
Verified via `pytest` and `Hypothesis` property-based fuzzing (8/8 passing):
* **Zero Compliance Breaches:** Strict enforcement of prohibited assets/classes, ESG mandates, ordered fixed-income credit ratings (`BB` through `AAA`), no shorting, and no leverage.
* **Exact Conservation of Value:** Every trade satisfies `NAV_before - NAV_after == fee + slippage` within `1e-4`.
* **Zero Look-Ahead Bias:** Perturbing future prices (`t >= 30`) produces bit-for-bit identical trades and NAVs for `t < 30`.
* **Adversarial Edge Cases:** Explicit tests prove stability under `-50%` single-day flash crashes, rogue agent proposals (non-ESG, sub-AAA, naked shorts, 99% single-asset buys), and `NaN`/negative price ticks.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Docker (`python:3.11-slim`, Linux, single-threaded; 50 clients × 504 days = 25,200 client-days, 5 bps fee, 1–25 bps spreads, seed=42).
* **Runtime & Throughput:** `12.916 s` simulation (`1,951.0 cycles/sec`); test suite `16.86 s` (8/8 passed); full cold Docker build + test + run `~106 s` (< 180 s limit).
* **Decision Latency:** `p50 = 0.4408 ms`, `p95 = 0.9156 ms`, `p99 = 1.2188 ms`.
* **Benchmark Outperformance:** Against the unmanaged `NIFTY_ETF` stress baseline (`-23.18%` CAGR, `49.10%` Max DD), the system achieved `-4.34%` mean CAGR and `13.58%` mean Max DD—delivering **`+18.84%` relative CAGR alpha** and **`35.52%` drawdown reduction**.
* **Compliance & Risk:** `0` breaches across 25,200 client-days. Tier max drawdowns aligned monotonically with risk mandates (Conservative `6.66%`, Institutional `7.21%`, Moderate `12.64%`, Growth `17.15%`, Aggressive `22.59%`).
* **Optimization Impact:** Fixing the drawdown churn loop cut runtime from `30.51 s` to `12.92 s` and reduced executed trades by 85% (`122,125` to `18,844`).

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Offs:** Prioritized per-order post-trade safety over batch checks and used in-memory state for simulation.
* **10x Scale Bottleneck:** Python loops and per-client pandas slicing (`iloc[:day+1]`) will saturate CPU and memory.
* **Remediation:** Precompute NumPy volatility views, partition accounts across stateless Kafka workers, and persist ledgers to PostgreSQL with Redis caching.

## 8. AI Assistance Audit Log (Mandatory)
**Tools Used:** Gemini (architecture design, code scaffolding, test generation).  
**Bugs Diagnosed & Fixed:** During Day-0 testing, AI-generated logic in `ComplianceGuardian` applied the ongoing `25%` monthly turnover cap to initial account onboarding, stranding `75.01%` of Client 1's capital in cash (`Proposed: 8, Executed: 3`). A second AI-generated bug in `RiskMonitorAgent` triggered `dd_alert` continuously during drawdowns without checking drift, causing daily churn (`122,125` trades). Both were diagnosed via empirical runs and fixed by scoping turnover bypasses strictly to Day-0 funding and emergency `SELL` de-risking, and gating drawdown rebalances on `max_drift >= 0.02`.
