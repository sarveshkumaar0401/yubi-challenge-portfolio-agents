# Yubi Wealth — Autonomous Multi-Agent Portfolio Management System

**Problem Statement 5:** Autonomous Portfolio Management System managing 50 distinct client accounts across a 2-year (504 trading days) horizon with zero compliance breaches or unsuitable trades.

## Architecture & Execution Flow

```text
Market Price Feed (Causal Slice t)
        │
        ▼
[1] MarketRegimeAgent       ──► Classifies regime (LOW_VOL_BULL / NORMAL / HIGH_VOL / RATE_HIKE / CRISIS)
        │
        ▼
[2] StrategistAgent         ──► Computes inverse-volatility target weights per client IPS & regime
        │
        ▼
[3] RiskMonitorAgent        ──► Detects drift (>=5%) / regime shift / drawdown; emits SELLs before BUYs
        │
        ▼
[4] ComplianceGuardian      ──► Hard deterministic firewall (ESG, credit rating, cash floor, caps, turnover)
        │                       Approves, mathematically clips, or hard-rejects every order
        ▼
[5] ExecutionLedgerAgent    ──► Atomic settlement with bid-ask slippage, fees & conservation-of-value a
```
