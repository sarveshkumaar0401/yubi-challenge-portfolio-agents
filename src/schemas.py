"""Pydantic models for portfolio clients, orders, trades, and state."""
from __future__ import annotations

from enum import Enum, IntEnum
from typing import Dict, List, Optional, Set
from pydantic import BaseModel, ConfigDict, Field, model_validator


class AssetClass(str, Enum):
    EQUITY = "EQUITY"
    SOVEREIGN_BOND = "SOVEREIGN_BOND"
    CORPORATE_BOND = "CORPORATE_BOND"
    HIGH_YIELD_BOND = "HIGH_YIELD_BOND"
    GOLD = "GOLD"
    CASH_EQUIVALENT = "CASH_EQUIVALENT"


class CreditRating(IntEnum):
    """Higher integer value = safer credit quality."""
    UNRATED = 0
    BB = 1
    BBB = 2
    A = 3
    AA = 4
    AAA = 5


class RiskTier(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"
    INSTITUTIONAL_RESTRICTED = "INSTITUTIONAL_RESTRICTED"


class MarketRegime(str, Enum):
    LOW_VOL_BULL = "LOW_VOL_BULL"
    NORMAL = "NORMAL"
    HIGH_VOL = "HIGH_VOL"
    CRISIS = "CRISIS"
    RATE_HIKE = "RATE_HIKE"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class ComplianceStatus(str, Enum):
    APPROVED = "APPROVED"
    CLIPPED = "CLIPPED"    # Order quantity reduced to stay within mandate limits
    REJECTED = "REJECTED"  # Order completely blocked


class AssetMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str = Field(..., min_length=1, max_length=16)
    name: str
    asset_class: AssetClass
    credit_rating: CreditRating = CreditRating.UNRATED
    esg_compliant: bool = True
    sector: str = "BROAD"
    bid_ask_spread_bps: float = Field(default=5.0, ge=0.0, le=500.0)


class InvestmentPolicyStatement(BaseModel):
    """Hard suitability and risk boundaries for a single client account."""
    model_config = ConfigDict(frozen=True)

    risk_tolerance_score: int = Field(..., ge=1, le=10)
    max_equity_pct: float = Field(..., ge=0.0, le=1.0)
    min_cash_pct: float = Field(..., ge=0.01, le=1.0)
    max_single_asset_pct: float = Field(..., gt=0.0, le=1.0)
    max_drawdown_limit: float = Field(..., gt=0.0, le=0.50)
    max_monthly_turnover_pct: float = Field(default=0.30, gt=0.0, le=2.0)
    min_credit_rating: CreditRating = CreditRating.UNRATED
    esg_only: bool = False
    prohibited_assets: Set[str] = Field(default_factory=set)
    prohibited_asset_classes: Set[AssetClass] = Field(default_factory=set)
    allow_leverage: bool = False
    allow_shorting: bool = False

    @model_validator(mode="after")
    def validate_mandate_consistency(self) -> "InvestmentPolicyStatement":
        if self.min_cash_pct + self.max_equity_pct > 1.0 + 1e-9:
            # Permissible only if max_equity_pct is an upper cap, but if min_cash_pct == 1.0,
            # equity cap must be 0.
            if self.min_cash_pct >= 1.0 and self.max_equity_pct > 0.0:
                raise ValueError("max_equity_pct must be 0 when min_cash_pct is 1.0")
        if self.allow_leverage or self.allow_shorting:
            raise ValueError("Leverage and shorting are strictly prohibited under Yubi Wealth mandate")
        return self


class ClientProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    client_id: str = Field(..., min_length=1)
    name: str
    tier: RiskTier
    initial_capital: float = Field(..., gt=0.0)
    ips: InvestmentPolicyStatement


class PortfolioState(BaseModel):
    """Mutable point-in-time state of a client's holdings and cash."""
    client_id: str
    cash: float = Field(..., ge=0.0)
    holdings: Dict[str, float] = Field(default_factory=dict)  # symbol -> units
    peak_nav: float = Field(..., gt=0.0)
    monthly_traded_notional: float = Field(default=0.0, ge=0.0)
    total_fees_paid: float = Field(default=0.0, ge=0.0)
    total_slippage_paid: float = Field(default=0.0, ge=0.0)

    def nav(self, prices: Dict[str, float]) -> float:
        holdings_val = sum(qty * prices[sym] for sym, qty in self.holdings.items() if qty > 0.0)
        return self.cash + holdings_val

    def weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        total = self.nav(prices)
        if total <= 0.0:
            return {"CASH": 1.0}
        w = {sym: (qty * prices[sym]) / total for sym, qty in self.holdings.items() if qty > 0.0}
        w["CASH"] = self.cash / total
        return w

    def current_drawdown(self, prices: Dict[str, float]) -> float:
        current = self.nav(prices)
        if self.peak_nav <= 0.0:
            return 0.0
        return max(0.0, (self.peak_nav - current) / self.peak_nav)


class OrderProposal(BaseModel):
    """Candidate trade emitted by the Drift & Risk Monitor Agent."""
    model_config = ConfigDict(frozen=True)

    order_id: str
    client_id: str
    day: int = Field(..., ge=0)
    symbol: str
    side: OrderSide
    quantity: float = Field(..., gt=0.0)
    estimated_price: float = Field(..., gt=0.0)
    proposed_by: str = "RiskMonitorAgent"
    rationale: str = ""


class ComplianceDecision(BaseModel):
    """Deterministic verdict from the Compliance Guardian Agent."""
    model_config = ConfigDict(frozen=True)

    status: ComplianceStatus
    original_order: OrderProposal
    final_order: Optional[OrderProposal] = None
    violations: List[str] = Field(default_factory=list)
    notes: str = ""


class ExecutionReceipt(BaseModel):
    """Atomic settlement record emitted by the Execution & Ledger Agent."""
    model_config = ConfigDict(frozen=True)

    order_id: str
    client_id: str
    day: int
    symbol: str
    side: OrderSide
    executed_qty: float = Field(..., gt=0.0)
    execution_price: float = Field(..., gt=0.0)
    fee: float = Field(..., ge=0.0)
    slippage_cost: float = Field(..., ge=0.0)
    nav_before: float = Field(..., gt=0.0)
    nav_after: float = Field(..., gt=0.0)


class MarketSnapshot(BaseModel):
    """Strictly causal market state for day t (never contains t+1 data)."""
    model_config = ConfigDict(frozen=True)

    day: int = Field(..., ge=0)
    prices: Dict[str, float]
    regime: MarketRegime
    annualized_equity_vol: float = Field(..., ge=0.0)
    equity_drawdown: float = Field(..., ge=0.0)