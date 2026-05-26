"""
Structured output schemas for the On-Chain Research Agent.

These Pydantic models define the machine-readable output format
for risk reports. Used with the output parser to ensure reliable
structured extraction from the LLM.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Recommendation(str, Enum):
    SAFE = "safe"
    CAUTION = "caution"
    AVOID = "avoid"
    RESEARCH_MORE = "research_more"


class TVLTrend(str, Enum):
    GROWING = "growing"
    STABLE = "stable"
    DECLINING = "declining"
    UNKNOWN = "unknown"


class RiskFactor(BaseModel):
    """A single risk factor identified during analysis."""

    category: str = Field(
        description="Risk category: tvl, audit, code, governance, yield, centralization, exploit_history",
    )
    severity: RiskLevel = Field(
        description="How severe is this risk factor",
    )
    title: str = Field(
        description="Short title for this risk (e.g. 'No external audits', 'High holder concentration')",
    )
    description: str = Field(
        description="Plain English explanation of the risk and why it matters",
    )
    evidence: Optional[str] = Field(
        default=None,
        description="Supporting data point (e.g. '85% of tokens held by top 5 addresses')",
    )


class RiskReport(BaseModel):
    """The complete structured risk report for a DeFi protocol.

    Produced by the output parser at the end of the ReAct loop.
    Machine-readable — can be stored, searched, and compared programmatically.
    """

    protocol_name: str = Field(
        description="Official protocol name (e.g. 'Aave V3', 'Compound')",
    )
    protocol_slug: Optional[str] = Field(
        default=None,
        description="DeFiLlama slug if available (e.g. 'aave-v3')",
    )

    overall_risk_level: RiskLevel = Field(
        description="Aggregate risk assessment across all dimensions",
    )
    recommendation: Recommendation = Field(
        description="Actionable recommendation for the user",
    )

    tvl_usd: Optional[float] = Field(
        default=None,
        description="Current Total Value Locked in USD",
    )
    tvl_trend: TVLTrend = Field(
        default=TVLTrend.UNKNOWN,
        description="TVL direction over the past 7 days",
    )
    tvl_change_7d_pct: Optional[float] = Field(
        default=None,
        description="7-day TVL percentage change",
    )

    risk_factors: list[RiskFactor] = Field(
        default_factory=list,
        description="All identified risk factors, sorted by severity (most severe first)",
    )

    positive_signals: list[str] = Field(
        default_factory=list,
        description="What this protocol does well — specific strengths",
    )

    tvl_sufficient: bool = Field(
        default=False,
        description="Is TVL high enough to indicate market confidence (> $50M threshold)",
    )
    audit_status: str = Field(
        default="unknown",
        description="Audit status: 'audited', 'partial', 'none', or 'unknown'",
    )
    exploit_history: bool = Field(
        default=False,
        description="Has this protocol been exploited in the past",
    )

    summary: str = Field(
        description="2-3 sentence plain English summary for non-technical users",
    )
    key_metrics: Optional[dict] = Field(
        default=None,
        description="Raw numbers: TVL, number of chains, holder count, etc.",
    )