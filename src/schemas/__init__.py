"""
Structured output schemas for the On-Chain Research Agent.
"""

from src.schemas.risk_report import (
    RiskReport,
    RiskLevel,
    Recommendation,
    TVLTrend,
    RiskFactor,
)
from src.schemas.output_parser import parse_risk_report

__all__ = [
    "RiskReport",
    "RiskLevel",
    "Recommendation",
    "TVLTrend",
    "RiskFactor",
    "parse_risk_report",
]