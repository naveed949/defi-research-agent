"""Unit tests for the structured output parser (LLM call mocked)."""

import json

import pytest

from src.llm_client import MiniMaxClient
from src.schemas import output_parser
from src.schemas.risk_report import RiskLevel, Recommendation


def _canned_response(payload: dict) -> dict:
    """Build an Anthropic-style response wrapping JSON in a markdown fence."""
    return {
        "content": [
            {"type": "text", "text": f"```json\n{json.dumps(payload)}\n```"}
        ]
    }


async def test_parse_risk_report_extracts_fenced_json(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test")
    payload = {
        "protocol_name": "Aave V3",
        "overall_risk_level": "low",
        "recommendation": "safe",
        "tvl_usd": 1500.0,
        "tvl_trend": "growing",
        "risk_factors": [
            {"category": "audit", "severity": "low", "title": "Audited",
             "description": "Multiple audits", "evidence": "3 firms"}
        ],
        "positive_signals": ["High TVL"],
        "summary": "Solid protocol.",
    }

    async def fake_request(self, *args, **kwargs):
        return _canned_response(payload)

    monkeypatch.setattr(MiniMaxClient, "_request", fake_request)

    report = await output_parser.parse_risk_report("Aave looks safe.", "Aave V3", [])
    assert report.overall_risk_level == RiskLevel.LOW
    assert report.recommendation == Recommendation.SAFE
    assert report.tvl_usd == 1500.0
    assert len(report.risk_factors) == 1
    assert report.risk_factors[0].category == "audit"


async def test_parse_risk_report_falls_back_on_bad_json(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_KEY", "test")

    async def fake_request(self, *args, **kwargs):
        return {"content": [{"type": "text", "text": "not json at all"}]}

    monkeypatch.setattr(MiniMaxClient, "_request", fake_request)

    tools_results = [{
        "tool": "GetProtocolTVL",
        "args": {},
        "result": json.dumps({"current_tvl_usd": 999.0, "change_7d_pct": 2.5}),
    }]
    report = await output_parser.parse_risk_report("text", "Compound", tools_results)
    # Fallback path: medium/research_more, but TVL pulled from tool results.
    assert report.recommendation == Recommendation.RESEARCH_MORE
    assert report.tvl_usd == 999.0
