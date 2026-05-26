"""
Output parser for the On-Chain Research Agent.

Takes the raw text output from the ReAct agent and parses it into
a structured RiskReport using instructor (which wraps LLM calls with
reliable Pydantic extraction).

The key insight: we parse the text into a structured format, so even if the
agent writes freeform text, we extract the structured fields. This is more
robust than asking the agent to output JSON directly (which often fails with
smaller models like MiniMax M2.7).
"""

from __future__ import annotations

import json
import os
from typing import Optional

import instructor

from src.llm_client import MiniMaxClient
from src.schemas.risk_report import RiskReport, RiskLevel, Recommendation, TVLTrend, RiskFactor


SYSTEM_PROMPT_PARSE = """You are a DeFi risk report parser. Extract structured data from natural language reports.

Given a freeform risk assessment, extract the key information into the structured format.
Be precise — use the exact enum values. When uncertain, use the safer option."""


async def parse_risk_report(
    raw_text: str,
    protocol_name: str,
    tools_results: list[dict],
) -> RiskReport:
    """Parse raw agent output into a structured RiskReport.

    Args:
        raw_text: The agent's freeform text output
        protocol_name: Name of the protocol (from the query)
        tools_results: Raw tool results for context if text is insufficient

    Returns:
        Structured RiskReport with all fields populated
    """
    api_key = os.environ.get("MINIMAX_API_KEY", "")
    if not api_key:
        raise ValueError("MINIMAX_API_KEY not set")

    # Extract TVL from tool results
    tvl_data = None
    for tr in tools_results:
        if tr["tool"] == "GetProtocolTVL":
            try:
                tvl_data = json.loads(tr["result"])
                break
            except Exception:
                pass

    # Build context from tools if text is too short
    context_lines = []
    for tr in tools_results:
        try:
            data = json.loads(tr["result"])
            if tr["tool"] == "GetProtocolTVL" and data:
                tvl = data.get("current_tvl_usd", 0)
                tvl_str = f"${float(tvl):,.0f}" if tvl else "unknown"
                context_lines.append(
                    f"TVL: {tvl_str}, 7d change: {data.get('change_7d_pct', 0):.1f}%, "
                    f"category: {data.get('category', 'unknown')}"
                )
            elif tr["tool"] == "GetExploitHistory":
                context_lines.append(f"Exploit history: {data}")
        except Exception:
            pass

    context = "\n".join(context_lines) if context_lines else "No structured data available."

    # Create a structured extraction prompt
    extraction_prompt = f"""Parse this DeFi risk assessment into the structured format.

Protocol: {protocol_name}

Assessment text:
---
{raw_text[:2000]}
---

Tool data (for reference):
{context}

Extract into JSON with these fields:
- protocol_name: string
- overall_risk_level: one of low, medium, high, critical
- recommendation: one of safe, caution, avoid, research_more
- tvl_usd: number or null
- tvl_trend: one of growing, stable, declining, unknown
- tvl_change_7d_pct: number or null
- risk_factors: list of {{category, severity, title, description, evidence}}
- positive_signals: list of strings
- tvl_sufficient: boolean
- audit_status: string
- exploit_history: boolean
- summary: string (2-3 sentences)
- key_metrics: object with raw numbers

Return ONLY valid JSON. No markdown, no explanation."""


    # Use instructor to get reliable structured output
    # Patch httpx with instructor to get Pydantic models from raw API calls
    client = instructor.from_openai(
        MiniMaxClient(api_key),
        mode=instructor.Mode.JSON,
    )

    try:
        # Call the MiniMax client directly with structured output
        mm_client = MiniMaxClient(api_key)

        # First try to extract with a direct structured call
        response = await mm_client._request(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_PARSE},
                {"role": "user", "content": extraction_prompt},
            ],
            model="MiniMax-M2.7",
            max_tokens=2048,
            temperature=0.1,
        )

        # Parse the text response into structured format manually
        # since we can't use instructor.patch on MiniMaxClient directly
        text = ""
        for block in response.get("content", []):
            if block.get("type") == "text":
                text += block.get("text", "")

        # Extract JSON from response
        json_str = text.strip()
        # Remove markdown code blocks if present
        if "```json" in json_str:
            parts = json_str.split("```json")
            if len(parts) > 1:
                json_str = parts[1].split("```")[0]
        elif "```" in json_str:
            json_str = json_str.split("```")[1]

        data = json.loads(json_str.strip())

        # Build RiskReport from parsed data
        risk_factors = [
            RiskFactor(
                category=rf.get("category", "unknown"),
                severity=RiskLevel(rf.get("severity", "medium")),
                title=rf.get("title", ""),
                description=rf.get("description", ""),
                evidence=rf.get("evidence"),
            )
            for rf in data.get("risk_factors", [])
        ]

        report = RiskReport(
            protocol_name=data.get("protocol_name", protocol_name),
            protocol_slug=data.get("protocol_slug"),
            overall_risk_level=RiskLevel(data.get("overall_risk_level", "medium")),
            recommendation=Recommendation(data.get("recommendation", "caution")),
            tvl_usd=data.get("tvl_usd"),
            tvl_trend=TVLTrend(data.get("tvl_trend", "unknown")),
            tvl_change_7d_pct=data.get("tvl_change_7d_pct"),
            risk_factors=risk_factors,
            positive_signals=data.get("positive_signals", []),
            tvl_sufficient=data.get("tvl_sufficient", False),
            audit_status=data.get("audit_status", "unknown"),
            exploit_history=data.get("exploit_history", False),
            summary=data.get("summary", raw_text[:500]),
            key_metrics=data.get("key_metrics"),
        )

        await mm_client.close()
        return report

    except Exception as e:
        # Fallback: create a basic report from raw text
        report = RiskReport(
            protocol_name=protocol_name,
            overall_risk_level=RiskLevel.MEDIUM,
            recommendation=Recommendation.RESEARCH_MORE,
            summary=raw_text[:500] if raw_text else "No assessment available.",
            tvl_usd=tvl_data.get("current_tvl_usd") if tvl_data else None,
            tvl_trend=TVLTrend.STABLE,
        )

        # Try to populate from tool results
        if tvl_data:
            report.tvl_usd = tvl_data.get("current_tvl_usd")
            report.tvl_change_7d_pct = tvl_data.get("change_7d_pct", 0)

        return report