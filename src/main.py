#!/usr/bin/env python3
"""
CLI entry point for the On-Chain Research Agent.

Usage:
    # Plain text mode (default)
    uv run python -m src.main "Is Aave v3 safe to deposit $50k?"

    # Structured output mode (JSON)
    uv run python -m src.main --structured "Is Aave v3 safe to deposit $50k?"

    # Analyze a contract address
    uv run python -m src.main "Analyze this contract: 0x87870Bca3F3fD6335C3F4ce8392D693500EfAFAB"
"""

import asyncio
import json
import sys

from dotenv import load_dotenv
load_dotenv()

from src.agent.react_agent import DeFiResearchAgent
from src.tracing import get_tracer
from src.schemas.risk_report import RiskLevel, Recommendation


def print_report(report) -> None:
    """Pretty print a RiskReport."""
    risk_emoji = {
        "low": "🟢",
        "medium": "🟡",
        "high": "🟠",
        "critical": "🔴",
    }
    rec_emoji = {
        "safe": "✅",
        "caution": "⚠️",
        "avoid": "❌",
        "research_more": "🔍",
    }

    print(f"\n{'='*60}")
    print(f"📋 RISK REPORT: {report.protocol_name}")
    print(f"{'='*60}")

    emoji = risk_emoji.get(str(report.overall_risk_level.value), "⚪")
    print(f"Risk Level:   {emoji} {report.overall_risk_level.value.upper()}")

    rec_emoji = rec_emoji.get(str(report.recommendation.value), "⚪")
    print(f"Recommendation: {rec_emoji} {report.recommendation.value.upper()}")

    if report.tvl_usd:
        print(f"TVL:          ${float(report.tvl_usd):,.0f}")

    if report.tvl_change_7d_pct is not None:
        arrow = "↑" if report.tvl_change_7d_pct > 0 else "↓"
        print(f"TVL 7d:       {arrow} {abs(report.tvl_change_7d_pct):.1f}%")

    print(f"Audit Status: {report.audit_status}")
    print(f"Exploit Hist: {'Yes ⚠️' if report.exploit_history else 'No ✅'}")

    if report.risk_factors:
        print(f"\nRisk Factors ({len(report.risk_factors)}):")
        for rf in report.risk_factors:
            sev = rf.severity.value.upper()
            print(f"  [{sev}] {rf.title}")
            if rf.evidence:
                print(f"           ↳ {rf.evidence}")

    if report.positive_signals:
        print(f"\nPositive Signals:")
        for sig in report.positive_signals:
            print(f"  ✅ {sig}")

    print(f"\n{'-'*60}")
    print(f"Summary:\n{report.summary}")
    print(f"{'='*60}")


async def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.main \"Your DeFi question\"")
        print("       uv run python -m src.main --structured \"Your DeFi question\"")
        sys.exit(1)

    # Check for --structured flag
    structured_mode = False
    query_args = sys.argv[1:]
    if query_args and query_args[0] == "--structured":
        structured_mode = True
        query_args = query_args[1:]

    if not query_args:
        print("Usage: uv run python -m src.main \"Your DeFi question\"")
        sys.exit(1)

    query = " ".join(query_args)
    agent = DeFiResearchAgent()

    # Show Langfuse status
    tracer = get_tracer()
    if tracer._enabled:
        print("✅ Langfuse tracing enabled — view spans at https://cloud.langfuse.com")
    else:
        print("ℹ️  Langfuse not configured — tracing disabled")
    print()

    print(f"{'='*60}")
    print(f"QUERY: {query}")
    print(f"MODE:  {'Structured (JSON)' if structured_mode else 'Plain text'}")
    print(f"{'='*60}\n")

    try:
        if structured_mode:
            raw_text, report = await agent.research_structured(query)
            print_report(report)
            # Also save JSON to file for programmatic use
            output_file = "last_report.json"
            with open(output_file, "w") as f:
                f.write(report.model_dump_json(indent=2))
            print(f"\n💾 Structured report saved to {output_file}")
        else:
            result = await agent.research(query)
            print(f"\n{'='*60}")
            print(f"FINAL ASSESSMENT:\n")
            print(result)

        print(f"\n{'='*60}")
        print(f"TOOLS CALLED: {len(agent.tools_results)}")
        for tr in agent.tools_results:
            try:
                parsed = json.loads(tr["result"])
                name = tr["tool"]
                if name == "GetProtocolTVL":
                    tvl = parsed.get("current_tvl_usd", 0)
                    print(f"  • {name}: TVL=${float(tvl):,.0f}")
                elif name == "SearchDeFiLlama":
                    print(f"  • {name}: {len(parsed.get('results', []))} results")
                elif name == "GetYieldData":
                    print(f"  • {name}: {len(parsed.get('pools', []))} pools")
                else:
                    print(f"  • {name}")
            except Exception:
                print(f"  • {tr['tool']}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        if "MINIMAX_API_KEY" in str(e):
            print("Set MINIMAX_API_KEY in your .env file.")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())