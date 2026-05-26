#!/usr/bin/env python3
"""
CLI entry point for the On-Chain Research Agent.

Usage:
    uv run python -m src.main "Is Aave v3 safe to deposit $50k?"
    uv run python -m src.main "Analyze this contract: 0x87870Bca3F3fD6335C3F4ce8392D693500EfAFAB"
"""

import asyncio
import sys
import json

from dotenv import load_dotenv
load_dotenv()

from src.agent.react_agent import DeFiResearchAgent
from src.tracing import get_tracer


async def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.main \"Your DeFi question\"")
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    agent = DeFiResearchAgent()

    # Show Langfuse status and get trace_id
    tracer = get_tracer()
    if tracer._enabled:
        print("✅ Langfuse tracing enabled — view spans at https://cloud.langfuse.com")
    else:
        print("ℹ️  Langfuse not configured — tracing disabled")
    print()

    print(f"{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}\n")

    try:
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
