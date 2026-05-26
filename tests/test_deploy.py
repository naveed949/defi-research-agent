#!/usr/bin/env python3
"""
Run the 5 DeFi protocol tests for Milestone 4.

Tests the agent against real protocols with real API calls.
Each test gets its own asyncio loop with an independent timeout.
"""

import asyncio
import json
import os
import sys
import traceback

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Set env BEFORE any imports that might cache state
os.environ["MINIMAX_API_KEY"] = "sk-cp-Hfnd0IMIuSmGhKePFYHSWwn8YxHaNQtceTJv0Vm0ntwqWMC9-zXRt2P6Hk7fhQv179xFmHE8cZVbtYmeIAQXpfVC1bRguqBEg_RVqfNFz7fjfGekHqMjUKg"
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-ef75cef6-fd0b-4402-9b68-9dab549c430d"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-8b3aa5f2-e9f2-411d-8b1e-c8a9a25b91ff"
os.environ["LANGFUSE_BASE_URL"] = "https://cloud.langfuse.com"


PROTOCOLS = [
    {
        "name": "Aave v3",
        "question": "Is Aave v3 safe to deposit $50k on Ethereum? Include TVL, 7d trend, and any known risks.",
    },
    {
        "name": "Compound v3",
        "question": "Assess Compound v3 safety for lending on Ethereum. What is the TVL and any governance concerns?",
    },
    {
        "name": "Uniswap V3",
        "question": "Assess Uniswap V3 safety for liquidity provision on Ethereum. What are the main risks?",
    },
    {
        "name": "Curve Finance",
        "question": "Is Curve Finance safe for stablecoin yield farming? What is the TVL and any recent concerns?",
    },
    {
        "name": "Lido",
        "question": "Assess risk of staking ETH with Lido — what is the TVL, any slashing history, and is it safe?",
    },
]

TOOL_TIMEOUT_S = 20  # max time for any single tool call


async def test_protocol(protocol: dict, timeout: int = 180, iterations: int = 6) -> dict:
    """Test one protocol with configurable timeout and iterations."""
    name = protocol["name"]
    question = protocol["question"]
    from src.agent.react_agent import DeFiResearchAgent

    agent = DeFiResearchAgent(max_iterations=iterations)

    async def _run():
        return await agent.research(question)

    try:
        result = await asyncio.wait_for(_run(), timeout=timeout)
        return {
            "name": name,
            "status": "OK",
            "iterations": len(agent.tools_results),
            "tools": [t["tool"] for t in agent.tools_results],
            "answer_preview": result[:400],
        }
    except asyncio.TimeoutError:
        return {
            "name": name,
            "status": "TIMEOUT",
            "iterations": len(getattr(agent, "tools_results", [])),
            "tools": [t["tool"] for t in getattr(agent, "tools_results", [])],
            "answer_preview": "",
        }
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        return {
            "name": name,
            "status": "ERROR",
            "error": str(e)[:200],
            "traceback": tb[:500],
            "iterations": len(getattr(agent, "tools_results", [])),
            "tools": [t["tool"] for t in getattr(agent, "tools_results", [])],
            "answer_preview": "",
        }


async def run_all():
    results = []
    TIMEOUT_PER_PROTOCOL = 180  # seconds — Curve needs ~150s
    ITERATIONS = 6

    for protocol in PROTOCOLS:
        name = protocol["name"]
        print(f"\nTesting: {name}")
        r = await test_protocol(protocol, timeout=TIMEOUT_PER_PROTOCOL, iterations=ITERATIONS)
        results.append(r)

        icon = "✅" if r["status"] == "OK" else ("⏱️" if r["status"] == "TIMEOUT" else "❌")
        print(f"  {icon} {r['status']} — {len(r['tools'])} tools: {r['tools']}")
        if r["status"] == "OK":
            print(f"  → {r['answer_preview'][:200]}")

    print("\n" + "="*70)
    print("MILESTONE 4 — TEST RESULTS")
    print("="*70)
    ok = sum(1 for r in results if r["status"] == "OK")
    print(f"\nPassed: {ok}/5")
    for r in results:
        icon = "✅" if r["status"] == "OK" else ("⏱️" if r["status"] == "TIMEOUT" else "❌")
        print(f"  {icon} {r['name']:20} {r['status']:8} — {r['tools']}")

    if ok == 5:
        print("\n🎉 All 5 protocols tested successfully.")
    else:
        failed = [r["name"] for r in results if r["status"] != "OK"]
        print(f"\n⚠️  Failed: {failed}")
        for r in results:
            if r["status"] != "OK":
                print(f"  {r['name']}: {r.get('error', 'timeout')}")


async def main():
    await run_all()


if __name__ == "__main__":
    asyncio.run(main())
