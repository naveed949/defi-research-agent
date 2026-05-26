"""
The ReAct agent for On-Chain Research — instrumented with Langfuse v4.

Key patterns:
- _build_messages(query, prior_results): only injects the LAST turn's tool results
  This prevents context bloat from overwhelming the tool schema descriptions.
- continue_with_tools_result(text): feeds ALL turn's results in ONE message
  This fixes MiniMax's tool-calling failure in second-turn when results are fed one-by-one.

Structured output (Milestone 5):
- research() returns str (plain text) — backward compatible
- research_structured() returns RiskReport — new structured path
- The agent writes freeform text, then output_parser extracts structured data
"""

from __future__ import annotations

import asyncio
import json
import os
import time as _time
from typing import Optional
from langchain_core.messages import AIMessage, HumanMessage

from src.tools.tool_schemas import TOOLS
from src.llm_client import MiniMaxClient
from src.tracing import get_tracer
from src.schemas.risk_report import RiskReport
from src.schemas.output_parser import parse_risk_report


SYSTEM_PROMPT = """You are DeFi Research Agent — an autonomous blockchain security analyst.

Your job: Gather relevant data by calling tools, then produce a written risk assessment.

Available tools:
- FetchContractCode: Get contract source code from Etherscan
- GetProtocolTVL: Get TVL and protocol metrics from DeFiLlama (requires slug like 'aave-v3')
- GetYieldData: Get yield pool data from DeFiLlama
- GetAuditData: Search known vulnerability patterns
- GetTransactionHistory: Recent contract activity from Etherscan
- GetHoldersData: Token holder distribution
- GetExploitHistory: Historical DeFi exploits and hacks
- SearchDeFiLlama: Find a protocol slug by name

Guidelines:
- If user names a protocol, call SearchDeFiLlama if you don't know the slug first
- If user gives a contract address, start with FetchContractCode
- Call multiple tools in parallel if they help answer the question
- Gather TVL + exploit history before giving a risk assessment
- Respond with a written assessment when you have enough data"""


def _now_ms() -> float:
    return _time.time() * 1000


MAX_CONTEXT_TOOLS = 10  # cap tool results injected into prompt to prevent bloat


class DeFiResearchAgent:
    """ReAct agent with full Langfuse tracing."""

    def __init__(self, max_iterations: int = 8):
        self.max_iterations = max_iterations
        self.tracer = get_tracer()
        self.messages: list[dict] = []
        self.tools_results: list[dict] = []

    def _execute_tool(self, tool_name: str, tool_args: dict) -> dict:
        if tool_name == "FetchContractCode":
            from src.tools.etherscan import fetch_contract_code
            return fetch_contract_code(**tool_args)
        elif tool_name == "GetProtocolTVL":
            from src.tools.defillama import get_protocol_tvl
            return get_protocol_tvl(**tool_args)
        elif tool_name == "GetYieldData":
            from src.tools.defillama import get_yield_data
            return get_yield_data(**tool_args)
        elif tool_name == "GetAuditData":
            # This tool will wire to Phase 2's auditor in Milestone 5
            # For now, return a placeholder that explains the limitation
            return {
                "note": "GetAuditData will be wired to Phase 2 smart contract auditor in Milestone 5.",
                "protocol": tool_args.get("contract_address", tool_args.get("protocol_name", "unknown")),
                "audit_status": "pending_integration",
                "suggestion": "Set ETHERSCAN_API_KEY or defer audit until Milestone 5.",
            }
        elif tool_name == "GetTransactionHistory":
            from src.tools.etherscan import get_transaction_history
            return get_transaction_history(**tool_args)
        elif tool_name == "GetHoldersData":
            from src.tools.etherscan import get_holders
            return get_holders(**tool_args)
        elif tool_name == "GetExploitHistory":
            import httpx
            protocol = tool_args.get("protocol_name", "")
            try:
                resp = httpx.get(
                    f"https://api.llama.fi/protocol/{protocol.lower().replace(' ', '-')}",
                    timeout=10,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return {
                        "protocol": protocol,
                        "audit_links": data.get("audit_links", []),
                        "category": data.get("category", ""),
                        "note": "Audit links from DeFiLlama. Full hack database: defihacklabs.com",
                    }
            except Exception:
                pass
            return {
                "protocol": protocol,
                "exploits": [],
                "note": "Could not retrieve exploit data for this protocol.",
            }
        elif tool_name == "SearchDeFiLlama":
            from src.tools.defillama import search_protocols
            return search_protocols(**tool_args)
        return {"error": f"unknown tool: {tool_name}"}

    def _build_messages(self, query: str, prior_results: list[dict]) -> list[dict]:
        """Build the message list for the LLM's INITIAL call in each turn.

        Only inject the last turn's tool results to prevent context bloat.
        We do NOT inject the full tools_results history — just the most recent batch.
        This keeps tool descriptions (schemas) near the top of the context window.
        """
        msgs = [{"role": "user", "content": SYSTEM_PROMPT}]

        # Only inject the last batch of tool results — capped to prevent bloat
        recent = prior_results[-MAX_CONTEXT_TOOLS:]
        if recent:
            parts = ["> ## Recent tool results:\n"]
            for tr in recent:
                try:
                    parsed = json.loads(tr["result"])
                    parts.append(
                        f"\n### [{tr['tool']}]\n"
                        f"```json\n{json.dumps(parsed, indent=2)[:600]}\n```"
                    )
                except Exception:
                    parts.append(f"\n### [{tr['tool']}]\n{tr['result'][:300]}")
            msgs.append({"role": "user", "content": "\n".join(parts)})

        msgs.append({"role": "user", "content": query})
        return msgs

    async def _run_react_loop(self, query: str) -> str:
        """Core ReAct loop — returns plain text assessment.

        This is the shared logic used by both research() and research_structured().
        """
        api_key = os.environ.get("MINIMAX_API_KEY", "")
        if not api_key:
            raise ValueError("MINIMAX_API_KEY not set")

        client = MiniMaxClient(api_key)
        self.messages = [{"role": "user", "content": query}]
        self.tools_results = []
        tracer = self.tracer

        trace_id = tracer.start_run(query)
        loop_span = tracer.start_span("research_loop", metadata={"query": query[:200]})
        prior_results: list[dict] = []

        iteration = 0
        while iteration < self.max_iterations:
            iteration += 1
            turn_span = tracer.start_span(f"turn_{iteration}")

            # ── Step 1: LLM decides what tools to call
            msgs = self._build_messages(query, prior_results)
            t0 = _now_ms()
            llm_result = await client.chat(
                messages=msgs,
                tools=TOOLS,
                max_tokens=2048,
                temperature=0.1,
            )
            latency = _now_ms() - t0

            text = llm_result["text"]
            tool_calls = llm_result["tool_calls"]
            raw = llm_result.get("raw", {})
            usage = raw.get("usage", {})

            gen_span = tracer.generation(
                model="MiniMax-M2.7",
                usage={
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                },
                metadata={
                    "iteration": iteration,
                    "tool_calls_count": len(tool_calls),
                    "latency_ms": latency,
                },
            )
            tracer.end_span(gen_span)

            if not tool_calls:
                tracer.end_span(turn_span)
                tracer.end_span(loop_span)
                tracer.flush()
                tracer.end_run(trace_id)
                await client.close()
                return text

            # ── Step 2: Execute ALL tools
            turn_results: list[dict] = []
            for tc in tool_calls:
                tool_name = tc["name"]
                tool_args = tc["arguments"]
                t_span = tracer.tool_span(tool_name=tool_name, tool_args=tool_args)
                result = await asyncio.get_event_loop().run_in_executor(
                    None, self._execute_tool, tool_name, tool_args
                )
                result_str = json.dumps(result)
                tracer.end_span(t_span, metadata={"result_size": len(result_str)})
                turn_results.append({
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result_str,
                })

            prior_results = turn_results[:]
            self.tools_results.extend(turn_results)

            # ── Step 3: Feed ALL results back in ONE message
            all_text = "## Tool Results:\n" + "\n".join(
                f"### {tr['tool']}\n{tr['result'][:1000]}"
                for tr in turn_results
            )
            t0 = _now_ms()
            cont = await client.continue_with_tools_result(
                original_query=query,
                tools_result_text=all_text,
                tools=TOOLS,
                max_tokens=2048,
                temperature=0.1,
            )
            cont_latency = _now_ms() - t0

            cont_gen = tracer.generation(
                model="MiniMax-M2.7",
                metadata={
                    "continuation": True,
                    "tools_batch": len(turn_results),
                    "latency_ms": cont_latency,
                },
            )
            tracer.end_span(cont_gen)

            if not cont["tool_calls"]:
                tracer.end_span(turn_span)
                tracer.end_span(loop_span)
                tracer.flush()
                tracer.end_run(trace_id)
                await client.close()
                return cont["text"]

            # Update for next iteration
            tool_calls = cont["tool_calls"]
            prior_results = turn_results[:]

        tracer.end_span(loop_span)
        tracer.flush()
        tracer.end_run(trace_id)
        await client.close()
        return (
            "Max iterations reached. Summarizing findings:\n"
            + "\n".join(f"- {tr['tool']}: {tr['args']}" for tr in self.tools_results)
        )

    async def research(self, query: str) -> str:
        """Run the ReAct loop — returns plain text assessment.

        Backward compatible with existing CLI usage.
        """
        return await self._run_react_loop(query)

    async def research_structured(self, query: str, protocol_name: Optional[str] = None) -> tuple[str, RiskReport]:
        """Run the ReAct loop and parse output into a structured RiskReport.

        Args:
            query: The research question (e.g. "Is Aave v3 safe to deposit $50k?")
            protocol_name: Override protocol name if the query doesn't contain it

        Returns:
            Tuple of (raw_text, structured_report)
            raw_text: the plain text assessment (same as research())
            structured_report: RiskReport with machine-readable fields
        """
        raw_text = await self._run_react_loop(query)

        # Extract protocol name from query if not provided
        if protocol_name is None:
            # Simple heuristic: first capitalized phrase in query
            words = query.split()
            proto = words[0] if words else "Unknown Protocol"
            protocol_name = proto

        # Parse into structured format
        report = await parse_risk_report(
            raw_text=raw_text,
            protocol_name=protocol_name,
            tools_results=self.tools_results,
        )

        return raw_text, report