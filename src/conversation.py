"""
Conversation layer for the On-Chain Research Agent (Phase 3, Milestone 6).

Design decision — EPISODIC MEMORY, not full transcript:
    The ReAct loop in react_agent.py is intentionally stateless: every call to
    research() resets self.messages and self.tools_results. That is correct for a
    single turn. To make it multi-turn WITHOUT context overflow, we do NOT replay
    raw tool output across turns (a single FetchContractCode result is a whole
    Solidity file). Instead, after each turn we keep a compact "episode": the
    user's question, the final assessment, and which tools fired. Before each new
    turn we inject a bounded summary of recent episodes as a preamble to the query.

    Ephemeral per turn:  tool results (re-fetched so reasoning is never stale)
    Durable across turns: the episodic summary (question + assessment + tools)

This is composition over modification — we wrap DeFiResearchAgent and feed context
through its existing `query` parameter. react_agent.py is untouched.

Tradeoff acknowledged: episodic memory loses the raw evidence from prior turns.
If a later turn needs the exact TVL number from two turns ago, the agent must
re-fetch it. That is the deliberate price for bounded context. The next step up
(Phase 4+) is structured/external memory: persist each RiskReport keyed by
protocol and retrieve on demand. See [[external-memory]] in the roadmap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.agent.react_agent import DeFiResearchAgent


# Bound the conversation memory. These caps are the conversation-level analog of
# MAX_CONTEXT_TOOLS in react_agent.py — same failure mode (context overflow),
# one level up.
MAX_EPISODES_IN_CONTEXT = 6      # how many recent turns to summarize into the prompt
MAX_ASSESSMENT_CHARS = 800       # truncate each prior assessment to keep context bounded


@dataclass
class Episode:
    """One completed user turn, stored compactly (no raw tool output)."""
    query: str
    assessment: str
    tools_used: list[str] = field(default_factory=list)

    def to_context(self) -> str:
        tools = ", ".join(self.tools_used) if self.tools_used else "none"
        summary = self.assessment.strip()
        if len(summary) > MAX_ASSESSMENT_CHARS:
            summary = summary[:MAX_ASSESSMENT_CHARS] + " …[truncated]"
        return (
            f"User asked: {self.query}\n"
            f"Tools used: {tools}\n"
            f"Assessment given: {summary}"
        )


class ConversationSession:
    """Multi-turn wrapper around the stateless ReAct agent.

    Usage:
        session = ConversationSession()
        await session.ask("Is Aave v3 safe to deposit $50k?")
        await session.ask("How does that compare to its main fork?")  # 'that' resolved from history
    """

    def __init__(self, max_iterations: int = 8):
        # One agent instance is fine: _run_react_loop resets its per-turn state
        # (messages, tools_results) on every call, so turns don't leak into each other.
        self.agent = DeFiResearchAgent(max_iterations=max_iterations)
        self.history: list[Episode] = []

    def _build_preamble(self) -> str:
        """Render the bounded episodic memory as a query preamble.

        Empty on the first turn — the agent then behaves exactly like the old
        one-shot CLI, so this layer is backward compatible.
        """
        recent = self.history[-MAX_EPISODES_IN_CONTEXT:]
        if not recent:
            return ""
        blocks = "\n\n".join(
            f"[Turn {i}]\n{ep.to_context()}"
            for i, ep in enumerate(recent, start=len(self.history) - len(recent) + 1)
        )
        return (
            "## Conversation so far\n"
            "Earlier in this session you produced the assessments below. "
            "Use them to resolve references like 'it', 'that protocol', or 'compared to before'. "
            "Re-fetch any data you need to state precisely — do not rely on remembered numbers.\n\n"
            f"{blocks}\n\n"
            "## Current question\n"
        )

    async def ask(self, query: str) -> str:
        """Run one conversational turn. Returns the plain-text assessment."""
        augmented = self._build_preamble() + query

        # Fresh tool results per turn (the agent resets them); episodic memory persists here.
        assessment = await self.agent.research(augmented)

        tools_used = [tr["tool"] for tr in self.agent.tools_results]
        self.history.append(Episode(query=query, assessment=assessment, tools_used=tools_used))
        return assessment

    def transcript(self) -> str:
        """Human-readable dump of the whole conversation."""
        lines = []
        for i, ep in enumerate(self.history, start=1):
            lines.append(f"{'='*60}\nTurn {i}\nQ: {ep.query}\n"
                         f"Tools: {', '.join(ep.tools_used) or 'none'}\nA: {ep.assessment}")
        return "\n".join(lines)

    def export(self) -> str:
        """JSON export of episodic memory (handy for evals / Langfuse session replay)."""
        return json.dumps(
            [{"query": e.query, "assessment": e.assessment, "tools_used": e.tools_used}
             for e in self.history],
            indent=2,
        )
