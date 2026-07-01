"""
Tests for the conversation layer (Phase 3, Milestone 6).

Runs WITHOUT MINIMAX_API_KEY: we stub DeFiResearchAgent.research so the ReAct
loop never actually calls the LLM. We're testing the conversation/memory logic,
not the agent internals — those are covered elsewhere.
"""

import asyncio

import pytest

from src.conversation import (
    ConversationSession,
    Episode,
    MAX_EPISODES_IN_CONTEXT,
    MAX_ASSESSMENT_CHARS,
)


class _StubAgent:
    """Stands in for DeFiResearchAgent. Records the query it was asked,
    and reports a fixed set of tool results."""

    def __init__(self, *_, **__):
        self.last_query = None
        self.tools_results = []
        self._reply = "stub assessment"
        self._tools = []

    def program(self, reply, tools):
        self._reply = reply
        self._tools = tools

    async def research(self, query: str) -> str:
        self.last_query = query
        self.tools_results = [{"tool": t} for t in self._tools]
        return self._reply


@pytest.fixture
def session(monkeypatch):
    s = ConversationSession()
    s.agent = _StubAgent()
    return s


def test_first_turn_has_no_preamble(session):
    """Backward compatibility: turn 1 should pass the bare query through,
    so the conversation layer behaves exactly like the old one-shot CLI."""
    session.agent.program("Aave v3 looks low risk.", ["SearchDeFiLlama", "GetProtocolTVL"])
    asyncio.run(session.ask("Is Aave v3 safe to deposit $50k?"))

    assert session.agent.last_query == "Is Aave v3 safe to deposit $50k?"
    assert len(session.history) == 1
    assert session.history[0].tools_used == ["SearchDeFiLlama", "GetProtocolTVL"]


def test_second_turn_carries_prior_context(session):
    """The follow-up turn's query must include the prior assessment so the
    agent can resolve references like 'that protocol'."""
    session.agent.program("Aave v3 is LOW risk, TVL $12B, audited.", ["GetProtocolTVL"])
    asyncio.run(session.ask("Is Aave v3 safe?"))

    session.agent.program("Its main fork is riskier.", ["SearchDeFiLlama"])
    asyncio.run(session.ask("How does its main fork compare?"))

    sent = session.agent.last_query
    assert "## Conversation so far" in sent
    assert "Is Aave v3 safe?" in sent              # prior question preserved
    assert "Aave v3 is LOW risk" in sent            # prior assessment preserved
    assert "GetProtocolTVL" in sent                 # prior tools recorded
    assert sent.rstrip().endswith("How does its main fork compare?")  # current question last


def test_context_is_bounded(session):
    """Episodic memory must stay bounded — only the most recent N turns are
    injected, and each assessment is truncated. This is the context-overflow
    guard, one level up from MAX_CONTEXT_TOOLS."""
    long_reply = "X" * (MAX_ASSESSMENT_CHARS + 500)
    for i in range(MAX_EPISODES_IN_CONTEXT + 4):
        session.agent.program(long_reply, ["GetProtocolTVL"])
        asyncio.run(session.ask(f"question number {i}"))

    preamble = session._build_preamble()
    # Only the last MAX_EPISODES_IN_CONTEXT turns appear.
    assert preamble.count("[Turn ") == MAX_EPISODES_IN_CONTEXT
    # The oldest questions have aged out of context.
    assert "question number 0" not in preamble
    assert f"question number {MAX_EPISODES_IN_CONTEXT + 3}" in preamble
    # Each assessment is truncated.
    assert "…[truncated]" in preamble


def test_reset_clears_memory(session):
    session.agent.program("ok", [])
    asyncio.run(session.ask("first"))
    assert len(session.history) == 1
    session.history.clear()
    assert session._build_preamble() == ""


def test_export_roundtrip(session):
    session.agent.program("assessment text", ["GetYieldData"])
    asyncio.run(session.ask("yields on Curve?"))
    import json
    data = json.loads(session.export())
    assert data[0]["query"] == "yields on Curve?"
    assert data[0]["tools_used"] == ["GetYieldData"]
