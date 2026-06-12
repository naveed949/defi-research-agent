"""Unit tests for the agent's pure helpers (no network)."""

import json

from src.agent.react_agent import DeFiResearchAgent, SYSTEM_PROMPT


def test_build_messages_includes_system_and_query():
    agent = DeFiResearchAgent()
    msgs = agent._build_messages("Is Aave safe?", prior_results=[])
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert msgs[-1]["content"] == "Is Aave safe?"


def test_build_messages_injects_recent_results():
    agent = DeFiResearchAgent()
    prior = [{"tool": "GetProtocolTVL", "args": {}, "result": json.dumps({"current_tvl_usd": 5})}]
    msgs = agent._build_messages("q", prior_results=prior)
    joined = "\n".join(m["content"] for m in msgs)
    assert "GetProtocolTVL" in joined


def test_infer_protocol_name_prefers_tvl_tool():
    agent = DeFiResearchAgent()
    agent.tools_results = [
        {"tool": "GetProtocolTVL", "args": {}, "result": json.dumps({"name": "Aave V3"})},
    ]
    assert agent._infer_protocol_name("Is aave safe to use?") == "Aave V3"


def test_infer_protocol_name_uses_search_fallback():
    agent = DeFiResearchAgent()
    agent.tools_results = [
        {"tool": "SearchDeFiLlama", "args": {},
         "result": json.dumps({"results": [{"name": "Curve Finance"}]})},
    ]
    assert agent._infer_protocol_name("how risky is curve?") == "Curve Finance"


def test_infer_protocol_name_skips_stopwords():
    agent = DeFiResearchAgent()
    agent.tools_results = []
    # "Is" is a stopword and should be skipped in favor of "Aave".
    assert agent._infer_protocol_name("Is Aave v3 safe?") == "Aave"


def test_infer_protocol_name_default():
    agent = DeFiResearchAgent()
    agent.tools_results = []
    assert agent._infer_protocol_name("") == "Unknown Protocol"
