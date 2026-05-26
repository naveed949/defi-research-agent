# On-Chain Research Agent — Architecture

## Project Structure

```
project_2_on_chain_research_agent/
├── src/
│   ├── tools/
│   │   ├── tool_schemas.py    # 8 Pydantic tool definitions (LLM interface contracts)
│   │   ├── etherscan.py      # Etherscan API clients
│   │   └── defillama.py      # DeFiLlama API clients
│   ├── agent/
│   │   └── react_agent.py     # ReAct loop class with optional Langfuse tracing
│   ├── llm_client.py          # MiniMax Anthropic-compatible API client
│   ├── tracing.py             # Langfuse v4 instrumentation
│   └── main.py                # CLI entry point
├── docs/
│   └── 04-langfuse.md        # Langfuse setup guide
├── .env.example
└── pyproject.toml
```

## The ReAct Loop (Explained Simply)

```
user query
    │
    ▼
┌─────────────────────────────────────────────┐
│  while iteration < max_iterations:          │
│                                             │
│  1. LLM decides: call a tool or answer?     │
│     (traced as llm_generation span)         │
│                                             │
│  2. If tool call → execute it              │
│     (traced as tool::ToolName span)         │
│     → feed result back to LLM              │
│                                             │
│  3. If no tool call → return answer        │
│     (FINISH)                                │
└─────────────────────────────────────────────┘
    │
    ▼
final risk assessment + tool_results summary
```

## Why Plain Python Instead of LangGraph?

LangGraph is worth using when you need:
- Checkpointing (persist state between sessions)
- Multi-agent branching graphs
- Streaming + resumable conversations

For a CLI agent where each run is independent and stateless, a plain Python class is:
- **Debuggable**: you can trace every variable in a debugger
- **Readable**: no hidden graph compilation, no magic state threading
- **Testable**: just instantiate and call `.research()` directly

You'd use LangGraph for Phase 5's DeFi Portfolio Agent (long-running, with wallet txs).

## Tool Schema Design

Each tool is a Pydantic model with:
- **Class docstring** = description for the LLM (when to call, what it returns)
- **Field descriptions** = what each argument means
- **Defaults** = chain defaults to "ethereum" to reduce agent friction

The LLM reads these to decide when to call which tool. This is the entire interface.

## MiniMax API Key Discovery

Your `MINIMAX_API_KEY` from the smart-contract-auditor project's `.env` is used here.
The `api.minimax.chat` OpenAI-compatible endpoint is blocked in this environment.
The `api.minimax.io/anthropic/v1/messages` Anthropic-compatible endpoint works.
