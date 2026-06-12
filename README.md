# On-Chain Research Agent

An autonomous DeFi research agent. It runs a ReAct loop over an LLM
(MiniMax, via the Anthropic-compatible `/messages` endpoint), gathers on-chain
and protocol data through a set of tools (DeFiLlama, Etherscan, a static contract
auditor), and produces a risk assessment — as plain text or a structured
`RiskReport`. Every LLM call and tool execution is traced with Langfuse.

## Features

- **ReAct agent** — one LLM call per turn; tool results from each turn feed the
  next turn until the model writes its assessment.
- **Tools** — protocol TVL & search (DeFiLlama), yield pools, contract source,
  transaction history, holder estimates (Etherscan V2), exploit history, and a
  heuristic Solidity vulnerability scanner.
- **Structured output** — `--structured` produces a Pydantic `RiskReport`
  (risk level, recommendation, risk factors, TVL trend, summary) saved to JSON.
- **Observability** — optional Langfuse v4 tracing of the whole run.

## Setup

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev          # install runtime + dev (pytest) deps
cp .env.example .env         # then fill in your keys
```

### Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `MINIMAX_API_KEY` | yes | LLM access (MiniMax Anthropic-compatible endpoint) |
| `ETHERSCAN_API_KEY` | optional | Contract source, transactions, holders |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | optional | Tracing; disabled if unset |
| `LANGFUSE_BASE_URL` | optional | Defaults to `https://cloud.langfuse.com` |

Tools degrade gracefully when an optional key is missing.

## Usage

```bash
# Plain-text assessment
uv run python -m src.main "Is Aave v3 safe to deposit $50k on Ethereum?"

# Structured JSON report (also written to last_report.json)
uv run python -m src.main --structured "Is Aave v3 safe to deposit $50k?"

# Analyze a contract address
uv run python -m src.main "Analyze this contract: 0x87870Bca3F3fD6335C3F4ce8392D693500EfAFAB"
```

## Development

```bash
uv run pytest                              # unit tests (no network/keys needed)
uv run python scripts/run_protocol_tests.py  # integration run against 5 real protocols
```

Unit tests mock the network layer, so they run offline and without API keys.
The integration script makes real LLM and API calls and reads credentials from
your `.env`.

## Project layout

```
src/
├── main.py              CLI entry point (plain + --structured modes)
├── llm_client.py        MiniMax Anthropic-compatible client
├── tracing.py           Langfuse v4 instrumentation
├── agent/react_agent.py ReAct loop
├── tools/               defillama, etherscan, auditor, tool_schemas
└── schemas/             RiskReport model + output parser
tests/                   unit tests
scripts/                 manual integration script
docs/                    architecture & Langfuse notes
```

See `docs/03-agent-architecture.md` for a deeper walkthrough of the design.
