# Langfuse Observability Setup

## What's Traced

Every step of the ReAct loop is instrumented:

| Span Type | What it logs |
|-----------|--------------|
| `agent` (root) | Full research run — query, iterations, final score |
| `research_loop` span | The outer loop grouping |
| `turn_N` span | Each iteration — LLM call + tool executions |
| `llm_generation` | MiniMax API call — model, tokens, latency, prompt/completion |
| `tool::ToolName` | Tool execution — args, result size, success/failure |
| `tool_executed` event | Named event after each tool fires |

## Enabling Langfuse

1. **Create a project** at [https://cloud.langfuse.com](https://cloud.langfuse.com)
2. **Get your keys** from Settings → API Keys
3. **Add to `.env`**:
   ```
   LANGFUSE_PUBLIC_KEY=pk-lf-xxx
   LANGFUSE_SECRET_KEY=sk-lf-xxx
   LANGFUSE_HOST=https://cloud.langfuse.com
   ```
4. **Run the agent** — spans appear in the Langfuse dashboard within seconds

## What Each Span Tells You

- **LLM generations**: Are you spending more tokens than expected? Is one model slower?
- **Tool execution time**: Which API is slow — DeFiLlama or Etherscan?
- **Tool failure rate**: Is `GetExploitHistory` returning errors on certain protocols?
- **Iteration count**: Is the agent looping more than 5 times? That's a sign it's not converging.
- **Token usage per run**: Estimate cost before shipping at scale.

## How to Interpret a Trace

When `GetProtocolTVL` is called for Aave:
1. `turn_1` span opens
2. `llm_generation` — MiniMax called with context + prompt
3. `tool::GetProtocolTVL` — actual HTTP call to DeFiLlama
4. Response fed back to MiniMax for synthesis

If the final answer is wrong, you can trace back through each step to find where it diverged.
