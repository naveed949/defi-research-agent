"""
Langfuse v4 instrumentation for the On-Chain Research Agent — CLI-safe version.

Milestone 3: Every LLM call and tool execution is traced.

Key insight for CLI use (vs. web service):
- Langfuse v4 uses OpenTelemetry context to track parent-child span relationships
- In a web framework (FastAPI/Flask), the middleware sets up OTel context propagation
- In a CLI script, there's no active OTel span → child spans log warnings but still work
- Fix: use start_observation() on the client directly, with explicit end() calls
  This avoids OTel context dependency entirely for CLI scripts.

Setup:
1. Create a project at https://cloud.langfuse.com
2. Set in .env: LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY + LANGFUSE_BASE_URL
3. Run: spans appear at https://cloud.langfuse.com
"""

from __future__ import annotations

import json
import os
import time as _time
from typing import Optional, Any
from contextlib import contextmanager

import langfuse
from langfuse import Langfuse


class _NoOpSpan:
    def update(self, **kwargs): pass
    def end(self, **kwargs): pass


class AgentTracer:
    """Langfuse tracer for the ReAct agent — works in CLI (no OTel context needed).

    Uses direct span creation (start_observation on client, not via context)
    so it works outside of FastAPI/Flask without OpenTelemetry context warnings.

    Usage:
        tracer = get_tracer()
        tracer.start_span("tool::GetProtocolTVL", tool_name="GetProtocolTVL", tool_args={...})
        result = execute_tool(...)
        tracer.end_span(metadata={"result_size": len(result)})
        tracer.flush()
    """

    def __init__(self):
        self.client: Optional[Langfuse] = None
        self._enabled = False
        self._init()
        # Track active span objects for manual parent-child management
        self._active_spans: list[Any] = []

    def _init(self):
        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "")
        host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com"

        if not public_key or not secret_key:
            return

        try:
            self.client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
            )
            self.client.auth_check()
            self._enabled = True
        except Exception:
            pass

    def _log(self, msg: str):
        """Silently ignore logging errors — we degrade gracefully."""
        pass

    def start_span(
        self,
        name: str,
        as_type: str = "span",
        model: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Any:
        """Start a span using direct client call (no OTel context dependency).

        Returns a span object. Call .end() on it when done.
        No active OTel context needed — works in any Python environment.
        """
        if not self._enabled:
            return _NoOpSpan()

        kwargs: dict[str, Any] = {"name": name, "as_type": as_type}
        if model:
            kwargs["model"] = model
        if metadata:
            kwargs["metadata"] = metadata

        span = self.client.start_observation(**kwargs)
        return span

    def tool_span(
        self,
        tool_name: str,
        tool_args: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> Any:
        """Start a tool execution span.

        Returns span. Use span.end() when done.
        """
        if not self._enabled:
            return _NoOpSpan()

        meta = {**(metadata or {}), "tool_name": tool_name}
        if tool_args:
            meta["tool_args"] = json.dumps(tool_args)[:500]

        span = self.client.start_observation(
            name=f"tool::{tool_name}",
            as_type="tool",
            metadata=meta,
        )
        return span

    def generation(
        self,
        model: str,
        usage: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> Any:
        """Start an LLM generation span (traces a MiniMax API call).

        Returns span. Use span.end(output="...") when done.
        """
        if not self._enabled:
            return _NoOpSpan()

        usage_details = None
        if usage:
            usage_details = {
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
            }

        kwargs: dict[str, Any] = {
            "name": "llm_generation",
            "as_type": "generation",
            "model": model,
            "metadata": metadata or {},
        }
        if usage_details:
            kwargs["usage_details"] = usage_details

        span = self.client.start_observation(**kwargs)
        return span

    def end_span(self, span: Any, metadata: Optional[dict] = None):
        """End a span started with start_span(). Clean, explicit."""
        if not self._enabled:
            return
        try:
            if metadata:
                span.update(metadata=metadata)
            span.end()
        except Exception:
            pass

    def start_run(self, query: str, user_id: str = "local") -> str:
        """Start a root trace for a full agent run.

        Returns the trace ID so we can print the URL for the user.
        """
        if not self._enabled:
            return ""

        try:
            root = self.client.start_observation(
                name="DeFiResearchAgent::research",
                as_type="agent",
                metadata={"query_preview": query[:100], "user_id": user_id},
            )
            # Get trace ID immediately after starting
            _time.sleep(0.1)
            trace_id = self.client.get_current_trace_id() or ""
            return trace_id
        except Exception:
            return ""

    def end_run(self, trace_id: str, score: Optional[float] = None):
        """End and flush the run."""
        if not self._enabled:
            return
        try:
            if trace_id and score is not None:
                self.client.create_score(
                    trace_id=trace_id,
                    name="agent_quality",
                    value=score,
                )
            self.client.flush()
        except Exception:
            pass

    def flush(self):
        """Flush all pending observations to Langfuse."""
        if self._enabled:
            try:
                self.client.flush()
            except Exception:
                pass

    def event(self, name: str, message: str = "", **kwargs):
        """Log a named event."""
        if not self._enabled:
            return
        try:
            self.client.create_event(name=name, metadata={**kwargs, "message": message})
        except Exception:
            pass

    @property
    def _span_api_works(self) -> bool:
        """Check if start_observation spans are being created successfully."""
        if not self._enabled:
            return False
        try:
            s = self.client.start_observation(name="health_check", as_type="span")
            s.end()
            self.client.flush()
            return True
        except Exception:
            return False


# ── Singleton ─────────────────────────────────────────────────────────────────

_tracer: Optional[AgentTracer] = None

def get_tracer() -> AgentTracer:
    global _tracer
    if _tracer is None:
        _tracer = AgentTracer()
    return _tracer
