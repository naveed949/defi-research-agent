"""
MiniMax API client — Anthropic-compatible /messages endpoint.
"""

from __future__ import annotations

import json
import os

import httpx
from pydantic import BaseModel


class MiniMaxClient:
    BASE = "https://api.minimax.io/anthropic/v1"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("MINIMAX_API_KEY", "")
        if not self.api_key:
            raise ValueError("MINIMAX_API_KEY not set")
        self._client = httpx.AsyncClient(timeout=60.0)

    def _to_anthropic_tools(self, pydantic_models: list[type[BaseModel]]) -> list[dict]:
        tools = []
        for model in pydantic_models:
            schema = model.model_json_schema()
            name = schema.get("title", model.__name__)
            description = (model.__doc__ or "").strip()
            required = list(schema.get("required", []))
            properties = {}
            for field_name, field_def in schema.get("properties", {}).items():
                prop = {"type": field_def.get("type", "string")}
                desc = field_def.get("description", "")
                if desc:
                    prop["description"] = desc
                if field_def.get("enum"):
                    prop["enum"] = field_def["enum"]
                default_val = field_def.get("default")
                if default_val is not None:
                    if field_name in required:
                        required.remove(field_name)
                    prop["default"] = default_val
                properties[field_name] = prop
            tools.append({
                "name": name,
                "description": description,
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            })
        return tools

    async def _request(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str = "MiniMax-M2.7",
        max_tokens: int = 8192,
        temperature: float = 0.1,
    ) -> dict:
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools

        resp = await self._client.post(f"{self.BASE}/messages", headers=headers, json=body)
        if resp.status_code != 200:
            raise RuntimeError(f"MiniMax {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    async def chat(
        self,
        messages: list[dict],
        tools: list[type[BaseModel]] | None = None,
        model: str = "MiniMax-M2.7",
        max_tokens: int = 8192,
        temperature: float = 0.1,
    ) -> dict:
        """Send a chat request and get back a normalized response."""
        tool_defs = self._to_anthropic_tools(tools) if tools else []
        response = await self._request(
            messages=messages,
            tools=tool_defs or None,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        result = {"raw": response, "tool_calls": [], "text": ""}
        for block in response.get("content", []):
            btype = block.get("type", "")
            if btype == "text":
                result["text"] += block.get("text", "")
            elif btype == "tool_use":
                result["tool_calls"].append({
                    "id": block.get("id", ""),
                    "name": block.get("name", ""),
                    "arguments": block.get("input", {}),
                })
        return result

    async def continue_with_tools_result(
        self,
        original_query: str,
        tools_result_text: str,
        tools: list[type[BaseModel]] | None = None,
        model: str = "MiniMax-M2.7",
        max_tokens: int = 8192,
        temperature: float = 0.1,
    ) -> dict:
        """Feed all tool results back to the LLM in a single turn.

        Why this instead of one-at-a-time?
        - MiniMax reads tool results better when they're bundled together
        - One round trip instead of N for N parallel tool calls
        - Reduces token usage by removing redundant context
        """
        messages = [
            {"role": "user", "content": original_query},
            {
                "role": "user",
                "content": (
                    f"Here are the results from the tools I just called:\n\n"
                    f"{tools_result_text}\n\n"
                    f"Based on these results, what is your assessment?"
                ),
            },
        ]
        return await self.chat(
            messages=messages,
            tools=tools,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    async def close(self):
        await self._client.aclose()
