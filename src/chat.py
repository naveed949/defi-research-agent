#!/usr/bin/env python3
"""
Conversational REPL for the On-Chain Research Agent (Phase 3, Milestone 6).

Each line you type is one ReAct turn. Prior turns are carried forward as bounded
episodic memory (see src/conversation.py), so you can ask follow-ups that refer
back to earlier answers.

Usage:
    uv run python -m src.chat

Commands inside the REPL:
    :history    show the full conversation transcript
    :export     dump episodic memory as JSON
    :reset      clear conversation memory and start fresh
    :quit       exit
"""

import asyncio
import sys

from dotenv import load_dotenv
load_dotenv()

from src.conversation import ConversationSession
from src.tracing import get_tracer


BANNER = """\
============================================================
  On-Chain Research Agent — conversation mode
  Ask about DeFi protocols. Follow-ups keep context.
  Commands: :history  :export  :reset  :quit
============================================================"""


async def main() -> None:
    tracer = get_tracer()
    if getattr(tracer, "_enabled", False):
        print("✅ Langfuse tracing enabled — view spans at https://cloud.langfuse.com")
    else:
        print("ℹ️  Langfuse not configured — tracing disabled")

    print(BANNER)
    session = ConversationSession()
    turn = 0

    while True:
        try:
            query = input("\nyou › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye 👋")
            break

        if not query:
            continue

        cmd = query.lower()
        if cmd in (":quit", ":q", ":exit"):
            print("bye 👋")
            break
        if cmd == ":history":
            print(session.transcript() or "(no turns yet)")
            continue
        if cmd == ":export":
            print(session.export())
            continue
        if cmd == ":reset":
            session = ConversationSession()
            turn = 0
            print("🔄 conversation cleared")
            continue

        turn += 1
        print(f"\n{'─'*60}\n⏳ turn {turn} — researching…\n{'─'*60}")
        try:
            assessment = await session.ask(query)
        except Exception as e:  # noqa: BLE001
            print(f"❌ Error: {e}")
            if "MINIMAX_API_KEY" in str(e):
                print("Set MINIMAX_API_KEY in your .env file.")
            continue

        tools = ", ".join(t for t in dict.fromkeys(
            tr["tool"] for tr in session.agent.tools_results)) or "none"
        print(f"\nagent › {assessment}\n")
        print(f"   (tools this turn: {tools})")


if __name__ == "__main__":
    asyncio.run(main())
