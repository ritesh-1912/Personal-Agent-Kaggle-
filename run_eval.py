"""Run from the project parent with python -m expense_agent.run_eval."""

import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from google.adk.runners import InMemoryRunner
from google.genai import types

if __package__:
    from . import agent
else:
    import agent

CASES = Path(__file__).with_name("eval_cases.json")


async def trial(messages: list[str]) -> list[str]:
    with TemporaryDirectory() as folder:
        data = Path(folder) / "expenses.json"
        traces = Path(folder) / "traces.jsonl"
        data.write_text('{"expenses": [], "budgets": {}}', encoding="utf-8")

        # Run sequentially because the agent shares these paths across calls.
        with patch.multiple(agent, DATA=data, TRACES=traces):
            async with InMemoryRunner(agent=agent.root_agent, app_name="expense_agent") as runner:
                session = await runner.session_service.create_session(
                    app_name="expense_agent", user_id="eval"
                )
                for message in messages:
                    content = types.Content(role="user", parts=[types.Part(text=message)])
                    async for event in runner.run_async(
                        user_id="eval", session_id=session.id, new_message=content
                    ):
                        if event.error_code:
                            raise RuntimeError(event.error_code)

        turns = traces.read_text(encoding="utf-8").splitlines()
        if len(turns) != len(messages):
            raise RuntimeError("Expected one trace per turn")
        return [name for turn in turns for name in json.loads(turn)["tool_name"]]


async def main():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    print(f"{'case_id':<25} {'passes':<8} consistency", flush=True)
    errors = False
    for case in cases:
        runs = []
        for attempt in range(1, 4):
            try:
                runs.append(await trial(case["messages"]))
            except Exception as exc:
                errors = True
                print(f"{case['id']} trial {attempt}: {type(exc).__name__}", file=sys.stderr)

        # Compare actual sequences, including differences between failed runs.
        if len(runs) < 3:
            consistency = "incomplete"
        else:
            consistency = "stable" if runs[0] == runs[1] == runs[2] else "high-variance"
        passes = runs.count(case["expected_tools"])
        print(f"{case['id']:<25} {passes}/3      {consistency}", flush=True)
    return int(errors)


if __name__ == "__main__":
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"):
        sys.exit("Set GOOGLE_API_KEY or GEMINI_API_KEY, or configure Vertex AI.")
    sys.exit(asyncio.run(main()))
