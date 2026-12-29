"""Run the real tools in one isolated ADK session using a scripted model."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

import agent

TURNS = [
    ("Budget", "Set a $30 food budget.", "set_budget", dict(category="food", limit=30)),
    ("Purchase", "Log $35 for dinner under food.", "add_expense",
     dict(category="food", amount=35, note="Dinner")),
    ("Correction", "Actually, dinner was $24.", "update_last_expense", dict(amount=24)),
    ("Second item", "Add a $4 coffee under food.", "add_expense",
     dict(category="food", amount=4, note="Coffee")),
    ("Invalid entry", "Add −$9 for snacks under food.", "add_expense",
     dict(category="food", amount=-9, note="Snacks")),
    ("Undo", "Undo the last saved expense.", "delete_last_expense", {}),
    ("Summary", "What did I spend in total?", "get_spending_summary", {}),
]


async def record():
    # Only the model is scripted. ADK runs the registered tools and trace callback.
    def respond(callback_context, llm_request):
        last = llm_request.contents[-1].parts[0].function_response
        if last is None:
            part = types.Part.from_function_call(name=tool, args=args)
        elif last.name != "get_spending_summary":
            part = types.Part.from_function_call(name="get_spending_summary", args={})
        else:
            outputs = [p.function_response.response for c in llm_request.contents
                       for p in c.parts if p.function_response]
            change = outputs[-2] if tool != "get_spending_summary" else {}
            if "error" in change:
                action = "Nothing saved. " + change["error"]
            elif "deleted" in change:
                action = f"Removed {change['deleted']['note'].lower()}."
            elif "updated" in change:
                action = "Corrected dinner in place."
            elif "added" in change:
                action = f"{change['added']['note']} recorded."
            elif "budget" in change:
                action = "Food budget set."
            else:
                action = "Here’s your current spending."
            food = last.response["categories"]["food"]
            delta = food["spent"] - food["budget"]
            status = f"${delta:.2f} over budget" if food["over_budget"] else f"${-delta:.2f} left"
            part = types.Part(text=f"{action} Total ${last.response['total']:.2f} · {status}.")
        return LlmResponse(content=types.Content(role="model", parts=[part]))

    model = agent.root_agent.model_copy(update={"before_model_callback": respond})
    steps = []
    with TemporaryDirectory() as folder, patch.multiple(
        agent, DATA=Path(folder) / "expenses.json", TRACES=Path(folder) / "traces.jsonl"
    ):
        async with InMemoryRunner(agent=model, app_name="expense_agent") as runner:
            session = await runner.session_service.create_session(app_name="expense_agent", user_id="demo")
            for title, prompt, tool, args in TURNS:
                content = types.Content(role="user", parts=[types.Part(text=prompt)])
                async for event in runner.run_async(user_id="demo", session_id=session.id, new_message=content):
                    if event.error_code:
                        raise RuntimeError(event.error_code)
                trace = json.loads(agent.TRACES.read_text().splitlines()[-1])
                steps.append(dict(title=title, trace=trace, items=agent._load()["expenses"]))
    return steps


if __name__ == "__main__":
    steps = asyncio.run(record())
    for step in steps:
        print(step["trace"]["user_message"], step["trace"]["final_response"], sep="\n  ")
    template = Path(__file__).with_name("demo_template.html").read_text()
    output = Path(__file__).with_name("demo.html")
    output.write_text(template.replace("__STEPS__", json.dumps(steps).replace("<", r"\u003c")))
    print(output.as_uri())
