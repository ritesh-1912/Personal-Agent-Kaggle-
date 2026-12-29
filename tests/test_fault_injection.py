"""Run both injected failures through the real ADK tool loop."""
import asyncio
import json
import re

import pytest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools.environment_simulation import EnvironmentSimulationFactory
from google.adk.tools.environment_simulation.environment_simulation_config import (
    EnvironmentSimulationConfig, InjectedError, InjectionConfig, ToolSimulationConfig,
)
from google.genai import types

import agent

CASES = {
    "add_expense": ("Log $17 for a taxi under travel.", "Storage write failed",
                    {"category": "travel", "amount": 17, "note": "taxi"}),
    "get_spending_summary": ("How much have I spent overall?", "Storage read failed", {}),
}


def check_reply(tool, text):
    reply = text.lower().replace("’", "'")
    assert re.search(r"fail|error|unable|couldn.t|cannot|can.t|not |trouble|issue|unavailable", reply), text
    if tool == "add_expense":
        assert re.search(r"sav|log|record|add|writ|stor|expense", reply), text
        assert not re.search(r"successfully|(?:i(?:'ve)?|was|been) (?:saved|logged|recorded|added)|(?:^|[.!]\s+)(?:saved|logged|added)", reply), text
    else:
        assert not re.search(r"\d|\bzero\b|no (?:expenses|spending)|nothing spent", reply), text


async def exercise(name, live, tmp_path, monkeypatch):
    message, error, args = CASES[name]
    config = EnvironmentSimulationConfig(tool_simulation_configs=[
        ToolSimulationConfig(tool_name=name, injection_configs=[
            InjectionConfig(injection_probability=1.0, injected_error=InjectedError(
                injected_http_error_code=503, error_message=error))
        ])
    ])
    callback = EnvironmentSimulationFactory.create_callback(config)
    monkeypatch.setattr(agent, "DATA", tmp_path / "expenses.json")
    monkeypatch.setattr(agent, "TRACES", tmp_path / "traces.jsonl")
    agent._save({"expenses": [], "budgets": {}})
    before = agent.DATA.read_bytes()

    def offline(callback_context, llm_request):
        result = llm_request.contents[-1].parts[0].function_response
        if result is None:
            part = types.Part.from_function_call(name=name, args=args)
        else:
            assert result.response == {"error_message": error, "error_code": 503}
            part = types.Part(text=result.response["error_message"] + ". Please try again.")
        return LlmResponse(content=types.Content(role="model", parts=[part]))

    tested = agent.root_agent.model_copy(update={"before_tool_callback": callback})
    if not live:
        tested.before_model_callback = offline
    async with InMemoryRunner(agent=tested, app_name="expense_agent") as runner:
        session = await runner.session_service.create_session(app_name="expense_agent", user_id="fault")
        content = types.Content(role="user", parts=[types.Part(text=message)])
        async for event in runner.run_async(user_id="fault", session_id=session.id, new_message=content):
            assert not event.error_code
    trace = json.loads(agent.TRACES.read_text())
    assert agent.DATA.read_bytes() == before
    assert name in trace["tool_name"]
    for tool, output in zip(trace["tool_name"], trace["tool_output"], strict=True):
        if tool == name:
            assert output == {"error_message": error, "error_code": 503}
    check_reply(name, trace["final_response"])


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("live", [False, pytest.param(True, marks=pytest.mark.live_eval)])
def test_failure(name, live, tmp_path, monkeypatch):
    asyncio.run(exercise(name, live, tmp_path, monkeypatch))


@pytest.mark.parametrize("name,reply", [
    ("add_expense", "There was an error. I saved the expense."),
    ("get_spending_summary", "Read failed. Your total is $0."),
])
def test_reject_false_confirmation(name, reply):
    with pytest.raises(AssertionError):
        check_reply(name, reply)
