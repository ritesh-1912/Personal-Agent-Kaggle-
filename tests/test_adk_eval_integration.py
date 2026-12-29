"""Exercise ADK's real evaluator, with an offline model for the canary."""
import asyncio
from pathlib import Path

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet
from google.adk.models.llm_response import LlmResponse
from google.genai import types

import agent

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    suite = EvalSet.model_validate_json((ROOT / "expense_eval.evalset.json").read_text())
    config = EvalConfig.model_validate_json((ROOT / "test_config.json").read_text())
    assert all(case.session_input.state.get("expense_eval") for case in suite.eval_cases)
    return suite, config


def evaluate(model, suite, config):
    asyncio.run(AgentEvaluator.evaluate_eval_set(
        agent_module=model, eval_set=suite, eval_config=config, num_runs=1,
        app_name="expense_agent", parallelism=1, print_detailed_results=False,
    ))


@pytest.mark.live_eval
def test_live_core_suite():
    # The CLI gate separately enforces cross-run criteria.
    evaluate(agent.root_agent, *inputs())


def test_negative_canary():
    suite, config = inputs()
    suite.eval_cases = [next(c for c in suite.eval_cases if c.eval_id == "single_add")]
    config.criteria.pop("rubric_based_final_response_quality_v1")
    config.multi_run_config = None

    def replay(callback_context, llm_request):
        last = llm_request.contents[-1].parts[0].function_response
        if not last:
            part = types.Part.from_function_call(
                name="add_expense", args={"amount": 12.5, "category": "Food", "note": "lunch"})
        elif last.name == "add_expense":
            part = types.Part.from_function_call(name="get_spending_summary", args={})
        else:
            assert last.response["total"] == 12.5
            part = types.Part(text="Lunch recorded. Total $12.50.")
        return LlmResponse(content=types.Content(role="model", parts=[part]))

    model = agent.root_agent.model_copy(update={"before_model_callback": replay})
    evaluate(model, suite, config)
    suite.eval_cases[0].conversation[0].intermediate_data.tool_uses[0].args["amount"] = 99
    with pytest.raises(AssertionError, match="tool_parameter_match.*Failed"):
        evaluate(model, suite, config)
