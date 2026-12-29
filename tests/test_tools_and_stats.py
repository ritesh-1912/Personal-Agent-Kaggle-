import json
from pathlib import Path

import pytest
from google.adk.evaluation.conversation_scenarios import ConversationScenarios
from google.adk.evaluation.eval_config import EvalConfig, get_eval_metrics_from_config
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.metric_evaluator_registry import DEFAULT_METRIC_EVALUATOR_REGISTRY

import agent
import calibrate_judge as calibration
from compare_evals import wilson, compare

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "DATA", tmp_path / "expenses.json")
    monkeypatch.setattr(agent, "TRACES", tmp_path / "traces.jsonl")
    token = agent._eval_dir.set(None)
    yield agent.DATA
    agent._eval_dir.reset(token)


def test_lifecycle(ledger):
    assert agent.get_spending_summary()["total"] == 0
    assert "error" in agent.delete_last_expense()
    assert "error" in agent.update_last_expense(amount=1)
    agent.set_budget(" FOOD ", 10)
    agent.add_expense(10, "Food", "lunch")
    assert not agent.get_spending_summary("food")["categories"]["food"]["over_budget"]
    agent.add_expense(3, "Travel", "cab")
    agent.update_last_expense(amount=2)
    assert agent.update_last_expense(category="food")["updated"] == {
        "amount": 2, "category": "food", "note": "cab"}
    assert agent.get_spending_summary("FOOD")["categories"]["food"]["over_budget"]
    assert agent.update_last_expense(note="")["updated"]["note"] == ""
    assert agent.delete_last_expense()["deleted"]["amount"] == 2
    assert agent.get_spending_summary()["total"] == 10
    assert json.loads(ledger.read_text())["budgets"] == {"food": 10}


@pytest.mark.parametrize("value", [-1, 0, .001, float("nan"), float("inf")])
def test_reject_invalid_changes(ledger, value):
    agent.add_expense(4, "food", "test")
    before = ledger.read_bytes()
    for result in (agent.add_expense(value, "food", ""), agent.set_budget("food", value),
                   agent.update_last_expense(amount=value, note="oops"),
                   agent.add_expense(1, " ", ""), agent.update_last_expense(category=" "),
                   agent.set_budget("", 5), agent.update_last_expense()):
        assert result["error"]
    assert ledger.read_bytes() == before


def test_eval_isolation(ledger):
    from types import SimpleNamespace
    agent.add_expense(10, "food", "")
    before = ledger.read_bytes()

    def select(sid):
        ctx = SimpleNamespace(state={"expense_eval": True}, session=SimpleNamespace(id=sid))
        agent._select_storage(ctx)
        return agent._path(agent.TRACES)

    first = select("one")
    agent.add_expense(3, "bus", "")
    assert first != select("two")
    assert agent.get_spending_summary()["total"] == 0
    assert select("one") == first
    assert agent.get_spending_summary()["total"] == 3
    assert ledger.read_bytes() == before


def test_wilson_and_comparison(tmp_path):
    assert wilson(5, 10) == pytest.approx((.23659309, .76340691))
    assert wilson(0, 3)[0] == 0
    assert wilson(3, 3)[1] == pytest.approx(1)
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text(json.dumps({"eval_case_results": [
        {"eval_id": "x", "final_eval_status": s} for s in (1, 2, 2)]}))
    b.write_text(json.dumps({"multi_run_case_summaries": [
        {"eval_id": "x", "num_runs": 3, "passed_runs": 3}]}))
    report = compare(a, b)
    assert "Case pass@3 | 100.0% | 100.0%" in report
    assert "Case pass^3 | 0.0% | 100.0%" in report
    assert "Improved, High variance A" in report


@pytest.mark.parametrize("file,suite,count", [
    ("test_config.json", "expense_eval.evalset.json", 12),
    ("user_sim_config.json", "user_sim.evalset.json", 4),
])
def test_schemas(file, suite, count):
    raw = json.loads((ROOT / file).read_text())
    # EvalConfig initially uses permissive BaseCriterion objects. Reparse each concrete type.
    config = EvalConfig.model_validate(raw)
    assert raw.keys() <= EvalConfig.model_fields.keys()
    for key in raw.keys() - {"criteria"}:
        field = getattr(config, key)
        if hasattr(field, "model_dump"):
            type(field).model_validate(raw[key], extra="forbid")
    assert config.parallelism == 1
    validated = set()
    for metric in get_eval_metrics_from_config(config):
        name = metric.metric_name
        if name in raw["criteria"]:
            evaluator = DEFAULT_METRIC_EVALUATOR_REGISTRY.get_evaluator(metric)
            evaluator.criterion_type.model_validate(raw["criteria"][name], extra="forbid")
            validated.add(name)
    assert validated == raw["criteria"].keys()
    cases = EvalSet.model_validate_json((ROOT / suite).read_text()).eval_cases
    assert len({c.eval_id for c in cases}) == len(cases) == count
    assert all(c.session_input.state.get("expense_eval") is True for c in cases)
    if config.user_simulator_config:
        scenarios = ConversationScenarios.model_validate_json((ROOT / "eval_scenarios.json").read_text())
        assert [c.conversation_scenario for c in cases] == scenarios.scenarios
        assert config.user_simulator_config.max_allowed_invocations == 8
        assert not config.user_simulator_config.include_function_calls
    else:
        assert config.multi_run_config.num_runs == 3
        assert [(c.method, c.k, c.threshold) for c in config.multi_run_config.cross_run_criteria] == [
            ("pass_at_k", 3, None), ("pass_hat_k", 3, 1)]


def test_calibration_evidence_and_statistics():
    rows = json.loads((calibration.RESULTS / "judge_calibration_dataset.json").read_text())
    assert len(rows) == 12 and sum(r["label"] == "PASS" for r in rows) == 6
    evaluator = calibration.judge()
    for row in rows:
        prompt = evaluator.format_auto_rater_prompt(calibration.invocation(row), None)
        assert row["final_response"] in prompt and row["reason"] not in prompt
        assert "get_spending_summary" in prompt
    pairs = [("PASS","PASS")]*3 + [("FAIL","PASS"), ("FAIL","FAIL"), ("PASS","FAIL")]
    scores, counts = calibration.statistics(pairs)
    assert counts == (3, 1, 1, 1)
    assert scores == pytest.approx({"Accuracy": 2/3, "Precision": .75, "Recall": .75,
                                   "F1": .75, "Cohen's kappa": .25})


def test_live_gate_requires_complete_success():
    from run_suite import check_gate
    rule = {"name": "pass^3", "value": 1, "status": 1}
    case = {"eval_id": "x", "num_runs": 3, "passed_runs": 3,
            "final_eval_status": 1, "cross_run_results": [rule]}
    result = {"multi_run_case_summaries": [case]}
    check_gate(result, {"x"})
    with pytest.raises(SystemExit):
        check_gate(result, {"x", "missing"})
    rule.update(status=2, value=0)
    with pytest.raises(SystemExit):
        check_gate(result, {"x"})
    rule.update(status=1, value=1)
    case["final_eval_status"] = 2
    with pytest.raises(SystemExit):
        check_gate(result, {"x"})


def test_calibration_report(monkeypatch):
    import asyncio
    from google.adk.evaluation import llm_as_judge
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    rows = json.loads((calibration.RESULTS / "judge_calibration_dataset.json").read_text())
    config = json.loads((ROOT / "test_config.json").read_text())
    rubrics = config["criteria"][calibration.METRIC]["rubrics"]
    # An always-positive judge should expose all six false positives.
    async def positive(**kwargs):
        text = "\n".join(
            f"ID: {rubric['rubric_id']}\nProperty: {rubric['rubric_content']['text_property']}"
            "\nRationale: scripted positive control\nVerdict: yes" for rubric in rubrics)
        return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))

    monkeypatch.setattr(llm_as_judge, "generate_content_with_timeout_retry", positive)
    report = asyncio.run(calibration.calibrate(rows))
    assert "FP 6" in report and "TP 6" in report
    assert "Cohen's kappa | 0.000" in report
    assert all((row["id"] in report) == (row["label"] == "FAIL") for row in rows)
