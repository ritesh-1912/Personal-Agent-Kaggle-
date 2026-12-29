"""Exercise the percent script without the optional Kaggle runtime or a proxy."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/kaggle_expense_benchmark.py"


def test_import_and_subset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks", None)
    module = runpy.run_path(str(SCRIPT))
    cases = json.loads((ROOT / "eval_cases.json").read_text())
    assert len(module["REFERENCES"]) == 5
    assert module["REFERENCES"].keys() <= {case["id"] for case in cases}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", [{}, {"total_cents": 5800}, {"food_cents": 5500},
                                    {"over_budget": False}, {"overage_cents": 0},
                                    {"rejected_cents": [-900]}])
def test_scenario(change, monkeypatch):
    def prompt(message, schema):
        values = dict(total_cents=5500, food_cents=4000, over_budget=True,
                      overage_cents=1000, rejected_cents=[-900, 0])
        return schema(**{**values, **change})

    def task(name):
        assert name == "expense-budget-reasoning"
        return lambda fn: SimpleNamespace(run=lambda llm: SimpleNamespace(passed=fn(llm)))

    equal = lambda expected, actual, label: SimpleNamespace(passed=expected == actual)
    sdk = SimpleNamespace(task=task, LLMChat=object, llm=SimpleNamespace(prompt=prompt),
                          assertions=SimpleNamespace(assert_equal=equal))
    monkeypatch.setitem(sys.modules, "kaggle_benchmarks", sdk)
    module = runpy.run_path(str(SCRIPT), run_name="__main__")
    assert module["expense_budget_reasoning"].run(sdk.llm).passed is (not change)
