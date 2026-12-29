import asyncio

import agent
import demo


def test_isolated_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "DATA", tmp_path / "expenses.json")
    monkeypatch.setattr(agent, "TRACES", tmp_path / "traces.jsonl")
    steps = asyncio.run(demo.record())
    traces = [step["trace"] for step in steps]
    assert [t["tool_output"][-1]["total"] for t in traces] == [0, 35, 24, 28, 28, 24, 24]
    assert "over budget" in traces[1]["final_response"]
    assert "error" in traces[4]["tool_output"][0]
    assert steps[4]["items"] == steps[3]["items"]
    assert steps[-1]["items"] == [{"amount": 24, "category": "food", "note": "Dinner"}]
    assert {name for t in traces for name in t["tool_name"]} == {f.__name__ for f in agent.root_agent.tools}
    assert not list(tmp_path.iterdir())
