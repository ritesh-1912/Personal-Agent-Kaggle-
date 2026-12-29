"""Run with uv run --python 3.11 --with 'google-adk[eval]==2.17.1' expense_agent/run_baseline.py"""
import argparse
import json
import os
import subprocess
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / ".adk/eval_history"
LABELS = {
    "tool_trajectory_avg_score": "trajectory error",
    "tool_parameter_match": "argument error",
    "rubric_based_final_response_quality_v1": "rubric error",
}


def snapshot():
    return [(p.stat().st_mtime_ns, p.read_bytes()) if p.exists() else None for p in
            (ROOT / "expenses.json", ROOT / "traces.jsonl")]


def evaluate(smoke):
    source = ROOT / "expense_eval.evalset.json"
    cases = json.loads(source.read_text())["eval_cases"]
    first = cases[0]["eval_id"]
    expected = {first} if smoke else {c["eval_id"] for c in cases}
    if not all(c["session_input"]["state"].get("expense_eval") is True for c in cases):
        raise SystemExit("Evaluation storage isolation is disabled.")
    before = snapshot()
    old = set(HISTORY.glob("*.evalset_result.json"))
    cmd = ["adk", "eval", ROOT.name, str(source) + (f":{first}" if smoke else ""),
           "--config_file_path", str(ROOT / "test_config.json"), "--print_detailed_results"]
    print("Running smoke test..." if smoke else "Running full suite...", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT.parent, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    if before != snapshot():
        raise SystemExit("Real expense or trace file changed. Stopping.")
    files = set(HISTORY.glob("*.evalset_result.json")) - old
    if len(files) != 1:
        raise SystemExit(f"Expected one new result. ADK exit code {proc.returncode}.")
    path = files.pop()
    result = json.loads(path.read_text())
    cases = result["multi_run_case_summaries"]
    if {c["eval_id"] for c in cases} != expected or any(c["num_runs"] != 3 for c in cases):
        raise SystemExit(f"Incomplete results in {path}")
    crashes = sum(c.get("crashed_runs", 0) for c in cases)
    print(f"ADK exit {proc.returncode}, {crashes} crashed runs.")
    if crashes and (smoke or crashes == 3 * len(expected)):
        raise SystemExit(f"ADK reported crashed runs. Inspect {path}")
    if smoke:
        for run in result["eval_case_results"]:
            scores = {m["metric_name"]: m["score"] for m in run["overall_eval_metric_results"]}
            if any(scores.get(name) is None for name in LABELS):
                raise SystemExit(f"Missing agent or judge scores in {path}")
        if "tool_parameter_match" not in proc.stdout:
            raise SystemExit("ADK did not print tool_parameter_match.")
        print("Smoke test completed with agent, judge and tool_parameter_match scores.")
    print("Real expenses and traces unchanged.")
    return path, result


def triage(result):
    print("| Case | Passed | Findings |\n|---|---:|---|")
    for case in result["multi_run_case_summaries"]:
        key, passed = case["eval_id"], case["passed_runs"]
        if passed == 3:
            continue
        failed = {m["metric_name"] for r in result["eval_case_results"] if r["eval_id"] == key
                  for m in r["overall_eval_metric_results"] if m["eval_status"] in (2, "FAILED")}
        tags = [label for name, label in LABELS.items() if name in failed]
        if 0 < passed < 3:
            tags.append("variance")
        if case.get("not_evaluated_runs"):
            tags.append("unscored")
        if case.get("crashed_runs"):
            tags.append(f"{case['crashed_runs']} crashed")
        print(f"| {key} | {passed}/3 | {', '.join(tags) or 'review run details'} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Archive A after a smoke test, or run B with identical settings.")
    parser.add_argument("--version", choices=["a", "b"], default="a")
    version = parser.parse_args().version
    target = ROOT / f"eval_results/version_{version}.evalset_result.json"
    env = {**dotenv_values(ROOT.parent / ".env"), **dotenv_values(ROOT / ".env"), **os.environ}
    key = env.get("GOOGLE_API_KEY") or env.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GOOGLE_API_KEY or GEMINI_API_KEY in expense_agent/.env.")
    if target.exists():
        raise SystemExit(f"Result already exists at {target}")
    os.environ["GOOGLE_API_KEY"] = key
    if version == "a":
        evaluate(True)
    elif not target.with_name("version_a.evalset_result.json").is_file():
        raise SystemExit("Archive Version A first.")
    path, result = evaluate(False)
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as output:
        output.write(path.read_bytes())
    print(target)
    triage(result)
