"""Archive fresh CLI output before propagating a failed evaluation to CI."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / ".adk/eval_history"


def check_gate(result, expected):
    summaries = result.get("multi_run_case_summaries") or []
    if {s["eval_id"] for s in summaries} != expected:
        raise SystemExit("Missing case summaries")
    for case in summaries:
        reliability = next((r for r in case["cross_run_results"] if r["name"] == "pass^3"), None)
        if (case["final_eval_status"] != 1 or case["num_runs"] != 3 or
                case["passed_runs"] != 3 or not reliability or
                reliability["status"] != 1 or reliability["value"] != 1):
            raise SystemExit(f"{case['eval_id']} did not establish three passing runs")


def run(sim):
    load_dotenv(ROOT / ".env")
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GOOGLE_API_KEY or GEMINI_API_KEY.")
    os.environ["GOOGLE_API_KEY"] = key
    name, config = ("user_sim", "user_sim_config") if sim else ("expense_eval", "test_config")
    suite = ROOT / f"{name}.evalset.json"
    cases = json.loads(suite.read_text())["eval_cases"]
    if not all(c["session_input"]["state"].get("expense_eval") is True for c in cases):
        raise SystemExit("Evaluation storage isolation required")
    old = set(HISTORY.glob("*.evalset_result.json"))
    proc = subprocess.run(["adk", "eval", ROOT.name, str(suite), "--config_file_path",
                           str(ROOT / f"{config}.json"), "--print_detailed_results"], cwd=ROOT.parent)
    fresh = set(HISTORY.glob("*.evalset_result.json")) - old
    if len(fresh) != 1:
        raise SystemExit(f"ADK exited {proc.returncode} without a unique new report")
    source = fresh.pop()
    result = json.loads(source.read_text())
    if result["eval_set_id"] != name:
        raise SystemExit("Unexpected eval set")
    destination = ROOT / "eval_results" / f"{name}.evalset_result.json"
    destination.parent.mkdir(exist_ok=True)
    shutil.copyfile(source, destination)
    print(f"Archived {destination}")
    if proc.returncode:
        raise SystemExit(proc.returncode)
    if not sim:
        check_gate(result, {c["eval_id"] for c in cases})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["core", "sim"])
    run(parser.parse_args().suite == "sim")
