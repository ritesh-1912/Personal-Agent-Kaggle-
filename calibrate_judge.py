"""Score labeled responses with the same ADK rubric evaluator used in the core suite."""
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.evaluation.eval_case import IntermediateData, Invocation
from google.adk.evaluation.eval_config import EvalConfig, get_eval_metrics_from_config
from google.adk.evaluation.metric_evaluator_registry import DEFAULT_METRIC_EVALUATOR_REGISTRY
from google.genai import types

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eval_results"
REPORT = RESULTS / "judge_calibration_report.md"
METRIC = "rubric_based_final_response_quality_v1"


def judge():
    config = EvalConfig.model_validate_json((ROOT / "test_config.json").read_text())
    metric = next(m for m in get_eval_metrics_from_config(config) if m.metric_name == METRIC)
    return DEFAULT_METRIC_EVALUATOR_REGISTRY.get_evaluator(metric)


def invocation(row):
    # Never send the reference label, rationale or example ID to the judge.
    evidence = IntermediateData()
    calls = zip(row["tool_name"], row["tool_args"], row["tool_output"], strict=True)
    for i, (name, args, output) in enumerate(calls):
        evidence.tool_uses.append(types.FunctionCall(id=str(i), name=name, args=args))
        evidence.tool_responses.append(types.FunctionResponse(id=str(i), name=name, response=output))
    return Invocation(
        user_content=types.Content(role="user", parts=[types.Part(text=row["user_message"])]),
        final_response=types.Content(role="model", parts=[types.Part(text=row["final_response"])]),
        intermediate_data=evidence,
    )


def statistics(pairs):
    if not pairs or any(label not in ("PASS", "FAIL") for pair in pairs for label in pair):
        raise ValueError("Expected nonempty pairs of PASS or FAIL labels")
    tp, fp, tn, fn = [pairs.count(pair) for pair in
                      (("PASS","PASS"), ("FAIL","PASS"), ("FAIL","FAIL"), ("PASS","FAIL"))]
    n = len(pairs)
    accuracy = (tp + tn) / n
    chance = ((tp + fn)*(tp + fp) + (tn + fp)*(tn + fn)) / n**2
    return {
        "Accuracy": accuracy,
        "Precision": tp/(tp+fp) if tp+fp else None,
        "Recall": tp/(tp+fn) if tp+fn else None,
        "F1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        "Cohen's kappa": (accuracy-chance)/(1-chance) if chance < 1 else None,
    }, (tp, fp, tn, fn)


async def calibrate(rows):
    evaluator = judge()
    pairs, disagreements = [], []
    for row in rows:
        result = await evaluator.evaluate_invocations([invocation(row)])
        verdict = result.overall_eval_status.name
        if verdict not in ("PASSED", "FAILED") or result.overall_score is None:
            raise RuntimeError(f"No judge verdict for {row['id']}")
        predicted = "PASS" if verdict == "PASSED" else "FAIL"
        pairs.append((row["label"], predicted))
        if predicted != row["label"]:
            disagreements.append(f"| {row['id']} | {row['label']} | {predicted} | {row['reason']} |")
    metrics, (tp, fp, tn, fn) = statistics(pairs)
    lines = ["# Judge calibration", "", "PASS is positive. Reference labels are authored from "
             "isolated tool traces and controlled response edits, pending independent human review.",
             "", "| Metric | Value |", "|---|---:|"]
    for name, v in metrics.items():
        lines.append(f"| {name} | {v:.3f} |" if v is not None else f"| {name} | N/A |")
    lines += ["", "| Reference | Judge PASS | Judge FAIL |", "|---|---:|---:|",
              f"| PASS | TP {tp} | FN {fn} |", f"| FAIL | FP {fp} | TN {tn} |",
              "", "## Disagreements", ""]
    lines += (["| Case | Reference | Judge | Reason |", "|---|---|---|---|"] + disagreements
              if disagreements else ["None."])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise SystemExit("Calibration needs GOOGLE_API_KEY or GEMINI_API_KEY.")
    rows = json.loads((RESULTS / "judge_calibration_dataset.json").read_text())
    report = asyncio.run(calibrate(rows))
    REPORT.write_text(report, encoding="utf-8")
    print(report)
