"""Compare two ADK evalset results. Every attempted run counts in the denominator."""
import argparse
import json
from collections import defaultdict
from math import comb, sqrt
from pathlib import Path
from statistics import mean


def wilson(wins, n):
    z = 1.95996398454
    center = wins + z*z/2
    margin = z * sqrt(wins * (n-wins) / n + z*z/4)
    return max(0, (center-margin)/(n+z*z)), min(1, (center+margin)/(n+z*z))

def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = defaultdict(lambda: [0, 0, 0, 0])  # passes, attempts, crashes, unscored
    metrics = {"token_usage_v1": [], "invocation_duration_v1": []}
    for row in data.get("eval_case_results", []):
        status = row["final_eval_status"]
        c = counts[row["eval_id"]]
        c[0] += status in (1, "PASSED")
        c[1] += 1
        c[2] += status == "CRASHED" or (status in (2, "FAILED") and row.get("overall_eval_metric_results") == [])
        c[3] += status in (3, "NOT_EVALUATED")
        turns = row.get("eval_metric_result_per_invocation") or []
        for name, samples in metrics.items():
            values = [m["score"] for t in turns for m in t.get("eval_metric_results", [])
                      if m["metric_name"] == name and m.get("score") is not None]
            samples.extend(values or [m["score"] for m in row.get("overall_eval_metric_results", [])
                                      if m["metric_name"] == name and m.get("score") is not None])
    for s in data.get("multi_run_case_summaries") or []:
        counts[s["eval_id"]] = [s["passed_runs"], s["num_runs"],
                                s.get("crashed_runs", 0), s.get("not_evaluated_runs", 0)]
    if not counts or any(n <= 0 or min(w,c,u) < 0 or w+c+u > n for w,n,c,u in counts.values()):
        raise ValueError(f"{path} has missing or invalid ADK run counts")
    wins, total, crashed, unscored = map(sum, zip(*counts.values()))
    ci = wilson(wins, total)
    triples = [(w,n) for w,n,_,_ in counts.values() if n >= 3]
    rows = {"Run pass rate": f"{wins}/{total} ({wins/total:.1%})",
            "95% Wilson CI": f"{ci[0]:.1%}–{ci[1]:.1%}",
            "Case pass@3": f"{mean(1-comb(n-w,3)/comb(n,3) for w,n in triples):.1%}" if triples else "N/A",
            "Case pass^3": f"{mean(comb(w,3)/comb(n,3) for w,n in triples):.1%}" if triples else "N/A",
            "Crashed runs": crashed, "Unscored runs": unscored}
    for label, values in zip(("Mean tokens/turn", "Mean latency (s/turn)"), metrics.values()):
        rows[label] = f"{mean(values):,.3f}" if values else "N/A"
    return rows, counts, ci


def compare(first, second):
    a, x, left = load(first)
    b, y, right = load(second)
    lines = ["| Metric | Version A | Version B |", "|---|---:|---:|"]
    lines.extend(f"| {key} | {a[key]} | {b[key]} |" for key in a)
    lines += ["", "| Case | A | B | Change |", "|---|---:|---:|---|"]
    diffs = []
    for case in sorted(x.keys() | y.keys()):
        tags, cells = [], []
        if case in x and case in y:
            delta = y[case][0]/y[case][1] - x[case][0]/x[case][1]
            diffs.append(delta)
            tags.append("Improved" if delta > 0 else "Regressed" if delta < 0 else "Unchanged")
        else:
            tags.append("Unpaired")
        for label, counts in (("A", x), ("B", y)):
            w, n, crashed, missing = counts.get(case, (0, 0, 0, 0))
            cells.append(f"{w}/{n}" if n else "N/A")
            if 0 < w < n:
                tags.append(f"High variance {label}")
            tags.extend(f"{num} {kind} {label}" for num, kind in ((crashed, "crashed"), (missing, "unscored")) if num)
        lines.append(f"| {case} | {' | '.join(cells)} | {', '.join(tags)} |")
    overlap = max(left[0], right[0]) <= min(left[1], right[1])
    up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = up + down
    p = min(1, 2 * sum(comb(n, i) for i in range(min(up, down)+1)) / 2**n)
    clear = up > down and p < .05 and mean(diffs) > 0 and x.keys() == y.keys()
    lines += ["", f"- The 95% Wilson intervals {'overlap' if overlap else 'do not overlap'}.",
              f"- {up} improved, {down} regressed. " + (f"Paired sign test p = {p:.4g}." if n else "No differing pairs."),
              "- " + ("B clearly improves paired case rates." if clear else "No statistically clear improvement for B.")]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--a", "--b"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.a, args.b)
        if args.out:
            if args.out.resolve() in (args.a.resolve(), args.b.resolve()):
                parser.error("Output must differ from both inputs")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report, encoding="utf-8")
        print(report, end="")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
