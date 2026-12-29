# Expense agent

A local, single-user Google ADK agent for expenses and all-time category budgets.
Run the commands below from the directory containing `expense_agent/` with
`uv` installed. Put `GOOGLE_API_KEY` or `GEMINI_API_KEY` in
`expense_agent/.env`. Live runs use Gemini for both the agent and the judge.

## Run locally

```sh
uv run --python 3.11 --with 'google-adk[eval]==2.17.1' adk web expense_agent
```

ADK supplies conversation history to the Gemini agent in `agent.py`.
`add_expense` and `set_budget` save amounts to a shared local `expenses.json`
created on first write. `update_last_expense` and `delete_last_expense` affect
only the latest entry across all categories. `get_spending_summary` computes
totals from disk and flags categories over budget.

The before-agent callback selects temporary storage for each evaluation session.
The after-agent callback appends one plaintext JSON line per completed turn to
`traces.jsonl`. It records UTC time, the user message, tool names, arguments,
outputs paired by call ID, and the final response. Keep these files private.

## Evaluate

```sh
uv run --python 3.11 --with 'google-adk[eval]==2.17.1' adk eval expense_agent \
  expense_agent/expense_eval.evalset.json \
  --config_file_path expense_agent/test_config.json --print_detailed_results
```

The suite runs 12 cases three times, one at a time, with one judge sample.
Each of the following metrics requires 1.0.

- `tool_trajectory_avg_score` requires the expected calls in order and allows extra calls.
- `tool_parameter_match` accepts a 0.01 difference for amounts and limits,
  ignores category capitalization, and skips notes.
- `rubric_based_final_response_quality_v1` checks numerical accuracy and
  explicit warnings for every over-budget category.

Capability (`pass@3`) reports whether at least one attempt passed. Reliability
(`pass^3`) requires all three to pass. Only reliability gates the cross-run
verdict. ADK can leave argument scores unevaluated when no call is expected.

For the initial smoke test and full A archive, run
`uv run --python 3.11 --with 'google-adk[eval]==2.17.1' expense_agent/run_baseline.py`.
The separate `run_eval.py` checks only tool order against `eval_cases.json`.

## A/B results

Live results are pending. No valid Version A baseline was available to select
a single Version B change. The dashes below indicate missing measurements.

| Metric | Version A | Version B |
|---|---:|---:|
| Run pass rate | — | — |
| 95% Wilson CI | — | — |
| Case pass@3 | — | — |
| Case pass^3 | — | — |
| Crashed runs | — | — |
| Unscored runs | — | — |
| Mean tokens/turn | — | — |
| Mean latency (s/turn) | — | — |

After changing one variable, run B with the same suite and settings.
Review saved sessions for sensitive data before committing them.

```sh
uv run --python 3.11 --with 'google-adk[eval]==2.17.1' expense_agent/run_baseline.py --version b
python3 expense_agent/compare_evals.py \
  --a expense_agent/eval_results/version_a.evalset_result.json \
  --b expense_agent/eval_results/version_b.evalset_result.json \
  --out expense_agent/eval_results/ab_report.md
```

The report counts all attempts, including crashes and unscored runs, and
shows both counts separately. Wilson intervals describe run-level uncertainty.
The paired sign test compares cases and excludes ties. Keep A if B has a
lower run pass rate or lower pass^3.
