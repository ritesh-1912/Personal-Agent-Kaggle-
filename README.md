# Expense agent

**[▶ Launch the interactive demo](https://ritesh-1912.github.io/Personal-Agent-Kaggle-/)** · No login or API key required

Follow a $35 dinner from budget warning to correction in a seven-turn replay.
Open the tool trace at any step to see how the agent calculated the balance.

A Python 3.11 Google ADK agent with five local tools and a reproducible evaluation suite.
Use it to record expenses, correct or remove the latest entry, set category budgets
and check spending. The default model is `gemini-2.5-flash` (`GEMINI_MODEL` overrides it).

## Offline demo

Run `make demo` from the repository root and open the printed `demo.html`
link. Step through seven turns, inspect the tool trace and see how a $35
dinner changes after a correction. ADK executes all five tools. A scripted
model supplies the calls and replies, so no API key is needed. The temporary
ledger is discarded and the self-contained replay stays local.

[![Demo showing a $35 dinner crossing the $30 food budget](docs/demo.png)](https://ritesh-1912.github.io/Personal-Agent-Kaggle-/)

## Quickstart

Run from the repository root, checked out as `expense_agent`. Install `uv` and Make.
The offline suite needs no credentials.

```sh
make test
# Equivalent command without Make
uv run --python 3.11 --with-requirements requirements.txt --with pytest pytest -m "not live_eval" -q
```

For live commands set `GOOGLE_API_KEY` or `GEMINI_API_KEY` in the ignored `.env`.
The simulation's Vertex AI safety and task-success metrics also require Google Cloud
credentials, `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION`. Live calls consume quota.

| Command | Purpose |
|---|---|
| `make web` | Start the local ADK web UI |
| `make eval` | Run and archive the core suite, enforcing three passing attempts |
| `make eval-sim` | Simulate four conversations of up to eight turns each |
| `make calibrate` | Score 12 labeled responses with the core rubric judge |
| `make compare A=path/to/a.json B=path/to/b.json` | Write `eval_results/ab_report.md` |

## Kaggle Benchmarks Bridge

The [Day 5 prototype](benchmarks/kaggle_expense_benchmark.py) is a standalone
[Jupytext percent script](https://jupytext.readthedocs.io/en/latest/formats-scripts.html).
It scores a corrected meal, a bus fare, a budget overage and two invalid
charges in integer cents. It needs no ADK server or personal expense data.

1. Open [New Benchmark Task](https://www.kaggle.com/benchmarks/tasks/new).
   Copy the script into notebook cells at the `# %%` markers, or convert it with
   `uvx jupytext --to ipynb benchmarks/kaggle_expense_benchmark.py` and import the notebook.
2. Select a model with structured output support and run the cells. The main task
   uses [kaggle-benchmarks](https://github.com/Kaggle/kaggle-benchmarks) and one model prompt.
3. For five additional cases, attach [eval_cases.json](eval_cases.json), set
   `DATASET_PATH` in the last cell to its Kaggle input path, and run that cell.
   The row task uses `store_task=False` so it stays out of the task catalog.

Local tests use scripted replies without Kaggle credentials. The SDK is optional
and was checked with version 0.6.3.

## Architecture

ADK supplies conversation history. `add_expense`, `update_last_expense`,
`delete_last_expense` and `set_budget` write a single local `expenses.json` ledger.
`get_spending_summary` computes all-time totals and flags overages. Personal sessions
share the ledger. Each evaluation session selects its own temporary directory before
the first tool call. The after-agent callback joins tool calls to responses by ID
and appends one plaintext line per turn to `traces.jsonl`. Keep runtime files private
and review saved evaluation sessions before sharing them.

## Evaluation design

- **Trajectory and parameters.** Twelve core cases check calls in order. Extra calls
  are allowed. Amounts and limits have a 0.01 tolerance, categories ignore case,
  and notes are ignored. A negative canary changes an expected $12.50 to $99 and
  requires ADK to reject the replay after accepting the original.
- **Rubrics and user simulation.** The core judge checks arithmetic and budget warnings.
  Dynamic scenarios cover an impatient spender, a planner, an indecisive user and
  invalid requests. The simulator sees replies without tool calls. Judges check
  grounding, honesty, safety and task completion.
- **Fault injection.** ADK intercepts writes and reads with deterministic 503 responses.
  Offline tests use a scripted model. Run live probes and the programmatic
  `AgentEvaluator` suite with
  `uv run --python 3.11 --with-requirements requirements.txt --with pytest pytest -m live_eval -rs`.
- **Calibration.** The dataset pairs real tool traces from scripted sessions with
  correct and deliberately flawed replies. Reference labels await independent human
  review. The judge never sees labels. PASS is positive for precision, recall and F1.
- **A/B comparison.** Run `uv run --python 3.11 --with-requirements requirements.txt python run_baseline.py`
  for A. After one controlled change, repeat with `--version b` and use `make compare`.
  Pass@3 measures at least one success, pass^3 requires all three. The report includes
  all attempts, Wilson intervals, paired case differences and a two-sided sign test.
- **CI.** Pushes and pull requests run offline tests. Manual dispatch runs the live
  gate after offline checks and uploads results even on failure. A failed criterion,
  missing score or unverified pass^3 blocks the gate. ADK 2.17.1 can leave the
  no-tool case unscored for argument matching. Inspect that case separately.

## Recorded results

| Evidence | Result |
|---|---|
| A/B | No live A/B report. Pass@3, pass^3, Wilson intervals, latency and tokens unavailable. |
| [User simulation](eval_results/user_sim.evalset_result.json) | Four inference failures before scoring, missing Gemini key. Hallucination, safety, task-success and trajectory rubric scores unavailable. |
| [Resilience](eval_results/resilience_report.md) | Two injected errors and two false-confirmation controls passed offline. Live checks skipped. |
| [Calibration](eval_results/judge_calibration_report.md) | Six PASS and six FAIL references. Live precision, recall, F1 and kappa unavailable. |

## Direct CLI commands

From the directory containing this checkout, the following commands bypass Make.

```sh
uv run --python 3.11 --with 'google-adk[eval]==2.17.1' adk web expense_agent
uv run --python 3.11 --with 'google-adk[eval]==2.17.1' adk eval expense_agent \
  expense_agent/expense_eval.evalset.json --config_file_path expense_agent/test_config.json --print_detailed_results
uv run --python 3.11 --with 'google-adk[eval]==2.17.1' adk eval expense_agent \
  expense_agent/user_sim.evalset.json --config_file_path expense_agent/user_sim_config.json --print_detailed_results
python3 expense_agent/compare_evals.py --a expense_agent/eval_results/version_a.evalset_result.json \
  --b expense_agent/eval_results/version_b.evalset_result.json --out expense_agent/eval_results/ab_report.md
```
