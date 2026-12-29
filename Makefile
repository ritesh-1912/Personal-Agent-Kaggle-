UV = uv run --python 3.11 --with-requirements requirements.txt
A ?= eval_results/version_a.evalset_result.json
B ?= eval_results/version_b.evalset_result.json
OUT ?= eval_results/ab_report.md

.PHONY: test eval eval-sim compare calibrate web

test:
	$(UV) --with pytest pytest -m "not live_eval" -q

eval:
	$(UV) python run_suite.py core

eval-sim:
	$(UV) python run_suite.py sim

compare:
	python3 compare_evals.py --a "$(A)" --b "$(B)" --out "$(OUT)"

calibrate:
	$(UV) python calibrate_judge.py

web:
	cd .. && uv run --python 3.11 --with-requirements expense_agent/requirements.txt adk web expense_agent

.PHONY: demo
demo:
	$(UV) python demo.py
