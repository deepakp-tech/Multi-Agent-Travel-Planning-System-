# Sahayatri developer commands. Python runs from the project venv.
PY := .venv/bin/python
SPLIT ?= all
ARGS ?=

.PHONY: hooks secret-scan test lint eval eval-smoke eval-report eval-calibrate eval-calibrate-report judge-models

test:
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

# Full run: every case of SPLIT (dev | test | all), judged. Resumable: make eval ARGS="--resume RUN_ID"
eval:
	$(PY) -m evals.run --split $(SPLIT) $(ARGS)

# Routine check: the 10 smoke cases of the dev split.
eval-smoke:
	$(PY) -m evals.run --split dev --tags smoke $(ARGS)

# Rebuild a finished run's report: make eval-report RUN=<run_id>
eval-report:
	$(PY) -m evals.run report $(RUN)

# Judge calibration: make eval-calibrate RUN=<run_id>, score the CSV, then eval-calibrate-report
eval-calibrate:
	$(PY) -m evals.calibrate sample $(RUN)

eval-calibrate-report:
	$(PY) -m evals.calibrate report $(RUN)

judge-models:
	$(PY) -m evals.run judge-models

# Secret scan of repo files + eval artifacts (runs, cassettes, reports, logs). Never prints values.
secret-scan:
	$(PY) -m tools.secret_scan

# Enable the pre-commit secret scan for this clone (.githooks/pre-commit).
hooks:
	git config core.hooksPath .githooks
