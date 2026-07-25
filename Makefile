PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.DEFAULT_GOAL := help

.PHONY: help install samples run run-all chat eval metrics test lint clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create the venv and install dependencies
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e '.[dev]'

samples: ## Rebuild the labelled sample set (deterministic; safe to re-run)
	$(BIN)/python tools/make_samples.py

test: ## Run the test suite
	$(BIN)/pytest -q

lint: ## Lint
	$(BIN)/ruff check src tests tools eval

clean: ## Remove generated traces and cached artifacts (keeps the LLM cache)
	rm -rf runs
	find .artifacts -mindepth 1 -maxdepth 1 ! -name llm_cache -exec rm -rf {} +

# Targets for chat / eval / markup are added as those stages land.

run: ## Compare a sample pair end to end (make run PAIR=export-gas-pid)
	$(BIN)/python tools/run_delta.py --pair $(or $(PAIR),export-gas-pid)

run-all: ## Compare every sample pair
	@for p in $$($(BIN)/python tools/run_delta.py --list | awk '{print $$1}'); do \
		$(BIN)/python tools/run_delta.py --pair $$p; done

chat: ## Ask a question about a sample pair (make chat PAIR=export-gas-pid Q="what changed?")
	$(BIN)/python tools/chat.py --pair $(or $(PAIR),export-gas-pid) $(if $(Q),--question "$(Q)",)

eval: ## Score the system against ground truth and print a scorecard
	$(BIN)/python eval/run_eval.py

metrics: ## Aggregate latency, cost and failures across all traced requests
	$(BIN)/python tools/metrics.py
