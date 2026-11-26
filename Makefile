SHELL := /usr/bin/env bash
.DEFAULT_GOAL := film

UV ?= uv
PY := $(UV) run python
STORYBOARD ?= storyboard.json
GPU_EXECUTOR ?= auto
OFFLINE ?= 0
FORCE ?=

.PHONY: setup validate plan smoke radio-cut film stage costs test check-secrets clean-build

setup:
	$(UV) sync --extra dev

validate:
	$(PY) -m pipeline.cli validate --storyboard "$(STORYBOARD)"

plan:
	$(PY) -m pipeline.cli plan --storyboard "$(STORYBOARD)" --gpu-executor "$(GPU_EXECUTOR)"

smoke:
	$(PY) -m pipeline.cli smoke --storyboard "$(STORYBOARD)"

radio-cut:
	$(PY) -m pipeline.cli radio-cut --storyboard "$(STORYBOARD)" $(if $(filter 1,$(OFFLINE)),--offline,)

film:
	$(PY) -m pipeline.cli film --storyboard "$(STORYBOARD)" --gpu-executor "$(GPU_EXECUTOR)" $(if $(filter 1,$(OFFLINE)),--offline,) $(if $(FORCE),--force "$(FORCE)",)

stage:
	@test -n "$(STAGE)" || (echo "Usage: make stage STAGE=keyframes [ONLY=s03] [FORCE=1]" && exit 1)
	$(PY) -m pipeline.cli stage "$(STAGE)" --storyboard "$(STORYBOARD)" --gpu-executor "$(GPU_EXECUTOR)" $(if $(ONLY),--only "$(ONLY)",) $(if $(filter 1,$(FORCE)),--force,) $(if $(filter 1,$(OFFLINE)),--offline,)

costs:
	$(PY) -m pipeline.cli costs --runs runs.jsonl --out COSTS.md

test:
	$(UV) run pytest -q

check-secrets:
	@echo "Checking tracked files for accidental secrets..."
	@git grep -nE '(AIza[0-9A-Za-z_-]{35}|AQ\.[0-9A-Za-z_-]{25,}|cfut_[0-9A-Za-z_-]{20,}|KGAT_[0-9A-Za-z_-]{16,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36}|KAGGLE_KEY=[A-Za-z0-9]{16,}|CF_API_TOKEN=[A-Za-z0-9_-]{20,})' -- ':!.env.example' ':!Makefile'; \
	rc=$$?; \
	if [ $$rc -eq 1 ]; then \
		echo "OK: no secret patterns found in tracked files."; \
	elif [ $$rc -eq 0 ]; then \
		echo "ERROR: secret pattern matched in tracked files!" >&2; \
		exit 1; \
	else \
		echo "ERROR: git grep failed with exit code $$rc" >&2; \
		exit $$rc; \
	fi

clean-build:
	rm -rf build/ .pytest_cache/
