PYTHON ?= python
CONFIG ?= configs/experiments/lcae_k8_r12_qam16.yaml
GATES  ?= configs/gates/lcae_k8_r12_qam16.yaml

.PHONY: help install test test-fast lint format smoke paper agent init-study

help:  ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/'

install:  ## editable install with training and development dependencies
	$(PYTHON) -m pip install -e ".[train-cpu,dev]"

test:  ## full test suite (about two minutes)
	$(PYTHON) -m pytest

test-fast:  ## skip the tests that train a model to convergence
	$(PYTHON) -m pytest -m "not slow"

lint:  ## static checks and formatting check
	ruff check src tests
	ruff format --check src tests

format:  ## apply formatting and safe lint fixes
	ruff format src tests
	ruff check --fix src tests

smoke:  ## pipeline and agent campaign at toy scale (seconds)
	e2e-phy run configs/experiments/lcae_k4_r12_qpsk.yaml --preset smoke --output-dir runs/smoke
	e2e-phy agent configs/agent/smoke_campaign.yaml --output-dir runs/smoke

paper:  ## the paper's main experiment at full scale (about 5 minutes on 2 CPU cores)
	e2e-phy run $(CONFIG) --gates $(GATES)

agent:  ## hyper-parameter and seed search with gated release (about 3 minutes on 2 CPU cores)
	e2e-phy agent configs/agent/lcae_k8_campaign.yaml

init-study:  ## seed sensitivity of both initialisation schemes (about 9 minutes on 2 CPU cores)
	e2e-phy init-study $(CONFIG) --seeds 10 --epochs 20 --output runs/init_study.json
