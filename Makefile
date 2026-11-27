# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# PULSAR NPU — top-level build entry point.
# Run `make help` for the list of targets.

SHELL         := /bin/bash
.SHELLFLAGS   := -eu -o pipefail -c
.DEFAULT_GOAL := help

ROOT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD_DIR ?= $(ROOT)/build
VENV      ?= $(ROOT)/.venv

# Host Python used only to create the venv; resolved before PATH is extended
# so the OSS CAD Suite's bundled python3 can never be picked up by accident.
HOST_PYTHON := $(shell command -v python3)

# ---------------------------------------------------------------------------
# Toolchain: OSS CAD Suite (Verilator, Yosys) + Verible, same logic as scripts/env.sh.
# Ignored when the directory does not exist (e.g. CI, where the suite is on PATH).
# ---------------------------------------------------------------------------
OSS_CAD_SUITE_DIR ?= $(HOME)/tools/oss-cad-suite
ifneq ($(wildcard $(OSS_CAD_SUITE_DIR)/bin/verilator),)
export PATH := $(OSS_CAD_SUITE_DIR)/bin:$(PATH)
endif
ifneq ($(wildcard $(HOME)/.local/bin/verible-verilog-lint),)
export PATH := $(HOME)/.local/bin:$(PATH)
endif

PYTHON      ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
PYTEST      := $(PYTHON) -m pytest
PYTEST_ARGS ?=

VERIBLE_LINT ?= verible-verilog-lint
VERIBLE_FMT  ?= verible-verilog-format
VERILATOR    ?= verilator
YOSYS        ?= yosys

# ---------------------------------------------------------------------------
# Design parameters. Exported so cocotb runners (sim/) can read them from env.
# ---------------------------------------------------------------------------
PULSAR_N ?= 16
export PULSAR_N

# Synthesis: top module, extra top-level parameters (NAME=VALUE ...), targets.
# SYNTH_TOP follows the largest finished block (pulsar_top from stage 3 on).
SYNTH_TOP      ?= pulsar_pe
SYNTH_PARAMS   ?=
SYNTH_TARGETS  ?= generic xilinx ecp5 nexus
SYNTH_FILELIST ?= $(ROOT)/rtl/pulsar.f

SV_SRCS := $(sort $(shell find $(ROOT)/rtl -type f \( -name '*.sv' -o -name '*.svh' \) 2>/dev/null))

.PHONY: help venv check-tools lint lint-verible lint-verilator fmt fmt-check spdx-check \
        test test-sw test-rtl synth ci clean distclean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*## "}{printf "  \033[36m%-15s\033[0m %s\n",$$1,$$2}'

venv: ## Create .venv and install Python deps (editable, with dev extras)
	$(HOST_PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install -q -U pip
	$(VENV)/bin/pip install -q -e '.[dev]'

check-tools: ## Report versions of required EDA / Python tools
	@PYTHON=$(PYTHON) OPTIONAL_TOOLS="$(OPTIONAL_TOOLS)" $(ROOT)/scripts/check_tools.sh

lint: lint-verible lint-verilator ## Lint all SystemVerilog (Verible + Verilator -Wall)

lint-verible: ## Verible style/lint rules on rtl/
ifeq ($(strip $(SV_SRCS)),)
	@echo "lint-verible: no SystemVerilog sources under rtl/ yet - skipping"
else
	$(VERIBLE_LINT) --rules_config=$(ROOT)/.rules.verible_lint $(SV_SRCS)
endif

lint-verilator: ## Verilator --lint-only -Wall on the rtl/pulsar.f filelist
ifeq ($(strip $(SV_SRCS)),)
	@echo "lint-verilator: no SystemVerilog sources under rtl/ yet - skipping"
else
	$(VERILATOR) --lint-only -Wall -Wno-MULTITOP -F $(SYNTH_FILELIST)
endif

fmt: ## Reformat all SystemVerilog in place
ifneq ($(strip $(SV_SRCS)),)
	$(VERIBLE_FMT) --flagfile=$(ROOT)/.verible-format --inplace $(SV_SRCS)
endif

fmt-check: ## Fail if any SystemVerilog file is not formatted
ifeq ($(strip $(SV_SRCS)),)
	@echo "fmt-check: no SystemVerilog sources under rtl/ yet - skipping"
else
	$(VERIBLE_FMT) --flagfile=$(ROOT)/.verible-format --verify $(SV_SRCS)
endif

spdx-check: ## Fail if a source file lacks the SPDX license header
	@$(ROOT)/scripts/check_spdx.sh

test: test-sw test-rtl ## Run all tests (Python + RTL)

test-sw: ## Run pure-Python tests (golden models, ISA, compiler)
	$(PYTEST) $(ROOT)/sw/tests $(PYTEST_ARGS)

# pytest exit code 5 = "no tests collected"; allowed while sim/ is still empty.
test-rtl: ## Run cocotb + Verilator RTL tests (sim/)
	@rc=0; $(PYTEST) $(ROOT)/sim $(PYTEST_ARGS) || rc=$$?; \
	if [ $$rc -eq 5 ]; then echo "test-rtl: no RTL tests collected yet"; rc=0; fi; \
	exit $$rc

synth: ## Yosys synthesis + resource report (SYNTH_TOP, SYNTH_TARGETS)
	$(PYTHON) $(ROOT)/syn/run_yosys.py \
	  --yosys $(YOSYS) --filelist $(SYNTH_FILELIST) --top $(SYNTH_TOP) \
	  $(foreach p,$(SYNTH_PARAMS),--param $(p)) \
	  --out $(BUILD_DIR)/syn $(SYNTH_TARGETS)

ci: spdx-check lint fmt-check test synth ## Everything CI runs, locally

clean: ## Remove build outputs
	rm -rf $(BUILD_DIR) $(ROOT)/.pytest_cache
	find $(ROOT)/sim $(ROOT)/sw $(ROOT)/syn \( -name __pycache__ -o -name sim_build \) \
	  -type d -prune -exec rm -rf {} +

distclean: clean ## Also remove the virtualenv
	rm -rf $(VENV)
