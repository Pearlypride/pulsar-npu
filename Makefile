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
# Parallel RTL test workers (pytest-xdist); each config builds in its own directory.
# Every worker also runs a Verilator C++ build with PULSAR_BUILD_JOBS compilers, so
# peak compiler processes = JOBS * PULSAR_BUILD_JOBS (an N=16 array build needs ~1 GB each).
JOBS ?= 3
PULSAR_BUILD_JOBS ?= 2
export PULSAR_BUILD_JOBS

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
# SYNTH_PARAMS values may be comma lists (swept); SYNTH_JOBS parallel Yosys runs.
SYNTH_TOP      ?= pulsar_top
SYNTH_PARAMS   ?= N/AXI_DATA_W=2/16,4/32,6/64,8/64,12/128,16/128
SYNTH_TARGETS  ?= xilinx xcup ecp5
SYNTH_JOBS     ?= 3
SYNTH_FILELIST ?= $(ROOT)/rtl/pulsar.f

# ---------------------------------------------------------------------------
# Heavy targets run on the cloud worker (scripts/cloud.sh, ADR-0023, docs/cloud.md):
# `make ci` here syncs the tree, runs `make ci-local` on the worker, streams the log
# (also into the Lab) and pulls the results. CLOUD=0 runs them here; GitHub CI, the
# worker itself and a checkout without the AWS profile `pulsar` always run here.
# Heavy: ci, test-rtl, test-random-init, latency, bench, asic. Light, always here:
# test-sw, lint, fmt, synth, lab and the rest.
# ---------------------------------------------------------------------------
CLOUD ?= auto
export CLOUD
cloud = @$(ROOT)/scripts/cloud.sh make $(1) $(filter-out CLOUD=%,$(MAKEOVERRIDES))
ASIC_DESIGN ?= array4

SV_SRCS := $(sort $(shell find $(ROOT)/rtl $(ROOT)/fpga -type f \( -name '*.sv' -o -name '*.svh' \) 2>/dev/null))
BOARD_DIR := $(ROOT)/fpga/qmtech_xc7a100t


.PHONY: models bench bench-local latency latency-local asic asic-local
.PHONY: lab lab-vendor lab-pdf help venv check-tools lint lint-verible lint-verilator fmt fmt-check spdx-check \
        test test-sw test-rtl test-rtl-local test-random-init test-random-init-local test-random-init-ci \
        reset-audit synth ci ci-local clean distclean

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

lint-verible: ## Verible style/lint rules on rtl/ and fpga/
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
	$(VERILATOR) --lint-only -Wall -F $(SYNTH_FILELIST) --top-module pulsar_top -GW_PACK=1
	$(VERILATOR) --lint-only -Wall -F $(BOARD_DIR)/board_sim.f --top-module pulsar_qmtech_top
	@[ -f $(BUILD_DIR)/litedram/sim/pulsar_litedram_sim.v ] || \
	  $(PYTHON) $(ROOT)/fpga/litedram/gen_litedram.py --target sim \
	    --out $(BUILD_DIR)/litedram/sim > /dev/null
	$(VERILATOR) --lint-only -Wall $(ROOT)/fpga/litedram/generated.vlt \
	  $(BUILD_DIR)/litedram/sim/pulsar_litedram_sim.v -F $(BOARD_DIR)/board_ddr3_sim.f \
	  --top-module pulsar_qmtech_ddr3_top
	$(VERILATOR) --lint-only -Wall -F $(ROOT)/fpga/aws_f2/cl_core.f --top-module pulsar_cl_core
	$(VERILATOR) --lint-only -Wall -F $(ROOT)/fpga/aws_f2/cl_core.f --top-module pulsar_cl_core \
	  -GN=32 -GAXI_DATA_W=256
	$(VERILATOR) --lint-only -Wall $(ROOT)/fpga/common/pulsar_uart_rx.sv \
	  $(ROOT)/fpga/common/pulsar_uart_tx.sv $(BOARD_DIR)/qmtech_blink_top.sv
endif

fmt: ## Reformat all SystemVerilog in place
ifneq ($(strip $(SV_SRCS)),)
	$(VERIBLE_FMT) --flagfile=$(ROOT)/.verible-format --inplace $(SV_SRCS)
endif

fmt-check: ## Fail if any SystemVerilog file is not formatted
ifeq ($(strip $(SV_SRCS)),)
	@echo "fmt-check: no SystemVerilog sources under rtl/ yet - skipping"
else
	@rc=0; for f in $(SV_SRCS); do \
	  $(VERIBLE_FMT) --flagfile=$(ROOT)/.verible-format --verify "$$f" || rc=1; \
	done; \
	if [ $$rc -eq 0 ]; then echo "fmt-check: $(words $(SV_SRCS)) files formatted"; fi; exit $$rc
endif

spdx-check: ## Fail if a source file lacks the SPDX license header
	@$(ROOT)/scripts/check_spdx.sh

test: test-sw test-rtl ## Run all tests (Python + RTL)

test-sw: ## Run pure-Python tests (golden models, ISA, compiler)
	$(PYTEST) $(ROOT)/sw/tests $(PYTEST_ARGS)

# pytest exit code 5 = "no tests collected"; allowed while sim/ is still empty.
test-rtl: ## Run cocotb + Verilator RTL tests (sim/; on the cloud worker, CLOUD=0 here)
	$(call cloud,test-rtl-local)
test-rtl-local:
	@rc=0; $(PYTEST) $(ROOT)/sim -n $(JOBS) $(PYTEST_ARGS) || rc=$$?; \
	if [ $$rc -eq 5 ]; then echo "test-rtl: no RTL tests collected yet"; rc=0; fi; \
	exit $$rc

# Random-initial-state regression (ADR-0022): the RTL tests over many Verilator
# initial-state seeds. The long run on request (test_top + test_board, ~3 min a seed):
#   make test-random-init RANDOM_INIT_N=32
# CI (test-random-init-ci, ~4 min): the two seeds of the stage-8c bug plus 3 fresh ones
# on the board tests, the N = 4 / N = 8 tops and the N = 4 top with the weight decoder.
RANDOM_INIT_SEEDS ?= 22,904377364
RANDOM_INIT_N     ?= 8
RANDOM_INIT_TESTS ?= sim/top/test_top.py sim/board/test_board.py
RANDOM_INIT_CI_TESTS := sim/board/test_board.py sim/top/test_top.py::test_top[N4] \
                        sim/top/test_top.py::test_top[N8] sim/top/test_top.py::test_top[N4-wp]
test-random-init: ## RTL tests over many random initial states (RANDOM_INIT_N fresh seeds + RANDOM_INIT_SEEDS; cloud worker)
	$(call cloud,test-random-init-local)
test-random-init-local:
	$(PYTHON) $(ROOT)/scripts/random_init.py --jobs $(JOBS) --seeds "$(RANDOM_INIT_SEEDS)" \
	  --random $(RANDOM_INIT_N) $(RANDOM_INIT_TESTS)

test-random-init-ci: ## The CI share of test-random-init (5 seeds, board + small tops)
	$(PYTHON) $(ROOT)/scripts/random_init.py --jobs $(JOBS) --seeds "$(RANDOM_INIT_SEEDS)" \
	  --random 3 $(RANDOM_INIT_CI_TESTS)

reset-audit: ## Every flop/memory without reset is in the reviewed allowlist (rtl/reset_audit.allow)
	$(PYTHON) $(ROOT)/scripts/reset_audit.py

synth: ## Yosys synthesis + resource report (SYNTH_TOP, SYNTH_TARGETS)
	$(PYTHON) $(ROOT)/syn/run_yosys.py \
	  --yosys $(YOSYS) --filelist $(SYNTH_FILELIST) --top $(SYNTH_TOP) \
	  $(foreach p,$(SYNTH_PARAMS),--param $(p)) --jobs $(SYNTH_JOBS) \
	  --out $(BUILD_DIR)/syn $(SYNTH_TARGETS)

LAB_FONTS := source-serif-4:600 source-serif-4:700 inter:400 inter:500 inter:600 jetbrains-mono:400 jetbrains-mono:500
lab-vendor: ## Download Three.js (MIT) and the Lab's fonts (OFL), pinned, so the Lab works offline
	mkdir -p $(ROOT)/sw/pulsar/lab/static/vendor/fonts
	curl -fL -o $(ROOT)/sw/pulsar/lab/static/vendor/three.module.min.js \
	  https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.min.js
	for fw in $(LAB_FONTS); do f=$${fw%%:*}; w=$${fw##*:}; for sub in latin cyrillic; do \
	  curl -fsSL -o $(ROOT)/sw/pulsar/lab/static/vendor/fonts/$$f-$$sub-$$w.woff2 \
	    https://cdn.jsdelivr.net/npm/@fontsource/$$f@5.1.0/files/$$f-$$sub-$$w-normal.woff2 || exit 1; done; done

lab-pdf: ## The PULSAR presentation as PDF, RU and EN (needs a running `make lab`; build/pulsar_presentation_*.pdf)
	node $(ROOT)/scripts/lab_pdf.mjs --out $(ROOT)/build

lab: ## Lab tab: live view of builds, tests, CI, metrics, Claude Code actions (http://127.0.0.1:8770)
	$(PYTHON) -m pulsar.lab.server --root $(ROOT)

ci: ## Everything CI runs (on the cloud worker; CLOUD=0 here)
	$(call cloud,ci-local)
ci-local: spdx-check lint fmt-check reset-audit test test-random-init-ci synth

models: ## Build MNIST-CNN and ResNet-18 INT8 models (downloads data/weights; needs torch)
	$(PYTHON) $(ROOT)/benchmarks/models/mnist_cnn.py
	$(PYTHON) $(ROOT)/benchmarks/models/resnet18.py

bench: ## Stage-4 benchmark reports (benchmarks/results/*.md); needs `make models` (cloud worker)
	$(call cloud,bench-local)
bench-local:
	$(PYTHON) $(ROOT)/benchmarks/mnist_eval.py
	$(PYTHON) $(ROOT)/benchmarks/resnet18_eval.py
	$(PYTHON) $(ROOT)/benchmarks/efficiency.py

latency: ## MNIST latency histogram: 1000 RTL runs on the DDR model (~30 min here; cloud worker)
	$(call cloud,latency-local)
latency-local:
	MNIST_LATENCY_IMAGES=1000 $(PYTEST) $(ROOT)/sim/top/test_top.py::test_mnist_latency -q
	$(PYTHON) $(ROOT)/benchmarks/mnist_latency.py

asic: ## OpenLane 2 + sky130 run of asic/$(ASIC_DESIGN) (array4, top4, pe1; Docker; cloud worker)
	$(call cloud,asic-local)
asic-local:
	$(ROOT)/asic/run.sh $(ASIC_DESIGN)

clean: ## Remove build outputs
	rm -rf $(BUILD_DIR) $(ROOT)/.pytest_cache
	find $(ROOT)/sim $(ROOT)/sw $(ROOT)/syn \( -name __pycache__ -o -name sim_build \) \
	  -type d -prune -exec rm -rf {} +

distclean: clean ## Also remove the virtualenv
	rm -rf $(VENV)
