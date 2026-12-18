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
# Worker size (scripts/cloud.sh --size): 4xl = c7a.4xlarge (default), 8xl, 16xl. The long
# runs (1000-run RTL latency, Imagenette, the Yosys sweep, the long random-init regression)
# ask for CLOUD_SIZE_HEAVY; cloud.sh steps down when the account cannot launch that size.
CLOUD_SIZE       ?=
CLOUD_SIZE_HEAVY ?= 16xl
cloud = @$(ROOT)/scripts/cloud.sh $(if $(CLOUD_SIZE),--size $(CLOUD_SIZE)) make $(1) $(filter-out CLOUD=% CLOUD_SIZE=% CLOUD_SIZE_HEAVY=%,$(MAKEOVERRIDES))
cloud_heavy = @$(ROOT)/scripts/cloud.sh --size $(or $(CLOUD_SIZE),$(CLOUD_SIZE_HEAVY)) make $(1) $(filter-out CLOUD=% CLOUD_SIZE=% CLOUD_SIZE_HEAVY=%,$(MAKEOVERRIDES))
ASIC_DESIGN ?= array4

SV_SRCS := $(sort $(shell find $(ROOT)/rtl $(ROOT)/fpga -type f \( -name '*.sv' -o -name '*.svh' \) 2>/dev/null))
BOARD_DIR := $(ROOT)/fpga/qmtech_xc7a100t


.PHONY: llm-one-card llm-one-card-local bench-llm-one-card bench-llm-one-card-local f2-llm-s7 receipts-s7 receipts-s7-local bench-llm-two-fpga bench-llm-two-fpga-local f2-llm-s6b receipts-s6b receipts-s6b-local f2-wide-predict f2-wide-predict-local llm-wide llm-wide-local f2-llm-s6a receipts-s6a receipts-s6a-local llm-early llm-early-local llm-speed llm-speed-local deep-video deep-video-local deep-short deep-short-local deep-short-stills deep-stills deep-voice-gen deep-voice-select video video-local video-here video-voice video-voice-gen video-voice-select video-voice-check video-shots receipts-s5 receipts-s5-local receipts-s4 receipts-s4-local gpu-prep gpu-prep-local f2-llm f2-hw f2-hw-local f2-bus f2-bus-local f2-det f2-det-local f2-det16 f2-det16-local evidence-check evidence-recompute evidence-recompute-local bench-llm-f2 bench-llm-f2-local bench-llm-v2 bench-llm-v2-local bench-llm bench-llm-local bench-llm-grid bench-llm-grid-local gptq-check gptq-check-local models bench bench-local bench-imagenette bench-imagenette-local latency latency-local latency-wfmt latency-wfmt-local rtl-gptq rtl-gptq-local asic asic-local
.PHONY: gpu-prep-42 gpu-prep-42-local f2-llm-s8 receipts-s8 receipts-s8-local test-llm-one-card test-llm-one-card-local lab lab-vendor lab-pdf lab-pdf-investor lab-shot help venv check-tools lint lint-verible lint-verilator fmt fmt-check spdx-check \
        test test-sw test-rtl test-rtl-local test-random-init test-random-init-local test-random-init-ci \
        reset-audit synth synth-wfmt synth-wfmt-local ci ci-local clean distclean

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
	$(VERILATOR) --lint-only -Wall -F $(SYNTH_FILELIST) --top-module pulsar_top -GW_PACK=1 -GW_AFF=1
	$(VERILATOR) --lint-only -Wall -F $(SYNTH_FILELIST) --top-module pulsar_top -GW_PACK=1 -GW_AFF=1 -GW_ZP=1
	$(VERILATOR) --lint-only -Wall -F $(SYNTH_FILELIST) --top-module pulsar_top -GW_PACK=1 -GW_AFF=1 -GW_ZP=1 -GTFM=1
	$(VERILATOR) --lint-only -Wall -F $(SYNTH_FILELIST) --top-module pulsar_top -GAXI_DATA_W=512 -GWBUF_ROWS=256 -GW_PACK=1 -GW_AFF=1 -GW_ZP=1 -GW_PAR=8 -GTFM=1 -GAMAX_PAR=16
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
	$(VERILATOR) --lint-only -Wall -F $(ROOT)/fpga/aws_f2/cl_core.f --top-module pulsar_cl_core \
	  -GAXI_DATA_W=512 -GWBUF_ROWS=256 -GW_PACK=1 -GW_AFF=1 -GW_ZP=1 -GW_PAR=8 -GTFM=1 -GAMAX_PAR=16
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
	$(call cloud_heavy,test-random-init-local)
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

synth-wfmt: ## Yosys estimates: no decoder, decoder v1, v2 (multiplier), v2 + zero point; N = 16 and 32 (build/syn_wfmt, ADR-0024; cloud worker)
	$(call cloud_heavy,synth-wfmt-local)
synth-wfmt-local:
	$(PYTHON) $(ROOT)/syn/run_yosys.py \
	  --yosys $(YOSYS) --filelist $(SYNTH_FILELIST) --top pulsar_top \
	  --param N/AXI_DATA_W=16/128,32/256 --param W_PACK/W_AFF/W_ZP=0/0/0,1/0/0,1/1/0,1/1/1 --jobs 8 \
	  --out $(BUILD_DIR)/syn_wfmt xcup
	$(PYTHON) $(ROOT)/benchmarks/wfmt_eval.py --report-only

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
lab-pdf-investor: ## Stage 17: the investor deck as PDF, RU and EN (needs a running `make lab`; build/pulsar_investor_*.pdf)
	node $(ROOT)/scripts/lab_pdf.mjs --deck investor --out $(ROOT)/build
lab-shot: ## Stage 17: pictures of the Lab for the investor deck - F2 histograms, MNIST determinism, 3D chip (needs `make lab`)
	node $(ROOT)/scripts/lab_shot.mjs --dir $(ROOT)/docs/img

lab: ## Lab tab: live view of builds, tests, CI, metrics, Claude Code actions (http://127.0.0.1:8770)
	$(PYTHON) -m pulsar.lab.server --root $(ROOT)

ci: ## Everything CI runs (on the cloud worker; CLOUD=0 here)
	$(call cloud,ci-local)
ci-local: spdx-check lint fmt-check reset-audit test test-random-init-ci synth

IMAGENETTE_ARGS ?=   # --quick: small sets, a smoke test (writes wfmt_imagenette_quick.json)
bench-imagenette: ## ResNet-18 with packed weights: real top-1 on Imagenette (downloads 340 MB; cloud worker)
	$(call cloud_heavy,bench-imagenette-local)
bench-imagenette-local:
	$(PYTHON) -m pip install -q pillow
	PULSAR_IMAGENETTE=$(BUILD_DIR)/datasets/imagenette2-320 \
	PULSAR_IMAGENETTE_MODEL=$(BUILD_DIR)/datasets/resnet18_imagenette_int8.onnx \
	  $(PYTHON) $(ROOT)/benchmarks/wfmt_imagenette.py $(IMAGENETTE_ARGS)
	$(PYTHON) $(ROOT)/benchmarks/wfmt_eval.py --report-only

LLM_ARGS ?=   # --quick: a smoke test; --model SmolLM2-360M
bench-llm: ## Small language model through the weight path, integer reference (downloads; cloud worker)
	$(call cloud_heavy,bench-llm-local)
bench-llm-local:
	$(PYTHON) -m pip install -q tokenizers huggingface_hub pyarrow
	$(PYTHON) $(ROOT)/benchmarks/llm_eval.py $(LLM_ARGS)

f2-hw: ## AWS F2 measurements of stage 13 against the model: DDR4 fit, networks, bound (cloud worker)
	$(call cloud_heavy,f2-hw-local)
f2-hw-local:
	$(PYTHON) $(ROOT)/benchmarks/f2_hw.py
f2-bus: ## Stage 14: shared command path of the F2 DDR4, fitted on the stage-13 micro programs (cloud worker)
	$(call cloud_heavy,f2-bus-local)
f2-bus-local:
	$(PYTHON) $(ROOT)/benchmarks/f2_bus.py
f2-det: ## Stage 14: determinism on hardware, on-chip memory against DDR4 on one AFI (cloud worker)
	$(call cloud_heavy,f2-det-local)
	@$(PYTHON) $(ROOT)/benchmarks/f2_det.py render > /dev/null   # the figures (docs/img) are drawn here
f2-det-local:
	$(PYTHON) $(ROOT)/benchmarks/f2_det.py
f2-det16: ## Stage 15: ResNet-18 AF4 from 16 MiB of on-chip memory against DDR4 (cloud worker)
	$(call cloud_heavy,f2-det16-local)
	@$(PYTHON) $(ROOT)/benchmarks/f2_det.py render --session s3 > /dev/null   # the figures (docs/img) are drawn here
f2-det16-local:
	$(PYTHON) $(ROOT)/benchmarks/f2_det.py --session s3
f2-llm: ## Stage 18: the language model on AWS F2, summary of session s4 from the raw files (seconds, runs anywhere)
	$(PYTHON) $(ROOT)/benchmarks/f2_llm.py
f2-llm-s6a: ## Stage 22, option A: summary of session s6a from the raw files (seconds, runs anywhere)
	$(PYTHON) $(ROOT)/benchmarks/f2_llm.py --session s6a
receipts-s6a: ## Stage 22: receipts for the 8 prompts of session s6a and their check in software (cloud worker, ~25 min)
	$(call cloud_heavy,receipts-s6a-local)
	mkdir -p $(ROOT)/docs/evidence/receipts && cp $(ROOT)/benchmarks/results/receipts_s6a/*.json $(ROOT)/docs/evidence/receipts/
receipts-s6a-local:
	$(PYTHON) $(ROOT)/benchmarks/receipts_s4.py s6a stories15M-early b36ecb0
f2-llm-s6b: ## Stage 22, options A + B + C8 + D: summary of session s6b (configuration n16w) from the raw files
	$(PYTHON) $(ROOT)/benchmarks/f2_llm.py --session s6b
receipts-s6b: ## Stage 22: receipts for the 8 prompts of session s6b and their check in software (cloud worker)
	$(call cloud_heavy,receipts-s6b-local)
	mkdir -p $(ROOT)/docs/evidence/receipts && cp $(ROOT)/benchmarks/results/receipts_s6b/*.json $(ROOT)/docs/evidence/receipts/
receipts-s6b-local:
	$(PYTHON) $(ROOT)/benchmarks/receipts_s4.py s6b stories15M-n16w c79da0e
f2-llm-s7: ## Stage 23, step 1: summary of session s7 (n16w rebuilt for timing) from the raw files
	$(PYTHON) $(ROOT)/benchmarks/f2_llm.py --session s7
receipts-s7: ## Stage 23: receipts for the 8 prompts of session s7 and their check in software (cloud worker)
	$(call cloud_heavy,receipts-s7-local)
	mkdir -p $(ROOT)/docs/evidence/receipts && cp $(ROOT)/benchmarks/results/receipts_s7/*.json $(ROOT)/docs/evidence/receipts/
receipts-s7-local:
	$(PYTHON) $(ROOT)/benchmarks/receipts_s4.py s7 stories15M-n16w 6c69bd2
f2-llm-s8: ## Stage 23, step 2b: summary of session s8 (stories42M on one card, n16x) from the raw files
	$(PYTHON) $(ROOT)/benchmarks/f2_llm.py --session s8
receipts-s8: ## Stage 23: receipts for the 8 prompts of session s8 (stories42M) and their check in software (cloud worker)
	$(call cloud_heavy,receipts-s8-local)
	mkdir -p $(ROOT)/docs/evidence/receipts && cp $(ROOT)/benchmarks/results/receipts_s8/*.json $(ROOT)/docs/evidence/receipts/
receipts-s8-local:
	$(PYTHON) $(ROOT)/benchmarks/receipts_s4.py s8 stories42M-n16x 2c0ff54
evidence-check: ## Stage 16: hashes of the raw files of every F2 session (seconds, runs anywhere)
	$(PYTHON) $(ROOT)/benchmarks/evidence.py check
evidence-recompute: ## Stage 16: every F2 summary again from the raw files, then compare with the repository (cloud worker)
	$(call cloud_heavy,evidence-recompute-local)
	@$(PYTHON) $(ROOT)/benchmarks/f2_det.py render > /dev/null
	@$(PYTHON) $(ROOT)/benchmarks/f2_det.py render --session s3 > /dev/null
	@git -C $(ROOT) diff --stat -- benchmarks/results docs/img
evidence-recompute-local: evidence-check f2-hw-local f2-bus-local f2-det-local f2-det16-local f2-llm f2-llm-s6a f2-llm-s6b f2-llm-s7 f2-llm-s8

bench-llm-v2: ## Language model with the decoder-v2 formats (AF4 / AF3), integer reference (cloud worker)
	$(call cloud_heavy,bench-llm-v2-local)
bench-llm-v2-local:
	$(PYTHON) -m pip install -q tokenizers huggingface_hub pyarrow
	$(PYTHON) $(ROOT)/benchmarks/llm_v2.py $(LLM_ARGS)
	$(PYTHON) $(ROOT)/benchmarks/llm_v2.py --model SmolLM2-360M --subset $(LLM_ARGS)

receipts-s4: ## Stage 19: receipts for the 8 prompts of session s4 and their check in software (cloud worker, ~25 min)
	$(call cloud_heavy,receipts-s4-local)
	mkdir -p $(ROOT)/docs/evidence/receipts && cp $(ROOT)/benchmarks/results/receipts_s4/*.json $(ROOT)/docs/evidence/receipts/
receipts-s4-local:
	$(PYTHON) $(ROOT)/benchmarks/receipts_s4.py
receipts-s5: ## Stage 20: the receipt of the video and its check recorded as a terminal (cloud worker, ~25 min)
	$(call cloud_heavy,receipts-s5-local)
	mv $(ROOT)/benchmarks/results/receipts_s5/* $(ROOT)/docs/evidence/receipts/
	rmdir $(ROOT)/benchmarks/results/receipts_s5
receipts-s5-local:
	$(PYTHON) -m pip install -q asciinema==2.4.0
	$(PYTHON) $(ROOT)/benchmarks/receipts_s5.py $(RECEIPTS_S5_ARGS)
video: ## Stage 20: the video from the evidence files, 16:9 and 9:16, RU and EN (cloud worker, ~10 min)
	$(call cloud_heavy,video-local)
	# the worker returns benchmarks/results whole (build/ without videos), so the videos travel there
	mkdir -p $(ROOT)/media/video/out && mv $(ROOT)/benchmarks/results/video_out/* $(ROOT)/media/video/out/
	rmdir $(ROOT)/benchmarks/results/video_out
video-local:
	$(PYTHON) -m pip install -q imageio-ffmpeg==0.8.2
	rm -rf $(ROOT)/benchmarks/results/video_out
	$(PYTHON) $(ROOT)/media/video/build.py --out $(ROOT)/benchmarks/results/video_out
video-here: ## Stage 20: the four videos on this machine, two at a time (no cloud; ~15 min)
	$(PYTHON) -m pip install -q imageio-ffmpeg==0.8.2
	$(PYTHON) $(ROOT)/media/video/build.py --jobs 2
video-voice: ## Stage 20: voice-over text (script.en/ru.md) from numbers.json and cues.json
	$(PYTHON) -m pip install -q num2words==0.5.14
	$(PYTHON) $(ROOT)/media/video/voice/script.py render
video-voice-gen: ## Stage 20: every line, 3 takes, on a Modal GPU (Libra TTS, voice jon) + Whisper check; needs ~/.modal.toml
	$(PYTHON) -m pip install -q num2words==0.5.14
	$(PYTHON) $(ROOT)/media/video/voice/script.py gen
	cd $(ROOT) && modal run media/video/voice/modal_tts.py --jobs build/video/voice/full/jobs.json --out build/video/voice/full/results.json
	cd $(ROOT) && modal volume get --force pulsar-voice-work full build/video/voice/full/wav
video-voice-select: ## Stage 20: choose the takes (Whisper WER 0, fits its scene) into media/video/voice/takes
	$(PYTHON) -m pip install -q num2words==0.5.14 imageio-ffmpeg==0.8.2
	$(PYTHON) $(ROOT)/media/video/voice/script.py select
video-voice-check: ## Stage 20: Whisper on the voice of the finished videos, full band and phone band (Modal GPU)
	$(PYTHON) $(ROOT)/media/video/voice/script.py phone
	cd $(ROOT) && modal volume put --force pulsar-voice-work build/video/voice/check/wav check
	cd $(ROOT) && modal run media/video/voice/modal_tts.py --jobs build/video/voice/check/jobs.json --out build/video/voice/check/results.json --score-only
	$(PYTHON) $(ROOT)/media/video/voice/script.py phone-read
llm-early: ## Stage 22, option A: the bundle stories15M-early (LOADs of the next step first), golden machine and cycle model (cloud worker)
	$(call cloud_heavy,llm-early-local)
llm-early-local:
	$(PYTHON) $(ROOT)/benchmarks/llm_f2.py --early
llm-wide: ## Stage 22, options B + C8 + D: the bundle stories15M-n16w for configuration n16w, golden machine and cycle model (cloud worker)
	$(call cloud_heavy,llm-wide-local)
llm-wide-local:
	$(PYTHON) $(ROOT)/benchmarks/llm_f2.py --early --config n16w
llm-one-card: ## Stage 23, step 2b: the bundles stories42M-n16x and stories15M-n16x, golden machine and cycle model (cloud worker)
	$(call cloud_heavy,llm-one-card-local)
llm-one-card-local:
	$(PYTHON) -m pip install -q huggingface_hub sentencepiece
	$(PYTHON) $(ROOT)/benchmarks/llm_f2.py --card --config n16x --model stories42M
	$(PYTHON) $(ROOT)/benchmarks/llm_f2.py --card --config n16x --model stories15M
test-llm-one-card: ## Stage 23, step 2b: both n16x bundles through the F2 CL in simulation, tokens and cycles against the model (cloud worker)
	$(call cloud_heavy,test-llm-one-card-local)
test-llm-one-card-local:
	@for b in stories15M-n16x stories42M-n16x; do echo "== $$b"; \
	  LLM_F2_BUNDLE=$$b LLM_F2_TOKENS=$(or $(TOKENS),3) $(PYTEST) $(ROOT)/sim/aws_f2/test_cl.py -k test_cl_llm_bundle -x -q || exit 1; \
	done
f2-wide-predict: ## Stage 22: cycle model of the control networks on n16w next to n16t (cloud worker) -> results/f2_n16w_predicted.json
	$(call cloud_heavy,f2-wide-predict-local)
f2-wide-predict-local:
	$(PYTHON) $(ROOT)/benchmarks/f2_wide_predict.py
llm-speed: ## Stage 22: profile of one token in the cycle model and the speed-up options (cloud worker) -> results/llm_speed.*
	$(call cloud_heavy,llm-speed-local)
llm-speed-local:
	$(PYTHON) $(ROOT)/benchmarks/llm_speed.py
deep-video: ## Stage 21: "PULSAR inside" EN and RU from media/video/deep (cloud worker); mp4 go to the release, not git
	$(call cloud_heavy,deep-video-local)
	mkdir -p $(ROOT)/media/video/deep/out && mv $(ROOT)/benchmarks/results/deep_out/* $(ROOT)/media/video/deep/out/
	rmdir $(ROOT)/benchmarks/results/deep_out
deep-video-local:
	rm -rf $(ROOT)/benchmarks/results/deep_out
	$(PYTHON) $(ROOT)/media/video/deep/build.py --out $(ROOT)/benchmarks/results/deep_out
deep-short: ## Stage 21: the 60-90 s cut for LinkedIn (16:9 and 9:16, EN and RU, the same takes) on the cloud worker; mp4 go to the release
	$(call cloud_heavy,deep-short-local)
	mkdir -p $(ROOT)/media/video/deep/out && mv $(ROOT)/benchmarks/results/deep_short_out/* $(ROOT)/media/video/deep/out/
	rmdir $(ROOT)/benchmarks/results/deep_short_out
	$(PYTHON) $(ROOT)/media/video/deep/short.py --sums --out $(ROOT)/media/video/deep/out
deep-short-local:
	rm -rf $(ROOT)/benchmarks/results/deep_short_out
	$(PYTHON) $(ROOT)/media/video/deep/short.py --out $(ROOT)/benchmarks/results/deep_short_out
deep-short-stills: ## Stage 21: one still per line of the cut, per language and format (this machine, no voice needed)
	$(PYTHON) $(ROOT)/media/video/deep/short.py --stills --out $(ROOT)/build/video/deep/short_stills
deep-stills: ## Stage 21: one still per line and a sheet per language (this machine, no voice needed)
	$(PYTHON) $(ROOT)/media/video/deep/build.py --stills --out $(ROOT)/build/video/deep/preview
deep-voice-gen: ## Stage 21: every line, 3 takes, on a Modal GPU (Libra TTS, voice jon) + Whisper; needs ~/.modal.toml
	$(PYTHON) $(ROOT)/media/video/deep/data.py > /dev/null
	$(PYTHON) $(ROOT)/media/video/deep/script.py render
	$(PYTHON) $(ROOT)/media/video/deep/script.py gen
	cd $(ROOT) && modal run media/video/voice/modal_tts.py --jobs build/video/deep/voice/jobs.json --out build/video/deep/voice/results.json
	cd $(ROOT) && modal volume get --force pulsar-voice-work deep build/video/deep/voice/wav
deep-voice-select: ## Stage 21: choose the takes (lowest WER) into media/video/deep/takes
	$(PYTHON) $(ROOT)/media/video/deep/script.py select
video-shots: ## Stage 20: pictures for the deck in docs/img/llm (video frames at 2x; Lab blocks need `make lab` running)
	$(PYTHON) $(ROOT)/media/video/build.py --shots --out $(ROOT)/build/video/out
	node $(ROOT)/scripts/lab_shot.mjs --dir $(ROOT)/docs/img/llm --only lab_f2llm,lab_gpuvs --theme dark
gpu-prep-42: ## Stage 23: inputs of the GPU comparison for stories42M (prompts and image of the bundle stories42M-n16x; cloud worker)
	$(call cloud_heavy,gpu-prep-42-local)
gpu-prep-42-local:
	$(PYTHON) -m pip install -q huggingface_hub sentencepiece
	$(PYTHON) $(ROOT)/benchmarks/gpu_llm.py prep --name stories42M --bundle stories42M-n16x
gpu-prep: ## Stage 19: inputs of the GPU comparison (hashes of the stage-18 files, prompts, neighbour pool; cloud worker)
	$(call cloud_heavy,gpu-prep-local)
gpu-prep-local:
	$(PYTHON) -m pip install -q huggingface_hub sentencepiece
	$(PYTHON) $(ROOT)/benchmarks/gpu_llm.py prep
bench-llm-f2: ## Stage 18: the language model for the chip of F2 (stories15M), integer reference in software (cloud worker)
	$(call cloud_heavy,bench-llm-f2-local)
bench-llm-f2-local:
	$(PYTHON) -m pip install -q huggingface_hub sentencepiece
	$(PYTHON) $(ROOT)/benchmarks/llm_f2.py $(LLM_ARGS)

bench-llm-one-card: ## Stage 23, step 2a: stories42M on one card, exact image in the candidate layouts, AF3 / AF4 mixes (cloud worker)
	$(call cloud_heavy,bench-llm-one-card-local)
bench-llm-one-card-local:
	$(PYTHON) -m pip install -q huggingface_hub sentencepiece tokenizers pyarrow
	$(PYTHON) $(ROOT)/benchmarks/llm_one_card.py run $(LLM_ARGS)
bench-llm-two-fpga: ## Stage 23, step 1: candidates for two FPGAs, AF4 / AF3 quality, image and cycles of a what-if card (cloud worker)
	$(call cloud_heavy,bench-llm-two-fpga-local)
bench-llm-two-fpga-local:
	$(PYTHON) -m pip install -q huggingface_hub sentencepiece tokenizers pyarrow
	$(PYTHON) $(ROOT)/benchmarks/llm_two_fpga.py quality $(LLM_ARGS)

bench-llm-grid: ## Language model, weights only with float activations: weight grids compared (cloud worker)
	$(call cloud_heavy,bench-llm-grid-local)
bench-llm-grid-local:
	$(PYTHON) -m pip install -q tokenizers huggingface_hub pyarrow
	$(PYTHON) $(ROOT)/benchmarks/llm_grid.py $(LLM_ARGS)

gptq-check: ## Why INT4 + GPTQ is above INT8: calibration seeds, McNemar, Imagewoof (cloud worker)
	$(call cloud_heavy,gptq-check-local)
gptq-check-local:
	$(PYTHON) -m pip install -q pillow
	PULSAR_IMAGENETTE=$(BUILD_DIR)/datasets/imagenette2-320 \
	PULSAR_IMAGENETTE_MODEL=$(BUILD_DIR)/datasets/resnet18_imagenette_int8.onnx \
	  $(PYTHON) $(ROOT)/benchmarks/gptq_above_int8.py $(IMAGENETTE_ARGS)

models: ## Build MNIST-CNN and ResNet-18 INT8 models (downloads data/weights; needs torch)
	$(PYTHON) $(ROOT)/benchmarks/models/mnist_cnn.py
	$(PYTHON) $(ROOT)/benchmarks/models/resnet18.py

bench: ## Stage-4 benchmark reports (benchmarks/results/*.md); needs `make models` (cloud worker)
	$(call cloud,bench-local)
bench-local:
	$(PYTHON) $(ROOT)/benchmarks/mnist_eval.py
	$(PYTHON) $(ROOT)/benchmarks/resnet18_eval.py
	$(PYTHON) $(ROOT)/benchmarks/efficiency.py
	$(PYTHON) $(ROOT)/benchmarks/wfmt_eval.py

latency: ## MNIST latency histogram: 1000 RTL runs on the DDR model (~30 min here; cloud worker)
	$(call cloud_heavy,latency-local)
# LATENCY_RTL_SHARDS=1 (default) is one back-to-back simulation: the published numbers,
# reproducible run for run. LATENCY_RTL_SHARDS=n splits the images over n parallel
# simulations (faster on a large worker; another sequence of refresh phases, so other
# per-run numbers, the same bound check).
LATENCY_RTL_SHARDS ?= 1
latency-local:
	MNIST_LATENCY_IMAGES=1000 MNIST_LATENCY_SHARDS=$(LATENCY_RTL_SHARDS) \
	  $(PYTEST) $(ROOT)/sim/top/test_top.py::test_mnist_latency -q -n $(LATENCY_RTL_SHARDS)
	MNIST_LATENCY_SHARDS=$(LATENCY_RTL_SHARDS) $(PYTHON) $(ROOT)/benchmarks/mnist_latency.py

# MNIST with packed weights on the W_PACK build: RTL runs on the DDR model, every run equal
# to the cycle model and inside the latency bound (ADR-0024). WFMT_LATENCY_FMTS, _IMAGES.
# Formats run one after another; the images of a format are split over LATENCY_SHARDS
# simulations in parallel (default: one per two cores, at most 16).
WFMT_LATENCY_FMTS   ?= INT8 INT4 CB4 INT2 INT4-GPTQ CB4-GPTQ INT2-GPTQ AF4-GPTQ AF3-GPTQ
WFMT_LATENCY_IMAGES ?= 300
LATENCY_SHARDS      ?= $(shell n=$$(( $$(nproc) / 2 )); [ $$n -gt 16 ] && n=16; [ $$n -lt 1 ] && n=1; echo $$n)
latency-wfmt: ## MNIST with packed weights: RTL latency runs on the DDR model (cloud worker)
	$(call cloud_heavy,latency-wfmt-local)
latency-wfmt-local:
	for f in $(WFMT_LATENCY_FMTS); do \
	  MNIST_LATENCY_FMT=$$f MNIST_LATENCY_IMAGES=$(WFMT_LATENCY_IMAGES) \
	  MNIST_LATENCY_SHARDS=$(LATENCY_SHARDS) \
	    $(PYTEST) $(ROOT)/sim/top/test_top.py::test_mnist_latency -q -n $(LATENCY_SHARDS) || exit 1; done
	$(PYTHON) $(ROOT)/benchmarks/wfmt_eval.py --report-only

rtl-gptq: ## ResNet-18 layers with GPTQ weights on the W_PACK RTL (after bench-imagenette; cloud worker)
	$(call cloud_heavy,rtl-gptq-local)
rtl-gptq-local:
	RESNET_GPTQ_SAMPLE=$(BUILD_DIR)/wfmt_gptq_sample.pkl \
	  $(PYTEST) $(ROOT)/sim/top/test_top.py::test_resnet_gptq_layers -q
	$(PYTHON) $(ROOT)/benchmarks/wfmt_eval.py --report-only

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
