# PULSAR Lab (live development view)

**English** · [Русский](lab.ru.md)

```bash
make lab            # or: pulsar-lab [--port 8770] [--root .]
```
Open **http://127.0.0.1:8770**. Bound to localhost; standard library only; reads only
files on disk (and `/proc` for the machine and running jobs), no network access. A
watcher re-reads the sources every second (each parser is cached by file mtime / size)
and pushes the sections that changed over a WebSocket; the log viewer is a live tail.

| panel | source |
|---|---|
| machine, project jobs | `/proc` (CPU %, RSS, run time of yosys / nextpnr / Vivado / pytest / Verilator / benchmarks) |
| FPGA builds | `build/fpga/*/`: `nextpnr.log` (stage, HeAP and SA iterations, router overuse per iteration, Fmax before / after routing, utilization, slack histogram, critical path), `report.json`, Yosys `stat.txt` / `yosys.log` |
| die map and animation | the routed design's FASM (used logic / DSP / BRAM / IO tiles, interconnect PIPs per tile = routing density); placement snapshots `snapshots/placed_seed*.json` written by `SNAPSHOTS=1 scripts/build_qmtech.sh …` (an extra place-only run per seed: this nextpnr cannot dump intermediate placer iterations) |
| pipelines, logs | `build/*.status`, `build/**/*.log` (+ `PULSAR_LAB_LOGS=glob:glob`) |
| cloud worker (engineer view) | `build/cloud/status.json` (state, type, spot / on-demand price, session and month cost estimates, idle counter), `build/cloud/jobs/*.json` + `*.log` (the worker's jobs; the log is streamed live by `scripts/cloud.sh run`, [cloud.md](cloud.md)) |
| tests | JUnit XML: `build/junit.xml`, `build/sim/*/*/results.xml` |
| model vs RTL | RTL runs that recorded the model's prediction (`sim/board_ddr3` JSON), model phase sets |
| local CI | `build/ci.log` (`make ci > build/ci.log`): failed make step, pytest summaries |
| metrics | `benchmarks/results/*.json` now, and at every commit that changed them (`git show`) |
| Claude Code actions | `.lab/claude_actions.jsonl`, written by the PostToolUse hook in `.claude/settings.json` (`.claude/hooks/lab_action.py`): tool, path or the first line of a command, secrets-looking tokens masked; never file contents, tool output or web queries |
| commits and ADRs | `git log`, `docs/decisions/*.md` (date, status, stage, committed or not) |

Vivado logs (stage 8, AWS F2) will be parsed by the same build panel once the flow exists.

## Chip 3D tab (stage 7b)

A Three.js model of PULSAR (N × N array, WBUF, ABUF, ACC, post-processing, PBUF, OBUF,
DMA, controller, memory controller, off-chip DRAM, AXI4 / AXI-Lite) driven by the
**cycle-exact model** (`pulsar.lab.chipsim` → `pulsar.perf.cyclesim` with a per-cycle
probe; = RTL to the cycle). Choose the configuration (N = 16 KV260 with the DDR4 model,
N = 8 QMTECH phase A, N = 8 phase B with the exact LiteDRAM model; F2 later), the network
(MNIST, ResNet-18, self-test) and a stream of images (rate, count): image *k* arrives at
*k* / rate, waits while PULSAR is busy, and starts with the DRAM refresh phase of its start
cycle. Pause, step one cycle (or one window), 1 … 10⁶ cycles per second; at high speed the
backend sums `res` cycles per sample (power of two, flow-controlled by credits).

- PEs light up with the systolic skew (PE (r, c) sees row *t* at *t* + r + c); data
  particles follow the model's events (DMA beats per buffer, array rows, weight beats,
  ACC write-back, post-processing, STORE, instruction fetch); the memory controller
  flashes during DRAM refresh; fill bars show the SYNC ring semaphores (tiles loaded and
  not yet taken = the real occupancy of the W / A / O rings) and rows in the array pipeline.
- Charts: array utilization, memory bandwidth, latency of every image with the WCET line
  (bound of the service time; queueing shown separately), first-beat latency of every read
  burst with the worst value of a run of the bound's memory timing.
- **Power: an estimate from activity (ADR-0014), not a temperature** — per block, from the
  same event counts as `pulsar.perf.energy`; the real temperature (XADC on a board, the F2
  sensor) is a placeholder until stage 8.
- Click a block → the Lab tab's die map highlights it: the placed cells of a placement
  snapshot (`SNAPSHOTS=1`), or the routing of the block's named nets in a FASM.
- Without WebGL the 3D view is off; the stream, charts and panels still work.
- Not done (optional item): replay of an RTL VCD through the same view.

Checked by `sw/tests/test_chipsim.py`: the per-sample events summed over a run equal the
cycle model's counters and the golden machine's statistics, and the per-block energy sums
to the ADR-0014 estimate.

## Stage 7c: Evolution, build by layers, virtual bench

Modes of the Chip 3D tab, all from files on disk:

- **Evolution** — a slider over the git history (`pulsar.lab.evolution`). For every
  commit, from its git objects: the blocks present in the RTL, N and the top-level
  parameter defaults, the metrics of its `benchmarks/results`, RTL lines / tests / ADRs,
  and the Yosys xc7 resources of its RTL (synthesised in the background by the server,
  cached in `build/evolution/`; a commit is shown as queued until then). Fmax per commit
  comes from FPGA builds: exact when the build recorded its commit
  (`build_record.json`, written by `scripts/build_qmtech.sh`), otherwise attributed by
  the build time (marked). Moving forward, new blocks grow and the PE array grows in a
  diagonal wave; a new commit appears by itself (`--no-synth` disables the synthesis).
- **Build by layers** — one build as an exploded stack (`pulsar.lab.layers`): synthesis
  (netlist cells per block), placement (every placed cell flies from its block's cluster
  to its site in the placement snapshot), routing (PIPs per tile from the FASM; the
  router's overuse per iteration lights the layer — the log has counts, not places),
  timing (the critical path of `report.json`, its cells located in the snapshot).
  Refreshes every 5 s while the build runs. The nextpnr and FASM grids differ; the
  layers are aligned by the die extent.
- **Virtual bench** (`pulsar.lab.bench`) — oscilloscope over the VCD of an RTL simulation
  (`simlib.run(waves=True)`; the bench test `sim/top/test_top.py::test_bench_waves`, N = 4,
  `PULSAR_BENCH=1`), AXI4 logic analyzer decoding AR / R / AW / W / B at the clock edge
  (first-beat latency per burst), frequency meter (clock measured in the VCD, Fmax of the
  nextpnr reports), wattmeter (the activity **estimate** of the running stream, ADR-0014,
  not a measurement), PASS / FAIL indicators and ▶ buttons that run whitelisted tests in
  the background (`build/bench/<test>.log`, JUnit).
- **Silicon** — stage 7c item 4 (open ASIC flow, sky130): see `docs/asic.md` once run.

## OpenLane monitor

The Lab tab follows every OpenLane run under `asic/*/runs/` (`pulsar.lab.openlane`): the
phase (synthesis → floorplan → place → CTS → route → signoff, from the step names,
never moving back), the running step and how long it has run, the slowest steps with
their peak memory, the key metrics of the latest `state_out.json` as soon as a step
reports them (instances, area, utilization, setup / hold slack, power estimate, DRC, LVS,
antenna), and the progress of the running step: global-placement overflow per Nesterov
iteration, detailed-routing violations per optimisation iteration. The Silicon mode of
Chip 3D lists runs in progress, shows each new step's DEF as it appears, and loads the
GDS layers and metrics by itself when the run finishes.

## Vivado builds (AWS F2)

`scripts/f2_build.sh` writes `build/f2/<config>/build.log` (the HDK's Vivado log),
`build_record.json` and the HDK's reports; the Lab lists such a build next to the FPGA
builds (live while it runs, also when the log is mirrored from the build instance):
Vivado stages with elapsed time and peak memory, the running stage, WNS / TNS / WHS / THS
as placement, physical optimisation and routing report them, routing overlaps per
iteration, the AWS progress messages, utilization (report_utilization) and the worst path
(report_timing_summary) with its PULSAR blocks (`pulsar.lab.parsers.parse_vivado_*`).

## Chip 3D: Live

The "Live" mode shows the development itself on the 3D chip, with almost no text
(`pulsar.lab.live`, files on disk only):

- an edit of a file (Claude Code hook) makes its block flash and draws particles into it;
  a new RTL module grows out of the die; the pop-up says how many lines changed (git diff
  against HEAD, measured for edits seen while the Lab runs);
- a test result sends a wave of light across the die; the blocks of passing tests turn
  green, the block of a failing test red and pulsing (blocks from each test case's file);
- on every change of `rtl/`, a coarse Yosys synthesis (word-level, seconds, one at a time,
  niced, cached) gives each block's cells and size in bits; blocks resize smoothly;
- the timeline at the bottom replays the whole session (idle stretches skipped; ×60 …
  ×36,000), "● сейчас" follows new events; `#chip/live/play` starts the replay at once.

The file → block map is `FILE_BLOCKS` in `pulsar/lab/live.py`; events are kept in
`.lab/live_events.jsonl`.

## Showcase view (stage 7d)

The Lab is laid out to be shown and recorded, on the same data:

- **Design system:** warm palette (cream paper, graphite ink, terracotta accent) with a dark
  theme of the same family; series colours checked for colour-vision deficiency; serif
  headings (Source Serif 4), Inter for text, JetBrains Mono for data. `make lab-vendor`
  stores Three.js and the fonts locally (the system's fonts are used when present).
- **Engineer mode** (button «Инженер», `?eng=1` / `?eng=0` for one page): file paths, run IDs,
  commit hashes, VCD names, logs, jobs and long technical captions appear only there. The
  honesty marks stay in both modes as (i) badges with the full wording on hover: estimate,
  simulation, prediction.
- **Chip 3D** as a product render: a package with gold leads on a board, a silicon die, PBR
  materials, soft shadows and a studio environment, eased camera with a slow drift when
  idle, glowing data-flow particles; block names on hover only.
- **Silicon deep zoom** (button «Глубокий зум» in «Кремний», `pulsar.lab.silicon_tiles`,
  `static/silicon2d.js`): the final GDS as map tiles rendered from the geometry at every zoom
  level (no pixelation, from the whole die to single cells and wires), layer legend with
  filters, exploded layers, scale bar. The first open of a large run preprocesses the GDS
  layer by layer into `build/silicon/` (top4: about half a minute).
- **Presentation** (button «Презентация», `?present=1`): fullscreen, hidden cursor, an
  automatic tour Evolution → build by layers → MNIST stream → virtual bench → silicon
  fly-through → a closing slide of key numbers, each labelled measured / simulated /
  prediction (`showcase` section: `benchmarks/results/jitter.json`, the cached F2 bounds,
  OpenLane DRC / LVS). Keys: Esc leaves, → / ← step, space pauses.

## Two languages, the Project tab and the presentation (stages 7e, 7f)

- **RU / EN everywhere:** the switch in the header (remembered; `?lang=en` / `?lang=ru` in a
  link). Every string goes through `t()` (`static/i18n.js`, dictionaries in
  `static/i18n/{lab,chip,project,present}.js`); numbers, dates and units follow the language.
  The server keeps its fields as they were and adds language-neutral keys where text came
  from it (XSIM `phase_key`, OpenLane `metric_ids`, showcase `key`s).
- **Project** tab (`static/project.js`): key numbers with their kind (measurement /
  simulation / RTL simulation / model prediction / estimate / timing analysis / OpenLane
  sign-off), stages 0 → 8, an interactive block diagram (click a block; "Open in 3D"), the
  six verification levels, and the path code → FPGA → cloud → silicon. All numbers are read
  from the Lab's sections.
- **Presentation** (`static/present.js`): a 24-slide pitch — problem, idea, architecture,
  determinism, evidence, results, path, three live demos (MNIST through the 3D chip, the
  chip's evolution, a fly through the silicon), a straight comparison, and the vision block
  (where PULSAR is, next steps on hardware, positioning, why now, how it compares with other
  approaches, number formats, the roadmap, our own silicon). Modes: live talk (← →, N notes,
  A autoplay), auto tour for video, a presenter window (`?present=notes`, follows the main
  window), and PDF (`?present=print`, or `make lab-pdf` for both languages into `build/`).
  Plans, market context and illustrations are labelled as such; the comparison slides carry
  their sources in the speaker notes.
- **Investor deck** (stage 17, `static/investor.js`, menu item «Для инвесторов» / "Investor
  deck", or `?present=manual&deck=investor`): 13 slides on the same runtime, each built on a
  picture with two or three lines of text; the rest is in the speaker notes. Cover with the 3D
  chip, the two ResNet-18 histograms side by side (drawn from the Lab state: DDR4 against the
  on-chip memory), the problem (a sketch of one late frame), the stack left to right with the
  on-chip data path, compression, two slides of AWS console screenshots (`docs/img/aws/`,
  prepared by `scripts/aws_shots.py`), a terminal with the raw lines of the s3 session log,
  the Lab, an honest comparison, limitations, roadmap, team and ask. The figures are written
  in `static/i18n/investor.js`, each slide's notes name the source file, and
  `sw/tests/test_lab_investor.py` recomputes them from `benchmarks/results` and
  `docs/evidence`, checks the terminal lines against `session.log.gz` and the wording against
  a list of banned words. The Lab pictures `lab_f2hw`, `lab_f2det_mnist`, `lab_chip3d`
  (`.{ru,en}.png`) come from `make lab-shot`. PDF: `make lab-pdf-investor` →
  `build/pulsar_investor_{ru,en}.pdf`.

## Weight formats (stages 9 and 10)

The Lab tab has a **Weight formats** section fed by `benchmarks/results/wfmt.json`
(`benchmarks/wfmt_eval.py`, [weight-formats.md](weight-formats.md)):
- one card per model, one row per format (INT8, INT4, INT3, INT2, codebooks, ternary, the
  automatic choices): accuracy or agreement with INT8, weight bytes, predicted cycles;
- where GPTQ was measured (stage 10) the accuracy has two columns, **rounding** and
  **GPTQ**, in the same row: bytes and cycles are the same for both. The automatic
  choices made with GPTQ are rows of their own, marked "· GPTQ";
- a strip with the bits per weight of every layer; the tooltip names the layer and format;
- the Yosys estimate of the decoder's logic cost.

Every number carries its kind in the card's note: measured in simulation, predicted by
the model, or a Yosys estimate.

## Language model (stage 11)

The **Language model** section is fed by `benchmarks/results/llm_SmolLM2-*.json`,
`llm_capacity.json` and `llm_cycles_*.json` ([llm.md](llm.md)). The card header carries
"software only, no hardware": the rows are the integer reference, not RTL.
- the main table: weights, activation formats, bits per weight, perplexity on the
  WikiText-2 test split, the ratio to the float model, ARC-Easy;
- which activations need more than 8 bits, and where the 4-bit weights break: perplexity
  on held-out training text (the note says these variants were not measured on the test
  split);
- sensitivity by layer kind;
- two cards marked **estimate**: how many F2 FPGAs a model needs for "everything in SRAM",
  and the cycles per token of the linear layers from the cycle model.

## Hardware: AWS F2 (stage 13)

The **Hardware: AWS F2** section is fed by `benchmarks/results/f2_hw.json`
(`benchmarks/f2_hw.py`, `make f2-hw`; [f2-bringup.md](f2-bringup.md), step 6). It is the
only section with numbers from a real device; its cards carry the chip "measured on AWS F2
(VU47P)".
- networks on the card: runs, wrong outputs, cycles (min / median / max), next to the
  model's set over stall phases, the share of runs inside it, the set of the model before
  the session, the XSIM run and the bound;
- DDR4 memory: every timing parameter as assumed before the session and as measured;
- repeatability: how often a one-burst program gives its most frequent cycle count, the
  worst run, and the 32-minute stability run.

The legend says which columns are measured and which are model output. Without the result
file the section says that there are no hardware measurements yet.

### Determinism on hardware (stages 14 and 15)

Below it, the block **Determinism on hardware** is fed by `benchmarks/results/f2_det.json`
(`benchmarks/f2_det.py`, `make f2-det`; [f2-bringup.md](f2-bringup.md), step 8): the same
network on one bitstream, from the memory on the chip (SRAM-only) and through the DDR4.
- the verdict: how many runs from the on-chip memory, and whether every series gave one
  cycle count equal to the model;
- two histograms on one cycle axis (one bar = 10 cycles): MNIST through the DDR4 and MNIST
  from the on-chip memory; the bars show the count and the share under the pointer;
- a table of every series: memory, weights (INT8 / AF4), compiler layout, runs, wrong
  outputs, the number of different cycle counts, and the model's number or range.

Everything in the block is measured on AWS F2 (VU47P), except the "model" column.

Since stage 15 the block is shown once per session, the latest first: ResNet-18 (AF4) from
16 MiB of on-chip memory (`benchmarks/results/f2_det16.json`, `make f2-det16`), then MNIST of
stage 14. For ResNet-18 the two memories are about 100,000 cycles apart while the DDR4 runs
spread over 3,500, so each histogram is drawn from the fastest run of its own series (one bar
= 50 cycles); the legends give the absolute cycle counts and the time of a run in ms.
