# Stage 12 progress note (2026-12-11)

Working note for continuing after a context reset. The source of truth for numbers is
`benchmarks/results/*.json` / `*.md`; this file summarizes them and says what is left.

## State right now

- Everything is committed and pushed: `f8ee37a..4975c86` on `main` (commits 12a–12h).
  This note is the only later commit.
- **Nothing is running.** No worker (`scripts/cloud.sh status`: `worker: none`), no
  background chains on the laptop.
- Data volume `vol-058add9f4ee8bbcc9`, 80 GB gp3, us-east-1a (≈ $6.4/month). It holds the
  caches below.
- Month spend (ledger) ≈ $42.29 of the $500 fuse; stage 12 ≈ $18.1 (see "Cost").

## Task of stage 12 (owner's words, condensed)

0. Full `make ci` on the worker after stage 11. — **done**
1. Compiler: row scale not clipped by default for LLMs; clipped / not clipped chosen on
   held-out data for CNNs; re-measure stage-10 ResNet-18 on Imagenette **and** Imagewoof;
   fix every "INT4 without loss" wording (docs, Lab, README). — **done**
2. RTL decoder v2 (`rtl/wdec/`): 4-bit integer multiplier per tile instead of the shift, a
   zero point; both as parameters; old shift mode stays; `W_PACK = 0` byte-identical; fixed
   latency; WCET recomputed and confirmed by RTL runs; model = RTL; Yosys cost N = 16 / 32.
   — **done**
3. LLM (SmolLM2-135M, 360M) with the new format in the integer reference; goal ≈ 1.2× of
   float at 4 bits on 135M; CNN tables with the new format. — **done** (goal met only at
   4.5 stored bits, see below)
- Owner's mid-stage request: `cloud.sh` must try zones 1a/1b/1c/1d/1f and families
  c7a/c7i/m7a of the same size before giving up. — **done** (needs IAM v4, see "Left")
- Constraints: $50 per step, $500/month, spot by default (the owner allowed on-demand
  c7a.8xlarge for the last ResNet / LLM steps on 2026-12-11), F2 not touched, Lab RU/EN,
  commits in pieces, push; final report with tables, failures, risks, cost, next step,
  «Объясни Глебу».

## What was built

- **Format AF4 / AF3** (ADR-0027): ISA `w_fmt = 7`, `w_shift[2]` = 3-bit codes,
  `w_shift[1:0]` = which byte of the lane word. Weight = `(code − z[c]) · m[c]` mod 2⁸,
  m, z 4 bits per output channel and group of G tiles. Side bytes in PBUF row `p_addr + 3`
  (4 groups per row), parameter set `[P0 P1 P2 S_last S_0 …]`.
  - Software: `sw/pulsar/wfmt/formats.py`, `wfmt/affine.py` (quantizer, GPTQ, layout),
    `wfmt/quant.py` (`quantize_affine`, `quantize_layer(aff_group, zp, row_clip)`),
    `compiler/backend.py`, `compiler/layers.py` (`_Affine`), `golden/machine.py`
    (`fmt_ok`), `config.py` (`w_aff`, `w_zp`).
  - RTL: `rtl/wdec/pulsar_wcodebook.sv` (side register, 5×4 product), `pulsar_wdec.sv`,
    `rtl/ctrl/pulsar_compute.sv`, `rtl/top/pulsar_top.sv`; params `W_AFF`, `W_ZP`.
  - Reset audit allowlist updated; lint of all decoder variants in `make lint`.
- **Compiler**: `llm.build.quantize(row_clip=False)` default; LLM `AF4`/`AF3` formats;
  CNN row-scale choice in `benchmarks/wfmt_imagenette.py` and `wfmt_eval.py`.
- **Benchmarks**: `benchmarks/llm_v2.py` (`make bench-llm-v2`), Imagewoof column in
  `wfmt_imagenette.py` (with checkpoints, see "Caches"), report sections in `wfmt_eval.py`
  and `llm_report.py`.
- **cloud.sh**: spot over zones × families per size, volume move by snapshot,
  `init.sh` `ATTACH_MIN` and `VOL=any`; tests `sw/tests/test_cloud.py` (fake aws).
- **IAM policy v4** prepared in `fpga/aws_f2/iam/pulsar-f2-builder.json` (c7i.8/16xl,
  m7a.4/8/16xl, snapshots of `project=pulsar` resources). **Not applied** (owner applies).
- Docs: ADR-0027 (new), amendments in ADR-0023, ADR-0025, ADR-0026; `docs/weight-formats*`,
  `docs/llm*`, `docs/cloud*`, `docs/isa.md`, README roadmap row 12 (REPORT moved to 13).
- Lab: decoder-v2 labels, Imagewoof columns, v1/v2 logic cost, LLM v2 tables (RU/EN),
  checked in the browser (no untranslated keys, no horizontal scroll).

## All numbers (measured unless marked)

### CI
- Stage-11 tree on the worker: 266 sw tests, RTL 32 passed / 9 skipped, random-init 5/5.
- Final stage-12 tree: 292 sw tests, RTL 32 passed / 9 skipped, random-init 5/5, lint,
  fmt, SPDX, reset audit green. (Docs and one Lab test changed after it; those tests pass
  locally.)
- v2 RTL builds N8 (`W_AFF`) and N16 (`W_AFF` + `W_ZP`): all tests pass, incl.
  `wfmt_layers` (random side bytes, extremes) and `network_wfmt` (AF4, AF3, mixed, GPTQ
  cycles = rounding cycles). N4-wp stays decoder v1.
- `W_PACK = 0` (N16, N32) and v1 images byte-identical to stage 11 (three networks + a
  mixed packed network, sha256 compared).

### RTL latency (MNIST, 300 runs each, KV260 DDR model; all runs ≤ bound)
| weights | cycles min–max | ideal | bound |
|---|---:|---:|---:|
| AF4 + GPTQ | 24,128 – 24,408 | 23,984 | 27,662 |
| AF3 + GPTQ | 25,096 – 25,381 | 24,961 | 28,889 |
| (stage 10) INT4 + GPTQ | 23,702 – 24,033 | 23,558 | 27,504 |
| (stage 10) CB4 | 24,128 – 24,372 | 23,984 | 27,643 |

Real ResNet-18 layers on RTL (`make rtl-gptq`), RTL = model: AF4 `layer2.1/conv1`
465,706 cycles (bound 473,049); AF3 `layer3.0/conv1` 237,582 (bound 240,892); the five
stage-10 layers unchanged (e.g. INT4 `layer1.0/conv1` 463,088 / 467,243).

### Yosys (xcup, estimates)
| N | decoder | LUT | FF | DSP |
|---:|---|---:|---:|---:|
| 16 | none | 27,325 | 25,654 | 323 |
| 16 | v1 | 29,374 | 26,203 | 323 |
| 16 | v2 multiplier | 30,042 | 26,269 | 323 |
| 16 | v2 multiplier + zero point | 30,161 | 26,333 | 323 |
| 32 | none | 83,736 | 85,068 | 1155 |
| 32 | v1 | 87,837 | 86,002 | 1155 |
| 32 | v2 multiplier | 89,063 | 86,132 | 1155 |
| 32 | v2 multiplier + zero point | 89,357 | 86,260 | 1155 |

v2 (mult + zp) over v1: +787 LUT / +130 FF at N = 16, +1,520 LUT / +258 FF at N = 32.

### MNIST (10,000 test images, INT8 98.20 %)
AF4 98.13 % (rounding) / 98.15 % (GPTQ); AF3 98.13 % / 98.19 %; INT4 98.31 % / 98.18 %;
INT3 97.95 % / 98.07 %. Row scale "not clipped" chosen for INT4 / INT3 with rounding only.

### ResNet-18 (val: Imagenette 3,925 / Imagewoof 3,929)
fp32 77.99 % / 76.05 %; ORT INT8 78.85 % / 76.66 %; PULSAR INT8 78.80 % / 76.89 %.
GPTQ rows, points against INT8 (Imagenette / Imagewoof), bytes of INT8:
| weights | bytes | Imagenette | Imagewoof |
|---|---:|---:|---:|
| INT4 (v1, row scale not clipped, local bias) | 50.0 % | +1.32 | −4.43 |
| CB4 | 50.2 % | +1.25 | −7.99 |
| AF4 (G = 8) | 50.9 % | +0.08 | −0.97 |
| AF4 G1 | 56.3 % | +0.66 | −0.71 |
| INT3 | 37.5 % | −0.59 | −11.33 |
| CB3 | 37.7 % | +0.20 | −4.28 |
| AF3 (G = 8) | 38.4 % | −0.51 | −2.93 |
| INT2 | 25.0 % | −18.55 | −70.17 |
| CB2 | 25.2 % | −14.34 | −46.47 |
| AUTO loss ≤ 1 pp + GPTQ | 25.6 % | −2.04 | −37.95 |
| AUTO ≤ 60 % + GPTQ | 59.8 % | +1.43 | −1.71 |
| AUTO ≤ 40 % + GPTQ | 38.0 % | +1.96 | −7.92 |

Absolute: INT4+GPTQ 80.13 / 72.46; AF4+GPTQ 78.88 / 75.92; AF4 G1+GPTQ 79.46 / 76.18;
AF3+GPTQ 78.29 / 73.96. Row scale chosen: INT4 not clipped (both methods), others clipped.
Bias: GPTQ INT4 local (stage 10 had sequential).

### LLM, integer reference (WikiText-2 test, 589 windows of 512; ARC-Easy 2,376)
SmolLM2-135M (float 20.81 / 64.4 %), held-out float 16.32:
| weights | bits | held | test | vs float | ARC |
|---|---:|---:|---:|---:|---:|
| W8 | 8 | 17.90 | 23.17 | 1.11× | 62.0 % |
| W4 v1, row clipped (stage 9) | 4 | 35.10 | 42.56 | 2.04× | 44.7 % |
| W4 v1 | 4 | 27.95 | 33.90 | 1.63× | 52.3 % |
| AF4 G=8 | 4.06 | 23.07 | 29.52 | 1.42× | 55.3 % |
| AF4 G=2 | 4.25 | 20.45 | 26.01 | 1.25× | 57.5 % |
| **AF4 G=1 (chosen on held-out)** | 4.50 | 19.92 | 25.44 | **1.22×** | 59.2 % |
| AF4 G=8 no zp | 4.06 | 28.41 | 34.72 | 1.67× | 51.8 % |
| AF4 G=1 no zp | 4.50 | 20.43 | 26.38 | 1.27× | 59.0 % |
| AF4 G=8 table INT8 | 4.89 | 20.77 | 26.77 | 1.29× | 58.9 % |
| AF4 G=1 table INT8 | 5.24 | 18.87 | 24.46 | 1.18× | 61.0 % |
| AF4 G=2 alpha 0.75 | 4.25 | 23.61 | 29.91 | 1.44× | 56.6 % |
| AF4 G=2 all act INT8 | 4.25 | 25.51 | 32.81 | 1.58× | 52.3 % |
| AF4 G=1 alpha 0.75 | 4.50 | 22.00 | 28.17 | 1.35× | 56.6 % |
| AF4 G=1 norm outputs INT16 | 4.50 | 19.51 | 25.00 | 1.20× | 58.7 % |
| AF4 G=1 all act wide (weights only) | 4.50 | 18.99 | 24.39 | 1.17× | 60.5 % |
| AF3 G=2 | 3.25 | 33.62 | 41.15 | 1.98× | 47.7 % |
| AF3 G=1 | 3.50 | 28.31 | 34.43 | 1.65× | 49.7 % |

SmolLM2-360M (float 15.29 / 70.4 %): W8 17.07 (1.12×, 69.4 %); W4 v1 23.20 (1.52×,
60.5 %); AF4 G=8 19.94 (1.30×, 63.2 %); **AF4 G=1 18.28 (1.20×, 67.5 %)**; AF4 G=1 table
INT8 (4.96 bits) 17.94 (1.17×, 68.8 %); AF3 G=1 22.31 (1.46×, 61.4 %).

Goal "≈ 1.2× at 4 bits on 135M": met at 4.5 stored bits (G = 1), not at 4.06 (1.42×).

### Cost
- Stage 12 workers: 14 launches, 15.0 h, ≈ $18.1 (ledger): spot 16xl 7.0 h $6.5, spot 8xl
  1.4 h $0.8, spot 4xl $0.07, on-demand 8xl 6.4 h $10.6 (above the $5–7 I estimated:
  two 2-hour cut-offs, LLM slower on 32 cores, the final CI on that worker).
- Eight spot interruptions on 2026-12-10/11 in us-east-1a (c7a); ≈ 3.5 h of compute lost
  (≈ $3.3), most of it one ResNet run of 2 h 10 min before checkpoints existed.
- My own idle time: ≈ 15 min (a `pgrep -f` waiter matching itself), ≈ 4 min (same earlier),
  ≈ 10 min (worker disk full of old caches).

## Left / open

1. **Owner**: apply IAM policy v4 (`fpga/aws_f2/iam/pulsar-f2-builder.json`). Until then
   cloud.sh skips c7i.8/16xl and m7a, and volume moves fail cleanly (worker terminated, old
   volume kept).
2. After v4: one live test of a volume move (e.g. `PULSAR_CLOUD_ZONES="us-east-1b"`
   `scripts/cloud.sh up`), then `cloud.sh down`. Note: after a move `AZ`/`VOL_ID` in
   `build/cloud/state.env` change.
3. Next-step options I proposed: INT16 norm outputs (135M 1.22× → 1.20×) or
   quantization-aware fine-tuning to reach ≈ 1.2× at G = 8.
4. Stage 12 report was delivered in chat (2026-12-11). Nothing else owed for stage 12.

## Caches (on the data volume, worker path `~/pulsar/build/…`)

- `wfmt_cache/full/`: `networks.pkl` (all ResNet nets after every choice), `built/*.pkl`
  (per format and method), `autos-*.pkl`, `pred_val/`, `pred_woof/`, `pred_held/` (per
  network `.npy`). A rerun of `make bench-imagenette` reuses them; delete the dir to
  measure from scratch (needed after any quantizer change). `wfmt_cache/quick/` same for
  `--quick`.
- `llm/SmolLM2-135M-v2/`, `llm/SmolLM2-360M-v2/`: built integer models (`*.pkl`),
  `calib.pkl`, `evals/{held,test,arc}-*.json`. Same rule: delete after changing the code.
- `llm/hf/`: downloaded models and datasets. `datasets/`: Imagenette, Imagewoof, the
  ResNet INT8 model.
- Stage-11 LLM caches (`llm/SmolLM2-135M`, `*-grid`) and old sim builds were deleted on
  2026-12-10 (disk was full); they are rebuilt on demand.
- Local laptop: `build/cloud/` (state, ledger, job logs), `build/sim/top-latency-wfmt-*`
  (pulled latency JSONs).

## How the long runs were driven (scratchpad scripts may be gone)

Chain with retries on spot interruptions (one step at a time, results pulled after each):

```bash
step() {  # name, make args...
  local name=$1; shift
  for i in $(seq 20); do
    scripts/cloud.sh allow-my-ip > /dev/null 2>&1
    scripts/cloud.sh --size 16xl run make "$@" > $L/$name.log 2>&1; rc=$?
    git checkout -q benchmarks/results/efficiency.json benchmarks/results/efficiency.md
    [ $rc = 0 ] && return 0
    grep -q "has no exit code\|Nothing was started\|worker setup failed\|Connection timed out" $L/$name.log || return 1
    sleep 240
  done; return 1; }
```

Lessons: never `pkill -f` / `pgrep -f` with a pattern that also appears in your own
command line; `make bench` on the worker overwrites `benchmarks/results/efficiency.*`
(restore with git checkout); SSH times out when the laptop's IP changes
(`cloud.sh allow-my-ip`).
