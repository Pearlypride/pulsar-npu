# First run of PULSAR on AWS EC2 F2

**English** · [Русский](f2-bringup.ru.md)

Stage 8, part B: from the sources to measured latency on an F2 instance.
- Design and assumptions: [ADR-0021](decisions/0021-aws-f2-port.md).
- Part A, all done locally with no AWS:
  - the CL;
  - the simulation of the whole CL (MNIST and ResNet-18: output exact, cycles equal to the
    cycle model);
  - the host software;
  - the build scripts.

**Every step marked PAID starts AWS charges. Before each one: say what is launched and what
it costs, and wait for the go-ahead.** Prices are on-demand list prices in us-east-1 as
known when this was written. Check the [EC2 pricing page](https://aws.amazon.com/ec2/pricing/on-demand/)
or the AWS Pricing Calculator before each step; they are estimates, not quotes.

## Estimated cost of the first pass

| step | what | estimate |
|---|---|---|
| 1 | AWS Budgets alerts | $0 (budgets without actions are free) |
| 2 | build instance (FPGA Developer AMI, 8 vCPU / 64 GiB, e.g. r6i.2xlarge ≈ $0.50/h): synthesis-only build ≈ 1 h, full build ≈ 2–4 h (estimate: AWS quotes 30–90 min for its examples; PULSAR is larger) | $1.5 – $3 per configuration |
| 2 | EBS for the instance (≈ 150 GB gp3 ≈ $0.08/GB-month) while it exists | ≈ $0.4 per day |
| 3 | optional: HDK XSIM simulation with the real `sh_ddr` on the same instance (≈ 1–2 h) | $0.5 – $1 |
| 4 | S3 for the DCP tarball and AFI logs (≈ 0.1–0.5 GB) | cents per month |
| 4 | `create-fpga-image` | no separate charge in the AWS docs (S3 only); verify |
| 5 | f2.6xlarge (24 vCPU: the requested quota), ≈ $1.98/h: AFI load, probe, runs, calibration ≈ 1–2 h, then **stop** | $2 – $4 |
| | **total for n16** | **≈ $5 – $10** (n32 adds a build, ≈ $2 – $3) |

## 0. Local checks (part A, free)

```bash
make ci                                   # includes sim/aws_f2: lock-step path, whole CL (MNIST)
RESNET18_F2=1 pytest -q sim/aws_f2/test_cl.py::test_cl_resnet18     # ~40 min
pulsar-f2 --model run mnist --image 7     # host software against the card model
pulsar-f2 bounds resnet18                 # ideal / sampled set / bound on F2
```

## 1. IAM user and budget alerts (free; needs the go-ahead: it creates account configuration)

The work runs as a dedicated IAM user `pulsar-f2` with the managed policy
[`fpga/aws_f2/iam/pulsar-f2-builder.json`](../fpga/aws_f2/iam/pulsar-f2-builder.json). It
allows, in us-east-1 only:
- launching instances only with the tag `project=pulsar`, only of the listed types
  (`r6i.2xlarge`, `r6i.4xlarge`; since stage 8d also `c7a.4xlarge` / `c7i.4xlarge` for the
  cloud worker, [cloud.md](cloud.md); since stage 13 `f2.6xlarge`, the one FPGA instance the 24-vCPU quota allows), only from
  Amazon, Marketplace or Canonical (Ubuntu) images, with volumes of at most 300 GB;
- (stage 8d) spot requests, a tagged data volume created and attached, `pulsar-*`
  CloudWatch alarms, spot price lookups;
- starting, stopping and terminating only instances tagged `project=pulsar`;
- a tagged security group and key pair;
- S3 only in buckets `pulsar-f2-*`, AFI creation;
- budgets only named `pulsar-*`, price and quota lookups.

There is no IAM, no billing and no access to anything else. Create it with an
administrator's session (CloudShell):

```bash
aws iam create-policy --policy-name pulsar-f2-builder --policy-document file://pulsar-f2-builder.json
aws iam create-user --user-name pulsar-f2
aws iam attach-user-policy --user-name pulsar-f2 \
  --policy-arn "arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):policy/pulsar-f2-builder"
```

Then create an access key for `pulsar-f2` in the console and, locally,
`aws configure --profile pulsar` (region `us-east-1`). Never paste keys into chat or files.
The FPGA Developer AMI is a free Marketplace product: subscribe to it once in the console
(it accepts the listing's terms).

Budgets: three monthly budgets at $50 / $200 / $500, e-mail at 80 % actual and 100 %
forecast. The address is an argument and is not stored in the repository:

```bash
scripts/aws_budgets.sh <alert e-mail>        # profile "pulsar" by default
```

If `create-budget` is denied although the policy allows it, the root user has to turn on
"IAM user and role access to Billing information" (Account settings).

## 2. Build instance (PAID: $0.504/h while running, disk ≈ $0.42/day while it exists)

`scripts/f2_instance.sh` drives it, as the IAM user of step 1:
- `launch`: key pair, a security group with SSH from the current address only, an
  r6i.2xlarge (8 vCPU, 64 GiB) from the FPGA Developer AMI 1.19.3 (Rocky 8.10, Vivado
  2025.2), root volume 150 GB gp3, everything tagged `project=pulsar`;
- `stop` / `start` / `terminate`, `status`, `ssh`;
- `push <config>` / `pull <config>` / `mirror <config>`: the prepared CL directory to the
  instance, logs and reports back (the Lab reads `build/f2/<config>/`).

The CL directory and the XSIM trace are prepared locally (Python, the HDK clone for its
template scripts); the instance only runs Vivado:

```bash
HDK_DIR=~/tools/aws-fpga-f2/hdk scripts/f2_xsim.sh prepare n16    # CL_DIR, test bench, trace
scripts/f2_instance.sh launch
scripts/f2_instance.sh ssh 'git clone -b f2 https://github.com/aws/aws-fpga ~/aws-fpga && cd ~/aws-fpga && git checkout v2.4.0'
scripts/f2_instance.sh push n16
scripts/f2_instance.sh mirror n16 &                               # the Lab follows live
```

## 3. HDK simulation with the real DDR4 controller (PAID: same instance)

Our Verilator simulation replaces `sh_ddr` with a model (it is encrypted). The HDK's XSIM
test bench runs the encrypted controller with the 64 GB RDIMM model. The SystemVerilog test
[`test_pulsar_trace.sv`](../fpga/aws_f2/verif/tests/test_pulsar_trace.sv) replays a host
trace (`pulsar.f2.xsim`: what `session.py` does on F2, flattened) through the shell BFM:
registers, PCIS writes with strobes, the selftest network and one MNIST image, outputs
compared with the golden model, PULSAR's counters printed. The same trace is replayed on the
RTL under Verilator in CI (`cl_xsim_trace`), so a failure under XSIM points at the real
controller, not at the trace.

```bash
scripts/f2_instance.sh ssh 'cd ~/aws-fpga && source hdk_setup.sh && cd ~/pulsar && scripts/f2_xsim.sh run n16'
scripts/f2_instance.sh pull n16 && scripts/f2_xsim.sh check n16   # errors, cycles vs bound
```

The cycles measured here are the first data on A2–A8 (ADR-0021) from the real controller
(in simulation, with the vendor's DIMM model).

## 3b. Build the DCP (PAID: same instance)

```bash
scripts/f2_instance.sh ssh 'cd ~/aws-fpga && source hdk_setup.sh && cd ~/pulsar && scripts/f2_build.sh n16 --no-prepare --flow SynthCL'
scripts/f2_instance.sh ssh 'cd ~/aws-fpga && source hdk_setup.sh && cd ~/pulsar && scripts/f2_build.sh n16 --no-prepare'
```

`scripts/f2_build.sh` (with `--prepare-only` locally) creates the CL directory the HDK
expects in `build/f2/n16/cl_pulsar`: all sources flat, `cl_pulsar_defines.vh` from
`pulsar.f2.spec`, the template's build scripts, our synthesis script and floorplan. It then
runs `aws_build_dcp_from_cl.py --mode small_shell` (default clock recipes: `clk_main_a0` is 250 MHz
under all of them, and an explicit recipe needs the AWS_CLK_GEN IP); the Vivado log is
`build/f2/n16/build.log`. `--dsp on|off` decides whether the PE multiply-adds go to DSP
slices (Vivado `use_dsp`); the default comes from the spec: off for n16 (its timing closed
with LUT multipliers), on for n32 (ADR-0021). The Lab's Vivado view shows the stages with their time and peak
memory, WNS / WHS as placement and routing report them, routing overlaps per iteration,
utilization and the critical path (mapped to PULSAR blocks).

The post-route WNS must be ≥ 0 at 250 MHz; if it is negative, the fallbacks are in ADR-0021
(consequences). **Stop the instance** whenever it is idle; terminate it (volumes go with it)
once the tarball is in S3.

## 4. Create the AFI (PAID: S3 cents)

```bash
scripts/f2_afi.sh build/f2/n16/cl_pulsar/build/checkpoints/<tag>.Developer_CL.tar <bucket> us-east-1
aws ec2 describe-fpga-images --fpga-image-ids <afi-id>        # wait for "available"
```

## 5. Run on F2 (PAID: f2.6xlarge ≈ $1.98/h; terminated right after the session)

`scripts/f2_run.sh` does the whole session from the laptop. The instance powers itself off
at a deadline set at launch, and a power-off terminates it, so nothing keeps running if the
laptop or the network fails.

```bash
scripts/f2_run.sh up --minutes 120      # PAID from here: launch, wait for SSH
scripts/f2_run.sh setup                 # AWS FPGA tools, Python, this repository's host software
scripts/f2_run.sh f2 afi-load agfi-0004fac1139abe576
scripts/f2_run.sh f2 probe              # magic, N, DDR4 calibrated, CL clock against the host clock
scripts/f2_run.sh f2 run selftest
scripts/f2_run.sh f2 run mnist --image 7
scripts/f2_run.sh f2 bench mnist --runs 1000 --out build/f2/hw/s1/bench_mnist.json
scripts/f2_run.sh f2 soak mnist --minutes 32 --out build/f2/hw/s1/soak_mnist.json
scripts/f2_run.sh f2 micro --out build/f2/hw/s1/micro.json
scripts/f2_run.sh pull                  # build/f2/hw/ of the instance -> build/f2/hw/
scripts/f2_run.sh down                  # terminate, cost of the session
```

`status` shows the minutes left and the cost so far, `extend <minutes>` moves the deadline,
`spent` adds up all F2 sessions against the limit (`PULSAR_F2_LIMIT`, $30 by default; `up`
refuses to launch above it).

**Evidence of a session (stage 15).** `up --session <name>` names the session (default: the
launch time), and `f2_run.sh` records what ran where without being asked: after every
`f2 afi-load`, at `pull` and at `down`. In `build/f2/hw/<session>/evidence/`:

| file | what | from |
|---|---|---|
| `instance.jsonl` | instance id, type, zone, AMI, kernel, time; one line per collection | the instance's own metadata service |
| `fpga-describe-local-image.<when>.txt` | the loaded AFI, shell version, PCI ids, metrics | the card (`fpga-describe-local-image -S 0 -H -M`) |
| `lspci.txt` | the FPGA's PCI functions | the instance |
| `launch.json` | launch time and state of the instance | EC2 (`describe-instances`) |
| `afi.<agfi>.json` | the AFI: ids, shell version, creation time (no account id) | EC2 (`describe-fpga-images`) |
| `repo.txt` | commit of this repository and modified files at the time | the laptop |
| `termination.json` | boot and termination time, minutes, price, cost | the ledger, at `down` |

`pull` makes `build/f2/hw/<session>/SHA256SUMS` on the instance (every raw result, log and
evidence file) before the copy and checks it on the laptop after. `benchmarks/f2_det.py
pack` stores such a session byte for byte (gzip), so the hashes still describe the files
in the repository. `termination.json` is written after the instance is gone and is not in
the list.

`sudo` is needed because the BARs are the device's sysfs `resource*` files (root only). A
udev rule giving a group read / write on them works too.

Exit code of `run`:
- 0: output bit-exact, cycles inside the sampled set, at or below the bound;
- 1: wrong output or above the bound;
- 2: outside the sampled set (see step 6: on the card this happens for a share of the runs).

## 6. Calibrate the DDR4 model

Done once, in the first session (stage 13, 2026-12-11). The method, so that it can be
repeated after a new AFI or a new shell:

```bash
F="scripts/f2_run.sh f2"; O=build/f2/hw/s1
$F probe --seconds 20                                   # CL clock against the instance's clock
$F micro --out $O/micro.json                            # set 1: single bursts, strides, bandwidth
$F micro --set 2 --runs 1000 --rounds 100 --out $O/micro2.json
$F micro --set 3 --rounds 200 --out $O/micro3.json
$F micro --only end,load1,store1 --runs 200000 --rounds 0 --cycles-only --out $O/micro_tails.json
$F micro --only end,load1,store1,stride17 --runs 10 --rounds 0 --cycles-only \
   --gaps 0,0.0001,0.001,0.01,0.1 --gap-runs 300 --out $O/micro_gaps.json
$F prefix selftest --runs 400 --reload --out $O/prefix_selftest.json
scripts/f2_run.sh pull && scripts/f2_run.sh down
.venv/bin/python benchmarks/f2_hw.py pack build/f2/hw/s1   # raw results -> benchmarks/results/f2_hw/s1/
make f2-hw                                              # the fit and the comparison (cloud worker)
```

- **Train / held-out.** The DDR4 parameters are fitted on micro programs only
  (`pulsar.f2.calib`): latency, row miss and write response on the most frequent cycle count
  of the short programs, the stall from the tail of 200,000 runs of a one-burst program.
  The networks are never fitted: they are the check.
- **What a run can and cannot match.** Outputs and the counters that do not depend on
  memory timing are equal to the model in every run. The cycle count is not reproducible
  on the card: the memory stall is not tied to START, and the crossing between the CL clock
  and the DDR4 controller's clock moves a burst by a cycle. The model gives a set of counts
  over stall phases and a bound.
- **`micro --set 4`, `--set 5` and `prefix`** are diagnostics: they locate which instruction
  of a network leaves the model. They are not part of the fit.
- **Exit code 2 of `run`** (outside the sampled set) no longer means "calibrate": the set is
  a sample of phases, and the model does not yet describe reads behind writes (ADR-0021). Code
  1 (wrong output or above the bound) keeps its meaning.

Result of the first session: [benchmarks/results/f2_hw.md](../benchmarks/results/f2_hw.md)
(every number there is measured on AWS F2 (VU47P), or labelled model / assumed / XSIM);
the decisions are in ADR-0021, "Part B, step 5".

## 7. The AFI of stage 14: weight decoder v2, on-chip memory, port probes

Built and run in stage 14 (ADR-0028). Configuration `n16v2` (`pulsar.f2.spec`): N = 16, the
weight decoder of ADR-0027 (`W_PACK`, `W_AFF`, `W_ZP`), 1 MiB of UltraRAM behind the same
path as the DDR4, and 16 measurement registers per memory port. AFI
`agfi-09c0233d5eaca2723` (`afi-00f8feca0f5b5afc8`). `n16s` is the same without the decoder
(the fallback, built, no AFI made); `n16` and its AFI are unchanged.

| step | result |
|---|---|
| CL simulation, Verilator (`sim/aws_f2/test_cl.py::test_cl_n16v2`, `test_f2_sram.py`) | the n16 suite passes unchanged; from the on-chip memory every counter and every port register equals the model at any start time, the `sh_ddr` port sees no request |
| HDK XSIM with the real `sh_ddr` (`scripts/f2_xsim.sh run n16v2`, 21 min) | pass; MNIST from the on-chip memory 25,212 cycles, AF4 23,758: equal to the model (simulation) |
| Vivado 2025.2, both configurations side by side on one r6i.4xlarge | 2,470 s; post-route WNS **+0.036 ns** at 250 MHz (`n16s`: +0.048 ns); 34 UltraRAM blocks |
| AFI | available 19 min after the upload |

Registers the stage added (OCL, BAR0; `pulsar_f2_ocl.sv`):

| address | register |
|---|---|
| 0x1004 `CONFIG` | [24] `W_PACK`, [25] `W_AFF`, [26] `W_ZP`, [27] stage-14 registers present, [31:28] on-chip memory: 0 = none, else log2(bytes) - 16 |
| 0x1008 `STATUS` | [2] busy, [3] on-chip memory in use, [4] a request ever met a full queue in the on-chip memory (must stay 0) |
| 0x1028 `MEM_SEL` | write bit 0: 1 = on-chip memory, 0 = DDR4; read: [0] requested, [1] in use. The switch waits for PULSAR to be idle with nothing in flight |
| 0x1030 / 0x1034 `RUN_T` | the free-running CL cycle counter at the first cycle of the last run |
| 0x1080 … 0x10BC | probe of the DDR4 port: `ar r aw w b t_ar0 t_r0 t_r1 t_w1 t_b1 ar_stall aw_stall w_stall r_wait r_gap w_busy` |
| 0x10C0 … 0x10FC | the same for the on-chip memory port |

## 8. The session of stage 14: the same network from the on-chip memory and through the DDR4

```bash
export PULSAR_F2_LIMIT=22.68            # what was spent before + the $20 allowed for this session
scripts/f2_run.sh up --minutes 90       # PAID from here
scripts/f2_run.sh setup
scripts/f2_det_session.sh agfi-09c0233d5eaca2723 5000    # every step, results in build/f2/hw/s2/
scripts/f2_run.sh pull && scripts/f2_run.sh down
benchmarks/f2_det.py pack build/f2/hw/s2                 # -> benchmarks/results/f2_hw/s2/ (committed)
make f2-det                                              # -> benchmarks/results/f2_det.md, docs/img/
```

`pulsar-f2 --config n16v2 --mem sram …` switches `MEM_SEL`, loads the image into the on-chip
memory through PCIS and runs from there; without `--mem sram` the same AFI runs from the
DDR4. `--wfmt AF4` packs every layer's weights (decoder v2). `bench --probes` records both
ports' registers for every run. In the on-chip mode `bench` and `soak` exit with 1 unless
every run takes exactly the model's number of cycles.

Results ([benchmarks/results/f2_det.md](../benchmarks/results/f2_det.md); measured on AWS F2
(VU47P), 33 minutes, $1.10):

| series | runs | different cycle counts | min / median / max | model |
|---|---:|---:|---|---|
| on-chip, self-test | 5,000 | 1 | 3,671 | 3,671, equal |
| on-chip, MNIST INT8 | 5,000 + 588,554 (5 minutes) + 1,000 | 1 | 25,212 | 25,212, equal |
| on-chip, MNIST AF4 | 5,000 | 1 | 23,758 | 23,758, equal |
| on-chip, MNIST, layout `groups` | 1,000 | 1 | 25,708 | 25,708, equal |
| DDR4, MNIST INT8 | 5,000 | 464 | 26,849 / 27,040 / 27,333 | range 26,898 – 27,341 with the command path (93 % inside); 26,613 – 26,935 without (17 %) |
| DDR4, MNIST AF4 | 5,000 | 525 | 24,670 / 24,989 / 25,210 | 24,762 – 25,181 (84 %); 24,541 – 24,828 (20 %) |
| DDR4, ResNet-18 AF4 | 50 | 48 | 10,118,183 / 10,119,369 / 10,121,040 | no run inside either range (10,101,902 – 10,102,663; 10,128,353 – 10,129,114); bound 11,036,903 |

Every output of the session is bit-exact with the golden model; no DDR4 run is above its
bound. The question stage
13 left open about the DDR4 (reads delayed behind partly written 64-byte words) is answered
from the stage-13 data in [benchmarks/results/f2_bus.md](../benchmarks/results/f2_bus.md);
`--store-align beat|groups` are the compiler layouts that follow from it.

## 9. Stage 15: 16 MiB of on-chip memory, ResNet-18 from it

Configuration `n16v3` (ADR-0029): `n16v2` with 16 MiB of UltraRAM (16 banks of 1 MiB behind a
register tree; read latency 16 cycles instead of 10, still a constant). AFI
`agfi-00861003f9dd3d63a` (`afi-064e1b9cc2ba5aa4d`). `n16v2` and its AFI are unchanged.

| step | result |
|---|---|
| CL simulation, Verilator (`test_cl.py::test_cl_n16v3`, `test_f2_sram.py::test_f2_sram_banks*`) | the banked memory in lock-step with the model's memory; a place in every bank written and read back through PCIS |
| HDK XSIM with the real `sh_ddr` (`scripts/f2_xsim.sh run n16v3`) | pass; MNIST from the on-chip memory 25,351 cycles, AF4 23,864: equal to the model (simulation) |
| Vivado 2025.2, one r6i.4xlarge, 56 min of instance time | 2,894 s; post-route WNS **+0.002 ns** at 250 MHz, WHS +0.010 ns; 514 UltraRAM blocks |
| AFI | available 19 min after the upload |

```bash
scripts/f2_run.sh up --minutes 90 --session s3 && scripts/f2_run.sh setup
scripts/f2_det16_session.sh agfi-00861003f9dd3d63a 2000 s3   # the steps run detached on the instance
scripts/f2_run.sh pull && scripts/f2_run.sh down             # hashes checked; instance terminated
benchmarks/f2_det.py pack build/f2/hw/s3 --session s3        # -> benchmarks/results/f2_hw/s3/ (byte for byte)
make f2-det16                                                # -> benchmarks/results/f2_det16.md, docs/img/
```

Results ([benchmarks/results/f2_det16.md](../benchmarks/results/f2_det16.md); measured on AWS
F2 (VU47P), 65 minutes, $2.15):

| series | runs | different cycle counts | min / median / max | model |
|---|---:|---:|---|---|
| on-chip, self-test | 5,000 | 1 | 3,755 | 3,755, equal |
| on-chip, MNIST INT8 | 5,000 | 1 | 25,351 | 25,351, equal |
| on-chip, MNIST AF4 | 5,000 | 1 | 23,864 | 23,864, equal |
| on-chip, ResNet-18 AF4 | 2,000 + 1,000 + 5,206 (5 minutes) | 1 | 10,016,402 (40.066 ms) | 10,016,402, equal |
| DDR4, MNIST INT8 | 5,000 | 461 | 26,850 / 27,027 / 27,338 | 26,898 – 27,341 with the command path (92 % inside) |
| DDR4, ResNet-18 AF4 | 2,000 | 1,314 | 10,117,954 / 10,118,917 / 10,121,446 (40.472 – 40.486 ms) | no run inside either range; bound 11,036,903, no run above |

Every output is bit-exact. One thing is not explained: in 3 of the 2,000 DDR4 runs of
ResNet-18 the measurement registers of the DDR4 port count one read request (2 beats) fewer
than in the others, while the outputs and PULSAR's instruction counter are the usual ones.

**Not done:** N = 32, HBM, the LLM path on hardware, ResNet-18 with INT8 weights on the chip
(it needs more than 16 MiB), a timing margin worth the name (+0.002 ns).

---

**Кратко (RU)** — см. [f2-bringup.ru.md](f2-bringup.ru.md).

## 10. Stage 18: a language model from the on-chip memory

Configuration `n16t` (ADR-0030): `n16v3` plus the transformer unit and its KV memory. AFI
`agfi-05420aa03c5406733` (`afi-0ebcc3d7f54e308b9`). `n16v3` and its AFI are unchanged.

| step | result |
|---|---|
| CL simulation, Verilator (`test_cl.py::test_cl_n16t`) | a small random model: 16 tokens equal the reference from both memories; on-chip 8,836 cycles at every position, equal to the model (simulation) |
| HDK XSIM with the real `sh_ddr` | not run for `n16t` |
| Vivado 2025.2, one r6i.2xlarge | 3,911 s; post-route WNS **+0.013 ns** at 250 MHz, WHS +0.010 ns |
| AFI | available 23 min after the upload |

```bash
make bench-llm-f2                                            # the bundle: image, reference tokens, cycle model
scripts/f2_run.sh up --minutes 90 --session s4 && scripts/f2_run.sh setup
scripts/f2_llm_session.sh agfi-05420aa03c5406733 10 s4       # the steps run detached on the instance
scripts/f2_run.sh pull && scripts/f2_run.sh down             # hashes checked; instance terminated
benchmarks/f2_llm.py pack build/f2/hw/s4 && make f2-llm      # -> benchmarks/results/f2_llm.md
```

Results ([benchmarks/results/f2_llm.md](../benchmarks/results/f2_llm.md); measured on AWS F2
(VU47P), 22 minutes, $0.71): 26,520 token runs from the on-chip memory, 0 wrong, 1,741,573
cycles each, equal to the cycle model; 22,440 through the DDR4, 0 wrong, 1,849,633 to
1,853,935 cycles. More: [llm-f2.md](llm-f2.md).
