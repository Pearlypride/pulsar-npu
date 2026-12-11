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

## 7. Next AFI: weight decoder v2 (plan only, nothing built)

The AFI on F2 today (`agfi-0004fac1139abe576`, stage 8c) has no weight decoder: INT8 weights
only. An AFI with the decoder of ADR-0024 / ADR-0027 (`W_PACK`, `W_AFF`, `W_ZP`) is a
separate step with its own go-ahead. The order, with what each step costs:

| # | step | where | estimate |
|---|---|---|---|
| 1 | CL parameters: `W_PACK` / `W_AFF` / `W_ZP` through `pulsar_cl_core` and `cl_pulsar.sv` (three more `PULSAR_*` defines from `F2Spec.defines()`), a configuration `n16v2` in `pulsar.f2.spec`, feature bits in the CL `CONFIG` register so that `probe` tells the AFIs apart | repository | no AWS |
| 2 | measurement registers for the DDR4 port, readable after the run: the free-running CL cycle counter latched at START (orders runs by stall phase), and the cycle of the first AR, the first R beat, the last W beat and the last B of a run. Stage 13 had only totals: `rd_cmd` stayed an estimate, and the delay of a read behind writes had to be inferred from whole programs | repository | no AWS |
| 3 | CL simulation (`sim/aws_f2`): the n16 suite unchanged for `n16v2` (INT8 programs must give the same counters: the decoder is bypassed), plus a packed MNIST (AF4, AF3, mixed) bit-exact with all counters equal to the model | cloud worker | ≈ $0.1 |
| 4 | HDK XSIM with the real `sh_ddr` on the build instance, trace with a packed network | r6i.2xlarge, ≈ 1 h | ≈ $0.5 |
| 5 | Vivado build (`scripts/f2_build.sh n16v2`) | r6i.2xlarge, ≈ 45 – 60 min | ≈ $0.5 |
| 6 | AFI from the tarball | S3 | cents |
| 7 | F2 session: self-test, MNIST INT8 (same outputs and memory-independent counters as in stage 13, cycles in the same distribution: the card is not reproducible to the cycle), MNIST AF4 / AF3 with GPTQ, ResNet-18 AF4; cycles against the recomputed bound | f2.6xlarge, ≈ 1 h | ≈ $2 |

**Known risk: timing.** The current AFI closed 250 MHz with WNS +0.041 ns. The decoder adds
logic (Yosys estimate at N = 16: +2,836 LUT, +679 FF over no decoder, ADR-0027) next to the
weight scratchpad in SLR2. Its own path is registered (fixed latency 3), so it should not be
the critical path, but the placement changes. If WNS goes negative: first another
placement / phys_opt directive, then a register stage on the worst path (the stage-8c report hid
its cell names, so the first job is a report that names the path), then `--dsp on`. A build that misses timing is
not turned into an AFI.

**Not in this plan:** N = 32, HBM, the LLM path on hardware.

---

**Кратко (RU)** — см. [f2-bringup.ru.md](f2-bringup.ru.md).
