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

## 1. Budget alerts (free; needs the go-ahead: it creates account configuration)

Three budgets at $50 / $200 / $500 for the month, e-mail at 80 % actual and 100 % forecast:

```bash
for L in 50 200 500; do
aws budgets create-budget --account-id "$(aws sts get-caller-identity --query Account --output text)" \
  --budget "{\"BudgetName\":\"pulsar-$L\",\"BudgetLimit\":{\"Amount\":\"$L\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\"}" \
  --notifications-with-subscribers "[{\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":80},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"<alert e-mail>\"}]},{\"Notification\":{\"NotificationType\":\"FORECASTED\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":100},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"<alert e-mail>\"}]}]"
done
```

## 2. Build the DCP (PAID: build instance)

1. Launch the **FPGA Developer AMI**: 1.17.x (Vivado 2024.2) or 1.19.x (2025.2). HDK 2.4.0
   supports Vivado 2024.1 – 2025.2. Use an x86 instance with ≥ 32 GiB (64 GiB is safer for a
   VU47P) and 150 GB gp3. Vivado's licence for F2 comes with the AMI.
2. On the instance:
   ```bash
   git clone https://github.com/Pearlypride/pulsar-npu && cd pulsar-npu && make venv
   git clone -b f2 https://github.com/aws/aws-fpga ~/aws-fpga && source ~/aws-fpga/hdk_setup.sh
   scripts/f2_build.sh n16 --flow SynthCL        # first: synthesis only (~1 h), check the log
   scripts/f2_build.sh n16                       # full build: DCP + tarball
   ```
   `scripts/f2_build.sh` creates the CL directory the HDK expects in `build/f2/n16/cl_pulsar`:
   - all sources flat;
   - `cl_pulsar_defines.vh` from `pulsar.f2.spec`;
   - the template's build scripts;
   - our synthesis script and floorplan.

   It then runs `aws_build_dcp_from_cl.py --mode small_shell --clock_recipe_a A0`. The
   Vivado log goes to `build/f2/n16/build.log`.
3. **Watch it live in the Lab.** Either:
   - run `make lab` on the instance and open `ssh -L 8770:127.0.0.1:8770 <instance>` locally;
   - or mirror the log:
     ```bash
     while sleep 30; do rsync -a <instance>:pulsar-npu/build/f2/ build/f2/; done
     ```

   The Lab's Vivado view shows the stages with their time and peak memory, WNS / WHS as
   placement and routing report them, routing overlaps per iteration, utilization and the
   critical path (mapped to PULSAR blocks).
4. Look at timing: the post-route WNS must be ≥ 0 at 250 MHz. If it is negative, the fallbacks
   are in ADR-0021 (consequences).
5. **Stop the build instance** when it is idle, and terminate it when the tarball is in S3.

## 3. Optional: HDK simulation with the real DDR4 controller (PAID: same instance)

Our Verilator simulation replaces `sh_ddr` with a model (it is encrypted). The HDK's XSIM
test bench runs the encrypted controller with an RDIMM model (`make TEST=...
USE_64GB_DDR_DIMM=1` in a CL's `verif/scripts`). A PULSAR test there is the most direct
calibration of A2–A8 before the F2 quota arrives. The cocotb tests do not run under XSIM,
so the test would have to be written in SystemVerilog: load a program through PCIS, start it
through OCL, read the counters.

## 4. Create the AFI (PAID: S3 cents)

```bash
scripts/f2_afi.sh build/f2/n16/cl_pulsar/build/checkpoints/<tag>.Developer_CL.tar <bucket> us-east-1
aws ec2 describe-fpga-images --fpga-image-ids <afi-id>        # wait for "available"
```

## 5. Run on F2 (PAID: f2.6xlarge; stop it right after the test)

```bash
# instance with the FPGA Developer AMI (or AL2023 + aws-fpga sdk_setup.sh)
source ~/aws-fpga/sdk_setup.sh
sudo .venv/bin/pulsar-f2 afi-load agfi-0123456789abcdef0
sudo .venv/bin/pulsar-f2 probe          # magic, N, DDR4 calibrated, CL clock measured
sudo .venv/bin/pulsar-f2 run selftest
sudo .venv/bin/pulsar-f2 run mnist --image 7
sudo .venv/bin/pulsar-f2 run resnet18 --image synthetic:0
aws ec2 stop-instances --instance-ids <id>          # immediately after
```

`sudo` is needed because the BARs are the device's sysfs `resource*` files (root only). A
udev rule giving a group read / write on them works too.

Exit code of `run`:
- 0: output bit-exact, cycles inside the sampled set, at or below the bound;
- 1: wrong output or above the bound;
- 2: outside the sampled set. The DDR4 model then needs calibration: keep the numbers.

## 6. Calibrate the DDR4 model

Collect the cycle counts:
- repeated `run` of the self-test, MNIST and ResNet-18;
- the microbenchmarks of ADR-0021 (single bursts, stride sweep, bandwidth).

Then fit A2–A9 so that all ten counters match `F2Path` for some refresh phase of every run.
Put the measured values into `F2_DDR4` (`sw/pulsar/perf/f2.py`), mark them measured in
ADR-0021, and redo `pulsar-f2 bounds`.

---

**Кратко (RU)** — см. [f2-bringup.ru.md](f2-bringup.ru.md).
