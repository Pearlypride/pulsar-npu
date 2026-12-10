# Cloud worker for the heavy runs

**English** · [Русский](cloud.ru.md)

Stage 8d, [ADR-0023](decisions/0023-cloud-worker.md). The heavy runs go to one disposable
AWS instance so the PC stays free. Light work stays local: editing, `make test-sw`, lint, the
Lab.

```bash
make ci                                   # on the worker: sync, run, stream the log, pull results
make test-random-init RANDOM_INIT_N=32    # variables are passed through
make asic ASIC_DESIGN=top4                # OpenLane 2 + sky130 in Docker on the worker
make ci CLOUD=0                           # here, as before
scripts/cloud.sh run pytest sim/top/test_top.py -k N8 -n 8   # any command
scripts/cloud.sh status                   # worker, idle counter, month spend
scripts/cloud.sh --size 16xl check        # can this size be launched (quota, IAM)? launches nothing
scripts/cloud.sh down                     # terminate now (otherwise: 20 idle minutes)
```

## What runs where

| on the worker by default | always here |
|---|---|
| `ci`, `test-rtl`, `test-random-init`, `latency`, `bench`, `asic` | `test-sw`, `lint`, `fmt`, `fmt-check`, `synth`, `reset-audit`, `lab`, `models`, the F2 scripts |

Each heavy target calls `scripts/cloud.sh make <target>-local`. It runs here instead when:
- `CLOUD=0` is given;
- it runs in GitHub CI;
- it runs on the worker itself;
- the checkout has no AWS profile `pulsar` (a fresh clone works without AWS).

On the worker, `JOBS` is half its vCPUs (8 on the default size) and `PULSAR_BUILD_JOBS=2`.

## Worker size

```bash
scripts/cloud.sh --size 16xl run <command>     # before the subcommand; or PULSAR_CLOUD_SIZE=16xl
make latency CLOUD_SIZE=8xl                    # any heavy make target
```

| `--size` | instance | vCPU | spot $/h on 2026-12-02 |
|---|---|---|---|
| `4xl` (default) | c7a.4xlarge | 16 | 0.29 |
| `8xl` | c7a.8xlarge | 32 | 0.58 |
| `16xl` | c7a.16xlarge | 64 | 0.94 |

- Spot only, unless the command says `--ondemand` (section "Spot and on-demand").
- **Stepping down:** a size the account cannot launch (vCPU quota, IAM policy) is replaced
  by the next smaller one, with a message that says why.
- **A running worker of another size** is replaced only when it is idle and the requested
  size can be launched. If it has a job running, the job keeps its machine and the new
  command runs there too.
- **The long runs ask for `16xl` on their own** (`CLOUD_SIZE_HEAVY` in the Makefile):
  `latency`, `latency-wfmt`, `bench-imagenette`, `synth-wfmt`, `test-random-init`. They use
  every core: the Imagenette and weight-format scripts start one process per core, the RTL
  latency runs are split into parallel simulations (`LATENCY_SHARDS`), the Yosys sweep runs
  its configurations side by side. Everything else stays on `4xl`.
- **Quotas, us-east-1, read on 2026-12-02:** 64 vCPU for spot (raised from 32 that day),
  16 vCPU on-demand (an increase to 96 is requested). So `8xl` and `16xl` run on spot only. The IAM policy needs
  version 3 for the two larger types; until it is applied every request steps down to `4xl`.

## The machine

- **Instance:** `c7a.4xlarge` (16 cores, 32 GiB, x86), Ubuntu 24.04, us-east-1, tagged
  `project=pulsar`.
  - Spot. On-demand only with `--ondemand` (section "Spot and on-demand").
  - `PULSAR_CLOUD_TYPE=c7i.4xlarge` picks the other allowed type; `--size` picks a larger
    c7a (section "Worker size").
- **The instance is disposable.** `down`, and every guard, terminate it.
- **Data volume** `pulsar-worker-data` (80 GB gp3, $6.40/month) stays and holds:
  - the checkout, `~/pulsar`, with its own `build/`, `.venv` and OpenLane runs;
  - OSS CAD Suite and Verible;
  - Docker, with the OpenLane image and the PDK;
  - the apt package cache;
  - the job logs and the run ledger.
- **First `up` on a new volume:** a few minutes to install the toolchain. After that, about a
  minute: boot, plus the packages from the volume's cache.
- **Sync:** `rsync` of the working tree, uncommitted edits included. `build/`, `.venv` and
  `asic/*/runs` are the worker's own.
- **`pull`** brings back what the Lab and the docs read: logs, reports, JSON, junit, figures,
  `benchmarks/results/`, OpenLane runs (without `.odb` / `.spef` / `.sdf`). `pull --all`
  brings back all of `build/`. `run` pulls on its own when the job ends.

## Jobs and the Lab

`scripts/cloud.sh run <command>` starts the command detached from SSH and streams its log
here and into `build/cloud/jobs/<id>.log`.
- Ctrl-C detaches; the job keeps running.
- `scripts/cloud.sh attach <id>` follows it again.
- `kill <id>` stops it; `jobs` lists them.

In the Lab's engineer view, the **Cloud worker** card shows:
- state, type, market and price;
- minutes up and the session's estimated cost;
- the watchdog's idle counter;
- the month's spend;
- the worker's jobs, under Jobs.

The job logs are in the Logs list, as a live tail.

## Guards

| guard | where | what |
|---|---|---|
| idle stop | worker, systemd timer every minute | power off (= terminate) after `PULSAR_CLOUD_IDLE_MIN` = 20 min without a job and without a sync / run |
| time cap | same | power off after `PULSAR_CLOUD_MAX_HOURS` = 8 h of uptime, whatever runs |
| CloudWatch alarm | AWS, per instance | terminate after 60 min below 3 % CPU (if the watchdog itself fails) |
| month limit | `cloud.sh up` | no new worker once this month's spend reaches `PULSAR_CLOUD_MONTH_LIMIT` = $500 (the owner's monthly fuse since 2026-12-02; $100 before) |

The month's spend is the larger of two figures:
- **AWS Budgets** (`pulsar-50`);
- **the worker's own ledger.** The watchdog writes boot time, last-alive time and price every
  minute. `cloud.sh` copies the ledger to `build/cloud/ledger/` and adds the data volume pro
  rata.

Until 2026-11-30 the budgets netted out credits: they showed $0.00 while stage 8 B spent
about $1.1. Since then they count the gross cost (`IncludeCredit` and `IncludeRefund` off),
so both figures are real. AWS Budgets lags by hours; the ledger does not.

A spot interruption gives two minutes' notice. The watchdog writes it into the running job's
log, and the job ends without an exit code: run it again.

## Spot and on-demand

Since stage 11 the worker never moves to on-demand by itself. In stage 10 it did: after an
idle stop the next command found no spot capacity, launched a c7a.16xlarge on-demand at
$3.28/h with one line of output, and that went unnoticed for 82 minutes (about $4.5).

- **Default: spot only, every zone and family first (stage 12).** For each size, the asked
  one first: the data volume's zone with c7a, c7i, m7a (the same vCPU), then the other zones
  of `PULSAR_CLOUD_ZONES` (us-east-1a b c d f) the same way; then the next smaller size.
  `PULSAR_CLOUD_FAMILIES` changes the families. A type the IAM policy refuses is tried once
  and skipped. When no size starts, the command fails with
  "Nothing was started" and launches nothing. The same after an idle stop or a spot
  interruption.
- **`--ondemand`** before the subcommand (or `PULSAR_CLOUD_ONDEMAND=1`) allows on-demand as the
  fallback for that command: `scripts/cloud.sh --ondemand make ci`. The launch prints
  `WARNING: ON-DEMAND <type> at $<price>/h` with the most it can cost, and that worker powers
  itself off after `PULSAR_CLOUD_OD_MAX_HOURS` (2) hours whatever runs.
- `PULSAR_CLOUD_MARKET=on-demand` (on-demand without trying spot) also needs `--ondemand`.
- **A worker in another zone moves the data volume** (an EBS volume lives in one zone): a
  snapshot of the volume, a new volume from it in the worker's zone, attached; the old volume
  and the snapshot are deleted once the worker is set up. The worker waits up to 60 min for
  its disk instead of 10, and finds it without knowing its id. A move takes the snapshot time
  (minutes for a few GB changed) and the first reads of the new volume are slower.
  `PULSAR_CLOUD_MOVE=0` forbids moves. If the move fails (IAM policy without snapshots), the
  launched worker is terminated and the old volume stays.
- **IAM policy version 4** (`fpga/aws_f2/iam/pulsar-f2-builder.json`): c7i.8xlarge / 16xlarge,
  m7a.4xlarge / 8xlarge / 16xlarge, and snapshots of PULSAR volumes only (create, volume from,
  delete, describe). Until it is applied, the new types and the moves are skipped with a message.
- A worker that came out smaller than asked is kept for an hour when the same size is asked
  again (it is not traded for a size that had no capacity a moment ago).
- Test: `sw/tests/test_cloud.py` runs `cloud.sh` against a fake `aws` and checks that no
  on-demand launch is attempted without the flag.

## Cost (estimate)

`scripts/cloud.sh cost <hours/day>` computes it from current prices. As of 2026-11-30:
c7a.4xlarge costs $0.3811/h on spot and $0.82112/h on-demand, plus IPv4, the root volume
and the $6.40 data volume.

| use (30 days) | spot | on-demand |
|---|---|---|
| 2 h/day | ≈ $30 | ≈ $56 |
| 3 h/day | ≈ $41 | ≈ $81 |
| 4 h/day | ≈ $53 | ≈ $106 |

## One-time setup

1. **Update the IAM policy** (administrator, AWS CloudShell). The new version allows:
   - the types `c7a.4xlarge`, `c7a.8xlarge`, `c7a.16xlarge` (version 3) and `c7i.4xlarge`;
   - Canonical's Ubuntu images;
   - spot requests;
   - creating and attaching a tagged data volume;
   - `pulsar-*` CloudWatch alarms;
   - spot price lookups.

   ```bash
   curl -fsSLO https://raw.githubusercontent.com/Pearlypride/pulsar-npu/main/fpga/aws_f2/iam/pulsar-f2-builder.json
   ARN="arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):policy/pulsar-f2-builder"
   aws iam list-policy-versions --policy-arn "$ARN" --query 'Versions[].[VersionId,IsDefaultVersion]' --output text
   # at most 5 versions: if there are 5, delete the oldest non-default one first:
   #   aws iam delete-policy-version --policy-arn "$ARN" --version-id v1
   aws iam create-policy-version --policy-arn "$ARN" --policy-document file://pulsar-f2-builder.json --set-as-default
   aws iam create-service-linked-role --aws-service-name spot.amazonaws.com   # once; "has been taken" = already there
   aws iam create-service-linked-role --aws-service-name events.amazonaws.com # the CloudWatch alarm's EC2 action; once
   ```
2. `scripts/cloud.sh up` creates, on first use:
   - the key `~/.ssh/pulsar_worker`;
   - the security group `pulsar-worker-ssh` (SSH from your current address only;
     `allow-my-ip` after it changes);
   - the data volume, in the availability zone with the cheapest spot price.
3. `scripts/cloud.sh destroy` deletes the volume, the group and the key too. It asks first.

## Files

| file | what |
|---|---|
| `scripts/cloud.sh` | the controller (runs here) |
| `scripts/cloud_worker/init.sh` | user data: mounts the volume, installs packages, the watchdog |
| `scripts/cloud_worker/watchdog.sh` | idle stop, time cap, ledger, spot notice |
| `scripts/cloud_worker/bootstrap.sh` | toolchain on the volume (idempotent, pinned versions) |
| `build/cloud/` | local state: `state.env`, `status.json`, `jobs/`, `ledger/` |
