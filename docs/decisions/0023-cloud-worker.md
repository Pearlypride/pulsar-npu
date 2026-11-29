# ADR-0023: Cloud worker for the heavy runs — disposable spot instance, persistent data volume, three guards

- Status: Accepted (the instance type waits for the owner's go-ahead)
- Date: 2026-11-30
- Stage: 8d

## Context

The development PC has 12 threads and 14 GB of RAM. The heavy runs take it over: in
stage 8c the 16-seed random-initial-state run took 2 h 45 min and a full `make ci`
about 35 min on two cores pinned at the lowest priority, so the owner could keep using
the machine. The heavy runs are `make ci`, the random-init regressions, RTL latency runs,
OpenLane and the benchmarks. They need no GUI and no board, only CPU, RAM and the toolchain.
Everything else stays local: editing, the quick unit tests, the Lab.

The AWS account already has the IAM user `pulsar-f2` (policy `pulsar-f2-builder`, us-east-1,
everything tagged `project=pulsar`) and budgets. Quotas, read through the Service Quotas
API on 2026-11-30:
- Running On-Demand Standard instances: 16 vCPU;
- All Standard Spot Instance Requests: 32 vCPU.

## Decisions

1. **Instance type: `c7a.4xlarge`** (16 vCPU = 16 physical AMD EPYC 9R14 cores, 32 GiB,
   x86). Spot by default; on-demand only when spot has no capacity.

   | type | cores | on-demand $/h | spot $/h | spot interruptions |
   |---|---|---|---|---|
   | c7a.4xlarge | 16 physical | 0.82112 | 0.3811 | 5–10 % |
   | c7i.4xlarge | 8 × 2 threads | 0.714 | 0.3279 | > 20 % |
   | c6i.4xlarge | 8 × 2 threads | 0.68 | 0.3301 | > 20 % |

   Sources, all read on 2026-11-30 for us-east-1, Linux:
   - on-demand: the AWS Price List API;
   - spot: AWS's public spot price page;
   - interruption frequency: the Spot Instance Advisor.

   Spot prices move. The worker records the price at launch.

   Why c7a over c7i:
   - Verilator builds and pytest-xdist scale with cores, and c7a has twice the physical
     cores for 16 % more per spot hour. This is an expectation: the first `make ci` on the
     worker will measure it.
   - c7a's spot instances are interrupted far less often.

   `PULSAR_CLOUD_TYPE=c7i.4xlarge` switches the type; the policy allows both.

2. **Spot quota, on-demand only as fallback.** A spot worker uses the spot quota (32 vCPU),
   so the on-demand quota (16 vCPU) stays free for the F2 build instance (r6i.2xlarge,
   8 vCPU). The on-demand fallback takes all 16 on-demand vCPU, so it cannot run while an
   F2 build does. `cloud.sh` then says so instead of retrying.

3. **Disposable instance, persistent data volume.** `cloud.sh up` launches a fresh Ubuntu
   24.04 instance (Canonical's image, `shutdown-behavior terminate`) and attaches one gp3
   data volume. The volume is tagged `project=pulsar`, has 80 GB and costs $6.40 a month.
   It holds:
   - the checkout;
   - the toolchain;
   - Docker, with the OpenLane image and the sky130 PDK;
   - the apt package cache;
   - the build cache, job logs and run ledger.

   `down` and every guard terminate the instance; the volume stays. Spot and the on-demand
   fallback work the same way: any instance in the volume's availability zone can take it.

   Stopping and starting one instance was rejected: a stopped spot instance can only be
   restarted as spot, so an on-demand fallback would need a second disk.

   The volume size comes from sizes measured on the development PC:

   | item | size |
   |---|---|
   | OSS CAD Suite | 2.5 GB |
   | venv | 1.3 GB |
   | OpenLane image | 7.4 GB |
   | PDK | 2.2 GB |
   | `build/` | 6.9 GB |
   | one `top4` OpenLane run | 5.9 GB |

   80 GB holds all of it with room for several runs.

4. **`scripts/cloud.sh`.** Commands:
   - `up`: launch the worker and sync the tree with rsync, uncommitted edits included;
   - `run <command>`: run the command on the worker, detached from SSH;
   - `pull`: bring back logs, reports, junit, benchmark results and OpenLane runs, without
     databases or binaries;
   - `down`.

   `run` streams the job's log into the terminal and into `build/cloud/jobs/<id>.log`.
   The Lab lists that log with its live tail and shows a **Cloud worker** card:
   - state, type, market and price;
   - the session's estimated cost;
   - the watchdog's idle counter;
   - the month's spend;
   - the worker's jobs.

   A job survives a dropped SSH connection: `cloud.sh attach <id>` resumes it.

5. **Heavy make targets run on the worker by default.** `ci`, `test-rtl`,
   `test-random-init`, `latency`, `bench` and `asic` call
   `cloud.sh make <target>-local [VAR=value...]`.
   - They run locally with `CLOUD=0`, in GitHub CI (`CI`), on the worker itself
     (`PULSAR_WORKER`), and in a checkout without the AWS profile `pulsar`, so a fresh
     clone works as before.
   - On the worker, `JOBS=8`, `SYNTH_JOBS=8` and `PULSAR_BUILD_JOBS=2` (16 cores, 32 GiB).
   - Light targets always run locally: `test-sw`, `lint`, `fmt`, `synth`, `lab`.

6. **Three guards.**
   - **Watchdog on the worker.** A systemd timer runs every minute. It powers the machine
     off, which terminates it:
     - after **20 minutes** with no running job and no sync or run from `cloud.sh`;
     - after **8 hours** of uptime, whatever runs (`PULSAR_CLOUD_IDLE_MIN` /
       `PULSAR_CLOUD_MAX_HOURS`).
   - **CloudWatch alarm per instance**, independent of the worker's own software: CPU
     below 3 % for **60 minutes** terminates the instance. `down` deletes the alarm.
   - **Month limit.** `up` refuses to start once this month's spend reaches **$50**. The
     spend is the larger of two figures:
     - AWS Budgets' actual spend;
     - the worker's own ledger: the watchdog writes boot, last-alive time and price every
       minute, plus the data volume pro rata.

   AWS Budgets showed $0.00 for November although stage 8 B spent about $1.1. It likely
   nets out the credits the account runs on (`IncludeCredit`, the default), so the ledger
   is the guard that counts. Switching the budgets to gross cost is a separate account
   change.

## Cost

Estimates for 30 days of use: price × hours, plus the public IPv4 address ($0.005/h) and
the 16 GB root volume while running, plus the 80 GB data volume ($6.40):

| use | c7a spot | c7a on-demand | c7i spot | c7i on-demand |
|---|---|---|---|---|
| 2 h/day | $29.67 | $56.07 | $26.48 | $49.65 |
| 3 h/day | $41.31 | $80.91 | $36.52 | $71.27 |
| 4 h/day | $52.94 | $105.74 | $46.56 | $92.89 |
| 3 h × 22 working days | $32.00 | — | — | — |

`scripts/cloud.sh cost <hours/day>` recomputes it from current prices. On spot, three hours
a day stays under the $50 monthly limit. On-demand every day, or four hours a day on spot,
does not, and the month limit stops `up`.

## Not done (considered)

- **A custom AMI** with the packages preinstalled. It would boot in seconds instead of
  about a minute (the apt packages come from the volume's cache), but it needs snapshot
  storage and image permissions.
- **Graviton (arm64)**: about 20 % cheaper, but the owner asked for x86, and the Vivado
  side of the project is x86 only.
- **SSM Session Manager instead of SSH**: SSH from one /32 address (the owner's) is enough
  for one user.
