# ADR-0023: Cloud worker for the heavy runs — disposable spot instance, persistent data volume, three guards

- Status: Accepted (c7a.4xlarge spot approved by the owner on 2026-11-30)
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
   - **Month limit.** `up` refuses to start once this month's spend reaches **$100**
     (the owner's monthly fuse; it was $50 until the owner raised it on 2026-11-30). The
     spend is the larger of two figures:
     - AWS Budgets' actual spend;
     - the worker's own ledger: the watchdog writes boot, last-alive time and price every
       minute, plus the data volume pro rata.

   AWS Budgets showed $0.00 for November although stage 8 B spent about $1.1: it netted
   out the credits the account runs on (`IncludeCredit`, the default). With the owner's
   go-ahead the three `pulsar-*` budgets were switched to gross cost on 2026-11-30
   (`IncludeCredit` and `IncludeRefund` off). The same day they showed $1.06, so both figures
   now count.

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
a day stays well under the $100 monthly limit. On-demand at three or more hours every day
does not, and the month limit stops `up`.

## First run (2026-11-30, measured)

- **Launch:** spot `c7a.4xlarge` in us-east-1a at $0.289/h. That was the cheapest of the
  five AZs at that moment ($0.289 – $0.349), so `choose_az` put the data volume there.
- **Ready in 2 min 20 s** from launch to the end of `up`, on a new, empty volume. This
  includes formatting it, the apt packages, OSS CAD Suite, Verible and the venv.
- **`make ci` on the worker: 10 min 22 s**, all green, with every Verilator model built from
  scratch:
  - `test-sw` 18.6 s;
  - `test-rtl` 4 min 41 s (28 passed);
  - `test-random-init-ci` 219 s (5/5 seeds).

  For comparison, at stage 8c on the PC pinned to two cores: `test-rtl` took 18 min 15 s and
  `test-random-init-ci` 1,380 s. That is not a like-for-like benchmark (the PC was
  deliberately throttled), only what the owner saw.
- **Cost of the job:** 10.4 min × $0.289/h ≈ $0.05.
- **Fixes this run found:**
  - an apostrophe in the security group's description (EC2 rejects it);
  - the aws-fpga checkout missing from the bootstrap, which made `test_hdk_wrapper` skip on
    the worker;
  - the toolchain not on `PATH` for `cloud.sh run` commands outside make.
- **Warm start: 85 s** from `up` to ready on the kept volume (`down`, then `up` again); the
  toolchain, venv and aws-fpga were already there. The second `make ci` on a recreated
  volume: 10 min, all green, `test_hdk_wrapper` included (29 passed, 8 opt-in skips, as on
  the PC).
- **Self-stop checked:** after the last job, the idle worker powered itself off and was
  terminated 20 minutes later, as designed. The session ran 36 minutes, about $0.17.
- **Incident: the data volume was deleted by the F2 script.** `scripts/f2_instance.sh
  terminate`, run at the end of the stage-8c AFI rebuild, deleted every detached volume
  tagged `project=pulsar`. That included the worker's data volume, detached since the worker
  had stopped itself.
  - Lost: the toolchain install and the build cache. They are recreated by the next `up`
    (2 min 20 s) and the next build.
  - Not lost: the CI results (already pulled) and the checkout (a copy of the PC's).
  - Fix: `f2_instance.sh terminate` now deletes only the volumes that were attached to its
    own instance.
  - Lesson: a shared tag is not ownership.
- **The CloudWatch alarm was not created.** Its EC2 action needs the service-linked role
  `AWSServiceRoleForCloudWatchEvents`, which only an administrator can create
  (`aws iam create-service-linked-role --aws-service-name events.amazonaws.com`, once).
  Until then the worker's own watchdog is the guard.

## Not done (considered)

- **A custom AMI** with the packages preinstalled. It would boot in seconds instead of
  about a minute (the apt packages come from the volume's cache), but it needs snapshot
  storage and image permissions.
- **Graviton (arm64)**: about 20 % cheaper, but the owner asked for x86, and the Vivado
  side of the project is x86 only.
- **SSM Session Manager instead of SSH**: SSH from one /32 address (the owner's) is enough
  for one user.

## Amendment, 2026-12-02 (stage 9): worker sizes

The owner raised the limits ($50 a step without asking, $500 a month, F2 still only on a
"yes") and asked for larger workers for the long runs.

- `scripts/cloud.sh --size 4xl | 8xl | 16xl` = c7a.4xlarge (default) / 8xlarge / 16xlarge,
  spot first, on-demand as the fallback. A size the account cannot launch steps down to
  the next smaller one; a busy worker is never replaced.
- The long runs ask for `16xl` and use every core (docs/cloud.md, "Worker size").
- IAM policy `pulsar-f2-builder` version 3 adds the two larger types. Quotas on that day:
  spot raised from 32 to 64 vCPU, on-demand 16 vCPU (96 requested) — until then `8xl` and
  `16xl` are spot only and the on-demand fallback is `4xl`.
- The month fuse in `cloud.sh` is $500.

## Amendment, 2026-12-04 (stage 11): no silent on-demand

In stage 10 the fallback "on-demand when spot has no capacity" launched a c7a.16xlarge at
$3.28/h after an idle stop; it ran 82 minutes (about $4.5) before it was noticed. The owner's
rule since then: spot by default, on-demand only when asked.

- Without `--ondemand` (or `PULSAR_CLOUD_ONDEMAND=1`) `cloud.sh` launches spot only: it steps
  down through the smaller sizes on spot and, when none starts, fails without launching.
- With `--ondemand` the fallback is announced (`WARNING: ON-DEMAND`, price, maximum cost)
  and the machine powers itself off after 2 hours (`PULSAR_CLOUD_OD_MAX_HOURS`).
- A stepped-down worker is kept for an hour when the same larger size is asked again.
  Without this the next command terminated the worker it had just got and found nothing.
- `sw/tests/test_cloud.py`: `cloud.sh` against a fake `aws`.
- Cost of the rule: on 2026-12-04 us-east-1a had no c7a / c7i spot capacity for about an
  hour; the commands failed and were retried. The data volume pins the worker to one zone.

## Amendment, 2026-12-11 (stage 12): spot in every zone and family before giving up

On 2026-12-10 / 11 spot c7a in us-east-1a was interrupted eight times in eight hours and at
times had no capacity for any size; the data volume pinned every launch to that zone.

- `cloud.sh` now tries, for each size from the asked one down: the volume's zone with the
  families c7a, c7i, m7a (same vCPU, the same spot quota), then the zones us-east-1b, c, d, f
  (`PULSAR_CLOUD_ZONES`, `PULSAR_CLOUD_FAMILIES`). A larger size in another zone is preferred
  to a smaller one in the volume's zone. On-demand stays last and only with `--ondemand`.
- A worker launched in another zone gets the data volume moved: snapshot, a new volume from
  it there, attached; the old volume and the snapshot are deleted after the worker is set up
  (the copy has served a worker first). The worker waits 60 minutes for its disk (`VOL=any`:
  the EBS disk that is not the root disk). A failed move terminates the new worker and keeps
  the old volume. `PULSAR_CLOUD_MOVE=0` turns moves off.
- IAM policy version 4: the five new instance types and snapshots restricted to resources
  tagged `project=pulsar`. Applied by the owner.
- `sw/tests/test_cloud.py`: the order of the attempts, a move, a refused move, refused types,
  the worker's disk lookup.
