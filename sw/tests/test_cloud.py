# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""scripts/cloud.sh against a fake `aws` (no AWS, nothing is launched).

Stage 11: the worker never moves to on-demand unless the command says --ondemand.
Stage 12: spot is tried in every zone and family before the command gives up; a worker in
another zone gets the data volume moved there (snapshot, new volume, the old one deleted
once the worker is up)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# A fake AWS CLI. FAKE_SPOT_OK: "type@zone ..." where a spot launch succeeds; FAKE_DENY:
# types the IAM policy refuses; FAKE_NOSNAP=1: snapshots refused. Every launch attempt,
# volume and snapshot call is written to FAKE_LOG.
FAKE_AWS = r"""#!/bin/bash
a="$*"
log() { echo "$*" >> "$FAKE_LOG"; }
arg() { sed -E "s/.*--$1 ([^ ]+).*/\1/" <<< "$a"; }
case "$a" in
  *run-instances*)
    t=$(arg instance-type); z=$(arg subnet-id); z=${z#subnet-}
    m=on-demand; [[ "$a" == *MarketType* ]] && m=spot
    [[ "$a" == *--dry-run* ]] && { echo "An error occurred (DryRunOperation)" >&2; exit 254; }
    log "RUN $m $t $z"
    if grep -qw -- "$t" <<< "${FAKE_DENY:-}"; then
      echo "An error occurred (UnauthorizedOperation) when calling the RunInstances operation" >&2; exit 254; fi
    if [ $m = spot ] && grep -qw -- "$t@$z" <<< "${FAKE_SPOT_OK:-}"; then echo "i-$t-$z"; exit 0; fi
    if [ $m = spot ]; then
      echo "An error occurred (InsufficientInstanceCapacity) when calling the RunInstances operation" >&2
    else
      echo "An error occurred (VcpuLimitExceeded) when calling the RunInstances operation" >&2
    fi
    exit 254 ;;
  *get-service-quota*) echo "${FAKE_QUOTA:-64}.0" ;;
  *"pricing get-products"*)
    echo '{"terms":{"OnDemand":{"x":{"priceDimensions":{"y":{"pricePerUnit":{"USD":"3.2800000000"}}}}}}}' ;;
  *describe-spot-price-history*) echo 0.93 ;;
  *describe-instance-type-offerings*) printf 'us-east-1a\tus-east-1b\tus-east-1c\tus-east-1d\tus-east-1e\tus-east-1f\n' ;;
  *describe-vpcs*) echo vpc-1 ;;
  *describe-subnets*) z=$(sed -E 's/.*availability-zone,Values=([^ ]+).*/\1/' <<< "$a"); echo "subnet-$z" ;;
  *describe-images*) echo ami-1 ;;
  *describe-instances*)
    case "$a" in *State.Name*) echo running ;; *PublicIpAddress*) echo 192.0.2.1 ;; *InstanceType*) echo c7a.4xlarge ;; esac ;;
  *create-snapshot*)
    [ -n "${FAKE_NOSNAP:-}" ] && { echo "An error occurred (UnauthorizedOperation) when calling CreateSnapshot" >&2; exit 254; }
    log "SNAPSHOT $(arg volume-id)"; echo snap-1 ;;
  *describe-snapshots*) echo completed ;;
  *create-volume*) log "VOLUME $(arg availability-zone) $(arg snapshot-id)"; echo vol-new ;;
  *attach-volume*) log "ATTACH $(arg volume-id) $(arg instance-id)" ;;
  *delete-volume*) log "DELETE $(arg volume-id)" ;;
  *delete-snapshot*) log "DELETE $(arg snapshot-id)" ;;
  *terminate-instances*) log "TERMINATE $(arg instance-ids)" ;;
  *get-caller-identity*) echo 000000000000 ;;
  *describe-budget*) echo 1.0 ;;
esac
exit 0
"""


def _cloud(tmp_path, *args, **env):
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "aws").write_text(FAKE_AWS)
    (bin_ / "curl").write_text("#!/bin/bash\necho 192.0.2.1\n")
    (bin_ / "ssh").write_text("#!/bin/bash\nexit 0\n")           # the worker answers at once
    (bin_ / "rsync").write_text("#!/bin/bash\nexit 0\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True, exist_ok=True)
    work = tmp_path / "cloud"
    work.mkdir(exist_ok=True)
    (work / "state.env").write_text("VOL_ID=vol-old\nVOL_CREATED=0\nAZ=us-east-1a\nSG_ID=sg-1\nINSTANCE_ID=\n")
    log = tmp_path / "aws.log"
    log.write_text("")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PULSAR_", "AWS_", "FAKE_"))}
    e.update(PATH=f"{bin_}:{e['PATH']}", HOME=str(home), PULSAR_CLOUD_DIR=str(work), FAKE_LOG=str(log), **env)
    r = subprocess.run([str(ROOT / "scripts" / "cloud.sh"), *args], env=e, capture_output=True, text=True,
                       timeout=120)
    return r, log.read_text().split("\n")[:-1], work


def _state(work) -> dict:
    return dict(line.split("=", 1) for line in (work / "state.env").read_text().split("\n") if "=" in line)


ONE = {"PULSAR_CLOUD_ZONES": "us-east-1a", "PULSAR_CLOUD_FAMILIES": "c7a"}   # the stage-11 behaviour


def test_no_spot_capacity_does_not_fall_back_to_on_demand(tmp_path):
    """The case of stage 10: the worker is gone (idle stop, interruption), the next command
    finds no spot capacity. It must step down on spot and then fail, never go on-demand."""
    r, runs, _ = _cloud(tmp_path, "--size", "16xl", "up", **ONE)
    assert r.returncode != 0
    assert runs == ["RUN spot c7a.16xlarge us-east-1a", "RUN spot c7a.8xlarge us-east-1a",
                    "RUN spot c7a.4xlarge us-east-1a"]
    assert "--ondemand" in r.stderr and "Nothing was started" in r.stderr


def test_spot_quota_too_small_does_not_fall_back_to_on_demand(tmp_path):
    r, runs, _ = _cloud(tmp_path, "--size", "8xl", "up", FAKE_QUOTA="16", **ONE)
    assert r.returncode != 0
    assert runs == ["RUN spot c7a.4xlarge us-east-1a"]     # 8xl is skipped without a launch attempt
    assert "spot quota is 16" in r.stderr


def test_market_variable_alone_is_not_enough(tmp_path):
    r, runs, _ = _cloud(tmp_path, "up", PULSAR_CLOUD_MARKET="on-demand", **ONE)
    assert r.returncode != 0 and runs == []
    assert "--ondemand" in r.stderr


def test_ondemand_flag_warns_and_limits_the_time(tmp_path):
    r, runs, work = _cloud(tmp_path, "--ondemand", "up", **ONE)
    assert runs == ["RUN spot c7a.4xlarge us-east-1a", "RUN on-demand c7a.4xlarge us-east-1a"]
    assert "WARNING: ON-DEMAND c7a.4xlarge at $3.28/h" in r.stderr
    assert "powers itself off after 2 h, at most $6.56" in r.stderr
    ud = (work / "user-data.sh").read_text()        # what the on-demand machine would boot with
    assert "MAX_HOURS=2\n" in ud and "MARKET=on-demand" in ud


def test_every_family_and_zone_before_giving_up(tmp_path):
    """Stage 12: for each size, the volume's zone with c7a, c7i, m7a, then the other zones;
    us-east-1e is not in the list; nothing on-demand."""
    r, runs, _ = _cloud(tmp_path, "--size", "8xl", "up")
    assert r.returncode != 0 and "Nothing was started" in r.stderr
    zones = ["us-east-1a", "us-east-1b", "us-east-1c", "us-east-1d", "us-east-1f"]
    want = [f"RUN spot {f}.{s} {z}" for s in ("8xlarge", "4xlarge") for z in zones
            for f in ("c7a", "c7i", "m7a")]
    assert runs == want


def test_spot_in_the_volume_zone_needs_no_move(tmp_path):
    r, runs, work = _cloud(tmp_path, "--size", "16xl", "up", FAKE_SPOT_OK="m7a.16xlarge@us-east-1a")
    assert r.returncode == 0, r.stderr
    assert runs[-2:] == ["RUN spot m7a.16xlarge us-east-1a", "ATTACH vol-old i-m7a.16xlarge-us-east-1a"]
    assert not [x for x in runs if x.startswith(("SNAPSHOT", "VOLUME", "DELETE"))]
    ud = (work / "user-data.sh").read_text()
    assert "MAX_HOURS=8\n" in ud and "\nVOL=vol-old\n" in ud and "ATTACH_MIN=10 " in ud


def test_spot_in_another_zone_moves_the_volume(tmp_path):
    """No spot in us-east-1a at any size: c7i.16xlarge in us-east-1c starts, the volume is
    copied there by snapshot, attached, and the old volume and the snapshot are deleted
    only after the worker is up. A larger size elsewhere beats a smaller one at home."""
    r, runs, work = _cloud(tmp_path, "--size", "16xl", "up",
                           FAKE_SPOT_OK="c7i.16xlarge@us-east-1c c7a.8xlarge@us-east-1a")
    assert r.returncode == 0, r.stderr
    i = runs.index("RUN spot c7i.16xlarge us-east-1c")
    assert runs[i + 1:] == ["SNAPSHOT vol-old", "VOLUME us-east-1c snap-1",
                            "ATTACH vol-new i-c7i.16xlarge-us-east-1c", "DELETE vol-old", "DELETE snap-1"]
    st = _state(work)
    assert st["VOL_ID"] == "vol-new" and st["AZ"] == "us-east-1c" and not st["OLD_VOL"] and not st["OLD_SNAP"]
    ud = (work / "user-data.sh").read_text()
    assert "ATTACH_MIN=60 " in ud and "\nVOL=any\n" in ud      # the new volume's id is not known yet
    # with moves forbidden the same capacity is out of reach above 8xl
    r, runs, _ = _cloud(tmp_path, "--size", "16xl", "up", PULSAR_CLOUD_MOVE="0",
                        FAKE_SPOT_OK="c7i.16xlarge@us-east-1c c7a.8xlarge@us-east-1a")
    assert r.returncode == 0 and "RUN spot c7a.8xlarge us-east-1a" in runs
    assert not [x for x in runs if "us-east-1c" in x]


def test_a_refused_move_terminates_the_worker_and_keeps_the_volume(tmp_path):
    r, runs, work = _cloud(tmp_path, "--size", "4xl", "up", FAKE_SPOT_OK="c7a.4xlarge@us-east-1b",
                           FAKE_NOSNAP="1")
    assert r.returncode != 0 and "cannot be moved" in r.stderr
    assert runs[-1] == "TERMINATE i-c7a.4xlarge-us-east-1b"
    assert _state(work)["VOL_ID"] == "vol-old" and _state(work)["AZ"] == "us-east-1a"


def test_types_the_policy_refuses_are_skipped_everywhere(tmp_path):
    """Before the IAM policy v4 is applied, c7i / m7a launches are refused: tried once, not
    in every zone again, and the message names the policy."""
    r, runs, _ = _cloud(tmp_path, "--size", "4xl", "up", FAKE_DENY="m7a.4xlarge")
    assert r.returncode != 0
    assert sum("m7a.4xlarge" in x for x in runs) == 1
    assert sum("c7a.4xlarge" in x for x in runs) == 5
    assert "pulsar-f2-builder.json v4" in r.stderr


def test_worker_finds_a_moved_volume(tmp_path):
    """init.sh with VOL=any (a volume moved after the launch): the data disk is the EBS
    disk that is not the root disk; with a known id, exactly that disk."""
    text = (ROOT / "scripts" / "cloud_worker" / "init.sh").read_text()
    block = text[text.index("BYID=${BYID"):text.index("for _ in $(seq $((ATTACH_MIN")]
    byid, dev, bin_ = tmp_path / "by-id", tmp_path / "dev", tmp_path / "bin"
    for d in (byid, dev, bin_):
        d.mkdir()
    for name in ("nvme0n1", "nvme0n1p1", "nvme1n1"):
        (dev / name).write_text("")
    for link, target in (("vol0aaa", "nvme0n1"), ("vol0aaa-part1", "nvme0n1p1"), ("vol0bbb", "nvme1n1")):
        (byid / f"nvme-Amazon_Elastic_Block_Store_{link}").symlink_to(dev / target)
    (bin_ / "findmnt").write_text("#!/bin/bash\necho /dev/nvme0n1p1\n")
    (bin_ / "lsblk").write_text("#!/bin/bash\necho nvme0n1\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "BYID": str(byid)}
    run = lambda vol: subprocess.run(["bash", "-c", f"VOL={vol}\n{block}\ndata_dev"], env=env,  # noqa: E731
                                     capture_output=True, text=True).stdout.strip()
    assert run("any").endswith("Store_vol0bbb")
    assert run("vol-0aaa").endswith("Store_vol0aaa")
