# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""scripts/f2_run.sh against a fake `aws` (no AWS, nothing is launched): the F2 instance is
always launched with a power-off deadline that terminates it, zones are tried in turn, the
spending limit of the F2 sessions is checked before a launch, and every session is in the
ledger."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FAKE_AWS = r"""#!/bin/bash
a="$*"
log() { echo "$*" >> "$FAKE_LOG"; }
case "$a" in
  *run-instances*)
    z=$(sed -E 's/.*AvailabilityZone=([^ ]+).*/\1/' <<< "$a")
    log "RUN $z $a"
    [ -n "${FAKE_DENY:-}" ] && { echo "An error occurred (UnauthorizedOperation) when calling RunInstances" >&2; exit 254; }
    grep -qw -- "$z" <<< "${FAKE_OK:-}" && { echo i-f2; exit 0; }
    echo "An error occurred (InsufficientInstanceCapacity) when calling the RunInstances operation" >&2; exit 254 ;;
  *"pricing get-products"*)
    echo '{"terms":{"OnDemand":{"x":{"priceDimensions":{"y":{"pricePerUnit":{"USD":"1.9800000000"}}}}}}}' ;;
  *describe-vpcs*) echo vpc-1 ;;
  *describe-security-groups*) echo sg-1 ;;
  *describe-instances*)
    case "$a" in *State.Name*) cat "$FAKE_STATE" ;; *PublicIpAddress*) echo 192.0.2.1 ;; esac ;;
  *describe-volumes*) [[ "$a" == *attachment.instance-id* ]] && echo vol-root vol-b ;;
  *terminate-instances*) log "TERMINATE"; echo terminated > "$FAKE_STATE"; echo shutting-down ;;
esac
exit 0
"""


def _f2(tmp_path, *args, **env):
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "aws").write_text(FAKE_AWS)
    (bin_ / "curl").write_text("#!/bin/bash\necho 192.0.2.1\n")
    (bin_ / "ssh").write_text('#!/bin/bash\necho "SSH $*" >> "$FAKE_LOG"\nexit 0\n')
    (bin_ / "rsync").write_text("#!/bin/bash\nexit 0\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True, exist_ok=True)
    (home / ".ssh" / "pulsar_f2").write_text("key")
    (home / ".ssh" / "pulsar_f2.pub").write_text("pub")
    log, state = tmp_path / "aws.log", tmp_path / "inst.state"
    log.touch()
    if not state.exists():
        state.write_text("running\n")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PULSAR_", "AWS_", "FAKE_"))}
    e.update(PATH=f"{bin_}:{e['PATH']}", HOME=str(home), PULSAR_F2_DIR=str(tmp_path / "f2"),
             PULSAR_CLOUD_DIR=str(tmp_path / "cloud"), FAKE_LOG=str(log), FAKE_STATE=str(state), **env)
    r = subprocess.run([str(ROOT / "scripts" / "f2_run.sh"), *args], env=e, capture_output=True,
                       text=True, timeout=120)
    return r, log.read_text().split("\n")[:-1]


def test_launch_has_a_deadline_that_terminates(tmp_path):
    r, log = _f2(tmp_path, "up", "--minutes", "45", FAKE_OK="us-east-1c")
    assert r.returncode == 0, r.stderr
    runs = [line for line in log if line.startswith("RUN")]
    assert [line.split()[1] for line in runs] == ["us-east-1a", "us-east-1b", "us-east-1c"]
    last = runs[-1]
    assert "--instance-type f2.6xlarge" in last
    assert "--instance-initiated-shutdown-behavior terminate" in last
    assert "Key=project,Value=pulsar" in last and '"DeleteOnTermination":true' in last
    assert "shutdown -h +45" in (tmp_path / "f2" / "run-user-data.sh").read_text()
    rec = json.loads((tmp_path / "cloud" / "ledger" / "i-f2.json").read_text())
    assert rec["type"] == "f2.6xlarge" and rec["price"] == 1.98 and rec["market"] == "on-demand"
    # a second launch is refused while the first exists
    r, log = _f2(tmp_path, "up", FAKE_OK="us-east-1a")
    assert r.returncode != 0 and "exists" in r.stderr
    # down terminates, and the session stays in the ledger
    r, log = _f2(tmp_path, "down")
    assert r.returncode == 0 and "TERMINATE" in log and "F2 sessions so far" in r.stdout
    assert "INSTANCE_ID=\n" in (tmp_path / "f2" / "run.env").read_text()


def test_limit_is_checked_before_a_launch(tmp_path):
    led = tmp_path / "cloud" / "ledger"
    led.mkdir(parents=True)
    (led / "i-old.json").write_text(json.dumps(
        {"instance": "i-old", "type": "f2.6xlarge", "market": "on-demand", "price": 1.98,
         "boot": 0, "last_alive": 14 * 3600}))                      # 14 h = $27.9
    (led / "i-worker.json").write_text(json.dumps(
        {"instance": "i-worker", "type": "c7a.16xlarge", "market": "spot", "price": 1.0,
         "boot": 0, "last_alive": 100 * 3600}))                     # not an F2: not counted
    r, log = _f2(tmp_path, "up", "--minutes", "120", FAKE_OK="us-east-1a")
    assert r.returncode != 0 and "limit of $30" in r.stderr
    assert not [line for line in log if line.startswith("RUN")]
    r, log = _f2(tmp_path, "up", "--minutes", "30", FAKE_OK="us-east-1a")
    assert r.returncode == 0, r.stderr


def test_policy_without_f2_says_so(tmp_path):
    r, log = _f2(tmp_path, "up", FAKE_DENY="1")
    assert r.returncode != 0 and "v6" in r.stderr
    assert len([line for line in log if line.startswith("RUN")]) == 1


def test_no_capacity_in_any_zone(tmp_path):
    r, log = _f2(tmp_path, "up")
    assert r.returncode != 0 and "no zone gave" in r.stderr
    assert len([line for line in log if line.startswith("RUN")]) == 4
    assert not (tmp_path / "cloud" / "ledger" / "i-f2.json").exists()


def test_session_evidence(tmp_path):
    """Stage 15: a session has a name, and its evidence is collected without being asked for:
    after an AFI load, at pull, and the termination record at down."""
    r, log = _f2(tmp_path, "up", "--minutes", "30", "--session", "s9", FAKE_OK="us-east-1a")
    assert r.returncode == 0, r.stderr
    env = tmp_path / "f2" / "run.env"
    assert "SESSION=s9\n" in env.read_text()
    ev = tmp_path / "f2" / "hw" / "s9" / "evidence"
    assert not ev.exists()
    r, log = _f2(tmp_path, "f2", "--config", "n16v3", "afi-load", "agfi-1")
    assert r.returncode == 0, r.stderr
    assert (ev / "launch.json").exists() and (ev / "repo.txt").read_text().startswith("commit ")
    assert [line for line in log if line.startswith("SSH") and line.endswith("bash -s")]   # the instance part
    r, log = _f2(tmp_path, "f2", "probe")                       # any other command: no collection
    assert "evidence" not in r.stderr
    r, log = _f2(tmp_path, "pull")
    assert r.returncode == 0 and "evidence (pull)" in r.stderr
    assert [line for line in log if "sha256sum > SHA256SUMS" in line]
    r, log = _f2(tmp_path, "down")
    assert r.returncode == 0, r.stderr
    t = json.loads((ev / "termination.json").read_text())
    assert t["instance_id"] == "i-f2" and t["instance_type"] == "f2.6xlarge" and t["state"] == "terminated"
    assert t["usd_per_hour"] == 1.98 and t["minutes"] >= 0
    assert "SESSION=\n" in env.read_text()
    # without --session the name is the launch time
    r, log = _f2(tmp_path, "up", FAKE_OK="us-east-1a")
    assert r.returncode == 0 and "SESSION=s20" in env.read_text()


def test_evidence_hashes_hold():
    """Stage 16: every stored F2 session matches its hash list (docs/evidence/)."""
    r = subprocess.run([os.sys.executable, str(ROOT / "benchmarks" / "evidence.py"), "check"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    for s, n in (("s1", 20), ("s2", 15), ("s3", 17)):
        assert f"{s}: " in r.stdout and f"{n} files match" in r.stdout
    assert "SHA256SUMS (made on the instance): 17 files match" in r.stdout


def test_stage23_iam_policy_adds_only_f2_12xlarge():
    """ADR-0033: the policy prepared for the owner differs from the one in force by one
    instance type."""
    import json
    d = ROOT / "fpga" / "aws_f2" / "iam"
    old = json.loads((d / "pulsar-f2-builder.json").read_text())
    new = json.loads((d / "pulsar-f2-builder.stage23.json").read_text())
    sid = "LaunchOnlyTaggedAllowedTypes"
    a, b = ({s["Sid"]: s for s in p["Statement"]} for p in (old, new))
    ta, tb = (x[sid]["Condition"]["StringEquals"]["ec2:InstanceType"] for x in (a, b))
    assert set(tb) - set(ta) == {"f2.12xlarge"} and set(ta) <= set(tb)
    a[sid]["Condition"]["StringEquals"]["ec2:InstanceType"] = tb
    assert a == b
