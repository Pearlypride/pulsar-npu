# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors

"""scripts/cloud.sh against a fake `aws` (no AWS, nothing is launched): the worker never
moves to on-demand unless the command says --ondemand (stage 11, ADR-0023 amendment)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# A fake AWS CLI. Spot launches fail for lack of capacity; an on-demand launch is recorded
# and then refused too, so the script stops before it would wait for a machine.
FAKE_AWS = r"""#!/bin/bash
a="$*"
case "$a" in
  *run-instances*)
    t=$(sed -E 's/.*--instance-type ([^ ]+).*/\1/' <<< "$a")
    if [[ "$a" == *MarketType* ]]; then
      echo "RUN spot $t" >> "$FAKE_LOG"
      echo "An error occurred (InsufficientInstanceCapacity) when calling the RunInstances operation" >&2
    else
      echo "RUN on-demand $t" >> "$FAKE_LOG"
      echo "An error occurred (VcpuLimitExceeded) when calling the RunInstances operation" >&2
    fi
    exit 254 ;;
  *get-service-quota*) echo "${FAKE_QUOTA:-64}.0" ;;
  *"pricing get-products"*)
    echo '{"terms":{"OnDemand":{"x":{"priceDimensions":{"y":{"pricePerUnit":{"USD":"3.2800000000"}}}}}}}' ;;
  *describe-spot-price-history*) echo 0.93 ;;
  *describe-vpcs*) echo vpc-1 ;;
  *describe-subnets*) echo subnet-1 ;;
  *describe-images*) echo ami-1 ;;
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
    for f in bin_.iterdir():
        f.chmod(0o755)
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True, exist_ok=True)
    work = tmp_path / "cloud"
    work.mkdir(exist_ok=True)
    (work / "state.env").write_text("VOL_ID=vol-1\nVOL_CREATED=0\nAZ=us-east-1a\nSG_ID=sg-1\nINSTANCE_ID=\n")
    log = tmp_path / "aws.log"
    log.write_text("")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("PULSAR_", "AWS_"))}
    e.update(PATH=f"{bin_}:{e['PATH']}", HOME=str(home), PULSAR_CLOUD_DIR=str(work), FAKE_LOG=str(log), **env)
    r = subprocess.run([str(ROOT / "scripts" / "cloud.sh"), *args], env=e, capture_output=True, text=True,
                       timeout=120)
    return r, log.read_text().split("\n")[:-1], work


def test_no_spot_capacity_does_not_fall_back_to_on_demand(tmp_path):
    """The case of stage 10: the worker is gone (idle stop, interruption), the next command
    finds no spot capacity. It must step down on spot and then fail, never go on-demand."""
    r, runs, _ = _cloud(tmp_path, "--size", "16xl", "up")
    assert r.returncode != 0
    assert runs == ["RUN spot c7a.16xlarge", "RUN spot c7a.8xlarge", "RUN spot c7a.4xlarge"]
    assert "--ondemand" in r.stderr and "Nothing was started" in r.stderr


def test_spot_quota_too_small_does_not_fall_back_to_on_demand(tmp_path):
    r, runs, _ = _cloud(tmp_path, "--size", "8xl", "up", FAKE_QUOTA="16")
    assert r.returncode != 0
    assert runs == ["RUN spot c7a.4xlarge"]          # 8xl is skipped without a launch attempt
    assert "spot quota is 16" in r.stderr


def test_market_variable_alone_is_not_enough(tmp_path):
    r, runs, _ = _cloud(tmp_path, "up", PULSAR_CLOUD_MARKET="on-demand")
    assert r.returncode != 0 and runs == []
    assert "--ondemand" in r.stderr


def test_ondemand_flag_warns_and_limits_the_time(tmp_path):
    r, runs, work = _cloud(tmp_path, "--ondemand", "up")
    assert runs == ["RUN spot c7a.4xlarge", "RUN on-demand c7a.4xlarge"]
    assert "WARNING: ON-DEMAND c7a.4xlarge at $3.28/h" in r.stderr
    assert "powers itself off after 2 h, at most $6.56" in r.stderr
    ud = (work / "user-data.sh").read_text()        # what the on-demand machine would boot with
    assert "MAX_HOURS=2\n" in ud and "MARKET=on-demand" in ud
