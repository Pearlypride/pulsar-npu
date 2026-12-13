#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# READ-ONLY: the launch and termination of the F2 session instances as CloudTrail recorded
# them (docs/evidence/). Needs cloudtrail:LookupEvents (fpga/aws_f2/iam/pulsar-f2-builder.json,
# stage 16); CloudTrail's event history keeps 90 days.
#
#   scripts/evidence_cloudtrail.sh            -> docs/evidence/cloudtrail/<instance>.json
#
# Only the event name, its time, the instance id, type and zone are kept: no user name, no
# access key id, no source IP address, no request id.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AWS_PROFILE=${AWS_PROFILE:-pulsar} AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}
OUT="$ROOT/docs/evidence/cloudtrail"
mkdir -p "$OUT"
for i in i-0b576f67fd740b8ea i-0fd1f59927bc7e672 i-0063881d31df4381e; do
  aws cloudtrail lookup-events --lookup-attributes "AttributeKey=ResourceName,AttributeValue=$i" \
      --output json |
    python3 -c '
import json, sys
inst = sys.argv[1]
keep = []
for e in json.load(sys.stdin)["Events"]:
    if e["EventName"] not in ("RunInstances", "TerminateInstances", "StopInstances"):
        continue
    ev = json.loads(e["CloudTrailEvent"])
    rec = {"event": e["EventName"], "time_utc": ev["eventTime"], "instance_id": inst}
    for it in ((ev.get("responseElements") or {}).get("instancesSet") or {}).get("items", []):
        if it.get("instanceId") == inst:
            rec["instance_type"] = it.get("instanceType")
            rec["availability_zone"] = (it.get("placement") or {}).get("availabilityZone")
    keep.append(rec)
print(json.dumps(sorted(keep, key=lambda r: r["time_utc"]), indent=1))
' "$i" > "$OUT/$i.json"
  echo "$i: $(grep -c '"event"' "$OUT/$i.json") events"
done
