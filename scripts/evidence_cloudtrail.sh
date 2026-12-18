#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# READ-ONLY: the launch and termination of the F2 and GPU session instances as CloudTrail recorded
# them (docs/evidence/). Needs cloudtrail:LookupEvents (fpga/aws_f2/iam/pulsar-f2-builder.json,
# stage 16); CloudTrail's event history keeps 90 days.
#
#   scripts/evidence_cloudtrail.sh            -> docs/evidence/cloudtrail/<instance>.json
#
# Kept: the CloudTrail event id, name, time and region, the instance id, type, image and zone,
# the state change of a termination. Dropped: the user, access key id, source IP address,
# user agent, request id, client token, user data and the rest of the request.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AWS_PROFILE=${AWS_PROFILE:-pulsar} AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}
OUT="$ROOT/docs/evidence/cloudtrail"
mkdir -p "$OUT"
for i in i-0b576f67fd740b8ea i-0fd1f59927bc7e672 i-0063881d31df4381e i-0216f1a9d6ba71a14 i-049f3fc234170c004 i-01f587b91058eeee3 i-084e0913bfb299025 i-0621b25f95505b8b4 i-002b89d74b4fc2e48 i-00e8a27fe2e5d8534 i-0ead96160346451c6; do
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
    rec = {"event": e["EventName"], "time_utc": ev["eventTime"], "event_id": ev["eventID"],
           "region": ev["awsRegion"], "error": ev.get("errorCode"), "instance_id": inst}
    for it in ((ev.get("responseElements") or {}).get("instancesSet") or {}).get("items", []):
        if it.get("instanceId") != inst:
            continue
        if it.get("instanceType"):
            rec["instance_type"] = it["instanceType"]
            rec["image_id"] = it.get("imageId")
            rec["availability_zone"] = (it.get("placement") or {}).get("availabilityZone")
        if it.get("currentState"):
            rec["state"] = it["previousState"]["name"] + " -> " + it["currentState"]["name"]
    keep.append(rec)
print(json.dumps(sorted(keep, key=lambda r: r["time_utc"]), indent=1))
' "$i" > "$OUT/$i.json"
  echo "$i: $(grep -c '"event"' "$OUT/$i.json") events"
done
