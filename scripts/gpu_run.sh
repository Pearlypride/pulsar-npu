#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# The GPU instance of stage 19 (ADR-0031): one g6.xlarge (NVIDIA L4; fallback g5.xlarge,
# A10G) on demand with the AWS Deep Learning AMI (PyTorch), tagged project=pulsar. PAID:
# $0.8048 per hour for g6.xlarge while it exists.
#
# Auto-stop as scripts/f2_run.sh: the instance powers itself off MIN minutes after boot and a
# power-off terminates it (volumes deleted with it); `down` terminates it at once.
#
#   scripts/gpu_run.sh up [--minutes N] [--session NAME] [--type g5.xlarge]
#                                       PAID: launch (zones tried in turn), wait for SSH
#   scripts/gpu_run.sh setup            this repository's software and the inputs of the run
#   scripts/gpu_run.sh run [args...]    benchmarks/gpu_llm.py run on the instance, detached;
#                                       follows its log until it ends
#   scripts/gpu_run.sh ssh [cmd...]
#   scripts/gpu_run.sh evidence [label] instance metadata, nvidia-smi, the repository's commit
#   scripts/gpu_run.sh pull             build/gpu/hw/ of the instance -> build/gpu/hw/ (SHA256SUMS
#                                       made on the instance, checked here)
#   scripts/gpu_run.sh status | down | spent
#
# Evidence, in build/gpu/hw/<session>/evidence/: instance.jsonl (the instance's own metadata
# service), nvidia-smi.<label>.txt, launch.json (EC2), repo.txt, termination.json.
#
# Environment: PULSAR_GPU_LIMIT (default 10, $ for all GPU sessions in the ledger),
# PULSAR_GPU_ZONES, PULSAR_GPU_AMI.
# shellcheck disable=SC1090
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AWS_PROFILE=${AWS_PROFILE:-pulsar} AWS_REGION=${AWS_REGION:-us-east-1}
AMI=${PULSAR_GPU_AMI:-ami-012ba162b9cd2729c}   # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04) 20260427
LOGIN=ubuntu
TYPES="g6.xlarge g5.xlarge"
ZONES=${PULSAR_GPU_ZONES:-us-east-1a us-east-1b us-east-1c us-east-1d us-east-1f}
LIMIT=${PULSAR_GPU_LIMIT:-10}
DISK_GB=60
GP3_GB_MONTH=0.08
IPV4_HOUR=0.005
KEY=$HOME/.ssh/pulsar_f2
DIR=${PULSAR_GPU_DIR:-$ROOT/build/gpu}
STATE=$DIR/run.env
LEDGER=${PULSAR_CLOUD_DIR:-$ROOT/build/cloud}/ledger
TAG='{Key=project,Value=pulsar}'
REMOTE=pulsar
PY=/opt/pytorch/bin/python
mkdir -p "$DIR" "$LEDGER"

INSTANCE_ID="" SG_ID="" BOOT=0 DEADLINE=0 PRICE=0.8048 AZ="" SESSION="" TYPE=g6.xlarge
[ -f "$STATE" ] && source "$STATE"
say() { echo "gpu_run: $*" >&2; }
die() { say "$*"; exit 1; }
iid() { [ -n "$INSTANCE_ID" ] || die "no instance (up first)"; echo "$INSTANCE_ID"; }
save() { printf 'INSTANCE_ID=%s\nSG_ID=%s\nBOOT=%s\nDEADLINE=%s\nPRICE=%s\nAZ=%s\nSESSION=%s\nTYPE=%s\n' \
           "$INSTANCE_ID" "$SG_ID" "$BOOT" "$DEADLINE" "$PRICE" "$AZ" "$SESSION" "$TYPE" > "$STATE"; }
state() { aws ec2 describe-instances --instance-ids "$1" \
            --query 'Reservations[0].Instances[0].State.Name' --output text 2> /dev/null || echo none; }
ip() { aws ec2 describe-instances --instance-ids "$(iid)" \
         --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$DIR/known_hosts"
          -o ServerAliveInterval=30 -o ConnectTimeout=15 -o LogLevel=ERROR)
my_ip() { curl -sS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]'; }
od_price() {   # type
  aws pricing get-products --region us-east-1 --service-code AmazonEC2 --filters \
    "Type=TERM_MATCH,Field=instanceType,Value=$1" "Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)" \
    Type=TERM_MATCH,Field=operatingSystem,Value=Linux Type=TERM_MATCH,Field=tenancy,Value=Shared \
    Type=TERM_MATCH,Field=preInstalledSw,Value=NA Type=TERM_MATCH,Field=capacitystatus,Value=Used \
    --query 'PriceList[0]' --output text 2> /dev/null | python3 -c '
import json, sys
t = json.loads(sys.stdin.read())["terms"]["OnDemand"]
d = next(iter(next(iter(t.values()))["priceDimensions"].values()))
print(d["pricePerUnit"]["USD"].rstrip("0"))' 2> /dev/null || echo 1.006
}
ledger() {   # last_alive
  printf '{"instance":"%s","type":"%s","market":"on-demand","price":%s,"boot":%s,"last_alive":%s}\n' \
    "$INSTANCE_ID" "$TYPE" "$PRICE" "$BOOT" "$1" > "$LEDGER/$INSTANCE_ID.json"
}
alive_until() {
  local now; now=$(date +%s)
  case $(state "$INSTANCE_ID") in
    pending|running|stopping|shutting-down) echo "$now" ;;
    *) [ "$now" -lt "$DEADLINE" ] && echo "$now" || echo "$DEADLINE" ;;
  esac
}
spent() {    # hours and $ of every GPU session in the ledger (instance + disk + IPv4)
  python3 - "$LEDGER" "$TYPES" "$DISK_GB" "$GP3_GB_MONTH" "$IPV4_HOUR" <<'EOF'
import json, pathlib, sys
d, types = pathlib.Path(sys.argv[1]), sys.argv[2].split()
disk, gbm, ipv4 = map(float, sys.argv[3:])
h = c = 0.0
for f in d.glob("i-*.json"):
    r = json.loads(f.read_text())
    if r["type"] not in types:
        continue
    t = (r["last_alive"] - r["boot"]) / 3600
    h += t
    c += t * (r["price"] + ipv4 + disk * gbm / 730)
print(f"{h:.2f} {c:.2f}")
EOF
}
allow_my_ip() {
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$(my_ip)/32,Description=pulsar-ssh}]" \
    > /dev/null 2>&1 || true
}
rsh() { ssh "${SSH_OPTS[@]}" "$LOGIN@$(ip)" "$@"; }

evidence() {   # label
  local label=${1:-manual} s=${SESSION:-adhoc} e
  [ -n "$INSTANCE_ID" ] || { say "evidence: no instance"; return 0; }
  e=$DIR/hw/$s/evidence; mkdir -p "$e"
  rsh "bash -s" << EVIDENCE || say "evidence: the instance part failed"
set -u
e=\$HOME/$REMOTE/build/gpu/hw/$s/evidence; mkdir -p "\$e"; cd "\$e"
T=\$(curl -sS -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
m() { curl -sS -m 5 -H "X-aws-ec2-metadata-token: \$T" "http://169.254.169.254/latest/meta-data/\$1"; }
printf '{"label":"%s","collected_utc":"%s","instance_id":"%s","instance_type":"%s","availability_zone":"%s","ami_id":"%s","kernel":"%s"}\n' \
  "$label" "\$(date -u +%FT%TZ)" "\$(m instance-id)" "\$(m instance-type)" "\$(m placement/availability-zone)" \
  "\$(m ami-id)" "\$(uname -r)" >> instance.jsonl
{ date -u +%FT%TZ; nvidia-smi; nvidia-smi --query-gpu=name,driver_version,vbios_version,pci.bus_id,memory.total,clocks.max.sm,power.limit --format=csv; } \
  > "nvidia-smi.$label.txt" 2>&1
true
EVIDENCE
  aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --output json \
    --query 'Reservations[0].Instances[0].{instance_id:InstanceId,instance_type:InstanceType,availability_zone:Placement.AvailabilityZone,ami_id:ImageId,launch_time:LaunchTime,state:State.Name}' \
    > "$e/launch.json" 2> /dev/null || say "evidence: describe-instances failed"
  aws ec2 describe-images --image-ids "$AMI" --output json \
    --query 'Images[0].{ami_id:ImageId,name:Name,owner_alias:ImageOwnerAlias,creation_date:CreationDate}' \
    > "$e/ami.json" 2> /dev/null || say "evidence: describe-images failed"
  { echo "commit $(git -C "$ROOT" rev-parse HEAD 2> /dev/null)"
    echo "modified files: $(git -C "$ROOT" status --porcelain 2> /dev/null | wc -l)"
    git -C "$ROOT" status --porcelain 2> /dev/null; } > "$e/repo.txt"
  # only the files made here: the instance's own files (instance.jsonl, nvidia-smi.*) stay as it wrote them
  (cd "$e" && rsync -a -e "ssh ${SSH_OPTS[*]}" launch.json ami.json repo.txt "$LOGIN@$(ip):$REMOTE/build/gpu/hw/$s/evidence/") 2> /dev/null ||
    say "evidence: copy to the instance failed"
  say "evidence ($label) in build/gpu/hw/$s/evidence"
}

case ${1:-status} in
  up)
    MIN=90 NEWSESSION="" WANT=""
    shift
    while [ $# -gt 0 ]; do
      case $1 in
        --minutes) MIN=${2:?minutes}; shift 2 ;;
        --session) NEWSESSION=${2:?name}; shift 2 ;;
        --type) WANT=${2:?type}; shift 2 ;;
        *) die "up: unknown argument $1" ;;
      esac
    done
    [ -n "$INSTANCE_ID" ] && [ "$(state "$INSTANCE_ID")" != terminated ] && [ "$(state "$INSTANCE_ID")" != none ] &&
      die "instance $INSTANCE_ID exists ($(state "$INSTANCE_ID")); down first"
    read -r H C < <(spent)
    [ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C pulsar-f2 -f "$KEY"
    aws ec2 describe-key-pairs --key-names pulsar-f2 > /dev/null 2>&1 ||
      aws ec2 import-key-pair --key-name pulsar-f2 --public-key-material "fileb://$KEY.pub" \
        --tag-specifications "ResourceType=key-pair,Tags=[$TAG]" > /dev/null
    VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
    SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values=pulsar-f2-ssh \
              Name=vpc-id,Values="$VPC" --query 'SecurityGroups[0].GroupId' --output text)
    if [ "$SG_ID" = None ]; then
      SG_ID=$(aws ec2 create-security-group --group-name pulsar-f2-ssh --vpc-id "$VPC" \
                --description "PULSAR F2 instances: SSH from one address" \
                --tag-specifications "ResourceType=security-group,Tags=[$TAG]" \
                --query GroupId --output text)
    fi
    allow_my_ip
    printf '#!/bin/bash\n# PULSAR GPU instance: hard power-off deadline (= terminate)\nshutdown -h +%s\n' "$MIN" > "$DIR/run-user-data.sh"
    BDM="[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$DISK_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]"
    INSTANCE_ID=""
    for TYPE in ${WANT:-$TYPES}; do
      PRICE=$(od_price "$TYPE")
      python3 -c "import sys; s, p, m, l = map(float, sys.argv[1:]); sys.exit(0 if s + p * m / 60 <= l else 1)" \
        "$C" "$PRICE" "$MIN" "$LIMIT" ||
        die "GPU sessions so far \$$C ($H h); $MIN more minutes of $TYPE at \$$PRICE/h would pass the limit of \$$LIMIT. Not starting."
      for z in $ZONES; do
        say "asking for $TYPE in $z (\$$PRICE/h, power-off after $MIN min)"
        if INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --count 1 \
             --key-name pulsar-f2 --security-group-ids "$SG_ID" --placement "AvailabilityZone=$z" \
             --block-device-mappings "$BDM" --instance-initiated-shutdown-behavior terminate \
             --user-data "file://$DIR/run-user-data.sh" \
             --tag-specifications "ResourceType=instance,Tags=[$TAG,{Key=Name,Value=pulsar-gpu-run}]" \
                                  "ResourceType=volume,Tags=[$TAG]" \
             --query 'Instances[0].InstanceId' --output text 2> "$DIR/run-launch.err"); then
          AZ=$z; break 2
        fi
        INSTANCE_ID=""
        grep -q UnauthorizedOperation "$DIR/run-launch.err" &&
          die "the IAM policy does not allow $TYPE: apply fpga/aws_f2/iam/pulsar-f2-builder.json (v6)"
        say "  $z: $(grep -oE '\(([A-Za-z.]+)\)' "$DIR/run-launch.err" | head -1)"
      done
    done
    [ -n "$INSTANCE_ID" ] || die "no zone gave a GPU instance (last error: $(tail -1 "$DIR/run-launch.err"))"
    BOOT=$(date +%s); DEADLINE=$((BOOT + MIN * 60)); SESSION=${NEWSESSION:-$(date -u +g%Y%m%d-%H%M)}
    save; ledger "$BOOT"
    say "launched $INSTANCE_ID ($TYPE) in $AZ; waiting for running"
    aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
    for _ in $(seq 60); do rsh true 2> /dev/null && break; sleep 5; done
    ledger "$(date +%s)"
    say "running at $(ip); power-off deadline $(date -d "@$DEADLINE" +%H:%M:%S)"
    ;;
  setup)
    H=$(ip)
    rsh "mkdir -p $REMOTE/benchmarks/results $REMOTE/build/gpu/hw"
    rsync -a --delete --exclude __pycache__ -e "ssh ${SSH_OPTS[*]}" "$ROOT/sw" "$ROOT/pyproject.toml" "$LOGIN@$H:$REMOTE/"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$ROOT/benchmarks/gpu_llm.py" "$LOGIN@$H:$REMOTE/benchmarks/"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$ROOT"/benchmarks/results/gpu_inputs*.json "$LOGIN@$H:$REMOTE/benchmarks/results/"
    rsh "set -e; cd $REMOTE
      $PY -c 'import torch; assert torch.cuda.is_available(); print(\"torch\", torch.__version__, torch.cuda.get_device_name(0))'
      $PY -m pip install -q --disable-pip-version-check bitsandbytes > ~/bnb.log 2>&1 || echo 'bitsandbytes did not install (int8 mode will be dropped)'
      $PY -c 'import bitsandbytes; print(\"bitsandbytes\", bitsandbytes.__version__)' 2>&1 | tail -1
      nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"
    evidence setup || true
    ledger "$(date +%s)"
    ;;
  run)
    shift
    s=${SESSION:-adhoc}
    rsh "cd $REMOTE && mkdir -p build/gpu/hw/$s/logs && { test -f build/gpu/hw/$s/logs/run.log ||
         { nohup setsid $PY benchmarks/gpu_llm.py run --out build/gpu/hw/$s $* > build/gpu/hw/$s/logs/run.log 2>&1 < /dev/null; echo \"RUN DONE rc=\$?\" >> build/gpu/hw/$s/logs/run.log; } > /dev/null 2>&1 & }"
    until rsh "grep -q 'RUN DONE' $REMOTE/build/gpu/hw/$s/logs/run.log" 2> /dev/null; do sleep 20; ledger "$(date +%s)"; done
    rsh "grep -vE '^\s*$' $REMOTE/build/gpu/hw/$s/logs/run.log | tail -12"
    ledger "$(date +%s)"
    rsh "grep -q 'RUN DONE rc=0' $REMOTE/build/gpu/hw/$s/logs/run.log"
    ;;
  ssh) shift; rsh "$@" ;;
  evidence) evidence "${2:-manual}" ;;
  pull)
    s=${SESSION:-adhoc}
    evidence pull || true
    rsh "cd $REMOTE/build/gpu/hw/$s 2> /dev/null && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS" ||
      say "no session directory build/gpu/hw/$s on the instance: no SHA256SUMS"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$LOGIN@$(ip):$REMOTE/build/gpu/hw/" "$DIR/hw/"
    if [ -f "$DIR/hw/$s/SHA256SUMS" ]; then
      (cd "$DIR/hw/$s" && sha256sum -c --quiet SHA256SUMS) &&
        say "SHA256SUMS of $s: $(wc -l < "$DIR/hw/$s/SHA256SUMS") files match"
    fi
    ledger "$(date +%s)"; ls "$DIR/hw"
    ;;
  status)
    [ -n "$INSTANCE_ID" ] || { echo "no GPU instance"; read -r H C < <(spent); echo "GPU sessions so far: $H h, \$$C of \$$LIMIT"; exit 0; }
    st=$(state "$INSTANCE_ID"); ledger "$(alive_until)"
    read -r H C < <(spent)
    echo "instance: $INSTANCE_ID ($TYPE, $AZ) $st; power-off in $(( (DEADLINE - $(date +%s)) / 60 )) min"
    echo "GPU sessions so far: $H h, \$$C of \$$LIMIT"
    ;;
  down)
    st=$(state "$(iid)")
    if [ "$st" != terminated ] && [ "$st" != none ]; then
      aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" \
        --query 'TerminatingInstances[0].CurrentState.Name' --output text
      ledger "$(date +%s)"
      aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
    else
      ledger "$(alive_until)"
    fi
    read -r H C < <(spent)
    echo "terminated $INSTANCE_ID: session $(python3 -c "import json, sys; r = json.load(open(sys.argv[1])); t = (r['last_alive'] - r['boot']) / 3600; print(f'{t * 60:.0f} min, \${t * r[\"price\"]:.2f} at \${r[\"price\"]}/h')" "$LEDGER/$INSTANCE_ID.json")"
    echo "GPU sessions so far: $H h, \$$C of \$$LIMIT (with disk and IPv4)"
    if [ -n "$SESSION" ]; then
      mkdir -p "$DIR/hw/$SESSION/evidence"
      python3 -c "import json, sys, time; r = json.load(open(sys.argv[1])); t = (r['last_alive'] - r['boot']) / 3600; print(json.dumps({'instance_id': r['instance'], 'instance_type': r['type'], 'state': sys.argv[2], 'boot_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(r['boot'])), 'terminated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(r['last_alive'])), 'minutes': round(t * 60, 1), 'usd_per_hour': r['price'], 'usd': round(t * r['price'], 2)}, indent=1))" \
        "$LEDGER/$INSTANCE_ID.json" "$(state "$INSTANCE_ID")" > "$DIR/hw/$SESSION/evidence/termination.json"
    fi
    INSTANCE_ID=""; SESSION=""; save
    ;;
  spent) read -r H C < <(spent); echo "GPU sessions so far: $H h, \$$C of \$$LIMIT" ;;
  *) sed -n 2,26p "$0"; exit 1 ;;
esac
