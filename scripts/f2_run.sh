#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# The F2 run instance (stage 13, docs/f2-bringup.md step 5): one f2.6xlarge with the FPGA
# Developer AMI, tagged project=pulsar. PAID: about $2 per hour while it exists.
#
# Auto-stop: the instance powers itself off DEADLINE minutes after boot (cloud-init runs
# `shutdown -h`), and a power-off terminates it (shutdown behaviour "terminate", volumes
# deleted with it). `down` terminates it at once. Nothing is left running or stored.
#
#   scripts/f2_run.sh up [--minutes N] [--session NAME]
#                                         PAID: launch (zones tried in turn), wait for SSH
#   scripts/f2_run.sh setup               AWS FPGA tools, Python, this repository's host software
#   scripts/f2_run.sh f2 <args...>        sudo pulsar-f2 <args> on the instance
#   scripts/f2_run.sh ssh [cmd...]
#   scripts/f2_run.sh extend <minutes>    new power-off deadline, counted from now
#   scripts/f2_run.sh evidence [label]    record what ran where (below); done by itself after
#                                         every `f2 afi-load`, at `pull` and at `down`
#   scripts/f2_run.sh pull                build/f2/hw/ of the instance -> build/f2/hw/
#   scripts/f2_run.sh status              state, minutes left, cost so far
#   scripts/f2_run.sh down                terminate, cost of the session
#   scripts/f2_run.sh spent               F2 sessions so far against the limit
#
# Evidence of a session (stage 15), in build/f2/hw/<session>/evidence/ next to the raw results:
#   instance.jsonl                 instance id, type, zone, AMI from the instance's own
#                                  metadata service, kernel, time (one line per collection)
#   fpga-describe-local-image.*.txt  the loaded AFI as the card reports it, with metrics
#   lspci.txt                      the FPGA's PCI functions
#   launch.json                    launch time and state of the instance as EC2 reports them
#   afi.*.json                     the AFI as EC2 describes it (no account id)
#   repo.txt                       commit of this repository, modified files
#   termination.json               when the instance was terminated, minutes, price, cost
# and build/f2/hw/<session>/SHA256SUMS: hashes of every raw file and evidence file, made on
# the instance at `pull` and checked on this machine after the copy.
#
# Environment: PULSAR_F2_LIMIT (default 30, $ for all F2 sessions in the ledger),
# PULSAR_F2_ZONES, PULSAR_F2_AMI / PULSAR_F2_USER (as scripts/f2_instance.sh);
# PULSAR_F2_DIR / PULSAR_CLOUD_DIR: state and ledger directories (tests).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AWS_PROFILE=${AWS_PROFILE:-pulsar} AWS_REGION=${AWS_REGION:-us-east-1}
AMI=${PULSAR_F2_AMI:-ami-0ade775ce1137d8d3}     # FPGA Developer AMI 1.19.3 (Rocky 8.10)
LOGIN=${PULSAR_F2_USER:-rocky}
TYPE=f2.6xlarge
ZONES=${PULSAR_F2_ZONES:-us-east-1a us-east-1b us-east-1c us-east-1d}
LIMIT=${PULSAR_F2_LIMIT:-30}
FALLBACK_PRICE=1.98
DISK_GB=130                 # the AMI's two volumes (120 + 10 GB gp3)
GP3_GB_MONTH=0.08
IPV4_HOUR=0.005
KEY=$HOME/.ssh/pulsar_f2
DIR=${PULSAR_F2_DIR:-$ROOT/build/f2}
STATE=$DIR/run.env
LEDGER=${PULSAR_CLOUD_DIR:-$ROOT/build/cloud}/ledger
TAG='{Key=project,Value=pulsar}'
REMOTE=pulsar
mkdir -p "$DIR" "$LEDGER"

INSTANCE_ID="" SG_ID="" BOOT=0 DEADLINE=0 PRICE=$FALLBACK_PRICE AZ="" SESSION=""
# shellcheck disable=SC1090
[ -f "$STATE" ] && source "$STATE"
say() { echo "f2_run: $*" >&2; }
die() { say "$*"; exit 1; }
iid() { [ -n "$INSTANCE_ID" ] || die "no instance (up first)"; echo "$INSTANCE_ID"; }
save() { printf 'INSTANCE_ID=%s\nSG_ID=%s\nBOOT=%s\nDEADLINE=%s\nPRICE=%s\nAZ=%s\nSESSION=%s\n' \
           "$INSTANCE_ID" "$SG_ID" "$BOOT" "$DEADLINE" "$PRICE" "$AZ" "$SESSION" > "$STATE"; }
state() { aws ec2 describe-instances --instance-ids "$1" \
            --query 'Reservations[0].Instances[0].State.Name' --output text 2> /dev/null || echo none; }
ip() { aws ec2 describe-instances --instance-ids "$(iid)" \
         --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$DIR/known_hosts"
          -o ServerAliveInterval=30 -o ConnectTimeout=15 -o LogLevel=ERROR)
my_ip() { curl -sS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]'; }
od_price() {
  aws pricing get-products --region us-east-1 --service-code AmazonEC2 --filters \
    "Type=TERM_MATCH,Field=instanceType,Value=$TYPE" "Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)" \
    Type=TERM_MATCH,Field=operatingSystem,Value=Linux Type=TERM_MATCH,Field=tenancy,Value=Shared \
    Type=TERM_MATCH,Field=preInstalledSw,Value=NA Type=TERM_MATCH,Field=capacitystatus,Value=Used \
    --query 'PriceList[0]' --output text 2> /dev/null | python3 -c '
import json, sys
t = json.loads(sys.stdin.read())["terms"]["OnDemand"]
d = next(iter(next(iter(t.values()))["priceDimensions"].values()))
print(d["pricePerUnit"]["USD"].rstrip("0"))' 2> /dev/null || echo "$FALLBACK_PRICE"
}
# The ledger of scripts/cloud.sh: one record per instance, so the month's total counts F2.
ledger() {   # last_alive
  printf '{"instance":"%s","type":"%s","market":"on-demand","price":%s,"boot":%s,"last_alive":%s}\n' \
    "$INSTANCE_ID" "$TYPE" "$PRICE" "$BOOT" "$1" > "$LEDGER/$INSTANCE_ID.json"
}
alive_until() {  # now, or the moment the instance stopped being billed
  local now; now=$(date +%s)
  case $(state "$INSTANCE_ID") in
    pending|running|stopping|shutting-down) echo "$now" ;;
    *) [ "$now" -lt "$DEADLINE" ] && echo "$now" || echo "$DEADLINE" ;;
  esac
}
spent() {    # hours and $ of every F2 session in the ledger (instance + disks + IPv4)
  python3 - "$LEDGER" "$TYPE" "$DISK_GB" "$GP3_GB_MONTH" "$IPV4_HOUR" <<'EOF'
import json, pathlib, sys
d, typ = pathlib.Path(sys.argv[1]), sys.argv[2]
disk, gbm, ipv4 = map(float, sys.argv[3:])
h = c = 0.0
for f in d.glob("i-*.json"):
    r = json.loads(f.read_text())
    if r["type"] != typ:
        continue
    t = (r["last_alive"] - r["boot"]) / 3600
    h += t
    c += t * (r["price"] + ipv4 + disk * gbm / 730)
print(f"{h:.2f} {c:.2f}")
EOF
}
allow_my_ip() {
  local me; me=$(my_ip)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$me/32,Description=pulsar-ssh}]" \
    > /dev/null 2>&1 || true
}
rsh() { ssh "${SSH_OPTS[@]}" "$LOGIN@$(ip)" "$@"; }

# Evidence of the session (see the head of the file). Never fails the command it rides on.
evidence() {   # label
  local label=${1:-manual} s=${SESSION:-adhoc} e agfi
  [ -n "$INSTANCE_ID" ] || { say "evidence: no instance"; return 0; }
  e=$DIR/hw/$s/evidence; mkdir -p "$e"
  rsh "bash -s" << EVIDENCE || say "evidence: the instance part failed"
set -u
e=\$HOME/$REMOTE/build/f2/hw/$s/evidence; mkdir -p "\$e"; cd "\$e"
T=\$(curl -sS -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
m() { curl -sS -m 5 -H "X-aws-ec2-metadata-token: \$T" "http://169.254.169.254/latest/meta-data/\$1"; }
printf '{"label":"%s","collected_utc":"%s","instance_id":"%s","instance_type":"%s","availability_zone":"%s","ami_id":"%s","kernel":"%s"}\n' \
  "$label" "\$(date -u +%FT%TZ)" "\$(m instance-id)" "\$(m instance-type)" "\$(m placement/availability-zone)" \
  "\$(m ami-id)" "\$(uname -r)" >> instance.jsonl
{ date -u +%FT%TZ; sudo env PATH=\$PATH:/usr/local/bin fpga-describe-local-image -S 0 -H -M; } \
  > "fpga-describe-local-image.$label.txt" 2>&1
lspci -nn -d 1d0f: > lspci.txt 2>&1
true
EVIDENCE
  aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --output json \
    --query 'Reservations[0].Instances[0].{instance_id:InstanceId,instance_type:InstanceType,availability_zone:Placement.AvailabilityZone,ami_id:ImageId,launch_time:LaunchTime,state:State.Name}' \
    > "$e/launch.json" 2> /dev/null || say "evidence: describe-instances failed"
  agfi=$(rsh "grep -ohE 'agfi-[0-9a-f]+' $REMOTE/build/f2/hw/$s/evidence/fpga-describe-local-image.$label.txt | head -1" 2> /dev/null || true)
  if [ -n "$agfi" ]; then
    aws ec2 describe-fpga-images --filters "Name=fpga-image-global-id,Values=$agfi" --output json \
      --query 'FpgaImages[0].{fpga_image_id:FpgaImageId,fpga_image_global_id:FpgaImageGlobalId,name:Name,state:State.Code,shell_version:ShellVersion,pci_id:PciId,create_time:CreateTime,update_time:UpdateTime}' \
      > "$e/afi.$agfi.json" 2> /dev/null || say "evidence: describe-fpga-images failed"
  fi
  { echo "commit $(git -C "$ROOT" rev-parse HEAD 2> /dev/null)"
    echo "modified files: $(git -C "$ROOT" status --porcelain 2> /dev/null | wc -l)"
    git -C "$ROOT" status --porcelain 2> /dev/null; } > "$e/repo.txt"
  # the files made here go to the instance, so that its SHA256SUMS covers them
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$e/" "$LOGIN@$(ip):$REMOTE/build/f2/hw/$s/evidence/" 2> /dev/null ||
    say "evidence: copy to the instance failed"
  say "evidence ($label) in build/f2/hw/$s/evidence"
}

case ${1:-status} in
  up)
    MIN=120 NEWSESSION=""
    shift
    while [ $# -gt 0 ]; do
      case $1 in
        --minutes) MIN=${2:?minutes}; shift 2 ;;
        --session) NEWSESSION=${2:?name}; shift 2 ;;
        *) die "up: unknown argument $1" ;;
      esac
    done
    [ -n "$INSTANCE_ID" ] && [ "$(state "$INSTANCE_ID")" != terminated ] && [ "$(state "$INSTANCE_ID")" != none ] &&
      die "instance $INSTANCE_ID exists ($(state "$INSTANCE_ID")); down first"
    PRICE=$(od_price)
    read -r H C < <(spent)
    python3 -c "import sys; s, p, m, l = map(float, sys.argv[1:]); sys.exit(0 if s + p * m / 60 <= l else 1)" \
      "$C" "$PRICE" "$MIN" "$LIMIT" ||
      die "F2 sessions so far \$$C ($H h); $MIN more minutes at \$$PRICE/h would pass the limit of \$$LIMIT. Not starting."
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
    printf '#!/bin/bash\n# PULSAR F2 run instance: hard power-off deadline (= terminate)\nshutdown -h +%s\n' "$MIN" > "$DIR/run-user-data.sh"
    BDM='[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":120,"VolumeType":"gp3","DeleteOnTermination":true}},{"DeviceName":"/dev/sdb","Ebs":{"VolumeSize":10,"VolumeType":"gp3","DeleteOnTermination":true}}]'
    INSTANCE_ID=""
    for z in $ZONES; do
      say "asking for $TYPE in $z (\$$PRICE/h, power-off after $MIN min)"
      if INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --count 1 \
           --key-name pulsar-f2 --security-group-ids "$SG_ID" --placement "AvailabilityZone=$z" \
           --block-device-mappings "$BDM" --instance-initiated-shutdown-behavior terminate \
           --user-data "file://$DIR/run-user-data.sh" \
           --tag-specifications "ResourceType=instance,Tags=[$TAG,{Key=Name,Value=pulsar-f2-run}]" \
                                "ResourceType=volume,Tags=[$TAG]" \
           --query 'Instances[0].InstanceId' --output text 2> "$DIR/run-launch.err"); then
        AZ=$z; break
      fi
      INSTANCE_ID=""
      grep -q UnauthorizedOperation "$DIR/run-launch.err" &&
        die "the IAM policy does not allow $TYPE: apply fpga/aws_f2/iam/pulsar-f2-builder.json (v6)"
      say "  $z: $(grep -oE '\(([A-Za-z.]+)\)' "$DIR/run-launch.err" | head -1)"
    done
    [ -n "$INSTANCE_ID" ] || die "no zone gave a $TYPE (last error: $(tail -1 "$DIR/run-launch.err"))"
    BOOT=$(date +%s); DEADLINE=$((BOOT + MIN * 60)); SESSION=${NEWSESSION:-$(date -u +s%Y%m%d-%H%M)}
    save; ledger "$BOOT"
    say "launched $INSTANCE_ID in $AZ; waiting for running"
    aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
    for _ in $(seq 60); do rsh true 2> /dev/null && break; sleep 5; done
    rsh 'sudo shutdown --show 2>&1 | head -1 || true'
    ledger "$(date +%s)"
    say "running at $(ip); power-off deadline $(date -d "@$DEADLINE" +%H:%M:%S)"
    ;;
  setup)
    H=$(ip)
    rsh "mkdir -p $REMOTE/benchmarks/models $REMOTE/benchmarks/data/mnist $REMOTE/build/f2_bounds $REMOTE/build/f2/hw"
    rsync -a --delete --exclude __pycache__ -e "ssh ${SSH_OPTS[*]}" \
      "$ROOT/sw" "$ROOT/pyproject.toml" "$ROOT/README.md" "$ROOT/LICENSE" "$LOGIN@$H:$REMOTE/"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$ROOT"/benchmarks/models/*_int8.onnx "$ROOT/benchmarks/models/resnet18.py" \
      "$LOGIN@$H:$REMOTE/benchmarks/models/"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$ROOT"/benchmarks/data/mnist/t10k-* "$LOGIN@$H:$REMOTE/benchmarks/data/mnist/"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$ROOT/build/f2_bounds/" "$LOGIN@$H:$REMOTE/build/f2_bounds/" 2> /dev/null || true
    # stage 18: the language model bundle of benchmarks/llm_f2.py (image, reference tokens)
    rsh "mkdir -p $REMOTE/build/llm_f2"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$ROOT/benchmarks/results/llm_f2_bundle/" "$LOGIN@$H:$REMOTE/build/llm_f2/" 2> /dev/null || true
    rsh "set -e
      command -v python3.12 > /dev/null || sudo dnf install -y -q python3.12 python3.12-pip
      [ -d ~/aws-fpga ] || git clone -q -b f2 https://github.com/aws/aws-fpga ~/aws-fpga
      cd ~/aws-fpga && git checkout -q v2.4.0 2> /dev/null || true
      command -v fpga-describe-local-image > /dev/null || { set +e; source sdk_setup.sh > ~/sdk_setup.log 2>&1; set -e; }
      command -v fpga-describe-local-image || { tail -30 ~/sdk_setup.log; exit 1; }
      cd ~/$REMOTE
      [ -x .venv/bin/python ] || python3.12 -m venv .venv
      .venv/bin/pip install -q --disable-pip-version-check 'numpy>=1.26' 'onnx>=1.16'
      .venv/bin/pip install -q --disable-pip-version-check --no-deps -e .
      .venv/bin/pulsar-f2 --help > /dev/null && echo 'host software ready'
      sudo fpga-describe-local-image -S 0 -H || true"
    ledger "$(date +%s)"
    ;;
  f2)
    shift
    rc=0
    rsh "cd $REMOTE && sudo env PATH=\$PATH:/usr/local/bin .venv/bin/pulsar-f2 $*" || rc=$?
    case " $* " in *" afi-load "*) evidence afi-load || true ;; esac
    ledger "$(date +%s)"; exit $rc
    ;;
  ssh) shift; rsh "$@" ;;
  extend)
    MIN=${2:?minutes}
    read -r H C < <(spent)
    python3 -c "import sys; s, p, m, l = map(float, sys.argv[1:]); sys.exit(0 if s + p * m / 60 <= l else 1)" \
      "$C" "$PRICE" "$MIN" "$LIMIT" || die "that would pass the limit of \$$LIMIT (spent \$$C)"
    rsh "sudo shutdown -c; sudo shutdown -h +$MIN" 2>&1 | tail -1
    DEADLINE=$(($(date +%s) + MIN * 60)); save; ledger "$(date +%s)"
    ;;
  evidence) evidence "${2:-manual}" ;;
  pull)
    s=${SESSION:-adhoc}
    evidence pull || true
    # hashes on the instance, before the copy; checked here after it
    rsh "cd $REMOTE/build/f2/hw/$s 2> /dev/null && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS" ||
      say "no session directory build/f2/hw/$s on the instance: no SHA256SUMS"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$LOGIN@$(ip):$REMOTE/build/f2/hw/" "$DIR/hw/"
    if [ -f "$DIR/hw/$s/SHA256SUMS" ]; then
      (cd "$DIR/hw/$s" && sha256sum -c --quiet SHA256SUMS) &&
        say "SHA256SUMS of $s: $(wc -l < "$DIR/hw/$s/SHA256SUMS") files match"
    fi
    ledger "$(date +%s)"; ls "$DIR/hw"
    ;;
  allow-my-ip) allow_my_ip ;;
  status)
    [ -n "$INSTANCE_ID" ] || { echo "no F2 instance"; read -r H C < <(spent); echo "F2 sessions so far: $H h, \$$C of \$$LIMIT"; exit 0; }
    st=$(state "$INSTANCE_ID"); ledger "$(alive_until)"
    read -r H C < <(spent)
    echo "instance: $INSTANCE_ID ($TYPE, $AZ) $st; power-off in $(( (DEADLINE - $(date +%s)) / 60 )) min"
    echo "this session: $(python3 -c "import sys; b, a, p = map(float, sys.argv[1:]); print(f'{(a - b) / 60:.0f} min, \${(a - b) / 3600 * p:.2f}')" "$BOOT" "$(alive_until)" "$PRICE")"
    echo "F2 sessions so far: $H h, \$$C of \$$LIMIT"
    ;;
  down)
    st=$(state "$(iid)")
    own=$(aws ec2 describe-volumes --filters "Name=attachment.instance-id,Values=$INSTANCE_ID" \
            --query 'Volumes[].VolumeId' --output text 2> /dev/null || true)
    if [ "$st" != terminated ] && [ "$st" != none ]; then
      aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" \
        --query 'TerminatingInstances[0].CurrentState.Name' --output text
      ledger "$(date +%s)"
      aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
    else
      ledger "$(alive_until)"
    fi
    left=""
    # shellcheck disable=SC2086
    [ -z "$own" ] || left=$(aws ec2 describe-volumes --volume-ids $own \
                              --query 'Volumes[?State!=`deleted`].VolumeId' --output text 2> /dev/null || true)
    read -r H C < <(spent)
    echo "terminated $INSTANCE_ID: session $(python3 -c "import json, sys; r = json.load(open(sys.argv[1])); t = (r['last_alive'] - r['boot']) / 3600; print(f'{t * 60:.0f} min, \${t * r[\"price\"]:.2f} at \${r[\"price\"]}/h')" "$LEDGER/$INSTANCE_ID.json")"
    echo "F2 sessions so far: $H h, \$$C of \$$LIMIT (with disks and IPv4)"
    [ -z "$left" ] || echo "NOTE: volumes of the instance still exist: $left (delete them: aws ec2 delete-volume)"
    if [ -n "$SESSION" ]; then   # made when nothing is left to hash: not in SHA256SUMS
      mkdir -p "$DIR/hw/$SESSION/evidence"
      python3 -c "import json, sys, time; r = json.load(open(sys.argv[1])); t = (r['last_alive'] - r['boot']) / 3600; print(json.dumps({'instance_id': r['instance'], 'instance_type': r['type'], 'state': sys.argv[2], 'boot_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(r['boot'])), 'terminated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(r['last_alive'])), 'minutes': round(t * 60, 1), 'usd_per_hour': r['price'], 'usd': round(t * r['price'], 2)}, indent=1))" \
        "$LEDGER/$INSTANCE_ID.json" "$(state "$INSTANCE_ID")" > "$DIR/hw/$SESSION/evidence/termination.json"
    fi
    INSTANCE_ID=""; SESSION=""; save
    ;;
  spent) read -r H C < <(spent); echo "F2 sessions so far: $H h, \$$C of \$$LIMIT" ;;
  *) sed -n 2,24p "$0"; exit 1 ;;
esac
