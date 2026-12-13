#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Cloud worker for the heavy work (stage 8d, ADR-0023, docs/cloud.md): make ci, the
# random-initial-state regression, RTL latency runs, OpenLane, benchmarks. One disposable
# x86 instance (c7a.4xlarge, spot; on-demand only when asked with --ondemand), tagged
# project=pulsar, plus one persistent gp3 data volume (checkout, toolchain, Docker with
# the OpenLane image and the PDK, build cache). The instance is terminated on `down` and
# when idle; the data volume keeps everything for the next `up`.
#
#   scripts/cloud.sh up                 PAID: launch (or reuse) the worker, sync the tree
#   scripts/cloud.sh run [--detach] <command...>
#                                       PAID: up, run the command in ~/pulsar on the worker,
#                                       stream its log (build/cloud/jobs/<id>.log, the Lab
#                                       shows it live), pull the results
#   scripts/cloud.sh make <target> [VAR=value...]
#                                       a heavy make target: on the worker, or here with
#                                       CLOUD=0 / in GitHub CI / on the worker / without the
#                                       AWS profile (the Makefile calls this)
#   scripts/cloud.sh attach|kill <id>   follow / stop a job; `jobs` lists them
#   scripts/cloud.sh pull [--all]       results back: logs, reports, junit, benchmark
#                                       results, OpenLane runs (--all: all of build/)
#   scripts/cloud.sh down               terminate the worker (the data volume stays)
#   scripts/cloud.sh status | cost [hours/day] | ssh [cmd...] | sync | allow-my-ip
#   scripts/cloud.sh destroy            also delete the data volume, the key and the group
#
# Size (before the subcommand, or PULSAR_CLOUD_SIZE): --size 4xl | 8xl | 16xl
#   = c7a.4xlarge (16 vCPU, the default) / c7a.8xlarge (32) / c7a.16xlarge (64).
#   A size the account cannot launch (vCPU quota, IAM policy) steps down to the next
#   smaller one with a message. A running worker of another size is replaced only when it
#   is idle and the requested size can be launched; otherwise it is used as it is.
#
# Market: spot. For every size (the asked one, then smaller), spot is tried in the data
#   volume's zone with every family of PULSAR_CLOUD_FAMILIES (c7a c7i m7a: the same vCPU),
#   then in the other zones of PULSAR_CLOUD_ZONES (us-east-1a b c d f). A worker in
#   another zone needs the data volume there: it is moved (snapshot, a new volume from it
#   in that zone; the old volume and the snapshot are deleted once the worker is up;
#   PULSAR_CLOUD_MOVE=0 forbids moves). If nothing starts, the command fails and says so. On-demand is used only
#   with --ondemand (or PULSAR_CLOUD_ONDEMAND=1) before the subcommand: then it is the
#   fallback, announced with its price, and that worker powers itself off after
#   PULSAR_CLOUD_OD_MAX_HOURS (2) hours whatever runs. Nothing moves to on-demand silently,
#   also not after an idle stop or a spot interruption (stage 11, ADR-0023 amendment).
#
# Guards (ADR-0023): the worker powers itself off after PULSAR_CLOUD_IDLE_MIN (20) minutes
# without a job and after PULSAR_CLOUD_MAX_HOURS (8) hours whatever runs; a CloudWatch
# alarm terminates it after 60 minutes below 3 % CPU if its own watchdog fails; `up`
# refuses to start once this month's spend reaches PULSAR_CLOUD_MONTH_LIMIT ($500).
set -euo pipefail

SIZE=${PULSAR_CLOUD_SIZE:-} SIZE_ASKED=${PULSAR_CLOUD_SIZE:+1}
OD_OK=${PULSAR_CLOUD_ONDEMAND:-}; [ "$OD_OK" = 0 ] && OD_OK=""
while [ $# -gt 0 ]; do
  case $1 in
    --size) SIZE=${2:?--size 4xl|8xl|16xl}; SIZE_ASKED=1; shift 2 ;;
    --size=*) SIZE=${1#*=}; SIZE_ASKED=1; shift ;;
    --ondemand) OD_OK=1; shift ;;
    *) break ;;
  esac
done
SIZE=${SIZE:-4xl}
case $SIZE in 4xl|8xl|16xl) ;; *) echo "cloud: --size $SIZE: 4xl | 8xl | 16xl" >&2; exit 2 ;; esac

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AWS_PROFILE=${AWS_PROFILE:-pulsar} AWS_REGION=${AWS_REGION:-us-east-1}
TYPE=${PULSAR_CLOUD_TYPE:-c7a.${SIZE}arge}        # 4xl -> c7a.4xlarge, ...
MARKET=${PULSAR_CLOUD_MARKET:-spot}              # spot | on-demand (the latter needs --ondemand)
OD_MAX_HOURS=${PULSAR_CLOUD_OD_MAX_HOURS:-2}     # an on-demand worker powers off after this
ZONES=${PULSAR_CLOUD_ZONES:-us-east-1a us-east-1b us-east-1c us-east-1d us-east-1f}
FAMILIES=${PULSAR_CLOUD_FAMILIES:-c7a c7i m7a}   # same size = same vCPU in each family
MOVE_OK=${PULSAR_CLOUD_MOVE:-1}                  # move the data volume to a zone with spot
DATA_GB=${PULSAR_CLOUD_DATA_GB:-80}
ROOT_GB=16
IDLE_MIN=${PULSAR_CLOUD_IDLE_MIN:-20}
MAX_HOURS=${PULSAR_CLOUD_MAX_HOURS:-8}
ALARM_MIN=60                                     # external guard: CPU < 3 % this long
MONTH_LIMIT=${PULSAR_CLOUD_MONTH_LIMIT:-500}
REMOTE_JOBS=${PULSAR_CLOUD_JOBS:-}               # pytest workers; default: half the worker's vCPUs
QUOTA_SPOT=L-34B43A08 QUOTA_OD=L-1216C47A        # EC2 Standard vCPU quotas (Service Quotas)
GP3_GB_MONTH=0.08 IPV4_HOUR=0.005                # us-east-1 list prices (pricing pages)
UBUNTU_OWNER=099720109477                        # Canonical
AMI_NAME='ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*'
LOGIN=ubuntu
KEY=$HOME/.ssh/pulsar_worker
DIR=${PULSAR_CLOUD_DIR:-$ROOT/build/cloud}
STATE=$DIR/state.env
TAG='{Key=project,Value=pulsar}'

mkdir -p "$DIR/jobs" "$DIR/ledger"
# shellcheck source=/dev/null
[ -f "$STATE" ] && source "$STATE"
VOL_ID=${VOL_ID:-} AZ=${AZ:-} SG_ID=${SG_ID:-} INSTANCE_ID=${INSTANCE_ID:-}
RUN_MARKET=${RUN_MARKET:-} RUN_PRICE=${RUN_PRICE:-} LAUNCHED=${LAUNCHED:-} VOL_CREATED=${VOL_CREATED:-0}
RUN_TYPE=${RUN_TYPE:-} STEPPED_FROM=${STEPPED_FROM:-} STEPPED_AT=${STEPPED_AT:-0}
OLD_VOL=${OLD_VOL:-} OLD_SNAP=${OLD_SNAP:-}       # left from a volume move until the worker is up
LAUNCH_AZ=""                                      # zone of the launch being tried

say() { echo "cloud: $*" >&2; }
die() { say "$*"; exit 1; }
save_state() {
  printf 'VOL_ID=%s\nVOL_CREATED=%s\nAZ=%s\nSG_ID=%s\nINSTANCE_ID=%s\nRUN_MARKET=%s\nRUN_PRICE=%s\nLAUNCHED=%s\nRUN_TYPE=%s\nSTEPPED_FROM=%s\nSTEPPED_AT=%s\nOLD_VOL=%s\nOLD_SNAP=%s\n' \
    "$VOL_ID" "$VOL_CREATED" "$AZ" "$SG_ID" "$INSTANCE_ID" "$RUN_MARKET" "$RUN_PRICE" "$LAUNCHED" "$RUN_TYPE" \
    "$STEPPED_FROM" "$STEPPED_AT" "$OLD_VOL" "$OLD_SNAP" > "$STATE"
}
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$DIR/known_hosts"
          -o ServerAliveInterval=30 -o ConnectTimeout=10 -o LogLevel=ERROR)

# ------------------------------------------------------------------ AWS lookups
inst_state() {
  [ -n "$INSTANCE_ID" ] || { echo none; return; }
  local s     # a terminated instance is later forgotten by EC2: an error, or an empty answer ("None")
  s=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
        --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null) || s=none
  [ -z "$s" ] || [ "$s" = None ] && s=none
  echo "$s"
}
ip() { aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
         --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }
od_price() {   # on-demand $/h, Linux, shared tenancy (AWS Price List API)
  aws pricing get-products --region us-east-1 --service-code AmazonEC2 --filters \
    "Type=TERM_MATCH,Field=instanceType,Value=$1" "Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)" \
    Type=TERM_MATCH,Field=operatingSystem,Value=Linux Type=TERM_MATCH,Field=tenancy,Value=Shared \
    Type=TERM_MATCH,Field=preInstalledSw,Value=NA Type=TERM_MATCH,Field=capacitystatus,Value=Used \
    --query 'PriceList[0]' --output text | python3 -c '
import json, sys
t = json.loads(sys.stdin.read())["terms"]["OnDemand"]
d = next(iter(next(iter(t.values()))["priceDimensions"].values()))
print(d["pricePerUnit"]["USD"].rstrip("0"))'
}
spot_price() {  # current spot $/h in one AZ (empty if the lookup is not allowed)
  aws ec2 describe-spot-price-history --instance-types "$1" --product-descriptions Linux/UNIX \
    --availability-zone "$2" --start-time "$(date -u +%FT%TZ)" \
    --query 'SpotPriceHistory[0].SpotPrice' --output text 2>/dev/null | grep -E '^[0-9.]+$' || true
}
account() { aws sts get-caller-identity --query Account --output text; }
budget_spend() {  # month-to-date actual spend of the account (AWS Budgets, lags by hours)
  aws budgets describe-budget --account-id "$(account)" --budget-name pulsar-50 \
    --query 'Budget.CalculatedSpend.ActualSpend.Amount' --output text 2>/dev/null | grep -E '^[0-9.]+$' || echo 0
}

# Hours and estimated cost of this month's worker sessions, from the ledger the worker's
# watchdog writes every minute (/data/ledger, copied to build/cloud/ledger).
ledger_month() {
  python3 - "$DIR/ledger" "$DATA_GB" "$ROOT_GB" "$GP3_GB_MONTH" "$IPV4_HOUR" "$VOL_CREATED" <<'EOF'
import calendar, datetime as dt, json, pathlib, sys
d, (data_gb, root_gb, gb_month, ipv4, vol_t0) = pathlib.Path(sys.argv[1]), map(float, sys.argv[2:])
now = dt.datetime.now(dt.timezone.utc)
m0 = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
hours = cost = 0.0
for f in d.glob("i-*.json"):
    r = json.loads(f.read_text())
    if r["last_alive"] < m0:
        continue
    h = (r["last_alive"] - max(r["boot"], m0)) / 3600 + 1 / 60
    hours += h
    cost += h * (r["price"] + ipv4 + root_gb * gb_month / 730)
days = calendar.monthrange(now.year, now.month)[1]
# the data volume, pro rata from its creation (or the month's start)
vol = data_gb * gb_month * max(0, now.timestamp() - max(vol_t0, m0)) / (days * 86400) if vol_t0 else 0
print(f"{hours:.2f} {cost + vol:.2f}")
EOF
}

guard_month() {
  local b l; b=$(budget_spend); read -r _ l < <(ledger_month)
  python3 -c "import sys; sys.exit(0 if max($b, $l) < $MONTH_LIMIT else 1)" || die \
    "this month: AWS Budgets \$$b, worker ledger \$$l, limit \$$MONTH_LIMIT. Not starting." \
    "Raise PULSAR_CLOUD_MONTH_LIMIT only after the owner's go-ahead."
}
vcpus() { case $1 in *.16xlarge) echo 64 ;; *.8xlarge) echo 32 ;; *.4xlarge) echo 16 ;; *.2xlarge) echo 8 ;; *) echo 16 ;; esac; }
quota() {   # vCPU quota of the account, whole number (0 when it cannot be read)
  local v; v=$(aws service-quotas get-service-quota --service-code ec2 --quota-code "$1" \
                 --query Quota.Value --output text 2> /dev/null) || v=0
  echo "${v%%.*}"
}

# ------------------------------------------------------------------ network, key, volume
my_ip() { curl -sS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]'; }
allow_my_ip() {
  local me; me=$(my_ip)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$me/32,Description=pulsar-ssh}]" \
    > /dev/null 2>&1 && say "SSH allowed from $me/32" || true
}
ensure_network() {
  [ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C pulsar-worker -f "$KEY"
  aws ec2 describe-key-pairs --key-names pulsar-worker > /dev/null 2>&1 ||
    aws ec2 import-key-pair --key-name pulsar-worker --public-key-material "fileb://$KEY.pub" \
      --tag-specifications "ResourceType=key-pair,Tags=[$TAG]" > /dev/null
  local vpc; vpc=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
  if [ -z "$SG_ID" ]; then
    SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values=pulsar-worker-ssh \
              Name=vpc-id,Values="$vpc" --query 'SecurityGroups[0].GroupId' --output text)
    [ "$SG_ID" != None ] || SG_ID=$(aws ec2 create-security-group --group-name pulsar-worker-ssh \
        --vpc-id "$vpc" --description "PULSAR cloud worker: SSH from one address" \
        --tag-specifications "ResourceType=security-group,Tags=[$TAG]" --query GroupId --output text)
    save_state
  fi
  allow_my_ip
}
choose_az() {   # the AZ that offers the type, cheapest spot first
  local zones z p best="" bestp=999
  zones=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
            --filters Name=instance-type,Values="$TYPE" --query 'InstanceTypeOfferings[].Location' --output text)
  for z in $zones; do
    p=$(spot_price "$TYPE" "$z"); p=${p:-500}
    if python3 -c "import sys; sys.exit(0 if $p < $bestp else 1)"; then best=$z bestp=$p; fi
  done
  [ -n "$best" ] || best=$(tr '\t' '\n' <<< "$zones" | sort | head -1)
  echo "$best"
}
ensure_volume() {
  # The owner's rule: storage over 100 GB (data + root volume) needs a go-ahead.
  [ $((DATA_GB + ROOT_GB)) -le 100 ] || [ -n "${PULSAR_CLOUD_STORAGE_OK:-}" ] ||
    die "data $DATA_GB GB + root $ROOT_GB GB > 100 GB: needs the owner's go-ahead (PULSAR_CLOUD_STORAGE_OK=1)"
  if [ -n "$VOL_ID" ]; then
    aws ec2 describe-volumes --volume-ids "$VOL_ID" > /dev/null 2>&1 ||
      die "data volume $VOL_ID is gone; remove VOL_ID from $STATE to create a new (empty) one"
    return
  fi
  AZ=$(choose_az)
  VOL_CREATED=$(date +%s)
  VOL_ID=$(aws ec2 create-volume --availability-zone "$AZ" --size "$DATA_GB" --volume-type gp3 \
             --tag-specifications "ResourceType=volume,Tags=[$TAG,{Key=Name,Value=pulsar-worker-data}]" \
             --query VolumeId --output text)
  save_state
  aws ec2 wait volume-available --volume-ids "$VOL_ID"
  say "data volume $VOL_ID: $DATA_GB GB gp3 in $AZ (\$$(python3 -c "print(round($DATA_GB*$GP3_GB_MONTH,2))")/month while it exists)"
}

# ------------------------------------------------------------------ launch
userdata() {   # $1 market, $2 price -> file
  local f=$DIR/user-data.sh
  local attach=10 vol=$VOL_ID
  if [ "${LAUNCH_AZ:-$AZ}" != "$AZ" ]; then attach=60 vol=any; fi   # a moved volume: id not known yet
  python3 - "$ROOT/scripts/cloud_worker" "$f" "$vol" "$IDLE_MIN" "$MAX_HOURS" "$TYPE" "$1" "$2" "$attach" <<'EOF'
import pathlib, sys
src, out, vol, idle, cap, typ, market, price, attach = sys.argv[1:]
src = pathlib.Path(src)
s = (src / "init.sh").read_text()
for k, v in dict(VOL=vol, IDLE_MIN=idle, MAX_HOURS=cap, TYPE=typ, MARKET=market, PRICE=price, ATTACH_MIN=attach,
                 WATCHDOG=(src / "watchdog.sh").read_text().rstrip("\n")).items():
    s = s.replace(f"@{k}@", v)
pathlib.Path(out).write_text(s)
EOF
  echo "$f"
}
run_instances() {   # $1 market, $2 price, $3 on-demand price; prints the instance id
  local subnet ami spot=()
  subnet=$(aws ec2 describe-subnets --filters Name=availability-zone,Values="${LAUNCH_AZ:-$AZ}" Name=default-for-az,Values=true \
             --query 'Subnets[0].SubnetId' --output text)
  ami=$(aws ec2 describe-images --owners "$UBUNTU_OWNER" --filters "Name=name,Values=$AMI_NAME" \
          Name=state,Values=available --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  [ "$1" = spot ] && spot=(--instance-market-options \
    "{\"MarketType\":\"spot\",\"SpotOptions\":{\"MaxPrice\":\"$3\",\"SpotInstanceType\":\"one-time\",\"InstanceInterruptionBehavior\":\"terminate\"}}")
  local tags=("ResourceType=instance,Tags=[$TAG,{Key=Name,Value=pulsar-worker}]" "ResourceType=volume,Tags=[$TAG]")
  [ "$1" = spot ] && tags+=("ResourceType=spot-instances-request,Tags=[$TAG]")
  aws ec2 run-instances ${DRY_RUN:+--dry-run} --image-id "$ami" --instance-type "$TYPE" --count 1 --subnet-id "$subnet" \
    --key-name pulsar-worker --security-group-ids "$SG_ID" "${spot[@]}" \
    --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$ROOT_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
    --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required,HttpEndpoint=enabled \
    --user-data "file://$(userdata "$1" "$2")" --tag-specifications "${tags[@]}" \
    --query 'Instances[0].InstanceId' --output text
}
can_launch() {   # can the account launch $TYPE at all? Sets WHY when it cannot.
  local v qs qo; v=$(vcpus "$TYPE"); qs=$(quota "$QUOTA_SPOT"); qo=$(quota "$QUOTA_OD")
  if { [ "$MARKET" = spot ] && [ "$qs" -lt "$v" ] && [ -z "$OD_OK" ]; } ||
     { [ "$qo" -lt "$v" ] && { [ "$MARKET" != spot ] || [ "$qs" -lt "$v" ]; }; }; then
    WHY="$TYPE needs $v vCPU; quotas: spot $qs, on-demand $qo (request an increase in Service Quotas)"
    return 1
  fi
  ensure_network > /dev/null; ensure_volume > /dev/null
  # A dry run answers DryRunOperation when the real call would be accepted; anything else
  # (UnauthorizedOperation from the IAM policy, a quota error) means this size cannot start.
  local err; err=$(DRY_RUN=1 run_instances on-demand 1 1 2>&1 || true)
  if ! grep -q DryRunOperation <<< "$err"; then
    if grep -q UnauthorizedOperation <<< "$err"; then
      WHY="the IAM policy does not allow $TYPE (apply fpga/aws_f2/iam/pulsar-f2-builder.json v4)"
    else
      WHY="$TYPE cannot be launched: $(grep -oE '\(([A-Za-z.]+)\)' <<< "$err" | head -1)"
    fi
    return 1
  fi
}
offered_zones() {   # zones of $ZONES that offer type $1
  local z all
  all=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
          --filters Name=instance-type,Values="$1" --query 'InstanceTypeOfferings[].Location' --output text)
  for z in $ZONES; do if grep -qw -- "$z" <<< "$all"; then echo "$z"; fi; done
}
try_spot() {   # launch $TYPE on spot in zone $1; 1 = not possible (WHY); 2 = type not allowed
  local od sp err
  LAUNCH_AZ=$1
  od=$(od_price "$TYPE"); od=${od:-5}
  sp=$(spot_price "$TYPE" "$LAUNCH_AZ"); RUN_PRICE=${sp:-$od}; RUN_MARKET=spot
  if INSTANCE_ID=$(run_instances spot "$RUN_PRICE" "$od" 2> "$DIR/launch.err"); then return 0; fi
  err=$(cat "$DIR/launch.err")
  if grep -q UnauthorizedOperation <<< "$err"; then
    WHY="the IAM policy does not allow $TYPE (apply fpga/aws_f2/iam/pulsar-f2-builder.json v4)"; return 2
  fi
  grep -qE 'InsufficientInstanceCapacity|SpotMaxPriceTooLow|MaxSpotInstanceCountExceeded|VcpuLimitExceeded|capacity|Unsupported' <<< "$err" ||
    die "launch failed: $err"
  WHY="no spot for $TYPE in $LAUNCH_AZ $(grep -oE '\(([A-Za-z]+)\)' <<< "$err" | head -1)"
  return 1
}
try_ondemand() {   # launch $TYPE on-demand in the volume's zone (only with --ondemand)
  local od err v qo
  [ -n "$OD_OK" ] || die "on-demand needs --ondemand (PULSAR_CLOUD_MARKET=on-demand alone is not enough)"
  v=$(vcpus "$TYPE"); qo=$(quota "$QUOTA_OD")
  if [ "$qo" -lt "$v" ]; then WHY="$TYPE needs $v vCPU on-demand, the quota is $qo"; return 1; fi
  LAUNCH_AZ=$AZ
  od=$(od_price "$TYPE")
  RUN_MARKET=on-demand RUN_PRICE=$od
  [ "$OD_MAX_HOURS" -lt "$MAX_HOURS" ] && MAX_HOURS=$OD_MAX_HOURS
  say "WARNING: ON-DEMAND $TYPE at \$$od/h (asked with --ondemand); it powers itself off after $MAX_HOURS h, at most \$$(python3 -c "print(round($od*$MAX_HOURS,2))")"
  if ! INSTANCE_ID=$(run_instances on-demand "$od" "$od" 2> "$DIR/launch.err"); then
    err=$(cat "$DIR/launch.err")
    grep -qE 'UnauthorizedOperation|VcpuLimitExceeded|InsufficientInstanceCapacity' <<< "$err" ||
      die "on-demand launch failed: $err"
    WHY="on-demand $TYPE: $(grep -oE '\(([A-Za-z]+)\)' <<< "$err" | head -1) (the on-demand vCPU quota is shared with the F2 build instance)"
    return 1
  fi
}
size_order() {   # the types to try: the requested size first, every family of a size together
  [ -n "${PULSAR_CLOUD_TYPE:-}" ] && { echo "$PULSAR_CLOUD_TYPE"; return; }
  local sizes s f
  case $SIZE in 16xl) sizes="16xlarge 8xlarge 4xlarge" ;; 8xl) sizes="8xlarge 4xlarge" ;; *) sizes=4xlarge ;; esac
  for s in $sizes; do for f in $FAMILIES; do echo "$f.$s"; done; done
}
move_volume() {   # the data volume to zone $1: snapshot, a new volume from it there
  local snap new st
  say "spot only in $1: moving data volume $VOL_ID from $AZ (snapshot, then a copy in $1; the old one is deleted once the worker is up)"
  aws ec2 wait volume-available --volume-ids "$VOL_ID"
  snap=$(aws ec2 create-snapshot --volume-id "$VOL_ID" --description "pulsar worker data, move to $1" \
           --tag-specifications "ResourceType=snapshot,Tags=[$TAG]" --query SnapshotId --output text 2> "$DIR/move.err") ||
    { WHY="the volume cannot be moved: $(grep -oE '\(([A-Za-z.]+)\)' "$DIR/move.err" | head -1) (IAM policy v4)"; return 1; }
  OLD_SNAP=$snap; save_state
  for _ in $(seq 360); do       # up to an hour
    st=$(aws ec2 describe-snapshots --snapshot-ids "$snap" --query 'Snapshots[0].State' --output text)
    [ "$st" = completed ] && break
    [ "$st" = error ] && { WHY="snapshot $snap failed"; return 1; }
    sleep 10
  done
  [ "$st" = completed ] || { WHY="snapshot $snap not complete after an hour"; return 1; }
  new=$(aws ec2 create-volume --availability-zone "$1" --snapshot-id "$snap" --size "$DATA_GB" --volume-type gp3 \
          --tag-specifications "ResourceType=volume,Tags=[$TAG,{Key=Name,Value=pulsar-worker-data}]" \
          --query VolumeId --output text 2> "$DIR/move.err") ||
    { WHY="the volume cannot be created from $snap: $(grep -oE '\(([A-Za-z.]+)\)' "$DIR/move.err" | head -1)"; return 1; }
  aws ec2 wait volume-available --volume-ids "$new"
  OLD_VOL=$VOL_ID VOL_ID=$new AZ=$1
  save_state
  say "data volume now $VOL_ID in $AZ"
}
cleanup_move() {   # after a moved volume served a worker: the old volume and the snapshot go
  if [ -n "$OLD_VOL" ] && aws ec2 delete-volume --volume-id "$OLD_VOL" 2> /dev/null; then
    say "deleted the old data volume $OLD_VOL"
  fi
  if [ -n "$OLD_SNAP" ] && aws ec2 delete-snapshot --snapshot-id "$OLD_SNAP" 2> /dev/null; then
    say "deleted snapshot $OLD_SNAP"
  fi
  OLD_VOL="" OLD_SNAP=""; save_state
}
launch() {
  guard_month
  ensure_network
  ensure_volume
  aws ec2 wait volume-available --volume-ids "$VOL_ID"   # a previous worker may still be letting go
  local t z ok=0 first="" qs rc noauth="" types
  declare -A OFFERS=()                            # zones that offer a type (one lookup per type)
  STEPPED_FROM="" STEPPED_AT=0
  qs=$(quota "$QUOTA_SPOT")
  types=$(size_order)
  # spot: size by size; in each, the volume's zone first, then the others
  if [ "$MARKET" = spot ]; then
    for size in $(tr ' ' '\n' <<< "$types" | sed 's/.*\.//' | awk '!s[$0]++'); do
      [ "$qs" -lt "$(vcpus "x.$size")" ] && { WHY="the spot quota is $qs vCPU, $size needs $(vcpus "x.$size")"; say "$WHY"; continue; }
      for z in $AZ $(tr ' ' '\n' <<< "$ZONES" | grep -vx "$AZ"); do
        [ "$z" != "$AZ" ] && [ "$MOVE_OK" = 0 ] && continue
        for t in $(grep "\.$size\$" <<< "$types"); do
          grep -qx "$t" <<< "$noauth" && continue
          [ -n "${OFFERS[$t]+x}" ] || OFFERS[$t]=$(offered_zones "$t")
          grep -qx -- "$z" <<< "${OFFERS[$t]}" || continue
          TYPE=$t WHY=""
          [ -n "$first" ] || first=$t
          rc=0; try_spot "$z" || rc=$?
          if [ $rc = 0 ]; then ok=1; break 3; fi
          [ $rc = 2 ] && noauth+="$t"$'\n'
          say "$WHY"
        done
      done
    done
  fi
  # on-demand: only when asked, in the volume's zone
  if [ $ok = 0 ] && { [ -n "$OD_OK" ] || [ "$MARKET" != spot ]; }; then
    for t in $types; do
      TYPE=$t WHY=""
      [ -n "$first" ] || first=$t
      if try_ondemand; then ok=1; break; fi
      say "$WHY"
    done
  fi
  [ $ok = 1 ] && [ "$TYPE" != "$first" ] && STEPPED_FROM=$first STEPPED_AT=$(date +%s)
  [ $ok = 1 ] || die "no worker could be launched: $WHY." \
    "${OD_OK:+(on-demand was allowed)}${OD_OK:-Nothing was started. Retry later, or allow on-demand for this command: cloud.sh --ondemand ...}"
  if [ "$LAUNCH_AZ" != "$AZ" ]; then              # spot only in another zone: bring the data there
    if ! move_volume "$LAUNCH_AZ"; then
      aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" > /dev/null
      die "$WHY; the worker launched in $LAUNCH_AZ was terminated. Nothing runs."
    fi
  fi
  RUN_TYPE=$TYPE
  LAUNCHED=$(date +%s); save_state
  say "launched $INSTANCE_ID: $TYPE ($(vcpus "$TYPE") vCPU) $RUN_MARKET at \$$RUN_PRICE/h in $AZ"
  aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
  aws ec2 attach-volume --volume-id "$VOL_ID" --instance-id "$INSTANCE_ID" --device /dev/sdf > /dev/null
  alarm_create
  local h; h=$(ip)
  for _ in $(seq 60); do ssh "${SSH_OPTS[@]}" "$LOGIN@$h" true 2> /dev/null && break; sleep 5; done
  say "waiting for the worker to set itself up (a new volume: a few minutes, otherwise about a minute)"
  ssh "${SSH_OPTS[@]}" "$LOGIN@$h" 'for i in $(seq 900); do [ -e /run/pulsar-ready ] && exit 0;
      sudo grep -q "power off" /var/log/pulsar-init.log 2>/dev/null && break; sleep 1; done;
      sudo tail -20 /var/log/pulsar-init.log; exit 1' || die "worker setup failed (log above)"
  if [ -n "$OLD_VOL$OLD_SNAP" ]; then cleanup_move; fi
}
alarm_create() {   # independent of the worker's own watchdog; best effort
  aws cloudwatch put-metric-alarm --alarm-name "pulsar-worker-idle-$INSTANCE_ID" \
    --alarm-description "PULSAR worker: terminate after $ALARM_MIN min below 3 % CPU (ADR-0023)" \
    --namespace AWS/EC2 --metric-name CPUUtilization --dimensions "Name=InstanceId,Value=$INSTANCE_ID" \
    --statistic Average --period 300 --evaluation-periods $((ALARM_MIN / 5)) --threshold 3 \
    --comparison-operator LessThanThreshold --treat-missing-data notBreaching \
    --alarm-actions "arn:aws:automate:$AWS_REGION:ec2:terminate" 2> "$DIR/alarm.err" ||
    say "WARNING: CloudWatch idle alarm not created ($(tail -1 "$DIR/alarm.err")); the worker's watchdog still applies"
}
alarm_delete() {
  [ -n "$INSTANCE_ID" ] && aws cloudwatch delete-alarms --alarm-names "pulsar-worker-idle-$INSTANCE_ID" 2> /dev/null || true
}

resize_if_asked() {   # a running worker of another size than the one asked for
  local cur busy want
  cur=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
          --query 'Reservations[0].Instances[0].InstanceType' --output text)
  RUN_TYPE=$cur
  want=$TYPE
  if [ -z "$SIZE_ASKED" ] && [ -z "${PULSAR_CLOUD_TYPE:-}" ] || [ "$cur" = "$want" ]; then TYPE=$cur; return; fi
  busy=$(ssh "${SSH_OPTS[@]}" "$LOGIN@$(ip)" 'cat /data/jobs/watchdog.json' 2> /dev/null |
           python3 -c 'import json,sys; print(json.load(sys.stdin).get("running_jobs", 1))' 2> /dev/null || echo 1)
  if [ "$busy" != 0 ]; then
    say "worker $INSTANCE_ID is a $cur with a job running: using it (asked for $want)"; TYPE=$cur; return
  fi
  if [ "$want" = "$STEPPED_FROM" ] && [ $(( $(date +%s) - STEPPED_AT )) -lt 3600 ]; then
    say "keeping the running $cur: $want could not be launched $(( ($(date +%s) - STEPPED_AT) / 60 )) min ago"
    TYPE=$cur; return
  fi
  WHY=""
  if ! can_launch; then say "$WHY: keeping the running $cur"; TYPE=$cur; return; fi
  say "replacing the idle $cur with $want"
  aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" > /dev/null
  aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
  alarm_delete; INSTANCE_ID=""; save_state; launch
}
ensure_up() {
  case $(inst_state) in
    running) resize_if_asked ;;
    pending) aws ec2 wait instance-running --instance-ids "$INSTANCE_ID" ;;
    none|terminated) alarm_delete; INSTANCE_ID=""; save_state; launch ;;
    *)  # stopped / stopping / shutting-down: free the data volume, then a fresh worker
        aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" > /dev/null
        aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
        alarm_delete; INSTANCE_ID=""; save_state; launch ;;
  esac
}

# ------------------------------------------------------------------ files
remote() { ssh "${SSH_OPTS[@]}" "$LOGIN@$(ip)" "$@"; }
sync_tree() {
  local h; h=$(ip)
  ssh "${SSH_OPTS[@]}" "$LOGIN@$h" 'touch /data/jobs/.active'
  # The working tree as it is (uncommitted edits too). Excluded paths are the worker's own:
  # its build cache, venv and OpenLane runs stay between syncs.
  rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
    --exclude=/build/ --exclude=/.venv/ --exclude='/asic/*/runs/' --exclude=__pycache__/ \
    --exclude=sim_build/ --exclude=obj_dir/ --exclude=.pytest_cache/ --exclude=/.lab/ \
    --exclude=node_modules/ --exclude='*.egg-info/' \
    "$ROOT/" "$LOGIN@$h:pulsar/"
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$LOGIN@$h:/data/ledger/" "$DIR/ledger/" 2> /dev/null || true
}
pull() {
  local h; h=$(ip)
  if [ "${1:-}" = --all ]; then
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$LOGIN@$h:pulsar/build/" "$ROOT/build/" --exclude=/cloud/
  else
    # Logs, reports, records, junit, figures: what the Lab and the docs read; no binaries.
    rsync -am -e "ssh ${SSH_OPTS[*]}" --exclude=/cloud/ --include='*/' \
      --include='*.log' --include='*.xml' --include='*.json' --include='*.md' --include='*.txt' \
      --include='*.csv' --include='*.rpt' --include='*.status' --include='*.png' --include='*.svg' \
      --exclude='*' "$LOGIN@$h:pulsar/build/" "$ROOT/build/"
  fi
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$LOGIN@$h:pulsar/benchmarks/results/" "$ROOT/benchmarks/results/"
  # OpenLane runs without the databases and parasitics (the Lab reads logs, metrics, DEF, GDS).
  rsync -am -e "ssh ${SSH_OPTS[*]}" --exclude='*.odb' --exclude='*.spef' --exclude='*.sdf' \
    --exclude='*.spice' --exclude='*.mag' --include='*/' --include='/*/runs/***' --exclude='*' \
    "$LOGIN@$h:pulsar/asic/" "$ROOT/asic/" 2> /dev/null || true
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$LOGIN@$h:/data/ledger/" "$DIR/ledger/" 2> /dev/null || true
  say "pulled results to build/, benchmarks/results/, asic/*/runs/"
}

# ------------------------------------------------------------------ status for the Lab
write_status() {   # build/cloud/status.json: what the Lab's "Cloud worker" card shows
  local st wd="{}" ip_="" b l h
  st=$(inst_state)
  if [ "$st" = running ]; then
    ip_=$(ip); wd=$(ssh "${SSH_OPTS[@]}" "$LOGIN@$ip_" 'cat /data/jobs/watchdog.json' 2> /dev/null || echo '{}')
  fi
  case ${1:-} in
    cached) b=$(cat "$DIR/budget.txt" 2> /dev/null || echo 0) ;;
    "") b=$(budget_spend) ;;
    *) b=$1 ;;
  esac
  echo "$b" > "$DIR/budget.txt"
  read -r h l < <(ledger_month)
  python3 - "$DIR/status.json" <<EOF
import json, sys, time
json.dump({"time": time.time(), "state": "$st", "instance": "$INSTANCE_ID", "type": "${RUN_TYPE:-$TYPE}",
           "market": "$RUN_MARKET", "price": float("${RUN_PRICE:-0}" or 0), "launched": int("${LAUNCHED:-0}" or 0),
           "ip": "$ip_", "az": "$AZ", "volume": "$VOL_ID", "data_gb": $DATA_GB,
           "idle_min_limit": $IDLE_MIN, "max_hours": $MAX_HOURS, "watchdog": json.loads('''$wd''' or "{}"),
           "month": {"budget_actual": float("$b"), "worker_hours": float("$h"), "worker_estimate": float("$l"),
                     "limit": $MONTH_LIMIT}}, open(sys.argv[1], "w"), indent=1)
EOF
}

# ------------------------------------------------------------------ jobs
job_json() {   # id cmd start end rc
  python3 -c 'import json,sys; a=sys.argv[1:]; json.dump({"id":a[0],"cmd":a[1],"start":int(a[2]),
    "end":int(a[3]) if a[3] else None,"rc":int(a[4]) if a[4] else None,"instance":a[5],"type":a[6],
    "market":a[7],"log":"build/cloud/jobs/"+a[0]+".log"}, open(a[8],"w"))' \
    "$1" "$2" "$3" "${4:-}" "${5:-}" "$INSTANCE_ID" "${RUN_TYPE:-$TYPE}" "$RUN_MARKET" "$DIR/jobs/$1.json"
}
follow() {   # stream the log of job $1 here and into build/cloud/jobs/$1.log; returns its exit code
  local id=$1 h rc
  h=$(ip)
  ( while sleep 60; do write_status cached > /dev/null 2>&1 || true; done ) & local ticker=$!
  trap 'kill $ticker 2>/dev/null; say "detached: job $id keeps running on the worker (cloud.sh attach $id / kill $id)"; exit 130' INT
  ssh "${SSH_OPTS[@]}" "$LOGIN@$h" \
    "p=\$(cat /data/jobs/$id.pid 2>/dev/null || echo 999999999); tail -n +1 -F --pid=\$p /data/jobs/$id.log 2>/dev/null" \
    | tee "$DIR/jobs/$id.log" || true
  kill $ticker 2> /dev/null || true
  trap - INT
  rc=$(ssh "${SSH_OPTS[@]}" "$LOGIN@$h" "cat /data/jobs/$id.rc 2>/dev/null" 2> /dev/null || true)
  if [ -z "$rc" ]; then
    say "job $id has no exit code: the worker went away ($(inst_state)); a spot interruption or a guard stopped it"
    rc=255
  fi
  return "$rc"
}
run_job() {
  local detach=0
  [ "${1:-}" = --detach ] && { detach=1; shift; }
  [ $# -gt 0 ] || die "run: no command"
  ensure_up; sync_tree
  remote 'cd ~/pulsar && scripts/cloud_worker/bootstrap.sh'
  local cmd id start rc=0
  cmd=$(printf '%q ' "$@"); cmd=${cmd% }
  id=$(date +%Y%m%d-%H%M%S)-$(tr -c 'a-zA-Z0-9' '-' <<< "$*" | tr -s '-' | cut -c1-40 | sed 's/-$//')
  start=$(date +%s)
  job_json "$id" "$*" "$start"
  remote "cd ~/pulsar && touch /data/jobs/.active && (setsid nohup bash -lc $(printf '%q' \
    "export PATH=\$HOME/tools/oss-cad-suite/bin:\$HOME/.local/bin:\$PATH CLOUD=0; J=${REMOTE_JOBS:-\$((\$(nproc) / 2))}; export JOBS=\$J SYNTH_JOBS=\$J PULSAR_BUILD_JOBS=2 PULSAR_CORES=\$(nproc); $cmd; echo \$? > /data/jobs/$id.rc") \
    > /data/jobs/$id.log 2>&1 < /dev/null & echo \$! > /data/jobs/$id.pid)"
  say "job $id on $INSTANCE_ID: $*"
  write_status
  if [ $detach = 1 ]; then say "detached; cloud.sh attach $id"; return 0; fi
  follow "$id" || rc=$?
  finish_job "$id" "$*" "$start" "$rc"
  return "$rc"
}
finish_job() {
  job_json "$1" "$2" "$3" "$(date +%s)" "$4"
  [ "$(inst_state)" = running ] && pull || true
  write_status
  say "job $1: exit $4 after $(( ($(date +%s) - $3) / 60 )) min; worker stays up for $IDLE_MIN min idle (cloud.sh down to stop now)"
}

# ------------------------------------------------------------------ make dispatch
use_cloud() {
  case ${CLOUD:-auto} in
    0|no|off|local) return 1 ;;
    1|yes|on|cloud) return 0 ;;
  esac
  [ -z "${PULSAR_WORKER:-}" ] && [ -z "${CI:-}" ] || return 1
  # the list is read whole first: grep -q leaving early would break the pipe (pipefail)
  local profiles
  profiles=$(aws configure list-profiles 2> /dev/null) || true
  grep -qx "$AWS_PROFILE" <<< "$profiles" || {
    say "no AWS profile '$AWS_PROFILE': running here"; return 1; }
}

cmd=${1:-status}; shift || true
case $cmd in
  up) ensure_up; sync_tree; remote 'cd ~/pulsar && scripts/cloud_worker/bootstrap.sh' >&2; write_status
      say "worker $INSTANCE_ID ready at $(ip)" ;;
  run) run_job "$@" ;;
  make)
    t=${1:?make target}; shift
    if use_cloud; then run_job make "$t" "$@"; else exec make -C "$ROOT" "$t" "$@" CLOUD=0; fi ;;
  attach)
    id=${1:?job id}; [ -f "$DIR/jobs/$id.json" ] || die "no job $id"
    s=$(python3 -c "import json;print(json.load(open('$DIR/jobs/$id.json'))['start'])")
    c=$(python3 -c "import json;print(json.load(open('$DIR/jobs/$id.json'))['cmd'])")
    rc=0; follow "$id" || rc=$?; finish_job "$id" "$c" "$s" "$rc"; exit "$rc" ;;
  kill) id=${1:?job id}; remote "kill -TERM -- -\$(cat /data/jobs/$id.pid)" && say "job $id stopped" ;;
  jobs) remote 'cd /data/jobs && for f in *.log; do id=${f%.log};
          if [ -e $id.pid ] && kill -0 $(cat $id.pid) 2>/dev/null; then s=running; else s="exit $(cat $id.rc 2>/dev/null || echo ?)"; fi;
          echo "$id  $s"; done' ;;
  pull) pull "$@" ;;
  sync) ensure_up; sync_tree ;;
  down)
    if [ "$(inst_state)" = running ]; then
      rsync -a -e "ssh ${SSH_OPTS[*]}" "$LOGIN@$(ip):/data/ledger/" "$DIR/ledger/" 2> /dev/null || true
    fi
    alarm_delete
    if [ -n "$INSTANCE_ID" ] && [ "$(inst_state)" != terminated ] && [ "$(inst_state)" != none ]; then
      aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" > /dev/null
      aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
      say "terminated $INSTANCE_ID"
    fi
    INSTANCE_ID=""; save_state; write_status
    [ -n "$VOL_ID" ] && say "data volume $VOL_ID stays (\$$(python3 -c "print(round($DATA_GB*$GP3_GB_MONTH,2))")/month); cloud.sh destroy deletes it"
    ;;
  check)   # can the account launch the asked size? Launches nothing.
    for t in $(size_order); do
      TYPE=$t WHY=""
      if can_launch; then say "$TYPE: can be launched"; else say "$WHY"; fi
    done ;;
  status)
    st=$(inst_state); b=$(budget_spend); read -r h l < <(ledger_month)
    echo "worker:   ${INSTANCE_ID:-none} $st ${RUN_TYPE:-$TYPE} ${RUN_MARKET:-} ${RUN_PRICE:+\$$RUN_PRICE/h}"
    if [ "$st" = running ]; then
      echo "up:       $(( ($(date +%s) - LAUNCHED) / 60 )) min, ≈ \$$(python3 -c "print(round(($(date +%s)-$LAUNCHED)/3600*$RUN_PRICE,2))") so far"
      echo "watchdog: $(remote 'cat /data/jobs/watchdog.json' 2> /dev/null)"
    fi
    echo "volume:   ${VOL_ID:-none} ${DATA_GB} GB gp3 ${AZ}"
    echo "month:    worker ≈ \$$l ($h h, ledger); account \$$b (AWS Budgets, lags); limit \$$MONTH_LIMIT"
    write_status "$b" ;;
  cost)
    hpd=${1:-3}; od=$(od_price "$TYPE")
    sp=$( [ -n "$AZ" ] && spot_price "$TYPE" "$AZ" || true)
    python3 - "$hpd" "$od" "${sp:-}" "$DATA_GB" "$ROOT_GB" "$GP3_GB_MONTH" "$IPV4_HOUR" "$TYPE" <<'EOF'
import sys
hpd, od = float(sys.argv[1]), float(sys.argv[2])
sp = float(sys.argv[3]) if sys.argv[3] else None
data_gb, root_gb, gbm, ipv4, typ = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), sys.argv[8]
h = hpd * 30
vol = data_gb * gbm
extra = h * (ipv4 + root_gb * gbm / 730)
print(f"{typ}, {hpd:g} h/day x 30 days = {h:g} h; data volume {data_gb:g} GB = ${vol:.2f}/month")
print(f"  on-demand ${od}/h: ${h*od + vol + extra:.2f}/month (estimate)")
if sp:
    print(f"  spot ${sp}/h now: ${h*sp + vol + extra:.2f}/month (estimate; spot prices move)")
EOF
    ;;
  ssh) exec ssh "${SSH_OPTS[@]}" "$LOGIN@$(ip)" "$@" ;;
  allow-my-ip) allow_my_ip ;;
  destroy)
    read -r -p "Delete the worker AND its data volume $VOL_ID (toolchain, caches, OpenLane runs on it)? Type yes: " a
    [ "$a" = yes ] || die "not deleted"
    "$0" down
    [ -n "$VOL_ID" ] && aws ec2 delete-volume --volume-id "$VOL_ID" && say "deleted volume $VOL_ID"
    [ -n "$SG_ID" ] && aws ec2 delete-security-group --group-id "$SG_ID" 2> /dev/null || true
    aws ec2 delete-key-pair --key-name pulsar-worker 2> /dev/null || true
    rm -f "$STATE" ;;
  *) sed -n 2,30p "$0"; exit 1 ;;
esac
