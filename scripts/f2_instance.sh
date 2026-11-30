#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# The build instance of stage 8 part B (docs/f2-bringup.md): FPGA Developer AMI on an
# r6i.2xlarge, everything tagged project=pulsar (the IAM policy allows nothing else).
# PAID while it runs (and its disk while it exists): every command that starts a charge is
# run only after the go-ahead for that step.
#
#   scripts/f2_instance.sh launch          PAID: key pair, SSH-only security group, instance
#   scripts/f2_instance.sh status|ip
#   scripts/f2_instance.sh stop|start      start is PAID
#   scripts/f2_instance.sh terminate       deletes the instance and its volumes
#   scripts/f2_instance.sh allow-my-ip     after the local public IP changed
#   scripts/f2_instance.sh ssh [cmd...]
#   scripts/f2_instance.sh push <config>   CL_DIR + trace + scripts to the instance
#   scripts/f2_instance.sh pull <config>   logs, reports, records back (the Lab reads them)
#   scripts/f2_instance.sh mirror <config> pull every 30 s until interrupted
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AWS_PROFILE=${AWS_PROFILE:-pulsar} AWS_REGION=${AWS_REGION:-us-east-1}
# FPGA Developer AMI 1.19.3, Rocky 8.10, Vivado 2025.2 (Marketplace prodview-7mukkbz7l2uvu,
# login "rocky"). The Ubuntu 24.04 variant is another Marketplace product (prodview-tcl7sjgreh6bq):
# PULSAR_F2_AMI=ami-017bd23ff95264395 PULSAR_F2_USER=ubuntu. Either needs a subscription.
AMI=${PULSAR_F2_AMI:-ami-0ade775ce1137d8d3}
TYPE=${PULSAR_F2_TYPE:-r6i.2xlarge}
ROOT_GB=${PULSAR_F2_ROOT_GB:-150}
LOGIN=${PULSAR_F2_USER:-rocky}
KEY=$HOME/.ssh/pulsar_f2
STATE=$ROOT/build/f2/instance.env
TAG='{Key=project,Value=pulsar}'
REMOTE=pulsar

[ -f "$STATE" ] && source "$STATE"
iid() { echo "${INSTANCE_ID:?no instance (launch first)}"; }
ip() { aws ec2 describe-instances --instance-ids "$(iid)" \
         --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$ROOT/build/f2/known_hosts"
          -o ServerAliveInterval=30 -o ConnectTimeout=15)
my_ip() { curl -sS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]'; }

allow_my_ip() {
  local me; me=$(my_ip)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$me/32,Description=pulsar-ssh}]" \
    > /dev/null 2>&1 && echo "SSH allowed from $me/32" || echo "SSH from $me/32: already allowed"
}

case ${1:-status} in
  launch)
    [ -n "${INSTANCE_ID:-}" ] && { echo "instance $INSTANCE_ID exists (build/f2/instance.env)"; exit 1; }
    mkdir -p "$(dirname "$STATE")"
    [ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C pulsar-f2 -f "$KEY"
    aws ec2 describe-key-pairs --key-names pulsar-f2 > /dev/null 2>&1 ||
      aws ec2 import-key-pair --key-name pulsar-f2 --public-key-material "fileb://$KEY.pub" \
        --tag-specifications "ResourceType=key-pair,Tags=[$TAG]" > /dev/null
    VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
    SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values=pulsar-f2-ssh \
              Name=vpc-id,Values="$VPC" --query 'SecurityGroups[0].GroupId' --output text)
    if [ "$SG_ID" = None ]; then
      SG_ID=$(aws ec2 create-security-group --group-name pulsar-f2-ssh --vpc-id "$VPC" \
                --description "PULSAR F2 build instance: SSH from one address" \
                --tag-specifications "ResourceType=security-group,Tags=[$TAG]" \
                --query GroupId --output text)
    fi
    allow_my_ip
    # Only the root volume is resized; the AMI's other volumes keep their defaults.
    BDM="[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$ROOT_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]"
    INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --count 1 \
      --key-name pulsar-f2 --security-group-ids "$SG_ID" --block-device-mappings "$BDM" \
      --instance-initiated-shutdown-behavior stop \
      --tag-specifications "ResourceType=instance,Tags=[$TAG,{Key=Name,Value=pulsar-f2-build}]" \
                           "ResourceType=volume,Tags=[$TAG]" \
      --query 'Instances[0].InstanceId' --output text)
    printf 'INSTANCE_ID=%s\nSG_ID=%s\n' "$INSTANCE_ID" "$SG_ID" > "$STATE"
    echo "launched $INSTANCE_ID ($TYPE, $AMI, ${ROOT_GB}+10 GB gp3); waiting for running"
    aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
    echo "running, public IP $(ip)"
    ;;
  status)
    [ -n "${INSTANCE_ID:-}" ] || { echo "no instance"; exit 0; }
    aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --query \
      'Reservations[0].Instances[0].[InstanceId,InstanceType,State.Name,PublicIpAddress,LaunchTime]' --output text
    aws ec2 describe-volumes --filters Name=attachment.instance-id,Values="$INSTANCE_ID" \
      --query 'Volumes[].[VolumeId,Size,VolumeType,State]' --output text
    ;;
  ip) ip ;;
  stop)
    aws ec2 stop-instances --instance-ids "$(iid)" --query 'StoppingInstances[0].CurrentState.Name' --output text
    aws ec2 wait instance-stopped --instance-ids "$(iid)"
    echo "stopped (the disk is still billed: ≈ \$0.42/day for 160 GB gp3)"
    ;;
  start)
    aws ec2 start-instances --instance-ids "$(iid)" --query 'StartingInstances[0].CurrentState.Name' --output text
    aws ec2 wait instance-running --instance-ids "$(iid)"
    echo "running, public IP $(ip)"
    ;;
  terminate)
    # Only this instance's own volumes: the cloud worker's data volume (scripts/cloud.sh) is
    # also tagged project=pulsar and sits detached between worker sessions (stage 8d).
    own=$(aws ec2 describe-volumes --filters Name=attachment.instance-id,Values="$(iid)" \
            --query 'Volumes[].VolumeId' --output text)
    aws ec2 terminate-instances --instance-ids "$(iid)" --query 'TerminatingInstances[0].CurrentState.Name' --output text
    aws ec2 wait instance-terminated --instance-ids "$(iid)"
    for v in $own; do   # those with DeleteOnTermination=false are left over: delete them too
      if aws ec2 describe-volumes --volume-ids "$v" --query 'Volumes[0].State' --output text 2>/dev/null | grep -q available; then
        aws ec2 delete-volume --volume-id "$v" && echo "deleted volume $v"
      fi
    done
    rm -f "$STATE"
    echo "terminated; volumes deleted with it (DeleteOnTermination)"
    ;;
  allow-my-ip) allow_my_ip ;;
  ssh) shift; exec ssh "${SSH_OPTS[@]}" "$LOGIN@$(ip)" "$@" ;;
  push)
    C=${2:-n16}; H=$(ip)
    ssh "${SSH_OPTS[@]}" "$LOGIN@$H" "mkdir -p $REMOTE/build/f2/$C $REMOTE/scripts"
    rsync -a -e "ssh ${SSH_OPTS[*]}" "$ROOT/scripts/f2_build.sh" "$ROOT/scripts/f2_xsim.sh" "$LOGIN@$H:$REMOTE/scripts/"
    rsync -a --delete -e "ssh ${SSH_OPTS[*]}" "$ROOT/build/f2/$C/cl_pulsar" "$ROOT/build/f2/$C/xsim" \
      "$LOGIN@$H:$REMOTE/build/f2/$C/"
    echo "pushed build/f2/$C to $H:$REMOTE"
    ;;
  pull)
    C=${2:-n16}
    rsync -a -e "ssh ${SSH_OPTS[*]}" \
      --include='*.log' --include='*.json' --include='*.rpt' --include='*.tar' --include='*/' --exclude='*' \
      "$LOGIN@$(ip):$REMOTE/build/f2/$C/" "$ROOT/build/f2/$C/"
    ;;
  mirror)
    C=${2:-n16}
    while true; do "$0" pull "$C" 2>/dev/null || true; sleep 30; done
    ;;
  *) sed -n 2,20p "$0"; exit 1 ;;
esac
