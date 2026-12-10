#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# User data of the cloud worker (stage 8d, ADR-0023): runs once as root when the instance
# boots. scripts/cloud.sh fills the @...@ fields. The instance is disposable (terminated on
# `cloud.sh down` or when idle); everything that must survive lives on the data volume,
# mounted at /data: the checkout, the toolchain, Docker (OpenLane image, PDK), the apt
# package cache, the job logs and the run ledger.
set -euxo pipefail
exec > >(tee -a /var/log/pulsar-init.log) 2>&1

VOL=@VOL@
ATTACH_MIN=@ATTACH_MIN@      # longer when cloud.sh first moves the data volume to this zone
case $ATTACH_MIN in ''|*[!0-9]*) ATTACH_MIN=10 ;; esac
IDLE_MIN=@IDLE_MIN@
MAX_HOURS=@MAX_HOURS@
TYPE=@TYPE@
MARKET=@MARKET@
PRICE=@PRICE@

imds() {
  local tok
  tok=$(curl -sS -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
  curl -sS -H "X-aws-ec2-metadata-token: $tok" "http://169.254.169.254/latest/meta-data/$1"
}
IID=$(imds instance-id)

# ------------------------------------------------------------------ data volume
# cloud.sh attaches it right after launch; on Nitro it shows up as an NVMe disk whose
# serial is the volume id without the dash.
# VOL=any: cloud.sh moves the data volume to this zone after the launch, so its id is not
# known yet; then the data volume is the EBS disk that is not the root disk.
BYID=${BYID:-/dev/disk/by-id}
root_disk=$(lsblk -no PKNAME "$(findmnt -n -o SOURCE /)" 2> /dev/null || true)
data_dev() {
  if [ "$VOL" != any ]; then echo "$BYID/nvme-Amazon_Elastic_Block_Store_${VOL/-/}"; return; fi
  local d
  for d in "$BYID"/nvme-Amazon_Elastic_Block_Store_vol*; do
    case $d in *-part*) continue ;; esac
    [ -e "$d" ] && [ "$(basename "$(readlink -f "$d")")" != "$root_disk" ] && { echo "$d"; return; }
  done
  echo /nonexistent
}
for _ in $(seq $((ATTACH_MIN * 60))); do dev=$(data_dev); [ -e "$dev" ] && break; sleep 1; done
if [ ! -e "$dev" ]; then echo "data volume $VOL not attached in $ATTACH_MIN min: power off"; systemctl poweroff; exit 1; fi
blkid "$dev" || mkfs.ext4 -q -L pulsar-data "$dev"
mkdir -p /data
mount -o noatime "$dev" /data
mkdir -p /data/home /data/docker /data/apt/partial /data/jobs /data/ledger
touch /data/jobs/.active                       # the idle clock starts now
for d in pulsar tools .local .cache; do
  mkdir -p "/data/home/$d"
  [ -L "/home/ubuntu/$d" ] || rm -rf "/home/ubuntu/$d"
  ln -sfn "/data/home/$d" "/home/ubuntu/$d"
done
chown -R ubuntu:ubuntu /data/home /data/jobs
chown -h ubuntu:ubuntu /home/ubuntu/pulsar /home/ubuntu/tools /home/ubuntu/.local /home/ubuntu/.cache

cat > /etc/pulsar-worker.env <<EOF
IID=$IID
TYPE=$TYPE
MARKET=$MARKET
PRICE=$PRICE
BOOT=$(date +%s)
IDLE_MIN=$IDLE_MIN
MAX_HOURS=$MAX_HOURS
EOF

# ------------------------------------------------------------------ watchdog first
# Installed before the packages, so a failed install still ends in a power-off.
install -m 755 /dev/stdin /usr/local/sbin/pulsar-watchdog <<'WD'
@WATCHDOG@
WD
cat > /etc/systemd/system/pulsar-watchdog.service <<'EOF'
[Unit]
Description=PULSAR worker idle / time-cap watchdog
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/pulsar-watchdog
EOF
cat > /etc/systemd/system/pulsar-watchdog.timer <<'EOF'
[Unit]
Description=PULSAR worker watchdog, every minute
[Timer]
OnBootSec=1min
OnUnitActiveSec=1min
AccuracySec=5s
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl enable --now pulsar-watchdog.timer

# ------------------------------------------------------------------ packages
# The .deb files are cached on the data volume: after the first boot nothing is downloaded.
echo 'Dir::Cache::Archives "/data/apt/";' > /etc/apt/apt.conf.d/90pulsar-cache
rm -f /etc/apt/apt.conf.d/docker-clean
mkdir -p /etc/docker
echo '{"data-root": "/data/docker"}' > /etc/docker/daemon.json
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q --no-install-recommends \
  build-essential python3-venv python3-dev git rsync make zlib1g-dev ccache docker.io
usermod -aG docker ubuntu
systemctl enable --now docker

cat > /etc/profile.d/pulsar-worker.sh <<'EOF'
# PULSAR cloud worker: heavy targets run here, never dispatched again (scripts/cloud.sh).
export PULSAR_WORKER=1
EOF
touch /data/jobs/.active
echo "pulsar worker ready"
touch /run/pulsar-ready
