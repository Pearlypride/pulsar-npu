#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Watchdog of the cloud worker (stage 8d, ADR-0023), run as root every minute by a systemd
# timer. It powers the machine off (= terminate: the instance is launched with
# shutdown-behavior terminate; the data volume stays):
#   - after IDLE_MIN minutes without a running job and without a sync / run from cloud.sh
#     (they touch /data/jobs/.active);
#   - after MAX_HOURS hours of uptime, whatever runs (a hung job cannot keep it alive).
# Every minute it also writes the run ledger (/data/ledger/<instance>.json: boot and
# last-alive time, type, market, price), which cloud.sh reads to account the hours, and
# the state cloud.sh status shows (/data/jobs/watchdog.json). A spot interruption notice
# is copied into the log of every running job.
set -u
# shellcheck source=/dev/null
. /etc/pulsar-worker.env
now=$(date +%s)
act=/data/jobs/.active

running=0
for p in /data/jobs/*.pid; do
  [ -e "$p" ] || continue
  if kill -0 "$(cat "$p")" 2>/dev/null; then
    running=$((running + 1))
  else
    rm -f "$p"
  fi
done
[ "$running" -gt 0 ] && touch "$act"
[ -e "$act" ] || touch "$act"
idle_min=$(((now - $(stat -c %Y "$act")) / 60))
up_s=$(cut -d. -f1 /proc/uptime)

printf '{"instance":"%s","type":"%s","market":"%s","price":%s,"boot":%s,"last_alive":%s}\n' \
  "$IID" "$TYPE" "$MARKET" "$PRICE" "$BOOT" "$now" > "/data/ledger/$IID.json.tmp"
mv "/data/ledger/$IID.json.tmp" "/data/ledger/$IID.json"
printf '{"running_jobs":%d,"idle_min":%d,"idle_limit_min":%d,"uptime_s":%d,"max_hours":%d,"time":%d}\n' \
  "$running" "$idle_min" "$IDLE_MIN" "$up_s" "$MAX_HOURS" "$now" > /data/jobs/watchdog.json

if [ "$MARKET" = spot ]; then
  tok=$(curl -sS -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
  action=$(curl -sS -m 2 -f -H "X-aws-ec2-metadata-token: $tok" \
           http://169.254.169.254/latest/meta-data/spot/instance-action 2>/dev/null || true)
  if [ -n "$action" ] && [ ! -e /run/pulsar-spot-notice ]; then
    touch /run/pulsar-spot-notice
    for p in /data/jobs/*.pid; do
      [ -e "$p" ] && echo "pulsar-worker: SPOT INTERRUPTION NOTICE ($action): the machine goes away in ~2 min" \
        >> "${p%.pid}.log"
    done
  fi
fi

stop() {
  echo "$(date -u +%FT%TZ) $IID: $1: power off" >> /data/ledger/events.log
  for p in /data/jobs/*.pid; do
    [ -e "$p" ] && echo "pulsar-worker: $1: power off" >> "${p%.pid}.log"
  done
  sync
  systemctl poweroff
}
if [ "$up_s" -ge $((MAX_HOURS * 3600)) ]; then
  stop "time cap of $MAX_HOURS h reached"
elif [ "$running" -eq 0 ] && [ "$idle_min" -ge "$IDLE_MIN" ]; then
  stop "idle for $idle_min min"
fi
