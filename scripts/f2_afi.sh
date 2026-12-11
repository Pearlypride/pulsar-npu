#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Turn the tarball of scripts/f2_build.sh into an AFI (docs/f2-bringup.md, step 5).
# PAID / OUTWARD-FACING: uploads to S3 and asks AWS to create an FPGA image. Run it only
# after the go-ahead for that step.
#
#   scripts/f2_afi.sh <dcp.tar> <s3-bucket> [region]
#   -> prints the AFI and AGFI ids; then wait until `aws ec2 describe-fpga-images
#      --fpga-image-ids <afi>` reports state "available" (typically tens of minutes).
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-pulsar}

TAR=${1:?usage: f2_afi.sh <dcp.tar> <s3-bucket> [region]}
BUCKET=${2:?s3 bucket}
REGION=${3:-us-east-1}
NAME=pulsar-$(basename "$TAR" .tar)

aws s3 cp "$TAR" "s3://$BUCKET/pulsar/dcp/$(basename "$TAR")" --region "$REGION"
aws ec2 create-fpga-image --region "$REGION" \
  --name "$NAME" --description "PULSAR INT8 NPU (github.com/Pearlypride/pulsar-npu)" \
  --input-storage-location "Bucket=$BUCKET,Key=pulsar/dcp/$(basename "$TAR")" \
  --logs-storage-location "Bucket=$BUCKET,Key=pulsar/logs/" \
  | tee "$(dirname "$TAR")/afi.json"
