#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
#
# Monthly cost budgets pulsar-50 / pulsar-200 / pulsar-500 with e-mail alerts at 80 % of the
# actual spend and 100 % of the forecast (docs/f2-bringup.md, step 1). Free (budgets without
# actions cost nothing), but it changes account configuration: run it only after the go-ahead.
# The address is an argument so that it never lands in the repository.
#
#   scripts/aws_budgets.sh <alert e-mail> [profile]
set -euo pipefail

EMAIL=${1:?usage: aws_budgets.sh <alert e-mail> [profile]}
export AWS_PROFILE=${2:-${AWS_PROFILE:-pulsar}}
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

sub="{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$EMAIL\"}"
notes="[{\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":80,\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[$sub]},
        {\"Notification\":{\"NotificationType\":\"FORECASTED\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":100,\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[$sub]}]"

for L in 50 200 500; do
  name=pulsar-$L
  if aws budgets describe-budget --account-id "$ACCOUNT" --budget-name "$name" >/dev/null 2>&1; then
    echo "$name: exists, left as is"
    continue
  fi
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget "{\"BudgetName\":\"$name\",\"BudgetLimit\":{\"Amount\":\"$L\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\"}" \
    --notifications-with-subscribers "$notes"
  echo "$name: created"
done

# The policy scopes budgets to pulsar-*, so list them one by one (describe-budgets needs budget/*).
for L in 50 200 500; do
  aws budgets describe-budget --account-id "$ACCOUNT" --budget-name "pulsar-$L" \
    --query "Budget.[BudgetName,BudgetLimit.Amount,CalculatedSpend.ActualSpend.Amount]" --output text
  aws budgets describe-notifications-for-budget --account-id "$ACCOUNT" --budget-name "pulsar-$L" \
    --query "Notifications[].[NotificationType,Threshold]" --output text
done
