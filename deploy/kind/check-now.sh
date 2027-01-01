#!/usr/bin/env bash
# Run the hourly answer check right now and print what it and /health say.
#   bash deploy/kind/check-now.sh <label>
# Used by the drills: break something, run this, read the result.
set -u
K="kubectl --context kind-source-only-qa"
name="answer-check-${1:-now}-$(date +%H%M%S)"
started=$(date +%s)
$K create job "$name" --from=cronjob/demo-source-only-qa-answer-check >/dev/null
# A failed job is the alarm, so wait for either ending.
while :; do
  state=$($K get job "$name" -o jsonpath='{.status.conditions[?(@.status=="True")].type}')
  case "$state" in *Complete*|*Failed*) break ;; esac
  sleep 1
done
echo "job $name: $state after $(( $(date +%s) - started )) s"
$K logs "job/$name" | tail -1
echo "health: $(curl -s -m 10 http://127.0.0.1:8090/health)"
