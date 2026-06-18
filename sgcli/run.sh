#!/usr/bin/env bash
# Submit all sgcli end-to-end tests in parallel.
#
# Usage:
#   ./run.sh                       # uses default profile (SGCCLI)
#   ./run.sh -p my-profile         # override profile
#   ./run.sh -p my-profile --watch # stream logs (interleaved with parallel runs)
set -euo pipefail

PROFILE="${SGCLI_PROFILE:-SGCCLI}"
WATCH=""

while [[ $# -gt 0 ]]; do
  case $1 in
    -p|--profile) PROFILE="$2"; shift 2 ;;
    --watch)      WATCH="--watch"; shift ;;
    -h|--help)
      echo "Usage: $0 [-p PROFILE] [--watch]"
      exit 0
      ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

JOBS=(
  "hello_world/train_workload.yaml"        # H100, 8 GPU
  "error/train.yaml"                       # H100, 8 GPU (expected to fail)
  "hello_world_a10/train_workload.yaml"    # A10,  2 GPU
  "error_a10/train.yaml"                   # A10,  2 GPU (expected to fail)
)

echo "Submitting ${#JOBS[@]} test jobs (profile: $PROFILE)"
for job in "${JOBS[@]}"; do
  echo "  >>> $job"
  sgcli run -f "$SCRIPT_DIR/$job" -p "$PROFILE" $WATCH &
done

wait
echo "All jobs submitted (and watched, if --watch)."
