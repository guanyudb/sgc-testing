#!/usr/bin/env bash
# Submit the streaming compatibility suite to SGC.
#
# Usage:
#   ./run.sh                       # uses default profile (SGCCLI)
#   ./run.sh -p my-profile         # override profile
#   ./run.sh -p my-profile --no-watch
set -euo pipefail

PROFILE="${SGCLI_PROFILE:-SGCCLI}"
WATCH="--watch"

while [[ $# -gt 0 ]]; do
  case $1 in
    -p|--profile) PROFILE="$2"; shift 2 ;;
    --no-watch)   WATCH=""; shift ;;
    -h|--help)
      echo "Usage: $0 [-p PROFILE] [--no-watch]"
      exit 0
      ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Submitting streaming suite (profile: $PROFILE)"
sgcli run -f "$SCRIPT_DIR/train_workload.yaml" -p "$PROFILE" $WATCH
