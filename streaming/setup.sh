#!/usr/bin/env bash
# Upload the bundled wheel to a UC Volume so SGC jobs can install from it.
#
# Usage:
#   ./setup.sh                                                    # uses defaults below
#   ./setup.sh -p PROFILE -c CATALOG -s SCHEMA -v VOLUME
#
# Defaults match the run.sh / dependencies.yaml convention.
set -euo pipefail

PROFILE="${SGCLI_PROFILE:-SGCCLI}"
CATALOG="main"
SCHEMA="guanyu_chen"
VOLUME="sgc"
SUBDIR="wheels"

while [[ $# -gt 0 ]]; do
  case $1 in
    -p|--profile)  PROFILE="$2"; shift 2 ;;
    -c|--catalog)  CATALOG="$2"; shift 2 ;;
    -s|--schema)   SCHEMA="$2";  shift 2 ;;
    -v|--volume)   VOLUME="$2";  shift 2 ;;
    -h|--help)
      echo "Usage: $0 [-p PROFILE] [-c CATALOG] [-s SCHEMA] [-v VOLUME]"
      exit 0
      ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCAL_WHEEL=$(ls "$SCRIPT_DIR"/wheels/mosaicml_streaming-*.whl 2>/dev/null | head -1)

if [[ -z "$LOCAL_WHEEL" ]]; then
  echo "ERROR: no wheel found under $SCRIPT_DIR/wheels/"
  exit 1
fi

WHEEL_BASENAME=$(basename "$LOCAL_WHEEL")
TARGET="dbfs:/Volumes/$CATALOG/$SCHEMA/$VOLUME/$SUBDIR/$WHEEL_BASENAME"
TARGET_PATH="/Volumes/$CATALOG/$SCHEMA/$VOLUME/$SUBDIR/$WHEEL_BASENAME"

echo "Uploading $WHEEL_BASENAME"
echo "  from: $LOCAL_WHEEL"
echo "  to:   $TARGET (profile: $PROFILE)"

# Ensure the volume + wheels subdir exist (idempotent)
databricks api post /api/2.1/unity-catalog/volumes --profile "$PROFILE" \
  --json "{\"catalog_name\":\"$CATALOG\",\"schema_name\":\"$SCHEMA\",\"name\":\"$VOLUME\",\"volume_type\":\"MANAGED\"}" \
  >/dev/null 2>&1 || true

databricks fs mkdir "dbfs:/Volumes/$CATALOG/$SCHEMA/$VOLUME/$SUBDIR" --profile "$PROFILE" \
  >/dev/null 2>&1 || true

databricks fs cp "$LOCAL_WHEEL" "$TARGET" --profile "$PROFILE" --overwrite

echo ""
echo "Done. Make sure dependencies.yaml references:"
echo "  $TARGET_PATH"
