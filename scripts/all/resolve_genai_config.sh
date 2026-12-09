#!/bin/bash
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# Resolve the scorecard config file for a given variant and run mode.
#
#   regression_nightly → GenAILab/configs/<variant>_nightly.yaml
#   regression_weekly  → GenAILab/configs/<variant>_weekly.yaml
#   acceptance         → GenAILab/configs/<variant>_acceptance.yaml
#   ad_hoc             → the base64 config, decoded to a staging file
#
# Usage:
#   scripts/all/resolve_genai_config.sh <variant> <run_mode> [b64_config]
#
# Outputs (via GITHUB_OUTPUT if set, otherwise stdout):
#   path=<resolved config path>

set -euo pipefail

VARIANT="${1:?Usage: $0 <variant> <run_mode> [b64_config]}"
RUN_MODE="${2:?Usage: $0 <variant> <run_mode> [b64_config]}"
B64_CONFIG="${3:-}"

CONFIG_DIR="GenAILab/configs"
STAGING_PATH="GenAILab/scorecard_config.yaml"

case "$RUN_MODE" in
  ad_hoc)
    if [ -z "$B64_CONFIG" ]; then
      echo "Error: run mode ad_hoc needs a base64-encoded config."
      exit 1
    fi
    if ! echo "$B64_CONFIG" | base64 -d > "$STAGING_PATH" 2>/dev/null; then
      echo "Error: Failed to decode base64 config. Please ensure the input is valid base64."
      exit 1
    fi
    if [ ! -s "$STAGING_PATH" ]; then
      echo "Error: Decoded config file is empty."
      exit 1
    fi
    echo "Saved ad-hoc config to $STAGING_PATH"
    cat "$STAGING_PATH"
    CONFIG_PATH="$STAGING_PATH"
    ;;
  regression_nightly|regression_weekly|acceptance)
    CONFIG_PATH="$CONFIG_DIR/${VARIANT}_${RUN_MODE#regression_}.yaml"
    if [ ! -f "$CONFIG_PATH" ]; then
      echo "Error: config for run mode $RUN_MODE not found: $CONFIG_PATH"
      exit 1
    fi
    echo "Using $RUN_MODE config: $CONFIG_PATH"
    ;;
  *)
    echo "Error: unknown run mode '$RUN_MODE'; expected regression_nightly, regression_weekly, acceptance or ad_hoc."
    exit 1
    ;;
esac

if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "path=$CONFIG_PATH" >> "$GITHUB_OUTPUT"
else
  echo "path=$CONFIG_PATH"
fi
