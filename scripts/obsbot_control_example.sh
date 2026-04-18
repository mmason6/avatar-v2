#!/usr/bin/env bash
# Example wrapper for OBSBOT Tiny 2 / Lite control from avatar-v2.
# If you built the SDK CLI (see libdev_v2.1.0_8/obsbot_cli/README.md), this script forwards to it.
# Otherwise it prints stub messages.
#
# Prefer pointing AVATAR_OBSBOT_CONTROL_CLI directly at the binary, e.g.:
#   export AVATAR_OBSBOT_CONTROL_CLI=/path/to/avatar-v2/libdev_v2.1.0_8/obsbot_cli/build/obsbot_cli
#
# Token argv[1]: normal | look-around | look-for-speaker |
#   pan-left-10 | pan-right-10 | tilt-up-10 | tilt-down-10 | zoom-in | zoom-out |
#   whiteboard | desk | closeup | upperbody | stop | recenter-home

set -euo pipefail

_THIS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_SDK_CLI="${OBSBOT_CLI_OVERRIDE:-$_THIS/../libdev_v2.1.0_8/obsbot_cli/build/obsbot_cli}"
if [[ -x "$_SDK_CLI" ]]; then
  exec "$_SDK_CLI" "$@"
fi

TOKEN="${1:-}"

case "$TOKEN" in
  normal)
    echo "[obsbot stub] Would set AI tracking: normal (replace with SDK / obsbot.py -ai normal)"
    ;;
  look-around)
    echo "[obsbot stub] Would run gimbal sweep (implement with OBSBOT SDK gimbal relative moves)"
    ;;
  look-for-speaker)
    echo "[obsbot stub] Would run speaker-search sweep (see obsbot_cli)"
    ;;
  pan-left-10|pan-right-10|tilt-up-10|tilt-down-10)
    echo "[obsbot stub] Would nudge gimbal ±10° (see obsbot_cli)"
    ;;
  zoom-in|zoom-out)
    echo "[obsbot stub] Would zoom ×2 / ÷2 (see obsbot_cli)"
    ;;
  whiteboard)
    echo "[obsbot stub] Would set mode whiteboard (obsbot.py -ai whiteboard)"
    ;;
  desk)
    echo "[obsbot stub] Would set mode desk"
    ;;
  closeup)
    echo "[obsbot stub] Would set mode closeup"
    ;;
  upperbody)
    echo "[obsbot stub] Would set mode upperbody"
    ;;
  stop)
    echo "[obsbot stub] Would set mode stop (static)"
    ;;
  recenter-home)
    echo "[obsbot stub] Would recenter to neutral forward/horizontal (see obsbot_cli)"
    ;;
  *)
    echo "Unknown token: $TOKEN" >&2
    exit 1
    ;;
esac
exit 0
