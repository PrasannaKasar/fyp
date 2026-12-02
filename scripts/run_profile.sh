#!/usr/bin/env bash
# Run a command under an emulated edge-device profile (cgroup v2 memory cap + CPU pinning).
# Usage: scripts/run_profile.sh <iot-512m|pi4-4g|phone-6g> <command...>
set -euo pipefail
profile="$1"; shift
case "$profile" in
  iot-512m) ram=512M; cpus=0       ; threads=1 ;;
  pi4-4g)   ram=4G;   cpus=0-3     ; threads=4 ;;
  phone-6g) ram=6G;   cpus=0-7     ; threads=8 ;;
  *) echo "unknown profile: $profile" >&2; exit 2 ;;
esac
exec systemd-run --user --scope --quiet \
  -p MemoryMax="$ram" -p MemorySwapMax=0 \
  env OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" \
  taskset -c "$cpus" "$@"
