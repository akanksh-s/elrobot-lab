#!/usr/bin/env bash
# Start NormaCore Station from a fixed folder so calibration is always found.
#
# Station keeps saved calibration in ./station_data, relative to the folder it
# is started from. Starting it from any other folder creates a fresh, empty
# station_data there, and the arms look uncalibrated. This script always uses
# the station_data next to this file.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

DATA_DIR="$PWD/station_data"
echo "Station data folder: $DATA_DIR"

if pgrep -x station >/dev/null; then
    echo "Station is already running (pid $(pgrep -x station)). Stop it first: pkill -INT -x station"
    exit 1
fi

# Use the dialout group even if this login session predates joining it.
if id -nG | grep -qw dialout; then
    exec ./station --web --tcp --normfs-base-folder "$DATA_DIR" "$@"
else
    exec sg dialout -c "./station --web --tcp --normfs-base-folder '$DATA_DIR' $*"
fi
