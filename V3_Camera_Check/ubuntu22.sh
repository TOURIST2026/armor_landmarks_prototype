#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
mode="${1:-check}"
case "$mode" in
  info) exec sh machine.sh ;;
  check|camera|preview) ;;
  *) echo "Usage: bash ubuntu22.sh [info|check|camera|preview]"; exit 2 ;;
esac
sh machine.sh
if ! command -v cmake >/dev/null || ! command -v c++ >/dev/null; then
    echo "Missing build tools. Install with: sudo apt install build-essential cmake"
    exit 2
fi
opts=(-DCMAKE_BUILD_TYPE=Release -DWITH_MVSDK=OFF -DWITH_PREVIEW=OFF)
if [[ -n "$OpenVINO_DIR" ]]; then
    if [[ ! -f "$OpenVINO_DIR/OpenVINOConfig.cmake" ]]; then
        echo "OpenVINO_DIR must contain OpenVINOConfig.cmake"; exit 2
    fi
    opts+=("-DOpenVINO_DIR=$OpenVINO_DIR")
elif [[ -f /opt/intel/openvino/runtime/cmake/OpenVINOConfig.cmake ]]; then
    opts+=("-DOpenVINO_DIR=/opt/intel/openvino/runtime/cmake")
fi
if [[ "$mode" != check ]]; then
    opts+=(-DWITH_MVSDK=ON)
    if [[ -n "$MV_INCLUDE" ]]; then
        [[ -f "$MV_INCLUDE/CameraApi.h" ]] || { echo "Check MV_INCLUDE"; exit 2; }
        opts+=("-DMV_INCLUDE=$MV_INCLUDE")
    fi
    if [[ -n "$MV_LIB" ]]; then
        [[ -f "$MV_LIB" ]] || { echo "Check MV_LIB"; exit 2; }
        opts+=("-DMV_LIB=$MV_LIB")
    fi
    if [[ -n "$MVSDK_ROOT" ]]; then opts+=("-DMVSDK_ROOT=$MVSDK_ROOT"); fi
fi
if [[ "$mode" == preview ]]; then opts+=(-DWITH_PREVIEW=ON); fi
dir="build-$mode"
cmake -S . -B "$dir" "${opts[@]}"
cmake --build "$dir" --parallel 2
(cd "$dir" && ctest --output-on-failure)
if [[ "$mode" != check ]]; then
    echo "Next run ./$dir/v3_camera --list"
fi
