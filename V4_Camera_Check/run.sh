#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
sdk="$root/../V3_Camera_Check"
action="${1:-test}"
[[ "$(uname -m)" == x86_64 ]] || { echo "Requires Linux x86_64"; exit 2; }
export MVS_ROOT="${MVS_ROOT:-/opt/MVS}"
backend="${HIK_BACKEND:-auto}"
if [[ "$backend" == auto ]]; then
    backend=aravis
    if [[ -f "$MVS_ROOT/include/MvCameraControl.h" && -f "$MVS_ROOT/lib/64/libMvCameraControl.so" ]]; then backend=mvs; fi
fi
case "$backend" in mvs|aravis) ;; *) echo 'HIK_BACKEND must be auto, mvs or aravis'; exit 2;; esac
echo "Hikrobot MV-CS016-10UC | backend=$backend"
case "$action" in
  usb)
    command -v setfacl >/dev/null || sudo apt-get install -y acl
    found=0
    for d in /sys/bus/usb/devices/*; do
      [[ -r "$d/idVendor" && -r "$d/idProduct" ]] || continue
      [[ "$(cat "$d/idVendor"):$(cat "$d/idProduct")" == 2bdf:0001 ]] || continue
      node=$(printf '/dev/bus/usb/%03d/%03d' "$(cat "$d/busnum")" "$(cat "$d/devnum")")
      echo "Hikrobot USB $node speed $(cat "$d/speed") Mb/s"
      sudo setfacl -m "u:$(id -u):rw" "$node"
      found=1
    done
    [[ "$found" == 1 ]] || { echo 'No 2bdf:0001. Check lsusb'; exit 1; }
    exit 0 ;;
  deps|test|preview|check|list|capture|bench) ;;
  *) echo 'Usage: bash run.sh deps|usb|list|check|capture|test|preview|bench'; exit 2 ;;
esac
(cd "$sdk" && sha256sum -c vendor/SHA256SUMS)
if [[ "$action" == deps ]]; then
  packages=(build-essential cmake python3 libusb-1.0-0 acl pkg-config libopencv-dev)
  if [[ "$backend" == aravis ]]; then
    packages+=(libglib2.0-dev libxml2-dev libusb-1.0-0-dev libopencv-core-dev libopencv-imgproc-dev)
  fi
  missing=()
  for p in "${packages[@]}"; do
    if [[ "$(dpkg-query -W -f='${Status}' "$p" 2>/dev/null || true)" != 'install ok installed' ]]; then missing+=("$p"); fi
  done
  if ((${#missing[@]})); then sudo apt-get update; sudo apt-get install -y "${missing[@]}"; fi
  exit 0
fi
for bin in python3 cmake c++; do command -v "$bin" >/dev/null || { echo 'Run bash run.sh deps'; exit 2; }; done
ov="$root/build-runtime"
if [[ ! -f "$ov/.complete-2541" ]]; then
  mkdir -p "$ov"
  python3 -m zipfile -e "$sdk/vendor/openvino-2025.4.1-x64.zip" "$ov"
  touch "$ov/.complete-2541"
fi
mode=OFF
if [[ "$action" == preview ]]; then
  mode=ON
  if ! pkg-config --exists opencv4 2>/dev/null; then sudo apt-get install -y libopencv-dev pkg-config; fi
fi
flags=()
if [[ "$backend" == mvs ]]; then
  libs="$MVS_ROOT/lib/64"
  export MVCAM_COMMON_RUNENV="${MVCAM_COMMON_RUNENV:-$MVS_ROOT/lib}"
  flags+=(-DWITH_HIK=ON)
else
  arv="$root/build-aravis-0.8.20"
  if [[ ! -f "$arv/.done" ]]; then
    mkdir -p "$arv"
    for deb in "$sdk"/vendor/aravis/*.deb; do dpkg-deb -x "$deb" "$arv"; done
    touch "$arv/.done"
  fi
  libs="$arv/usr/lib/x86_64-linux-gnu"
  flags+=(-DWITH_HIK=OFF "-DARV_ROOT=$arv/usr")
fi
export LD_LIBRARY_PATH="$ov/openvino/libs:$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
dir="build-hik-$backend-$mode"
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DWITH_PREVIEW="$mode" -DOpenVINO_DIR="$ov/openvino/cmake" "${flags[@]}"
cmake --build "$dir" --parallel 2
(cd "$dir" && ctest --output-on-failure)
if [[ "$action" == check ]]; then exit 0; fi
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
  bench) exec "$dir/v41_check" "$@" ;;
  list) exec "$dir/v41_camera" --list ;;
  capture) exec "$dir/v41_camera" --capture-only --frames 1200 "$@" ;;
  preview) exec "$dir/v41_camera" --preview --frames 3600 "$@" ;;
  test) exec "$dir/v41_camera" --frames 3600 "$@" ;;
esac
