#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
action="${1:-test}"
if [[ "$(uname -m)" != x86_64 ]]; then echo 'This kit requires Linux x86_64. ARM needs different SDK and OpenVINO files.'; exit 2; fi
case "$action" in
  deps)
    sudo apt-get update
    sudo apt-get install -y build-essential cmake python3 libusb-1.0-0 libharfbuzz0b
    exit ;;
  usb)
    # Only grant the current user access to matching connected USB devices.
    command -v setfacl >/dev/null || sudo apt-get install -y acl
    found=0
    for d in /sys/bus/usb/devices/*; do
      [[ -r "$d/idVendor" ]] || continue
      case "$(cat "$d/idVendor")" in
        f622|080b)
          node=$(printf '/dev/bus/usb/%03d/%03d' "$(cat "$d/busnum")" "$(cat "$d/devnum")")
          echo "Grant $(id -un) temporary access to $node"
          sudo setfacl -m "u:$(id -u):rw" "$node"
          found=1 ;;
      esac
    done
    if [[ "$found" == 0 ]]; then echo 'No matching USB device. Check cable, product and vendor ID.'; exit 1; fi
    exit ;;
  test|preview|check|list|capture) ;;
  *) echo 'Usage: bash run.sh deps|check|usb|list|capture|test|preview'; exit 2 ;;
esac
for bin in python3 cmake c++; do command -v "$bin" >/dev/null || { echo 'Run bash run.sh deps'; exit 2; }; done
sha256sum --check vendor/SHA256SUMS
ov="$root/build-runtime"
if [[ ! -f "$ov/.complete-2541" ]]; then
  mkdir -p "$ov"
  python3 -m zipfile -e vendor/openvino-2025.4.1-x64.zip "$ov"
  touch "$ov/.complete-2541"
fi
mv="$root/vendor/mindvision"
export LD_LIBRARY_PATH="$ov/openvino/libs:$mv/lib/x64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mode=OFF
if [[ "$action" == preview ]]; then
  mode=ON
  if ! pkg-config --exists opencv4 2>/dev/null; then sudo apt-get install -y libopencv-dev pkg-config; fi
fi
dir=build-kit-$mode
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DWITH_MVSDK=ON -DWITH_PREVIEW="$mode" \
  -DOpenVINO_DIR="$ov/openvino/cmake" -DMV_INCLUDE="$mv/include" -DMV_LIB="$mv/lib/x64/libMVSDK.so"
cmake --build "$dir" --parallel 2
(cd "$dir" && ctest --output-on-failure)
if [[ "$action" == check ]]; then exit 0; fi
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
  list) exec "$dir/v3_camera" --list ;;
  capture) exec "$dir/v3_camera" --capture-only --frames 1200 "$@" ;;
  preview) exec "$dir/v3_camera" --preview --frames 3600 "$@" ;;
  test) exec "$dir/v3_camera" --frames 3600 "$@" ;;
esac
