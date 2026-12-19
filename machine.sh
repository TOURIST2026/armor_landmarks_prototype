#!/bin/sh
echo "Architecture: $(uname -m)"
if [ -f /etc/os-release ]; then grep '^PRETTY_NAME=' /etc/os-release; fi
command -v lscpu >/dev/null && LC_ALL=C lscpu | grep -E '^Model name:|^CPU\(s\):|^Core\(s\) per socket:'
command -v cmake >/dev/null && cmake --version | head -n 1
command -v c++ >/dev/null && c++ --version | head -n 1
echo "OpenVINO_DIR=${OpenVINO_DIR:-unset}"
echo "Camera SDK and usable frame rate must be checked with vendor demo."
