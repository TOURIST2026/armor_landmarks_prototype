#!/usr/bin/env bash
cd "$(dirname "$0")"
if [[ $# -eq 0 ]]; then set -- check; fi
exec bash run.sh "$@"
