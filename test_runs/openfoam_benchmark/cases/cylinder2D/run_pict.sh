#!/bin/bash
# loop over run_pict.py chunks, releasing the GPU slot after each. arguments: those of run_pict.py
cd "$(dirname "$0")"
while true; do ../../lib/py_pict.sh run_pict.py "$@"; r=$?; [ $r -eq 0 ] && break; [ $r -ne 3 ] && { echo "FAILED $r: $*"; exit $r; }; sleep 1.5; done
echo "finished: $*"
