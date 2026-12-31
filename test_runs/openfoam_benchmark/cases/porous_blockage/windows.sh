#!/bin/bash
cd "$(dirname "$0")"; for n in "$@"; do NOGPU=1 ../../lib/py_pict.sh run_of.py window $n 2>&1 | grep -E "_w|rror" >> log.of6; done
