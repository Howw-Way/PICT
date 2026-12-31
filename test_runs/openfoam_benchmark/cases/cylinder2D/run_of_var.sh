#!/bin/bash
# labelled extra OpenFOAM runs: run_of_var.sh <name> <t end> ...
cd "$(dirname "$0")"
while [ $# -gt 1 ]; do ./cmd.sh run_of.py variant $1 $2 || exit 1; S=$(date +%s); (cd of/$1 && ../../../../lib/ofenv.sh pimpleFoam > log.pimpleFoam 2>&1) || echo "FAILED $1"; echo "$1 $2: $(( $(date +%s) - S )) s"; shift 2; done
