#!/bin/bash
# batch.sh <run> ...: PICT runs in jobs of at most ~4 min; a job that stops at its time budget (exit code 3) is queued again and continues from its checkpoint
cd "$(dirname "$0")"
while true; do ../../lib/py_pict.sh run_pict.py "$@" > log.job 2>&1; rc=$?; grep -E "steps|stopped|restarted|Error|error" log.job >> log.pict; [ $rc -eq 3 ] || break; sleep 1; done
echo "batch finished rc=$rc" >> log.pict; [ $rc -eq 0 ] || tail -20 log.job >> log.pict
