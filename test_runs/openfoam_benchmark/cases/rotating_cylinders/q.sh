#!/bin/bash
# all PICT runs. name n variant dt T keys (init=exact: start from the exact steady state to shorten the way to the discrete steady state, decay rate 10.2 /s).
# A job holds the shared lock for at most ~3 min (exit code 3 = checkpoint written, call again); finished runs are skipped, so q.sh can be restarted at any time.
cd "$(dirname "$0")"
run() { while true; do ../../lib/py_pict.sh run_pict.py "$@" >> pict_run.log 2>&1; rc=$?; [ $rc = 3 ] || break; sleep 2; done; [ $rc = 0 ] || echo "FAILED rc=$rc $*" >> pict_run.log; }
run chk_p40_tight 40 predictor 2e-4 0.02 ptol=1e-9 atol=1e-8 -- chk_s40 40 stock 2e-4 0.02 -- chk_p40_ring 40 predictor 2e-4 0.02 ring=1
run s40 40 stock 2e-4 1.2
run p40 40 predictor 2e-4 1.2
run s20 20 stock 2e-4 0.7 init=exact -- p20 20 predictor 2e-4 0.7 init=exact
run s40_dt4 40 stock 4e-4 0.8 init=exact -- s40_dt8 40 stock 8e-4 0.8 init=exact -- p40_dt8 40 predictor 8e-4 0.8 init=exact
run s80 80 stock 2e-4 0.7 init=exact every=50
run p80 80 predictor 2e-4 0.7 init=exact every=50
