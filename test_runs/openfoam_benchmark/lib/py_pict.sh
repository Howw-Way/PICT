#!/bin/bash
# python of the PICT build, pinned to 2 cores (settings: site.sh). The machine hard-crashed twice on 2026-12-30, so jobs queue:
#   GPU jobs take gpu.lock, shared with the PICT-les and PICT-rans sessions: one GPU job at a time over ALL sessions.
#   NOGPU=1 lib/py_pict.sh ... (analysis, rendering; no GPU visible) and ofenv.sh take cpu.lock: one CPU job at a time over all benchmark cases.
# usage: lib/py_pict.sh script.py args...
. "$(dirname "${BASH_SOURCE[0]}")/site.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$PICT_EXT:$PICT_ROOT:$L
if [ -z "$BENCH_HOLD" ]; then
  if [ -n "$NOGPU" ]; then export CUDA_VISIBLE_DEVICES=; K=cpu.lock; else K=gpu.lock; fi
  exec 9>>$L/$K; flock 9
  . $L/cool.sh; export BENCH_HOLD=1
fi
$PIN $BENCH_PYTHON "$@"; rc=$?; sync -f $L; exit $rc
