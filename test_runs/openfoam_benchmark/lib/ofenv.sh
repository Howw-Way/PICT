#!/bin/bash
# run a command in the 'openfoam' conda env (OpenFOAM v2412): lib/ofenv.sh <cmd...>. Takes cpu.lock (one CPU job over all cases) unless called from a py_pict.sh script; pinned to 2 cores; serial solvers only.
. "$(dirname "${BASH_SOURCE[0]}")/site.sh"
E=$OPENFOAM_ENV
export CONDA_PREFIX=$E
export PATH=$E/bin:$PATH OMP_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH
for f in $E/etc/conda/activate.d/*.sh; do . "$f" >/dev/null 2>&1; done
if [ -z "$BENCH_HOLD" ]; then exec 9>>$L/cpu.lock; flock 9; . $L/cool.sh; export BENCH_HOLD=1; fi
exec $PIN "$@"
