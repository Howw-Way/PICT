# machine settings, sourced by py_pict.sh and ofenv.sh. The defaults are the workstation of 2026-12; on another machine export the variables instead of editing this file.
L=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PICT_ROOT=${PICT_ROOT:-$(cd "$L/../../.." && pwd)}                      # PICT repository
export PICT_EXT=${PICT_EXT:-$PICT_ROOT/build/pict_ext_inc}                       # directory with the compiled PISOtorch*.so
export BENCH_PYTHON=${BENCH_PYTHON:-/home/howw/anaconda3/envs/inc/bin/python}    # python with torch, numpy, scipy, matplotlib
export OPENFOAM_ENV=${OPENFOAM_ENV:-/home/howw/anaconda3/envs/openfoam}          # conda environment with OpenFOAM v2412 (bin/, tutorials/)
export FFMPEG=${FFMPEG:-/usr/bin/ffmpeg}                                         # needs libx264
export BENCH_CORES=${BENCH_CORES-6,7}                                            # cores to pin to; set it empty (BENCH_CORES=) for no pinning, e.g. inside a batch job
[ -n "$BENCH_CORES" ] && PIN="taskset -c $BENCH_CORES" || PIN=
# BENCH_HOLD=1 skips the job queue (gpu.lock / cpu.lock) and the temperature gate (cool.sh); both only protect the workstation, which crashes under load
