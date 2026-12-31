#!/bin/bash
# usage: run_of.sh name ...
cd "$(dirname "$0")"; L=../../lib
for n in "$@"; do
  NOGPU=1 $L/py_pict.sh run_of.py $n && (cd of/$n && ../../../../lib/ofenv.sh bash -c "blockMesh > log.blockMesh && renumberMesh -overwrite -constant > log.renumberMesh && checkMesh -allTopology -allGeometry -constant > log.checkMesh && pimpleFoam > log.pimpleFoam 2>&1") && NOGPU=1 $L/py_pict.sh convert_of.py $n || echo "$n FAILED"
done
