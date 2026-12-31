#!/bin/bash
# solve_long.sh <run> <end1> <end2> ...: continues a prepared OpenFOAM run from its latest time in chunks (one queued job each); older time directories are removed after each chunk
cd "$(dirname "$0")/of/$1"; shift; O=../../../../lib/ofenv.sh
for e in "$@"; do
  sed -i "s/^startFrom .*/startFrom latestTime;/; s/^endTime .*/endTime $e;/" system/controlDict
  $O pisoFoam > log.pisoFoam.$e 2>&1 || exit 1; echo "solved to $e"
  ls -d [0-9]* | grep -v orig | grep -vx 0 | sort -g | head -n -1 | xargs -r rm -r
done
