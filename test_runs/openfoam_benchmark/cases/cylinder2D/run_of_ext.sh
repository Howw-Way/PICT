#!/bin/bash
# OpenFOAM extension: run_of_ext.sh <t end> <chunk> <write interval>
cd "$(dirname "$0")"; exec ./run_of_chunks.sh extension $1 $2 $3 $([ $3 -lt $2 ] && echo npz)
