#!/bin/bash
# all cavity animations, one lock per video
for c in cavity cavityFine cavityGrade cavityHighRe cavityClipped; do for m in stock predictor; do NOGPU=1 ../../lib/py_pict.sh video.py $c $m || echo "FAILED $c $m"; done; done
