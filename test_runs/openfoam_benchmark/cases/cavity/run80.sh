#!/bin/bash
# Re = 100 on 80 x 80 in chunks; stops at the first failure
for p in 1 0; do n=0; until [ -f pict/re100_80_$p.npz ]; do ../../lib/py_pict.sh study_re100.py pict 80 $p 200 || exit 1; n=$((n+1)); [ $n -gt 15 ] && exit 2; done; done
NOGPU=1 ../../lib/py_pict.sh plot.py
