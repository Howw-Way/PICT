#!/bin/bash
# a run stopped at step 50 and continued from its checkpoint must equal the uninterrupted chk_p40
cd "$(dirname "$0")"; P=../../lib/py_pict.sh; rm -f pict/*chk_p40_restart.npz
STOP_RUN=chk_p40_restart STOP_AT=50 $P run_pict.py chk_p40_restart 40 predictor 2e-4 0.02; echo "rc $?"; $P run_pict.py chk_p40_restart 40 predictor 2e-4 0.02
python3 -c "
import numpy as np; a, b = np.load('pict/chk_p40.npz'), np.load('pict/chk_p40_restart.npz'); print('restart vs continuous: U_end %.1e m/s, p_end %.1e, frames' % (abs(a['U_end'] - b['U_end']).max(), abs((a['p_end']-a['p_end'].mean()) - (b['p_end']-b['p_end'].mean())).max()), a['t'].shape, b['t'].shape)"
