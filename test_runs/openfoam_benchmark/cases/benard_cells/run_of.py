"""OpenFOAM v2412 buoyantBoussinesqPimpleFoam. 'tutorial' = as shipped, only the output changed (ascii, 12 digits, every step, function objects solverInfo/streamlines dropped).
All other runs are EXTENSIONS. usage: run_of.py name [name ...] | all"""
import sys; from common import *
R = { # name: (nx, ny, dt, end time, write interval, schemes, beta, momentumPredictor)
 "tutorial":     (90, 10, 1, 1000, 1, None, None, None),
 "tut_long":     (90, 10, 1, 6000, 5, None, None, None),
 "linear":       (90, 10, 1, 6000, 5, LINEAR, None, None),
}
for n in (list(R) if sys.argv[1] == "all" else sys.argv[1:]):
    nx, ny, dt, te, w, sch, beta, pred = R[n]; d = "of/" + n
    make_of(d, nx, ny, dt, sch, beta, pred); r = run_of(d, "of_npz/" + n, nx, ny, te, w, chunk=te if n == "tutorial" else 500.0, keep=[te])
    dg = diag(r["t"], r["T"], r["U"], H/ny); print("%-14s t=%g rolls %s Nu floor %.5f ceil %.5f vol %.5f umax %.5f ke %.4e" % (n, r["t"][-1], rolls_str(r["U"][-1]), dg["nu_floor"][-1], dg["nu_ceil"][-1], dg["nu_vol"][-1], dg["umax"][-1], dg["ke"][-1]), flush=True)
