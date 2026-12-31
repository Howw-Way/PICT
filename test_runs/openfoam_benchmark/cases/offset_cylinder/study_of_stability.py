"""EXTENSION: how stable is the OpenFOAM tutorial itself? Same mesh, varying solver tolerance and time step (lagged viscosity, explicit grad(U) & grad(nu))."""
import oc, os, re, sys, subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
def run(a):
    name, dt, ptol, prel, utol, kw = a; d = oc.make_case("stab_" + name, dt=dt, end=0.5 if dt < 0.0025 else 2.0, write_steps=100000, **kw)
    oc.sub(d + "/system/fvSolution", (r"tolerance\s+1e-6;", "tolerance %g;" % ptol), (r"relTol\s+0.1;", "relTol %g;" % prel), (r"tolerance\s+1e-05;", "tolerance %g;" % utol))
    try: oc.solve(d); ok = "finished"
    except RuntimeError: ok = "DIVERGED"
    L = open(d + "/log.nonNewtonianIcoFoam").read(); T = [float(x) for x in re.findall(r"\nTime = ([\d.e-]+)", L)]; co = [float(x) for x in re.findall(r"max: ([\d.e+-]+)", L)]; r = re.findall(r"Solving for Ux, Initial residual = ([\d.e+-]+)", L)
    s = "%-16s dt %.7f ptol %.0e rel %.0e Utol %.0e: %s at t = %.4f, max Co (last) %.3g, last initial Ux residuals %s" % (name, dt, ptol, prel, utol, ok, T[-1], co[-1], r[-2:]); print(s, flush=True); shutil.rmtree(d); return s
S = [("shipped", .0025, 1e-6, .1, 1e-5, {}), ("p_tight", .0025, 1e-11, .001, 1e-5, {}), ("U_tight", .0025, 1e-6, .1, 1e-12, {}), ("p1e-7_U1e-6", .0025, 1e-7, .1, 1e-6, {}), ("U1e-6", .0025, 1e-6, .1, 1e-6, {}), ("U1e-7", .0025, 1e-6, .1, 1e-7, {}),
     ("dt2_tight", .00125, 1e-10, .001, 1e-11, {}), ("dt4_tight", .000625, 1e-10, .001, 1e-11, {}), ("dt8_tight", .0003125, 1e-10, .001, 1e-11, {}), ("dt16_tight", .00015625, 1e-10, .001, 1e-11, {})]
with ThreadPoolExecutor(4) as ex: R = list(ex.map(run, S))
open("data/of_stability.txt", "w").write("\n".join(R) + "\n")
