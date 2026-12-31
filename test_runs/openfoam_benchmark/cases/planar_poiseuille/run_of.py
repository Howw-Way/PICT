"""OpenFOAM reference: tutorial incompressible/pimpleFoam/laminar/planarPoiseuille, setup "Stokes" (Newtonian), assembled as its Allrun does
(setups.orig/common + setups.orig/Stokes; blockMesh, renumberMesh -overwrite -constant, pimpleFoam). The "Maxwell" setup (viscoelastic) is out of scope.
Changed: output only (every step, 12 digits). The compiled WatersKing utility is not built (no source tree). Allrun uses 2 MPI ranks (Allrun-parallel); here serial
(Allrun of the same setup): the binaries link the dummy MPI library unless MPICH's is preloaded, and MPI runs are excluded by the load limits of this machine.
Extensions (NOT the tutorial): of/long (endTime 25), of/dt2, of/dt4 (dt/2, dt/4), of/euler (Euler ddt, the time scheme of PICT).
usage: run_of.sh name ...   (set-up here, solver through lib/ofenv.sh, then convert_of.py)"""
import os, re, shutil, sys
TUT = os.environ.get("OPENFOAM_ENV", "/home/howw/anaconda3/envs/openfoam") + "/tutorials/incompressible/pimpleFoam/laminar/planarPoiseuille/setups.orig"
RUNS = dict(tutorial={}, dt2=dict(deltaT=2.5e-3, writeInterval=2), dt4=dict(deltaT=1.25e-3, writeInterval=4), euler=dict(scheme="Euler"), long=dict(endTime=25, writeInterval=50))
def entry(path, key, val):
    s = open(path).read(); s, n = re.subn(r"(?m)^(\s*%s\s+)[^;]*;" % re.escape(key), lambda m: m.group(1) + str(val) + ";", s); assert n == 1, (path, key, n); open(path, "w").write(s)
def setup(name):
    d = "of/" + name; kw = dict(RUNS[name]); scheme = kw.pop("scheme", None)
    if os.path.exists(d): shutil.rmtree(d)
    shutil.copytree(TUT + "/common", d); shutil.copytree(TUT + "/Stokes", d, dirs_exist_ok=True); shutil.copytree(d + "/0.orig", d + "/0")
    for k, v in dict(writePrecision=12, timePrecision=8, writeControl="timeStep", writeInterval=1, **{k: v for k, v in kw.items() if k != "writeInterval"}).items(): entry(d + "/system/controlDict", k, kw.get(k, v))
    if scheme: s = open(d + "/system/fvSchemes").read(); assert "default         backward;" in s; open(d + "/system/fvSchemes", "w").write(s.replace("default         backward;", "default         %s;" % scheme))
if __name__ == "__main__": setup(sys.argv[1])
