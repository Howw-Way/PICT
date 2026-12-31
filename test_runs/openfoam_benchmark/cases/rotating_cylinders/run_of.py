"""OpenFOAM reference: tutorial incompressible/simpleFoam/rotatingCylinders (laminar Taylor-Couette, Re = 100, simpleFoam + MRF).
of/tutorial  as shipped (1000 iterations); only writePrecision/writeInterval changed and a forces function object added (output only).
Extensions (NOT the tutorial):
 of/simple<N>   the same steady case with N x N cells per quadrant and enough iterations to converge (N = 40 is the tutorial mesh)
 of/pimple<N>   transient pimpleFoam without MRF: inner wall = rotatingWallVelocity (omega x r at the face centres), Euler, PISO (1 outer, 2 correctors, momentum predictor),
                tutorial schemes except 'bounded' (a steady-state device); dt = 2e-4 on the tutorial mesh: Co = 0.5 at the inner wall, 314 steps per revolution, 490 steps per
                decay time 1/(nu k1^2) = 0.098 s; tags _dt2 (dt/2), _linear (central div scheme, as PICT)
usage: run_of.sh name ...   (set-up here, solver through lib/ofenv.sh, then convert_of.py)"""
import os, re, shutil, sys
sys.path.insert(0, "../../lib"); import ofbench as B
SRC = B.TUTORIALS + "/incompressible/simpleFoam/rotatingCylinders"
FORCES = """
    forces1
    {
        type forces; libs (forces); patches (%s); rho rhoInf; rhoInf 1; CofR (0 0 0); writeControl timeStep; writeInterval %d; writePrecision 12;
    }
"""
def sub(path, *pairs):
    s = open(path).read()
    for a, b in pairs: assert a in s, (path, a); s = s.replace(a, b)
    open(path, "w").write(s)
def of_set(d, file, **kw): # text edit instead of foamDictionary (does not need an OpenFOAM slot)
    s = open(d + "/" + file).read()
    for k, v in kw.items(): s, n = re.subn(r"(?m)^(\s*%s\s+)[^;]*;" % re.escape(k), lambda m: m.group(1) + str(v) + ";", s, count=1); assert n == 1, (file, k)
    open(d + "/" + file, "w").write(s)
def add_forces(d, every):
    f = (FORCES % ("innerWall", every)).replace("forces1", "forcesInner") + (FORCES % ("outerWall", every)).replace("forces1", "forcesOuter")
    sub(d + "/system/controlDict", ("functions\n{", "functions\n{" + f))
def base(d, n=40):
    if os.path.exists(d): shutil.rmtree(d)
    shutil.copytree(SRC, d); of_set(d, "system/controlDict", writePrecision=12, timePrecision=10)
    if n != 40: sub(d + "/system/blockMeshDict", ("nr          40;", "nr          %d;" % n), ("ntheta      40;", "ntheta      %d;" % n))
    return d
def steady(name, n, iters=None):
    d = base("of/" + name, n); add_forces(d, 10)
    of_set(d, "system/controlDict", writeInterval=1000 if iters else 100, **(dict(endTime=iters) if iters else {}))
def transient(name, n, dt, T, every, scheme="Gauss linearUpwind grad(U)"):
    d = base("of/" + name, n); os.remove(d + "/constant/MRFProperties")
    s = open(d + "/system/controlDict").read(); open(d + "/system/controlDict", "w").write(s[:s.index("functions")] + "functions\n{\n}\n"); add_forces(d, max(1, every//5))
    of_set(d, "system/controlDict", application="pimpleFoam", deltaT=dt, endTime=T, writeInterval=every, purgeWrite=0)
    sub(d + "/0/U", ("innerWall\n    {\n        type            noSlip;", "innerWall\n    {\n        type            rotatingWallVelocity; origin (0 0 0); axis (0 0 1); omega 100;"))
    sub(d + "/system/fvSchemes", ("steadyState;", "Euler;"), ("bounded Gauss linearUpwind grad(U);", scheme + ";"))
    s = open(d + "/system/fvSolution").read(); open(d + "/system/fvSolution", "w").write(s[:s.index("solvers")] + """solvers
{
    "(p|pFinal)" { solver GAMG; tolerance 1e-9; relTol 0; smoother GaussSeidel; }
    "(U|UFinal)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-10; relTol 0; }
}
PIMPLE { momentumPredictor yes; nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }
""")
RUNS = dict(tutorial=lambda: steady("tutorial", 40), simple20=lambda: steady("simple20", 20, 5000), simple40=lambda: steady("simple40", 40, 10000), simple80=lambda: steady("simple80", 80, 7000),
    pimple40=lambda: transient("pimple40", 40, 2e-4, 1.5, 10), pimple40_dt2=lambda: transient("pimple40_dt2", 40, 1e-4, 0.5, 20), pimple40_linear=lambda: transient("pimple40_linear", 40, 2e-4, 1.5, 100, scheme="Gauss linear"),
    pimple20=lambda: transient("pimple20", 20, 2e-4, 1.5, 10))
if __name__ == "__main__":
    RUNS[sys.argv[1]]()
