"""OpenFOAM reference: pimpleFoam/laminar/cylinder2D, main mesh only. Physics, mesh, dt, schemes and solver settings as shipped.
Changes: the #codeStream vertices are computed here (no compiler), function objects (DMD, ROM, mapFields, yPlus, fieldAverage) replaced by forceCoeffs,
output every 10 s with 12 digits, serial / 4 ranks instead of 12 MPI ranks.
usage: run_of.py tutorial; everything else: run_of_chunks.sh <case> <t end> <chunk> <write interval>"""
import os, re, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B
SRC = B.TUTORIALS + "/incompressible/pimpleFoam/laminar/cylinder2D"

def vertices():
    """the vertex list of the #codeStream block of system/blockMeshDict.main, statement by statement"""
    R = 0.06; x0 = 0.5*R; x2 = 2.38732*R; x3 = 10.0*R; xO = 18.6667*R; xI = -10.125*R; z0, z1 = -0.0075, 0.0075
    s4 = np.sin(0.25*np.pi); Rs, xs = R*s4, x2*s4; p = [None]*19
    p[0] = (R, 0); p[1] = (x2, 0); p[2] = (x3, 0); p[3] = (x3, xs); p[4] = (xs, xs); p[5] = (Rs, Rs); p[6] = (x3, x3); p[7] = (xs, x3)
    for k in range(8): p[11 + k] = (-p[k][0], p[k][1])
    p[8] = (0, x3); p[9] = (0, x2); p[10] = (0, R)
    P = [q + (z,) for z in (z0, z1) for q in p]
    a = [(0, 0), (0, x0), (x0, x0), (x0, 0)]; a += [(-a[2][0], a[2][1]), (-a[3][0], a[3][1])]
    P += [q + (z,) for z in (z0, z1) for q in a]
    b = [(xO, 0), (xO, x3), (xI, 0), (xI, x3), (xO, xs), (xI, xs)]
    P += [q + (z,) for z in (z0, z1) for q in b]
    return P

def controls(end, write_interval, start_from="startTime", start=0, precision=12, dt=0.05):
    return """FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application pimpleFoam; startFrom %s; startTime %s; stopAt endTime; endTime %s; deltaT %s;
writeControl runTime; writeInterval %s; purgeWrite 0; writeFormat ascii; writePrecision %d; timeFormat general; timePrecision 8; runTimeModifiable false;
functions
{
    forceCoeffs1
    {
        type forceCoeffs; libs (forces); writeControl timeStep; writeInterval 1; executeControl timeStep; executeInterval 1; log no;
        patches (cylinder); rho rhoInf; rhoInf 1; CofR (0 0 0); liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1);
        magUInf 0.012984; lRef 0.12; Aref 0.0018; // D*thickness = 0.12*0.015
    }
}
""" % (start_from, start, end, dt, write_interval, precision)

def make_case(d):
    if os.path.exists(d): shutil.rmtree(d)
    os.makedirs(d + "/system"); shutil.copytree(SRC + "/constant", d + "/constant"); shutil.copytree(SRC + "/0.orig", d + "/0")
    for f in ("fvSchemes", "fvSolution", "mirrorMeshDict"): shutil.copy(SRC + "/system/" + f, d + "/system/" + f)
    t = open(SRC + "/system/blockMeshDict.main").read(); i = t.index("vertices #codeStream"); j = t.index("blocks", t.index("os  << points;"))
    t = t[:i] + "vertices\n(\n" + "".join("    (%.16g %.16g %.16g)\n" % v for v in vertices()) + ");\n\n" + t[j:]
    open(d + "/system/blockMeshDict", "w").write(t)

def solve(d, log):
    """serial (the tutorial run on disk was made with 4 MPI ranks: decomposePar, mpirun -np 4, reconstructPar, before parallel runs were ruled out on this machine)"""
    t0 = time.time(); B.of_run("pimpleFoam", d, log); print(d, log, "%.0f s" % (time.time() - t0), flush=True)

def write_U(d, time, U):
    """volVectorField file with the boundary conditions of 0/U"""
    t = open(d + "/0/U").read(); i = t.index("internalField"); j = t.index(";", i)
    body = "internalField   nonuniform List<vector>\n%d\n(\n" % len(U) + "\n".join("(%.15g %.15g 0)" % tuple(u[:2]) for u in U) + "\n)\n"
    t = t[:i] + body + t[j:]
    k = t.index("inlet"); t = t[:k] + t[k:].replace("$internalField", "uniform (0.012984 0 0)", 1)
    open("%s/%s/U" % (d, time), "w").write(t)

def convert(d, t0, out):
    """all time directories > t0 -> npz (float32 U, p), then delete them except the last one"""
    c = B.Case(d); ts = [x for x in c.times() if x[0] > t0 + 1e-6]
    U = np.array([c.field(n, "U")[:, :2] for _, n in ts], np.float32); p = np.array([c.field(n, "p") for _, n in ts], np.float32); np.savez(out, t=np.array([x[0] for x in ts]), U=U, p=p)
    for _, n in ts[:-1]: shutil.rmtree(d + "/" + n)

def start_extension(d, src="of/tutorial", t="200"):
    """copy of the t=200 s state with the common asymmetric perturbation (cyl.perturbation); phi is dropped, pimpleFoam rebuilds it from U"""
    import cyl as C
    if os.path.exists(d): shutil.rmtree(d)
    os.makedirs(d); [shutil.copytree("%s/%s" % (src, n), "%s/%s" % (d, n)) for n in ("constant", "system", "0")]; os.makedirs("%s/%s" % (d, t)); shutil.copy("%s/%s/p" % (src, t), "%s/%s/p" % (d, t))
    c = B.Case(src); U = c.field(t, "U")[:, :2]; write_U(d, t, U + C.perturbation(c.centres)); return c

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tutorial"
    if mode == "tutorial":
        d = "of/tutorial"; make_case(d); open(d + "/system/controlDict", "w").write(controls(200, 10))
        B.of_run("blockMesh", d); B.of_run("mirrorMesh -overwrite", d); B.of_run("checkMesh", d)
        solve(d, "log.pimpleFoam")
    elif mode == "variant": # labelled extra runs from t = 0, run by run_of_chunks.sh: dense (the tutorial, output every 2 s), nu2 (control: twice the viscosity, Re = 50),
        # fine (2 x 2 finer mesh, dt / 2), neumann (outlet close to PICT's: velocity from the last cell scaled to the inflow, zeroGradient p). Done earlier: tight (100x tighter solver tolerances), dt2, dt4 (time step / 2, / 4)
        v = sys.argv[2]; d = "of/" + v; assert not os.path.exists(d); os.makedirs(d); [shutil.copytree("of/tutorial/" + n, d + "/" + n) for n in ("constant", "system", "0")]
        if v == "fine":
            shutil.rmtree(d + "/constant/polyMesh"); t = open(d + "/system/blockMeshDict").read(); t, n = re.subn(r"\) *\((\d+) +(\d+) \$nz\)", lambda m: ") (%d %d $nz)" % (2*int(m[1]), 2*int(m[2])), t); assert n == 14; open(d + "/system/blockMeshDict", "w").write(t)
            B.of_run("blockMesh", d); B.of_run("mirrorMesh -overwrite", d)
        if v == "nu2": t = open(d + "/constant/transportProperties").read(); assert t.count("1.558e-5") == 1; open(d + "/constant/transportProperties", "w").write(t.replace("1.558e-5", "3.116e-5"))
        if v == "neumann": # an advective or fixed U makes adjustPhi fail (the patch counts as prescribed), zeroGradient U is scaled to the inflow by adjustPhi
            t = open(d + "/0/p").read(); k = t.index("outlet"); e = t.index("}", k); t = t[:k] + "outlet\n    {\n        type            zeroGradient;\n    " + t[e:]; open(d + "/0/p", "w").write(t)
            t = open(d + "/system/fvSolution").read(); open(d + "/system/fvSolution", "w").write(t.replace("nCorrectors         2;", "nCorrectors         2; pRefCell 0; pRefValue 0;"))
    elif mode == "setup_ext": start_extension("of/extension") # the long run is driven by run_of_ext.sh, so that no Python wrapper slot is held meanwhile
    elif mode == "control": open(sys.argv[2] + "/system/controlDict", "w").write(controls(sys.argv[4], sys.argv[5], "latestTime", dt=0.025 if sys.argv[2].endswith("fine") else 0.05)) # <case> <t0> <t1> <write interval>
    elif mode == "convert": convert(sys.argv[2], float(sys.argv[3]), "of/%s_%s.npz" % ({"extension": "frames"}.get(os.path.basename(sys.argv[2]), os.path.basename(sys.argv[2])), sys.argv[3])) # <case> <t0>
