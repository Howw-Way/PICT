"""OpenFOAM runs of pisoFoam/laminar/porousBlockage. usage: run_of.py <name> [<name> ...] (see RUNS), 2 at a time; runs whose npz exists are skipped.
'tutorial' = as shipped (only output settings changed + output-only function objects). Everything else is a labelled EXTENSION in its own directory."""
import sys, os, re, shutil, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../lib")); import ofbench as B
SRC = B.TUTORIALS + "/incompressible/pisoFoam/laminar/porousBlockage"
# n: refinement factor (64n x 32n, dt/n unless dt is given), scheme: LUST (as shipped) | linear, out: p0 (as shipped) | zg (zeroGradient U + zeroGradient p at the outlet, flux balanced by adjustPhi, the closest OpenFOAM equivalent of PICT's all-Neumann pressure;
# the 'advective' condition cannot be used: adjustPhi refuses it as not adjustable)
# eps: amplitude of the deterministic start perturbation, tight: solver tolerances 1e-10 / 1e-10 instead of 1e-6 / 1e-5, every: field output interval
def R(D=1000, scheme="LUST", n=1, dt=None, end=100, out="p0", eps=0.0, tight=False, every=0.5, start=0.0, nu=5e-3, mesh=None):
    return dict(nu=nu, mesh=mesh, D=D, scheme=scheme, n=n, dt=dt or 0.05/n, end=end, out=out, eps=eps, tight=tight, every=every, start=start)
EPS = 0.05 # perturbation used in both solvers: v = EPS*exp(-((x-1.5)^2 + y^2)/0.25)
RUNS = {"tutorial": R(), "tut_D100": R(100), "tut_D200": R(200), "tut_D500": R(500)}
for D in (100, 200, 500, 1000):
    RUNS["lustP_D%d" % D] = R(D, eps=EPS, tight=True, end=300)
    RUNS["linP_D%d" % D] = R(D, "linear", eps=EPS, tight=True, end=300)
    RUNS["linZgP_D%d" % D] = R(D, "linear", eps=EPS, tight=True, end=300, out="zg")
RUNS["lin"] = R(scheme="linear"); RUNS["tutorial_tight"] = R(tight=True); RUNS["tut_D500_long"] = R(500, end=400); RUNS["tutorial_long"] = R(end=300)
for n, dt in ((1, 0.025), (1, 0.0125), (2, None), (4, None)):
    tag = "n%d" % n + ("dt%g" % dt if dt else "")
    for s, k in (("LUST", "lustP"), ("linear", "linP")): RUNS["%s_%s" % (k, tag)] = R(scheme=s, n=n, dt=dt, eps=EPS, tight=True, end=200, every=0.5)
    RUNS["linZgP_%s" % tag] = R(scheme="linear", n=n, dt=dt, eps=EPS, tight=True, end=200, every=0.5, out="zg")

# independent reference: porous square in a wide channel at Da = K/L^2 = 1/D = 1e-3 (Kulkarni, arXiv:2612.05499, Table 1; Anirudh & Dhinakaran 2018): domain x -10..26, y -10..10, L/h = 16 near the body, graded outside
RUNS["linP_n4"] = R(scheme="linear", n=4, eps=EPS, tight=True, end=120)
for Re in (40, 46): RUNS["pub_Re%d" % Re] = R(scheme="linear", dt=0.03, end=150, eps=0.01, tight=True, every=3.0, nu=1.0/Re, mesh="pub")
RUNS["pub_Re40_n2"] = R(scheme="linear", n=2, dt=0.015, end=75, eps=0.01, tight=True, every=3.0, nu=1.0/40, mesh="pub") # all cells halved
PUB_X = [(-10.0, -0.75, 29, 1/1.1**28), (-0.75, 1.5, 36, 1.0), (1.5, 26.0, 97, 1.025**96)] # start, end, cells, expansion last/first
PUB_Y = [(-10.0, -0.75, 29, 1/1.1**28), (-0.75, 0.75, 24, 1.0), (0.75, 10.0, 29, 1.1**28)]
def pub_mesh(n=1):
    xs = [a[0] for a in PUB_X] + [PUB_X[-1][1]]; ys = [a[0] for a in PUB_Y] + [PUB_Y[-1][1]]; vid = lambda i, j, k: i + 4*j + 16*k
    v = "\n".join("(%g %g %g)" % (x, y, z) for z in (-0.1, 0.1) for y in ys for x in xs)
    b = "\n".join("hex (%d %d %d %d %d %d %d %d) (%d %d 1) simpleGrading (%.12g %.12g 1)" % (vid(i, j, 0), vid(i + 1, j, 0), vid(i + 1, j + 1, 0), vid(i, j + 1, 0), vid(i, j, 1), vid(i + 1, j, 1), vid(i + 1, j + 1, 1), vid(i, j + 1, 1), n*PUB_X[i][2], n*PUB_Y[j][2], PUB_X[i][3], PUB_Y[j][3]) for j in range(3) for i in range(3))
    f = lambda q: " ".join("(%d %d %d %d)" % a for a in q)
    inl = f([(vid(0, j, 0), vid(0, j, 1), vid(0, j + 1, 1), vid(0, j + 1, 0)) for j in range(3)]); out = f([(vid(3, j, 0), vid(3, j + 1, 0), vid(3, j + 1, 1), vid(3, j, 1)) for j in range(3)])
    top = f([(vid(i, 3, 0), vid(i, 3, 1), vid(i + 1, 3, 1), vid(i + 1, 3, 0)) for i in range(3)]); bot = f([(vid(i, 0, 0), vid(i + 1, 0, 0), vid(i + 1, 0, 1), vid(i, 0, 1)) for i in range(3)])
    return "FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }\nscale 1;\nvertices (\n%s\n);\nblocks (\n%s\n);\nboundary (\ninlet { type patch; faces (%s); }\noutlet { type patch; faces (%s); }\ntop { type symmetryPlane; faces (%s); }\nbottom { type symmetryPlane; faces (%s); }\n);\ndefaultPatch { name frontAndBack; type empty; }\n" % (v, b, inl, out, top, bot)
def pub_idx(): # logical [ny,nx] array over the 9 blocks
    b = B.block_cells([(PUB_X[i][2], PUB_Y[j][2]) for j in range(3) for i in range(3)]); return np.block([[b[3*j + i] for i in range(3)] for j in range(3)])

FO = """
functions
{
    porousU { type volFieldValue; libs (fieldFunctionObjects); regionType cellZone; name porousBlockage; operation volIntegrate; fields (U); writeFields false; writeControl timeStep; writeInterval 1; log false; }
    inFlux  { type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; name inlet;  operation sum; fields (phi); writeFields false; writeControl timeStep; writeInterval 1; log false; }
    outFlux { type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; name outlet; operation sum; fields (phi); writeFields false; writeControl timeStep; writeInterval 1; log false; }
    probes1 { type probes; libs (sampling); fields (U p); probeLocations ((1.5625 0.0625 0) (1.5625 -0.0625 0) (3.0625 0.0625 0) (3.0625 -0.0625 0) (4.5625 0.0625 0) (4.5625 -0.0625 0)); writeControl timeStep; writeInterval 1; log false; }
}
"""
def zone_cells(d):
    t = B._body(B._read(d + "/constant/polyMesh/cellZones")); m = re.search(r"porousBlockage\s*\{.*?cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", t, re.S)
    c = np.array(m.group(2).split(), int); assert len(c) == int(m.group(1)); return c
def table(path): # function object output -> array of numbers
    return np.array([re.sub(r"[()]", " ", l).split() for l in open(path) if not l.startswith("#") and l.strip()], float)

def table_all(pp, fo, f): # joins the function object output of a run that was continued from a later start time
    ds = sorted(os.listdir(pp + fo), key=float); out = []
    for i, s in enumerate(ds):
        a = table("%s%s/%s/%s" % (pp, fo, s, f)); n = 1e30 if i + 1 == len(ds) else float(ds[i + 1]); out.append(a[a[:, 0] <= n + 1e-9])
    return np.concatenate(out)
def prep(r, d):
    shutil.rmtree(d, ignore_errors=True); shutil.copytree(SRC, d); shutil.copytree(d + "/0.orig", d + "/0")
    t = open(d + "/constant/fvOptions").read(); t2 = re.sub(r"D 1000;", "D %g;" % r["D"], t); assert r["D"] == 1000 or t2 != t; open(d + "/constant/fvOptions", "w").write(t2)
    if r["n"] > 1 and not r["mesh"]:
        p = d + "/system/blockMeshDict"; t = open(p).read(); assert "(64 32 1)" in t; open(p, "w").write(t.replace("(64 32 1)", "(%d %d 1)" % (64*r["n"], 32*r["n"])))
    if r["mesh"] == "pub": open(d + "/system/blockMeshDict", "w").write(pub_mesh(r["n"]))
    if r["nu"] != 5e-3: B.of_set(d, "constant/transportProperties", nu="%.15g" % r["nu"])
    if r["scheme"] != "LUST": B.of_set(d, "system/fvSchemes", **{"divSchemes/div(phi,U)": "Gauss linear"})
    if r["tight"]:
        p = d + "/system/fvSolution"; t = open(p).read(); t = t.replace("1e-06", "1e-10").replace("1e-05", "1e-10"); open(p, "w").write(t)
    if r["out"] == "zg":
        p = d + "/0/U"; t = open(p).read(); t = re.sub(r"type\s+pressureInletOutletVelocity;", "type zeroGradient;", t); open(p, "w").write(t)
        p = d + "/0/p"; t = open(p).read(); t = re.sub(r"type\s+fixedValue;\s*value\s+\$internalField;", "type zeroGradient;", t); open(p, "w").write(t)
    B.of_set(d, "system/controlDict", writePrecision=12, timePrecision=8, writeInterval=r["every"], endTime=r["end"], deltaT=r["dt"], runTimeModifiable="false")
    open(d + "/system/controlDict", "a").write(FO)
    B.of_run("blockMesh", d); B.of_run("topoSet", d); c = B.Case(d)
    if r["eps"]:
        x, y = c.centres[:, 0], c.centres[:, 1]; v = r["eps"]*np.exp(-((x - 1.5)**2 + y**2)/0.25)
        p = d + "/0/U"; t = open(p).read(); s = "internalField nonuniform List<vector>\n%d\n(\n%s\n);" % (len(v), "\n".join("(1 %.15g 0)" % a for a in v))
        t = re.sub(r"internalField\s+uniform \(1 0 0\);", lambda m: s, t).replace("$internalField", "uniform (1 0 0)"); open(p, "w").write(t)
def window(name): # <run>_w: the same run up to t = 190, then the fields every 0.05 up to t = 200 (for the comparison at equal phase); only the window is stored
    out = HERE + "/of_npz/%s_w.npz" % name
    if os.path.exists(out): return name + "_w exists"
    r = dict(RUNS[name], end=190, every=190); d = os.path.join(HERE, "of", name + "_w"); prep(r, d); B.of_run("pisoFoam", d)
    B.of_set(d, "system/controlDict", startFrom="latestTime", endTime=200, writeInterval=0.05); B.of_run("pisoFoam", d, "log.pisoFoam2"); c = B.Case(d); ts = [a for a in c.times() if a[0] > 189.99]; pp = d + "/postProcessing/"
    h = table_all(pp, "porousU", "volFieldValue.dat"); q = table_all(pp, "probes1", "U"); s = r["nu"]*r["D"]/0.2
    np.savez_compressed(out + ".tmp.npz", tw=np.array([a for a, b in ts]), Uw=np.array([c.field(b, "U")[:, :2] for a, b in ts]).astype(np.float32), pw=np.array([c.field(b, "p") for a, b in ts]).astype(np.float32), x=c.centres[:, 0], y=c.centres[:, 1], V=c.volumes, zone=zone_cells(d), th=h[:, 0], Fx=h[:, 1]*s, Fy=h[:, 2]*s, probeU=q[:, 1:].reshape(len(q), -1, 3)[..., :2])
    os.replace(out + ".tmp.npz", out); shutil.rmtree(d); return "%s_w: %d fields t %g..%g" % (name, len(ts), ts[0][0], ts[-1][0])
def run(name, stage="all"): # stage prep | collect: long solver runs are started from solve_long.sh so that they do not block the single NOGPU slot
    out = HERE + "/of_npz/%s.npz" % name
    if os.path.exists(out): return name + " exists"
    r = RUNS[name]; d = os.path.join(HERE, "of", name)
    if stage != "collect": prep(r, d)
    if stage == "prep": return name + " prepared"
    if stage == "all": B.of_run("pisoFoam", d)
    c = B.Case(d)
    ny, nx = 32*r["n"], 64*r["n"]; ts = c.times(); keep = [a for a in ts if a[0] >= r["start"]]
    U = np.array([c.field(b, "U")[:, :2] for a, b in keep]); P = np.array([c.field(b, "p") for a, b in keep])
    V = c.volumes; z = zone_cells(d); pp = d + "/postProcessing/"
    h = dict(porousU=table_all(pp, "porousU", "volFieldValue.dat"), inFlux=table_all(pp, "inFlux", "surfaceFieldValue.dat"), outFlux=table_all(pp, "outFlux", "surfaceFieldValue.dat"), prU=table_all(pp, "probes1", "U"), prp=table_all(pp, "probes1", "p"))
    os.makedirs(HERE + "/of_npz", exist_ok=True)
    np.savez_compressed(out + ".tmp.npz", t=np.array([a for a, b in keep]), U=U.astype(np.float64 if r["n"] == 1 and not r["mesh"] and r["end"] <= 100 else np.float32), p=P.astype(np.float32), zone=z, x=c.centres[:, 0], y=c.centres[:, 1], V=V, th=h["porousU"][:, 0],
        Fx=h["porousU"][:, 1]*r["nu"]*r["D"]/0.2, Fy=h["porousU"][:, 2]*r["nu"]*r["D"]/0.2, inFlux=h["inFlux"][:, 1], outFlux=h["outFlux"][:, 1], probeU=h["prU"][:, 1:].reshape(len(h["prU"]), -1, 3)[..., :2], probep=h["prp"][:, 1:])
    with open(out + ".tmp.npz") as fh: os.fsync(fh.fileno())
    os.replace(out + ".tmp.npz", out)
    for a, b in ts:
        if b != "0": shutil.rmtree(os.path.join(d, b))
    i = h["porousU"][:, 0] > r["end"] - 40
    et = (re.findall(r"ExecutionTime = ([\d.]+)", open(d + "/log.pisoFoam").read()) or ["?"])[-1]
    return "%-18s cells %6d zone %d  t_end %g  exec %s s  Fx mean %.4f  Fy rms %.4f" % (name, c.n_cells, len(z), ts[-1][0], et, (h["porousU"][i, 1]*r["nu"]*r["D"]/0.2).mean(), (h["porousU"][i, 2]*r["nu"]*r["D"]/0.2).std())
if __name__ == "__main__":
    st = "all"; a = sys.argv[1:]
    if a[0] in ("prep", "collect", "window"): st = a.pop(0)
    for n in a: print(window(n) if st == "window" else run(n, st), flush=True)
