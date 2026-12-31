"""Alignment check of the five cavity tutorials (lib/COMPARISON_RULE.md), worked example for lib/align.py. NOGPU=1 ../../lib/py_pict.sh align_cavity.py [case ...]"""
import shutil; from analyze import *; from align import Alignment; from scipy.interpolate import RectBivariateSpline
TITLE = {"cavity": "Lid-driven cavity, Re = 10, 20 × 20", "cavityFine": "Lid-driven cavity, Re = 10, 41 × 41", "cavityGrade": "Lid-driven cavity, Re = 10, 20 × 20 graded", "cavityHighRe": "Lid-driven cavity, Re = 100, 20 × 20", "cavityClipped": "Clipped lid-driven cavity, Re = 10"}
L = 0.1
def vortex(c, U, clip): # centre [m] and strength [m2/s] of the main vortex: extremum of the stream function, integrated from the lid down on a 400 x 400 grid, parabola through the minimum
    xc, yc = [np.unique(np.round(c.centres[:, k], 9)) for k in (0, 1)]; ij = [np.searchsorted(q - 1e-7, c.centres[:, k], side="right") - 1 for q, k in ((yc, 1), (xc, 0))]; n = 400; px = (np.arange(n) + 0.5)/n*L
    g = np.zeros((len(yc) + 2, len(xc) + 2)); g[-1] = 1.0; g[-1, [0, -1]] = 0.5; g[ij[0] + 1, ij[1] + 1] = U[:, 0]; k = 1 if clip else 3
    u = RectBivariateSpline(np.r_[0, yc, L], np.r_[0, xc, L], g, kx=k, ky=k)(px, px); psi = (np.cumsum(u[::-1], 0)[::-1] - 0.5*u)*L/n
    if clip: psi[:int(0.4*n) + 1, int(0.6*n) - 1:] = 0
    j, i = np.unravel_index(psi.argmax(), psi.shape); f = lambda a, b, d: 0.5*(a - d)/(a - 2*b + d)
    return px[i] + f(psi[j, i - 1], psi[j, i], psi[j, i + 1])*L/n, px[j] + f(psi[j - 1, i], psi[j, i], psi[j + 1, i])*L/n, psi.max()
def lid_force(c, U, nu): # nu * integral of du/dy along the lid [m3/s2 per m depth], one-sided as both solvers discretise it
    f = c.patch_faces("movingWall" if "movingWall" in c.patches else "lid"); o = f["owner"]; A = np.abs(f["areas"][:, 1]); dz = np.ptp(c.points[:, 2]); return nu*((1 - U[o, 0])/(L - c.centres[o, 1])*A).sum()/dz
def co(u, n=20): k = u.shape[-1]//n; return u.reshape(2, n, k, n, k).mean((2, 4))
def mesh_error(pattern, a, b): # rms error of OpenFOAM on 20 x 20 against the solution extrapolated from the meshes a and b = 2a (second order)
    U = {}
    for N in (20, a, b): c = B.Case(pattern % N); U[N] = np.moveaxis(c.field(c.times()[-1][1], "U")[:, :2].reshape(N, N, 2), -1, 0)
    return float(np.sqrt(((U[20] - (4*co(U[b]) - co(U[a]))/3)**2).sum(0).mean()))
def control(name): # OpenFOAM with a wrong viscosity (Reynolds number x 10 or / 10) on the same mesh, start and time span
    d = "of/control_" + name; nu = CASES[name][0]; wrong = 0.001 if nu == 0.01 else 0.01
    if not os.path.isdir(d):
        shutil.copytree("of/tutorial/" + name, d); t0, t1 = CASES[name][2:]
        for t, n in B.Case(d).times():
            if t > t0 + 1e-9: shutil.rmtree(os.path.join(d, n))
        B.of_set(d, "constant/transportProperties", nu=wrong); B.of_set(d, "system/controlDict", writeControl="runTime", writeInterval=t1 - t0); B.of_run("icoFoam", d)
    c = B.Case(d); return "Re = %g instead of %g" % (0.1/wrong, 0.1/nu), c.field(c.times()[-1][1], "U")[:, :2]
def check(name):
    nu = CASES[name][0]; c = B.Case("of/tutorial/" + name); o = of_series(name); P = {m: np.load("pict/%s_%s.npz" % (name, m)) for m in MODES}; V = c.volumes; clip = name == "cavityClipped"
    A = Alignment(name, TITLE[name], "transient", t_start=CASES[name][2])
    u_num = mesh_error("of/grid%d", 80, 160) if name == "cavity" else mesh_error("of/re100_%d", 40, 80) if name == "cavityHighRe" else None
    A.field("velocity", o["t"], o["U"], {m: d["U"] for m, d in P.items()}, V, unit="m/s", centres=c.centres[:, :2], u_num=u_num)
    A.field("pressure", o["t"], o["p"], {m: d["p"] for m, d in P.items()}, V, unit="m²/s²", demean=True, centres=c.centres[:, :2])
    E = {"OF": o["U"][-1], **{m: d["U"][-1] for m, d in P.items()}}; q = lambda f: (f(E["OF"]), {m: f(E[m]) for m in MODES})
    A.quantity("kinetic energy", *q(lambda U: 0.5*(V*(U**2).sum(1)).sum()/V.sum()), unit="m²/s²")
    A.quantity("lid shear force", *q(lambda U: lid_force(c, U, nu)), unit="m³/s²", derived_from_field=False)
    v = {k: vortex(c, U, clip) for k, U in E.items()}
    A.quantity("vortex strength", v["OF"][2], {m: v[m][2] for m in MODES}, unit="m²/s")
    for i, n in enumerate("xy"): A.quantity("vortex centre %s / d" % n, v["OF"][i]/L, {m: v[m][i]/L for m in MODES}, scale=1.0)
    n, U = control(name); A.control(n, o["U"][-1:], U[None], V); print(); A.finish()
if __name__ == "__main__": [check(n) for n in (sys.argv[1:] or CASES)]
