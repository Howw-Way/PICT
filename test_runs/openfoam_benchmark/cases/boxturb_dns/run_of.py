"""OpenFOAM v2412 runs of DNS/dnsFoam/boxTurb16 -> of/<name>.npz (fields [t,(comp,)z,y,x], energy history of every step). dnsFoam/boxTurb/randomProcesses come from of_build/build.sh.
tutorial   : Allrun as shipped, output only changed (12 digits, every step)
ext_*      : labelled extensions. unforced: UOsigma 0, same boxTurb initial field; linear: div(phi,U) Gauss linear instead of Gauss cubic; force: tutorial with dnsFoamF, which also writes the force
usage: run_of.py [name ...]"""
import shutil, subprocess, time
from common import *
BIN = os.path.join(HERE, "of_build/bin"); SRC = B.TUTORIALS + "/DNS/dnsFoam/boxTurb16"; os.environ["PATH"] = BIN + ":" + os.environ["PATH"]

def setup(name, N=16, dt=DT, t1=10.0, every=1, sigma=None, linear=False, nu=NU, tight=False, init=None, p0=None):
    d = os.path.join(HERE, "of", name); shutil.rmtree(d, ignore_errors=True); shutil.copytree(SRC, d)
    B.of_set(d, "system/controlDict", writePrecision=12, timePrecision=10, writeControl="timeStep", writeInterval=every, deltaT=dt, endTime=t1)
    if sigma is not None: B.of_set(d, "constant/turbulenceProperties", UOsigma=sigma)
    if linear: B.of_set(d, "system/fvSchemes", **{"divSchemes/div(phi,U)": "Gauss linear"})
    if tight: B.of_set(d, "system/fvSolution", **{"solvers/p/tolerance": 1e-12, "solvers/U/tolerance": 1e-12})
    if nu != NU: B.of_set(d, "constant/transportProperties", nu=nu)
    if N != 16:
        f = d + "/system/blockMeshDict"; t = open(f).read(); assert "(16 16 16)" in t; open(f, "w").write(t.replace("(16 16 16)", "(%d %d %d)" % (N, N, N)))
    if init is not None: write_field(d + "/0.orig/U", "U", init, "[0 1 -1 0 0 0 0]")
    if p0 is not None: write_field(d + "/0.orig/p", "p", p0, "[0 2 -2 0 0 0 0]")
    return d

def collect(name, d, stride=1, force=False, keep=False):
    ts = [t for t in sorted((float(n), n) for n in os.listdir(d) if re.fullmatch(r"[\d.e-]+", n))]; k, e, es, en, U, p, F, tt = [], [], [], [], [], [], [], []
    nu = float(re.search(r"^nu\s+([\d.e+-]+)", open(d + "/constant/transportProperties").read(), re.M).group(1))
    for i, (t, n) in enumerate(ts):
        u = read_field("%s/%s/U" % (d, n)); k.append(tke(u)); e.append(eps_h(u, nu)); es.append(eps_s(u, nu)); en.append(enstrophy(u))
        if force and t > 0: F.append(read_field("%s/%s/force" % (d, n)))
        if i % stride == 0:
            q = read_field("%s/%s/p" % (d, n)); q = np.zeros(u.shape[1:]) + q if q.size == 1 else q; U.append(u); p.append(q - q.mean()); tt.append(t)
    r = dict(t=np.array(tt), U=np.array(U), p=np.array(p), t_all=np.array([t for t, _ in ts]), k=np.array(k), eps_h=np.array(e), eps_s=np.array(es), enstrophy=np.array(en))
    if force: r["force"] = np.array(F)
    np.savez_compressed("of/%s.npz" % name, **r)
    if not keep: # the data are in the npz
        for t, n in ts:
            if t > 0: shutil.rmtree(os.path.join(d, n))
        shutil.rmtree(d + "/graphs", ignore_errors=True)
    return r

def run(name, app="dnsFoam", boxturb=True, stride=1, force=False, **kw):
    t0 = time.time(); d = setup(name, **kw); shutil.copytree(d + "/0.orig", d + "/0", dirs_exist_ok=True)
    B.of_run("blockMesh", d); boxturb and B.of_run("boxTurb", d); B.of_run(app, d); r = collect(name, d, stride, force)
    print("%-28s steps %5d  k(0) %.5e k(end) %.5e  %.0f s" % (name, len(r["t_all"]) - 1, r["k"][0], r["k"][-1], time.time() - t0), flush=True); return r

def init_box(N): # boxTurb field of the tutorial, interpolated spectrally to N^3 cells
    return resample(read_field("of/tutorial/0/U"), N)
def tg2d(N, U0=1.0):
    x, y, z = centres(N); return np.stack([U0*np.sin(P2*x)*np.cos(P2*y), -U0*np.cos(P2*x)*np.sin(P2*y), 0*x]), U0**2/4*(np.cos(2*P2*x) + np.cos(2*P2*y))
def tg3d(N, U0=1.0):
    x, y, z = centres(N); a = np.stack([U0*np.sin(P2*x)*np.cos(P2*y)*np.cos(P2*z), -U0*np.cos(P2*x)*np.sin(P2*y)*np.cos(P2*z), 0*x]); return a, U0**2/16*(np.cos(2*P2*x) + np.cos(2*P2*y))*(np.cos(2*P2*z) + 2)

RUNS = {
 "tutorial": lambda n: run(n, stride=2),
 "ext_force": lambda n: run(n, app="dnsFoamF", stride=2, force=True),
 "ext_forced_linear": lambda n: run(n, stride=2, linear=True),
 "ext_unforced_cubic": lambda n: run(n, app="dnsFoamF", stride=1, sigma=0, t1=5.0, force=True),
 "ext_unforced_linear": lambda n: run(n, stride=1, sigma=0, t1=5.0, linear=True),
 "ext_unforced_linear_tight": lambda n: run(n, stride=1, sigma=0, t1=5.0, linear=True, tight=True),
 "ext_unforced_10": lambda n: run(n, stride=4, sigma=0),
}
for lin in (0, 1):
    s = "linear" if lin else "cubic"
    for m in (2, 4, 8): RUNS["ref_dt%d_%s" % (m, s)] = lambda n, m=m, lin=lin: run(n, stride=m*4, sigma=0, t1=1.0, dt=DT/m, linear=lin, tight=True) # time step refinement on 16^3
    for N in (32, 64): RUNS["ref_n%d_%s" % (N, s)] = lambda n, N=N, lin=lin: run(n, stride=32 if N == 64 else 16, sigma=0, t1=1.0, dt=DT/8, linear=lin, tight=True, N=N, boxturb=False, init=init_box(N)) # mesh refinement with the smallest dt
    RUNS["tg2d_%s" % s] = lambda n, lin=lin: run(n, boxturb=False, sigma=0, t1=2.0, linear=lin, tight=True, init=tg2d(16)[0], p0=tg2d(16)[1])
    RUNS["tg2d_n32_%s" % s] = lambda n, lin=lin: run(n, boxturb=False, sigma=0, t1=2.0, dt=DT/4, stride=4, linear=lin, tight=True, N=32, init=tg2d(32)[0], p0=tg2d(32)[1])
    RUNS["tg3d_n32_%s" % s] = lambda n, lin=lin: run(n, boxturb=False, sigma=0, t1=1.6, dt=0.005, stride=4, linear=lin, nu=1/(P2*100), N=32, init=tg3d(32)[0], p0=tg3d(32)[1])
    RUNS["tg3d_n64_%s" % s] = lambda n, lin=lin: run(n, boxturb=False, sigma=0, t1=1.6, dt=0.0025, every=8, linear=lin, nu=1/(P2*100), N=64, init=tg3d(64)[0], p0=tg3d(64)[1])
if __name__ == "__main__":
    for n in (sys.argv[1:] or list(RUNS)): RUNS[n](n)
