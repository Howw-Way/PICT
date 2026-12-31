"""Shared by run_of.py / run_pict.py / analyze.py: case parameters, OpenFOAM case set-up + harvesting, diagnostics (same formulas for both solvers)."""
import os, shutil, sys, re, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../lib")); import ofbench as B
HERE = os.path.dirname(os.path.abspath(__file__)); TUT = B.TUTORIALS + "/heatTransfer/buoyantBoussinesqPimpleFoam/BenardCells"
NU, PR, BETA, G, DT_WALL, TREF, L, H = 1e-3, 1.0, 1e-3, 9.81, 1.0, 300.0, 9.0, 1.0; ALPHA = NU/PR
def Ra(beta=BETA): return G*beta*DT_WALL*H**3/(NU*ALPHA)
LINEAR = {"div(phi,U)": "Gauss linear", "div(phi,T)": "Gauss linear"}

def diag(t, T, U, h):
    """T = T-TRef [nt,ny,nx] (floor 1, ceiling 0), U [nt,2,ny,nx], square cells h. Wall heat flux = the one both solvers discretize: alpha*(Tw-Tc)/(h/2)."""
    d = dict(t=t); d["nu_floor"] = 2/h*(1 - T[:, 0]).mean(-1); d["nu_ceil"] = 2/h*T[:, -1].mean(-1)
    d["nu_vol"] = 1 + (U[:, 1]*T).mean((1, 2))/ALPHA; d["ke"] = 0.5*(U**2).sum(1).mean((1, 2)); d["umax"] = np.sqrt((U**2).sum(1)).max((1, 2)); d["ke_y"] = 0.5*(U[:, 1]**2).mean((1, 2))
    d["Tmean"] = T.mean((1, 2)); d["Tmin"] = T.min((1, 2)); d["Tmax"] = T.max((1, 2)); return d

def rolls(U):
    """Rolls of one state U [2,ny,nx]: list of (x_centre, 'cw'|'ccw', strength) from the sign changes of the mid-height vertical velocity / the stream function extrema."""
    ny, nx = U.shape[1:]; h = H/ny; j = ny//2
    psi_v = np.cumsum(U[0], 0)[j - 1]*h # stream function at mid height (y = j*h, face), u = dpsi/dy, psi=0 at the walls
    out, s = [], np.sign(psi_v); k = 0
    for i in range(1, nx + 1):
        if i == nx or s[i] != s[k]:
            seg = psi_v[k:i]; m = np.abs(seg).argmax()
            out.append((float((k + m + 0.5)*h), "cw" if seg[m] < 0 else "ccw", float(abs(seg[m])))); k = i
    mx = max(o[2] for o in out); return [o for o in out if o[2] > 0.05*mx]

def rolls_str(U): r = rolls(U); return "%d (%s)" % (len(r), "".join("+" if o[1] == "ccw" else "-" for o in r))

# ------------------------------------------------------------ OpenFOAM
def make_of(d, nx, ny, dt, schemes=None, beta=None, predictor=None, extra=None):
    shutil.rmtree(d, ignore_errors=True); shutil.copytree(TUT, d)
    p = d + "/system/blockMeshDict"; s = open(p).read(); assert "(90 10 1)" in s; open(p, "w").write(s.replace("(90 10 1)", "(%d %d 1)" % (nx, ny)))
    p = d + "/system/controlDict"; s = open(p).read(); i = s.index("functions"); open(p, "w").write(s[:i] + "functions {}\n") # solverInfo + streamlines are output only
    B.of_set(d, "system/controlDict", writeFormat="ascii", writePrecision=12, timePrecision=9, deltaT=dt)
    if schemes:
        p = d + "/system/fvSchemes"; s = open(p).read()
        for k, v in schemes.items(): s, n = re.subn(re.escape(k) + r"\s+[^;]*;", "%s %s;" % (k, v), s); assert n == 1, k
        open(p, "w").write(s)
    if beta is not None:
        p = d + "/constant/transportProperties"; s = open(p).read(); s, n = re.subn(r"beta\s+[^;]*;", "beta %.12g;" % beta, s); assert n == 1; open(p, "w").write(s)
    if predictor is not None: B.of_set(d, "system/fvSolution", **{"PIMPLE/momentumPredictor": predictor})
    B.of_run("blockMesh", d); return d

def set_field(path, T=None, U=None):
    """write an internal field [ny,nx] / [2,ny,nx] (cell order of the single block) into an OpenFOAM field file, boundary entries stay"""
    s = open(path).read()
    if T is not None: v = "nonuniform List<scalar>\n%d\n(\n%s\n)" % (T.size, "\n".join("%.15g" % x for x in T.ravel()))
    else: v = "nonuniform List<vector>\n%d\n(\n%s\n)" % (U[0].size, "\n".join("(%.15g %.15g 0)" % (a, b) for a, b in zip(U[0].ravel(), U[1].ravel())))
    s, n = re.subn(r"internalField\s+uniform[^;]*;", lambda m: "internalField " + v + ";", s); assert n == 1; open(path, "w").write(s)

def run_of(d, out, nx, ny, t_end, write, chunk=500.0, keep=None):
    """run in chunks, move the written fields into <out>.npz and delete the time directories (keeps the last one, or `keep` times)"""
    tt, TT, UU, PP = [], [], [], []; t = 0.0; case = B.Case(d); idx = B.block_cells([(nx, ny)])[0]; h = H/ny; done = set()
    yc = case.centres[idx, 1]
    while t < t_end - 1e-9:
        t = min(t + chunk, t_end); B.of_set(d, "system/controlDict", endTime=t, writeInterval=write); B.of_run("buoyantBoussinesqPimpleFoam", d, "log.solver_%g" % t)
        for tv, n in case.times():
            if n in done: continue
            T = case.field(n, "T")[idx] - TREF; U = np.moveaxis(case.field(n, "U")[idx][..., :2], -1, 0); p = case.field(n, "p_rgh")[idx] + G*BETA_OF(d)*T*yc
            tt.append(tv); TT.append(T); UU.append(U); PP.append(p - p.mean()); done.add(n)
        ts = case.times(); last = ts[-1][1]
        for tv, n in ts:
            if tv > 0 and n != last and not (keep and any(abs(tv - k) < 1e-6 for k in keep)): shutil.rmtree(os.path.join(d, n))
    o = np.argsort(tt); r = dict(t=np.array(tt)[o], T=np.array(TT)[o], U=np.array(UU)[o], p=np.array(PP)[o])
    save(out, r["t"], r["T"], r["U"], r["p"], h); return r

def BETA_OF(d): return float(re.search(r"beta\s+([^;\s]+)", B._strip(open(d + "/constant/transportProperties").read())).group(1))

def save(out, t, T, U, p, h, every=None, dg=None):
    os.makedirs(os.path.dirname(out), exist_ok=True); dg = dg or diag(t, T, U, h)
    np.savez_compressed(out, t=t, T=T.astype(np.float32), U=U.astype(np.float32), p=p.astype(np.float32), T_end=T[-1], U_end=U[-1], p_end=p[-1], **{"d_" + k: v for k, v in dg.items()})
