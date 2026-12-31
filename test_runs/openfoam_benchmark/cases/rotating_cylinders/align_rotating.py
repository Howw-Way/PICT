"""Alignment check (lib/COMPARISON_RULE.md) of rotatingCylinders. NOGPU=1 ../../lib/py_pict.sh align_rotating.py
Fields: start-up from rest over all recorded times (PICT against the pimpleFoam extension: same mesh, dt, Euler) and the steady state (PICT at its last time against the TUTORIAL AS SHIPPED,
simpleFoam + MRF, 1000 iterations). Quantities: steady state against the tutorial, and the inner torque after one decay time 1/(nu k1^2) = 0.098 s against pimpleFoam.
Torques are wall gradients nu (U_w - U_c)/d, the same formula for both solvers (geom.Diag.torque). All choices were made on 2026-12-31 before the PICT runs s40 / p40 existed."""
import sys; from geom import *; from align import Alignment
c = B.Case("of/tutorial"); D = Diag(c); r, V = D.r, D.V; L = lambda f: dict(np.load(f)); tut, pim = L("of_npz/tutorial.npz"), L("of_npz/pimple40.npz"); PI = {"stock": L("pict/s40.npz"), "predictor": L("pict/p40.npz")}
n = min(len(d["t"]) for d in PI.values()); t = pim["t"][:n]
for d in PI.values(): assert np.allclose(d["t"][:n], t, atol=1e-9) and int(d["n"]) == 40
def exact_u(tt): q, i = np.unique(np.round(r, 9), return_inverse=True); return E.u_exact(q, tt)[i][:, None]*D.et
def exact_p(tt): # dp/dr = u^2/r also holds in the start-up (axisymmetric flow)
    q, i = np.unique(np.round(r, 9), return_inverse=True); s = np.linspace(1, 2, 2001); f = E.u_exact(s, tt)**2/s; g = np.r_[0, np.cumsum(0.5*(f[1:] + f[:-1])*np.diff(s))]; return D.pm(np.interp(q, s, g)[i])
rms = lambda a: float(np.sqrt((V*(a**2).reshape(len(a), len(V), -1).sum(2)).sum(1).mean()/V.sum()))
j = slice(1, n); num_u = rms(pim["U"][j] - np.array([exact_u(x) for x in t[j]])); num_p = rms(D.pm(pim["p"][j].astype(float)) - np.array([exact_p(x) for x in t[j]]))
Us, ps = E.u_steady(r)[:, None]*D.et, D.pm(E.p_steady(r)); xy = c.centres[:, :2]
A = Alignment("rotating_cylinders", "Rotating cylinders (Taylor-Couette), Re = 100", "transient", t_start=0.0)
A.field("velocity", t, pim["U"][:n], {k: d["U"][:n] for k, d in PI.items()}, V, unit="m/s", centres=xy, u_num=num_u)
A.field("pressure", t, pim["p"][:n], {k: d["p"][:n] for k, d in PI.items()}, V, unit="m²/s²", demean=True, centres=xy, u_num=num_p)
A.field("steady velocity (tutorial)", t[-1], tut["U_end"], {k: d["U_end"] for k, d in PI.items()}, V, unit="m/s", centres=xy, u_num=rms((tut["U_end"] - Us)[None]))
A.field("steady pressure (tutorial)", t[-1], tut["p_end"], {k: d["p_end"] for k, d in PI.items()}, V, unit="m²/s²", demean=True, centres=xy, u_num=rms((D.pm(tut["p_end"]) - ps)[None]))
q = lambda f: (float(f(tut["U_end"], tut["p_end"])), {k: float(f(d["U_end"], d["p_end"])) for k, d in PI.items()}); lo, hi = r < r.min() + 1e-6, r > r.max() - 1e-6; dp = lambda p: p[hi].mean() - p[lo].mean()
A.quantity("inner torque", *q(lambda U, p: D.torque(U, "innerWall")), unit="m⁴/s²", ref=E.TORQUE, derived_from_field=False)
A.quantity("outer torque", *q(lambda U, p: D.torque(U, "outerWall")), unit="m⁴/s²", ref=E.TORQUE, derived_from_field=False)
flow = lambda U: (D.ut(U)/r*V).sum()/(2*np.pi); A.quantity("circumferential flow rate", *q(lambda U, p: flow(U)), unit="m²/s", ref=E.A*1.5 + E.B*np.log(2))
A.quantity("pressure rise across the gap", *q(lambda U, p: dp(p)), unit="m²/s²", ref=float(E.p_steady(r[hi]).mean() - E.p_steady(r[lo]).mean()))
i = int(np.argmin(np.abs(t - 0.1))); assert abs(t[i] - 0.1) < 1e-9; tq = lambda d: float(D.torque(d["U"][i].astype(float), "innerWall"))
A.quantity("inner torque at t = 0.1 s", tq(pim), {k: tq(d) for k, d in PI.items()}, unit="m⁴/s²", ref=float(-E.torque_exact(1.0, 0.1)), derived_from_field=False)
A.control("exact start-up with half the viscosity (Re = 200)", pim["U"][j], np.array([exact_u(0.5*x) for x in t[j]]), V) # the solution depends on nu t only
A.control("outer cylinder rotating at 10 rad/s instead of 0", tut["U_end"], (((OM2 := 10.0)*4 - 100)/3*r + (100 - OM2)*4/3/r)[:, None]*D.et, V)
if __name__ == "__main__":
    J = A.finish(); w = V/V.sum(); s = lambda a: float(np.sqrt((w*a**2).sum() - (w*a).sum()**2)); print("\nS of the steady velocity vector %.2f m/s, std of the azimuthal component alone %.2f m/s" % (J["fields"]["steady velocity (tutorial)"]["stock"]["S"], s(D.ut(tut["U_end"]))))
