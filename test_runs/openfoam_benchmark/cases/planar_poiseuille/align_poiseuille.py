"""Alignment check (lib/COMPARISON_RULE.md) of the start-up of plane Poiseuille flow. NOGPU=1 ../../lib/py_pict.sh align_poiseuille.py
stock = PICT as shipped on the mirrored channel (the predictor variant is identical, there is no pressure gradient); lagged symmetry = tutorial half channel with lib slip_update."""
import sys, numpy as np; sys.path.insert(0, "../../lib"); from align import Alignment
K, NU, H = 5.0, 0.1, 1.0; o = np.load("of_npz/tutorial.npz"); P = {"stock": np.load("pict/full_stock.npz"), "with lagged symmetry condition": np.load("pict/half_stock.npz")}; y, V = o["y"], o["V"]/o["V"].sum()
for d in P.values(): assert np.allclose(d["t"], o["t"]) and np.allclose(d["y"], y)
l = (np.arange(4000) + 0.5)*np.pi/H
def exact(y, t, nu=NU): return K/nu*(H*y - y*y/2) - (2*K/(nu*H)*np.sin(np.outer(y, l))/l**3*np.exp(-nu*l**2*t)).sum(1)
T = float(o["t"][-1]); tau = K*H - (2*K/H/l**2*np.exp(-NU*l**2*T)).sum(); Q = K*H**3/3/NU - (2*K/(NU*H)/l**4*np.exp(-NU*l**2*T)).sum()
A = Alignment("planar_poiseuille", "Start-up of plane Poiseuille flow", "transient", t_start=0.0)
A.field("velocity", o["t"], o["u"], {k: d["u"] for k, d in P.items()}, V, unit="m/s", centres=y[:, None])
q = lambda f: (f(o["u"][-1]), {k: f(d["u"][-1]) for k, d in P.items()})
A.quantity("flow rate", *q(lambda u: (u*V).sum()*H), unit="m²/s", ref=Q)
A.quantity("wall shear stress", *q(lambda u: NU*u[0]/y[0]), unit="m²/s²", ref=tau, derived_from_field=False)
A.quantity("centreline velocity", *q(lambda u: u[-1]), unit="m/s", ref=exact(y[-1:], T)[0])
A.control("exact solution with twice the viscosity", o["u"][-1:], exact(y, T, 2*NU)[None], V); A.finish()
