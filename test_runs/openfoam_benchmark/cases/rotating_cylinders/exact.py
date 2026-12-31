"""Exact laminar solutions between concentric cylinders, inner one rotating (Om1), outer one at rest.
Steady (Taylor; https://doc.openfoam.com/2312/examples/verification-validation/laminar/rotating-cylinders-2d/): u = A r + B/r, dp/dr = u^2/r.
NOTE the doc page and the tutorial's plot script disagree in the sign of the B^2/(2 r^2) term of p; integrating u^2/r gives MINUS (as in the plot script), see check().
Start-up from rest: u = A r + B/r + sum_k c_k phi_k(r) exp(-nu l_k^2 t), phi_k = J1(l r) Y1(l R2) - Y1(l r) J1(l R2), phi_k(R1) = 0. Torque per unit length on the fluid at r: 2 pi nu r^3 d(u/r)/dr."""
import numpy as np
from scipy.special import j1, y1, jvp, yvp
from scipy.optimize import brentq
R1, R2, OM, NU = 1.0, 2.0, 100.0, 1.0
A = OM/(1 - R2**2/R1**2); B = R1**2*OM/(1 - R1**2/R2**2); TORQUE = 4*np.pi*NU*B
def u_steady(r): return A*r + B/r
def p_steady(r): return 0.5*A*A*r*r + 2*A*B*np.log(r) - 0.5*B*B/r**2
_gx, _gw = np.polynomial.legendre.leggauss(4000); _r = 1.5 + 0.5*_gx; _w = 0.5*_gw
def _modes(n):
    f = lambda l: j1(l*R1)*y1(l*R2) - y1(l*R1)*j1(l*R2); L = []
    s = np.linspace(0.5, (n + 1.5)*np.pi, 40*n); v = f(s)
    for a, b, fa, fb in zip(s[:-1], s[1:], v[:-1], v[1:]):
        if fa*fb < 0: L.append(brentq(f, a, b, xtol=1e-14, rtol=1e-14))
    L = np.array(L[:n]); assert len(L) == n; C = []
    for l in L:
        ph = j1(l*_r)*y1(l*R2) - y1(l*_r)*j1(l*R2); C.append(-(_w*u_steady(_r)*ph*_r).sum()/(_w*ph*ph*_r).sum())
    return L, np.array(C)
LAM, CK = _modes(400)
def u_exact(r, t):
    """velocity at radii r (any shape), scalar time t (> ~1e-4 for a converged series)"""
    r = np.asarray(r, float); u = u_steady(r)
    for l, c in zip(LAM, CK):
        e = np.exp(-NU*l*l*t)
        if e < 1e-18: break
        u = u + c*e*(j1(l*r)*y1(l*R2) - y1(l*r)*j1(l*R2))
    return u
def torque_exact(R, t):
    """2 pi nu R^3 d(u/r)/dr at R"""
    du = A - B/R**2; u = u_steady(R)
    for l, c in zip(LAM, CK):
        e = np.exp(-NU*l*l*t)
        if e < 1e-18: break
        du += c*e*l*(jvp(1, l*R)*y1(l*R2) - yvp(1, l*R)*j1(l*R2)) # phi(R) = 0 on both walls
    return 2*np.pi*NU*(R*R*du - R*u)
def check():
    d = {}; r = np.linspace(1.02, 1.98, 97); h, k = 1e-3, 1e-5
    dp = (p_steady(r + 1e-4) - p_steady(r - 1e-4))/2e-4; d["dp_dr_minus_u2_over_r_max_rel"] = float(np.abs(dp - u_steady(r)**2/r).max()/1e4)
    pd = lambda r: 0.5*A*A*r*r + 2*A*B*np.log(r) + 0.5*B*B/r**2
    d["same_with_the_plus_sign_of_the_doc_page"] = float(np.abs((pd(r + 1e-4) - pd(r - 1e-4))/2e-4 - u_steady(r)**2/r).max()/1e4)
    for t in (0.01, 0.1, 0.5):
        u = lambda x: u_exact(x, t); ut = (u_exact(r, t + k) - u_exact(r, t - k))/(2*k)
        ur = (u(r - 2*h) - 8*u(r - h) + 8*u(r + h) - u(r + 2*h))/(12*h); urr = (-u(r + 2*h) + 16*u(r + h) - 30*u(r) + 16*u(r - h) - u(r - 2*h))/(12*h*h)
        d["pde_residual_t%g_rel_to_max_nu_urr" % t] = float(np.abs(ut - NU*(urr + ur/r - u(r)/r**2)).max()/np.abs(urr).max())
    d["wall_values_max_error"] = float(max(max(abs(u_exact(R1, t) - 100), abs(u_exact(R2, t))) for t in (0.01, 0.1, 0.5)))
    d["u_at_t=2e-4_r>1.15_max"] = float(np.abs(u_exact(np.linspace(1.15, 2, 50), 2e-4)).max())
    d["torque_balance_steady"] = float(torque_exact(R1, 9.) - torque_exact(R2, 9.)); d["decay_rate"] = float(NU*LAM[0]**2)
    return d
if __name__ == "__main__":
    print("A %.6f B %.6f torque %.6f" % (A, B, TORQUE), "l1 %.5f" % LAM[0]); [print("%-45s %.3e" % kv) for kv in check().items()]
