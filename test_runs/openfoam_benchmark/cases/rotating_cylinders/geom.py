"""Mesh maps and diagnostics shared by run_pict.py and analyze.py (no GPU)."""
import sys, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B, exact as E
def blocks(n): return B.block_cells([(n, n)]*4) # 0: 90->0 deg, 1: 180->90, 2: 270->180, 3: 360->270; x = clockwise, y = outwards
def ring(n): b = blocks(n); return np.concatenate([b[1], b[0], b[3], b[2]], 1) # clockwise ring, closes on itself
class Diag:
    """Diagnostics of cell fields in OpenFOAM order, the same formulas for both solvers."""
    def __init__(self, c):
        self.c = c; x = c.centres[:, :2]; self.r = np.hypot(*x.T); self.er = x/self.r[:, None]; self.et = np.stack([-self.er[:, 1], self.er[:, 0]], 1); self.V = c.volumes; self.w = {}
        for w in ("innerWall", "outerWall"):
            f = c.patch_faces(w); a = np.linalg.norm(f["areas"], axis=1); n = f["areas"]/a[:, None]; d = np.einsum("ij,ij->i", f["centres"] - c.centres[f["owner"]], n)
            fc = f["centres"][:, :2]; Uw = (100*np.stack([-fc[:, 1], fc[:, 0]], 1) if w == "innerWall" else np.zeros_like(fc)); self.w[w] = (f["owner"], fc, a, d, Uw)
    def ut(self, U): return np.einsum("...ij,ij->...i", U[..., :2], self.et)
    def ur(self, U): return np.einsum("...ij,ij->...i", U[..., :2], self.er)
    def torque(self, U, wall):
        """moment about the axis of the solver's compact wall shear nu (U_w - U_c)/d (per unit depth) on the fluid, minus the rigid-rotation part 2 nu Omega * Area:
        = 2 pi nu R^3 d(u/r)/dr for the exact flow (inner: negative of outer sign convention removed, both positive)"""
        o, x, a, d, Uw = self.w[wall]; tau = E.NU*(Uw - U[..., o, :2])/d[:, None]; m = ((x[:, 0]*tau[..., 1] - x[:, 1]*tau[..., 0])*a).sum(-1)
        return m + 2*np.pi*E.NU*100*E.R1**2 if wall == "innerWall" else -m
    def pm(self, p): return p - (p*self.V).sum(-1, keepdims=True)/self.V.sum()
    def ang(self, U): return (self.ut(U)*self.r*self.V).sum(-1)
    def steady(self, U, p):
        ex, pe = E.u_steady(self.r), self.pm(E.p_steady(self.r)); p = self.pm(p); w = self.V/self.V.sum(); e = self.ut(U) - ex; ep = p - pe; s = np.sqrt((w*pe**2).sum())
        ti, to = self.torque(U, "innerWall"), self.torque(U, "outerWall")
        return dict(u_l2=float(np.sqrt((w*e**2).sum())/100), u_max=float(np.abs(e).max()/100), u_mean_err=float((w*e).sum()/100), ur_max=float(np.abs(self.ur(U)).max()/100), p_l2=float(np.sqrt((w*ep**2).sum())/s),
            p_max=float(np.abs(ep).max()/np.ptp(pe)), torque_inner=float(ti), torque_outer=float(to), torque_exact=float(E.TORQUE), torque_imbalance=float((ti - to)/E.TORQUE), torque_inner_err=float(ti/E.TORQUE - 1), torque_outer_err=float(to/E.TORQUE - 1))
