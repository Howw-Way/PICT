"""PICT connection test: uniform flow (any direction) must stay uniform to round-off when every boundary carries the same velocity (cylinder wall 'moves' with the flow)."""
import torch, numpy as np, cyl as C, ofbench as B, run_pict as R, PISOtorch_simulation as S
for ang in (0, 37, 90):
    r = R.Run("stock"); e = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); u = C.U0*e; ut = torch.tensor(e[None], dtype=torch.float64, device="cuda")
    for b in r.dom.getBlocks(): b.setVelocity(ut.view(1, 2, 1, 1).expand_as(b.velocity).contiguous())
    for b, s in C.WALL + C.INLET + C.SLIP + C.OUTLET: r.bl[b].CloseBoundary(s, ut)
    r.dom.PrepareSolve(); sim = B.pict_sim(r.dom, C.DT/C.T0, pressure_tol=1e-10, advection_tol=1e-11); B.advance(sim, 10); U, p = r.fields()
    print("angle %3d: max |u - u_inf|/U0 after 10 steps %.2e, p range/U0^2 %.2e" % (ang, np.abs(U - u).max()/C.U0, np.ptp(p)/C.U0**2), flush=True)
