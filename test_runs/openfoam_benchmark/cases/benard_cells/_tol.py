import sys, time
from run_pict import *
z = np.load("of_npz/tut_long.npz"); log = []
_o = PISOtorch.SolveLinear
def sl(*a, **k):
    r = _o(*a, **k); log.append((bool(a[6]), [(i.usedIterations if hasattr(i,"usedIterations") else str(i)) for i in r])); return r
PISOtorch.SolveLinear = sl
for pt, at in ((1e-9,1e-10),(1e-10,1e-11),(1e-11,1e-12),(1e-12,1e-13)):
    dom, b = domain("of/tutorial", 90, 10, z["U_end"], z["T_end"])
    zero = torch.zeros_like(b.passiveScalar)
    def buoy(domain, **k): bb = domain.getBlock(0); bb.setVelocitySource(torch.cat([zero, G*BETA*bb.passiveScalar], 1).contiguous()); domain.UpdateDomainData()
    sim = B.pict_sim(dom, 1.0, prep_fn={"PRE_VELOCITY_SETUP": [buoy]}, non_orthogonal=False, pressure_tol=pt, advection_tol=at)
    t=time.time(); B.advance(sim, 3); torch.cuda.synchronize(); print(pt, at, "s/step", (time.time()-t)/3, float(b.velocity.abs().max()), flush=True); print("   last step:", log[-4:]); log.clear()
    print("   rhs rms: pressure", float(dom.pressureRHSdiv.pow(2).mean().sqrt()), "scalar", float(dom.scalarRHS.pow(2).mean().sqrt()), "velocity", float(dom.velocityRHS.pow(2).mean().sqrt()), flush=True)
