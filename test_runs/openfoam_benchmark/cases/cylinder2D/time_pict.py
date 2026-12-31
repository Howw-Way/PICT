"""wall time and solver behaviour of the first 200 steps, stock"""
import time, torch, run_pict as R
for ptol in (1e-11, 1e-10):
    r = R.Run("stock", ptol=ptol); its = []; f = r.sim.linear_solve_GPU
    torch.cuda.synchronize(); t = time.time(); R.B.advance(r.sim, 20); torch.cuda.synchronize(); t1 = time.time(); R.B.advance(r.sim, 180); torch.cuda.synchronize(); t2 = time.time()
    F = r.forces(); print("ptol %.0e: first 20 steps %.1f s, next 180 %.1f s = %.1f ms/step; t = 10 s Cd %.6f Cl %.2e mass %.2e" % (ptol, t1 - t, t2 - t1, (t2 - t1)/180*1e3, float(F[0] + F[2]), float(F[1] + F[3]), r.mass()), flush=True)
