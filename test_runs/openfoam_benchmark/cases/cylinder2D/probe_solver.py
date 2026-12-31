"""pressure system of a developed step (units of D, U0): scale of the right-hand side, convergence of CG / BiCGStab, sensitivity of the solution to the tolerance"""
import signal; signal.alarm(400)
import time, torch, numpy as np, run_pict as R, PISOtorch
import scipy.sparse as sp, scipy.sparse.linalg as sl
r = R.Run("stock", ptol=1e-6); t = time.time(); R.B.advance(r.sim, 20); torch.cuda.synchronize(); print("20 steps CG 1e-6: %.0f ms/step" % ((time.time() - t)/20*1e3), flush=True)
cap = {}
def grab(domain, **kw):
    if "b" not in cap: cap["P"] = domain.P.clone(); cap["b"] = domain.pressureRHSdiv.clone()
fn = dict(r.sim.prep_fn); R.S.append_prep_fn(fn, "POST_PRESSURE_SETUP", grab); r.sim.prep_fn = fn; R.B.advance(r.sim, 1); P, b = cap["P"], cap["b"]; print("rhs rms %.3e max %.3e  sum %.3e" % (b.pow(2).mean().sqrt(), b.abs().max(), b.sum()), flush=True)
A = sp.csr_matrix((P.value.cpu().numpy(), P.index.cpu().numpy(), P.row.cpu().numpy()), shape=[P.getRows()]*2); As = A - A.T; print("P: |A - A^T|/|A| %.2e, row sums %.1e, column sums %.1e, diag %.3e .. %.3e" % (abs(As).max()/abs(A).max(), abs(A.sum(1)).max(), abs(A.sum(0)).max(), A.diagonal().min(), A.diagonal().max()), flush=True)
bn = b.cpu().numpy().ravel(); n = len(bn); t = time.time(); x = np.zeros(n); x[1:] = sl.spsolve(A[1:, 1:].tocsc(), bn[1:]); x -= x.mean(); ref = torch.tensor(x, device="cuda"); print("direct solve %.1f s, residual %.1e, x range %.3e" % (time.time() - t, np.sqrt(((A @ x - bn)**2).mean()), np.ptp(x)), flush=True)
for name, bicg, prec, tol, rs in (("CG", 0, 0, 1e-6, 0), ("CG", 0, 0, 1e-7, 0), ("CG", 0, 0, 1e-8, 0), ("CG", 0, 0, 1e-9, 0), ("CG reset", 0, 0, 1e-9, 100), ("BiCG", 1, 0, 1e-7, 0), ("BiCG", 1, 0, 1e-8, 0), ("BiCG", 1, 0, 1e-9, 0), ("BiCG prec", 1, 1, 1e-8, 0)):
    x = torch.zeros_like(b); torch.cuda.synchronize(); t = time.time()
    i = PISOtorch.SolveLinear(P, b, x, torch.IntTensor([5000]), torch.tensor([tol], dtype=torch.float64), PISOtorch.ConvergenceCriterion.NORM2_NORMALIZED, bool(bicg), False, rs, False, False, True, BiCGwithPreconditioner=bool(prec))[0]
    torch.cuda.synchronize(); y = x.view(-1) - x.mean(); tr = np.sqrt(((A @ y.cpu().numpy() - bn)**2).mean()); print("%-10s tol %.0e: residual %.2e (true %.2e) it %5d conv %s  %.0f ms   |x - ref| max/range %.2e" % (name, tol, i.finalResidual, tr, i.usedIterations, i.converged, (time.time() - t)*1e3, (y - ref).abs().max()/(ref.max() - ref.min())), flush=True)
