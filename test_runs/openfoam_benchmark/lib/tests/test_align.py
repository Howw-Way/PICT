"""Checks of the checker with known answers. NOGPU=1 lib/py_pict.sh lib/tests/test_align.py"""
import sys, os, numpy as np; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from align import *
rng = np.random.RandomState(1); n = 200000; vol = rng.uniform(0.5, 2, n); O = rng.normal(3, 2, n)
s = field_stats(O[None], O[None], vol)[0]; assert s["nrmse"] == 0 and abs(s["ccc"] - 1) < 1e-12 and s["verdict"] == "ALIGNED"
s = field_stats((O + rng.normal(0, 0.2, n))[None], O[None], vol)[0]; assert abs(s["nrmse"] - 0.1) < 2e-3 and abs(s["p95"] - 0.196) < 3e-3, s      # known noise: 10 % of S, p95 = 1.96 sigma
s = field_stats((1.2*(O - 3) + 3)[None], O[None], vol)[0]; assert abs(s["amplitude_ratio"] - 1.2) < 1e-6 and abs(s["nrmse"] - 0.2) < 2e-3 and s["verdict"] == "NOT ALIGNED"  # correlation 1, still not aligned
s = field_stats((O + 0.4)[None], O[None], vol)[0]; assert abs(s["bias"] - 0.2) < 2e-3 and s["verdict"] == "NOT ALIGNED"
s = field_stats((O + 0.4)[None], O[None], vol, demean=True)[0]; assert s["nrmse"] < 1e-12                                                       # pressure level does not matter
V = rng.normal(0, 1, (4, 500, 3)); W = V + 0.03; s = field_stats(W, V, np.ones(500))[0]; assert abs(s["nrmse"] - 0.03*3**.5/3**.5) < 1e-3; print("field statistics ok")
def ar(n, tau, m, sd, r): # correlated signal with autocorrelation exp(-k/tau)
    a = np.exp(-1/tau); e = r.normal(0, 1, n); x = np.empty(n); x[0] = e[0]
    for i in range(1, n): x[i] = a*x[i - 1] + np.sqrt(1 - a*a)*e[i]
    return m + sd*x
R = 400; cov = np.array([(lambda q: abs(q[0] - 1) < 1.96*q[1])(mean_ci(ar(4000, 20, 1, 0.3, rng))) for _ in range(R)]).mean(); naive = np.array([(lambda x: abs(x.mean() - 1) < 1.96*x.std()/len(x)**.5)(ar(4000, 20, 1, 0.3, rng)) for _ in range(R)]).mean()
print("95 %% interval of the mean covers the truth: %.1f %% (counting samples as independent: %.1f %%)" % (100*cov, 100*naive)); assert 0.90 < cov < 0.985
cnt = lambda d, sd, N=4000: {v: c for v in VERDICTS for c in [sum(equivalence(ar(N, 20, 1 + d, sd, rng), ar(N, 20, 1, sd, rng))["verdict"] == v for _ in range(150))/150.] if c}
for d, sd in ((0, 0.1), (0.05, 0.1), (0.07, 0.03), (0.10, 0.1), (0.3, 0.1), (0, 0.6)): print("true difference %3d %%, fluctuation %2d %%:" % (100*d, 100*sd), cnt(d, sd))
