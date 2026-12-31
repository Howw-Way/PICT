"""OpenFOAM time directories -> of_npz/<run>.npz: t, U [t, cells, 2], p [t, cells] (float32; every written time up to t = 0.5, later every 0.02), U_end, p_end (float64), moments of the
forces function objects (inner, outer: time, total z moment). Then the time directories are removed except 0 and the last one. usage: convert_of.py name ..."""
import sys, os, shutil, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B
os.makedirs("of_npz", exist_ok=True)
for n in sys.argv[1:]:
    c = B.Case("of/" + n); tm = c.times(); sel = [x for x in tm if n.startswith("simple") or n == "tutorial" or x[0] <= 0.5 + 1e-9 or abs(x[0]/0.02 - round(x[0]/0.02)) < 1e-6]
    if sel[-1] != tm[-1]: sel.append(tm[-1])
    F = [(c.field(d, "U")[:, :2], c.field(d, "p")) for _, d in sel]; mom = {}
    for w in ("Inner", "Outer"):
        a = np.loadtxt("of/%s/postProcessing/forces%s/0/moment.dat" % (n, w), comments="#"); mom["mom" + w] = a[:, [0, 3]]
    f = "of_npz/%s.npz" % n
    np.savez_compressed(f, t=np.array([t for t, _ in sel]), U=np.array([a.astype(np.float32) for a, _ in F]), p=np.array([b.astype(np.float32) for _, b in F]), U_end=F[-1][0], p_end=F[-1][1], centres=c.centres, V=c.volumes, **mom)
    d = np.load(f); assert np.isfinite(d["U"]).all() and d["U"].shape[0] == len(sel) # readable before anything is deleted
    for t, x in tm:
        if t > 0 and x != tm[-1][1]: shutil.rmtree("of/%s/%s" % (n, x))
    print(n, "cells", c.n_cells, "kept", len(sel), "of", len(tm), "last", tm[-1][1], "moments", mom["momInner"][-1], mom["momOuter"][-1], flush=True)
