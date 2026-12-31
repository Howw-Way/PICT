"""OpenFOAM time directories -> of_npz/<run>.npz (u [t, y] sorted from the wall, max |v|, range of p, probe signal), then the directories are removed."""
import sys, os, shutil, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B
os.makedirs("of_npz", exist_ok=True)
for n in sys.argv[1:]:
    if not os.path.isdir("of/" + n): continue
    c = B.Case("of/" + n); o = np.argsort(c.centres[:, 1]); tm = c.times()
    if len(tm) < 5: continue
    U = np.array([c.field(d, "U")[o] for _, d in tm]); p = np.array([c.field(d, "p")[o] for _, d in tm]); yf = np.unique(np.round(c.points[:, 1], 11))
    pr = np.array([l.replace("(", " ").replace(")", " ").split()[:2] for l in open("of/%s/postProcessing/probes/0/U" % n) if not l.startswith("#")], float)
    np.savez_compressed("of_npz/%s.npz" % n, t=np.array([t for t, _ in tm]), u=U[..., 0], vmax=np.abs(U[..., 1]).max(), p=p, y=c.centres[o, 1], yf=yf, V=c.volumes[o], probe=pr)
    for t, d in tm:
        if t > 0 and abs(t - tm[-1][0]) > 1e-9: shutil.rmtree("of/%s/%s" % (n, d))
    print(n, U.shape, "probe", pr.shape, pr[0], pr[-1], "last cell", U[-1, -1, 0], "|v|", np.abs(U[..., 1]).max(), "p range", np.ptp(p, axis=1).max())
