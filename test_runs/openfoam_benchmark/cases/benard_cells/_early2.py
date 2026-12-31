from common import *
np.set_printoptions(linewidth=230, precision=5, suppress=True)
for p in ("of_npz/tutorial.npz","pict_npz/tutorial_stock.npz"):
    z=np.load(p); i=np.abs(z["t"]-1).argmin(); print(p); print(z["T"][i][:4,:6]); print(z["T"][i][:4,-4:]); print("U",z["U"][i][:,:3,:4])
c=B.Case("of/tutorial"); print(c.n_cells, c.patches); idx=B.block_cells([(90,10)])[0]; print(c.centres[idx][:2,:3], c.volumes[:3])
