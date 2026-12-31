from common import *
np.set_printoptions(linewidth=230, precision=2, suppress=False)
for p in ("of_npz/tutorial.npz","pict_npz/tutorial_stock.npz"):
    z=np.load(p); 
    for tv in (1,5,20,50):
        U=z["U"][np.abs(z["t"]-tv).argmin()]; T=z["T"][np.abs(z["t"]-tv).argmin()]
        print(p,"t",tv,"x-mean v per row",U[1].mean(1)); print("   rms of v-xmean per column group (9 groups)",np.sqrt(((U[1]-U[1].mean(1,keepdims=True))**2).reshape(10,9,10).mean((0,2))), "T x-variation", np.abs(T-T.mean(1,keepdims=True)).max())
        print("   u rms per group",np.sqrt((U[0]**2).reshape(10,9,10).mean((0,2))))
