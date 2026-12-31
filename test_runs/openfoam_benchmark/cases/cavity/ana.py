import sys; sys.path.insert(0,"../../lib"); import ofbench as B, numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
c=B.Case("of/tutorial/cavity"); d=np.load("pict/cavity.npz"); of=c.field(0.5,"U")[:,:2].reshape(20,20,2); p=d["U"][-1].reshape(20,20,2)
print("du top 6 rows (top first)"); print((p-of)[::-1][:6,:,0]); print("dv top 6 rows"); print((p-of)[::-1][:6,:,1])
print("interior (excluding 3 cells from lid): max", np.abs((p-of)[:17]).max())
print("centre col u OF ", of[:,10,0]); print("centre col u PICT", p[:,10,0])
for t in (1,5,20,100): 
    o=c.field(0.005*t,"U")[:,:2]; print(t, np.abs(d["U"][t]-o).max(), np.sqrt(((d["U"][t]-o)**2).mean()))
