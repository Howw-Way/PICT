import sys; from common import *
def load(p): z=np.load(p); return {k:z[k] for k in z.files}
for p in sys.argv[1:]:
    z=load(p); t=z.get("d_t_all", z["t"]); print(p, "end", z["t"][-1], rolls_str(z["U_end"]))
    print("  t     KE_y      KE      Nu_f    Nu_c    Nu_vol   rolls")
    for tv in (1,2,5,10,20,50,100,150,200,250,300,350,400,500,600,800,1000,2000,4000,6000):
        if tv>z["t"][-1]: break
        i=np.abs(t-tv).argmin(); j=np.abs(z["t"]-tv).argmin()
        print("%5g %.3e %.3e %.4f %.4f %.4f %s"%(t[i],z["d_ke_y"][i],z["d_ke"][i],z["d_nu_floor"][i],z["d_nu_ceil"][i],z["d_nu_vol"][i],rolls_str(z["U"][j])))
