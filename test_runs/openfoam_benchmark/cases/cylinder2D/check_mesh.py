"""index maps and PICT grids from the OpenFOAM mesh with all checks of cyl.grids -> grids.npz, mesh.npz, force_weights.npz"""
import numpy as np, cyl as C, ofbench as B
c = B.Case("of/tutorial"); idx, g, dev = C.grids(c); C.force_weights(c, idx)
np.savez("mesh.npz", centres=c.centres, volumes=c.volumes)
print("%d cells, 12 blocks ok, %d connections ok, max centre deviation (vertex mean vs OF centre) %.1e m" % (c.n_cells, len(C.CONN), dev), {n: idx[n].shape for n in idx})
nI = len(c.neighbour); d = c.centres[c.neighbour] - c.centres[c.owner[:nI]]; Sf = c.face_areas[:nI]; ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", d, Sf)/np.linalg.norm(d, axis=1)/np.linalg.norm(Sf, axis=1), -1, 1)))
no = np.zeros(c.n_cells); np.maximum.at(no, c.owner[:nI], ang); np.maximum.at(no, c.neighbour, ang); L = np.sqrt(c.volumes/C.LZ); r = np.hypot(c.centres[:, 0], c.centres[:, 1])
print("non-orthogonality max %.1f, cells > 20 deg: %d; r/D of these %.2f..%.2f" % (ang.max(), (no > 20).sum(), r[no > 20].min()/C.D, r[no > 20].max()/C.D)); np.savez("mesh.npz", centres=c.centres, volumes=c.volumes, nonortho=no)
f = c.patch_faces("cylinder"); h = 2*np.einsum("ij,ij->i", f["centres"] - c.centres[f["owner"]], f["areas"]/np.linalg.norm(f["areas"], axis=1)[:, None])
print("wall cells: height %.5f m, width %.5f m, nu dt/h^2 (width) %.3f, (height) %.3f; wake cells %.4f D" % (h.mean(), np.pi*C.D/120, C.NU*C.DT/(np.pi*C.D/120)**2, C.NU*C.DT/h.mean()**2, 0.6*(1 - 2.38732*0.1*np.sin(np.pi/4))/61/C.D))
