"""PICT side of the offset cylinder: 20 connected blocks, solution-dependent viscosity and grad(U) & grad(nu) source through hooks. PICT itself is unchanged."""
import oc, numpy as np, torch, PISOtorch, PISOtorch_simulation as S
import ofbench as B
DEV, DT = torch.device("cuda"), torch.float64
def T(a): return torch.as_tensor(np.ascontiguousarray(a), dtype=DT, device=DEV)
def Sp(m): m = m.tocoo(); return torch.sparse_coo_tensor(torch.tensor(np.stack([m.row, m.col])), torch.tensor(m.data), m.shape, dtype=DT, device=DEV).coalesce()

class Flow:
    """mesh: oc.Mesh. nu: constant viscosity or 'cross'. variant flags:
      predictor   pressure gradient in the momentum predictor (lib hook)
      H           DIAGNOSTIC: adds the explicit non-orthogonal diffusion of the predictor also to H(u) in the correctors (through the velocity source)
      wallnu      DIAGNOSTIC: wall diffusion with the viscosity at the wall face as in OpenFOAM (explicit source (nu_wall - nu_cell)*dU/dn) instead of PICT's cell value
      outflow     'zerograd' = value of the adjacent cell, scaled to the inflow flux (closest to OpenFOAM's zeroGradient); 'advective' = PICT's update_advective_boundaries"""
    def __init__(self, mesh, dt, nu="cross", predictor=False, H=False, wallnu=False, outflow="zerograd", correctors=2, ptol=1e-9, atol=1e-9, ortho_steps=1, U0=None, use_source=True):
        self.m = m = mesh; self.dt = dt; self.nu = nu; self.wallnu = wallnu; self.outflow = outflow; self.H = H; self.use_source = use_source; nc = m.c.n_cells; self.nc = nc
        assert all((i.ravel() == np.arange(i.flat[0], i.flat[0] + i.size)).all() for i in m.idx) # flat PICT order = OpenFOAM cell order
        self.dom = dom = B.pict_domain(m.grids, nu if nu != "cross" else 1.0, velocities=None if U0 is None else [np.moveaxis(U0[i], -1, 0) for i in m.idx])
        self.bl = bl = dom.getBlocks(); self.con, self.bnd = con, bnd = oc.connections(m.grids)
        for b, s, o, t, same in con: bl[b].ConnectBlock(s, bl[o], t, ("-" if same else "+") + ("y" if t[1] == "x" else "x"))
        inlet = T([[1.0, 0.0]])
        for (b, s), p in bnd.items(): bl[b].CloseBoundary(s, inlet) if p in ("left", "right") else bl[b].CloseBoundary(s)
        self.out = [(b, s) for (b, s), p in bnd.items() if p == "right"]; assert all(s == "+x" for _, s in self.out) or True
        for b, s in self.out: bl[b].getBoundary(s).makeVelocityVarying()
        dom.PrepareSolve(); self.Q_in = 4.0
        self.G = [Sp(g) for g in m.G]; self.Gb = [Sp(g) for g in m.Gb]; self.bo = torch.tensor(m.bo, device=DEV); self.bn = T(m.bn); self.bdc = T(m.bdc); self.bA = T(m.bA); self.V = T(m.V)
        ub = np.zeros((m.nb, 2)); ub[m.patch["left"], 0] = 1; self.ub0 = T(ub); self.r = torch.tensor(m.patch["right"], device=DEV); self.walls = torch.tensor(np.concatenate([m.patch[p] for p in ("left",) + oc.WALLS]), device=DEV)
        # outlet faces: position of the OpenFOAM outlet patch faces along each PICT outlet side
        self.oface = []
        for b, s in self.out:
            cells = {"-x": m.idx[b][:, 0], "+x": m.idx[b][:, -1], "-y": m.idx[b][0], "+y": m.idx[b][-1]}[s]; pos = {c: k for k, c in enumerate(m.bo[m.patch["right"]])}
            self.oface.append((torch.tensor(cells, device=DEV), torch.tensor([pos[c] for c in cells], device=DEV)))
        self.oA = self.bA[self.r]/m.depth; self.uout = T(np.tile([1.0, 0.0], (len(m.patch["right"]), 1)))
        pf = {"PRE": [self.pre]}
        if predictor: pf = B.add_pressure_predictor(pf)
        if H: S.append_prep_fn(pf, "POST_VELOCITY_SETUP", self.fixH)
        self.sim = B.pict_sim(dom, dt, prep_fn=pf, pressure_tol=ptol, advection_tol=atol, correctors=correctors, ortho_steps=ortho_steps); self.nuc = None
    def U(self): return torch.cat([b.velocity[0].reshape(2, -1) for b in self.bl], 1).T
    def p(self): return torch.cat([b.pressure.reshape(-1) for b in self.bl])
    def split(self, q, k): # [nc] or [nc,k] -> per block [1,k,ny,nx]
        q = q.reshape(self.nc, k).T; return [q[:, i.flat[0]:i.flat[0] + i.size].reshape(1, k, *i.shape).contiguous() for i in self.m.idx]
    def grad(self, q, qb): return torch.stack([torch.mv(self.G[j], q) + torch.mv(self.Gb[j], qb) for j in (0, 1)], 1)
    def model(self, U):
        """OpenFOAM's nu (cells, boundary faces) and explicit term grad(U) & grad(nu) from the velocity of the last step, with OpenFOAM's Green-Gauss gradient."""
        ub = self.ub0.clone(); ub[self.r] = U[self.bo[self.r]]; g = torch.stack([self.grad(U[:, i], ub[:, i]) for i in (0, 1)], 1); gb = g[self.bo]
        sn = (ub - U[self.bo])*self.bdc[:, None]; gb = gb + (sn - (gb*self.bn[:, None, :]).sum(2))[:, :, None]*self.bn[:, None, :]
        f = lambda g: oc.cross(torch.sqrt(2*((0.5*(g + g.transpose(1, 2)))**2).sum((1, 2)))); nu, nub = f(g), f(gb); gn = self.grad(nu, nub)
        return nu, nub, (g*gn[:, :, None]).sum(1), ub # S_i = d u_j/d x_i * d nu/d x_j
    def pre(self, domain, time_step, **kw):
        U = self.U()
        if self.outflow == "advective":
            bs = [self.bl[b].getBoundary(s) for b, s in self.out]; S.update_advective_boundaries(domain, bs, T([[1.0, 0.0]]), time_step.cuda())
        else:
            uc = U[self.bo[self.r]]; Q = (uc[:, 0]*self.oA).sum(); self.uout = uc*(self.Q_in/Q) if Q > 0.1 else self.uout
            for (b, s), (cells, f) in zip(self.out, self.oface):
                v = self.uout[f].T.reshape(1, 2, *((-1, 1) if s[1] == "x" else (1, -1))).contiguous(); self.bl[b].getBoundary(s).setVelocity(v)
        src = torch.zeros((self.nc, 2), dtype=DT, device=DEV)
        if self.nu == "cross":
            nu, nub, s, ub = self.model(U); self.nuc = nu
            if self.use_source: src = src + s
            for b, v in zip(self.bl, self.split(nu, 1)): b.setViscosity(v)
            if self.wallnu:
                w = self.walls; c = self.bo[w]; q = ((nub[w] - nu[c])*self.bdc[w]*self.bA[w])[:, None]*(ub[w] - U[c]); src.index_add_(0, c, q/self.V[c][:, None])
        self.src = src; self.set_source(src); domain.UpdateDomainData()
    def set_source(self, src):
        for b, v in zip(self.bl, self.split(src, 2)): b.setVelocitySource(v)
    def fixH(self, domain, time_step, **kw):
        full = domain.velocityRHS.clone(); PISOtorch.SetupAdvectionVelocity(domain, time_step, 0, False); D = full
        if "predictor" in self.tags: D = full + PISOtorch.ComputePressureGradient(domain, False, 0)
        D = D - domain.velocityRHS; self.D = D.reshape(2, -1).T.clone(); domain.setVelocityRHS(full); self.set_source(self.src + self.D); domain.UpdateDomainData()
    tags = ()
    def step(self, n=1): B.advance(self.sim, n)
    def Uout(self): # outlet face velocities in OpenFOAM patch order
        r = torch.zeros((len(self.r), 2), dtype=DT, device=DEV)
        for (b, s), (cells, f) in zip(self.out, self.oface): r[f] = self.bl[b].getBoundary(s).velocity.reshape(2, -1).T
        return r

def flow(mesh, dt, variant="stock", **kw):
    """variant: '+'-separated: stock | pred | H | wallnu | adv | c5 (5 correctors)"""
    v = variant.split("+"); f = Flow(mesh, dt, predictor="pred" in v, H="H" in v, wallnu="wallnu" in v, outflow="advective" if "adv" in v else "zerograd",
        correctors=5 if "c5" in v else 2, use_source="nosrc" not in v, **kw); f.tags = ("predictor",) if "pred" in v else (); return f
