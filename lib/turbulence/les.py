"""
Large-eddy simulation (LES) for PISOtorch domains: eddy viscosity sub-grid scale (SGS) models, filter widths, wall damping, the full SGS stress and a forcing for a constant flow rate.
The models and default coefficients follow the LES models of OpenFOAM (src/TurbulenceModels/turbulenceModels/LES).

Usage:
    les = LESModel(domain, model="WALE", force=MeanVelocityForce(domain, [Ubar,0,0]))
    prep_fn = {"PRE": les.update}   # called before every step, sets block.viscosity and block.velocitySource
    sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn=prep_fn, time_scheme="BDF2", pressure_predictor=True, substeps="ADAPTIVE", adaptive_CFL=0.4, ...)
Use time_scheme="BDF2" for LES. The numerical dissipation of the implicit Euler scheme is larger than the one of the SGS model already for CFL numbers of 0.1.

The SGS viscosity is not differentiable with respect to the velocity, as PISOtorch.ComputeSpatialVelocityGradients has no backwards pass.
"""

import math
import torch
import PISOtorch
from lib.turbulence.operators import DomainGeometry


# ---- filter widths, [cells]

def delta_cube_root_vol(geometry):
    """cube root of the cell volume (square root of the area in 2D), 'cubeRootVol' in OpenFOAM. The standard choice."""
    return geometry.det**(1/geometry.dims)

def delta_max(geometry):
    """longest cell edge, as used by PISOtorch.SGSviscosityIncompressibleSmagorinsky. Much larger than the cube root of the volume for anisotropic (wall) cells."""
    edges = torch.inverse(geometry.Minv[:geometry.cells]) # [cells, dims, dims], dx_i/dxi_j
    return edges.norm(dim=1).max(dim=1)[0]

DELTAS = {"cubeRootVol": delta_cube_root_vol, "max": delta_max}


# ---- SGS viscosities. G: velocity gradient [cells, i, j] = du_i/dx_j, delta: [cells] or float. All return nu_t [cells]

def _strain(G):
    return 0.5*(G + G.transpose(-1, -2))

def _dev(T):
    """deviatoric part in 3D"""
    return T - torch.diag_embed((torch.diagonal(T, dim1=-2, dim2=-1).sum(-1)/3)[..., None].expand(T.shape[:-1]))

def _norm2(T):
    return (T*T).sum((-1, -2))

def smagorinsky(G, delta, C=0.168):
    """(C delta)^2 |S|, |S| = sqrt(2 S_ij S_ij). Smagorinsky 1963. OpenFOAM: C = (Ck^3/Ce)^(1/4) = 0.168 (Ck=0.094, Ce=1.048). Needs wall damping, does not vanish in laminar shear."""
    return (C*delta)**2*torch.sqrt(2*_norm2(_strain(G)))

def wale(G, delta, C=0.325):
    """Wall-adapting local eddy viscosity, Nicoud & Ducros 1999. nu_t ~ y^3 at walls, zero in pure shear."""
    Sd = _dev(_strain(G@G))
    Sd2, S2 = _norm2(Sd), _norm2(_strain(G))
    return (C*delta)**2*Sd2**1.5/(S2**2.5 + Sd2**1.25).clamp(min=torch.finfo(G.dtype).tiny)

def singular_values_3(G):
    """singular values s1>=s2>=s3>=0 of 3x3 matrices, from the invariants of G^T G (Nicoud et al. 2011)"""
    dtype = G.dtype
    G = G.double()
    g = G.transpose(-1, -2)@G
    I1 = torch.diagonal(g, dim1=-2, dim2=-1).sum(-1)
    I2 = 0.5*(I1**2 - _norm2(g))
    I3 = (G[..., 0, 0]*(G[..., 1, 1]*G[..., 2, 2] - G[..., 1, 2]*G[..., 2, 1]) - G[..., 0, 1]*(G[..., 1, 0]*G[..., 2, 2] - G[..., 1, 2]*G[..., 2, 0])
        + G[..., 0, 2]*(G[..., 1, 0]*G[..., 2, 1] - G[..., 1, 1]*G[..., 2, 0]))**2
    a1 = (I1**2/9 - I2/3).clamp(min=0)
    a2 = I1**3/27 - I1*I2/6 + I3/2
    a3 = torch.acos((a2/a1.clamp(min=1e-300)**1.5).clamp(-1, 1))/3
    r = 2*torch.sqrt(a1)
    s = [I1/3 + r*torch.cos(a3), I1/3 - r*torch.cos(math.pi/3 + a3), I1/3 - r*torch.cos(math.pi/3 - a3)]
    return [torch.sqrt(_.clamp(min=0)).to(dtype) for _ in s]

def sigma(G, delta, C=1.35):
    """sigma model, Nicoud et al. 2011 (C=1.35, OpenFOAM uses 1.68). nu_t ~ y^3 at walls, zero in 2D flows, solid rotation and pure shear. 3D only."""
    s1, s2, s3 = singular_values_3(G)
    return (C*delta)**2*(s3*(s1 - s2)*(s2 - s3)).clamp(min=0)/(s1**2).clamp(min=torch.finfo(G.dtype).tiny)

def vreman(G, delta, C=0.07):
    """Vreman 2004, C ~ 2.5 Cs^2, with an isotropic filter width"""
    b = G@G.transpose(-1, -2)*(delta**2 if not torch.is_tensor(delta) else (delta**2)[:, None, None])
    B = 0.5*(torch.diagonal(b, dim1=-2, dim2=-1).sum(-1)**2 - _norm2(b)).clamp(min=0)
    return C*torch.sqrt(B/_norm2(G).clamp(min=torch.finfo(G.dtype).tiny))

STATIC_MODELS = {"SMAGORINSKY": smagorinsky, "WALE": wale, "SIGMA": sigma, "VREMAN": vreman}


class TestFilter:
    """
    Explicit filter with the weights (1/6, 2/3, 1/6), i.e. a box of twice the cell size, along the given computational axes (0=x,1=y,2=z) of the blocks.
    At fixed boundaries the missing neighbor is replaced by the cell itself.
    """
    def __init__(self, geometry, axes=(0, 1, 2)):
        g = geometry
        self.axes = [a for a in axes if a<g.dims]
        own = torch.arange(g.cells, device=g.device)[:, None].expand(-1, 2*g.dims)
        self.neighbor = torch.where(g.is_ghost, own, g.neighbor)
        self.ratio2 = 4**(len(self.axes)/g.dims) # (test filter width / grid filter width)^2 with the widths as cube root of the volumes
    def __call__(self, x):
        for a in self.axes:
            x = (x[self.neighbor[:, 2*a]] + x[self.neighbor[:, 2*a+1]])/6 + x*(2/3)
        return x


class LESModel:
    """
    model: "SMAGORINSKY", "DYNAMIC_SMAGORINSKY", "WALE", "SIGMA", "VREMAN", or "NONE" (no SGS model, only applies the force)
    delta: filter width, "cubeRootVol" (default) or "max"
    coefficient: model coefficient, None for the default of the model
    wall_damping: for "SMAGORINSKY". None, "vanDriest": delta*(1-exp(-y+/A+)), or "vanDriestDelta": min(delta, kappa/Cdelta*(1-exp(-y+/A+))*y) as in OpenFOAM
    walls: function (boundary: PISOtorch.FixedBoundary, block index, face) -> bool, selects the walls. None: all fixed boundaries with a static zero velocity
    transpose_term: include div(nu_t grad(u)^T). The diffusion of the solver is div(nu grad(u)) which is incomplete if the viscosity varies in space
    filter_axes, average_axes: for "DYNAMIC_SMAGORINSKY", computational axes of the blocks for the test filter, and (homogeneous) axes to average the coefficient over
    force: additional force, None, a list of 'dims' values or a function (domain, time_step) -> such a list
    """
    def __init__(self, domain, model="WALE", delta="cubeRootVol", coefficient=None, wall_damping=None, walls=None, A_plus=26., transpose_term=True,
            filter_axes=(0, 1, 2), average_axes=(), force=None):
        self.domain = domain
        self.model = model.upper()
        if not self.model in list(STATIC_MODELS)+["DYNAMIC_SMAGORINSKY", "NONE"]: raise ValueError("Unknown SGS model '%s'"%(model,))
        if self.model=="SIGMA" and domain.getSpatialDims()!=3: raise ValueError("The sigma model is zero in 2D.")
        self.geometry = g = DomainGeometry(domain)
        self.coefficient = coefficient
        self.delta = DELTAS[delta](g)
        self.transpose_term = transpose_term
        self.force = force
        self.dims = g.dims
        self.nut = torch.zeros(g.cells, dtype=g.dtype, device=g.device)
        self.Cs2 = None # current coefficient of the dynamic model

        def is_wall(bound, block_idx, face):
            return bool(torch.all(bound.velocity==0)) and bound.velocityType==PISOtorch.BoundaryConditionType.DIRICHLET
        fn, blocks = (walls or is_wall), domain.getBlocks()
        self.walls = [b for b in g.boundaries if fn(blocks[b["block"]].getBoundary(b["face"]), b["block"], b["face"])]
        self._wall_mask = torch.zeros(g.ghosts, dtype=g.dtype, device=g.device)
        for b in self.walls: self._wall_mask[b["slice"]] = 1
        self._wall_dy = [g.wall_normal_distance(b) for b in self.walls] if domain.hasVertexCoordinates() else None

        if not wall_damping in (None, "vanDriest", "vanDriestDelta"): raise ValueError("Unknown wall damping '%s'"%(wall_damping,))
        self.wall_damping, self.A_plus = wall_damping, A_plus
        if wall_damping:
            self.wall_distance = g.wall_distance(self.walls)
            faces = torch.cat([b["center"] for b in self.walls])
            self._closest_wall_face = torch.cat([torch.cdist(p, faces).argmin(1) for p in torch.split(g.centers, max(1, 2**26//faces.size(0)))])
        if self.model=="DYNAMIC_SMAGORINSKY":
            self.filter = TestFilter(g, filter_axes)
            self.average_axes = [g.dims-1-a for a in average_axes] # as dims of the [z,]y,x tensors

    # ---- fields

    def velocity_gradient(self):
        """[cells, i, j] = du_i/dx_j"""
        grads = PISOtorch.ComputeSpatialVelocityGradients(self.domain) # [block][i][0,j,z,y,x]
        return torch.cat([torch.stack([g_i[0].reshape(self.dims, -1) for g_i in g]).permute(2, 0, 1) for g in grads])

    def wall_shear_stress(self, effective=True):
        """list with the magnitude of the wall shear stress (divided by the density) at the faces of all walls, as in the solver: (nu + nu_t of the wall cell) * |u_tangential|/dy"""
        nu = self.domain.viscosity.to(self.geometry.device)
        u = self.geometry.flat([b.velocity for b in self.domain.getBlocks()])
        tau = []
        for b, dy in zip(self.walls, self._wall_dy):
            u_b = u[b["cells"]]
            u_t = u_b - (u_b*b["normal"]).sum(1, keepdim=True)*b["normal"]
            tau.append((nu + (self.nut[b["cells"]] if effective else 0))*u_t.norm(dim=1)/dy)
        return tau

    def _damped_delta(self):
        if not self.wall_damping: return self.delta
        u_tau = torch.sqrt(torch.cat(self.wall_shear_stress()))[self._closest_wall_face]
        y_plus = self.wall_distance*u_tau/self.domain.viscosity.to(self.geometry.device)
        D = 1 - torch.exp(-y_plus/self.A_plus)
        return self.delta*D if self.wall_damping=="vanDriest" else torch.minimum(self.delta, 0.41/0.158*D*self.wall_distance)

    def _average(self, x):
        if not self.average_axes: return self.filter(x)
        out = [_.reshape(s).mean(self.average_axes, keepdim=True).expand(s).reshape(-1) for _, s in zip(torch.split(x, self.geometry.sizes), self.geometry.shapes)]
        return torch.cat(out)

    def _dynamic_smagorinsky(self, G):
        """Germano et al. 1991, least-squares by Lilly 1992. nu_t = Cs2 delta^2 |S| with Cs2 clipped to be positive"""
        F, u = self.filter, self.geometry.flat([b.velocity for b in self.domain.getBlocks()])
        S = _strain(G)
        S_mag = torch.sqrt(2*_norm2(S))
        uF, SF = F(u), F(S)
        L = F(u[:, :, None]*u[:, None, :]) - uF[:, :, None]*uF[:, None, :]
        SF_mag = torch.sqrt(2*_norm2(SF))
        M = 2*(self.delta**2)[:, None, None]*(F(S_mag[:, None, None]*S) - self.filter.ratio2*SF_mag[:, None, None]*SF)
        num, den = self._average((L*M).sum((1, 2))), self._average((M*M).sum((1, 2))) # M is trace-free, so L does not need to be
        self.Cs2 = num.clamp(min=0)/den.clamp(min=torch.finfo(G.dtype).tiny)
        return self.Cs2*self.delta**2*S_mag

    def compute_viscosity(self, G=None):
        """SGS viscosity nu_t [cells] of the current velocity on the blocks"""
        if G is None: G = self.velocity_gradient()
        if self.model=="NONE": return torch.zeros_like(self.nut)
        if self.dims==2: # embed in 3D
            G = torch.nn.functional.pad(G, (0, 1, 0, 1))
        if self.model=="DYNAMIC_SMAGORINSKY": return self._dynamic_smagorinsky(G[:, :self.dims, :self.dims])
        args = {} if self.coefficient is None else {"C": self.coefficient}
        return STATIC_MODELS[self.model](G, self._damped_delta(), **args)

    # ---- simulation

    def update(self, domain, time_step=None, **kwargs):
        """Callback for prep_fn["PRE"]. Sets the viscosity and velocity source of the blocks."""
        g = self.geometry
        source = None
        if self.model!="NONE":
            domain.UpdateDomainData()
            G = self.velocity_gradient()
            self.nut = self.compute_viscosity(G)
            nu = domain.viscosity.to(g.device)
            for block, nut in zip(domain.getBlocks(), g.split(self.nut + nu)):
                block.setViscosity(nut)
            if self.transpose_term:
                source = g.transpose_stress(g.extend(self.nut), G, self._wall_mask)
        if self.force is not None:
            force = self.force(domain, time_step) if callable(self.force) else self.force
            force = torch.as_tensor(force, dtype=g.dtype, device=g.device).reshape(1, self.dims)
            if source is None:
                for block in domain.getBlocks(): block.setVelocitySource(force.clone())
                return
            source = source + force
        if source is not None:
            for block, s in zip(domain.getBlocks(), g.split(source)):
                block.setVelocitySource(s)


class MeanVelocityForce:
    """
    Uniform force that keeps the volume average of the velocity at Ubar, like 'meanVelocityForce' in OpenFOAM. Use as force of LESModel.
    The drag is estimated from the change of the mean velocity in the last step, so it works for any geometry.
    relaxation: fraction of the remaining difference to Ubar that is corrected in one step
    """
    def __init__(self, domain, Ubar, initial_force=None, relaxation=0.5):
        self.volume = [b.getCellSizes() for b in domain.getBlocks()]
        self.total_volume = sum(v.sum() for v in self.volume)
        self.Ubar = torch.as_tensor(Ubar, dtype=torch.float64)
        self.direction = self.Ubar/self.Ubar.norm()
        self.relaxation = relaxation
        self.force = 0. if initial_force is None else float(initial_force) # magnitude in the direction of Ubar
        self.last = None # mean velocity and time step

    def mean_velocity(self, domain):
        return sum((b.velocity.double()*v).sum((0, 2, 3, 4)[:b.velocity.dim()-1]) for b, v in zip(domain.getBlocks(), self.volume))/self.total_volume

    def __call__(self, domain, time_step):
        U = float((self.mean_velocity(domain).cpu()*self.direction).sum())
        dt = float(time_step)
        if self.last is not None:
            drag = self.force - (U - self.last[0])/self.last[1]
            self.force = drag + self.relaxation*(float(self.Ubar.norm()) - U)/dt
        self.last = (U, dt)
        return (self.force*self.direction).tolist()

    def state_dict(self):
        return {"force": self.force, "last": self.last}
    def load_state_dict(self, state):
        self.force, self.last = state["force"], state["last"]
