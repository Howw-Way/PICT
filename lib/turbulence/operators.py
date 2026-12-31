"""
Finite volume operators in pytorch for multi-block PISOtorch domains.

Everything works on flat, domain-global tensors: scalars are [cells], vectors are [cells, dims], with the cells in the same order as in the results and matrices of the domain
(block after block, x fastest). Fixed boundary faces are appended as "ghosts", i.e. the values at the boundary faces are at index >= cells.
The discretization follows the one of the solver (metrics at the cell centers, linear interpolation to the faces), all operations are differentiable.
"""

import torch
import PISOtorch


def _flat_scalar(t): # NCDHW -> (DHW)C
    return torch.movedim(t, 1, -1).reshape(-1, t.size(1))


def _repeat2(t): # [cells, dims, ...] -> [cells, 2*dims, ...], both faces of every axis
    return t[:, :, None].expand(-1, -1, 2, *([-1]*(t.dim()-2))).reshape(t.size(0), -1, *t.shape[2:])


class DomainGeometry:
    """
    Connectivity and metrics of a domain. The grid has to be static, create a new object if it changes.

    dims, cells, ghosts
    det:        [cells], cell volume
    Minv:       [cells + ghosts, dims, dims], d(xi_i)/d(x_j). Metrics of the boundary faces for the ghosts
    neighbor:   [cells, 2*dims], index of the cell (or ghost) behind the faces -x,+x,-y,+y,-z,+z
    boundaries: list of dicts of the fixed boundaries: block index, face index, slice of the ghosts, adjacent cells
    """

    def __init__(self, domain, dtype=None):
        self.domain = domain
        self.dims = dims = domain.getSpatialDims()
        self.device = domain.getDevice()
        self.dtype = domain.getDtype() if dtype is None else dtype
        blocks = domain.getBlocks()
        self.shapes = [list(b.pressure.shape[2:]) for b in blocks] # [z,]y,x
        self.sizes = [int(torch.tensor(s).prod()) for s in self.shapes]
        self.offsets = [sum(self.sizes[:i]) for i in range(len(blocks))]
        self.cells = sum(self.sizes)
        self._ids = [torch.arange(n, device=self.device).reshape(s) + o for n, s, o in zip(self.sizes, self.shapes, self.offsets)]

        self._setup_connectivity(blocks)
        self._setup_metrics(blocks)

    # ---- setup

    def _side(self, block_idx, face):
        """ids of the cells at a block face as tensor with singleton dimension at the face axis"""
        ids = self._ids[block_idx]
        return ids.narrow(self.dims-1-face//2, 0 if face%2==0 else ids.size(self.dims-1-face//2)-1, 1)

    def _setup_connectivity(self, blocks):
        dims = self.dims
        nb = torch.empty([self.cells, 2*dims], dtype=torch.long, device=self.device)
        nb_axis = torch.empty_like(nb)
        nb_dir = torch.empty([self.cells, 2*dims], dtype=self.dtype, device=self.device) # direction along nb_axis when going from the cell into its neighbor
        self.boundaries = []
        ghosts = 0
        for block_idx, block in enumerate(blocks):
            ids = self._ids[block_idx]
            for face in range(2*dims):
                axis, upper = face//2, face%2
                tdim = dims-1-axis
                n = torch.roll(ids, -1 if upper else 1, tdim).clone() # periodic by default
                a = torch.full_like(ids, axis)
                d = torch.full(ids.shape, 1. if upper else -1., dtype=self.dtype, device=self.device)
                bound = block.getBoundary(face)
                side = (slice(None),)*tdim + (slice(-1, None) if upper else slice(0, 1),)
                if isinstance(bound, PISOtorch.FixedBoundary):
                    count = n[side].numel()
                    n[side] = torch.arange(count, device=self.device).reshape(n[side].shape) + self.cells + ghosts
                    self.boundaries.append({"block": block_idx, "face": face, "slice": slice(ghosts, ghosts+count), "cells": self._side(block_idx, face).reshape(-1), "shape": list(n[side].shape)})
                    ghosts += count
                elif isinstance(bound, PISOtorch.ConnectedBoundary):
                    other = bound.getConnectedBlock()
                    other_idx = next(i for i, b in enumerate(blocks) if b.name==other.name and b.globalOffset==other.globalOffset)
                    other_face = int(bound.axes[0])
                    # index of the connected cells: tangential axis (axis+i)%dims of this block runs along axes[i]//2 of the other, inverted if axes[i]%2
                    other_shape = self.shapes[other_idx]
                    strides = [1]
                    for k in range(1, dims): strides.append(strides[-1]*other_shape[dims-k])
                    pos = self.offsets[other_idx] + (0 if other_face%2==0 else other_shape[dims-1-other_face//2]-1) * strides[other_face//2]
                    shape = n[side].shape
                    index = torch.full(shape, pos, dtype=torch.long, device=self.device)
                    for i in range(1, dims):
                        t_axis, o_axis, inverted = (axis+i)%dims, int(bound.axes[i])//2, int(bound.axes[i])%2
                        size = shape[dims-1-t_axis]
                        assert size==other_shape[dims-1-o_axis], "resolution of connected faces does not match"
                        coord = torch.arange(size, device=self.device)
                        if inverted: coord = size-1-coord
                        index = index + (coord*strides[o_axis]).reshape([size if k==dims-1-t_axis else 1 for k in range(dims)])
                    n[side] = index
                    a[side] = other_face//2
                    d[side] = 1. if other_face%2==0 else -1.
                elif not isinstance(bound, PISOtorch.PeriodicBoundary):
                    raise NotImplementedError("Unsupported boundary type: %s"%(bound,))
                flat = ids.reshape(-1)
                nb[flat, face], nb_axis[flat, face], nb_dir[flat, face] = n.reshape(-1), a.reshape(-1), d.reshape(-1)
        self.neighbor, self._nb_axis, self._nb_dir, self.ghosts = nb, nb_axis, nb_dir, ghosts
        self.is_ghost = nb >= self.cells
        self.face_dir = torch.tensor([-1., 1.]*dims, dtype=self.dtype, device=self.device)
        self._read_axis = torch.where(self.is_ghost, torch.arange(2*dims, device=self.device)//2, nb_axis) # ghosts use the axis of the cell
        self._read_dir = torch.where(self.is_ghost, self.face_dir, nb_dir)
        # index of the same face when seen from the neighbor. The neighbor is entered through its lower face if nb_dir>0
        self.neighbor_face = 2*nb_axis + (nb_dir<0).long()

    def _split_transform(self, t):
        d = self.dims
        t = t.to(self.dtype).reshape(-1, t.size(-1))
        return t[:, d*d:2*d*d].reshape(-1, d, d), t[:, -1]

    def _setup_metrics(self, blocks):
        d = self.dims
        eye = torch.eye(d, dtype=self.dtype, device=self.device)
        Minv, det = [], []
        for block, n in zip(blocks, self.sizes):
            i, j = self._split_transform(block.transform) if block.hasTransform() else (eye.expand(n, d, d), torch.ones(n, dtype=self.dtype, device=self.device))
            Minv.append(i); det.append(j)
        for b in self.boundaries:
            bound, n = blocks[b["block"]].getBoundary(b["face"]), b["cells"].numel()
            if bound.hasTransform(): i, j = self._split_transform(bound.transform)
            else: i, j = eye.expand(n, d, d), torch.ones(n, dtype=self.dtype, device=self.device)
            Minv.append(i); det.append(j)
        self.Minv, det_all = torch.cat(Minv), torch.cat(det)
        self.det = det_all[:self.cells]
        self.area = det_all[:, None, None]*self.Minv # [cells + ghosts, dims, dims], row i: area vector of the faces normal to xi_i, pointing towards +xi_i
        self._alpha = (self.area*self.Minv).sum(-1) # [cells + ghosts, dims], orthogonal laplace coefficients

        a = torch.einsum("cij,ckj->cik", self.area, self.Minv)
        self._alpha_non_ortho = a - torch.diag_embed(torch.diagonal(a, dim1=1, dim2=2))
        self.is_orthogonal = bool((self._alpha_non_ortho.abs().amax((1, 2)) <= (1e-10 if self.domain.getBlock(0).velocity.dtype==torch.float64 else 1e-5)*self._alpha.amax(1)).all())

        for b in self.boundaries:
            axis, sign = b["face"]//2, (1. if b["face"]%2 else -1.)
            S = sign*self.area[self.cells:][b["slice"], axis]
            b["area"] = S.norm(dim=-1)
            b["normal"] = S/b["area"][:, None] # outwards
        if self.domain.hasVertexCoordinates():
            self._setup_coordinates(blocks)

    def _setup_coordinates(self, blocks):
        d = self.dims
        centers, faces = [], []
        vertices = [b.vertexCoordinates.to(self.dtype)[0].movedim(0, -1) for b in blocks] # [z,]y,x,dims
        def average(v, axes):
            for ax in axes:
                v = 0.5*(v.narrow(ax, 0, v.size(ax)-1) + v.narrow(ax, 1, v.size(ax)-1))
            return v
        for v in vertices: centers.append(average(v, range(d)).reshape(-1, d))
        for b in self.boundaries:
            tdim = d-1-b["face"]//2
            v = vertices[b["block"]]
            v = v.narrow(tdim, 0 if b["face"]%2==0 else v.size(tdim)-1, 1)
            b["center"] = average(v, [k for k in range(d) if k!=tdim]).reshape(-1, d)
            # corners of the faces for the wall distance
            t = [k for k in range(d) if k!=tdim]
            pick = lambda sel: _narrow_multi(v, t, sel).reshape(-1, d)
            b["corners"] = torch.stack([pick([0]), pick([1])], 1) if d==2 else torch.stack([pick([0, 0]), pick([1, 0]), pick([1, 1]), pick([0, 1])], 1)
        self.centers = torch.cat(centers)

    # ---- conversion between the tensors of the domain and flat ones

    def flat(self, block_tensors):
        """list of NCDHW tensors, one for each block, to [cells, C]"""
        return torch.cat([_flat_scalar(t) for t in block_tensors])

    def split(self, flat, dtype=None):
        """[cells] or [cells, C] to a list of NCDHW tensors, one for each block"""
        flat = flat.reshape(self.cells, -1)
        if dtype is not None: flat = flat.to(dtype)
        return [torch.movedim(f.reshape(s+[-1]), -1, 0)[None].contiguous() for f, s in zip(torch.split(flat, self.sizes), self.shapes)]

    def split_boundary(self, b, ghost_values, dtype=None):
        """values at the boundary faces, [ghosts] or [ghosts, C], to the NCDHW shape of boundary b"""
        v = ghost_values[b["slice"]].reshape(b["cells"].numel(), -1)
        if dtype is not None: v = v.to(dtype)
        return torch.movedim(v.reshape(b["shape"]+[-1]), -1, 0)[None].contiguous()

    def velocity(self, result=False):
        """velocity in the cells and at the boundary faces, [cells + ghosts, dims]"""
        blocks = self.domain.getBlocks()
        u = self.domain.velocityResult.reshape(self.dims, -1).T if result else self.flat([b.velocity for b in blocks])
        ub = [_flat_scalar(blocks[b["block"]].getBoundary(b["face"]).velocity).expand(b["cells"].numel(), self.dims) for b in self.boundaries]
        return torch.cat([u]+ub).to(self.dtype)

    # ---- operators

    def _outward(self, U):
        """interpolate the contravariant vector (or tensor) field U [cells + ghosts, dims, ...] to the faces. Returns the outward component for every face of every cell"""
        extra = [1]*(U.dim()-2)
        own = _repeat2(U[:self.cells])*self.face_dir.reshape([1, -1]+extra)
        other = U[self.neighbor, self._read_axis]
        ghost = self.is_ghost.reshape(list(self.is_ghost.shape)+extra)
        sign = self._read_dir.reshape(list(self.is_ghost.shape)+extra)
        return torch.where(ghost, other*sign, 0.5*(own + other*sign))

    def fluxes(self, u):
        """outward volume fluxes [cells, 2*dims] from the velocity [cells + ghosts, dims]"""
        return self._outward((self.area*u[:, None, :]).sum(-1))

    def divergence(self, flux):
        """net outward flux per volume"""
        return flux.sum(1)/self.det

    def extend(self, x, boundary_values=None):
        """append values at the boundary faces: the given ones, zero gradient where they are nan or not given"""
        zero_gradient = torch.cat([x[b["cells"]] for b in self.boundaries]) if self.boundaries else x[:0]
        if boundary_values is None: return torch.cat([x, zero_gradient])
        nan = torch.isnan(boundary_values)
        return torch.cat([x, torch.where(nan, zero_gradient, torch.where(nan, torch.zeros_like(boundary_values), boundary_values))])

    def extend_linear(self, x):
        """append values at the boundary faces, extrapolated linearly from the two cells next to the boundary, as done for the pressure gradient in the solver"""
        return torch.cat([x]+[1.5*x[b["cells"]] - 0.5*x[self.neighbor[b["cells"], b["face"]^1]] for b in self.boundaries])

    def _face_values(self, x):
        """linear interpolation to the faces, [cells, 2*dims, ...]"""
        ghost = self.is_ghost.reshape(list(self.is_ghost.shape)+[1]*(x.dim()-1))
        n = x[self.neighbor]
        return torch.where(ghost, n, 0.5*(n + x[:self.cells, None]))

    def gradient(self, x):
        """gradient [cells, ..., dims] of x [cells + ghosts, ...], e.g. du_i/dx_j for the velocity"""
        f = self._face_values(x)
        d_xi = f[:, 1::2] - f[:, 0::2] # [cells, dims, ...]
        return torch.einsum("ci...,cij->c...j", d_xi, self.Minv[:self.cells])

    def face_diffusion(self, viscosity):
        """orthogonal diffusion coefficients of the faces for the viscosity [cells + ghosts], [cells, 2*dims]"""
        a = self._alpha*viscosity[:, None]
        own = _repeat2(a[:self.cells])
        other = a[self.neighbor, self._read_axis]
        return torch.where(self.is_ghost, 2*other, 0.5*(own + other))

    def laplace_orthogonal(self, viscosity, x):
        """div(viscosity*grad(x)) without the non-orthogonal parts"""
        D = self.face_diffusion(viscosity)
        extra = [1]*(x.dim()-1)
        return (D.reshape(list(D.shape)+extra)*(x[self.neighbor] - x[:self.cells, None])).sum(1)/self.det.reshape([-1]+extra)

    def non_orthogonal_laplace(self, viscosity, x, mask=None):
        """
        the non-orthogonal parts of div(viscosity*grad(x)), explicit. viscosity, x: [cells + ghosts]
        mask: [cells, 2*dims], fixed boundary faces that are included, i.e. those without prescribed flux
        """
        if self.is_orthogonal: return torch.zeros_like(x[:self.cells])
        f = self._face_values(x)
        d_xi = f[:, 1::2] - f[:, 0::2]
        d_xi = torch.cat([d_xi]+[d_xi[b["cells"]] for b in self.boundaries])
        T = self._outward((self._alpha_non_ortho*d_xi[:, None]).sum(-1)*viscosity[:, None])
        if mask is not None: T = torch.where(self.is_ghost & ~mask, torch.zeros_like(T), T)
        return T.sum(1)/self.det

    def extend_gradient(self, grad_u):
        """zero gradient extension of any cell field to the boundary faces"""
        return torch.cat([grad_u]+[grad_u[b["cells"]] for b in self.boundaries])

    def transpose_stress(self, viscosity, grad_u, wall_mask=None):
        """
        div(viscosity * grad(u)^T), i.e. d/dx_j (viscosity du_j/dx_i), the part of the viscous stress that is not in the matrix. Zero for constant viscosity and divergence-free velocity.
        viscosity: [cells + ghosts], grad_u: [cells, dims, dims]
        wall_mask: [ghosts], boundary faces where the term vanishes, which is the case for no-slip walls
        """
        n = self.boundaries
        g = torch.cat([grad_u]+[grad_u[b["cells"]] for b in n])
        T = torch.einsum("cik,ckj->cij", self.area, g)*viscosity[:, None, None] # area_a,j * du_j/dx_i
        if wall_mask is not None:
            T = T*(1-torch.cat([torch.zeros(self.cells, dtype=self.dtype, device=self.device), wall_mask.to(self.dtype)]))[:, None, None]
        return self._outward(T).sum(1)/self.det[:, None]

    def deferred_advection(self, flux, x, grad_x, scheme="limitedLinear"):
        """
        -div(flux*(x_f - x_upwind)), the explicit correction from implicit first order upwind (AdvectionScheme.UPWIND) to a higher order scheme.
        x: [cells + ghosts] or [cells + ghosts, C], grad_x: [cells, dims] or [cells, C, dims]
        scheme: 'linear' (central), 'limitedLinear' (TVD, central with upwind at extrema and strong gradients), 'linearUpwind' (2nd order upwind), 'LUST' (75% linear, 25% linearUpwind)
        Nothing is corrected at boundaries, the value at the boundary face is used there already.
        """
        if scheme=="LUST":
            return 0.75*self.deferred_advection(flux, x, grad_x, "linear") + 0.25*self.deferred_advection(flux, x, grad_x, "linearUpwind")
        squeeze = x.dim()==1
        if squeeze: x, grad_x = x[:, None], grad_x[:, None]
        xP, xN = x[:self.cells, None], x[self.neighbor] # [cells, faces, C]
        out = (flux>=0)[..., None]
        if scheme=="linear":
            corr = torch.where(out, 0.5*(xN-xP), 0.5*(xP-xN))
        else:
            if not hasattr(self, "_to_face"): self._setup_face_vectors()
            gC = torch.cat([grad_x]+[grad_x[b["cells"]] for b in self.boundaries])
            if scheme=="linearUpwind":
                own = (gC[:self.cells, None]*self._to_face[:, :, None]).sum(-1)
                other = (gC[self.neighbor]*self._to_face_neighbor[:, :, None]).sum(-1)
                corr = torch.where(out, own, other)
            elif scheme=="limitedLinear": # as in OpenFOAM: limiter max(min(2r, 1), 0) with r = 2 d.grad(x)_C/(x_D - x_C) - 1
                dx = torch.where(out, xN-xP, xP-xN)
                d = self._to_face - self._to_face_neighbor # from cell to neighbor
                dg = torch.where(out, (gC[:self.cells, None]*d[:, :, None]).sum(-1), -(gC[self.neighbor]*d[:, :, None]).sum(-1))
                small = 1e-30
                r = 2*dg/torch.where(dx.abs()<small, torch.full_like(dx, small), dx) - 1
                corr = torch.clamp(2*r, 0, 1)*0.5*dx
            else:
                raise ValueError("Unknown advection scheme '%s'"%(scheme,))
        corr = torch.where(self.is_ghost[..., None], torch.zeros_like(corr), corr)
        res = -(flux[..., None]*corr).sum(1)/self.det[:, None]
        return res[:, 0] if squeeze else res

    def _setup_face_vectors(self):
        """vectors from the cell centers to the faces, half a cell along the grid lines: +-0.5 dx/dxi"""
        M = torch.inverse(self.Minv).transpose(-1, -2) # [.., i, j] = dx_j/dxi_i
        self._to_face = 0.5*_repeat2(M[:self.cells])*self.face_dir[None, :, None]
        self._to_face_neighbor = -0.5*M[self.neighbor, self._read_axis]*self._read_dir[..., None]

    # ---- walls

    def wall_distance(self, walls, chunk=2**26):
        """distance of the cell centers to the closest face of the given boundaries (subset of self.boundaries)"""
        if len(walls)==0: raise ValueError("No walls")
        c = torch.cat([b["corners"] for b in walls])
        if self.dims==3: c = torch.cat([c[:, [0, 1, 2]], c[:, [0, 2, 3]]]) # triangles
        fn = _segment_distance2 if self.dims==2 else _triangle_distance2
        n = max(1, chunk//c.size(0)//(1 if self.dims==2 else 8))
        return torch.cat([fn(p[:, None], c[None]).min(1)[0] for p in torch.split(self.centers, n)]).sqrt()

    def wall_normal_distance(self, b):
        """normal distance of the cells adjacent to boundary b to the face"""
        return ((b["center"] - self.centers[b["cells"]])*b["normal"]).sum(-1).abs()


def _narrow_multi(v, axes, sel):
    for ax, s in zip(axes, sel): v = v.narrow(ax, s, v.size(ax)-1)
    return v

def _segment_distance2(p, c):
    a, ab = c[..., 0, :], c[..., 1, :]-c[..., 0, :]
    t = (((p-a)*ab).sum(-1)/(ab*ab).sum(-1).clamp(min=1e-300)).clamp(0, 1)
    return ((p-a-t[..., None]*ab)**2).sum(-1)

def _triangle_distance2(p, c):
    a, b, d = c[..., 0, :], c[..., 1, :], c[..., 2, :]
    edges = torch.minimum(torch.minimum(_segment_distance2(p, torch.stack([a, b], -2)), _segment_distance2(p, torch.stack([b, d], -2))), _segment_distance2(p, torch.stack([d, a], -2)))
    n = torch.cross(b-a, d-a, dim=-1).expand(torch.broadcast_shapes(p.shape, a.shape))
    side = lambda s, e: (torch.cross((e-s).expand(n.shape), (p-s).expand(n.shape), dim=-1)*n).sum(-1)>=0
    inside = side(a, b)&side(b, d)&side(d, a)
    plane = ((p-a)*n).sum(-1)**2/(n*n).sum(-1).clamp(min=1e-300)
    return torch.where(inside, plane, edges)
