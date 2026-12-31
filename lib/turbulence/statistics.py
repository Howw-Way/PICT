"""Time and span-wise averaged turbulence statistics for LES of statistically stationary flows."""

import numpy as np
import torch


class FlowStatistics:
    """
    Accumulates the averages of velocity, pressure, SGS viscosity and the second moments of the velocity, weighted with the time step.
    mean_axes: homogeneous computational axes of the blocks (0=x, 1=y, 2=z) to average over, e.g. (0,2) for a channel, (2,) for flows with a homogeneous span.
    start_time: simulated time to start the averaging
    Use 'record' as prep_fn["POST"] callback.
    """
    SYM = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]

    def __init__(self, domain, les=None, mean_axes=(0, 2), start_time=0.):
        self.dims = domain.getSpatialDims()
        self.les = les
        self.axes = [2+self.dims-1-a for a in mean_axes] # NCDHW
        self.start_time = start_time
        self.time = 0.
        self.sums = None
        self.SYM = [(i, j) for i, j in self.SYM if j<self.dims]

    def _sample(self, domain):
        out = []
        nut = self.les.geometry.split(self.les.nut) if self.les is not None else [None]*domain.getNumBlocks()
        for block, n in zip(domain.getBlocks(), nut):
            u, p = block.velocity.double(), block.pressure.double()
            n = torch.zeros_like(p) if n is None else n.double()
            q = torch.cat([u, p, n, p*p] + [u[:, i:i+1]*u[:, j:j+1] for i, j in self.SYM], dim=1)
            out.append(q.mean(self.axes)[0] if self.axes else q[0])
        return out

    def record(self, domain, time_step, total_time, **kwargs):
        if total_time<self.start_time: return
        dt = float(time_step)
        sample = self._sample(domain)
        self.sums = [s*dt for s in sample] if self.sums is None else [a + s*dt for a, s in zip(self.sums, sample)]
        self.time += dt

    def results(self):
        """list with one dict for each block: U [dims, ...], P, nut, pp and the resolved Reynolds stresses R [6, ...] = <u_i'u_j'> for ij = 00,11,22,01,02,12"""
        res, d = [], self.dims
        for s in self.sums:
            m = (s/self.time).cpu().numpy()
            R = np.stack([m[d+3+k] - m[i]*m[j] for k, (i, j) in enumerate(self.SYM)])
            res.append({"U": m[:d], "P": m[d], "nut": m[d+1], "pp": m[d+2]-m[d]**2, "R": R})
        return res

    def state_dict(self):
        return {"time": self.time, "sums": None if self.sums is None else [s.cpu() for s in self.sums]}
    def load_state_dict(self, state, device="cuda"):
        self.time = state["time"]
        self.sums = None if state["sums"] is None else [s.to(device) for s in state["sums"]]


class TimeSeries:
    """
    Records the values returned by fn(domain) after every step (prep_fn["POST"] callback 'record'), e.g. forces or the wall shear stress.
    'array' has the columns time, time step, values of fn...
    """
    def __init__(self, fn):
        self.fn, self.data = fn, []
    def record(self, domain, time_step, total_time, **kwargs):
        dt = float(time_step)
        self.data.append((total_time+dt, dt, *self.fn(domain)))
    @property
    def array(self):
        return np.array(self.data)
    def mean(self, start_time=0.):
        """time average of the values from start_time on"""
        a = self.array
        a = a[a[:, 0]>=start_time]
        return np.average(a[:, 2:], axis=0, weights=a[:, 1])
    def state_dict(self):
        return {"data": self.data}
    def load_state_dict(self, state):
        self.data = state["data"]
