"""Save and continue long simulations, e.g. of turbulence statistics."""

import os
import time
import torch


class Checkpoint:
    """
    Saves the state of a Simulation together with any objects that have state_dict() and load_state_dict(state), e.g. FlowStatistics, TimeSeries or MeanVelocityForce.
    max_wall_time: in seconds. 'should_stop' returns True after the first save that is later than this, to split long simulations into parts.

    checkpoint = Checkpoint(path, sim, stats=stats, force=force)
    checkpoint.load()   # returns False if there is no file
    sim.log_fn = lambda **kwargs: checkpoint.save()
    """
    def __init__(self, path, sim, max_wall_time=None, **objects):
        self.path, self.sim, self.objects = path, sim, objects
        self.start_time, self.max_wall_time = time.time(), max_wall_time
        self.should_stop = False

    def save(self):
        tmp = self.path+".tmp"
        with open(tmp, "wb") as file: # never leaves a broken file, also not if the machine crashes
            torch.save({"sim": self.sim.state_dict(), **{k: o.state_dict() for k, o in self.objects.items()}}, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, self.path)
        if self.max_wall_time is not None and time.time()-self.start_time>self.max_wall_time: self.should_stop = True

    def load(self):
        if not os.path.exists(self.path): return False
        state = torch.load(self.path, map_location="cpu", weights_only=False)
        self.sim.load_state_dict(state["sim"])
        for k, o in self.objects.items(): o.load_state_dict(state[k])
        return True
