"""OpenFOAM reference runs. 'tutorial' = the tutorial as shipped (only output settings changed); every other run is an extension and labelled so."""
import sys, os; import oc
which = sys.argv[1:] or ["tutorial"]; os.makedirs("data", exist_ok=True)
RUNS = dict(
    tutorial=dict(),                                            # mesh, dt, schemes, solver tolerances as shipped
    # tight solver tolerances at the tutorial's dt DIVERGE in OpenFOAM (t = 0.0575, see study_of_stability.py), so there is no such run
    dt2=dict(tight=True, dt=0.00125, write_steps=8),            # EXTENSION: time step / 2, / 4, / 8 with solver tolerances 1e-11 / 1e-12
    dt4=dict(tight=True, dt=0.000625, write_steps=16),
    dt8=dict(tight=True, dt=0.0003125, write_steps=32),
    fine=dict(tight=True, refine=2, dt=0.000625, write_steps=16),   # EXTENSION: 2x and 4x finer mesh, dt ~ h^2 as at dt of the tutorial
    fine4=dict(tight=True, refine=4, dt=0.0000390625, end=0.25, write_steps=640),
    newton1=dict(tight=True, newtonian=0.1, dt=0.005, end=20, write_steps=20),            # EXTENSION (stage 1): Newtonian, Re = U D / nu = 20
    newton2=dict(tight=True, newtonian=0.1, dt=0.0025, end=20, write_steps=80, refine=2),
    newton4=dict(tight=True, newtonian=0.1, dt=0.0025, end=20, write_steps=400, refine=4))
for n in which:
    d = oc.make_case(n, **RUNS[n]); oc.solve(d); oc.collect(d, "data/of_%s.npz" % n, fields=("U", "p") if "newtonian" in RUNS[n] else ("U", "p", "nu"))
