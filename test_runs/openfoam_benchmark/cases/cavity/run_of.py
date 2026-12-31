"""OpenFOAM reference: the official icoFoam cavity tutorial set (Allrun). Only the output settings are changed (every time step, 12 digits)."""
import os, shutil, subprocess, glob, sys
sys.path.insert(0, "../../lib"); import ofbench as B
if os.path.exists("of/tutorial"): shutil.rmtree("of/tutorial")
shutil.copytree(B.TUTORIALS + "/incompressible/icoFoam/cavity", "of/tutorial")
for c in ("cavity", "cavityClipped", "cavityGrade"): B.of_set("of/tutorial/" + c, "system/controlDict", writePrecision=12)
# the writeInterval must stay in place for Allrun's sed; it is changed afterwards and the solver is run again from the same start time
subprocess.run([B.OFENV, "./Allrun"], cwd="of/tutorial", check=True)
for c, start in (("cavity", 0), ("cavityFine", 0.5), ("cavityGrade", 0.5), ("cavityHighRe", 0.5), ("cavityClipped", 0.5)):
    d = "of/tutorial/" + c
    for t, n in B.Case(d).times():
        if t > start + 1e-9 or (c == "cavityHighRe" and 1e-9 < t < start - 1e-9): shutil.rmtree(os.path.join(d, n))
    B.of_set(d, "system/controlDict", writeControl="timeStep", writeInterval=1, timePrecision=8)
    print(B.of_run("icoFoam", d))
