#!/bin/bash
# The installed OpenFOAM v2412 (conda-forge) was built without FFTW, so it lacks librandomProcesses, boxTurb and dnsFoam (their Allwmake: "skip dnsFoam solver (no FFTW)").
# The three are built here, unmodified, from the official source https://dl.openfoam.com/source/v2412/OpenFOAM-v2412.tgz against the installed v2412 libraries and headers;
# nothing is installed into the conda environment. dnsFoamF = dnsFoam + one line that writes the force field at every write time (made by sed below).
set -e; mkdir -p "$(dirname "$0")/bin"; cd "$(dirname "$0")"; E=${OPENFOAM_ENV:-/home/howw/anaconda3/envs/openfoam}; I=$E/include/OpenFOAM-2412/src
FL="-std=c++17 -m64 -pthread -DOPENFOAM=2412 -DWM_DP -DWM_LABEL_SIZE=32 -DNoRepository -ftemplate-depth-100 -O3 -fPIC -w"
INC="-I. -I$I/finiteVolume/lnInclude -I$I/fileFormats/lnInclude -I$I/surfMesh/lnInclude -I$I/meshTools/lnInclude -I$I/OpenFOAM/lnInclude -I$I/OSspecific/POSIX/lnInclude -idirafter $E/include"
LD="-L$E/lib -L$E/lib/dummy -Wl,--disable-new-dtags -Wl,-rpath,\$ORIGIN:$E/lib:$E/lib/dummy -Wl,-rpath-link,$E/lib:$E/lib/dummy -Wl,--allow-shlib-undefined -Xlinker --no-as-needed"
RP="-IrandomProcesses/Kmesh -IrandomProcesses/fft -IrandomProcesses/processes/UOprocess -IrandomProcesses/turbulence"
g++ $FL $INC $RP -shared -o bin/librandomProcesses.so randomProcesses/Kmesh/Kmesh.C randomProcesses/fft/{fft,calcEk,kShellIntegration}.C randomProcesses/processes/UOprocess/UOprocess.C randomProcesses/turbulence/turbGen.C $LD -lfiniteVolume -lmeshTools -lOpenFOAM -lfftw3
g++ $FL $INC $RP -IboxTurb -o bin/boxTurb boxTurb/boxTurb.C $LD -Lbin -lrandomProcesses -lfiniteVolume -lfileFormats -lsurfMesh -lmeshTools -lOpenFOAM -lPstream -ldl -lm
g++ $FL $INC $RP -IdnsFoam -o bin/dnsFoam dnsFoam/dnsFoam.C $LD -Lbin -lrandomProcesses -lfiniteVolume -lmeshTools -lOpenFOAM -lPstream -ldl -lm
mkdir -p dnsFoamF; cp dnsFoam/*.H dnsFoamF/
sed 's|^        runTime.write();|        runTime.write(); if (runTime.writeTime()) { volVectorField f(IOobject("force", runTime.timeName(), mesh), force); f.write(); }|' dnsFoam/dnsFoam.C > dnsFoamF/dnsFoam.C
g++ $FL $INC $RP -IdnsFoamF -o bin/dnsFoamF dnsFoamF/dnsFoam.C $LD -Lbin -lrandomProcesses -lfiniteVolume -lmeshTools -lOpenFOAM -lPstream -ldl -lm
