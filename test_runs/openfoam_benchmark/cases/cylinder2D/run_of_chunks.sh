#!/bin/bash
# run_of_chunks.sh <case> <t end> <chunk> <write interval>: serial pimpleFoam in of/<case> in restartable chunks; <write> < <chunk> and "npz" as 5th argument: fields -> of/<case or frames>_<t0>.npz.
# of/<case>.done holds the end time of the last chunk that is safely on disk; anything later (cut off by a crash) is removed and recomputed.
cd "$(dirname "$0")"; C=$1; D=of/$C; M=of/$C.done
if [ $C = extension ]; then [ -f $D/200/U ] || ./cmd.sh run_of.py setup_ext || exit 1; [ -f $M ] || echo 200 > $M
else [ -d $D ] || ./cmd.sh run_of.py variant $C || exit 1; [ -f $M ] || echo 0 > $M; fi
T=$(cat $M)
for d in $D/[0-9]*; do [ $(basename $d) -gt $T ] && rm -r $d; done
for d in $D/postProcessing/forceCoeffs1/[0-9]*; do [ -d $d ] && [ $(basename $d) -ge $T ] && rm -r $d; done
while true; do
  T=$(cat $M); [ $T -ge $2 ] && break
  E=$((T + $3)); [ $E -gt $2 ] && E=$2
  ./cmd.sh run_of.py control $D $T $E $4 || exit 1
  (cd $D && ../../../../lib/ofenv.sh pimpleFoam > log.pimpleFoam_$T 2>&1) || { echo "$C failed at $T"; exit 1; }
  echo "$C $T -> $E: $(grep ExecutionTime $D/log.pimpleFoam_$T | tail -1)"
  if [ "$5" = npz ]; then ./cmd.sh run_of.py convert $D $T || exit 1; fi
  sync -f $D; echo $E > $M.tmp; sync $M.tmp; mv $M.tmp $M
done
echo "$C done"
