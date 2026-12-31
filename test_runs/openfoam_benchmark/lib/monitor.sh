#!/bin/bash
# GPU / CPU load, power and temperature every 5 s, synced to disk, to have evidence if the machine crashes again
F=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/monitor.csv
[ -f $F ] || echo "time,gpu_util,gpu_W,gpu_C,gpu_MiB,load1,cpu_C_max" > $F
while true; do
  g=$(nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')
  c=$(cat /sys/class/thermal/thermal_zone*/temp /sys/class/hwmon/hwmon*/temp*_input 2>/dev/null | sort -n | tail -1)
  echo "$(date +%FT%T),$g,$(cut -d' ' -f1 /proc/loadavg),$((c/1000))" >> $F; sync $F; k=$((k+1)); [ $((k%6)) = 0 ] && sync -f $F; sleep 5
done
