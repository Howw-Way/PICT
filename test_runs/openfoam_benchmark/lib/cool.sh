# sourced by the wrappers: wait (at most 10 min) until the CPU package is below 88 C before a job starts
_t() { for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = coretemp ] && cat $h/temp1_input; done; }
for _i in $(seq 300); do [ "$(_t)" -lt 88000 ] && break; sleep 2; done
