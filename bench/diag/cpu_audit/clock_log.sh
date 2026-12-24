#!/bin/bash
# clock_log.sh PID OUTFILE [SECONDS]: the CPU clock and temperature while process PID lives, a line every SECONDS
# (30): time, the fastest and the 8th fastest core (MHz, scaling_cur_freq), scaling_max_freq (kHz), the hottest
# thermal zone (C). Reads only; run it beside any long timing run (the laptop's clock depends on its power
# profile, and scaling_max_freq reads the same in both states).
pid=$1; out=$2; every=${3:-30}
{
  echo "# every $every s from $(date '+%H:%M:%S on %Y-%m-%d'): time, the fastest and the 8th fastest core (MHz, scaling_cur_freq), scaling_max_freq (kHz), the hottest thermal zone (C)"
  while kill -0 "$pid" 2>/dev/null; do
      f=$(sort -nr /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | sed -n '1p;8p' | awk '{printf "%d ", $1/1000}')
      t=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -nr | head -1)
      echo "$(date '+%H:%M:%S') $f $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) $((t / 1000))"
      sleep "$every"
  done
} > "$out" 2>&1
