#!/bin/bash
# prun.sh OUTDIR THREADS MAXMEM_MB RSS_LIMIT_GB [--perf HZ] script.py args...
# Runs script.py on the workspace's PySCF (bench/diag/wb97mv/run.sh's environment, no cap on the address space:
# the direct J/K reserves 3.2 GB of it per thread) with a watchdog on the resident memory, as guard.sh. With
# --perf HZ the process runs under `perf record` at HZ samples per second and thread, user and kernel, with
# CLOCK_MONOTONIC time stamps (the ones audit_profile.py writes), into OUTDIR/perf.data. The process is started
# by perf, not attached to: a library mapped between perf's reading of the maps and the enabling of its events
# is left without a name in perf.data (the first run here lost the integral library that way; perf_symbols.py
# resolves such samples given the load address). OUTDIR should be on a disk: /tmp is a tmpfs here.
# Output: OUTDIR/run.log. PYSCF_TREE: another PySCF tree than the workspace's (a checkout of another commit
# with built libraries, for old-against-new runs).
# The watchdog counts as PySCF does: MB of 1e6 bytes (max_memory, lib.current_memory) and a limit in GB of 1e9
# bytes, and its last line gives the kernel's high-water mark (VmHWM) as it stood at the last look, 2 s or less
# before the end. Until 2026-12-22 it divided the kernel's kB by 1024 and called that MB (it is MiB, 4.9% less
# than the number to hold against max_memory), took the limit in GiB, and gave the largest of its own samples:
# the guard lines of the logs stored to that date.
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
out=$1; T=$2; M=$3; lim=$4; shift 4
hz=0
if [ "$1" = "--perf" ]; then hz=$2; shift 2; fi
mkdir -p "$out"
log="$out/run.log"
run=(env -u LD_LIBRARY_PATH OMP_NUM_THREADS=$T PYSCF_MAX_MEMORY=$M OPENBLAS_THREAD_TIMEOUT=20
  PYTHONPATH=${PYSCF_TREE:-$WS/pyscf}:$WS/bench PYSCF_CONFIG_FILE=$WS/bench/pyscf_conf.py PYTHONNOUSERSITE=1
  PYSCF_TMPDIR=${PYSCF_TMPDIR:-$out}
  $WS/.venv/bin/python -W ignore -u "$@")
if [ "$hz" != 0 ]; then
    perf record -o "$out/perf.data" -F "$hz" -k CLOCK_MONOTONIC -e cycles -- \
        bash -c 'exec "$@" 2>&1' prun "${run[@]}" > "$log" 2> "$out/perf.log" &
    top=$!
    pid=
    for i in 1 2 3 4 5 6 7 8 9 10; do
        pid=$(pgrep -P $top | head -1); [ -n "$pid" ] && break; sleep 0.2
    done
    [ -z "$pid" ] && pid=$top
else
    "${run[@]}" > "$log" 2>&1 &
    top=$!
    pid=$top
fi
peak=0
while kill -0 $pid 2>/dev/null; do
    # resident now and its high-water mark; the kernel's kB are 1024 bytes
    read -r rss hwm < <(awk '/VmHWM/ {h=$2} /VmRSS/ {r=$2} END {print int(r*1.024/1000), int(h*1.024/1000)}' \
        /proc/$pid/status 2>/dev/null)
    [ -n "$hwm" ] && [ "$hwm" -gt "$peak" ] && peak=$hwm
    if [ -n "$rss" ] && [ "$rss" -ge $((lim * 1000)) ]; then
        echo "guard: RSS ${rss} MB >= ${lim} GB, killing $pid" >> "$log"; kill $pid; break
    fi
    sleep 2
done
wait $top 2>/dev/null
status=$?
echo "guard: peak RSS about ${peak} MB of 1e6 bytes, exit status $status" >> "$log"
exit $status
