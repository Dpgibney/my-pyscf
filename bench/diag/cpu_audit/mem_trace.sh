#!/bin/bash
# mem_trace.sh OUTDIR THREADS MAXMEM_MB RSS_LIMIT_GB args-of-audit_profile.py...
# audit_profile.py through prun.sh (with --out OUTDIR) beside mem_sampler.py, which writes OUTDIR/trace.txt, the
# resident memory every 0.25 s on the clock of OUTDIR/events.jsonl; then mem_by_part.py writes OUTDIR/memory.txt,
# the memory by part against MAXMEM_MB. Run from the workspace root, OUTDIR relative to it or absolute.
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$WS" || exit 1
out=$1; T=$2; M=$3; lim=$4; shift 4
mkdir -p "$out"
.venv/bin/python bench/diag/cpu_audit/mem_sampler.py "$out/trace.txt" "$out" &
spid=$!
bash bench/diag/cpu_audit/prun.sh "$out" "$T" "$M" "$lim" bench/diag/cpu_audit/audit_profile.py "$@" --out "$out"
status=$?
wait $spid
.venv/bin/python bench/diag/cpu_audit/mem_by_part.py "$out" --limit "$M" > "$out/memory.txt"
exit $status
