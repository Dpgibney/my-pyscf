'''mem_sampler.py TRACE OUTDIR [INTERVAL]: the resident memory of the Python process that has OUTDIR among its
arguments (audit_profile.py --out OUTDIR), every INTERVAL (0.25) s until it exits, into TRACE: CLOCK_MONOTONIC (the
clock of its events.jsonl), VmRSS, VmHWM, RssAnon in kB (of 1024 bytes, as /proc gives them). mem_trace.sh starts
it beside the run; mem_by_part.py reads the trace.'''
import os
import sys
import time

trace, outdir = sys.argv[1], sys.argv[2]
dt = float(sys.argv[3]) if len(sys.argv) > 3 else .25


def find():
    for p in os.listdir('/proc'):
        if not p.isdigit() or int(p) == os.getpid():
            continue
        try:
            argv = open(f'/proc/{p}/cmdline', 'rb').read().decode(errors='replace').split('\0')
        except OSError:
            continue
        if os.path.basename(argv[0]).startswith('python') and outdir in argv:
            return int(p)


pid = None
for i in range(240):
    pid = find()
    if pid:
        break
    time.sleep(.25)
if not pid:
    sys.exit('mem_sampler: no Python process with %s among its arguments' % outdir)
with open(trace, 'w') as f:
    f.write(f'# pid {pid}: monotonic s, VmRSS, VmHWM, RssAnon (kB)\n')
    while True:
        t = time.monotonic()
        try:
            s = open(f'/proc/{pid}/status').read()
        except OSError:
            break
        v = {}
        for line in s.splitlines():
            k, _, rest = line.partition(':')
            if k in ('VmRSS', 'VmHWM', 'RssAnon'):
                v[k] = int(rest.split()[0])
        if len(v) < 3:
            break
        f.write(f'{t:.3f} {v["VmRSS"]} {v["VmHWM"]} {v["RssAnon"]}\n')
        f.flush()
        time.sleep(max(0, dt - (time.monotonic() - t)))
