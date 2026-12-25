#!/usr/bin/env python
'''How long a traced run was above a memory limit, and in which of its parts.

    python bench/diag/cpu_audit/mem_over_limit.py RUNDIR/ LIMIT_MB

RUNDIR holds trace.txt (mem_sampler.py: monotonic s, VmRSS kB, ...) and events.jsonl (audit_profile.py: the
wrapped parts with their monotonic start and end), as mem_trace.sh leaves them. LIMIT_MB is in MB of 1e6 bytes,
the unit of max_memory. Prints the seconds above the limit by the innermost wrapped part that was running, with
the highest resident memory seen there, and the same by the outermost part.'''
import json
import os
import sys
import numpy

d = sys.argv[1]
limit = float(sys.argv[2])
tr = numpy.loadtxt(os.path.join(d, 'trace.txt'), usecols=(0, 1))
t, rss = tr[:, 0], tr[:, 1] * 1.024e-3          # kB of 1024 bytes -> MB of 1e6 bytes
dt = numpy.diff(t, append=t[-1])
ev = [json.loads(line) for line in open(os.path.join(d, 'events.jsonl'))]
over = rss > limit
print(f'{len(t)} samples; above {limit:.0f} MB for {dt[over].sum():.0f} s; peak {rss.max():.0f} MB')


def by_part(part_of_sample, title):
    tot = {}
    for i in numpy.nonzero(over)[0]:
        lab = ev[part_of_sample[i]]['label'] if part_of_sample[i] >= 0 else '(not in a wrapped part)'
        a = tot.setdefault(lab, [0., 0.])
        a[0] += dt[i]
        a[1] = max(a[1], rss[i])
    print(title)
    for lab, (s, pk) in sorted(tot.items(), key=lambda x: -x[1][0]):
        print(f'  {s:8.0f} s above the limit, highest {pk:7.0f} MB   {lab}')


# the innermost part running at each sample: the deepest event that covers it
inner = numpy.full(len(t), -1)
depth = numpy.full(len(t), -1)
outer = numpy.full(len(t), -1)
for k, e in enumerate(ev):
    i0, i1 = numpy.searchsorted(t, [e['t0'], e['t1']])
    idx = numpy.arange(i0, i1)[e['depth'] >= depth[i0:i1]]
    inner[idx] = k
    depth[idx] = e['depth']
    if e['depth'] == 0:
        outer[i0:i1] = k
by_part(inner, 'by the innermost part:')
by_part(outer, 'by the outermost part:')
