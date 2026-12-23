'''mem_by_part.py DIR [--limit MB] [--min SECONDS]: the resident memory of a run of audit_profile.py by its parts,
from DIR/trace.txt (mem_sampler.py) and DIR/events.jsonl. Memory in MB of 1e6 bytes, the unit of
lib.current_memory() and of max_memory (--limit; by default the max_memory of DIR/run.log).
  - the run's peak (VmHWM), against the limit, the time spent above it, and the parts open when it was set;
  - the parts of --min (5) s or more in order: start, wall time, resident at entry, peak inside, at exit;
  - by part: calls, wall time, the highest peak inside, the largest rise over the entry of a call.
A part's peak is of the samples inside the call, and exact where the high-water mark moved between them. The level
at either end of a call is the lower of the two samples around it: a part releases its arrays as it returns and
the next one allocates at once, so the sample before a start can still show the part before, and the one after
it the first arrays of the call.'''
import argparse
import bisect
import json
import os
import re

p = argparse.ArgumentParser()
p.add_argument('dir'); p.add_argument('--limit', type=float); p.add_argument('--min', type=float, default=5.)
a = p.parse_args()
d = a.dir
limit = a.limit
if limit is None:
    m = re.search(r'max_memory (\d+) MB', open(os.path.join(d, 'run.log')).read())
    limit = float(m.group(1))
rows = [line.split() for line in open(os.path.join(d, 'trace.txt')) if not line.startswith('#')]
t = [float(r[0]) for r in rows]
rss = [int(r[1]) * 1.024e-3 for r in rows]
hwm = [int(r[2]) * 1.024e-3 for r in rows]
ev = [json.loads(line) for line in open(os.path.join(d, 'events.jsonl'))]
ev.sort(key=lambda e: (e['t0'], e['depth']))


def span(e):
    n = len(t)
    i0 = bisect.bisect_left(t, e['t0'])        # the first sample at or after the start
    i1 = bisect.bisect_right(t, e['t1'])       # the first sample after the end
    before, first = rss[max(i0 - 1, 0)], rss[min(i0, n - 1)]
    last, after = rss[max(i1 - 1, 0)], rss[min(i1, n - 1)]
    if i1 > i0:
        peak = max(rss[i0:i1])
        if hwm[i1 - 1] > hwm[i0]:              # the high-water mark moved between samples inside the call
            peak = max(peak, hwm[i1 - 1])
    else:                                      # a call between two samples
        peak = max(before, after)
    return min(before, first), peak, min(last, after)


top = max(hwm)
k = hwm.index(top)
print(f'{len(t)} samples over {t[-1] - t[0]:.0f} s; peak {top:.0f} MB, {top - limit:+.0f} MB against max_memory '
      f'{limit:.0f}; above the limit for {sum(r > limit for r in rss) * (t[-1] - t[0]) / len(t):.0f} s')
print(f'the peak was set between {t[max(k - 1, 0)] - t[0]:.1f} and {t[k] - t[0]:.1f} s, inside:')
for e in ev:
    if e['t0'] <= t[k] and e['t1'] >= t[max(k - 1, 0)]:
        print(f'    depth {e["depth"]}: {e["label"]} ({e["t1"] - e["t0"]:.1f} s)')
print(f'\nparts of {a.min:g} s or more, in order: start (s), wall (s), resident at entry, peak inside, at exit (MB)')
for e in ev:
    if e['t1'] - e['t0'] >= a.min:
        entry, peak, last = span(e)
        print(f'{e["t0"] - t[0]:8.1f} {e["t1"] - e["t0"]:7.1f} {entry:7.0f} {peak:7.0f} {last:7.0f}  '
              f'{"  " * e["depth"]}{e["label"]}')
agg = {}
for e in ev:
    entry, peak, last = span(e)
    g = agg.setdefault(e['label'], [0, 0., 0., 0., 0.])
    g[0] += 1
    g[1] += e['t1'] - e['t0']
    g[2] = max(g[2], peak)
    if peak - entry > g[3]:
        g[3], g[4] = peak - entry, entry
print('\nby part (calls of 0.2 s or more): calls, wall (s), highest peak inside, largest rise over its entry, that '
      'entry (MB)')
for label, g in sorted(agg.items(), key=lambda kv: -kv[1][2]):
    print(f'{g[0]:5d} {g[1]:8.1f} {g[2]:8.0f} {g[3]:8.0f} {g[4]:8.0f}  {label}')
