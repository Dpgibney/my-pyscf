'''Symbol profile of a perf.data by time window, resolving samples that perf left without a library (a library
mapped before perf's events were enabled) against a library given with its load address.
Usage: perf_symbols.py PERF_DATA --lib PATH:BASE_HEX [--lib ...] --win NAME:T0:T1 [--win ...] [--top 25]
       [--group]     also sum the symbols by a coarse class (see CLASSES)
       [--main]      only the samples of the main thread (what the serial Python and numpy code does)
Times are those of the samples (CLOCK_MONOTONIC with perf record -k CLOCK_MONOTONIC).'''
import argparse, subprocess, bisect, collections, re, sys

p = argparse.ArgumentParser()
p.add_argument('data'); p.add_argument('--lib', action='append', default=[])
p.add_argument('--win', action='append', default=[]); p.add_argument('--top', type=int, default=25)
p.add_argument('--group', action='store_true')
p.add_argument('--main', action='store_true', help='only the samples of the main thread (tid == pid)')
a = p.parse_args()

libs = []
for spec in a.lib:
    path, base = spec.rsplit(':', 1)
    base = int(base, 16)
    out = subprocess.run(['nm', '-n', '--defined-only', path], capture_output=True, text=True).stdout
    syms = []
    for line in out.splitlines():
        f = line.split()
        if len(f) == 3 and f[1] in 'tTwW':
            syms.append((int(f[0], 16), f[2]))
    syms.sort()
    out = subprocess.run(['readelf', '-lW', path], capture_output=True, text=True).stdout
    lo = hi = None
    for line in out.splitlines():
        f = line.split()
        if f and f[0] == 'LOAD' and 'E' in line.split('0x')[-2]:
            lo = int(f[2], 16); hi = lo + int(f[5], 16)
    libs.append((path.split('/')[-1], base, lo, hi, [s[0] for s in syms], [s[1] for s in syms]))

wins = []
for spec in a.win:
    name, t0, t1 = spec.split(':')
    wins.append((name, float(t0), float(t1), collections.Counter()))

proc = subprocess.Popen(['perf', 'script', '-i', a.data, '-F', 'pid,tid,time,ip,sym,dso', '--ns'], stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, text=True)
pat = re.compile(r'\s*(\d+)/(\d+)\s+([\d.]+):\s+([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$')
for line in proc.stdout:
    m = pat.match(line)
    if not m:
        continue
    if a.main and m.group(1) != m.group(2):
        continue
    t = float(m.group(3))
    hit = [w for w in wins if w[1] <= t < w[2]]
    if not hit:
        continue
    ip = int(m.group(4), 16)
    sym, dso = m.group(5), m.group(6).split('/')[-1]
    if dso == '[unknown]':
        if ip >= 0xffff800000000000:
            sym, dso = 'kernel', '[kernel]'
        else:
            for name, base, lo, hi, addrs, names in libs:
                off = ip - base
                if lo <= off < hi:
                    i = bisect.bisect_right(addrs, off) - 1
                    sym, dso = (names[i] if i >= 0 else '?'), name
                    break
            else:
                sym = 'unresolved'
    elif sym.startswith('0x') or sym == '[unknown]':
        sym = '(no symbol)'
    sym = re.sub(r'\+0x[0-9a-f]+$', '', sym)
    for w in hit:
        w[3][(dso, sym)] += 1

CLASSES = [
    ('integral kernel (qcint)', lambda d, s: d.startswith('libcint')),
    ('BLAS', lambda d, s: 'openblas' in d),
    ('J/K digestion and drivers (libcvhf)', lambda d, s: d == 'libcvhf.so'),
    ('DFT kernels (libdft)', lambda d, s: d == 'libdft.so'),
    ('libxc', lambda d, s: d.startswith('libxc')),
    ('GTO values (libcgto)', lambda d, s: d == 'libcgto.so'),
    ('libm', lambda d, s: d.startswith('libm.')),
    ('libc (memset, memmove, malloc)', lambda d, s: d.startswith('libc.')),
    ('OpenMP runtime', lambda d, s: d.startswith('libgomp')),
    ('numpy', lambda d, s: 'multiarray' in d or 'umath' in d),
    ('kernel', lambda d, s: d == '[kernel]'),
]
for name, t0, t1, c in wins:
    n = sum(c.values())
    print(f'== {name}: {t1 - t0:.1f} s, {n} samples')
    if a.group:
        g = collections.Counter()
        for (d, s), k in c.items():
            for cname, f in CLASSES:
                if f(d, s):
                    g[cname] += k
                    break
            else:
                g['other: ' + d] += k
        print('   ' + '; '.join(f'{k} {100 * v / n:.1f}%' for k, v in g.most_common(9)))
    for (d, s), k in c.most_common(a.top):
        if 100 * k / n < 0.5:
            break
        print(f'  {100 * k / n:6.2f}%  {d:28s} {s}')
