"""Where examples/wb97mv_ts_gpu.py spends its time and its memory: the example's own text, with the molecule, the
basis and its switches replaced, run with every part of prod_parts.py timed (between device synchronizations) and
with the memory sampled every 50 ms: the device memory in use (what this process holds on the device less the free
blocks that CuPy's pool keeps for reuse: the arrays of the pool, the arrays above 100 MB, which GPU4PySCF takes from
the driver directly, what the compiled kernels allocate themselves, and the CUDA context), the device memory held
(the same with the pool's free blocks; the other processes' share, read at the start, is subtracted from both) and
the host's resident size.
Each sample is charged to the innermost timed part that is running, and to the phase of the workflow:

    start scf, start hessian, search (every SCF and gradient of it also timed one by one), final scf,
    final hessian, thermo

--single-point runs the example's model without a search: SCF, gradient, Hessian at the given geometry (for a
molecule that is no guess of a saddle point). --ballast MIB holds that much device memory for the whole run, taken
from the driver before anything else: the job then sees a card that much smaller (GPU4PySCF sizes its blocks by the
free device memory), which shows what a part needs at least and which part fails first. With --ballast-from PHASE
it is taken when that phase starts (--ballast-from hessian: the SCF of a single point is then that of a run without
ballast, to the last digit, and the two Hessians can be compared).

Usage: ts_audit.py [--example FILE] [--mol FILE.xyz] [--charge 0] [--spin 0] [--basis def2-tzvpd] [--smd]
                   [--on NAME=VALUE ...] [--cheapk] [--conv NAME=VALUE ...] [--mfset NAME=VALUE ...]
                   [--hset NAME=VALUE ...] [--no-grid-response]
                   [--single-point] [--ballast MIB [--ballast-from PHASE]] [--h0 FILE.npy] [--stop-after-search]
                   [--label L]
                   [--out FILE.jsonl]
--on sets a switch of the example (RIJCOSX=True, SGX_RESPONSE=True, START_HESSIAN_BASIS="'def2-svp'"), --conv a
parameter of geomeTRIC next to the example's thresholds (trust=0.03, tmax=0.1), --mfset an attribute of every model
make_mf returns, --hset one of every Hessian object. Every Hessian is written to the
current directory (hessian_start.npy, hessian_final.npy; hessian.npy with --single-point); --h0 takes the start
Hessian from such a file (the SCF before it still runs), and --stop-after-search ends the run where the search does:
the two together time a search alone. A file named STOP in the run's directory ends the run before its next SCF or
gradient, with the report of what ran until then (so does kill -INT, where the process takes it). Run it in an empty
directory (the example writes its output there) in the GPU environment (source scripts/gpu-env.sh perf).
"""
import argparse
import os
import sys
import threading
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ts_example  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--example', default=ts_example.EXAMPLE)
ap.add_argument('--mol', default=None, help='an xyz file (default: the example\'s HCN <-> HNC)')
ap.add_argument('--charge', type=int, default=0)
ap.add_argument('--spin', type=int, default=0)
ap.add_argument('--basis', default='def2-tzvpd')
ap.add_argument('--smd', action='store_true')
ap.add_argument('--on', action='append', default=[])
ap.add_argument('--cheapk', action='store_true', help="the example's optional line cphf_two_level_parts = ('nlc', 'k')")
ap.add_argument('--conv', action='append', default=[], help='NAME=VALUE for geomeTRIC (trust=0.03, tmax=0.1)')
ap.add_argument('--mfset', action='append', default=[])
ap.add_argument('--hset', action='append', default=[])
ap.add_argument('--no-grid-response', action='store_true', help="the example's Hessians with grid_response = False")
ap.add_argument('--single-point', action='store_true')
ap.add_argument('--h0', default=None, help='the start Hessian from this .npy file instead of computing it')
ap.add_argument('--stop-after-search', action='store_true', help='no SCF and Hessian at the saddle point')
ap.add_argument('--ballast', type=float, default=0, help='MiB of device memory held for the whole run')
ap.add_argument('--ballast-from', default=None, help='hold the ballast from the start of this phase on (hessian: the '
                'SCF of a single point is then the one of a run without ballast)')
ap.add_argument('--label', default='')
ap.add_argument('--out', default=None)
ap.add_argument('--period', type=float, default=0.05)
opts = ap.parse_args()

# ---- the timers of prod_parts.py (its definitions, without its run) ----
src = open(os.path.join(here, 'prod_parts.py')).read()
cut = src.index('\nif not args.no_warmup:')
argv, sys.argv = sys.argv, ['prod_parts.py']
pp = {'__name__': 'prod_parts_defs', '__file__': os.path.join(here, 'prod_parts.py')}
exec(compile(src[:cut], 'prod_parts.py', 'exec'), pp)
sys.argv = argv
import cupy  # noqa: E402
import numpy  # noqa: E402
parts = pp['parts']

# one timer per function, however often a class is instrumented (the example makes two or three models, and a
# class made from an instrumented one inherits its timers)
_wrap = parts.wrap


def wrap_once(owner, name, label=None, keyfn=None):
    if getattr(getattr(owner, name, None), '_ts_audit_timed', False):
        return
    _wrap(owner, name, label, keyfn)
    if hasattr(owner, name):
        try:
            getattr(owner, name)._ts_audit_timed = True
        except AttributeError:
            pass


parts.wrap = wrap_once


# ---- memory ----
def rss_kb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1])
    return 0


class Sampler(threading.Thread):
    """Peaks of the device memory in use, of the device memory held, and of the host's resident size, by phase and
    by the innermost timed part"""

    def __init__(self, period):
        super().__init__(daemon=True)
        self.period = period
        self.phase = 'setup'
        self.by_phase = {}
        self.by_part = {}
        self.stop = False
        free, total = cupy.cuda.runtime.memGetInfo()
        self.others = total - free      # what is on the device before this process allocates
        self.total = total

    def run(self):
        cupy.cuda.Device(0).use()
        pool = cupy.get_default_memory_pool()
        while not self.stop:
            free, total = cupy.cuda.runtime.memGetInfo()
            held = total - free - self.others
            sample = (held - pool.free_bytes(), held, rss_kb() * 1024)
            stack = parts.stack
            part = stack[-1][0] if stack else '(not in any timed part)'
            for table, key in ((self.by_phase, self.phase), (self.by_part, (self.phase, part))):
                row = table.setdefault(key, [0, 0, 0])
                for i in range(3):
                    if sample[i] > row[i]:
                        row[i] = sample[i]
            time.sleep(self.period)


sampler = Sampler(opts.period)
# (after the sampler has read what the other processes hold: the ballast counts as theirs)
ballast = []


def take_ballast():
    cupy.get_default_memory_pool().free_all_blocks()
    sampler.others += int(opts.ballast * 2**20)
    ballast.append(cupy.cuda.memory._malloc(int(opts.ballast * 2**20)))


if opts.ballast and not opts.ballast_from:
    take_ballast()

# ---- the example's text ----
head, tail = ts_example.edited(opts.example, opts.mol, opts.charge, opts.spin, opts.basis, opts.smd, opts.on,
                               opts.cheapk, opts.conv, not opts.no_grid_response)
open('run.py', 'w').write(head + tail)
ns = ts_example.definitions(head, opts.example)
mol = ns['mol']
switches = {k: ns[k] for k in ('RIJCOSX', 'SGX_RESPONSE', 'START_HESSIAN_BASIS', 'SEARCH_SCF_CONFIRM') if k in ns}

# ---- phases, and the timers on the example's functions ----
phases = []         # [name, seconds, parts]
calls = []          # (phase, 'SCF' or 'gradient', seconds) of each SCF and each gradient
state = {'t0': None, 'hessians': 0, 'models': 0, 'info': {}}
models_before_search = 2 if (switches['RIJCOSX'] or switches['START_HESSIAN_BASIS'] is not None) else 1


def phase(name):
    pp['sync']()
    now = time.perf_counter()
    if state['t0'] is not None:
        phases.append([sampler.phase, now - state['t0'], parts.take()])
        print('phase %-14s %9.1f s' % (sampler.phase, now - state['t0']), flush=True)
    if opts.ballast and not ballast and name == opts.ballast_from:
        take_ballast()
        pp['sync']()
        now = time.perf_counter()
    state['t0'] = now
    sampler.phase = name


class StopWorkflow(BaseException):   # not an Exception: geomeTRIC's loop must not catch it
    pass


def timed_calls(cls, name, label):
    """every call of cls.name timed one by one (the outermost: a two-level SCF runs its cheap model's SCF inside)"""
    if getattr(getattr(cls, name), '_ts_audit_call', False):
        return
    orig = getattr(cls, name)
    depth = [0]

    def call(*a, **kw):
        if depth[0] == 0 and os.path.exists('STOP'):
            raise StopWorkflow
        depth[0] += 1
        pp['sync']()
        t0 = time.perf_counter()
        try:
            return orig(*a, **kw)
        finally:
            pp['sync']()
            depth[0] -= 1
            if depth[0] == 0:
                calls.append((sampler.phase, label, time.perf_counter() - t0))
    call._ts_audit_call = True
    setattr(cls, name, call)


example_make_mf = ns['make_mf']
example_hessian = ns['analytical_hessian']


def make_mf(mol, rijcosx=False):
    state['models'] += 1
    if not opts.single_point and state['hessians'] == 1 and state['models'] > models_before_search:
        if opts.stop_after_search:
            raise StopWorkflow
        phase('final scf')
    mf = example_make_mf(mol, rijcosx=rijcosx)
    for spec in opts.mfset:
        pp['set_attr'](mf, spec)
    g = mf.Gradients()
    pp['instrument'](mf, g)
    pp['instrument_hess'](mf)
    timed_calls(type(mf), 'kernel', 'SCF')
    timed_calls(type(g), 'kernel', 'gradient')
    return mf


def analytical_hessian(mf):
    state['hessians'] += 1
    name = 'hessian' if opts.single_point else ('start hessian', 'final hessian')[state['hessians'] - 1]
    with_solvent = getattr(mf, 'with_solvent', None)
    state['info'][name] = {
        'nao': int(mf.mol.nao), 'natm': mf.mol.natm, 'nelec': list(mf.mol.nelec),
        'ngrids': int(mf.grids.coords.shape[0]), 'nlcgrids': int(mf.nlcgrids.coords.shape[0]),
        'nsurf': int(with_solvent.surface['grid_coords'].shape[0]) if with_solvent is not None else 0}
    phase(name)
    if opts.h0 and name == 'start hessian':
        h = numpy.load(opts.h0)
        phase('search')
        return h
    if opts.hset:
        mf_hessian = type(mf).Hessian

        def hessian_with_settings(self):
            hobj = mf_hessian(self)
            for spec in opts.hset:
                pp['set_attr'](hobj, spec)
            return hobj
        type(mf).Hessian = hessian_with_settings
        try:
            h = example_hessian(mf)
        finally:
            type(mf).Hessian = mf_hessian
    else:
        h = example_hessian(mf)
    numpy.save('hessian.npy' if name == 'hessian' else 'hessian_%s.npy' % name.split()[0], h)
    phase('thermo' if opts.single_point or state['hessians'] == 2 else 'search')
    return h


ns['make_mf'] = make_mf
ns['analytical_hessian'] = analytical_hessian

# ---- run ----
# a warm-up on water (the cation for an open shell), untimed: the CUDA modules load and CuPy's kernels compile
warm = ns['gto'].M(atom=pp['WATER'], basis=opts.basis, charge=opts.spin % 2, spin=opts.spin % 2, verbose=0)
mf = example_make_mf(warm)
mf.kernel()
mf.Gradients().kernel()
example_hessian(mf)
del mf
cupy.get_default_memory_pool().free_all_blocks()

parts.on = True
sampler.start()
t_all = time.perf_counter()
phase('start scf' if not opts.single_point else 'scf')
failed = None
try:
    if opts.single_point:
        mf = make_mf(mol)
        mf.kernel()
        phase('gradient')
        mf.Gradients().kernel()
        analytical_hessian(mf)
    else:
        exec(compile(tail, 'run.py (workflow)', 'exec'), ns)
except StopWorkflow:
    pass
except KeyboardInterrupt:   # kill -INT: the report of what ran until then
    failed = 'interrupted'
    parts.stack.clear()
except Exception as err:    # e.g. out of memory: keep what was measured until then
    import traceback
    traceback.print_exc(file=sys.stdout)
    failed = '%s: %s' % (type(err).__name__, str(err)[:200])
    parts.stack.clear()
phase('end')
wall = time.perf_counter() - t_all
parts.on = False
sampler.stop = True
sampler.join()

# ---- report ----
MIB = 2.**20
print('\n%s: %s %s spin=%d charge=%d smd=%s %s  natm=%d nao=%d  wall %.1f s%s' % (
    opts.label or 'run', opts.mol or 'HCN', opts.basis, opts.spin, opts.charge, opts.smd, switches, mol.natm, mol.nao,
    wall, '  FAILED: ' + failed if failed else ''))
print('device: %.0f MiB, %.0f MiB of it held by other processes at the start%s' % (
    sampler.total / MIB, sampler.others / MIB - opts.ballast,
    ' and %.0f MiB by the ballast%s' % (
        opts.ballast, ' (from the phase %s on)' % opts.ballast_from if opts.ballast_from else '')
    if opts.ballast else ''))
for name, info in state['info'].items():
    print('%s: %s' % (name, info))
print('\n%-14s %9s %6s   %s' % ('phase', 'seconds', 'share', 'peak MiB: device in use / device held / host resident'))
for name, t, _ in phases:
    m = sampler.by_phase.get(name, [0, 0, 0])
    print('%-14s %9.1f %5.1f%%   %7.0f %7.0f %7.0f' % (name, t, 100 * t / wall, m[0] / MIB, m[1] / MIB, m[2] / MIB))
for ph in dict.fromkeys(c[0] for c in calls):
    for label in ('SCF', 'gradient'):
        ts = [c[2] for c in calls if c[0] == ph and c[1] == label]
        if ts:
            print('%-14s %-8s %3d calls %9.1f s: %s' % (
                ph, label, len(ts), sum(ts), ' '.join('%.1f' % x for x in ts)))
for name, t, rows in phases:
    print('\n--- %s: %.1f s' % (name, t))
    print('    %-36s %5s %9s %9s   %s' % (
        'part', 'calls', 'incl s', 'excl s', 'peak MiB while innermost: in use / held / host'))
    for label, (n, incl, excl) in rows.items():
        m = sampler.by_part.get((name, label), [0, 0, 0])
        print('    %-36s %5d %9.2f %9.2f   %7.0f %7.0f %7.0f' % (
            label, n, incl, excl, m[0] / MIB, m[1] / MIB, m[2] / MIB))
    rest = t - sum(r[2] for r in rows.values())
    m = sampler.by_part.get((name, '(not in any timed part)'), [0, 0, 0])
    print('    %-36s %5s %9s %9.2f   %7.0f %7.0f %7.0f' % (
        '(not in any timed part)', '', '', rest, m[0] / MIB, m[1] / MIB, m[2] / MIB))
sys.stdout.flush()

if opts.out:
    import json
    record = {
        'label': opts.label, 'mol': opts.mol or 'HCN', 'basis': opts.basis, 'spin': opts.spin, 'charge': opts.charge,
        'smd': opts.smd, 'switches': switches, 'cheapk': opts.cheapk, 'mfset': opts.mfset, 'hset': opts.hset,
        'single_point': opts.single_point, 'ballast_mib': opts.ballast, 'ballast_from': opts.ballast_from,
        'h0': opts.h0, 'natm': mol.natm, 'nao': int(mol.nao), 'wall': round(wall, 2),
        'failed': failed, 'info': state['info'], 'device_total': sampler.total, 'device_others': sampler.others,
        'phases': [{'name': name, 'seconds': round(t, 3),
                    'peak': sampler.by_phase.get(name, [0, 0, 0]),
                    'parts': {k: [v[0], round(v[1], 3), round(v[2], 3)] + sampler.by_part.get((name, k), [0, 0, 0])
                              for k, v in rows.items()}} for name, t, rows in phases],
        'calls': [[c[0], c[1], round(c[2], 3)] for c in calls]}
    with open(opts.out, 'a') as f:
        f.write(json.dumps(record) + '\n')
