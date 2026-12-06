"""Where a build of the XC potential spends its time in the SCF (node1): for the model of examples/wb97mv_ts_gpu.py
(its make_mf) at a geometry, after the SCF, numint's nr_uks (nr_rks for spin 0) on the model's XC grid and on the
grid of the two-level SCF's cheap model, each with the density as plain matrices and with the orbitals attached
(what get_veff hands it): once untimed, then --repeat times with synchronizing timers around the helpers (the AO
values of each step of block_loop, the density, libxc, the weighted AOs, the products of AO arrays, the scatter
into the matrix). Synchronizing after every call removes the overlap of launches, so the totals run somewhat above
an untimed build; the untimed time of one build is printed with them. Also the VV10 potential on the model's and
the cheap model's VV10 grids, untimed parts only.
Usage: xc_parts.py [--mol FILE.xyz] [--charge 0] [--spin 0] [--basis def2-tzvpd] [--repeat 3]"""
import argparse
import os
import sys
import time
from collections import defaultdict
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ts_example  # noqa: E402
import cupy  # noqa: E402
import gpu4pyscf  # noqa: E402
from gpu4pyscf.dft import numint  # noqa: E402
from gpu4pyscf.scf import two_level  # noqa: E402
from gpu4pyscf.lib.cupy_helper import tag_array  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--mol', default=None)
ap.add_argument('--charge', type=int, default=0)
ap.add_argument('--spin', type=int, default=0)
ap.add_argument('--basis', default='def2-tzvpd')
ap.add_argument('--repeat', type=int, default=3)
args = ap.parse_args()

T, N = defaultdict(float), defaultdict(int)
depth = [0]
timing = [False]


def sync():
    cupy.cuda.Device().synchronize()


def timed(label, f):
    def wrapper(*a, **kw):
        if not timing[0] or depth[0]:
            return f(*a, **kw)
        depth[0] += 1
        sync()
        t0 = time.perf_counter()
        try:
            return f(*a, **kw)
        finally:
            sync()
            T[label] += time.perf_counter() - t0
            N[label] += 1
            depth[0] -= 1
    return wrapper


def timed_generator(label, f):
    def wrapper(*a, **kw):
        it = f(*a, **kw)
        while True:
            if timing[0]:
                sync()
            t0 = time.perf_counter()
            try:
                item = next(it)
            except StopIteration:
                return
            if timing[0]:
                sync()
                T[label] += time.perf_counter() - t0
                N[label] += 1
            yield item
    return wrapper


head, _ = ts_example.edited(mol=args.mol, charge=args.charge, spin=args.spin, basis=args.basis)
ns = ts_example.definitions(head)
mol = ns['mol']
mol.output = None
mol.stdout = sys.stdout
mol.verbose = 0
mf = ns['make_mf'](mol)
mf.verbose = 0
mf.kernel()
cheap = two_level.cheap_scf(mf)
dm = mf.make_rdm1()
plain = cupy.asarray(dm).view(cupy.ndarray)
tagged = tag_array(plain, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
fn = 'nr_uks' if args.spin else 'nr_rks'
print(f'{os.path.dirname(gpu4pyscf.__file__)}: {args.mol or "HCN"} {args.basis} spin {args.spin}, natm {mol.natm}, '
      f'nao {mol.nao}, nelec {mol.nelec}')

for name in ('eval_rho', '_eval_rho2', '_tau_dot', '_scale_ao', 'dot_abt', 'add_sparse', 'take_last2d',
             '_eval_rho2_gga', '_eval_rho2_mgga'):
    if hasattr(numint, name):
        setattr(numint, name, timed(name, getattr(numint, name)))
numint.NumInt.eval_xc_eff = timed('eval_xc_eff (libxc)', numint.NumInt.eval_xc_eff)
numint.NumInt.block_loop = timed_generator('AO values (block_loop)', numint.NumInt.block_loop)
cupy.take = timed('cupy.take', cupy.take)
cupy.einsum = timed('cupy.einsum', cupy.einsum)

results = {}
for label, model in (('the model', mf), ('the cheap model', cheap)):
    if model is None:
        continue
    if model.grids.coords is None:
        # as the SCF builds them (rks.initialize_grids, with the pruning of small densities)
        from gpu4pyscf.dft import rks
        rks.initialize_grids(model, mol, plain[0] + plain[1] if args.spin else plain)
    grids = model.grids
    ni = model._numint
    ni.gdftopt = None
    print(f'  {label}: XC grid of {grids.coords.shape[0]} points')
    for kind, d in (('density matrices', plain), ('orbitals', tagged)):
        f = getattr(ni, fn)
        timing[0] = False
        out = f(mol, grids, model.xc, d)   # kernels, memory pool
        sync()
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            out = f(mol, grids, model.xc, d)
        sync()
        untimed = (time.perf_counter() - t0) / args.repeat
        T.clear()
        N.clear()
        timing[0] = True
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            out = f(mol, grids, model.xc, d)
        sync()
        total = (time.perf_counter() - t0) / args.repeat
        timing[0] = False
        results[label, kind] = out
        print(f'    {fn} from the {kind}: {untimed:.3f} s per build; with timers {total:.3f} s, of it')
        for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
            print(f'      {v / args.repeat:7.3f} s {100 * v / args.repeat / total:5.1f}%  {k} '
                  f'({N[k] // args.repeat} calls)')
        print(f'      {total - sum(T.values()) / args.repeat:7.3f} s        rest')
        sys.stdout.flush()
    a, b = results[label, 'density matrices'], results[label, 'orbitals']
    print(f'    orbitals against density matrices: electrons {abs(cupy.asarray(a[0]) - cupy.asarray(b[0])).max():.1e}, '
          f'energy {abs(float(a[1]) - float(b[1])):.1e}, potential {float(abs(a[2] - b[2]).max()):.1e}')
    if model.do_nlc():
        nlcgrids = model.nlcgrids
        d = tagged
        out = ni.nr_nlc_vxc(mol, nlcgrids, model.xc, d)
        sync()
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            out = ni.nr_nlc_vxc(mol, nlcgrids, model.xc, d)
        sync()
        print(f'    VV10 on {nlcgrids.coords.shape[0]} points: {(time.perf_counter() - t0) / args.repeat:.3f} s '
              f'per build')
