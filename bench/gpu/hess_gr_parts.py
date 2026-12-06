"""Where the XC terms of the analytical Hessian spend their time with the grid response and without it (node1): for
the model of examples/wb97mv_ts_gpu.py (its make_mf: wB97M-V, XC grid (99,590)) at a geometry, after the SCF, the
second derivative of the XC energy at fixed orbitals (_get_exc_deriv2) and the XC part of the Fock derivative
(_get_vxc_deriv1) of the model's Hessian module, each with hobj.grid_response False and True: once untimed (kernels,
memory pool; not with --once), then once with synchronizing timers around the helpers they call (contract by its
subscripts, the AO values of each step of ni.block_loop, eval_rho, eval_xc_eff, the weight derivatives, the density
derivatives, the grids' build). A timed call inside another is listed under it, with what remains of the outer call
("rest").
Synchronizing after every call removes the overlap of launches, so the totals run somewhat above an untimed call.
The peak of the device memory in use during each (sampled every 20 ms; see ts_audit.py) is printed with it.
--save PREFIX keeps the four results (PREFIX.npz), --compare PREFIX prints their largest differences from another
run's (each run has its own SCF, converged to 1e-9 Eh, so these differ by 1e-7), --old DIR the largest differences of
the grid-response terms from those with the density derivatives (get_drho_dA_sparse) of another version of the
Hessian modules, on the same orbitals, --ao-pairs the second derivatives again with contract_d2rho_dAdB_sparse
forming its matrices of AO pairs (without the occupied orbitals that the Hessian hands it): the time and the largest
difference.
Usage: hess_gr_parts.py [--mol FILE.xyz] [--charge 0] [--spin 0] [--basis def2-tzvpd] [--only deriv2|deriv1]
                        [--response both|on|off] [--once] [--save PREFIX] [--compare PREFIX] [--old DIR]
                        [--ao-pairs]"""
import argparse
import os
import sys
import threading
import time
from collections import defaultdict
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ts_example  # noqa: E402
import numpy  # noqa: E402
import cupy  # noqa: E402
import gpu4pyscf  # noqa: E402
from gpu4pyscf.dft import numint, gen_grid  # noqa: E402
from gpu4pyscf.hessian import rks as rks_hess, uks as uks_hess  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--mol', default=None)
ap.add_argument('--charge', type=int, default=0)
ap.add_argument('--spin', type=int, default=0)
ap.add_argument('--basis', default='def2-tzvpd')
ap.add_argument('--only', default=None, choices=['deriv2', 'deriv1'])
ap.add_argument('--response', default='both', choices=['both', 'on', 'off'])
ap.add_argument('--once', action='store_true', help='no untimed first call (for --save or --compare alone)')
ap.add_argument('--save', default=None)
ap.add_argument('--old', default=None, help='a directory with old_uks_hess.py and old_rks_hess.py, the Hessian modules '
                'of another version: its get_drho_dA_sparse on the same orbitals, for the difference')
ap.add_argument('--compare', default=None)
ap.add_argument('--ao-pairs', action='store_true', help='deriv2 with grid response again, with the matrices of AO '
                'pairs in contract_d2rho_dAdB_sparse: time and difference')
args = ap.parse_args()

T, N = defaultdict(float), defaultdict(int)
stack = []   # the keys of the timed calls in progress; a nested call's key is 'outer > inner'


def sync():
    cupy.cuda.Device().synchronize()


def timed(label, f, by_subscripts=False):
    def wrapper(*a, **kw):
        key = f'contract {a[0]}' if by_subscripts else label
        if stack:
            if ' > ' in stack[-1]:   # one level of nesting is listed
                return f(*a, **kw)
            key = f'{stack[-1]} > {key}'
        stack.append(key)
        sync()
        t0 = time.perf_counter()
        try:
            return f(*a, **kw)
        finally:
            sync()
            T[key] += time.perf_counter() - t0
            N[key] += 1
            stack.pop()
    return wrapper


def timed_generator(label, f):
    def wrapper(*a, **kw):
        it = f(*a, **kw)
        while True:
            sync()
            t0 = time.perf_counter()
            try:
                item = next(it)
            except StopIteration:
                return
            sync()
            T[label] += time.perf_counter() - t0
            N[label] += 1
            yield item
    return wrapper


class Peak(threading.Thread):
    '''The peak of the device memory in use (held less the pool's free blocks) while it runs'''

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False

    def run(self):
        cupy.cuda.Device(0).use()
        pool = cupy.get_default_memory_pool()
        while not self.stop:
            free, total = cupy.cuda.runtime.memGetInfo()
            self.peak = max(self.peak, total - free - pool.free_bytes())
            time.sleep(.02)


free0, total0 = cupy.cuda.runtime.memGetInfo()
head, _ = ts_example.edited(mol=args.mol, charge=args.charge, spin=args.spin, basis=args.basis)
ns = ts_example.definitions(head)
mol = ns['mol']
mol.output = None
mol.stdout = sys.stdout
mol.verbose = 0
mf = ns['make_mf'](mol)
mf.verbose = 0
mf.kernel()
hobj = mf.Hessian()
mo_coeff, mo_occ = mf.mo_coeff, mf.mo_occ
mod = uks_hess if args.spin else rks_hess

mod.contract = timed('contract', mod.contract, by_subscripts=True)
names = ['add_sparse', 'take_last2d', 'get_dweight_dA', 'get_d2weight_dAdB', 'get_d2mu_dr2', 'get_d3mu_dr3',
         'get_drho_dA_sparse', 'contract_d2rho_dAdB_sparse', 'get_drho_dA_full', 'get_d2rho_dAdB_full',
         '_make_dR_rho1', '_d1d2_dot_', '_contract_rho1_fxc', 'dot_rows', '_block_ao_subset', '_d1_dot_pair',
         '_d1d2_dot_gemm', '_add_d1d2_', '_dR_rho1_vmat', '_dR_rho1_terms', '_atom_sums', '_contract_rho1_fxc_rows',
         '_add_atom_rows_', '_get_vxc_diag', '_get_vxc_deriv2', '_grid_response_atoms', '_weight_derivs',
         '_d2rho_pair_terms', 'contract_d2weight_dAdB']
for name in names:
    if hasattr(mod, name):
        setattr(mod, name, timed(name, getattr(mod, name)))
numint.eval_rho = timed('eval_rho', numint.eval_rho)
numint.eval_rho2 = timed('eval_rho2', numint.eval_rho2)
numint.NumInt.eval_xc_eff = timed('eval_xc_eff', numint.NumInt.eval_xc_eff)
numint.NumInt.block_loop = timed_generator('AO values (block_loop)', numint.NumInt.block_loop)
numint.NumInt.build = timed('NumInt.build', numint.NumInt.build)
gen_grid.Grids.build = timed('Grids.build', gen_grid.Grids.build)
cupy.einsum = timed('cupy.einsum', cupy.einsum)

print(f'{os.path.dirname(gpu4pyscf.__file__)}: {args.mol or "HCN"} {args.basis} spin {args.spin}, natm {mol.natm}, '
      f'nao {mol.nao}, nelec {mol.nelec}, {mf.grids.coords.shape[0]} grid points; device {total0 / 2**20:.0f} MiB, '
      f'{(total0 - free0) / 2**20:.0f} MiB of it in use before this process')
dm0 = mf.make_rdm1(mo_coeff, mo_occ)


def deriv2():
    return mod._get_exc_deriv2(hobj, mo_coeff, mo_occ, dm0, 4000)


def deriv1():
    return mod._get_vxc_deriv1(hobj, mo_coeff, mo_occ, 4000)


results = {}
for name, f in (('deriv2', deriv2), ('deriv1', deriv1)):
    if args.only not in (None, name):
        continue
    for response in (False, True):
        if args.response != 'both' and response != (args.response == 'on'):
            continue
        hobj.grid_response = response
        if not args.once:
            f()   # first call: kernels, memory pool
        cupy.get_default_memory_pool().free_all_blocks()
        T.clear()
        N.clear()
        peak = Peak()
        peak.start()
        sync()
        t0 = time.perf_counter()
        out = f()
        sync()
        total = time.perf_counter() - t0
        peak.stop = True
        peak.join()
        # (the Fock derivatives of the two spins have different shapes)
        for k, x in enumerate(out if isinstance(out, tuple) else (out,)):
            results[f'{name}_{int(response)}_{k}'] = cupy.asnumpy(x)
        out = x = None
        top = {k: v for k, v in T.items() if ' > ' not in k}
        print(f'  {name}, grid_response {response}: {total:.2f} s, timed parts {sum(top.values()):.2f} s, '
              f'peak in use {(peak.peak - (total0 - free0)) / 2**20:.0f} MiB')
        for k, v in sorted(top.items(), key=lambda kv: -kv[1])[:18]:
            print(f'    {v:7.2f} s {100 * v / total:5.1f}%  {k} ({N[k]} calls)')
            inner = {kk: vv for kk, vv in T.items() if kk.startswith(k + ' > ')}
            if inner:
                for kk, vv in sorted(inner.items(), key=lambda kv: -kv[1])[:12]:
                    print(f'        {vv:7.2f} s  {kk[len(k) + 3:]} ({N[kk]} calls)')
                print(f'        {v - sum(inner.values()):7.2f} s  rest')
        sys.stdout.flush()

if args.old:
    # the same terms with another version's density derivatives, on the same orbitals
    import importlib.util
    name = 'old_uks_hess' if args.spin else 'old_rks_hess'
    spec = importlib.util.spec_from_file_location(name, os.path.join(args.old, name + '.py'))
    old_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_mod)
    new_drho = mod.get_drho_dA_sparse
    mod.get_drho_dA_sparse = lambda *a, ao=None, **kw: old_mod.get_drho_dA_sparse(*a, **kw)
    hobj.grid_response = True
    for name, f in (('deriv2', deriv2), ('deriv1', deriv1)):
        key = f'{name}_1_0'
        if key not in results:
            continue
        out = f()
        for k, x in enumerate(out if isinstance(out, tuple) else (out,)):
            x = cupy.asnumpy(x)
            print(f'  {name}_1_{k}: max |difference| with the get_drho_dA_sparse of {args.old} '
                  f'{abs(x - results[f"{name}_1_{k}"]).max():.3e} (largest element {abs(x).max():.3e})')
        out = x = None
    mod.get_drho_dA_sparse = new_drho
if args.ao_pairs and 'deriv2_1_0' in results:
    # the same second derivatives with the matrices of AO pairs, on the same orbitals
    with_orbitals = mod.contract_d2rho_dAdB_sparse
    mod.contract_d2rho_dAdB_sparse = lambda *a, occ_coeff_masked=None, **kw: with_orbitals(*a, **kw)
    hobj.grid_response = True
    deriv2()
    sync()
    t0 = time.perf_counter()
    x = cupy.asnumpy(deriv2())
    sync()
    print(f'  deriv2 with the matrices of AO pairs: {time.perf_counter() - t0:.2f} s (timers on); max |difference| '
          f'{abs(x - results["deriv2_1_0"]).max():.3e} (largest element {abs(x).max():.3e})')
    mod.contract_d2rho_dAdB_sparse = with_orbitals
if args.save:
    numpy.savez(args.save + '.npz', **results)
if args.compare:
    ref = numpy.load(args.compare + '.npz')
    for key, value in results.items():
        if key in ref:
            print(f'  {key}: max |difference| from {args.compare} {abs(value - ref[key]).max():.3e} '
                  f'(largest element {abs(ref[key]).max():.3e})')
