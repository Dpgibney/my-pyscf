'''PySCF: the f_t calls of a TDA gradient: caffeine wB97M-V/def2-SVP, VV10 grids (50,194), TDA 3 states, the
gradient of state 1 (without grid_response); every _VV10HessData.f_t and f_t_one call logged (densities, time).
f_t of one density goes to the kernel of one density (VXC_vv10nlc_hessian_eval_f_t_one) since this change; the
Z-vector's VV10 response calls f_t once per Krylov cycle.

    bench/diag/wb97mv/run.sh 6 8000 td_f_t_calls.py
'''
import time
from collections import Counter
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
from molecules import CAFFEINE

CALLS = []


def logged(fn, label):
    def wrapper(vv, rho_t, gamma_t, *a, **k):
        t0 = time.perf_counter()
        out = fn(vv, rho_t, gamma_t, *a, **k)
        n = 1 if rho_t.ndim == 1 else rho_t.shape[0]
        CALLS.append((label, n, time.perf_counter() - t0))
        return out
    return wrapper


rks_hess._VV10HessData.f_t = logged(rks_hess._VV10HessData.f_t, 'f_t')
rks_hess._VV10HessData.f_t_one = logged(rks_hess._VV10HessData.f_t_one, 'f_t_one')
print('threads', lib.num_threads(), flush=True)
mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.nlcgrids.atom_grid = (50, 194)
mf.conv_tol = 1e-10
t0 = time.perf_counter()
mf.kernel()
print(f'SCF {time.perf_counter() - t0:.1f} s, E {mf.e_tot:.10f}; VV10 grid {mf.nlcgrids.weights.size} points',
      flush=True)
td = mf.TDA()
td.nstates = 3
t0 = time.perf_counter()
td.kernel()
print(f'TDA {time.perf_counter() - t0:.1f} s, excitation energies (eV) '
      + ' '.join(f'{e * 27.211386:.6f}' for e in td.e), flush=True)
CALLS.clear()
g = td.Gradients()
g.cphf_max_cycle = 100
t0 = time.perf_counter()
de = g.kernel(state=1)
tg = time.perf_counter() - t0
print(f'gradient of state 1: {tg:.1f} s, max |g| {abs(de).max():.6e}', flush=True)
for label, n, t in CALLS:
    print(f'    {label:8s} {n:3d} densities {t:6.2f} s', flush=True)
by = Counter((label, n) for label, n, t in CALLS)
for (label, n), c in sorted(by.items()):
    tt = sum(t for l2, n2, t in CALLS if (l2, n2) == (label, n))
    print(f'{label} of {n} densities: {c} calls, {tt:.1f} s', flush=True)
print(f'all f_t calls of the gradient: {sum(t for l, n, t in CALLS):.1f} s of {tg:.1f} s', flush=True)
