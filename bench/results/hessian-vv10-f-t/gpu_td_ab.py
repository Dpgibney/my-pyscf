'''GPU4PySCF: the TDA gradient with the Z-vector's VV10 response of one trial density through the kernel of one
density (hessian.rks.nr_rks_fnlc_mo -> grad.tdrks._vv10_f_t_one(with_s=False), each pair once) and through the
kernel of several (VXC_vv10nlc_hess_eval_f_t, a pass of which serves up to 36 densities: before the change), in
one process: caffeine wB97M-V/def2-SVP, VV10 grids given (default (50,194)), TDA 3 states, the gradient of state 1
(without grid_response); each response kernel call timed (the stream synchronized around it).

    python gpu_td_ab.py [50,194|default]
'''
import sys, time
import cupy as cp
import gpu4pyscf
from pyscf import gto
from gpu4pyscf import dft
from gpu4pyscf.grad import tdrks
sys.path.insert(0, '/home/' + __import__('getpass').getuser() + '/Chemistry/my-pyscf/bench')
from molecules import CAFFEINE

nlcgrids = sys.argv[1] if len(sys.argv) > 1 else '50,194'
print('gpu4pyscf from', gpu4pyscf.__file__.replace(__import__('os').path.expanduser('~'), '~'), flush=True)
mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.conv_tol = 1e-10
if nlcgrids != 'default':
    mf.nlcgrids.atom_grid = tuple(int(n) for n in nlcgrids.split(','))
t0 = time.perf_counter()
mf.kernel()
print(f'SCF {time.perf_counter() - t0:.1f} s, E {mf.e_tot:.10f}; grids {mf.grids.weights.size}, VV10 grids '
      f'{mf.nlcgrids.weights.size}', flush=True)
td = mf.TDA()
td.nstates = 3
td.kernel()
print('TDA excitation energies (eV) ' + ' '.join(f'{float(e) * 27.211386:.6f}' for e in td.e), flush=True)

f_t_one = tdrks._vv10_f_t_one
CALLS = []


def now(gs, rho_t, gamma_t, with_s=True):
    if with_s:
        return f_t_one(gs, rho_t, gamma_t)
    cp.cuda.get_current_stream().synchronize()
    t0 = time.perf_counter()
    out = f_t_one(gs, rho_t, gamma_t, with_s=False)
    cp.cuda.get_current_stream().synchronize()
    CALLS.append(time.perf_counter() - t0)
    return out


def before(gs, rho_t, gamma_t, with_s=True):
    if with_s:
        return f_t_one(gs, rho_t, gamma_t)
    cp.cuda.get_current_stream().synchronize()
    t0 = time.perf_counter()
    f_rho_t, f_gamma_t = tdrks._vv10_f_t(gs, rho_t, gamma_t)
    cp.cuda.get_current_stream().synchronize()
    CALLS.append(time.perf_counter() - t0)
    return f_rho_t[0], f_gamma_t[0]


grads = {}
for label, fn in (('the kernel of one density', now), ('the kernel of several (before)', before)):
    CALLS.clear()
    tdrks._vv10_f_t_one = fn
    g = td.nuc_grad_method()
    g.cphf_max_cycle = 100
    cp.cuda.get_current_stream().synchronize()
    t0 = time.perf_counter()
    grads[label] = de = g.kernel(state=1)
    cp.cuda.get_current_stream().synchronize()
    tg = time.perf_counter() - t0
    print(f'gradient of state 1, the response of one density through {label}: {tg:.1f} s; {len(CALLS)} such '
          f'calls, {sum(CALLS):.1f} s ({min(CALLS) if CALLS else 0:.2f} to {max(CALLS) if CALLS else 0:.2f} s each)',
          flush=True)
tdrks._vv10_f_t_one = f_t_one
a, b = grads.values()
print(f'max |difference| of the gradients {float(abs(a - b).max()):.2e} Eh/Bohr (largest element '
      f'{float(abs(a).max()):.4f})', flush=True)
