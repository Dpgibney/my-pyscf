# bench/diag/wb97mv/run.sh 6 6000 cpu_props_check.py
# The new CPU kernels (VXC_vv10nlc_hessian_eval_f_t_one, VXC_vv10nlc_hessian_eval_pair_motion), caffeine def2-SVP,
# the density of the initial guess and a trial density made up from it:
# 1. their progress lines on the default VV10 grid, forced with PROGRESS_AFTER = 0 (the counter does not depend on
#    the density);
# 2. the same sums for any number of threads: the results at 1, 2, 3 and 6 threads bitwise equal (VV10 grid
#    (26,110))
import sys
import time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
sys.path.insert(0, '/home/danny/Chemistry/my-pyscf/bench')
from molecules import CAFFEINE  # noqa: E402
mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0)

def record(atom_grid=None, verbose=0):
    mf = dft.RKS(mol, xc='wb97m-v')
    if atom_grid:
        mf.nlcgrids.atom_grid = atom_grid
    mf.stdout = sys.stdout
    mf.verbose = verbose
    mf.nlcgrids.build()
    return rks_hess._vv10_hess_data(mf, mol, mf.get_init_guess(), 6000)

def run(vv):
    s = numpy.sin(vv.coords.sum(axis=1) * 3)
    rho_t = vv.rho * s
    gamma_t = vv.rho * numpy.cos(vv.coords[:, 0] * 2) * 1e-2
    out = list(vv.f_t_one(rho_t, gamma_t))
    out.append(vv.pair_motion(mol.natm, .5 + s, vv.dkappa_drho * rho_t,
                              vv.domega_drho * rho_t + vv.domega_dgamma * gamma_t))
    return out

nthreads = lib.num_threads()
vv = record(verbose=4)
lib.logger.PROGRESS_AFTER = 0.
t0 = time.perf_counter()
run(vv)
print(f'f_t of one density and the pair motion: {vv.ngrids} points, {time.perf_counter() - t0:.1f} s '
      f'({nthreads} threads)', flush=True)
lib.logger.PROGRESS_AFTER = 30.

vv = record(atom_grid=(26, 110))
ref = run(vv)
for n in (1, 2, 3):
    lib.num_threads(n)
    res = run(vv)
    same = [numpy.array_equal(x, y) for x, y in zip(res, ref)]
    print(f'{vv.ngrids} points, {n} threads against {nthreads}: f_rho_t, f_gamma_t, S, pair motion bitwise equal: '
          f'{same}', flush=True)
lib.num_threads(nthreads)
