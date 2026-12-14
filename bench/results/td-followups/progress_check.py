# bench/diag/wb97mv/run.sh 6 6000 progress_check.py
# The progress lines of the S kernel (VXC_vv10nlc_hessian_eval_f_t_source and its counter) on caffeine's default
# VV10 grid, forced with PROGRESS_AFTER = 0; the density of the initial guess (the counter does not depend on it)
import sys
import time
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
from pyscf.grad import tdrks
sys.path.insert(0, '/home/danny/Chemistry/my-pyscf/bench')
from molecules import CAFFEINE  # noqa: E402
mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.stdout = sys.stdout
mf.verbose = 4
mf.nlcgrids.build()
dm0 = mf.get_init_guess()
vv = rks_hess._vv10_hess_data(mf, mol, dm0, 6000)
lib.logger.PROGRESS_AFTER = 0.
t0 = time.perf_counter()
S = tdrks._vv10_f_t_source(vv, vv.rho * .01, vv.rho * 0 + 1e-3)
print(f'S kernel: {vv.ngrids} points, {time.perf_counter() - t0:.1f} s ({lib.num_threads()} threads)', flush=True)
