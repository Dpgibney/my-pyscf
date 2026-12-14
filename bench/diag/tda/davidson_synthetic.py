"""_lr_eig.eigh on random symmetric, diagonally dominant matrices (diagonal in [0.2, 2], n 300 and 1000, three
sizes of the off-diagonal noise, 5 roots from unit vectors) with block 20 and block = nstates, at residual
tolerances 1e-5, 1e-7 and 1e-9: the calls, the vectors, convergence and the error of the eigenvalues. It shows
the stall of block = nstates at tight tolerances that the TDA and TDDFT of molecules show (davidson_block.py)
with numpy alone.

    bench/diag/wb97mv/run.sh 1 1000 bench/diag/tda/davidson_synthetic.py
"""
import sys
import numpy as np
from pyscf.tdscf import _lr_eig
from pyscf.lib import logger

def run(n, nroots, tol, si, seed, coupling):
    rng = np.random.default_rng(seed)
    d = np.sort(rng.uniform(0.2, 2.0, n))
    a = rng.standard_normal((n, n)) * coupling
    a = (a + a.T) / 2 + np.diag(d)
    ncall = [0, 0]
    def aop(x):
        ncall[0] += 1
        ncall[1] += len(x)
        return np.asarray(x) @ a
    def precond(x, e):
        dd = d - e
        dd[abs(dd) < 1e-8] = 1e-8
        return x / dd
    def pick(w, v, nroots, envs):
        idx = np.argsort(w)
        return w[idx], v[:, idx], idx
    x0 = np.zeros((nroots, n))
    x0[np.arange(nroots), np.arange(nroots)] = 1
    _lr_eig.MAX_SPACE_INC = si
    conv, e, x = _lr_eig.eigh(aop, x0, precond, tol_residual=tol, nroots=nroots, pick=pick,
                              max_cycle=200, verbose=logger.Logger(sys.stdout, 0))
    ref = np.linalg.eigvalsh(a)[:nroots]
    return all(conv), ncall, abs(e - ref).max()

for n in (300, 1000):
    for coupling in (0.002, 0.01, 0.03):
        for tol in (1e-5, 1e-7, 1e-9):
            r20 = run(n, 5, tol, 20, 1, coupling)
            rn = run(n, 5, tol, None, 1, coupling)
            print(f'n {n} coupling {coupling} tol {tol:g}: block 20 conv {r20[0]} calls/vectors {r20[1]} err {r20[2]:.1e} | '
                  f'block 5 conv {rn[0]} calls/vectors {rn[1]} err {rn[2]:.1e}', flush=True)
