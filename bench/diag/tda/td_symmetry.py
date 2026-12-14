"""Is the UKS (and RKS) TDA operator symmetric as computed? x_i . A x_j against x_j . A x_i for 8 random
orthonormal trial vectors (formaldehyde and its cation, def2-SVP; wB97M-V, B3LYP, HF, PBE, wB97X-V).

    bench/diag/wb97mv/run.sh 6 4000 bench/diag/tda/td_symmetry.py
"""
import numpy as np
from pyscf import gto, dft, lib
mol0 = dict(atom='C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588', basis='def2-svp', verbose=0)
rng = np.random.default_rng(7)
for spin, xc in ((1, 'wb97m-v'), (1, 'b3lyp'), (1, 'hf'), (0, 'wb97m-v'), (1, 'pbe'), (1, 'wb97x-v')):
    mol = gto.M(charge=spin, spin=spin, **mol0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    if xc != 'hf':
        mf.grids.atom_grid = (99, 590)
        mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-10
    mf.kernel()
    td = mf.TDA()
    vind, hdiag = td.gen_vind()
    n = hdiag.size
    x = np.linalg.qr(rng.standard_normal((n, 8)))[0].T
    ax = vind(x)
    m = x @ ax.T
    asym = abs(m - m.T).max()
    print(f'{"UKS" if spin else "RKS"} {xc:8s} n {n:5d}: max |x_i.Ax_j - x_j.Ax_i| {asym:.2e}, '
          f'max |x_i.Ax_j| {abs(m).max():.2e}, diag {np.diag(m).min():.3f}..{np.diag(m).max():.3f}', flush=True)
