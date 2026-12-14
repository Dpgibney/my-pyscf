"""Per-trial-vector cost of the TDA's XC response on the AO-matrix path (nr_rks_fxc_st, what a solvated TDA ran
while TDSCFWithSolvent.gen_response dropped vind_lowrank) against the factored path (_FusedXC.rks_fxc_mo, what
the gas-phase TDA runs), and of the SMD response (_B_dot_x, non-equilibrium eps), caffeine/def2-TZVPD wB97M-V,
grids (99,590), from the gas-phase SCF in the chkfile (tda_audit.py caffeine --chk CHK writes it).

    bench/diag/wb97mv/run.sh 6 12000 bench/diag/tda/xc_path_bench.py CHK [N ...]
"""
import sys
import time

import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.dft import numint
from pyscf.lib import chkfile

print('pyscf from', pyscf.__file__, flush=True)
from molecules import CAFFEINE  # noqa: E402  (bench/ is on the path of run.sh)

chk = sys.argv[1]
ns = [int(x) for x in sys.argv[2:]] or [5, 20]
mol = gto.M(atom=CAFFEINE, basis='def2-tzvpd', verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
d = chkfile.load(chk, 'scf')
mf.mo_coeff, mf.mo_occ, mf.mo_energy = d['mo_coeff'], d['mo_occ'], d['mo_energy']
mf.grids.build(with_non0tab=True)
print(f'nao {mol.nao} nmo {mf.mo_coeff.shape[1]} ngrids {mf.grids.weights.size}', flush=True)
ni = mf._numint
orbo = mf.mo_coeff[:, mf.mo_occ == 2]
orbv = mf.mo_coeff[:, mf.mo_occ == 0]
nocc, nvir = orbo.shape[1], orbv.shape[1]
max_memory = 8000

t0 = time.perf_counter()
rho0, vxc, fxc = ni.cache_xc_kernel(mol, mf.grids, mf.xc, mf.mo_coeff, mf.mo_occ, 1)
fxc *= .5
print(f'kernel {time.perf_counter()-t0:.1f} s', flush=True)
fused = numint._fused_xc_mo(ni, mol, mf.grids, 'MGGA', max_memory)
fxc_mo = fxc[0, :, 0] + fxc[0, :, 1]

from pyscf.solvent import smd  # noqa: E402
sol = smd.SMD(mol)
sol.solvent = 'water'
sol.eps = sol.get_eps_optical()
sol.build()
print(f'SMD surface points {sol.surface["grid_coords"].shape[0]}', flush=True)

rng = np.random.default_rng(7)
for n in ns:
    zs = rng.standard_normal((n, nocc, nvir))
    zs /= np.linalg.norm(zs.reshape(n, -1), axis=1)[:, None, None]
    dms = lib.einsum('xov,pv,qo->xpq', zs, orbv, orbo * 2)
    a = lib.einsum('xov,pv->xpo', zs, orbv)
    print(f'n = {n}: lowrank_cheaper {fused.lowrank_cheaper("MGGA", nocc, nocc, n)}', flush=True)
    t0 = time.perf_counter()
    v = ni.nr_rks_fxc_st(mol, mf.grids, mf.xc, None, dms, 0, True, rho0, vxc, fxc, max_memory=max_memory)
    t_dm = time.perf_counter() - t0
    w_dm = lib.einsum('xpq,qo,pv->xvo', v, orbo, orbv)
    v = None
    t0 = time.perf_counter()
    w = np.zeros((n, nvir, nocc))
    fused.rks_fxc_mo(ni, 'MGGA', fxc_mo, a, orbo, orbv, orbo, w)
    t_lr = time.perf_counter() - t0
    t0 = time.perf_counter()
    sol._B_dot_x(dms)
    t_sol = time.perf_counter() - t0
    print(f'  XC, AO matrices {t_dm:7.1f} s ({t_dm/n:.2f} s each) | factored {t_lr:7.1f} s ({t_lr/n:.2f} s each)'
          f' | max |diff| {abs(w - w_dm).max():.1e} | SMD B.x {t_sol:.2f} s ({t_sol/n:.3f} s each)', flush=True)
