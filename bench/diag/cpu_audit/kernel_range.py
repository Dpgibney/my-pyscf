'''The size of the VV10 pair-kernel elements that the single-precision products round (M_rr, M_rg, M_gr, M_gg of
VXC_vv10nlc_hessian_eval_f_t), for the radical's VV10 data on the full VV10 grid: the rows of the points with the
largest factors against all points.'''
import sys
import numpy
from pyscf import gto, dft
from pyscf.hessian import rks as rks_hess

mol = gto.M(atom='bench/results/prune/meophenoxyl_opt.xyz', basis='def2-tzvpd', spin=1, verbose=0)
mf = dft.UKS(mol, xc='wb97m-v')
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
mf.small_rho_cutoff = 1e-7
z = numpy.load(sys.argv[1])
mf.mo_coeff, mf.mo_occ, mf.mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
dm = mf.make_rdm1()
mf.initialize_grids(mol, dm)
vv = rks_hess._vv10_hess_data(mf, mol, dm[0] + dm[1], 4000)
n = vv.ngrids
p, q, u = vv.rho * vv.domega_drho, vv.rho * vv.dkappa_drho, vv.rho * vv.domega_dgamma
print(f'{n} points, rho {vv.rho.min():.1e} to {vv.rho.max():.1e}; omega {vv.omega.min():.1e} to {vv.omega.max():.1e}, '
      f'kappa {vv.kappa.min():.2f} to {vv.kappa.max():.2f}; max |rho domega/drho| {abs(p).max():.1e}, '
      f'|rho dkappa/drho| {abs(q).max():.1e}, |rho domega/dgamma| {abs(u).max():.1e}; max weight {vv.weights.max():.1e}')
rows = numpy.unique(numpy.hstack([numpy.argsort(-abs(x))[:400] for x in (p, u, 1/vv.kappa, 1/vv.omega)]
                                 + [numpy.random.default_rng(1).choice(n, 400, replace=False)]))
big = {k: 0. for k in ('M_rr', 'M_rg', 'M_gr', 'M_gg')}
small = dict(big)
for i0 in range(0, rows.size, 100):
    i = rows[i0:i0+100]
    r2 = ((vv.coords[i,None,:] - vv.coords[None,:,:])**2).sum(axis=2)
    gi = r2 * vv.omega[i,None] + vv.kappa[i,None]
    gj = r2 * vv.omega[None,:] + vv.kappa[None,:]
    gt = gi + gj
    d = 1 / (gi * gj * gt)
    h1 = d * (1/gj + 1/gt)
    h2 = d * (1/gi + 1/gt)
    e = d * (2/gt**2 + 2/(gi*gj))
    si = r2 * p[i,None] + q[i,None]
    sj = r2 * p[None,:] + q[None,:]
    ti = r2 * u[i,None]
    tj = r2 * u[None,:]
    for k, m in (('M_rr', si * (sj*e - h2) - sj*h1 + d), ('M_rg', tj * (si*e - h1)), ('M_gr', ti * (sj*e - h2)),
                 ('M_gg', ti * tj * e)):
        big[k] = max(big[k], abs(m).max())
print(f'{rows.size} rows against all points: largest |element| ' + ', '.join(f'{k} {v:.1e}' for k, v in big.items()))
