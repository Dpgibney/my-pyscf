'''The CPHF at tight residual tolerances with the VV10 pair sums in single and in double precision: cycles, trial
vectors, the final residual, and the Hessians' difference.'''
import re, sys, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess

out = sys.argv[1]
for name, atom, spin in (('H2O2', 'O 0 0.7375 -0.0528; O 0 -0.7375 -0.1528; H 0.8190 0.8170 0.4220; H -0.8190 -0.8170 1.4220', 0),
                         ('OH', 'O 0 0 0; H 0 0.2 0.95', 1)):
    mol = gto.M(atom=atom, basis='def2-tzvpd', spin=spin, verbose=4, output=out)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (75, 302)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-12
    mf.kernel()
    for tol in (1e-4, 1e-8, 1e-10, 1e-12):
        res = {}
        for single in (False, True):
            mol.stdout.flush()
            n0 = len(open(out).read())
            hobj = mf.Hessian().set(grid_response=True, cphf_residual_tol=tol)
            t = time.perf_counter()
            with lib.temporary_env(rks_hess, VV10_SINGLE_PRECISION=single):
                h = hobj.kernel()
            t = time.perf_counter() - t
            mol.stdout.flush()
            m = re.findall(r'CPHF: (\d+) cycles, (\d+) trial vectors, max residual ([-+.\de]+)', open(out).read()[n0:])
            res[single] = (h, m, t)
        (h0, m0, t0), (h1, m1, t1) = res[False], res[True]
        print(f'{name} tol {tol:g}: double {m0} {t0:.1f} s, single {m1} {t1:.1f} s, max |dH| {abs(h1 - h0).max():.2e}',
              flush=True)
