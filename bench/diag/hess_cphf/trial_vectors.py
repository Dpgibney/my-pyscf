'''trial_vectors.py [--mol phenoxyl,...] [--tol 1e-4,1e-6,1e-8] [--atoms all,8,4,1]: how many trial vectors per
perturbation the residual CPHF solver takes for the equations of so many atoms together, on small molecules
(wB97X/def2-SVPD, coarse grids): the number hessian.rhf._cphf_memory takes as 1 - log10(tol).'''
import argparse
import io
import re
from pyscf import gto, dft, lib
MOLS = {
    'water dimer': ('O 0 0 0; H 0 .76 .59; H 0 -.76 .59; O 0 0 -2.9; H 0 .3 -3.8; H 0 .5 -2.2', 0, 0),
    'acetate': ('C 0 0 0; C 1.53 0 0; O 2.15 1.1 0; O 2.15 -1.1 0; H -.4 1.02 0; H -.4 -.5 .9; H -.4 -.5 -.9', -1, 0),
    'phenoxyl': ('C 0 1.24 0; C 0 -1.24 0; C 1.38 1.23 0; C 1.38 -1.23 0; C 2.08 0 0; C -.75 0 0; O -2.0 0 0; '
                 'H -.55 2.17 0; H -.55 -2.17 0; H 1.92 2.17 0; H 1.92 -2.17 0; H 3.17 0 0', 0, 1)}
p = argparse.ArgumentParser()
p.add_argument('--mol', default=','.join(MOLS)); p.add_argument('--tol', default='1e-4,1e-6,1e-8')
p.add_argument('--atoms', default='all,8,4,1')
a = p.parse_args()
for name in a.mol.split(','):
    atom, charge, spin = MOLS[name]
    mol = gto.M(atom=atom, basis='def2-svpd', charge=charge, spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97x')
    mf.grids.level = 1
    mf.conv_tol = 1e-10
    mf.kernel()
    h1 = mf.Hessian().make_h1(mf.mo_coeff, mf.mo_occ)
    for tol in (float(x) for x in a.tol.split(',')):
        for n in a.atoms.split(','):
            n = mol.natm if n == 'all' else int(n)
            if n > mol.natm:
                continue
            hobj = mf.Hessian()
            hobj.cphf_residual_tol = tol
            out = io.StringIO()
            hobj.solve_mo1(mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1, atmlst=list(range(n)),
                           verbose=lib.logger.Logger(out, 4))
            for cycles, nvec in re.findall(r'CPHF: (\d+) cycles\D+(\d+)', out.getvalue()):
                print(f'{name}, {mol.nao} AOs, tol {tol:.0e}, {n} atoms: {cycles} cycles, {nvec} vectors, '
                      f'{int(nvec) / (3 * n):.2f} per perturbation', flush=True)
