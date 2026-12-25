#!/usr/bin/env python
"""Do the derivatives of a functional with a scaled VV10 term (0.5*wb97x-v) match differences of what the SCF
minimizes? Water and its cation, 6-31G, small grids that move with the atoms (grid_response in every derivative).

  gradient    d E/d(O z) against central differences of the SCF energy
  Hessian     the row of O z against central differences of the gradient (the gradient of the same tree: right only
              if the gradient is)
  TDA         the gradient of the first excited state against differences of its total energy

usage: PYTHONPATH=<a pyscf tree> python derivatives_check.py [--save FILE]
--save: energies and derivatives of wB97M-V (factor 1) and of the scaled functional, for a comparison of two trees
"""
import sys
import numpy
import pyscf
from pyscf import gto, dft
import pyscf.hessian, pyscf.tdscf

X0 = numpy.array([[0, 0, .12], [0, 1.43, -.98], [.1, -1.50, -.90]])

def run(xc, charge, x):
    mol = gto.M(atom=[('O', x[0]), ('H', x[1]), ('H', x[2])], unit='B', basis='6-31g', charge=charge, spin=charge,
                verbose=0)
    mf = dft.KS(mol, xc=xc)
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = (20, 50)
    mf.small_rho_cutoff = 0  # the same points at each geometry
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 100
    mf.kernel()
    assert mf.converged
    return mf

def shifted(s):
    x = X0.copy()
    x[0,2] += s
    return x

def gradient(mf):
    return mf.nuc_grad_method().set(grid_response=True).kernel()

def hessian(mf):
    return mf.Hessian().set(grid_response=True, cphf_residual_tol=1e-9).kernel()

def tda(mf):
    td = mf.TDA().set(nstates=3, conv_tol=1e-10)
    td.kernel()
    return mf.e_tot + td.e[0], td

def main():
    print('tree:', pyscf.__file__.split('/')[-3])
    h = 1e-3
    print('%-12s %-8s %6s | %-10s %-10s %-10s   (analytic minus differences; Eh/Bohr, Eh/Bohr^2)'
          % ('functional', 'system', 'factor', 'gradient', 'Hessian', 'TDA grad.'))
    for xc in ('wb97m-v', 'wb97x-v', '0.5*wb97x-v', '0.5*wb97m-v'):
        for charge, name in ((0, 'H2O'), (1, 'H2O+')):
            mf = run(xc, charge, X0)
            two = [run(xc, charge, shifted(s)) for s in (h, -h)]
            g = gradient(mf)
            dg = g[0,2] - (two[0].e_tot - two[1].e_tot) / (2*h)
            dh = abs(hessian(mf)[0,:,2] - (gradient(two[0]) - gradient(two[1])) / (2*h)).max()
            e = [tda(m)[0] for m in two]
            gt = tda(mf)[1].nuc_grad_method().set(grid_response=True).kernel(state=1)
            dt = gt[0,2] - (e[0] - e[1]) / (2*h)
            print('%-12s %-8s %6s | %10.1e %10.1e %10.1e' % (xc, name, mf._numint.nlc_coeff(xc)[0][1], dg, dh, dt),
                  flush=True)
    if '--save' in sys.argv:
        out = {}
        for xc in ('wb97m-v', '0.5*wb97x-v'):
            for charge in (0, 1):
                mf = run(xc, charge, X0)
                for key, val in (('e', mf.e_tot), ('g', gradient(mf)), ('h', hessian(mf)),
                                 ('h_fixed_grids', mf.Hessian().kernel()),
                                 ('td', tda(mf)[1].nuc_grad_method().set(grid_response=True).kernel(state=1))):
                    out['%s %d %s' % (xc, charge, key)] = val
        numpy.savez(sys.argv[sys.argv.index('--save') + 1], **out)

if __name__ == '__main__':
    main()
