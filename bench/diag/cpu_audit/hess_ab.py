'''The Hessian at the examples' settings (wB97M-V/def2-TZVPD, SMD, two-level SCF, grid response, response grids 2/1,
seminumerical exchange response with RI-J) with the VV10 pair sums in double and in single precision
(hessian.rks.VV10_SINGLE_PRECISION), from one SCF in one process: the differences of the Hessians and of the
frequencies, and the wall times.
Usage: hess_ab.py XYZ|NAME [--spin N] [--solvent water|none] [--order 0,1] [--out DIR] [--basis def2-tzvpd]'''
import argparse, os, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess, thermo
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--solvent', default='water')
p.add_argument('--xc', default='wb97m-v'); p.add_argument('--order', default='0,1'); p.add_argument('--out', default='.')
a = p.parse_args()
atom = getattr(molecules, a.mol.upper(), None) or a.mol
os.makedirs(a.out, exist_ok=True)
mol = gto.M(atom=atom, basis=a.basis, charge=a.charge, spin=a.spin, verbose=4, output=os.path.join(a.out, 'pyscf.out'))
mf = (dft.UKS if a.spin else dft.RKS)(mol, xc=a.xc)
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
mf.small_rho_cutoff = 1e-7
if a.solvent != 'none':
    mf = mf.SMD()
    mf.with_solvent.solvent = a.solvent
mf.two_level = True
mf.set_second_grids(2)
mf.set_second_nlcgrids(1)
t = time.perf_counter()
mf.kernel()
print(f'{mol.natm} atoms, {mol.nao} AOs, {"UKS" if a.spin else "RKS"} {a.xc}/{a.basis}, solvent {a.solvent}, '
      f'{lib.num_threads()} threads; SCF {time.perf_counter() - t:.1f} s, E = {mf.e_tot:.10f}, converged {mf.converged}',
      flush=True)
res = {}
for single in [int(x) for x in a.order.split(',')]:
    hobj = mf.Hessian()
    hobj.grid_response = True
    hobj.sgx_response = True
    hobj.sgx_response_auxbasis = 'aug_etb'
    t = time.perf_counter()
    with lib.temporary_env(rks_hess, VV10_SINGLE_PRECISION=bool(single)):
        h = hobj.kernel()
    t = time.perf_counter() - t
    w = thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']
    numpy.save(os.path.join(a.out, f'hessian_single{single}.npy'), h)
    print(f'VV10 pair sums in {"single" if single else "double"} precision: Hessian {t:.1f} s; lowest frequencies '
          + ' '.join(f'{x:.2f}' for x in w[:6]), flush=True)
    if res:
        h0, w0 = next(iter(res.values()))
        print(f'    against the first: max |dH| {abs(h - h0).max():.2e} Eh/Bohr^2 (max |H| {abs(h0).max():.3f}), '
              f'max |d freq| {abs(w - w0).max():.2e} cm-1 (of {w.size} modes)', flush=True)
    res[single] = (h, w)
