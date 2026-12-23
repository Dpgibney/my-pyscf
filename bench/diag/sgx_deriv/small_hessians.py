'''Hessians of small molecules (def2-TZVPD, grids (99,590), grid response, tight SCF) with the fixed-orbital J and K
derivative terms exact and by HessianBase.sgx_deriv from one SCF: the differences of the Hessians and frequencies.
Usage: small_hessians.py formamide|ch3o|water2 [XC] [LEVELS] [AUX,...]
  XC: wb97x; LEVELS: 2 (e.g. 1,2,3); AUX: exact,aug_etb (the Coulomb terms: exact, or RI-J in that fitting basis)'''
import sys, time
from pyscf import gto, dft, lib
from pyscf.hessian import thermo
name = sys.argv[1]
xc = sys.argv[2] if len(sys.argv) > 2 else 'wb97x'
levels = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '2').split(',')]
auxs = (sys.argv[4] if len(sys.argv) > 4 else 'exact,aug_etb').split(',')
MOLS = {
    'formamide': ('C 0.000 0.000 0.000; O 1.220 0.000 0.000; N -0.700 1.150 0.000; H -0.550 -0.950 0.000; '
                  'H -0.200 2.020 0.000; H -1.700 1.150 0.050', 0),
    'ch3o': ('C 0.000 0.000 0.000; O 1.370 0.000 0.000; H -0.400 1.020 0.000; H -0.380 -0.520 0.890; '
             'H -0.380 -0.520 -0.890', 1),
    'water2': ('O -1.551007 -0.114520 0.000000; H -1.934259 0.762503 0.000000; H -0.599677 0.040712 0.000000; '
               'O 1.350625 0.111469 0.000000; H 1.680398 -0.373741 -0.758561; H 1.680398 -0.373741 0.758561', 0),
}
atom, spin = MOLS[name]
mol = gto.M(atom=atom, basis='def2-tzvpd', spin=spin, verbose=0)
mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
mf.grids.atom_grid = (99, 590)
mf.conv_tol = 1e-11
if mf.do_nlc():
    mf.nlcgrids.atom_grid = (50, 194)
mf.kernel()
print(f'{name}: {mol.natm} atoms, {mol.nao} AOs, {xc}/def2-tzvpd, {lib.num_threads()} threads, converged {mf.converged}')

def freqs(h):
    return thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']

def run(**kw):
    hobj = mf.Hessian()
    hobj.grid_response = True
    for k, v in kw.items():
        setattr(hobj, k, v)
    t = time.perf_counter()
    h = hobj.kernel()
    return h, time.perf_counter() - t

h0, t0 = run()
f0 = freqs(h0)
print(f'exact: {t0:.1f} s; frequencies ' + ' '.join(f'{x:.1f}' for x in f0))
for level in levels:
    for aux in auxs:
        h, t = run(sgx_deriv=True, sgx_deriv_level=level, sgx_deriv_auxbasis=None if aux == 'exact' else aux)
        f = freqs(h)
        print(f'sgx_deriv level {level}, J {aux}: {t:.1f} s; max |dH| {abs(h - h0).max():.2e}; '
              f'max |d freq| {abs(f - f0).max():.3f} cm-1; asymmetry {abs(h - h.transpose(1,0,3,2)).max():.1e}', flush=True)
