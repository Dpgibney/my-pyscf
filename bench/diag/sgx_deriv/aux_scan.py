'''The RI-J derivative terms alone (HessianBase.sgx_deriv_auxbasis with a pure functional, so no exchange terms):
the error of the Hessian and of the frequencies against the exact Coulomb terms, by fitting basis. PBE/def2-TZVPD,
grids (99,590), grid response.
Usage: aux_scan.py formamide|water2|pclh2'''
import sys, time
from pyscf import gto, dft, df
from pyscf.hessian import thermo
name = sys.argv[1]
MOLS = {
    'formamide': 'C 0.000 0.000 0.000; O 1.220 0.000 0.000; N -0.700 1.150 0.000; H -0.550 -0.950 0.000; H -0.200 2.020 0.000; H -1.700 1.150 0.050',
    'water2': 'O -1.551007 -0.114520 0.000000; H -1.934259 0.762503 0.000000; H -0.599677 0.040712 0.000000; O 1.350625 0.111469 0.000000; H 1.680398 -0.373741 -0.758561; H 1.680398 -0.373741 0.758561',
    'pclh2': 'P 0 0 0.1; Cl 2.05 0 -0.2; H -0.6 1.2 -0.5; H -0.6 -1.2 -0.5',
}
mol = gto.M(atom=MOLS[name], basis='def2-tzvpd', verbose=0)
mf = dft.RKS(mol, xc='pbe')
mf.grids.atom_grid = (99, 590)
mf.conv_tol = 1e-11
mf.kernel()

def freqs(h):
    return thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']

def run(aux):
    hobj = mf.Hessian()
    hobj.grid_response = True
    if aux is not None:
        hobj.sgx_deriv = True
        hobj.sgx_deriv_auxbasis = aux
    t = time.perf_counter()
    h = hobj.kernel()
    return h, time.perf_counter() - t

h0, t0 = run(None)
f0 = freqs(h0)
print(f'{name}: {mol.natm} atoms, {mol.nao} AOs, pbe/def2-tzvpd; exact {t0:.1f} s')
for label, aux in [('aug_etb (beta 2.0)', df.aug_etb(mol)), ('aug_etb beta 1.8', df.aug_etb(mol, 1.8)),
                   ('aug_etb beta 1.6', df.aug_etb(mol, 1.6)), ('def2-universal-jfit', 'def2-universal-jfit'),
                   ('def2-universal-jkfit', 'def2-universal-jkfit'), ('aug-cc-pvtz-jkfit', 'aug-cc-pvtz-jkfit'),
                   ('aug-cc-pvqz-ri', 'aug-cc-pvqz-ri')]:
    try:
        h, t = run(aux)
    except Exception as e:
        print(f'  {label}: {type(e).__name__} {e}')
        continue
    f = freqs(h)
    naux = df.addons.make_auxmol(mol, aux).nao
    print(f'  {label}: {naux} functions, {t:.1f} s; max |dH| {abs(h - h0).max():.2e}; '
          f'max |d freq| {abs(f - f0).max():.3f} cm-1', flush=True)
