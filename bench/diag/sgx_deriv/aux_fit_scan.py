'''The fitting basis of the RI-J Coulomb terms of HessianBase.sgx_deriv: the Hessian with the exchange terms on SGX's
grid of level 2 and the exact Coulomb terms against the same with RI-J in several fitting bases, from one SCF, so that
the difference is the fit's alone. Settings as hess_sgx_deriv.py (wB97M-V, grids (99,590) and (50,194), grid response,
seminumerical exchange response with RI-J).
Usage: aux_fit_scan.py XYZ|NAME|ATOMS [--spin N] [--basis def2-tzvpd] [--solvent none|water] [--exact]
           [--cands etb,etb1.6,deriv,...]
   --exact: also the Hessian with every term exact, for the error of the exchange terms
candidates:
   etb          df.aug_etb(mol), ratio 2 of the exponents
   etb1.6       df.aug_etb(mol, 1.6)
   etb+L        df.aug_etb with one more angular momentum on every element, the exponents of the highest
   deriv        'aug_etb' as the option takes it: df.hessian.rij.aug_etb_deriv(mol), each angular momentum with the
                exponents of the one below as well, and one more angular momentum
   deriv-L      that without the additional angular momentum
   deriv-light  that on H to Be only (the elements that df.aug_etb gives d functions at most), df.aug_etb elsewhere
   autoaux      df.autoaux(mol)
   or the name of a basis'''
import argparse, time
import numpy
from pyscf import gto, dft, df, lib
from pyscf.df import addons
from pyscf.df.hessian import rij
from pyscf.hessian import thermo
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--spin', type=int, default=0); p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--solvent', default='none'); p.add_argument('--xc', default='wb97m-v')
p.add_argument('--cands', default='etb,etb1.6,etb+L,deriv-L,deriv-light,deriv,autoaux,def2-universal-jkfit,aug-cc-pvtz-jkfit')
p.add_argument('--exact', action='store_true')
a = p.parse_args()
atom = getattr(molecules, a.mol.upper(), None) or a.mol
mol = gto.M(atom=atom, basis=a.basis, spin=a.spin, verbose=0)
mf = (dft.UKS if a.spin else dft.RKS)(mol, xc=a.xc)
mf.grids.atom_grid = (99, 590); mf.nlcgrids.atom_grid = (50, 194); mf.small_rho_cutoff = 1e-7
if a.solvent != 'none':
    mf = mf.SMD(); mf.with_solvent.solvent = a.solvent
mf.two_level = True; mf.set_second_grids(2); mf.set_second_nlcgrids(1)
mf.kernel()
elements = sorted({x[0] for x in mol._atom})


def cand(name):
    if name == 'etb':
        return df.aug_etb(mol)
    if name.startswith('etb') and name[3:4].isdigit():
        return df.aug_etb(mol, float(name[3:]))
    if name == 'etb+L':
        out = {}
        for s in elements:
            e = addons._aug_etb_element(gto.charge(s), mol._basis[s], 2.0)
            l, n, emin, beta = e[-1]
            out[s] = gto.expand_etbs(e + [(l + 1, n, emin, beta)])
        return out
    if name.startswith('deriv'):
        out = rij.aug_etb_deriv(mol)
        if name == 'deriv-L':
            out = {s: [b for b in out[s] if b[0] < max(x[0] for x in out[s])] for s in out}
        elif name == 'deriv-light':
            plain = df.aug_etb(mol)
            out = {s: (out if gto.charge(s) <= 4 else plain)[s] for s in out}
        return out
    if name == 'autoaux':
        return df.autoaux(mol)
    return name


def run(aux, deriv=True):
    hobj = mf.Hessian(); hobj.grid_response = True
    hobj.sgx_response = True; hobj.sgx_response_auxbasis = 'aug_etb'
    if deriv:
        hobj.sgx_deriv = True
        hobj.sgx_deriv_auxbasis = aux
    t = time.perf_counter(); h = hobj.kernel()
    return h, thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber'], time.perf_counter() - t


h0, f0, t0 = run(None)
print(f'{a.mol.split("/")[-1]}: {mol.natm} atoms, {mol.nao} AOs, {a.xc}/{a.basis}, solvent {a.solvent}, {lib.num_threads()} threads')
print(f'  exchange terms on level 2, exact Coulomb terms: {t0:.1f} s; lowest frequencies ' + ' '.join(f'{x:.2f}' for x in f0[:6]))
if a.exact:
    h, f, t = run(None, deriv=False)
    k = numpy.argmax(abs(f0 - f))
    print(f'  every term exact: {t:.1f} s; the line above against it: max |dH| {abs(h0 - h).max():.2e}, '
          f'max |d freq| {abs(f0 - f).max():.3f} cm-1 (mode at {f[k]:.0f})')
for name in a.cands.split(','):
    try:
        aux = cand(name)
        auxmol = addons.make_auxmol(mol, aux)
        # 'deriv' through the option's keyword, the others as the basis itself
        h, f, t = run('aug_etb' if name == 'deriv' else aux)
    except Exception as e:
        print(f'  {name}: {type(e).__name__} {str(e)[:110]}')
        continue
    k = numpy.argmax(abs(f - f0))
    shells = '; '.join(s + ' ' + ' '.join(f'{sum(1 for b in auxmol._basis[s] if b[0] == l)}{"spdfghik"[l]}'
                                          for l in range(max(b[0] for b in auxmol._basis[s]) + 1)) for s in elements)
    print(f'  RI-J {name}: {auxmol.nao} functions ({shells}), {t:.1f} s; max |dH| {abs(h - h0).max():.2e}; '
          f'max |d freq| {abs(f - f0).max():.3f} cm-1 (mode at {f0[k]:.0f}), rms {numpy.sqrt(numpy.mean((f - f0)**2)):.3f}', flush=True)
