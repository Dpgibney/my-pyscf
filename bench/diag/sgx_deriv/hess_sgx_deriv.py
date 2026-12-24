'''The Hessian at the examples' settings (wB97M-V/def2-TZVPD, SMD, two-level SCF, grid response, response grids 2/1,
seminumerical exchange response with RI-J) with the fixed-orbital J and K derivative terms exact and by
HessianBase.sgx_deriv, from one SCF in one process: the differences of the Hessians and of the frequencies, and the
wall times.
Usage: hess_sgx_deriv.py XYZ|NAME [--spin N] [--solvent water|none] [--variants exact,sgx2,...] [--out DIR]
           [--ref HESSIAN_NPY]   (a stored Hessian of the same settings as the one to compare with, in place
                                  of a first variant: separate runs reproduce an exact Hessian to 4e-11)
           [--save-cphf]         (for deriv_error.py: the orbitals in OUT/orb.npz and the first-order orbitals of
                                  each variant with the option in OUT/cphf_VARIANT_mo1[a|b].npy)
variants: exact; sgxL: sgx_deriv on grid level L with exact J; sgxLj: the same with RI-J (aug_etb) for the J terms'''
import argparse, os, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import thermo
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--solvent', default='water')
p.add_argument('--xc', default='wb97m-v'); p.add_argument('--variants', default='exact,sgx2'); p.add_argument('--out', default='.')
p.add_argument('--conv-tol', type=float, default=None)
p.add_argument('--ref'); p.add_argument('--save-cphf', action='store_true')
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
if a.conv_tol:
    mf.conv_tol = a.conv_tol
t = time.perf_counter()
mf.kernel()
print(f'{mol.natm} atoms, {mol.nao} AOs, {"UKS" if a.spin else "RKS"} {a.xc}/{a.basis}, solvent {a.solvent}, '
      f'{lib.num_threads()} threads; SCF {time.perf_counter() - t:.1f} s, E = {mf.e_tot:.10f}, converged {mf.converged}',
      flush=True)
if a.save_cphf:
    numpy.savez(os.path.join(a.out, 'orb.npz'), mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, mo_energy=mf.mo_energy)
res = {}
if a.ref:
    h = numpy.load(a.ref)
    w = thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']
    print(f'ref: the stored Hessian {a.ref}; lowest frequencies ' + ' '.join(f'{x:.2f}' for x in w[:6]), flush=True)
    res['ref'] = (h, w)
for v in a.variants.split(','):
    hobj = mf.Hessian()
    hobj.grid_response = True
    hobj.sgx_response = True
    hobj.sgx_response_auxbasis = 'aug_etb'
    if v != 'exact':
        hobj.sgx_deriv = True
        hobj.sgx_deriv_level = int(v[3])
        if v.endswith('j'):
            hobj.sgx_deriv_auxbasis = 'aug_etb'
    if a.save_cphf and v != 'exact':
        def solve_and_save(*args, _solve=hobj.solve_mo1, _v=v, **kwargs):
            out = _solve(*args, **kwargs)
            for tag, m in zip('ab' if a.spin else [''], out[0] if a.spin else [out[0]]):
                numpy.save(os.path.join(a.out, f'cphf_{_v}_mo1{tag}.npy'), numpy.asarray([m[ia] for ia in range(mol.natm)]))
            return out
        hobj.solve_mo1 = solve_and_save
    t = time.perf_counter()
    h = hobj.kernel()
    t = time.perf_counter() - t
    w = thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']
    numpy.save(os.path.join(a.out, f'hessian_{v}.npy'), h)
    print(f'{v}: Hessian {t:.1f} s; lowest frequencies ' + ' '.join(f'{x:.2f}' for x in w[:6]), flush=True)
    if res:
        h0, w0 = next(iter(res.values()))
        k = numpy.argmax(abs(w - w0))
        print(f'    against the first: max |dH| {abs(h - h0).max():.2e} Eh/Bohr^2 (max |H| {abs(h0).max():.3f}), '
              f'max |d freq| {abs(w - w0).max():.3f} cm-1 (mode at {w0[k]:.0f} cm-1; of {w.size} modes), '
              f'rms {numpy.sqrt(numpy.mean((w - w0)**2)):.3f}; below 500 cm-1: max {abs((w - w0)[abs(w0) < 500]).max(initial=0.):.3f}',
              flush=True)
    res[v] = (h, w)
