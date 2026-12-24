'''The solvent's surface integrals through the fitting basis of RI-J, against the exact ones: a check of what a cheap
model of the two-level SCF would lose by taking the solvent's two passes over (ij|s) per Fock build,
    v_s = sum_ij D_ij (ij|s)   and   V_ij = sum_s q_s (ij|s),
from the fitted density and a fitted potential instead,
    v_s = sum_Q c_Q (Q|s)      and   V_ij = sum_P (ij|P) d_P,  d = (P|Q)^-1 (Q|s) q_s,
with c the coefficients RI-J has already and the second sum part of RI-J's own second pass. Nothing in the tree is
changed: the fitted quantities are made here from libcint's 3-center integrals by blocks.
Usage: solvent_fit_check.py XYZ|NAME --load PREFIX [--charge 0] [--spin 0] [--basis def2-tzvpd] [--solvent water]
           [--auxbasis aug_etb] [--mix 0.02]
  --load PREFIX   converged orbitals (PREFIX.npz: mo_coeff, mo_occ)
  --mix E         the response is tested on the change of the density when every occupied orbital takes E of a
                  random combination of the virtual ones (an SCF step's worth of change)
Prints, for the density and for its change: the potential at the surface points, the solvent energy and the Fock
term, exact against fitted.'''
import argparse, time
import numpy, scipy.linalg
import pyscf
from pyscf import gto, dft, df, lib
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--solvent', default='water')
p.add_argument('--load', required=True); p.add_argument('--auxbasis', default='aug_etb')
p.add_argument('--mix', type=float, default=0.02); p.add_argument('--out', default='.')
a = p.parse_args()
T0 = time.perf_counter()


def say(msg):
    print(f'>>> [{time.perf_counter() - T0:7.1f} s, {lib.current_memory()[0] / 1e3:5.1f} GB] {msg}', flush=True)


mol = gto.M(atom=getattr(molecules, a.mol, a.mol), basis=a.basis, charge=a.charge, spin=a.spin, verbose=0)
mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='wb97m-v').SMD()
mf.with_solvent.solvent = a.solvent
ws = mf.with_solvent
ws.build()
surface = ws.surface
nsurf = surface['grid_coords'].shape[0]
auxbasis = df.aug_etb(mol) if a.auxbasis == 'aug_etb' else a.auxbasis
auxmol = df.addons.make_auxmol(mol, auxbasis)
nao, naux = mol.nao, auxmol.nao
say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads; {mol.natm} atoms, {nao} AOs, {naux} auxiliary functions '
    f'({a.auxbasis}), {nsurf} surface points')

z = numpy.load(a.load + '.npz')
mo_coeff, mo_occ = z['mo_coeff'], z['mo_occ']
if mo_coeff.ndim == 2:
    mo_coeff, mo_occ = mo_coeff[None], mo_occ[None]


def density(coeffs):
    return sum((c[:, o > 0] * o[o > 0]) @ c[:, o > 0].T for c, o in zip(coeffs, mo_occ))


dm = density(mo_coeff)
# the density after a step: each occupied orbital with a part of the virtual space, orthonormalized again
rng = numpy.random.default_rng(0)
s = mol.intor('int1e_ovlp')
mixed = []
for c, o in zip(mo_coeff, mo_occ):
    occ, vir = c[:, o > 0], c[:, o == 0]
    r = rng.normal(size=(vir.shape[1], occ.shape[1]))
    r *= a.mix / numpy.linalg.norm(r, axis=0)
    cn = occ + vir @ r
    w, v = numpy.linalg.eigh(cn.T @ s @ cn)
    cn = cn @ (v / numpy.sqrt(w)) @ v.T
    mixed.append(numpy.hstack([cn, vir]))
dm2 = density(mixed)
ddm = dm2 - dm
say(f'the change of the density: norm {numpy.linalg.norm(ddm):.3g}, largest element {abs(ddm).max():.3g} '
    f'(the density: norm {numpy.linalg.norm(dm):.3g})')

# ---- the fit: (P|Q), (Q|ij) by blocks of auxiliary shells, (Q|s)
t = time.perf_counter()
j2c = auxmol.intor('int2c2e')
cho = scipy.linalg.cho_factor(j2c)
fake = gto.fakemol_for_charges(surface['grid_coords'], surface['charge_exp']**2)
qs = gto.mole.intor_cross('int2c2e', auxmol, fake)          # (Q|s), Gaussian charges normalized to one
say(f'(P|Q) and (Q|s): {time.perf_counter() - t:.1f} s')
aux_loc = auxmol.ao_loc
blk = max(1, int(600e6 / (8 * nao * (nao + 1) // 2)))
tril = numpy.tril_indices(nao)


def pack(d):
    d = (d + d.T) * .5
    x = d[tril] * 2
    x[numpy.arange(nao) * (numpy.arange(nao) + 3) // 2] *= .5
    return x


def three_center(dens, coefs):
    '''gamma_Q = sum_ij (ij|Q) D_ij of each density, and V_ij = sum_Q (ij|Q) d_Q of each set of coefficients'''
    gam = numpy.zeros((len(dens), naux))
    vmat = numpy.zeros((len(coefs), nao * (nao + 1) // 2))
    packed = [pack(d) for d in dens]
    sh0 = 0
    while sh0 < auxmol.nbas:
        sh1 = sh0 + 1
        while sh1 < auxmol.nbas and aux_loc[sh1 + 1] - aux_loc[sh0] <= blk:
            sh1 += 1
        ints = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s2ij', shls_slice=(0, mol.nbas, 0, mol.nbas, sh0, sh1))
        p0, p1 = aux_loc[sh0], aux_loc[sh1]
        for i, x in enumerate(packed):
            gam[i, p0:p1] = x @ ints
        for i, d in enumerate(coefs):
            vmat[i] += ints @ d[p0:p1]
        sh0 = sh1
    return gam, [lib.unpack_tril(v) for v in vmat]


def solvent(v_e):
    '''The charges, the energy and the symmetrized charges of the electrons' potential v_e at the surface'''
    v = ws.v_grids_n - v_e
    q, q_sym = ws._get_q(v[None])
    return q_sym[0], .5 * numpy.dot(q_sym[0], v)


t = time.perf_counter()
v_exact = ws._get_v(numpy.asarray([dm, dm2]))
t_pass = (time.perf_counter() - t) / 1
q_exact, e_exact = zip(*[solvent(v) for v in v_exact])
t = time.perf_counter()
vmat_exact = ws._get_vmat(numpy.asarray(q_exact))
t_pass2 = time.perf_counter() - t
say(f'exact: the pass density -> potential (two densities) {t_pass:.1f} s, charges -> Fock (two sets) {t_pass2:.1f} s')

t = time.perf_counter()
gam, _ = three_center([dm, dm2], [])
c = scipy.linalg.cho_solve(cho, gam.T).T
v_fit = c @ qs
q_fit, e_fit = zip(*[solvent(v) for v in v_fit])
d = scipy.linalg.cho_solve(cho, (qs @ numpy.asarray(q_fit).T)).T
_, vmat_fit = three_center([], list(d))
vmat_fit = [-v for v in vmat_fit]
say(f'fitted (libcint 3-center integrals by blocks, not the J engine): {time.perf_counter() - t:.1f} s')


def line(label, x, y):
    dx = y - x
    print(f'    {label:46s} largest {abs(x).max():.3e}  rms {numpy.sqrt((x**2).mean()):.3e}   fitted - exact: largest '
          f'{abs(dx).max():.2e}  rms {numpy.sqrt((dx**2).mean()):.2e}  (rms ratio {numpy.sqrt((dx**2).mean() / (x**2).mean()):.1e})',
          flush=True)


say('the density itself:')
line('potential of the electrons at the surface', v_exact[0], v_fit[0])
line('surface charges (symmetrized)', q_exact[0], q_fit[0])
line('Fock term', vmat_exact[0], vmat_fit[0])
print(f'    solvent energy 0.5 q.v: exact {e_exact[0]:.10f}  fitted {e_fit[0]:.10f}  difference {e_fit[0] - e_exact[0]:+.2e} Eh',
      flush=True)
say(f'the change of the density (a step of {a.mix} of virtual orbitals in each occupied one):')
line('change of the potential at the surface', v_exact[1] - v_exact[0], v_fit[1] - v_fit[0])
line('change of the Fock term', vmat_exact[1] - vmat_exact[0], vmat_fit[1] - vmat_fit[0])
print(f'    change of the solvent energy: exact {e_exact[1] - e_exact[0]:+.3e}  fitted {e_fit[1] - e_fit[0]:+.3e}  '
      f'difference {(e_fit[1] - e_fit[0]) - (e_exact[1] - e_exact[0]):+.2e} Eh', flush=True)
# the error of the Fock term's change as an orbital gradient of the mixed orbitals (what a micro cycle would see)
err = vmat_fit[1] - vmat_fit[0] - (vmat_exact[1] - vmat_exact[0])
g = 0.
for cm, o in zip(mixed, mo_occ):
    occ, vir = cm[:, :int((o > 0).sum())], cm[:, int((o > 0).sum()):]
    g += numpy.linalg.norm(vir.T @ err @ occ)**2
print(f'    the error of the change of the Fock term between occupied and virtual orbitals: norm {numpy.sqrt(g) * (2 if len(mo_occ) == 1 else 1):.2e} '
      f'(the SCF converges its orbital gradient to 3e-5)', flush=True)
say(f'total {time.perf_counter() - T0:.0f} s')
