'''The error of HessianBase.sgx_deriv in a Hessian, without the exact Hessian: from the orbitals, the first-order
orbitals and the Hessian of a run with the option (bench/diag/cpu_audit/audit_profile.py --save-cphf, or
hess_sgx_deriv.py --save-cphf), for an unrestricted reference. The exact J and K derivative terms at fixed orbitals
are made once, as hessian.uks makes them, and the option's again; with D the difference of the two Fock derivatives
(exact - option), to first order in D

    H(exact) = H(option) + dE2 + 2 (T + T^T),     T[A,B] = sum_spins tr(C^T D[A]^T mo1[B])

dE2: the difference of the second derivatives at fixed orbitals. T[A,B]: the Fock derivatives of A with the stored
first-order orbitals of B; T[B,A]: what the change of B's right-hand side does to B's first-order orbitals, which by
the symmetry of the CPHF equations is D[B] with the first-order orbitals of A. Left out: the term of second order
in D, a CPHF solve with D as right-hand side; printed is its value without the orbitals' coupling,
-2 sum_spins D_ai[A] D_ai[B] / (e_a - e_i). So no second CPHF, and for a molecule whose Hessian takes hours only
the exact terms, about a quarter of the time.

Printed: the option's error (option - exact) in the Hessian's elements by its parts (Coulomb fit, exchange grid;
fixed orbitals, orbital response), in the frequencies (largest, rms, by range, the lowest modes), in the harmonic
vibrational free energy at 298.15 K, and the translational sum rule of both Hessians. With --ref-hessian (the exact
Hessian of the same orbitals, where there is one): what the first-order form leaves.

The terms are kept in OUT as they are made (exact_e2.npz, exact_e2lr.npz, exact_h1.npz, the last every tenth of
the atoms; option_LEVEL_AUX.npz) and read from there by a later run, so that a stopped run goes on where it was
and another grid level or fitting basis of the option needs the option's terms only. With a level or basis other
than the Hessian's own (--hessian-level, --hessian-aux: those of the run that made HESSIAN_NPY and the first-order
orbitals; their terms must be in OUT), the Hessian of this level follows from the same first-order form.
Usage: deriv_error.py XYZ|NAME ORB_NPZ CPHF_PREFIX HESSIAN_NPY [--spin 1] [--basis def2-tzvpd] [--level 2]
           [--aux aug_etb] [--hessian-level L] [--hessian-aux AUX] [--out DIR] [--ref-hessian NPY]
  ORB_NPZ: mo_coeff, mo_occ, mo_energy; CPHF_PREFIX: PREFIX_mo1a.npy, PREFIX_mo1b.npy [natm,3,nao,nocc]'''
import argparse, os, time
import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.hessian import rhf as rhf_hess, thermo
from common import load

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb'); p.add_argument('cphf'); p.add_argument('hessian')
p.add_argument('--spin', type=int, default=1); p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--level', type=int, default=2); p.add_argument('--aux', default='aug_etb')
p.add_argument('--hessian-level', type=int); p.add_argument('--hessian-aux')
p.add_argument('--out', default='.'); p.add_argument('--ref-hessian')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
T0 = time.perf_counter()


def say(msg):
    print(f'[{time.perf_counter() - T0:7.1f} s, {lib.current_memory()[0] / 1e3:4.1f} GB] {msg}', flush=True)


def keep(name, **arrays):
    '''OUT/name.npz, written whole before it takes the name'''
    tmp = os.path.join(a.out, name + '.tmp.npz')
    numpy.savez(tmp, **arrays)
    os.replace(tmp, os.path.join(a.out, name + '.npz'))


def kept(name):
    try:
        return dict(numpy.load(os.path.join(a.out, name + '.npz')))
    except FileNotFoundError:
        return None


mol, mf, mos, vir, (omega, alpha, hyb) = load(a.mol, a.orb, a.spin, a.basis)
assert len(mos) == 2, 'for an unrestricted reference'
# the progress lines of the long steps in OUT/pyscf.out
mol.verbose = mf.verbose = 4
mol.stdout = mf.stdout = open(os.path.join(a.out, 'pyscf.out'), 'a')
log = logger.new_logger(mf, 4)
z = numpy.load(a.orb)
mo_energy, mo_occ = z['mo_energy'], z['mo_occ']
natm, nao = mol.natm, mol.nao
nocc = [c.shape[1] for c in mos]
dms = [c.dot(c.T) for c in mos]
dm0 = dms[0] + dms[1]
s = mol.intor('int1e_ovlp')
orth = max(abs(c.T.dot(s).dot(c) - numpy.eye(c.shape[1])).max() for c in z['mo_coeff'])
say(f'{natm} atoms, {nao} AOs, UKS/{a.basis}, occupied orbitals {nocc}, {lib.num_threads()} threads, max_memory '
    f'{mf.max_memory:.0f} MB; exchange {hyb:g}/r12 + {alpha - hyb:g} erf({omega:g} r12)/r12; the stored orbitals '
    f'in this molecule\'s overlap: max |C^T S C - 1| {orth:.1e}')
assert orth < 1e-8, 'the orbitals are not those of this molecule and basis'


def option_terms(level, aux):
    '''(ej, ek, [J C of each spin], [K C of each spin]) of the option, by the functions that hessian.uks calls'''
    name = f'option_{level}_{aux}'
    r = kept(name)
    if r is None:
        hobj = mf.Hessian()
        hobj.sgx_deriv = True
        hobj.sgx_deriv_level = level
        hobj.sgx_deriv_auxbasis = aux
        t = time.perf_counter()
        ej, vj = rhf_hess._rij_deriv_j(hobj, dm0)
        jocc = [numpy.asarray([numpy.dot(vj[ia], c) for ia in range(natm)]) for c in mos]
        vj = None
        t_rij = time.perf_counter() - t
        say(f'the option: RI-J Coulomb terms ({aux}) {t_rij:.1f} s')
        t = time.perf_counter()
        ek, kocc, _ = rhf_hess._sgx_deriv_k(hobj, mos, omega, alpha, hyb)
        hobj.__dict__.pop('_sgx_deriv_kept', None)
        t_sgx = time.perf_counter() - t
        say(f'the option: seminumerical exchange terms on grid level {level} {t_sgx:.1f} s')
        r = dict(ej=ej, ek=ek, jocc_a=jocc[0], jocc_b=jocc[1], kocc_a=kocc[0], kocc_b=kocc[1],
                 t_rij=t_rij, t_sgx=t_sgx)
        keep(name, **r)
    else:
        say(f'the option\'s terms (level {level}, {aux}) from {a.out}/{name}.npz: made in '
            f'{float(r["t_rij"]):.1f} s (RI-J) + {float(r["t_sgx"]):.1f} s (exchange)')
    return r['ej'], r['ek'], [r['jocc_a'], r['jocc_b']], [r['kocc_a'], r['kocc_b']], float(r['t_rij']), float(r['t_sgx'])


ej_o, ek_o, jocc_o, kocc_o, t_rij, t_sgx = option_terms(a.level, a.aux)

# --- the exact terms, as hessian.uks.partial_hess_elec and make_h1 make them
r = kept('exact_e2')
if r is None:
    t = time.perf_counter()
    ej_x, ek_x = rhf_hess._partial_hess_2e(mol, dm0, dms, 2, range(natm), verbose=log)
    t_e2 = time.perf_counter() - t
    keep('exact_e2', ej=ej_x, ek=ek_x, t=t_e2)
    say(f'exact: second derivatives, J and full-range K {t_e2:.1f} s')
else:
    ej_x, ek_x, t_e2 = r['ej'], r['ek'], float(r['t'])
    say(f'exact: second derivatives, J and full-range K, from {a.out}/exact_e2.npz: made in {t_e2:.1f} s')
ek_lr = 0
t_e2lr = 0
if omega != 0:
    r = kept('exact_e2lr')
    if r is None:
        t = time.perf_counter()
        ek_lr = rhf_hess._partial_hess_2e(mol, None, dms, 2, range(natm), with_j=False, omega=omega, verbose=log)[1]
        t_e2lr = time.perf_counter() - t
        keep('exact_e2lr', ek=ek_lr, t=t_e2lr)
        say(f'exact: second derivatives, long-range K {t_e2lr:.1f} s')
    else:
        ek_lr, t_e2lr = r['ek'], float(r['t'])
        say(f'exact: second derivatives, long-range K, from {a.out}/exact_e2lr.npz: made in {t_e2lr:.1f} s')

jocc_x = [numpy.empty((natm, 3, nao, n)) for n in nocc]
kocc_x = [numpy.empty((natm, 3, nao, n)) for n in nocc]
done, t_h1 = 0, 0.
r = kept('exact_h1')
if r is not None:
    done, t_h1 = int(r['done']), float(r['t'])
    for sp, tag in enumerate('ab'):
        jocc_x[sp][:] = r['jocc_' + tag]
        kocc_x[sp][:] = r['kocc_' + tag]
    say(f'exact: J and K Fock matrix derivatives of {done} of {natm} atoms from {a.out}/exact_h1.npz: made in {t_h1:.1f} s')
    r = None
if done < natm:
    t = time.perf_counter()
    aoslices = mol.aoslice_by_atom()
    vhfopt = rhf_hess._make_h1_vhfopt(mol, [dm0] + dms, 'jk')
    if omega != 0:
        with mol.with_range_coulomb(omega):
            vhfopt_lr = rhf_hess._make_h1_vhfopt(mol, dms, 'k')
    step = max(1, natm // 10)
    for ia in range(done, natm):
        shl0, shl1, p0, p1 = aoslices[ia]
        shls_slice = (shl0, shl1) + (0, mol.nbas) * 3
        vj1, vj2, vk1a, vk1b, vk2a, vk2b = rhf_hess._get_jk(
            mol, 'int2e_ip1', 3, 's2kl',
            ['ji->s2kl', -dm0[:,p0:p1], 'lk->s1ij', -dm0,
             'li->s1kj', -dms[0][:,p0:p1], 'li->s1kj', -dms[1][:,p0:p1],
             'jk->s1il', -dms[0], 'jk->s1il', -dms[1]],
            shls_slice=shls_slice, vhfopt=vhfopt)
        vj = numpy.array(vj1)
        vj[:,p0:p1] += vj2
        vk = [hyb * vk1a, hyb * vk1b]
        vk[0][:,p0:p1] += hyb * vk2a
        vk[1][:,p0:p1] += hyb * vk2b
        if omega != 0:
            with mol.with_range_coulomb(omega):
                vk1a, vk1b, vk2a, vk2b = rhf_hess._get_jk(
                    mol, 'int2e_ip1', 3, 's2kl',
                    ['li->s1kj', -dms[0][:,p0:p1], 'li->s1kj', -dms[1][:,p0:p1],
                     'jk->s1il', -dms[0], 'jk->s1il', -dms[1]],
                    shls_slice=shls_slice, vhfopt=vhfopt_lr)
            vk[0] += (alpha - hyb) * vk1a
            vk[1] += (alpha - hyb) * vk1b
            vk[0][:,p0:p1] += (alpha - hyb) * vk2a
            vk[1][:,p0:p1] += (alpha - hyb) * vk2b
        for sp, c in enumerate(mos):
            # the Fock derivative takes v + v^T
            jocc_x[sp][ia] = numpy.dot(vj, c) + numpy.dot(vj.transpose(0, 2, 1), c)
            kocc_x[sp][ia] = numpy.dot(vk[sp], c) + numpy.dot(vk[sp].transpose(0, 2, 1), c)
        if (ia + 1) % step == 0 or ia + 1 == natm:
            now = t_h1 + time.perf_counter() - t
            keep('exact_h1', jocc_a=jocc_x[0], jocc_b=jocc_x[1], kocc_a=kocc_x[0], kocc_b=kocc_x[1],
                 done=ia + 1, t=now)
            say(f'exact: J and K Fock matrix derivatives, {ia + 1} of {natm} atoms, {now:.0f} s')
    t_h1 += time.perf_counter() - t


def mirrored(d):
    '''the lower triangle of atom pairs and its transpose, as partial_hess_elec keeps it'''
    d = numpy.array(d)
    for i in range(natm):
        for j in range(i):
            d[j,i] = d[i,j].T
    return d


def as_pairs(m):
    return m.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)


mo1 = [numpy.load(f'{a.cphf}_mo1{tag}.npy') for tag in 'ab']
assert all(m.shape == (natm, 3, nao, n) for m, n in zip(mo1, nocc))
e_ai = [mo_energy[sp][mo_occ[sp] == 0][:,None] - mo_energy[sp][mo_occ[sp] > 0] for sp in range(2)]


def between(d, c):
    '''C^T d for the products d [natm,3,nao,nocc] of each spin with the occupied orbitals'''
    return [lib.einsum('pa,xpi->xai', c[sp], d[sp].reshape(natm * 3, nao, -1)) for sp in range(2)]


def first_order(ej1, ek1, jocc1, kocc1, ej2, ek2, jocc2, kocc2):
    '''H(terms 1) - H(terms 2) to first order in the difference of their Fock derivatives: by part (J, K) the
    change of the second derivatives at fixed orbitals and that through the first-order orbitals; the uncoupled
    term of second order; and the Fock derivatives' differences (J, K) as products with the occupied orbitals.
    ek: the exchange term as it enters the Hessian, with the functional's coefficients.'''
    dj = [jocc1[sp] - jocc2[sp] for sp in range(2)]
    dk = [kocc2[sp] - kocc1[sp] for sp in range(2)]         # K enters with the minus sign
    de2 = {'J': mirrored(ej1 - ej2), 'K': mirrored(ek2 - ek1)}
    resp = {}
    for key, d in (('J', dj), ('K', dk)):
        t1 = sum(lib.dot(d[sp].reshape(natm * 3, -1), mo1[sp].reshape(natm * 3, -1).T) for sp in range(2))
        resp[key] = as_pairs(2 * (t1 + t1.T))
    d_vo = between([dj[sp] + dk[sp] for sp in range(2)], vir)
    q2 = 0
    for sp in range(2):
        q2 = q2 - 2 * lib.dot((d_vo[sp] / e_ai[sp]).reshape(natm * 3, -1), d_vo[sp].reshape(natm * 3, -1).T)
    return de2, resp, as_pairs(q2), dj, dk


ek_exact = hyb * ek_x + (alpha - hyb) * ek_lr
de2, resp, q2, dj, dk = first_order(ej_x, ek_exact, jocc_x, kocc_x, ej_o, ek_o, jocc_o, kocc_o)
dh = {k: de2[k] + resp[k] for k in 'JK'}        # exact - option, by part
dh_all = dh['J'] + dh['K']

h_o = numpy.load(a.hessian)
own = (a.hessian_level or a.level, a.hessian_aux or a.aux)
if own != (a.level, a.aux):
    # HESSIAN_NPY and the first-order orbitals are those of another level or fitting basis: this level's Hessian
    # from them, to first order as well
    ej_h, ek_h, jocc_h, kocc_h = option_terms(*own)[:4]
    d2, r2 = first_order(ej_o, ek_o, jocc_o, kocc_o, ej_h, ek_h, jocc_h, kocc_h)[:2]
    h_o = h_o + d2['J'] + d2['K'] + r2['J'] + r2['K']
    say(f'the Hessian of level {a.level}, {a.aux} from that of level {own[0]}, {own[1]} to first order')
h_x = h_o + dh_all
numpy.savez(os.path.join(a.out, f'deriv_error_{a.level}_{a.aux}.npz'), de2_j=de2['J'], de2_k=de2['K'],
            resp_j=resp['J'], resp_k=resp['K'], q2=q2, h_option=h_o, h_exact_first_order=h_x)

say(f'times: the option {t_rij + t_sgx:.1f} s (RI-J {t_rij:.1f}, exchange {t_sgx:.1f}); exact {t_e2 + t_e2lr + t_h1:.1f} s '
    f'(second derivatives {t_e2:.1f} + {t_e2lr:.1f}, Fock derivatives {t_h1:.1f})')


def stat(x):
    return f'{abs(x).max():.2e}, {numpy.sqrt(numpy.mean(x**2)):.2e}'


def stat2(v):
    return stat(numpy.hstack([x.ravel() for x in v]))


print(f'\nThe option: sgx_deriv_level {a.level}, sgx_deriv_auxbasis {a.aux}')
print('The Fock derivatives, option - exact, between the orbitals (largest element, rms):')
for key, d in (('Coulomb fit', dj), ('exchange grid', dk), ('both', [dj[sp] + dk[sp] for sp in range(2)])):
    print(f'  {key:14s} virtual-occupied {stat2(between(d, vir))}; occupied-occupied {stat2(between(d, mos))}')

print(f'\nThe Hessian, option - exact, in Eh/Bohr^2 (largest element, rms; max |H| {abs(h_o).max():.3f}):')
for key, name in (('J', 'Coulomb fit'), ('K', 'exchange grid')):
    print(f'  {name:14s} {stat(dh[key])}   (fixed orbitals {stat(de2[key])}; orbital response {stat(resp[key])})')
print(f'  {"both":14s} {stat(dh_all)}   (fixed orbitals {stat(de2["J"] + de2["K"])}; orbital response '
      f'{stat(resp["J"] + resp["K"])})')
print(f'  left out, of second order in the Fock derivatives\' differences (uncoupled): {stat(q2)}')
# where the largest elements are
blocks = abs(dh_all).max(axis=(2, 3))
order = numpy.dstack(numpy.unravel_index(numpy.argsort(-blocks, axis=None), blocks.shape))[0]
top = [(i, j) for i, j in order if i >= j][:6]
print('  the largest blocks: ' + '; '.join(f'{mol.atom_symbol(i)}{i + 1}-{mol.atom_symbol(j)}{j + 1} {blocks[i,j]:.1e}'
                                           for i, j in top))
by_atom = numpy.sqrt((dh_all**2).sum(axis=(1, 2, 3)))
elements = sorted(set(mol.atom_symbol(i) for i in range(natm)))
print('  rms over the rows of an atom, by element: ' + ', '.join(
    f'{e} {numpy.sqrt(numpy.mean([by_atom[i]**2 for i in range(natm) if mol.atom_symbol(i) == e]) / (9 * natm)):.1e}'
    for e in elements))


def sum_rule(h):
    return abs(h.sum(axis=1)).max()


print(f'\nTranslational sum rule, max |sum_B H[A,B]|: the option\'s Hessian {sum_rule(h_o):.2e}, with the exact terms '
      f'{sum_rule(h_x):.2e} (Coulomb terms alone exact {sum_rule(h_o + dh["J"]):.2e}, exchange terms alone '
      f'{sum_rule(h_o + dh["K"]):.2e}); asymmetry max |H - H^T| {abs(h_o - h_o.transpose(1, 0, 3, 2)).max():.1e}, '
      f'{abs(h_x - h_x.transpose(1, 0, 3, 2)).max():.1e}')


def freqs(h):
    return thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']


def g_vib(w, temp=298.15):
    '''harmonic vibrational free energy of the real modes in kcal/mol'''
    x = 1.438776877 * w[w > 0] / temp
    return 1.98720425864083e-3 * temp * (x / 2 + numpy.log1p(-numpy.exp(-x))).sum()


w_o, w_x = freqs(h_o), freqs(h_x)
print(f'\nFrequencies in cm^-1, option - exact ({w_x.size} modes, {int((w_x < 0).sum())} imaginary with the exact '
      f'terms, {int((w_o < 0).sum())} with the option):')
for name, w in (('Coulomb fit', freqs(h_o + dh['J'])), ('exchange grid', freqs(h_o + dh['K'])), ('both', w_x)):
    e = w_o - w
    k = numpy.argmax(abs(e))
    line = f'  {name:14s} largest {e[k]:+.3f} (the mode at {w[k]:.1f}), rms {numpy.sqrt(numpy.mean(e**2)):.3f}'
    for lo, hi in ((0, 100), (100, 500), (500, 1e9)):
        m = (abs(w) >= lo) & (abs(w) < hi)
        if m.any():
            line += f'; {lo}-{hi if hi < 1e9 else ""}: {abs(e[m]).max():.3f} ({int(m.sum())})'
    print(line)
e = w_o - w_x
n = min(12, w_x.size)
print('  the lowest modes, exact:      ' + ' '.join(f'{x:9.2f}' for x in w_x[:n]))
print('  the lowest modes, the option: ' + ' '.join(f'{x:9.2f}' for x in w_o[:n]))
print('  option - exact:               ' + ' '.join(f'{x:+9.3f}' for x in e[:n]))
print('  the largest errors: ' + '; '.join(f'{e[k]:+.3f} at {w_x[k]:.1f}' for k in numpy.argsort(-abs(e))[:8]))
print(f'Harmonic vibrational free energy of the real modes at 298.15 K: option - exact {g_vib(w_o) - g_vib(w_x):+.4f} '
      f'kcal/mol (of {g_vib(w_x):.2f}; modes real in both: '
      f'{g_vib(w_o[(w_o > 0) & (w_x > 0)]) - g_vib(w_x[(w_o > 0) & (w_x > 0)]):+.4f})')

if a.ref_hessian:
    h_ref = numpy.load(a.ref_hessian)
    w_ref = freqs(h_ref)
    print(f'\nAgainst the exact Hessian {a.ref_hessian}:')
    print(f'  the option\'s error itself, option - exact: elements {stat(h_o - h_ref)}; frequencies largest '
          f'{abs(w_o - w_ref).max():.3f}, rms {numpy.sqrt(numpy.mean((w_o - w_ref)**2)):.3f}')
    print(f'  what the first-order form leaves, (option + corrections) - exact: elements {stat(h_x - h_ref)}; '
          f'frequencies largest {abs(w_x - w_ref).max():.4f}')
    print(f'  with the uncoupled second-order term as well: elements {stat(h_x + q2 - h_ref)}')
say('done')
