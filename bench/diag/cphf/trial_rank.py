#!/usr/bin/env python
'''Fewer trial vectors per cycle of cphf.solve_residual: is it worth it? (NOTES.md, "The CPHF: fewer trial vectors
per cycle, measured").

The Hessian of examples/wb97mv_ts.py's model (SMD water, the grid cutoff 1e-7, two-level SCF, response grids 2/1,
grid_response, SGX_RESPONSE: SGX-K and RI-J in the CPHF response) of an open-shell molecule. Its CPHF equations are
solved several times from the same H1 with the same response function:
  ref       the tree's solver: tol 1e-4, a new trial direction is dropped below 1e-2 tol (1e-6)
  abs:D     directions of each cycle's block below D dropped (absolute, as the residuals)
  rel:F     directions below F times the cycle's largest residual dropped (at least the tree's 1e-6)
  tight     the tree's solver at tol 1e-6, the reference for accuracy
  ref2      ref again at the end, for the drift of the laptop between solves
Each cycle orthonormalizes the preconditioned residuals of the perturbations still above tol against the trial space
(pivoted QR); a variant keeps fewer of the resulting directions. Every variant still stops on the true residual of
each perturbation, so it converges to the same tol; what can change is the number of cycles and of vectors.
Printed: the pivoted-QR sizes of every cycle's block (ref: how many directions each rule keeps), for each variant the
calls of the response with their vectors and times, and its Hessian and frequencies against ref and tight. The
Hessian of a variant is ref's plus the difference of the terms that depend on the CPHF solution
(hessian.rhf._hess_elec_mo1 of both spins, as hessian.uhf.hess_elec adds them).
UKS only. Usage: trial_rank.py GEOM.xyz [--spin 1] [--variants ...] [--json OUT.jsonl] [--output pyscf.out]
'''
import argparse, json, time
import numpy
from pyscf import gto, dft, lib
from pyscf import grad, hessian  # noqa: F401 (Gradients() and Hessian())
from pyscf.hessian import rhf as rhf_hess, uhf as uhf_hess, thermo
from pyscf.scf import cphf, ucphf

p = argparse.ArgumentParser()
p.add_argument('geom')
p.add_argument('--spin', type=int, default=1)
p.add_argument('--charge', type=int, default=0)
p.add_argument('--basis', default='def2-tzvp')
p.add_argument('--solvent', default='water')
p.add_argument('--variants', default='ref,abs:1e-5,abs:3e-5,rel:1e-3,rel:1e-2,rel:1e-1,tight,ref2')
p.add_argument('--json')
p.add_argument('--output', help='PySCF output file (verbose 4)')
a = p.parse_args()
assert a.spin > 0, 'UKS only'

T0 = time.perf_counter()


def say(msg):
    print('>>> [%7.0f s, %5.1f GB] %s' % (time.perf_counter() - T0, lib.current_memory()[0] / 1e3, msg), flush=True)


mol = gto.M(atom=a.geom, basis=a.basis, charge=a.charge, spin=a.spin, verbose=4, output=a.output)
say(f'{lib.num_threads()} threads, max_memory {mol.max_memory} MB; {mol.natm} atoms, {mol.nao} AOs, '
    f'{mol.nelec} electrons, UKS wB97M-V/{a.basis}, solvent {a.solvent}')


def make_mf(mol):
    '''as examples/wb97mv_ts.py make_mf, with SMD water'''
    mf = dft.UKS(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.small_rho_cutoff = 1e-7
    if a.solvent != 'none':
        mf = mf.SMD()
        mf.with_solvent.solvent = a.solvent
    mf.two_level = True
    mf.set_second_grids(2)
    mf.set_second_nlcgrids(1)
    return mf


mf = make_mf(mol)
mf.kernel()
say(f'SCF E = {mf.e_tot:.10f}, converged {mf.converged}')

# --- the variants: a rule for the directions kept in each cycle, and the tol ---
VAR = {'tol': None, 'rule': None}
REC = {}


def new_rec():
    return {'calls': [], 'cycles': [], 'fallbacks': 0, 'tol': None}


_orthonormal_rows = cphf._orthonormal_rows


def orthonormal_rows(t, vs, drop):
    '''cphf._orthonormal_rows with the variant's rule for the directions kept; the sizes of all of them recorded'''
    rmax = float(numpy.linalg.norm(t, axis=1).max())
    q, sizes = _orthonormal_rows(t, vs, 0.)   # every direction, sizes non-increasing (pivoted QR)
    d = drop if VAR['rule'] is None else VAR['rule'](drop, rmax)
    keep = sizes > d
    if not keep.any():      # never stall: the tree's rule for this cycle
        keep = sizes > drop
        REC['fallbacks'] += 1
    REC['cycles'].append({'rmax': rmax, 'nblock': len(t), 'kept': int(keep.sum()), 'drop': d,
                          'sizes': [float('%.4g' % s) for s in sizes]})
    return q[keep], sizes[keep]


cphf._orthonormal_rows = orthonormal_rows

_solve_residual = ucphf.solve_residual


def solve_residual(fvind, mo_energy, mo_occ, h1, s1, **kw):
    if VAR['tol'] is not None:
        kw['tol'] = VAR['tol']
    REC['tol'] = kw.get('tol')
    return _solve_residual(fvind, mo_energy, mo_occ, h1, s1, **kw)


ucphf.solve_residual = solve_residual


def rule_of(name):
    kind, _, val = name.partition(':')
    if kind in ('ref', 'ref2'):
        return None, None
    if kind == 'tight':
        return None, 1e-6
    v = float(val)
    if kind == 'abs':
        return (lambda drop, rmax: max(drop, v)), None
    if kind == 'rel':
        return (lambda drop, rmax: max(drop, v * rmax)), None
    raise ValueError(name)


hobj = mf.Hessian()
hobj.grid_response = True
hobj.sgx_response = True                # seminumerical K in the CPHF response
hobj.sgx_response_auxbasis = 'aug_etb'  # and RI-J
VARIANTS = a.variants.split(',')
CAP = {}
RESULTS = {}
_solve_mo1 = hobj.solve_mo1


def solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao, fx=None, atmlst=None, max_memory=4000, verbose=None, h1occ=None):
    '''every variant from the same H1 and response function; the Hessian goes on with ref's solution'''
    CAP.update(h1ao=h1ao, h1occ=h1occ, atmlst=atmlst, max_memory=max_memory)
    say('H1 done; the response function (SGX-K, RI-J), a warm-up call of 2 vectors')
    fx0 = uhf_hess.gen_vind(rhf_hess._sgx_response_scf(hobj.base, hobj.sgx_response_level,
                                                       hobj.sgx_response_auxbasis), mo_coeff, mo_occ)
    nocc = [int((o > 0).sum()) for o in mo_occ]
    ndim = sum(len(e) * n for e, n in zip(mo_energy, nocc))

    def fx_timed(x):
        x = numpy.asarray(x)
        t = time.perf_counter()
        out = fx0(x)
        REC['calls'].append((int(x.reshape(-1, ndim).shape[0]), time.perf_counter() - t))
        return out
    t = time.perf_counter()
    fx0(numpy.random.default_rng(1).standard_normal((2, ndim)) * 1e-3)
    say(f'warm-up {time.perf_counter() - t:.1f} s')
    for name in VARIANTS:
        rule, tol = rule_of(name)
        VAR['rule'], VAR['tol'] = rule, tol
        REC.clear()
        REC.update(new_rec())
        t = time.perf_counter()
        mo1, mo_e1 = _solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao, fx_timed, atmlst, max_memory, verbose,
                                h1occ=h1occ)
        dt = time.perf_counter() - t
        RESULTS[name] = {'mo1': mo1, 'mo_e1': mo_e1, 'rec': dict(REC), 'solve_s': dt}
        calls = REC['calls']
        say(f'{name:9s} tol {REC["tol"]:g}: {len(calls)} calls, {sum(n for n, _ in calls)} vectors '
            f'({", ".join(str(n) for n, _ in calls)}), response {sum(s for _, s in calls):.1f} s, '
            f'solve {dt:.1f} s, fallbacks {REC["fallbacks"]}')
    VAR['rule'] = VAR['tol'] = None
    return RESULTS['ref']['mo1'], RESULTS['ref']['mo_e1']


hobj.solve_mo1 = solve_mo1
h_ref = hobj.kernel()
say('Hessian done (with ref\'s CPHF solution)')

# --- the Hessian of each variant: ref's plus the difference of the CPHF-solution terms ---
atmlst = list(CAP['atmlst'] if CAP['atmlst'] is not None else range(mol.natm))
mocc = [mf.mo_coeff[s][:, mf.mo_occ[s] > 0] for s in range(2)]
mo_eocc = [mf.mo_energy[s][mf.mo_occ[s] > 0] for s in range(2)]
s1a = -mol.intor('int1e_ipovlp', comp=3)
h1ao = CAP['h1ao']
h1occ = CAP['h1occ'] if CAP['h1occ'] is not None else (None, None)


def mo1_terms(res):
    d = 0
    for s in range(2):
        d = d + rhf_hess._hess_elec_mo1(mol, atmlst, h1ao[s], [x.copy() for x in res['mo1'][s]],
                                        [x.copy() for x in res['mo_e1'][s]], mocc[s], mo_eocc[s], s1a,
                                        CAP['max_memory'], h1occ=h1occ[s])
    return d * 2


ref_terms = mo1_terms(RESULTS['ref'])
hess = {}
for name, res in RESULTS.items():
    d = mo1_terms(res) - ref_terms
    dh = numpy.zeros_like(h_ref)
    for i0 in range(len(atmlst)):
        dh[i0, :i0+1] = d[i0, :i0+1]
        for j0 in range(i0):
            dh[j0, i0] = dh[i0, j0].T
    hess[name] = h_ref + dh
freq = {name: thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']
        for name, h in hess.items()}
say(f'ref\'s lowest frequencies (cm-1): {" ".join("%.2f" % f for f in freq["ref"][:6])}')

# --- the rank question: how many directions of ref's cycles each rule keeps ---
print('ref\'s cycles: the largest preconditioned residual, the block (perturbations above tol), the directions with '
      'a pivoted-QR size above 1e-6 (kept), 1e-5, 3e-5, 1e-4, and 1e-3, 1e-2, 1e-1 times the largest residual; the '
      'largest, median and smallest size')
for k, c in enumerate(RESULTS['ref']['rec']['cycles']):
    s = numpy.array(c['sizes'])
    r = c['rmax']
    n = [int((s > x).sum()) for x in (1e-6, 1e-5, 3e-5, 1e-4, 1e-3 * r, 1e-2 * r, 1e-1 * r)]
    print('  cycle %d  rmax %.2e  block %3d  kept %3d | %3d %3d %3d | %3d %3d %3d  sizes %.1e %.1e %.1e' % (
        k + 1, r, c['nblock'], *n, s.max(), numpy.median(s), s.min()))

# --- the variants ---
calls = [c for res in RESULTS.values() for c in res['rec']['calls']]
nv = numpy.array([n for n, _ in calls], float)
ts = numpy.array([t for _, t in calls])
b, c0 = numpy.polyfit(nv, ts, 1)
print(f'a call of the response: {c0:.2f} s + {b:.3f} s per vector (least squares over {len(calls)} calls)')
print('variant: calls, vectors, response time, solver time; against ref and against tight: max|dH| (Eh/Bohr^2), '
      'max|df| (cm-1), the lowest mode\'s df')
f_t = freq.get('tight')
for name, res in RESULTS.items():
    rc = res['rec']
    nvec = sum(n for n, _ in rc['calls'])
    tresp = sum(t for _, t in rc['calls'])
    line = '  %-9s %2d calls %4d vectors  response %6.1f s  solve %6.1f s' % (
        name, len(rc['calls']), nvec, tresp, res['solve_s'])
    for base in ('ref', 'tight'):
        if base in hess:
            df = freq[name] - freq[base]
            line += '  | %s %.1e %.4f %+.4f' % (base, abs(hess[name] - hess[base]).max(), abs(df).max(), df[0])
    print(line, flush=True)
    if a.json:
        with open(a.json, 'a') as f:
            f.write(json.dumps({'variant': name, 'tol': rc['tol'], 'calls': rc['calls'], 'cycles': rc['cycles'],
                                'fallbacks': rc['fallbacks'], 'solve_s': res['solve_s'],
                                'freq': freq[name].tolist(), 'hess': hess[name].tolist(),
                                'fit_s': [c0, b]}) + '\n')
if f_t is not None:
    print('ref against tight, all modes: mean|df| %.5f cm-1' % abs(freq['ref'] - f_t).mean())
say('done')
