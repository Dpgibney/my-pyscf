'''The XC terms of the analytical Hessian that are made at fixed orbitals, from saved orbitals and by their
parts: the second derivatives of the XC energy without the grid response ("d2": hessian.rks._get_vxc_diag
and _get_vxc_deriv2_dm as partial_hess_elec adds them up, or one pass where the tree has it), their grid
response ("gr") and the XC part of the Fock-matrix derivatives ("h1": _get_vxc_deriv1 as hess_elec uses it,
times the occupied orbitals). --save on the tree before a change (an SCF unless --orb gives the orbitals;
the arrays go to DIR/CASE.npz), --check after it (the same orbitals: the differences and the times).
Usage: xc_terms.py CASE[,CASE...] --save|--check|--time [--dir scratch/hess_xc/refs] [--orb NPZ]
               [--terms d2,gr,h1] [--mem 4000] [--parts] [--no-grid-response]
  --time    neither saves nor compares
  --parts   wall and CPU time of the functions in PARTS (inclusive, and exclusive of the wrapped ones inside)
  --old     the three passes that the one pass replaced, where the tree still has them (d2)
Cases: see CASES; "radical", "caffeine" and "big57" are at the examples' settings (give --orb).'''
import argparse, functools, os, threading, time
import numpy
from pyscf import gto, dft, lib
from pyscf.dft import numint
from pyscf.grad import rks as rks_grad
from pyscf.hessian import rks as rks_hess, uks as uks_hess
import molecules

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
OH = 'O 0 0 0; H 0 0.2 0.95'
# two waters 12 Angstrom apart and a third in between, off the axis: blocks of points that not all AOs reach
FAR = '''O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692
O 12 0.3 0.1173; H 12 1.0572 -0.4692; H 12 -0.4572 -0.4692
O 6 3 0.1; H 6.2 3.7 -0.5; H 5.5 2.4 -0.3'''
FAR_OH = FAR + '\nO 0.3 2.8 0.4; H 1.0 3.2 0.9'  # an OH radical beside the first water (its pi pair split)
CASES = {
    # name: (atom, basis, spin, xc, atom_grid, small_rho_cutoff)
    'water_lda': (WATER, 'def2-tzvpd', 0, 'svwn', (50, 194), 0),
    'water_gga': (WATER, 'def2-tzvpd', 0, 'pbe', (50, 194), 0),
    'water_mgga': (WATER, 'def2-tzvpd', 0, 'tpss', (50, 194), 0),
    'water_wb97mv': (WATER, 'def2-tzvpd', 0, 'wb97m-v', (75, 302), 0),
    'oh_lda': (OH, 'def2-tzvpd', 1, 'svwn', (50, 194), 0),
    'oh_gga': (OH, 'def2-tzvpd', 1, 'pbe', (50, 194), 0),
    'oh_mgga': (OH, 'def2-tzvpd', 1, 'tpss', (50, 194), 0),
    'oh_wb97mv': (OH, 'def2-tzvpd', 1, 'wb97m-v', (75, 302), 0),
    'far_lda': (FAR, 'def2-svp', 0, 'svwn', (50, 194), 0),
    'far_gga': (FAR, 'def2-svp', 0, 'pbe', (50, 194), 0),
    'far_wb97mv': (FAR, 'def2-svp', 0, 'wb97m-v', (50, 194), 1e-7),
    'faroh_gga': (FAR_OH, 'def2-svp', 1, 'pbe', (50, 194), 0),
    'faroh_wb97mv': (FAR_OH, 'def2-svp', 1, 'wb97m-v', (50, 194), 1e-7),
    'radical': ('bench/results/prune/meophenoxyl_opt.xyz', 'def2-tzvpd', 1, 'wb97m-v', (99, 590), 1e-7),
    'caffeine': (molecules.CAFFEINE, 'def2-tzvpd', 0, 'wb97m-v', (99, 590), 1e-7),
    # the 57-atom doublet of the audit of 2026-11-24 (give --orb: its orbitals are def2-TZVP's)
    'big57': ('bench/diag/wb97mv/uks_ts_audit/fmnh_hnco.xyz', 'def2-tzvp', 1, 'wb97m-v', (99, 590), 1e-7),
}

p = argparse.ArgumentParser()
p.add_argument('cases'); p.add_argument('--save', action='store_true'); p.add_argument('--check', action='store_true')
p.add_argument('--time', action='store_true'); p.add_argument('--dir', default='scratch/hess_xc/refs')
p.add_argument('--orb'); p.add_argument('--terms', default='d2,gr,h1'); p.add_argument('--mem', type=float, default=4000)
p.add_argument('--parts', action='store_true'); p.add_argument('--no-grid-response', action='store_true')
p.add_argument('--max-memory', type=float, default=12000); p.add_argument('--old', action='store_true')
a = p.parse_args()
assert a.save + a.check + a.time == 1
os.makedirs(a.dir, exist_ok=True)
terms = a.terms.split(',')

TIMES = {}
LOCAL = threading.local()
MAIN = threading.get_ident()


def timed(fn, label):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if threading.get_ident() != MAIN:
            return fn(*args, **kwargs)
        stack = LOCAL.__dict__.setdefault('stack', [])
        frame = [0., 0.]
        stack.append(frame)
        t, c = time.perf_counter(), time.process_time()
        try:
            return fn(*args, **kwargs)
        finally:
            dt, dc = time.perf_counter() - t, time.process_time() - c
            stack.pop()
            if stack:
                stack[-1][0] += dt
                stack[-1][1] += dc
            rec = TIMES.setdefault(label, [0, 0., 0., 0., 0.])
            rec[0] += 1; rec[1] += dt; rec[2] += dc; rec[3] += frame[0]; rec[4] += frame[1]
    wrapper._wrapped = True
    return wrapper


def wrap(obj, name, label=None):
    fn = vars(obj).get(name) if isinstance(obj, type) else getattr(obj, name, None)
    if fn is None or getattr(fn, '_wrapped', False) or isinstance(fn, (classmethod, property)):
        return
    if isinstance(fn, staticmethod):
        setattr(obj, name, staticmethod(timed(fn.__func__, label or name)))
    else:
        setattr(obj, name, timed(fn, label or name))


# (object, name): the pieces the three terms are made of, in the tree's old and new forms
PARTS = [(numint, n) for n in ('_dot_ao_ao', '_dot_ao_dm', '_scale_ao', '_dot_sets_aow_ao', '_dot_ao_ao_sparse')]
PARTS += [(numint.NumInt, n) for n in ('eval_rho2', 'eval_xc_eff', 'eval_ao')]
PARTS += [(rks_grad, n) for n in ('_make_dR_dao_w', '_d1_dot_', '_gga_grad_sum_', '_tau_grad_dot_')]
PARTS += [(rks_hess, n) for n in ('_make_dR_rho1', '_atom_pair_sum', '_atom_pair_dot', '_d1d2_dot_',
                                  '_becke_weight_derivs', '_grid_response_wv_', '_grid_motion_vmat_',
                                  '_block_aos', '_ao_dm_products', '_grid_orbital_response', '_grid_d2rho_dot',
                                  '_nonzero_aos', '_grid_fxc_dot', '_grid_d2_diag', '_grid_d2_pair',
                                  '_h1_kernel_potentials')]
PARTS += [(getattr(numint, '_FusedXC', None), n) for n in ('dot_terms', 'dot_ao_mo', 'dot_terms_owner_mo',
                                                           'rho_mo_evaluator', 'mo_chunk')]
PARTS += [(numpy, 'einsum')]
if a.parts:
    for obj, name in PARTS:
        if obj is not None:
            wrap(obj, name)


def table(label, wall):
    rows = sorted(TIMES.items(), key=lambda kv: -(kv[1][1] - kv[1][3]))
    tot = 0.
    print(f'    parts of {label} ({wall:.1f} s): calls, wall inclusive, exclusive, share, CPU/wall of the exclusive part')
    for name, (n, w, c, wi, ci) in rows:
        ex, cex = w - wi, c - ci
        tot += ex
        if ex >= .003 * wall:
            print(f'    {n:7d} {w:8.1f} {ex:8.1f} {100 * ex / wall:5.1f}%  {cex / ex if ex > 1e-3 else 0:5.2f}  {name}')
    print(f'    {"":7s} {"":8s} {wall - tot:8.1f} {100 * (wall - tot) / wall:5.1f}%         (not in a wrapped part)',
          flush=True)
    TIMES.clear()


def d2_term(hobj, mol, uks, mo_coeff, mo_occ, mem):
    '''The XC second derivatives at fixed orbitals without the grid response, [natm,natm,3,3], as
    partial_hess_elec puts them together'''
    mod = uks_hess if uks else rks_hess
    one_pass = getattr(rks_hess, '_get_exc_deriv2', None)
    if one_pass is not None and not a.old:
        return one_pass(hobj, mo_coeff, mo_occ, mem, grid_response=False)[0]
    natm = mol.natm
    aoslices = mol.aoslice_by_atom()
    de2 = numpy.zeros((natm,natm,3,3))
    if uks:
        dms = hobj.base.make_rdm1(mo_coeff, mo_occ)
        diag = mod._get_vxc_diag(hobj, mo_coeff, mo_occ, mem)
        pair = mod._get_vxc_deriv2_dm(hobj, mo_coeff, mo_occ, mem)
        pair = pair[0] + pair[1]
    else:
        dms = [hobj.base.make_rdm1(mo_coeff, mo_occ)]
        diag = [mod._get_vxc_diag(hobj, mo_coeff, mo_occ, mem)]
        pair = mod._get_vxc_deriv2_dm(hobj, mo_coeff, mo_occ, mem)
    for ia in range(natm):
        p0, p1 = aoslices[ia][2:]
        for v, dm in zip(diag, dms):
            de2[ia,ia] += numpy.einsum('xypq,pq->xy', v[:,:,p0:p1], dm[p0:p1]) * 2
        for ja in range(ia + 1):
            de2[ia,ja] += pair[ia,ja] * 2
        for ja in range(ia):
            de2[ja,ia] = de2[ia,ja].T
    return de2


def h1_term(hobj, mol, uks, mo_coeff, mo_occ, mem):
    '''The XC part of the Fock derivatives times the occupied orbitals, [natm,3,nao,nocc] (UKS: both spins
    side by side)'''
    nao = mol.nao
    if uks:
        mocc = [mo_coeff[s][:,mo_occ[s] > 0] for s in range(2)]
        occ = tuple(numpy.zeros((mol.natm,3,nao,m.shape[1])) for m in mocc)
        h1ao = uks_hess._get_vxc_deriv1(hobj, mo_coeff, mo_occ, mem, occ_out=occ)
        return numpy.concatenate([lib.einsum('axpq,qi->axpi', h1ao[s], mocc[s]) + occ[s] for s in range(2)], axis=3)
    mocc = mo_coeff[:,mo_occ > 0]
    occ = numpy.zeros((mol.natm,3,nao,mocc.shape[1]))
    h1ao = rks_hess._get_vxc_deriv1(hobj, mo_coeff, mo_occ, mem, occ_out=occ)
    return lib.einsum('axpq,qi->axpi', h1ao, mocc) + occ


for case in a.cases.split(','):
    atom, basis, spin, xc, atom_grid, cutoff = CASES[case]
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    uks = spin != 0
    mf = (dft.UKS if uks else dft.RKS)(mol, xc=xc)
    mf.max_memory = a.max_memory
    mf.grids.atom_grid = atom_grid
    mf.nlcgrids.atom_grid = (50, 194)
    mf.small_rho_cutoff = cutoff
    path = os.path.join(a.dir, case + '.npz')
    ref = None
    if a.check or (not a.orb and os.path.exists(path)):
        # the orbitals of the file: every term saved to it or checked against it is of the same ones
        ref = dict(numpy.load(path))
        mo_coeff, mo_occ, mo_energy = ref['mo_coeff'], ref['mo_occ'], ref['mo_energy']
    elif a.orb:
        z = numpy.load(a.orb)
        mo_coeff, mo_occ, mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
    else:
        mf.conv_tol = 1e-11
        mf.kernel()
        assert mf.converged
        mo_coeff, mo_occ, mo_energy = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    dm = mf.make_rdm1(mo_coeff, mo_occ)
    mf.grids.reset()
    mf.nlcgrids.reset()
    mf.initialize_grids(mol, dm)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = mo_coeff, mo_occ, mo_energy
    hobj = mf.Hessian()
    hobj.grid_response = not a.no_grid_response
    out = {'mo_coeff': mo_coeff, 'mo_occ': mo_occ, 'mo_energy': mo_energy}
    nocc = [int((o > 0).sum()) for o in (mo_occ if uks else [mo_occ])]
    print(f'{case}: {mol.natm} atoms, {mol.nao} AOs, occupied {nocc}, {"UKS" if uks else "RKS"} {xc}, '
          f'XC grid {mf.grids.weights.size}, {lib.num_threads()} threads', flush=True)
    for term in terms:
        TIMES.clear()
        t = time.perf_counter()
        c = time.process_time()
        if term == 'd2':
            v = d2_term(hobj, mol, uks, mo_coeff, mo_occ, a.mem)
        elif term == 'gr':
            if not hobj.grid_response:
                continue
            v = rks_hess._get_exc_deriv2_grid_response(hobj, mo_coeff, mo_occ, a.mem, dms=dm if uks else None)
        elif term == 'd2gr':
            # the two in one pass over the grid, against the sum of the two references
            if not hobj.grid_response:
                continue
            v = sum(rks_hess._get_exc_deriv2(hobj, mo_coeff, mo_occ, a.mem, grid_response=True))
            if ref is not None and 'd2' in ref and 'gr' in ref:
                ref['d2gr'] = ref['d2'] + ref['gr']
        elif term == 'h1':
            v = h1_term(hobj, mol, uks, mo_coeff, mo_occ, a.mem)
        else:
            raise ValueError(term)
        t = time.perf_counter() - t
        c = time.process_time() - c
        key = term if hobj.grid_response or term != 'h1' else 'h1_nogr'
        if key != 'd2gr':
            out[key] = v
        msg = f'  {key}: {t:.1f} s (CPU/wall {c / max(t, 1e-9):.1f}), max |value| {abs(v).max():.3e}'
        if a.check:
            msg += f', difference {abs(v - ref[key]).max():.1e}'
        print(msg, flush=True)
        if a.parts:
            table(key, t)
    if a.save:
        if ref is not None:
            ref.update(out)
            out = ref
        numpy.savez(path, **out)
