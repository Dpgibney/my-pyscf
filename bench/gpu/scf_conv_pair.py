"""The SCF of the model of examples/wb97mv_ts_gpu.py at several convergence thresholds, each on the whole card and
under a ballast (a card that much smaller): where the two SCFs end (energies, orbital gradients, builds), how far
apart their densities are, and by which orbital rotation they differ from the most tightly converged one.

The two SCFs take different paths: the seminumerical K of the cheap model of the two-level SCF is evaluated in single
precision and summed over ranges of grid points that follow the free device memory (sgx.SGX._batches). --k-ranges
shows that alone: the cheap model's first energy with the ranges forced (single and double precision), and with the
ranges the code takes by itself under several ballasts.

usage: scf_conv_pair.py [--mol XYZ] [--spin N] [--charge N] [--basis B] [--ballast MIB] [--conv TOL ...]
                        [--k-ranges] [--save FILE.npz]
"""
import argparse
import os
import sys
import time
import numpy as np
import cupy as cp

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ts_example  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--mol', default=os.path.join(here, '..', 'geom', 'meo_meoh_ts_guess.xyz'))
ap.add_argument('--spin', type=int, default=1)
ap.add_argument('--charge', type=int, default=0)
ap.add_argument('--basis', default='def2-tzvpd')
ap.add_argument('--ballast', type=float, default=2800,
                help='MiB of device memory held during the second SCF of a pair')
ap.add_argument('--conv', type=float, nargs='*', default=[1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14],
                help='conv_tol of the SCFs (1e-9 is the default of the SCF); the last one, without ballast, is the '
                     'reference of the comparisons')
ap.add_argument('--k-ranges', action='store_true',
                help="first the cheap model's first energy against the ranges of its K")
ap.add_argument('--save', default=None, help='the densities [2 or 1,nao,nao] to this .npz file')
opts = ap.parse_args()

head, tail = ts_example.edited(mol=opts.mol, charge=opts.charge, spin=opts.spin, basis=opts.basis)
ns = ts_example.definitions(head)
mol = ns['mol']
MIB = 2**20
LOG = mol.stdout.name
print('%s, %s, %d atoms, %d functions; the SCF\'s lines are read from %s' % (
    os.path.basename(opts.mol), opts.basis, mol.natm, mol.nao, LOG))


held = []


def hold_ballast(mib):
    '''mib MiB of the device held until release_ballast()'''
    cp.get_default_memory_pool().free_all_blocks()
    if mib:
        held.append(cp.cuda.memory._malloc(int(mib * MIB)))


def release_ballast():
    held.clear()
    cp.get_default_memory_pool().free_all_blocks()


def free_now():
    return cp.cuda.Device().mem_info[0] + cp.get_default_memory_pool().free_bytes()


# ---- the cheap model's first energy against the ranges of grid points of its K ----
def k_ranges():
    from gpu4pyscf.scf import two_level
    mf = ns['make_mf'](mol)
    mf.verbose = 0

    def model(dtype=None):
        cheap = two_level.cheap_scf(mf)
        cheap.verbose = cheap.with_sgx.verbose = 0
        if dtype:
            cheap.with_sgx.kernel_dtype = dtype
        return cheap

    cheap = model()
    dm = cp.asarray(cheap.get_init_guess(mol, cheap.init_guess))
    sgx = cheap.with_sgx
    sgx.build()
    npts, blk = sgx.size, sgx.blksize
    print('\nThe first energy of the cheap model (the density of the initial guess); its K on the SGX grid of %d '
          'points, kernels in %s precision' % (npts, 'single' if sgx.kernel_dtype == 'float' else sgx.kernel_dtype))

    def forced(nranges):
        n = -(-(-(-npts // nranges)) // blk) * blk
        return [(c0, min(c0 + n, npts)) for c0 in range(0, npts, n)]

    def energy(cheap, ranges=None):
        '''The energy, and the ranges its K was summed over (forced, or the code's own at that moment)'''
        took = []
        own = cheap.with_sgx._batches

        def batches(grad=False):
            took.append(ranges if ranges is not None else own(grad))
            return took[-1]
        cheap.with_sgx._batches = batches
        e = float(cheap.energy_tot(dm))
        del cheap.with_sgx._batches
        return e, took[-1]

    ref = None
    print('single precision, the ranges forced:')
    for nranges in (1, 1, 2, 3, 4, 6, 8):
        e, r = energy(cheap, forced(nranges))
        ref = e if ref is None else ref
        print('  %d range(s) of %5d points: E = %.12f   E - E(1 range) = %9.2e'
              % (len(r), r[0][1] - r[0][0], e, e - ref))
    print('double precision, the ranges forced:')
    cheapd = model('double')
    for nranges in (1, 2, 3, 8):
        e, r = energy(cheapd, forced(nranges))
        print('  %d range(s): E = %.12f   E - E(single precision, 1 range) = %9.2e' % (len(r), e, e - ref))
    cheapd = None
    print('single precision, the ranges the code takes (a fifth of the free device memory for the arrays of a range):')
    for ballast in (0, 2300, 2600, 2700, 2800, 2900):
        hold_ballast(ballast)
        c = model()
        c.with_sgx.build()
        f = free_now()
        e, r = energy(c)
        print('  ballast %4d MiB, %4.0f MiB free: %d range(s) of %5d points: E = %.12f   E - E(1 range) = %9.2e'
              % (ballast, f / MIB, len(r), r[0][1] - r[0][0], e, e - ref))
        c = None
        release_ballast()


# ---- the SCFs ----
def scf(conv, ballast):
    hold_ballast(ballast)
    mf = ns['make_mf'](mol)
    mf.conv_tol = conv
    mol.stdout.flush()
    pos = os.path.getsize(LOG)
    t0 = time.perf_counter()
    e = float(mf.kernel())
    cp.cuda.Device().synchronize()
    t = time.perf_counter() - t0
    mol.stdout.flush()
    with open(LOG) as f:
        f.seek(pos)
        lines = [x for x in f.read().splitlines() if x.startswith(('init E', 'reference', 'two-level SCF: '))]
    dm = cp.asnumpy(mf.make_rdm1())
    ok = bool(mf.converged)
    mf = None
    release_ballast()
    return e, t, lines, dm.reshape(-1, mol.nao, mol.nao), ok


# ---- the difference of two densities as an orbital rotation ----
s = mol.intor('int1e_ovlp')
w, v = np.linalg.eigh(s)
s_half = (v * w**.5) @ v.T
s_mhalf = (v / w**.5) @ v.T
ao = mol.aoslice_by_atom()


def atoms(c):
    q = c * (s @ c)
    return ' '.join('%s%d %.2f' % (mol.atom_symbol(i), i, q[p0:p1].sum()) for i, (_, _, p0, p1) in enumerate(ao)
                    if abs(q[p0:p1].sum()) > .1)


def rotation(d, d0):
    '''The norm of d - d0 in the overlap metric, and per spin the occupied-virtual block of the difference: its norm,
    the share of its largest singular value, and the atoms of that pair of orbitals (Mulliken populations)'''
    total = 0.
    parts = []
    for x in range(len(d0)):
        p0 = s_half @ d0[x] @ s_half
        if len(d0) == 1:
            p0 = p0 * .5
        e, u = np.linalg.eigh(p0)
        nocc = int(round(e.sum()))
        uo, uv = u[:, -nocc:], u[:, :-nocc]
        dp = s_half @ (d[x] - d0[x]) @ s_half
        if len(d0) == 1:
            dp = dp * .5
        total += (dp**2).sum()
        a, sig, bt = np.linalg.svd(uo.T @ dp @ uv, full_matrices=False)
        parts.append('%s %.2e, %2.0f%% of it one pair of orbitals (%s -> %s)' % (
            ('alpha', 'beta')[x] if len(d0) == 2 else 'ov', (sig**2).sum()**.5, 100 * sig[0]**2 / (sig**2).sum(),
            atoms(s_mhalf @ uo @ a[:, 0]), atoms(s_mhalf @ uv @ bt[0])))
    return total**.5, parts


if opts.k_ranges:
    k_ranges()

res = {}
for conv in opts.conv:
    for ballast in (0, opts.ballast):
        e, t, lines, dm, ok = scf(conv, ballast)
        res[conv, ballast] = (e, dm)
        print('\nconv_tol %g, ballast %d MiB: E = %.12f  converged %s  %.1f s' % (conv, ballast, e, ok, t))
        for x in lines:
            print('   ', x[:170])
    (e0, d0), (e1, d1) = res[conv, 0], res[conv, opts.ballast]
    print('=> conv_tol %g, the whole card against the ballast: dE = %9.2e Eh, |dD| = %9.2e (overlap metric), largest '
          'element %9.2e' % (conv, e1 - e0, rotation(d1, d0)[0], abs(d1 - d0).max()))
    sys.stdout.flush()

if not opts.conv:
    sys.exit()
e_ref, d_ref = res[opts.conv[-1], 0]
print('\nAgainst the SCF of conv_tol %g on the whole card (E = %.12f): the difference of the energies, the norm of the '
      'difference of the densities in the overlap metric, its occupied-virtual block by spin' % (opts.conv[-1], e_ref))
for (conv, ballast), (e, d) in res.items():
    if (conv, ballast) == (opts.conv[-1], 0):
        continue
    norm, parts = rotation(d, d_ref)
    print('  conv_tol %-6g ballast %4d: dE = %9.2e Eh, |dD| = %8.2e' % (conv, ballast, e - e_ref, norm))
    for p in parts:
        print('      ' + p)
if opts.save:
    np.savez(opts.save, **{'%g_%d' % (conv, ballast): d for (conv, ballast), (e, d) in res.items()})
print('done')
