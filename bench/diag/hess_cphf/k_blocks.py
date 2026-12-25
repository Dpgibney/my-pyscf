'''k_blocks.py NAME ORB_NPZ [--spin 1] [--basis B] [--nset N] [--level 1] [--factors PREFIX] [--batches 1,2,4]
[--window N] [--dms]: the response's seminumerical K of N densities per spin with blocks of so many batches of
SGX_BLKSIZE grid points (0: all): the time, the peak resident memory of the call (VmHWM, reset before it; MB of 1e6
bytes) and the parts of it: what _get_k_only_many holds beside a block (sgx_jk._many_k_held) and the F and G of a
block. Also the AO pairs of a batch by the screening's bound and by the overlap bound that k_mo_memory takes.
--factors PREFIX: the first-order orbitals of a stored CPHF (audit_profile.py --save-cphf) as the factors of the
densities, at unit size; otherwise random ones. --window N: only N batches, from the middle of the grid. --dms: from
the density matrices, the form TDA takes. Run through bench/diag/cpu_audit/prun.sh.'''
import argparse
import os
import sys
import time
import numpy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../sgx_deriv'))
from pyscf import lib  # noqa: E402
from pyscf.hessian import rhf as rhf_hess  # noqa: E402
from pyscf.sgx import sgx_jk  # noqa: E402
from common import load  # noqa: E402


def status(key):
    for line in open('/proc/self/status'):
        if line.startswith(key):
            return int(line.split()[1]) * 1.024e-3


p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb'); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--nset', type=int, default=0)
p.add_argument('--level', type=int, default=1); p.add_argument('--factors')
p.add_argument('--batches', default='1,2,4,8'); p.add_argument('--window', type=int, default=0)
p.add_argument('--dms', action='store_true'); p.add_argument('--max-memory', type=float, default=14000)
a = p.parse_args()
mol, mf, mos, vir, (omega, alpha, hyb) = load(a.mol, a.orb, a.spin, a.basis)
mf.max_memory = a.max_memory
sgx = rhf_hess._sgx_response_scf(mf, a.level, log_label=None).with_df
nset = a.nset or 3 * mol.natm
nao, size = mol.nao, sgx_jk.SGX_BLKSIZE
mo = mf.mo_coeff if a.spin else [mf.mo_coeff]
noccs = [c.shape[1] for c in mos]
if a.factors:
    fac = [numpy.load(f'{a.factors}_mo1{t}.npy') for t in ('ab' if a.spin else [''])]
    fac = [f.reshape(-1, *f.shape[2:]) for f in fac]
    pick = numpy.linspace(0, len(fac[0]) - 1, nset).astype(int)      # perturbations over the whole molecule
    s = mol.intor('int1e_ovlp')
    norm = sum((lib.einsum('pa,xpi->xai', s.dot(v), f[pick])**2).sum(axis=(1, 2)) for f, v in zip(fac, vir))
    fac = [f[pick] / numpy.sqrt(norm)[:, None, None] for f in fac]
else:
    rng = numpy.random.default_rng(1)
    fac = [numpy.einsum('pa,xai->xpi', v, rng.standard_normal((nset, v.shape[1], c.shape[1])) * 1e-2)
           for v, c in zip(vir, mos)]
ngrids = sgx.grids.weights.size
dims = numpy.diff(mol.ao_loc_nr())
dims = numpy.tril(numpy.outer(dims, dims))
full = nao * (nao + 1) / 2
nsets = [(nset + 7) // 8 * 8] * len(noccs)
prange, get_loop_data = lib.prange, sgx_jk.SGXData.get_loop_data
nbatch = 0
start = (ngrids // size - a.window) // 2 * size


def forced(self, *args, **kwargs):
    out = list(get_loop_data(self, *args, **kwargs))
    if kwargs.get('with_pair_mask') is False:
        out[4] = min(ngrids, nbatch * size) if nbatch else ngrids
    return tuple(out)


def window(p0, p1, step):
    if a.window and (p0, p1) == (0, ngrids):
        return prange(start, start + a.window * size, step)
    return prange(p0, p1, step)


mix = (hyb, alpha - hyb)
with sgx._with_rsh_df(omega, mix) as rsh:
    sgx_jk._require_pjs(rsh, 1e-13)
    pairs = rsh._pjs_data._mbar_ij > 1e-13
    held = sgx_jk._many_k_held(mol, nsets, None if a.dms else noccs, pairs)
    print(f'{mol.natm} atoms, {nao} AOs, {lib.num_threads()} threads, {ngrids / size:.1f} batches of points'
          f'{f", {a.window} of them taken" if a.window else ""}, {nset} densities per spin; AO pairs above the '
          f'screening bound {(dims * pairs).sum() / full:.3f} of all, that overlap '
          f'{(dims * (mol.get_overlap_cond() < -numpy.log(1e-13))).sum() / full:.3f}', flush=True)
    if a.dms:
        dms = numpy.concatenate([lib.einsum('xpi,qi->xpq', f, c) for f, c in zip(fac, mos)])
        dms += dms.transpose(0, 2, 1)
        call = lambda: [sgx_jk._get_k_only_many(rsh, dms, 1, 1e-13)]                                  # noqa: E731
    elif a.spin:
        call = lambda: sgx.get_k_mo(fac, mos, list(mo), 1e-13, omega=omega, mix=mix)                  # noqa: E731
    else:
        call = lambda: [sgx.get_k_mo(fac[0], mos[0], mo[0], 1e-13, omega=omega, mix=mix)]             # noqa: E731
    sgx_jk.SGXData.get_loop_data, lib.prange = forced, window
    ref = None
    for nbatch in (int(x) for x in a.batches.split(',')):
        open('/proc/self/clear_refs', 'w').write('5')     # VmHWM starts again from the resident memory
        before = status('VmRSS')
        t = time.perf_counter()
        ks = call()
        dt = time.perf_counter() - t
        peak = status('VmHWM') - before
        ref = ref or [k.copy() for k in ks]
        block = 2 * (min(nbatch * size, ngrids) or ngrids) * nao * sum(nsets) * 8e-6
        print(f'blocks of {nbatch or "all"} batches: {dt:.2f} s, +{peak:.0f} MB during the call (held by the count '
              f'{held:.0f}, F and G {block:.0f}); max |dK| from the first '
              f'{max(abs(k - r).max() for k, r in zip(ks, ref)):.1e} of {max(abs(r).max() for r in ref):.1e}', flush=True)
