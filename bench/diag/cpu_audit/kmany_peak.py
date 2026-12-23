'''kmany_peak.py NAME ORB_NPZ [--nset N] [--level 1] [--max-memory MB]: one evaluation of the response's
seminumerical K of N density matrices given by their factors (sgx_jk.get_k_mo, as the CPHF calls it for the
perturbations of a Hessian): its time, the peak resident memory during the call (VmHWM, reset before it; MB of 1e6
bytes) and a checksum of the result. --max-memory: the limit the SGX object is given (the CPHF calls it with other
arrays resident; 8700 leaves caffeine the block of its Hessian at 12000).'''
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
p.add_argument('--nset', type=int, default=0); p.add_argument('--level', type=int, default=1)
p.add_argument('--max-memory', type=float, default=0)
a = p.parse_args()
mol, mf, mos, vir, _ = load(a.mol, a.orb, a.spin)
if a.max_memory:
    mf.max_memory = a.max_memory
sgx = rhf_hess._sgx_response_scf(mf, a.level, log_label=None).with_df
nset = a.nset or 3 * mol.natm
rng = numpy.random.default_rng(1)
mo = mf.mo_coeff if a.spin else [mf.mo_coeff]
fac = [numpy.einsum('pa,xai->xpi', v, rng.standard_normal((nset, v.shape[1], c.shape[1])) * 1e-2)
       for v, c in zip(vir, mos)]
args = (fac, mos, list(mo)) if a.spin else (fac[0], mos[0], mo[0])
print(f'{mol.natm} atoms, {mol.nao} AOs, {lib.num_threads()} threads, {sgx.grids.weights.size} points, '
      f'{nset} densities{" per spin" if a.spin else ""}, max_memory {sgx.max_memory:.0f} MB', flush=True)
for it in range(2):
    open('/proc/self/clear_refs', 'w').write('5')     # VmHWM starts again from the resident memory
    before = status('VmRSS')
    t = time.perf_counter()
    k = sgx_jk.get_k_mo(sgx, *args)
    dt = time.perf_counter() - t
    ks = k if a.spin else [k]
    print(f'call {it + 1}: {dt:.1f} s; resident before {before:.0f} MB, peak during {status("VmHWM"):.0f} MB '
          f'(+{status("VmHWM") - before:.0f}); sum |K| {sum(abs(x).sum() for x in ks):.12e}, '
          f'K[0,3,2] {ks[0][0, 3, 2]:.12e}', flush=True)
    k = ks = None
