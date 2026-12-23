'''The time of sgx.sgx_hess.get_k_deriv from stored orbitals on grid level LEVEL: all of it, without the second
derivatives, and the second derivatives alone, with the driver's line on its parts (AO values and F in Python, the
C driver of the integrals and their contractions); with --blocks, for those numbers of batches of points per block
(a first run warms up).
Usage: kernel_parts.py XYZ|NAME ORB_NPZ [--spin N] [--level 2] [--blocks 1,4,16]'''
import argparse, time
from pyscf import lib
from pyscf.hessian import rhf as rhf_hess
from pyscf.sgx import sgx_hess
from common import load

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb')
p.add_argument('--spin', type=int, default=0); p.add_argument('--level', type=int, default=2)
p.add_argument('--blocks', default=None)
a = p.parse_args()
mol, mf, mos, vir, (omega, alpha, hyb) = load(a.mol, a.orb, a.spin)
sgx = rhf_hess._sgx_response_scf(mf, a.level, log_label=None).with_df
print(f'{mol.natm} atoms, {mol.nao} AOs, {lib.num_threads()} threads, {sgx.grids.weights.size} points', flush=True)
mix = (hyb, alpha - hyb)
if a.blocks is None:
    for kw in ({}, {}, dict(with_ek=False), dict(with_kocc=False)):
        t = time.perf_counter()
        sgx_hess.get_k_deriv(sgx, mos, omega, mix, verbose=6, **kw)
        print(f'{kw}: {time.perf_counter() - t:.1f} s', flush=True)
else:
    sgx_hess.BLOCK_MEMORY = 1e9
    sgx_hess.get_k_deriv(sgx, mos, omega, mix, max_memory=1e9)
    ref = None
    for nb in [int(x) for x in a.blocks.split(',')]:
        sgx_hess.BLOCK_BATCHES = nb
        t = time.perf_counter()
        ek, kocc, _ = sgx_hess.get_k_deriv(sgx, mos, omega, mix, max_memory=1e9)
        t = time.perf_counter() - t
        if ref is None:
            ref = (ek, kocc)
        print(f'{nb} batches of {sgx_hess.SGX_BLKSIZE} points per block: {t:.1f} s; against the first: ek '
              f'{abs(ek - ref[0]).max():.1e}, kocc {max(abs(x - y).max() for x, y in zip(kocc, ref[1])):.1e}', flush=True)
