"""The second derivatives of the grid weights in the XC Hessian with grid response (node1): for the atoms of a
geometry and the XC grid of examples/wb97mv_ts_gpu.py, sorted by atoms as the Hessian sorts it, the term
sum_g d2w_g/dAdB eps_g of every block of 4096 grid points, with random eps: as the Hessian had it
(get_d2weight_dAdB, the array [natm,natm,3,3,4096], then the contraction), with the contraction of that kernel in
sub-blocks (contract_d2weight_dAdB_by_array; contract_d2weight_dAdB itself before hessian/weight_deriv2.py) and with
contract_d2weight_dAdB (the atoms that share a grid point, weight_deriv2). Prints the time of each over the blocks
taken (every --every-th), the most that its arrays held at a time (the bytes that CuPy's pool had given out, counted
at every allocation and release, less those at the start of the loop), and the largest differences from the first
result. The tool runs with CuPy's own allocator, every array from the pool: gpu4pyscf's takes an array above 100 MB
from the device directly, which no hook of CuPy sees. No SCF: the weights depend on the atoms alone.
Usage: gr_weights.py [--mol FILE.xyz] [--atom-grid 99,590] [--every 8] [--max-bytes BYTES]"""
import argparse
import os
import sys
import time
import numpy
import cupy
from pyscf import gto
import gpu4pyscf
from gpu4pyscf.dft import gen_grid
from gpu4pyscf.hessian import rks as rks_hess
from gpu4pyscf.lib.cupy_helper import contract

ap = argparse.ArgumentParser()
ap.add_argument('--mol', default=None)
ap.add_argument('--atom-grid', default='99,590')
ap.add_argument('--every', type=int, default=8)
ap.add_argument('--max-bytes', type=float, default=None)
args = ap.parse_args()

# every array from the pool, for the count (gpu4pyscf.lib.cupy_helper.set_conditional_mempool_malloc is the other)
cupy.cuda.set_allocator(cupy.get_default_memory_pool().malloc)

atom = args.mol or 'C 0 0 0; N 1.19 0 0; H 0.486 1.042 0'
mol = gto.M(atom=atom, basis='sto-3g', spin=None, verbose=0)
grids = gen_grid.Grids(mol)
grids.atom_grid = tuple(int(x) for x in args.atom_grid.split(','))
grids.build(sort_grids_of_each_atom=True)
ngrids = grids.coords.shape[0]
blk = 4096
blocks = [(g0, min(g0 + blk, ngrids)) for g0 in range(0, ngrids, blk)][::args.every]
print(f'{os.path.dirname(gpu4pyscf.__file__)}: {args.mol or "HCN"}, {mol.natm} atoms, {ngrids} grid points in '
      f'{-(-ngrids // blk)} blocks, {len(blocks)} of them taken; [natm,natm,3,3,{blk}] is '
      f'{mol.natm**2 * 9 * blk * 8 / 2**20:.0f} MiB')
rng = numpy.random.default_rng(1)
eps = cupy.asarray(rng.standard_normal(ngrids))


class PoolPeak(cupy.cuda.MemoryHook):
    """The most bytes of the pool in use at a time, counted from the hook's start"""
    name = 'PoolPeak'

    def __init__(self):
        self.used = 0
        self.peak = 0

    def malloc_postprocess(self, device_id, size, mem_size, mem_ptr, pmem_id):
        self.used += mem_size
        self.peak = max(self.peak, self.used)

    def free_postprocess(self, device_id, mem_size, mem_ptr, pmem_id):
        self.used -= mem_size


def old(g0, g1):
    d2w = rks_hess.get_d2weight_dAdB(mol, grids, (g0, g1))
    return contract('ABdDg,g->ABdD', d2w, eps[g0:g1])


def by_array(g0, g1):
    return rks_hess.contract_d2weight_dAdB_by_array(mol, grids, (g0, g1), eps[g0:g1], max_bytes=args.max_bytes)


def new(g0, g1):
    return rks_hess.contract_d2weight_dAdB(mol, grids, (g0, g1), eps[g0:g1], max_bytes=args.max_bytes)


results = {}
for name, f in (('get_d2weight_dAdB + contraction', old), ('contract_d2weight_dAdB_by_array', by_array),
                ('contract_d2weight_dAdB', new)):
    if not hasattr(rks_hess, name.split()[0]):
        continue
    try:
        f(*blocks[0])   # kernels
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.cuda.Device().synchronize()
        with PoolPeak() as peak:
            t0 = time.perf_counter()
            out = 0
            for g0, g1 in blocks:
                out = out + f(g0, g1)
            cupy.cuda.Device().synchronize()
            t = time.perf_counter() - t0
        results[name] = cupy.asnumpy(out)
        print(f'  {name}: {t:.2f} s for {len(blocks)} blocks ({t / len(blocks) * 1e3:.1f} ms each, '
              f'{t / len(blocks) * -(-ngrids // blk):.1f} s for the whole grid), its arrays '
              f'{peak.peak / 2**20:.0f} MiB at most')
    except Exception as e:  # out of memory, the int32 assertion
        print(f'  {name}: {type(e).__name__}: {str(e)[:200]}')
    out = None
    cupy.get_default_memory_pool().free_all_blocks()
    sys.stdout.flush()
names = list(results)
for name in names[1:]:
    a, b = results[names[0]], results[name]
    print(f'  {name} - {names[0]}: largest difference {abs(a - b).max():.3e} (largest element '
          f'{abs(a).max():.3e})')
