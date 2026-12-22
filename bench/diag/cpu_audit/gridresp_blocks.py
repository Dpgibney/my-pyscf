'''The grid-response term of the XC second derivatives (hessian.rks._get_exc_deriv2_grid_response) at several
block sizes: the term sizes its blocks of grid points by the memory left, and is mostly numpy on arrays of a
block. Times the tree's function for each --mem (the max_memory it is given, MB) from saved orbitals; the
results should agree to rounding.
Usage: gridresp_blocks.py XYZ|NAME ORB_NPZ [--spin 0] [--basis def2-tzvpd] [--mem 100,400,1500,9000]'''
import argparse, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb'); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--mem', default='100,400,1500,9000')
p.add_argument('--rho-cutoff', type=float, default=1e-7)
a = p.parse_args()

mol = gto.M(atom=getattr(molecules, a.mol.upper(), None) or a.mol, basis=a.basis, spin=a.spin, verbose=0)
uks = a.spin != 0
mf = (dft.UKS if uks else dft.RKS)(mol, xc='wb97m-v')
mf.grids.atom_grid = (99, 590)
mf.small_rho_cutoff = a.rho_cutoff
z = numpy.load(a.orb)
mo_coeff, mo_occ = z['mo_coeff'], z['mo_occ']
dm = mf.make_rdm1(mo_coeff, mo_occ)
mf.initialize_grids(mol, dm)
hobj = mf.Hessian()
nao = mol.nao
ao_deriv, nX, ncomp = 3, 10, 5
nspin = 2 if uks else 1
comp = (ao_deriv+1)*(ao_deriv+2)*(ao_deriv+3)//6
extra = (comp + nX*nspin + 6) * nao + mol.natm*3*(ncomp*nspin*2 + 4)
print(f'{mol.natm} atoms, {nao} AOs, {"UKS" if uks else "RKS"}, {lib.num_threads()} threads; XC grid '
      f'{mf.grids.weights.size} points', flush=True)
ref = None
for mem in [float(x) for x in a.mem.split(',')]:
    block_mem = rks_hess._xc_block_memory(mf, mem, ao_deriv, extra)
    blk = int(block_mem*1e6/((comp+1)*nao*8*56))
    blk = max(4, min(blk, mf.grids.weights.size//56+1, 1200)) * 56
    t = time.perf_counter()
    c = time.process_time()
    de2 = rks_hess._get_exc_deriv2_grid_response(hobj, mo_coeff, mo_occ, mem, dms=dm if uks else None)
    t = time.perf_counter() - t
    c = time.process_time() - c
    if ref is None:
        ref = de2
    print(f'max_memory {mem:6.0f} MB: blocks of {blk} points, {t:6.1f} s, CPU/wall {c / t:.2f}, against the '
          f'first {abs(de2 - ref).max():.1e}', flush=True)
