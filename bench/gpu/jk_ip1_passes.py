"""The Fock-matrix derivative integrals of J and K of a UKS Hessian (hessian.rhf._get_jk_ip1), for the model of
examples/wb97mv_ts_gpu.py at its converged SCF: the two calls of a range-separated hybrid (J and K, then the
long-range K)
  - with both spin densities in one pass over the integrals (the kernels' second density for K),
  - with a pass for each spin (rhf.JK_IP1_TWO_DENSITIES = False: what a library without the second density does,
    and what the Hessian did before it),
  - with one density, the sum of the two (the pass of a closed shell).
Prints the time of each, the device synchronized, and the largest differences between the first two results. The
passes with one density run the kernels as a closed-shell Hessian does: their time on a library that has the second
density, against the time of the same four passes on a library without it (hess.get_jk_ip1 in a report of
ts_audit.py on the tag perf-2026-12-06), is what the second density costs a pass that does not use it. Needs a GPU;
writes the example's output file to the current directory.

usage: jk_ip1_passes.py --mol FILE.xyz [--spin 1] [--basis def2-tzvpd] [--repeat 2]"""
import argparse
import os
import sys
import time
import cupy as cp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts_example import edited, definitions  # noqa: E402
from gpu4pyscf.hessian import rhf as rhf_hess  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--mol', required=True)
ap.add_argument('--spin', type=int, default=1)
ap.add_argument('--basis', default='def2-tzvpd')
ap.add_argument('--repeat', type=int, default=2)
args = ap.parse_args()

head, _ = edited(mol=args.mol, spin=args.spin, basis=args.basis)
ns = definitions(head)
mol = ns['mol']
mf = ns['make_mf'](mol)
mf.kernel()
dm = cp.asarray(mf.make_rdm1())
assert dm.shape == (2, mol.nao, mol.nao)
omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
has_two = rhf_hess.JK_IP1_TWO_DENSITIES
print('%s, %d atoms, %d functions, %s; omega %.2f; the library %s the second density' % (
    args.mol, mol.natm, mol.nao, mf.xc, omega, 'has' if has_two else 'does not have'), flush=True)


def passes(density):
    '''(J, K, long-range K), the seconds of the call for J and K and of that for the long-range K'''
    cp.cuda.get_current_stream().synchronize()
    t0 = time.perf_counter()
    vj, vk = rhf_hess._get_jk_ip1(mol, density, verbose=0)
    cp.cuda.get_current_stream().synchronize()
    t1 = time.perf_counter()
    with mol.with_range_coulomb(omega):
        vk_lr = rhf_hess._get_jk_ip1(mol, density, with_j=False, verbose=0)[1]
    cp.cuda.get_current_stream().synchronize()
    t2 = time.perf_counter()
    return (vj, vk, vk_lr), t1 - t0, t2 - t1


for rep in range(args.repeat):
    print('repeat %d' % rep)
    ref = None
    if has_two:
        rhf_hess.JK_IP1_TWO_DENSITIES = True
        ref, t_jk, t_lr = passes(dm)
        print('  both densities in one pass:  J and K %6.2f s, long-range K %6.2f s, together %6.2f s (2 passes)'
              % (t_jk, t_lr, t_jk + t_lr), flush=True)
    rhf_hess.JK_IP1_TWO_DENSITIES = False
    out, t_jk, t_lr = passes(dm)
    print('  a pass for each spin:        J and K %6.2f s, long-range K %6.2f s, together %6.2f s (4 passes)'
          % (t_jk, t_lr, t_jk + t_lr), flush=True)
    if ref is not None:
        print('  one pass against a pass for each spin: J within %.2e (largest element %.3f), K within %.2e (%.3f), '
              'long-range K within %.2e (%.3f)' % tuple(
                  float(x) for a, b in zip(ref, out) for x in (abs(a - b).max(), abs(b).max())), flush=True)
    ref = out = None
    rhf_hess.JK_IP1_TWO_DENSITIES = has_two
    out, t_jk, t_lr = passes(dm[0] + dm[1])
    print('  one density (the sum):       J and K %6.2f s, long-range K %6.2f s, together %6.2f s (2 passes)'
          % (t_jk, t_lr, t_jk + t_lr), flush=True)
    out = None
    cp.get_default_memory_pool().free_all_blocks()
