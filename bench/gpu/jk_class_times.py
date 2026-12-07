"""The time of each class of shell quartets in the derivative integrals of J and K of a Hessian (the second
derivatives of the energy, _partial_ejk_ip2, and the Fock-matrix derivatives, _get_jk_ip1), the device synchronized
after each class, with the features of the class: the data that jk_cost_fit.py fits the cost of the drivers'
progress lines to (hessian/rhf.py, _quartets_cost). UKS, the density of a PBE0 SCF. Needs a GPU.

usage: jk_class_times.py MOL.xyz SPIN BASIS OUT.json [PASSES [no-lr]]
    PASSES: the last pass is the one kept (default 2); no-lr: without the calls for the long-range K"""
import sys
import json
import time
import cupy as cp
import pyscf
from gpu4pyscf import dft
from gpu4pyscf.lib import logger
from gpu4pyscf.hessian import rhf as rhf_hess
from gpu4pyscf.scf.jk import _VHFOpt

xyz, spin, basis, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
passes = int(sys.argv[5]) if len(sys.argv) > 5 else 2     # the last pass is the one kept
long_range = (sys.argv[6] != 'no-lr') if len(sys.argv) > 6 else True
mol = pyscf.M(atom=xyz, basis=basis, spin=spin, verbose=4, output='/dev/null')
# a converged density (that of a guess has next to nothing on the diffuse functions, and the screening by the
# density drops their classes)
mf = dft.UKS(mol, xc='pbe0')
mf.grids.atom_grid = (50, 194)
mf.conv_tol = 1e-7
mf.kernel()
dm = cp.asarray(mf.make_rdm1())
assert dm.shape == (2, mol.nao, mol.nao)

orig_cost = rhf_hess._quartets_cost
class Cost(float):
    pass
def cost(uniq_l_ctr, task, npairs_ij, npairs_kl, deriv):
    c = Cost(orig_cost(uniq_l_ctr, task, npairs_ij, npairs_kl, deriv))
    c.feat = [[int(uniq_l_ctr[x,0]) for x in task], [int(uniq_l_ctr[x,1]) for x in task], int(npairs_ij),
              int(npairs_kl), deriv]
    return c
rhf_hess._quartets_cost = cost

runs = []
class Rec(logger.Progress):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cp.cuda.get_current_stream().synchronize()
        self._t = time.perf_counter()
        self.rows = []
        runs.append(self)
    def add(self, n=1):
        cp.cuda.get_current_stream().synchronize()
        t = time.perf_counter()
        self.rows.append(n.feat + [float(n), t - self._t])
        self._t = time.perf_counter()
        super().add(n)
logger.Progress = Rec

omega = 0.3
calls = {}
for rep in range(passes):
    del runs[:]
    t0 = time.perf_counter()
    vhfopt = _VHFOpt(mol).build()
    rhf_hess._partial_ejk_ip2(mol, dm, vhfopt, 1., .15, verbose=4)
    if long_range:
        with mol.with_range_coulomb(omega):
            vhfopt_lr = _VHFOpt(mol).build()
            rhf_hess._partial_ejk_ip2(mol, dm, vhfopt_lr, 0., .85, verbose=4)
    vj, vk = rhf_hess._get_jk_ip1(mol, dm, verbose=4)
    vj = vk = None
    if long_range:
        with mol.with_range_coulomb(omega):
            vk = rhf_hess._get_jk_ip1(mol, dm, with_j=False, verbose=4)[1]
        vk = None
    cp.cuda.get_current_stream().synchronize()
    print('pass %d: %.1f s' % (rep, time.perf_counter() - t0), flush=True)
    calls = [{'label': r.label, 'rows': r.rows} for r in runs]
json.dump({'mol': xyz, 'basis': basis, 'nao': int(mol.nao), 'natm': mol.natm, 'calls': calls}, open(out, 'w'))
for c in calls:
    print('%-55s %4d classes %8.2f s' % (c['label'], len(c['rows']), sum(r[-1] for r in c['rows'])))
