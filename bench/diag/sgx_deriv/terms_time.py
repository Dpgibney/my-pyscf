'''One evaluation of the terms of HessianBase.sgx_deriv from stored orbitals, timed, without a reference: the exchange
terms of sgx.sgx_hess.get_k_deriv on grid level LEVEL (the second derivatives and the products with the occupied
orbitals, the one pass a Hessian makes) and the RI-J Coulomb terms of df.hessian.rij.get_j_deriv (the second
derivatives, then the derivatives of J, the Hessian's two calls). For molecules whose exact terms take hours.
Usage: terms_time.py XYZ|NAME ORB_NPZ [--spin N] [--basis def2-tzvpd] [--level 2] [--aux aug_etb]'''
import argparse, sys, time
from pyscf import df, lib
from pyscf.hessian import rhf as rhf_hess
from pyscf.sgx import sgx_hess
from pyscf.df.hessian import rij
from common import load

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb')
p.add_argument('--spin', type=int, default=0); p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--level', type=int, default=2); p.add_argument('--aux', default='aug_etb')
a = p.parse_args()
mol, mf, mos, vir, (omega, alpha, hyb) = load(a.mol, a.orb, a.spin, a.basis)
natm, nao = mol.natm, mol.nao


def rss():
    return lib.current_memory()[0] / 1e3


sgx = rhf_hess._sgx_response_scf(mf, a.level, log_label=None).with_df
sgx.verbose = 4         # the progress lines
sgx.stdout = sys.stdout
print(f'{natm} atoms, {nao} AOs, {"UKS" if a.spin else "RKS"}/{a.basis}, occupied orbitals {[c.shape[1] for c in mos]}, '
      f'{lib.num_threads()} threads, max_memory {mf.max_memory:.0f} MB; SGX grid of level {a.level}: '
      f'{sgx.grids.weights.size} points', flush=True)
t0 = (time.process_time(), time.perf_counter())
# verbose 6: the driver's line on its parts (AO values, the integrals, the matrix products)
ek, kocc, _ = sgx_hess.get_k_deriv(sgx, mos, omega, (hyb, alpha - hyb), max_memory=mf.max_memory, verbose=6)
t1 = (time.process_time(), time.perf_counter())
print(f'exchange terms (ek and kocc): {t1[1] - t0[1]:.1f} s, CPU/wall {(t1[0] - t0[0]) / (t1[1] - t0[1]):.2f}; '
      f'max |ek| {abs(ek).max():.3f}, asymmetry {abs(ek - ek.transpose(1, 0, 3, 2)).max():.1e}; resident {rss():.1f} GB',
      flush=True)
ek = kocc = sgx = None

dm = sum(c.dot(c.T) for c in mos) * (1 if a.spin else 2)
auxmol = df.addons.make_auxmol(mol, rhf_hess._aug_etb(mol) if a.aux == 'aug_etb' else a.aux)
t0 = (time.process_time(), time.perf_counter())
ej = rij.get_j_deriv(mol, auxmol, dm, with_vj=False)[0]
t1 = (time.process_time(), time.perf_counter())
print(f'RI-J second derivatives ({auxmol.nao} auxiliary functions, {a.aux}): {t1[1] - t0[1]:.1f} s, CPU/wall '
      f'{(t1[0] - t0[0]) / (t1[1] - t0[1]):.2f}; max |ej| {abs(ej).max():.2f}; resident {rss():.1f} GB', flush=True)
# the derivatives of J as make_h1 takes them: added to the matrices of each atom, here one set that is overwritten
out = [[0] * 3]


class _Sink(list):
    '''out[ia][x] += v without keeping the matrices'''
    def __getitem__(self, ia):
        return out[0]


t0 = (time.process_time(), time.perf_counter())
rij.get_j_deriv(mol, auxmol, dm, with_ej=False, vj_out=[_Sink()])
t1 = (time.process_time(), time.perf_counter())
print(f'RI-J derivatives of J: {t1[1] - t0[1]:.1f} s, CPU/wall {(t1[0] - t0[0]) / (t1[1] - t0[1]):.2f}; '
      f'resident {rss():.1f} GB', flush=True)
