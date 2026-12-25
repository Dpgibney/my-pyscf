'''block_rule.py XYZ|NAME ORB_NPZ [--spin 1] [--basis B] [--limits 8000,...] [--resident MB,MB]: how many atoms the
CPHF of a Hessian at the examples' settings (SMD water, sgx_response with RI-J in 'aug_etb') solves together under
these max_memory values (hessian.rhf._cphf_block_atoms), and for blocks of several sizes the parts of the count: the
XC passes, K with one batch of points, VV10, the solver's arrays and those of the perturbations solved before. From
stored orbitals; no response is evaluated, seconds. --resident: what the process holds where the response functions
are made and where the rule is evaluated (of a traced Hessian: this process holds less).'''
import argparse
from unittest import mock
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rhf as rhf_hess, uhf as uhf_hess
from pyscf.hessian.rks import vnlc_resp_mo_memory
from pyscf.sgx.sgx_jk import k_mo_memory
import molecules
p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb'); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--tol', type=float, default=1e-4)
p.add_argument('--limits', default='8000,10000,12000,14000,16000,20000,24000'); p.add_argument('--resident')
a = p.parse_args()
mol = gto.M(atom=getattr(molecules, a.mol.upper(), None) or a.mol, basis=a.basis, spin=a.spin, verbose=0)
z = numpy.load(a.orb)
natm = mol.natm
nao = mol.nao


def memory(fx, n, nsolved, nmos, noccs):
    return rhf_hess._cphf_memory(3 * n, 3 * nsolved, nao, nmos, noccs, a.tol, fx)


for limit in (float(x) for x in a.limits.split(',')):
    mf = (dft.UKS if a.spin else dft.RKS)(mol, xc='wb97m-v')
    mf.max_memory = limit
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.small_rho_cutoff = 1e-7
    mf = mf.SMD()
    mf.with_solvent.solvent = 'water'
    mf.set_second_grids(2)
    mf.set_second_nlcgrids(1)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
    hobj = mf.Hessian()
    hobj.sgx_response = True
    hobj.sgx_response_auxbasis = 'aug_etb'
    now = [float(x) for x in a.resident.split(',')] if a.resident else [lib.current_memory()[0]] * 2
    with mock.patch.object(lib, 'current_memory', lambda: (now[0], now[0])):
        fx = rhf_hess._cphf_response(hobj, (uhf_hess if a.spin else rhf_hess).gen_vind, None, mf.mo_coeff, mf.mo_occ,
                                     a.tol)[1][0]
    mos, occs = (mf.mo_coeff, mf.mo_occ) if a.spin else ([mf.mo_coeff], [mf.mo_occ])
    nmos, noccs = [c.shape[1] for c in mos], [int((o > 0).sum()) for o in occs]
    log = lib.logger.Logger(verbose=4)
    print(f'max_memory {limit:.0f}: ', end='', flush=True)
    with mock.patch.object(lib, 'current_memory', lambda: (now[1], now[1])):
        chosen = rhf_hess._cphf_block_atoms(natm, nao, nmos, noccs, a.tol, fx, limit, log)
    cell = dict(zip(fx.memory.__code__.co_freevars, (c.cell_contents for c in fx.memory.__closure__)))
    nothing = mock.Mock(memory=lambda n: 0)
    for n in sorted({natm, *(-(-natm // k) for k in (2, 3, 4, 6)), min(natm, 8)}, reverse=True):
        nset = 3 * n
        chunk = cell['fused'].mo_chunk(nset, sum(noccs))
        print(f'    {n:3d} atoms at a time{" *" if n == chosen else "  "}: solver {memory(nothing, n, 0, nmos, noccs):6.0f}, '
              f'solved before {memory(nothing, 0, natm - n, nmos, noccs):5.0f}; a response {fx.memory(nset):5.0f} '
              f'(XC in passes of {chunk} {cell["fused"].mo_memory(nset, sum(noccs)):5.0f}, '
              f'K {k_mo_memory(mol, nset, noccs):5.0f}, '
              f'VV10 {vnlc_resp_mo_memory(cell["mf"], nset, sum(noccs), cell["max_memory"]):5.0f}); '
              f'in all {memory(fx, n, natm - n, nmos, noccs):6.0f} + {now[1]:.0f} MB resident', flush=True)
