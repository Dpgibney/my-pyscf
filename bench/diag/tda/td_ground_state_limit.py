'''The TD gradient code with the amplitudes of a state scaled by 1e-7 against the ground-state gradient: the terms
of the amplitudes are bilinear in them (the Z-vector's right-hand side too), so what is left are the ground state's
terms, to 1e-14 of the excited state's. On fixed grids and with grid_response on both gradients: the e_xc[rho0]
part of the TD grid response, and for VV10 functionals the ground-state energy part of the VV10 response, against
the ground-state code's grid response. Water in 6-31G and its cation (UKS), grids (75,302), no pruning, the SCF at
conv_tol 1e-13.

With VV10 on the CPU it also gives the size of the term that PySCF's ground-state VV10 grid response
(grad.rks.get_nlc_vxc_full_response) had and the energy has not, until the fork's fix of 2026-12-14 (upstream has it
still): the code subtracted beta/2 from the energy density of every point after numint._vv10nlc, also of the points
below that function's density cutoff (1e-8), whose energy density it set to zero, which added -beta rho dw for each
of them. With the fix the two codes agree to 1e-14; a tree without it differs from the TD code by that term.

  td_ground_state_limit.py [--gpu] [--xc m06l,wb97x-v] [--nlcgrids 26,110]
'''
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--gpu', action='store_true')
p.add_argument('--xc', default='m06l,wb97x-v')
p.add_argument('--nlcgrids', default='26,110')
p.add_argument('--scale', type=float, default=1e-7)
args = p.parse_args()

import pyscf
from pyscf import gto, dft
if args.gpu:
    import gpu4pyscf
    print('gpu4pyscf from', gpu4pyscf.__file__, flush=True)
else:
    from pyscf import lib
    print('pyscf from', pyscf.__file__, 'threads', lib.num_threads(), flush=True)


def asnumpy(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


def below_cutoff_term(mf):
    '''-beta sum_g rho_g dw_g/dR [natm,3] over the points of mf.nlcgrids below numint._vv10nlc's cutoff (1e-8)'''
    from pyscf.hessian import rks as rks_hess
    mol = mf.mol
    ni = mf._numint
    grids = mf.nlcgrids
    xc = mf.xc if ni.libxc.is_nlc(mf.xc) else mf.nlc
    nlc_pars = ni.nlc_coeff(xc)[0][0]
    beta = 0.03125 * (3.0 / nlc_pars[0]**2)**0.75
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    rho = ni.eval_rho(mol, ni.eval_ao(mol, grids.coords, deriv=0), dm, xctype='LDA')
    low = (rho < 1e-8) & (grids.weights != 0)
    table = rks_hess._becke_radii_table(mol, grids)
    dw = rks_hess._becke_weight_derivs(mol, grids, 0, None, None, True, table)[0]
    return -beta * dw[:, :, low].dot(rho[low]), int(np.count_nonzero(low))


atom = [['O', (0, 0, 0)], ['H', (0, -0.757, 0.587)], ['H', (0, 0.757, 0.587)]]
s = args.scale
for xc in args.xc.split(','):
    for charge, spin in ((0, 0), (1, 1)):
        mol = gto.M(atom=atom, basis='6-31g', charge=charge, spin=spin, verbose=0)
        mf = (dft.RKS if spin == 0 else dft.UKS)(mol, xc=xc)
        mf.grids.atom_grid = (75, 302)
        mf.nlcgrids.atom_grid = tuple(int(n) for n in args.nlcgrids.split(','))
        mf.small_rho_cutoff = 0
        mf.conv_tol = 1e-13
        if args.gpu:
            mf = mf.to_gpu()
        mf.kernel()
        assert mf.converged
        td = mf.TDA()
        td.nstates = 2
        td.kernel()
        x, y = td.xy[0]
        if spin == 0:
            xy = (x * s, y * s if not np.isscalar(y) else 0)
        else:
            xy = ((x[0] * s, x[1] * s), (0, 0))
        out = []
        for gr in (False, True):
            gs = mf.nuc_grad_method()
            gs.grid_response = gr
            g_gs = asnumpy(gs.kernel())
            tdg = td.nuc_grad_method()
            tdg.grid_response = gr
            if spin == 0:
                g_td = asnumpy(tdg.grad_elec(xy, True)) + asnumpy(gs.grad_nuc())
            else:
                g_td = asnumpy(tdg.grad_elec(xy)) + asnumpy(gs.grad_nuc())
            out.append(f'grid_response {gr}: max |TD - ground state| {abs(g_td - g_gs).max():.2e}, '
                       f'sum over the atoms {abs(g_td.sum(axis=0)).max():.1e}')
            if gr and not args.gpu and mf.do_nlc():
                t, n = below_cutoff_term(mf)
                out.append(f'the term -beta rho dw of the {n} points below 1e-8 (in the ground-state code until the '
                           f'fix of 2026-12-14): max {abs(t).max():.2e}')
        print(f'{xc} charge {charge}: ' + '; '.join(out), flush=True)
