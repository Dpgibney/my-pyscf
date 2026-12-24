'''The two largest parts of a CPHF cycle, each alone: the XC-kernel response and the seminumerical exchange (SGX K)
of all perturbations of a Hessian, evaluated once on its converged first-order orbitals (audit_profile.py
--save-cphf) with the orbitals of its SCF (--save), as scf._response_functions' vind_mo calls them (the fused
kernels from the factors, NumInt's rks_fxc_mo / uks_fxc_mo, and SGX.get_k_mo on the grids and with the screening
of hessian.rhf._sgx_response_scf). For each: its time (the last of --repeat calls), SGX K's own split (AO values,
F = X D, G = A F, K = X^T w G), and the size of the response in the measure of the CPHF solver, the norm of the
virtual block divided by the orbital energy differences (the solver stops at cphf_residual_tol = 1e-4).
With --save the responses are stored, and with --ref a run is compared with stored ones in the same measure:
the error of another build or of a single-precision variant against double precision.
Usage: response_parts.py OUTDIR XYZ|NAME --orb NPZ (--cphf PREFIX | --random N) [--spin 0] [--basis def2-tzvpd] [--parts xc,k]
           [--repeat 2] [--save PREFIX] [--ref PREFIX] [--nset N] [--single xc] [--xc-rows A] [--xc-sets]
           [--k-round all,16,8] [--xc-level 2] [--k-level 1]
  --xc-level L  the XC response on grids of level L in place of the response grids of the examples (level 2):
                with --ref of a run on those, what a cheaper model of the trial vectors with this grid would
                leave for a two-level solver to correct, in its measure
  --k-level L   the same for the seminumerical exchange, on SGX grids of level L in place of 1
  --random N    in place of a stored solution: N first-order orbitals with random virtual-occupied blocks
                divided by the orbital energy differences (for the times and for the rounding errors of a
                basis at a size without a stored Hessian)
  --nset N      the first N perturbations only
  --single xc   the XC response with matrix products in single precision (the keyword single of rks_fxc_mo /
                uks_fxc_mo)
  --xc-rows A   with --single xc: the AO rows of numint.single_precision_rows(mo_coeff, A) stay in double
                precision (0: all of them; without it none)
  --xc-sets     with --single xc: the perturbations that numint.single_precision_sets (with A, or its default)
                does not admit go through the kernel in double precision, as the response functions call it
  --k-round L   what single precision would do to SGX K at the least, without a kernel for it: after the K of
                the kernels as they are, the K with G (the integrals contracted with F on each point) rounded to
                single precision when the double-precision kernel has made it, for each entry of the list L:
                "all" for every AO row of G, a number A for all rows but those of single_precision_rows(mo_coeff,
                A). The error of each against the unrounded K. A kernel that contracted in single precision
                would add the rounding of its integrals and of its sums to that.
No SCF is run and nothing but these responses is evaluated (no J, VV10 or solvent).'''
import argparse, ctypes, os, time
import numpy
from pyscf import gto, dft, lib
from pyscf.dft import numint
from pyscf.hessian import rhf as rhf_hess
import molecules

p = argparse.ArgumentParser()
p.add_argument('out'); p.add_argument('mol'); p.add_argument('--orb', required=True)
p.add_argument('--cphf'); p.add_argument('--random', type=int); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--xc', default='wb97m-v')
p.add_argument('--parts', default='xc,k'); p.add_argument('--repeat', type=int, default=2)
p.add_argument('--save'); p.add_argument('--ref'); p.add_argument('--nset', type=int)
p.add_argument('--single', default='', choices=('', 'xc'))
p.add_argument('--xc-rows', type=float); p.add_argument('--k-round'); p.add_argument('--xc-sets', action='store_true')
p.add_argument('--xc-level', type=int, default=2); p.add_argument('--k-level', type=int, default=1)
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
atom = getattr(molecules, a.mol.upper(), None) or a.mol
mol = gto.M(atom=atom, basis=a.basis, spin=a.spin, verbose=4, output=os.path.join(a.out, 'pyscf.out'))
UKS = a.spin != 0
single = [s for s in a.single.split(',') if s]

# the model of examples/wb97mv_hessian.py without its solvent, which these two responses do not see
mf = (dft.UKS if UKS else dft.RKS)(mol, xc=a.xc)
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
mf.small_rho_cutoff = 1e-7
mf.set_second_grids(a.xc_level)
mf.set_second_nlcgrids(1)
z = numpy.load(a.orb if a.orb.endswith('.npz') else a.orb + '.npz')
mf.mo_coeff, mf.mo_occ, mf.mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
mf.e_tot, mf.converged = float(z['e_tot']), True
mo_coeff, mo_occ, mo_energy = ((mf.mo_coeff, mf.mo_occ, mf.mo_energy) if UKS else
                               (mf.mo_coeff[None], mf.mo_occ[None], mf.mo_energy[None]))
nspin = len(mo_coeff)
mocc = [numpy.asarray(mo_coeff[s][:,mo_occ[s] > 0], order='C') for s in range(nspin)]
nocc = [c.shape[1] for c in mocc]
tags = 'ab' if UKS else ['']
if a.random:
    # no stored solution: first-order orbitals with random virtual-occupied blocks over the orbital energy
    # differences, for the times and for the rounding errors of a basis (not those of a CPHF solution)
    numpy.random.seed(7)
    mo1 = []
    for s in range(nspin):
        x = numpy.zeros((a.random, mo_coeff[s].shape[1], nocc[s]))
        vir = mo_occ[s] == 0
        x[:,vir] = (numpy.random.rand(a.random, vir.sum(), nocc[s]) - .5) / (
            mo_energy[s][vir][:,None] - mo_energy[s][~vir])
        mo1.append(lib.einsum('pa,kai->kpi', mo_coeff[s], x))
else:
    mo1 = [numpy.load(f'{a.cphf}_mo1{t}.npy') for t in tags]      # mo_coeff x, [natm,3,nao,nocc] of each spin
nao = mo_coeff[0].shape[0]
mo1 = [m.reshape(-1, nao, m.shape[-1])[:a.nset] for m in mo1]
nset = len(mo1[0])
# hessian.rhf.gen_vind: the factors of a restricted reference times 2 for the double occupancy
fac = [numpy.ascontiguousarray(m if UKS else m * 2) for m in mo1]
print(f'{a.mol}: {mol.natm} atoms, {nao} AOs, occupied {nocc}, {"UKS" if UKS else "RKS"} {a.xc}/{a.basis}, '
      f'{nset} perturbations, {lib.num_threads()} threads, single precision: {single or "none"}', flush=True)

e_ai = [(mo_energy[s][mo_occ[s] == 0][:,None] - mo_energy[s][mo_occ[s] > 0]) for s in range(nspin)]
# the orbital coefficients of the first-order orbitals, and what numint.single_precision_sets tests: the norm of
# their AO coefficients over that of their orbital coefficients (1 in an orthonormal basis)
s1e = mol.intor_symmetric('int1e_ovlp')
xmo = [lib.einsum('pa,pq,kqi->kai', mo_coeff[s], s1e, mo1[s]) for s in range(nspin)]
ratio = numpy.sqrt(sum((m**2).sum(axis=(1,2)) for m in mo1) / sum((x**2).sum(axis=(1,2)) for x in xmo))
print(f'  |AO coefficients| / |orbital coefficients| of the first-order orbitals: {ratio.min():.2f} to '
      f'{ratio.max():.2f}, median {numpy.median(ratio):.2f}', flush=True)


def measure(v):
    '''The norm of each perturbation's virtual blocks over the orbital energy differences'''
    return numpy.sqrt(sum(numpy.linalg.norm((v[s][:,mo_occ[s] == 0] / e_ai[s]).reshape(nset, -1), axis=1)**2
                          for s in range(nspin)))


def report(name, v, dt, extra=''):
    size = measure(v)
    line = f'  {name}: {dt:.2f} s{extra}; response / (e_a - e_i): largest norm {size.max():.3e}'
    if a.ref:
        ref = [numpy.load(f'{a.ref}_{name}{t}.npy')[:nset] for t in tags]
        d = measure([v[s] - ref[s] for s in range(nspin)])
        rel = max(abs(v[s] - ref[s]).max() for s in range(nspin)) / max(abs(r).max() for r in ref)
        line += (f'; against {a.ref}: largest {d.max():.2e}, median {numpy.median(d):.2e} '
                 f'(largest element difference {rel:.1e} of the largest element)')
    print(line, flush=True)
    if a.save:
        for s, t in enumerate(tags):
            numpy.save(f'{a.save}_{name}{t}.npy', v[s])


parts = a.parts.split(',')
if 'xc' in parts:
    # scf._response_functions: the kernel on the response grids and the fused kernels of the factors
    ni = mf._numint
    grids = mf.second_grids
    if grids.coords is None:
        grids.build(with_non0tab=True)
    xctype = ni._xc_type(mf.xc)
    t = time.perf_counter()
    if UKS:
        rho0, vxc, fxc = ni.cache_xc_kernel(mol, grids, mf.xc, mf.mo_coeff, mf.mo_occ, 1)
    else:
        rho0, vxc, fxc = ni.cache_xc_kernel(mol, grids, mf.xc, mf.mo_coeff, mf.mo_occ, 0)
    rho0 = vxc = None
    max_memory = max(2000, mf.max_memory * .8 - lib.current_memory()[0])
    fused = numint._fused_xc_mo(ni, mol, grids, xctype, max_memory, spin=1 if UKS else 0)
    assert fused is not None
    print(f'XC kernel on the response grid: {grids.weights.size} points, {time.perf_counter() - t:.1f} s; '
          f'{xctype}, fxc {fxc.shape}', flush=True)
    xc_single = {}
    if 'xc' in single:
        xc_single['single'] = True
        if a.xc_rows is not None:
            rows = numint.single_precision_rows(list(mo_coeff), a.xc_rows)
            xc_single['single'] = rows
            print(f'  single_precision_rows({a.xc_rows:g}): {int(rows.sum())} of {rows.size} AO rows in double precision',
                  flush=True)
        if a.xc_sets:
            sets = numint.single_precision_sets(mo1 if UKS else mo1[0], xmo if UKS else xmo[0], a.xc_rows)
            xc_single['single_sets'] = sets
            print(f'  single_precision_sets: {int(sets.sum())} of {sets.size} perturbations in single precision',
                  flush=True)
    for i in range(a.repeat):
        v = [numpy.zeros((nset, mo_coeff[s].shape[1], nocc[s])) for s in range(nspin)]
        t = time.perf_counter()
        if UKS:
            fused.uks_fxc_mo(ni, xctype, fxc, fac, mocc, list(mo_coeff), mocc, v, **xc_single)
        else:
            fused.rks_fxc_mo(ni, xctype, fxc, fac[0], mocc[0], mo_coeff[0], mocc[0], v[0], **xc_single)
        dt = time.perf_counter() - t
    report('xc', v, dt, f' ({dt / nset:.3f} s a perturbation)')
    fxc = fused = v = None

if 'k' in parts:
    # the Hessian's response SCF object (HessianBase.sgx_response, level 1, RI-J in aug_etb) and its K as
    # _gen_rhf_response / _gen_uhf_response take it for wB97M-V: both ranges from one evaluation
    mf_r = rhf_hess._sgx_response_scf(mf, a.k_level, 'aug_etb')
    sgx = mf_r.with_df
    sgx.verbose = 6         # the debug1 line with the split of _get_k_only_many, into pyscf.out
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    assert omega != 0 and alpha != 0 and hyb != 0 and sgx.mixed_range_ok()
    tol = mf_r.direct_scf_tol

    def k_response():
        if UKS:
            v = sgx.get_k_mo(fac, mocc, list(mo_coeff), tol, omega, mix=(hyb, alpha - hyb))
        else:
            v = [sgx.get_k_mo(fac[0], mocc[0], mo_coeff[0], tol, omega, mix=(hyb, alpha - hyb))]
        assert v is not None and v[0] is not None
        # as the response adds it: -1/2 K of the doubled factors, or -K of each spin
        return [x * (-1 if UKS else -.5) for x in v]

    for i in range(a.repeat):
        t = time.perf_counter()
        v = k_response()
        dt = time.perf_counter() - t
    split = ''
    with open(os.path.join(a.out, 'pyscf.out')) as f:
        lines = [line for line in f if 'sgX K of' in line]
    if lines:
        split = ' [' + lines[-1].split('(wall):')[1].strip() + ']'
    report('k', v, dt, f' ({dt / nset:.3f} s a perturbation, {sgx.grids.weights.size} points){split}')

    if a.k_round:
        from pyscf.sgx import sgx_jk
        libcvhf = sgx_jk._vhf.libcvhf
        kernel = libcvhf.SGXnr_direct_k_many_groups
        kept = [None]       # the AO rows of G that are not rounded (bool [nao]); None: all are rounded

        def rounding(cintor, c_fgs, c_gvs, c_nsets, ngroup, *args):
            '''The kernel, and then its G[g,i,x] of each group of densities rounded to single precision'''
            err = kernel(cintor, c_fgs, c_gvs, c_nsets, ngroup, *args)
            ng = int(ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_double))[gto.NGRIDS])
            for n in range(ngroup.value):
                g = numpy.ctypeslib.as_array(ctypes.cast(c_gvs[n], ctypes.POINTER(ctypes.c_double)),
                                             shape=(ng, nao, c_nsets[n]))
                # by 64 points: G takes most of the memory that the K is given
                for q0 in range(0, ng, 64):
                    blk = g[q0:q0+64]
                    if kept[0] is None:
                        blk[:] = blk.astype(numpy.float32)
                    else:
                        blk[:,~kept[0]] = blk[:,~kept[0]].astype(numpy.float32)
            return err

        libcvhf.SGXnr_direct_k_many_groups = rounding
        try:
            for entry in a.k_round.split(','):
                if entry == 'all':
                    kept[0] = None
                    label = 'every AO row of G rounded'
                else:
                    kept[0] = numint.single_precision_rows(list(mo_coeff), float(entry)).astype(bool)
                    label = (f'the AO rows of G rounded but the {int(kept[0].sum())} of {nao} of '
                             f'single_precision_rows({entry})')
                d = measure([x - y for x, y in zip(k_response(), v)])
                print(f'  k, {label}: error largest {d.max():.2e}, median {numpy.median(d):.2e}', flush=True)
        finally:
            libcvhf.SGXnr_direct_k_many_groups = kernel
