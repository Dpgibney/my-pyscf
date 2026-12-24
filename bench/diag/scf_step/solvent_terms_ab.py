'''The solvent's surface matrices, Fock term and gradient terms of a PySCF tree at a fixed density, for PCM (IEF-PCM,
C-PCM, SS(V)PE, COSMO) and SMD: numbers to compare between two trees (PYSCF_TREE of prun.sh), as a check that
rearrangements of these routines (the surface matrices by blocks of rows over the threads, the gradient's solver term in
one pass over the pairs of surface points) change no number.

    solvent_terms_ab.py OUT.npz             the arrays of this tree: for each method the matrices D and S, the Fock
                                            term, the solver, charge-potential and nuclear terms of the gradient, and
                                            the gradient terms of a second density (for which the gradient routines
                                            make the charges themselves)
    solvent_terms_ab.py --compare A.npz B.npz
    solvent_terms_ab.py --hash XYZ          the SMD surface of the molecule XYZ (no SCF): SHA-256 of the bytes of D
                                            and of S, to compare two trees at a size where the tree makes them over
                                            the threads ((H2O)2 fits in one block of the serial loop)

(H2O)2 in def2-SVPD at the density of a PBE gas-phase SCF.
'''
import hashlib
import sys
import time
import numpy

NAMES = ('D', 'S', 'Fock term', 'gradient: solver term', 'gradient: charges with the potential',
         'gradient: nuclei', 'gradient of a second density')


def compare(fa, fb):
    a, b = numpy.load(fa), numpy.load(fb)
    worst = 0.
    for k in a.files:
        x, y = a[k], b[k]
        method, i = k.rsplit('_', 1)
        d = abs(x - y).max()
        worst = max(worst, d / abs(x).max())
        print(f'{method:8s} {NAMES[int(i)]:38s} {str(x.shape):14s} largest {abs(x).max():.3e}  '
              f'largest difference {d:.2e}' + ('  (bitwise)' if numpy.array_equal(x, y) else ''))
    print(f'largest difference relative to the largest element of its array: {worst:.1e}')


def hashes(xyz):
    import pyscf
    from pyscf import gto, dft, lib
    from pyscf.solvent import pcm, smd
    mol = gto.M(atom=xyz, basis='sto-3g', spin=None, verbose=0)
    ws = (dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)).SMD().with_solvent
    ws.solvent = 'water'
    desc = ws.solvent_descriptors or smd.solvent_db[ws.solvent]
    radii_table = smd.smd_radii(desc[2]) if ws.radii_table is None else ws.radii_table
    surface = pcm.gen_surface(mol, rad=radii_table, ng=ws.sasa_ng)
    n = surface['grid_coords'].shape[0]
    t = time.perf_counter()
    D, S = pcm.get_D_S(surface, with_S=True, with_D=True)
    t = time.perf_counter() - t
    print(pyscf.__file__, lib.num_threads(), 'threads;', n, f'surface points; get_D_S {t:.2f} s')
    print('D', hashlib.sha256(D).hexdigest())
    print('S', hashlib.sha256(S).hexdigest())


def main(out):
    import pyscf
    from pyscf import gto, dft, lib
    from pyscf.solvent import pcm
    from pyscf.solvent.grad import pcm as pcm_grad, smd as smd_grad
    mol = gto.M(atom='''O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692;
                        O 0.2 2.9 0.3; H 0.9 3.3 0.8; H -0.5 3.4 0.1''', basis='def2-svpd', verbose=0)
    print(pyscf.__file__, lib.num_threads(), 'threads')
    dm = dft.RKS(mol, xc='pbe').run().make_rdm1()
    res = {}
    for method in ('SMD', 'IEF-PCM', 'C-PCM', 'SS(V)PE', 'COSMO'):
        if method == 'SMD':
            mf = dft.RKS(mol, xc='pbe').SMD()
            mf.with_solvent.solvent = 'water'
            solver = smd_grad.grad_solver
        else:
            mf = dft.RKS(mol, xc='pbe').PCM()
            mf.with_solvent.method = method
            mf.with_solvent.eps = 78.3553
            solver = pcm_grad.grad_solver
        ws = mf.with_solvent
        ws.build()
        D, S = pcm.get_D_S(ws.surface, with_S=True, with_D=True)
        e, v = ws._get_vind(dm)
        t = time.perf_counter()
        de_s = solver(ws, dm)
        de_qv = pcm_grad.grad_qv(ws, dm)
        de_n = pcm_grad.grad_nuc(ws, dm)
        t = time.perf_counter() - t
        dm2 = dm * 1.001
        de2 = solver(ws, dm2) + pcm_grad.grad_qv(ws, dm2) + pcm_grad.grad_nuc(ws, dm2)
        res[method] = (D, S, v, de_s, de_qv, de_n, de2)
        print(f'{method:8s} E {e:.12f}  {D.shape[0]} surface points  |solver term| {numpy.linalg.norm(de_s):.12f}  '
              f'|second| {numpy.linalg.norm(de2):.12f}  gradient terms {t:.2f} s', flush=True)
    numpy.savez(out, **{f'{m}_{i}': x for m, xs in res.items() for i, x in enumerate(xs)})


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        compare(*sys.argv[2:4])
    elif sys.argv[1] == '--hash':
        hashes(sys.argv[2])
    else:
        main(sys.argv[1])
