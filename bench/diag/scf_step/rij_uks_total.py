'''The fitted Coulomb term of an unrestricted calculation: the two spin densities as two (what the hybrid UKS Fock
build and the UKS gradient ask for; they then add the two results) against their sum as one. The J matrix and the J
gradient are linear in the density, so the sum is all either needs. Times both and prints the difference.
Usage: rij_uks_total.py XYZ|NAME --load PREFIX --spin S [--charge 0] [--basis def2-tzvpd] [--repeat 3]'''
import argparse, time
import numpy
import pyscf
from pyscf import gto, dft, df, lib
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=1)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--load', required=True)
p.add_argument('--repeat', type=int, default=3); p.add_argument('--out', default='.')
a = p.parse_args()
T0 = time.perf_counter()


def say(msg):
    print(f'>>> [{time.perf_counter() - T0:7.1f} s, {lib.current_memory()[0] / 1e3:5.1f} GB] {msg}', flush=True)


mol = gto.M(atom=getattr(molecules, a.mol, a.mol), basis=a.basis, charge=a.charge, spin=a.spin, verbose=0)
mf = dft.UKS(mol, xc='wb97m-v').RIJCOSX(auxbasis=df.aug_etb(mol))
z = numpy.load(a.load + '.npz')
mf.mo_coeff, mf.mo_occ = z['mo_coeff'], z['mo_occ']
dm = mf.make_rdm1()
say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads; {mol.natm} atoms, {mol.nao} AOs, UKS')
mf.build()


def best(fn):
    out, ts = None, []
    for _ in range(a.repeat):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return out, min(ts)


# the Fock build's J
mf.get_j(mol, dm[0] + dm[1])   # the engine's data, once
vj2, t2 = best(lambda: mf.get_j(mol, dm))
vj1, t1 = best(lambda: mf.get_j(mol, dm[0] + dm[1]))
say(f'J of the Fock build: two densities {t2:.2f} s, their sum {t1:.2f} s ({t1 / t2:.2f}); largest difference of the '
    f'J matrix {abs(vj2[0] + vj2[1] - vj1).max():.1e}')

# the gradient's J
# (the SGX gradient's own get_jk takes the density of its SCF whatever it is given: the fitted J below it)
from pyscf.sgx.grad import rhf as sgx_grad_rhf  # noqa: E402
g = mf.Gradients()
dfg = super(sgx_grad_rhf._GradientsMixin, g)
gj2, s2 = best(lambda: dfg.get_jk(mol, dm, 1, with_j=True, with_k=False)[0])
gj1, s1 = best(lambda: dfg.get_jk(mol, dm[0] + dm[1], 1, with_j=True, with_k=False)[0])
d = abs(gj2[0] + gj2[1] - gj1).max()
aux2, aux1 = getattr(gj2, 'aux', None), getattr(gj1, 'aux', None)
daux = None
if aux2 is not None and aux1 is not None:
    aux2, aux1 = numpy.asarray(aux2), numpy.asarray(aux1)
    daux = abs(aux2.reshape(-1, mol.natm, 3).sum(axis=0) - aux1.reshape(-1, mol.natm, 3).sum(axis=0)).max()
say(f'J of the gradient: two densities {s2:.2f} s, their sum {s1:.2f} s ({s1 / s2:.2f}); largest difference of the '
    f'derivative matrices {d:.1e}' + (f', of the auxiliary-basis term {daux:.1e} (shapes {aux2.shape}, {aux1.shape})'
                                      if daux is not None else ''))
say(f'total {time.perf_counter() - T0:.0f} s')
