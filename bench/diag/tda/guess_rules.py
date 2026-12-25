"""Which states does upstream's TDA miss when it asks for the n lowest, and what do larger starting guesses cost?

For each molecule and method the full TDA matrix A gives the exact states. It is built from A.x of unit vectors in
small blocks: td.get_ab keeps the pair densities of all occupied-virtual pairs on the grid, several GB for uracil. TDA.kernel then runs as it is,
with A.x taken from that matrix instead of from integrals (the same solver, guess and tolerances, without the cost), for
n = 1 ... 8 states and different numbers of orbital gaps in the starting guess:

    n (upstream)   max(n, 5)   n + 4   2 n   4 n (Psi4's rule)

A run is wrong if one of its n energies is more than 1e-4 Eh above the exact one; "flagged" counts those of them that
the solver did not report as converged. Products: the A.x products of a run, summed over the molecules.

usage: PYTHONPATH=<pyscf tree with td.extra_guess> python guess_rules.py [--jobs N] [--list]
--list prints every wrong run of the first rule with n <= 3
"""
import argparse, itertools, multiprocessing, resource, sys, time
import numpy as np

HA = 27.211386245988
ring = lambda sym, r, k0=0: [(s, r*np.cos(np.pi/3*k + k0), r*np.sin(np.pi/3*k + k0), 0.) for k, s in enumerate(sym) if s]
MOLS = {
    'formaldehyde': 'O 0 0 .6; C 0 0 -.6; H 0 .94 -1.19; H 0 -.94 -1.19',
    'formamide': 'C -.158 .388 0; O -1.198 -.247 0; N 1.076 -.170 0; H -.150 1.486 0; H 1.180 -1.170 0; H 1.900 .400 0',
    'formic acid': 'C 0 .423 0; O -1.027 -.442 0; O 1.158 .108 0; H -.378 1.451 0; H -.646 -1.335 0',
    'glyoxal': 'C 0 .76 0; C 0 -.76 0; O 1.04 1.38 0; O -1.04 -1.38 0; H -1.0 1.24 0; H 1.0 -1.24 0',
    'ketene': 'C 0 0 0; C 0 0 1.31; O 0 0 2.47; H 0 .94 -.52; H 0 -.94 -.52',
    'acrolein': 'C -.1 .75 0; C 1.2 .4 0; C -1.15 -.27 0; O -2.35 -.02 0; H -.38 1.8 0; H 2 1.13 0; H 1.52 -.63 0; '
                'H -.83 -1.33 0',
    'imidazole': 'N 1.10 .28 0; C .28 1.32 0; N -1.01 .99 0; C -1.0 -.39 0; C .30 -.84 0; H 2.11 .28 0; H .64 2.34 0; '
                 'H -1.92 -.95 0; H .73 -1.84 0',
    'pyrrole': 'N 0 0 1.12; C 0 1.12 .33; C 0 -1.12 .33; C 0 .71 -.98; C 0 -.71 -.98; H 0 0 2.12; H 0 2.11 .77; H 0 -2.11 .77; '
               'H 0 1.36 -1.84; H 0 -1.36 -1.84',
    'pyridine': 'N 0 0 1.42; C 0 1.14 .72; C 0 -1.14 .72; C 0 1.2 -.67; C 0 -1.2 -.67; C 0 0 -1.38; H 0 2.06 1.3; '
                'H 0 -2.06 1.3; H 0 2.15 -1.18; H 0 -2.15 -1.18; H 0 0 -2.46',
    'benzene': ring('CCCCCC', 1.39) + ring('HHHHHH', 2.47),
    'pyrazine': ring('NCCNCC', 1.36) + [a for a in ring(['', 'H', 'H', '', 'H', 'H'], 2.42) if a],
    'uracil': 'N 0 1.39 0; H 0 2.40 0; C 1.203775 .695 0; O 2.260326 1.305 0; N 1.203775 -.695 0; H 2.078461 -1.2 0; '
              'C 0 -1.39 0; O 0 -2.61 0; C -1.203775 -.695 0; H -2.139083 -1.235 0; C -1.203775 .695 0; H -2.139083 1.235 0',
}
RULES = (('n', lambda n: n), ('max(n, 5)', lambda n: max(n, 5)), ('n + 4', lambda n: n + 4), ('2 n', lambda n: 2*n),
         ('4 n', lambda n: 4*n))
NMAX = 8
MAXMEM = 3.0   # GB of address space per process

def case(args):
    name, basis, xc = args
    lim = int(MAXMEM * 1e9)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))   # a run that needs more fails instead of filling the machine
    from pyscf import gto, scf, dft, lib
    lib.num_threads(1)
    mol = gto.M(atom=MOLS[name], basis=basis, verbose=0)
    mol.max_memory = 1000
    mf = scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc)
    if xc != 'hf':
        mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    td = mf.TDA()
    vind, hdiag = td.gen_vind()
    nov = hdiag.size
    a = np.empty((nov, nov))
    for i in range(0, nov, 40):
        x = np.zeros((min(40, nov - i), nov))
        x[np.arange(len(x)), np.arange(i, i + len(x))] = 1
        a[i:i+len(x)] = vind(x)
    a = (a + a.T) * .5
    exact = np.linalg.eigvalsh(a)[:NMAX]
    out = []
    for n in range(1, NMAX+1):
        for label, rule in RULES:
            count = [0]
            def vind(xs):
                xs = np.asarray(xs).reshape(-1, nov)
                count[0] += len(xs)
                return xs.dot(a)
            t = mf.TDA().set(nstates=n, extra_guess=rule(n) - n)
            t.gen_vind = lambda *args, **kwargs: (vind, hdiag)
            e = np.asarray(t.kernel()[0])
            wrong = len(e) < n or abs(e - exact[:n]).max() > 1e-4
            out.append((n, label, bool(wrong), bool(np.all(t.converged)), count[0], e[:3]*HA))
    return args, exact*HA, out, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024e-9

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--list', action='store_true')
    p.add_argument('--mols', default=','.join(MOLS))
    args = p.parse_args()
    import pyscf
    print('tree:', pyscf.__file__.split('/')[-3], ' PySCF', pyscf.__version__)
    cases = list(itertools.product(args.mols.split(','), ('sto-3g', '6-31g'), ('hf', 'b3lyp')))
    cases.sort(key=lambda c: -len(MOLS[c[0]]) - (c[1] == '6-31g') * 1000)
    t0 = time.time()
    with multiprocessing.get_context('spawn').Pool(args.jobs) as pool:
        res = pool.map(case, cases, chunksize=1)
    print('%d cases (molecule, basis, method), %.0f s, largest process %.1f GB' % (len(res), time.time() - t0, max(r[3] for r in res)))
    res = [r[:3] for r in res]
    print('wrong runs of %d for each number of states n (flagged as not converged), and products of all runs' % len(res))
    print('%-10s' % 'rule' + ''.join('%10s' % ('n = %d' % n) for n in range(1, NMAX+1)) + '%12s' % 'all')
    for label, _ in RULES:
        rows = [[o for _, _, out in res for o in out if o[0] == n and o[1] == label] for n in range(1, NMAX+1)]
        cells = ['%d (%d)' % (sum(o[2] for o in r), sum(o[2] and not o[3] for o in r)) for r in rows]
        print('%-10s' % label + ''.join('%10s' % c for c in cells) + '%12s' % sum(o[2] for r in rows for o in r))
        print('%-10s' % '' + ''.join('%10d' % sum(o[4] for o in r) for r in rows) + '%12d' % sum(o[4] for r in rows for o in r))
    if args.list:
        print('wrong runs of the first rule, n <= 3: energies found / exact, eV')
        for (name, basis, xc), exact, out in sorted(res, key=lambda r: r[0]):
            for n, label, wrong, conv, count, e in out:
                if label == RULES[0][0] and wrong and n <= 3:
                    print('  %-13s %-7s %-6s n = %d: %s / %s%s' % (name, basis, xc, n, ' '.join('%.3f' % x for x in e),
                          ' '.join('%.3f' % x for x in exact[:n]), '' if conv else '  (not converged)'))
