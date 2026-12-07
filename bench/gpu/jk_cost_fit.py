"""The cost that the progress lines of the J/K derivative drivers give a class of shell quartets
(gpu4pyscf hessian/rhf.py, _quartets_cost), fitted to the times of the classes that jk_class_times.py measured:
the forms N^a prims^b nf^g nroots^h + k (N: the pairs of shell pairs of the class, prims: its primitive quartets,
nf: its Cartesian components, nroots: the roots of its quadrature, k: a constant per class, from the first file),
ranked by the largest difference along the loop between the fraction of the cost done and the fraction of the time
done, over all files. Then the form the drivers have, on each file. numpy alone.

usage: jk_cost_fit.py TIMES.json [TIMES2.json ...]"""
import itertools
import json
import sys
import numpy as np

def adopted(ls, nps, nij, nkl, deriv):
    '''_quartets_cost of hessian/rhf.py'''
    if nij == 0 or nkl == 0:
        return 0.
    prims = 1
    nf = 1
    for ang, n in zip(ls, nps):
        prims *= n
        nf *= (ang + 1) * (ang + 2) // 2
    nroots = (sum(ls) + deriv) // 2 + 1
    quartets = float(nij) * float(nkl) * prims
    if deriv == 1:
        return quartets * nf * nroots + 1.15e6
    return quartets * nf**1.25 * nroots**2 + 9.68e6

def table(c):
    X = []
    for ls, nps, nij, nkl, deriv, cost, t in c['rows']:
        L = sum(ls)
        X.append((float(nij) * nkl, float(np.prod(nps)), float(np.prod([(a + 1) * (a + 2) // 2 for a in ls])),
                  (L + deriv) // 2 + 1, t, adopted(ls, nps, nij, nkl, deriv)))
    return np.array(X).T

def metric(cost, t):
    return abs(np.cumsum(cost) / cost.sum() - np.cumsum(t) / t.sum()).max()

data = {}
for f in sys.argv[1:]:
    d = json.load(open(f))
    for c in d['calls']:
        kind = 'second derivatives' if 'second' in c['label'] else 'Fock-matrix derivatives'
        data.setdefault(kind, []).append((d['natm'], c['label'], table(c)))
for kind, sets in data.items():
    print('\n' + kind)
    for natm, label, X in sets:
        N, prims, nf, nroots, t, cost = X
        k = np.searchsorted(np.cumsum(t) / t.sum(), .5)
        print('  %2d atoms, %-48s %5d classes %7.1f s, %.2f ms for the smallest; the drivers\' cost: within %.3f '
              'of the time, %2.0f%% shown at half of the time' % (
                  natm, label, len(t), t.sum(), 1e3 * np.sort(t)[:20].mean(), metric(cost, t),
                  100 * (np.cumsum(cost) / cost.sum())[k]))
    res = []
    for a, b, g, h in itertools.product((0.5, 0.75, 1.), (0., 0.25, 0.5, 0.75, 1.), (0.75, 1., 1.25, 1.5, 2.),
                                        (0., 1., 2.)):
        ms = []
        k = None
        for natm, label, X in sets:
            N, prims, nf, nroots, t, cost = X
            f = N**a * prims**b * nf**g * nroots**h
            if k is None:
                t0 = np.sort(t)[:20].mean()
                k = t0 * (f * f).sum() / (f * (t - t0)).sum()
            ms.append(metric(f + k, t))
        res.append((max(ms), a, b, g, h, k, ms))
    res.sort(key=lambda x: x[0])
    print('  the best forms, and the best linear in N:')
    for r in res[:8] + [x for x in res if x[1] == 1.][:4]:
        print('   within %.3f  N^%.2f prims^%.2f nf^%.2f nroots^%.0f + %.3g   each file: %s' % (
            r[0], r[1], r[2], r[3], r[4], r[5], ' '.join('%.3f' % x for x in r[6])))
