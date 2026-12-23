'''An example (examples/wb97mv_ts.py or examples/wb97mv_hessian.py) with its molecule and switches replaced, to
stdout: to run an example as it is written on another molecule. Every replacement must match exactly once.
Usage: edit_example.py EXAMPLE [--xyz PATH] [--spin N] [--basis B] [--smd] [--set NAME=VALUE ...] [--response]
           [--save-hessian] > run.py
   --xyz, --spin, --basis   the molecule of gto.M (with --spin and the Hessian example: dft.UKS for dft.RKS)
   --smd                    the commented line that adds SMD water
   --set NAME=VALUE         a switch of the TS example (RIJCOSX, SGX_RESPONSE, SGX_DERIV, START_HESSIAN_BASIS, ...)
   --response               the Hessian example's two commented response options (sgx_response with RI-J)
   --save-hessian           the Hessian example: keep the array as hessian.npy'''
import argparse
import re
import sys

p = argparse.ArgumentParser()
p.add_argument('example'); p.add_argument('--xyz'); p.add_argument('--spin', type=int); p.add_argument('--basis')
p.add_argument('--smd', action='store_true'); p.add_argument('--set', action='append', default=[])
p.add_argument('--response', action='store_true'); p.add_argument('--save-hessian', action='store_true')
a = p.parse_args()
s = open(a.example).read()


def sub(pattern, repl, flags=0):
    global s
    s, n = re.subn(pattern, repl, s, flags=flags)
    assert n == 1, (pattern, n)


if a.xyz:
    sub(r"atom='''\n(?:    \S.*\n)+    ''',", "atom=%r," % a.xyz)
if a.spin is not None:
    sub(r'    spin=0,', '    spin=%d,' % a.spin)
    if 'dft.RKS(mol' in s and a.spin:           # the Hessian example: its model is written out
        sub(r'dft\.RKS\(mol, ', 'dft.UKS(mol, ')
if a.basis:
    sub(r"    basis='[^']*',", "    basis=%r," % a.basis)
if a.smd:
    sub(r"^( *)# (mf = mf\.SMD\(\); mf\.with_solvent\.solvent = 'water')", r'\1\2', re.M)
for kv in a.set:
    k, v = kv.split('=', 1)
    sub(r'^%s = .*$' % re.escape(k), '%s = %s' % (k, v), re.M)
if a.response:                                  # the Hessian example's two response options
    sub(r'^# (hobj\.sgx_response = True)', r'\1', re.M)
    sub(r"^# (hobj\.sgx_response_auxbasis = 'aug_etb')", r'\1', re.M)
if a.save_hessian:                              # the Hessian example: keep the array
    sub(r"^(h = hobj\.kernel\(\).*)$", r"\1\nimport numpy; numpy.save('hessian.npy', h)", re.M)
sys.stdout.write(s)
