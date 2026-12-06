"""examples/wb97mv_ts_gpu.py as text, with the molecule, the basis and its switches replaced: for the tools that run
the example's own model and workflow (ts_audit.py, hess_gr_parts.py, ts_mem.py)."""
import os
import re

here = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(here, '..', '..', 'examples', 'wb97mv_ts_gpu.py')
MARK = '# The start Hessian at the guess'


def _sub(pattern, repl, text, flags=0):
    text, n = re.subn(pattern, lambda m: repl, text, count=1, flags=flags)
    assert n == 1, pattern
    return text


def edited(example=EXAMPLE, mol=None, charge=0, spin=0, basis='def2-tzvpd', smd=False, on=(), cheapk=False,
           conv=(), grid_response=True):
    '''(definitions, workflow): the example's text up to the first statement of its workflow (the molecule, the
    switches, the functions), and the workflow. mol: an xyz file (None: the example's HCN <-> HNC); on: 'NAME=VALUE'
    for its switches (RIJCOSX=True, SGX_RESPONSE=True, START_HESSIAN_BASIS="'def2-svp'"); cheapk: its optional line
    cphf_two_level_parts = ('nlc', 'k'); conv: 'NAME=VALUE' added to the parameters of the search that the example
    passes to geomeTRIC (trust=0.03, tmax=0.1); grid_response False: its Hessians without the derivatives of the
    grid.'''
    text = open(example).read()
    if mol:
        lines = open(mol).read().splitlines()[2:]
        atoms = '\n'.join('    ' + line.strip() for line in lines if line.strip())
        text = _sub(r"atom='''\n.*?\n    ''',", "atom='''\n%s\n    '''," % atoms, text, re.S)
    text = _sub(r"    basis='def2-tzvp',", "    basis=%r," % basis, text)
    text = _sub(r"    charge=0,", "    charge=%d," % charge, text)
    text = _sub(r"    spin=0, ", "    spin=%d, " % spin, text)
    if smd:
        text = _sub(r"    # mf = mf\.SMD\(\); mf\.with_solvent\.solvent = 'water'",
                    "    mf = mf.SMD(); mf.with_solvent.solvent = 'water'", text)
    for spec in on:
        name, value = spec.split('=', 1)
        text = _sub(r"^%s = .*$" % name, "%s = %s" % (name, value), text, re.M)
    if cheapk:
        text = _sub(r"    # hobj\.cphf_two_level_parts = ", "    hobj.cphf_two_level_parts = ", text)
    if not grid_response:
        text = _sub(r"    hobj\.grid_response = True", "    hobj.grid_response = False", text)
    if conv:
        text = _sub(r"^conv, mol_ts = geometric_solver\.kernel\(",
                    "conv_params.update(%s)\nconv, mol_ts = geometric_solver.kernel(" % ', '.join(conv), text, re.M)
    head, mark, tail = text.partition(MARK)
    assert mark
    return head, mark + tail


def definitions(head, example=EXAMPLE):
    '''The namespace of the example's definitions (mol, make_mf, analytical_hessian, ...), executed'''
    ns = {'__name__': 'ts_example', '__file__': example}
    exec(compile(head, 'run.py (definitions)', 'exec'), ns)
    return ns
