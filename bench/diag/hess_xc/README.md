# The XC steps of the Hessian at fixed orbitals, 2026-12-23

NOTES.md, "The Hessian after `sgx_deriv`: its XC terms at fixed orbitals in one pass, the kernel part of the XC Fock
derivative from the orbitals, and a two-level CPHF". Outputs: `bench/results/hess-xc/`. Run from the workspace root
through `bench/diag/cpu_audit/prun.sh`; one job at a time.

| script | what |
|---|---|
| `xc_terms.py` | the three XC steps that a Hessian takes at fixed orbitals, each alone, from stored orbitals (`--orb`) or a small SCF of its own (the named cases: water and OH, one molecule and molecules far apart, LDA to wB97M-V; `radical`, `caffeine` and `big57`, the 57-atom doublet of 2026-11-24, with `--orb`): `d2` the second derivatives of the XC energy, `gr` their grid response, `d2gr` both in one pass, `h1` the XC Fock derivative. `--save` stores the arrays of the tree as it is, `--check` compares with them, `--time` and `--parts` give the time and its parts, `--old` calls the three-pass functions that the one-pass form replaced, `--mem` sets the memory that sizes the blocks of points |
