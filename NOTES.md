# DFT speed-up workspace: notes and experiment log

**Policy: exact speedups only.** Results must stay within 1e-9 Eh of unmodified PySCF; that means no new
approximations by default. **Target workloads:**
- medium molecules (DZ/TZ, GGA/hybrid/meta-GGA, RKS/UKS)
- direct `eval_ao`/`eval_rho`/`eval_xc` use in scripts
- gradients, TDDFT and Hessians

LibXC gets attention only if a profile shows it hot. Plan: `~/.claude/plans/i-would-like-you-polished-matsumoto.md`.

## Layout

Every upstream clone has `origin` = upstream and a local branch `perf` (one commit per optimization, never pushed).

| dir | upstream | pinned at | role |
|---|---|---|---|
| `pyscf/` | github.com/pyscf/pyscf | master `44313dfb45` (2026-10-26) | working tree, all PySCF changes |
| `pyscf-base/` | worktree of `pyscf/` | `44313dfb45`, detached | unmodified reference build "B" |
| `pyscf-g/` | worktree of `pyscf/` | `3ecf507dc`, detached | `perf` before It7 (G in the It7 benchmarks) |
| `pyscf-f/`, `pyscf-prev/` | worktrees of `pyscf/` | `8fc5eca4e`, `ca881ddc3`, detached | `perf` before It6 and before It5b, for before/after runs |
| `pyscf-native/` | worktree of `pyscf/` | `8fc5eca4e`, detached | `BUILD_MARCH_NATIVE=ON` build (It3) |
| `pyscf-qcint/`, `pyscf-qcint-avx2/` | worktrees of `pyscf/` | `44313dfb45`, detached | unmodified master on qcint AVX-512 / AVX2 (It2, It6 SGX check) |
| `pyscf-it11/` | worktree of `pyscf/` | `474f6366c`, detached | `perf` before It12, for before/after runs |
| `pyscf-it12/` | worktree of `pyscf/` | `1ccef1836`, detached | `perf` before It13, for before/after runs |
| `pyscf-it13/` | worktree of `pyscf/` | `d88076cb8`, detached | `perf` before It14, for before/after runs |
| `pyscf-it15/` | worktree of `pyscf/` | `84f2271ca`, detached | `perf` before It16 (stock flags) |
| `pyscf-it16a/`, `pyscf-it16c/` | worktrees of `pyscf/` | `930f39c41`, `a8a68d87f` | It16 steps A and A+C, built with `-DNUMINT_X86_64_V3=ON` |
| `pyscf-it16/` | worktree of `pyscf/` | `0835ee427`, detached | `perf` before It17, built with `-DNUMINT_X86_64_V3=ON` |
| `pyscf-it17a/`, `pyscf-it17b/` | worktrees of `pyscf/` | `d3545eefb`, `3ad92c150` | It17 steps A and A+B, built with `-DNUMINT_X86_64_V3=ON` |
| `pyscf-it17/` | worktree of `pyscf/` | `1e31fb4d1`, detached | `perf` before It18, built with `-DNUMINT_X86_64_V3=ON` |
| `pyscf-it18/` | worktree of `pyscf/` | `219115c29`, detached | `perf` before It19, built with `-DNUMINT_X86_64_V3=ON` |
| `pyscf-it19/` | worktree of `pyscf/` | `06b7253bc`, detached | It19, for its gate, built with `-DNUMINT_X86_64_V3=ON` |
| `pyscf-it20/` | worktree of `pyscf/` | `9ab2db1e0`, detached | It20, for its gate, built with `-DNUMINT_X86_64_V3=ON` |
| `libcint/` | github.com/sunqm/libcint | `v6.2.0` (master's pin) | integrals |
| `qcint/` | github.com/sunqm/qcint | `v6.2.0` | SIMD integrals (It2); `perf` has the It8 changes, and the `pyscf` tree loads its profile-guided build `install/qcint-pgo` |
| `libxc/` | gitlab.com/libxc/libxc | `7.1.2` (master's pin) | XC functionals |
| `OpenBLAS/` | github.com/OpenMathLib/OpenBLAS | `v0.3.34` | BLAS (build-only so far) |

- **`bench/diag/`** holds the one-off scripts behind the numbers quoted here, indexed in its README.
- **Python:** two uv venvs on a uv-managed CPython 3.12.8, with identical pins (numpy 2.5.4, scipy 1.18.1, h5py 3.16.0, pytest 9.2.0).
  - `.venv` runs the source trees; `PYTHONPATH` picks the tree.
  - `.venv-wheel` has the PyPI `pyscf==2.12.1` wheel: baseline "A", what the user runs today.
  - The anaconda base env is never touched.

## How to

```bash
# dependencies (install/<name>), then a PySCF tree wired to a chosen cint/libxc build
scripts/build_openblas.sh
scripts/build_cint.sh libcint stock            # or: qcint stock | libcint native -DBUILD_MARCH_NATIVE=ON
scripts/build_qcint_pgo.sh                     # qcint perf branch, profile-guided -> install/qcint-pgo (It8)
scripts/build_libxc.sh stock                   # or: build_libxc.sh znver5 -DCMAKE_C_FLAGS=-march=znver5
scripts/build_pyscf.sh pyscf libcint-stock libxc-stock [extra cmake args]   # the perf tree: pyscf qcint-pgo libxc-stock
                                               #   -DNUMINT_X86_64_V3=ON (It16: AVX2 numint/GTO grid kernels, bitwise)

scripts/check_power.sh                          # benchmark-ready? (AC, performance profile, no freq cap)
cd bench
../.venv/bin/python kernels.py new=pyscf        # fixed-input kernel tests vs pyscf-base (rtol 1e-11)
../.venv/bin/python validate.py new=pyscf [--suite full]   # tight-convergence results vs pyscf-base
../.venv/bin/python run_bench.py --tag NAME A=wheel B=pyscf-base:OPENBLAS_CORETYPE=Barcelona new=pyscf
../.venv/bin/python compare.py results/<file>.json [--base B]
bench/qcint/qbench install/qcint-pgo/lib/libcint.so.6 scratch/qcint/caffeine.bin int2e [--compare LIB2]   # It8
```

- **Config syntax:** `LABEL=TREE[:VAR=VAL,...]`. TREE is a PySCF tree directory, or `wheel`. VARs override the pinned worker environment, e.g. `OPENBLAS_CORETYPE=SkylakeX` or `OMP_NUM_THREADS=1`. `LD_LIBRARY_PATH=$WS/install/qcint-<variant>/lib` swaps in another qcint build of the same ABI (It8); the label still shows the tree's linked variant, while each result records the libraries actually loaded.
- **Workers:**
  - Each worker is a fresh process: warm-up first (imports, library loads), then the timed `run()` under cProfile.
  - It reports wall time and a per-category cost breakdown.
  - It records the `.so` files actually loaded, and fails if a source tree loads BLAS, cint or libxc from outside `install/`.

## Gotchas found so far
- **The wheel's BLAS is the biggest single problem.** It bundles OpenBLAS 0.3.3, which reports `Barcelona SINGLE_THREADED` (SSE2 kernels), and every `pyscf.lib.dot` goes through it.
  - Measured: 114 GFLOP/s, vs 231–261 GFLOP/s for 0.3.34's Zen/SkylakeX/Cooperlake kernels (n=3000, 2 GHz cap).
- **OpenBLAS ≤0.3.34 `DYNAMIC_ARCH` doesn't know Zen 5** (AMD exfamily 11). It falls back to Cooperlake, whose DGEMM is the SkylakeX one.
  - Our build lists BARCELONA HASWELL ZEN SKYLAKEX COOPERLAKE, so `OPENBLAS_CORETYPE` switches kernels at runtime.
  - The OpenMP build **ignores `OPENBLAS_NUM_THREADS`**, which therefore only sizes numpy's own pool.
- **libcint ↔ qcint is a build-time choice per PySCF tree.** The two have different `CINTEnvVars` layouts (qcint adds SIMD-width arrays and function pointers). About ten PySCF C files read those structs (`ft_ao.c`, `cint3c2e.c`, `nr_sr_vhf.c`, …). An `LD_LIBRARY_PATH` swap would corrupt memory; only BLAS may be swapped at runtime.
- **anaconda's python has `RPATH $ORIGIN/../lib`**, which would leak anaconda's libs (MKL, conda libgomp) into library resolution. The venvs therefore use uv-managed CPython (no rpath).
- **PySCF fixes its RUNPATH to `$ORIGIN/deps/lib`**, so `scripts/link_deps.sh` symlinks our installs there. A system `/usr/lib/x86_64-linux-gnu/libopenblas.so.0` exists and would load silently if a link were missing; `build_pyscf.sh` and the harness both check for this.
- **Don't launch python from the workspace root.** `pkgutil.extend_path` then adds the clone root `my-pyscf/pyscf/` to `pyscf.__path__`. It is harmless, but noisy. The harness runs workers from `scratch/`.
- **Thread binding is not set by default.** `OMP_PROC_BIND` pins Python's main thread to one core, and pthread pools created afterwards (numpy/scipy OpenBLAS) inherit that mask. Binding is part of the It3 sweep.
- **Machine:** 4× Zen 5 (CPUs 0–7, up to 5.09 GHz) + 6× Zen 5c (CPUs 8–19, up to 3.32 GHz).
- **The firmware clamps the clocks, and not consistently.** `scaling_max_freq` reads 2.0 GHz on every core, even on AC.
  - `sudo cpupower -c all frequency-set -u 5.1GHz` ran (confirmed in the sudo log), but `scaling_max_freq` stayed at 2.0 GHz.
  - Not thermal: every Processor cooling device is at state 0, and the hottest zone was 55 °C.
  - Likely the HP firmware (`hp-wmi`) applying a platform limit: an underpowered or unrecognized adapter, or a BIOS power/turbo setting.
  - It1 ran entirely at the 2.0 GHz clamp. From It2 on, the machine toggled between the clamp and boost (see "Power state is not constant" below), so every run records its measured clocks.
  - This slows all of the user's computations, not just this project.
- `perf` needs `kernel.perf_event_paranoid` ≤ 2 (currently 4); use `py-spy record --native` instead.
- **TD `conv_tol` is a residual-norm tolerance** (`tdscf/_lr_eig.py`), and the solver drops corrections shorter than sqrt(`lindep`) = 1e-6. With the default `lindep`, residuals below ~1e-7 are out of reach, so a smaller `conv_tol` silently runs to `max_cycle` (It6).
- **Direct-SCF energies drift once the density is stationary**, by ~1e-10 Eh per cycle on n-C20H42/def2-TZVP. Each cycle adds the J/K of the density change to the previous one, and the screening error accumulates. Tight validation of that case rebuilds J/K every cycle (`bench/cases.py:_full_jk_rebuild`) (It6).
- **A tight direct SCF stops at a run-dependent point, in every build** (It7).
  - Direct J/K are summed in dynamic thread order, so at `conv_tol=1e-12` (a few ulp of a 680 Eh energy) the stopping cycle varies. On caffeine/B3LYP it took 24–27 cycles in base, G and the It7 build alike, and the converged densities differed by up to 6e-9.
  - The energy cannot show this, but TD excitation energies move with it, by ~2e-9 Eh: over the 1e-9 gate. Earlier passes were lucky.
  - A tighter `conv_tol_grad` doesn't help. With incremental J/K, the orbital gradient floors at ~2e-8; 1e-10 needs full J/K rebuilds and 70–79 cycles.
  - Post-SCF validation cases (gradients, TD, Hessians) therefore start from the reference's SCF solution: `cases.converged_ks`, `BENCH_SCF_OUT`/`BENCH_SCF_IN`, cached next to the reference. The `scf_` cases still validate the SCF itself.
- **qcint fails two SGX gradient tests.** Translational invariance is 7.1e-12 against a 5e-12 tolerance (libcint: 1e-14) (It6).
- **Build flags as found:**
  - PySCF stock: `-msse3 -O2 -g`.
  - libcint stock: `-O3` with no `-march`.
  - qcint: `-march=native -ffast-math -O3` (SIMDD=8).
  - libxc: `-O3 -std=c99` (ISO C, so FP contraction is off).

## Noise floor (It0)

Kernel tests on caffeine/def2-SVP, max |Δ| / max(1, |ref|):

| comparison | Vxc / ρ / J / K | DF-J |
|---|---|---|
| identical builds, repeated runs (OpenMP reduction order) | ≤ 2e-16 | 3e-14 |
| BLAS kernels Barcelona vs Cooperlake | 2–9e-14 | 8e-14 |
| 1 vs 10 threads | 1–7e-14 | 3e-13 |

Rounding-level noise is therefore about 1e-13 relative. The kernel test tolerance (1e-11) leaves two orders of magnitude of margin.

`validate.py` noise floor: the `pyscf` tree, built identically, against `pyscf-base` on the quick suite, tight convergence.

| quantity | max \|Δ\| | tolerance |
|---|---|---|
| SCF energy | ≤ 9e-13 Eh | 1e-9 |
| benzene gradient | 1.0e-10 | 1e-8 |
| benzene TDA excitations | 5.3e-11 Eh | 1e-9 |
| grid checksums | identical | — |

- At `conv_tol=1e-12` the cycle count varies even between identical builds (24 vs 27), because the last iterations jitter at the quadrature noise floor. Cycle differences are therefore warnings, not failures.
- Integral variants (It2 correctness, kernel tests): libcint `-march=native`, qcint AVX-512 and qcint AVX2 all match the stock libcint J/K/DF-J to 2e-14 to 1e-13 relative, the same as the BLAS noise.

## Baseline profile before any changes (pip wheel 2.12.1, 10 threads, 2 GHz cap; from planning)

| workload | 4c J/K | lib.dot GEMM | scale/contract | AO eval | LibXC |
|---|---|---|---|---|---|
| caffeine def2-SVP PBE / B3LYP / r2SCAN SCF | 61 / 63 / 45% | 25 / 24 / 42% | 3–5% | 5–7% | ≤0.5% |
| caffeine def2-TZVP DF-PBE SCF | 23% | 58% | 4% | 10% | 0.3% |
| benzene def2-SVP B3LYP gradient / TDA / Hessian | 82 / 14 / 46% | 5 / 55 / 32% | 2 / 24 / 14% | ≤3% | ~0 |
| direct eval_ao + eval_rho + eval_xc (295k points) | – | 50–82% (`eval_rho`) | incl. | 17–50% | ≤1.4% |

## Experiment log

### It0: setup and baselines (2026-10-27)
- Clones, venvs, OpenBLAS, libcint, qcint, libxc, and the `pyscf` and `pyscf-base` trees are built.
- The harness is written: `bench/{molecules,cases,worker,common,run_bench,compare,validate,kernels}.py`.
- Build times: OpenBLAS 7.5 min, libxc 2.3 min, PySCF 11 s, libcint 38 s, qcint 55 s.

#### Two upstream changes between the 2.12.1 wheel and master that affect comparisons with A
1. **Master no longer prunes the grid by density by default.** `small_rho_cutoff` went from 1e-7 to 0 in `1b0caaee5` (#3192, 2026-04-20).
   - Caffeine/SVP SCF therefore integrates 294,800 grid points on master versus 247,368 in the wheel: 19% more XC work.
   - It is also why master's last grid block takes the sparse path (`_dot_ao_ao_sparse` self-time).
   - Exact-only policy keeps master's default. `mf.small_rho_cutoff = 1e-7` restores the old behaviour if the user wants it.
2. **LibXC 7.1.2 (master's pin) dropped r2SCAN 3rd/4th derivatives.**
   - The regenerated `maple2c/mgga_exc/mgga_{x,c}_r2scan.c` carry only EXC/VXC/FXC flags, so `max_deriv_order` is 2 (7.0.0 had 3). SCAN still has KXC/LXC.
   - This breaks r2SCAN TDDFT excited-state gradients (they need kxc) on upstream master too.
   - It is an upstream regression; flagged to the user, not patched.

#### It0/It1 timings (fixed 2 GHz, 10 threads, median of 3, interleaved; `results/20261027-185848_it0-it1-blas.json`)

Configs: A = wheel; B = master stock with `OPENBLAS_CORETYPE=Barcelona` (wheel-like kernels); Bzen / Bskx = master stock with modern kernels.

| case | A (s) | B (s) | Bzen (s) | Bskx (s) | `_dgemm` B → Bzen | Bzen vs B | Bzen vs A |
|---|---|---|---|---|---|---|---|
| caffeine SVP PBE SCF | 49.1 | 52.1 | 46.2 | 46.2 | 14.0 → 8.1 s | 1.13× | 1.06× |
| caffeine SVP B3LYP SCF | 49.1 | 51.4 | 45.5 | 45.8 | 13.3 → 7.1 s | 1.13× | 1.08× |
| caffeine SVP r2SCAN SCF | 42.5 | 46.3 | 37.2 | 37.2 | 19.2 → 10.2 s | 1.25× | 1.14× |
| benzene B3LYP gradient | 2.63 | 2.77 | 2.59 | 2.71 | 0.15 → 0.10 s | 1.07× | 1.02× |
| benzene B3LYP TDA (5 states) | 10.2 | 11.6 | 9.26 | 9.17 | 6.0 → 3.9 s | 1.25× | 1.10× |
| direct grid pipeline | 5.53 | 5.46 | 4.11 | 4.06 | 3.0 → 1.7 s | 1.33× | 1.35× |

- **Micro GEMM** (`lib.dot`, GFLOP/s):
  - Wheel 119–174.
  - B 155–175.
  - Bzen 253–374; Zen is best on the numint shapes (289 for 246×67200×246).
  - Bskx 228–367; SkylakeX is best on square 2000³ (355).
- **It0 prediction** (B within ±15% of A): ✔. B's 4–12% deficit is the 19% larger grid, not BLAS.
- **It1 predictions:**
  - ✔ `_dgemm` −42…47% (predicted ≥35%).
  - ✔ `lib.dot` at 4000³ reaches 374 GFLOP/s (predicted ≥180).
  - ✔ TDA −21% (predicted about −25%).
  - ✔ Zen ≈ SkylakeX within ±10%.
- **Wall-time gains are modest** because the integrals (`jk`, about 29 s of 46 s for caffeine) are untouched by BLAS. That is It2.
- **Decision:** from It2 on, use the build's default dispatch, which picks Cooperlake (the SkylakeX DGEMM). It is equal to Zen at the application level, and it is what the user gets with no environment variables set.

#### Power state is not constant (found during It2)
- The firmware **toggles between a 2.0 GHz clamp and boost** while `scaling_max_freq` keeps reading 2.0 GHz.
  - Boosted: Zen 5 at 3.8–4.4 GHz, falling as it heats; Zen 5c at 3.31 GHz.
  - It looks tied to power delivery: the battery drained 97% → 94% under load and then recharged.
- **It1 ran entirely clamped.** In It2 the caffeine cases ran boosted and the benzene cases clamped. The proof: `nr_direct_drv` was 29 s in It1 and 18–20 s in It2 for the same code and the same RSS, while benzene TDA and gradient times matched It1 exactly.
- **Comparisons within a case stay valid:** configs are interleaved per repetition and the spreads are tight. Absolute times across runs do not compare.
- **Fix:** `worker.py` now samples the real per-core-type clock (APERF/MPERF via `cpuinfo_avg_freq`) and battery state during every timed run, and `compare.py` shows the Zen 5 GHz range per config.

### It2: integral libraries (2026-10-27, `results/20261027-193653_it2-integrals.json`)

C = stock libcint (SSE2); Ccn = libcint `-march=native` (swapped in at runtime; same ABI); Cq = qcint AVX-512; Cq2 = qcint AVX2.

| case | C (s) | Ccn | Cq | Cq2 | jk C → Cq |
|---|---|---|---|---|---|
| caffeine SVP PBE SCF | 32.7 | 1.03× | 1.07× | 1.04× | 19.7 → 17.3 s |
| caffeine SVP B3LYP SCF | 32.6 | 1.05× | 1.06× | 1.04× | 20.4 → 17.9 s |
| benzene gradient | 2.75 | 0.98× | **1.36×** | 1.37× | 2.30 → 1.56 s |
| caffeine gradient | 14.9 | 0.98× | **1.32×** | 1.33× | 12.6 → 9.2 s |
| benzene Hessian | 50.9 | 0.98× | **1.13×** | 1.13× | 22.5 → 16.9 s |
| benzene TDA (ERIs in memory) | 9.18 | 1.00× | 1.00× | 1.00× | — |
| caffeine TZVP DF-PBE | 32.9 | 1.02× | 1.00× | 1.00× | — |

- **Predictions:** `nr_direct_drv` −30…50% held for derivative integrals (−27…−37%) but not for plain SCF ERIs (−10…12%). Gradient wall time −24% (predicted −30% or better).
- **Correctness:** all three variants passed the kernel tests at the noise floor.
- **Decision:** adopt **qcint (AVX-512 build)** for the `perf` tree. AVX2 and AVX-512 are equal on this chip's 256-bit datapath; AVX-512 should win on desktop Zen 4/5. libcint `-march=native` is not worth it.

### It4: low-risk exact code edits (`pyscf` perf branch, built against qcint)
Four commits on `perf`, one per change:
1. `12bc0f988` **NPdgemm**
   - The k-split partial products used to be summed serially in arbitrary order inside `omp critical`. They are now reduced in parallel, in fixed thread order, with `NPomp_dsum_reduce_inplace`.
   - `lib.dot` is now **bitwise reproducible** for a given thread count: 20 repeated calls are identical at 1, 3, 10 and 20 threads.
2. `f707acade` **Hessians honour `with_k`.** `_partial_hess_ejk` (RHF and UHF) ignored `with_k=False`, so pure-functional Hessians contracted the K patterns and then multiplied them by `hyb=0`.
3. `f9fd538db` **`eval_rho` symmetrizes real DMs.**
   - ρ, ∇ρ, τ and ∇²ρ depend only on (D+Dᵀ)/2. With the default `hermi=0` and a GGA, `eval_rho` did a second `ao·dmᵀ` GEMM and three extra contractions.
   - This matters for direct-grid scripts.
4. `4292af173` **dsyrk for the symmetric dense XC terms.**
   - Covers the LDA `aoᵀ diag(w) ao` term and the meta-GGA τ term, Σₓ ∇ₓaoᵀ diag(w) ∇ₓao.
   - Grid points are split by the sign of w and scaled by √|w|, then `P ᵀP − NᵀN` is accumulated with dsyrk on one triangle: half the flops of the dgemms it replaces.
   - Static chunk schedule plus fixed-order reduction keep the dense-path XC matrices bitwise reproducible (checked for LDA, PBE and r2SCAN).

**Bug found and fixed during It4.** `NPomp_dsum_reduce_inplace` reads `vec[0]` *before* its internal barrier. Callers must publish their buffer pointers earlier and pass a barrier first; existing PySCF callers do this implicitly through an `omp for`. My first draft stored the pointer immediately before the call: a race that corrupted the heap (`munmap_chunk(): invalid pointer`) or gave 2e-7 errors. AddressSanitizer on a standalone C test pinpointed it.

**Correctness:**
- Kernel tests, including the new UKS, f_xc and non-symmetric-DM outputs, match the reference to about 1e-14.
- `validate.py` passes on the quick suite plus PBE/B3LYP Hessians and UKS r2SCAN. Hessian |Δ| ≤ 2e-11.
- **r2SCAN tight-SCF noise floor:** below |g| ≈ 1e-8 the r2SCAN SCF stalls, so meeting `conv_tol=1e-12` takes a variable number of cycles (24–70 seen, for both the base and It4 builds). Final energies scatter by about 1e-11, with one 3.9e-10 outlier after a 70-cycle wander. This is a property of the functional and grid at that tolerance; it is not visible at the default 1e-9.

### It5a: Hessian XC term without the per-atom matrices
- **What `_get_vxc_deriv2` did:** built `vxc[natm,3,3,nao,nao]` with 18 Ng·nao² GEMMs per atom per grid block. `partial_hess_elec` (RKS, UKS, DF-RKS, DF-UKS) only ever contracts it with dm0, over AO rows of each atom and all columns.
- **New `_get_vxc_deriv2_dm`:** evaluates that contraction directly from atom-resolved pair densities Σ_{p∈B} (ao_k·ao_dm0_c)[g,p]. These are computed once per grid block for all atoms (`_atom_pair_sum`). The atom-independent `ipip` terms are kept as matrices and contracted at the end.
- **Speed on benzene/SVP** (prototype vs original, same tree): PBE 17.6 → 2.2 s, B3LYP 17.5 → 1.8 s, r2SCAN 28.0 → 3.3 s, LDA 3.9 → 0.7 s.
- **Agreement** with the original contraction is 1–4e-15 relative for RKS and UKS, across LDA/GGA/MGGA/hybrid.
- **Range-separated hybrids:** `partial_hess_elec` now starts the long-range K terms from zero and adds the precontracted XC part.

### It4 + It5a timings (`results/20261027-205222_it4-it5a.json`, boosted clocks)

Q = qcint, unmodified code; P4 = + It4; P5 = + It5a. All three use the same qcint/BLAS build.

| case | Q (s) | P4 | P5 | notes |
|---|---|---|---|---|
| r2SCAN SCF | 35.2 @3.6 GHz | 32.7 @3.35 GHz (1.08×) | 32.3 | τ dsyrk; P4 ran at about 7% lower clock |
| direct-grid pipeline | 3.98 | 3.63 (1.10×) | 3.57 | `eval_rho` symmetrization |
| UKS r2SCAN SCF | 6.14 | 5.69 (1.08×) | 5.74 | τ dsyrk via `nr_uks` |
| PBE Hessian | 41.8 | 40.7 (1.03×, `with_k`) | **32.1 (1.30×)** | |
| B3LYP Hessian | 45.2 | 45.0 | **36.8 (1.23×)** | |
| PBE SCF, TDA | — | unchanged | unchanged | as expected |

- **dsyrk vs dgemm:** the τ dsyrk kernel is 1.6× faster than 3× (scale + dgemm) on the realistic shape (3 components, 246 AOs, 67,200 points): 57 vs 94 ms. That is below the ideal 2× because of the gather pass and dsyrk efficiency. Chunk size (256 / 1024 / 4096) makes no difference.
- **Profiler pitfall:** a `FreqSampler` *thread* corrupted cProfile attribution in Python 3.12, showing main-thread C calls as `_thread.lock.acquire`. Sampling now runs in a separate process.

### It5b: batched f_xc contraction (`8fc5eca4e`)
- **The problem:** `nr_rks_fxc` (used by TDA/TDDFT and by the CPHF of Hessians/response) handled each trial DM separately on every grid block. That is two GEMMs plus contraction and scaling passes, each re-streaming the AO block. After It1, these bandwidth-bound passes cost as much as the GEMMs.
- **`_rks_fxc_batch`** (LDA/GGA, real DMs, dense blocks) instead does:
  - one GEMM for `dm_k·ao₀ᵀ` over all k;
  - `VXC_dcontract_rho_batch`, which computes ρ₁[k,c,g] reading each AO value once;
  - `VXC_dscale_ao_batch`, which forms `aow[k]` reading each AO value once;
  - one accumulating GEMM for all V_k.
- **Unchanged paths:** sparse blocks keep the per-DM kernels; MGGA and complex DMs use the old path.
- **Correctness:**
  - The batch kernels match `einsum` exactly.
  - f_xc kernel tests (LDA/PBE/B3LYP/r2SCAN, 3 non-symmetric trial DMs) match the reference to ≤ 7e-16.
  - TDA, TDDFT, both benzene Hessians and all nine Hessian-path cases pass `validate.py`.
- **Validation rule fix:** tight RPA-TDDFT (`conv_tol=1e-8`) does not converge on unmodified master either. `validate.py` now requires the candidate to converge wherever the *reference* did, instead of everywhere.

**It5b timings** (`results/20261027-213023_it5b-fxc-batch.json`, P5 = It5a vs P6 = It5b).
P6 ran 0.2–0.4 GHz slower than P5 in every pair (see below), so these gains are understated by about 5–10%.

| case | P5 (s) | P6 (s) | speedup | `xc_kernels` |
|---|---|---|---|---|
| benzene TDA | 9.12 | 8.74 | 1.04× | 3.09 → 2.79 s |
| benzene TDDFT (RPA) | 24.98 | 22.82 | 1.09× | 8.33 → 6.58 s |
| caffeine TDA | 133.1 | 127.2 | 1.05× | 27.6 → 18.6 s |
| PBE Hessian | 31.8 | 29.7 | 1.07× | 6.68 → 5.01 s |
| B3LYP Hessian | 36.5 | 34.1 | 1.07× | 7.37 → 5.53 s |

- **Caffeine TDA is now J/K-bound:** 64 of 127 s goes to recomputing the 4-center integrals in every Davidson iteration, because nao = 246 does not fit in memory at the default `max_memory=4000`.
- **Methodology fix: ABAB → ABBA.** With boost clocks, the config that always runs second sees a hotter chip and lower clocks. `run_bench.py` now alternates the order every repetition.

### It3: compile flags and memory configuration (`results/20261027-215849_it3-flags-mem.json`)

P6 = `perf` with stock flags; N = the same code with `-DBUILD_MARCH_NATIVE=ON`; M = P6 with `PYSCF_MAX_MEMORY=20000`.

| case | P6 (s) | N | M | `jk` P6 → M |
|---|---|---|---|---|
| caffeine PBE SCF | 29.9 | 0.98× | **1.96×** | 16.8 → 2.1 s |
| caffeine B3LYP SCF | 30.9 | 1.01× | **1.79×** | 18.2 → 4.6 s |
| caffeine r2SCAN SCF | 32.7 | 1.02× | **1.67×** | 15.2 → 1.9 s |
| caffeine TDA | 127.2 | 0.98× | 1.14× | 63.9 → 46.3 s |
| benzene gradient, TDA, Hessian; direct grid | — | 0.93–1.01× | 0.97–1.03× | already in memory or unaffected |

- **`-march=native` for PySCF's own C code: no net gain, so the stock flags stay.**
  - The XC kernel passes get 20–35% faster in SCF.
  - But J/K (libcvhf contraction code) is 4–6% slower and benzene TDA 7% slower.
- **In-memory ERIs are the biggest exact win available by configuration.**
  - PySCF keeps the s8 ERIs in memory when nao⁴/1e6 MB + RSS < 0.95·max_memory. The default 4000 MB misses caffeine/SVP (nao = 246, 3.7 GB) by a hair.
  - With 20000 MB on this 30 GB machine, every nao ≲ 370 qualifies.
  - Energies agree to 2e-12.
  - `scripts/pyscf-env.sh` sets this.
  - The TDA gain is smaller because each trial vector makes a full bandwidth-bound pass over the stored integrals.

**Thread sweep** (`results/20261027-222823_it3-threads.json`; `perf` tree; times relative to 10 threads)

| threads | caffeine PBE | caffeine r2SCAN | benzene TDA | direct grid | benzene Hessian |
|---|---|---|---|---|---|
| 10 (one per physical core) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 8 | 0.87× | 0.88× | 0.92× | 1.09× | 0.97× |
| 20 (SMT; the OpenMP default when `OMP_NUM_THREADS` is unset) | **0.67×** | **0.72×** | **0.70×** | **0.73×** | **0.80×** |
| 10 + `PYSCF_MAX_MEMORY=20000` | **1.94×** | **1.70×** | 1.01× | 0.99× | 1.00× |

- **SMT hurts everything**, which falsifies the plan's prediction that it would help integrals:
  - J/K gains nothing (18.8 vs 16.6 s);
  - BLAS and XC kernels slow down;
  - scipy `eigh` goes from 0.4 to 3.0 s, from thread-pool contention.
- **The user's shell does not set `OMP_NUM_THREADS`**, so their PySCF runs use 20 threads. `scripts/pyscf-env.sh` now defaults it to 10.

### Upstream tests on the final `perf` tree (`scripts/run_tests.sh pyscf`)
- dft, scf, df, grad, hessian and tdscf, with upstream's `-k "not _high_cost and not _skip"`: **839 passed, 4 failed, 57 skipped** in 5 min.
- All four failures are `AttributeError: module 'pyscf.dft' has no attribute 'xcfun'`, because the workspace builds with `ENABLE_XCFUN=OFF`:
  - `test_tdrks.py::{test_custom_rsh, test_tda_b3lyp_xcfun, test_tda_lda_xcfun, test_tddft_b3lyp_xcfun}`.
  - They fail identically on unmodified `pyscf-base`.
- **No regressions.**

## Final comparison against the wheel as used today (`results/20261027-225626_final.json`)

This is the state before It6. The It6 section below compares against it and against A20.

- **A20** is the user's current setup: the pip wheel 2.12.1 with `OMP_NUM_THREADS` unset, so 20 threads.
- **A** is the same wheel at 10 threads.
- **B** is unmodified master with our OpenBLAS and stock libcint.
- **F** is `perf` (`8fc5eca4e`, qcint).
- **FM** is F with `PYSCF_MAX_MEMORY=20000`, which is what `scripts/pyscf-env.sh` sets.
- Runs used boost clocks (Zen 5 at 2.7–4.5 GHz depending on the case), 2 reps in ABBA order; spreads are ≤ 2%.
- Speedup = A20 time / config time.

| workload | A20 (s) | A | B | F | FM |
|---|---|---|---|---|---|
| caffeine/SVP PBE SCF | 46.0 | 1.31× | 1.39× | 1.51× | **3.06×** |
| caffeine/SVP B3LYP SCF | 45.3 | 1.29× | 1.37× | 1.46× | **2.62×** |
| caffeine/SVP r2SCAN SCF | 52.2 | 1.22× | 1.38× | 1.60× | **2.69×** |
| caffeine/TZVP DF-PBE SCF | 48.3 | 1.20× | 1.45× | 1.47× | 1.47× |
| caffeine⁺/SVP UKS B3LYP SCF | 87.6 | 1.30× | 1.42× | 1.50× | **2.24×** |
| benzene/SVP B3LYP gradient | 2.84 | 1.11× | 1.05× | 1.39× | 1.40× |
| caffeine/SVP B3LYP gradient | 13.5 | 0.91× | 0.90× | 1.18× | 1.18× |
| benzene/SVP B3LYP TDA, 5 states | 13.0 | 1.29× | 1.40× | 1.51× | 1.52× |
| benzene/SVP B3LYP TDDFT, 5 states | 36.8 | 1.31× | 1.47× | 1.59× | 1.61× |
| benzene/SVP B3LYP Hessian | 61.5 | 1.14× | 1.20× | **1.79×** | 1.79× |
| direct grid pipeline, caffeine/SVP | 7.04 | 1.31× | 1.72× | **2.00×** | 1.97× |

**Where the gain comes from** (each step relative to the previous column):
- **20 → 10 threads:** 1.20–1.31×. Gradients are the exception (0.91×), see below.
- **Master with a current BLAS:** 1.00–1.31×. This holds even though master integrates 19% more grid points.
- **`perf` code and qcint:** 1.01–1.49×.
  - Per workload, F vs B: SCF 1.07× (PBE, B3LYP), 1.16× (r2SCAN), 1.05× (UKS), 1.01× (DF); gradients 1.31–1.33×; TDA/TDDFT 1.08×; Hessian 1.49×; direct grid 1.16×.
- **In-memory ERIs:** up to 2.0× more, for conventional (non-DF) SCF with nao ≲ 370.

**Accuracy** (default convergence, every recorded value):
- F and FM vs B: ≤ 8e-12 (energies, gradients, excitations, Hessian elements, grid checksums).
- **Wheel vs master: 1–4e-10 Eh in energies and excitations.** This is the grid-pruning default (#3192). With `small_rho_cutoff=1e-7`, master reproduces the wheel's benzene energy to 1e-13.
- **Wheel vs master: 5.2e-7 in Hessian elements.** This is master's CPHF fix "Prevent premature Krylov termination" (#3334, `ba2474364`).
  - With 2.12.1's `_qr`/`krylov` calls patched back in, master reproduces the wheel's Hessian to 3.7e-12 (benzene/SVP B3LYP, tight SCF).
  - So 2.12.1's CPHF stops early, and master's Hessians are the better-converged ones.

**Large cases** (1 rep each; `results/20261028-000210_final-large-tda.json`, `results/20261028-001636_final-large-alkane.json`):

| workload | A20 (s) | A | B | F | FM |
|---|---|---|---|---|---|
| caffeine/SVP B3LYP TDA, 5 states | 177.1 | 1.17× | 1.33× | 1.39× | 1.59× |
| n-C20H42/SVP B3LYP SCF (62 atoms, nao 490) | 86.1 | 1.06× | 1.05× | 1.04× | (= F; ERIs would need 58 GB) |

- **Before It6, the 62-atom alkane gains almost nothing.** Its cost is direct-SCF J/K (46 s) and the XC work (27 s), and that XC work runs in PySCF's own sparse kernels (`nr_numint_sparse.c`), not in BLAS.
  - None of the changes so far touch those kernels, and qcint does not speed up its J/K (47 vs 46 s).
  - SMT does help this J/K (A20 40 s vs A 46 s), but the XC kernels lose more than that at 20 threads.
  - **The dense/sparse switch is not the problem.** `NumInt.nr_rks` with B3LYP, `perf` tree, best of 3:

    | system | default | forced dense | forced sparse |
    |---|---|---|---|
    | C20H42/SVP (nao 490, 694k points, 34% of shell×block screen entries nonzero) | 3.04 s | 3.01 s | 3.10 s |
    | caffeine/SVP (63% nonzero) | 0.55 s | 0.50 s | 1.40 s |

  - Upstream's switch is right for both. To make the alkane's XC cheaper, the sparse path needs BLAS-efficient sparsity, not a different threshold.
- **Gradients and threads** (`results/20261027-235822_grad-threads.json`):
  - The wheel's gradient is 1.10× faster at 20 threads (SSE2 libcint derivative integrals are latency-bound).
  - The `perf` build gains nothing from 20 threads (caffeine 11.16 vs 11.17 s) and loses 8% on benzene.
  - So 10 threads stays the default for every workload.

**Notes:**
- **DF-PBE/TZVP gets nothing from the code changes (F = B).**
  - Its cost is the GGA XC GEMM (13.4 of 33 s), DF-J (8.5 s) and AO evaluation (5.1 s).
  - GGA's `ao₀ᵀ·aow` product is not symmetric, so the dsyrk path does not apply.
  - PySCF already does one GEMM plus `hermi_sum`, which is the minimum flop count for that term.
- **With in-memory ERIs, the XC part is now 75% of caffeine PBE SCF:** XC GEMMs 5.8 s, AO evaluation 2.9 s and XC kernels 2.3 s, out of 15 s.

## It6: sparse XC with BLAS (gather → `dgemm`/`dsyrk` → scatter), 2026-10-28

`pyscf` `perf` commits `21d1e9b48` (A), `7e6ca19c5` (B), `c2c1caa76` (C), `3ecf507dc` (D); harness `67c0978`.

**Why.** For molecules large enough that `block_loop` takes the screened path (n-C20H42/def2-SVP: nao 490, 34% of the shell × 56-point-block screen index nonzero; always when nao > 800), the XC work ran in `nr_numint_sparse.c`, which computes every AO pair as a dot product over grid points (8-wide accumulators, `-msse3`).
- `NumInt.nr_rks` (B3LYP) on the alkane took 3.07 s per call: `_dot_ao_ao_sparse` 1.64 s, `_dot_ao_dm_sparse` 0.55 s, AO evaluation 0.60 s, contractions and scaling 0.24 s, LibXC 0.02 s.
- **Sparsity is spatially compact.** Each 56-point block has on average 154 of the 490 AOs unscreened (max 196). Groups of 2/4/8/16 consecutive blocks have 156/159/161/164, because the grids are sorted into boxes. Gathered dense products therefore need only 0.10–0.12 of the dense flops.

**Change** (four commits):
- **A** `VXCdot_aow_ao_sparse_gemm`, `VXCdot_ao_dm_sparse_gemm`:
  - Per group of 4 blocks (224 points), gather the AOs of the shells unscreened on any of the 4 blocks into contiguous buffers. Values on screened blocks are gathered as zeros, so only unscreened entries are read, as before.
  - Multiply with `dgemm`, or with `dsyrk` for symmetric products (points split by the sign of the weight), then scatter-add.
  - Thread-private accumulation with a static round-robin schedule, reproducible for a given thread count.
  - `_dot_ao_ao_sparse`/`_dot_ao_dm_sparse` call them.
- **B** fused kernels:
  - `VXCeval_rho_sparse_gemm`: ρ, ∇ρ, τ of a symmetric dm (`eval_rho1` with hermi=1).
  - `VXCdot_ao_aow_sparse_gemm`: `_dot_ao_aow_sparse` replaces `_scale_ao_sparse` + `_dot_ao_ao_sparse` at 14 call sites.
  - `VXCdot_ao_wv_ao_sparse_gemm`: the meta-GGA τ term as one `dsyrk` over the three components.
- **C** `_dot_ao_ao`/`_dot_ao_dm` take the gather kernels when given a screen index for the whole molecule (gradients, Hessians, `eval_rho2`), with the new rectangular `VXCdot_ao_mo_sparse_gemm`. Before, they multiplied the full dense matrices for nao < 800, and above that used 56 × 56 × 56 GEMMs per AO box (`VXCdot_ao_ao`, `omp critical`).
- **D** `block_loop` takes the screened path while less than 90% of the screen index is nonzero, instead of 50% (`dft_numint_sparse_threshold`). This moves medium molecules onto the new kernels.

**Exactness.** The new kernels drop only exact zeros. Upstream's sparse kernels also drop products estimated below 1e-13 (`nbins`, `pair_mask`), so the new sparse path is *closer* to the dense result.
- PBE, MO-tagged density, alkane, level-2 grid: upstream sparse vs its own dense path 7.8e-13 (Vxc) and 1.1e-12 (gradient XC term); new sparse vs dense 7.4e-16 and 1.3e-15.
- `bench/kernels.py` now has 22 sparse-path entries on the alkane (LDA/PBE/r2SCAN RKS and UKS Vxc, f_xc, MO-tagged densities, gradient XC term). All are within 1.1e-12 of `pyscf-base`; the largest are the PBE MO-density cases above.
- Kernel micro-checks with NaN written into every screened block: never read.
- **Tight validation** (FULL + the new SPARSE suite, 19 cases, vs `pyscf-base`): energies ≤ 5.5e-12 Eh, gradients ≤ 1.0e-10, Hessians ≤ 2e-11, excitation energies ≤ 1.8e-13 Eh.

**Kernel timings** (one 67 200-point block of the alkane, 10 threads):
- `ao^T·aow` 107 → 19 ms (dense `dgemm` 78 ms); `ao·dm` 63 → 28 ms (dense 108 ms).
- Group size 2/4/8 blocks: no difference.
- Schedule for the XC matrix: static contiguous 19.4–20.3 ms, static round-robin 18.5–18.8 ms, dynamic 17.3–17.6 ms (Zen 5 / Zen 5c speed difference). Round robin kept for reproducibility.

**Per call on n-C20H42/def2-SVP** (10 threads, MO-tagged density as in SCF; F = before It6, then after each commit):

| | F | A | B | C |
|---|---|---|---|---|
| `nr_rks` B3LYP | 3.08 s | 1.36 s | 1.11 s | 1.16 s |
| `nr_rks` r2SCAN | 6.35 s | 2.43 s | 2.40 s | 1.97 s |
| gradient XC term (`grad.rks.get_vxc`), B3LYP | 10.9 s | 10.8 s | 10.5 s | 6.13 s |
| same, r2SCAN | 19.5 s | 20.1 s | 20.2 s | 8.67 s |

**The 90% switch (D).** B3LYP, 10 threads at the 2.0 GHz cap, every block forced dense → screened, interleaved, best of 3:

| system | nao | nonzero | `nr_rks` | `nr_rks_fxc` (10 dms) | gradient XC |
|---|---|---|---|---|---|
| water/SVP | 24 | 0.95 | 1.04× | 1.46× | 0.96× |
| benzene/SVP | 114 | 0.82 | 1.20× | 1.55× | 0.98× |
| benzene/TZVP | 222 | 0.77 | 1.14× | 1.48× | 0.96× |
| n-C8H18/SVP | 202 | 0.66 | 1.41× | 2.16× | 1.13× |
| caffeine/SVP | 246 | 0.63 | 1.16× | 2.05× | 1.15× |
| caffeine/TZVP | 494 | 0.58 | 1.36× | 1.94× | 1.25× |
| n-C12H26/SVP | 298 | 0.51 | 1.77× | 3.09× | 1.42× |

- Water stays on the dense path.
- Between 0.75 and 0.9 nonzero, the gradient XC term is 2–4% slower on the screened path. It is a small part of a gradient, where the derivative integrals dominate.
- Caffeine/SVP is the median of three runs (`nr_rks` 1.13–1.21×). An earlier, non-interleaved session gave 1.50×.

**Benchmarks** (`results/20261028-112117_it6-medium.json`, 2 reps ABBA; `results/20261028-114255_it6-alkane.json`, 1 rep):
- **F** is `perf` before It6 (`8fc5eca4e`, worktree `pyscf-f`); **G** is `3ecf507dc`. Both use qcint and `PYSCF_MAX_MEMORY=20000`, so ERIs are in memory where they fit.
- Boost clocks (Zen 5 at 2.8–4.6 GHz, recorded per run). The **A20** column is the user's original setup (2.12.1 wheel, 20 threads), taken from the final comparison above. F reproduces that comparison's FM timings to within 2%, so the cross-session ratio holds.

| workload | A20 (s) | F (s) | G (s) | G vs F | G vs A20 |
|---|---|---|---|---|---|
| caffeine/SVP PBE SCF | 46.0 | 15.16 | 11.83 | 1.28× | **3.9×** |
| caffeine/SVP B3LYP SCF | 45.3 | 16.98 | 13.98 | 1.21× | **3.2×** |
| caffeine/SVP r2SCAN SCF | 52.2 | 19.36 | 14.02 | 1.38× | **3.7×** |
| caffeine/TZVP DF-PBE SCF | 48.3 | 32.95 | 26.77 | 1.23× | 1.8× |
| caffeine⁺/SVP UKS B3LYP SCF | 87.6 | 38.70 | 31.48 | 1.23× | 2.8× |
| benzene/SVP B3LYP gradient | 2.84 | 2.06 | 2.12 | 0.97× | 1.3× |
| caffeine/SVP B3LYP gradient | 13.5 | 11.23 | 11.03 | 1.02× | 1.2× |
| benzene/SVP B3LYP TDA, 5 states | 13.0 | 8.44 | 5.75 | 1.47× | 2.3× |
| benzene/SVP B3LYP TDDFT, 5 states | 36.8 | 22.79 | 15.73 | 1.45× | 2.3× |
| caffeine/SVP B3LYP TDA, 5 states | 177.1 | 111.61 | 74.98 | 1.49× | 2.4× |
| benzene/SVP B3LYP Hessian | 61.5 | 34.38 | 29.05 | 1.18× | 2.1× |
| direct grid pipeline, caffeine/SVP | 7.04 | 3.63 | 3.55 | 1.02× | 2.0× |
| n-C20H42/SVP B3LYP SCF | 86.1 | 82.66 | 62.19 | 1.33× | 1.4× |
| n-C20H42/TZVP PBE SCF | – | 346.2 | 314.2 | 1.10× | |
| n-C20H42/SVP r2SCAN SCF | – | 121.7 | 69.8 | **1.74×** | |
| n-C20H42/SVP B3LYP gradient | – | 46.65 | 41.63 | 1.12× | |
| n-C20H42/SVP PBE TDA, 5 states | – | 228.9 | 96.6 | **2.37×** | |

- Every computed value agrees with F to ≤ 4.7e-12 (default convergence).
- G's runs often had lower clocks than F's (alkane TDA 3.1 vs 3.8 GHz, 1 rep), so the ratios understate the gain rather than overstate it.
- **Where the XC time went:**
  - Caffeine TDA: the XC response work fell from 62 to 26 s, and in-memory J/K (46 s) is now 61% of the run.
  - Alkane PBE TDA: XC fell from 164 to 33 s.
  - DF-PBE/TZVP had gained nothing from the earlier iterations. It now takes the screened path (58% nonzero), and its GGA XC GEMM (13.5 s) is gone.
- **Unchanged, as expected:**
  - Gradients: derivative integrals are 80–85% of them.
  - The direct grid pipeline: it calls `eval_ao`/`eval_rho` without a screen index, so it stays on the dense path.
- The worker's cost categories missed the new wrappers in these runs: `_dot_ao_aow_sparse` and `_eval_rho_sparse` appear under "other". They are now counted as XC kernels.

**Upstream tests:** dft scf df grad hessian tdscf sgx on `3ecf507dc`: **853 passed, 6 failed**, the same failures as before D.
- The 4 xcfun tests, as before.
- `sgx/test/test_dm_screening.py::{test_rhf,test_uhf}_dm_screening`: the SGX gradient with grid response is translationally invariant to 7.08e-12, against a 5e-12 tolerance (upstream with libcint: 1e-14).
  - **Caused by qcint, not by this iteration.** Unmodified master built with qcint (`pyscf-qcint`) and the previous `perf` state fail identically.
  - sgx was not in the earlier test selection.

**Three harness problems found while validating** (fixed in `67c0978`):
- **TD `conv_tol` is a residual-norm tolerance.** In this PySCF the eigensolver (`tdscf/_lr_eig.py`) also drops corrections shorter than sqrt(lindep) = 1e-6.
  - On caffeine the residual stalls near 1.5e-7 in both builds, so the tight setting of 1e-8 never converged. The unmodified build ran 85 min, adding 20 trial vectors per iteration.
  - The response operator itself is linear and symmetric to 1e-13 in both builds. With `lindep=1e-16` the same run reaches 1e-8 in 12 iterations.
  - Tight TD runs now use 1e-6, which leaves the excitation energies converged to ~1e-11 Eh.
- **Direct-SCF energies drift once the density is stationary.** `dft/rks.py:get_veff` adds the J/K of each density change to the previous cycle's, and the screening error of these updates accumulates.
  - On n-C20H42/def2-TZVP PBE the energy falls by ~1e-10 Eh per cycle from about cycle 13, so conv_tol=1e-11 is never met. After 100 cycles both builds had drifted by 1.4e-8 Eh.
  - With J/K rebuilt from the full density every cycle, unmodified PySCF converges in 18 cycles, within 2e-11 Eh of the energy before the drift.
  - This is likely also why the SVP alkane converges erratically at conv_tol=1e-12 (14–100 cycles, energies spread over 1e-10).
- **A reference that never converged passed the gate.** `validate.py` only required the candidate to converge where the reference did. It now fails the case.
- Outside the harness: PySCF's default TD `conv_tol=1e-5` is the same residual tolerance, which converges excitation energies to about 1e-9 Eh. Long direct-SCF runs on large molecules carry the drift in their reported energies.

## It7: J/K, 2026-10-28

`pyscf` `perf` commits `971adcac5` (A), `d4c2a25b0` (B), `f80cf77b2` (C), `8abbb1834` (D), `e904d7d84` (E); harness `98bdc34`, `f7d7d19`.

**Where J/K time went** (2 GHz cap, 10 threads; `bench/diag/jk_profile.py`, `jk_native_profile.py`, `grad_jk_native.py`, `jk_scaling.py`, `td_jk_calls.py`):

| build | 1 dm (SCF) | 20 dms (TDA step) |
|---|---|---|
| caffeine/SVP, ERIs in memory, J+K | 0.16 s | 5.9 s (J 1.8, K 4.5) |
| caffeine/SVP, direct, J+K | 1.26 s | 7.6 s |
| n-C20H42/SVP, direct, J+K | 5.2 s | 18.2 s (10 dms) |

- **One dm, direct:** integral evaluation (qcint) is 79% of a build at 1 thread, the contraction 17% and screening 1%.
- **Many dms, both paths:** the contraction dominates, because each dm is contracted separately by scalar kernels. In memory, J for 20 dms cost 40× J for one dm.
- **Gradient J/K** (caffeine, 1 thread): the derivative integrals are 84%, the contraction 14%.
- **Caffeine TDA, 5 states:** 10 in-memory J/K calls of up to 20 dms (hermi=0) took 47 of 76 s.
- **Thread scaling** of direct J+K (caffeine): 1/2/4/10 threads take 7.16/3.72/2.05/1.08 s.
  - Pinned to 4 Zen 5c cores it is 21% slower than on 4 Zen 5 cores at the same 2 GHz cap (2.58 vs 2.13 s), so 10 threads reach ~88% of the machine's capacity.
  - Blocks of 32 or 16 AOs instead of 64 gain 3–5%; thread binding gains nothing.

**A: in-memory J/K of several dms** (`nr_incore_batch.c`, from 2 dms).
- **K:** each packed ERI row (ij|kl), kl ≤ ij, read as a symmetric matrix M[k,l], yields all 8 index permutations of its integrals with two `dsymm` calls, M·Y[j] → Z[i] and M·Y[i] → Z[j].
  - Y holds rows i and j of all dms and of their transposes; Z accumulates K and Kᵀ.
  - The (ij|ij) element appears in both products and is halved. Symmetric dms need half the work, with K = Z + Zᵀ.
- **J:** packed rows in 64 × 1024 tiles, vj[rows] += P·dm[cols] and vj[cols] += Pᵀ·dm[rows] with `dgemm`.
- **Reproducibility:** static schedule and fixed-order reduction, so the result is bitwise reproducible for a given thread count.
- **Timings** (caffeine/SVP, 20 dms): 5.7 → 0.71 s (hermi=0) and 4.4 → 0.53 s (hermi=1). K runs at ~270 GFLOP/s, near this machine's peak at 2 GHz.
- **Gotcha:** with hermi=1 the per-dm kernel returns the lower triangle of K for *any* dm, and an upstream test (`test_uhf.py::test_energy_tot`) passes random non-symmetric dms with hermi=1. The symmetric formulations are therefore used only for dms symmetric to 1e-13; others take the general one and mirror its lower triangle.

**B: direct J/K of several dms** (`nr_direct_batch.c`).
- Each shell quartet is contracted with all dms in one pass. The dms and the thread-private sums are stored as [p,q,n], taken 4 dms at a time as vectors held in registers.
- The kernels are compiled for AVX2/FMA and generically, chosen at run time; PySCF itself builds with `-msse3`.
- **Screening:** the same per-quartet prescreen as `CVHFnr_direct_drv`, after a bound with max(dm_cond) that skips quartets the prescreen would reject.
- The thread-private sums use huge pages (`MADV_HUGEPAGE`): 5% on the alkane, nothing on caffeine.
- **Timings:** caffeine/SVP J+K for 20 dms 8.2 → 2.8 s (hermi=0) and 5.8 → 2.3 s (hermi=1); alkane J only for 20 dms 12.1 → 6.4 s.
- A first version with the dm loops in memory under the stock `-msse3` flags gave only 1.8×. The register-held 4-wide chunks gave the rest.
- **Upstream bug seen on the way:** `CVHFnrs8_vj_prescreen_block` tests `q_kl > 4*cutoff/rho` where the per-quartet J test implies `cutoff/(4*rho)`. Blocks are therefore skipped 16× too eagerly for J-only quartets. The effect is below 1e-12 here, and the batched driver does not use block screening.

**C: a single dm through the batched direct driver** (a scalar variant of the kernels).
- On a single SCF density: caffeine J+K 1.01 → 0.90 s and J only 0.92 → 0.85 s; alkane J+K 4.92 → 4.49 s and J only 4.31 → 3.93 s, i.e. 1.09–1.12×.
- Every direct SCF cycle now takes this path.

**D: DF J-only builds from an in-memory 3-center tensor.**
- For pure functionals, `df_jk.get_jk` called `get_j`, which evaluates the 3-center integrals twice in every call. It now builds `_cderi` once when `DF.build` would keep it in memory.
- It does so only for a Cholesky-decomposable metric. Both paths then fit with the same factorization; otherwise `cholesky_eri` would fall back to an eigendecomposition with a linear-dependency cutoff.
- **Timings** (caffeine/TZVP, 0.78 GB tensor built in 0.58 s): J 0.35 s → 0.035 s per call; the DF-PBE SCF 25.7 → 19.0 s in the same 16 cycles, energies 3e-12 Eh apart.

**E: in-memory J/K of a single symmetric dm in one pass** (`CVHFnrs8_incore_jk_1dm`).
- **What was slow:** the per-dm K kernel summed its dot products into elements of vk. The compiler must reload and store those at every step because they may alias the other updates, and the kernel also read and wrote along columns.
- **Change:** the formulation of A for one symmetric dm, reading the packed row in place, with J in the same pass. The inner loops are contiguous with 4-wide vector sums (AVX2/FMA and generic).
- **Timings** (caffeine/SVP): J+K 0.159 → 0.056 s, about the time it takes to stream the 3.7 GB of ERIs once. J alone stays at 0.043 s; K alone goes from 0.13 to 0.051 s.

**Exactness.**
- **Kernel tests** (`bench/kernels.py` v5): 13 J/K entries against `pyscf-base`, including in-memory and direct with 5 non-symmetric, 2 symmetric and 1 symmetric dm. All are within 6e-14; the difference comes from the integral library (qcint vs libcint).
- **Against the per-dm kernels of the same tree:** rounding level.
  - In memory: ≤ 6e-15.
  - Direct: ≤ 1e-12 relative for 20 dms. On the same input, upstream's own direct and in-memory J/K differ by 2.5e-12.
- **Tight validation:** SCF energies ≤ 7.7e-12 Eh (direct, and in memory at 20 GB); TDA excitations ≤ 2e-15 Eh with the shared SCF (below); Hessians ≤ 1.5e-10; DF-PBE 2.3e-12 Eh.
- **Upstream tests:** dft scf df grad hessian tdscf sgx give 856 passed and the known 6 failed (4 xcfun, 2 qcint SGX). There are new tests in `scf/test/test_vhf.py` (batched in-memory and direct, single dm, all hermi cases) and `df/test/test_df_jk.py`.

**Harness problem found while validating B: the tight SCF endpoint scatters between runs.**
- **Symptom:** the caffeine TDA case failed, with excitations 2.2e-9 Eh from the reference.
- **What it wasn't:** the batched J/K matched the old path to 1e-17 Eh on every Davidson call. From one fixed SCF solution, the TDA results of the old and new paths agreed to 3e-15.
- **Cause:** a tight direct SCF stops after 24–27 cycles depending on the summation order of its J/K, in base, G and It7 alike. The converged densities differ by up to 6e-9, which the energy does not show but excitation energies do.
- **Fix** (`98bdc34`): post-SCF cases (gradients, TD, Hessians) start from the reference's SCF solution, cached next to the reference. The caffeine TDA then agrees to 1e-15.

**Benchmarks** (`results/20261028-165620_it7-medium.json`, 2 reps ABBA; `…171459_it7-alkane.json` and `…173757_it7-direct-tda.json`, 1 rep).
- **G** is `perf` before It7 (`3ecf507dc`, worktree `pyscf-g`); **H** is `e904d7d84`. Both use qcint and `PYSCF_MAX_MEMORY=20000` unless noted.
- **Clocks:** boost. H's runs averaged 0–15% higher clocks than G's (shorter runs heat less), so the wall-time ratios overstate the gains a little. The J/K column (cProfile, J/K functions) shows the part It7 changed.
- **Cycles:** SCF cycle counts are identical in every pair.
- The A20 column is the user's original setup, from the final comparison above.

| workload | G (s) | H (s) | H vs G | J/K G → H (s) | H vs A20 |
|---|---|---|---|---|---|
| caffeine/SVP PBE SCF | 12.40 | 12.24 | 1.01× | 2.0 → 2.1 | 3.8× |
| caffeine/SVP B3LYP SCF | 14.01 | 11.71 | **1.20×** | 4.7 → 2.5 | 3.9× |
| caffeine/SVP r2SCAN SCF | 13.96 | 13.84 | 1.01× | 2.0 → 2.0 | 3.8× |
| caffeine/TZVP DF-PBE SCF | 26.73 | 18.92 | **1.41×** (1.35× at a fixed 2 GHz) | 8.7 → 0.3, plus the tensor build | 2.6× |
| caffeine⁺/SVP UKS B3LYP SCF | 31.24 | 26.95 | **1.16×** | 10.9 → 6.7 | 3.3× |
| benzene/SVP B3LYP gradient | 1.95 | 2.05 | 0.95× (noise) | 1.5 → 1.6 | 1.4× |
| caffeine/SVP B3LYP gradient | 11.22 | 11.09 | 1.01× | 9.4 → 9.3 | 1.2× |
| benzene/SVP B3LYP TDA, 5 states | 5.75 | 4.61 | **1.25×** | 1.34 → 0.18 | 2.8× |
| benzene/SVP B3LYP TDDFT, 5 states | 15.91 | 12.74 | **1.25×** | 3.6 → 0.5 | 2.9× |
| caffeine/SVP B3LYP TDA, 5 states | 75.95 | 35.24 | **2.16×** | 47.0 → 6.1 | **5.0×** |
| same with direct ERIs (`PYSCF_MAX_MEMORY=4000`) | 96.98 | 52.91 | **1.83×** | 67.8 → 23.5 | |
| benzene/SVP B3LYP Hessian | 29.59 | 27.70 | 1.07× | 16.9 → 15.0 | 2.2× |
| benzene/SVP PBE Hessian | 25.10 | 24.61 | 1.02× | 13.4 → 12.9 | |
| direct grid pipeline | 3.68 | 3.50 | 1.05× (noise) | – | 2.0× |
| n-C20H42/SVP B3LYP SCF | 62.83 | 59.07 | 1.06× | 47.7 → 44.3 | 1.5× |
| n-C20H42/TZVP PBE SCF | 319.0 | 297.7 | 1.07× | 284 → 263 | |
| n-C20H42/SVP r2SCAN SCF | 70.82 | 66.25 | 1.07× | 45.3 → 40.9 | |
| n-C20H42/SVP B3LYP gradient | 42.52 | 42.33 | 1.00× | 35.8 → 35.6 | |
| n-C20H42/SVP PBE TDA, 5 states | 98.65 | 72.05 | **1.37×** | 60.0 → 33.4 | |

- **Unchanged, as expected:**
  - SCFs that need only J with the ERIs in memory (PBE, r2SCAN): J was already bound by memory bandwidth.
  - Gradients: derivative integrals.
  - The integral part of direct SCF: the alkane SCFs gain only C's contraction savings.
- **Where the time is now:**
  - Caffeine TDA: J/K is 6 of 35 s, and the XC response (26 s) dominates.
  - Alkane SCFs: J/K is still 75–88%, nearly all of it integral evaluation.

## It8: qcint, 2026-10-28

`qcint` `perf` commits `49205fb` (A), `a95651f` (B); profile-guided build (C, `scripts/build_qcint_pgo.sh`); harness `bench/qcint/` (`qbench.c`, `dump_basis.py`, `eri_native_profile.py`), workspace `efc1186`, `f565c24`. The `pyscf` tree now links `install/qcint-pgo`.

**Harness.** `bench/qcint/qbench` loads a libcint/qcint build with `dlopen` and times its integral function over the
unique Schwarz-screened shell quartets of a molecule (dumped from PySCF by `dump_basis.py`), grouped by class
(angular momenta x primitive combinations), single thread pinned to one Zen 5 core. `--compare LIB2` loads a second
build with `dlmopen` and compares every integral. Same-ABI qcint builds swap into PySCF with `LD_LIBRARY_PATH`
(config env), so no PySCF rebuild is needed.

**Where the time goes** (stock qcint 6.2.0, AVX-512, caffeine/def2-SVP, 14.6M quartets, 5.6 s per pass):
- by primitive combinations per quartet: 1: 12% (3.6M quartets, scalar path), 2-7: 34% (6.2M, partly filled SIMD
  batches), >= 8: 54% (4.7M).
- the cost is overhead, not arithmetic: (ss|ss) with 29 primitive combinations 470 ns (~14 ns per combination beyond
  a fixed ~80 ns per quartet); (pp|pp) with 17 combinations 1.4 us.
- leaf functions (py-spy, PySCF's in-memory ERI build): CINT2e_loop 21.5%, CINTgout2e 14.1%, scalar Rys roots 12%,
  CINTg0_2e 8.9%, per-primitive contraction calls 7%, cart2sph and copies 7%, env setup 3%.

**A `49205fb`: segmented contractions summed directly; no hardware scatter.**
- For quartets whose shells each have one contracted function (all def2 sets), the coefficient of i is folded
  into the primitive prefactor (as j, k, l already were) and each SIMD batch is added straight into the output,
  instead of recording a contraction target per primitive quartet and calling CINTiprim_to_ctr for each one.
- GOUT_SCATTER (SIMDD = 8): a store and 8 scalar copies instead of `_mm512_i32scatter_pd` (microcoded on Zen 4/5): 2%.
- int2e 5.65 -> 4.99 s (1.13x), int2e_ip1 40.8 -> 35.9 s (1.14x), one core.
- Tried and dropped: a branch-free vectorized one-root Rys routine (all six intervals for every lane, vector exp):
  no gain; the scalar root code is cheaper than its profile share suggested, and AVX-512 runs at half rate on
  this core.
- AVX2 build of the same code: 7% slower than AVX-512 here (5.37 vs 5.00 s).

**Exactness.** qbench --compare against stock qcint, all quartets of water, benzene (def2-SVP, cc-pVDZ) and caffeine,
for int2e, ip1, ipip1, ip1ip2, ipvip1, cart, range-separated int2e: max difference 2.8e-14 on values up to 131 (as
large as qcint vs libcint); non-zero flags identical. libcint's test_int2e.py (adapted to the current API):
same pass/fail pattern as stock qcint.
- PySCF with each build swapped in (A, A+B, the PGO build): kernel tests pass. Tight validation of 22 cases passes,
  covering SCF, UKS, DF, gradients, TDA/TDDFT and all 11 Hessians (range-separated included).
  - Against unmodified PySCF: energies <= 2.7e-12 Eh, gradients <= 1.6e-12, excitations <= 4.6e-14 Eh,
    Hessians <= 6.9e-11.
- Upstream tests with the PGO build linked: 856 passed, the known 6 failed.

**B `a95651f`: the lanes of segmented batches summed once per quartet.** Each batch is added lane by lane to SIMD
accumulators (no transposition to per-lane blocks); the lanes are summed at the end of the quartet. int2e through
`_gout2e_acc`; the generated gout functions of the gradient and Hessian integrals (int2e_ip1, ip2, ipip1, ipvip1,
ip1ip2) through an accumulating mode of GOUT_SCATTER, switched on by a hidden thread-local only around them.
int2e 5.01 -> 4.78 s (5%), ip1 36.4 -> 35.4 s (3%).

**C: profile-guided build** (`scripts/build_qcint_pgo.sh`: instrumented build, ~4 min of qbench training on the
SCF, gradient, Hessian, Cartesian and range-separated integrals, rebuild with `-fprofile-use
-fprofile-partial-training`). int2e 4.73 -> 4.47 s (5.5%), ip1 35.3 -> 33.3 s (6%). LTO on top: nothing. Results
differ from the non-PGO build in rounding only (compiler choices under -ffast-math); short-range ERIs move by up to
1.7e-13, within the 3-6e-13 by which stock qcint and libcint differ on them.

**Cumulative, one core:** int2e 5.67 -> 4.47 s (1.27x), int2e_ip1 40.8 -> 33.3 s (1.23x).

**Harness: tight UKS SCF fragile.** scf_caffeine+_svp_b3lyp_uks with incremental direct J/K drifts by up to
5e-12 Eh per cycle near convergence, so conv_tol=1e-12 was met after 47-51 cycles or not within 100, by chance,
in every build (dev failed once, dev2 passed once). The case now rebuilds J/K every cycle (`f565c24`): 47-50 cycles
every time.

**Benchmarks** (`results/20261028-193453_it8-medium.json` 2 reps ABBA, `results/20261028-194620_it8-alkane.json` 1 rep).
- **Setup:** the same `pyscf` tree with stock qcint (H, via `LD_LIBRARY_PATH`) and with `qcint-pgo` (I).
  `PYSCF_MAX_MEMORY=20000`, boost clocks within a few % of each other in each pair. SCF cycle counts are identical.

| workload | H (s) | I (s) | I vs H | J/K H -> I (s) |
|---|---|---|---|---|
| n-C20H42/SVP B3LYP SCF | 58.6 | 48.8 | **1.20x** | 43.7 -> 33.7 (1.30x) |
| n-C20H42/TZVP PBE SCF | 291.4 | 252.9 | **1.15x** | 256.6 -> 218.2 (1.18x) |
| n-C20H42/SVP r2SCAN SCF | 65.8 | 56.5 | **1.17x** | 40.5 -> 31.2 (1.30x) |
| n-C20H42/SVP B3LYP gradient | 42.0 | 36.0 | **1.17x** | 35.3 -> 29.3 (1.21x) |
| n-C20H42/SVP PBE TDA | 71.2 | 65.1 | 1.09x | 33.1 -> 26.8 (1.23x) |
| benzene/SVP B3LYP gradient | 2.07 | 1.79 | **1.16x** | 1.62 -> 1.34 |
| caffeine/SVP B3LYP gradient | 10.95 | 9.58 | **1.14x** | 9.15 -> 7.74 |
| benzene/SVP B3LYP Hessian | 27.2 | 24.6 | 1.11x | 14.7 -> 12.2 |
| benzene/SVP PBE Hessian | 24.2 | 21.7 | 1.12x | 12.7 -> 10.2 |
| caffeine/SVP PBE, B3LYP SCF (ERIs in memory) | 12.0, 11.9 | 11.7, 11.8 | 1.01-1.03x | the ERIs are computed once |
| caffeine/SVP TDA, caffeine/TZVP DF-PBE SCF | 34.5, 19.3 | 34.3, 19.1 | 1.00x | no 4-center integrals per call |

- The alkane's direct J/K gains 1.30x, slightly more than the single-core int2e figure (1.27x). Its quartets are
  mostly contracted s/p shells, where the segmented path saves the most.
- **What is left in qcint:** the per-quartet fixed cost (~80 ns: environment setup, driver, cart2sph and copies),
  which dominates the quartets with 1-7 primitive combinations (47% of the time); and the scalar Rys roots for 2-3
  roots (~10%). Batching across quartets of one class would fill the SIMD lanes, but the 2D-integral kernels read
  each quartet's geometry as scalars, so that is a deep change.

## It9: semi-direct SCF, 2026-10-28

`pyscf` `perf` commit `0a6af55a2`; harness: `bench/diag/semidirect_stats.py` (+ `semidirect_count.c`),
`semidirect_profile.py`, `bench/qcint/qcost.c`, `bench/pyscf_conf.py` (`BENCH_SEMI_DIRECT=0|1`), kernels v6,
cases `scf_caffeine_tzvp_b3lyp` and `scf_caffeine_svp_camb3lyp`.

**Why.** Direct SCF evaluates every shell quartet it needs again in every cycle. For molecules whose s8 ERIs do
not fit in memory, the quartets that pass the Schwarz test (q_ij q_kl > `direct_scf_tol` = 1e-13) are a fraction
of the tensor:

| system | full s8 (GB) | Schwarz-significant (GB) | quartets |
|---|---|---|---|
| caffeine/def2-SVP | 4 | 2.5 | 1.5e7 |
| n-C20H42/def2-SVP | 58 | 9.7 | 8.6e7 |
| n-C12H26/def2-TZVP | 78 | 29 | 1.5e8 |
| caffeine/def2-TZVP | 60 | 41 | 1.1e8 |
| n-C20H42/def2-TZVP | 580 | 98 | 5.0e8 |

- n-C20H42/def2-SVP B3LYP, direct: 31.7 of 46.6 s in J/K, 11 calls.
- Every call evaluated 4.5-8.6 GB of these integrals (39-78M quartets). The incremental Fock build screens out
  at most half of them by the last cycle; the union over all calls is 8.6 GB.

**Change** (`_vhf.SemiDirectERI`, `nr_direct_batch.c`).
- `CVHFnr_direct_jk_batch` stores the integrals of a set of quartets when a call first evaluates them, and
  later calls read them. Quartets outside the set are evaluated as before.
- Each call screens exactly as without the cache (same `fprescreen`, same density bounds), so it contracts the
  same integrals: the results are direct SCF's, to rounding.
- **Layout:**
  - per pair row ij, the stored kl in loop order (int32 `ksh<<16|lsh`);
  - a state byte per quartet: not evaluated yet, stored, or zero;
  - the integral blocks back to back.
  - The index costs 5 bytes per quartet. Memory is committed as blocks are first stored, so quartets no call
    needs cost no RAM.
  - The loop over the quartets not in the set skips stored ones by merging with the row's sorted list.
- **Safety:** a cache is used only by calls with the atm/bas/env it was made for (geometry, basis, omega,
  integral cutoffs) and the same q_cond. So `with mol.with_range_coulomb(...)`, another geometry or a changed
  cutoff falls back to direct evaluation.
- **`SCF.semi_direct`** (default True; config `scf_hf_SCF_semi_direct`):
  - `SCF.get_jk` attaches a cache to each direct-SCF `vhfopt`, the range-separated ones included, within 3/4 of
    the memory left under `max_memory`.
  - TDDFT/CPHF response J/K through `mf.get_jk` read the same cache.
  - Setting it to False releases the integrals at the next J/K call.

**Which quartets, when not all fit.** Keeping the quartets with the largest q_ij q_kl helped little: on the TZVP
alkane, 14.7 GB of them saved ~15% per cycle (224.2 s vs 256.7 s direct).
- **Time per integral varies ~20-fold between classes** (`bench/qcint/qcost.c`, one core, qcint-pgo): from 65 ns
  for uncontracted (ss|ss) down to 3.4 ns for (pd|dd)-type blocks.
- **The cache keeps the quartets with the largest value:** estimated evaluation time per integral, times u, the
  share of the cycles expected to need the quartet. u is 1 from q_ij q_kl = 1e-7 up and falls linearly in
  log q to 0.05 at the cutoff, calibrated on the SVP alkane's per-call screening.
- **The time model** is a 5-parameter fit over ~8000 class timings (def2-SVP/TZVP, cc-pVDZ):
  80 + nprim (9 + .5 nroots g + .15 nroots ncart) + 1.3 ncart ns. Here nprim is the number of primitive
  combinations, g = (li+lj+1)(lk+ll+1) and ncart the number of Cartesian functions. Its ranking holds nearly
  what the measured times would.
- **Selection** takes a value histogram over all Schwarz-significant quartets (`CVHFsd_histogram`, 4096 bins):
  1.8 s for the TZVP alkane's 5e8 quartets, 0.1 s when everything fits.

| share of one cycle's integral time held by a 14 GB cache (qcost) | by q_ij q_kl | by modelled time/byte | by measured time/byte |
|---|---|---|---|
| caffeine/def2-TZVP (41 GB significant) | 0.30 | 0.60 | 0.62 |
| n-C20H42/def2-TZVP (98 GB) | 0.12 | 0.44 | 0.44 |

**Exactness.**
- **Unit test:** `test_vhf.py::test_semi_direct` covers full and partial caches; J+K, J-only and K-only; hermi
  0/1; one or several dms; bypass under another omega; SCF energies; switching off.
- **Kernel tests v6:** 12 new entries for J/K from a full and a 40% cache (5 non-symmetric, 2 symmetric and 1
  symmetric dms), all within 6.3e-14 of unmodified PySCF's direct J/K, the same as the direct path.
- **Tight validation against `pyscf-base`:**
  - At the default 4000 MB, the caches are partial for the alkanes and complete for caffeine. 10 cases: SCF
    energies ≤ 3.0e-12 Eh; the caffeine TDA, whose Davidson J/K read the cache, ≤ 2.1e-15 Eh.
  - At 20000 MB: the alkane SVP B3LYP and r2SCAN (complete caches) and TZVP PBE (14.7 GB partial) ≤ 4.6e-13 Eh;
    caffeine/SVP CAM-B3LYP (regular ERIs in memory, long-range K semi-direct) 7.3e-12 Eh; caffeine/TZVP B3LYP
    (partial) 2.7e-12 Eh.
  - Tight cycle counts differ by one in some cases, the known endpoint scatter of tight direct SCF (It7).
- **Range-separated hybrids:** CAM-B3LYP, wB97X and HSE06 (benzene, direct) agree with semi-direct off to
  ≤ 3e-12 Eh. Each uses two caches, full-range and long/short-range.
- **Harness fix:** the new caffeine/TZVP B3LYP case did not converge in 100 cycles in unmodified PySCF at tight
  settings (incremental J/K drift, It6), so it rebuilds J/K every cycle like the TZVP alkane.

**Benchmarks**
- Runs: `results/20261028-221349_it9-alkane.json`, 1 rep, same tree with `BENCH_SEMI_DIRECT=0` (off) and on,
  `PYSCF_MAX_MEMORY=20000`, boost clocks.
- The "on" runs averaged 0.1-0.5 GHz higher Zen 5 clocks, as faster code does. The J/K column is the part that
  changed.

| workload | off (s) | on (s) | speedup | J/K off -> on (s) | peak RSS off -> on |
|---|---|---|---|---|---|
| n-C20H42/SVP B3LYP SCF | 47.5 | 25.3 | **1.88x** | 32.5 -> 10.5 | 1.3 -> 10.9 GB |
| n-C20H42/SVP r2SCAN SCF | 57.1 | 36.5 | **1.57x** | 31.2 -> 7.8 | 1.5 -> 11.0 GB |
| n-C20H42/SVP PBE TDA, 5 states | 67.3 | 52.2 | **1.29x** | 27.9 -> 11.0 | 2.2 -> 11.7 GB |
| n-C20H42/TZVP PBE SCF | 259.1 | 192.3 | **1.35x** | 224.2 -> 154.5 | 2.4 -> 16.4 GB |

Medium molecules (`results/20261028-223438_it9-medium.json` at 20000 MB, `…224403_it9-4000.json` at the
default 4000 MB; 2 reps ABBA, within 3%):

| workload | off (s) | on (s) | speedup | J/K off -> on (s) |
|---|---|---|---|---|
| caffeine/TZVP B3LYP SCF (14.7 of 41 GB cached) | 151.9 | 90.3 | **1.68x** | 135.6 -> 74.1 |
| caffeine/SVP CAM-B3LYP SCF (regular ERIs in memory, long-range K cached) | 24.3 | 13.2 | **1.84x** | 15.8 -> 4.8 |
| caffeine/SVP B3LYP SCF, 4000 MB (all 2.5 GB cached) | 23.2 | 13.5 | **1.72x** | 13.7 -> 3.8 |
| caffeine+/SVP UKS B3LYP SCF, 4000 MB | 41.8 | 26.7 | **1.57x** | 21.2 -> 6.1 |
| caffeine/SVP B3LYP TDA, 5 states, 4000 MB | 50.9 | 43.4 | **1.17x** | 20.9 -> 12.5 |

- **CAM-B3LYP** now costs about what B3LYP does with the ERIs in memory (11.8 s, It8). Its long-range K was
  always direct, even when the regular ERIs were in memory.
- **At the 4000 MB default**, caffeine/SVP SCF gets most of the 20 GB in-memory speed (13.5 vs 11.8 s).
- **The TDA gains least:** with 20 trial dms per J/K call, the vector kernels' contraction is most of a call
  even when it reads stored integrals.

- **Per call** (SVP B3LYP): the first call 3.98 s vs 3.73 s direct (storing 8 GB), later calls 0.47-1.0 s vs
  2.1-4.0 s.
- **TDA:** reads the cache its SCF filled, in every Davidson J build.
- **TZVP:** the first call also builds the index, 2.6 s above direct in total; later calls save a third.

**What limits the calls that read the cache.**
- A call on the SVP alkane takes 0.57 s at 10 threads (3.97 s at 1): J alone 0.25 s, K alone 0.41 s. That is
  ~54 ns per quartet at 1 thread for blocks of 14 integrals on average.
- It is not bandwidth: the stored integrals stream at 2 GB/s per thread.
- Two A/B tests changed nothing beyond the ~10% clock drift between runs minutes apart, and were reverted:
  - prescreen and kernels inlined into a per-row loop instead of three indirect calls per quartet;
  - J and symmetric-dm K accumulated transposed, which makes the innermost loops contiguous.
- So the cost is the kernels' per-quartet overhead on the mostly s/p blocks: loop setup, and loop exits whose
  trip counts change from quartet to quartet. Kernels specialized by block shape would be the next step.

**Memory.** A direct SCF now uses up to 3/4 of the memory left under `max_memory`, as in-memory ERIs already
could (`scripts/pyscf-env.sh` says so). Run several jobs at once with lower `PYSCF_MAX_MEMORY` each, or set
`mf.semi_direct = False`.

**Clock note.** `scaling_max_freq` reads 2.0 GHz on every core, but the cores boost to 4.7-4.9 GHz
(amd-pstate-epp, active; `/proc/cpuinfo`). The value no longer shows whether the firmware clamp is on.

## AO-value cache test: radial factors vs AO values, 2026-10-29
Question: how much memory does caching only each shell's radial part save, compared with caching the AO values,
and what does each cost per pass over the grid (an SCF cycle or response iteration)?

Run: `bench/diag/ao_radial_cache.py` with `ao_radial.c`, 10 threads, default level-3 grids.
- **Radial cache:** for each 56-point block and shell kept by the screen index, store the contracted radial factor
  e(r) = Σ_p c_p exp(-a_p r²). Deriv 1 also stores the -2a-weighted sum.
  - The AO values are rebuilt from it with PySCF's own polynomial and c2s code.
  - The rebuilt values equal `eval_ao` bit for bit, as do the copied-back full-cache values; every block was checked.
- **Full cache:** the finished AO values of the same blocks and shells.
- **Each pass was timed two ways:**
  - in `block_loop` blocks: dense 67200-point blocks in RAM. "zeros" is `eval_ao` with every shell screened, i.e.
    only writing the block.
  - fused: each 56-point block goes into a per-thread buffer that stays in cache, then is discarded.

Median of 5 interleaved passes; times in s per pass.

| case | deriv | AO values, screened (GB) | radial (GB) | ratio | block_loop: zeros / eval / radial / full | fused: eval / radial / full |
|---|---|---|---|---|---|---|
| caffeine SVP | 0 | 0.35 | 0.17 | 2.1× | .023 / .032 / .026 / .028 | .021 / .004 / .005 |
| caffeine SVP | 1 | 1.41 | 0.34 | 4.2× | .098 / .100 / .106 / .121 | .029 / .012 / .019 |
| caffeine TZVP | 0 | 0.68 | 0.27 | 2.6× | .047 / .055 / .052 / .058 | .029 / .007 / .010 |
| caffeine TZVP | 1 | 2.73 | 0.53 | 5.1× | .195 / .202 / .213 / .240 | .048 / .026 / .037 |
| C20H42 SVP | 0 | 0.85 | 0.47 | 1.8× | .106 / .138 / .116 / .120 | .068 / .018 / .017 |
| C20H42 SVP | 1 | 3.42 | 0.94 | 3.6× | .451 / .462 / .492 / .520 | .112 / .061 / .064 |
| C20H42 TZVP | 0 | 1.50 | 0.70 | 2.1× | .200 / .228 / .214 / .221 | .102 / .033 / .031 |
| C20H42 TZVP | 1 | 6.01 | 1.40 | 4.3× | .825 / .831 / .872 / .931 | .176 / .113 / .116 |

- **Memory:** the radial cache is 1.8-2.6× smaller for LDA and 3.6-5.1× for GGA/meta-GGA.
  - Per shell the ratio is 1/3/5/7 (deriv 0) and 2/6/10/14 (deriv 1) for s/p/d/f.
  - The H-rich alkane has the lowest ratios.
  - Building it once takes 0.04-0.17 s.
- **In `block_loop` blocks, `eval_ao` costs what writing its dense block costs.**
  - For GGA, writing zeros alone comes within 1-3% of a full evaluation, at ~23.5 GB/s.
  - Neither cache saves time. Both are a few % slower, because they read the cache on top of the same writes.
  - On the alkane, 2/3 of the bytes written are zeros for screened shells (34% of block-shell pairs are kept).
- **Fused, AO evaluation is 3.4-4.7× cheaper for GGA, with no cache.**
  - The radial cache then cuts it a further 1.6-2.4× (GGA) or 3-6× (LDA).
  - The full cache is no faster than the radial one: it is bound by RAM reads (52-74 GB/s) of 2-5× the bytes.
- **Conclusion:** a cache pays only once AO evaluation and its consumers work on cache-sized blocks, and then the
  radial form is the one to keep. The first lever is the memory traffic of the dense blocks, which the rho and
  Vxc kernels also pay when they read them back.
- **Caveat:** the fused numbers cover AO evaluation only. Small blocks change the consumers' GEMM shapes and the
  Vxc accumulation, which this test does not measure.

## It10: AO evaluation on the screened path, 2026-10-29

`pyscf` `perf` commit `0b787b90e` (A). B is a prototype in `bench/diag/fused_xc.{py,c}`, not in the tree.

**A. `eval_ao` leaves screened AO values unwritten** (`0b787b90e`)
- **Why:** the AO-cache test showed that `eval_ao` is bound by writing its AO block.
  - On the screened path, 46% (caffeine/SVP) to 66–79% (n-C20H42/SVP) of that block are zeros for screened
    shells.
  - The sparse kernels never read them.
- **Change:**
  - `GTOeval_skip_screened` in `libcgto` turns off the zero fill for one call, using a per-thread flag.
  - `eval_gto`/`eval_ao(zero_screened=False)`.
  - `block_loop(zero_screened=False)` applies it to blocks yielded with a mask whose length is a multiple of
    `ALIGNMENT_UNIT`.
  - `nr_rks`, `nr_uks`, `nr_rks_fxc`/`_rks_fxc_batch` and `nr_uks_fxc` opt in through `_sparse_reader_kw`.
    They do so only when NumInt's own `block_loop`/`eval_ao`/`eval_rho1`/`eval_rho2`/`_gen_rho_evaluator` are
    used and the dms and orbitals are real.
- **Exactness: bit for bit.**
  - With NaN written into every value left unwritten, every opted-in path equals the zero-filled run bit for bit
    on n-C20H42 and caffeine/SVP (`bench/diag/screened_unwritten_check.py`; 9.3e8 NaNs per GGA call on the
    alkane). Covered: LDA/PBE/B3LYP/r2SCAN, RKS/UKS, MO-tagged and plain dms, f_xc.
  - Kernel tests pass.
  - Tight validation, FULL + SPARSE (21 cases) vs `pyscf-base`:

    | quantity | largest difference |
    |---|---|
    | energy | 1.2e-11 Eh |
    | gradient | 3.8e-12 |
    | Hessian | 4.5e-12 |
    | excitation energy | 4.6e-14 Eh |

  - Upstream dft gto tdscf grad hessian tests: 655 passed, 4 failed (the xcfun tests; xcfun is not built).
- **Timings** (10 threads, zeros vs unwritten, interleaved):

  | | zeros | unwritten | |
  |---|---|---|---|
  | `nr_rks`, n-C20H42/SVP, PBE | 1.207 s | 0.871 s | 1.39× |
  | same, B3LYP | 1.186 s | 0.843 s | 1.41× |
  | same, r2SCAN | 1.950 s | 1.616 s | 1.21× |
  | `nr_rks`, caffeine/SVP, PBE/B3LYP/r2SCAN | | | 1.07–1.10× |
  | SCF, n-C20H42/SVP, B3LYP (`PYSCF_MAX_MEMORY=20000`) | 24.7 s | 21.6 s | 1.14× |
  | same, r2SCAN | 31.9 s | 28.8 s | 1.11× |
  | SCF, caffeine/SVP, B3LYP and r2SCAN | | | 1.03× |

- **Harness pitfalls:**
  - `bench/diag/run_in.py` replaces `PYSCF_MAX_MEMORY` with 4000 unless the config sets it
    (`G=pyscf:PYSCF_MAX_MEMORY=20000`). With 4000 the semi-direct cache is smaller, and the same SCF A/B gave
    1.03–1.08×.
  - `lib.temporary_env(numint.NumInt, eval_ao=...)` restores a staticmethod as the bare function, because
    `getattr` unwraps it. That broke `NumInt.eval_ao` for every later test in the pytest worker (17 failures).
    The test now restores `NumInt.__dict__['eval_ao']`.

**B. Prototype: AO values computed inside the It6 kernels** (`bench/diag/fused_xc.{py,c}`)
- **What:** `FUSEDeval_rho`, `FUSEDdot_ao_aow` and `FUSEDdot_ao_wv_ao` are `VXCeval_rho_sparse_gemm`,
  `VXCdot_ao_aow_sparse_gemm` and `VXCdot_ao_wv_ao_sparse_gemm` with one change: the gather from `eval_ao`'s
  block is replaced by evaluating each 224-point group's AOs straight into the gather buffers, with PySCF's GTO
  code.
  - Optionally the AOs come from a radial cache: contracted radial factors per 56-point block and unscreened
    shell, built once.
- **Exactness:** `nr_rks_fused` follows `nr_rks` with a plain dm step by step. It equals `nr_rks` bit for bit on
  caffeine SVP/TZVP and n-C20H42 SVP/TZVP, for PBE and r2SCAN, with and without the cache.
- **Timings:** seconds per call, 10 threads, median of 5 interleaved. "MO dm" is `nr_rks` with the MO-tagged dm
  that SCF passes.

  | system | xc | `nr_rks` | `nr_rks` MO dm | fused | fused + radial cache | cache |
  |---|---|---|---|---|---|---|
  | caffeine SVP | PBE | 0.341 | 0.402 | 0.272 | 0.230 | 0.34 GB |
  | caffeine SVP | r2SCAN | 0.674 | 0.551 | 0.671 | 0.572 | |
  | caffeine TZVP | PBE | 0.842 | 0.817 | 0.715 | 0.673 | 0.53 GB |
  | caffeine TZVP | r2SCAN | 1.886 | 1.273 | 1.777 | 1.697 | |
  | C20H42 SVP | PBE | 0.919 | 0.892 | 0.808 | 0.625 | 0.94 GB |
  | C20H42 SVP | r2SCAN | 1.679 | 1.624 | 1.592 | 1.409 | |
  | C20H42 TZVP | PBE | 1.834 | 1.967 | 1.582 | 1.447 | 1.40 GB |
  | C20H42 TZVP | r2SCAN | 3.978 | 3.031 | 3.805 | 3.617 | |

- **GGA:**
  - 1.14–1.25× without the cache, because the AOs are evaluated twice per call (for ρ and for Vxc).
  - 1.25–1.48× with the cache, and 1.21–1.75× against the SCF (MO dm) path. The cache builds in 0.05–0.14 s.
- **Meta-GGA:** 1.0–1.19×. The prototype is slower than the SCF path on caffeine and the TZVP alkane: it
  computes τ from the dm (three more ng·ns² GEMMs per group), while `eval_rho2` multiplies the AO gradients by
  the occupied orbitals.
- **Where the time is:** after A, the AO block traffic left is smaller than the AO-cache test suggested. Most of
  each call is the GEMMs, the gathers of dm blocks and the scatter-adds.
- **Not integrated.** Integration would need:
  - the kernels in `libdft`, with the group code shared;
  - dispatch in `nr_rks`/`nr_uks`/f_xc;
  - several dms batched per AO evaluation (UKS α/β, TDDFT trial densities);
  - an MO-path ρ kernel for meta-GGA;
  - a lifetime and memory budget for the radial cache.

## It11: sparse XC kernels that compute the AO values in place, 2026-10-29

`pyscf` `perf` commit `474f6366c`. This is It10 B built into NumInt.

**What**
- **C, `lib/dft/nr_numint_fused.c`:**
  - `VXCfused_eval_rho` is `_eval_rho_sparse` for a batch of dms.
  - `VXCfused_eval_rho_mo` is `eval_rho2`'s orbital path (`VXCdot_ao_mo_sparse_gemm` + `_contract_rho`) for a
    batch of orbital sets.
  - `VXCfused_dot_wv` is `_dot_ao_ao_sparse` (LDA, with hermi), `_dot_ao_aow_sparse` and `_tau_dot_sparse` for a
    batch of potentials.
  - `VXCfused_radial_fill` fills the radial cache.
  - Each kernel evaluates a 224-point group's AO values directly into the gather buffers, once for the whole
    batch, using the GTO functions `eval_ao` calls. The values then go through the same dgemm/dsyrk calls and
    sums as before.
  - The It6 group code moved to `nr_numint_gemm.h`.
- **Python, `numint.py`:**
  - `_fused_xc` returns a `_FusedXC` for `nr_rks`, `nr_uks`, `nr_rks_fxc`, `nr_uks_fxc`, `cache_xc_kernel` and
    `cache_xc_kernel1` when all of these hold:
    - `FUSED_XC` (config `dft_numint_fused_xc`);
    - the conditions of `_sparse_reader_kw`;
    - spherical GTOs;
    - every `block_loop` block takes the sparse path.
  - Otherwise those functions run as before.
  - `_FusedXC` runs their loops over the same blocks, with the same LibXC calls and sums.
  - Densities take the path `_gen_rho_evaluator` would take. Its setup moved into `_rho_setup`/`_rho1_preferred`,
    which both share.
  - UKS evaluates α and β in one kernel call.
  - The XC matrices of many sets are split over calls, to bound the threads' private matrices.
- **The radial cache** lives in `grids._fused_ao_data`, checked against mol and the grids by content on every
  use.
  - It is built when it takes less than `RADIAL_CACHE_FRACTION` (default 1/4) of the memory left.
  - Sizes: 0.34 GB caffeine/SVP, 0.53 GB caffeine/TZVP, 0.94 GB alkane/SVP, 1.40 GB alkane/TZVP.
  - SCF builds it and TDDFT reuses it.

**Exactness: bit for bit** (`bench/diag/fused_numint_check.py`).
- On caffeine and n-C20H42/SVP, 36 results equal the `block_loop` path bit for bit:
  - `nr_rks` and `nr_uks` with MO-tagged dms, plain dms, and 3 non-symmetric dms at hermi=0;
  - `nr_rks_fxc` at hermi 0 and 1, and `nr_uks_fxc`;
  - `cache_xc_kernel` and `cache_xc_kernel1`, RKS and UKS;
  - each for LDA, PBE and r2SCAN.
- They also match with the radial cache, without it, and with one set per `VXCfused_dot_wv` call. Every call took
  the fused path (42/42).
- Both density paths for MO-tagged dms (each forced) are bit-identical as well.
- Gate:
  - kernel tests pass;
  - tight validation FULL + SPARSE (21 cases) gives the same largest differences as It10 (energies ≤ 1.2e-11 Eh,
    gradients ≤ 3.8e-12, Hessians ≤ 4.3e-12, excitations ≤ 4.6e-14 Eh);
  - upstream dft gto tdscf grad hessian: 656 passed, 4 failed (the xcfun tests);
  - `dft/test/test_numint.py::test_fused_xc` added.

**Timings.** Per call, 10 threads, block_loop path → fused with the radial cache:

| system | `nr_rks` PBE / r2SCAN | `nr_uks` PBE / r2SCAN | `nr_rks_fxc` (5 dms) PBE / r2SCAN |
|---|---|---|---|
| caffeine/SVP | 1.67× / 1.46× | 1.58× / 1.49× | 1.46× / 1.27× |
| caffeine/TZVP | 1.45× / 1.27× | 1.37× / 1.25× | 1.33× / 1.23× |
| n-C20H42/SVP | 1.58× / 1.56× | 1.62× / 1.53× | 1.47× / 1.23× |
| n-C20H42/TZVP | 1.47× / 1.35× | 1.45× / 1.28× | 1.28× / 1.16× |

`nr_uks` was measured before α and β shared one ρ kernel call.

End to end (`results/20261029-091520_it11-medium.json`: medians of 2 ABBA reps; `20261029-092429_it11-alkane.json`:
1 rep; `PYSCF_MAX_MEMORY=20000`; configs `U` = `BENCH_FUSED_XC=0` and `F` = `BENCH_FUSED_XC=1`):

| case | U (s) | F (s) | |
|---|---|---|---|
| caffeine/SVP PBE SCF | 11.05 | 9.04 | 1.22× |
| caffeine/SVP B3LYP SCF | 11.44 | 9.29 | 1.23× |
| caffeine/SVP r2SCAN SCF | 13.44 | 11.45 | 1.17× |
| caffeine⁺/SVP UKS B3LYP SCF | 26.15 | 21.71 | 1.20× |
| caffeine/SVP B3LYP TDA, 5 states | 33.64 | 25.24 | 1.33× |
| benzene/SVP B3LYP TDDFT, 5 states | 12.43, 14.94 | 8.48, 8.67 | 1.45–1.74× |
| benzene/SVP B3LYP Hessian | 24.07 | 21.46 | 1.12× |
| n-C20H42/SVP B3LYP SCF | 21.84 | 19.18 | 1.14× |
| n-C20H42/SVP r2SCAN SCF | 28.67 | 23.15 | 1.24× |
| n-C20H42/SVP PBE TDA | 47.96 | 41.93 | 1.14× |
| n-C20H42/TZVP PBE SCF | 166.7 | 162.7 | 1.02× (J/K 139 s) |

- In these runs the worker filed the fused kernels under "other". `worker.py` now counts them as `xc_kernels`,
  including their AO evaluation.
- On caffeine TDA, the XC part fell from 26.4 s (`xc_kernels` + `ao_eval`) to 18.8 s.
- Still on the old path:
  - gradients and the Hessian's own XC terms (`deriv=2` AOs);
  - NLC (VV10);
  - dense molecules (water, small benzene blocks);
  - cartesian bases.

## It12: XC terms of gradients and Hessians, 2026-10-29

`pyscf` `perf` commit `1ccef1836`. Worktree `pyscf-it11` (`474f6366c`) is the "before" build.

**Why** (`bench/diag/deriv_xc_time.py`, profiles; caffeine/def2-SVP B3LYP, per call):

| term | time | where it went |
|---|---|---|
| grad `get_vxc` | 1.77 s | dense `_scale_ao` passes 0.48, `eval_gto` (deriv 2) 0.42, gather GEMMs 0.39, `_make_dR_dao_w` 0.29 |
| hess `_get_vxc_diag` | 3.0 s | GEMMs 0.94, `eval_gto` (deriv 3) 0.86, `_scale_ao` 0.72 |
| hess `_get_vxc_deriv2_dm` | 6.3 s | numpy `einsum` per atom 3.5 |
| hess `_get_vxc_deriv1` | 12.3 s (r2SCAN 35.3 s) | per-atom gather GEMMs 5.1, per-atom dense `_scale_ao` over the whole AO block 4.9 |

- AO evaluation is only 3–7% of the two large Hessian terms, so fusing it alone would not have helped them.
- The weights of each atom's terms are not local: caffeine's atoms are active on 98% of the 224-point groups, and
  the alkane's on 55–60%. Skipping inactive groups would save little.

**What**
- **`VXCfused_dot_terms`** (`nr_numint_fused.c`): sums of products of weighted AO values up to third
  derivatives, computed in place per group. `_eval_group` now covers deriv 2 and 3 through `GTOprim_exp` and
  `GTOshell_eval_grid_cart_deriv2/3`; no radial cache for those.
  - The terms are recipes (`numint._xc_grad_terms`, `_xc_hess_diag_terms`) stacked along the grid points: one
    GEMM per output and group.
  - Used by `grad.rks/uks.get_vxc` and `hessian.rks/uks._get_vxc_diag` through `_FusedXC`.
- **`VXCdot_sets_aow_ao_sparse`** (`nr_numint_sparse.c`) computes the per-atom matrices of
  `_get_vxc_deriv1` for all atoms per block.
  - Each group's AO values are gathered once into buffers the threads share, and the threads take the
    (atom, direction) sets, with a barrier per group.
  - There are no weighted AO arrays and no private matrices. Each matrix is summed in group order, independent
    of the thread count.
  - The meta-GGA τ part is one `dsyrk`.
  - UKS LDA now adds the vxc part to the atoms' rows as RKS does.
- **`_get_vxc_deriv2_dm`:** the per-atom `einsum('scg,btcg->bst')` is one GEMM over all atoms
  (`_atom_pair_dot`).

**Exactness** (`bench/diag/deriv_xc_check.py`, references saved from `474f6366c`):
- Every term agrees to ≤ 2.9e-14 relative, for RKS caffeine and UKS benzene⁺ with SVWN, B3LYP and r2SCAN.
- Gate:
  - kernel tests pass;
  - tight validation FULL + SPARSE (21 cases) passes, with Hessians within 4.3e-12;
  - the `hessian` suite (9 water Hessians: LDA/r2SCAN/CAM-B3LYP RKS, LDA/PBE/r2SCAN/wB97X UKS, DF RKS/UKS)
    agrees with unmodified PySCF to ≤ 6.7e-11;
  - upstream tests: 658 passed, 4 failed (the xcfun tests);
  - new tests `test_dot_sets_aow_ao` and `test_fused_xc_deriv`.

**Per call** (caffeine/SVP; benzene⁺/SVP UKS):

| term | SVWN | B3LYP | r2SCAN | benzene⁺ UKS (SVWN / B3LYP / r2SCAN) |
|---|---|---|---|---|
| grad `get_vxc` | 0.43 → 0.26 s | 1.77 → 0.58 s | 2.36 → 1.05 s | 1.9× / 2.9× / 2.1× |
| hess `_get_vxc_diag` | 0.87 → 0.42 s | 3.01 → 0.92 s | 4.37 → 1.82 s | 1.8× / 2.7× / 2.0× |
| hess `_get_vxc_deriv2_dm` | 1.77 → 1.24 s | 6.33 → 4.08 s | 9.67 → 6.80 s | 1.2× / 1.3× / 1.2× |
| hess `_get_vxc_deriv1` | 7.94 → 3.71 s | 12.26 → 6.90 s | 35.3 → 16.3 s | 2.9× / 1.5× / 1.8× |

**End to end** (`results/20261029-111718_it12-deriv.json` medians of 2, and `20261029-112227_it12-hess-caffeine.json`
1 rep; P = `pyscf-it11`, N = `1ccef1836`; `PYSCF_MAX_MEMORY=20000`):

| case | P (s) | N (s) | |
|---|---|---|---|
| benzene/SVP B3LYP gradient | 1.61 | 1.27 | 1.27× |
| caffeine/SVP B3LYP gradient | 9.69 | 8.60 | 1.13× (J/K 7.6–8 s) |
| benzene/SVP B3LYP Hessian | 21.68 | 20.45 | 1.06× |
| benzene/SVP PBE Hessian | 19.06 | 18.07 | 1.05× |
| caffeine/SVP B3LYP Hessian | 211.6 | 198.3 | 1.07× (XC 69.2 → 56.8 s; J/K 117 s) |

- `hess_caffeine_svp_b3lyp` is a timing-only case in `bench/cases.py` (no suite).
- What is left of the Hessian's XC time is mostly the CPHF response: `nr_rks_fxc` for 3·natm dms per iteration.
  This is the low-rank (MO-basis) f_xc candidate in "Next iterations".

## It13: CPHF XC response from the factors of the response dms, 2026-10-29

`pyscf` `perf` commits A `53bd01c13` and B `d88076cb8`. Worktree `pyscf-it12` (`1ccef1836`) is the "before" build.

**Why.** After It12, most of the Hessian's XC time is the CPHF response: `nr_rks_fxc` of 3·natm dms per Krylov
iteration. Those dms are dm1 = C x Cocc^T + h.c., of rank 2·nocc, and the solver needs only C^T v1 Cocc.

### A: fused fxc blocks (`_fused_fxc_blksize`)
- **Problem:** `nr_rks_fxc` gave the fused kernels `_rks_fxc_batch`'s grid blocks, so that both paths agreed
  bit for bit. Those blocks shrink as 1/nset, because `_rks_fxc_batch` holds 2·nset AO arrays per block.
  - The fused kernels hold no AO arrays. But `VXCfused_dot_wv` allocates and sums nthreads·nset private
    [nao,nao] matrices per block: 3.6 GB per block for 186 dms of n-C20H42/SVP.
  - `bench/diag/fxc_blocks.py` (It12 tree, LDA, 186 dms): 64 blocks take 76.8 s, 11 blocks 45.7 s, so about
    0.59 s per block.
  - At 11 blocks, 18, 62 and 186 dms all cost about 243 ms per dm.
- **Fix:** block_loop's blocks, with fewer points only where rho1 and wv of all dms would exceed a quarter of
  `max_memory`. `nr_uks_fxc` takes the same rule; before, it used block_loop's blocks with no bound on rho1/wv.
- Where the blocks differ, the fused fxc results now agree with `_rks_fxc_batch` to rounding instead of bit for
  bit. The two still agree bit for bit where everything fits in one block, as in `test_fused_xc`.
- **Upstream** (`pyscf-base`, per-dm sparse kernels, `fxc_tree.py`) takes 292.9 s for the same 186-dm LDA call.
  It12 was already 3.8× faster; with A it is 6.6× faster.

### B: factored path (`_FusedXC.rks_fxc_mo`, `VXCfused_eval_rho_lowrank`, `VXCfused_dot_ao_mo`)
- **Densities from the factors:**
  - Notation: A = C x is per dm, B = Cocc is shared. On each 224-point group, TA[c] = ao[c]·A and TB[c] = ao[c]·B.
  - ρ = 2 Σ TA0·TB0, ∇ρ = 2 Σ (TAx·TB0 + TA0·TBx), τ = Σ_x Σ TAx·TBx.
  - GGA takes Σ TAx·TB0 = Σ_i ∂_x φ_i Z_i, with Z = A·TB0^T. That is two GEMMs of the size of TA per dm
    instead of four; a first version with Y = D φ0 took three.
- **Potential:** v1·Q (Q = Cocc) is added on the group's AO rows with one stacked GEMM per dm and group,
  ns × nq × K, where K = ng (LDA), 2ng (GGA) or 5ng (meta-GGA).
  - Each thread keeps private [nset,nao,nq] matrices, summed by a deterministic reduction.
  - C^T (v1 Q) is applied once at the end.
- **Flops per grid point and dm**, with r = nq = nocc:

  | | dm path | factored, per dm |
  |---|---|---|
  | LDA | 3·ns² | (2r + 2nq)·ns |
  | GGA | 4·ns² | (4r + 4nq)·ns |
  | meta-GGA | 13·ns² | (8r + 10nq)·ns |

  Once per pass, the factored path also pays 2·ns·(r+nq) per AO component for TB and ao·Q.
- **Path choice:** `_gen_rhf_response` (singlet None, hermi 1, MOs given) attaches `vind.vind_mo(dm1, x)`,
  which returns C^T vind(dm1) Cocc. `hessian.rhf.gen_vind` uses it.
  - Each call takes the factored XC path where `lowrank_cheaper(xctype, nocc, nocc, nset)` puts its flops
    below 0.8 of the dm path's; otherwise it calls vind(dm1).
  - The choice is per call because the Krylov batches shrink as vectors converge, and the per-pass work does
    not amortize over a few dms.
- **Memory:** the dms go in passes whose private v1·Q copies fit in half of `max_memory`. Blocks are sized so
  that rho1 and wv fit in a quarter.
- **Applicability:** the factored path is offered for any molecule (`_fused_xc(match_block_loop=False)`). It
  does not reproduce a block_loop path, so it does not need the sparse switch.

**Exactness**
- `lowrank_fxc_check.py`: the XC response agrees with C^T `nr_rks_fxc`(dm1) Cocc to ≤ 8.1e-15 relative
  (12 cases).
- `vind_mo` against the projected `vind`:
  - ≤ 1.2e-14 where the ERIs are in memory (benzene, caffeine/SVP);
  - 3e-14–1.1e-12 with semi-direct J (caffeine/TZVP, the alkane).
  - There, two identical J builds already differ by 7–8e-14 in the AO basis, and by 1.3e-12 in the MO basis,
    where the coefficients (up to 49.5) amplify it (`j_repro.py`).
- **Unit tests:**
  - `test_fxc_lowrank`: SVWN, PBE and r2SCAN, in one pass, and in one-dm passes of 224-point blocks;
  - `test_cphf_xc_lowrank`: both paths of `vind_mo` against `FUSED_XC=False`, to 1e-13.
- **Gate:**
  - kernel tests pass;
  - tight validation FULL and SPARSE pass (the alkane SCF energies within 2.7e-12 Eh);
  - the `hessian` suite passes: water Hessians within 1.0–2.1e-11, and 6.7e-11 with DF;
  - the benzene Hessians agree within 4.3e-12;
  - upstream tests (`scf df grad hessian tdscf dft`): 850 passed, 4 failed, the same xcfun tests as on
    unmodified master.
  - The gate ran on A and B together. A alone (a temporary worktree with the It12 libraries, whose C code is
    identical) passes `test_numint`, `test_tdrks` and the RKS Hessian tests, except the known xcfun failure.

**Per call** (`lowrank_fxc_check.py`, 3·natm dms; medians of 3 interleaved runs; 10 threads;
`max_memory` 16000). Each cell gives It12 dm path → dm path with A → factored (B), and It12 / B.

| system (nocc, dms) | SVWN | B3LYP | r2SCAN |
|---|---|---|---|
| benzene/SVP (21, 36) | 0.56 → 0.63 → 0.16 s (3.5×) | 0.83 → 0.88 → 0.49 s (1.7×) | 2.47 → 2.56 → 0.88 s (2.8×) |
| caffeine/SVP (51, 72) | 6.77 → 6.22 → 2.21 s (3.1×) | 8.77 → 8.36 → 5.93 s (1.5×) | 26.1 → 25.3 → 11.6 s (2.3×) |
| caffeine/TZVP (51, 72) | 25.6 → 22.4 → 4.18 s (6.1×) | 34.0 → 29.9 → 11.6 s (2.9×) | 91.4 → 89.9 → 22.2 s (4.1×) |
| n-C20H42/SVP (81, 186) | 76.1 → 44.4 → 21.8 s (3.5×) | 92.4 → 59.4 s, dm path kept (1.6×; factored 53.4 s) | 170.3 → 172.3 → 105.6 s (1.6×) |

- **Model check:** the factored/dm flop ratio was 0.22–0.68 in the 11 cases where the model chose the factored
  path. There, the measured time ratio was 0.19–0.71.
  - Relative to the dm path, a factored flop costs about 0.85× (LDA), 1.1–1.24× (GGA) and 1.04–1.15×
    (meta-GGA) on the dense molecules, and 0.74–0.91× on the alkane.
  - At the 0.8 threshold, the worst case is therefore break-even (GGA, few occupied orbitals). The one miss is
    the alkane with B3LYP (flop ratio 0.99): it keeps the dm path, which is 1.11× slower than factored would be.
- Benzene's dm path has the same blocks before and after A. The 4–12% differences there are run-to-run noise:
  the two runs were hours apart, and the calls take under 3 s.

**End to end** (Hessians; P = `pyscf-it12`, N = It13; `PYSCF_MAX_MEMORY=20000`). Benzene is medians of 2
(`results/20261029-172327_it13-hess.json`), caffeine 1 rep (`20261029-172759_it13-hess-caffeine.json`).
J/K is the harness's `jk` category. CPHF XC is the tottime of the kernel wrappers in the runs' profiles:
`dot` + `_rho_kernel` before, `rho_lowrank` + `dot_ao_mo` after.

| case | P (s) | N (s) | | CPHF XC (s) | J/K (s) |
|---|---|---|---|---|---|
| benzene/SVP B3LYP | 20.11 | 18.32 | 1.10× | 5.0 → 2.9 | 11.6 → 12.0 |
| benzene/SVP PBE | 17.71 | 15.84 | 1.12× | 4.5 → 2.6 | 9.9 → 9.9 |
| benzene/SVP r2SCAN | 30.20 | 20.24 | 1.49× | 15.0 → 4.9 | 9.8 → 10.0 |
| caffeine/SVP B3LYP | 198.0 | 178.9 | 1.11× | 53.2 → 35.9 | 116.2 → 114.2 |
| caffeine/SVP r2SCAN | 280.0 | 199.4 | 1.40× | 147.7 → 66.3 | 91.6 → 92.0 |

- The before columns include the SCF's XC kernels (about 1–3 s); after, those fall below the profile's top 12.
- J/K is now about two thirds of the B3LYP Hessians and nearly half of the r2SCAN ones.
- The harness's `worker.py` now counts the It12 and It13 kernel wrappers (`dot_terms`, `_dot_sets_aow_ao`,
  `rho_lowrank`, `dot_ao_mo`) under `xc_kernels`; these two result files predate that and show them under
  `other`.
- New timing-only cases: `hess_benzene_svp_r2scan`, `hess_caffeine_svp_r2scan`.

## Swarm review after It13, 2026-10-29

**What ran.** A workflow of 17 agents on the It13 tree (`perf` `d88076cb8`). It was read-only apart from short
1-thread experiments.
- Eight area analysts: J/K, XC, TD, gradients and Hessians, UKS and DF, Python overhead, SCF driver, system and
  build.
- One skeptical verifier per area, which reran the analyst's key measurements and tried to refute each finding.
- A synthesis that merged duplicates across areas and ranked what survived.

56 findings: 48 confirmed or adjusted, 8 refuted.
- Full report: `results/profile-it13/swarm/report.md`. §2 ranks 25 items; §3 gives designs for the top 8.
- Analyst and verifier data per finding: `swarm/findings.json`.
- The agents' prototype scripts are in `swarm/prototypes/<area>/`. They are unreviewed and keep the paths they
  ran with.

**Profile used.**
- `results/20261029-180928_profile-it13.json`: 10 threads, full suite, `BENCH_TOP=30`.
- Its summary: `results/profile-it13/summary.txt`.
- 1-thread native profiles: `profile-it13/native_*.txt`.

The profile runs overlapped. This was my error.
- The five caffeine/benzene native profiles ran at the same time.
- The 10-thread suite started at 18:09:28, while the caffeine SCF native profile ran until 18:09:59.
- As a result, the XC kernels of `scf_caffeine_svp_{pbe,b3lyp}` read about 10–15% high.
- The native profiles' absolute times are about 2× inflated. Their percentages are usable, but 1→10-thread
  ratios taken from them are not.
- Run profiles one at a time.

**Ranked opportunities.** Savings are the verifiers' 10-thread estimates. None has been measured end to end.
"caf" is caffeine/SVP and "bz" is benzene/SVP.

| # | opportunity | expected saving | exactness | effort |
|---|---|---|---|---|
| 1 | Hessian 2e J/K: `int2e_ip1ip2`/`int2e_ipvip1` only for the rows the pair loop reads (atoms ≤ A) | caf B3LYP Hessian −28 to −34 s of 181 | bitwise | S |
| 2 | Hessian diagonal 2e blocks from translational invariance: no `int2e_ipip1`, no A=A blocks | caf a further −25 to −27 s; bz −3 to −4 s | ≤ 7e-12 on diagonal blocks (qcint's TI error) | M |
| 3 | `hess_elec`: GEMMs instead of 3-operand `numpy.einsum` and dm1 rebuilt for every pair | caf −8.5 to −11 s | 6.5e-15 | S |
| 4 | `-O3 -march=x86-64-v3 -ffp-contract=off` for libdft and libcgto's grid files | XC 3–5% (SCF); caf Hessian −4 to −6 s | bitwise | S |
| 5 | Adaptive AO block size (64 → 32/16) in `CVHFnr_direct_drv` when a call has few tasks | bz Hessians −4.5 to −6 s (25–35%); bz gradient −0.6 to −0.8 s | rounding | S–M |
| 6 | TDA/RPA/Casida XC response from the trial-vector factors (`rks_fxc_mo`) | caf TDA −3.5 to −4.1 s; bz TDDFT ≈ −2.6 s | ≤ 2e-14 | M |
| 7 | numpy's and scipy's own OpenBLAS pools spin about 134 ms after each call: A/B `OPENBLAS_THREAD_TIMEOUT`, `OPENBLAS_NUM_THREADS`, OMP and malloc settings | SCFs −0.25 to −1.8 s (unmeasured) | bitwise (timeout) | config |
| 8 | Grid grouping: an int64 box key and a stable argsort instead of `numpy.unique(axis=0)` | caf SCF −0.16 s; alkane −0.4 s | bitwise | S |
| 9 | GGA density on the MO path via Z = C·v0 (2 GEMMs instead of 4) | caf PBE/B3LYP −0.6 to −0.75 s | rounding | M |
| 10 | UKS in-core J/K: both spin dms in one ERI pass | caf⁺ UKS −2.3 to −3.0 s | rounding | S–M |
| 11 | Gradient J/K: an s8 driver with 3 of 4 centre derivatives, contracted straight into dE/dR | alkane gradient −5.3 to −6.5 s (≈ 20%) | rounding | L |

Three more items are large but have no bench case yet:
- the VV10 pair kernel: ≈ −150 to −250 s per caffeine wB97M-V SCF;
- the UKS factored CPHF/TD response: ≈ −35 to −42 s per caffeine⁺ B3LYP Hessian;
- DF-K of response dms from their factors: DF hybrid TD 1.45–1.75×.

**Opt-in only (approximations):**
- Hessian derivative-integral screening. Upstream's `_make_vhfopt` is dead code, because `rhf.py:192` tests the
  intor names without their suffixes.
- Davidson restricted to the target roots.
- A looser CPHF.
- Coarser grids.
- Frozen core.
- float32 storage in the semi-direct cache.
- Becke pair screening.

**Ruled out**, among others:
- cartesian contraction of the derivative integrals;
- `-O3`/PGO for libcvhf (42% slower);
- libxc built with `-march` (bitwise neutral);
- SMT;
- BLIS/AOCL;
- `OPENBLAS_CORETYPE` changes;
- a different eigensolver (it changes cycle counts);
- MO-basis J for TD below ≈ 280 dms.

**Proposed order** (report §6). Steps 1 and 2 are done; see "Thread pools" and "It14" below.
1. The thread-pool A/B (#7), with no code. Adopt the winner in `scripts/pyscf-env.sh` and `bench/common.py`,
   then re-profile.
2. It14, Hessian derivative J/K and `hess_elec`: #1, #2, #5, #3. The summed estimate takes the caf B3LYP Hessian
   from 181 s to about 105–119 s.
3. It15, XC setup, grid build and the libxc interface: #8, #14, #18, #22.
4. It16, fused XC kernels: #4, then #9, #16 and the NPdgemm chunks.
5. It17, TD response: #6, #12, #17, then #20.
6. It18, UKS: #10, then bench cases and the UKS factored response.
7. It19, derivative J/K drivers: #11, #15.

## Thread pools: `OPENBLAS_THREAD_TIMEOUT=20` (swarm #7), 2026-10-29

**Problem.** numpy and scipy each bundle their own pthread OpenBLAS (numpy's `libscipy_openblas64_`, scipy's
`libscipy_openblas`), each with OMP_NUM_THREADS = 10 threads.
- After a threaded call, the idle workers spin for 2^28 TSC ticks (about 134 ms) before they sleep.
- PySCF's OpenMP regions that start in that window share the cores with 9, or after scipy and then numpy, 18
  spinning threads.
- `run_tests.sh` already set `OPENBLAS_THREAD_TIMEOUT=4`, copied from upstream CI. The benchmarks and
  `pyscf-env.sh` never did.

**Measurements: `bench/diag/blas_pools.py`** (caffeine/SVP sizes, 10 threads).
- **CPU burned while the main thread sleeps 0.5 s after a call:**
  - 1.2 s after a numpy GEMM, a numpy ddot of 128k elements, or a scipy eigh;
  - 2.4 s after an eigh followed by a GEMM;
  - 0.05 s after a PySCF `lib.dot`, which is libgomp's own short spin.
- **One in-core J+K build (180 ms of OpenMP), right after the call vs after a pause:**

  | right after | default | timeout 4 | `OPENBLAS_NUM_THREADS=1` |
  |---|---|---|---|
  | a numpy GEMM | 210 vs 188 ms | 180–184 ms | 179–183 ms |
  | a scipy eigh | 207 vs 184 ms | 180–184 ms | 179–183 ms |
  | eigh, then GEMM | 258 vs 185 ms | 180–184 ms | 179–183 ms |

- **Short OpenMP calls** (`get_overlap_cond`, `condense`) were not slowed with one pool spinning: the 20 hardware
  threads absorb 9 spinners. The swarm's 5 ms vs 0.13 ms came from the overlapping profile runs.
- **eigh(F,S) and GEMM back to back**, median ms (several runs; scipy's spinning pool also slows numpy's GEMM):

  | n | default eigh / GEMM | timeout 4 | timeout 16 | timeout 20 | `NUM_THREADS=1` |
  |---|---|---|---|---|---|
  | 246 | 4.6–5.2 / 0.15 | 4.5–4.6 | 3.9–4.3 | 4.0 | 4.7 / 0.49 |
  | 520 | 19–21 / 1.2–1.3 | 20–26 | 18 | 16 | 29 / 4.5 |
  | 872 | 46–50 / 6.2 | 60–63 / 3.6–5.4 | 47–55 / 3.5 | 47 / 3.4 | 110 / 21 |

**End to end** (`results/20261029-201727_pools-ab.json`): medians of 3 ABBA runs, 10 threads,
`PYSCF_MAX_MEMORY=20000`, `pyscf` at `d88076cb8`.

| case | default (s) | timeout 4 (s) | timeout 20 (s) | default / timeout 20 |
|---|---|---|---|---|
| scf_caffeine_svp_b3lyp | 9.38 | 5.32 | 5.45 | 1.72× |
| scf_caffeine+_svp_b3lyp_uks | 21.60 | 14.49 | 14.84 | 1.46× |
| scf_benzene+_svp_r2scan_uks | 4.18 | 2.13 | 2.18 | 1.92× |
| scf_c20h42_svp_b3lyp | 19.49 | 15.94 | 15.97 | 1.22× |
| tda_caffeine_svp_b3lyp | 25.48 | 25.14 | 24.97 | 1.02× |
| hess_benzene_svp_b3lyp | 17.56 | 17.42 | 17.35 | 1.01× |
| grad_benzene_svp_b3lyp | 1.41 | 1.33 | 1.35 | 1.04× |
| grid_caffeine_svp | 3.82 | 3.41 | 3.43 | 1.11× |

- **Where it shows:** the SCF's XC kernels, about 1.85× faster (caffeine B3LYP 4.8–5.0 → 2.6–2.7 s; the alkane
  6.4 → 4.1 s). Each SCF cycle calls eigh and numpy just before the XC kernels. TD and Hessians call numpy
  rarely between their long kernels.
- **Results:**
  - identical bit for bit wherever a case is deterministic (in-core SCFs, TDA, gradient, grid);
  - the semi-direct alkane SCF and the direct-J/K Hessian keep their usual run-to-run spread (3.6e-12 Eh,
    8.8e-14) under every setting, with the same cycle counts.
- **Decision:** `OPENBLAS_THREAD_TIMEOUT=20` (about 0.5 ms) goes in `scripts/pyscf-env.sh` and in
  `bench/common.py`'s pinned environment, for every tree including `pyscf-base` and the wheel.
  - Timeout 4 is as fast end to end, but eigh at n = 872 is 30% slower: every LAPACK-internal BLAS call wakes
    sleeping threads.
  - `OPENBLAS_NUM_THREADS=1` makes eigh 2.3× and GEMM 6× slower at n = 872.
- **Comparability:** benchmark times before this change include the penalty on both sides of every
  comparison, so they are not comparable with times after it.

## It14: Hessian two-electron terms and the direct J/K driver's blocks, 2026-10-29

`pyscf` `perf` commits:
- A `4034c2ae6`: J/K driver blocks;
- B `fb7275305`: rows that are read, and translational invariance;
- C `5c07d15d0`: `hess_elec`.

These are swarm items #5, #1+#2 and #3. Worktree `pyscf-it13` (`d88076cb8`) is the "before" build. All times
use the pinned `OPENBLAS_THREAD_TIMEOUT=20` (previous section).

**Why.** After It13, derivative J/K was 60% of the caffeine B3LYP Hessian: 107.8 of 181 s, in 73 calls (ipip1 ×1,
ip1ip2 ×24, ipvip1 ×24, make_h1 ×24). `hess_elec`'s three-operand `numpy.einsum`s took another 8.8–11.3 s.

### A: adaptive AO blocks in `CVHFnr_direct_drv` (#5)
- **Problem:** the driver's tasks are the (j,k,l) blocks of 64 AOs, and each task loops over the i blocks. Benzene
  (114 AOs) has 8 tasks per gradient call, and the Hessian's per-atom calls have similarly few. At 10 threads,
  derivative J/K therefore scaled only 2.6× (gradient) and 3.2× (Hessian).
- **Fix:** halve the blocks, down to 16 AOs, until there are at least 16 tasks per thread. The same applies to
  `CVHFnr_direct_ex_drv`.
- **Required alongside:** `keys_cache`, which tracks a thread's output blocks, was sized for 64-AO blocks. Smaller
  blocks would overflow it, so the new `CVHFallocate_JKArray_bs` sizes it from the actual block size.
  `CVHFallocate_JKArray` (64 AOs, used by `nr_sr_vhf.c`) is unchanged.
- **Effect on results:** rounding-level only. The order in which threads write back their blocks was already
  dynamic.

### B: only the rows the pair loop reads, and diagonal blocks from translational invariance (#1, #2)
- **Rows:** the pair loop of `_partial_hess_ejk` reads, for atom A, only the rows of the ip1ip2/ipvip1 contractions
  that belong to atoms B ≤ A. All other rows were computed and thrown away, so every atom pair was computed twice.
  - The ip1ip2 calls now take k shells, and the ipvip1 calls j shells, only up to the last of those atoms.
- **Translational invariance:** when atmlst holds every atom, Σ_B ∂²E/∂R_A∂R_B = 0 at fixed density gives
  ej[A,A] = −Σ_{B≠A} ej[A,B], and likewise ek.
  - Then int2e_ipip1 is not computed, the rows of A itself are dropped, and the first atom needs no call at all.
  - With a subset of atoms, ipip1 still gives the diagonal blocks.
- **One function for all callers:** `hessian.rhf._partial_hess_2e(mol, dm_j, dms_k, k_fac, atmlst, with_j,
  with_k, omega)` serves:
  - RHF `_partial_hess_ejk`;
  - UHF `_partial_hess_ejk`, with dms_k = [dm0a, dm0b] and k_fac = 2;
  - the long-range K of range-separated hybrids in `rks`/`uks.partial_hess_elec`, which was mixed into veff with
    the XC terms and is now `de2 -= (alpha-hyb) * ek_lr`.
  - XC has no grid response here, so it is not translation-invariant and keeps its own diagonal terms.

### C: `hess_elec` with GEMMs (#3)
- **Before:** `hess_elec` rebuilt dm1[B] = mo1[B] Cᵀ and its energy-weighted version for every pair (A,B), with
  `numpy.einsum` (three operands, no BLAS).
- **Now:** `_hess_elec_mo1` forms once per atom h1ao[A] C − s1ao[A] C e and Cᵀ s1ao[A] C, then two GEMMs against
  all stacked mo1[B] and mo_e1[B]. It is used by RHF and per spin by UHF.
- The lower-triangle-plus-mirror convention is kept.

**Exactness** (`bench/diag/hess_ejk_check.py`, 1 thread, against copies of the replaced code):
- Off-diagonal blocks are identical bit for bit, for RHF and UHF, J only, range-separated K, and all-atom,
  reversed and subset atom lists. The subset path is bit-for-bit identical everywhere.
- Diagonal blocks from translational invariance:

  | system | ej | ek | long-range K |
  |---|---|---|---|
  | water | 8.1e-13 (max \|ej\| 7.3) | 6.7e-13 (max \|ek\| 1.1) | ≤ 5.2e-14 (water and ethylene) |
  | ethylene | 1.1e-12 (max \|ej\| 13.2) | 6.4e-13 | |
  | ethylene⁺ UHF | 2.8e-12 | 2.2e-13 | |
  | benzene | 7.3e-12 (max \|ej\| 22.5) | 1.2e-12 | |

  - This is the integrals' own translational-invariance error, not summation order.
  - It stays below the Hessian spread between builds that It7 and It8 recorded (up to 1.5e-10).
- `hess_elec` terms: ≤ 4.3e-16.
- 1 thread, benzene:
  - two-electron blocks 31.45 → 10.92 s (2.9×); J only 27.52 → 9.40 s;
  - `hess_elec` terms 0.23 → 0.003 s.

**Gate**
- Kernel tests pass.
- Tight validation passes on the hessian, full and sparse suites:
  - water Hessians (all functional types, RKS/UKS, DF) within 8.6e-12–1.8e-11, DF 6.7e-11 (as in It13);
  - benzene Hessians 6.9–7.3e-12 (4.3e-12 in It13; the new part is the translational-invariance diagonal);
  - caffeine gradient 1.6e-12.
- Upstream tests: 850 passed, 4 failed (the known xcfun failures).

**Timings** (P = `pyscf-it13`, N = It14; 10 threads; `PYSCF_MAX_MEMORY=20000`; medians of 3 ABBA runs,
`results/20261029-211033_it14-hess-grad.json`; caffeine: means of 2,
`results/20261029-212113_it14-hess-caffeine.json`). J/K is the harness's `jk` category.

| case | P (s) | N (s) | | J/K P → N (s) |
|---|---|---|---|---|
| hess_benzene_svp_b3lyp | 17.98 | 8.28 | 2.17× | 11.93 → 2.63 |
| hess_benzene_svp_pbe | 16.12 | 7.61 | 2.12× | 10.26 → 2.14 |
| hess_benzene_svp_r2scan | 20.12 | 12.05 | 1.67× | 10.10 → 2.16 |
| grad_benzene_svp_b3lyp | 1.45 | 0.71 | 2.04× | 1.30 → 0.57 |
| grad_caffeine_svp_b3lyp | 8.11 | 7.67 | 1.06× | 7.48 → 7.00 |
| grad_c20h42_svp_b3lyp | 29.11 | 29.21 | 1.00× | 27.44 → 27.44 (64-AO blocks kept: 288 tasks) |
| hess_caffeine_svp_b3lyp | 180.8 | 105.0 | 1.72× | 115.8 → 52.0 |
| hess_caffeine_svp_r2scan | 201.0 | 135.0 | 1.49× | 93.0 → 38.6 |

- **`hess_elec`:** the harness's `numpy` category (mostly the einsums) drops from 15.2 to 3.7 s (caffeine
  B3LYP) and from 16.7 to 5.2 s (r2SCAN).
- **Against the swarm's estimate:** it predicted 181 → 105–119 s for the caffeine B3LYP Hessian; the result is
  105 s.
- **What is left in the Hessians:** the CPHF XC response is unchanged (caffeine: 44.6 s B3LYP, 86.0 s r2SCAN).
  - For B3LYP it now nearly equals J/K (52 s), and for r2SCAN it is the largest part.
  - On benzene, XC (3.9 s B3LYP, 7.5 s r2SCAN) exceeds J/K (2.1–2.6 s).
- **Unit test:** `test_partial_hess_2e_translational_invariance` (`hessian/test/test_rhf.py`) checks that the
  diagonal blocks from translational invariance equal those from int2e_ipip1 to 1e-9, for RHF, UHF-type spin
  densities and range-separated K.

## It15: grid grouping key and threaded xc_deriv transforms, 2026-10-29

Swarm items #8 and #22, in `pyscf` `perf` commits A `a737220e0` (grid key) and B `84f2271ca` (xc_deriv).
Worktree `pyscf-it13` is the "before" build: It14 changed nothing these cases run.

**Dropped from the plan.** Two items lost their target once the thread-pool fix was in. Evidence:
`results/20261029-215557_profile-it14.json`, run with `OPENBLAS_THREAD_TIMEOUT=20`.
- **#14, the duplicated XC setup:** `get_overlap_cond` and `condense` now cost 0.01–0.03 s per SCF, down from
  0.3–0.5 s.
- **#18, libxc in one parallel region:** libxc now costs 0.14–0.18 s per caffeine SCF (was 0.67–0.88 s) and
  scales about 5.6× on 10 threads.

The "fused-context" slowdowns the swarm saw were the spinning pools.

### A: grid points grouped by an integer box key (#8)
- **Before:** `arg_group_grids` sorted the (x,y,z) box ids as structured rows (`numpy.unique(axis=0)`, single
  thread): 0.16 s per caffeine grid and 0.41 s for the alkane. After the thread-pool fix that is 3% of a caffeine
  SCF.
- **Now:** a mixed-radix int64 key and one stable argsort. The ids are clipped to [-1, boxes], so the key increases
  with the rows' lexicographic order, and its stable argsort is the same permutation.
- **Check (`bench/diag/grid_group_check.py`):** identical permutations in all 10 tests, covering water to the
  alkane, caffeine at level 5, and points displaced by N(0, 3 bohr). Times:

  | grid | before | after |
  |---|---|---|
  | caffeine | 165 ms | 13 ms |
  | alkane | 406 ms | 31 ms |
  | caffeine, level 5 | 515 ms | 39 ms |

- **Test:** `test_arg_group_coords` now also covers displaced points. It passes with both versions.

### B: xc_deriv transforms on all threads (#22)
- **Before:** the kernels of `xc_deriv.c` ran on one thread, and so did `transform_xc`'s fancy-index gathers and
  additions in numpy.
- **Now:**
  - `VXCunfold_sigma_spin0/1`, `VXCud2ts`/`VXCts2ud` and `VXCfg_to_direct_deriv` run over 1024-point blocks with
    OpenMP.
  - The row gather in `_unfold_gga` uses the new `VXCgather_rows`.
  - `transform_xc` records each `xc_tensor.transpose(...)[diag_idx] += xc_sub` as pairs of row numbers. To get
    them it applies the same transpose and indexing to arrays of row numbers. `VXCadd_rows_indexed` then adds the
    pairs in the same order at every point.
  - Within one update the target rows are distinct; the check asserts this. So the sums equal numpy's.
- **Bit for bit (`bench/diag/xc_deriv_check.py`):** `transform_xc` matches the old Python code driving the old
  library for GGA and MGGA, spin 0 and 1, orders 1–4. So do `ud2ts`, `ts2ud` and the fg kernel.
- **Times at 1M points, transform only:** 1.3–1.8× faster.
  - Spin-1 order 3: GGA 1.39 → 0.77 s, MGGA 2.56 → 1.53 s.
  - The rest is memory traffic of the derivative tensors: 4 GB at 1M points for spin-1 GGA order 3.
- **`micro_libxc`** (`results/20261029-220536_it15-xcderiv.json`, medians of 3): 1.69 → 1.43 s, with `xc_post`
  0.76 → 0.47 s. Third-derivative calls are 1.3–1.4× faster, first-derivative calls unchanged.

**Gate**
- Kernel tests pass.
- Tight validation passes on the full and sparse suites, except one run of `scf_caffeine_svp_camb3lyp`:
  - It did not converge to conv_tol=1e-12 within 100 cycles (1.9e-9 Eh off).
  - Reruns (`results/camb3lyp-flaky.log`) failed 1 time in 3 on both the It15 tree and `pyscf-it13`.
  - The SCF's long-range K uses the batched J/K kernels, which neither It14 nor It15 touched.
  - So this is the incremental-J/K stall that NOTES records for the TZVP and UKS cases.
  - The case now rebuilds J/K in tight mode (`full_jk=True`), like those. Its reference was regenerated, and 3 of
    3 runs pass within 2.3e-13–1.8e-12 (`results/camb3lyp-fulljk.log`).
- Upstream tests: 851 passed, 4 failed (the known xcfun failures).

**Timings** (P = `pyscf-it13`, N = It15; 10 threads; medians of 5 ABBA runs;
`results/20261029-224239_it15-scf.json`)

| case | P (s) | N (s) | | grid sort P → N (s) |
|---|---|---|---|---|
| scf_caffeine_svp_b3lyp | 5.36 | 5.17 | −0.19 s (3.5%) | 0.168 → below the top 40 |
| scf_c20h42_svp_b3lyp | 15.64 | 15.21 | −0.43 s (2.7%) | 0.417 → below the top 40 |
| scf_benzene+_svp_r2scan_uks | 2.12 | 2.12 | within the ±7% spread | 0.080 → below the top 40 |

- On benzene⁺ the parts do show the gain: the grid sort −0.08 s and `_unfold_gga` 0.052 → 0.021 s.
- Results are identical where the case is deterministic.

## It16: the fused XC kernels: AVX2 flags, GEMM groups of 2 blocks, GGA densities from Z, 2026-10-29

`pyscf` `perf` commits:
- A `930f39c41`: build option `NUMINT_X86_64_V3`.
- C `a8a68d87f`: `GEMM_NBLK` 2.
- B `0835ee427`: GGA densities from Z, and the density path by flop count.

These are swarm items #4, #16 and #9. Worktrees: `pyscf-it15` (before, stock flags), `pyscf-it16a` (A) and
`pyscf-it16c` (A+C), the last two built with `-DNUMINT_X86_64_V3=ON`. The `pyscf` tree is now configured with
that option; it stays in the CMake cache, and a fresh build must pass it (How to).

### A: AVX2 for the numint and GTO grid kernels (#4)
- **Problem:** the stock `-msse3 -O2` leaves the elementwise loops of the fused kernels scalar (`_contract_mo`,
  `_contract_group`, the weighted gathers in `VXCfused_dot_wv`).
- **Fix:** `-DNUMINT_X86_64_V3=ON` compiles `dft/nr_numint.c`, `nr_numint_sparse.c`, `nr_numint_fused.c` and
  `gto/grid_ao_drv.c`, `deriv1.c`, `deriv2.c` with `-O3 -march=x86-64-v3 -ffp-contract=off`.
  - Every other library keeps the stock flags (It3: `-march=native` everywhere made J/K 4–6% slower).
  - The option is off by default, because the libraries then need an AVX2 CPU.
- **Bit for bit, because FMA contraction is off and nothing is reassociated:**
  - all 72 entries of `kernels.py` against `pyscf-it15` at 1 thread with `--rtol 0`;
  - every gradient and Hessian XC term of `deriv_xc_check.py` (caffeine RKS, benzene⁺ UKS; SVWN, B3LYP,
    r2SCAN);
  - the CPHF factored response `rks_fxc_mo` (benzene, caffeine; 3 functionals).
- **Timings** (10 threads, medians of 3 ABBA runs, `results/20261029-231043_it16a-flags.json`):

  | case | before (s) | after (s) | |
  |---|---|---|---|
  | caffeine B3LYP SCF | 5.26 | 4.97 | 1.06× |
  | caffeine r2SCAN SCF | 7.14 | 6.84 | 1.05× |
  | DF-TZVP SCF | 10.89 | 10.56 | 1.03× |
  | caffeine TDA | 25.55 | 23.90 | 1.07× (XC 18.5 → 16.9 s) |
  | benzene Hessian | 8.51 | 7.91 | 1.08× |
  | grid pipeline | 3.18 | 3.20 | unchanged; dense `eval_ao` is bound by writing its arrays |

### C: GEMM groups of 2 grid blocks (#16)
- **Problem:** the sparse and fused kernels gather the AOs unscreened on a group of `GEMM_NBLK` blocks and run one
  GEMM over the group. With 4 blocks (224 points) a thread's GGA AO buffer is 1.2 MB at ns = 170, above the
  1 MB L2.
- **Fix:** 2 blocks halve the buffer, at nearly the same mean ns (caffeine/SVP 152 vs 154).
  - `numint.py` reads the size from the library (`VXCfused_gemm_nblk`) for `group_naos` and `rks_fxc_mo`'s
    alignment.
- **Results** change by rounding: Vxc ≤ 1.5e-15 relative, f_xc 2e-17, exc identical. The fused and block_loop paths
  still agree bit for bit.
- **Timings on top of A** (`results/20261029-232522_it16c-nblk.json`):

  | case | A (s) | A+C (s) | |
  |---|---|---|---|
  | caffeine B3LYP SCF | 4.93 | 4.49 | 1.10× (XC kernels 2.36 → 1.96 s) |
  | caffeine r2SCAN SCF | 6.97 | 6.60 | 1.06× |
  | DF-TZVP SCF | 10.62 | 10.21 | 1.04× |
  | alkane SCF | 14.92 | 14.64 | 1.02× |
  | caffeine TDA | 23.89 | 23.54 | 1.015× |
  | benzene Hessian | 7.86 | 7.82 | within noise |

  - The 1-thread gain the swarm measured was 5%. The larger 10-thread gain fits the cache argument.

### B: GGA densities from the orbitals with one GEMM for the gradient; density path by flop count (#9)
- **The Z trick:**
  - `VXCfused_eval_rho_mo` formed the GGA gradient from v0 = ao[0]C and three more GEMMs v_c = ao[c]C, with
    rho_c = 2 Σ_o v0 v_c.
  - With Z = C v0ᵀ (one GEMM of the same size), rho_c = 2 Σ_n ao[c,n] Z[n]. That is two GEMMs per group instead
    of four, as It13's factored CPHF kernel already does. Meta-GGA keeps the v_c for tau.
- **The path choice:**
  - The fused path now picks between the orbital and density-matrix kernels by their flops summed over the AO
    groups (`_FusedXC.mo_path_cheaper`).
  - Before, it copied `_rho1_preferred`'s pair-mask ratio, which was tuned for the unfused kernels.
  - Flops per point and set (2-block groups):

    | system | xctype | orbitals then | orbitals with Z | dm |
    |---|---|---|---|---|
    | caffeine/SVP | GGA | 61.8k | 31.4k | 49.4k |
    | caffeine/TZVP | GGA | 120k | 61k | 188k |
    | alkane | GGA | 101k | 51.1k | 51.7k |
    | alkane | LDA/meta-GGA | — | 25.3k (orbitals) | 51.0k |

- **Results** change by rounding (Vxc 2.0e-16 relative in `test_fused_xc`).
  - `test_fused_xc` now compares dms that carry orbitals to 1e-13, and all others bit for bit.
- **Timings on top of A+C** (`results/20261029-233957_it16b-gga-z.json`). Cycle counts and energies to 9 decimals
  are identical.

  | case | A+C (s) | A+C+B (s) | |
  |---|---|---|---|
  | caffeine PBE SCF | 4.78 | 4.39 | 1.09× |
  | caffeine B3LYP SCF | 4.95 | 4.56 | 1.09× |
  | DF-TZVP SCF | 10.32 | 9.24 | 1.12× |
  | caffeine⁺ UKS SCF | 13.35 | 12.42 | 1.08× |
  | alkane B3LYP SCF | 14.60 | 14.48 | 1.01× (the two paths cost about the same) |
  | alkane r2SCAN, benzene⁺ UKS r2SCAN | | | unchanged; meta-GGA was already on the orbital path |

**Gate**
- Kernel tests pass against `pyscf-base`.
- Tight validation passes on the hessian, full and sparse suites.
- Upstream tests: 851 passed, 4 failed (the known xcfun failures).

## Session summary: It13 → It16 with the thread-pool fix, 2026-10-30

P = `pyscf-it13` with OpenBLAS's default spin (`OPENBLAS_THREAD_TIMEOUT=28`); N = `perf` `0835ee427` with the
pinned timeout of 20. 10 threads, `PYSCF_MAX_MEMORY=20000`, means of 2 ABBA runs
(`results/20261030-001558_session-it13-it16.json`).

| case | P (s) | N (s) | |
|---|---|---|---|
| scf_caffeine_svp_b3lyp | 8.83 | 4.20 | 2.10× |
| scf_caffeine_svp_r2scan | 11.22 | 6.56 | 1.71× |
| scf_caffeine+_svp_b3lyp_uks | 21.83 | 12.81 | 1.70× |
| scf_benzene+_svp_r2scan_uks | 4.01 | 2.06 | 1.95× |
| scf_caffeine_tzvp_dfpbe | 15.06 | 9.21 | 1.64× |
| scf_c20h42_svp_b3lyp | 19.02 | 14.46 | 1.31× |
| tda_caffeine_svp_b3lyp | 25.47 | 23.30 | 1.09× |
| grad_benzene_svp_b3lyp | 1.48 | 0.69 | 2.15× |
| hess_benzene_svp_b3lyp | 18.07 | 7.84 | 2.30× |
| grid_caffeine_svp | 3.49 | 3.17 | 1.10× |
| micro_libxc | 1.72 | 1.42 | 1.21× |

- The caffeine/SVP B3LYP Hessian (It14, both sides with the timeout of 20) went from 180.8 to 105.0 s.
- What remains largest:
  - the XC response of TD (16.5 of 23.3 s on caffeine TDA): It17, the factored TD response (#6);
  - the CPHF XC response and derivative J/K of Hessians;
  - the semi-direct J/K of large SCFs.

## It17: TD XC response from the factors, and the fxc kernels, 2026-10-30

`pyscf` `perf` commits (swarm items #6, #12, #17, #20):
- A `d3545eefb`: TDA, TDDFT and Casida XC response from the factors of the trial dms (#6).
- B1 `7a57c167e`: the fxc potentials of all sets in one threaded kernel (#12).
- B2 `3ad92c150`: the fused fxc contractions in one grid block per call (#17).
- C `1e31fb4d1`: the factored response in one kernel per group of points, and the flop model recalibrated
  (#20).

Worktrees: `pyscf-it16` (before), `pyscf-it17a` (A), `pyscf-it17b` (A+B).

**Why.** After It16 the XC response was 16.9 of 23.1 s of caffeine/SVP B3LYP TDA: 10 response calls, 160 trial
vectors, about 100 ms per vector on the dm path (`td_fxc_calls.py`). On benzene TDDFT it was 5.6 of 6.5 s
(17 calls, 280 vectors). It13's factored path served only CPHF.

### A: the TD response from the factors (#6)
- **The factors.** The XC response depends only on the symmetric part of a response dm. For the TD trial dms
  that part is a·orboᵀ + orbo·aᵀ, and the operators need only orbvᵀ v_xc orbo:

  | method | a |
  |---|---|
  | TDA | orbv zᵀ |
  | TDDFT (RPA) | orbv (x+y)ᵀ; the symmetric XC block adds the same to both halves |
  | Casida | 2 orbv (z·√e_ia)ᵀ |

- **Response function.** `_gen_rhf_response` now has, in every branch, one `vind_jk` per spin case (singlet and
  CPHF: J and K; triplet: K only), `vind_nlc` and `vind_xc` (`nr_rks_fxc`, or `nr_rks_fxc_st` for TD).
  - It attaches `vind.vind_lowrank(dm1, a, P, Q) -> (v1, w)`: vind(dm1) = v1 + v_xc, with w = Pᵀ v_xc Q from the
    factors where `lowrank_cheaper` says so; otherwise (vind(dm1), 0).
  - The singlet or triplet kernel fxc[0,:,0] ± fxc[0,:,1] is formed at the first factored call.
  - CPHF's `vind_mo` is now built on `vind_lowrank`.
  - `_gen_tda_operation`, `_gen_tdhf_operation` and `CasidaTDDFT.gen_vind` use it where it is offered. J, K and
    NLC stay in the AO basis.
- **Conditions:** NumInt's own `nr_rks_fxc` and `nr_rks_fxc_st` (`numint._fused_xc_mo`), and real factors.
  Wrapped response functions (the solvent models) carry no `vind_lowrank` and keep the AO path.
- **Exactness:**
  - On the dm path the TD operators (TDA, TDDFT, Casida; singlet and triplet; SVWN, B3LYP, r2SCAN, CAM-B3LYP)
    and the CPHF operator are bit for bit those of It16 (benzene, 1 thread; `td_cphf_bitwise.py`).
  - On the factored path the operators agree with `FUSED_XC=False` to ≤ 1.8e-14 relative (water and benzene;
    SVWN, PBE, B3LYP, r2SCAN, CAM-B3LYP; `td_lowrank_check.py`).
  - New test: `test_tdrks.test_td_xc_lowrank`.
- **Timings** (P = `pyscf-it16`; medians of 3 interleaved runs; `results/20261030-052350_it17a-td.json`, and
  `results/20261030-052834_it17a-td-mem20g.json` for caffeine and the alkane):

  | case | P (s) | A (s) | |
  |---|---|---|---|
  | TDA benzene/SVP B3LYP | 2.42 | 1.65 | 1.47× |
  | TDDFT benzene/SVP B3LYP | 7.25 | 4.52 | 1.60× |
  | TDA caffeine/SVP B3LYP | 23.32 | 18.36 | 1.27× (XC 16.4 → 11.4 s) |
  | TDA n-C20H42/SVP PBE | 36.76 | 36.69 | the dm path is kept (flop ratio 1.13) |

- **Harness note.** `run_bench`'s default `PYSCF_MAX_MEMORY` (4000) keeps caffeine's ERIs out of memory: the
  caffeine TDA then spends 12 s in semi-direct J/K instead of 5.6 s in memory. TD and SCF comparisons use
  `:PYSCF_MAX_MEMORY=20000`, as the user's environment does.

### B: the fxc potentials in one kernel (#12), and one block per call (#17)
- **B1.** `_FusedXC.rks_fxc` and `rks_fxc_mo` formed wv = Σ_y rho1[y] fxc[x,y] w per set with `numpy.einsum`, on
  one thread, reading fxc once per set. `numint._fxc_wv` (`VXCfused_fxc_wv`) does all sets on all threads in
  blocks of 512 points, reading each block of fxc once.
  - The terms are (rho1·fxc)·w added in the order of y, as numpy's einsum does. The results are bit for bit the
    einsum's (benzene, caffeine; SVWN, PBE, r2SCAN; CPHF and TD singlet kernels; `fxc_wv_check.py`).
  - Seven sets on caffeine's whole grid: PBE 0.028 → 0.008 s, r2SCAN 0.043 → 0.011 s.
- **B2.** `_fused_fxc_blksize` gave the fused fxc contractions `block_loop`'s blocks (at most 1200·56 points).
  The fused kernels hold no AO arrays, but each block allocates and sums nthreads·nset private nao² matrices.
  - The blocks are now bounded only by rho1 and wv in a quarter of `max_memory`. On the bench molecules that
    is one block per call; for TD with 20 dms it was 3 (benzene), 5 (caffeine) and 11 (alkane).
  - Results change by rounding: the sums over blocks go in another order.
- **Timings, A → A+B** (`results/20261030-064646_it17-abc.json`, medians of 3 interleaved runs):

  | case | A (s) | A+B (s) | |
  |---|---|---|---|
  | TDA benzene | 1.57 | 1.48 | 1.06× |
  | TDDFT benzene | 4.47 | 4.24 | 1.05× |
  | TDA caffeine | 18.27 | 17.83 | 1.02× |
  | TDA alkane (dm path) | 36.83 | 33.74 | 1.09× |
  | Hessian benzene B3LYP | 7.85 | 7.58 | 1.04× |
  | Hessian benzene r2SCAN | 11.02 | 10.55 | 1.04× |

### C: the factored response in one kernel (#20), and the flop model
- **One kernel.** `VXCfused_fxc_lowrank` does all of `rks_fxc_mo`'s work on each group of points:
  - the AO values and TB = ao·B once;
  - then per set the densities of A Bᵀ + B Aᵀ, the potentials (halved as `_dot_wv` does), and v1 B, whose
    products ao·Q are TB when Q = B.
  - Before, two kernels each evaluated the AO values and their products with the orbitals, and rho1 and wv of
    every block went through Python.
  - The three kernels now share their per-group code. `VXCfused_eval_rho_lowrank` and `VXCfused_dot_ao_mo` give
    the same results as before, bit for bit (`lowrank_kernels_bitwise.py`).
  - `rks_fxc_mo` takes the one kernel where Q is B, as in all its callers; `one_pass=False` keeps the two.
  - One kernel agrees with two to 7.7e-15 relative, and with `nr_rks_fxc` to 1.3e-14.
- **Batching the sets into wider GEMMs** (the other half of #20) is ruled out (`gemm_shapes.c`). Per thread, dgemm
  at one set's shape (M = 112 points, K = 150 AOs, N = 51 orbitals) runs at 510 GFLOP/s, and wider N at
  333–419. The per-set operands stay in the 1 MB L2; batched ones do not.
- **Per call, two kernels → one kernel** (`lowrank_paths_time.py`, TDA-type dms, 10 threads):

  | system, xc | 1 dm | 5 dms | 20 dms |
  |---|---|---|---|
  | caffeine SVWN | 0.068 → 0.041 s | 0.165 → 0.144 s | 0.608 → 0.550 s |
  | caffeine B3LYP | 0.177 → 0.115 s | 0.411 → 0.355 s | 1.540 → 1.436 s |
  | caffeine r2SCAN | 0.262 → 0.205 s | 0.974 → 0.923 s | 2.713 → 2.764 s |
  | alkane PBE | 0.706 → 0.503 s | 1.685 → 1.465 s | 5.359 → 5.146 s |

  - Meta-GGA at 20 or more dms is 2–3% slower in one kernel; its per-thread buffers (5 GEMM segments, about
    2 MB) overflow L2.
- **Flop model.** `lowrank_cheaper` now models the one-kernel pass (the products with Q once per pass), and
  weighs a factored flop at 0.8 (LDA), 0.9 (GGA) and 1.0 (meta-GGA) of a dm flop.
  - Measured time ratio over modelled flop ratio: LDA 0.6–0.8, GGA 0.83–1.0, meta-GGA 0.9–1.0 (benzene,
    caffeine, alkane; 1–40 dms).
  - It13's threshold of 0.8 dated from when a factored flop cost 1.1–1.24 dm flops. It kept calls on the dm
    path that run 1.2–1.45× faster factored (caffeine B3LYP with 2–5 dms).
  - The alkane's PBE calls with 10 or more dms now go factored: modelled 1.02–1.09, measured 0.86–0.96.
- **Timings, A+B → A+B+C** (same file):

  | case | A+B (s) | A+B+C (s) | |
  |---|---|---|---|
  | TDA benzene | 1.48 | 1.40 | 1.06× |
  | TDDFT benzene | 4.24 | 3.86 | 1.10× |
  | TDA caffeine | 17.83 | 17.35 | 1.03× |
  | TDA alkane | 33.74 | 31.92 | 1.06× |
  | Hessian benzene B3LYP | 7.58 | 7.32 | 1.04× |
  | Hessian benzene r2SCAN | 10.55 | 10.35 | 1.02× |

  - `worker.py` now counts `_fxc_wv` and `rks_fxc_mo` (which calls the one kernel through ctypes) as
    `xc_kernels`. The file above predates that, so the C runs show their XC time under `other`. From the saved
    top functions, XC went from 11.5 to 10.8 s (caffeine TDA) and from 25.0 to 20.8 s (alkane TDA) between A
    and A+B+C.

### The accumulating kernels' static schedule (measured, not changed)
- `VXCfused_dot_wv` (the XC matrices of SCF and the dm-path fxc), `VXCfused_dot_ao_mo` and
  `VXCfused_fxc_lowrank` use `schedule(static, 1)`, so that each thread's private sums, and with them the results,
  do not depend on timing. The density kernels use `dynamic, 4`.
- Experiment (`fused_sched_toggle.py`: `dynamic, 4` in those three kernels, which makes them
  non-deterministic):
  - per call on caffeine (20–40 dms): one-kernel factored path 1.235× (B3LYP) and 1.16× (r2SCAN); dm path
    1.06–1.19×;
  - SCFs (`results/20261030-062252_it17-sched-probe.json`): caffeine B3LYP 4.27 → 3.89 s (XC kernels 1.66 → 1.46
    s), r2SCAN 6.39 → 6.06 s; alkane XC −4%.
- The implied speed ratio of a Zen 5 to a Zen 5c core in these kernels is about 1.6: static(1) gives every thread
  the same work, so the four fast cores idle about a third of the time.
- A deterministic dynamic schedule would need per-slot sums (a fixed partition of the groups into slots, taken
  dynamically, each summed into its own buffer, and the buffers added in slot order). That is swarm #19, larger
  than its estimate of 1–2.5%.
- The user first chose to keep the static schedule, then asked for it the same day: It18 below.

### It16 → It17
P = `pyscf-it16` (`0835ee427`), N = `perf` `1e31fb4d1`; 10 threads, `PYSCF_MAX_MEMORY=20000`, means of 2 interleaved
runs (`results/20261030-073148_it16-it17.json`; the caffeine Hessian 1 rep, `20261030-073915_it16-it17-hess.json`).

| case | P (s) | N (s) | |
|---|---|---|---|
| TDA benzene/SVP B3LYP | 2.40 | 1.33 | 1.81× |
| TDDFT benzene/SVP B3LYP | 6.72 | 3.69 | 1.82× |
| TDA caffeine/SVP B3LYP | 24.65 | 17.88 | 1.38× (XC 17.4 → 11.2 s; J/K 5.9 → 6.1 s) |
| TDA n-C20H42/SVP PBE | 36.65 | 32.03 | 1.14× (XC 24.9 → 20.9 s) |
| Hessian benzene/SVP B3LYP | 7.74 | 7.28 | 1.06× |
| Hessian benzene/SVP r2SCAN | 10.87 | 10.34 | 1.05× |
| Hessian caffeine/SVP B3LYP | 94.88 | 94.18 | unchanged (its CPHF calls are large, where one kernel gains 4–7%) |
| SCF caffeine/SVP B3LYP (control) | 4.32 | 4.33 | unchanged; It17 does not touch the SCF |

- What remains in TD:
  - caffeine TDA: XC 11.2 s, in-core J/K 6.1 s;
  - alkane TDA: XC 20.9 s (dm path for small calls), semi-direct J 10.5 s.

### Gate
- A (`pyscf-it17a`):
  - kernel tests pass;
  - tight validation passes on the hessian, full and sparse suites. TD excitations agree with unmodified PySCF
    to 2.2e-15 Eh (caffeine TDA), 4.8e-15 (benzene TDA), 4.4e-14 (benzene TDDFT) and 2.0e-15 (alkane TDA);
  - upstream tests: 852 passed (851 + the new test), 4 failed (the known xcfun failures).
- B+C (`pyscf` at `1e31fb4d1`):
  - kernel tests pass;
  - tight validation passes on the hessian, full and sparse suites. TD excitations agree to 1.6e-15 Eh (caffeine
    TDA), 4.1e-15 (benzene TDA), 7.5e-14 (benzene TDDFT) and 2.1e-15 (alkane TDA); Hessians to 7.3e-12
    (benzene) and 6.6e-11 (water, DF);
  - upstream tests: 852 passed, 4 failed (the known xcfun failures).

## It18: deterministic dynamic schedules (swarm #19), 2026-10-30

`pyscf` `perf` commits:
- A `c93703cb0`: the XC kernels that sum partial matrices take their groups by a deterministic dynamic
  schedule.
- B `219115c29`: `NPdgemm`'s m- and n-splits take fixed chunks by a dynamic schedule.

Worktree `pyscf-it17` (`1e31fb4d1`) is the before-build. UKS, planned as It18, moves to It19.

**Why.** It17 measured that the static schedule of these kernels costs 6–24% on the mixed cores: the Zen 5 cores
run them about 1.6× faster than the Zen 5c cores, and `schedule(static, 1)` gives every thread the same work.

### A: streams of slots, each summed in order (`nr_numint_gemm.h`)
- **Kernels:** `VXCfused_dot_wv` (SCF XC matrices and dm-path fxc), `VXCfused_dot_terms` (gradient and Hessian
  XC terms), `VXCfused_dot_ao_mo` and `VXCfused_fxc_lowrank` (factored response), and `_dot_ao_ao_gemm` (behind
  the `*_sparse_gemm` kernels).
- **Design:**
  - The groups go in slots of 4, and the slots in 2·nthreads contiguous streams, each with a partial matrix
    of its own.
  - A thread takes the next slot of an unlocked stream (`omp_test_lock`) and adds the slot's products to that
    stream's matrix while it holds the lock. It prefers the stream with the most slots left, but stays on its
    previous stream while that has at most one slot fewer.
  - Each stream is thus summed in slot order, whichever threads take its slots, and the streams' matrices are
    added in stream order.
  - Results are reproducible for a given thread count, as before. The fused and sparse kernels still agree bit
    for bit (`test_fused_xc`).
- **Why streams and not fixed slots:** the swarm proposed 4·nthreads fixed slots, each with its own matrix.
  A simulation with the measured core speeds (`sched_sim.py`) gives these makespans relative to perfect
  balance:

  | schedule | makespan |
  |---|---|
  | static(1) | 1.18–1.28 |
  | 40 fixed slots | 1.15–1.23 |
  | 64 fixed slots | 1.09–1.14 |
  | 2·nthreads streams | 1.01–1.05 (with the stickiness margin of 1) |
  | non-deterministic dynamic,4 | 1.003–1.017 |

- **Allocation matters.** A first version callocked all the streams' matrices in one block per call, and lost
  more than balance saved:
  - per call, 9.7 MB for one set and 194 MB for 20 on caffeine/SVP;
  - page faults when the block was freshly mapped, or one thread zeroing it when it came from the heap;
  - `dot_wv` on SCF blocks went 58.0 → 67.9 ms with one set.
  - Now each stream's matrix is a separate `malloc` (reused across calls) and is zeroed when its first slot is
    taken, by the thread that adds to it.
- **The stickiness margin** halves the stream switches; in `dot_wv` it is within noise of none.
- **Memory:** twice the per-thread matrices of before. `numint.STREAMS_PER_THREAD` (from the library) sizes the
  Python side's batches.
- **Exactness** (`sched_determinism.py`):
  - repeated calls at 10 threads give the same bits: `nr_rks` fused and unfused, `nr_rks_fxc`, `rks_fxc_mo` in
    one and two kernels, gradient `get_vxc`; caffeine/SVP, PBE and r2SCAN;
  - against the static schedule on the same orbitals: ≤ 5.3e-15 relative.
- **`VXCfused_dot_wv` per call** (`dot_wv_time.py`, 10 threads; static → streams; a non-deterministic
  `dynamic, 4` in brackets):

  | case | 1 set | 2 sets | 20 sets |
  |---|---|---|---|
  | caffeine/SVP B3LYP, SCF blocks | 58.0 → 54.3 ms (51.9) | 115.2 → 99.2 ms (97.0) | 1067 → 1068 ms (1024) |
  | caffeine/SVP B3LYP, whole grid | 55.6 → 50.8 ms (49.1) | 101.5 → 92.5 ms (90.7) | 1019 → 954 ms (997) |
  | caffeine/TZVP PBE, SCF blocks | 274.6 → 243.8 ms (242.9) | 497.3 → 472.2 ms (453.1) | 4910 → 4472 ms (4599) |
  | caffeine/TZVP PBE, whole grid | 274.5 → 231.0 ms (239.0) | 476.3 → 429.6 ms (441.1) | 4764 → 4019 ms (3968) |

  - With 20 sets on SCF-sized blocks the doubled partial memory per call costs about what balance saves. The
    fxc contractions now run in one block per call (It17 B2).

### B: `NPdgemm`'s m- and n-splits in fixed chunks
- Chunks of about 4 per thread, multiples of 64 rows or columns, by `schedule(dynamic, 1)`.
- Each element is still computed by one dgemm over all of k, so the result does not depend on the timing.
  Moving the chunk boundaries changes m-split products by rounding in OpenBLAS (≤ 1.3e-15 relative). The n-split
  shapes tried, and the k-split (unchanged), are bit for bit (`npdgemm_check.py`).
- `lib.dot`: 50000×246×246 20.7–27.1 → 18.4–18.8 ms, 60001×114×114 7.1–7.5 → 6.5–6.9 ms. The n- and k-split
  shapes are within noise.

### End to end
P = `pyscf-it17`, N = `perf` `219115c29`; 10 threads, `PYSCF_MAX_MEMORY=20000`, means of 2 interleaved runs
(`results/20261030-085612_it18-sched2.json`).

| case | P (s) | N (s) | |
|---|---|---|---|
| SCF caffeine/SVP B3LYP | 4.45 | 4.16 | 1.07× (XC kernels 1.83 → 1.54 s) |
| SCF caffeine/SVP r2SCAN | 6.58 | 6.34 | 1.04× |
| SCF caffeine⁺/SVP B3LYP UKS | 12.48 | 12.17 | 1.025× |
| SCF caffeine/TZVP DF-PBE | 9.15 | 8.84 | 1.035× |
| SCF n-C20H42/SVP B3LYP | 14.57 | 14.32 | 1.02× |
| SCF benzene⁺/SVP r2SCAN UKS | 2.11 | 1.86 | 1.14× |
| TDA caffeine/SVP B3LYP | 17.07 | 15.95 | 1.07× |
| TDDFT benzene/SVP B3LYP | 3.78 | 3.40 | 1.11× |
| TDA n-C20H42/SVP PBE | 31.66 | 29.23 | 1.08× |
| gradient caffeine/SVP B3LYP | 7.12 | 7.04 | 1.01× |
| Hessian benzene/SVP B3LYP | 7.65 | 7.05 | 1.085× |
| Hessian benzene/SVP r2SCAN | 10.35 | 9.69 | 1.07× |
| grid pipeline caffeine/SVP | 3.21 | 3.09 | 1.04× |

- The first version (one zeroed block per call, `results/20261030-083244_it18-sched.json`) made the UKS and
  DF-TZVP SCFs 1–2% slower.

### Gate
- Kernel tests pass against `pyscf-base`.
- Tight validation passes on the hessian, full and sparse suites. Largest differences from unmodified PySCF:
  energies 4.6e-12 Eh, gradients 3.8e-12, excitations 2.6e-14, Hessians 6.6e-11 (water, DF).
- Upstream tests: 852 passed, 4 failed (the known xcfun failures).
- **Cycle counts.** The tight SCFs' cycle-count warnings move between gates even when the SCF code does not
  change (It17a and It17 B+C flagged different cases). This is the run-dependent endpoint of tight direct SCFs
  noted since It7: the semi-direct and direct J/K sum in thread order.
  - The tight CAM-B3LYP SCF took 30 cycles against the reference's 24 in this gate.
  - Six reruns with It18 took 24, 24, 24, 27, 29 and 30 cycles, and three with It17 took 24, 24 and 27.
  - Its energy was always within 2.5e-12 Eh. Its long-range K is semi-direct with a dynamic schedule; the XC
    kernels and `NPdgemm` are deterministic.

## It19: UKS: J/K of both spins in one pass, the factored XC response, J of the total density, 2026-10-30

`pyscf` `perf` commits:
- A `22c74b9e4` (swarm #10): in-memory J/K of up to 6 symmetric dms in one pass over the ERIs.
- C `ab7906363`: the UKS XC response from the factors of the spin dms (TDA, TDDFT, Casida, CPHF).
- D `06b7253bc`: J of the total density in the pure-functional UKS response and in the UHF/UKS Hessians'
  `make_h1`.
- B (workspace): bench cases for the UKS response.

Worktree `pyscf-it18` (`219115c29`) is the before-build; `pyscf-it19` is the gated build.

### A: J/K of both spins in one pass over the in-memory ERIs (#10)
- **Why.** UHF, UKS, ROHF and ROKS pass both spin densities to `get_jk`. With the ERIs in memory, two dms took
  It7's BLAS-3 batch kernels: J by tiled GEMMs with 2 columns, and K by copying each packed row into a square
  matrix for two `dsymm` with 2 columns. That was 181 ms per call against 54 ms for one dm (caffeine+/SVP,
  3.69 GB of ERIs, 10 threads), and 5.6 of the 12 s of the caffeine+ UKS SCF.
- **Kernel.** `CVHFnrs8_incore_jk_ndm` replaces `CVHFnrs8_incore_jk_1dm`. Each ERI row is read from memory once
  for all dms: J of each dm in one loop over the row, then K one segment of the row (k fixed) at a time.
  - A first version summed the dms one after another: 82 ms for 2 dms. Its dot products were bound by the
    latency of one chain of dependent additions: 4 cycles per 4 elements, 3 such loops per element and dm,
    about 38 ms per dm at 10 threads, as measured.
  - The sums of all dms, and both K updates of a row, now go side by side in one loop, in chunks of up to 4
    dms (a compile-time constant). Without `#pragma GCC unroll 4` the per-dm arrays stayed in memory and 2 dms
    took 99 ms.
  - Each sum keeps its order, so each dm's J and K are bit for bit those of a call with that dm alone. With one
    dm the kernel equals the old one bit for bit (51–53 against 54 ms), so the RKS SCF is unchanged.
- **Per call** (`incore_ndm_time.py`, caffeine+, 10 threads, ms):

  | dms | batch kernels | one pass |
  |---|---|---|
  | 1 | 54 (old 1-dm kernel) | 52 |
  | 2 | 181 | 66 |
  | 3 | 203 | 91 |
  | 4 | 202 | 136 |
  | 6 | 231 | 210 |
  | 8 | 248 | 355 |

  - J alone: the one-pass kernel is faster up to 3 dms (2 dms: 46.6 against 56.3 ms), equal at 4, slower at 6
    (120 against 82 ms).
  - Cutoffs: `INCORE_FUSED_MAX = 6` and `INCORE_FUSED_J_MAX = 3`. On benzene+ (0.17 GB) the one-pass kernel wins
    at every n up to 8.
- caffeine+ UKS B3LYP SCF: 12.05 → 9.22 s (J/K 5.68 → 2.68 s), 23 cycles in both, energies 2.7e-12 Eh apart.

### B: bench cases for the UKS response
- `td_case` takes charge and spin, and `converged_ks`, `td_case` and `hess_case` take `full_jk`: the caffeine+
  cases rebuild J/K in the tight SCF, as `scf_caffeine+_svp_b3lyp_uks` does.
- FULL: `tda_caffeine+_svp_b3lyp_uks` and `hess_benzene+_svp_b3lyp_uks`. Timings only:
  `hess_caffeine+_svp_b3lyp_uks`.
- The 'hessian' suite, which collects the response code paths, adds water+ UKS TDA for SVWN, PBE, r2SCAN, B3LYP
  and wB97X, and UKS TDDFT for PBE and r2SCAN (Casida) and B3LYP (full RPA).
- `worker.py` counts `uks_fxc_mo` as XC.

### C: the UKS XC response from the factors of the spin dms
- **Why.** It13 and It17 gave the RKS CPHF and TD operators the XC response from the factors of the response
  dms. UKS kept the dm path: `nr_uks_fxc` on two dms per set. It was 27 of the 39 s of the caffeine+ UKS TDA
  and 115 of the 204 s of the caffeine+ UKS Hessian.
- **Kernel.** `VXCfused_fxc_lowrank` becomes `_fxc_lowrank` for one or two spins, with
  `VXCfused_fxc_lowrank_uks` as the UKS entry. Each group of points:
  - evaluates its AO values once for both spins;
  - takes the densities of both spins from their factors;
  - forms the spin-coupled potentials of `nr_uks_fxc`, with the kernel's first index pair contracted with
    the densities, as `nr_uks_fxc` does (the UKS kernel is symmetric only to rounding, about 1e-17 relative);
  - adds v1[s] Q[s] for each spin.

  The RKS kernel performs the same operations as before: `sched_determinism.py` against It18 gives 0.0 for every
  kernel.
- **Python.**
  - `_FusedXC.uks_fxc_mo` drives the kernel.
  - `lowrank_cheaper(nspin=2)` weighs it against the 2·nset dms of the dm path, with the factored terms summed
    over the spins.
  - `_gen_uhf_response` is split as `_gen_rhf_response` is (J/K, NLC, XC). It attaches
    `vind_lowrank(dm1, a, P, Q)` for factors given per spin, and `vind_mo(dm1, x)` for CPHF when the orbitals
    come per spin. ROHF's own `mo_coeff` and `mo_occ`, which callers without orbitals fall back to, get no
    `vind_mo`.
  - The UHF/UKS TDA (a = orbv zᵀ/2), TDHF (a = orbv (X+Y)ᵀ/2, the XC block added to both halves) and Casida
    (a = orbv (z·d)ᵀ) operators and the UHF Hessian's CPHF operator use them where offered.
- **A bug that the edge cases caught:** with no beta electrons (H2+), `vind_mo` inferred the number of sets
  from each spin's x, and the empty beta block cannot tell. It now takes the count from a spin with orbitals.
  The H2+ case is in `test_cphf_xc_lowrank`.
- **Per call** (`lowrank_uks_time.py`, caffeine+, 10 threads, s; dm path → factored):

  | xc | 1 set | 10 sets | 40 sets |
  |---|---|---|---|
  | SVWN | 0.163 → 0.068 | 1.884 → 0.548 | 7.667 → 2.161 |
  | PBE | 0.210 (dm path kept; 0.217 factored) | 2.068 → 1.287 | 8.255 → 4.821 |
  | B3LYP | 0.215 (dm path kept; 0.212 factored) | 2.063 → 1.272 | 8.257 → 4.834 |
  | r2SCAN | 0.610 → 0.352 | 6.091 → 2.501 | 24.286 → 9.757 |

  - The flop model picks the faster path at every point.
  - The paths agree to 2.6e-14 relative.
  - The UKS gain (GGA 1.6–1.7×) is larger than the RKS one (1.3–1.4×): the dm path pays for both spins'
    dms, where the factored path shares the AO values and their products between the spins.
- **Tests:**
  - `test_tduks.test_td_xc_lowrank` (TDA, TDDFT, Casida; SVWN, BP86, B3LYP, M06-L) and hessian
    `test_uks.test_cphf_xc_lowrank`, both against `FUSED_XC=False` to 1e-13 with either path forced.
  - Edge cases (`uks_lowrank_edge.py`): H2+ and the H3 quartet, which have no beta electrons, agree to
    ≤ 1.5e-15 for TDA, TDDFT and CPHF.

### D: J of the total density
- J depends on the spin densities only through their sum.
  - The pure-functional branch of `_gen_uhf_response` now takes J of the summed spin dms: half the J work on
    any J backend.
  - The UHF and UKS `make_h1` contract each atom's `int2e_ip1` integrals with one Coulomb script on the total
    density instead of one per spin: 6 contractions per quartet instead of 8 (hybrids), 2 instead of 4 (pure).
- `make_h1`'s J/K call for one atom (`h1_jk_scripts.py`, ms): caffeine+ B3LYP 805 → 741, PBE 581 → 518;
  benzene+ 83 → 77 and 61 → 55. That is about 1.5 s per caffeine+ Hessian. On benzene+ it is lost in the
  noise of `make_h1` (2.7–3.0 s, mostly the XC term; `make_h1_time.py`). h1ao changes by 1.8e-14 relative.
- **Not done:** J of the spin sum in hybrid responses. `get_jk` computes J and K in one pass on the direct and
  semi-direct backends, so splitting it would evaluate the integrals twice. In memory J and K are separate
  passes, but the saving would be about 1% of a UKS TDA.

### End to end
It18 against It19: 10 threads, `PYSCF_MAX_MEMORY=20000`, means of 2 interleaved runs
(`results/20261030-132547_it19-uks.json`).

| case | It18 (s) | It19 (s) | |
|---|---|---|---|
| SCF caffeine+/SVP B3LYP UKS | 11.90 | 8.61 | 1.38× (J/K 5.61 → 2.60 s) |
| TDA caffeine+/SVP B3LYP UKS | 38.91 | 27.48 | 1.42× (XC 26.9 → 17.4 s) |
| Hessian benzene+/SVP B3LYP UKS | 19.19 | 12.41 | 1.55× |
| Hessian caffeine+/SVP B3LYP UKS | 203.9 | 156.8 | 1.30× (CPHF XC about 100 → 61 s) |
| SCF benzene+/SVP r2SCAN UKS | 1.83 | 1.82 | unchanged (pure: J of one summed dm already) |
| SCF, TDA caffeine/SVP B3LYP; Hessian benzene/SVP B3LYP (RKS) | 4.25, 16.42, 7.03 | 4.30, 15.99, 7.07 | bit-for-bit results; times within noise |

- **Exactness between the trees:**
  - UKS SCF energies differ by 2.7e-12 Eh with the same cycles, and excitations by 1.3e-14.
  - The Hessians differ by 1.6e-9 (benzene+) and 1.6e-11 (caffeine+).
- **The benzene+ Hessian:**
  - Its CPHF amplifies rounding: run to run, each tree's Hessian varies by 5e-11, against 5e-13 for neutral
    benzene. Benzene+ is a Jahn–Teller cation with near-degenerate orbitals.
  - The 1.6e-9 comes from each run's own default SCF, whose endpoint (conv_tol 1e-9) differs between the trees.
  - On the same orbitals (`hess_cpscf_tol.py`) It19 and It18 differ by 5.2e-11 at the default
    `conv_tol_cpscf` and 1.4e-10 at 1e-12. It18 against itself gives 1.2e-11 and 4.5e-11.
- **Where UKS time goes now:**
  - caffeine+ TDA (27.4 s): XC response 17.4 s, J/K 8.8 s.
  - caffeine+ Hessian (157 s):
    - CPHF XC 61.3 s;
    - derivative J/K (`nr_direct_drv`) 48.4 s, It20's target;
    - CPHF J/K 18.6 s;
    - the Hessian XC terms about 13 s (`_dot_sets_aow_ao` 7.3 s, the per-atom wv einsums 5.2 s).

### Gate
- Kernel tests pass against `pyscf-base`.
- Tight validation passes on the hessian suite (now with the 8 water+ UKS TD cases), the full suite and the
  sparse suite. Largest differences from unmodified PySCF:

  | quantity | max difference | case |
  |---|---|---|
  | energies | 5.5e-12 Eh | |
  | gradients | 3.8e-12 | |
  | excitations | 1.3e-12 | water+ UKS r2SCAN Casida; caffeine+ UKS TDA 7.9e-16 |
  | Hessians | 6.6e-11 | water, DF; benzene+ UKS 4.7e-11 |

- Upstream tests: 855 passed, 4 failed (the known xcfun failures).
- **Cycle-count warnings** on five tight SCFs, among them the RKS caffeine B3LYP (27 against 24).
  - None of It19's code is on its path: at the validation's 4000 MB it runs semi-direct.
  - Three reruns each: It19 took 24, 27 and 26 cycles, It18 24, 29 and 24, with energies within 3.9e-12 Eh.
  - This is the run-dependent endpoint of tight direct SCFs, noted since It7.

## It20: derivative J/K: the gradient's two-electron term inside the integral loop, and the contraction kernels, 2026-10-30

`pyscf` `perf` commits:
- A `89ee07e8d` (swarm #15, first step): derivative J/K kernels sum four outputs at a time in registers.
- B `9ab2db1e0` (swarm #11): the two-electron gradient contracted inside the integral loop.
- Bench cases (workspace): `grad_caffeine+_svp_b3lyp_uks` (FULL), and water gradients with CAM-B3LYP (RKS) and
  PBE, B3LYP, wB97X (UKS) in the 'hessian' suite.

Worktree `pyscf-it19` (`06b7253bc`) is the before-build; `pyscf-it20` is the gated build.

**Where the time went.** The gradient's J/K step (`rhf_grad.get_jk` through `grad_elec`) was 94–95% of every
gradient case (benzene 0.47 of 0.58 s, caffeine 5.99 of 6.42 s, n-C20H42 28.6 of 30.1 s at 10 threads). One
thread, caffeine: `int2e_ip1` evaluation about 80% of it, the two contraction scripts 17%, the prescreen 1%.

### A: derivative J/K kernels (#15, first step)
- **Change.** Six kernels of `nr_direct_dot.c` used by the gradient and Hessian scripts (`ji->s1kl`, `li->s1kj`,
  `lj->s1ki`, `jk->s1il`, and the s2kl branches of `li->s1kj` and `jk->s1il`) summed one output at a time: a
  chain of dependent additions, or a load and store of the output for every term. They now hold four outputs (or
  two pairs) in registers and sum them side by side. Each output keeps the order of the one-output loop.
- **Exactness.** Bit for bit: the 34 matrices of `deriv_jk_kernels.py` (gradient RHF and UHF, `make_h1` RKS and
  UKS scripts, `int2e_ip1ip2` and `int2e_ipvip1` of `_partial_hess_2e`, two atoms of benzene, 1 thread) are
  equal to It19's.
- **Per script** (`deriv_jk_scripts.py`, benzene atom 6, 1 thread; marginal cost of adding each script, s):

  | call | script | It19 | It20 |
  |---|---|---|---|
  | `int2e_ip1ip2` s1 | `li->s1kj` | 0.047 | 0.031 |
  | | `lj->s1ki` | 0.050 | 0.038 |
  | `int2e_ipvip1` s2kl | `li->s1kj` | 0.035 | 0.028 |
  | `int2e_ip1` s2kl (`make_h1`) | `lk->s1ij` | 0.013 | 0.013 |
  | | `li->s1kj` | 0.019 | 0.016 |
  | | `jk->s1il` | 0.020 | 0.017 |

  Whole calls: `int2e_ip1ip2` 0.552 → 0.531 s, `int2e_ipvip1` 0.284 → 0.279 s, `make_h1` 0.190 → 0.189 s.
- **Why so little.** Each script is 3–9% of its call; the integrals are about 85%. The second step of #15,
  fusing the scripts of a call, can at best bring them to the cost of one contraction per integral. For
  `_partial_hess_2e`, about 80% of the Hessians' derivative J/K, an energy-style driver like B's would do that
  (the ej/ek blocks are contracted with the density right away): about 12% of it for RKS (3 + 2 scripts become
  one contraction each) and 25% for UKS (5 + 3). Its integral count is already minimal: 6 second-derivative
  evaluations per s8 orbit (4 `int2e_ip1ip2`, 2 `int2e_ipvip1`), with the diagonal blocks from translational
  invariance since It14. Not done in It20.

### B: the gradient's two-electron term contracted inside the integral loop (#11)
- **Before.** `grad_elec` contracted the J/K matrices of `get_jk` with the density. The s2kl driver evaluates
  `int2e_ip1` (nabla i j|kl) for all i, all j, k >= l: one integral per center of every s8 orbit, 4 per orbit,
  each contracted by two scripts into matrices that `grad_elec` then contracts again.
- **Driver.** `CVHFgrad_jk_energy` (`lib/vhf/grad_jk_energy.c`) visits each s8 orbit once and contracts its
  derivative integrals with Gamma_pqrs = cj Dj_pq Dj_rs - ck/2 sum_n (Dk_pr Dk_qs + Dk_ps Dk_qr) straight into
  dE/dR (dE2/dR_A = -deg/2 sum over the centers on A of G_c). By translational invariance the centers on one
  atom need no integrals once the others are known: 4 atoms take 3 evaluations, 2 + 2 take 2, 3 + 1 take 1, one
  atom none. The atom left out is the one with the most centers, then the lowest angular momentum (3% faster than
  the highest on caffeine, 1 thread; a VRR-size model was in between).
- **Screening.** Each of the 4 orderings gets the s2kl driver's own test (`CVHFgrad_{jk,j,k}_prescreen`). An
  orbit is skipped only if none passes; otherwise it takes the cheaper of the passing orderings (exactly the
  integrals the s2kl driver evaluates) or all 4 centers by translational invariance. Both include everything the
  s2kl driver includes. A pair bound (max of the two derivative estimates and the plain one) and a pair list
  sorted by it stop each pair's inner loop at the first partner that cannot pass.
- **Determinism.** The orbits are summed in a fixed partition of up to 4096 chunks of the pair list, each into
  its own buffer, then the buffers in order: the result does not depend on the thread count or the schedule
  (`repeat 0` in every check).
- **Python.** `grad.rhf.jk_energy_per_atom(mol, dm, j_factor, k_factor, omega, screen)` gives dE2/dR for a total
  (RHF) or alpha/beta (UHF) density. `grad_elec` of RHF/RKS and of UHF/UKS/ROHF/ROKS (which share `uhf.grad_elec`)
  calls `_get_veff_jk_energy`. It uses the energy path when the object's `get_veff` is a stock one
  (`rhf_grad._VEFF_SPLIT`) and its `get_jk`, `get_j`, `get_k` are `GradientsBase`'s. Density fitting, SGX,
  DFT+U and any override keep the matrices. `get_veff` itself still returns the full matrices; the XC part of
  RKS/UKS moved to `_get_vxc_veff`. A hybrid's J/K screens as `get_jk` did (`screen='jk'`), its long-range K as
  `get_k`. Switch: config `grad_rhf_jk_energy` (module attribute `rhf_grad.JK_ENERGY`).
- **Integral evaluations** (`grad_ejk_stats.py`, minao density, def2-SVP):

  | molecule | orbits that pass | s2kl evaluations | new | ratio | per orbit |
  |---|---|---|---|---|---|
  | benzene | 1.06e6 | 4.11e6 | 2.59e6 | 0.63 | 2.45 |
  | caffeine | 1.43e7 | 5.50e7 | 3.80e7 | 0.69 | 2.65 |
  | n-C20H42 | 8.21e7 | 3.09e8 | 2.25e8 | 0.73 | 2.74 |

- **Per call** (`grad_ejk_check.py`, 10 threads, minao density): benzene RHF 0.47 → 0.25 s, UHF 0.55 → 0.26 s;
  caffeine RHF 6.03 → 3.94 s, UHF 8.43 → 4.43 s.
- **After** (1 thread, caffeine): integral evaluation about 91%; building Gamma 2.9%, contracting 3.5%, the orbit
  logic and screening 2.2%.
- **Exactness.** Against the matrix path: 1e-14 relative per call (water to caffeine; RHF, UHF, J or K alone,
  range-separated and short-range K), and 1.2e-14 at most on whole gradients of RHF, UHF, ROHF, RKS (PBE, B3LYP
  with and without grid response, CAM-B3LYP, wB97X, r2SCAN), UKS (PBE, B3LYP, wB97X), ROKS (B3LYP, CAM-B3LYP)
  and atom subsets. Cartesian, generally contracted (cc-pVTZ) and ghost-atom bases agree to 3e-15; a lone atom
  now gives exactly 0. The DF gradient keeps the matrices and is unchanged bit for bit.
- **Tests.** `test_jk_energy_per_atom` and `test_grad_elec_jk_energy` in `grad/test/test_rhf.py`; the upstream
  run of the gate covers them with the grad, df, solvent and qmmm tests.

### End to end
It19 against It20: 10 threads, `PYSCF_MAX_MEMORY=20000`, means of 2 interleaved runs
(`results/20261030-165121_it20.json`; J/K of the It20 gradients is `jk_energy_per_atom`, which that run still
counted as "other").

| case | It19 (s) | It20 (s) | |
|---|---|---|---|
| gradient benzene/SVP B3LYP | 0.58 | 0.36 | 1.60× (J/K 0.47 → 0.29 s) |
| gradient caffeine/SVP B3LYP | 7.33 | 4.66 | 1.57× (J/K 6.85 → 4.21 s); It19's two runs were 6.89 and 7.76 s |
| gradient caffeine+/SVP B3LYP UKS (new) | 9.42 | 5.25 | 1.80× (J/K 8.51 → 4.38 s) |
| gradient n-C20H42/SVP B3LYP | 29.19 | 17.65 | 1.65× (J/K 27.68 → 16.33 s) |
| Hessian benzene/SVP B3LYP, PBE | 7.15, 6.40 | 7.14, 6.40 | unchanged |
| Hessian benzene+/SVP B3LYP UKS | 12.68 | 12.58 | −0.8% |
| Hessian caffeine/SVP B3LYP | 92.4 | 90.7 | −1.8% (derivative J/K 43.5 → 41.4 s) |
| Hessian caffeine+/SVP B3LYP UKS | 157.6 | 155.1 | −1.6% (derivative J/K 48.4 → 46.8 s) |

- **Where the time goes now:**
  - Gradients: J/K is still 90% (caffeine 4.2 of 4.7 s, n-C20H42 16.2 of 17.7 s), and integral evaluation is
    about 91% of it. Fewer evaluations per orbit are not possible this way; cheaper ones would need a qcint
    kernel that derives all centers from one set of Rys roots (estimated 15–20% of the integral time: the roots
    and the primitive loop are shared, the g arrays and contractions are not).
  - caffeine Hessian (90.7 s): derivative J/K 41.4 s, CPHF XC 26.6 s, CPHF J/K 8.5 s.
  - caffeine+ UKS Hessian (155.1 s): CPHF XC 61.5 s, derivative J/K 46.8 s, CPHF J/K 18.7 s.

### Gate
- Kernel tests pass against `pyscf-base`.
- Tight validation passes on the hessian suite (with the 4 new water gradients), the full suite (with
  `grad_caffeine+_svp_b3lyp_uks`) and the sparse suite. Largest differences from unmodified PySCF:

  | quantity | max difference | case |
  |---|---|---|
  | energies | 4.6e-12 Eh | |
  | gradients | 3.8e-12 | n-C20H42 (as in It19); caffeine 1.7e-12, caffeine+ UKS 1.6e-12, water 2.4e-14 |
  | excitations | 1.3e-12 | water+ UKS r2SCAN Casida |
  | Hessians | 6.6e-11 | water, DF; benzene+ UKS 2.8e-11 |

- Upstream tests (dft, scf, df, grad, hessian, tdscf, solvent, qmmm): 997 passed, 4 failed (the known xcfun
  failures).
- **Cycle-count warnings** on four tight SCFs, which It20 does not touch (the kernels it changed that the SCF
  could reach are bit for bit). The new one, caffeine PBE at 41 cycles against 39, was rerun twice in each tree:
  It20 40 and 39, It19 41 and 44, energies within 5e-12 Eh. This is the run-dependent endpoint of tight direct
  SCFs, noted since It7.

## It21: SCF initial guess and ADIIS+CDIIS, 2026-10-30

The user's direction after It20: fewer SCF cycles, from a better initial guess and a hybrid ADIIS/CDIIS. These
change the cycle counts by design, so the "same cycle counts" check does not apply here. Both are opt-in; the
defaults (`minao`, CDIIS with 8 vectors) are unchanged, so every bench and validation case is too.

`pyscf` `perf` commits:
- `0ddec1161`: `scf.diis.ADIIS_CDIIS`.
- `802f7e744`: `init_guess='pre_scf'`.
- Workspace: a test set of 28 molecules (`bench/geom/*.xyz`, RDKit ETKDG + MMFF94 from `bench/geom/make_geoms.py`,
  run in the tools venv `.venv-tools`), harder cases in `bench/geom/hard/` (pentacene, coronene, beta-carotene,
  high-spin [Fe(H2O)6]2+), bench knobs `BENCH_INIT_GUESS`, `BENCH_DIIS`, `BENCH_DIIS_SPACE`, `BENCH_PRE_SCF_TOL`,
  `BENCH_PRE_SCF_LEVEL`, and the study data in `results/it21-scf/`.

### The guesses PySCF has (`scf_guess_study.py`, B3LYP/def2-SVP, CDIIS, conv_tol 1e-9)
16 molecules with all six guesses (12–74 atoms, RKS, UKS radicals, a triplet, ions):

| guess | cycles against minao |
|---|---|
| `minao` (default) | best or tied on every molecule (9–16 cycles) |
| `atom` | +0 to +2 |
| `huckel`, `mod_huckel` | +1 to +8 |
| `sap`, `vsap` | +3 to +15 |

No built-in guess beats the default. The traces also show the step that every variant wastes: cycle 2 is the
plain Roothaan step from the first density (DIIS holds one Fock matrix then) and often raises the energy (aspirin
0.36 → 1.41 Eh above the final). Putting the guess's Fock matrix into DIIS (`diis_start_cycle=0`) did not help
CDIIS (122 against 121 cycles on 10 molecules) and hurt the hybrid (158–187).

### ADIIS+CDIIS (`scf.diis.ADIIS_CDIIS`)
- **Method.** ADIIS (Hu and Yang 2010) far from convergence, CDIIS close to it, switched by the largest element of
  the CDIIS error vector as in EDIIS+DIIS (Kudin, Scuseria and Cancès 2002): ADIIS above 1e-1, CDIIS below 1e-4,
  the blend w F_ADIIS + (1-w) F_CDIIS in between. Upstream `ADIIS` minimizes over all `space` slots of its buffer,
  so the empty ones (zero density and Fock matrices) take part in the first iterations; the hybrid keeps only the
  iterations seen. ROHF (total density, effective Fock matrix) gets CDIIS alone.
- **Organic molecules** (`scf_diis_variants.py`, 32 molecules, minao): total cycles

  | variant | cycles | |
  |---|---|---|
  | CDIIS, 8 vectors (default) | 384 | |
  | CDIIS, 12 vectors | 374 | −2.6% |
  | ADIIS+CDIIS, linear blend | 376 | −2.1%; caffeine+ UKS 27 against 23 |
  | ADIIS+CDIIS, 12 vectors | 373 | −2.9% |
  | ADIIS+CDIIS, log blend | 398 | +3.6% |
  | ADIIS+CDIIS, RMS switching (Psi4's measure) | as CDIIS | the ADIIS phase hardly starts |

  No variant failed. Where CDIIS behaves, the ADIIS phase is the slow part (caffeine+: CDIIS takes |g| from 3.5
  to 0.13 in 4 cycles, ADIIS needs 8 to get below 0.1).
- **Hard cases** (`results/it21-scf/hard_*.jsonl`; cycles, minao):

  | case | CDIIS | 12 vectors | ADIIS+CDIIS |
  |---|---|---|---|
  | [Fe(H2O)6]2+ quintet UKS PBE | 54, on a state 2.7e-4 Eh higher | 48 | 20 (lower state) |
  | same, UKS B3LYP | 64 | not converged in 100 | 45 |
  | same, UHF | 46, on a state 0.035 Eh higher | 66 | 88 (lowest) |
  | pentacene, coronene, beta-carotene (PBE), stretched water (RHF, PBE, B3LYP) | 10–14 | same | same or +1–2 |
  | caffeine+ UKS PBE | not converged in 100 | | not converged in 100 (see It22) |

  On the Fe complex the variants end on different SCF solutions: there, any change of guess or DIIS changes the
  result, which is why none of this is a default.

### The guess from a cheaper SCF (`init_guess='pre_scf'`)
- **Method.** A copy of the SCF object with density fitting for J and K (unless it fits already) and, for DFT,
  grids of level 1, converged from minao to 1e-6; its density starts the SCF, which runs unchanged (Psi4's
  DF_SCF_GUESS). The copy gets its own grids, DIIS and integral caches and no chkfile. A smaller basis
  projected (minao or STO-3G into def2-SVP: 1–3 cycles saved) and a PBE pre-SCF for hybrids (9–10 cycles left
  instead of 5) were tried and dropped.
- **Cycles of the SCF itself:** 4–8 instead of 9–23 everywhere (RKS, UKS, ROKS, RHF, DF), 11–12 instead of 54 on
  the Fe complex with PBE. Energies agree with the minao start to 2e-9 Eh at the default thresholds.
- **Wall time** (10 threads, 20 GB, `results/20261030-185741_it21-guess.json` and `-192547_it21-guess-tzvp.json`;
  the pre-SCF included):

  | case | minao | pre_scf | |
  |---|---|---|---|
  | caffeine def2-TZVP B3LYP | 73.0 s (14) | 37.7 s (5) | 1.94× |
  | n-C20H42 def2-TZVP PBE | 148.6 s (10) | 92.6 s (5) | 1.60× |
  | caffeine def2-TZVP DF-PBE | 8.61 s (16) | 6.53 s (5) | 1.32× |
  | benzene+ SVP r2SCAN UKS | 1.81 s (11) | 1.43 s (5) | 1.27× |
  | caffeine SVP PBE | 4.10 s (16) | 3.45 s (6) | 1.19× |
  | caffeine SVP r2SCAN | 6.13 s (14) | 5.44 s (7) | 1.13× |
  | caffeine+ SVP B3LYP UKS | 8.95 s (23) | 8.32 s (8) | 1.08× |
  | caffeine SVP CAM-B3LYP | 6.23 s (13) | 5.85 s (4) | 1.06× |
  | caffeine SVP B3LYP | 4.21 s (15) | 4.08 s (5) | 1.03× |
  | n-C20H42 SVP B3LYP | 13.91 s (9) | 17.98 s (4) | 0.77× |

  beta-carotene/SVP PBE (`hard_pbe.jsonl`): about 110 → 76 s. A pre-SCF tolerance of 1e-4 gives the same within
  noise. It pays when the SCF's own Fock builds are expensive (TZVP, direct J/K, large grids, meta-GGA, UKS) and
  loses when they are cheap and density-fitted K is not: n-C20H42/SVP B3LYP is semi-direct (the integrals are
  read back after the first cycle) and needs only 9 cycles, while RI-K over 490 AOs costs more per cycle.

## It22: why caffeine+ UKS PBE does not converge, 2026-10-31

The user's direction after It21: keep the new guess and DIIS opt-in, and find out why caffeine+ UKS PBE/def2-SVP
converges with nothing. This is a diagnosis; PySCF is unchanged. Scripts: `bench/diag/scf_hard_*.py`,
`scf_flipmix.py`, `scf_flip_scan.py`; data in `results/it22-scf/`.

- **Not a regression.** Unmodified master (`pyscf-base`) and the 2.12.1 wheel fail the same way as `pyscf`: 88
  cycles, the same final state, and the same failed extra cycle (`trace_PBE_cdiis_{perf,base,wheel}.log`).
- **Three SCF solutions** (`scf_hard_states.py`; the symmetric ones with Cs symmetry and fixed irrep occupations,
  in the same frame and on the same grids; stability in the non-symmetric UKS, so symmetry-breaking rotations
  count; `states_PBE.log`):

  | solution | E − E_BS | β orbitals around the hole | stable |
  |---|---|---|---|
  | hole spread over a π and a σ orbital, mirror symmetry broken | 0 (−678.7490982 Eh) | aufbau, gap 0.0025 Eh (0.07 eV) | yes |
  | hole in π (²A″) | +1.16 kcal/mol | the empty π orbital 0.0092 Eh *below* the highest occupied σ | yes |
  | hole in the σ lone pair (²A′) | +4.66 kcal/mol | the empty σ orbital 0.0175 Eh below the highest occupied π | yes |

- **What the SCF does** (`scf_hard_trace.py`: per cycle the frontier orbitals' mirror parity and the overlap of
  the occupied space with the previous cycle's):
  - The minao start puts the β hole in π. Both symmetric states violate aufbau, so each diagonalization moves the
    hole to the other orbital. The β occupied space swaps (overlap 0 with the previous cycle's) at cycles 7, 8, 9,
    11, 16, 20, ..., and the energy wanders between −678.74 and −678.66 Eh.
  - Fock matrices of mirror-symmetric densities, and their DIIS combinations, keep the orbitals symmetric. This
    goes on until numerical noise, amplified at the near-degeneracies (`HOMO >= LUMO` warnings), breaks the
    symmetry, around cycle 60–65. CDIIS then converges to the broken-symmetry minimum in about 20 cycles.
  - There it meets the loop's criteria (|g| 1–3e-5), but the extra cycle (a diagonalization without DIIS)
    multiplies |g| by 20–36 and raises E by 4e-9 to 5e-7 Eh. So the run is flagged not converged, also at
    conv_tol 1e-10 (|g| 2.4e-6 → 7.9e-5), although the last DIIS iterate is within 1e-9 Eh of the minimum.
  - The swapping phase is chaotic: 81–97 cycles between builds and runs. With PySCF's default `max_cycle=50` the
    run stops inside it, 0.059 Eh above the minimum.
- **B3LYP has no such problem** (`states_B3LYP.log`). Its π-hole state obeys aufbau (β gap 1.57 eV), is stable,
  and is where CDIIS goes in 23 cycles; the σ-hole state is 11.1 kcal/mol higher and unstable; there is no
  broken-symmetry minimum. The PBE picture is the GGA's delocalization error: an emptied orbital drops below the
  occupied ones, and spreading the hole over two orbitals lowers the energy.
- **Remedies, from minao** (`scf_hard_remedies.py`, `remedies_PBE.jsonl`; E above E_BS, max_cycle 100):

  | remedy | cycles | converged | ends on |
  |---|---|---|---|
  | CDIIS, `max_cycle=50` (PySCF's default) | 50 | no | mid-swap, +0.059 Eh |
  | CDIIS | 92 | no (extra cycle) | broken symmetry, +5e-7 Eh |
  | CDIIS, conv_tol 1e-10 | 91 | no (extra cycle) | broken symmetry, +4e-9 Eh |
  | ADIIS+CDIIS | 97 | yes, by chance: the extra cycle's ΔE 9.8e-9 is just under 1e-8 | broken symmetry |
  | damping 0.5 | 86 | no | broken symmetry |
  | level shift 0.1 / 0.25 Eh | 21 / 42 | no: the loop converges on the σ-hole state, the extra cycle (no shift, aufbau) moves the hole | +0.052 Eh |
  | level shift 0.5 Eh | 100 | no | π hole |
  | SOSCF (`mf.newton()`) | 5 macro, 67 J/K | yes | π hole, +1.16 kcal/mol |
  | 50 CDIIS cycles, then SOSCF | 7 macro, 157 J/K | yes | σ hole, +4.66 kcal/mol |
  | Fermi smearing 0.005 / 0.01 Eh, then integer occupations | 32+100 / 28+97 | no | swapping / broken symmetry |
  | the B3LYP density as guess | 23+100 | no | broken symmetry |
  | `init_guess='pre_scf'` | 28 | no | broken symmetry |

- **Breaking the symmetry on purpose** (`scf_flipmix.py`, `flipmix_PBE.jsonl`):
  - From the converged π-hole state, rotating the π hole into the highest occupied σ orbital by 20° or 45°:
    CDIIS reaches the broken-symmetry minimum in 19 or 27 cycles (the extra cycle still fails).
  - Generic version, "flip-pair mixing". Per spin, watch the occupied space. When an orbital swaps out (smallest
    singular value of the overlap with the previous cycle's below 0.1, from cycle 4) and the same orbital later
    swaps back in (overlap above 0.9), replace the orbital that came in by the normalized sum of it and the one
    that left, then restart CDIIS from that density.
    - It fires at cycle 8 here, on the β π/σ pair (mirror parity of the mixed orbital −0.04).
    - CDIIS then needs 26 cycles: 34 in all and 11.8 s, against 92 cycles and 28.8 s. ΔE is 1e-8 and the extra
      cycle fails. With SOSCF after the mixing it takes 6 macro iterations and ΔE is 1.6e-10.
    - A looser trigger (from cycle 3, overlap below 0.5) fired at cycle 5 on two σ orbitals during the initial
      reordering. The mix then kept the symmetry, and the run failed.
  - Trigger scan (`scf_flip_scan.py`, `flip_scan.log`; 8 open-shell molecules, PBE and B3LYP, plain CDIIS):
    - It fires on four runs:
      - caffeine+ PBE (cycle 8);
      - benzene+ PBE (cycle 5; 21 cycles against B3LYP's 9; the hole sits in a degenerate pair);
      - [Fe(H2O)6]2+ PBE (cycle 5; 54 cycles);
      - [Fe(H2O)6]2+ B3LYP (cycle 7; 64 cycles).
    - In the other 12 runs no orbital swaps at all.
    - Whether mixing helps benzene+ and the Fe complex, and which Fe state it ends on, is untested.
- **What works now, without code changes:**
  - **The lowest solution:** `max_cycle=100` with `conv_check=False`, which accepts the DIIS iterate. Or polish
    the end of a 100-cycle run with SOSCF (12.8 s).
  - **The symmetric π-hole state:** `mol.symmetry=True` with `mf.irrep_nelec = {"A'": (41, 41), 'A"': (10, 9)}`
    (25 cycles), or `mf.newton()` from minao.

## node1: GPU4PySCF on the GTX 1650 Super (setup and smoke test), 2026-10-31
- **Machine.** `ssh node1` reaches `danny-desktop`:
  - GPU: GeForce GTX 1650 SUPER (TU116, compute capability 7.5, 4 GB, 20 SMs), driver 595.99.02 (CUDA 13.2).
  - CPU: i7-11700K (8 cores, AVX-512), 31 GB, Ubuntu 24.04.5. No CUDA toolkit.
- **What the card is for.**
  - GPU4PySCF needs compute capability 7.0 or newer.
  - The card's FP64 peak (~138 GFLOPS, 1/32 of FP32) is below the laptop CPU's DGEMM. It is a development and
    verification card, not a fast one.
  - FP64 kernel tuning needs a final run on an A100 or H100, because `gpu4pyscf/__config__.py` picks other
    settings on small cards: blocks of 64 AOs instead of 256 under 16 GB, and shared memory sized from the device
    (48 KB per block here).
- **Setup.**
  - Scripts:
    - `scripts/node1_gpu_venv.sh` creates the venv; pins are in `scripts/requirements-gpu.txt`.
    - `scripts/node1-gpu-env.sh` is sourced before runs.
  - node1 has the same workspace path, `~/Chemistry/my-pyscf`, holding only the files the GPU runs need. The venv
    is `.venv-gpu` (system Python 3.12.3, venv + pip, 4.3 GB). Since 2026-12-03 it runs on uv's CPython 3.12: see
    "node1 after its upgrade to Ubuntu 26.04".
  - Pins:
    - upstream's `requirements.txt`, the configuration of its nightly benchmarks: CuPy 13.4.1, cuTENSOR 2.2.0,
      PySCF 2.14.0, gpu4pyscf-libxc 0.8.1;
    - gpu4pyscf-cuda12x 1.9.0;
    - NVIDIA's CUDA 12.9 pip libraries.

    The full list is in `bench/results/node1/pip-freeze.txt`.
  - **Two gotchas without a CUDA toolkit:**
    - CuPy 13.4.1 does not look inside NVIDIA's pip packages, and fails with `libnvrtc.so.12: cannot open shared
      object file`. `node1-gpu-env.sh` puts their `lib` directories, and cuTENSOR's, on `LD_LIBRARY_PATH`.
    - GPU4PySCF loads cuSOLVER with `ctypes.util.find_library('cusolver')`, falling back to
      `numpy.ctypeslib.load_library('libcusolver', .../nvidia/cusolver/lib)`. Both need an unversioned
      `libcusolver.so`, which the pip package does not ship (only `libcusolver.so.11`). The setup script adds
      the symlink inside the venv.
  - **The desktop session runs on the card.** Xorg and GNOME use ~65 MiB, and CUDA reports the kernel watchdog
    as enabled (`kernelExecTimeoutEnabled`). A kernel running longer than a few seconds would be killed; the smoke
    test was not affected.
- **Smoke test** (`bench/gpu/smoke.py`; `bench/results/node1/smoke.jsonl` and the three logs).
  Caffeine B3LYP/def2-SVP (246 AOs), conv_tol 1e-10, PySCF on 8 CPU threads against GPU4PySCF:

  | run | E (Eh) | cycles | grid points | wall |
  |---|---|---|---|---|
  | PySCF 2.14.0 wheel, CPU, 8 threads | −679.8127486398 | 15 | 294 800 | 45.3 s |
  | GPU4PySCF 1.9.0, first run | −679.8127486398 | 15 | 294 912 | 58.0 s |
  | GPU4PySCF 1.9.0, second run | −679.8127486398 | 15 | 294 912 | 57.6 s |

  - **Agreement.** GPU − CPU is −1.6e-11 and −1.7e-11 Eh, with the same cycle count. Water B3LYP/def2-SVP
    agrees to 7.3e-12 Eh.
  - **Grid points.** The 112 extra points are GPU4PySCF's padding of the grid to a multiple of 256
    (`grid_aligned`).
  - **Start-up cost is small.** The two GPU runs differ by 0.4 s.
  - **The GPU is 1.27× slower than the CPU here,** as the FP64 rates predict. Both run direct SCF: in-memory
    ERIs for 246 AOs need 3.7 GB, more than PySCF's 4000 MB default leaves (corrected: first written up as an
    in-memory CPU run; the profile below shows forced-direct and default CPU runs timing the same).
- **SCF profile per part.**
  - Scripts: `bench/gpu/scf_parts.py`, `parse_gpu_log.py`, `jk_variants.py`.
  - Results in `bench/results/node1/`: `scf_parts.jsonl`, `scf_parts_v6.txt`, `scf_parts_v4_and_jk.txt`,
    `gpu_timers_v6.txt`, `parts_logs/`.
  - **Method.**
    - Each SCF method is wrapped and timed exclusively, between device synchronizations: guess, grids, XC
      (`nr_rks`), J, K, Fock+DIIS, eig, density, energy, gradient. Untimed time is ≤ 0.004 s per cycle.
    - GPU runs are profiled on their second SCF. The headline GPU numbers come from verbose 4.
    - CPU numbers are PySCF 2.14.0's wheel on 8 threads, not our perf tree.
    - GPU4PySCF's own timers (verbose 6) split XC and give J/K per angular-momentum class.
      - Use their GPU-event times. Each timer reads the host clock before it synchronizes, so a host wall time
        also contains the previous label's GPU work.
      - They synchronize after every J/K kernel launch, which slows B3LYP's K by 10% (2.54 against 2.31 s per
        cycle).
    - The forced-direct CPU runs (`cpu-direct`) time the same as the default ones. At 246 AOs PySCF is already
      direct.
  - **Per SCF cycle, caffeine/def2-SVP** (s, steady state; first calls excluded). GPU and CPU energies agree to
    ≤ 1e-10 Eh in every case, with the same cycle counts.

    | case | device | XC | J | K | eig, DIIS, rest | SCF wall (cycles) |
    |---|---|---|---|---|---|---|
    | PBE | GPU | 0.63 | 0.68 | – | 0.02 | 25.1 s (18) |
    | PBE | CPU | 1.34 | 1.24 | – | 0.01 | 50.1 s (18) |
    | B3LYP | GPU | 0.63 | 0.69 | 2.31 | 0.02 | 57.6 s (15) |
    | B3LYP | CPU | 1.36 | 1.41 (J+K) | | 0.01 | 45.3 s (15) |
    | r2SCAN | GPU | 1.47 | 0.69 | – | 0.02 | 37.0 s (16) |
    | r2SCAN | CPU | 2.69 | 1.25 | – | 0.01 | 67.9 s (16) |
    | DF-B3LYP | GPU | 0.63 | 0.17 (DF J+K) | | 0.02 | 14.5 s (15) |
    | DF-B3LYP | CPU | 1.36 | 0.19 (DF J+K) | | 0.01 | 26.0 s (15) |

    - The GPU is 2.0× faster than the CPU for PBE, 1.8× for r2SCAN and DF-B3LYP, and 0.79× for B3LYP.
    - K is 60% of a B3LYP cycle on the GPU. On the CPU, K adds only 0.17 s to J, because PySCF builds both in
      one integral pass.
  - **Inside XC** (GPU-event time per call):

    | functional | density on the grid | functional (libxc) | Vxc integration |
    |---|---|---|---|
    | PBE, B3LYP | 0.31 s | 0.006–0.008 s | 0.31 s |
    | r2SCAN | 0.32 s | 0.012 s | 1.15 s |

    - The density and the integration are each one nao×nao contraction over the grid in FP64. If dense, that is
      2·246²·294 912 = 3.6e10 FLOP, i.e. ~115 GFLOP/s, 70–80% of the card's FP64 peak (138–169 GFLOPS, base boost
      to max clock).
    - r2SCAN's integration adds the three τ contractions: 4 × 3.6e10 FLOP at ~125 GFLOP/s.
    - On this card XC only gets faster by doing fewer FLOPs.
  - **Inside J** (MD J-engine): 21 classes, none dominant. The largest are (ps|ss) 13%, (pp|ps) 10%, (dp|ss) 10%
    and (ds|ps) 10%.
  - **Inside K** (Rys, B3LYP): 25 classes, 4256 kernel launches over the SCF.
    - Classes with only s and p shells take 72% of K: (ps|ss) 23%, (ss|ss) 17%, (ps|ps) 14%, (pp|ss) 8%.
      Classes with one d shell take 20%, with two or more 8%.
    - These quartets carry the least quadrature arithmetic. Their cost is probably per-quartet work (Boys function
      in FP64, screening, accumulation). Only a kernel-level profile can say which.
  - **J and K in one pass** (`jk_variants.py`; converged B3LYP density, median of 3):

    | build | time |
    |---|---|
    | J-engine (`get_j`) | 0.78 s |
    | Rys K (`get_k`) | 2.62 s |
    | both, as RKS does now | 3.39 s |
    | Rys J+K in one pass (`get_jk`) | 2.63 s |

    - The one-pass result agrees to 7.7e-12 (J) and 4.1e-13 (K).
    - J inside the K pass costs ~0.02 s, so dropping the separate J-engine pass for hybrids would save ~0.7 s per
      cycle, ~18% of the B3LYP SCF on this card (estimate).
    - GPU4PySCF presumably chose the J-engine on faster cards; an A100/H100 has to confirm the trade.
  - **One-time costs** (first calls, GPU): XC 0.80 s, K 1.67 s, J 0.31 s (screening setup included), grids
    0.07 s, guess 0.03 s.
- **Next candidates (not started):**
  - J from the K pass for hybrids: done as an opt-in in It23 (below). A default needs A100/H100 numbers first.
  - A kernel-level profile of K's s/p classes (Nsight Compute; needs a user-local CUDA toolkit).
  - Our perf PySCF built on node1, for a CPU baseline that isn't the stock wheel.

## Why GPU4PySCF builds J and K in separate passes (node1), 2026-10-31
Question: HF and hybrid DFT on the GPU build J with the MD J-engine and K with a K-only Rys pass. A single Rys pass
produces both, and on the 1650 Super it is ~20% cheaper (profile above). Why the split?

- **History.** Sources: a `gpu4pyscf` clone at master c4ce229 (gitignored, read-only so far) and the PRs via the
  GitHub API.
  - **v1.0 (2024, arXiv 2407.09700):** one Rys kernel builds J and K together.
  - **#225 (Nov 2024):** the MD J-engine is added. The PR has no description.
  - **v1.4.1 (May 2025):**
    - The low-memory drivers for large systems (`hf_lowmem.py`, `rks_lowmem.py`) build J with the J-engine and K
      with a K-only Rys call. The one-pass call is left as a comment: `#:vj, vk = vhfopt.get_jk(dm, hermi, True,
      True, log)`.
    - CHANGELOG: "The MD J-engine is utilized by default for large system HF and DFT computation."
    - The regular RKS driver still calls `get_jk` for hybrids.
  - **#442 (Jul 2025, v1.4.2):** "In the direct SCF driver, the MD-J is set as the default function for Coulomb
    matrices."
    - `get_veff` of RKS, UKS and HF now always builds J with `get_j` and adds K from `get_k`.
    - The PR lists the multi-density MD-J kernels and the split into separate direct and DF drivers. It gives no
      benchmark for hybrids.
  - **#773 (May 2026):** K kernel optimizations (density contraction, general contractions, diffuse orbitals).
    Master on 2026-10-31 is unchanged in this respect.
  - **No measurement on record.** The repository's benchmark tables are from v1.0 (A100), before the switch.
    Nothing measures the split for small or medium hybrids.
- **What the split buys, in the code:**
  - **Screening** (`gpu4pyscf/lib/gvhf-rys/create_tasks.cu`).
    - The K-only filler (`_fill_vk_tasks`) keeps a quartet (ij|kl) when q_ij + q_kl plus the largest
      log|D| over the exchange-type blocks (ik, jk, il, jl) passes the cutoff.
    - The J+K filler (`_fill_vjk_tasks`) also accepts the Coulomb-type blocks (ij, kl). Those stay large for any
      significant pair, however far apart bra and ket are.
    - So one pass evaluates every quartet J needs (O(N²)), while K alone tends to O(N) in large insulators.
    - The `s_cond` and diffuse-exponent screening seen in `get_k` belongs to the short-range (erfc) fillers only.
  - **A faster J.** On this card the MD J-engine is 3.8–4.9× faster than the Rys J-only kernel (below). This
    matters for pure functionals, where J is the only two-electron term.
  - **One code path.** J is built the same way for HF, pure and hybrid DFT, range-separated Coulomb and several
    densities (UKS builds J of the total density once). Range-separated K needs its own SR/LR passes anyway.
  - So #442 generalized the large-system choice of the low-memory drivers.
- **Measured on the 1650 Super.**
  - Script: `bench/gpu/jk_scaling.py`. Results: `bench/results/node1/jk_scaling.{jsonl,txt}`.
  - Converged PBE densities, all-trans chains; median of 3 calls after one untimed call; times in s.

  | system | basis | nao | J-engine | Rys J | Rys K | Rys J+K | J inside K | one pass saves |
  |---|---|---|---|---|---|---|---|---|
  | caffeine | def2-SVP | 246 | 0.78 | 2.96 | 2.61 | 2.63 | 0.02 s (0.8% of K) | 22% |
  | C10H22 | def2-SVP | 250 | 0.61 | 2.42 | 2.46 | 2.48 | 0.02 s (0.6%) | 19% |
  | C20H42 | def2-SVP | 490 | 1.71 | 8.14 | 6.35 | 6.52 | 0.17 s (2.6%) | 19% |
  | C30H62 | def2-SVP | 730 | 3.46 | 17.27 | 10.85 | 11.71 | 0.87 s (8.0%) | 18% |
  | C40H82 | def2-SVP | 970 | 5.91 | 28.97 | 16.22 | 18.21 | 1.98 s (12.2%) | 18% |
  | caffeine | def2-TZVP | 494 | 5.41 | 23.13 | 17.93 | 18.55 | 0.62 s (3.5%) | 21% |

  - **The screening effect is real but small here.** J inside the K pass grows from 1% of K (caffeine, C10) to 12%
    (C40H82, a 50 Å chain). That is 2.5% to 34% of the J-engine's own cost, so one pass wins at every size tested.
  - **Incremental densities agree.** On the B3LYP SCF's density differences (caffeine, cycles 2, 6, 10), J inside
    K costs 0.024–0.029 s against 0.65–0.77 s for the J-engine; one pass saves 22–23%.
  - **Accuracy.** All J matrices agree to ≤ 2e-11 and all K matrices to ≤ 1.3e-12.
  - **Where the crossover might be.** A chain is the worst case for one pass at a given size, since it has the
    most far-apart bra–ket pairs; globular molecules should cross over later. From C30 to C40 the ratio rises
    9 points; at that rate the crossover is near ~2700 basis functions (rough extrapolation).
- **Not knowable on this card.**
  - The developers' hardware (A100/H100) has ~60× this card's FP64 rate but only ~8–10× its memory bandwidth.
  - The FP64-heavy MD J-engine may gain more there than the J accumulation added to the K kernel (atomics, memory
    traffic). The split could then be faster on those cards even for small molecules.
  - This is an untested hypothesis; `jk_scaling.py` measures it in ~30 minutes of A100/H100 time.
- **Conclusion.**
  - The split is deliberate, not an oversight: #442 made the large-system driver's choice the default, together
    with a uniform J path.
  - Its benefit, exchange screening, only shows in large, extended systems. On this card one pass is faster
    everywhere up to 970 AOs, and nothing records the trade being measured for small and medium hybrids.
  - A size- or hardware-aware choice between the two is an exact candidate, but only after A100/H100 numbers.

## It23: opt-in one-pass J+K in GPU4PySCF (`SCF.jk_one_pass`), 2026-10-31
- **Change.** gpu4pyscf `perf` c085eaf, on tag v1.9.0 (2fdc195); Python only.
  - `SCF.jk_one_pass` defaults to False. It can also be set with `scf_hf_SCF_jk_one_pass` in a PySCF config
    file, e.g. `bench/gpu/conf_jk_one_pass.py`.
  - When on, `get_veff` of RHF, UHF (and ROHF), RKS and UKS (and ROKS) builds J and K with one Rys `get_jk`
    pass, instead of the MD J-engine plus the K-only Rys pass.
  - **DFT:** global hybrids only (omega == 0).
    - The one-pass K is scaled by hyb. `get_k(omega=0, hyb, hyb)` applies the same factor in its kernel; they
      agree to 1e-15.
    - Range-separated hybrids keep their builders. With omega ≠ 0, `jk.get_jk` runs the K-only pass plus the
      slow Rys J-only pass, so it offers no single pass.
  - **UKS/UHF:** one pass over both spin densities, with J = J(α) + J(β).
  - **Unaffected:** density fitting and the low-memory drivers, which have their own `get_veff`.
  - **Flag off:** the same calls run in the same order as before.
  - **Test:** `gpu4pyscf/scf/tests/test_jk_one_pass.py` runs 8 methods with the flag off and on (|ΔE| < 1e-9),
    plus the K scaling against `get_k`.
- **Running the perf tree on node1** (no CUDA toolkit there).
  - The wheel's 304 `.py` files are byte-identical to tag v1.9.0, so the unmodified wheel is the reference build.
  - `scripts/node1_gpu4pyscf_tree.sh` copies the tree and links the wheel's 11 compiled libraries and libxc into
    it. It refuses if anything but `.py` files differs from v1.9.0, since the binaries would then not match.
  - `source scripts/node1-gpu-env.sh perf` puts the tree first on PYTHONPATH.
- **Gate.** Script: `bench/gpu/one_pass_gate.py`; results: `bench/results/node1/one_pass_gate.{jsonl,txt}`.
  - Caffeine/def2-SVP, conv_tol 1e-10, flag off and on interleaved; median of 2 for the first three cases, 1 run
    for the others.

  | case | ΔE (on − off) | cycles | off | on | speed-up |
  |---|---|---|---|---|---|
  | RKS B3LYP | −5.2e-12 | 15 / 15 | 57.66 s | 47.36 s | 1.22× |
  | UKS B3LYP (caffeine+) | −7.3e-12 | 26 / 26 | 108.68 s | 91.75 s | 1.18× |
  | RHF | −1.3e-10 | 14 / 14 | 43.41 s | 34.33 s | 1.27× |
  | RKS PBE0 | −3.1e-11 | 15 / 15 | 57.56 s | 47.21 s | 1.22× |
  | UHF (caffeine+) | −6.4e-11 | 31 / 31 | 93.52 s | 74.36 s | 1.26× |
  | RKS wB97X (flag does not apply) | −4.5e-13 | 14 / 14 | 78.82 s | 78.80 s | 1.00× |
  | RKS PBE (flag does not apply) | −4.5e-13 | 18 / 18 | 25.12 s | 25.13 s | 1.00× |

  - **Default path.** The perf tree with the flag off differs from the wheel by 0 to 6.8e-13 Eh. That is the
    run-to-run spread of the GPU kernels (≤ 7e-13 between repeats of one build), so the default is unchanged.
    The wheel takes the same times (57.78, 108.68, 43.39, 93.51 s).
  - **One pass.** Energies shift by 5e-12 to 1.3e-10 Eh, reproducibly, with the same cycle counts. The speed-up
    is larger than the estimate from the J-engine's time alone (~17%).
- **Upstream tests** (`bench/results/node1/upstream_tests_jk_one_pass.txt`).
  - Files: `scf/tests/test_rhf.py`, `test_uhf.py`, `dft/tests/test_rks.py`, `test_uks.py`, plus the new file.
  - With the flag forced on through the config file: 66 passed, 4 skipped (376 s).
  - With it off: the same 66 passed, 4 skipped (442 s).
- **Not covered:**
  - TDDFT/CPHF response, gradients and Hessians, which build their J/K themselves;
  - GHF and range-separated hybrids;
  - data-center GPUs. On those the J-engine may be the faster choice (see the J/K investigation), which is why
    this stays opt-in.
- **Usage:** `mf = gpu4pyscf.dft.RKS(mol, xc='b3lyp'); mf.jk_one_pass = True`.

## GPU4PySCF investigation, part 1: toolchain, kernel counters, and the K kernels (node1), 2026-10-31
Goal set by the user: a deep investigation of GPU4PySCF for improvements that carry over to all GPUs, not only the
1650 Super. The method is to count work that does not depend on the card (FP64 operations, instructions, atomics,
integrals) next to the times.

### Setup
- **CUDA 12.9.1 toolchain** in `~/opt/cuda-12.9.1` on node1 (`scripts/node1_cuda_toolkit.sh`).
  - It comes from NVIDIA's redistributable archives, checked against their sha256 sums: nvcc, cudart, cccl,
    cuobjdump, nvdisasm, compute-sanitizer, CUPTI and Nsight Compute 2025.2.1, 1.7 GB in all.
  - It needs a `lib64 → lib` link for nvcc.
- **GPU performance counters.** The user set `NVreg_RestrictProfilingToAdminUsers=0` in
  `/etc/modprobe.d/nvidia-profiling.conf` and rebooted node1. Without it Nsight Compute stops with
  ERR_NVGPUCTRPERM.
- **Source builds.** `scripts/node1_gpu4pyscf_tree.sh [gpu4pyscf|gpu4pyscf-base]`:
  - rsyncs a tree and builds all 12 CUDA libraries for sm_75 in 3 minutes (`BUILD_LIBXC=OFF`; libxc is linked
    from the wheel);
  - removes wheel links before a build, so nothing is written through them;
  - `gpu4pyscf-base` is a laptop worktree at v1.9.0; `source scripts/node1-gpu-env.sh perf|base` selects a tree;
  - since node1's upgrade (2026-12-03) the build takes g++-14 and a copy of the toolkit's headers: see "node1 after
    its upgrade to Ubuntu 26.04".
- **The wheel** ships SASS for sm_70/80/90 only, without PTX for the integral libraries, so the 1650 Super runs the
  Volta code.
  - The base source build gives the same energies (≤ 2.3e-13) and the same times as the wheel at equal clocks
    (25.31 against 25.32 s, PBE; `bench/results/node1/ab_clock.jsonl`).
- **Clocks vary between sessions.** Right after the reboot the GPU boosted, and the wheel ran 20% faster than in all
  other runs, which held 1530 MHz in P2.
  - `bench/gpu/gpu_monitor.py` now records the SM and memory clocks, the P-state and throttle reasons with every
    timing in `one_pass_gate.py`. Only runs at equal clocks are compared.
  - Nsight Compute locks the base clock itself.

### K-build kernel counters (`bench/gpu/ncu_parts.py`, `ncu_summary.py`; `bench/results/node1/ncu/`)
- **How the profile is taken.** One K build at the converged caffeine B3LYP density.
  - Every `RYS_build_k` call is labelled with its shell-group class, in launch order. Each call launches one
    kernel; there are 266 per build.
- **Totals.** 2.635 s GPU, 182 GFLOP FP64 (69 GFLOP/s, 57% of the 122 GFLOPS peak at 1530 MHz), 11.6 G warp
  instructions, 12.3 M atomic instructions and 0.13 GB DRAM traffic.
- **The low-angular-momentum classes dominate.**
  - (ps|ss) 24% of K time (44 GFLOP), (ss|ss) 18% (34 GFLOP), (ps|ps) 14%.
  - The FP64 pipe is 80–89% busy in all classes, so on this card K is FP64-bound.
  - SIMT efficiency is 0.86–0.96, occupancy 25–50%, registers 88–255.
  - FP64 is only a third to half of the instructions. On FP64-strong cards the other two thirds and the occupancy
    limit would set the time instead.
- **The six shell groups for K** (`sorted_mol`): s with 5 primitives (14 shells, the C/N/O cores), s3 (10), s1
  (38), p3 (14), p1 (24), d1 (14). Contractions are not split; Schwarz and overlap screening act on whole
  contracted pairs only.

### What the K kernels do (`gpu4pyscf/lib/gvhf-rys/unrolled_rys_k.cu`; generator not in the repository)
- **No primitive screening.** Every primitive quartet gets a Boys-function evaluation. Between neighbouring atoms,
  tight core primitive pairs have exp(−θR²) ≈ exp(−4000) = 0.0. CPU PySCF (libcint) skips primitive pairs below
  e^−60.
  - Census (`bench/gpu/prim_census.py`): libcint's cutoff keeps 71% of the primitive pairs in (s5,s5) shell pairs,
    56% in (s3,s5) and 67% in (p3,s5). It keeps all of them in pairs involving an uncontracted shell.
- **A barrier per primitive pair that protects nothing.** In 19 of the 25 unrolled kernels one thread computes one
  quartet (`rys_roots_for_k` with stride 1), and there each thread uses only its own shared-memory column. Yet the
  bra-primitive loop starts with `__syncthreads()`.
- **Padding threads do full work.** Threads with `task_id ≥ ntasks` run the complete primitive loops with a zero
  factor, so that the barriers stay aligned. A bra pair often has far fewer ket pairs than the block's 256 threads.

### Prototype (gpu4pyscf `exp/prim-screen` e39fc09, on perf; generated by `bench/gpu/exp_prim_screen.py`)
- **Variants**, one K build at the same density, median of 5 (`prim_screen_variants.txt`):

  | variant | K build | vs base | max \|ΔK\| |
  |---|---|---|---|
  | base (v1.9.0) | 2.616 s | | |
  | barrier removed | 1.838 s | −30% | 2.2e-15 |
  | + skip exactly-zero ket/bra primitive pairs (padding, underflow): bit-exact | 1.278 s | −51% | 1.8e-15 |
  | + ket pairs below e^−60 | 1.247 s | −52% | 1.8e-15 |
  | + bra pairs below e^−60 (committed) | 1.191 s | −54% | 2.3e-15 |

- **Counters** (`summary_k_exp.txt`): FP64 182 → 62 GFLOP (−66%), warp instructions 11.6 → 4.4 G (−62%).
  - (ss|ss) 34 → 3.5 GFLOP, (ps|ss) 44 → 7.7 GFLOP.
  - Registers rose (88 → 136 in (ss|ss)), so occupancy fell to 25%.
  - These instruction and flop reductions do not depend on the card.
- **SCF**, caffeine/def2-SVP, interleaved, all at 1530 MHz (`prim_screen_scf.jsonl`):

  | case | base | prototype | speed-up | ΔE |
  |---|---|---|---|---|
  | RKS B3LYP | 57.90 s | 37.64 s | 1.54× | ≤ 4.5e-13 |
  | RHF | 43.45 s | 24.88 s | 1.75× | ≤ 4.5e-13 |

  - Cycle counts are unchanged.
  - `jk_one_pass` (unpatched J+K kernels) is now slower than the default: 47.5 and 34.4 s.

### Next
- **J+K kernels.** All 25 bra-primitive loops in `unrolled_rys_jk.cu` start with the same barrier. Patching them
  should make the one-pass J+K the fastest path for hybrids.
- **The remaining K kernels.** The 6 multi-thread unrolled kernels and the generic `rys_k_kernel` also do padding
  work.
- **Occupancy** lost to the higher register counts.
- **Other kernel families.** The gradient kernels (`unrolled_rys_jk_ip1.cu`, `unrolled_ejk_ip*.cu`) have no
  inner-loop barrier, but primitive screening and padding work there are unchecked. The MD J-engine and the XC
  kernels are still to analyze.
- **Master.** It changed 27 files in gvhf-rys/gvhf-md since v1.9.0. The patch is script-generated, so it can be
  reapplied there.

## GPU4PySCF investigation, part 2: the one-pass J+K kernels and the remaining K kernels (node1), 2026-10-31
Asked by the user: apply part 1's fix to the one-pass J+K kernels and to the K kernels it left out.

### What each kernel family allows (`gpu4pyscf/lib/gvhf-rys`)
- **One-pass J+K, 19 one-thread kernels** (`unrolled_rys_jk.cu`). They have the same structure as the 19 K kernels
  of part 1: one thread per quartet, `rys_roots_for_k` with stride 1, and shared memory used only for the
  read-only bra cache and each thread's own root column (checked for every kernel). So all three changes apply:
  no barrier, and zero or below-e^−60 ket and bra primitive pairs skipped.
- **Multi-thread unrolled kernels, 6 for K and 6 for J+K** (2021, 2111, 2120, 2210, 3011, 3110). Four threads work
  on one quartet. With `t_id = 64·gout_id + sq_id`, those four threads sit in four different warps and exchange
  the g arrays, Rpq and the roots through shared memory, so the barriers are needed.
  - Per-quartet skips would break the barrier count.
  - A bra skip is safe: all threads of a block hold the same bra pair. It goes before the barrier, so the whole
    block skips together.
- **The generic kernels** (`rys_k_kernel`, `rys_jk_kernel`) use the same cooperative pattern with any block
  shape. They get the same uniform bra skip.
- **`PRIM_CUTOFF`** moves to `vhf.cuh` (e^−60 = 8.8e−27, libcint's expcutoff).
  - A skipped primitive pair enters its integrals with a factor below that, many orders of magnitude under the
    SCF's 1e−13 shell-quartet cutoff.
  - libcint's own test also weighs an estimate of the integral's size (`CINTset_pairdata`). It drops less than
    this test for diffuse pairs, and more for tight ones.

### How much is left in the kernels the patch cannot change much (caffeine/def2-SVP, converged B3LYP density)
- **Primitive pairs** (`prim_census.py`): pairs with the single-primitive d shells keep 89–100% of their
  primitive pairs (d1,s5 100%; d1,s3 89%; d1,p3 98%; d1,d1 100%). For def2-SVP the multi-thread and generic kernels
  all have a d shell, so a primitive skip saves little there. It matters for bases with contracted d or f shells.
- **Padding** (`bench/gpu/task_census.py`, a host replay of `_fill_vk_tasks` for every shell-group quartet).
  - A block takes one bra pair and runs its ket pairs nsq_per_block at a time.

  | kernels | quartets per block | ket pairs per bra pair | padded slots | warps without a real quartet |
  |---|---|---|---|---|
  | one-thread unrolled | 256 | 86–296 | 44% | 40% |
  | multi-thread unrolled | 64 × 4 threads | 95–287 | 18.5% | 10% |
  | generic | 16–48 × 4–16 threads | 26–186 | 20% | 3% |

  - In the one-thread kernels the padding threads now skip all their work (part 1). In the others only whole idle
    warps could be saved, about 10% of the multi-thread kernels' 0.14 s, or 1% of the K build.
  - That would need named barriers over the active warps. It is not worth the change for now.

### Results (gpu4pyscf `exp/prim-screen` e52d6ef; all runs at 1530 MHz SM / 5750 MHz memory, P2)
- **One build at the converged B3LYP density** (`jk_at_dm.py`, median of 5; `prim_screen2_fixed_dm.txt`):

  | build | v1.9.0 | patched | max \|Δ\| vs v1.9.0 | v1.9.0 against itself |
  |---|---|---|---|---|
  | one-pass J+K (`get_jk`) | 2.637 s | 1.234 s (2.14×) | 3.2e−14 | 2.1e−14 |
  | K only (`get_k`) | 2.620 s | 1.189 s (2.20×) | 1.8e−15 | 1.4e−15 |

  One-pass J+K now costs only 4% more than K alone.
- **SCF**, caffeine/def2-SVP, conv_tol 1e−10 (`one_pass_gate.py`; `prim_screen2_scf.jsonl`):

  | case | v1.9.0 | patched, one-pass off | patched, one-pass on | \|ΔE\| off / on | cycles |
  |---|---|---|---|---|---|
  | RHF | 43.49 s | 24.89 s (1.75×) | 15.83 s (2.75×) | 6.8e−13 / 1.3e−10 | 14 |
  | RKS B3LYP | 57.76 s | 37.50 s (1.54×) | 27.45 s (2.10×) | 1.4e−12 / 5.5e−12 | 15 |
  | RKS PBE0 | 57.53 s | 37.40 s (1.54×) | 27.38 s (2.10×) | 4.5e−13 / 3.1e−11 | 15 |
  | UKS B3LYP (caffeine⁺) | 109.14 s | 75.42 s (1.45×) | 58.92 s (1.85×) | 2.3e−13 / 7.0e−12 | 26 |
  | RKS ωB97X (range-separated K) | 78.96 s | 44.02 s (1.79×) | (no one-pass) | 2.3e−13 | 14 |
  | RKS HSE06 (short-range K only) | 79.80 s | 43.63 s (1.83×) | (no one-pass) | 1.1e−12 | 15 |

  - With one-pass off, energies agree with v1.9.0 to 1.4e−12 Eh, the run-to-run spread of the atomics.
  - One-pass on and off differ by up to 1.3e−10 (RHF). It23 measured the same 1.3e−10 with the unpatched
    kernels: it comes from where the SCF stops at conv_tol 1e−10.
  - Cycle counts are the same in all cases.
  - The PBE0 one-pass-off run overlapped a short census run on the same GPU. Its time matches B3LYP's.
- **Counters** (Nsight Compute, one build at the converged density; `ncu/summary_jk*.txt`, `summary_k_new.txt`):

  | build | GPU time | FP64 | warp instructions | atomics |
  |---|---|---|---|---|
  | one-pass J+K, v1.9.0 | 2.656 s | 183.5 GFLOP | 11.69 G | 18.8 M |
  | one-pass J+K, patched | 1.245 s | 65.3 GFLOP (−64%) | 4.59 G (−61%) | 18.8 M |
  | K only, v1.9.0 | 2.635 s | 182.3 GFLOP | 11.55 G | 12.3 M |
  | K only, part 1 prototype | 1.200 s | 62.2 GFLOP | 4.41 G | 12.3 M |
  | K only, patched | 1.199 s | 62.2 GFLOP | 4.38 G | 12.3 M |

  - In v1.9.0, one-pass J+K already cost only 1% more than K alone. Each quartet's integrals feed both J and K,
    and the extra 6.4 M atomics are the J updates.
  - Per class, the J+K kernels drop like the K ones: (ps|ss) 0.630 → 0.195 s, (ss|ss) 0.461 → 0.127 s,
    (ps|ps) 0.378 → 0.129 s.
  - The multi-thread and generic classes stay within ±0.002 s, as the census predicted. The largest change is
    the generic (dp|dp) K, 0.038 → 0.036 s with 4% fewer instructions.
- **def2-TZVP** (caffeine, 494 AOs, f functions on C/N/O; converged B3LYP density, median of 3;
  `prim_screen2_fixed_dm_tzvp.txt`):

  | build | v1.9.0 | patched | max \|Δ\| |
  |---|---|---|---|
  | K | 17.97 s | 12.83 s (1.40×) | 1.8e−15 |
  | one-pass J+K | 18.58 s | 13.50 s (1.38×) | 5.7e−14 |

  - The gain is smaller than with def2-SVP (2.2×). TZVP puts more of the time into the d and f classes, which the
    patch barely changes.
  - Patched K by kernel family (Nsight Compute; `ncu/summary_k_tzvp_new.txt`, `summary_k_new.txt`):

    | kernels | def2-SVP: time | def2-TZVP: time | def2-TZVP: warp instructions |
    |---|---|---|---|
    | one-thread unrolled | 0.968 s (81%) | 4.81 s (37%) | 15.8 G |
    | multi-thread unrolled | 0.140 s (12%) | 1.52 s (12%) | 5.9 G |
    | generic `rys_k_kernel` | 0.091 s (8%) | 6.57 s (51%) | 52.1 G |

  - The time spreads over about 60 classes, none above 5.3%. Every class outside the 25 unrolled ones goes to the
    generic kernel: most classes with an f shell, and (dp|dp), (dd|pp) and higher.
  - FP64 is 16–19% of that kernel's instructions, against 32–55% in the unrolled kernels. On this card the FP64
    pipe still sets its time (79% busy). On FP64-rich cards, its 52 G instructions (70% of the build's) would
    set it instead.
- **Upstream tests** (`upstream_tests_prim_screen2.txt`):
  - `scf/tests/test_scf_jk.py` passes, 11 of 11 (v1.9.0 too). It compares J and K with CPU PySCF to 1e−9 for
    def2-TZVP with spread-out atoms and dense random densities, at ω = 0 and ±0.2, for hermi 0/1/2, general
    contractions and l = 5.
  - `test_rhf.py`, `test_uhf.py`, `dft/tests/test_rks.py`, `test_uks.py` and `test_jk_one_pass.py`: 66 passed,
    4 skipped, with one-pass off (337 s) and on (269 s), as in It23 (442 and 377 s then).
  - `test_diffuse_orbital.py` (diffuse bases against Q-Chem, including Hessians and frequencies): 11 passed.

### The launch shape: one block per SM
- Every Rys J/K launch has a grid of `multiProcessorCount` blocks (20 here): persistent blocks that pull bra
  pairs from an atomic counter.
- Each block has 256 threads, or 512 when the kernel needs at most 128 registers (`adjust_threads`). So occupancy
  is 8 warps per SM, or 16 with 512 threads. That is 25% (50%) on Turing and 12.5% (25%) on A100/H100, which hold
  64 warps.
  - Part 1's register rise mattered only through that rule: the (ss|ss) kernel went from 88 to 136 registers,
    so its block went from 512 threads to 256.
- In the one-thread kernels 40% of the warp passes have no real quartet (census above). Without barriers those
  warps finish early and wait for the block's next bra pair, so on average only about 5 of the 8 warps per SM
  are busy.
  - The FP64 pipe is no longer saturated in the cheap classes: 53% busy in (ss|ss), 63% in (ps|ss).
- Kernels with 255 registers cannot hold more than 8 warps per SM on any current GPU (64 K registers per SM).
  Those with 128–200 could run 2–3 blocks of 128 threads.
  - Smaller blocks also shorten the idle tail (census model under Next).

### Next
- **Launch shape** (all GPUs). The cheap test first: 128-thread blocks and 2–3 blocks per SM for the one-thread
  kernels.
  - Census model (`task_census_caffeine_svp_model.txt`): the work-weighted idle share of the warp time falls
    from 45% with 256 quartets per block to 26% with 128, 15% with 64 and 7% with one warp per bra pair.
  - Their block size comes from `blockDim.x`, so only the dispatchers and the task pool (QUEUE_DEPTH entries per
    block, sized in `jk.py`) change.
  - If the idle tail remains, warp-level bra-pair scheduling: each warp fills and runs its own task list with
    ballots, with no block barriers.
- **The generic kernel** for larger bases: half of K with def2-TZVP and 70% of its instructions. Either unrolled
  kernels for more classes (the generator is not in the repository) or less index and barrier overhead in it.
- **One-pass J+K as the default for HF and global hybrids** (the user's decision; It23 made it opt-in). It is now
  1.28–1.57× faster than the J-engine + K default on this card. The trade on FP64-rich cards is unmeasured.
- **The MD J-engine** (0.69 s per caffeine cycle, half of a PBE cycle), **XC** (0.63 s) and the SCF host
  overheads, as planned.
- **The gradient kernels** (`unrolled_rys_jk_ip1.cu`, `unrolled_ejk_ip*.cu`) for primitive screening and padding.
- **Master.** The generator applies to upstream master c4ce229 unchanged, with the same 19 + 19, 6 + 6 and 2
  kernels. Since v1.9.0, master has only moved the CUDA includes of these files into `vhf.cuh`.

## GPU4PySCF investigation, part 3: the derivative kernels (gradients, Hessians) (node1), 2026-10-31
The user: "continue with whatever you think will provide the largest transferable speed up". A short scoping chose
the derivative kernels: the fix of parts 1–2 removes work on every card, and these kernels had the same waste.

### Scoping
- **Gradients.** Caffeine/def2-SVP, patched tree (`bench/gpu/grad_parts.py`). The two-electron part
  (`jk_energy_per_atom`) is 75% of the gradient: B3LYP 5.31 of 7.05 s, PBE 5.10 of 6.83 s.
  - Every DFT gradient sends J and K through the Rys energy-derivative kernels (`RYS_per_atom_jk_ip1`). Pure
    functionals pass k_factor 0 and pay the same, because there is no J-engine gradient.
  - The task filler already drops exchange-only quartets when k_factor is 0.
- **The kernels** (`gvhf-rys`):

  | file | used by | one-thread | multi-thread | generic |
  |---|---|---|---|---|
  | `unrolled_ejk_ip1.cu` | SCF and TDDFT gradients, NACs | 11 | 7 | 3 (`rys_contract_jk_ip1.cu`) |
  | `unrolled_ejk_ip2_type12.cu`, `_type3.cu` | Hessian energy second derivatives | 4 + 4 | 3 + 3 | 2 (`rys_contract_jk_ip2.cu`) |
  | `unrolled_rys_jk_ip1.cu` | J/K derivative matrices (Hessian, response) | 25 | 8 | 1 (unchanged) |

  - None skips primitive pairs.
  - Padding threads run the full primitive loops, including all Rys roots; they skip only the accumulation.
  - The energy kernels have no barrier at the top of the bra loop.
  - The 25 one-thread J/K-matrix kernels have one per primitive pair. Thread 0 publishes aij, aj/aij and 2ai
    through shared memory (`aij_cache`), though every thread has just computed the same values.

### Change (gpu4pyscf `exp/prim-screen` 258a730, from `bench/gpu/exp_prim_screen.py`)
- **One-thread energy kernels:** padding threads leave the task loop at once (no barrier follows inside it).
  Zero or below-e^−60 ket and bra primitive pairs are skipped: ckcl and cicj scale every term.
- **One-thread J/K-matrix kernels:** each thread uses its own aij, aj/aij and 2ai. The barrier and the shared
  copies go, and then the same skips apply (ckcl carries fac_sym, which is 0 on padding threads). The values are the
  same expressions on the same inputs.
- **Multi-thread and generic kernels:** the block-uniform bra skip, as in part 2.
- The K and J+K files come out of the generator byte for byte as in part 2.

### Results
- **Fixed density** (`bench/gpu/deriv_at_dm.py`, converged caffeine/def2-SVP B3LYP density, median of 3;
  `deriv_fixed_dm.txt`):

  | build | v1.9.0 | patched | max \|Δ\| | v1.9.0 against itself |
  |---|---|---|---|---|
  | gradient J + K (also B3LYP's factors) | 5.31 s | 4.58 s (1.16×) | 6e−14 | 3–8e−14 |
  | gradient J alone (pure functionals) | 5.09 s | 4.41 s (1.15×) | 6e−14 | 5e−14 |
  | gradient short-range K (ωB97X, ω −0.3) | 9.94 s | 8.41 s (1.18×) | 6e−16 | 6e−16 |
  | Hessian energy second derivatives (`_partial_ejk_ip2`) | 53.2 s | 51.3 s (1.04×) | 3e−13 | 1.3e−13 |
  | Hessian J/K derivative matrices (`_get_jk_ip1`) | 14.6 s | 11.25 s (1.30×) | 1.1e−13 | 6e−14 |

  - My mistake: in the last patched repeat, an Nsight Compute run of the gradient overlapped the ip2 and jk_ip1
    builds on the GPU (76.9 and 12.7 s). Those two times are not used; the first patched run is clean.
- **End to end** (`grad_parts.py`, `hess_parts.py`; `deriv_grad_e2e.jsonl`, `deriv_hess_e2e.txt`; the trees
  converge their own SCF, conv_tol 1e−10):

  | calculation | v1.9.0 | patched | max difference |
  |---|---|---|---|
  | B3LYP gradient | 7.05 s | 6.32 s (1.12×) | 5.0e−13 Eh/bohr |
  | PBE gradient | 6.84 s | 6.15 s (1.11×) | 5.4e−13 Eh/bohr |
  | ωB97X gradient | 16.93 s | 14.67 s (1.15×) | 4.6e−13 Eh/bohr |
  | B3LYP Hessian | 305.7 s | 291.6 s (1.05×) | 9.4e−12 |

  - At this density, one call each of the two derivative builds takes 51 + 11 s of the Hessian's 292 s. The rest,
    not profiled yet, includes the CPHF response and the XC second derivatives.

- **Where the gradient's time goes now** (Nsight Compute, `ncu/summary_grad*.txt`):

  | kernels | v1.9.0 | patched |
  |---|---|---|
  | one-thread | 2.55 s, 175 GFLOP | 1.80 s (−29%), 103 GFLOP |
  | multi-thread | 1.93 s | 1.92 s |
  | generic | 0.87 s | 0.88 s |

  - The one-thread kernels lose 29% here, against about 60% for K's one-thread kernels, because K's barrier came off
    too.
  - Multi-thread and generic kernels are 61% of the patched gradient, against 19% of SVP K. The gradient's extra
    angular momentum puts (pp|pp), (dp|ps), (ds|pp) and (dp|pp) in multi-thread kernels.
  - Those classes keep the FP64 pipe 91% busy, and FP64 is 63–70% of their instructions, so their time is real
    arithmetic.
  - What remains avoidable there is per-quartet: ket primitive pairs below the cutoff, and padding lanes. Their
    block-wide barriers prevent skipping either.
- **Unit tests** (`upstream_tests_deriv.txt`), all passing:
  - `grad/tests/test_rhf_grad.py`, `test_rks_grad.py`, `test_uhf_grad.py`, `test_uks_grad.py`: 40.
  - `hessian/tests/test_large_exponent.py`, `test_rhf_hessian.py`, `test_rks_hessian.py`: 27, 1 skipped.
  - `grad/tests/test_tdrks_grad.py`: 7.

### What is left in the multi-thread and generic kernels (`task_census.py --skip`; `task_census_caffeine_svp_skip.txt`)
- Their threads share a quartet across warps, so they run every padding slot and every ket primitive pair. Only
  bra pairs below e^−60 are skipped, block-wide.
- Counted on the K tasks of caffeine/def2-SVP, per-quartet skips would remove 28% of the multi-thread kernels'
  primitive quartets ((dp|pp) 28%, (dp|ds) 34%) and 22% of the generic kernel's.
- **A way to get there:** put a quartet's threads in one warp (`t = gout_stride·sq_id + gout_id`) and replace the
  block barriers inside the task loop with `__syncwarp` on the quartet's lanes. Quartets then skip independently,
  padding quartets leave at once, and no block-wide barrier remains in the integral loops.
  - Shared memory is already one column per quartet.
  - `rys_roots_for_k` needs a variant whose barriers sync the quartet's lanes.
  - For gout_stride ≤ 32, which covers every multi-thread kernel and the generic classes up to about (ff|pd).

### Next
- **The multi-thread and generic kernels, warp-local** (above): they are 61% of the gradient's two-electron time,
  63% of K with def2-TZVP and most of the Hessian's energy second derivatives. The 22–28% of their work removed
  carries over to every card, and the block barriers removed matter more on cards with more warps per SM.
- **The launch shape** of the one-thread kernels (part 2): 45% of their warp time is idle tail.
- **The rest of the Hessian** (CPHF response, XC second derivatives): 230 of its 292 s is outside these kernels.
- **A J-engine for gradients**: pure-functional gradients compute J with the Rys kernels; GPU4PySCF has no MD
  gradient.

## GPU4PySCF investigation, part 4 (scoping only): per-quartet skips in the multi-thread and generic kernels, 2026-10-31
The user approved restructuring these kernels so that a quartet's threads share one warp and skip padding and ket
primitive pairs on their own (part 3, Next). The design check stopped it before any kernel change.

### Why the per-quartet design fails
- **Divergence.** In the unrolled multi-thread kernels, each of a quartet's 4–16 threads accumulates its share of
  the outputs in a `switch (gout_id)` with hard-coded indices. Today a warp holds 32 quartets of one `gout_id`, so
  the switch is uniform. With a quartet's threads in one warp, that phase would serialize 4–16×.
- **Bank conflicts.** Shared memory has one column per quartet, with a row stride of nsq doubles (48 or 64, a
  multiple of 32 banks). A quartet's threads read different rows of their column, which all fall in one bank.
  That gives 4–16-way conflicts, worst on FP64-rich cards, where shared memory would then set the pace.

### What the warp-uniform alternatives would capture (`task_census.py --skip`; `task_census_caffeine_svp_skip.txt`)

| | multi-thread | generic |
|---|---|---|
| per-quartet skip (the infeasible design) | 28.2% | 22.4% |
| ket compaction over the block: it runs as many ket iterations as its neediest quartet | 4.5% | 0.6% |
| the same over groups of 32 quartets, with named barriers so an all-padding half block exits | 17.3% | 5.3% |

- These are shares of the primitive-quartet work on the def2-SVP K tasks.
- Even the 32-quartet version would be about 2% of K and 3–4% of the gradient's two-electron time, so it was not
  built.

### Warp stalls (Nsight Compute, caffeine/def2-SVP, patched tree; `ncu/ncu_stall_{k,grad}.csv`)

| kernels | stalled at a barrier | waiting on memory | FP64 pipe busy |
|---|---|---|---|
| one-thread, K | 44% | 43% | 72% ((ss\|ss) 53%) |
| one-thread, gradient | 50% | 24% | 80% ((ss\|ss) 47%) |
| multi-thread, K / gradient | 14% / 8% | 50% / 43% | 85% / 91% |
| generic, K / gradient | 12% / 3% | 67% / 49% | 80% / 87% |

- Stalls are percentages of active warps.
- On this card the multi-thread and generic kernels are limited by double-precision throughput, so only less
  arithmetic would speed them up.
- The one-thread kernels have no barrier left inside their task loop. Their barrier stall is the idle tail: warps
  done with their share of a bra pair wait at the block barrier for the slowest warp. The census model predicted
  45%, and 44–50% is measured.
- **Next, offered to the user:** the launch shape of the one-thread kernels (part 2): smaller blocks, more of them per
  SM, then warp-level bra-pair scheduling. These kernels are 81% of SVP K, 37% of TZVP K and 39% of the gradient's
  two-electron time.

## GPU4PySCF investigation, part 5: the launch shape of the one-thread kernels (node1), 2026-10-31
The user approved the change part 4 recommended.

### The problem
- Every Rys J/K kernel ran one persistent block per SM (grid = multiProcessorCount), with 256 threads, or 512
  when the kernel needs at most 128 registers (`adjust_threads`).
- The one-thread kernels have had no barrier inside their task loop since parts 1–3. A warp done with its share of
  a bra pair waits at the next bra pair's barrier for the slowest warp: 44–50% of their warp time (part 4).
- The task pools are larger than the kernels use. jk.py, grad/rhf.py and hessian/rhf.py allocate
  multiProcessorCount × 262144 entries (+1 or 3 heads), while the kernels use QUEUE_DEPTH = 65536 per block. That
  leaves room for 4 queues per SM.

### Change (gpu4pyscf `exp/prim-screen` 5128d98; `bench/gpu/exp_prim_screen.py`, `--launch 128x4` now the default)
- **The one-thread kernels** (K 19, J+K 19, gradient energy 11, Hessian energy 4 + 4, J/K derivative matrices 25)
  run blocks of 128 threads. As many blocks per SM as the occupancy calculator allows are launched, up to
  `POOL_BLOCKS_PER_SM` = 4 (`LAUNCH_JKMATRIX_KERNEL_PERSISTENT`, `LAUNCH_JKENERGY_KERNEL_PERSISTENT`).
- **The heads** of the five entry points that launch them (`RYS_build_k`, `RYS_build_jk`, `RYS_build_jk_ip1`,
  `RYS_per_atom_jk_ip1`, `RYS_per_atom_jk_ip2_type12/type3`) move behind the fourth queue.
- **The energy-derivative kernels** fixed their block size at compile time (`constexpr int nsq_per_block = 256`, and
  two root offsets written as `*256`). These are set to 128 to match.
  - Their dispatchers no longer double the block below 129 registers. With the constant, a 512-thread launch would
    have run each task twice and aliased the shared-memory columns.
  - The wheel's sm_70/80/90 builds use 168–255 registers in these kernels, so it never happened, but nothing
    guarded it.
- Multi-thread and generic kernels keep one block per SM: 160–255 registers leave no room for a second block of 256
  threads.

### Block-shape sweep (K and J+K builds at the converged caffeine/def2-SVP density, median of 5, 1530 MHz)

| threads per block × max blocks per SM | K | J+K |
|---|---|---|
| v1 shape: 256 × 1 (512 for ≤ 128 registers) | 1.189 s | 1.234 s |
| 128 × 1 | 1.173 s | 1.204 s |
| 128 × 2 | 1.028 s | 1.053 s |
| 128 × 3 | 1.015 s | 1.045 s |
| 128 × 4 (occupancy gives 2–4) | 1.010 s | 1.040 s |
| 64 × 4 | 1.044 s | 1.067 s |
| 32 × 4 | 1.038 s | 1.067 s |

- The sweep used a run-time variant of the dispatcher (`--launch env`, GPU4PYSCF_RYS_NSQ / _BLOCKS).
- All differences from v1.9.0 sit at the run-to-run noise.
- Counters at 128 × (2–3) (`ncu/ncu_stall_k128.csv`): the one-thread K kernels take 0.787 s instead of 0.969 s.
  - The FP64 pipe is 87% busy instead of 72% ((ss|ss) 53 → 81%, (ps|ss) 63 → 85%).
  - The barrier stall falls from 44% to 28%; occupancy rises from 25% to 33%.
- On this card these kernels are now limited by double-precision throughput, so warp-level bra-pair scheduling would
  add little here. Whether it pays on FP64-rich cards is for the A100/H100 suite.

### Results
- **Fixed density** (caffeine/def2-SVP, converged B3LYP density, against v1.9.0; `launch_fixed_dm.txt`):

  | build | v1.9.0 | before (parts 1–3) | launch shape | max \|Δ\| vs v1.9.0 |
  |---|---|---|---|---|
  | K | 2.620 s | 1.189 s | 1.011 s (2.59×) | 3.6e−15 |
  | one-pass J+K | 2.637 s | 1.234 s | 1.037 s (2.54×) | 4.2e−14 |
  | gradient J + K | 5.31 s | 4.58 s | 4.43 s (1.20×) | 8.3e−13 |
  | gradient J alone | 5.09 s | 4.41 s | 4.26 s (1.20×) | 7.1e−13 |
  | gradient short-range K | 9.94 s | 8.41 s | 8.18 s (1.22×) | 1.8e−14 |
  | Hessian energy second derivatives | 53.2 s | 51.3 s | 50.9 s (1.04×) | 1.3e−12 |
  | Hessian J/K derivative matrices | 14.6 s | 11.25 s | 10.88 s (1.34×) | 1.5e−13 |

- The new shape against itself differs by 4e−14 to 1.3e−13 (`launch_fixed_dm.txt`), the same spread as v1.9.0
    against itself.
  - The larger differences from v1.9.0 (8e−13 for the gradient, 1.3e−12 for the Hessian term; about 3e−14
    relative) come from the different summation order: with 128-thread blocks each thread accumulates other
    tasks.
  - Every unit test agrees with its reference.
- **SCF** (caffeine/def2-SVP, conv_tol 1e−10; `launch_scf.jsonl`; v1.9.0 times from part 2, same clocks):

  | case | v1.9.0 | one-pass off | one-pass on |
  |---|---|---|---|
  | RHF | 43.49 s | 22.42 s (1.94×) | 12.98 s (3.35×) |
  | RKS B3LYP | 57.76 s | 34.78 s (1.66×) | 24.44 s (2.36×) |
  | UKS B3LYP | 109.14 s | 70.72 s (1.54×) | 53.59 s (2.04×) |
  | RKS ωB97X | 78.96 s | 40.42 s (1.95×) | (no one-pass) |

  - Energies are those of v1.9.0 to the printed 10 decimals, with the same cycle counts. One-pass on and off
    differ as before.
- **Gradients** (`launch_grad.jsonl`): B3LYP 7.05 → 6.16 s (1.14×), PBE 6.84 → 6.00 s (1.14×); the two-electron
  part is 4.43 and 4.26 s.
- **def2-TZVP** (caffeine, fixed density): K 17.97 → 12.02 s (1.49×; 12.83 s before), J+K 18.58 → 12.60 s (1.47×;
  13.50 s before), at the noise against v1.9.0. The generic kernel, unchanged here, is half of it.
- **Unit tests** (`upstream_tests_launch.txt`), all passing:
  - `test_scf_jk.py` with `test_diffuse_orbital.py`: 22.
  - The SCF/DFT files and `test_jk_one_pass.py`: 66 with one-pass off and 66 with it on, 4 skipped each.
  - Gradient and TDDFT-gradient tests: 47.
  - Hessian tests, `test_large_exponent.py` included: 27, 1 skipped.
- **End-to-end gradients** against v1.9.0: max |Δg| 9.6e−13 (B3LYP) and 1.2e−12 Eh/bohr (PBE), same SCF cycles.

### Where things stand (caffeine/def2-SVP on the 1650 Super, against v1.9.0, parts 1–5)
- SCF with one-pass off: RHF 1.94×, B3LYP 1.66×, UKS B3LYP 1.54×, ωB97X 1.95×. With one-pass on: RHF 3.35×,
  B3LYP 2.36×, UKS B3LYP 2.04×.
- K at a fixed density 2.59×; def2-TZVP K 1.49×.
- Gradients 1.14×, Hessian 1.05× (part 3).

### Next
- **The generic kernel:** half of def2-TZVP K, 70% of its instructions, most of the Hessian's energy second
  derivatives. On FP64-rich cards its instruction overhead would set its time.
- **Warp-level bra-pair scheduling:** the one-thread kernels still wait at the bra-pair barrier 28% of the time.
  They are FP64-bound on this card, so this is for FP64-rich cards: measure there.
- **The rest of the Hessian** (230 of 292 s) and **a J-engine gradient**, as before.
- **jk_one_pass as the default** for HF and global hybrids (the user's decision). It is now 1.32–1.73× faster than
  the default path on this card.
- **A test suite for the A100/H100 run:** the user wants to run one once more options are exhausted, so the card is
  needed only briefly. `one_pass_gate.py`, `jk_at_dm.py`, `deriv_at_dm.py`, `grad_parts.py`, `hess_parts.py`,
  `ncu_parts.py` and the upstream test lists already run unchanged.

## GPU4PySCF investigation, part 6: the generic kernel (node1), 2026-10-31
The user approved working on it.
- **Why it matters:** with def2-TZVP the generic kernel is 51% of K and 70% of its instructions (part 2), and it runs
  most of the Hessian's energy second derivatives.
- **Lesson from part 4:** the code and the counters were checked before anything was built.

### Where the generic kernel spends its work (`bench/gpu/ncu_class.py`, `generic_kernel_profile.txt`)
- **Method:** Nsight Compute source counters, from a build with `-lineinfo` (line tables only; the generated code is
  the same). One launch each of (dp|dp), (fs|dp), (fp|pp) and (fd|ps), at the converged def2-TZVP density.
- **Phases:** the output products (`inner_dot`) carry 38–52% of the FP64 flops. The TRR along i and k carry 30–35%,
  the HRR 5–10%, and the roots and primitive setup the rest.
- **Instruction mix:** FP64 is 16–17% of the warp instructions. For (fp|pp): IMAD 21%, LDS 19%, IADD3 14%,
  DFMA + DMUL 15%.
  - Each product takes three shared-memory loads, whose addresses come from runtime index arrays, plus their
    address arithmetic.
  - The loop bounds are runtime class values, so the compiler can neither fold the addresses nor reuse repeated loads.
- **Stalls and spills:** stalls are mostly long scoreboard. Spills are a few bytes (ptxas), so these stalls are not
  local memory.
- **Redundant divisions:** two per-root lines recompute double divisions in every thread of a quartet.
  - `b10 = .5/aij·(1−rt_aij)` is 4.9% of the FP64 work. It re-reads `aij` from shared memory after a barrier, so
    `.5/aij` cannot leave the loop. The equivalent `b01 = .5/akl` uses a register and was hoisted (0.6%).
  - `rt_aa = rt/(aij+akl)` is 4.6%.

### Change (gpu4pyscf `exp/prim-screen` 411a428; `exp_prim_screen.py --generic on`, the default)
- **Registers instead of shared copies:** inside the root loop, `rys_k_kernel` and the `BUILD_4C_GXYZ` macro use the
  `aij` and `aj/aij` every thread already holds, instead of the shared copies.
  - The macro builds the g arrays of `rys_jk_kernel`, the four generic gradient kernels, the two generic Hessian
    kernels and int4c2e.
- **No TRR on padding quartets:** their arithmetic is skipped, and the barriers stay. Every user drops padding
  quartets right after the TRR, so their g arrays are never read.
- Both are bit-for-bit for real quartets. Spills stay at 12–28 bytes.
- **Effect:** FP64 work falls 7–10% in the four classes, but warp instructions only 0.3–1.7%, and the FP64 pipe stays
  about 79% busy. Padding quartets share warps with real ones, so skipping their TRR idles lanes but removes no warp
  instructions.
- **Times** (fixed density; `generic_tweak_fixed_dm.txt`):
  - def2-TZVP K 12.02 → 11.75 s, J+K 12.60 → 12.35 s (−2%).
  - def2-SVP and the derivative builds move by 0–0.6%.
  - All at the noise against v1.9.0.

### What specialized code would buy (`generic_vs_unrolled.txt`)
- **Method:** a temporary dispatcher switch (not committed) sent every class of the def2-SVP K build through the
  generic kernel, on the same build. The 25 classes that have unrolled kernels can then be compared directly.
- **Results:**

  | unrolled kernels | speed against the generic kernel | where the difference comes from |
  |---|---|---|
  | one-thread ((ss\|ss) 3.7×, (ps\|ss) 2.7×, (ps\|ps) 2.7×, (dp\|ps) 2.1×) | 2.1–3.7× | 2–6× less FP64 work: per-quartet primitive skips and no padding work |
  | multi-thread ((dp\|pp), (dp\|ds), (dd\|ps), (ds\|dp)) | 1.2–1.3× | the same or more FP64 work, but 2.7× fewer instructions (FP64 39–45% of them against 16–18%) and an FP64 pipe 82–87% busy instead of 67–78% |

  - The whole def2-SVP K build takes 1.016 s with its unrolled kernels and 2.277 s with the generic kernel alone.
- **The f classes need the multi-thread design.** All of def2-TZVP's generic classes (f with p, d or f, and d with d)
  have more outputs than one thread's registers can hold: (fp|pp) has 270, against 54 in the largest one-thread kernel.
- **Estimate:** generated multi-thread kernels for those classes would be about 1.2–1.3× faster on this card, about
  10% of def2-TZVP K. On FP64-rich cards the 2.7× fewer instructions would matter more.
- **Cost:** a code generator, or C++ templates on (li, lj, lk, ll) with compile-time output tiles, plus per-class
  checks. That covers about 40 K classes, then the J+K, gradient and Hessian families.
- **Not done: skipping wasted f-tile slots.** f has 10 Cartesian components in 4 tiles of 3, so 2 of 12 slots are
  wasted.
  - A per-thread tile pattern would skip them, but it diverges in warps that mix tiles: classes with 48 quartets per
    block or 16 threads per quartet.
  - In those warps it would cost more than it saves.

### Gate (`upstream_tests_generic.txt`)
- **Unit tests**, all passing:
  - `test_scf_jk.py` and `test_int4c2e.py`: 13.
  - Gradients and TDDFT gradients: 47.
  - Hessians, `test_large_exponent.py` included: 27, 1 skipped.
- **Caffeine/def2-TZVP B3LYP SCF** (one-pass off, conv_tol 1e−10), against v1.9.0 with all of parts 1–6:
  321.6 → 235.5 s (1.37×), E within 7e−13 Eh, 15 cycles each.
- The node1 build now keeps `-DCMAKE_CUDA_FLAGS=-lineinfo` (line tables for source profiles). It does not change the
  generated code.

### Next
- **Generated multi-thread kernels for the generic classes** (above): about 10% of def2-TZVP K on this card, and more
  where FP64 is cheap. Several iterations: the generator or templates, then about 40 K classes, then the J+K,
  gradient and Hessian families.
- **Otherwise, as before:** the rest of the Hessian (230 of 292 s), a J-engine gradient, jk_one_pass as the default
  (the user's call), and the A100/H100 test suite.

## GPU4PySCF investigation, part 7: generated multi-thread K kernels (node1), 2026-10-31
The user chose the kernel generator. This first iteration covers K only.
- **Commit:** gpu4pyscf `exp/prim-screen` 7eb2117. `bench/gpu/exp_prim_screen.py gpu4pyscf` regenerates it from
  `perf` with every default: `--gen-k` now defaults to the 18 classes below (`GEN_K`), and `--gen-k off` leaves
  them out.

### The generator (`bench/gpu/gen_rys_k.py`)
- **Model:** GPU4PySCF's six unrolled multi-thread kernels (rys_k_2021 … rys_k_3110). Their generator is not in the
  repository, so `gen_rys_k.py` reproduces their style for any (li, lj, lk, ll).
- **Block shape:** nsq quartets per block (32 or 64, so that a warp holds one `gout_id`) and gs threads per quartet,
  256 threads in all.
- **Structure:**
  - The prologue, primitive loops and bra-pair skip are those of the unrolled kernels.
  - Threads 0–2 each run the TRR and HRR of one Cartesian direction, fully unrolled with constant offsets. The g
    arrays use the generic kernel's in-place layout: g(i, k) at i + k·stride_k, then the HRR to (i, j) and (k, l).
  - The outputs, in lexical Cartesian order with i fastest, are dealt round robin to the gs threads. Each thread
    accumulates its own `gout[]` with constant shared-memory addresses, in a `switch (gout_id)` that never diverges.
  - The K contraction is the generic kernel's (vk_il from dm_jk, vk_ik from dm_jl; when ish ≠ jsh, vk_jl from dm_ik
    and vk_jk from dm_il), unrolled per thread with one atomicAdd per element.
- **Integration:** `exp_prim_screen.py --gen-k CLASS:NSQxGS,...` writes `generated_rys_k.cu`, adds it to the
  gvhf-rys library and makes `RYS_build_k` try `rys_k_generated()` after the unrolled kernels and before the generic
  one.
- **Experiment builds:** `--gen-first` adds run-time switches. `GPU4PYSCF_RYS_GEN_FIRST=1` runs the generated kernels
  before the unrolled ones; `GPU4PYSCF_RYS_GEN_OFF=1` skips them.

### Validation against GPU4PySCF's own kernels
- Generated versions of the six upstream multi-thread classes, run instead of them on the def2-SVP K build
  (`GEN_FIRST=1`), take 1.015 s against 1.014 s. Registers match: 2111 200 against 198–200, 2021 160 against 162.
- K agrees with v1.9.0 to 1.1e−14.

### Which classes fit (ptxas, sm_75)

| outputs per thread | registers, spills | classes |
|---|---|---|
| ≤ 45 | 168–255, none to 112 bytes | (fp\|pp), (fd\|ps), (fp\|ds), (fs\|dp), (dp\|dp), (fd\|ds), (ff\|ps), (fs\|fs), (fp\|fs), (fs\|fp), (dd\|pp), (fs\|dd), (dd\|ds), (ff\|ss), (ds\|dd) |
| 68–75 | 255, 76–164 bytes | (fp\|dp), (fd\|pp), (fs\|fd): still faster than the generic kernel |
| 75 | 255, 416–704 bytes | (fd\|fs), (ff\|ds): left to the generic kernel |
| ≥ 81 | heavy spills | (dp\|dd), (dd\|dp), (fp\|dd) and larger: need another design |

### Results (caffeine, GTX 1650 Super at 1530 MHz)
- **Per class** (Nsight Compute, the def2-TZVP K build at the converged B3LYP density; `gen_kernel_profile.txt`):
  - **Totals:** the 18 classes go from 3.93 to 2.76 s (1.43×), each 1.10–2.00× faster. All K integral kernels go
    from 11.82 to 10.65 s.
  - **Instructions:** warp instructions fall 2.3–4.4×, and FP64 is now 32–44% of them, against 16–18%.
  - **What sets the time on this card:** both kernels are FP64-bound, so each class's time follows its FP64 warp
    instructions divided by the FP64 pipe's utilization.
    - FP64 warp instructions fall 4–43%. They fall 4–5% for (dp|dp) and (dd|pp), which gain 1.10× and 1.14×, and
      35–43% for the classes with two f shells, which gain 1.55–2.00×.
    - Part of the difference is the generic kernel's 3-wide tiles: an f shell's 10 components fill 12 slots.
    - The FP64 pipe is 74–87% busy, against 65–83%.
  - **Other cards:** on cards with fast FP64 the generic kernel's other instructions would weigh more, so the 2.3–4.4×
    fewer instructions should count for more there. That needs the A100/H100 suite.

  | class | generic → generated | warp instructions (G) | FP64 warp instructions (G) |
  |---|---|---|---|
  | (fp\|pp) | 0.426 → 0.340 s (1.25×) | 3.81 → 1.34 | 0.629 → 0.542 |
  | (fp\|dp) | 0.401 → 0.323 s (1.24×) | 3.52 → 1.18 | 0.616 → 0.506 |
  | (fd\|ps) | 0.374 → 0.248 s (1.51×) | 3.15 → 0.96 | 0.550 → 0.400 |
  | (fp\|ds) | 0.374 → 0.246 s (1.52×) | 3.02 → 0.90 | 0.543 → 0.381 |
  | (fs\|dp) | 0.353 → 0.219 s (1.61×) | 2.98 → 0.80 | 0.515 → 0.353 |
  | (dp\|dp) | 0.262 → 0.239 s (1.10×) | 2.35 → 0.96 | 0.390 → 0.375 |
  | (fd\|pp) | 0.225 → 0.173 s (1.30×) | 2.03 → 0.65 | 0.341 → 0.279 |
  | (fd\|ds) | 0.223 → 0.150 s (1.49×) | 1.83 → 0.61 | 0.322 → 0.207 |
  | (ff\|ps) | 0.183 → 0.102 s (1.79×) | 1.41 → 0.41 | 0.245 → 0.151 |
  | (fp\|fs) | 0.177 → 0.114 s (1.55×) | 1.39 → 0.43 | 0.251 → 0.162 |
  | (fs\|fs) | 0.175 → 0.093 s (1.88×) | 1.33 → 0.36 | 0.231 → 0.138 |
  | (dd\|pp) | 0.150 → 0.131 s (1.14×) | 1.39 → 0.53 | 0.220 → 0.210 |
  | (fs\|fp) | 0.149 → 0.091 s (1.64×) | 1.16 → 0.35 | 0.205 → 0.133 |
  | (fs\|fd) | 0.110 → 0.055 s (1.99×) | 0.84 → 0.19 | 0.143 → 0.081 |
  | (fs\|dd) | 0.108 → 0.068 s (1.58×) | 0.90 → 0.28 | 0.156 → 0.105 |
  | (dd\|ds) | 0.095 → 0.078 s (1.22×) | 0.80 → 0.34 | 0.139 → 0.111 |
  | (ff\|ss) | 0.091 → 0.045 s (2.00×) | 0.68 → 0.19 | 0.107 → 0.069 |
  | (ds\|dd) | 0.055 → 0.040 s (1.38×) | 0.45 → 0.18 | 0.075 → 0.059 |
- **K at a fixed density** (`gen_fixed_dm.txt`):
  - def2-TZVP 11.75 → 10.59 s (1.11×). v1.9.0 takes 17.97 s, so parts 1–7 give 1.70×.
  - def2-SVP 1.014 → 0.999 s; its generated classes are (dp|dp), (dd|pp), (dd|ds) and (ds|dd).
  - Max |ΔK| against v1.9.0: 4.0e−14 (TZVP) and 9.9e−15 (SVP).
- **Non-symmetric densities** (hermi=0, as the TDDFT response uses; `gen_fixed_dm.txt`).
  - The unit tests call the K-only path with symmetric densities only.
  - So `jk_at_dm.py --antisym 0.5` adds an antisymmetric matrix of the density's size and sparsity, and K is compared
    with v1.9.0 at def2-TZVP:

  | Coulomb | v1.9.0 | patched | max \|ΔK\| |
  |---|---|---|---|
  | full | 19.17 s | 11.59 s | 3.6e−14 |
  | long range (ω = 0.3) | 21.13 s | 11.36 s | 1.2e−14 |
  | short range (ω = −0.3) | 34.05 s | 19.65 s | 1.8e−14 |
- **Caffeine/def2-TZVP B3LYP SCF** (one-pass off, conv_tol 1e−10; `upstream_tests_gen.txt`): 235.5 → 221.0 s
  (−6%). Against v1.9.0's 321.6 s that is 1.46× for parts 1–7. The energy is the same as in part 6, within 7e−13 Eh of
  v1.9.0, with 15 cycles each.
- **Unit tests**, all passing: `test_scf_jk.py`, `test_int4c2e.py` and `test_diffuse_orbital.py` (24), and the
  RHF, UHF, RKS and UKS files (57, 4 skipped). The derivative, J and J+K kernels are unchanged.
- **Final dispatcher.** After the gate, the hook became `if (!rys_k_unrolled(...) && !rys_k_generated(...))`, the
  same calls in the same order. node1 was rebuilt with it and gave def2-SVP K within 1.2e−14 of v1.9.0 again; the
  non-symmetric checks above ran on that build.

### What stays generic
- **Share:** 22 classes, 2.39 of the 10.65 s of def2-TZVP K integral kernels (22%; `gen_kernel_profile.txt`).
  - (fd|fs) and (ff|ds) take 0.26 s. At 75 outputs per thread they spill 416–704 bytes.
  - The rest have 81 to 1250 outputs per thread at 8 threads per quartet. The largest are (fd|dp) 0.29 s, (fp|fp)
    0.23 s, and (ff|dp), (fp|dd), (fd|fp), (ff|pp) and (fp|fd) at 0.13–0.15 s each.
- **Why the design stops there:** 256 threads per block at 255 registers already fill the register file. With 32
  quartets per block a warp holds one `gout_id`, so that leaves 8 threads per quartet. More threads per quartet would
  mean fewer quartets per block, and then two `gout_id`s would share a warp and the switch would diverge.
  - The generic kernel avoids the divergence because all its threads run the same code, with addresses from index
    arrays. That indexing is exactly what costs it its instructions.
- **Two passes over the outputs** (an estimate, not tried): each pass would recompute the roots, TRR and HRR for
  half of the outputs.
  - For these classes the products dominate the FP64 work. (fd|dp), for example, has 1080 outputs against a g array
    of 72 per direction.
  - Repeating the TRR and HRR would cost about what the generic kernel loses to its tile waste. So two passes would
    do about the same FP64 work as the generic kernel, with 2–4× fewer instructions.
  - On this FP64-bound card that is about even. On cards with fast FP64 it should be a gain, but only the A100/H100
    suite can show that.

### Next
- **Generated derivative kernels:** the energy-derivative kernels (the gradients' `ejk_ip1`, the Hessian's `ip2`)
  multiply each integral at once by a precomputed density product (`dd_cache`) and add it to 12 gradient components
  per thread.
  - They hold no output arrays, so registers do not limit them by class size.
  - On def2-SVP, 61% of the gradient's two-electron time is in multi-thread and generic kernels (part 3).
  - def2-TZVP should weigh more, but it has not been profiled yet; that would be the first step.
- **The J+K one-pass kernels** (`rys_jk_kernel`): the same generator plus the J contraction. They matter only with
  `jk_one_pass`, which is opt-in.
- **Big K classes in two passes** (above): about even here; for cards with fast FP64.
- **Otherwise, as before:** the rest of the Hessian, a J-engine gradient, `jk_one_pass` as the default (the user's
  call), and the A100/H100 test suite.

## GPU4PySCF investigation, part 8: generated gradient kernels (node1), 2026-10-31
The user approved generated derivative kernels for gradients and Hessians, starting with a profile of a def2-TZVP
gradient. This part covers the gradient (`RYS_per_atom_jk_ip1`); the Hessian kernels are not done yet.
- **Commit:** gpu4pyscf `exp/prim-screen` e1626eb. `bench/gpu/exp_prim_screen.py gpu4pyscf` regenerates it from `perf`
  with every default; `--gen-ejk` now defaults to the 64 classes below (`GEN_EJK`), and `--gen-ejk off` leaves them
  out.

### Where the def2-TZVP gradient spends its time (`grad_tzvp_baseline.txt`, `gen_ejk_profile.txt`)
- **Gradient:** the caffeine/def2-TZVP B3LYP gradient takes 86.7 s on gpu4pyscf 7eb2117, 37% of an SCF (221 s).
  - The two-electron part is 81.5 s of it (94%).
  - v1.9.0 takes 83.9 s for that part, so parts 1–7 barely touched it.
- **Kernel families** (Nsight Compute, the two-electron part at the converged density):

  | kernels | time | share |
  |---|---|---|
  | generic `rys_ejk_ip1_kernel` | 64.7 s | 79% |
  | the 7 unrolled multi-thread kernels | 10.3 s | 13% |
  | the 11 unrolled one-thread kernels | 6.6 s | 8% |

- **The generic kernel is FP64-bound:** its FP64 pipe is 86% busy, although FP64 is only 27% of its instructions.

### The change: sums per Cartesian tuple
- **What GPU4PySCF does:** its kernels compute, for every output (ij|kl) of a quartet and every root, twelve
  derivative terms `v_ix += (2 ai g_x[t+1] − ix g_x[t−1]) · Iy Iz dd`, and so on. That is about 42 FP64 operations
  per output.
- **The observation:** each derivative factor depends on one direction's index tuple only, t = (ix, jx, kx, lx) for x.
  Grouping the outputs by tuple, one direction at a time, gives the same sum:

  Σ_t f_x(t) S_x(t), where S_x(t) sums dd · Iy · Iz over the outputs with x tuple t.

  - Each output then costs 2 FP64 operations per direction.
  - Each tuple of a direction costs its 4 derivative factors and 4 FMAs.
- **Three passes per root, one per direction:** in each pass the outputs, ordered by tuple, are cut into runs of equal
  cost, one per thread. A tuple is thus split between at most two threads.
- **Exactness:** the terms are the same, summed in another order.
  - The results differ from v1.9.0 by 2–8e−12 on values up to 31 (1e−13 to 3e−13 relative).
  - That is v1.9.0's own rounding. Its two-electron gradient summed over the atoms, zero in exact arithmetic by
    translational invariance, is 3e−12 to 1.1e−11 on def2-SVP; with the generated kernels it is 5e−12 to 7e−12.

### The generator (`bench/gpu/gen_rys_ejk.py`)
- **Multi-thread kernels** (nsq quartets per block, gs threads per quartet):
  - The prologue, primitive loops and bra-pair skip of GPU4PySCF's multi-thread gradient kernels.
  - The density products of each task in `dd_pool`, as there. A barrier at the top of each task is new: the threads
    now read products they did not fill themselves.
  - Threads 0–2 run the TRR and HRR of one direction each, as `gen_rys_k.recursions` for (li+1, lj, lk+1, ll).
  - The output phase reads shared memory through a `volatile` pointer. Otherwise the compiler keeps every value it
    loaded for a later run in registers: 255 registers and spills, or 0.3–3.7 KB of spills at a 128-register cap.
    With `volatile` there are none at 255 registers.
- **Block shapes:**
  - 32×8 or 64×4 where 32 quartets fit in 64 KB of shared memory, short-range roots included.
  - 16×16 and 8×32 for the larger classes. A warp then holds two or four `gout_id`s.
    - To keep the warp from diverging, its lanes run one instruction stream: each address is selected per lane
      (h = `gout_id` % k), all lanes apply their sums wherever one lane's tuple changes, and padding reads a zero
      density slot.
    - h is read through `asm volatile` once per pass. Otherwise the compiler hoists every selected address out of
      all the loops and spills 9–15 KB.
  - One thread per quartet (128×1) for the smallest classes. The g arrays and density products live in registers
    (local arrays with constant indices), and blocks launch as for the one-thread kernels of part 5.
- **Classes:** 64 in all, with each shape picked from the per-class measurements below. (ff|ff) does not fit at
  8 quartets per block and stays generic, as do classes with g functions.
- **Build time:** the kernels go into four translation units, so the library compiles in parallel (3.5 min on node1
  instead of 8).
- **Integration:** `exp_prim_screen.py --gen-ejk CLASS:NSQxGS,...` writes `generated_ejk_ip1*.cu` and adds them to
  the gvhf-rys library. `RYS_per_atom_jk_ip1` tries `rys_ejk_ip1_generated()` first, then the unrolled kernels, then
  the generic one. `--gen-first` builds read `GPU4PYSCF_RYS_GEN_OFF=1` to skip them.

### Results (caffeine, GTX 1650 Super at 1530 MHz)
- **Per kernel family** (`gen_ejk_profile.txt`; the classes grouped by the kernel they ran in 7eb2117):

  | classes that ran | time | warp instructions | FP64 warp instructions |
  |---|---|---|---|
  | the generic kernel | 64.7 → 17.0 s (3.81×) | 4.16× fewer | 3.97× fewer |
  | the unrolled multi-thread kernels | 10.3 → 5.6 s (1.84×) | 1.20× fewer | 1.90× fewer |
  | the unrolled one-thread kernels | 6.6 → 5.3 s (1.24×) | 1.17× fewer | 1.25× fewer |
  | all | 81.6 → 27.9 s (2.92×) | 3.32× fewer | 2.99× fewer |

  - The FP64 pipe is 80–91% busy in all but the 8×32 classes, so on this card the time follows the FP64
    instructions.
  - The 8×32 classes run at 43–76% FP64 utilization (spills, code size) and gain 2.2–3.1×. The 16×16 ones gain
    3.6–4.3×.
  - On cards with fast FP64, the 3.3× fewer instructions and the lighter memory traffic should matter as well. By
    the code, an output takes about 9 memory accesses per root against about 20. The A100/H100 suite has to show it.
- **Shape experiments** (same density):
  - 64×4 against 32×8: 3–12% faster for six small classes, 5–15% slower for (pp|pp), (fp|ss) and (fd|ss); 0.7% in all.
  - One thread per quartet: 1.05–1.42× over GPU4PySCF's one-thread kernels for its 11 classes. For (fs|ss), (fs|ps)
    and (fp|ss) it is 1.6–2.0× over the multi-thread generated kernels.
- **The two-electron part at a fixed density** (`gen_ejk_fixed_dm.txt`; the 7eb2117 column for def2-SVP is the
  experiment build with the generated kernels switched off):

  | caffeine, factors | v1.9.0 | 7eb2117 | generated | max \|Δ\| against v1.9.0 |
  |---|---|---|---|---|
  | def2-TZVP, B3LYP's J + 0.2 K | 83.9 s | 81.5 s | 27.7 s (2.94×) | 6.2e−12 (values up to 28) |
  | def2-TZVP, short-range K (ω = −0.3) | 157.2 s | 152.4 s | 50.2 s (3.04×) | 1.2e−13 |
  | def2-SVP, B3LYP's factors | – | 4.42 s | 2.59 s (1.70×) | 2.5e−12 |
  | def2-SVP, short-range K | – | 8.17 s | 4.68 s (1.75×) | 5.1e−14 |
- **Whole gradients** (`upstream_tests_ejk.txt`, `gen_ejk_grad_e2e.jsonl`), the same SCF cycles each:

  | caffeine | gradient | two-electron part | max \|Δg\| |
  |---|---|---|---|
  | def2-SVP B3LYP | 7.05 → 4.34 s (1.62× against v1.9.0) | 5.32 → 2.60 s | 2.6e−12 Eh/bohr |
  | def2-SVP PBE | 6.84 → 4.24 s (1.61×) | 5.10 → 2.50 s | 3.8e−12 |
  | def2-SVP ωB97X | 16.93 → 8.96 s (1.89×) | 15.21 → 7.23 s | 2.4e−12 |
  | def2-TZVP B3LYP | 86.7 → 33.0 s (2.63× against 7eb2117) | 81.5 → 27.7 s | 8.7e−12 against 7eb2117 |

  - The def2-TZVP gradient now costs 15% of its SCF (221 s), against 39% before.
- **Unit tests**, all passing: the RHF, RKS, UHF and UKS gradient tests (40), the TDDFT gradient tests for all four
  (25), and the TDDFT ground-to-excited NAC tests (9).

### Next
- **The Hessian's energy second derivatives** (`ejk_ip2` type12 and type3; 50.7 s of a caffeine/def2-SVP Hessian,
  part 6).
  - Their diagonal terms (xx, yy, zz) sum per tuple as in the gradient.
  - The mixed terms (xy, xz, ...) multiply derivative factors of two directions, so grouping by one tuple saves less.
  - GPU4PySCF unrolls them only up to (pp|pp); everything with d functions runs the generic kernels.
- **TDDFT gradients:** their multi-density kernels (`RYS_per_atom_jk_ip1_multidm`, `_sum`) are generic only.
- **Otherwise, as before:** the rest of the Hessian, a J-engine gradient, `jk_one_pass` as the default (the user's
  call), and the A100/H100 test suite.

## GPU4PySCF investigation, part 9: where a Hessian and a TDDFT gradient spend their time; one-pass J+K in the Hessian CPHF (node1), 2026-11-01
After part 8 the user chose to re-profile before writing more kernels. They then approved using the one-pass J+K
kernels inside the Hessian's CPHF, the path they had kept as their call for the SCF (`jk_one_pass`).

### Stage profile (`bench/gpu/stage_times.py`, `hess_tdgrad_stages.txt`; caffeine def2-SVP B3LYP, e1626eb)
- **Method:** synchronizing timers around the stages. Times are inclusive (the CPHF contains its J/K and XC
  response); within a group only the outermost call counts.
- **Hessian, 290 s:**

  | stage | time |
  |---|---|
  | CPHF (`solve_mo1`), 7 iterations | 170 s |
  | of it: J-engine J for 72 densities | 75 s |
  | of it: XC response (`nr_rks_fxc_mo`) | 71 s |
  | of it: K for 72 densities | 23 s |
  | two-electron second derivatives (`_partial_ejk_ip2`) | 51 s |
  | XC first derivatives of V and XC second derivatives | 29 + 27 s |
  | J/K derivative matrices (`_get_jk_ip1`) | 11 s |
  | ground-state XC kernel, rebuilt per CPHF iteration | 0.9 s |

- **TDA gradient of state 1 (of 5), 58 s:**
  - The Z-vector CPHF takes 35 s: J/K 24 s and XC response 14 s.
  - Then the XC kernel contractions (10 s) and the two-electron derivatives (the summed multi-density kernels, 9 s).
  - The full-TDDFT gradient stopped in the excited-state solver: out of memory on the 4 GB card.

### Why J cost three times K in the Hessian (`multi_dm_jk.py`)
- **J-engine:** its loop over blocks of 8 densities (`dm_offset` in `unrolled_md_j_4dm.cu`, `DM_BLOCK` in
  `md_contract_j.cu`) encloses the whole integral evaluation, Boys functions and Hermite recursions included. For
  the CPHF's 3 × natm = 72 densities it evaluates every integral 9 times.
- **Rys J+K kernels:** they evaluate each integral once and contract it with all densities.
- **Timings at the converged density** (times (1 + X) per density):

  | densities | J-engine J | K | one-pass J+K | J + K apart |
  |---|---|---|---|---|
  | 1 | 0.78 s | 1.00 s | 1.05 s | 1.78 s |
  | 8 | 1.73 s | – | – | – |
  | 72 | 15.6 s | 4.5 s | 7.0 s | 20.1 s |

  - The one-pass J agrees with the J-engine to 4.7e−12 (values up to 44).
  - The Rys J-only path (`jk._VHFOpt.get_j`) is slower for one density (2.9 s) and failed with an illegal memory
    access for 8 and 72, so pure functionals keep the J-engine.

### Change (gpu4pyscf `perf` 3dfd27d, merged into `exp/prim-screen` 7089dfb)
- **`hessian.rhf._get_jk_mo` and `hessian.uhf._get_jk_mo`:** for full-range Coulomb with both J and K, J and K now
  come from `_VHFOpt.get_jk` in one pass. UHF takes J of each spin density and sums the two.
- **Switch:** `hessian_rhf_jk_mo_one_pass = False` in the config restores the J-engine.
- **Unchanged:** range-separated K and J alone keep their paths.
- **Memory:** the CPHF's block size already counts the AO matrices of the densities, J and K together, for RHF and
  for UHF.

### Results (`hess_onepass.txt`)
- **Time:** the caffeine def2-SVP B3LYP Hessian goes from 290 to 227 s (1.28×; 306 s in v1.9.0, so 1.35× there). Its
  CPHF J/K goes from 98 to 35 s.
- **Accuracy:** the Hessian agrees with v1.9.0 to 1.9e−11 (values up to 1.0).
- **Tests:** the RHF, RKS, UHF and UKS Hessian tests (37) and `test_large_exponent.py` with
  `test_level_shift_hessian.py` (11, 1 skipped) pass.
- **Where the Hessian stands now (227 s):** CPHF XC response 71 s, XC derivative terms 56 s, two-electron second
  derivatives 51 s, CPHF J/K 35 s, J/K derivative matrices 11 s.

### The CPHF's XC response (`fxc_mo_parts.py`, 72 densities on the 102,400-point CPHF grid, 14.2 s per call)
- **Split:** the AO integration takes 55%: one nao × nao GEMM per density and grid block. The response densities
  (`eval_rho4`) take 45%: one GEMM per density with nocc = 51 columns. AO values and the fxc contraction are below
  1%.
- **Possible exact restructurings, not done:**
  - Integrate in the MO basis: V_mo = Φᵀ W Φ_occ plus the GGA transpose term. That needs nmo × nocc × 2 instead of
    nao² per density and point, about 2× fewer FP64 operations (caffeine: 25k against 61k).
  - Do all densities in a few wide GEMMs per grid block, for both parts.

### Next
- The CPHF's XC response (above): about 30 s of the Hessian by estimate, and it applies to every hybrid or GGA Hessian.
- Otherwise: the XC derivative terms (56 s), the Hessian's second-derivative kernels (51 s), the TDDFT-gradient
  kernels (9 s of 58 s), and the A100/H100 suite.

## GPU4PySCF investigation, part 10: the Hessian CPHF's XC response in the occupied-MO basis (node1), 2026-11-01
The user approved reworking the CPHF's XC response (part 9: 71 of the Hessian's 227 s).

### Where the time went (`fxc_mo_parts.py`, `hess_fxc_mo.txt`)
- **Inputs:** one call of `hessian.rks.nr_rks_fxc_mo` for 72 densities on the 102,400-point CPHF grid, caffeine def2-SVP.
- **Split:** in the AO integration, each density builds the full AO matrix V of every grid block. That is a GEMM of
  nao_sub × nao_sub, transformed to C^T V C_occ only at the end. The AO integration takes 55% (B3LYP), 80% (SVWN)
  and 82% (r2SCAN). The response densities (`eval_rho4`, one GEMM of nao_sub × nocc per density) take the rest.
- **The response densities are already at their minimum FP64 work:** χ_i = aoᵀ mo1_i is needed for every component.
  On this card they also run at about 65% of the FP64 peak, so batching them would gain little here.

### Change (gpu4pyscf `perf` 1213746, merged into `exp/prim-screen` 5108750)
- **The idea:** each grid block adds its part of V C_occ directly, with the occupied orbitals on the grid
  (ψ = aoᵀ C_occ, with gradients). The terms are:

  | functional | V C_occ per grid block |
  |---|---|
  | LDA | ao (w ψ)ᵀ |
  | GGA (V = A + Aᵀ) | ao₀ Xᵀ + aow ψ₀ᵀ, with X = Σ_k w_k ψ_k |
  | meta-GGA | the GGA terms plus Σ_k ao_k (w_τ ψ_k)ᵀ |

  - That is a GEMM of nao_sub × nocc per density instead of nao_sub × nao_sub, two for GGA and five for meta-GGA.
  - The halving of w₀ (and w_τ) is unchanged.
- **Batching:** the densities go through cuBLAS in batches (about 256 MB of intermediates), in the layouts it takes
  directly. Through cuTENSOR, the (density, AO, occupied) output layout made one GEMM 1.5× slower.
- **Fallback:** blocks where GEMMs per density × nocc ≥ GEMMs × nao_sub keep the old integration. That happens in
  small bases and in sparse blocks of large molecules, where the old path is cheaper. The result is added through
  V C_occ at the end.
- **Exactness:** the same sums, in another order. The results agree with the old algorithm to 1e−16 in every case,
  and bit for bit where every block falls back (caffeine STO-3G, GGA).
- **Not covered:** the UKS Hessian uses the general `numint.nr_uks_fxc`, which TDDFT shares, and it is unchanged.

### Results (caffeine, GTX 1650 Super)
- **One call for 72 densities:**

  | basis | B3LYP | SVWN | r2SCAN |
  |---|---|---|---|
  | def2-SVP (nao 246) | 14.2 → 10.3 s (1.37×) | 9.4 → 3.4 s (2.76×) | 36.7 → 14.8 s (2.49×) |
  | 6-31G (nao 146) | 1.12× | 2.08× | 1.84× |
  | STO-3G (nao 80) | 1.00× (all blocks fall back) | 1.69× | 1.48× |

- **Hessians:**

  | caffeine def2-SVP Hessian | v1.9.0 | before | now | max \|ΔH\| against v1.9.0 |
  |---|---|---|---|---|
  | B3LYP | 306 s | 227 s (part 9) | 208 s | 2.0e−11 |
  | r2SCAN | 450 s | – | 339 s (1.33×) | 1.2e−11 |

  - The B3LYP CPHF's XC response went from 71 to 52 s.
  - Both Hessians kept their SCF cycles (15 and 16).
  - r2SCAN has no exact exchange, so its CPHF J still goes through the J-engine's 9 passes per 72 densities.
- **Tests:** the RHF, RKS, UHF and UKS Hessian tests pass (37; the RKS file covers LDA, PBE, B3LYP, M06, ωB97 and HF),
  as do `test_large_exponent.py` and `test_level_shift_hessian.py` (11, 1 skipped).
- **After the gate:** the NLC check moved before the loop and the GEMM counts were renamed. The A/Bs and the RKS
  Hessian tests were run again on that code.
- **Where the B3LYP Hessian stands (208 s):**

  | stage | time |
  |---|---|
  | CPHF XC response | 52 s |
  | two-electron second derivatives | 51 s |
  | CPHF J/K | 35 s |
  | XC derivative terms | 29 + 27 s |
  | J/K derivative matrices | 11 s |

### Next
- **J for many densities without K** (pure functionals such as r2SCAN or PBE): the J-engine re-evaluates its integrals
  per block of 8 densities. The fix would be a J-engine kernel change (integrals once, contraction per density), or a
  working Rys J-only path.
- **The XC derivative terms** (56 s, not profiled inside), **the second-derivative kernels** (51 s), **the
  TDDFT-gradient kernels**, and **the A100/H100 suite**.

## GPU4PySCF investigation, part 11 (profile only): the Hessian's XC derivative terms (node1), 2026-11-01
The user approved profiling the XC derivative terms (56 of the B3LYP Hessian's 208 s). Nothing was changed.

### Method (`hess_xc_parts.py`, `hess_xc_profile.txt`)
- **Calls:** `_get_vxc_diag` and `_get_vxc_deriv2` (the two halves of `_get_exc_deriv2`) and `_get_vxc_deriv1`
  (`make_h1`), each run once at the converged caffeine def2-SVP B3LYP SCF, on 294,912 grid points in 72 blocks.
- **Timers:** synchronizing, around every helper they call; `contract` is grouped by its subscripts.

### Where the time goes
| function | time | largest parts |
|---|---|---|
| `_get_vxc_deriv1` | 30.2 s | per-atom matrix elements `_d1_dot_` 18.5 s; AO transform to the original basis 2.1 s; `_gga_grad_sum_` 2.0 s; fxc · ∂ρ/∂R per atom 1.8 s; `_scale_ao` 1.7 s |
| `_get_vxc_deriv2` | 25.5 s | `contract('yjg,xjg->xyj')` 11.8 s; `_d1d2_dot_` 3.3 s; `_make_dR_dao_w` 2.2 s; AO transform 2.1 s; dm0 · AO 1.3 s |
| `_get_vxc_diag` | 3.6 s | two GEMM patterns, 1.7 and 1.1 s |

### Findings
- **`contract('yjg,xjg->xyj')` is pathologically slow** (in the GGA, LDA and meta-GGA paths of `_get_vxc_deriv2`, and in
  the UKS Hessian for both spins, with `'xjg,jg->xj'` next to it).
  - It computes nine dot products over the grid for each AO, inside the loop over atoms. That is 31 GFLOP in 1,728
    calls, at 2.6 GFLOP/s: through cuTENSOR, the AO index sits in both inputs and the output.
  - Timings for (3, 246, 4096) inputs (`xyj_bench.py`), with the 48 MB they move taking 0.25 ms at 192 GB/s:

    | method | time per call |
    |---|---|
    | cuTENSOR (now) | 9.6 ms |
    | nine products with `.sum(axis=-1)` | 1.8 ms |
    | batched `cupy.matmul` | 72 ms |
    | fused RawKernel, one thread block per AO | 0.28 ms |

  - All agree to 2e−15 relative. `cupy_helper.py` already compiles RawKernels.
- **`_get_vxc_deriv1`'s per-atom GEMMs** run at a normal 70 GFLOP/s, but on all nao AOs for every atom. Each block's AOs
  are transformed to the original basis, so its screening mask is lost and the atom slices stay contiguous.
  - Coverage per block (`atom_cover.py`):

    | molecule | atoms with AOs in a block | screened AOs |
    |---|---|---|
    | caffeine def2-SVP | 99% | 68% |
    | n-C20H42 def2-SVP | 53% | 35% |

  - Working on the screened AOs in the sorted basis would cut those GEMMs 1.5× for caffeine. Skipping atoms without AOs
    in the block (their ∂ρ/∂R is exactly zero) adds little for caffeine, but for the alkane the two together cut the
    FP64 work about 5×.
- **Redundancy:** `_get_vxc_deriv1` and `_get_vxc_deriv2` each recompute ρ, fxc, the AO transform and dm0 · AO on the
  same grid, about 4 s each.

### Options (exact; not started)
1. A fused kernel for the per-AO dot products: about 12 s of the B3LYP Hessian (6%), RKS and UKS. A small change.
2. `_get_vxc_deriv1` on the screened AOs, skipping atoms without AOs in the block: 1.5× on 18.5 s for caffeine, about 5×
   for larger molecules. A larger refactor (per-atom AO lists in the sorted basis).
3. One grid pass for both derivative terms: about 4 s. A larger refactor across `partial_hess_elec` and `make_h1`.

## GPU4PySCF investigation, part 12: the per-AO dot products of the Hessian's XC second derivatives in a fused kernel (node1), 2026-11-01
The user approved options 1 and then 2 of part 11; this is option 1.

### Change (gpu4pyscf `perf` 1bb59c8, merged into `exp/prim-screen` ffc0018)
- **`cupy_helper.dot_rows(a, b, out=None, beta=0.)`** computes out[x,y,j] = beta·out[x,y,j] + Σ_g a[x,j,g] b[y,j,g],
  i.e. `contract('xjg,yjg->xyj')`. With a 2-D b[j,g] it gives out[x,j].
  - **Kernel:** one 256-thread block per row j. Each thread sums the na·nb products over a stride of g, then a warp
    shuffle and shared memory reduce the 8 warps. One thread writes each output; beta = 0 overwrites.
  - **Caching:** a RawKernel is compiled per (na, nb) and cached in `_kernel_registery`, like the other helpers there.
  - **Requirements:** FP64, a contiguous last axis in a and b, and a contiguous j in out (all asserted).
- **Where it replaces cuTENSOR:** `_get_vxc_deriv2`, every per-atom `contract('yjg,xjg->xyj')`, `'xjg,jg->xj'` and
  `'jg,xjg->xj'`. That is 14 call sites in `hessian/rks.py` and 28 in `hessian/uks.py` (LDA, GGA, meta-GGA, both spins).
- **Exactness:** the same sums in another order.

### Results (caffeine def2-SVP, GTX 1650 Super; `hess_dot_rows.txt`)
- **`_get_vxc_deriv2` at identical orbitals against v1.9.0** (`vxc_deriv_check.py`, which was `vxc_deriv2_check.py`
  then; the orbitals are saved once and loaded by both trees):

  | | SVWN | B3LYP | r2SCAN |
  |---|---|---|---|
  | RKS | 18.4 → 7.0 s (2.61×) | 23.9 → 12.6 s (1.90×) | 37.3 → 25.9 s (1.44×) |
  | UKS (cation) | 36.6 → 13.9 s (2.63×) | 49.8 → 27.1 s (1.84×) | 77.9 → 54.8 s (1.42×) |

  - All agree to 3.4e−13 or better, with values up to 2e2.
- **Hessians** (with the `exp/prim-screen` kernels):

  | caffeine def2-SVP Hessian | v1.9.0 | before (part 10) | now | max \|ΔH\| against v1.9.0 |
  |---|---|---|---|---|
  | B3LYP | 306 s | 208 s | 197 s | 1.9e−11 |
  | r2SCAN | 450 s | 339 s | 327 s | 8.7e−12 |

  - The SCF cycle counts are unchanged (15 and 16).
  - `_get_exc_deriv2` went from 27.4 to 16.1 s.
- **Tests:** the RHF, RKS, UHF and UKS Hessian tests pass (37), as do `test_large_exponent.py` and
  `test_level_shift_hessian.py` (11, 1 skipped).
- **Where the B3LYP Hessian stands (197 s; `hess_dot_rows_stages.jsonl`):**

  | stage | time |
  |---|---|
  | CPHF (`solve_mo1`) | 89 s, of which XC response 52 s and J/K 35 s |
  | two-electron second derivatives | 51 s |
  | XC first derivatives of V (`_get_vxc_deriv1`) | 29 s |
  | XC second derivatives (`_get_exc_deriv2`) | 16 s |
  | J/K derivative matrices | 11 s |

## GPU4PySCF investigation, part 13: the Hessian's XC first derivatives on each grid block's own AOs (node1), 2026-11-01
Option 2 of part 11, approved together with option 1 (part 12).

### Change (gpu4pyscf `perf` 3c9ad0f, merged into `exp/prim-screen` 1b941ed)
- **The waste:** `_get_vxc_deriv1` (RKS and UKS) moved each grid block's AO values to all nao original AOs with
  `contract('nip,ij->njp', ao, coeff[mask])`. That is a GEMM with a permutation matrix, and it fills the AOs that are not
  on the block with zeros. The per-atom GEMMs (nao × nocc, three directions, two terms) then ran on all nao AOs, for every
  atom.
- **The block's own AOs:** the sorted AOs are a permutation of the original ones (`opt.coeff` is `eye(nao)[_ao_idx]`).
  - `_block_ao_subset` gathers the block's AO values in ascending original order with `cupy.take`. That is bit for bit what
    the GEMM gives.
  - It maps each atom's AO range into the subset with `searchsorted`, so the ranges stay contiguous and `_make_dR_rho1`'s
    slices still work.
  - The orbitals, `dm0` and the AO-pair term `v_ip` are taken on the subset (`mocc[idx]`, `take_last2d`, `add_sparse`).
    Each atom's (3, nao_sub, nocc) block is added at the subset's rows.
- **Skipping:** an atom without AOs on the block has dR_rho1 = 0 there, so all its terms are exactly zero, and it is
  skipped. Blocks with no AOs at all are skipped too.
- **Smaller changes in the same loop:**
  - fxc · dR_rho1 goes through `_contract_rho1_fxc`, as `_get_vxc_deriv2` already does, instead of cuTENSOR (1.05 →
    0.08 ms per atom and block). UKS does both spins in one call; this relies on fxc being symmetric.
  - Each atom's two GEMMs take the three directions in one call each (`_d1_dot_pair`).
  - The meta-GGA τ term has two equal halves, (ao_j w) mo_jᵀ and ao_j (mo_j w)ᵀ. It is now computed once with twice the
    weight, which halves the τ GEMMs.
- **Exactness:** the same sums, apart from terms that are exactly zero, in another order.
- **New tools:**
  - `vxc_deriv_check.py --func deriv1 [--mol c20h42]`.
  - `hess_parts.py --uks [--charge --spin]`.
  - `d1_gemm_shapes.py`, which times the per-atom GEMMs one atom at a time and batched over atoms.

### Results (GTX 1650 Super; `hess_deriv1.txt`)
- **`_get_vxc_deriv1` at identical orbitals against v1.9.0:**

  | | SVWN | B3LYP | r2SCAN |
  |---|---|---|---|
  | caffeine RKS | 22.6 → 14.2 s (1.59×) | 28.8 → 16.1 s (1.79×) | 89.0 → 32.8 s (2.71×) |
  | caffeine⁺ UKS | 35.3 → 28.3 s (1.24×) | 46.8 → 32.2 s (1.45×) | 139 → 66 s (2.11×) |
  | n-C20H42 RKS | – | 423 → 71 s (5.98×) | – |
  | n-C20H42⁺ UKS | – | 655 → 141 s (4.66×) | – |

  - All agree to 2.4e−14 or better, with values up to 2.6.
  - The alkane gains the most: its blocks hold 35% of the AOs and 53% of the atoms (part 11).
  - The RKS gains are larger because v1.9.0's RKS path was the slower one. Its UKS SVWN run takes only 1.56× its RKS
    run, with twice the orbitals; here the ratio is 2.0×. The likely cause, not profiled, is the RKS path's cuTENSOR
    call with a transposed output and beta = 1.
- **Hessians** (caffeine def2-SVP, with the `exp/prim-screen` kernels):

  | Hessian | v1.9.0 | before (part 12) | now | max \|ΔH\| against v1.9.0 |
  |---|---|---|---|---|
  | B3LYP | 306 s | 197 s | 184 s | 1.6e−11 |
  | r2SCAN | 450 s | 327 s | 272 s | 1.1e−11 |

  - The SCF cycle counts are unchanged (15 and 16).
- **UKS Hessians end to end** (benzene def2-SVP, both trees):
  - **Neutral benzene with UKS (spin 0)** agrees with v1.9.0 to 3.7e−12 (SVWN), 1.3e−12 (B3LYP) and 3.5e−12 (r2SCAN),
    with the same cycle counts. The times go 40.3 → 33.9, 62.5 → 44.4 and 85.4 → 75.6 s.
  - **The benzene cation is no test:**
    - Its SVWN SCF does not converge in either tree (50 cycles).
    - Its B3LYP and r2SCAN Hessians differ from v1.9.0 by 7.4e−10 and 3.5e−7. v1.9.0 differs from itself on a second
      run by 1.3e−10 and 1.3e−7.
    - This Jahn–Teller system amplifies the GPU atomics' noise. The differences between trees are of that size.
- **Tests:** the RHF, RKS, UHF and UKS Hessian tests pass (37), as do `test_large_exponent.py` and
  `test_level_shift_hessian.py` (11, 1 skipped).
- **Where `_get_vxc_deriv1` stands** (caffeine B3LYP, 17.2 s with synchronizing timers):

  | part | time |
  |---|---|
  | the per-atom GEMM pairs | 11.3 s (65%) |
  | `_scale_ao` | 1.3 s |
  | `v_ip` (`_gga_grad_sum_`) | 1.2 s |
  | `_make_dR_rho1` | 1.1 s |
  | dm0 · AO | 0.7 s |

  - For r2SCAN (35 s), the τ GEMMs add about 13 s.
- **Batching the per-atom GEMMs over atoms** (`d1_gemm_shapes.py`, one mean-sized block):

  | molecule | one atom at a time | batched over atoms |
  |---|---|---|
  | caffeine | 62 GFLOP/s | 94 GFLOP/s (1.51×) |
  | n-C20H42 | 71 GFLOP/s | 87 GFLOP/s (1.23×) |

  - The card's FP64 peak at 1530 MHz is 122 GFLOP/s.
  - Each atom's GEMMs are skinny (3·168 × 51 and 168 × 153 outputs, K = 4096), so they cover few output tiles. On GPUs with
    many more SMs than this card's 20, one GEMM per atom should leave more of the GPU idle; that is unmeasured.
- **Where the B3LYP Hessian stands (184 s; `hess_deriv1_stages.jsonl`):**

  | stage | time |
  |---|---|
  | CPHF (`solve_mo1`) | 89 s, of which XC response 52 s and J/K 35 s |
  | two-electron second derivatives | 51 s |
  | XC first derivatives of V | 16 s |
  | XC second derivatives | 16 s |
  | J/K derivative matrices | 11 s |

### Options (exact; not started)
1. **`_get_vxc_deriv2` on each block's own AOs, skipping atoms without AOs** (part 13's change in the second-derivative
   term, RKS and UKS).
   - What shrinks: its AO transform (2.1 s), the AO-pair GEMMs `_d1d2_dot_` over all nao² (3.3 s for B3LYP, 13.1 s for
     r2SCAN) and dm0 · AO (1.3 s).
   - Gain: about 4.6 of 14.0 s for caffeine B3LYP and 10 of 28.5 s for r2SCAN.
   - For larger molecules the per-atom loop also shrinks by the share of atoms absent from each block (47% for n-C20H42).
2. **Batch `_get_vxc_deriv1`'s per-atom GEMMs over atoms,** in chunks sized from free memory.
   - On this card: 1.5× (caffeine) and 1.2× (n-C20H42) on those GEMMs, about 4 s of B3LYP's 17 s, plus the meta-GGA τ
     GEMMs.
   - Probably more on GPUs with many SMs; that needs the A100/H100 suite.
3. **One grid pass for both derivative terms:** about 4 s (part 11).

## GPU4PySCF investigation, part 14: the Hessian's XC second derivatives on each grid block's own AOs, the atoms' terms in one GEMM (node1), 2026-11-01
Option 1 of part 13, approved by the user. Change A is that option. Change B, a separate commit, goes further in the
same function: it replaces the per-atom loop that remained after A. Change C fixes a memory side effect of part 13 that
B's first version brought to light.

### Change A (gpu4pyscf `perf` 21bc83a, merged into `exp/prim-screen` 4469f87)
- **Part 13's change in `_get_vxc_deriv2`** (RKS and UKS). Each grid block gathers its own AOs in the original order
  (`_block_ao_subset`) instead of a GEMM with the permutation matrix `opt.coeff`.
- **The AO-pair term `ipip`** was nine GEMMs of nao × nao per block (36 for meta-GGAs). It is now one GEMM of
  3·nao_sub × 3·nao_sub (`_d1d2_dot_gemm`), plus three for the meta-GGA τ part, added at the block's AOs
  (`_add_d1d2_`, through `add_sparse`).
- **dm0 · AO** was computed twice per block: for all nao rows in the original basis (for dR_rho1) and on the mask in
  the sorted basis (for the matrix elements). It is now computed once, on the block's AOs.
- **Skipping:** atoms without AOs on the block are skipped (their dR_rho1 is zero there), and the results are
  accumulated in the original basis, so the final unsort goes away.
- **UKS:** fxc · dR_rho1 goes through `_contract_rho1_fxc` instead of cuTENSOR's `'xbyg,sxg->bsyg'` (as part 13 did in
  `_get_vxc_deriv1`).

### Change B (gpu4pyscf `perf` d318e8a, merged into `exp/prim-screen` 581c671)
- **What remained after A:** a loop over the atoms of each block. Per atom it built dR_rho1 (21 row contractions plus
  their adds for GGA), contracted it with fxc, and formed the atom's terms in vmat_dm with three `_make_dR_dao_w`,
  three `_scale_ao` and four `dot_rows` passes over the block's AO values (13 `dot_rows` for meta-GGAs). All of these
  are bound by memory bandwidth, and their number grows with the atoms per block.
- **The identity:** both halves are made of the same per-AO products. Let t[x,j,c,g] be AO j's terms of dR_rho1
  (direction x, density component c, grid point g):

  | component | t[x,j,c] |
  |---|---|
  | ρ | 2 ∂_xφ_j D0_j |
  | ∇_c ρ | 2 (∂_x∂_cφ_j D0_j + ∂_xφ_j D_c,j) |
  | τ | Σ_c ∂_x∂_cφ_j D_c,j |

  with D_c,j = Σ_i ∂̃_cφ_i dm0[i,j]. Then dR_rho1 of atom A is Σ_{j on A} t[:,j], and the atom's terms in vmat_dm are
  v[A,i,x,j] = ½ Σ_{c,g} (fxc · dR_rho1_A)[i,c,g] t[x,j,c,g], for LDA, GGA and meta-GGA alike. The one factor ½
  combines the old code's ½ on the ρ and τ components with the 2 of t's ∇ρ terms.
- **One GEMM per block:** for all atoms with AOs on a block, the terms are one GEMM of (3·natm_blk) × (3·nao_sub)
  with K = ncomp × ngrids. t takes one kernel (`_dR_rho1_terms`), the atoms' sums another (`_atom_sums`), and the fxc
  contraction a third (`_contract_rho1_fxc_rows`).
- **Memory:** t is built for grid sub-blocks of 4096/ncomp points, so it never exceeds three (nao_sub, 4096) arrays
  and fits in the block's `aow` buffer. The fxc kernel has no temporaries (`_contract_rho1_fxc` makes
  (rows, nv, nv, ngrids) ones). The UKS path, which allocated its arrays per block, uses fixed buffers like the RKS
  path.
  - A first version built t for the whole block and allocated it per block. It was as fast, but CuPy's memory pool
    peaked at 2.7–3.2× v1.9.0's (859 against 319 MB for caffeine B3LYP; 2056 against 646 MB for the UKS alkane):
    t's size changes with each block's AO count, so the freed blocks did not fit the next one.
- **Exactness:** the same sums, in another order.
- **Prototype** (`d2_atoms_gemm.py`, random inputs shaped like a caffeine block): the GEMM form agrees with the
  per-atom form to 2e−15 relative. Per block it takes 22 ms (GGA) and 28 ms (meta-GGA), the GEMM 90% of that, at
  60 GFLOP/s: the M dimension is only 3 × 24 atoms. Other GEMM orientations or K splits change it by less than 10%
  (`d2_gemm_orient.py`).

### Results (GTX 1650 Super; `hess_deriv2.txt`)
- **`_get_vxc_deriv2` at identical orbitals** (`vxc_deriv_check.py`). v1.9.0 ran interleaved with the first version of
  B; the B column is the final version, run right after it (0–5% faster than the first). Part 12 and A are from
  their own runs:

  | | v1.9.0 | part 12 | A | B |
  |---|---|---|---|---|
  | caffeine RKS SVWN | 18.4 s | 7.0 s | 4.0 s | 2.45 s (7.5×) |
  | caffeine RKS B3LYP | 23.9 s | 12.6 s | 7.4 s | 4.56 s (5.2×) |
  | caffeine RKS r2SCAN | 37.3 s | 25.9 s | 15.9 s | 10.1 s (3.7×) |
  | caffeine⁺ UKS SVWN | 36.6 s | 13.9 s | 8.5 s | 4.84 s (7.6×) |
  | caffeine⁺ UKS B3LYP | 49.9 s | 27.1 s | 15.6 s | 9.03 s (5.5×) |
  | caffeine⁺ UKS r2SCAN | 77.9 s | 54.8 s | 34.8 s | 20.1 s (3.9×) |
  | n-C20H42 RKS B3LYP | 160 s | – | – | 11.6 s (13.8×) |
  | n-C20H42⁺ UKS B3LYP | 331 s | – | – | 22.7 s (14.6×) |

  - The final outputs agree with v1.9.0 to 5.4e−13 or better, compared directly (values up to 2.2e2; the UKS alkane
    through the first version of B, 1.1e−13 + 3.6e−14). A agrees with part 12 to 5.4e−13, B with A to 2.6e−13.
  - The alkane gains the most: its blocks hold 35% of its AOs and 53% of its atoms (part 11).
- **Memory** (`deriv_mem.py`: the peak in use is tracked at every allocation of CuPy's pool; the pool also holds the
  freed blocks it caches):

  | `_get_vxc_deriv2` | peak in use, v1.9.0 → B | pool, v1.9.0 → B |
  |---|---|---|
  | caffeine RKS SVWN / B3LYP / r2SCAN | 150 / 269 / 294 → 117 / 234 / 262 MB | 185 / 301 / 325 → 148 / 264 / 288 MB |
  | caffeine⁺ UKS SVWN / B3LYP / r2SCAN | 241 / 364 / 418 → 155 / 302 / 307 MB | 421 / 667 / 611 → 188 / 329 / 346 MB |
  | n-C20H42 RKS / UKS B3LYP | 455 / 561 → 385 / 539 MB | 507 / 852 → 442 / 573 MB |

  - The first version of B had the same timings but pool peaks of 2.7–3.2× v1.9.0's (see Change B).
- **Hessians** (caffeine def2-SVP, with the `exp/prim-screen` kernels):

  | Hessian | v1.9.0 | before (part 13) | now | max \|ΔH\| against v1.9.0 |
  |---|---|---|---|---|
  | B3LYP | 306 s | 184 s | 177 s | 2.1e−11 |
  | r2SCAN | 450 s | 272 s | 256 s | 7.4e−12 |

  - The SCF cycle counts are unchanged (15 and 16). `_get_exc_deriv2` went from 16.1 to 8.1 s (B3LYP).
  - Neutral benzene with UKS (spin 0) agrees with v1.9.0 to 2.9e−12 (SVWN), 2.4e−12 (B3LYP) and 5.4e−12 (r2SCAN),
    with the same cycle counts. The times go 40.3 → 32.6, 62.5 → 41.7 and 85.4 → 71.3 s.
- **Tests:** the RHF, RKS, UHF and UKS Hessian tests pass (37), as do `test_large_exponent.py` and
  `test_level_shift_hessian.py` (11, 1 skipped), after each of A, B and C.
- **Where `_get_vxc_deriv2` stands** (`hess_xc_parts.py`, synchronizing timers):

  | part | B3LYP (4.7 s) | r2SCAN (10.3 s) |
  |---|---|---|
  | AO-pair GEMMs `_d1d2_dot_gemm` (3·nao_sub square, K = 4096) | 1.66 s | 6.63 s (with the three τ GEMMs) |
  | the atoms' terms `_dR_rho1_vmat` | 1.70 s (GEMM 1.56 s) | 2.13 s (GEMM 1.95 s) |
  | dm0 · AO | 0.70 s | 0.70 s |
  | ρ, fxc, AO values | 0.48 s | 0.55 s |

  - Taking every block at the mean of 167 AOs, the AO-pair GEMMs run at about 90 GFLOP/s (the card's FP64 peak at
    1530 MHz is 122) and the atoms' GEMM at about 55: its M dimension is 3 × the atoms of a block.
  - The meta-GGA τ part of the AO-pair term is symmetric, so cuBLAS's `dsyrkx` (one triangle) would halve its three
    GEMMs, about 2.5 s for r2SCAN. CuPy does not wrap it.
- **Where the B3LYP Hessian stands (177 s; `hess_deriv2_stages.jsonl`):**

  | stage | time |
  |---|---|
  | CPHF (`solve_mo1`) | 89 s, of which XC response 52 s and J/K 35 s |
  | two-electron second derivatives | 51 s |
  | XC first derivatives of V | 16 s |
  | J/K derivative matrices | 11 s |
  | XC second derivatives | 8 s |
- **Tools, new or changed:**
  - `deriv_mem.py`: the peak memory in use and the pool's size for `_get_vxc_deriv1|2`.
  - `vxc_deriv_check.py` also prints the pool's high-water mark and compares flattened outputs. The UKS references
    of part 12 were saved unflattened.
  - `hess_xc_parts.py` lists a timed call made inside another under it, with the outer call's own rest.
  - `d2_atoms_gemm.py` and `d2_gemm_orient.py`: B's prototype and its GEMM shapes.

### Change C (gpu4pyscf `perf` 87d85e8, merged into `exp/prim-screen` 5ef6c7d)
- **Fixed buffers in the UKS `_get_vxc_deriv1`.** B's first version showed what per-block arrays sized by each
  block's AO count do to CuPy's pool. Part 13's UKS `_get_vxc_deriv1` has the same pattern (`ao[:,order]`, dm0 · AO,
  `aow`): its pool peaked at 789 MB for caffeine⁺ B3LYP and 782 MB for r2SCAN, against v1.9.0's 403 and 395 MB, while
  its peak in use was lower (302 against 347 MB). v1.9.0 allocated these arrays at the full nao, the same size every
  block.
- **The change:** those arrays go in buffers allocated once, as in the RKS path. The results are bit for bit the same.
- **Results** (`hess_deriv2.txt`, section 8):

  | UKS `_get_vxc_deriv1` | time | pool, v1.9.0 / part 13 / now | peak in use, v1.9.0 / part 13 / now |
  |---|---|---|---|
  | caffeine⁺ SVWN | 28.4 s | – / – / 204 MB | – / – / 168 MB |
  | caffeine⁺ B3LYP | 31.9 s | 403 / 789 / 377 MB | 347 / 302 / 344 MB |
  | caffeine⁺ r2SCAN | 66.4 s | 395 / 782 / 477 MB | 350 / 310 / 353 MB |
  | n-C20H42⁺ B3LYP | 140.6 s | 778 / – / 708 MB | 676 / – / 660 MB |

  - The peak in use goes back to about v1.9.0's: the buffers are sized for all AOs.
  - The meta-GGA pool stays above v1.9.0's, most likely from `rks_grad._tau_grad_dot_` (shared with the gradient
    code), which gathers (3, nao_sub, ngrids) copies with fancy indices on every call. The RKS meta-GGA path has the
    same excess (397 against 301 MB) at the same peak in use.
  - The outputs are identical to part 13's (all differences exactly zero), at the same times.
  - Neutral benzene UKS Hessians agree with v1.9.0 to 4.6e−12 (SVWN, r2SCAN) and 2.1e−12 (B3LYP); the Hessian tests
    pass (37; 11 and 1 skipped).

### Options (exact; not started)
1. **Batch `_get_vxc_deriv1`'s per-atom GEMMs over atoms** (part 13's option 2). They take 11.4 of its 16 s for
   caffeine B3LYP, at 64 GFLOP/s one atom at a time; batched they ran at 94 GFLOP/s (`d1_gemm_shapes.py`), about 4 s
   less. Probably more on GPUs with many SMs, to measure in the A100/H100 suite.
2. **Profile the two-electron second derivatives** (`_partial_ejk_ip2`, 51 s, the largest stage outside the CPHF):
   which integral classes and kernels take the time, and whether the generated kernels of parts 7 and 8 carry over.
   A profile first, as in part 11.
3. **The CPHF** (89 s): its J/K (35 s in 7 calls) has not been profiled since part 9; its XC response (52 s) was
   near the FP64 floor in part 10.
4. **Small items:**
   - `dsyrkx` for the symmetric meta-GGA τ part of `_get_vxc_deriv2`'s AO-pair term: about 2.5 s of r2SCAN's 10.3 s.
     It needs a ctypes call into cuBLAS.
   - `_tau_grad_dot_` without the fancy-index copies (the meta-GGA pool excess above).

## GPU4PySCF investigation, part 15 (profile only): the Hessian's two-electron second derivatives (node1), 2026-11-01
Option 2 of part 14, approved by the user: where `_partial_ejk_ip2` spends its time, and whether part 8's generated
kernels carry over. Nothing was changed.

### What was known (`hess_ejk2_profile.txt`, taken 2026-10-31 and not written up until now)
- **The stage:** 50.8 s at the converged caffeine def2-SVP B3LYP density, all in `RYS_per_atom_jk_ip2_type12`
  (28.0 s; ∂²i, ∂i∂j, ∂²j on the bra, the same on the ket) and `_type3` (22.8 s; ∂i∂k, ∂i∂l, ∂j∂k, ∂j∂l).
- **Kernels:** every class with d functions runs GPU4PySCF's generic kernels (38.0 s, 75%); the s and p classes run
  its unrolled ones (12.7 s).
- **The largest classes**, type12 + type3: (dp|ps) 7.5 s, (dp|pp) 6.8 s, (ds|pp) 3.8 s, (pp|pp) 3.6 s, (ds|ps)
  3.4 s, (dp|dp) 3.2 s.
- **Bound:** FP64. The FP64 pipe is 80–91% busy in all of them, although FP64 is only 24–39% of the generic kernels'
  instructions (57–83% of the unrolled ones').

### Method (`ncu_ejk2_class.py`, `ncu_source_regions.py`; `hess_ejk2_source.txt`)
- **Launches:** one per class and kernel (the first of each in the stage's order), 16 classes, under Nsight
  Compute's SourceCounters. The library is built with `-lineinfo`.
- **Attribution:** the source page (`--print-source cuda,sass`) gives each SASS instruction's executions and
  warp-stall samples. An instruction is listed under every line of its inlining stack; it is counted once, at its line
  in `rys_contract_jk_ip2.cu`.
- **Regions:** setup and task screening, density products, primitive pairs, Rys roots, the g recursions
  (`BUILD_4C_GXYZ`), the output phase (the loop over outputs inside the loop over roots), atomics.
- **Iterations:** the output phase's are counted by a line that runs once per output and root (the density
  product's load).

### What the generic kernels do per output and root
- **Per direction:** type12 builds the first-derivative factors of i, j, k and l and the second-derivative factors
  ii, ij, jj, kk, kl and ll, then adds 42 sums. type3 builds the first-derivative factors and the mixed factors ik,
  il, jk and jl, then adds 36 sums.
- **Measured,** nearly the same in all 11 classes:

  | kernel | warp instructions per output and root | of them FP64 |
  |---|---|---|
  | type12 | 545–571 | 178–190 |
  | type3 | 454–502 | 152–173 |

  - The gradient's generic kernel spends about 42 FP64 per output (part 8).
- **The other two thirds** are the outputs' Cartesian powers read from tables, address arithmetic, the conditional
  terms of zero powers, and about 30 shared-memory loads of g values.

### Where the time goes (shares of the warp-stall samples; `hess_ejk2_source.txt`, section 2)
| class | kernel (block) | output phase | g recursions | roots, primitive pairs |
|---|---|---|---|---|
| (dp\|ps) | type12 (16×16) / type3 (64×4) | 82% / 93% | 14% / 5% | 4% / 2% |
| (dp\|pp) | type12 (16×16) / type3 (32×8) | 94% / 96% | 5% / 3% | 1% / 1% |
| (dp\|dp) | type12 (8×32) / type3 (16×16) | 95% / 96% | 4% / 3% | 1% / 1% |
| (dd\|pp) | type12 (8×32) / type3 (16×16) | 94% / 96% | 4% / 3% | 1% / 1% |
| (ds\|ps) | type12 (32×8) / type3 (64×4) | 74% / 80% | 20% / 14% | 6% / 6% |
| (dp\|ss) | type12 (32×8) / type3 (64×4) | 73% / 38% | 21% / 41% | 6% / 20% |
| (ds\|ss) | type12 (32×8) / type3 (128×2) | 41% / 16% | 43% / 55% | 16% / 28% |

- **The output phase** takes 82–97% of the time in the classes that carry most of it.
- **In the smallest generic classes the g recursions take 41–55%.** Only one thread per quartet runs
  `BUILD_4C_GXYZ` (`if (gout_id == 0)`), and the others wait at the barrier. The blocks give a quartet 2 to 64
  threads.

### Do part 8's sums per tuple carry over? (`ip2_tuple_model.py`)
- **Same-direction terms** (xx, yy, zz: 18 of type12's 42 sums, 12 of type3's 36) work exactly as in the gradient.
  With S_x(t) = Σ dd · Iy · Iz over the outputs with x tuple t, each term is Σ_t F(t) S_x(t). F is the tuple's
  second-derivative factor: ii, ij, ... for type12, ik, il, ... for type3.
- **Mixed terms** (xy, xz, yz: 24 sums in each kernel) save less, such as Σ f2x · f1y · Iz · dd.
  - An output's x and y tuples fix its z tuple, so no sum is shared over pairs of tuples.
  - Grouped by the x tuple, T(t_x) = Σ f1y(t_y) · Iz · dd costs one FMA per output.
  - The four factors of the other direction (type12: f1 and f2 of the bra, f1′ and f2′ of the ket; type3: fi, fj,
    fk, fl) give four such sums per pair of directions. Each tuple multiplies them by its own factors, 8 FMAs per
    pair.
- **Count:**
  - Per output and root: 20 FP64 in three passes (by x with S_x, T_xy and T_xz; by y with S_y and T_yz; by z with
    S_z), if the other directions' factors come from per-tuple tables. 44 if each output recomputes them from its
    g values.
  - Per tuple and root: about 150 FP64 (type12) or 132 (type3) for its factors and contributions.
  - Against about 180 (type12) and 160 (type3) FP64 per output now:

  | class | outputs | tuples per direction | type12 FP64 per root, now → with tables |
  |---|---|---|---|
  | (ds\|ps) | 18 | 6 | 3,258 → 1,260 (2.6×) |
  | (dp\|ps) | 54 | 12 | 9,774 → 2,880 (3.4×) |
  | (dp\|pp) | 162 | 24 | 29,322 → 6,840 (4.3×) |
  | (dp\|dp) | 324 | 36 | 58,644 → 11,880 (4.9×) |
  | (dd\|dd) | 1,296 | 81 | 234,576 → 38,070 (6.2×) |

- **Predicted time:** the output phase's time scaled by its FP64 ratio, the rest unchanged.
  - The 11 profiled generic classes (33.0 of the 38.0 s) go to 12.8 s (2.6×) with tables, or 16.7 s (2.0×)
    recomputing the factors. For all generic classes that means 38.0 → about 15–19 s.
  - The unrolled s and p classes (12.7 s) would gain 1.5–3.6× by the same count ((ps|ss) to (pp|pp)), if their cost
    per output is like the generic kernels'. That was not measured: they have no iteration marker.
  - So the stage would go from 51 s to roughly 20–28 s, and the caffeine B3LYP Hessian from 177 s to about 150 s,
    on this card.
- **Caveat:** the estimate counts FP64 only. Generated code would also drop most of the index arithmetic, the other
  two thirds of the instructions. Part 8's generated kernels executed 4.2× fewer warp instructions on the gradient's
  generic classes. That matters more on GPUs where FP64 is not the bottleneck.

### What the work would be
- **A generator for the ip2 kernels** on the pattern of `gen_rys_ejk.py` (part 8). The multi-thread template, the
  block shapes, the runs of outputs per thread and the warp-uniform lane scheme carry over. The recursions come from
  `gen_rys_k.recursions`: type12 needs i+1, j+1, k+1 and l+1, with the HRR for the second derivatives, as now. Threads
  0–2 run them one direction each, which also helps the smallest classes.
- **New:**
  - the second-derivative and mixed factors per tuple;
  - the four partial sums per pair of directions;
  - 42 (type12) or 36 (type3) sums per thread instead of the gradient's 12, which raises register pressure;
  - the tables of the other directions' factors, 3 × tuples × 4 values per quartet in shared memory: 2.3 KB for
    (dp|pp), 7.8 KB for (dd|dd).
- **Validation as in part 8:** the stage at a fixed density against v1.9.0 (whose own rounding is about 1e−13
  relative), Hessians end to end, the Hessian tests.
- **Branch:** like parts 7 and 8, CUDA sources on `exp/prim-screen`, rebuilt on node1.

### Options (exact; not started)
1. **Generated ip2 kernels with sums per tuple:** about 20–30 s of the caffeine B3LYP Hessian's 177 s on this card,
   probably more on GPUs with fast FP64. A job the size of part 8. Start with the generic classes of both kernels,
   then measure whether the unrolled s and p classes are worth replacing.
2. **Batch `_get_vxc_deriv1`'s per-atom GEMMs over atoms** (part 13): about 4 s.
3. **Profile the CPHF's J/K** (35 s in 7 calls), not looked at since part 9.

## GPU4PySCF investigation, part 16: generated kernels for the Hessian's two-electron second derivatives (node1), 2026-11-01
Option 1 of part 15, approved by the user: part 8's sums per Cartesian tuple in generated kernels for
`RYS_per_atom_jk_ip2_type12` and `_type3`.

### The generator (`bench/gpu/gen_rys_ejk_ip2.py`)
- **Sums per tuple:**
  - Same-direction terms (xx, yy, zz) are formed as in the gradient: the tuple's second-derivative factor times
    S_d(t), the sum of dd · I_e · I_f over the tuple's outputs.
  - Mixed terms are grouped by one direction's tuple. Four partial sums T_b(t_d) = Σ B_b(t_e) · I_f · dd, one per
    first-derivative factor B_b (fi, fj, fk, fl) of the other direction, give all eight terms of a pair of
    directions: type12 ij, ji, ii, jj, kl, lk, kk, ll; type3 ik, ki, jk, kj, il, li, jl, lj.
- **Per root:**
  - Threads 0–2 run the TRR and HRR of one direction each, through `gen_rys_k.recursions`. type12 uses
    (li+1, lj+1, lk+1, ll+1) and type3 (li+1, lj, lk+1, ll), the generic kernels' layouts. The ∂² factors use the
    HRR for the +2 shifts, as there.
  - All threads of a quartet then build a shared table of the four first-derivative factors of every tuple and
    direction.
  - Three passes follow: by x tuples (with the pair x, y), by y (y, z) and by z (z, x). Each output costs one MUL
    (dd · I_f), an FMA for S, and four table loads and FMAs for the T's: 6 FP64 and 7 loads per pass. At each tuple's
    end, the second-derivative factors are computed from g (the formulas of the generic kernels) and applied with the
    eight mixed terms.
- **Sums per thread:** type12 has 42 (its bra-pair sums ij, ii and jj are added once per bra pair), type3 has 36.
  They take 254–255 registers, with 0–260 bytes of spills.
- **Shapes:** 256 threads per block, with the most quartets per block (8 to 64) whose g arrays, factor table and
  roots fit in 64 KB. Warps that hold two or four gout_ids use part 8's per-lane addresses.
- **Integration** (`exp_prim_screen.py`):
  - `--gen-ip2` defaults to the 38 kernels below; `--gen-ip2-files 4` sets the translation units.
  - `RYS_per_atom_jk_ip2_type12/type3` try `rys_ejk_ip2_type12/3_generated()` first, then the unrolled and generic
    kernels.
  - `--gen-ip2-env` builds read `GPU4PYSCF_RYS_GEN_IP2_OFF=1`, so both kernels can be compared in one build.
- **Not generated:** (dd|dd), and type12 (dd|dp) and (dp|dd), do not fit even 8 quartets in 64 KB (0.95 s of the 51).
- **Exactness:** the terms are the same, summed in another order.

### Per class (`ejk2_class_check.py`)
Only that class's launches execute. The generated kernels run against the other kernels in the same
`--gen-ip2-env` build.
- **Classes with d functions** (`hess_ejk2_gen.txt`, section 1; type12 + type3; before, GPU4PySCF's generic kernels):

  | class | before | generated | | class | before | generated |
  |---|---|---|---|---|---|---|
  | (dp\|ps) | 7.52 s | 2.46 s (3.05×) | | (dd\|ps) | 1.60 s | 0.59 s (2.72×) |
  | (dp\|pp) | 6.80 s | 2.45 s (2.78×) | | (dp\|ds) | 1.62 s | 0.61 s (2.64×) |
  | (ds\|pp) | 3.83 s | 1.24 s (3.09×) | | (ds\|ss) | 1.33 s | 0.77 s (1.72×) |
  | (ds\|ps) | 3.41 s | 1.29 s (2.66×) | | (ds\|dp) | 1.41 s | 0.48 s (2.91×) |
  | (dp\|dp) | 3.19 s | 0.98 s (3.27×) | | (ds\|ds) | 0.89 s | 0.34 s (2.62×) |
  | (dp\|ss) | 1.88 s | 0.71 s (2.64×) | | (dd\|dp), (dp\|dd) | 1.45 s | 0.96 s (type3 only) |
  | (dd\|pp) | 1.77 s | 0.57 s (3.10×) | | (dd\|ss), (dd\|ds), (ds\|dd), (dd\|dd) | 1.56 s | 0.65 s |

  - In all: 38.3 → 14.1 s (2.71×). (dd|dd) is not generated; (dd|dp) and (dp|dd) only for type3. Every class agrees
    with the generic kernels to 1e−13 relative or better.
  - The 11 classes profiled in part 15 went 33.0 → 11.9 s. Its FP64-only model predicted 12.8 s; the index
    arithmetic the generated code drops also counts.
  - With both spins' densities (n_dm = 2, the UKS path) (dp|ps) goes 7.15 → 2.33 s, within 2.5e−14.
- **s and p classes** (section 2; before, GPU4PySCF's unrolled kernels):

  | class | type12 | type3 |
  |---|---|---|
  | (pp\|pp) | 2.51 → 0.76 s (3.29×) | 1.12 → 0.70 s (1.58×) |
  | (pp\|ps) | 1.60 → 1.39 s (1.15×) | 1.34 → 0.83 s (1.62×) |
  | (ps\|pp) | 0.98 → 0.78 s (1.25×) | 0.94 → 0.51 s (1.85×) |
  | (ps\|ps) | 1.05 → 1.38 s (0.76×) | 0.91 → 1.18 s (0.77×) |
  | (pp\|ss) | 0.56 → 0.70 s (0.80×) | 0.50 → 0.62 s (0.80×) |
  | (ps\|ss) | 0.59 → 1.09 s (0.54×) | 0.51 → 0.88 s (0.58×) |
  | (ss\|ss) | 0.20 → 0.47 s (0.42×) | 0.18 → 0.37 s (0.47×) |

  - The first three are generated in the final build. The others keep the unrolled one-thread kernels: with 1–9
    outputs per quartet, a multi-thread kernel's barriers and table cost more than the passes save.

### Results (GTX 1650 Super at 1530 MHz; `hess_ejk2_gen.txt`)
- **The stage at the converged caffeine def2-SVP B3LYP density** (`deriv_at_dm.py`; this tree median of 3, v1.9.0 one
  run):

  | build | v1.9.0 | generated | max \|Δ\| against v1.9.0 |
  |---|---|---|---|
  | B3LYP's J + 0.2 K | 53.2 s | 22.8 s (2.34×) | 1.3e−11 (values up to 53) |
  | short-range K (ω = −0.3) | 76.8 s | 31.6 s (2.43×) | 1.0e−13 (up to 0.71) |
  | long-range K (ω = 0.3) | 52.5 s | 22.3 s (2.36×) | 5.5e−14 (up to 0.27) |

  - Before this part the tree took 50.8 s for the first build, and differed from v1.9.0 by 1.3e−12 there (part 6's
    launch of the one-thread kernels).
  - **The 1.3e−11 is v1.9.0's own rounding** (section 3). The large elements are sums of class contributions up to
    about 290 that cancel to 53, accumulated by atomic adds whose order changed.
    - Summed over the atoms, which is zero by translational invariance, v1.9.0's result reaches 1.2e−11 (the first
      build), 3.0e−13 (short range) and 5.6e−14 (long range). The generated kernels reach 6.5e−12, 3.4e−13 and
      4.0e−14.
    - v1.9.0 against itself differs by 2.0e−13, 8.2e−15 and 1.2e−15.
- **Hessians** (caffeine def2-SVP, with the `exp/prim-screen` kernels):

  | Hessian | v1.9.0 | before (part 14) | now | max \|ΔH\| against v1.9.0 |
  |---|---|---|---|---|
  | B3LYP | 306 s | 177 s | 149 s | 1.8e−11 |
  | r2SCAN | 450 s | 256 s | 229 s | 1.9e−11 |

  - The SCF cycle counts are unchanged (15 and 16).
  - Neutral benzene with UKS agrees with v1.9.0 to 3.0e−12 (SVWN), 2.5e−12 (B3LYP) and 3.6e−12 (r2SCAN), with the
    same cycle counts. The times go 32.6 → 28.7, 41.7 → 37.5 and 71.3 → 67.2 s.
- **Tests:** the RHF, RKS, UHF and UKS Hessian tests pass (37), as do `test_large_exponent.py` and
  `test_level_shift_hessian.py` (11, 1 skipped). They include range-separated functionals.
- **Where the B3LYP Hessian stands (149 s; `hess_ejk2_gen_stages.jsonl`):**

  | stage | time |
  |---|---|
  | CPHF (`solve_mo1`) | 89 s, of which XC response 52 s and J/K 35 s |
  | two-electron second derivatives | 23 s (51 s before) |
  | XC first derivatives of V | 16 s |
  | J/K derivative matrices (`_get_jk_ip1`) | 11 s |
  | XC second derivatives | 8 s |

- **New tools:**
  - `gen_rys_ejk_ip2.py`, the generator.
  - `ejk2_class_check.py`, which runs the stage one class at a time against a reference or the run-time switch.
  - `deriv_at_dm.py --parts ejk2` now also builds the short- and long-range K.
  - `exp_prim_screen.py --gen-ip2`.

### Options (exact; not started)
1. **Profile the CPHF's J/K** (35 s in 7 calls of 72 densities), not looked at since part 9's one-pass J+K. It is
   now the largest stage outside the XC response, which part 10 brought near its FP64 floor.
2. **The J/K derivative matrices** (`_get_jk_ip1`, 11 s): `RYS_build_jk_ip1` has 25 one-thread, 8 multi-thread and
   a generic kernel (part 3). A profile first; the per-tuple sums do not apply directly, since these kernels produce
   matrices, not energies.
3. **Batch `_get_vxc_deriv1`'s per-atom GEMMs over atoms** (part 13): about 4 s.
4. **The rest of the second derivatives,** 2–4 s at most:
   - the four kernels that do not fit (about 1 s), with per-direction factor tables or 4 quartets per block;
   - one-thread generated kernels for the small s and p classes (4.5 s now on GPU4PySCF's);
   - shape tuning.

## GPU4PySCF investigation, part 17 (profile only): the Hessian CPHF's J/K (node1), 2026-11-01
The user approved profiling the CPHF's J/K (part 16's option 1). Nothing in GPU4PySCF changed.
- **Setup:** GTX 1650 Super at 1530 MHz; the caffeine def2-SVP B3LYP Hessian (149 s); `exp/prim-screen` ab75a1b.
- **Data:** `hess_cphf_jk_profile.txt`. The raw Nsight CSVs are in `ncu/ncu_cphfjk*.csv`.

### Where the 35 s go (`cphf_jk_dms.py`, `cphf_jk_parts.py`)
- **Calls:** `_get_jk_mo` runs 7 times, with 72, 69, 69, 59, 18, 1 and 72 densities (35.0 s). The last is
  `solve_withs1`'s final `hs += fvind(mo1)`.
- **What a call does:** one `RYS_build_jk` pass (part 9). Each kernel evaluates a shell quartet's integrals once, then
  loops over the densities (`for (int i_dm ...)`). In each pass of the loop it loads the density elements it needs
  and adds to J and K with one FP64 atomic per element.
- **Cost against the number of densities** (the first N of the first call's densities):

  | densities | 1 | 8 | 24 | 72 |
  |---|---|---|---|---|
  | time | 1.29 s | 1.74 s | 2.98 s | 7.29 s |

  - About 1.2 s does not depend on the densities (integrals, screening); each density adds about 85 ms.
  - At 72 densities, the density loop is 84% of the time.
- **Classes:** none dominates. At 72 densities: (dp|pp) 0.64 s, (dp|ps) 0.61, (ds|ps) 0.54, (ps|ps) 0.52,
  (ps|ss) 0.48. The top 12 classes make 71%.

### What bounds the density loop
- **Source counters, the largest launch of each of the top 12 classes** (1.42 s of the 7.0 s): the density loop has
  84–96% of the warp instructions and 89–96% of the stall samples.
  - **Its stall samples:** waiting for loads (long scoreboard) 42–83% of all samples; a full load/store queue
    (lg throttle) up to 41%.
  - **Its instructions,** as shares of the launch's: FP64 15–45%; integer address arithmetic and other 29–55%;
    density loads 4–12%; atomics 4–13%.
  - **Coalescing:** the loads and atomics are mostly coalesced, at 1.1–2.4× the ideal sector count, since
    consecutive tasks are neighbouring shells.
  - **Representative launches:** the first launch of each class in the loop order is not representative. Those are
    contracted core shells, taking 4.5–55 ms against 53–179 ms for the largest, and task-screening barriers dominate
    them. `ncu_class.py` now picks a launch by its shell groups, e.g. `(ps|ss)@4.2.2.2`.
- **Why the loads wait: the order the compiler keeps** (`ldg_sass_check.py`, compile only).
  - Each output group's density loads come after the previous group's atomics, since the compiler cannot rule out
    that `dm` aliases `vj` or `vk`.
  - A (ps|ss) iteration therefore waits for memory 6 times in sequence: its loads come in 6 groups, 5 of them behind
    atomics. The (dp|pp) kernel (four thread roles) has 35 such points.
  - `__restrict__` on the loop's pointers changes nothing (NVCC ignores it on local pointers).
  - **`__ldg`:** loading the densities through `__ldg` (they are read-only in these kernels) frees the compiler.

    | kernel | loads behind atomics | registers | spills |
    |---|---|---|---|
    | (ps\|ss) | 5 → 0 | 140 → 161 | – |
    | (ps\|ps) | 5 → 0 | 168 → 168 | – |
    | (ds\|ps) | 5 → 0 | 174 → 178 | – |
    | (dp\|ps) | 5 → 4 | 255 → 255 | 32 → 48 bytes |
    | (dp\|pp) | 35 → 21 | 208 → 254 | – |

    The FP64 instruction counts are unchanged in all five kernels.
- **Whole build** (raw metrics, all 277 launches at 72 densities):
  - **FP64:** 199.7 G FP64 thread instructions. That is 3.3 s at the card's FP64 peak (2 per clock per SM), or 3.8 s
    counting 16 clocks per FP64 warp instruction. The FP64 pipe is 57% busy.
  - **Atomics:** 1354 M warp instructions, about 41 G adds. They are `ATOMG` with a null destination, since sm_75
    has no FP64 `RED`.
    - 94% of them hit in L2.
    - The L2 atomic units are 49% busy (40–65% in the largest launches).
  - **Loads:** 55% L2 hits, 64% L1 hits. DRAM is at 20% of peak (259 GB per build).
  - **Stalls:** long scoreboard 60%, lg throttle 20%, barriers 11%.
- **What FP64 atomic adds cost on this card** (`atomic_patterns.py`, G adds per second at 32 warps per SM):

  | array | scattered | one address per warp | coalesced | per-thread runs of 72 |
  |---|---|---|---|---|
  | 512 KB (in L2) | 8.4 | 8.4 | 11.4 | 8.4 |
  | 128 MB (DRAM) | 0.40 | 6.2 | 10.0 | 0.42 (1.13 at 8 warps per SM) |

  - The L2 atomic units take about one FP64 add per clock each, wherever the addresses fall.
  - At those rates, the build's 41 G adds need 3.6–4.9 s. The 49% busy share gives 3.4 s.
- **So:**
  - The loop is latency-bound (7.0 s per 72-density call). Two floors sit at about 3.5–4 s each: FP64, and the L2
    atomics.
  - Hiding the latency can bring the call toward 4–5 s. Going below that needs fewer atomics.
  - Cards with fast FP64 (A100, H100) have a much lower FP64 floor, which leaves latency and atomics as the bound
    there.

### Options (exact; not started)
1. **Density loads through `__ldg`** in the density loops of the J+K and K kernels: `unrolled_rys_jk.cu`,
   `unrolled_rys_k.cu`, the generic kernels' `load_dm` and `gen_rys_k.py`.
   - A mechanical change. The FP64 instructions stay the same, so each thread's sums are bitwise unchanged; only the
     order of the atomics (already free) moves.
   - **Prediction:** 1.2–1.4× on this card's CPHF J/K (35 s → about 25–29 s), less where registers rise. A
     class-by-class check of registers and spills goes with it.
   - It helps wherever several densities share a pass (CPHF, TDDFT, UKS), on every card.
2. **Fewer atomics: accumulate outputs that consecutive tasks share.**
   - **Layout:** lanes run over densities in a density-fastest layout ([nao, nao, n_dm], transposed in the driver).
     The integrals pass between lanes by shuffles or through shared memory.
   - **Accumulation in registers before one atomic:** J_ij for all tasks of a block, and K_ik and K_jk while k
     repeats (tasks sorted by k within a batch).
   - **Effect:** this removes up to 56–79% of the atomics in the top classes (J_ij alone 14–32%), and the remaining
     loads and atomics become coalesced.
   - **Floor:** on this card it becomes FP64 (about 4 s per 72-density call); cards with fast FP64 would gain more.
   - **Cost:** a new generator (extending `gen_rys_k.py`) over several iterations. Shared memory or shuffles limit
     the larger classes.
3. Not exact, so not proposed: reusing the Krylov products in place of the final response (call 7: 7 s of J/K plus
   its XC response) changes results at the CPHF tolerance, since that last `fvind` also refines mo1.
4. Still open from part 16:
   - `_get_jk_ip1` (11 s);
   - `_get_vxc_deriv1`'s per-atom GEMMs (about 4 s);
   - the rest of the second derivatives (2–4 s).

## GPU4PySCF investigation, part 18 (profile only): the SCF and the gradient (node1), 2026-11-01
The user asked for a profile of the SCF iterations and the gradients after part 17. Nothing in GPU4PySCF changed.
- **Setup:** GTX 1650 Super at 1530 MHz; `exp/prim-screen` ab75a1b. The SCF and gradient code have not changed
  since part 8.
- **Cases:** caffeine at def2-SVP (246 AOs) and def2-TZVP (494 AOs), with PBE, B3LYP and r2SCAN; conv_tol 1e−10.
- **Data:** `scf_grad_profile.txt`. The raw Nsight CSVs are in `ncu/ncu_scfgrad_*.csv` (the XC ones gzipped;
  `ncu_summary.py` reads both).
- **New in the tools:**
  - `stage_times.py grad` times the gradient's stages, and `--first-stages` times its first call.
  - `ncu_parts.py --part gradxc` profiles the gradient's XC term. `--part xc` and `gradxc` now pass the density with
    its orbitals attached, as the SCF and the gradient do, so the density pass works from the orbitals there too.
  - `ncu_summary.py --launches` prints one row per integral launch with its grid size; `--gemms` groups the GEMM
    launches by grid size.
  - `grad_xc_first_call.py` (cProfile of the XC term's first two calls, and the grid blocks' AO counts) and
    `gemm_tile_padding.py` (the Vxc GEMM's time against a block's AO count).

### Where an SCF cycle spends its time (`scf_parts.py`; seconds per cycle, the second SCF of each run)

| caffeine | cycles | XC | J | K | rest | cycle |
|---|---|---|---|---|---|---|
| def2-SVP PBE | 18 | 0.628 (47%) | 0.685 (51%) | – | 0.018 | 1.33 |
| def2-SVP B3LYP | 15 | 0.629 (25%) | 0.693 (28%) | 1.132 (46%) | 0.018 | 2.47 |
| def2-SVP r2SCAN | 16 | 1.476 (68%) | 0.690 (32%) | – | 0.018 | 2.18 |
| def2-TZVP PBE | 18 | 1.353 (24%) | 4.213 (75%) | – | 0.052 | 5.62 |
| def2-TZVP B3LYP | 15 | 1.346 (9%) | 4.257 (28%) | 9.521 (63%) | 0.051 | 15.18 |
| def2-TZVP r2SCAN | 16 | 3.666 (46%) | 4.269 (53%) | – | 0.052 | 7.99 |

- **K** is the largest part of a hybrid's cycle. Parts 1–7 worked on its kernels, which are FP64-bound at 74–87%
  busy (part 7), so it was not profiled again.
- **J** is half of a pure functional's cycle at def2-SVP, and 75% of PBE's at def2-TZVP.
- **XC:** GPU4PySCF's sub-timers split it into the density pass, libxc and the Vxc pass: 0.33, 0.006–0.013 and
  0.33 s at def2-SVP (r2SCAN's Vxc pass 1.22 s); 0.58–0.59, 0.006–0.013 and 0.88 s at def2-TZVP (r2SCAN 3.33 s).
  libxc is 1–2% of the XC part.
- **Everything else** (Fock build, DIIS, eigensolver, density) takes 18 ms per cycle at def2-SVP and 52 ms at
  def2-TZVP.

### The XC part (Nsight Compute, one `nr_rks` call at the converged density; def2-SVP)

| kernels | B3LYP | r2SCAN |
|---|---|---|
| all | 0.628 s | 1.467 s |
| density pass GEMMs, C^T φ and C^T ∇_iφ (4 per block, 51 orbital columns) | 0.272 s | 0.272 s |
| Vxc pass GEMMs | 0.271 s (1 per block) | 1.085 s (4 per block, 3 of them for τ: 0.81 s) |
| AO evaluation (in each pass) | 0.056 s | 0.056 s |
| scaling and density contractions | 0.019 s | 0.040 s |
| libxc | 0.006 s | 0.010 s |

- **The grid blocks:** 72 blocks of 4096 points, each with its own subset of 128–222 of the 246 AOs (median 165;
  `grad_xc_first_call.py`). 58 of them have 129–192 AOs.
- **The FP64 pipe is 99% busy in the GEMMs (96–116 GFLOP/s counted, against 122 at peak), but much of it is tile
  padding.**
  - cuBLAS runs the Vxc GEMM (n × 4096)·(4096 × n) in 128 × 64 tiles. The flops Nsight Compute counts per launch are
    exactly 2·256·192·4096 for every block with 129–192 AOs, and 2·256·256·4096 above that (`--gemms`).
  - The time follows the tiles (`gemm_tile_padding.py`): 1.43 ms for 128 AOs, 3.48–3.59 ms for 129–192, 5.06 ms
    for 193–256. A block with 139 AOs does useful work at 45 GFLOP/s.
  - **Useful share** of the FP64 work, from the blocks' AO counts: 55% in the Vxc GEMMs (also r2SCAN's τ GEMMs,
    which have the same shape) and 78% in the density pass (51 orbitals in 64-row tiles).
  - Padding-free GEMMs at the same pipe rate would save about 0.12 s per cycle for a GGA and 0.49 s for r2SCAN at
    def2-SVP.
  - At def2-TZVP the blocks have 210–442 of the 494 AOs (median 319). With the same tiles about a quarter of the
    Vxc GEMMs' work would be padding.
  - Tiles are chosen per architecture and shape, so other cards differ.
- **Fewer flops, separately from the padding:**
  - **GGA density pass:** its 4 GEMMs cost 8 n·nocc·g flops. ψ = C(C^T φ) = Dφ gives ∇ρ = 2 Σ_μ ∇φ_μ ψ_μ with 2 GEMMs.
    Meta-GGAs need C^T ∇_iφ for τ anyway.
  - **Meta-GGA τ term:** three full GEMMs ∇_iφ^T (w_τ ∇_iφ) build a symmetric result. One product with K = 3g, of
    which only the upper triangle is computed, would halve them.
- **Other cards:** on cards with fast FP64 these GEMMs shrink 10–100×. The AO evaluation, which runs in both passes,
  and the elementwise kernels then weigh more.

### The J engine (Nsight Compute, one `get_j` at the converged B3LYP density)
- **Totals:** 0.776 s at def2-SVP and 5.40 s at def2-TZVP. The SCF's per-cycle J is lower (0.69 and 4.2 s), since
  most cycles build from the density change.
- **The unrolled kernels are FP64-bound where they run:** the FP64 pipe is 88% busy (time-weighted) on the SMs they
  occupy.
  - SIMT efficiency is 0.54–0.74; it is 1.00 only for (ss|ss).
  - The likely cause: lanes of a warp take different branches of the Boys function (`gamma_inc.cu`, three branches
    and a loop). No source-level profile has been done.
- **Fixed tiles leave SMs idle at def2-SVP.** Each kernel's block takes a fixed tile of pair batches; `md_j_3_0`, for
  example, takes 48 × 46 batches of 16 pairs.
  - At def2-SVP, 7 of the 21 launches have 7–19 blocks for the 20 SMs, at one block (8 warps) per SM.
  - Counting each launch's time by its blocks per SM (rounded up) against an even spread gives 0.20 s (26%) of idle
    SMs at def2-SVP and 0.40 s (7%) at def2-TZVP.
  - Screening is per 16-pair batch on global batch indices, so smaller tiles compute the same integrals; only the
    order of the atomic adds changes.
  - On cards with 80–132 SMs the same grids would fill only 5–60% of the SMs.
- **At def2-TZVP the generic kernel `md_j_1dm_kernel` runs 32 classes** (those with f functions, and (dp|dp) and
  (dd|·)): 2.05 s, 38% of the build.
  - Its FP64 pipe is 62% busy, and FP64 is only 11–12% of its instructions; barrier stalls are 32–49%.
  - At def2-SVP it runs 5 classes in 34 ms (4%).

### The gradient (`stage_times.py grad`)

| caffeine | gradient | 2e derivatives | XC term | rest | first call |
|---|---|---|---|---|---|
| def2-SVP PBE | 4.26 s | 2.51 (59%) | 1.67 (39%) | 0.08 | 5.84 |
| def2-SVP B3LYP | 4.33 s | 2.59 (60%) | 1.67 (38%) | 0.07 | 5.88 |
| def2-SVP r2SCAN | 6.12 s | 2.50 (41%) | 3.55 (58%) | 0.07 | 6.15 |
| def2-TZVP PBE | 31.52 s | 26.29 (83%) | 5.09 (16%) | 0.14 | 33.21 |
| def2-TZVP B3LYP | 32.99 s | 27.78 (84%) | 5.07 (15%) | 0.14 | 34.70 |
| def2-TZVP r2SCAN | 38.29 s | 26.41 (69%) | 11.74 (31%) | 0.14 | 38.38 |

- **The two-electron part** runs part 8's generated kernels. PBE's (J only) costs as much as B3LYP's (J + 0.2 K): the
  kernels evaluate each integral once for both, and only the density products differ.
- **The XC term** (Nsight Compute, `get_exc` at def2-SVP; the kernels add up to the measured time):

  | kernels | B3LYP | r2SCAN |
  |---|---|---|
  | all | 1.640 s | 3.507 s |
  | GEMMs building AO matrices: `_gga_grad_sum_` (2 per block), `_tau_grad_dot_` (3 more) | 1.203 s (73%) | 3.002 s (86%) |
  | the density pass's orbital GEMMs | 0.272 s | 0.272 s |
  | AO evaluation with second derivatives | 0.099 s | 0.099 s |
  | `dR_dao_w`, scaling, gathers, contractions | 0.047 s | 0.111 s |
  | libxc (per block) | 0.009 s | 0.013 s |

  - **What it does:** each block builds three n × n matrices, ∇_xφ^T aow + (∂_x∇φ·w)^T φ and so on (12 n²g flops;
    meta-GGA τ adds 18 n²g). It then contracts them with D at once (`einsum('nij,ij->ni')`), into one number per AO
    and direction. Their (3n × 4096)·(4096 × n) GEMMs pad less than the SCF's: 73–86% of the work is useful.
  - **Contracting D first gives the same sums:** exc1[μ,x] = Σ_g ∇_xφ_μ (D aow)_μ + Σ_g (∂_x∇φ·w)_μ (Dφ)_μ. That is
    2 GEMMs (4 n²g) plus dot products per AO over the grid. Meta-GGA τ adds Σ_j Σ_g ∂_x∂_jφ_μ w_τ (D∇_jφ)_μ
    (6 n²g).
  - **With the orbitals,** which `get_exc` already takes for the density: D aow = C(C^T aow), Dφ = C(C^T φ) and
    D∇_jφ = C(C^T ∇_jφ), where C^T φ and C^T ∇_jφ are the density pass's own products. That is 6 n·nocc·g (GGA) or
    12 n·nocc·g (meta-GGA) flops, against 12 n²g and 30 n²g now.
- **The first call** (`--first-stages`, `grad_xc_first_call.py`): PBE's XC term takes 3.22 s on its first call and
  1.67 s after; r2SCAN's takes 3.55 s both times.
  - The extra 1.55 s is in `cupyx.cutensor.create_tensor_descriptor`: 1.54 s over its 432 calls in the first call,
    13 ms for all of `_d1_dot_` in the second. Its first call starts up cuTENSOR, once per process.
    `_gga_grad_sum_`'s `_d1_dot_` goes through cuTENSOR (`gpu4pyscf.lib.cutensor.contract`).
  - A GGA SCF uses cuBLAS only (`ao.dot`), so in a GGA job the gradient pays the start-up. A meta-GGA SCF's
    `_tau_dot` already uses cuTENSOR, so there it falls in the SCF's first cycle.
  - For caffeine nothing else in an SCF and gradient uses cuTENSOR (the gradient's other uses are for ECPs).
  - The start-up is the same 1.55 s at def2-TZVP (6.67 → 5.12 s), so it does not depend on the system.

### Options (exact; not started)
Savings are for this card. Every option keeps the same terms and changes only the order of the sums.
1. **The gradient's XC term with the density contracted first** (Python, `perf`).
   - The orbital form makes the GEMMs 6 n·nocc·g (GGA) or 12 n·nocc·g (meta-GGA) flops; the dense form with D makes
     them 4 n²g and 10 n²g.
   - **Prediction:**
     - def2-SVP: XC term 1.67 → 0.7–0.9 s (GGA) and 3.55 → 1.0–1.6 s (r2SCAN). Gradients 4.2–4.3 → 3.3–3.5 s
       (−18 to −23%) and 6.12 → 3.6–4.2 s (−32 to −42%).
     - def2-TZVP, from the blocks' tile counts (they reproduce the measured 5.1 s XC term within 4%): −8 to −11%
       (GGA) and −17 to −24% (r2SCAN).
     - It also removes the 1.55 s cuTENSOR start-up from GGA jobs.
2. **The GGA density pass from ψ = C(C^T φ)** (Python, `perf`): 2 GEMMs instead of 4.
   - **Prediction:** −0.12 s per def2-SVP cycle (PBE −9%, B3LYP −5%) and about −0.2 s per def2-TZVP cycle (PBE −4%).
   - The gradient's density pass gains the same, and option 1's Dφ comes with it.
3. **The XC GEMMs without tile padding** (microbenchmark first).
   - Smaller tiles for the blocks' 128–222 AOs, through cuBLASLt's algorithm selection per shape. cupy does not wrap
     cuBLASLt, but `libcublasLt.so.12` ships with the wheel.
   - **Prediction:** up to −0.12 s per def2-SVP cycle for GGAs and −0.49 s for r2SCAN, if smaller tiles keep the
     pipe as busy.
4. **The meta-GGA τ term as one triangular product** (microbenchmark first; `cublasDsyrkx`, or a batched GEMM over
   the triangle's tiles).
   - **Prediction:** −0.3 to −0.4 s per def2-SVP r2SCAN cycle (−14 to −19%) and about −1.1 s per def2-TZVP cycle
     (−14%). It compounds with option 3.
5. **J-engine launch tiles from the problem size** (CUDA, `exp/prim-screen`).
   - **Prediction:** J −0.15 to −0.2 s per def2-SVP cycle (PBE −12%, B3LYP −7%, r2SCAN −8%) and about −0.3 s at
     def2-TZVP (PBE −5%).
   - It should gain far more on cards with many SMs.
6. **J engine: generated kernels for the f classes** (CUDA).
   - **Prediction:** at the unrolled kernels' 88% FP64 busy, −0.6 s per full def2-TZVP build (−11%); per cycle
     about −0.45 s (PBE −8%).
   - Fewer instructions would count for more on cards with fast FP64.
7. **A J-engine gradient for pure functionals** (large: new derivative kernels).
   - The two-electron part is 69–83% of a def2-TZVP PBE or r2SCAN gradient.
   - **Rough estimate:** the derivative raises the bra's Hermite order by one, so 1.5–2 J builds, 6–9 s instead of
     26 s. Hybrids keep the Rys kernels for K.
8. **A source-level profile of the J engine's divergence** (SIMT 0.54–0.74).
9. **Still open:** part 17's `__ldg` for the CPHF J/K.

## GPU4PySCF investigation, part 19: the gradient's XC term through the orbitals, and the GGA density in two GEMMs (node1), 2026-11-01
The user approved part 18's options 1 and 2 ("Do both").
- **Commits:** gpu4pyscf `perf` a730c90 (the density) and 2258df3 (the gradient), merged into `exp/prim-screen`
  1fc4576. The check is `bench/gpu/xc_grad_check.py` (new).
- **Data:** `p19_xc_grad.txt`.

### Change A: the GGA density from dm·ao (`dft/numint.py`)
- **Before:** `_eval_rho2` (the density from the occupied orbitals, cpos = C sqrt(occ)) computed C^T ao and
  C^T ∇_i ao per grid block. That is four GEMMs of nocc × n_blk × 4096, 8 n·nocc·g flops.
- **Now:** ρ comes from c0 = C^T ao as before, unchanged to the bit. One more GEMM gives dm·ao = C c0, and
  ∇ρ = 2 Σ_μ ∇ao_μ (dm·ao)_μ is libgdft's `GDFTcontract_rho4`, already in the library. That makes 2 GEMMs per block.
  - The meta-GGA branch needs C^T ∇ao for τ anyway. It moves unchanged into `_eval_rho2_mgga`, which can keep all
    three products. Both helpers hand their products to the caller (change B).
  - dm·ao sits after c0 in the caller's buffer, and the SCF's density passes allocate nocc × 4096 more for it.
    Allocated per block instead, it grew CuPy's pool by 7 MB for caffeine/def2-SVP; this way by 3 MB.
- **Reach:** every GGA user of `eval_rho2`/`_eval_rho2`: the SCF (RKS and UKS), gradients, TDDFT, Hessians, NLC and
  shielding.

### Change B: the gradient's XC term without the AO matrices (`grad/rks.py`, `grad/uks.py`)
- **Before:** `_get_exc_task` built per grid block the three n × n matrices of `_gga_grad_sum_` (12 n²g flops;
  `_d1_dot_`, 6 n²g, for LDA; `_tau_grad_dot_`, 18 n²g more, for meta-GGAs), then contracted them with D at once.
- **Now:** with D = C C^T, the same sums are dot products over the grid, per AO, of the AO derivatives with three
  products:
  - D·aow = C (C^T aow);
  - D·ao = C (C^T ao), from change A;
  - D·(w_τ ∇_j ao) = C (w_τ C^T ∇_j ao), also from change A's products.
  - The dot products run in `cupy_helper.dot_rows` (part 12).
- **Flops:** GEMMs per block, the density included, are 8 n·nocc·g (GGA), 20 n·nocc·g (meta-GGA) and
  6 n·nocc·g (LDA).
- **Other effects:**
  - The density matrix now enters through the orbitals, as it already did in the density.
  - Nothing in the path uses cuTENSOR any more, so a GGA job's first gradient no longer pays the 1.55 s start-up.
- **Unchanged:** `_gga_grad_sum_`, `_tau_grad_dot_` and `_d1_dot_` themselves, which the Hessians, PBC, TDDFT and
  the grid-response gradient still use. The NLC gradient (`get_nlc_exc`) also still builds the matrices.

### Exactness (`xc_grad_check.py`; ab75a1b stores, the new tree compares; conv_tol 1e−10)
At fixed orbitals: the gradient's XC term, and the XC matrix of `nr_rks`/`nr_uks`. Then each tree's own SCF and
gradient.

| caffeine | XC term | XC matrix | own SCF: ΔE, cycles | own gradient |
|---|---|---|---|---|
| def2-SVP SVWN | 1.4e−15 | 0 | −2.3e−13 Eh, 18 / 18 | 6.5e−13 |
| def2-SVP PBE | 8.4e−16 | 4.4e−16 | 2.3e−13 Eh, 18 / 18 | 5.6e−13 |
| def2-SVP B3LYP | 1.1e−15 | 4.4e−16 | 4.6e−13 Eh, 15 / 15 | 8.1e−13 |
| def2-SVP r2SCAN | 1.1e−15 | 0 | 2.3e−13 Eh, 16 / 16 | 4.6e−13 |
| cation, UKS SVWN | 1.6e−15 | 0 | −9.4e−11 Eh, 50 / 50 | 2.5e−10 |
| cation, UKS B3LYP | 7.0e−16 | 4.4e−16 | −2.3e−13 Eh, 26 / 26 | 6.5e−13 |
| cation, UKS r2SCAN | 1.8e−15 | 0 | −1.8e−12 Eh, 27 / 27 | 2.2e−12 |
| def2-TZVP PBE | 9.8e−16 | 8.9e−16 | 0, 18 / 18 | 1.5e−12 |
| def2-TZVP r2SCAN | 9.7e−16 | 0 | −6.8e−13 Eh, 16 / 16 | 1.5e−12 |

- **Scales:** the XC term is up to 0.32, the XC matrix up to 4.4, the gradients up to 0.15 Eh/bohr.
- **To the bit:** the XC energy and the electron count in every case. The XC matrix too, wherever the density
  code did not change (LDA, meta-GGA).
- **UKS SVWN** stops at max_cycle (50) in both trees.
- **The final `numint.py`** (dm·ao in the SCF's buffer) gives the same fixed-orbital numbers for PBE, UKS B3LYP and
  def2-TZVP PBE.
- **Tolerance:** the first run used conv_tol 1e−12 and conv_tol_grad 1e−8. There two runs of the unmodified tree
  took 43 and 50 (max_cycle) cycles and ended 9e−10 Eh apart. That is below the GPU J/K's rounding noise, so the
  checks use conv_tol 1e−10 as the earlier parts' did.

### Timings (GTX 1650 Super at 1530 MHz; ab75a1b, then the new tree, per case)
- **Gradients** (`stage_times.py grad`):

  | caffeine | gradient | first call | XC term |
  |---|---|---|---|
  | def2-SVP PBE | 4.24 → 3.05 s (−28%) | 5.82 → 3.08 s (−47%) | 1.67 → 0.47 s |
  | def2-SVP B3LYP | 4.34 → 3.13 s (−28%) | 5.92 → 3.17 s (−46%) | 1.67 → 0.46 s |
  | def2-SVP r2SCAN | 6.11 → 3.47 s (−43%) | 6.14 → 3.50 s (−43%) | 3.54 → 0.90 s |
  | def2-TZVP PBE | 31.50 → 27.22 s (−14%) | 33.27 → 27.41 s (−18%) | 5.08 → 0.79 s |
  | def2-TZVP r2SCAN | 38.06 → 27.90 s (−27%) | 38.27 → 28.01 s (−27%) | 11.66 → 1.51 s |

  - Part 18 predicted −18 to −23% (GGA) and −32 to −42% (r2SCAN) at def2-SVP. The gradient's own density pass also
    gains from change A.
  - The two-electron part is now 82–97% of the gradient.
- **SCF** (`scf_parts.py`; per cycle):

  | caffeine | XC | of it the density pass | SCF |
  |---|---|---|---|
  | def2-SVP PBE | 0.624 → 0.494 s | 0.330 → 0.191 s | 25.05 → 22.66 s (−9.5%) |
  | def2-SVP B3LYP | 0.625 → 0.497 s | 0.335 → 0.195 s | 38.70 → 36.72 s (−5.1%) |
  | def2-SVP r2SCAN | 1.464 → 1.474 s | 0.339 → 0.342 s | 36.75 → 37.02 s (code unchanged) |
  | def2-TZVP PBE | 1.352 → 1.136 s | 0.579 → 0.332 s | 104.53 → 100.10 s (−4.2%) |

  - Same energies to the printed digits and the same cycle counts.
  - Part 18 predicted −0.12 s per def2-SVP cycle and −0.2 s per def2-TZVP cycle; measured −0.13 and −0.22 s.
- **An SCF plus its first gradient:**
  - def2-SVP: PBE 30.9 → 25.7 s (−17%), B3LYP 44.6 → 39.9 s (−11%), r2SCAN 42.9 → 40.5 s (−6%).
  - def2-TZVP: PBE 137.8 → 127.5 s (−7%), r2SCAN 171.7 → 161.4 s (−6%; part 18's SCF time, whose code is
    unchanged).

### Unit tests (the new tree)
- All pass. The gradient files ran again after the HF fix below, the others before it (the fix changes only
  `get_exc`'s HF path):
  - gradients: `test_rks_grad.py` (15), `test_uks_grad.py` (12), `test_tdrks_grad.py` (7);
  - DFT: `test_numint.py` (24), `test_rks.py` (17, 1 skipped), `test_uks.py` (10);
  - Hessians: `test_rks_hessian.py` (12), `test_uks_hessian.py` (12);
  - TDDFT: `test_tdrks.py` (28), `test_tduks.py` (20).
- **A bug the first run found:** with `xc='hf'` (xctype HF) the new task looked up a buffer size for HF and failed.
  The old code fell through its branches and returned zeros, and the new one now does the same.
  `test_grad_hf` failed in both gradient files before the fix and passes after it.

### Next
- Still open from part 18:
  - (3) the XC GEMMs without tile padding;
  - (4) the meta-GGA τ term as a triangle;
  - (5) J-engine launch tiles;
  - (6) generated J kernels for the f classes;
  - (7) a J-engine gradient;
  - (8) the J engine's divergence;
  - (9) part 17's `__ldg`.
- **Weighs more now:** (7). The two-electron part is 82–97% of every gradient above, and for pure functionals it is
  J only.
- **The same change elsewhere:** the NLC gradient (`get_nlc_exc`) and the grid-response gradient
  (`get_exc_full_response`) still build the AO matrices; the TDDFT gradients' XC terms too.

## GPU4PySCF investigation, part 20: the gradient's grid-response and NLC terms without the AO matrices (node1), 2026-11-01
The user approved all of part 19's next steps ("All of those sound good"). They run one at a time, and this is the
first: part 19's change in the gradient's remaining XC terms.
- **Commits:** gpu4pyscf `perf` ab8e66a, merged into `exp/prim-screen` 0f32fb7 (node1's tree updated).
- **Tools:** `stage_times.py grad --grid-response`; `xc_grad_check.py` compares the grid-response and NLC terms too;
  `nlc_grad_time.py`; `nlc_profile.py`.
- **Data:** `p20_grad_response_nlc.txt`.

### Change (`grad/rks.py`, `grad/uks.py`)
- **What changes:** `get_exc_full_response` (RKS, UKS), `get_nlc_exc` and `get_nlc_exc_full_response` now form
  part 19's per-AO sums: `dot_rows` of the AO derivatives with dm·aow, dm·ao and dm·(w_τ ∇_j ao).
- **What that replaces:**
  - the accumulated (3, nao, nao) matrix (UKS: (2, 3, nao, nao)) and its `add_sparse` or fancy-index scatter;
  - the per-block einsum for the grid's own atom;
  - `contract_h1e_dm`.
  The per-AO sums give both the atoms' terms and the grid atom's trace (2 Σ_μ).
- **Two paths:**
  - **With orbitals:** when the density matrix carries `mo_coeff` and `mo_occ`, as the gradients pass it, the
    products go through the orbitals (`_exc1_rho`, `_exc1_ao_dots`), and so does the density on the grid.
  - **Without them:** `cuest_wrapper` may pass a bare density matrix. Then the products are GEMMs with the block's
    density matrix (`_exc1_ao_dots_dm`), still 3× fewer flops than before.
  - For UKS NLC the total density matrix is the two spins' occupied orbitals side by side.

### Exactness (`xc_grad_check.py`; ab75a1b stores, the new tree compares; conv_tol 1e−10)
- **Grid response, caffeine/def2-SVP:**

  | case | orbital path | density-matrix path | own SCF and gradient: ΔE, cycles, max \|Δg\| |
  |---|---|---|---|
  | RKS SVWN | 5.0e−16 | 5.3e−16 | −2.3e−13 Eh, 18 / 18, 3.8e−13 |
  | RKS B3LYP | 6.7e−16 | 5.6e−16 | −1.1e−12 Eh, 15 / 15, 3.5e−13 |
  | RKS r2SCAN | 1.1e−15 | 7.9e−16 | 9.1e−13 Eh, 16 / 16, 4.9e−13 |
  | cation, UKS B3LYP | 4.7e−16 | 3.6e−16 | −2.3e−13 Eh, 26 / 26, 3.5e−13 |
  | cation, UKS r2SCAN | 5.6e−16 | 5.6e−16 | 6.8e−13 Eh, 27 / 27, 2.5e−12 |

  The term reaches 0.65.
- **NLC, benzene/def2-SVP B97M-V** (VV10 on caffeine would mean 512 s per SCF):
  - At fixed orbitals: `get_nlc_exc` agrees within 1.2e−18 (RKS) and 6.7e−19 (UKS), on values up to 7e−4. The
    grid-response forms agree within 1.7e−18 on both paths, on values up to 1.5e−3.
  - Each tree's own SCF: the same cycle counts (9 RKS, 11 UKS) and ΔE ≤ 2.3e−13 Eh. Gradients agree within 2.6e−13
    (RKS) and 1.1e−9 Eh/bohr (UKS). The UKS difference is SCF convergence noise: at fixed orbitals UKS agrees to
    1e−18.

### Timings (GTX 1650 Super; ab75a1b, then the new tree)

| caffeine, gradient with the grids' response | gradient | first call | XC term |
|---|---|---|---|
| def2-SVP B3LYP | 5.32 → 4.12 s (−23%) | 6.89 → 4.16 s | 2.63 → 1.46 s |
| def2-SVP r2SCAN | 8.17 → 4.63 s (−43%) | 8.21 → 4.68 s | 5.61 → 2.07 s |
| def2-TZVP PBE | 34.03 → 28.77 s (−15%) | 35.77 → 28.91 s | 7.60 → 2.31 s |

- **What is left in the XC term:** the grid-weight derivatives (0.32 s) and the extra density pass on the
  atom-sorted grid.
- **NLC terms** (caffeine B97M-V, at PBE orbitals): `get_nlc_exc` 30.8 → 29.8 s, `get_nlc_exc_full_response`
  64.9 → 63.8 s. The VV10 pair kernels take the rest (next section).

### Where VV10 spends its time (`nlc_profile.py`, caffeine/def2-SVP B97M-V)
- **SCF:** 512 s for 15 cycles. `nr_nlc_vxc` runs 16 times for 475 s, 29.7 s each, which is 93% of the SCF. The
  NLC grid has as many points as the main grid (294,912).
- **Gradient:** `get_nlc_exc` takes 30.7 s, of which the AO part is about 1 s and VV10's pair kernel the rest.
- **The kernel** (`vv10.cu`, `vv10_fock_eval_UWE_kernel`) loops over all pairs of grid points, both orders.
  - Per pair: r_ij², g_ij = ω_i r² + κ_i, g_ji, one FP64 reciprocal of g_ij g_ji (g_ij + g_ji), then E, U and W.
  - On this card that is FP64-bound.
  - The pair kernel Φ_ij is symmetric in i and j, and so are g_ij g_ji (g_ij + g_ji) and its reciprocal, so each
    unordered pair is evaluated twice.
- **Option (exact; not started, not yet approved):** evaluate each pair once and add its terms to both points.
  - Tiles of pairs with J ≥ I; the j-sums by warp shuffles.
  - About 1.6× fewer FP64 instructions, so a caffeine/def2-SVP B97M-V SCF of 512 s would take about 330 s, and its
    gradient about 22 s instead of 34 s. Estimates.

### Unit tests (the final tree)
- `test_rks_grad.py` (15), `test_uks_grad.py` (12), `test_grid_response.py` (7) and `test_vv10_grid.py` (20) pass.

### Next
Part 21: the XC GEMMs, padding-free tiles and the meta-GGA τ triangle, starting with a benchmark
(`xc_gemm_bench.py`).

## GPU4PySCF investigation, part 21: the XC part's per-block A·Bᵀ products through cuBLAS's algorithm 1 (node1), 2026-11-01
Second of the approved items: the XC GEMMs without tile padding, and the meta-GGA τ term as a triangle, starting
with a benchmark.
- **Commits:** gpu4pyscf `perf` 79b2c43, merged into `exp/prim-screen` c6c7ce0.
- **Tools:** `xc_gemm_bench.py` (cuBLAS algorithms for the Vxc product; the τ term three ways) and
  `xc_gemm_algos.py` (every per-block GEMM shape of the XC code against cuBLAS's algorithms).
- **Data:** `p21_xc_gemm.txt`.

### What the benchmark showed (GTX 1650 Super; K = 4096 grid points, n a block's AO count)
- **The Vxc product ao·aowᵀ** (n × K)·(K × n): `cublasGemmEx` with `CUBLAS_GEMM_ALGO1` against cuBLAS's default
  heuristic, which is what `cupy.dot` and cuTENSOR use.

  | n | 48 | 96 | 128 | 139 | 165–192 | 222 | 260 | 319 | 400 | 442 | 600 | 800 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | default (ms) | 0.225 | 1.389 | 1.404 | 3.479 | 3.58 | 5.054 | 7.951 | 7.958 | 18.27 | 18.27 | 32.87 | 54.78 |
  | algorithm 1 (ms) | 0.196 | 0.730 | 1.401 | 1.921 | 2.62 | 3.486 | 5.737 | 6.95 | 11.81 | 13.72 | 25.18 | 43.44 |

  - The default's times step at multiples of 128 (part 18's padding); algorithm 1's grow with n.
  - Algorithm 1 is the fastest, or within 3% of it, at every n from 40 to 800. Below that it is at most 5 µs
    slower (0.112 against 0.107 ms at n = 24 and 32).
- **The thin products** (C^T ao, nocc × K; C c0, n × K) are already fastest with the default, within 1–7%.
- **The τ term** (three products with the derivatives, symmetric in sum):
  - `cublasDsyrkx` on the stacked derivatives (K = 3·4096, lower triangle only) is slower than three GEMMs at
    these sizes: 16.5 against 10.8 ms at n = 165. No triangle, then.
  - One stacked GEMM beats the three default ones (7.9 ms), but with algorithm 1 the three take 7.85 ms against the
    stack's 7.63 ms. That is not worth the stacking copy.

### Change (`lib/cupy_helper.py`, `dft/numint.py`)
- **`cupy_helper.dot_abt(a, b, out, beta)`:** out = a·bᵀ + β·out for row-major a and b, through `cublasGemmEx`.
  - On compute capability 7.5 it uses algorithm 1, elsewhere the default; newer devices ignore the algorithm
    numbers anyway.
  - Where algorithm 1 returns `CUBLAS_STATUS_NOT_SUPPORTED` (odd block lengths, for one), it runs the default.
- **Callers:** the Vxc passes of `nr_rks`, `nr_uks` and `nr_nlc_vxc`; the response in `nr_rks_fxc` and
  `nr_uks_fxc`; and `_tau_dot`. That is every per-block ao·aowᵀ of the XC code.
- **cuTENSOR:** the meta-GGA paths no longer go through it.

### Exactness (`xc_grad_check.py` against part 19's stored unmodified-code results; conv_tol 1e−10)

| caffeine | XC matrix at fixed orbitals | own SCF: ΔE, cycles | own gradient |
|---|---|---|---|
| def2-SVP SVWN | 3.6e−15 | −2.3e−13 Eh, 18 / 18 | 4.1e−13 |
| def2-SVP PBE | 2.2e−15 | −2.3e−13 Eh, 18 / 18 | 5.4e−13 |
| def2-SVP B3LYP | 1.8e−15 | 4.6e−13 Eh, 15 / 15 | 9.4e−13 |
| def2-SVP r2SCAN | 2.7e−15 | 0, 16 / 16 | 3.4e−13 |
| cation, UKS SVWN | 3.6e−15 | −2.6e−11 Eh, 50 / 50 (max_cycle) | 6.7e−11 |
| cation, UKS B3LYP | 1.8e−15 | 2.3e−13 Eh, 26 / 26 | 4.2e−13 |
| cation, UKS r2SCAN | 4.0e−15 | −1.4e−12 Eh, 27 / 27 | 2.0e−12 |
| def2-TZVP PBE | 7.6e−15 | 4.6e−13 Eh, 18 / 18 | 9.1e−13 |
| def2-TZVP r2SCAN | 9.8e−15 | −4.6e−13 Eh, 16 / 16 | 1.7e−12 |

The XC matrix reaches 4.4. The XC energy and the electron count stay the same to the bit, since the density code
did not change.

### Timings (GTX 1650 Super; part 20, then part 21)

| caffeine | XC per cycle | of it the Vxc pass | SCF |
|---|---|---|---|
| def2-SVP PBE | 0.494 → 0.396 s | 0.332 → 0.229 s | 22.6 → 20.8 s (−8%) |
| def2-SVP B3LYP | 0.497 → 0.400 s | 0.336 → 0.231 s | 36.7 → 35.2 s (−4%) |
| def2-SVP r2SCAN | 1.474 → 1.081 s | 1.222 → 0.802 s | 37.0 → 30.3 s (−18%) |
| def2-TZVP PBE | 1.136 → 0.975 s | 0.879 → 0.712 s | 100.1 → 97.0 s (−3%) |
| def2-TZVP r2SCAN | 3.665 → 3.024 s | 3.328 → 2.648 s | 133.4 → 122.5 s (−8%) |

- Same energies to the printed digits, and the same cycle counts.
- **TDA gradient** (def2-SVP B3LYP, state 1): 57.4 → 54.7 s; its XC response (`nr_rks_fxc`, 27 calls)
  13.9 → 11.3 s.

### Unit tests
- **All pass on the final tree:**
  - DFT: `test_numint.py` (24), `test_rks.py` (17, 1 skipped), `test_uks.py` (10);
  - TDDFT: `test_tdrks.py` (28), `test_tduks.py` (20);
  - Hessians: `test_rks_hessian.py` (12), `test_uks_hessian.py` (12);
  - gradients: `test_rks_grad.py` (15), `test_uks_grad.py` (12), `test_grid_response.py` (7),
    `test_tdrks_grad.py` (7), `test_vv10_grid.py` (20).
- **What the first run caught:** UKS, TDDFT, the UKS Hessian, grid response and VV10 failed with
  `CUBLAS_STATUS_NOT_SUPPORTED`. Their small molecules and the grid response's masked grids give blocks of
  arbitrary length, and for some of them algorithm 1 is unsupported. Caffeine's blocks are all 4096 points, so the
  checks and timings above never met such a block.
- **The fix:** `dot_abt` now runs the default there. Nothing has been computed when the call fails, so the
  fallback is exact. The timings and checks are unaffected.

### Other cards
- **Ampere and newer:** cuBLAS ignores the algorithm numbers there, so those cards keep their default. Their padding
  costs would have to be measured on the A100/H100 suite; cuBLASLt's tile selection would be the tool there.
- **Volta (sm_70):** it honours the numbers but was not measured, so it keeps the default too.

## GPU4PySCF investigation, part 22: the J engine's launch tiles sized to fill the SMs (node1), 2026-11-02
Third of the approved items (part 18's option 5).
- **Commits:** gpu4pyscf `exp/prim-screen` ef2327e (the unrolled kernels' run-time bra tiles) and fb338f2 (no
  empty bra tiles), both generated by `exp_prim_screen.py --j-tiles auto`; `perf` 452c283 (the generic kernel's
  tile cut), merged into `exp/prim-screen` e417101.
- **Tools:**
  - `exp_prim_screen.py --j-tiles auto|off --j-blocks-per-sm N`;
  - `jk_at_dm.py --ndm N` (several densities at once, which run the multi-density kernels);
  - `j_memcheck.py` (the J build under compute-sanitizer, with CuPy's memory pool off).
- **Data:** `p22_j_tiles.txt`.

### Change
- **The unrolled kernels** (`unrolled_md_j.cu` and `unrolled_md_j_4dm.cu`, 12 + 11 kernels):
  - Each block took a fixed tile of TILEX × TILEY batches of 16 bra and ket pairs. Part 18 counted 7–24 blocks in
    some def2-SVP launches, for 20 SMs.
  - The bra tile only sets three things: the batch loop, the batch index of the batch-level screening, and the
    block's triangle skip. `qd_ij_max` holds one maximum per 16 pairs, whatever the tile.
  - The ket tile also lays out shared memory, so it stays.
  - Each kernel now derives its bra tile from `gridDim.x`. The launcher's `md_j_grid_x` picks `gridDim.x` so that a
    launch has at least `MD_J_BLOCKS_PER_SM` = 64 blocks per SM, with the compiled TILEX as the largest tile.
    Diagonal classes get twice that, since their blocks above the diagonal return at once.
- **The generic kernel** (`j_engine.py`): `_fill_sms_tilex` cuts the scheme's bra tile per launch in the same way.
  `MD_build_j` derives its grid from the tile.
- **Exactness:** the integrals and the screening are the same; only the order of the atomic adds changes.

### Blocks per SM (J at fixed densities, unrolled kernels only)

| blocks per SM | part 21 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|
| def2-SVP (s) | 0.778 | 0.632 | 0.610 | 0.563 | 0.537 | 0.516 | 0.508 | 0.503 | 0.503 | 0.503 |
| def2-TZVP (s) | 5.396 | 5.382 | 5.352 | 5.256 | 5.140 | 5.052 | 4.985 | 4.964 | 4.957 | 4.959 |

- One block per SM already takes def2-SVP from 0.778 to 0.632 s. That is close to part 18's estimate of 0.20 s of
  idle SMs.
- The rest comes from finer tiles:
  - Pairs are sorted by their bound, so the first tiles hold most of the work. Many small tiles are handed out to
    the SMs as they finish, which spreads that work evenly.
  - The small kernels also fit two blocks on an SM (49% occupancy in part 18's profile); the larger ones fit one.
- The time is flat from 64 to 256 blocks per SM, so 64 it is.

### Timings (GTX 1650 Super; part 21, then part 22)

| caffeine, J at a fixed B3LYP density | part 21 | part 22 |
|---|---|---|
| def2-SVP | 0.778 s | 0.500 s (−36%) |
| def2-SVP, 2 densities | 0.746 s | 0.657 s |
| def2-SVP, 4 densities | 1.071 s | 0.950 s |
| def2-TZVP | 5.396 s | 4.868 s (−10%) |
| def2-TZVP, 2 densities | 7.513 s | 7.294 s |

| caffeine SCF | J per cycle | SCF |
|---|---|---|
| def2-SVP PBE | 0.685 → 0.378 s | 20.81 → 15.13 s (−27%) |
| def2-SVP B3LYP | 0.693 → 0.388 s | 35.21 → 30.51 s (−13%) |
| def2-TZVP PBE | 4.215 → 3.667 s | 97.00 → 86.75 s (−11%) |

- **Which trees:** the def2-SVP SCFs ran with the unrolled kernels' tiles alone. The generic kernel's cut gains
  another 4 ms per def2-SVP build, and 0.09 s per def2-TZVP build.
- **Exactness:** same energies to the printed digits, and the same cycle counts. J is within 9.9e−13 of part 21,
  for values up to 35.
- **Against the prediction:** part 18 predicted −0.15 to −0.2 s per def2-SVP cycle and −0.3 s at def2-TZVP. The
  measured gains are −0.31 s and −0.55 s. Counting idle SMs missed the imbalance within launches.

### An out-of-bounds read, found and fixed before the write-up
- **The bug:** after a cut, `md_j_grid_x` chose `gridDim.x` = min(nbatch, ⌈want/grid_y⌉). The kernels then take
  tiles of ⌈nbatch/gridDim.x⌉ batches, which can leave blocks past the last tile.
  - Example: 100 batches in 43 blocks gives tiles of 3, so blocks 34–42 get none.
  - Such a block read `q_cond_ij[task_ij0]` past the array's end before returning. If the value it read did not
    screen it out, it added zeros to J.
  - The results were right, but the read is undefined.
- **How it was found:** reading the generated launcher for this write-up.
  - `compute-sanitizer --tool memcheck` then caught it in the first launch, (ps|ss): a read 93 bytes past the (ps)
    pairs' 19,620-byte `q_cond`.
  - CuPy's memory pool had to be off, so that every array is its own allocation.
- **The fix:** `md_j_grid_x` launches ⌈nbatch/t⌉ blocks, with t = ⌈nbatch/g⌉.
  - The kernels compute the same t, and every block has a tile: ⌈n/⌈n/t⌉⌉ = t when t = ⌈n/g⌉.
  - memcheck now reports 0 errors at def2-SVP and def2-TZVP, for 1 and 2 densities.
  - The J times and values are as before.
- **The generic kernel was not affected:** `MD_build_j` derives its grid from the tile.

### Unit tests
- **All pass on each tree** (the unrolled tiles; with the generic cut; and the fixed final tree):
  - `test_scf_j_engine.py` (8) and `test_scf_jk.py` (11);
  - `test_rks.py` (17, 1 skipped) and `test_uks.py` (10);
  - `test_tdrks.py` (28).

### Other cards
- `md_j_grid_x` and `_fill_sms_tilex` read the SM count from the device.
- With fixed tiles, cards with 40–132 SMs would have had most of their SMs idle in a caffeine-sized J build: part 18
  found 5–60% filled. They should gain more than this card. The A100/H100 suite would measure it.

## GPU4PySCF investigation, part 23: generated J kernels for the f-function classes (node1), 2026-11-02
Fourth of the approved items (part 18's option 6).
- **Commit:** gpu4pyscf `exp/prim-screen` 4d3d6fe (`generated_md_j.cu`, from `exp_prim_screen.py --gen-j`).
- **Tools:**
  - `gen_md_j.py`, the generator;
  - `ncu_j_class.py`, which puts the J launches of chosen classes in the profiler range;
  - `ncu_source_regions.py --j`, which splits J kernels into the Boys function, the R tensor, the contraction and the
    rest;
  - `j_exact_check.py`, which compares J matrices with PySCF's unscreened J on the CPU.
- **Data:** `p23_j_generated.txt`.

### Where the J kernels spend their instructions (source-level profile, def2-TZVP, part 22)
- **The generic kernel** (`md_j_1dm_kernel`, here (fs|dp), (fp|dp), (fd|dp)):
  - FP64 is 10% of its instructions; its FP64 pipe is 61–66% busy.
  - The R tensor takes 32–37% of its instructions and the contraction 51–54%, most of it integer address arithmetic
    from index tables (IMAD, ISETP, MOV, BRA).
  - The R tensor also has half of its stall samples, at the barriers between recursion levels.
- **The Boys function** (`gamma_inc.cu`), in the unrolled kernels:

  | class | (ss\|ss) | (ps\|ss) | (ps\|ps) | (ds\|ps) | (dp\|ps) | (dp\|ds) |
  |---|---|---|---|---|---|---|
  | Boys share of FP64 instructions | 60% | 81% | 72% | 61% | 51% | 36% |
  | active lanes in it | 1.00 | 0.40 | 0.36 | 0.33 | 0.32 | 0.30 |

  - The series branch (t < m/2 + 1/2) is taken by 6–12% of lanes. Its loop divides once per pass (`x *= t / bi`,
    about 20 passes), while the rest of the warp waits. That one line is 18–30% of all instructions in md_j_1_0 to
    md_j_3_2.
  - The erf branch (`SQRTPIE4 / tt * erf(tt)`) is 49% of the FP64 work in (ss|ss) and 19% in (ps|ss).
  - Not changed here: the low-order classes are not on the approved list, and the change would alter rounding. It is
    proposed below.

### The generator (`gen_md_j.py`)
- **Frame:** that of the unrolled kernels.
  - 16 × 16 threads, one (bra pair, ket pair) quartet per thread.
  - Run-time bra tiles (part 22) and TILEY batches of 16 ket pairs.
  - The same screening, reductions and atomics.
- **Boys function:** into a local array, which stays in registers; the unrolled kernels use shared memory.
- **R tensor:** the McMurchie–Davidson recursions, z first, then y, then x, column (u, v) by column.
  - Each R⁽⁰⁾_tuv is contracted as soon as it exists, into both sides' accumulators:
    - J_kl[k] += R[i+k]·D_ij[i], with the bra density from shared memory, reduced over the 16 bra lanes per quartet;
    - J_ij[i] += R[i+k]·D_kl[k], with the ket density in registers and the phase (−1)^|k| folded in.
  - The recursion path is the same as the generic and unrolled kernels': x if t > 0, else y, else z.
  - Only 15 (order 6) to 32 (order 9) intermediates are live at once. The unrolled kernels instead keep the whole
    R tensor live until the end of the quartet: md_j_3_2 holds 56 R values and needs 216 registers.
- **Registers:** the accumulators dominate, nf3(lij) + 2·nf3(lkl) doubles. In ptxas -v at sm_75:
  - (3,3) and (4,2) use 254 registers without spills.
  - (5,1) and (3,4) spill 80 B, (4,3) 172 B, (5,2) 440 B and (4,4) 1.1 KB.
  - (5,3) and (6,0)–(6,2) spill 0.9–2.4 KB, (5,4) and (6,3) 4–7 KB, (5,5) and (6,4) 13 KB.
  - (6,5) spills 38 KB and (6,6) 104 KB.
  - Reading the ket density from memory at each use instead of registers changed nothing: ptxas already reloads it.
- **Dispatch:** `md_j_generated()` is tried by `MD_build_j` after `md_j_unrolled()`, for one density.

### Per class (def2-TZVP, ncu GPU time; generic → generated)

| class (lij, lkl) | time | FP64 pipe | warp instructions |
|---|---|---|---|
| (fs\|dp) (3,3) | 166 → 78 ms | 61 → 91% | 1.71 → 0.21 G |
| (fp\|ds) (4,2) | 161 → 71 ms | 57 → 91% | 1.52 → 0.19 G |
| (fd\|ps) (5,1) | 140 → 68 ms | 56 → 90% | 1.22 → 0.18 G |
| (fp\|dp) (4,3) | 129 → 69 ms | 66 → 92% | 1.44 → 0.17 G |
| (fd\|dp) (5,3), 1.3 KB spills | 88 → 38 ms | | 0.88 → 0.09 G |
| (fp\|fp) (4,4), 1.1 KB spills | 59 → 26 ms | | 0.66 → 0.06 G |
| (ff\|fs) (6,3), 7 KB spills | 22 → 13 ms | | |
| (ff\|fd) (6,5), 38 KB spills | 11 → 15 ms | | |
| (ff\|ff) (6,6), 104 KB spills | 2 → 7 ms | | |

- **All 32 classes of order ≥ 6:** 1.96 s → 0.99 s. The classes of order 6–8 run 1.6–2.4× faster, and those of
  order 9–10 1.1–2.0×.
- **The two exceptions:** (6,5) and (6,6) ran slower than the generic kernel, so they stay generic (13 ms).
- **FP64 work is 12–17% lower:** there are no int8 phases or recursion factors to convert and multiply.

### Exactness
- **Against part 21,** J moves by up to 7.3e−12 (values up to 35.5), where part 22's reordering moved it by 9.6e−14.
  The arithmetic of each quartet now differs (the order of its sums and the pairing of FMAs), not only the order of
  the atomic adds.
- **Against the exact J,** the generated kernels are as close or closer:

  | caffeine | max error | RMS error | E_J error | elements with error > 1e−12 |
  |---|---|---|---|---|
  | def2-TZVP, part 21 | 1.55e−11 | 7.65e−13 | −9.55e−12 Eh | 10,518 |
  | def2-TZVP, part 23 | 1.55e−11 | 7.30e−13 | −9.35e−12 Eh | 9,524 |
  | def2-SVP, part 21 | 6.16e−12 | 4.17e−13 | −5.85e−12 Eh | 1,678 |
  | def2-SVP, part 23 | 6.16e−12 | 4.20e−13 | −5.73e−12 Eh | 1,682 |

  - The exact J is PySCF's on the CPU without screening, which takes 11 s at def2-TZVP. The largest error, common
    to both, is screening.
  - The elements that moved most are those where the generic kernel was furthest off. For example, a d–d element of
    atoms 11 and 13, 11.4 bohr apart: exact 1.3050e−10, generic −7.9e−12, generated −1.2e−12. The likely cause is
    the generic kernel's screening by batches of its own size, but that was not checked.
- **SCFs:** same energies to the printed digits and the same cycle counts.
- **compute-sanitizer memcheck:** 0 errors at def2-TZVP.

### Timings (GTX 1650 Super; part 22, then part 23)

| caffeine | J at a fixed density | J per SCF cycle | SCF |
|---|---|---|---|
| def2-TZVP PBE | 4.870 → 3.892 s (−20%) | 3.665 → 2.945 s | 86.71 → 73.86 s (−15%) |
| def2-SVP PBE | 0.500 → 0.490 s | 0.376 → 0.367 s | 15.10 → 14.90 s |
| def2-SVP B3LYP | | 0.384 → 0.376 s | 30.40 → 30.27 s |

- **def2-SVP gains little:** its only classes of order ≥ 6 are (dp|dp) and (dd|·), about 30 ms per build.
- **Several densities are unchanged:** UKS and response J (def2-TZVP with 2 densities: 7.295 s, as before) keep
  `md_j_4dm_kernel` for these classes. A multi-density variant would multiply the accumulators, which already set
  the register limit.

### Unit tests
- **17-class build:** `test_scf_j_engine.py` (8), `test_scf_jk.py` (11), `test_rks.py` (17, 1 skipped),
  `test_uks.py` (10) and `test_tdrks.py` (28) pass.
- **Final 15-class build:** the J-engine tests pass. It differs only in sending (6,5) and (6,6) back to the generic
  kernel.

### Other cards
- **Fast FP64:** the generic kernel executed 8× the instructions for the same FP64 work. Where FP64 is fast (A100,
  H100), those instructions bound the time, so the generated kernels should gain more there than this card's 2×.
- **Spills:** ptxas allocates registers per architecture, so the spills, and the choice to keep (6,5) and (6,6)
  generic, would need checking on sm_80/sm_90.

### Proposed next (not approved): the Boys function
- **Division-free series:** the series loop and the downward recursion can multiply by tabulated reciprocals
  1/(m + k + 1/2) instead of dividing. That is the same arithmetic up to rounding, about 1e−16 relative in F_m.
- **erf skip:** erf(√t) is 1.0 in double precision once t is larger than about 36–49. Skipping it there is
  bit-exact if CUDA's erf returns exactly 1.0 there, which needs checking.
- **What it would gain:** the series line alone is 18–30% of the instructions of the low-order unrolled kernels. Those
  kernels make up about 80% of a def2-TZVP J build and nearly all of a def2-SVP one.
- **How to check it:** `j_exact_check.py` measures exactly this kind of rounding-level change.

## GPU4PySCF investigation, part 24: the J engine's nuclear gradient for pure functionals (node1), 2026-11-02
Fifth and last of the approved items (part 18's option 7).
- **Commits:** gpu4pyscf `exp/prim-screen` 2536863 (`MD_build_j_ip1`, `md_j_grad.cu` and `generated_md_j_ip1.cu`,
  from `exp_prim_screen.py --j-grad on --gen-j-ip1`); `perf` 6011265 (`j_engine._VHFOpt.get_ej_ip1` and the
  dispatch in `grad.rhf.Gradients.jk_energy_per_atom`), merged into `exp/prim-screen` 0f3c06d.
- **Tools:**
  - `j_grad_proto.py`, the prototype, which compares with the Rys gradient at a fixed density;
  - `grad_jengine_check.py`, which compares full gradients by both paths at one SCF;
  - `j_grad_exact.py`, which compares with PySCF's unscreened `int2e_ip1` on the CPU;
  - `ncu_parts.py --part jgrad` and `j_memcheck.py --grad`.
- **Data:** `p24_j_grad.txt`.

### Where the gradient spent its time (part 23)
- **The two-electron term dominated:** 2.50 of 3.04 s (82%) of a PBE/def2-SVP gradient, and 26.28 of 27.21 s
  (97%) at def2-TZVP.
- **It ran the Rys kernel even without exchange:** for pure functionals `jk_energy_per_atom` called
  `RYS_per_atom_jk_ip1` with k_factor 0, through a Rys optimizer built only for it. The SCF's J-engine optimizer was
  already there.

### Method
- **The pair derivatives:** a pair's charge distribution G_i G_j moves with its centers as
  ∂/∂A_x (G_i G_j) = 2a G_{i+1_x} G_j − i_x G_{i−1_x} G_j, and likewise for B. Its Hermite expansion reaches one
  order more than the pair's.
- **The gradient:** E_J = 2 Σ_P D^P·V^P over the J engine's unique pairs, so dE_J/dA = 4 Σ_{P∋A} D_x^{P,A}·V^P.
  - V^P is the pair's Hermite potential to order lij+1.
  - D_x^{P,A} is its derivative Hermite density, built from the E coefficients of the shifted pairs.
- **`MD_build_j_ip1`:** `MD_build_j` with lshift = 1.
  - It first tries the gradient's own kernels (`md_j_generated_ip1`), in which R runs to order L+1.
    - The bra potential to lij+1 comes from the ket density to lkl.
    - The ket potential to lkl+1 comes from the bra density to lij.
    - They come from `gen_md_j.py`'s new `g` specs: 26 classes, (0,0) to (6,3).
  - Otherwise it runs the J kernels with both orders raised and the densities zero-padded. Those take R one order
    higher and spend half of their contraction on zeros.
  - The pair data, the screening and the tasks are the J build's.
- **`Rt_ip1_dot_dm`** (`md_j_grad.cu`): one thread per pair, 12 ms at def2-TZVP.
  - It builds the E coefficients up to (li+1, lj+1, lij+1).
  - It contracts the six derivative densities with V^P and the density, and adds the results to the two atoms.
- **Dispatch:** `get_ej_ip1` runs when k_factor is 0, omega is 0, the library has the functions, and no shells lie
  beyond LMAX.
  - It takes the total density (the sum over spins for UKS), symmetrized; E_J depends only on the symmetric part.
  - It reuses the SCF's `_opt_jengine`.
- **The constant 4:** the prototype measured it as exactly 4.000000 in every component.

### Exactness

| caffeine, Coulomb gradient | max error | RMS error | sum over atoms |
|---|---|---|---|
| def2-SVP, Rys | 7.08e−10 | 2.16e−10 | 5.3e−12 |
| def2-SVP, J engine | 1.62e−10 | 4.44e−11 | 4.8e−14 |
| def2-TZVP, Rys | 1.09e−09 | 3.59e−10 | 1.1e−11 |
| def2-TZVP, J engine | 5.68e−10 | 1.52e−10 | 8.3e−14 |

- **Reference:** the exact gradient from PySCF's `int2e_ip1` on the CPU without screening (8 s at def2-SVP, 121 s at
  def2-TZVP).
- **Result:** the J engine is 2–5× closer to it than the Rys path. It is also translationally invariant to 1e−13,
  where the Rys path is at 1e−11.
- **The two paths:** they differ by up to 6.6e−10 (def2-SVP) and 1.3e−9 (def2-TZVP), on components up to 31.
- **UKS (the caffeine cation, PBE/def2-SVP):** the paths differ by 2.4e−9, all of it the Rys path's error. The
  Rys gradient is 2.4e−9 from the exact one, the J engine 2.4e−11.
- **Several densities:** the J engine needs the total density only, so UKS uses one density as well.

### Timings (GTX 1650 Super)

| caffeine, Coulomb gradient at a fixed density | Rys | raised J kernels | own kernels |
|---|---|---|---|
| def2-SVP | 2.489 s | 1.004 s | 0.718 s (3.5×) |
| def2-TZVP | 26.17 s | 8.749 s | 5.879 s (4.45×) |

| caffeine, full gradient at one SCF | Rys (part 23) | part 24 |
|---|---|---|
| PBE/def2-SVP | 3.04 s | 1.26 s (2.4×) |
| r2SCAN/def2-SVP | 3.47 s | 1.69 s |
| cation UKS PBE/def2-SVP | 3.30 s | 1.61 s |
| PBE/def2-TZVP | 27.23 s | 6.77 s (4.0×) |

- **Where the time goes now:** in the def2-SVP PBE gradient the two-electron term takes 0.72 s of 1.26 s, and the
  XC term 0.47 s.
- **Per class** (def2-TZVP, ncu): every class with its own kernel beats the raised path, even with spills of up to
  30 KB.
  - FP64 work falls from 653 to 391 GFLOP and GPU time from 8.75 to 5.88 s.
  - (6,4) to (6,6) keep the raised path: 77 ms.

### Unit tests and memcheck
- **All pass on the final tree:**
  - gradients: `test_rks_grad.py` (15), `test_uks_grad.py` (12), `test_grid_response.py` (7),
    `test_tdrks_grad.py` (7), `test_vv10_grid.py` (20);
  - J engine: `test_scf_j_engine.py` (8), `test_scf_jk.py` (11);
  - DFT: `test_rks.py` (17, 1 skipped), `test_uks.py` (10).
- **J builds:** unchanged, within 7.1e−15 of part 23's J at the same speed.
- **A use-after-free, found by memcheck and fixed before the commit:**
  - The first version passed `cp.asarray(ao_loc).data.ptr` to `Rt_ip1_dot_dm` inline, so the temporary array was
    freed before the asynchronous kernel read it.
  - CuPy's pool kept the memory, so the results were right, but memcheck (pool off) reported invalid 4-byte reads
    at `md_j_grad.cu`:67.
  - Holding the array until the kernel has run gives 0 errors at def2-SVP and def2-TZVP, with the same gradient
    (3.9e−14).

### Other cards
- **Same structure as the J build:** the gradient runs the J build's tasks, tiles and kernels. Parts 22 and 23's
  notes on SM count and FP64 rate apply to it too.

## GPU4PySCF investigation, part 25: the MD J engine's Boys function without divisions (node1), 2026-11-02
Approved by the user after part 24 ("look into the boys function and the VV10 symmetric pair"); proposed in part 23.
- **Commit:** gpu4pyscf `exp/prim-screen` 0faf2ef (`gvhf-rys/gamma_inc.cu`, from `exp_prim_screen.py --boys new`).
- **Tool:** `boys_check.cu`. It checks CUDA's erf at large arguments, compares the old and new functions in ulps,
  and times both.
- **Data:** `p25_boys.txt`.

### Change (`eval_gamma_inc_fn`, used only by gvhf-md: the J build, its gradient, DF int3c2e, PBC J)
- **Series branch** (t < m/2 + ½): the loop divided once per term (`x *= t / bi`, about 20 terms), and the downward
  recursion divided once per step.
  - Both now multiply by 1/(n + ½), from a 96-entry table in constant memory.
  - All lanes in the loop read the same index, so the reads are broadcast.
  - The terms shrink at least twofold per step (t/(k + ½) < ½), so the index stays below m + 55.
- **erf branch:** skips `erf(√t)` for t ≥ 49, where CUDA's erf returns exactly 1.0. `boys_check.cu` found no
  exception among 2³⁰ points of [7, 40]; erfc(7) = 4e−23.

### Exactness (`boys_check.cu`, m = 0–18, 2²² values of t in [0, 80))
- **Unchanged to the bit:** the tiny-t, erf and erf-skipped branches.
- **Series branch:** F_n differs by at most 3 (m = 1) to 8 (m = 18) ulps, about 1e−15 relative. That is the rounding
  of t·(1/b) against t/b, summed over the series and carried down the recursion.
- **J:** within 7.1e−15 of part 24's J, the same as the noise between two runs of part 24 itself.
- **Against the exact J:** errors identical to part 24's to every printed digit (RMS 7.30e−13 at def2-TZVP,
  4.20e−13 at def2-SVP). The J-engine gradient's errors are unchanged too.
- **SCFs:** same energies to the printed digits, and the same cycle counts.

### Timings (GTX 1650 Super; part 24, then part 25)
| caffeine | part 24 | part 25 |
|---|---|---|
| J at a fixed density, def2-SVP | 0.488 s | 0.381 s (−22%) |
| J at a fixed density, def2-TZVP | 3.890 s | 3.163 s (−19%) |
| J-engine Coulomb gradient, def2-SVP | 0.718 s | 0.578 s |
| J-engine Coulomb gradient, def2-TZVP | 5.84 s | 4.99 s |
| SCF PBE/def2-SVP (J per cycle) | 14.90 s (0.367 s) | 13.41 s (0.286 s) |
| SCF B3LYP/def2-SVP | 30.16 s | 29.00 s |
| SCF PBE/def2-TZVP (J per cycle) | 73.88 s (2.946 s) | 63.85 s (2.399 s) |
| PBE gradient, def2-SVP / def2-TZVP | 1.26 s / 6.82 s | 1.12 s / 5.93 s |

- **Per class (def2-TZVP, ncu):** the low-order classes gain most, (ps|ss) 363 → 270 ms (−26%) and (ds|ss),
  (pp|ss), (dp|ss) −27 to −28%. The higher classes gain 8–15%, since the Boys function is a smaller share there.
  The whole build drops from 3.91 to 3.18 s of GPU time, with warp instructions down from 12.3 to 9.95 G.
- **The microbenchmark** (`boys_check.cu`) puts one evaluation at 1.3–2.2× faster. Examples: m = 6 with t in
  [0, 4] (all series) 3.75 → 1.87 ns; t in [0, 200] 2.19 → 1.46 ns.

### Unit tests and memcheck
- **All pass:** `test_scf_j_engine.py` (8), `test_scf_jk.py` (11), `test_rks.py` (17, 1 skipped), `test_uks.py` (10),
  `test_rks_grad.py` (15), `test_uks_grad.py` (12), `test_df_int3c2e.py` (15) and `test_pbc_scf_j_engine.py` (12).
- **memcheck:** 0 errors for the J build and the J gradient at def2-SVP.

### Not done
- **The quartet prefactor:** `fac / (aij*akl*sqrt(aij+akl))` and `aij*akl/(aij+akl)` cost two divisions and a
  square root per quartet: 33% of (ss|ss)'s FP64 work and 10–13% of the other low-order classes'.
  - With 1/aij and 1/akl kept beside the pair data, one reciprocal and one square root would do.
  - That means changing every unrolled kernel's shared-memory layout, so it is left as an option.

## GPU4PySCF investigation, part 26: VV10's Fock kernel over each pair of grid points once (node1), 2026-11-02
Approved with part 25; proposed in part 20, where VV10 was 93% of a B97M-V SCF.
- **Commit:** gpu4pyscf `exp/prim-screen` a837bd7 (`gdft/vv10.cu`, from `exp_prim_screen.py --vv10 sym`).
- **Tools:**
  - `vv10_check.cu`: the original, a reduction variant and the rotation variant on synthetic data, and a long-double
    reference;
  - `vv10_at_dm.py`: `nr_nlc_vxc` at a fixed density, with memcheck mode.
- **Data:** `p26_vv10.txt`.

### Change
- **The original:** `VXC_vv10nlc_fock_eval_UWE` summed over all ordered pairs of grid points, about 25 FP64
  instructions per pair including a reciprocal.
- **What is symmetric:** Φ_ij = −1/(g_ij g_ji (g_ij + g_ji)), r_ij² and the reciprocal. U and W differ between the
  two sides only through g_ij against g_ji.
- **The new kernel evaluates each unordered pair once and adds to both points,** about 33 instructions per pair.
  - Tiles are 128 points. A block takes one I tile against 4 tiles J ≥ I.
  - In a warp each lane keeps its i and meets the 32 j's of a chunk in turn: at step s, j = (lane + s) mod 32, read
    from shared memory.
  - The j side's three sums travel with their j to the next lane, one shuffle per sum per step. After 32 steps each
    sum is back on its lane, complete for the warp's 32 i's.
  - U, W and E are summed with atomics, then scaled.
  - Diagonal tiles take j > i, and the i = j term on the i side only.
- **A first attempt failed:** reducing the j side over the warp per j made every lane execute 15 FP64 adds and 30
  shuffles per pair. It was 1.05× faster, against 1.43× for the rotation.

### Exactness
- **The terms are the same;** only the sums are shorter.
- **On 60,000 synthetic points** against a long-double reference, the new kernel's errors are 10–40× smaller than
  the original's sequential sums: U 3.5e−15, W 1.8e−15, E 1.8e−15, against 1.4e−13, 1.8e−14 and 2.1e−14.
- **Caffeine:** the NLC energy agrees with the original to 4.1e−15 (0.385229398810) and the potential matrix to
  2.2e−16 (values up to 4.7e−3).
- **SCF B97M-V/def2-SVP:** the same energy, −679.7292741775 Eh, and the same 15 cycles.

### Timings (GTX 1650 Super; caffeine def2-SVP, B97M-V, 294,912 NLC grid points; part 25, then part 26)

| | part 25 | part 26 |
|---|---|---|
| `nr_nlc_vxc` at a fixed density | 29.58 s | 21.16 s (1.40×) |
| gradient: `get_nlc_exc` | 29.76 s | 21.33 s |
| gradient: `get_nlc_exc_full_response` | 66.77 s | 55.45 s |
| SCF (15 cycles) | 496.0 s | 360.6 s (−27%) |

- **The rest of the full-response gradient's NLC time** is the grid-response kernel, unchanged here (see Not done).
- **Tests:** `test_vv10_grid.py` (20) runs in 443 s instead of 598 s. It passes, as do `test_numint.py` (24,
  including `_vv10nlc` against PySCF), `test_rks.py` (17, 1 skipped) and `test_uks.py` (10).
- **memcheck:** 0 errors (benzene).

### Not done
- **The grid response's own all-pair kernel** (`vv10_grad_eval_E_grid_response_offdiagonal`): about 34 s, the rest
  of the full-response gradient's NLC time. Done in part 28.
  - Its pair factor is symmetric too.
  - But it writes per-(atom, point) sums for batches of points, so using the symmetry means restructuring that
    driver.
- **The Hessian's VV10 kernels** (`vv10_hess_eval_UWABCE` and the f_t kernels) are all-pair loops of the same kind. Done in part 29.

## GPU4PySCF investigation, part 27: the J kernels' quartet prefactor without divisions (node1), 2026-11-02
Approved with parts 28–29 ("Let's work on all of those"); found in part 25.
- **Commit:** gpu4pyscf `exp/prim-screen` 9835bad (`exp_prim_screen.py --j-prefactor rsqrt`: the unrolled J kernels
  patched, the generated ones written by `gen_md_j.py --prefactor`).
- **Data:** `p27_prefactor.txt`.

### Change
- **What each quartet did:** it took `fac / (aij*akl*sqrt(aij+akl))` and `aij*akl/(aij+akl)`, two divisions and a
  square root.
- **What it does now:**
  - The pair caches keep 1/aij (a fifth row of Rp, 16 doubles) and 1/akl (a fifth row of Rq, the ket tile's size),
    computed once per pair.
  - The quartet takes one `rsqrt(aij + akl)` (within 1 ulp): theta = aij·akl·rs², and fac ×= (1/aij)(1/akl)·rs.
- **The patch, per kernel** (12 + 11 unrolled kernels, matched and asserted):
  - Everything after the caches moves up: the density cache, the Boys buffer and the zeroing loop's bound.
  - Each launch's shared memory grows by 16·TILEY + 16 doubles; the largest is 57 KB.
  - The generated kernels (J and gradient) get the same layout from the generator. The generic kernels keep the old
    code.
- **The 48 KB limit:** a launch above 48 KB of dynamic shared memory needs `cudaFuncSetAttribute`. The unpatched
  launchers call it only where they were already above that.
  - With the range-separated buffer (omega < 0), `md_j_4dm_3_1` grew from 48,640 to 49,536 bytes and failed with
    "invalid argument" in `test_j_engine_multiple_dms`.
  - Every launch now sets the attribute.

### Exactness
- **Against part 25's J:** within 1.8e−14 (values up to 35).
- **Against the exact J:** the same errors as before (RMS 7.30e−13 at def2-TZVP, 4.20e−13 at def2-SVP), as are the
  J-engine gradient's.
- **SCFs:** same energies to the printed digits, and the same cycle counts.

### Timings (GTX 1650 Super; part 26, then part 27)

| caffeine | part 26 | part 27 |
|---|---|---|
| J at a fixed density, def2-SVP | 0.382 s | 0.364 s (−5%) |
| J at a fixed density, def2-TZVP | 3.165 s | 3.066 s (−3%) |
| J with 2 / 4 densities, def2-SVP | 0.534 / 0.828 s | 0.517 / 0.811 s |
| J-engine gradient, def2-SVP / def2-TZVP | 0.578 / 4.958 s | 0.561 / 4.896 s |
| SCF PBE/def2-SVP, B3LYP/def2-SVP | 13.42 s, 28.96 s | 13.21 s, 28.69 s |
| SCF PBE/def2-TZVP (J per cycle) | 63.81 s (2.396 s) | 62.49 s (2.325 s) |

- **Per class (def2-TZVP, ncu):** (ps|ss) 270 → 251 ms, with its FP64 work 16% lower. (ds|ss) and (pp|ss) are −5%,
  the others −1 to −3%. The build drops from 3.18 to 3.08 s of GPU time, with FP64 work 223 → 211 GFLOP.
- **Smaller than the FP64 count suggested:** after part 25 the low-order kernels are still the Boys function's.
  Their instruction count fell 4–7%.

### Unit tests and memcheck
- **All pass:** `test_scf_j_engine.py` (8), `test_scf_jk.py` (11), `test_rks.py` (17, 1 skipped), `test_uks.py` (10),
  `test_rks_grad.py` (15), `test_uks_grad.py` (12), `test_tdrks.py` (28) and `test_tduks.py` (20). The J-engine test
  passed only after the attribute fix.
- **memcheck:** 0 errors for J, J with 2 densities, and the J gradient.

## GPU4PySCF investigation, part 28: VV10's grid-response gradient term over each pair of points once (node1), 2026-11-02
Approved with parts 27 and 29 ("Let's work on all of those"); left over from part 26.
- **Commits:** gpu4pyscf `exp/prim-screen` 397ebae (`gdft/vv10.cu`, from `exp_prim_screen.py --vv10 sym`, which now
  also writes the new kernel and its entry) and `perf` f63f97d (`grad/rks.py`), merged as 1a034c1.
- **Tools:**
  - `vv10_grid_check.cu`: the original kernel with the driver's post-processing, the new kernel, and a long-double
    reference, on synthetic points grouped by atom;
  - `vv10_at_dm.py --grad`: `get_nlc_exc_full_response` at a fixed density, with memcheck mode.
- **Data:** `p28_vv10_grid.txt`.

### Change
- **What the full-response gradient did** (`get_nlc_exc_full_response`, the term from the grid points' own motion):
  - `vv10_grad_eval_E_grid_response_offdiagonal` filled E_Bgr[B][i] = 1.5 Σ_{j on B} ρw_j Φ_ij f_ij (r_i − r_j) for
    every atom B ≠ atom(i) and every point i, in batches of points (an natm × 3 × batch array).
  - Python set each point's own-atom entry to minus the sum of the others, one atom at a time, and took
    de[B] = Σ_i ρw_i E_Bgr[B][i].
  - Every ordered pair of points was evaluated once.
- **The identity:** K_ij = ρw_i ρw_j Φ_ij f_ij is symmetric. With that diagonal, de[B] = 3 Σ_{j on B} T_j, where
  T_j = Σ_{i on another atom} K_ij (r_i − r_j).
- **What it does now:** `VXC_vv10nlc_grad_grid_response_T` takes each unordered pair once with part 26's rotation
  scheme.
  - Each pair adds K_ij (r_i − r_j) to T_j and subtracts it from T_i.
  - Pairs on the same atom are skipped through each point's atom index (padding gets atom −2).
  - Python sums 3·T per atom with `bincount`.
  - There is no natm × 3 × N array, no batching and no diagonal fix-up.
- **Fallback:** the old path stays when the library lacks the entry (`perf` with the wheel's libraries).

### Exactness
- **Prototype** (60,000 points on 24 atoms): max |Δde| 2.2e−13, with |de| up to 15.9. Against long double, the
  original's error is 2.2e−14 and the new kernel's 3.1e−15 (relative).
- **Caffeine def2-SVP, B97M-V, at a B3LYP density:** max |Δde| 1.4e−17, with |de| up to 2.1e−3.

### Timings (GTX 1650 Super; caffeine def2-SVP, B97M-V, 294,912 NLC grid points; part 27, then part 28)

| | part 27 | part 28 |
|---|---|---|
| `get_nlc_exc_full_response` at a fixed density | 55.43 s | 41.54 s (−25%) |
| the same in `nlc_grad_time.py` (PBE orbitals) | 55.03 s | 41.44 s |
| the kernel alone (prototype, 60,000 points; the original with its fix-up) | 1807.1 ms | 1050.8 ms (1.72×) |

- **What is left of the 41.5 s:** the U, W, E sums by part 26's Fock kernel (about 21 s, as in `get_nlc_exc`), the
  grid response's pair term (about 20 s, down from 34 s), and the AO-side and weight-derivative terms.

### Unit tests and memcheck
- **All pass:** `test_vv10_grid.py` (20, 439 s against 443 s; its molecules are small),
  `test_grid_response.py` (7), `test_rks_grad.py` (15) and `test_uks_grad.py` (12).
- **memcheck:** 0 errors (`get_nlc_exc_full_response`, benzene, core guess).

## GPU4PySCF investigation, part 29: the Hessian's VV10 kernels with more trials per pair evaluation (node1), 2026-11-02
Approved with parts 27 and 28 ("Let's work on all of those").
- **Commit:** gpu4pyscf `exp/prim-screen` b03af79 (`gdft/vv10.cu`, from `exp_prim_screen.py --vv10-hess wide`).
- **Tools:**
  - `hess_nlc_parts.py`: a VV10 Hessian with synchronizing timers around its steps, the VV10 parts and every libgdft
    VV10 entry (with its grid and trial counts), and a memcheck mode (water, small grids);
  - `vv10_ft_check.cu`, `vv10_uwabce_check.cu`, `vv10_euw_w1_check.cu`: each kernel's original against the new
    version on synthetic data, with long-double references where the arithmetic changes.
- **Data:** `p29_vv10_hess.txt`.

### Where the time went
Benzene def2-SVP, B97M-V, RKS without grid response (the default), on part 28's build (GTX 1650 Super). The NLC grid
has 143,616 points, 125,886 after screening.
- **The Hessian took 1222.7 s** (the SCF before it 54.7 s), and VV10 took 1138 s of it (93%):
  - f_t, 980 s (80%): 136.5 s in the energy term (`_get_enlc_deriv2`, 36 trials), 136.4 s in H1
    (`_get_vnlc_deriv1`, 36) and 707.4 s in the CPHF (6 Krylov cycles, 36 down to 7 trials);
  - UWABCE, 80.3 s: 8 calls, 6 of them in the CPHF, which recomputes these ground-state sums every cycle;
  - EUW_with_weight1, 66.6 s (H1, 36 derivatives), and the EUW grid response, 11.2 s (H1).
- **`_get_vnlc_deriv1` sets `grid_response = True`** whatever the Hessian's setting. So its grid-response kernels
  always run, and its f_t inputs differ from the energy term's: there is no duplicate call to share.

### Change
- **f_t** (`vv10_hess_eval_f_t_offdiagonal_kernel`, the response to trial densities):
  - For each point i and trial t it sums w_j M_ij (ρ_t, γ_t)[t][j] over all j. M_ij is a 2×2 pair matrix of one
    division and about 50 other operations; each trial then costs 6 (3 per output).
  - A thread owned one i and 6 trials, so M_ij was evaluated once per 6 trials.
  - Now a thread owns up to 36 trials: the fewest chunks of at most 36, each rounded up to a multiple of 6. w_j is
    folded into M_ij, so each output takes two FMAs per trial.
  - **Unused trial slots are not free:** the predicated-off FP64 instructions still take their issue slots. 36 per
    thread at 9 trials is 0.82× the original; hence the chunks sized to the trial count.
- **UWABCE** (`vv10_hess_eval_UWABCE_kernel`, the ground-state sums): each pair of points once, part 26's rotation with
  six sums instead of three.
- **EUW_with_weight1** (the grid weights' derivatives, 3·natm of them, in `_get_vnlc_deriv1`): the same kernel with
  up to 24 derivatives per thread instead of 6 (three sums each, so 36 would not fit in the registers). Only the
  launcher changes; the results are bitwise equal.

### Exactness
- **f_t:** folding w_j in puts two roundings per term into each running sum instead of one.
  - On 20,000 synthetic points the outputs move by at most 2.3e−14 of the largest.
  - Against long double, the largest relative error at 64 sampled (point, trial) pairs grows 2–6×: 7.3e−14 against
    3.3e−14 at 36 trials, 1.1e−13 against 6.1e−14 at 72, and 1.4e−12 against 2.2e−13 at 9 (probably a sample whose
    terms cancel).
  - Wider chunks alone keep the original arithmetic and are bitwise equal, but give 1.86× instead of 2.66×.
- **UWABCE:** 10–100× closer to long double than the original's sequential sums (U 3.5e−15 against 1.4e−13, A 3.4e−15
  against 2.8e−13).
- **EUW_with_weight1:** bitwise equal.
- **The benzene Hessian:** within 5.3e−12 of part 28's (values up to 0.76). The SCF before it does not use these
  kernels: the same energy, −232.0857485935 Eh, and the same 9 cycles.

### Timings
| benzene def2-SVP, B97M-V (GTX 1650 Super) | part 28 | part 29 |
|---|---|---|
| the Hessian | 1222.7 s | 582.9 s (2.10×) |
| energy term (`_get_enlc_deriv2`) | 151.7 s | 64.4 s |
| H1 term (`_get_vnlc_deriv1`) | 236.4 s | 124.0 s |
| CPHF's NLC response (`nr_rks_fnlc_mo`, 6 calls) | 806.8 s | 367.6 s |
| f_t, 8 calls | 980.3 s | 383.7 s (2.55×) |
| UWABCE, 8 calls | 80.3 s | 63.5 s (1.26×) |
| EUW_with_weight1 | 66.6 s | 41.4 s (1.61×) |
| EUW grid response | 11.2 s | 11.2 s |

- **The kernels on synthetic data** (prototypes):
  - f_t: 2.66× at 36 trials, 2.63× at 72, 1.74× at 9 (20,000 points);
  - UWABCE: 1.28× (60,000 points);
  - EUW_with_weight1: 1.63× at 36 derivatives, 1.73× at 72.
- **What is left of the 583 s:** f_t 384 s (66%), UWABCE 64 s, EUW_with_weight1 41 s, the EUW grid response 11 s,
  and 83 s outside VV10.
- **f_t is near its floor:** each pair still costs 4 FMAs per trial, plus its matrix (about 59 operations) once per
  chunk of up to 36 trials. At 36 trials that is about 1.4× the trial work alone.

### Unit tests and memcheck
- **All pass:** `test_vv10_hessian.py` (14, 605 s), `test_tdrks_vv10.py` (6) and the two VV10 tests of
  `test_polarizability.py`.
- **memcheck:** 0 errors.
  - The three prototypes ran on 1000 points with 40 trials or derivatives, so the last chunk is partial.
  - A water Hessian ran on small grids, including the CPHF's response.

### Not done
- **The CPHF recomputes the ground-state sums every cycle:** `nr_rks_fnlc_mo` evaluates ρ0 and runs UWABCE on each
  call, 6 times in the benzene Hessian (47.7 s of 583 s after this part; once would save about 40 s). Done in part 30. Computing them once per response function
  is exact, but it changes `nr_rks_fnlc_mo`'s interface and its callers (the Hessian's CPHF, `gen_response` for TDDFT
  and polarizabilities).
- **EUW_grid_response_offdiagonal** (11 s, 1%): a per-(atom, point) layout like the gradient's before part 28.

## GPU4PySCF investigation, part 30: VV10's response, its ground-state part once per solve (node1), 2026-11-02
Proposed in part 29 (Not done); the user approved it after asking how its memory scales.
- **Commits:** gpu4pyscf `perf` eb34eb5 (`hessian/rks.py`, `hessian/uks.py`, `scf/_response_functions.py`), merged
  into `exp/prim-screen` as 04c5428. Python only, so it works with the wheel's libraries too.
- **Tools:** `hess_nlc_parts.py --task tddft|polar` (TDDFT with `exclude_nlc = False`, the static polarizability).
- **Data:** `p30_vv10_resp.txt`.

### Change
- **What was repeated:** `nr_rks_fnlc_mo` (VV10's term of the CPHF and TDDFT response) runs once per Krylov or
  Davidson cycle. On each call it evaluated ρ0 and ∇ρ0 on the NLC grid (a pass over the AOs), ω, κ and their
  derivatives, and the all-pair U, W, A, B, C kernel, all of which depend only on the ground state.
- **The split:** `get_nlc_response_ground_state` builds that part, an `NLCResponseGroundState` (a named tuple of
  the masked grid, ρ, ∇ρ, ω, κ and their derivatives, U..C, and one combined factor).
  - `nr_rks_fnlc_mo` and `nr_uks_fnlc_mo` take it as `ground_state`. They build it themselves when it isn't given,
    so other callers see no change.
  - A `kept` list argument builds it on the first call and returns it after.
- **Who keeps it:**
  - `gen_response`'s closures (the orbital Hessian, singlet TDDFT, UKS) keep it from their first call. The triplet
    response has no VV10 term.
  - The RKS and UKS Hessians' `gen_vind` wraps its fx. While fx runs, the kept list sits on the Hessian object,
    where `get_veff_resp_mo` finds it.
  - It can't be an argument: the PCM and SMD Hessians wrap `get_veff_resp_mo` with a fixed signature.
  - IR and Raman call `gen_vind`, so they get it too. Outside fx, `get_veff_resp_mo` builds a fresh one, as before.
- **Memory:** 23 doubles per NLC grid point after screening, plus a 1-byte mask over the full grid.
  - Linear in the number of atoms, about 2 MB per atom at the default NLC grid (about 12,000 points per atom, 88%
    kept). Benzene: 23 MB.
  - Independent of the basis set and of the number of trial vectors.
  - About the size of one trial density's buffers in the same function. The batches are sized from free memory.
  - It is held for one solve.
- **gpu4pyscf's TDDFT leaves VV10's response out by default** (`exclude_nlc = True`, "the nlc contribution is small
  in TDDFT"). For TDDFT this part applies only with `exclude_nlc = False`. The CPHF-based paths (Hessians,
  polarizabilities, IR, Raman) always include VV10's response.

### Exactness
- **The same arrays, computed once instead of every cycle.** The U..C kernel uses atomics, so each evaluation already
  differed from the last at the rounding level.
- **Benzene def2-SVP, B97M-V:**
  - the Hessian is within 3.5e−12 of part 29's (values up to 0.76);
  - the 5 excitation energies are within 1.2e−13;
  - the polarizability is within 1.2e−11 (values up to 74).

### Timings (GTX 1650 Super; benzene def2-SVP, B97M-V, 125,886 NLC points after screening)

| | part 29 | part 30 | U..C kernel calls |
|---|---|---|---|
| the Hessian | 582.9 s | 541.9 s (−7%) | 8 → 3 |
| TDDFT, 5 states, `exclude_nlc = False` | 339.6 s | 259.6 s (1.31×) | 11 → 1 |
| the static polarizability | 300.4 s | 228.3 s (1.32×) | 10 → 1 |

- **The saving is the kernel:** 7.9 s per call, 27% of each TDDFT cycle's VV10 response (5–6 trial vectors per
  cycle) and 27% of the polarizability's (2–3).
- **In the Hessian the trial counts are larger** (up to 36), so f_t dominates each cycle and the saving is 7%.
- **The ground-state AO pass is small:** `get_nlc_response_ground_state` took 8.0 s in all, 7.94 s of it the
  kernel.

### Unit tests
- **All pass:**
  - `test_vv10_hessian.py` (14, 547 s against 605 s);
  - `test_tdrks_vv10.py` (6, 138 s against 158 s);
  - the VV10 tests of `test_polarizability.py` (2), `test_rks_hessian_grid_response.py` (1) and
    `test_uks_hessian_grid_response.py` (2);
  - `test_raman_wb97mv_densityfitting`. The direct-SCF `test_raman_wb97mv` is skipped upstream ("Too slow").

## GPU4PySCF overview: unmodified v1.9.0 against parts 1–30 (node1), 2026-11-02
Asked for by the user ("how much faster different things have become … compared to the unmodified version").
- **Trees:** `gpu4pyscf-base` (tag v1.9.0, built from source with the same toolchain) against the main tree,
  `exp/prim-screen` 04c5428.
- **How:**
  - The same workloads ran back to back, v1.9.0 first, every timed section at 1530 MHz.
  - Each run warms up on water with the same settings, then times the SCF, gradient, Hessian and TDDFT from one
    converged SCF.
  - RKS, `conv_tol` 1e-10, default settings.
- **Tools:** `overview.py`, `overview_table.py`, `grad_at_mo.py`.
- **Data:** `p31_overview.txt`.

| workload | task | v1.9.0 | current | speedup | largest difference |
|---|---|---|---|---|---|
| caffeine def2-svp PBE, 246 AOs | SCF (18 cycles) | 25.2 s | 13.2 s | 1.91× | 9.1e-13 Eh |
|  | gradient | 6.9 s | 1.1 s | 6.25× | 6.8e-10 Eh/bohr (values up to 0.15) |
|  | Hessian | 260.2 s | 159.7 s | 1.63× | 2.5e-11 Eh/bohr² (values up to 1) |
| caffeine def2-tzvp PBE, 494 AOs | SCF (18 cycles) | 104.8 s | 62.6 s | 1.67× | 9.1e-13 Eh |
|  | gradient | 85.7 s | 5.9 s | 14.63× | 1.0e-09 Eh/bohr (values up to 0.14) |
| caffeine def2-svp R2SCAN, 246 AOs | SCF (16 cycles) | 37.1 s | 23.6 s | 1.57× | 1.1e-12 Eh |
|  | gradient | 8.8 s | 1.5 s | 5.73× | 7.8e-10 Eh/bohr (values up to 0.15) |
|  | Hessian | 450.8 s | 211.5 s | 2.13× | 2.1e-11 Eh/bohr² (values up to 1) |
| caffeine def2-tzvp B3LYP, 494 AOs | SCF (15 cycles) | 321.6 s | 185.5 s | 1.73× | 6.8e-13 Eh |
|  | gradient | 89.2 s | 28.9 s | 3.09× | 6.4e-12 Eh/bohr (values up to 0.15) |
| caffeine def2-svp B3LYP (DF), 246 AOs | SCF (15 cycles) | 14.6 s | 10.9 s | 1.34× | 2.3e-13 Eh |
|  | gradient | 3.0 s | 1.8 s | 1.67× | 2.4e-08 Eh/bohr (values up to 0.16) |
|  | Hessian | 199.7 s | 151.5 s | 1.32× | 1.2e-10 Eh/bohr² (values up to 1) |
| caffeine def2-svp B97M-V, 246 AOs | SCF (15 cycles) | 514.4 s | 360.5 s | 1.43× | 1.4e-12 Eh |
|  | gradient | 39.7 s | 22.8 s | 1.74× | 6.9e-10 Eh/bohr (values up to 0.15) |
| benzene def2-svp B97M-V, 114 AOs | SCF (9 cycles) | 78.3 s | 54.4 s | 1.44× | 1.1e-13 Eh |
|  | gradient | 9.4 s | 5.5 s | 1.70× | 1.1e-10 Eh/bohr (values up to 0.0029) |
|  | Hessian | 1244.4 s | 541.6 s | 2.30× | 5.2e-12 Eh/bohr² (values up to 0.76) |
| caffeine def2-svp B3LYP, 246 AOs | SCF (15 cycles) | 57.9 s | 24.4 s | 2.37× | 2.3e-13 Eh |
|  | gradient | 7.1 s | 3.2 s | 2.24× | 2.5e-12 Eh/bohr (values up to 0.16) |
|  | Hessian | 304.2 s | 146.3 s | 2.08× | 1.9e-11 Eh/bohr² (values up to 1) |
|  | TDDFT, 5 states | 70.0 s | 47.8 s | 1.47× | 2.3e-14 Eh |

- **Per SCF cycle:** the cycle counts are identical, so the per-cycle speedups are the same as the totals. For
  example, B3LYP/def2-SVP goes from 3.86 s to 1.63 s per cycle, and PBE/def2-TZVP from 5.82 s to 3.48 s.
- **Opt-in one-pass J+K** (`jk_one_pass = True`, still off by default): the B3LYP SCF is 2.78× (def2-SVP, 20.9 s)
  and 1.87× (def2-TZVP, 172.0 s) faster than v1.9.0. The energies agree to 5.0e−12 and 1.6e−11.
- **Exactness:**
  - SCF energies agree within 1.4e−12 Eh, Hessians within 2.5e−11 (DF 1.2e−10), and excitation energies within
    2.3e−14.
  - Hybrid gradients agree within 6.4e−12.
  - **Pure-functional gradients** (PBE, r2SCAN, B97M-V) differ by 7e−10 to 1e−9. At fixed orbitals the difference
    remains (6.8e−10 for PBE), so it is the code: the J-engine Coulomb gradient (part 24) replaces v1.9.0's screened
    Rys one, and part 24 measured it 2–5× closer to the exact integrals.
  - **The DF gradient** differs by 2.4e−8. At fixed orbitals the code agrees to 7.8e−14. The rest is the DF SCF's
    run-to-run variation: v1.9.0 against itself differs by 1.1e−8 with identical energies.
- **Where the gains come from:**
  - Hybrid SCFs: the K kernels (parts 1–2, 5–7), the J engine (parts 22–27) and the XC part (parts 19–21).
  - Pure-functional SCFs: the J engine and the XC part. VV10: part 26.
  - Pure-functional gradients: the J engine's nuclear gradient (part 24), plus parts 19–20.
  - Hybrid gradients: the derivative kernels (parts 3 and 8).
  - Hessians:
    - the CPHF: one-pass J+K (part 9) and its XC response (part 10);
    - the XC derivative terms (parts 12–14);
    - the generated second-derivative kernels (part 16);
    - VV10 (parts 29–30).
  - DF runs get only the XC changes, so 1.3–1.7×.
- **Found on the way:** GPU4PySCF's TDDFT sizes its trial space from `max_memory`, a CPU-memory setting that
  defaults to 4000 MB.
  - For caffeine/def2-SVP that asks for about 7 GB of GPU memory, so both trees fail on the 4 GB card.
  - The TDDFT rows use `td.max_memory = 1000`.
  - SCF + gradient + Hessian + TDDFT in one process also ran out of memory in both trees, so that workload ran as
    two processes.
- **Not covered here:** UKS, TDDFT gradients, larger systems, and data-center GPUs.
  - The 1650 Super runs FP64 at 1/32 of FP32, so the changes that cut FP64 work (VV10, the Boys function, the J
    prefactor) may give other ratios on an A100 or H100.

## GPU4PySCF check: broken-symmetry singlets (node1), 2026-11-02
The user asked whether symmetry-broken singlets had been validated. They had not.
- **What the earlier UKS checks covered:**
  - doublet cations (α ≠ β, but different electron counts);
  - spin-0 closed shells (α = β);
  - the unit tests.
- **What only a broken-symmetry singlet tests:**
  - shortcuts that take spin 0 to mean α = β;
  - density screening of the two spins' K with one spin's bound. In a broken-symmetry singlet α and β sit on
    different centres.
- **Code reading:** the Python diff since v1.9.0 has no spin-0 shortcut. K's screening bound is
  `condense('absmax', dms)`, the maximum over both spin densities (upstream code, used unchanged).
- **Tools:**
  - `bs_singlet.py`: UKS from a saved guess, the same in every tree; ⟨S²⟩, spin populations of the halves,
    gradient, Hessian, TDA; fixed-orbital comparisons; CPU PySCF mode;
  - `bs_table.py`; `hess_cpu_gpu.py`.
- **Data:** `p32_bs_singlets.txt`.

### Cases
- **Molecules:** twisted ethylene, and two benzyl radicals stacked 3.8 Å apart (28 atoms, 266 AOs: α on one molecule,
  β on the other). Both start from a HOMO/LUMO 45° mix of an RKS B3LYP guess.
- **Methods:** PBE, B3LYP, r2SCAN, B97M-V and DF-B3LYP; SCF, gradient, Hessian, and TDA (5 states) from the reference.
- **Every run reached a genuine broken-symmetry state:** ⟨S²⟩ 1.010–1.100, and spin populations of about ±1.0 on the
  two halves.
  - Both trees, and CPU PySCF, reached the same state in the same number of cycles.

### Current against v1.9.0
- **Energies** within 1.6e−12, **⟨S²⟩** within 4e−13 and **Hessians** within 1.8e−11.
- **TDA excitation energies** within 4e−14.
- **Gradients:**
  - hybrids within 1.6e−12;
  - pure functionals within 1.3e−9: the J-engine Coulomb gradient, which differs from v1.9.0's Rys one at fixed
    orbitals too (part 24);
  - DF 2.5e−9, but 3.2e−14 at fixed orbitals: the DF SCF's run-to-run variation.

### Against CPU PySCF 2.14 (independent)
- **Energies** within 1.6e−11 (B97M-V 1.6e−8). **Gradients at the same orbitals** within 6.6e−10 (B97M-V 6.3e−9, DF
  4.1e−8). **TDA** within 4.5e−7.
- **With each code's own orbitals the gradients differ by up to 1.4e−6.** A broken-symmetry state's soft
  spin-polarization mode lets the two codes' DIIS stop at orbitals that differ at that level within
  `conv_tol_grad`.

### Upstream findings (the same in v1.9.0)
- **GPU4PySCF does not break spin symmetry by default.**
  - `init_guess_breaksym` is 0, where PySCF's is 1.
  - For twisted ethylene, GPU4PySCF's default spin-0 UKS guess did not converge in 200 cycles.
  - With `mf.init_guess_breaksym = True` it converges in 25 cycles to the same broken-symmetry state that PySCF's
    default reaches.
  - **So spin-0 UKS of a diradical in GPU4PySCF needs `init_guess_breaksym = True` (or a broken-symmetry guess).**
- **The Hessian's CPHF tolerance:** GPU4PySCF's `conv_tol_cpscf` defaults to 1e−6, against PySCF's 1e−8.
  - For the broken-symmetry singlet that leaves the Hessian 6.9e−6 from its 1e−10 value; for the triplet, 2.4e−6.
- **PySCF's and GPU4PySCF's Hessians differ at the 1e−5 level for any state.** For example, closed-shell RKS water
  differs by 2.2e−5 with matched CPHF tolerances and grids.
  - Part of it is GPU4PySCF's coarser default `cphf_grids`, (50, 194) SG-1.
  - The rest is not pinned down; it is about 3e−5 relative, or ~0.05 cm⁻¹ in a frequency.
- **The DF UKS Hessian of the 28-atom dimer runs out of the 4 GB card in both trees.**

## GPU4PySCF investigation, part 33: the ωB97M-V SCF, and VV10's Fock kernel with a lean inner loop (node1), 2026-11-02
Asked for by the user ("a deep dive into the SCF procedure of wB97M-V … specifically for the GPU variant").
- **Commit:** gpu4pyscf `exp/prim-screen` 29bfd96 (`gdft/vv10.cu`, from `exp_prim_screen.py --vv10-fock lean`).
- **Tools:**
  - `scf_parts.py` now times VV10 (`nr_nlc_vxc`) as its own part;
  - `vv10_fock2_check.cu`: part 26's kernel against the lean variants, and the library version between markers;
  - `rcp_newton_check.cu`, `rsh_k_split.py`, `nlc_grid_levels.py`.
- **Data:** `p33_vv10_lean.txt`.

### Where the ωB97M-V SCF goes (caffeine def2-SVP, part 30)
- **360 s for 14 cycles, about 25.7 s per cycle:**
  - VV10 20.98 s (87%);
  - the range-separated K 1.68 s (7%);
  - the meta-GGA XC 1.07 s (4%: density 0.34, integration 0.80);
  - J 0.28 s (1%).
- **The NLC grid is the main grid's, level 3** (294,912 points), the same as PySCF's default.
- **The K is already one pass:** `RYS_build_k` evaluates 0.15/r + 0.85·erf(ωr)/r with two sets of Rys roots per
  quartet. That is 1.72× a full-range K (1.713 against 0.998 s).

### Change: VV10's Fock kernel
- **Part 26's rotation kernel ran 78 instructions per pair of grid points, 34 of them FP64.**
  - The diagonal tile's tests (j ≥ i, j > i) branched on every pair; about 17 instructions went to branch bookkeeping.
  - The lane-rotation index took a signed `% 32`, about 7 instructions.
  - g_ij was recomputed in each branch.
- **The lean version:**
  - Off-diagonal tiles (all but 1 in ntiles) run a loop with no tests; the diagonal tile keeps them.
  - The index is `(lane + s) & 31`, and the tile's six values are read as three `double2`.
  - The reciprocal is `rcp.approx.ftz.f64` and two Newton steps, without the IEEE division's slow-path test. It is
    bitwise the correctly rounded 1/x on 2²⁸ values each of [1e−300, 1e300], [1e−3, 1e18] and [1e300, 1e307].
  - The sums are S_E = Σ ρw_j inv and S_U = Σ ρw_j inv² (g_ji g_sum + g_ij g_ji), and S_W likewise with r²; they are
    scaled by 1.5, 1.5 and −1.5.
- **The result:** 46.5 instructions per pair, 28 of them FP64.
  - It is 1.23× faster than part 26 on synthetic data (920 against 1133 ms, 60,000 points), with the same errors
    against long double.
  - Packed loads alone change nothing on this FP64-bound card (949 against 948 ms). They reduce the instruction count,
    which matters where issue rather than FP64 is the limit.

### Exactness
- **The NLC energy** at a fixed density is identical to 12 digits; the potential agrees to 8.7e−19.
- **The SCFs** reach the same energies (within 1e−12 Eh) in the same cycles. The gradients agree within 3e−13.

### Timings (GTX 1650 Super, caffeine def2-SVP; part 30, then part 33)

| | part 30 | part 33 |
|---|---|---|
| `nr_nlc_vxc` at a fixed density (ωB97M-V) | 21.15 s | 17.27 s (1.22×) |
| ωB97M-V SCF (14 cycles) | 358.3 s | 299.9 s (1.19×) |
| ωB97M-V gradient | 29.6 s | 25.7 s |
| B97M-V SCF (15 cycles) | 360.4 s | 298.3 s (1.21×) |
| B97M-V gradient | 22.8 s | 18.9 s |

- **After this part:** VV10 takes 17.25 of about 21.7 s per cycle (85%); K 1.69 s, XC 1.08 s, J 0.28 s.
- **Tests:** `test_numint.py` (24), `test_rks.py` (17, 1 skipped), `test_uks.py` (10), `test_vv10_grid.py` (20,
  368 s against 439 s) and `test_tdrks_vv10.py` (6) pass. memcheck: 0 errors.

### Looked at, not done
- **K as two passes, K(erf) + K(erfc):**
  - The erfc pass has its own distance screening, but at caffeine's size it removes little.
  - K(erf) costs 0.997 s and K(erfc) 1.726 s, so the two together are 0.63× the one pass.
  - It could pay off only for much larger molecules.
  - The two passes agree with the one pass to 2.2e−13. So the one pass's screening, with the erf part's Schwarz
    bounds for an operator that is 15% full-range, costs at most ~2e−13 in K.
- **The meta-GGA XC (4%):**
  - τ takes three products per block next to the GGA-like one, and the AOs are evaluated twice per cycle (density,
    then integration).
  - Merging the products, or keeping the AOs (2.3 GB for caffeine), would gain at most ~1% here.
- **VV10's pair arithmetic is near its floor:** 28 FP64 per pair. r² from precomputed |r|² would save 2 more but
  loses precision for close pairs.

### The NLC grid (an approximation; for information)
ωB97M-V on caffeine/def2-SVP with a coarser NLC grid:

| NLC grid | points | SCF | ΔE | max Δgradient |
|---|---|---|---|---|
| level 3 (default) | 294,912 | 297.6 s | – | – |
| level 2 | 209,920 | 172.4 s | +2.4e−7 Eh | 1.3e−6 |
| SG-1, (50, 194) (Q-Chem's default for VV10) | 102,400 | 76.0 s | +1.6e−6 Eh | 5.3e−6 |
| level 1 | 97,024 | 71.4 s | −2.8e−6 Eh | 1.2e−5 |
| level 0 | 21,504 | 42.7 s | −2.3e−4 Eh | 4.1e−5 |

- **Settings:** `mf.nlcgrids.atom_grid = (50, 194)` and `mf.nlcgrids.prune = gpu4pyscf.dft.gen_grid.sg1_prune` give
  SG-1; `mf.nlcgrids.level = 2` gives level 2.
- **The user's decision (2026-11-02):** not a default, since the work here is exact changes, but it stays in view for
  future approximate-mode options.
- **Hessians too:** the Hessian's VV10 kernels (f_t, UWABCE) also scale with the square of the NLC grid's points. Not
  measured.

## GPU4PySCF investigation, part 34: the exchange kernels' atomics - measured, __ldg tried, density lanes modelled (node1), 2026-11-02
Asked for by the user ("Could you try the exchange kernels idea?"): part 17's option 2, outputs that consecutive tasks
share kept in registers instead of one FP64 atomic per element. Nothing in GPU4PySCF changed.
- **Tools:**
  - `dlane_check.cu`: the density phase of a multi-density J+K build, current against density lanes;
  - `exp_prim_screen.py --dm-ldg` (off by default);
  - the profiles reuse part 17's tools (`ncu_parts.py`, `ncu_summary.py --l2`, `cphf_jk_parts.py`).
- **Data:** `p34_exchange_atomics.txt`.

### Where atomics matter (caffeine def2-SVP, B3LYP, current build)

| | K at one density (the SCF's) | CPHF J+K at 72 densities |
|---|---|---|
| GPU time | 1.01 s | 6.99 s |
| FP64 work | 59.3 GFLOP | 358 GFLOP |
| atomic warp instructions | 14 M | 1354 M (about 41 G adds) |
| L2 atomic units busy | 3.5% | 49% (47–57% in the top classes) |
| FP64 pipe busy | 82–90% | 38–88% by class |
| main stalls | | long scoreboard 59%, lg throttle 20% |

- **The SCF's K is bound by FP64.** Its atomics hardly load the memory system, so keeping outputs in registers cannot
  speed up SCF exchange.
  - Part 17's "atomics are half the floor" holds for the multi-density builds only: the Hessian's CPHF, TDDFT and
    polarizabilities.
- **The CPHF call is unchanged since part 17:** 1.30 s at 1 density, 7.26 s at 72 (85 ms per density).

### __ldg on the density loads (part 17's option 1)
- **Applied** to the unrolled K and J+K kernels (1372 and 2080 loads), the generated K kernels (21,560) and the
  generic kernels' `load_dm`.
- **Exact:**
  - J/K within 5e−14 at 1, 8 and 72 densities, and short-range K within 2e−15;
  - the Hessian within 1.0e−11 and TDDFT within 4.5e−15;
  - `test_scf_jk`, `test_jk_one_pass`, `test_rks`, `test_uks`, `test_rks_hessian` and `test_tdrks` pass.
- **No faster:**
  - the CPHF call 7.26 → 7.34 s at 72 densities, 1.30 → 1.29 s at 1;
  - K 1.000 → 1.004 s;
  - the Hessian 146.0 → 146.2 s, TDDFT 47.8 → 47.6 s.
- **So the loads did not wait on the order the compiler kept,** contrary to part 17's reading of the SASS; the memory
  system itself is the bound. The option stays in the generator, off.

### Density lanes, modelled (`dlane_check.cu`: the density phase only, integrals from a hash)
- **The design:**
  - a block takes one bra pair, with ket pairs sorted by k;
  - a batch of integrals is staged in shared memory;
  - each lane takes one density, with densities laid out fastest;
  - J_ij stays in registers for the block, and K_ik and K_jk while k repeats;
  - the remaining atomics are coalesced.
- **s functions (nf 1, 120 shells):** 3.12× at 32 densities and 2.97× at 64. The current pattern runs at 10× the
  FP64 floor; lanes run at 3.3×.
- **p functions (nf 3, 40 shells):** 1.06× and 1.10×. Both versions are near the FP64 floor (172 ms for 486
  multiply-adds per quartet and density); lanes spill registers in this first version.
- **The ceiling for the real build:**
  - Every CPHF launch at 90% FP64-busy with the same FP64 work would give 6.99 → 4.38 s (1.60×).
  - That is about 13 s of the 146 s B3LYP Hessian at best. Realistically about 6%; TDDFT more; the SCF and gradients
    nothing.

### Decision
- **Not built:** density lanes would mean a new density phase for every K and J+K kernel family (unrolled, generated,
  generic, multi-thread), the transposed density layout and k-sorted task lists, for at most 1.6× on the multi-density
  builds on this card.
- **Where it should pay more:** on cards with fast FP64 (A100, H100) the FP64 floor drops about 16× against memory, so
  most classes would sit where the s-function model gains 3×. `dlane_check.cu` runs in seconds there.

## GPU4PySCF investigation, part 35: translational invariance in the derivative kernels (node1), 2026-11-03
Asked for by the user (option 1 of the symmetries question; "Yes" to measuring it first): a shell quartet's
derivatives with respect to its four centers sum to zero, so one of them follows from the other three.
- **Tools:**
  - `gen_rys_ejk.py --drop-j`, as `exp_prim_screen.py --ejk-drop j` (now the default);
  - `gen_rys_ejk_ip2.py --drop-l`, as `exp_prim_screen.py --ip2-drop l` (off);
  - the A/B is `scratch/p35_ab.sh` (`deriv_at_dm.py`, `overview.py`, unit tests); the profiles use `ncu_parts.py`.
- **Data:** `p35_translational.txt`.

### Why it is exact per root and per tuple
- At a fixed Rys root, the 2D integral I_x(t) of a tuple t = (ix, jx, kx, lx) depends on the centers' relative
  positions only. The root itself depends on ρ|P−Q|², which a common shift leaves unchanged.
- Its derivatives with respect to the four centers' x coordinates are the factors the kernels already form,
  f_i(t) = 2a_i I_x(ix+1) − ix I_x(ix−1), and so on. So f_i + f_j + f_k + f_l = 0 for every tuple and root.
- The same holds for each thread's sums per quartet, since each is Σ_t f_c(t) S(t) over that thread's tuples.
- A derivative formed as minus the other three carries their rounding. It is not an approximation.

### Where the gradient's time goes (ncu, the build before this part)
- **caffeine def2-TZVP, B3LYP's J + 0.2 K:** 27.9 s of GPU time under ncu.
  - 99.3% is in the generated kernels, with the FP64 pipe 80–91% busy in the large classes.
  - The generic kernel, for (ff|ff) only, takes 0.7%. No upstream unrolled kernel runs.
- **def2-SVP:** 2.6 s, all of it in generated kernels.
- **What this means for the idea:** part 8's kernels already sum per tuple. Upstream's kernels add 12 derivative
  terms per output, where dropping a center would cut a quarter of that work; those kernels no longer run.
  - What is left to drop is center j's factor and FMA per tuple and direction: 3–4 of the ~14 FP64 operations.
  - The per-output work (2 FP64 per output and direction) stays.

### The gradient kernels (`--drop-j`)
- **The change:**
  - j's factor and FMA are left out of every tuple.
  - v_j now accumulates the sum over tasks of v_k + v_l, and j's atom gets −(v_i + v_j). This needs no extra
    registers, and j's atomics stay once per bra pair.
  - The run model's cost per tuple drops from 14 to 10 FP64, so the runs are cut at slightly different places.
- **Model:** the output phase's FP64 per thread (the largest thread of a quartet) drops 10–31% by class.
- **Registers:** 255 or below, as before; 28 of the 63 kernels changed.
  - The stack (spills) shrank in 21, e.g. (fp|ff) 888 → 656 bytes and (fd|ff) 2576 → 2248.
  - It grew in 5, e.g. (ff|dd) 904 → 1072 and (ff|fd) 2784 → 2856.
  - (ps|ss) and (ds|ss) need fewer registers (174 → 168 and 230 → 168).
- **The stage at fixed densities** (caffeine, B3LYP density, `deriv_at_dm.py`; median of 3, two interleaved
  rounds, 1530 MHz):

  | build | before | after | max \|Δ\| (values up to) |
  |---|---|---|---|
  | def2-SVP, J + K | 2.596 s | 2.317 s (−10.7%) | 2.1e−12 (30) |
  | def2-SVP, B3LYP's J + 0.2 K | 2.595 s | 2.317 s (−10.7%) | 4.0e−12 (31) |
  | def2-SVP, short-range K (ω = −0.3) | 4.680 s | 4.157 s (−11.2%) | 3.1e−14 (0.35) |
  | def2-TZVP, J + K | 27.755 s | 25.081 s (−9.6%) | 8.6e−12 (27) |
  | def2-TZVP, B3LYP's J + 0.2 K | 27.760 s | 25.086 s (−9.6%) | 7.0e−12 (28) |
  | def2-TZVP, short-range K | 50.17 s | 45.09 s (−10.1%) | 1.9e−13 (0.30) |
  | J alone (the J engine, unchanged) | 0.560 / 4.861 s | 0.561 / 4.864 s | 4e−14 |

  - The differences are part 8's rounding level: the generated kernels differ from v1.9.0 by 2–8e−12.
  - The two-electron gradient summed over the atoms, zero in exact arithmetic, is 3.1e−12 with this change
    (9.4e−12 before) for B3LYP's factors on def2-SVP.
- **End to end** (B3LYP caffeine def2-SVP, `overview.py`):
  - the gradient takes 3.19 → 2.89 s (−9.4%), within 3.0e−12 Eh/bohr;
  - the SCF is unchanged (24.45 → 24.48 s, 15 cycles both, ΔE 4.5e−13 Eh);
  - so is the Hessian (146.05 → 145.94 s, within 1.1e−11), which does not use these kernels.
- **Per class under ncu** (def2-TZVP; section 5 of the data):
  - 27.92 → 25.24 s of GPU time, and FP64 work 2063 → 1804 GFLOP (−12.5%).
  - Every generated class is faster, by 2.5–14%, most by 7–13%.
  - The smallest gains are in three of the classes that spill most, (ff|fd) 2.5%, (fd|ff) 3.8% and (ff|fp) 4.4%,
    and in (ss|ss), 3.5%, whose time is mostly roots and primitive loops.
- **Unit tests:** test_rhf_grad, test_rks_grad, test_uhf_grad, test_uks_grad, test_tdrks_grad, test_rks_hessian and
  test_uks_hessian pass.
- **Commit:** gpu4pyscf `exp/prim-screen` e5e3551 (`generated_ejk_ip1*.cu`, from `exp_prim_screen.py --ejk-drop j`,
  now the default). node1's tree is that build; `scratch/tree_p35` keeps a copy.

### The Hessian kernels (`--drop-l`): neutral, so off
- **The change:**
  - Per output and pass the kernels form w = dd · I_f, S += w · I_e and four sums T_b += B_b(t_e) · w, one per
    first-derivative factor: 6 FP64 and 7 loads.
  - With T3 = −(T0 + T1 + T2) at each tuple end, that is 5 FP64 and 6 loads per output, and 2 adds per tuple end.
- **Measured** (def2-SVP, two interleaved rounds):
  - B3LYP's factors 22.95 → 22.98 s;
  - short-range K 31.79 → 31.81 s;
  - long-range K 22.44 → 22.48 s;
  - values within 1.0e−11.
- **Why nothing:** the tuple ends dominate.
  - Each costs about 50 FP64: six second-derivative factors and eight mixed-term FMAs.
  - A lane's run averages about 6 outputs per tuple end. In warps with 2 or 4 lanes, every lane also applies its
    sums wherever another lane's tuple changes.
  - So the dropped FMA was about 7% of a pass, and the two adds per tuple end took most of that back.

### What is left from this symmetry
- **Fusing type12 and type3.** Both kernels form the same S and T0–T3 per output; only their tuple-end factors
  differ (type12: ii, jj, ij, kk, ll, kl; type3: ik, jk, il, jl).
  - One kernel would do the per-output passes once instead of twice.
  - Translational invariance would cut its ten second-derivative blocks to six: ii, ik, il, kk, kl, ll, with
    ij = −(ii + ik + il), kj = −(ki + kk + kl), lj = −(li + lk + ll), and jj = −(ji + jk + jl).
  - The cost: type12's g layout (all four centers one higher), and about 63 sums per thread against 42 and 36 now,
    so more spills.
  - The stage is about 23 s of the 146 s B3LYP Hessian, so even 1.7× on it would save about 8 s (5%).
- **The generic (ff|ff) gradient kernel** is 0.7% of the def2-TZVP gradient: not worth it.

## node2: the original against the modified PySCF on a second desktop, 2026-11-03
Asked for by the user ("How does the modified PySCF compare to the original version and the new GPU4PySCF?").
The last like-for-like run of `pyscf-base` against `pyscf` was before It6 (2026-10-27); every later timing compared
one iteration with the previous one. The laptop was on battery and node1 busy, so the user offered node2.
- **Machine:** `ssh node1` then `ssh node2` (`danny-node2`, 10.42.0.222 behind node1).
  - Ryzen 5 4500: Zen 2, 6 cores / 12 threads, AVX2 without AVX-512, up to 3.6 GHz under `schedutil`.
  - 15 GB RAM; Ubuntu 26.04.1, Python 3.14.4.
  - Quadro M2000 (compute capability 5.2). GPU4PySCF needs 7.0 or newer, so it cannot run there.
  - The user installed `build-essential gfortran cmake git python3-venv python3-dev`.
- **Setup** (`~/Chemistry/my-pyscf` on node2; `scripts/node2_run.sh`, `scripts/node2_tzvp12.sh`):
  - Sources are `git archive`s of the laptop's commits: `pyscf` perf 802f7e744, `pyscf-base` 44313dfb4, libcint
    42ec76d, qcint a95651f, libxc f1eb21e8d, OpenBLAS e0166008b. They streamed through node1's SSH in 6 s.
  - The venv has numpy 2.5.4, scipy 1.18.1, h5py 3.16.0, ninja and pytest; libxc's configure step needs pytest.
  - The laptop's build scripts then build OpenBLAS (DYNAMIC_ARCH), libcint-stock, libxc-stock, and qcint with PGO
    trained on node2 (its AVX2 kernels), and the two trees:
    - `pyscf-base` with libcint-stock;
    - `pyscf` with qcint-pgo and `NUMINT_X86_64_V3=ON`, as on the laptop.
  - `bench/kernels.py`: all 72 fixed-input kernel tests pass against `pyscf-base` at rtol 1e−11.
- **Benchmark:** `run_bench.py`, ABBA, 2 reps, 6 threads, `PYSCF_MAX_MEMORY=9000` in both trees.
  - With that setting the original also keeps caffeine/def2-SVP's integrals in memory, so the def2-SVP rows
    compare like with like.
  - The harness flags the runs as not benchmark-ready (a desktop has no AC or platform-profile entries). The two
    runs of each case agree within 1%.
- **Data:** `bench/results/node2/`.

| workload | original | modified | speedup |
|---|---|---|---|
| caffeine/SVP PBE SCF (16 cycles) | 26.3 s | 8.76 s | 3.0× |
| caffeine/SVP B3LYP SCF (15) | 27.6 s | 8.58 s | 3.2× |
| caffeine/SVP r2SCAN SCF (14) | 37.0 s | 13.1 s | 2.8× |
| caffeine⁺/SVP UKS B3LYP SCF | 66.4 s | 17.1 s | 3.9× |
| caffeine/TZVP DF-PBE SCF | 57.6 s | 26.2 s | 2.2× |
| caffeine/TZVP B3LYP SCF (14) | 337.5 s | 190.4 s | 1.77× |
| benzene/SVP B3LYP gradient | 3.84 s | 0.91 s | 4.2× |
| caffeine/SVP B3LYP gradient | 25.9 s | 8.58 s | 3.0× |
| benzene/SVP B3LYP TDA, 5 states | 22.0 s | 2.49 s | 8.8× |
| benzene/SVP B3LYP TDDFT, 5 states | 58.2 s | 6.54 s | 8.9× |
| caffeine/SVP B3LYP TDA, 5 states | 253.2 s | 36.1 s | 7.0× |
| benzene/SVP B3LYP Hessian | 100.3 s | 14.0 s | 7.2× |
| caffeine/SVP B3LYP Hessian | 1254.7 s (1 run) | 189.4 s | 6.6× |

- **The same results:** energies within 3.0e−12 Eh, gradients 1.7e−12, excitation energies 5.6e−13 and Hessians
  1.6e−11, with the same cycle counts.
- The user stopped the second run of the original's caffeine Hessian; the first one is in the table.
- **caffeine/TZVP B3LYP and the semi-direct cache (It9):** the 41 GB of Schwarz-significant integrals do not fit,
  so the modified tree caches what fits and the original computes everything in every cycle.

  | setting | peak RSS | modified SCF | against the original |
  |---|---|---|---|
  | 9000 MB | 6.5 GB (the original 1.6 GB) | 190.4 s (J/K 168.7 s) | 1.77× |
  | 12000 MB | 8.4 GB | 177.9 s (J/K 156.3 s) | 1.90× |

  - The 12000 MB rerun is its own 2 runs. The energy is −680.5697781455 Eh, as on the laptop.
  - The extra ~2 GB of cache saved 6.5%. The cache keeps the quartets that are dearest to recompute first, so the
    next gigabytes hold cheaper ones. On the laptop at 20000 MB, 14.7 GB of cache held about 60% of a cycle's
    integral time.
- **Against GPU4PySCF** (node1's GTX 1650 Super, part 31 overview and part 35; different machines):

  | workload | original PySCF, node2 | modified PySCF, node2 | GPU4PySCF 1.9.0 | modified GPU4PySCF |
  |---|---|---|---|---|
  | caffeine/SVP PBE SCF | 26.3 s | 8.76 s | 25.2 s | 13.2 s |
  | caffeine/SVP B3LYP SCF | 27.6 s | 8.58 s | 57.9 s | 24.4 s |
  | caffeine/SVP r2SCAN SCF | 37.0 s | 13.1 s | 37.1 s | 23.6 s |
  | caffeine/TZVP B3LYP SCF | 337.5 s | 177.9 s (12 GB) | 321.6 s | 185.5 s |
  | caffeine/SVP B3LYP gradient | 25.9 s | 8.58 s | 7.1 s | 2.89 s |
  | caffeine/SVP B3LYP Hessian | 1254.7 s | 189.4 s | 304.2 s | 146 s |

  - The GPU SCFs ran to `conv_tol` 1e−10 (PBE 18 and r2SCAN 16 cycles against 16 and 14 here); B3LYP has 15
    cycles in both.
  - So the modified CPU tree on a 6-core desktop is 1.5–2.8× faster than the modified GPU4PySCF on the 1650 Super
    for def2-SVP SCFs. The two are even at def2-TZVP, and the GPU leads for the gradient (3.0×) and the Hessian
    (1.3×).
  - The 1650 Super runs FP64 at 1/32 rate; an A100 or H100 would lead every row.

## node2: wB97M-V, the reduced VV10 grid, and It24 (the VV10 kernels on the CPU), 2026-11-03
Asked for by the user: a wB97M-V comparison with the reduced, pruned VV10 grid ("Could you add a wB97M-V
comparison? and also include a comparison with the reduced grid size and pruning for the VV10 term"). The user then
noticed I had said neither PySCF tree had VV10 changes ("I believe we worked on it specifically no?"). That was right
for PySCF: all of the VV10 work (parts 26, 28–30, 33) was in GPU4PySCF, and the swarm review's CPU item ("the VV10
pair kernel: ≈ −150 to −250 s per caffeine wB97M-V SCF") was never scheduled. The user asked to port it ("yes, port
the VV10 kernel improvements to the CPU").
- **Harness:** `bench/cases.py` gains `BENCH_NLC_GRID` (a level, or `sg1` for (50, 194) with SG-1 pruning, Q-Chem's
  default NLC grid), `nlc_points` in the SCF records of VV10 functionals, and the cases `scf_caffeine_svp_wb97mv`
  and `grad_caffeine_svp_wb97mv` (in no suite). Scripts: `scripts/node2_wb97mv.sh`, `node2_wb97mv_grad.sh`,
  `node2_vv10.sh`. Data: `bench/results/node2/`.

### It24: `pyscf` `perf` 8845fbde8, the VV10 kernels
- **Before:** `VXC_vv10nlc` evaluated every ordered pair (i, j) with three divisions (`VXC_vv10nlc_grad`: four),
  read the inner points with a stride of 3, and summed each outer point's terms into one variable. GCC does not
  reorder a floating-point sum, so the loop stayed scalar even with the perf tree's `-march=x86-64-v3` for
  `nr_numint.c`.
- **One division per pair:** with D = 1/(g gp gt), T = RpW D, and 1/g + 1/gt = (g + gt) gp D. For the gradient
  kernel, Q = RpW D² (W0_i gp gt + W0p_j g gt + (W0_i + W0p_j) g gp).
- **Vector lanes:** the inner points are copied into padded arrays per coordinate. Padding points have RpW = 0,
  W0 = 0 and K = 1, so they add exact zeros. Each sum runs in 8 partial sums, added in a fixed order. The compiled
  loops use `vdivpd` on ymm.
- **Each pair once** (`VXC_vv10nlc_sym`) where the outer grid is the inner one, as in the SCF's `nr_nlc_vxc` and the
  gradient's `get_nlc_vxc`:
  - T_ij and T_ji share D;
  - blocks of 128 points, with the pairs of blocks visited in the rounds of a round-robin tournament (circle
    method). The threads of a round update disjoint blocks, with a barrier between rounds;
  - no locks or per-thread arrays, and the results are bitwise the same for 1, 3 and 10 threads.
  - `numint._vv10nlc` takes this path when `vvrho is rho and vvcoords is coords`.
- **Exactness:**
  - Fixed inputs (`bench/diag/vv10_check.py`: caffeine/def2-SVP, minao density, level-1 NLC grid): within 6e−14
    relative of the previous kernels, NLC energy within 8e−16.
  - `bench/kernels.py` VERSION 7 adds 5 VV10 entries (NLC energy, potential, gradient term, grid-response energy
    and potential). All 77 pass against `pyscf-base` at rtol 1e−11 on the laptop and on node2, the new ones within
    1.7e−15.
  - PySCF's VV10 unit tests pass: `test_numint` and `test_h2o` VV10/NLC, RKS/UKS finite-difference NLC gradients,
    the response-function test, `test_tdrks_vv10`, `test_vv10_hessian`.
  - The Hessian's VV10 kernels (`VXC_vv10nlc_hessian_eval_*`) are unchanged.
- **Kernel times** (`vv10_check.py`, 97,000 points; laptop 10 threads at the 2 GHz battery cap, node2 6 threads):

  | call | laptop: before → after | node2: before → after |
  |---|---|---|
  | outer grid = inner grid (the SCF's) | 2.04 → 0.63 s (3.3×) | 3.70 → 1.14 s (3.2×) |
  | two grids | 2.03 → 0.95 s (2.1×) | 3.71 → 1.93 s (1.9×) |
  | gradient kernel (20,000 outer points) | 0.49 → 0.24 s (2.1×) | 0.84 → 0.42 s (2.0×) |

  - On node2 the old loop took about 8.5 cycles per ordered pair. The new pair-once loop takes about 2.6, near the
    FP-pipe limit of its ~31 operations and one division per unordered pair.
  - FMA contraction stays off: the whole file is compiled with `-ffp-contract=off`, so that the other kernels stay
    bitwise equal to the default build.

### wB97M-V caffeine/def2-SVP on node2 (6 threads, 9 GB), against GPU4PySCF on node1
| run | VV10 grid points | original PySCF | modified, before It24 | modified, It24 | modified GPU4PySCF (part 33) |
|---|---|---|---|---|---|
| SCF, default NLC grid (level 3) | 294,800 | 816.7 s | 740.2 s | 192.1 s | 297.6 s |
| SCF, SG-1 (50, 194), pruned | 102,384 | 146.3 s | 92.7 s | 46.5 s | 76.0 s |
| gradient, default grid | | (skipped) | 68.0 s | 32.6 s | 25.5 s |
| gradient, SG-1 | | 54.8 s | 23.8 s | 20.7 s | 10.6 s |

- **Same results:**
  - all SCFs converge in 13 cycles (GPU4PySCF 14, at `conv_tol` 1e−10);
  - original and modified agree within 1.1e−12 Eh (gradients 1.6e−12);
  - It24 against the previous modified build agrees within 3.9e−12 Eh (gradients 6e−13).
  - A control rerun of the previous build (`pyscf-it23`) at SG-1 matched its earlier run (92.7 s, energy within
    2.3e−13).
- **The SG-1 grid:**
  - +1.62e−6 Eh in every code, CPU and GPU, and the gradient moves by at most 5.3e−6 (largest component 0.167),
    as on the GPU;
  - CPU and GPU energies differ by 3e−8 Eh at either grid.
  - An approximation, so the user's option (part 33), never a default.
- **Before It24** the default-grid SCF spent about 705–723 s in VV10 in both PySCF trees; It24 takes that to about
  157 s. Within the modified tree, It24 makes the SCF 3.85× faster at the default grid and 2.0× at SG-1. The
  gradients gain less, as J/K derivatives are most of them.
- **Against the 1650 Super:** the modified CPU tree is now faster for the wB97M-V SCF (192 against 298 s;
  SG-1 46.5 against 76.0 s). The GPU still leads the gradients.
- **FMA contraction in the VV10 functions only: tried, then reverted** (`perf` ecc08b80b, reverted by c7ed53964).
  The user asked for it ("Sure give it a try"), then asked for the rollback: "it adds a notable difference from the
  rest of the code for minimal improvement". The branch's VV10 kernels are 8845fbde8's again, with no FMA anywhere
  in libdft, and node2's rebuild is byte-identical to the It24 build. The measurements:
  - `#pragma GCC optimize ("fp-contract=fast")` around them. libdft now has 144 FMA instructions, all in the VV10
    functions; the rest of `nr_numint.c` keeps `-ffp-contract=off`.
  - Results move by 4e−16 relative against It24. The unit tests and `kernels.py` pass.
  - node2: the wB97M-V SCF at the default grid takes 192.1 → 188.9 s (ABBA, 2 reps, energies within 3e−12 Eh), and
    the kernels on the level-1 grid are 1–4% faster. The laptop's pair-once call did not change; its two-grid
    call is 1.16× faster.
  - I had estimated 1.2–1.4×, but FMA removes ~18% of the loop's FP operations for 2% of time. So operations are
    not what bounds the loop; the likely bound is its one division per pair (`vdivpd` on ymm, slow and only
    partly pipelined on Zen 2).
- **One division per two pairs: tried, slower, reverted** (asked for by the user: "Sure try it"):
  - Montgomery's trick: q = 1/(p_a p_b) gives 1/p_a = p_b q and 1/p_b = p_a q, for lanes j..j+3 against
    j+4..j+7.
  - GCC's auto-vectorizer kept two of the four loops scalar ("complicated access pattern", "not profitable"),
    so the version tested wrote the loops with explicit 4-wide vectors (`vector_size(32)`). All four then did one
    `vdivpd` per 8 pairs.
  - Results moved by 3e−16.
  - node2 (`node2_recip2.sh`), against the FMA build:

    | test | FMA build | shared division |
    |---|---|---|
    | the SCF's (pair-once) call | 1.12 s | 1.31 s, 16% slower |
    | two-grid call | 1.95–2.03 s | 1.90 s |
    | gradient kernel | 0.41–0.42 s | 0.40–0.41 s |
    | wB97M-V SCF, default grid (ABBA, 2 reps) | 189.3 s | 212.2 s, 12% slower |

    The laptop was slightly slower in every call.
  - So the division was not the bound either; or, if it was, the pair-once tile's register spills cost more than
    the saved division. That tile spilled to 120 stack accesses: AVX2 has 16 ymm registers for its ~26 live
    vectors.
  - The file went back to ecc08b80b, which was itself reverted afterwards (above).
- **Not done:**
  - the Hessian's VV10 kernels;
  - the NLC term's own pass over its grid (AO values, density, potential matrix). At the default level its points
    are the main grid's, which `nr_rks` has already evaluated. By difference it is about 1.5 s of each SCF cycle
    (157 s of "other" against about 10.5 s per kernel call).

## node2: PySCF's seminumerical exchange (SGX, COSX-like) against exact J/K, 2026-11-04
Asked for by the user: "Could you do some CPU timings with it on node2 to see how it stacks up compared to our
modifications?". This followed the discussion of RI-COSX, where I noted that PySCF already has `pyscf.sgx` and
GPU4PySCF has nothing like it.
- **The two modes of `sgx_fit`:**
  - the default (`pjs=False`): SGX for J and K, no screening;
  - `pjs=True`: density-fitted J and SGX K with P-junction screening, the RIJCOSX-like setup.
  - Both use SGX's defaults: grid level 2, ORCA-like optimized grids, overlap fitting, and a full rebuild every 5
    steps.
- **Harness:** `bench/cases.py` gains `BENCH_SGX` (`sgx` or `pjs`), `sgx_points` in the SCF records, and the case
  `scf_c20h42_tzvp_b3lyp`. Script `scripts/node2_sgx.sh`; data `bench/results/node2/*node2-sgx*`.
- **Setup:** node2, 6 threads, `PYSCF_MAX_MEMORY=12000`, one run each. SGX was run in both trees; its code is the
  same in both (the perf branch does not touch `pyscf/sgx`).

| B3LYP SCF | exact, modified | exact, original | SGX pjs (modified / original) | SGX default (modified / original) |
|---|---|---|---|---|
| caffeine def2-SVP (246 AOs) | 8.7 s | 27.5 s | 66.4 / 92.7 s | 67.8 / 94.2 s |
| caffeine def2-TZVP (494 AOs) | 176.2 s | 337.6 s | 194.0 / 253.1 s | 200.6 / 260.8 s |
| n-C20H42 def2-SVP (490 AOs) | 31.1 s | 131.2 s | 202.7 / 270.5 s | 246.3 / 324.2 s |
| n-C20H42 def2-TZVP (872 AOs) | 422.0 s | 629.2 s | 550.7 / 699.7 s | 630.0 / 792.4 s |

- **SGX energy errors** against exact, identical in both trees:

  | B3LYP | pjs | default |
  |---|---|---|
  | caffeine def2-SVP | −2.1e−4 Eh | −2.8e−5 Eh |
  | caffeine def2-TZVP | −2.7e−4 Eh | −4.7e−5 Eh |
  | n-C20H42 def2-SVP | −4.6e−4 Eh | −1.0e−3 Eh (10 cycles against 9) |
  | n-C20H42 def2-TZVP | −6.8e−4 Eh | +2.6e−4 Eh |

  The SGX grids have 71,000 points for caffeine and 177,000 for the alkane.
- **The modified exact tree is the fastest everywhere,** from 7.6× faster than the best SGX at caffeine/SVP to
  1.3× at C20H42/TZVP.
  - The original exact code beats SGX in three of the four cases; at caffeine/TZVP, SGX pjs is 1.3× faster than
    it.
  - The gap shrinks with basis and size, so SGX would win only beyond these systems.
- **Where SGX's time goes:** 75–85% is in `sgx_jk.py:k_part`, which recomputes the integrals of every AO pair at
  every grid point each cycle (C20H42/TZVP: 419 of 551 s, about 35 s per K build). The exact tree screens its
  integrals, and the modified tree caches them across cycles (It9).
- **The modified tree makes SGX itself 1.26–1.4× faster,** through its XC, AO-evaluation and DF-J changes. `k_part`
  takes about the same time in both trees.
- **What follows for the RI-COSX discussion:** PySCF's SGX is no shortcut at these sizes on the CPU. A faster
  seminumerical K would have to be new code. The better place for one is GPU4PySCF, which already has the grid,
  AO and `int3c1e` pieces.
  - It25 (next section) made SGX 1.6–2.0× faster without approximations. It then beats this exact tree at
    def2-TZVP, but not at def2-SVP.

## It25: PySCF's SGX on the CPU, a deep investigation (node2 and the laptop), 2026-11-04
Asked for by the user after the SGX timings above: "Could you do a deep investigation into performance improvements
possible for the CPU SGX?" Exact only, as always: the SGX results must stay within ~1e−9 Eh of the unmodified SGX,
with the same cycles.
- **Tools** (workspace):
  - `bench/diag/sgx_profile.py`: an SGX SCF, then timed K builds, split into the Python steps and, with an
    `SGX_PROFILE` build of libcvhf, the C driver's phases;
  - `bench/qcint/gbench.c`: int1e_grids of a library on all shell pairs and the SGX batches of a grid
    (`dump_sgx_grid.py`), by class: time, the scalar root step alone, the cost per call, the distribution of x, and
    `--compare` (bitwise fraction and max |diff|, by class);
  - `bench/qcint/kbench.c`: the SGX K contraction alone;
  - `bench/qcint/rchunk_check.c`: `CINTrys_roots_chunk` against `CINTrys_roots`, by interval of x;
  - `bench/qcint/callcost.c`: the per-call setup of `CINT1e_grids_loop`, piece by piece;
  - `bench/qcint/root1_check.c`: an erf-form one-root prototype (not used: rys_root1's own fits vectorize as well,
    with the same values).
- **Scripts:** `scripts/node2_sgxprof.sh`, `node2_gbench.sh`, `node2_sgx2.sh` (step 1), `node2_sgx3.sh` (step 2),
  `node2_sgx4.sh` (the shared chunk function, the block size alone, the ERIs, C20H42/TZVP), `node2_sgx5.sh` (the
  committed qcint). Data: `bench/results/node2/`.

### Where the K build's time goes (node2, 6 threads, pjs, converged density, before)
| case | K build | int1e_grids | contraction | rest of the C driver | Python steps |
|---|---|---|---|---|---|
| caffeine def2-SVP (1.87e9 integrals) | 3.41 s | 88.8% | 9.1% | 2.0% | 7% of the wall |
| caffeine def2-TZVP (7.56e9) | 10.0 s | 83.5% | 14.8% | 1.7% | 6% |
| n-C20H42 def2-SVP (8.86e9) | 16.9 s | 88.4% | 9.2% | 2.4% | 8% |

- The C driver keeps 99% of 6 threads busy. Shell-pair and grid screening are under 1.2% together.
- **Inside int1e_grids** (gbench, caffeine def2-SVP, single thread, qcint-pgo): 8.5 ns per integral.
  - The Rys roots took 53%. `CINTg0_1e_grids` called `CINTrys_roots` once per primitive pair and grid point.
  - 68–85% of those calls (by class) are at x ≥ 35 + 5 nroots, where the roots are a closed form:
    u = rt/(x − rt), w = ww sqrt(π/4x).
  - (ss) and (ps) are 60% of the time; one root each.
- **The contraction** (`nrs2_ijg_gj_gi`, 2 FMAs per integral) ran at 0.9–1.1 ns per integral. libcvhf is built
  with PySCF's default `-O2 -msse3`, at which GCC leaves these loops scalar.

### Changes
1. **qcint `sgx-exp` 40cbc68: the Rys roots of a SIMD chunk at once** (`CINTrys_roots_chunk` in `rys_roots.c`;
   AVX and AVX-512 builds, SSE builds unchanged).
   - Large x (all lanes at x ≥ 35 + 5 nroots): the closed form, for any number of roots.
   - One or two roots at any x > 3e−7: rys_root1's and rys_root2's own fits. The fit of each interval of x is
     evaluated on the whole chunk when a lane is in it, and selected per lane by blends.
   - exp(−x) of the lanes is one loop, which GCC vectorizes with glibc's libmvec under qcint's `-ffast-math`. The
     stock build already does this for 9–12 other exp loops.
   - Other chunks go point by point as before: three or more roots below the large-x limit, x ≤ 3e−7, and
     partial chunks.
   - The one-root case is a `static inline` function in the new `rys_roots_chunk.h`, so that int1e_grids inlines
     it.
   - `_CINTrys_roots_batch` calls it. That is the root step of qcint's ERIs, nuclear attraction, 3c1e and F12
     integrals.
2. **qcint 3659e67: `CINTg0_1e_grids` takes the roots a chunk of grid points at a time:**
   - one root: `CINTrys_root1_chunk` inlined, forming t² = u/(u+1) directly (F1/w, 0.5/x);
   - all lanes large: t² = rt/x = (4rt/π)·(π/4x) from the square of the weight's sqrt(π/4x), instead of u/(u+1)
     of u = rt/(x − rt), two divisions fewer per root;
   - two roots: `CINTrys_roots_chunk`.
   - The first version called `CINTrys_roots_chunk` for one root too (`sx-uni`, the u form plus a division). It was
     3–7% slower on node2; the inlined t² form is bitwise equal to the earlier `sx-vexp`.
3. **qcint 99158a3: `GRID_BLKSIZE` 104 → 112**, so that a 224-point SGX batch is two blocks instead of three
   (bitwise: the chunks are the same). On node2 it is 3–4% faster than 104 with the same code (`sx-uni` against
   `sx-uni104`): 3.61 vs 3.76, 3.06 vs 3.14 and 2.10 vs 2.19 ns per integral.
4. **PySCF `sgx-exp`: `nr_sgx_direct.c` with the `NUMINT_X86_64_V3` kernel flags** (`-O3 -march=x86-64-v3
   -ffp-contract=off`, as `dft/nr_numint*.c` and the GTO grid files). The J/K contractions vectorize over the grid
   points; each element's sums keep their order and nothing is contracted into FMA, so the results are bitwise
   the same. kbench, single thread: 0.75–0.98 → 0.29 ns per integral (laptop).
   - This is a per-file flag difference, which the user preferred to avoid for small gains (the FMA rollback).
     It adds a file to the existing `NUMINT_X86_64_V3` set rather than a new kind of difference, and its results
     are bitwise those of the default flags. For the user to keep or drop.
5. **PySCF: the default SGX mode computes the overlap-fitting projection once per grid.** `get_jk_favorj`
   evaluated the AOs on the whole grid a second time per J/K build and solved for a projection that depends on
   the grids and the basis only. It is now kept in `sgx._overlap_correction_matrix`, which `build()` and `reset()`
   already cleared but nothing used, for the grids it was computed on. Bitwise the same.

### int1e_grids on node2, step by step (gbench, single thread, AVX2, PGO builds; ns per integral)
| qcint | caffeine def2-SVP | caffeine def2-TZVP | n-C20H42 def2-SVP |
|---|---|---|---|
| qcint-pgo (before) | 8.48 | 5.94 | 5.16 |
| + large-x chunks (`sgxpgo`) | 5.65 | 4.22 | 3.08 |
| + one-root chunks, `GRID_BLKSIZE` 112 (`sx-sameops`) | 4.64 | 3.74 | 2.55 |
| + t² without u (`sx-fewdiv`) | 4.29 | 3.55 | 2.32 |
| + two-root chunks (`sx-root2`) | 3.84 | 3.21 | 2.23 |
| + vector exp (`sx-vexp`) | 3.37 | 2.96 | 1.97 |
| **the committed qcint 3659e67** (`sx-fin`) | **3.37** | **2.96** | **1.97** |
| total | 2.5× | 2.0× | 2.6× |

- Two runs each, interleaved; they agree to 0.5%.
- `sx-fin` (`node2_sgx5.sh`) gives the integrals of `sx-vexp` bitwise on all three, and its ERIs are bitwise those
  of `sx-uni` (the ERI rows below).
- Against qcint-pgo, the largest difference grows from 1.1e−16 (step 1) to 5.6e−16 (two-root chunks) and
  1.8–3.6e−15 with the vector exp: at most two ulps of each case's largest integral (7.7, 12.3, 5.7), in (ss),
  where 99.5–99.7% stay bitwise equal.
- After the changes (caffeine def2-SVP, `sx-vexp`): (ss) 9.7 ns per integral, (ps) 4.0, (pp) 3.2. The cost per call
  is now 8–15% of the time (C20H42: 15%), the setup an optimizer would hold.
- **The contraction alone** (kbench, node2, single thread): 0.91 → 0.38 ns per integral (2.4×) with the kernel
  flags, bitwise equal. Tiling it over grid points is slower with both flag sets.

### The K build on node2 after the changes (6 threads, pjs, converged density; `pyscf-sgxprof` on `sx-vexp`)
| case | K build | int1e_grids (thread-s) | contraction (thread-s) | Python steps | integrals per thread-s |
|---|---|---|---|---|---|
| caffeine def2-SVP | 3.41 → 1.59 s (2.15×) | 16.7 → 6.7 | 1.71 → 0.86 | 0.24 s, 15% | 112 → 280 M |
| caffeine def2-TZVP | 10.0 → 5.51 s (1.81×) | 46.6 → 23.5 | 8.46 → 4.68 | 0.57 s, 10% | 162 → 322 M |
| n-C20H42 def2-SVP | 16.9 → 7.61 s (2.22×) | 81.1 → 30.0 | 8.39 → 4.00 | 1.44 s, 19% | 109 → 296 M |

- In the C driver, int1e_grids is now 80–84% and the contraction 11–16%.
- **The contraction gains 1.8–2.1× in the driver,** against 2.4× in kbench (one thread, caffeine-SVP shells).
  The cause of the difference was not measured.
- **The Python steps did not change:** `_sgxdot_ao_dm_sparse`, `_sgxdot_ao_gv_sparse` (in `nr_sgx_direct.c`, but
  BLAS-bound), `eval_gto` and `get_g_threshold`. They are now a tenth to a fifth of the K build.
- The profile runs' SCFs (one each): 67.3 → 37.2 s, 195.4 → 125.9 s, 204.9 → 107.4 s, with the same energies to
  the 10 decimals printed and the same cycles. The A/B runs below are the reference.

### SGX SCFs on node2: the modified tree (qcint-pgo) against `pyscf-sgx` (`sx-vexp`, changes 1–5)
6 threads, `PYSCF_MAX_MEMORY=12000`, two runs each, interleaved (ABBA); `bench/results/node2/*node2-sgx3*`.
`sx-vexp`'s int1e_grids are bitwise those of the final qcint. The final one also vectorizes the batch roots of
the 2e code, which pjs's DF-J (`int3c2e`) uses; that part is not in these timings.

| B3LYP SCF | before | after | speedup | energies (after − before) | cycles |
|---|---|---|---|---|---|
| pjs, caffeine def2-SVP | 66.5 s | 36.4 s | 1.83× | ≤ 1e−12 Eh | 15 |
| pjs, caffeine def2-TZVP | 193.6 s | 124.1 s | 1.56× | ≤ 2e−12 | 14 |
| pjs, n-C20H42 def2-SVP | 202.6 s | 105.9 s | 1.91× | ≤ 4e−12 | 9 |
| default mode, caffeine def2-SVP | 67.8 s | 34.2 s | 1.98× | 0 | 15 |

- Step 1 alone (large-x chunks, `sgxpgo`; `*node2-sgx2*`): 66.4 → 51.7 s, 193.8 → 160.0 s, 203.5 → 145.0 s.
- The runs' cost categories put the saving in "other", where the C K driver is counted. jk (the DF-J) and XC
  are unchanged.

### Against exact J/K and the original PySCF (node2, 6 threads, 12 GB; exact and original from the SGX section above)
| B3LYP SCF | exact, modified tree | SGX pjs, original PySCF | SGX pjs, modified tree | SGX pjs, now |
|---|---|---|---|---|
| caffeine def2-SVP | 8.7 s | 92.7 s | 66.5 s | 36.4 s |
| caffeine def2-TZVP | 176.2 s | 253.1 s | 193.6 s | **124.1 s** |
| n-C20H42 def2-SVP | 31.1 s | 270.5 s | 202.6 s | 105.9 s |
| n-C20H42 def2-TZVP | 422.0 s | 699.7 s | 552.8 s | **321.5 s** |

- SGX is now 2.0–2.6× faster than the original PySCF's.
- **It now beats the modified tree's exact SCF at def2-TZVP:** 1.42× at caffeine, 1.31× at C20H42. Before it was
  10% and 30% slower.
- At def2-SVP the exact SCF stays 3.4–4.2× faster.
- The C20H42/TZVP pair is one run each (`*node2-sgx4-c20tz*`): 1.72× faster, energies within 4.1e−12, 10 cycles
  both.
- The SGX energy errors against exact are unchanged (see the SGX section above): −2.1e−4 to −6.8e−4 Eh in pjs mode.

### qcint's ERIs, a side effect (node2, PGO builds, single thread; qbench)
`_CINTrys_roots_batch` now takes `CINTrys_roots_chunk` (change 1), so the 2e integrals' roots are vectorized too.

| integrals | before | after | saving | max \|diff\| (largest value) |
|---|---|---|---|---|
| int2e, caffeine def2-SVP (14.6 M quartets) | 9.03 s | 8.52 s | 5.6% | 1.1e−16 (4.8) |
| int2e, caffeine def2-TZVP (88.6 M) | 70.6 s | 68.8 s | 2.5% | 1.7e−16 (8.0) |
| int2e_ip1, benzene def2-SVP | 4.67 s | 4.45 s | 4.8% | 1.1e−16 (3.3) |
| int2e_ip1, caffeine def2-SVP | 57.7 s | 55.6 s | 3.7% | 2.2e−16 (6.5) |

- The same nonzero flags everywhere.
- The committed qcint (`sx-fin`) repeats the first row: int2e on caffeine 9.02 → 8.51 s, bitwise `sx-uni`'s.
- Laptop (AVX2): int2e 5.45 → 5.02 s, benzene ip1 2.94 → 2.77 s.
- End-to-end exact SCFs and gradients with this qcint were not timed.

### Exactness
- **int1e_grids** (gbench `--compare`, all shell pairs on the SGX batches):
  - against the previous build, at most two ulps of the largest integral of a case;
  - node2 (PGO): 1.8e−15 at 7.7 (caffeine def2-SVP), 3.6e−15 at 12.3 (def2-TZVP), 1.8e−15 at 5.7 (C20H42), in (ss),
    where 99.5–99.7% stay bitwise equal;
  - the laptop's AVX2 build: 8.9e−16 at 6.7, 68% bitwise equal.
  - **For scale,** the previous code differs from itself by 8.9e−16 between its AVX2 and AVX-512 builds (82%
    bitwise equal), and by 1.8e−15 between its `-msse3` and native builds.
  - Under qcint's `-ffast-math`, any edit of `CINTg0_1e_grids` changes how GCC reassociates the recursion that
    follows the roots. Moving the unchanged root loop into a function of its own changed the bits of every class
    (max 8.9e−16), so bitwise equality for two or more roots is not available to any change of that function.
  - The roots themselves (`bench/qcint/rchunk_check.c`: `CINTrys_roots_chunk` against `CINTrys_roots`, 400,000
    chunks over x in [0, 60), AVX2 and AVX-512): all roots and weights within 8.2e−16 relative, about 4 ulps.
    One root: x ≥ 15 bitwise, below that up to 6.7e−16 from the vector exp. Two roots: the roots bitwise except
    (10, 15], the weights up to 8.2e−16 from the order in which their formula is evaluated; x > 33 bitwise.
- **ERIs** with the vectorized batch roots (qbench `--compare`, against the previous build), with the same
  nonzero flags:
  - caffeine def2-SVP, 14.6 M quartets: max |diff| 1.1e−16 at |value| 4.8;
  - def2-TZVP, 88.6 M quartets: 1.7e−16 at 8.0.
- **PySCF's checks** on the laptop with the new qcint swapped in (`LD_LIBRARY_PATH`; the `uni` build, whose ERIs
  are bitwise those of the final one):
  - `kernels.py`: ALL PASS (rtol 1e−11);
  - `validate.py`: ALL PASS against pyscf-base. SCF energies within 2.5e−12, the benzene gradient within 2.8e−14,
    TDA excitations within 4.3e−15. Its one warning, r2SCAN in 24 cycles against pyscf-base's 25, is the
  same with the tree's own qcint.
- **PySCF's unit tests** on the laptop's `pyscf-sgx` (all of these changes, linked to the `uni` qcint):
  `sgx/test`, `sgx/grad/test`, `qmmm/test` (int1e_grids on MM charges) and `lib/gto/test/test_gridao.py`: 42
  passed, 2 failed. The two are `test_dm_screening`'s translational-invariance check, 7.08e−12 against 5e−12: qcint's
  known one (It6's upstream tests), the same 7.08e−12 with the `perf` tree on qcint-stock or qcint-pgo, and
  passing on pyscf-base.
- **Changes 4 and 5 are bitwise:** the contraction gives the same bits with both flag sets (kbench), and the
  default-mode SCFs with the cached projection give the same energies to the last digit printed
  (benzene −232.084241761618, caffeine −679.812776162158, same cycles).
- **The SGX SCFs** (node2, the A/B above): pjs energies within 3e−12 Eh of the old tree's, inside its own
  rep-to-rep spread (up to 2e−12 from the order of OpenMP's accumulation); default mode identical in every digit
  printed (−679.8127761621591 in all four runs); the same cycles everywhere.

### Looked at, not done
- **An optimizer for plain int1e_grids** (`int1e_grids_optimizer` returns NULL; the derivative kernels have one).
  - Each call redoes the setup an optimizer could hold, about 200 ns on caffeine (timed with dlsym'd pieces): the
    coefficients' logs 60 ns, the pair data (an exp per primitive pair) 105 ns, the nonzero-coefficient tables
    45 ns. That is 3–5% of an improved K build.
  - Not done: the pair data and the g-index tables depend on `env[PTR_RANGE_OMEGA]` (the screening estimate; ω < 0
    doubles the roots). An optimizer built under one ω and used under another would give wrong integrals, and
    PySCF's range-separated SGX path creates objects inside `with_range_coulomb`. The NULL optimizer cannot fail
    that way.
- **Three- and four-root fits on chunks:** at most 2% of int1e_grids on caffeine def2-TZVP. The bound: forcing
  those chunks through the large-x form (wrong values) saved 0.033 of 1.75 s.
- **Mixed chunks** (large-x lanes as a vector, only the others point by point): no measurable change.
- **(ss) without the gx = gy = 1 arrays:** bitwise the same, 4% of (ss), about 1% overall.
- **An erf form for one root** (`root1_check.c`): no better than vectorizing rys_root1's fits, which keep its
  values.
- **Tiling the contraction** over grid points (16–56 at a time): slower once the loop is vectorized.
- **Caching the integrals across cycles,** as It9 does for ERIs. By an estimate (not measured), reading an
  integral back costs about half of computing it now: about 1.6 ns per 8 bytes per thread at ~30 GB/s shared by 6
  threads, against 3.6 ns to compute it (280 M per thread-second). A cache would gain at most about 2× on what it
  holds. Caffeine/def2-SVP needs 15 GB
  per K build (1.9e9 integrals), C20H42 71 GB, and pjs's density screening changes the set from cycle to cycle.
- **PGO:** the qcint PGO training (`train_qcint_pgo.sh`) has no int1e_grids, so these paths are built without a
  profile, as before.

## It26: SGX re-explored for symmetries and repeated work (node2 and the laptop), 2026-11-04
Asked for by the user after It25: "Sure let's keep that flag change for now, could you reexplore the sgx code to see
if there are optimizations or symmetries that could be exploited for further speed improvements?" Exact only, as in
It25.

### Symmetries
SGX's K is K_μν = Σ_g X_μg Σ_λ A_νλ(g) F_λg, with A_νλ(g) the potential of the AO pair at grid point g.
- **Already used by PySCF:**
  - A_νλ(g) = A_λν(g): s2 shell pairs, one integral feeding both contractions (`nrs2_ijg_gj_gi`);
  - in default mode, J and K from the same integrals;
  - in the SGX gradient, translational invariance: only the grid derivative of A is computed, and the AO-center
    part is −∂A/∂g;
  - density and AO screening per batch.
- **One-center pairs** (both shells on one atom, so every primitive pair has the center P = A): far from the
  atom, the pair's potential is a finite multipole expansion, and the sum over primitive pairs could collapse
  into one evaluation per point.
  - Measured (gbench `--pairs same|diff`, caffeine def2-SVP, unscreened): one-center pairs are 14% of int1e_grids
    time. Their (ss) costs 21 ns per integral (5.8 primitive pairs, 91% at large x), two-center (ss) 6.8 ns.
  - Not done: all primitive pairs are at large x only beyond ~2.4 bohr for carbon's 1s core and ~6.4 bohr for
    2p×2p, and valence shells have one primitive. The upper bound is ~3–5% of int1e_grids.
- **Point-group symmetry:** would need symmetry-adapted grids, and most molecules have none.
- **Two-center primitive pairs** each have their own center P_p, so nothing collapses. One division and one
  square root per primitive pair and SIMD chunk (for 1/|g − P_p|) set a floor of about 1.5 ns per primitive pair
  and point on Zen 2. Two-center (ss) runs at 2.3.

### Repeated work found and removed
1. **qcint `sgx-exp` 1f1b739: the grid coordinates transposed by shuffles instead of gathers.**
   - `CINT1e_grids_loop` copies the coordinates of each block of points into x, y, z rows on every call. With
     three AVX2 gathers per SIMD chunk, that is about 170 gathers per 224-point call, and SGX makes one call per
     shell pair and batch, all with the same points.
   - Gathers are microcoded and slow on some CPUs, Zen 2 among them. Four points now take three loads, three
     `vperm2f128` and three `vshufpd`.
   - Bitwise the same integrals.
2. **qcint 7bb9b92: `int1e_grids_optimizer`, the per-call setup precomputed.** It returned NULL, so every call
   recomputed for its two shells:
   - the coefficients' logs;
   - the pair data (an exp per primitive pair);
   - the nonzero-coefficient tables and the g indices.
   That is about 200 ns per call (`bench/qcint/callcost.c`).
   - The optimizer now holds them: `CINTall_1e_grids_optimizer`, plus pair data for every ordered pair of shells,
     made by the same `CINTset_pairdata` call as the loop's.
   - **Bitwise:** the integrals equal the per-call path's in AVX2 and SSE3 builds (`bench/qcint/optcheck.c`,
     caffeine and C20H42, all ordered pairs). The AVX-512 and node2's PGO builds are within 1.4e−16: GCC compiles
     the two copies of the squared distance differently under `-ffast-math`.
   - **Layout:** the pair data are laid out as `CINTOpt_setij`'s, (i, j) next to (j, i). Row by row
     (`sx-opt2`) was 1.5–3% slower on node2 with the same values.
   - A first version took the pair data from `CINTOpt_setij`. Its (i < j) pairs are transposed copies whose
     centers are formed from the other end, which differed by up to 2.0e−15 on C20H42.
   - **The ω guard:** the pair data and g indices depend on `env[PTR_RANGE_OMEGA]` (the screening estimate; ω < 0
     doubles the roots). The optimizer is made only for ω = 0 and used only when the call's ω is 0 and it has
     pair data. With ω = ±0.3 set after it was made, the integrals are bitwise the per-call ones.
   - PySCF's range-separated SGX builds its objects inside `with_range_coulomb`, so it gets none. The derivative
     kernels' optimizers have no pair data, so they are never mistaken for this one.
   - SGX gets it with no PySCF change, through `make_cintopt(..., 'int1e_grids')`.
3. **PySCF `sgx-exp` 64b526734: the AO values on the grid kept across K builds.**
   - With enough memory, `get_loop_data` makes the whole grid one block, and every K build evaluated the same AO
     values on it.
   - They are now kept in `_pjs_data` (pjs), which is remade when the grids or molecule change, and on the SGX
     object for its grids (default mode).
   - They are dropped as soon as the grid takes more than one block.
   - Only read, so bitwise the same.
   - Memory: nao × ngrids doubles, 0.14 GB (caffeine/SVP) to 1.2 GB (C20H42/TZVP).

### node2 (6 threads; PGO builds of qcint)
**int1e_grids** (gbench, single thread, ns per integral, two runs each):

| qcint | caffeine def2-SVP | caffeine def2-TZVP | n-C20H42 def2-SVP |
|---|---|---|---|
| qcint-pgo (before It25) | 8.47 | 5.94 | 5.15 |
| `sx-fin` (It25, 3659e67) | 3.39 | 2.96 | 1.98 |
| + transpose (`sx-tr`, 1f1b739) | 3.10 | 2.77 | 1.76 |
| + optimizer, pair data from `CINTOpt_setij` (`sx-opt`) | 2.96 | 2.67 | 1.63 |
| + optimizer, pair data row by row (`sx-opt2`) | 3.04 | 2.71 | 1.68 |
| **+ optimizer, final** (`sx-opt3`, 7bb9b92) | **2.96** | **2.67** | **1.65** |
| total, against qcint-pgo | 2.86× | 2.22× | 3.12× |

- `sx-tr` is bitwise `sx-fin`. `sx-opt3` is bitwise `sx-opt` on SGX's pairs (i ≥ j); the SCF A/B below ran
  `sx-opt`.
- The cost per call drops from 8–15% of the time to 6–11%.

**The K build** (pjs, converged density; `pyscf-sgxprof26` on `sx-opt` with the AO cache, against It25's):

| case | K build | C driver | int1e_grids (thread-s) | eval_gto |
|---|---|---|---|---|
| caffeine def2-SVP | 1.59 → 1.39 s | 1.35 → 1.22 s | 6.67 → 5.92 | 0.072 s → kept |
| caffeine def2-TZVP | 5.51 → 5.06 s | 4.94 → 4.61 s | 23.5 → 21.4 | 0.125 s → kept |
| n-C20H42 def2-SVP | 7.61 → 6.53 s | 6.18 → 5.44 s | 30.0 → 25.6 | 0.334 s → kept |

- Default mode, caffeine/SVP: 1.31 s per J/K build (1.15 s C driver).

**SGX SCFs** (12 GB, ABBA, two runs each; `pyscf-sgx` = It25 against `pyscf-sgx26` = changes 1–3 on `sx-opt`;
`bench/results/node2/*node2-sgx6*`):

| B3LYP SCF | It25 | It26 | | before It25 | original PySCF | exact, modified tree |
|---|---|---|---|---|---|---|
| pjs, caffeine def2-SVP | 36.4 s | 32.8 s | 1.11× | 66.5 s | 92.7 s | 8.7 s |
| pjs, caffeine def2-TZVP | 124.3 s | 115.9 s | 1.07× | 193.6 s | 253.1 s | 176.2 s |
| pjs, n-C20H42 def2-SVP | 105.9 s | 94.1 s | 1.13× | 202.6 s | 270.5 s | 31.1 s |
| default mode, caffeine def2-SVP | 34.3 s | 30.8 s | 1.11× | 67.8 s | 94.2 s | 8.7 s |

- **Energies:** pjs within 2.7e−12 Eh of It25's, inside its rep-to-rep spread; the same cycles.
- **Default mode:** within 2.3e−12. It is not bitwise reproducible either: It25's tree gave −679.8127761621591
  in the It25 runs and −…1589 now.
- **Since before It25:** 2.0–2.2× (pjs 1.67× at caffeine/TZVP). Against the original PySCF, 2.2–3.1×.
- **Against exact:** the exact SCF (It9's cached ERIs) stays 3.0–3.8× faster at def2-SVP. SGX is 1.52× faster at
  caffeine/def2-TZVP.

### Tried, no gain
- **`_dot_ao_dm_l1` (fg = D χ) with the AOs j of a shell blocked, 8 at a time,** so that each AO row is read once
  per block instead of once per j. Bitwise the same (the sums keep their order), but no faster on the laptop
  (0.057–0.067 s against 0.060 s for caffeine def2-SVP's whole grid, `bench/diag/sgxdot_check.py`); reverted. The
  56-point accumulator already amortizes the strided density loads, and the screening keeps the loops short.

### Left
- **A semi-direct SGX: reuse the integrals across cycles.** They do not depend on the density.
  - Per integral, (ss) and (ps) blocks cost 4–10 ns to compute against about 2 ns to read back. That read cost is
    an estimate: 8 bytes at ~25 GB/s shared by 6 threads.
  - The other classes cost 1.6–3.3 ns, so a cache should hold the expensive blocks first.
  - Caffeine/SVP's (ss)+(ps) blocks are 4.3 GB per K build and 45% of int1e_grids time, about −20% of a K build if
    cached.
  - TZVP and C20H42 need 10–27 GB for the same set; with 4 GB, about −10%.
  - pjs's density screening changes the needed set from cycle to cycle, so the cache must allow misses.
  - Memory against time, for the user to decide.
- **The grid transpose once per batch instead of once per call** (an estimated ~120 ns per call now) would need
  an int1e_grids interface that takes the transposed grids.
- **The one-center collapse** above: ≤ 3–5% of int1e_grids.
- **SMT:** 12 threads on node2's 6 cores do not help. The caffeine/SVP C driver takes the same 1.22 s with 2×
  the thread-seconds, and the SCF is slower (41.5 s against 33.5 s).

## node2: B3LYP/PCM memory at ~1140 basis functions, 2026-11-04
Asked for by the user: "On Node2 could you create a molecule with ~1140 basis functions and run B3LYP with PCM using
the new and old code? I believe it may run out of memory and want to diagnose where that may be coming from."
- **Setup:**
  - n-C26H54/def2-TZVP: 80 atoms, 1130 AOs, and 9,998 PCM surface points (C-PCM, water, Lebedev 302 per atom),
    so one surface matrix is 0.80 GB.
  - node2: 15 GB RAM, 6 threads, PySCF's default `max_memory` (4000 MB).
  - `bench/diag/pcm_memory.py` samples the RSS every 0.2 s by phase, and its watchdog stops a run at 13 GB.
  - Scripts `scripts/node2_pcm.sh` and `node2_pcmfix.sh`; logs `bench/results/node2/node2_pcm_*.log`.

| tree | energy (Eh) | cycles | peak RSS (kernel) | where | SCF |
|---|---|---|---|---|---|
| original (`pyscf-base`) | −1023.7319952041 | 9 | 11.2 GB | PCM `get_D_S` | 2494 s |
| modified (`pyscf`) | −1023.7319952041 | 9 | 13.4 GB | PCM `get_D_S`, on top of the 2.7 GB ERI cache | 2704 s |
| modified + `pcm-mem` dfb50b018 | −1023.7319952040 | 9 | 6.5 GB | PCM `_get_vind` | 2688 s |

- **The peak is PCM's `get_D_S` (`PCM.build`, the first SCF cycle).** It formed S and D from about 13 surface ×
  surface temporaries at once:
  - two `meshgrid` copies of the charge exponents;
  - the distances and their products;
  - two (n, n, 3) displacement arrays.
  That is 10.4 GB above its start for 9,998 points (the laptop measures the same), and nothing
  in it looks at `max_memory`. Every other phase stays under 4 GB in the original tree (XC 3.9, PCM's integral
  steps 3.6, J/K 2.9).
- **It scales with the square of the surface points, which grow with atoms, not basis functions.** n-C47H96/def2-SVP
  (143 atoms, 1138 AOs) has 17,747 points: 2.5 GB a matrix, ~33 GB for stock `get_D_S`.
- **The modified tree adds its ERI cache (It9):**
  - It is sized from `max_memory` minus the RSS at the first J/K build, here "up to 2691 MB". That happens before
    PCM exists, so PCM's memory comes on top.
  - The RSS then stays at 5.4 GB, over the 4 GB `max_memory`. PCM's integral blocks, which are sized from what is
    left, drop to their floor of 8 points.
- **The fix (`pyscf` branch `pcm-mem`, dfb50b018):** `get_D_S` a block of rows (~128 MB of temporaries) at a time,
  with the same expression for every element.
  - Bitwise the same S and D (C26H54 surface); C6H14 B3LYP/C-PCM gives the same energy in every digit.
  - `get_D_S` peaks 1.8 GB above its start instead of 10.4. The SCF's peak drops from 13.4 to 6.5 GB.
- **PCM's integral steps trust `max_memory`:** `_get_v`/`_get_vmat` take (`max_memory` − RSS)·0.9/(8·nao²) points per
  block.
  - With `max_memory` near or above the RAM, one block can outgrow it. With 20000 MB on node2, a test of mine asked
    for ~15.7 GB and the kernel OOM-killed it, and only it.
  - `PYSCF_MAX_MEMORY=12000` (the SGX benchmarks' setting) with this SCF in the modified tree would likely do the
    same.
- **The time is mostly PCM's, and PCM's integrals are where the modified tree loses its 8%.** `_get_v` + `_get_vmat`
  per SCF cycle, by block size (`bench/diag/pcm_blk_time.py`, `scripts/node2_pcmblk.sh`;
  `bench/results/node2/node2_pcm_blk_time.log`):

| block | original | modified |
|---|---|---|
| 8 points | 139 s | 155 s |
| ~125 points | 128 s | 144 s |
| ~475 points | 128 s | 143 s |

  - The SCF makes 11 such calls.
    - The original SCF runs them at ~100–120 points (from its RSS of ~2.8 GB between phases): ~1410 s, 57% of its
      2494 s.
    - The modified one runs them at the 8-point floor: ~1710 s, 63% of its 2704 s.
  - That is ~300 s more, more than the whole 210 s difference. The rest of the SCF (J/K, XC, PCM build and solves) is
    only ~90 s faster in the modified tree (~995 against ~1085 s), so its faster J/K and XC hardly show here. That
    rest was not split further.
  - The split of `_get_v` (`bench/diag/pcm_int3c_time.py`, `scripts/node2_pcmint3c.sh`;
    `bench/results/node2/node2_pcm_int3c.log`; 20 blocks of 123 points, run twice, equal to 3 digits):
    - the int3c2e integrals take 0.615 s a block with stock libcint and 0.712 s with qcint-pgo (+16%);
    - the einsum takes 0.177 s in both.
  - PCM's Python code and libcgto's 3-center driver are the same in both trees, so the integral library makes the
    difference: qcint's int3c2e on (ij|g) triples, with g one primitive s function per surface point.
    - qcint's PGO training has no 3-center integrals, and `-fprofile-partial-training` compiles them as without a
      profile.
    - Stock qcint was not measured.
  - Both steps use `aosym='s1'` (all ordered AO pairs) and `numpy.einsum`.
- **Not done:**
  - C-PCM keeps D (not needed for its energy) and R = −f·I as dense matrices: 1.6 GB of the 2.4 GB resident.
  - The PCM gradient's `get_dD_dS` has the same full-matrix pattern with (3, n, n) tensors and would not fit here.
  - The ERI cache could be sized after PCM is built. That would also keep PCM's blocks off their 8-point floor.
  - PCM's integrals, in both trees: `aosym='s2ij'` with BLAS contractions would halve them, with differences at the
    rounding level.
  - Or GPU4PySCF's route: its PCM calls `int1e_grids(mol, grid_coords, dm=..., charge_exponents=charge_exp**2)`,
    contracted directly.
    - On the CPU, qcint's int1e_grids takes one omega per call, so the points would be grouped by exponent, each
      group with omega = its exponent.
    - PCM's exponents, XI/(R_vdw·√w), take one value per Lebedev weight class and atomic radius, a few dozen here.
    - That is the SGX integral, made 2.0–2.6x faster in It25/It26 (at omega = 0).

## node2: ORCA 6.1.1 on the B3LYP/PCM system, 2026-11-04
Asked for by the user: "Could you run an orca timing comparison on this system?" The system is the one of the
section above: n-C26H54/def2-TZVP, B3LYP, C-PCM (water).
- **Setup:**
  - ORCA 6.1.1, the user's install on node2. It runs 6 MPI ranks (`OMP_NUM_THREADS=1`, `%maxcore 1800`); PySCF ran 6
    OpenMP threads.
  - OpenMPI 4.1.8 for it, built in user space by `scripts/node2_openmpi.sh` (`~/Chemistry/openmpi-4.1.8`). It needs
    the Fortran bindings: with a C-only build, `orca_startup_mpi` fails in `MPI_Type_match_size` (`MPI_ERR_ARG`).
  - Inputs in `bench/orca/c26/`, run by `scripts/node2_orca.sh`. `bench/diag/rss_watch.py` sums the PSS of all ORCA
    and OpenMPI processes, so memory shared between the ranks counts once.
  - Raw outputs in `bench/results/node2/orca-raw/`, which is not in git: ORCA's EULA (3c, 3d) limits sharing data
    generated with ORCA to academic purposes. Summary: `bench/results/node2/node2_orca.log`.
- **Matched to PySCF:**
  - B3LYP/G, whose VWN-3 equals for a closed shell the VWN-RPA of libxc's B3LYP (PySCF's);
  - def2-TZVP;
  - C-PCM with ε 78.3553 and 302 Lebedev points on every sphere. ORCA's default radii are PySCF's (1.2 × Bondi:
    C 2.04, H 1.32 Å).
- **Not matched:**
  - the grid: ORCA's DefGrid2 has 326,210 points, PySCF's level 3 896,704;
  - convergence and guess: TightSCF against `conv_tol` 1e-9, PModel against minao;
  - the pruning of the surface: 10,546 points against 9,998.

| ORCA run | time | cycles | Coulomb + exchange | XC | PCM | peak memory | energy (Eh) |
|---|---|---|---|---|---|---|---|
| exact J/K | 1023 s | 12 | 915 s | 19 s | 61 s | 2.5 GB | −1023.7320596187 |
| RIJCOSX | 236 s | 12 | 122 s (RI-J 16, COSX 106) | 20 s | 61 s | 3.0 GB | −1023.7333863173 |
| out of the box (RIJCOSX, ORCA's CPCM(Water)) | 199 s | 12 | 122 s | 20 s | 33 s | 1.9 GB | −1023.7333747396 |

| PySCF run | time | cycles | PCM integral steps | the rest | peak memory | energy (Eh) |
|---|---|---|---|---|---|---|
| original | 2494 s | 9 | ~1410 s | ~1085 s | 11.2 GB | −1023.7319952041 |
| modified | 2704 s | 9 | ~1710 s | ~995 s | 13.4 GB | −1023.7319952041 |
| modified + `pcm-mem` | 2688 s | 9 | ~1710 s | ~980 s | 6.5 GB | −1023.7319952040 |

- ORCA's time is its whole run; PySCF's is the SCF (its whole run is about 1 s longer).
- ORCA's out-of-the-box CPCM(Water): ε 80.151, "constant charge density", 6,610 points.
- PySCF's PCM integral steps are 11 × the per-cycle times of the section above. "The rest" is J/K, XC, the PCM build
  and solves, and DIIS, by difference.
- **ORCA's exact run is 2.4x faster than the original PySCF and 2.6x faster than the modified one. PCM makes the
  difference.**
  - ORCA's CPCM terms take 61 s for the whole SCF, ~5 s a cycle, plus 8.7 s of setup with a Cholesky factorization of
    the PCM matrix. PySCF's two PCM integral steps take 128–155 s a cycle.
  - The rest: PySCF ~1085 s (original) and ~995 s (modified) against ORCA's ~960 s without its CPCM terms. PySCF's grid
    has 2.75x the points; ORCA makes 12 cycles, PySCF 9 (11 Fock builds).
  - So the modified PySCF with PCM integrals as fast as ORCA's would be about as fast as ORCA's exact run. PySCF's J/K
    and XC were not timed separately.
- **Energies:** ORCA's exact energy is 64 µEh below PySCF's.
  - 20 µEh of it is the dielectric energy (−4.5028 against −4.4827 mEh), from the different surfaces. The rest is
    mostly the grids.
  - RIJCOSX is 4.3x faster than ORCA's exact run and 1.33 mEh below it.
- **Memory:** ORCA peaks at 2.5 GB in all (3.0 GB with RIJCOSX), against PySCF's 6.5–13.4 GB.

## node2: PCM's surface integrals through int1e_grids, a prototype, 2026-11-04
Asked for by the user: "Do you have ideas about how the PCM integrals could be done differently to speed them up?
Does the GPU4PySCF show a more efficient alternative?"
- **What GPU4PySCF does** (`gpu4pyscf/solvent/pcm.py`, `gto/int3c1e.py`, `lib/gint/g3c1e.cu`):
  - Its `int1e_grids(mol, grid_coords, dm=... | charges=..., charge_exponents=...)` computes the two contractions
    directly. The (ij|g) tensor is never formed.
    - The density side applies the HRR to the density: D becomes (L+1)(L+2)(L+3)/6 components per shell pair, at
      the combined angular momentum L = l_i + l_j. Each surface point then takes only the vertical recursion and one
      dot product.
    - On the charge side, one thread per shell pair loops over all points and accumulates in registers.
    - Each point has its own exponent: a factor q/(p+q) on the roots and its square root on the prefactor.
  - `build()` makes one `lu_factor` of K; every cycle uses `lu_solve`.
  - For C-PCM and COSMO it makes S only (`with_D=False`) and applies R = −f as a scalar.
- **The same on the CPU, with what PySCF has:**
  - int1e_grids takes Gaussian charges through `env[PTR_RINV_ZETA]`, one exponent per call. PCM's exponents
    XI/(R_vdw·√w) take 24 values here, one per Lebedev weight class (12) and element, so the points go in 24 groups.
  - SGX's C driver has both contractions, with s2 symmetry: `SGXnrs2_ijg_ji_g` (Σ_ij D_ij (ij|g), the potential)
    and `SGXnrs2_ijg_g_ij` (Σ_g q_g (ij|g), the Fock term, lower triangle then `lib.hermi_triu`).
    `sgx_jk._gen_jk_direct(mol, 's2', True, False, tol)` gives them, with an overlap prescreen (here at 1e-15).
  - `bench/diag/pcm_int1e_proto.py` (`scripts/node2_pcmproto.sh`; `bench/results/node2/node2_pcm_int1e_proto.log`)
    compares the two paths at the initial guess density. It also times one Cholesky factorization of K against
    `_get_vind`'s two `numpy.linalg.solve`.

| n-C26H54/def2-TZVP, 6 threads | original tree (libcint) | modified tree (qcint) |
|---|---|---|
| potential: int3c2e → int1e_grids | 64.6 → 10.9 s (5.9x) | 72.7 → 8.8 s (8.2x) |
| Fock term | 63.8 → 11.1 s (5.7x) | 72.0 → 9.1 s (8.0x) |
| solves: two `solve` → one Cholesky, then a solve | 5.6 → 1.9 s, then 0.43 s | 5.4 → 1.9 s, then 0.43 s |

- **Exact to rounding:** max |dv| 1.7e-12 (|v| up to 19.9), max |dV| 2.1e-17, E_diel within 1.9e-14 Eh,
  tr(D dV) 6e-16. q from the Cholesky factorization is within 5.5e-18. For C-PCM the two solves give the same q, since
  K = S is symmetric and R = −f·I.
- **qcint's int1e_grids is faster than libcint's (8.8 against 10.9 s), while its int3c2e is slower.**
- **Projection for the SCF of the sections above, not measured:**
  - modified tree: 2704 s → ~1140 s. The rest stays ~936 s; PCM integrals 11 × 17.9 s; one Cholesky plus 11 solves.
  - original tree: 2494 s → ~1270 s.
  - ORCA's exact run took 1023 s; its CPCM terms are still ~3.5x faster per cycle (~5 s against 17.9 s).
- **The new path needs no (nao, nao, block) buffer.** The integral steps no longer depend on `max_memory`, so the
  8-point floor and the out-of-memory risk go away.
- **Further steps (not done):**
  - qcint's Gaussian-charge branch of int1e_grids (`zeta > 0`) still takes the Rys roots point by point. It25's
    chunked roots cover only the point-charge branch, but this branch has the same x, scaled by ζ/(ζ + a_ij).
  - A per-point exponent in qcint would make the grouping unnecessary.
  - A GPU4PySCF-like kernel: the HRR on the density for the potential, and for the Fock term the transpose
    (accumulate the combined-L components over the points, then one HRR per pair). That saves the per-point HRR,
    the c2s and the written (ij|g) block.
  - PCM gradients use the same int3c2e/fakemol pattern; int1e_grids_ip, as in the SGX gradients, would apply.
  - Not exact, so opt-in only: fewer surface points (ORCA's default discretization gave 6,610 here) and a multipole
    far field.

## The new PCM code (pyscf `pcm-mem` bd44b24c9) on the B3LYP/PCM system, 2026-11-04
The user said "Yes please do that" to: int1e_grids for the integrals, K factorized once, no D or dense R for C-PCM, on
the `pcm-mem` branch, then a full SCF on node2.
- **The change** (`pcm.py`, `grad/pcm.py`, `hessian/pcm.py`, `test/test_pcm.py`):
  - `_int1e_grids_dot` is the prototype's path: int1e_grids under `mol.with_rinv_zeta(ξ²)` for each group of equal
    exponents, through `sgx_jk._gen_jk_direct(mol, 's2', ...)`, with an overlap cutoff of 1e-15. `_get_v` and
    `_get_vmat` call it.
    - On n-C12H26/def2-TZVP the cutoff left the results as with none (max |dv| 6.3e-13 against int3c2e either way),
      and was 15% faster. At 1e-13 a difference showed (|dV| 9.7e-16).
  - `_K_solve` factorizes K at its first solve and keeps the factor in `_intermediates`: `K_cho` (Cholesky) for C-PCM
    and COSMO, where K = S; `K_lu` otherwise.
    - It serves `_get_q` (in `_get_vind` and `_B_dot_x`) and the gradient's and Hessian's solves of v.
    - SMD's own `build()` needs no change.
  - C-PCM and COSMO make no D and keep `R = None`; `_R_dot` applies R = −f, or the dense R of the other models, to
    the last axis.
    - Their two solves give the same charges, so `_get_q` makes one.
    - The Hessian's C-PCM `@ R` and `get_dqsym_dx_fix_K_R` use `_R_dot`.
  - `test_memory_blocking` (gh-3266) instrumented `df.incore.aux_e2`, which is no longer called. It now checks that the
    results do not depend on `max_memory`, and checks them against the int3c2e integrals of fakemol's charges.
- **Laptop checks against the code before:**
  - `bench/diag/pcm_check.py` (formaldehyde/def2-SVP): SCF energies within 1.7e-13 for C-PCM, COSMO, IEF-PCM,
    SS(V)PE, UKS and Cartesian, with the same cycles.
  - Also: gradients 2.7e-14, RHF Hessians (C-PCM, IEF-PCM) 2.3e-13, TDA with equilibrium solvation 2.8e-13, SMD's
    electrostatics 6e-17.
  - `pyscf/solvent/test`: PCM, PCM gradient, Hessian and TDSCF, SMD and COSMO-RS: 74 passed, 47 skipped. The skips
    are SMD's Fortran library, not built here, and PCM-TDDFT gradients, not available.
- **node2, the full SCF** (`scripts/node2_pcmint.sh`; `bench/results/node2/node2_pcm_pyscf-pcmint.log`,
  `node2_pcm_pyscf-base-pcmint.log`):
  - The branch's solvent files went into copies of both trees (`pyscf/solvent` is the same in both before the branch).
  - `bench/diag/pcm_memory.py` now also gives each phase's wall time.

| run | SCF | J/K | XC | PCM integrals + solves | peak RSS | energy (Eh) |
|---|---|---|---|---|---|---|
| original tree, old PCM code | 2494 s | | | ~1410 + ~62 s | 11.2 GB | −1023.7319952041 |
| original tree, new PCM code | 1272 s | 868 s | 146 s | 242 + 9 s | 4.2 GB | −1023.7319952041 |
| modified tree, old PCM code | 2704 s | | | ~1710 + ~59 s | 13.4 GB | −1023.7319952041 |
| modified tree, new PCM code | 1122 s | 719 s | 191 s | 197 + 8 s | 5.7 GB | −1023.7319952041 |
| ORCA, exact J/K | 1023 s | 915 s | 19 s | 61 s (+ 8.7 s setup) | 2.5 GB | −1023.7320596187 |

- **The SCF is 2.4x faster in the modified tree and 2.0x faster in the original one**, with the same 9 cycles. The
  cycle energies agree within 1e-11 Eh (the printed digits). The PCM build takes 2.2 s; the projection was ~1140 s.
- **The modified tree's XC is slower than the original's: 191 against 146 s.**
  - Its RSS stays above `max_memory` (4.7 GB against 4000 MB): the ERI cache (2.7 GB, sized at the first J/K build,
    before PCM) plus PCM's S and its Cholesky factor (1.6 GB).
  - So the XC blocks run at their floor and the fused XC has no room for its radial cache. Not measured further.
  - Sizing the cache after PCM is built, or leaving room for the later phases, is the open option.
- **The modified tree's J/K is 1.21x faster than the original's (719 against 868 s);** the 2.7 GB cache holds only a
  part of the ERIs at this size.
- **Against ORCA's exact run** (1023 s): PySCF's J/K is faster (719 against 915 s, with 11 Fock builds against
  ORCA's ~12).
  - The XC is 10x slower: the grid has 2.75x the points, at ~4x the cost per point.
  - PCM still takes 205 against ~70 s.

## PCM merged, the solvent first in get_veff, SIMD roots for Gaussian charges, 2026-11-04
The user said "All those sound good" to three steps: merge `pcm-mem` into `perf`; size the ERI cache after the PCM
build; SIMD Rys roots for qcint's Gaussian-charge branch of int1e_grids.
- **`pcm-mem` merged:** `perf` fast-forwarded to bd44b24c9. The PCM tests pass, and node2's `pyscf` tree has the
  branch's solvent files.
- **The solvent part first** (pyscf `perf` f1a9356c8, branch `pcm-cache`):
  - Before, `SCFWithSolvent.get_veff` made the J/K and XC first. Their caches were sized at their first calls, before
    the solvent model existed.
  - Now the solvent part comes first; it depends on dm only. `dm=None` becomes the density matrix, as in the base
    get_veff.
  - Laptop: `pcm_check.py` as before; `pyscf/solvent/test` 129 passed (ddCOSMO and ddPCM share the mixin).
- **qcint SIMD roots for Gaussian charges** (qcint `sgx-exp` 54bef5c):
  - The last branch of `CINTg0_1e_grids` covers Gaussian charges, the long-range operator and both. It now takes the
    roots a SIMD chunk at a time, as the bare Coulomb branch does: one root inlined, all-large-x chunks, two roots by
    `CINTrys_roots_chunk`.
  - It uses x = a0·|r_ij − r_g|² and t² times θ; the bare Coulomb branch is not touched.
  - Laptop, int1e_grids of n-C6H14/def2-TZVP on 600 points: long range, Gaussian charge and both agree with stock
    libcint within 2.7e-16, as `sgx-exp` did before; the bare operator is bitwise the same.
  - node2 (`scripts/node2_zeta.sh`, PGO build `qcint-sx-zeta`; `bench/results/node2/node2_zeta.log`): SGX's
    integrals of caffeine and C20 (1.36e9) are bitwise those of `qcint-sx-opt3`, in the same time.
  - PCM's integrals of n-C26H54/def2-TZVP (`bench/diag/pcm_int_time.py`, 6 threads):

| qcint | `_get_v` | `_get_vmat` |
|---|---|---|
| `perf` (qcint-pgo) | 8.76 s | 9.03 s |
| `sgx-exp` before (qcint-sx-opt3) | 8.37 s | 8.67 s |
| `sgx-exp` 54bef5c (qcint-sx-zeta) | 3.93 s | 4.18 s |

  - Against int3c2e: max |dv| 1.6e-12 and max |dV| 1.9e-17 with each build.
- **The full SCF on node2** (modified tree, B3LYP/C-PCM, max_memory 4000 MB; `node2_pcm_pyscf-pcmcache.log`,
  `node2_pcm_pyscf-sxzeta.log`; `scripts/node2_pcmcache.sh`, `node2_pcmzeta_scf.sh`):

| modified tree | SCF | J/K | XC | PCM | peak RSS |
|---|---|---|---|---|---|
| old PCM code | 2704 s | | | ~1770 s | 13.4 GB |
| new PCM code (bd44b24c9) | 1122 s | 719 s | 191 s | 205 s | 5.7 GB |
| + the solvent first (f1a9356c8) | 1045 s | 783 s | 51 s | 205 s | 3.1 GB |
| + qcint `sgx-exp` 54bef5c (`LD_LIBRARY_PATH`) | 920 s | 763 s | 51 s | 99 s | 3.1 GB |
| ORCA, exact J/K | 1023 s | 915 s | 19 s | ~70 s | 2.5 GB |

- **All runs give −1023.7319952041 in 9 cycles;** the cycle energies agree within 1e-11.
- **With the solvent first, 1508 MB are left for the ERI cache, under 1% of the ERIs, so `semi_direct_eri` stores
  none.** It9's rule is None below 1%. The 2.7 GB cache before held about 1%: it saved 64 s of J/K, but it pushed the
  RSS over `max_memory`, which cost the XC 140 s.
- **The XC at its floor (224-point blocks) took 3.7x the time it takes with room (191 against 51 s);** a small
  `max_memory` margin is costly for the fused XC.
- **The last line needs qcint `sgx-exp` (6 commits on `perf` a95651f) in the modified tree's build.** It is not merged.
  Its J/K is 2.5% faster from It25's roots in the ERIs.

## qcint `sgx-exp` merged into `perf`; the semi-direct 1% rule, 2026-11-04
The user said "Let's merge" and asked: "For lowering the cache threshold is there any downside?"
- **The merge:** qcint `perf` fast-forwarded to `sgx-exp` 54bef5c (It25, It26, the Gaussian-charge roots).
  - qcint-pgo rebuilt in place on the laptop and node2; the trees' `deps` link it, and the installed `cint.h` and
    `cint_funcs.h` are unchanged. The old builds are kept as `install/qcint-pgo-a95651f`.
  - node2's `qcint/src` has the merged sources (`scripts/node2_qcintmerge.sh`; `bench/results/node2/node2_qcintmerge.log`).
- **ERIs, new against old** (qbench; laptop water and caffeine, node2 caffeine SVP and TZVP): within 1.1-1.7e-16, with
  the same nonzero quartets; water's int2e_ip1 too.
  - node2, one thread: caffeine/SVP int2e 9.03 -> 8.53 s, caffeine/TZVP 70.5 -> 68.7 s.
- **PySCF tests on the laptop** (gto/test_moleintor, scf/test_vhf, sgx, solvent, dft/test_numint): 197 passed. The 2
  failures are `test_dm_screening`'s 7.08e-12 against 5e-12, qcint's known one (It6), the same with the old build.
- **The PCM SCF with the merged build, no `LD_LIBRARY_PATH`:** 918.6 s, −1023.7319952041 in 9 cycles, 3.1 GB, as the
  qcint-sx-zeta run (`node2_pcm_pyscf-merged.log`).
- **The 1% rule, measured** (`bench/diag/pcm_memory.py --sd-min-fraction 0.001`, a copy of `_vhf.semi_direct_eri` with
  that share; `node2_pcm_pyscf-merged-sd0.001.log`):

| semi-direct rule | ERIs stored | SCF | J/K | XC | peak RSS |
|---|---|---|---|---|---|
| none below 1% (It9) | none (1505 MB available) | 918.6 s | 762.7 s | 50.9 s | 3.1 GB |
| none below 0.1% | 0.60%, 1480 MB | 919.1 s | 729.0 s | 85.2 s | 4.6 GB |

  - The cache saved 34 s of J/K, and the XC lost 34 s: its blocks are sized from the memory the cache took.
  - The energies agree within 1e-11 cycle by cycle.
  - The threshold binds only when memory is short, which is when the cache and the XC compete for it. So lowering it
    trades XC time for J/K time there, and with room it does not apply.
  - A better rule would size the cache after a reserve for the XC's blocks. Not done.

## PCM's surface integrals in one call over the threads (pyscf `perf` 6acd867c1), 2026-11-04
The user said "This is quite competitive with orca although the PCM is still notably slower", then "Sure and then we
can do the GPU style kernel" to doing this first.
- **Where the time went:**
  - py-spy (`--native`), laptop, n-C12H26/def2-TZVP, one thread:
    - int1e_grids 76%: `CINTg0_1e_grids` 44% (the roots in it 5%), `CINTgout1e_grids` 19%, c2s 7%;
    - the contractions 21% (potential 13%, Fock term 8%);
    - the per-call setup (`_gen_jk_direct`) 0.013 s.
  - 1, 2, 4 and 8 threads took 1.00, 0.83, 0.79 and 0.84 s. SGX's driver splits its work by 224-point batch, and each
    group of equal exponents (one driver call) held one or two.
- **The change:**
  - `SGXnr_direct_drv_batches` takes a table of batches with an exponent for each, set in each thread's copy of env.
    `SGXnr_direct_drv` is the same loop with fixed batches.
  - `_int1e_grids_dot` sorts the points by exponent (stable), cuts each group into batches of up to 224 points and
    makes one call.
- **Exactness:**
  - Each point's sum is as before, and the potential is bitwise the same from run to run. The Fock term's per-thread
    sums are added in the threads' order, as in SGX's J (1.7e-17 from run to run).
  - `pcm_check.py` against the code before the PCM work: energies 1.7e-13, gradients 2.0e-14, TDA 1.6e-13, Hessians
    4.7e-13.
  - `pyscf/solvent/test` and `pyscf/sgx/test`: 137 passed, and the 2 known qcint `test_dm_screening` failures.
- **Speed:**
  - Laptop (C12H26): 1.01, 0.55, 0.33 and 0.25 s at 1, 2, 4 and 8 threads.
  - node2 (`scripts/node2_pcmpar.sh`; `bench/results/node2/node2_pcmpar.log`, `node2_pcm_pyscf-pcmpar.log`):
    `_get_v` 3.93 -> 1.37 s, `_get_vmat` 4.18 -> 1.42 s.
  - The SCF: 918.6 -> 857.6 s, −1023.7319952041 in 9 cycles, 3.1 GB.
  - PCM 99 -> 39 s in all. ORCA's CPCM terms take ~70 s; its exact run 1023 s.

## The GPU-style PCM kernel, an experiment that loses on node2, 2026-11-04
The user had said "...then we can do the GPU style kernel".
- **What it is** (qcint branch `pcm-kernel` 08cc5d9, pyscf branch `pcm-kernel` bbf8aecad; neither merged):
  - `int1e_grids_dm_contract_cart` and `int1e_grids_charge_contract_cart` (`src/cint1e_grids_contract.c`) take one
    shell pair over all the batches. The pair is ordered so that A is the larger shell.
  - `CINTg0_1e_grids` runs with lj set to 0, so it does only the vertical recursion, to li+lj on A.
  - The density goes once to A's monomials t, li <= |t| <= li+lj, through (x−B)^j = Σ_k C(j,k) (A−B)^(j−k) (x−A)^k.
    Each point then takes Σ_t D_t gx gy gz, factored over z, y and x. General contractions are folded in per
    primitive pair.
  - For charges, the sums over the points are taken on the monomials, and the HRR is applied to them at the end.
  - `SGXnr_grids_contract_drv` runs the shell pairs, a fixed cyclic set per thread; the potential is reduced in thread
    order.
  - `pcm._int1e_grids_contract` works on Cartesian functions, with c2s on the matrices, and is taken when the library
    has the kernels.
- **Exact:**
  - Against int1e_grids_cart for every ordered shell pair of formaldehyde: def2-TZVP within 4.7e-15 relative a pair,
    cc-pVTZ (general contractions) 1.7e-14.
  - Against the SGX path: C6H14 and C12H26, spherical and Cartesian, |dv| <= 4.7e-13, |dV| <= 4e-16
    (`bench/diag/pcm_kernel_check.py`, `pcm_contract_vs_sgx.py`).
- **Speed against the SGX path:**

| | `_get_v` | `_get_vmat` |
|---|---|---|
| laptop (Zen 5, AVX-512, non-PGO), C12H26, 1 thread | 0.99 -> 0.81 s | 1.01 -> 0.86 s |
| node2 (Zen 2, AVX2, PGO), C26H54, 1 thread | 7.75 -> 9.45 s | 8.04 -> 9.44 s |
| node2, C26H54, 6 threads | 1.36 -> 1.65 s | 1.42 -> 1.65 s |

  (`scripts/node2_pcmkernel.sh`; `bench/results/node2/node2_pcmkernel.log`)
- **Why:**
  - py-spy (laptop, one thread): `CINTg0_1e_grids` 35% + roots 7%, and the dot products 53%.
  - The dot products over the monomials cost about as many FMAs as libcint's per-point products they replace: 31
    against 36 for (dd), 74 against 100 for (ff). So the HRR, the c2s and the contraction pass are all that is saved.
  - Each FMA needs two loads (the density's broadcast and a strided gz). With AVX2's four lanes that halves the FMA
    rate.
  - Keeping a y/z row per root or the tz run's sums in local arrays was slower: GCC keeps them in memory, since their
    sizes are run time.
  - GPU4PySCF gets its gain from kernels templated on L, which keep everything in registers. On the CPU that would
    need generated code for each (li, lj).
- **The laptop and node2 are back on `perf`:** builds, sources and node2's pyscf tree; node2 keeps
  `install/qcint-sx-contract`.
- **What is left of PCM:** ~3.6% of the SCF (31 s of 857 s). A templated or generated kernel could at most take a
  fraction of that.

## ORCA's RIJCOSX against PySCF's SGX, with PCM, on the large system (node2), 2026-11-05
Asked for by the user: "How does the large system orca RIJCOSX PCM compare to PySCF SGX PCM?" The system is
n-C26H54/def2-TZVP, B3LYP, C-PCM (water), as in the ORCA comparison above.
- **PySCF:** the `pyscf` tree (`perf` with the new PCM code, qcint `perf` with It25 and It26) and `sgx.sgx_fit(mf,
  pjs=True)`, the RIJCOSX-like setup:
  - density-fitted J with 2,922 auxiliary functions (on disk: `PYSCF_TMPDIR`, since node2's /tmp is tmpfs);
  - SGX K with P-junction screening, on SGX's default grid (227,904 points in the last cycle);
  - C-PCM as in the exact runs; 6 threads; `max_memory` 4000 MB.
  - `bench/diag/pcm_memory.py --sgx pjs`, `scripts/node2_pcmsgx.sh`; `bench/results/node2/node2_pcm_pyscf-sgx-pjs.log`.

| run | time | cycles | J and K | XC | PCM | peak memory | energy (Eh) | error against own exact |
|---|---|---|---|---|---|---|---|---|
| ORCA RIJCOSX, the matched CPCM | 236 s | 12 | 122 s (RI-J 16, COSX 106) | 20 s | 61 s (+ 8.7 setup) | 3.0 GB | −1023.7333863 | −1.33 mEh |
| ORCA RIJCOSX, its CPCM(Water) | 199 s | 12 | 122 s | 20 s | 33 s | 1.9 GB | −1023.7333747 | |
| PySCF SGX pjs | 560 s | 9 | 461 s | 51 s | 41 s | 3.5 GB | −1023.7328749 | −0.88 mEh |
| PySCF exact (`perf`) | 858 s | 9 | 761 s | 51 s | 41 s | 3.1 GB | −1023.7319952 | |
| ORCA exact | 1023 s | 12 | 915 s | 19 s | 61 s | 2.5 GB | −1023.7320596 | |

- **ORCA's RIJCOSX is 2.4x faster than PySCF's SGX, and all of that is the approximate J/K: 122 against 461 s.**
  - PySCF's SGX takes ~42 s a build on one grid of 228k points.
  - ORCA's COSX takes ~9 s a cycle on three grids (41,658, 85,740 and 185,684 points), the small ones in the early
    cycles. RI-J adds ~1.4 s a cycle.
  - XC (51 against 20 s; PySCF's grid has 2.75x the points) and PCM (41 against ~70 s) are as in the exact runs.
- **The errors are alike:** −0.88 mEh for PySCF's SGX against its exact energy, −1.33 mEh for ORCA's RIJCOSX against
  its own.
- **Approximate against exact in each code:** PySCF's SGX is 1.5x faster than PySCF's exact run, ORCA's RIJCOSX 4.3x
  faster than ORCA's exact run. The exact codes are within 1.2x of each other (858 against 1023 s); their
  approximations are not.
- **What is not in it:** pyscf `sgx-exp`'s SGX changes (It25 and It26, PySCF side; their K builds were 7–13% faster).
- **The default SGX mode (`pjs=False`: SGX J and K) crashes:** `assert i0 % BLKSIZE == 0` in `sgx_jk.get_jk_favorj`.
  - Outside debug mode, `get_jk_favorj` and `get_jk_favork` take a block of the grid from the memory left
    (`max(SGX_BLKSIZE, max_memory*1e6/8/((2+2*nset)*nao))`), not rounded to a multiple of `BLKSIZE` (56).
  - A grid that takes more than one block then starts its second block off the AO blocks. Here that is ~30,400 of the
    228k points at 4000 MB.
  - It is upstream's code (pyscf-base has it too). The earlier SGX runs had `max_memory` 12000, where one block took
    the whole grid.
  - The fix: round the block down to a multiple of `SGX_BLKSIZE`, as the debug branch does. Not done.

### PySCF's SGX set up as ORCA's RIJCOSX (node2), 2026-11-05
The user asked whether the default SGX mode is closer to what ORCA does: no. RIJCOSX takes RI-J (def2/J) and COSX
for the exchange only, which is `pjs`. The default mode takes J on the grid too. Then: "Yes please do that" to a
`pjs` run set up as ORCA's.
- **What differed from ORCA:**
  - **The J fitting basis.** For a hybrid, PySCF's `predefined_auxbasis` takes the JK-fitting `def2-tzvp-jkfit`
    (2,922 functions), though `pjs` fits only J. `def2-universal-jfit` has 1,868 functions, as many as ORCA's def2/J.
  - **The grids.** SGX's levels 0, 1 and 2 take Lebedev 50, 110 and 194 at most (`SGX_ANG_MAPPING`), like ORCA's
    GRIDX1, 2 and 3.
    - SGX's default is level 2 throughout (`grids_level_i = grids_level_f = 2`).
    - ORCA iterates on GRIDX1 and GRIDX2, then recomputes the exchange energy once on GRIDX3 (26.5 s).
- **`bench/diag/pcm_memory.py`** gains `--auxbasis`, `--sgx-levels I F` and `--sgx-final-level L`. The last
  evaluates the converged density's energy once more on level L, as ORCA does on GRIDX3.
  - Runs: `scripts/node2_pcmsgx2.sh`; `bench/results/node2/node2_pcm_pyscf-sgx-{orca,jfit,stage}.log`.

| PySCF SGX pjs | time | cycles | SGX J/K | XC | PCM | energy (Eh) | against PySCF's exact |
|---|---|---|---|---|---|---|---|
| defaults (jkfit, level 2) | 560 s | 9 | 461 s | 51 s | 41 s | −1023.7328749 | −0.88 mEh |
| jfit, level 2 | 544 s | 9 | 445 s | 51 s | 41 s | −1023.7333211 | −1.33 mEh |
| jfit, levels 0 -> 2 | 455 s | 10 | 350 s | 56 s | 45 s | −1023.7333211 | −1.33 mEh |
| jfit, levels 0 -> 1, then level 2 once (ORCA's way) | 374 s (318 + 56) | 10 | 258 s | 60 s | 48 s | −1023.7333210 | −1.33 mEh |
| ORCA RIJCOSX, the matched CPCM | 236 s | 12 | 122 s | 20 s | 61 s | −1023.7333863 | −1.33 mEh against ORCA's exact |

- **Set up as ORCA's, PySCF's SGX takes 374 against 236 s: 1.6x, from 2.4x.**
  - The grids gave most of it. The J basis saved only 16 s, since DF-J is small next to the exchange.
  - The last step's energy differs from the self-consistent level 2 by 4e-8 Eh. On level 1 alone the energy is
    −1.45 mEh off.
- **The errors are now the same:** −1.326 mEh against PySCF's exact, −1.327 mEh for ORCA against its own. That error
  is the J fitting basis's: with the JK-fitting basis it is −0.88 mEh.
- **What is left of the 1.6x:**
  - the exchange: 258 against 122 s, about 2x per grid point. ORCA's exchange takes ~9 s a cycle on 42k–86k points;
    PySCF's levels 0/1 take ~18 s a call on about as many;
  - the XC: 60 against 20 s, on a grid of 2.75x the points;
  - PCM is ahead (48 against ~70 s).
- **pyscf `sgx-exp`'s SGX changes** (7–13% on K builds) are still not in `perf`.

## The CPU setup in one command (`scripts/cpu_setup.sh`), 2026-11-05
The user asked for the CPU setup as a one-line command, like the GPU's:
`git clone https://github.com/Dpgibney/my-pyscf && cd my-pyscf && bash scripts/cpu_setup.sh`.
- **What it does:**
  - It clones the trees of `scripts/pins.txt` with depth 1 (tags and commits, from GitHub and GitLab) and makes
    the venv with the pinned numpy/scipy/h5py.
  - It builds in this order: OpenBLAS, libxc, a plain qcint, PySCF against it, qbench, then qcint with PGO in
    place. The PGO training needs a built PySCF tree for its molecule dumps, so the plain qcint comes first.
  - It ends with a water/def2-SVP B3LYP energy and the libraries loaded. `--with-base` adds pyscf-base with the
    stock libcint, and `bench/kernels.py` against it.
  - Each step is stamped with its trees' commits (`build/cpu_setup/`), so a rerun after new pins rebuilds only
    what changed; a new qcint rebuilds the plain qcint, PySCF and the PGO.
- **Fixes it needed:**
  - `dump_basis.py` had the laptop's path, and `train_qcint_pgo.sh` did not create `scratch/qcint`.
  - The dumps are now written before the instrumented build (`train_qcint_pgo.sh --dumps`), so the profile is
    the training alone, as on the laptop.
  - `pyscf-env.sh` defaults to the physical cores and 2/3 of the RAM, at most 20000 MB: 10 and 20000 on the
    laptop, as before, and 6 and 10738 on node2.
- **Tested on node2 from a fresh clone at another path (`~/cpu_setup_test`, `--with-base`): 20 min.**
  - With 12 jobs: OpenBLAS 299 s, libxc 131 s, qcint 24 s, PySCF 14 s, PGO 382 s, libcint 17 s, pyscf-base 10 s.
  - Water B3LYP: −76.3581418310 Eh in 7 cycles, −5.7e-14 from the laptop. `kernels.py`: all 77 arrays agree with
    pyscf-base.
  - A rerun: every step up to date, 1.8 s.
  - `fetch()` alone moved a clone to a new tag, an older tag, a bare SHA and back, each a depth-1 fetch. A tree
    with uncommitted changes stops it.

## Thread and memory defaults that follow a Slurm job's allocation, 2026-11-05
The user asked whether the setup works on a Slurm node where a job uses less than the node, then whether the
values could be dynamic or user-settable, since each job's request will vary. They chose defaults that follow each
job and stay overridable, with no 20000 MB cap inside jobs.
- **What was wrong:** `pyscf-env.sh` read the whole node (lscpu's cores, MemTotal). Under `taskset -c 0-3` (2 of the
  laptop's cores) it still set 10 threads; in a 6 GiB memory cgroup, still 20000 MB. A job given part of a node
  would oversubscribe its CPUs, or be OOM-killed once the semi-direct cache filled.
- **Now (`e082fa1`):** `scripts/resources.py` measures what the process may use.
  - Cores: the physical cores (`thread_siblings_list`) of its CPU affinity mask, which Slurm's binding or cpuset
    sets. At most `$SLURM_CPUS_PER_TASK` (else `$SLURM_CPUS_ON_NODE`), for clusters that don't bind jobs.
  - Memory: the least of MemTotal, the cgroup v1/v2 limits from the process's cgroup up, and `$SLURM_MEM_PER_NODE`
    (or `$SLURM_MEM_PER_CPU` x `$SLURM_CPUS_ON_NODE`; `--mem=0` counts as the whole node).
  - `pyscf-env.sh` sets `OMP_NUM_THREADS` to those cores and `PYSCF_MAX_MEMORY` to 2/3 of that memory, with the
    20000 MB cap only outside Slurm jobs. Exported values still win. `cpu_setup.sh` builds with the mask's CPUs
    and runs its checks on its cores.
- **Laptop** (CPUs 2k and 2k+1 share a core; scopes from `systemd-run --user --scope -p MemoryMax=...`):

| case | OMP_NUM_THREADS | PYSCF_MAX_MEMORY |
|---|---|---|
| nothing set (10 cores, 32 GB) | 10 | 20000 |
| `taskset -c 0-3` (2 cores x 2 threads) | 2 | 20000 |
| `taskset -c 0,2,4,6` (4 cores) | 4 | 20000 |
| 6 GiB memory cgroup | 10 | 4294 |
| Slurm `-c 3 --mem=8000` (variables only) | 3 | 5592 |
| Slurm `-n 4 --mem-per-cpu=2000` (variables only) | 4 | 5592 |
| Slurm `--mem=0` (whole node): no cap | 10 | 21586 |
| Slurm `-c 8 --mem=16G`, CPUs 0-7, 16 GiB cgroup | 4 | 11452 |
| Slurm `-c 8 --mem=64G` (more than the RAM) | 4 | 21586 |
| exported 7 and 1234 | 7 | 1234 |

  PySCF picks them up: `lib.num_threads()` 4 and `mol.max_memory` 11452 in the `-c 8 --mem=16G` case.
- **node2: `cpu_setup.sh --with-base` from a fresh clone as a `-c 6 --mem=8G` job** (`taskset -c 0-2,6-8`, an 8 GiB
  scope and Slurm's variables): 3 cores, 6 CPUs and 8 GB detected, 6 build jobs, all builds within the 8 GiB, 26
  min. Water B3LYP −1.4e-14 Eh from the laptop; `kernels.py` on 3 threads: all 77 arrays agree; then
  `OMP_NUM_THREADS=3 PYSCF_MAX_MEMORY=5726`.
- **A build on the user's cluster failed in PySCF's step**, and the script showed only the log's last 25 lines,
  other files' warnings from the parallel build. A failed step now prints the log's errors first (ninja's
  `FAILED:` lines, compiler and assembler errors, OOM kills, full disks), and the stamps include the GCC version,
  so a new compiler module rebuilds everything (`c463b11`). The cause is not known yet. Our changed C files compile
  cleanly with GCC 13 in gnu99 mode with `-Wpedantic`; their collapsed loops are rectangular.

## A segfault in qcint's int1e_grids under SMD, and SMD's missing module, 2026-11-05
The user's lenalidomide + HPO3(2-) / def2-TZVPD wB97M-V/SMD(water) job (grids (99,590), nlcgrids (50,194), 4
cores and 12 GB on their cluster) died in the first SCF cycle. Their diagnosis: only that geometry, in
`_int1e_grids_dot` (pcm.py:333), inside qcint's int1e_grids.
- **SMD's CDS module was never built.** Upstream compiles libsolvent (the Minnesota Fortran code of SMD's
  cavity-dispersion-solvent structure term) only with `-DENABLE_SMD=ON`, which is off by default. Every SMD
  calculation with our build stopped at its first energy with `RuntimeError: SMD module is not available`; a
  stand-in of the same composition (1001 functions) did on the laptop, confined to 4 cores and 12 GiB.
  - `build_pyscf.sh` now passes the option (`72f8bea`).
  - caffeine/def2-SVP SMD(water), modified against unmodified: B3LYP 2e-12 Eh apart, wB97M-V identical, 13
    cycles each.
- **The segfault: qcint read past the grid coordinates.**
  - CINT1e_grids_loop rounds the point count up to SIMDD and copied the padding lanes' coordinates from past
    the caller's last point: up to 7 points, 168 bytes, with AVX-512. Upstream qcint's gathers read the same.
  - Callers append the grids at the end of env, and the PCM driver gives each thread a copy of env that ends
    exactly there. So the read ran past the copy, and faulted when that crossed into an unmapped page, which
    depends on the number of surface points: only some geometries crashed.
  - AddressSanitizer showed it: a 32-byte read 16 bytes past a thread's 15,792-byte env copy, for water's SMD
    surface.
  - Fixed in qcint (`d7be30d`, tag `perf-2026-11-06`): the padding lanes repeat the block's last point.
    AddressSanitizer is clean for SMD and SGX SCFs and `mol.intor('int1e_grids')`, in AVX-512 and SSE builds.
    SGX and `mol.intor('int1e_grids')` had the same over-read, where the grids end a numpy array.
  - caffeine/def2-SVP B3LYP with C-PCM, IEF-PCM and SMD(water): within 2e-12 Eh of the previous build, same
    cycles. `kernels.py`: all 77 arrays agree with pyscf-base.
  - PySCF's solvent and SGX tests: 188 passed, 3 failed. `test_dm_screening` (RHF, UHF) fails with any qcint
    build, as before. `test_smd_grad::test_grad_solvent` misses Q-Chem's reference by 1.17e-4 against a 1e-4
    tolerance, and unmodified PySCF fails it too.
- **SMD's cost on this system** (8833 surface points, 2 threads): setup 34 s (D and S 7 s, the rest dense
  algebra, mostly D·A·S), CDS 0 s, K's factorization 9.5 s once, the potential and Fock term 18.4 s per cycle.
  A cycle takes 8-9 min on 4 cores (two exchange builds, XC on 1.18M points, VV10 on 242k), so SMD is about 2%
  of it. Its setup is upstream code that holds about six 8833 x 8833 matrices (0.62 GB each) at once: a 7.7 GB
  peak in the 12 GB job.
- `cpu_setup.sh`'s stamps include each step's build scripts (`72f8bea`), so these changes rebuild what they
  touch.

## J/K for range-separated hybrids on def2-TZVPD: quartets in the SIMD lanes (prototype), and the short-range split, 2026-11-06
The user asked whether the J/K integral algorithm could be made significantly faster; of the options offered
they chose both: prototype quartets in the SIMD lanes, and measure a short-range + long-range split.
- **Where a cycle goes** (lenalidomide + HPO3(2-) stand-in, def2-TZVPD, 1001 AOs, wB97M-V, 6 threads, minao
  density): J + full-range K 173 s, long-range K (omega 0.3) 143 s, XC on 1.18M points 44 s, VV10 14 s (7.5 s
  with SG-1 pruning). J/K is 84%.
- **Where the integrals go** (`qbench`, caffeine/def2-TZVPD, 234 shells, 283M quartets, one core): 178 s per
  full-range pass, 218 s long range. Quartets with d or f shells take 87% of it; the fixed per-quartet cost
  (~80 ns) about 13%. The d and f shells (and the diffuse ones) have one primitive: qcint puts the primitive
  combinations of a quartet in its lanes, so 39% of the time runs on its scalar path (one combination) and 47%
  with the 8 AVX-512 lanes about half full (about 4 combinations).
- **The short-range split: no.** wB97M-V's J and full K could come from a long-range pass plus a short-range
  one (J = J_SR + J_LR, K = K_SR + K_LR exactly), if the short-range integrals screen by distance.
  - On the stand-in (6 threads): full-range J+K 180.4 s, long range 152.9 s, short range through PySCF's SR
    driver (`CVHFnr_sr_direct_drv`) 156.6 s: 310 against 333 s, 7%.
  - The SR driver's screening is heuristic (each shell's most diffuse exponent, (ii|kk)-type overlaps,
    float32 logs): K_SR + K_LR differs from K by up to 2e-3, the K energy term by 3.5e-4 Eh (caffeine/SVP:
    1.2e-5).
  - With the regular driver's Schwarz screening the split is exact (6e-12), but the short-range pass is
    slower than the full one (caffeine/SVP 2.2 against 1.4 s): it needs more Rys roots and gains nothing
    from Schwarz bounds.
  - Upstream's `test_direct_sr_vhf` builds its optimizer but never passes it, so it does not exercise the SR
    driver.
- **Quartets in the lanes: about 1.75x on the integrals in a prototype.**
  - `bench/qcint/xq_proto.c`: single-primitive (dd|dd), 8 quartets per vector (GCC vector types, qcint's own
    roots per lane, libcint's recurrences, HRR, cartesian products, cart -> sph). 364,471 quartets: qcint 5524
    ns per quartet, the prototype 1627 (3.4x); integrals within 2.6e-14 of qcint's.
  - `bench/qcint/xq_generic.c`: any l <= 3, segmented contractions summed per lane, full or long range;
    projects a pass from up to 4000 sampled quartets per type, both codes timed on the same samples.
    - Generic (runtime l): 0.97x. Specialized per class (compile-time l through an always-inlined template
      and a 256-way switch): 1.65x full range, 1.62x long range. Single-primitive quartets 2.1-2.7x, 2-7
      combinations 1.6-1.9x, >= 8 combinations 0.6-0.9x (qcint's lanes are already full there).
    - Keeping qcint for >= 8 combinations: 173.5 -> 97.9 s full range (1.77x), 178.2 -> 101.6 s long range
      (1.75x). Sampled integrals within 1.0e-12 (full range, values up to 8; the prototype goes u -> t^2 -> u)
      and 1.0e-13 (long range).
    - Untuned: roots point by point, the cart -> sph coefficients filled at run time, HRR per primitive
      combination.
  - For the stand-in's cycle (J/K 84%, most of it integrals) that would be about 1.4-1.6x.
  - A real implementation: a batched int2e in qcint (up to 8 quartets of one class; kernels generated per
    class; full, long and short range; vectorized roots), the batched direct J/K driver queueing screened
    quartets by class, qbench --compare over all classes, kernels.py and the tight validation, PGO training.
    Several days; derivative integrals (gradients, Hessians) would need their own kernels.

## Quartets in the SIMD lanes: qcint's int2e_sph_batch in the direct J/K, 2026-11-06
After the prototype (above), the user said "Yes go ahead".
- **qcint `int2e_sph_batch`** (`perf` 11295ba, 34ec26d, 9781f05).
  - It computes up to SIMDD quartets of one class together, one quartet per lane, each summing its own
    primitive combinations in turn. A class has the same l and number of primitives on each shell, with
    l <= 3, one contracted function and at most 7 primitives per shell, and the full or long-range
    Coulomb operator.
  - The kernels are an always-inlined template with compile-time l, instantiated for every
    (li,lj,lk,ll) in `src/cint2e_batch_l{0..3}.c` (compiled in parallel, about 45 s). They use
    int2e_sph's scalar-path roots, coefficients and recurrences on the same base centres (i if
    li > lj, else j; k if lk > ll, else l). Starting from the other centre had cost accuracy: up to
    1.4e-12 against 2.5e-14. The roots of all lanes come from `_CINTrys_roots_batch`, as in int2e_sph's
    SIMD path (node2, 4 lanes: 1.63x -> 1.67x full range, 1.58x -> 1.66x long range).
  - API: `int2e_sph_batch`, `int2e_sph_batch_ok`, `int2e_sph_batch_lanes`,
    `int2e_sph_batch_cache_size`.
  - Quartets of 8 or more primitive combinations are batched too. They fill int2e_sph's lanes, but
    are still 1.1-1.2x faster with 8 lanes and 1.3-1.5x with 4, except s and p only with 8 lanes (0.97x).
- **PySCF** (`perf` 9924bd26f).
  - `CVHFnr_direct_jk_batch` queues the screened quartets that `int2e_sph_batch_ok` takes, per row, by
    the (l, nprim) types of their ket shells. It evaluates a queue when it holds a SIMD width of
    quartets, and at the row's end; fewer than half the lanes go quartet by quartet. The contraction
    kernels are unchanged.
  - The qcint functions are weak symbols, so with libcint nothing changes. `_vhf.INT2E_BATCH`
    (config `scf_vhf_int2e_batch`, bench knob `BENCH_INT2E_BATCH`) switches the batching off.
  - The semi-direct cache's stored quartets are still evaluated one at a time on their first call.
  - New test: `test_vhf.py test_direct_int2e_batch`.
- **Harness:** `bench/qcint/bbench.c` compares and times int2e_sph_batch against int2e_sph (every quartet,
  or sampled per type with a projected pass). `train_qcint_pgo.sh` runs it on caffeine when the library
  has the batch functions; `cpu_setup.sh` builds it.
- **Exactness.**
  - Every quartet against int2e_sph, PGO build:
    - laptop (AVX-512, 8 lanes): caffeine/def2-TZVP within 3.6e-14 (all 113M quartets);
    - node2 (AVX2, 4 lanes): within 2.5e-14 (all 113M quartets); caffeine/def2-SVP within 1.8e-15;
    - long range: within 6e-15.
  - qcint's own int2e_sph is bitwise identical to the previous PGO build on all 113M caffeine/def2-TZVP
    quartets, although the training now includes bbench.
  - `kernels.py`: 77/77. `validate.py` full suite: all pass, energies within 3.4e-12 Eh, gradients
    1.7e-12, Hessians 2.0e-11, excitations 8e-14. The tight SCFs' cycle warnings (e.g. 20 vs 19) are
    the scatter earlier gates show too.
  - PySCF's tests (scf dft df grad hessian tdscf solvent sgx): 1049 passed. 7 failed, all known: 4 xcfun
    (not built), 2 SGX `test_dm_screening` (any qcint), `test_smd_grad` (unmodified PySCF too).
- **Speed.**
  - Projected one pass, one core, against int2e_sph, PGO builds:
    - caffeine/def2-TZVPD: full range 2.09x (186 -> 89 s), long range 1.90x;
    - the lenalidomide + HPO3(2-) / def2-TZVPD stand-in: 2.24x;
    - node2 (4 lanes): caffeine/def2-TZVPD 1.86x, the stand-in 1.93x.
  - The stand-in, one call, 6 threads, max_memory 8589: J+K 147.6 -> 90.2 s (1.64x), long-range K
    139.6 -> 67.1 s (2.08x), J/K within 9e-13. Its wB97M-V cycle would go from about 374 to about 215 s.
  - `bench/results/20261106-112331_int2e-batch.json`, laptop, 10 threads, ABBA x 2, the same tree with
    the batching off and on. SCF cycles identical in every pair, energies within 3.6e-12 Eh.

| case | off (s) | on (s) | total | J/K |
|---|---|---|---|---|
| scf_caffeine_tzvp_b3lyp | 139.3 | 89.8 | 1.55x | 131.0 -> 81.5 (1.61x) |
| scf_c20h42_tzvp_pbe | 245.4 | 142.8 | 1.72x | 221.6 -> 118.6 (1.87x) |
| scf_c20h42_tzvp_b3lyp | 300.0 | 186.5 | 1.61x | 275.3 -> 161.9 (1.70x) |
| scf_c20h42_svp_b3lyp | 29.0 | 21.6 | 1.34x | 23.2 -> 15.7 (1.48x) |
| scf_caffeine_svp_camb3lyp | 12.7 | 10.8 | 1.17x | 9.8 -> 7.8 (1.26x) |
| tda_c20h42_svp_pbe | 47.6 | 43.5 | 1.09x | 22.7 -> 18.2 (1.24x) |
| scf_caffeine_svp_wb97mv | 142.8 | 145.1 | 0.98x (VV10: 125 s of it) | 9.5 -> 7.4 (1.30x) |

- **Not batched yet:** derivative integrals (gradients, Hessians), g functions, shells of more than 7
  primitives, cartesian bases, short range, and the semi-direct cache's first call. SSE builds (SIMDD 2)
  batch 2 quartets.

## Gradients: qcint's int2e_ip1_sph_batch in the gradient J/K, 2026-11-06
The first of the items above, after the user's "Yes and then we can work on what wasn't covered yet".
- **qcint `int2e_ip1_sph_batch`** (`perf` a55f70d).
  - The batched kernels' template takes a derivative order. With 1 it computes int2e_ip1_sph the way
    libcint's nabla1i does, d/dx f_i = i f_{i-1} - 2 a_i f_{i+1}. The recurrences go one higher on i,
    the base centre is chosen from li+1 as int2e_ip1 does, and the 3 components come out as
    int2e_ip1_sph's (component slowest).
  - Instantiated for every (li,lj,lk,ll) with l <= 3 in `src/cint2e_batch_ip1_l{0..3}.c`.
  - `int2e_ip1_sph_batch` and `int2e_ip1_sph_batch_ok` take the same quartets as int2e_sph_batch;
    `int2e_sph_batch_cache_size` covers both.
- **PySCF** (`perf` 328ed43b7), `grad_jk_energy.c`.
  - CVHFgrad_jk_energy evaluated each orbit's int2e_ip1 quartets one at a time. An orbit is now planned
    first: which centres it evaluates, and how their sums go to the atoms by translational invariance.
  - Orbits that int2e_ip1_sph_batch_ok takes are queued by the types (l, nprim) of their 4 shells and
    the set of centres they evaluate, so a queue's orbits need the same integral classes. A full queue
    is evaluated centre by centre with int2e_ip1_sph_batch for all its orbits, each orbit's Gamma
    computed once. Fewer than half the lanes go orbit by orbit.
  - The queues sit in a small hash table per thread, flushed in table order at each chunk's end (and
    when the table fills), so the sums still do not depend on the thread count.
  - `CVHFgrad_jk_energy_mode` takes the switch (`_vhf.INT2E_BATCH`, from grad.rhf);
    `CVHFgrad_jk_energy` keeps its arguments and batches. New test:
    `test_rhf.py test_jk_energy_per_atom_int2e_batch`.
- **Harness** (workspace 1a90c27, 3b233ae): `bbench --ip1` compares and times int2e_ip1_sph_batch
  against int2e_ip1_sph (each ordered bra pair, ket k >= l). `train_qcint_pgo.sh` adds it to the
  training when the library has it.
- **Exactness.**
  - Against int2e_ip1_sph, PGO build, laptop: water/def2-SVP within 2.7e-15 and benzene/def2-SVP
    4.7e-15 (every quartet), long range 5.7e-16; caffeine/def2-TZVP sampled (7.3M quartets) within
    1.5e-13, values up to 9.6.
  - int2e_sph_batch on caffeine/def2-TZVP: within 1.9e-14 of int2e_sph (all 113M quartets).
  - qcint's own int2e_sph (113M quartets) and int2e_ip1_sph (57.6M quartets) are bitwise identical to
    the previous PGO build.
  - `kernels.py`: 77/77. `validate.py` full suite: all pass, gradients within 1.6e-12, Hessians
    2.4e-11. Its tight SCFs' cycle warnings (r2SCAN 33 vs 25, CAM-B3LYP 30 vs 24) are tight-convergence
    scatter; at normal convergence (below) the cycles are identical.
  - PySCF's tests: 1050 passed, the same 7 known failures.
- **Speed.**
  - Projected one pass, one core, caffeine/def2-TZVP: 661.7 -> 326.9 s (2.02x). s and p with one
    primitive combination 4.7x, d 2.6-2.8x, f 2.1-2.3x, 8 or more combinations 1.07-1.21x.
  - `bench/results/20261106-145704_int2e-batch-grad.json`, laptop, 10 threads, ABBA x 2, the same tree
    with the batching off and on. The grad cases time the gradient only. Gradients within 7e-13 of the
    batching off (off against off: up to 3.4e-13).

| case | off (s) | on (s) | total | J/K |
|---|---|---|---|---|
| grad_c20h42_svp_b3lyp | 20.7 | 12.3 | 1.68x | 18.9 -> 10.6 (1.78x) |
| grad_caffeine_svp_b3lyp | 4.6 | 3.0 | 1.54x | 4.1 -> 2.5 (1.66x) |
| grad_caffeine+_svp_b3lyp_uks | 5.9 | 4.1 | 1.44x | 4.9 -> 3.1 (1.60x) |
| grad_benzene_svp_b3lyp | 0.5 | 0.4 | 1.27x | 0.4 -> 0.3 (1.38x) |
| grad_caffeine_svp_wb97mv | 22.5 | 18.7 | 1.21x (VV10's gradient) | 9.8 -> 6.4 (1.52x) |

  - The same file has caffeine/def2-SVP SCFs at normal convergence: cycles identical (r2SCAN 14, B3LYP
    15, PBE 16, CAM-B3LYP 13), energies within 3.0e-12 Eh. B3LYP, PBE and r2SCAN 0.95-1.06x, within the
    noise: under the bench's max_memory of 4000 MB the semi-direct cache holds most of their quartets
    (all of them are 2.6 GB), and its first call is not batched yet. CAM-B3LYP 1.25x: its long-range K
    is evaluated directly.

## The semi-direct cache's first call through int2e_sph_batch, 2026-11-06
- **PySCF** (`perf` a485a3ce5).
  - The cache's stored quartets were still evaluated one at a time on their first call. They are now
    queued by the types of their ket shells, as the direct quartets are. A full queue is evaluated with
    int2e_sph_batch, copied to the quartets' slots, marked stored and contracted from the slots.
  - A row's queues are flushed after its stored quartets, before its direct ones. Fewer than half the
    lanes go one at a time.
  - New test: `test_vhf.py test_semi_direct_int2e_batch`. It compares the stored integrals with and
    without the batching, for all and part of the quartets, full and long range.
- **Exactness.**
  - Semi-direct J/K against direct J/K, benzene/def2-SVP: within 8e-14, with a full and a half-size
    cache, one and two dms, hermi 0 and 1, the batching off and on.
  - caffeine/def2-TZVP, the batching off against on: within 3.2e-13.
  - `validate.py` full: all pass (gradients 1.55e-12, Hessians 7.0e-11). The tight SCFs' cycle warnings
    are the usual scatter.
  - Tests: 1051 passed, the same 7 known failures.
- **Speed.**
  - caffeine/def2-TZVP, 10 threads, an 8.8 GB partial cache (max_memory 12000):
    - the first call 9.1 -> 6.0 s, of which the stored quartets 3.7 -> 2.6 s;
    - the second call 5.4 -> 3.4 s (its direct part, batched before).
  - caffeine/def2-SVP, all 2.6 GB stored: the first call 0.80-1.01 -> 0.58 s; later calls 0.14 s
    (contraction only).
  - `bench/results/20261106-154547_int2e-batch-semidirect.json`: laptop, 10 threads, ABBA x 2, the bench's
    max_memory of 4000 MB. Cycles identical, energies within 4.3e-12 Eh. The caffeine cases' J/K was
    0.96-1.04x in the gradient benchmark above, before this change.

| case | off (s) | on (s) | total | J/K |
|---|---|---|---|---|
| scf_caffeine_svp_b3lyp | 5.8 | 5.4 | 1.07x | 3.3 -> 3.0 (1.09x) |
| scf_caffeine_svp_pbe | 4.6 | 4.2 | 1.09x | 1.8 -> 1.6 (1.14x) |
| scf_caffeine_svp_r2scan | 6.5 | 6.2 | 1.05x | 1.8 -> 1.6 (1.14x) |
| scf_caffeine_svp_camb3lyp | 10.7 | 8.4 | 1.27x | 8.2 -> 6.0 (1.37x) |
| scf_c20h42_svp_b3lyp | 27.1 | 19.6 | 1.38x | 21.6 -> 14.0 (1.54x) |

## The Hessians' integrals batched (qcint int2e_ipip1/ipvip1/ip1ip2_sph_batch), and direct_mapdm/direct_bindm, 2026-11-06
- **qcint** (`perf` 4c59d1e): `int2e_ipip1_sph_batch`, `int2e_ipvip1_sph_batch`, `int2e_ip1ip2_sph_batch`.
  - They have a template of their own (`cint2e_batch_hess.h`), so int2e's and int2e_ip1's validated
    kernels are untouched.
  - They follow int2e_sph's scalar path (autocode/hess.c, g2e_simd1.c):
    - the 2D integrals go one higher on each differentiated centre (two on i for ipip1), from the base
      centres of the raised l;
    - then g1 = nabla_J g0 (nabla_K for ip1ip2, nabla_I for ipip1), g2 = nabla_I g0 and g3 = nabla_I g1,
      at the output's powers;
    - the 9 products come in hess.c's order. Each primitive combination's root sum is added to the
      cartesian integrals, which go to spherical one component at a time.
  - Instantiated for every (li,lj,lk,ll) with l <= 3 in 12 files. The whole library builds in 2m17s on
    16 jobs (16 CPU-minutes).
  - `_ok` is int2e_sph_batch's. `int2e_hess_sph_batch_cache_size` gives their cache: 8.7 MB with 8 lanes,
    sized for (ff|ff).
- **PySCF** (`perf` 46ebf7c53): batching in `CVHFnr_direct_drv` and `CVHFnr_direct_ex_drv`.
  - These are the drivers of `direct_mapdm` and `direct_bindm`. Their users include the Hessian's
    `_partial_hess_2e` (ip1ip2, ipvip1; ipip1 when atmlst is not every atom), `make_h1` (int2e_ip1), and
    `grad.rhf.get_jk` (int2e_ip1: TDDFT and other gradients that build the J/K matrices).
  - Quartets that the batched intor takes are queued per thread, by the types of their 4 shells, in a hash
    table. A full queue is evaluated at once and contracted by the scripts quartet by quartet.
  - The contractions write to the JKArray of the quartet's block, so a queued quartet keeps its block, and
    the JKArrays are pointed at it for the contraction.
  - The queues outlive the blocks, and are flushed at each thread's end, when every output fits in its
    JKArray's stack and keys cache. Each block pair is then stored once and never written back early.
    Otherwise they are flushed at the end of each block.
  - The first version flushed at every block. With the 16-AO blocks that 10 threads bring for benzene,
    most queues stayed short: py-spy showed 48% of the time in the scalar `int2e_ip1ip2_sph` and
    `int2e_ipvip1_sph`. On benzene/def2-SVP, `_partial_hess_2e` at 10 threads was 1.20x that way and is
    1.83x with the queues kept (1 thread: 1.67x -> 1.77x).
  - The kernels of `nr_direct_dot.c` write up to 2*di*dj doubles of scratch after a quartet's
    integrals, so a batch is contracted last quartet first, with room after the last.
  - `CVHFnr_direct_drv_mode` and `CVHFnr_direct_ex_drv_mode` take the switch (`_vhf.INT2E_BATCH`); the old
    entry points batch.
  - New tests: `test_vhf.py test_direct_bindm_int2e_batch` (each batched intor, slices and an excluded
    block, full and long range) and `hessian/test/test_rhf.py test_hess_2e_int2e_batch`.
  - Memory: per thread and call, up to 8.7 MB of the Hessian kernels' cache, 1.4 MB of output and 1 MB of
    queues, touched as used. On 64 threads that is about 0.7 GB during the Hessian's 2e part.
- **Harness** (workspace b1aba50): `bbench --int NAME` (ip1, ipip1, ipvip1, ip1ip2).
  `train_qcint_pgo.sh` trains the three Hessian kernels on benzene and caffeine/def2-TZVP.
- **Exactness.**
  - Against int2e_ipip1_sph, int2e_ipvip1_sph and int2e_ip1ip2_sph, each ordered bra pair with k >= l:
    - laptop (AVX-512, 8 lanes), PGO build, every benzene/def2-SVP quartet: ipip1 within 3.9e-14
      (values up to 53), ipvip1 1.8e-14, ip1ip2 6.0e-15;
    - laptop, every water quartet: within 4.3e-14 (values up to 131), long range 1.1e-14;
    - laptop, caffeine/def2-TZVP sampled (755K quartets): within 8.5e-13 on values up to 540;
    - node2 (AVX2, 4 lanes), plain build, every water and benzene quartet: within 1.1e-13 (water ipip1,
      values up to 131), int2e and int2e_ip1 unchanged (6.7e-16, 4.7e-15).
  - qcint's own functions are bitwise identical to the previous PGO build (a55f70d): int2e_sph on all
    113M caffeine/def2-TZVP quartets, int2e_ip1_sph on all 450M, and the three Hessian integrals on every
    benzene quartet.
  - `kernels.py`: 77/77. `validate.py` full: all pass, Hessians within 6.8e-11, gradients 1.55e-12.
  - The tight caffeine/def2-SVP r2SCAN SCF took 65 cycles once (reference 25). Reruns with the batching
    took 34, 33 and 24; without it, 25, 24 and 33. It is the run-to-run scatter of tight convergence. At
    normal convergence the cycles are identical in every A/B so far.
  - PySCF's tests: 1053 passed, the same 7 known failures.
- **Speed.**
  - Projected one pass, one core, caffeine/def2-TZVP: 2.11-2.13x (PGO, 8 lanes), 1.78-1.80x (node2, 4
    lanes, plain build). s and p with one primitive combination 5.5x, d 3x, f 1.9-2.4x, 8 or more
    combinations 1.15-1.34x.
  - benzene/def2-TZVP B3LYP, 10 threads, plain build: `_partial_hess_2e` 21.4 -> 12.9 s, `make_h1` 7.7 ->
    5.0 s, the Hessian 43.7 -> 34.4 s, within 1.6e-13.
  - caffeine/def2-SVP B3LYP, 10 threads, PGO: `_partial_hess_2e` 35.3 -> 24.6 s, `make_h1` 11.8 -> 9.8 s.
    These are about half of the Hessian's J/K. The other half is the CPHF response J/K: one integral
    pass per iteration for all 72 perturbations, bound by the contractions.
  - `bench/results/20261106-163624_int2e-batch-hess.json`: laptop, PGO, 10 threads, ABBA x 2. Hessians
    within 1.7e-10 of the batching off (off against off: up to 2.6e-11).

| case | off (s) | on (s) | total | J/K |
|---|---|---|---|---|
| hess_benzene_svp_b3lyp | 8.2 | 7.5 | 1.10x | 3.1 -> 2.3 (1.38x) |
| hess_benzene_svp_pbe | 7.5 | 6.8 | 1.11x | 2.6 -> 1.8 (1.45x) |
| hess_benzene+_svp_b3lyp_uks | 15.7 | 14.7 | 1.07x | 4.1 -> 3.2 (1.30x) |
| hess_caffeine_svp_b3lyp | 141.7 | 134.8 | 1.05x | 91.2 -> 80.8 (1.13x) |
| hess_caffeine+_svp_b3lyp_uks | 242.2 | 228.2 | 1.06x | 135.2 -> 120.9 (1.12x) |

- **Not batched yet:**
  - g functions; shells of more than 7 primitives or more than one contracted function; cartesian bases;
    short range.
  - None of these occur in the def2 bases of the workloads: caffeine/def2-TZVP(D) and the
    lenalidomide + HPO3(2-)/def2-TZVPD stand-in are fully batched.
  - cc-pVXZ would be the gap: PySCF keeps their s shells generally contracted (carbon cc-pVDZ: 8
    primitives, 2 functions), so no quartet with them is batched.
- **Next for Hessians:** the CPHF response J/K, whose contractions over many dms dominate it.

## The CPHF step: J/K of many dms through dense matrix products, 2026-11-06
After the push, the user said "let's do the CPHF step". After the first attempts gained little, they asked:
"Would it be worth it to just refactor the entire CPHF equation code? Seemed like it was a struggle to get
better performance from it although there should have been headroom". My answer: not the solver, about 1%
of the time; the J/K of many dms is where the headroom is. The user: "Go for it".
- **Where the time went** (caffeine/def2-SVP B3LYP Hessian, PGO, 10 threads, max_memory 4000, py-spy):
  - the CPHF solve, 57%:
    - its response J/K 31%, of which the contraction kernels 25%;
    - the XC response 26% (It13's factored path);
    - the Krylov solver itself about 1%;
  - `_partial_hess_2e` 18%, `make_h1` 15%.
  - The CPHF made 8 J/K calls of up to 72 dms: 34 s of 111 s.
  - caffeine/def2-TZVP (494 AOs, an 8.2 GB partial cache), one J/K call: 1 dm 4.0 s, 8 dms 7.8 s,
    72 dms 79 s, mostly contraction.
- **Why.**
  - The one-pass kernels add a few products per dm and quartet to rows of D and VK spread over the
    arrays: each thread's private sums are 2 nao^2 npad doubles, 281 MB per thread at TZVP with 72 dms.
  - That runs at about 8 GFLOP/s per core.
  - J and K each cost about 0.27 s per dm up to 8 dms and 0.6 s from 24 (TZVP, 10 threads).
- **Tried, dropped:**
  - Each thread its own share of the dms, the integrals shared through a buffer:
    - TZVP 82.7 -> 74.3 s, SVP 4.56 -> 4.05 s;
    - a thread's private copy of its dms loses the L3 sharing of the dms that one pass has.
  - Output-stationary kernels, each output element's sum in registers and added once per quartet:
    - exact, but 0.75-1.14x with compile-time shell sizes, 0.4-0.9x without;
    - the kernels are bound by their accesses to D and VK, not by chains of dependent additions.
  - Groups of 8 dms over integrals computed once:
    - 1.35x in isolation (TZVP 82 -> 61 s), 1.00-1.10x on the Hessians' J/K
      (`results/20261106-193122_dm-partition.json`);
    - partly because its larger memory estimate split the 72 dms into two batches;
    - superseded by the products below and removed.
- **Kept: `_direct_jk_gemm`** (PySCF `perf` 0bc4500ff; `_vhf.JK_GEMM`, bench knob `BENCH_JK_GEMM`), for
  13 dms or more.
  - Blocks: the shells are cut into blocks of contiguous shells of about 16 AOs.
  - Each s8-unique quartet of blocks (IJ|KL) is evaluated whole into a dense E[(i,j),(k,l)]:
    - its shell quartets are those of the one-pass loop, each once, with the same screening, batched
      through int2e_sph_batch;
    - the copies that I == J, K == L or (IJ) == (KL) bring are filled in, the rest stays 0.
  - J and K are dgemm products with all dms at once:
    - VJ[I,J] += cJ E Ds[K,L], VJ[K,L] += cJ E^T Ds[I,J];
    - the four exchange terms from E in two orders, X1[(i,l),(j,k)] and X2[(i,k),(j,l)];
    - with non-symmetric dms (TDA, UHF TDDFT), the other four with D^T into sums of VK^T.
  - The weights are the quartet kernels', at the block level.
  - The dms and the sums are kept by block pairs, shared by all threads, one lock per block:
    - no thread holds sums of its own, which matters for many-core nodes;
    - `_direct_s8_batch` sizes its batches by the engine's footprint: 4 nao^2 npad doubles, 6 for
      non-symmetric K.
  - Blocks of 8, 12, 24 and 32 AOs were slower than 16 on SVP and TZVP.
  - The products are about 58% of its time, the integrals 17%.
  - About 42-47% of the products' work multiplies integrals; the rest is the zeros of screened quartets
    inside blocks.
- **Exactness.**
  - Against one pass, caffeine with 72 dms: J within 1e-14 and K within 4e-15, relative to the largest
    element.
  - New test: `test_vhf.py test_direct_jk_gemm`. It compares against one pass with the semi-direct cache
    holding all, part and none of the quartets, hermi 0 and 1, J and K alone.
  - `validate.py` full: all pass, Hessians within 7.7e-11, excitations 8.1e-14.
  - PySCF's tests: 1054 passed, the same 7 known failures.
- **Speed.**
  - One call, 72 dms, 10 threads, no cache: caffeine/def2-SVP 5.8 -> 2.2 s, def2-TZVP 85.5 -> 28.6 s.
  - caffeine/def2-TZVP B3LYP Hessian, 10 threads, max_memory 20000: 1178 -> 816 s (1.44x); its CPHF J/K
    577.5 -> 218.4 s (2.64x); Hessian within 2.1e-13. benzene/def2-TZVP keeps its ERIs in memory, so it
    does not use the direct J/K (32 s either way).
  - `bench/results/20261106-203002_jk-gemm.json`: laptop, 10 threads, ABBA x 2, max_memory 4000. Hessians
    within 1.0e-10 of one pass (one pass against itself: up to 3.0e-11), excitations within 7.1e-14.

| case | one pass (s) | engine (s) | total | J/K |
|---|---|---|---|---|
| hess_caffeine_svp_b3lyp | 118.5 | 99.7 | 1.19x | 69.9 -> 52.1 (1.34x) |
| hess_caffeine+_svp_b3lyp_uks | 225.3 | 176.1 | 1.28x | 119.2 -> 70.5 (1.69x) |
| tda_caffeine+_svp_b3lyp_uks | 46.9 | 39.2 | 1.20x | 25.1 -> 17.2 (1.46x) |
| tda_caffeine_svp_b3lyp | 26.0 | 25.8 | 1.01x | under 13 dms a call: one pass |
| hess_benzene_svp_b3lyp | 6.3 | 6.2 | 1.02x | 1.9 -> 1.8 |
| hess_benzene+_svp_b3lyp_uks | 12.3 | 12.7 | 0.97x | 2.5 -> 2.5 |

- **node2** (AVX2, 12 threads), a fresh clone of workspace 0988591 (pins PySCF perf-2026-11-06c, qcint
  perf-2026-11-06c):
  - `cpu_setup.sh --with-base` took 32 min, of which qcint 19 min; water B3LYP -8.5e-14 Eh from the
    laptop; `kernels.py` 77/77.
  - `test_vhf.py`: 17 passed.
  - caffeine/def2-SVP, 72 dms: 14.0 -> 4.25 s (3.3x), J within 5.4e-15, K 2.4e-15.
- **Left in the engine:**
  - It does not read the semi-direct cache: the CPHF calls compute again what the SCF stored (about
    0.6 s a call on caffeine/def2-SVP).
  - Products on the zeros of screened quartets inside blocks: up to about 2x on its products.
- **The rest of the caffeine/def2-TZVP Hessian** (598 of 816 s): `_partial_hess_2e` and `make_h1`
  (batched above), the XC Hessian parts and the CPHF XC response.

## The Hessian's two-electron blocks as energies (lib/vhf/hess_jk_energy.c), 2026-11-06
The user: "let's focus on the other areas for speeding up the hessian calculation". `_partial_hess_2e` was
the largest remaining part of the caffeine/def2-TZVP B3LYP Hessian (355 of 831 s under py-spy).
- **What it computed.** For each atom A, int2e_ip1ip2 over (A, all, atoms before A, all) in s1 and
  int2e_ipvip1 over (A, atoms before A, all, all) in s2kl, contracted into J/K-like matrices that are then
  dotted with the densities. Each cross-atom centre pair of each s8 orbit is evaluated once; the diagonal
  blocks come from translational invariance.
- **No screening upstream.** `_make_vhfopt` checks `hasattr(libcvhf, 'int2e_ip1ip2')`, but libcint's
  functions are `int2e_ip1ip2_sph` etc., so it always returns None and `direct_bindm` runs
  `CVHFnoscreen`: every quartet of the Hessian's 2e part is computed, in upstream PySCF too. The screening
  it sets up could not work anyway:
  - `direct_bindm`'s `set_dm` would get the scripts' sliced dms (`dm[:,p0:p1]` next to `dm`), which
    numpy cannot stack;
  - `CVHFnr_int2e_pppp_q_cond` read the (ab|ab) components of `int2e_ipip1ipip2`/`int2e_ipvip1ipvip2` at
    17*b of a 16x16 layout. Those integrals have 81 components, (ab|ab) at 10*b: it read past the
    integrals into uninitialised memory, and gave run-to-run different, sometimes NaN, bounds. Fixed
    (81 components, offsets 10*b); checked on benzene/def2-TZVP: deterministic, finite, and
    |integral| / bound <= 0.98-0.996 over 600 random quartets of each kind.
- **The driver** (PySCF `perf` 388dfe257): `hessian.rhf.hess_jk_energy`, taken by `_partial_hess_2e` when
  atmlst holds every atom (`hessian_rhf_jk_energy`, default on).
  - E = 1/2 (pq|rs) Gamma_pqrs with Gamma_J = Dj Dj and Gamma_K = kfac/4 sum_n (Dk_pr Dk_qs + Dk_ps Dk_qr):
    d2E/dR_A dR_B = sum over s8 orbits of deg/2 sum_{c on A, d on B} M_cd, M_cd the 3x3 contraction of the
    second-derivative integral of centres c, d with Gamma. Both Gammas share the integrals; no J/K
    matrices.
  - M_cd is int2e_ipvip1 (c, d of one pair) or int2e_ip1ip2 (of different pairs), M_cc int2e_ipip1, of
    the shells permuted to put c first.
  - Translational invariance per orbit (sum_d M_cd = 0): the atom with the most centres needs no
    integrals of its own. 3+1 centres on two atoms take 1 evaluation (int2e_ipip1) instead of 3, 2+2 3
    instead of 4, 2+1+1 3 instead of 5, four atoms 6 either way, one atom none. The three integrals cost
    the same per quartet (bbench, caffeine/def2-TZVP: 638, 646, 647 s projected one core).
  - Screening: an orbit is computed when max(qd qd, qv q) > tol and that times the largest density
    factor > tol, which every test of `CVHFip1ip2_prescreen` and `CVHFipvip1_prescreen` of its integrals
    implies; a computed orbit takes all its integrals. tol = 1e-14 (`hessian_rhf_jk_energy_tol`, the
    `_VHFOpt` default of `_make_vhfopt`); 0 computes every orbit whose Gammas are not zero.
  - qcint's batched Hessian integrals, orbits queued by their 4 shell types and the pattern of their
    atoms: 97% of the orbits on caffeine/def2-SVP.
  - Chunks of the sorted pair list, each summed into its own buffer (the A > B blocks), the buffers in
    order: independent of the thread count and the schedule. The buffers take at most 128 MB.
  - Per orbit, the accumulation goes through a list of centre pairs per pattern (at most 16 block
    additions and the invariance's row sums): the first version's generic loops were 20% of the time.
  - Chunks: 256 (at most); 1024 left more part-filled batches at the chunk ends (caffeine/def2-TZVP,
    10 threads: 157.5 -> 149.8 s).
- **Exactness.**
  - Against the loops of `_partial_hess_2e` (JK_ENERGY off), caffeine/def2-TZVP B3LYP density: ej within
    1.7e-13 (|ej| up to 57), ek within 6.5e-14 (|ek| 2.1); the screening (1e-14 against 0) moves them by
    4.3e-14 and 6.4e-14.
  - benzene/def2-SVP: RHF, UHF-like spin densities, J alone, K alone (long and short range), with and
    without the screening: within 1.3e-13 (|ej| 22.5); the screening moves ek by up to 1.5e-13 (spin
    densities with a large random part).
  - New test `hessian/test/test_rhf.py test_hess_jk_energy`: water + He (cc-pVDZ, general contraction:
    the unbatched path), spherical and cartesian, all the cases above, atoms out of order, screening on
    and off, batching on and off, against the loops to 1e-11.
- **Speed** (caffeine/def2-TZVP, B3LYP density, 10 threads, PGO):
  - the loops: 351 s, 1019M integral evaluations;
  - the energy driver without screening: 328 s, 922M (translational invariance alone: 1.10x fewer);
  - with the screening: 150 s (2.34x), 588M evaluations (65% of the orbits computed); py-spy: the
    integrals 81%, the 9-component dot products with the Gammas 7%, Gamma and its permutations 4%, the
    unbatched quartets (2% of the orbits) 5%.
  - benzene/def2-SVP: 1.33 -> 0.76 s.
  - `bench/results/20261106-235743_hess-jk-energy.json`: laptop, PGO, 10 threads, ABBA x 2. Hessians within
    7.7e-12 of the loops (the loops against themselves: up to 3.0e-12). `validate.py` full and hessian
    suites: all pass, Hessians within 1.0e-11 (6.4e-11 for density fitting, which does not use this code).
    PySCF's tests: 1055 passed, the same 7 known failures.

| case | loops (s) | energy driver (s) | total | J/K |
|---|---|---|---|---|
| hess_benzene_svp_b3lyp | 6.38 | 5.77 | 1.11x | 1.94 -> 0.78 |
| hess_benzene_svp_pbe | 5.84 | 5.65 | 1.03x | 1.50 -> 0.58 |
| hess_benzene+_svp_b3lyp_uks | 12.30 | 11.82 | 1.04x | 2.56 -> 1.27 |
| hess_caffeine_svp_b3lyp | 97.58 | 84.90 | 1.15x | 50.2 -> 25.7 |
| hess_caffeine+_svp_b3lyp_uks | 174.93 | 157.12 | 1.11x | 69.8 -> 39.4 |
| hess_caffeine_svp_r2scan | 129.92 | 119.18 | 1.09x | 39.5 -> 17.3 |

  The J/K column is the bench's category, which counts qcint's kernels; the driver's own loops land in
  "other" (about 11 s of the caffeine cases' growth there).
- **Left in this part:** the integrals are 81% of it. Contracting with Gamma inside qcint's kernels would
  skip their cart -> sph step, the output transpose and the dot products here (about 17%). `make_h1`'s
  int2e_ip1 J/K are not screened either (no vhfopt).

## make_h1's J/K screened; the Hessian integrals contracted inside qcint's kernels, 2026-11-07
- **make_h1** (PySCF `perf` b648b82bf). The derivative Fock matrices' int2e_ip1 J/K went through
  `_get_jk` without a vhfopt in all four make_h1 (rhf, rks, uhf, uks): every quartet was computed, upstream
  too.
  - `_make_h1_vhfopt`: `CVHFip1_h1_{jk,j,k}_prescreen` at 1e-14 (`hessian_rhf_make_h1_tol`, 0 for none;
    the `_VHFOpt` default), with the gradients' pair bounds (`grad.rhf._calc_q_cond`: int2e_ip1ip2, int2e).
  - dm_cond from the full densities, set on the vhfopt directly (no dmcondname, so `direct_bindm`'s
    `set_dm` leaves it): the scripts take slices (`dm0[:,p0:p1]`), which `set_dm` cannot stack.
  - The prescreens test every density element the four scripts read through s2kl: dm[j,i] and 2 dm[l,k]
    (J), dm[l,i], dm[k,i], dm[j,k], dm[j,l] (K). Range-separated K: bounds of its own, made within
    `with_range_coulomb`.
  - caffeine/def2-TZVP, RHF make_h1, 10 threads: 105.5 -> 67.9 s (1.55x); h1 within 6.6e-13 of the
    unscreened (|h1| 3.2; benzene/def2-SVP: 1.65e-13 against a run-to-run 2.0e-14).
  - New test `test_rhf.py test_make_h1_screening` (RHF, B3LYP, PBE, wB97X, UHF, UKS B3LYP and CAM-B3LYP
    against the unscreened, 1e-11).
- **qcint** (`perf` cd07a5d): `int2e_ipip1/ipvip1/ip1ip2_sph_batch_dot`, the batched Hessian integrals
  contracted with 1 or 2 arrays of each quartet: out[q][n][9] = sum_f int[q][c][f] gam[q][n][f].
  - After the primitive loop, gam goes to the cartesian functions by the transpose of the cart -> sph
    step (once per quartet and array, in the then free space of the 2D integrals: at most 0.6 of it, for
    ipip1 (ff|ff)), and is contracted with the cartesian integrals in one pass with the 9 x ng sums in
    registers. No component goes to spherical and no block is written.
  - Tried first: adding each root sum to the 9 x ng sums inside the primitive loop. Slower for s and p:
    the sums left the registers (py-spy on caffeine/def2-TZVP: the l0 and l1 kernels 13-60% slower, the l2
    and l3 ones 13-26% faster; 158.7 -> 143.0 s overall). Then the contraction after the loop over each
    array in turn re-read the (ff|ff) block (5.8 MB with 8 lanes) per array: 128.8 s; one pass: 124.7 s.
  - bbench `--dot` (new): against int2e_*_sph contracted in bbench, with random arrays; also in the PGO
    training.
  - Exactness: within 1.1e-13 on every benzene quartet (values up to 48), 1.8e-12 on sampled
    caffeine/def2-TZVP (values up to 455), long range 1.7e-15 (water). qcint's own functions bitwise
    identical to the previous PGO build (4c59d1e): int2e_sph on all 113M caffeine/def2-TZVP quartets,
    int2e_ip1 and the three Hessian integrals on every benzene quartet. `kernels.py` 77/77.
  - One core, PGO, caffeine/def2-TZVP sampled: the batched kernels alone 553-563 s projected, the _dot
    kernels 478-483 s (1.16x), and they spare the contraction in PySCF as well.
- **PySCF** (`perf` a3ef1e042): `hess_jk_energy` contracts through the _dot kernels when qcint has them
  (`hessian_rhf_jk_energy_dot`, default on); off, the batched integrals are contracted in PySCF as before.
  - caffeine/def2-TZVP, `hess_jk_energy` at 10 threads, plain qcint build, py-spy at 25 Hz: 158.7 s with
    the contraction in PySCF, 124.7 s through the _dot kernels; unprofiled in one process 167.8 -> 134.1 s
    (the laptop's timings drift by 5-15% between runs). Within 2.1e-14 of each other, 1.85e-13 of the
    loops.
- **Exactness.** `validate.py` full and hessian suites with the new PGO build: all pass, Hessians within
  4.3e-12 to 6.4e-11. PySCF's tests: 1056 passed, the same 7 known failures.
- **Bench** (`bench/results/20261107-020326_hess-h1-dot.json`: laptop, PGO, 10 threads, ABC CBA): base =
  make_h1 unscreened and the contraction in PySCF, h1 = make_h1 screened, dot = both. Hessians within
  8.1e-11 of base (base against itself: up to 6.4e-11). At def2-SVP the XC kernels are about half of these
  Hessians, and the two-electron parts left are small:

| case | base (s) | h1 (s) | dot (s) | total |
|---|---|---|---|---|
| hess_benzene_svp_b3lyp | 6.09 | 5.90 | 5.81 | 1.05x |
| hess_benzene_svp_pbe | 5.66 | 5.63 | 5.58 | 1.02x |
| hess_benzene+_svp_b3lyp_uks | 12.40 | 12.42 | 12.31 | 1.01x |
| hess_caffeine_svp_b3lyp | 86.82 | 82.40 | 80.99 | 1.07x |
| hess_caffeine+_svp_b3lyp_uks | 159.04 | 154.59 | 153.41 | 1.04x |
| hess_caffeine_svp_r2scan | 120.01 | 116.30 | 115.17 | 1.04x |

- **caffeine/def2-TZVP B3LYP Hessian** (10 threads, max_memory 20000, one process): 817.5 s with
  hess_jk_energy, the make_h1 screening and the _dot kernels off, 538.4 s with them (1.52x; 1178 s before
  the CPHF engine). Hessian within 5.3e-13 (max|h| 0.93).
  - RKS partial hessian 374.9 -> 145.6 s (its two-electron part about 115 s);
  - CPHF 250.4 -> 252.4 s, of which J/K 216.8 -> 218.4 s;
  - make_h1 and the rest 192.2 -> 140.4 s.
- **Left:** the CPHF J/K (40% now; the engine's products on the zeros of screened quartets inside blocks),
  the Hessian integrals (about 21%), make_h1's J/K (about 13%; no translational invariance or s8 there).

## Pushed perf-2026-11-07; the fresh clone on node2 found an overflow, fixed in perf-2026-11-07b, 2026-11-07
The user: "We can leave the screening in as PySCF was supposed to have that working previously. Go ahead and push
this and run the fresh clone check."
- **Pushed:** PySCF `perf` a3ef1e042 + tag perf-2026-11-07, qcint `perf` cd07a5d + tag perf-2026-11-07,
  workspace dbd9ad5 (pins, README). The screening of the Hessian's two-electron parts stays on by default.
- **node2** (AVX2, 4 lanes, 6 threads), a fresh clone of dbd9ad5:
  - `cpu_setup.sh --with-base`: 42 min (32 before; qcint PGO 1328 s against 896 s, the _dot kernels doubling
    the Hessian instances and their training); water B3LYP -8.5e-14 Eh from the laptop; `kernels.py` 77/77.
  - bbench `--dot` with 4 lanes, every benzene quartet: ipip1 within 3.9e-14, ipvip1 3.9e-14, ip1ip2 5.9e-15,
    long range (water) 1.1e-15.
  - caffeine/def2-SVP, 6 threads: `_partial_hess_2e` 44.33 s (loops) -> 20.49 s (energy driver, contracted in
    PySCF) -> 19.07 s (_dot kernels), 2.32x, within 4.6e-13; RKS B3LYP `make_h1` 32.59 -> 24.81 s (1.31x),
    within 2.6e-13.
  - `test_rhf.py test_finite_diff_rhf_hess1` aborted every time (3/3; passes with one thread): "double free or
    corruption" in a free() of `CVHFnrs8_incore_vk_batch` (the CPHF's in-memory K). Off with
    `hessian_rhf_jk_energy` or `_dot` or `scf_vhf_int2e_batch`, not with `make_h1_tol = 0`.
- **The bug** (PySCF `perf` 43838f635, tag perf-2026-11-07b): hess_jk_energy's batch output buffer held
  lanes x 9 x di^4 doubles, the integral blocks; the _dot kernels write 9 x nh sums per quartet, more than
  that when every shell is an s shell (H4/6-31G, di = 1) and both Gammas are contracted. The laptop's heap
  took the overflow silently. Found by AddressSanitizer on an AVX2 (4-lane) qcint build
  (`build_cint.sh qcint asan-avx2 "-DCMAKE_C_FLAGS=-mno-avx512f -fsanitize=address -fno-omit-frame-pointer -g"`,
  then `LD_PRELOAD=$(gcc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0:log_path=...` and pytest
  `-s`, as pytest's capture swallows ASan's report).
  - After the fix, under ASan: hessian test_rhf/uhf/rks/uks, grad test_rhf/uhf, scf test_vhf: 78 passed, no
    report; test_hess_jk_energy's spherical half within 1.3e-14 of the loops, no report.
  - Its cartesian half hits an over-read in qcint's own `d_ket_cart2spheric` (cart2sph.c:3754, upstream code,
    last changed upstream in e231f46): the SIMD remainder loads 4 doubles where fewer are left, up to 24 bytes
    past the array (through `mole.py` `cart2sph`). The extra values are discarded; a fault would need the
    array to end at a page boundary. Not fixed here.
- **node2 with perf-2026-11-07b** (the clone updated, `cpu_setup.sh` rebuilt PySCF alone in 1 min): water and
  `kernels.py` as above; hessian test_rhf/uhf/rks/uks 29 passed; caffeine/def2-SVP timings as above; PySCF's
  tests (`run_tests.sh`, after pytest-xdist and pytest-timeout in that venv: cpu_setup.sh installs pytest
  alone) 1056 passed, the same 7 known failures as the laptop. The clone was removed afterwards.

## The refactor: one template for qcint's derivative integrals, one loop for the energy drivers, 2026-11-07
The user asked whether to refactor the J/K integral code given the bespoke drivers; my answer: not the
matrix-building J/K (SCF, CPHF, in-core; upstream interfaces, no speed to gain), but the two energy drivers
and qcint's two templates, together with their next uses. The user: "Please start it".
- **qcint** (`perf` e25a81f): `int2e_ip1_sph_batch` now comes from the Hessians' template
  (`cint2e_batch_hess.h`, a fourth kind HESS_IP1: g0 and g2 = nabla_I g0, 3 components), so one template
  gives every batched derivative integral, as blocks or `_dot`. New `int2e_ip1_sph_batch_dot`
  (out[(q*ng+n)*3+c]); its cache is `int2e_sph_batch_cache_size()`, which the template's ip1 layout fits
  (70124 of 72420 bvec at (ff|ff)).
  - `cint2e_batch.h`'s template keeps its (no longer instantiated) ip1 branch: removing it made GCC contract
    other multiply-adds into FMAs, and 501 of benzene/def2-SVP's 969 int2e classes changed in their last
    bits (found with a new ctypes check that runs two builds' batched kernels side by side). With the branch
    in place `int2e_sph_batch` is bitwise identical on every class.
  - Exactness: `int2e_ip1_sph_batch` against `int2e_ip1_sph`, every quartet: water 3.6e-15, benzene 4.7e-15
    (as before); its `_dot` 3.6e-15 and 4.3e-15, long range 1.6e-15; the Hessian kinds unchanged.
  - Speed (one core, caffeine/def2-TZVP sampled, plain builds): `int2e_ip1_sph_batch` 224.9 s (the old
    kernel 223.9 s); `_dot` 216.1 s.
  - bbench `--dot` takes ip1 too (its result arrays sized by quartets x components: nf < 3 for (ss|ss));
    the PGO training runs the ip1 `_dot` kernels.
- **PySCF** (`perf` c9bfd2ea5): `lib/vhf/orbit_engine.c` (`CVHFoe_run`), the loop both energy drivers had
  copied: the pair list sorted by a bound with the break at the first failing partner, the fixed chunk
  partition summed in order, the shell types and the per-thread hash tables of queues for the batched
  integrals. A client gives its pair bounds, thresholds and callbacks (plan an orbit: screening, its
  integrals, its queue key; evaluate one orbit or a full queue) and keeps its own arithmetic. Shared:
  `CVHFoe_permute` (the shell orders of an orbit's integrals). grad_jk_energy.c 717 -> 616 lines,
  hess_jk_energy.c 1069 -> 937, the engine 373 with its header.
  - Both drivers give bitwise the same results as before (jk_energy_per_atom: caffeine/def2-SVP RHF, spin
    densities, long and short range; hess_jk_energy: benzene/def2-SVP RHF, spin densities, J alone, long-
    and short-range K; water + He cartesian with a general contraction).
- **PySCF** (`perf` 28d60a20e): `jk_energy_per_atom` through `int2e_ip1_sph_batch_dot`
  (`grad_rhf_jk_energy_dot`, default on): each centre's Gamma permuted into its integral's order and
  contracted in qcint. caffeine/def2-TZVP, 10 threads: 27.9 -> 25.8 s (1.08x); def2-SVP unchanged (2.1 s);
  within 1.8e-15. `test_jk_energy_per_atom_int2e_batch` covers both paths.
- **Stage 3 skipped** (the user: "Let's skip it"): make_h1 with translational invariance, re-estimated at
  about 11 s of the 538 s TZVP Hessian (its J/K 73 s, integrals about half, cut about 1.4x), needing a new
  accumulation for natm x 3 x nao^2 outputs shared by the threads.
- **The PGO build** (qcint e25a81f, the training with the ip1 _dot kernels too) is not bitwise identical to
  the previous PGO build (cd07a5d), although the plain builds are for int2e: every function moved at the
  rounding level, the unbatched ones included, whose source did not change (int2e_sph within 1.2e-15 on all
  113M caffeine/def2-TZVP quartets, values up to 8; ipip1 1.1e-14 on benzene, values up to 53; the batched
  int2e 3.3e-16). Probably GCC's profile-based hotness thresholds, which follow the whole training: the
  previous two PGO builds (cd07a5d, 4c59d1e) were bitwise identical on int2e.
- **Exactness.** `kernels.py` 77/77. `validate.py` full and hessian suites: all pass, gradients within
  3.6e-14 (benzene) and 1.5e-12 (caffeine), Hessians 7.1e-12 to 6.4e-11; the tight SCFs' cycle counts
  scatter as before. PySCF's tests: 1056 passed, the same 7 known failures. AddressSanitizer on a 4-lane
  qcint (grad, hessian and scf J/K tests): 104 passed, no report.
- **Bench** (`bench/results/20261107-100854_grad-jk-dot.json`: laptop, PGO, 10 threads, ABBA x 2; new
  timing-only case `grad_caffeine_tzvp_b3lyp`), the gradient step with the _dot kernels off and on; gradients
  within 2.3e-12 (off against off: up to 1.8e-12):

| case | off (s) | on (s) | speedup |
|---|---|---|---|
| grad_benzene_svp_b3lyp | 0.44 | 0.46 | 0.95x (noise; ran at lower clocks) |
| grad_caffeine_svp_b3lyp | 3.18 | 3.06 | 1.04x |
| grad_caffeine+_svp_b3lyp_uks | 3.61 | 3.48 | 1.04x |
| grad_caffeine_tzvp_b3lyp | 37.56 | 33.47 | 1.12x |

## RIJCOSX in PySCF: screening K by shell pair, a J-engine for RI-J, ORCA's grid scheme, 2026-11-07
The user relaxed the exact-only rule: "Let's relax the exact requirement now ... I've always liked the RIJCOSX
approach in orca. Could we explore that here?", then "Could you monitor memory and disk usage as well? Something
I've noticed about orca is it doesn't need much memory whereas PySCFs RIJ seems very memory hungry".
- **Where:** pyscf branch `rijcosx` (worktree `pyscf-rx`): `sgx-exp` merged (It25/It26's AO and projection
  caches, the kernel flags), then fca1515c6 (J-engine), c07235166 (SGX) and 0e7843bfd (the final step keeps the SCF's
  SGX data for the gradients). Not in `perf` yet.
- **Tools** (workspace): `bench/diag/rijcosx.py` (one SCF, exact / RIJK / RIJCOSX-like, J/K/XC split, a line per K
  build, peak RSS and scratch-disk bytes sampled every 0.1 s in a per-run `PYSCF_TMPDIR` on the disk, since `/tmp`
  is a tmpfs here); `cosx_oracle.py` (the exact energy share of every shell pair and 224-point batch, against what a
  screening keeps); `sgx_pairtol.py`; `rij_engine_check.py`; `sgx_profile.py` gains `--level --etol --vtol --incr
  --auxbasis`. ORCA references: `bench/orca/rx/`, `scripts/node2_orca_rx.sh`, summary
  `bench/results/node2/node2_orca_rx.log`. Laptop logs: `bench/results/rijcosx/`.
- **Laptop runs:** 10 threads, the power-saver profile with its 2.0 GHz clamp, PySCF's default `max_memory` (4000
  MB), B3LYP/def2-TZVP. "RIJCOSX" is SGX with dfj (`pjs`), def2-universal-jfit (ORCA's def2/J), grid levels 0 -> 1
  and the energy once more on level 2, as ORCA does.

### What the first measurements showed
- **SGX's default screening does nothing.** "auto" sets sgx_tol_energy to direct_scf_tol (1e-13) and splits it over
  the batches and the shells of each batch (~1e-18 a shell). Caffeine, level 1: SGX computes 98.5% of the integrals of
  no screening at all, 92% in an incremental build (|dD| 4e-4); sgx_tol_energy from 1e-13 to 1e-7 changes neither the
  energy (10 digits) nor the time. So incremental builds cost as much as full ones (3.2 s each at level 2).
- **What a given accuracy needs** (`cosx_oracle.py`, caffeine, level 1, 2.7 M pair-batches): to keep the dropped
  share of the exchange energy under 1e-6 Eh, 56% of the pair-batches in a full build and 19% in an incremental one.
- **SGX's own bound is a usable estimate:** rbar_IJ m_bI m_bJ times the batch norms of F exceeds the true share by a
  median 26x and never falls under it in a full build (0.53 at worst, incremental). A fixed threshold on it at 1e-10
  keeps 62% / 20% with errors of 8e-9 / 1e-8 Eh.
- **RI-J was the next cost:** SGX's dfj J (`df_jk.get_j`, integral direct, two passes over int3c2e) took 0.4 s a build
  on caffeine, ~19 ns per (ab|P), 90% of it in qcint's scalar int3c2e. ORCA's Split-RI-J is ~3x faster per build
  (scaled from node2).
- **Memory:** RIJK (`mf.density_fit()`) stores the 3-index tensor, on disk past `max_memory`: 6.9 GB for C20H42 and
  15.0 GB for C26H54 at the default 4000 MB. SGX's RIJCOSX path stores nothing: peak RSS 2-3.2 GB, no disk. ORCA
  peaks at 0.6-1.0 GB here.

### Changes
1. **`sgx_tol_pair`** (`SGXscreen_grid_pair`, `SGXscreen_shells_pair` in `nr_sgx_direct.c`; SGXData `pair_tol`):
   each shell pair on each batch is evaluated if rbar_IJ m_bI m_bJ (f_I F_J + F_I f_J) > sgx_tol_pair, f the weighted
   norms of the F contracted, F those of the full density (equal in a full build); with sgx_tol_potential, also if
   its potential estimate exceeds that. sgx_tol_energy/potential still screen the dense D X and X G steps.
   - Caffeine level 1, 1e-9: a full build 1.14 -> 0.86 s (69% of the integrals), the exchange energy within 1.2e-8;
     an incremental build 1.17 -> 0.41 s (26%), within 3e-10.
   - **A fixed threshold broke the SCF:** caffeine 50 cycles (4e-9) against 15, n-C26H54 37 (1e-9) against 10. The
     dropped parts of an incremental build move E at first order (tr D dK) while dE falls at second order, so dE
     never got under conv_tol: every full rebuild landed on the same energy (to 1e-12), the incremental ones scattered
     by ~5e-9.
   - **Fix:** an incremental build's threshold is min(sgx_tol_pair, 0.01 |dE of the last cycle|) (`_SGXHF` keeps
     the last two energies). Caffeine 15 cycles at 4e-9, C20H42 and C26H54 11 at 1e-9 (10 unscreened).
2. **The J-engine** (`lib/vhf/rij_engine.c`, `df_jk.get_j`, `df_jk.RIJ_ENGINE`): McMurchie-Davidson RI-J. Each AO
   pair's density goes to Hermite form once (E coefficients) and meets every auxiliary primitive through the R
   integrals only; pass 2 builds the pair's J block from a Hermite potential. Spherical auxiliary functions take the
   Hermite components of their own order only (Hobson). Auxiliary primitives of one l go 8 at a time through a
   tabulated Boys function (Taylor from a 1/16 grid, downward recursion), the R recursion and the contractions.
   - Same J as int3c2e to 1e-13 relative (cc-pVDZ's general contractions, def2-QZVP's g functions, CH3Br, caffeine).
   - 2.1x a build on caffeine/def2-TZVP; in the SCF 3.3x (J 7.9 -> 2.4 s), its density screening taking the small
     incremental dD better. Stores nothing.
   - mol.cart (Cartesian auxiliary functions) and l > 6 (AO) or > 8 (auxiliary) keep the int3c2e path. Its data follow
     auxmol, the molecule and its geometry (a first version keyed on the Mole's identity reused the old geometry in
     `as_scanner`; the SGX gradient tests caught it).
3. **`grids_level_energy`** (the converged density's energy once more on a larger SGX grid, orbitals unchanged:
   ORCA's GRIDX3 step) and **`rijcosx(mf)` / `mf.RIJCOSX()`** (def2-universal-jfit, levels 0 -> 1, the energy on level
   2, sgx_tol_pair 1e-9).
4. **`get_jk_favorj`** rounds its grid blocks to SGX_BLKSIZE (it failed `assert i0 % BLKSIZE == 0` when the grid took
   more than one block: the C26H54/PCM crash of 2026-11-05); `get_jk_favork`'s memory estimate counts nao.
- **Tests:** `test_get_j_engine`, `test_sgx_tol_pair`, `test_rijcosx`, `test_rijcosx_grad`, `test_sgx_jk_blocks`;
  PySCF's suites (dft scf df grad hessian tdscf solvent sgx): 1060 passed, the 7 known failures (before
  test_rijcosx_grad; sgx and sgx/grad again after it: 13 passed).

### Laptop results (B3LYP/def2-TZVP, 10 threads, max_memory 4000 MB; total = SCF + the final level-2 step)
| system | exact | RIJK (`density_fit`) | RIJCOSX before | RIJCOSX now | now vs exact |
|---|---|---|---|---|---|
| caffeine (494 AOs) | 55.5 s | 16.0 s | 41.3 s | 28.6 s | 1.9x |
| n-C20H42 (872) | 157.6 s | 80.1 s, 6.9 GB on disk | 96.4 s | 67.7 s | 2.3x |
| n-C26H54 (1130) | 331.0 s | 183.8 s, 15.0 GB on disk | 164.2 s | 107.0 s | 3.1x |

- Errors against exact: RIJCOSX -0.56, -1.03, -1.33 mEh (ORCA's RIJCOSX against its exact: -0.56, -1.03, -1.33 with
  PCM); RIJK -0.14, -0.53, -0.68. The screened energies are within 1e-9 Eh of the unscreened ones.
- Peak RSS: exact 3.5-3.7 GB (its ERI cache), RIJK 2.3 GB plus the disk, RIJCOSX 2.0-3.2 GB and nothing on disk.
- "Before" = SGX's default screening and the int3c2e RI-J; "now" = J-engine and sgx_tol_pair 1e-9.
- **C26H54 now:** K in the SCF ~49 s, the final level-2 step 15 s, XC ~30 s (2.5 s a call: level 3 has ~900k points,
  and the fused XC's radial cache needs more than 25% of max_memory), J 8.5 s.
- The harness's first "XC and rest" column subtracted the final step's K too (fixed: it now times nr_rks and keeps
  the final K apart); the totals above are wall times.

### ORCA 6.1.1 on node2 (6 ranks, B3LYP/G def2-TZVP, gas phase, TightSCF, DefGrid2)
| system | RIJCOSX | of which COSX / Split-RI-J / XC / GRIDX3 step | exact | RIJCOSX vs exact | peak PSS |
|---|---|---|---|---|---|
| caffeine | 57 s, 14 cycles | 37.7 / 4.2 / 9.7 / 7.5 s | 211 s | 3.7x | 0.60 GB |
| n-C20H42 | 110 s, 12 cycles | 72.5 / 9.7 / 14.8 / 17.4 s | 526 s | 4.8x | 0.95 GB |

- GRIDX1/2/3: caffeine 14,827 / 32,471 / 71,266 points (PySCF's levels 0/1/2: 17,464 / 32,256 / 71,208);
  C20H42 32,286 / 66,432 / 143,960 (PySCF level 1: 79,312; level 2: 176,984).

### PySCF on node2 beside ORCA (6 threads, max_memory 4000 MB; `scripts/node2_rijcosx.sh`)
The `rijcosx` branch as a `git archive` built there as `pyscf-rx`; `bench/results/node2/node2_rijcosx.{log,jsonl}`.

| run | caffeine | of which J / K / XC / final step | n-C20H42 | of which J / K / XC / final step | peak memory |
|---|---|---|---|---|---|
| PySCF exact | 215.5 s | | 453.1 s | | 3.2-3.3 GB |
| PySCF RIJK | 35.0 s | | 122.1 s (6.9 GB on disk) | | 2.2-2.7 GB |
| PySCF RIJCOSX before | 71.9 s | 12.1 / 30.5 / 21.9 / 6.0 | 170.6 s | 27.3 / 81.6 / 35.2 / 22.2 | 2.0-3.1 GB |
| **PySCF RIJCOSX now** | **52.4 s** | 2.9 / 21.1 / 21.9 / 5.0 | **116.4 s** | 7.2 / 50.3 / 37.9 / 16.3 | 1.9-3.1 GB |
| ORCA RIJCOSX | 57 s | 4.2 / 37.7 / 9.7 / 7.5 | 110 s | 9.7 / 72.5 / 14.8 / 17.4 | 0.6-1.0 GB |
| ORCA exact | 211 s | | 526 s | | 0.5-0.7 GB |

- **PySCF's RIJCOSX is level with ORCA's:** 0.92x and 1.06x its time. Its J and K are faster (J 1.3-1.4x, K
  1.4-1.8x); its XC is 2.3-2.6x slower, on PySCF's level-3 grid of 2.5x DefGrid2's points (caffeine 294,800 against
  116,136; PySCF's level 1 has 97,000).
- Against each code's exact run: PySCF 4.1x and 3.9x, ORCA 3.7x and 4.8x.
- Same errors as ORCA's (-0.56, -1.03 mEh). PySCF's memory is 2-3x ORCA's (the SGX AO cache, the XC blocks).
- **RIJCOSX gradients** (laptop, caffeine/def2-TZVP; needed 0e7843bfd, the final step had dropped the SGX gradient's
  data): 10.9 s against the exact gradient's 29.9 s; max |dg| 1.1e-4, rms 3.2e-5 Eh/bohr.

### Left
- **XC:** the level-3 grid (a setting, not code) and the fused XC's radial cache, which needs more than 25% of
  max_memory at C26H54 (2.5 s a call without it on the laptop).
- **K:** the early incremental builds (large dD) save little; the per-integral cost (~2.4 ns, It25/It26); full
  rebuilds every 5 cycles (`rebuild_nsteps`).
- **Memory against ORCA's:** the SGX AO cache (nao x grid) and the final level-2 step.
- The final step recomputes J and XC too (generic get_veff); K alone would do.
- The J-engine for Cartesian auxiliary functions (mol.cart) and for the DF-J gradient (int3c2e_ip1/ip2 now).

### What is left on the speed side, measured (2026-11-07)
The user asked for the remaining speed items in detail. `bench/results/rijcosx/laptop_left_xc_grad.log`.
- **The split now** (node2, n-C20H42/def2-TZVP, 116 s; ORCA 110 s): K in the SCF 50.3 s (ORCA's COSX 72.5), XC 37.9
  (14.8), the final level-2 step 16.3 (17.4), J 7.2 (9.7), the rest ~4.7.
- **XC:** per point PySCF is ORCA's speed (node2, caffeine: 4.6 against 5.6 us per point and cycle); the gap is the
  grid. E_xc of the converged RIJCOSX density by PySCF grid level against level 8 (laptop, 10 threads):

| level | caffeine points | E_xc error | s per call | C20H42 points | E_xc error | s per call |
|---|---|---|---|---|---|---|
| 0 | 21,312 | -1.5e-2 | 0.06 | 47,760 | -2.8e-2 | 0.11 |
| 1 | 97,000 | +1.5e-5 | 0.21 | 207,424 | +5.3e-4 | 0.40 |
| 2 | 209,768 | +1.2e-5 | 0.41 | 449,784 | -1.3e-4 | 0.94 |
| 3 (default) | 294,800 | +1.2e-5 | 0.56 | 694,296 | -1.2e-4 | 1.50 (1.29 with the radial cache) |
| 4 | 553,968 | -1.3e-7 | 1.17 | 1,231,896 | +6.2e-6 | 2.77 (2.48) |

  - Levels 2 and 3 make the same error here; level 2 takes 30-35% fewer points and 37% less XC time. ORCA's DefGrid2
    has 116,136 and 252,602 points (between PySCF's levels 1 and 2).
  - The fused XC's radial cache (built when it fits 25% of the memory left) is worth 10-14% of the XC, not more.
- **K per build** (node2, C20H42): the level-0 phase 16.2 s (its incremental builds 64-81% of a full one: dD is still
  large), level 1 34.2 s; full builds (the first on each grid, the rebuild every 5 cycles) 34% of K; late
  incremental builds 33-46% of a full one, as the |dE|-scaled threshold tightens. The dense steps of every build
  (F = D X, K += X G) took 23% of K in the laptop profile, whatever dD.
- **The RIJCOSX gradient** (caffeine, laptop, 11.7 s under cProfile): K 7.5 s (64%), J 2.2 s (19%, int3c2e_ip1/ip2
  in df/grad), XC 1.8 s (15%). The gradient's K takes the pair screening with whatever threshold the SCF's last K
  build left in the C struct (a tightened one): accurate, but not set on purpose.

### def2-QZVP: n-C20H42 (2400 basis functions) against ORCA on node2, 2026-11-07
The user asked for the SCF cycle of one of the alkanes in def2-QZVP with RIJCOSX, then for ORCA on it. PySCF's
`perf` (laptop) and node2's `pyscf-rx` (the same SCF path), `bench/diag/rijcosx.py --pair-tol 1e-9` at the default
max_memory (`bench/results/rijcosx/laptop_qzvp.{log,jsonl}`, `bench/results/node2/node2_rijcosx_qzvp.{log,jsonl}`);
ORCA 6.1.1 `bench/orca/rx/c20h42_qzvp_rijcosx.inp` after PySCF had finished (`node2_orca_qzvp.log`).

| node2, 6 cores | PySCF RIJCOSX | ORCA RIJCOSX |
|---|---|---|
| total | 651 s (SCF 567 + final step 84) | 620 s |
| cycles, typical cycle | 11, ~40 s (35-61) | 12, ~33 s (24-63) |
| K / COSX | 291.5 s | 418.9 s |
| XC | 200.2 s (694,296 points, level 3) | 57.2 s (257,324, DefGrid2) |
| J / Split-RI-J | 33.2 s (1442 auxiliary functions) | 42.1 s (1442) |
| final step on the larger grid | 83.8 s (177,536 points) | 97.9 s (GRIDX3 154,128) |
| diagonalization, DIIS, the rest | ~42 s | ~21 s (SOSCF steps) |
| peak memory | 3.5 GB RSS, no disk | 3.3 GB PSS |
| energy | -787.8304080992 | -787.8304390662 |

- PySCF 5% slower: faster K (1.4x), J (1.3x) and final step, the XC 3.5x slower on 2.7x the points (per point
  within ~20%). With XC level 2 (as accurate as level 3 here) PySCF's XC would be ~125 s and the total ~575 s.
- The laptop (10 threads, 2 GHz clamp): 379 s (SCF 328 + 51), cycles 20-34 s; K 172, XC 108, J 22.5, the rest 24 s;
  the same energy to the last digit. def2-TZVP took 68 s there (5.6x for 2.75x the basis functions).
- The two codes' energies differ by 3.1e-5 Eh (def2-TZVP 3.5e-5), from their different XC grids.

### wB97M-V against B3LYP: n-C20H42/def2-TZVP, PySCF and ORCA on node2, 2026-11-07
The user: "How does the def2-TZVP basis with wB97M-V compare to B3LYP?". Three things showed up on the way.
- **VV10 dominates wB97M-V in PySCF.** PySCF (upstream too) evaluates it self-consistently on `nlcgrids`, whose
  default level is the XC grid's (3), and the double sum grows with the square of the points: caffeine/def2-SVP 82%
  of the SCF (7.4 s a cycle, against 7.3 s for both K parts).
- **Upstream bug, SGX's range-separated path** (pyscf `perf` baba529cb): `SGX.get_jk`'s omega branch called the RSH
  copy as `rsh_df.get_jk(dm, hermi, with_j, with_k, direct_scf_tol)`, putting with_j into vhfopt, with_k into with_j
  and direct_scf_tol into with_k, so every long-range K also made a long-range RI-J (int3c2e, discarded). The copy
  also never got the build's `_full_dm` and `_pair_tol_now`. Now by name, and the state is handed over for the call.
  `test_rijcosx_rsh`.
- **Incremental builds kept wB97M-V from converging** (24 cycles against exact's 9 on the laptop; 10 with full builds
  only, 10 without pair screening): the screened parts of incremental builds moved the energy by ~3e-8 Eh from cycle
  8 on, 100x caffeine's. pyscf `perf` 9ac0bc855: with sgx_tol_pair, every build is a full one once |dE| < 1000
  conv_tol. wB97M-V 10 cycles; B3LYP 10 (11 before).
- The harness's final step had a B3LYP-only formula (21 Eh off for range-separated hybrids); it now calls the
  library's `_sgx_energy_on_grid`, as mf.RIJCOSX() does.

| n-C20H42/def2-TZVP, node2, 6 cores | B3LYP | wB97M-V |
|---|---|---|
| PySCF RIJCOSX, VV10 on nlcgrids level 1 | 123 s (10 cycles) | 427 s (10 cycles) |
| PySCF RIJCOSX, PySCF's default VV10 grid | | 1204 s |
| ORCA RIJCOSX, its default (VV10 once after the SCF, 73,272 points) | 110 s | 242 s (11 cycles) |
| ORCA RIJCOSX, SCNL (VV10 in every cycle) | | 1206 s |
| ORCA exact | 526 s | 822 s |

- PySCF wB97M-V (VV10 level 1): K 122.7 s (the long-range K doubles B3LYP's 56.1), XC 62.3 (meta-GGA; B3LYP 35.4),
  VV10 171.4, J 7.0, the final step 58.1 (VV10 again in it). With the default VV10 grid VV10 takes 896.9 s.
- With VV10 in every cycle the two codes take the same time (1204 against 1206 s). ORCA's default adds VV10 once
  after the SCF, 1.6e-4 Eh from its SCNL energy; PySCF has no such option (it would bring PySCF to ~270 s).
- Energies (Eh): ORCA RIJCOSX -787.262218122162, SCNL -787.262379119423, exact -787.261186165096; PySCF RIJCOSX
  -787.2623445252 (VV10 level 1), -787.2623269883 (default VV10 grid), PySCF exact (VV10 level 1) -787.2612969440.
  RIJCOSX against each code's exact: PySCF -1.05, ORCA -1.03 mEh (B3LYP -1.03 both). PySCF against ORCA SCNL 3.5e-5.
- Peak memory: PySCF 5.4-5.5 GB (B3LYP 3.3; the RSH copy of SGX keeps its own grid, AO cache and projection on the same
  grid as the main object's), ORCA 0.95 GB.
- B3LYP with 9ac0bc855 on node2: n-C20H42 123 s against 116 s before, caffeine 57.5 s against 52.4 s (ORCA 57 s): the
  full builds at the end and the final step's J and XC.
- **Pushed** (the user: "Push them"): PySCF `perf` 0e7843bfd..9ac0bc855 + annotated tag perf-2026-11-07d; pins and
  README -> perf-2026-11-07d (qcint stays perf-2026-11-07c). Before it: sgx, df and solvent tests 260 passed, the 3
  known failures there; node2's runs above are of 9ac0bc855 itself.

### Sharing the grid between SGX's full-range object and its long-range copy: what is duplicated (2026-11-07)
For the user's question on sharing the grid. wB97X, n-C20H42/def2-TZVP RIJCOSX, laptop, cProfile:
- The RSH copy (`SGX._rsh_df`) builds its own grid, identical to the main object's (79,312 points at level 1), keeps
  its own AO values on it (0.55 GB each; 1.24 GB each at level 2 in the final step) and its own overlap-fitting
  projection (0.2 s, 6 MB each), and computes F = D X again (F is the same for both: 7.3 s for the two over the SCF).
  Per-operator: the integral bounds (1.6 s per grid level), the integrals and their contraction (C driver 59.6 s for
  the two), G and K += X G (5.9 s). The grids took 2.1 s, five builds.
- The long-range K as K_full - K_SR (erf + erfc = 1): the identity holds (1.6e-9 Eh), but a short-range (erfc) build
  takes 12.7 s against 3.2 s full range and 3.7 s long range (qcint's erfc integrals double the roots and have no
  optimizer), so no gain.

### Option A done: the long-range copy shares the grid data (pyscf `perf` 01f1d9b62, local), 2026-11-07
The user: "Let's do A first, then measure". `SGX.build` gives the RSH copies its grid and optimizer
(`_share_grid_of`); their SGXData take the overlap projection, the screening's AO norms and the AO values on the
grid from the full-range object's (`share`), and the full-range build keeps F = D X for the copy's build of the
same density (while a copy exists). The integral bounds stay each operator's. `test_rijcosx_rsh` checks it.

| n-C20H42/def2-TZVP RIJCOSX, laptop, alternating | before (9ac0bc855) | shared |
|---|---|---|
| wB97X total (2 runs each) | 108.5 / 109.8 s | 101.2 / 107.1 s |
| wB97X K | 62.0 / 63.2 s | 56.8 / 60.9 s |
| wB97X RSS in the SCF | 2.77 GB | 2.20 GB |
| wB97M-V (VV10 level 1) total | 193.0 s | 185.9 s |
| wB97M-V K | 65.5 s | 60.8 s |
| wB97M-V peak RSS | 5.42 GB | 4.89 GB |

- The energies are the same in every digit printed (wB97X -787.5433505627, wB97M-V -787.2623445252).
- The final level-2 step gains little memory: at the default max_memory that grid takes several blocks, where
  neither version keeps AO values.
- wB97M-V's RSS stays 2.6 GB above wB97X's (4.8 against 2.2 GB in the SCF): that is the XC/VV10 side, not SGX.
  (`bench/results/rijcosx/laptop_share_ab.log`)

### wB97M-V's extra memory was VV10's AO blocks: VV10 on the fused XC kernels (pyscf `perf` 4e37cc8fe, local), 2026-11-07
The user: "Investigate that extra memory overhead" (wB97M-V's SCF held 2.6 GB more than wB97X's).
- **Where it went** (`bench/diag/mem_parts.py`: RSS sampled by phase, n-C20H42/def2-TZVP RIJCOSX, 3 cycles): all
  inside `numint.nr_nlc_vxc`, and none of it kept (the RSS after each VV10 call within 0.03 GB of before). Its
  density and potential passes ran through `block_loop` with `max_memory`, the free budget, so each pass made AO
  blocks with first derivatives as large as the budget allowed (4 x 872 AOs x up to 67,200 points = 1.9 GB) plus
  `_dot_ao_aow_sparse`'s buffer. The meta-GGA XC was not the cause (with VV10 off the peak was wB97X's). At
  max_memory 20000 MB the VV10 phase peaked at 5.74 GB against 2.2 GB around it.
- **Change:** both passes take the fused kernels that `nr_rks` uses (`_fused_xc`, then `rho_evaluator` and
  `_dot_wv`), which compute the AO values in place; the gradient's VV10 term (`grad.rks.get_nlc_vxc`, AO blocks
  with second derivatives before, 10 components) takes `dot_terms` with `_xc_grad_terms('GGA')`. New keyword
  `_fused_xc(..., radial_cache=False)`: the NLC grid keeps no radial parts (0.43 GB at NLC level 1; at the default
  NLC level, the XC grid's, a second copy of the XC grid's 1.4 GB); two passes a cycle gain little from them. Where
  `_fused_xc` declines (Cartesian basis, small dense systems, a NumInt with its own functions) the `block_loop` path
  stays. UKS (the summed dm), the DF and SGX gradients and the Hessian's `nr_nlc_vxc` call go through the same two
  functions; the Hessian's own VV10 terms keep their `block_loop` passes (not measured).
- **Checks:** from dms bit for bit, from orbitals within 1.3e-18 (|v| 5e-3), the gradient term within 1.6e-17
  (`bench/diag/vv10_fused_check.py`, `vv10_fused_grad.py`); `test_fused_nlc`; the VV10 tests of dft, grad, hessian
  and df: 137 passed.

| n-C20H42/def2-TZVP wB97M-V RIJCOSX (VV10 level 1), laptop, 10 threads, alternating | VV10 on `block_loop` | fused (4e37cc8fe) |
|---|---|---|
| SCF at max_memory 4000 MB (2 runs each) | 157.1 / 158.4 s | 143.0 / 148.3 s |
| VV10 | 63.2 / 59.5 s | 46.3 / 48.7 s |
| RSS in the SCF | 4.84 / 4.85 GB | 2.24 / 2.24 GB (wB97X 2.20) |
| peak RSS (the final level-2 step) | 4.86 GB | 3.27 GB (wB97X 3.27) |
| SCF and VV10 at 20000 MB | 159.8 s, 61.5 s | 143.9 s, 47.1 s |
| RSS in the SCF and peak RSS at 20000 MB | 5.91 GB, 6.30 GB | 3.69 GB, 6.25 GB (wB97X 3.64, 6.23) |

- The gradient's VV10 term alone (`vv10_fused_grad.py`, max_memory ~17.7 GB as `pyscf-env.sh` sets it here):
  caffeine/def2-TZVP +5.3 -> +0.1 GB and 2.7 -> 1.3 s per call; n-C20H42/def2-TZVP +9.3 -> +0.4 GB and
  8.9 -> 4.4 s.
- The energies are the same in every digit printed (-787.2624487547 on the SCF grids, -787.2623445252 after the
  final step). The laptop ran in the balanced power profile (on AC); old and new alternated within the run.
- What is left: wB97M-V's memory is now wB97X's at both budgets. With a large max_memory the final level-2 step
  sets the peak for both (6.2 GB at 20000 MB): SGX keeps its AO values on the level-2 grid when they fit (1.24 GB),
  and the XC grid keeps its radial cache (1.40 GB at 20000 MB, the level-3 grid; it saves ~14% of the XC time,
  `dft_numint_radial_cache_fraction = 0` turns it off). ORCA's peak was 0.95 GB.
  (`bench/results/rijcosx/laptop_vv10_fused.log`, `laptop_vv10_mem_parts.log`, `laptop_vv10_grad.log`)
- **Pushed** (the user: "Push and update the pins"): PySCF `perf` 9ac0bc855..4e37cc8fe (option A 01f1d9b62, this
  4e37cc8fe) + annotated tag perf-2026-11-07e; pins and README -> perf-2026-11-07e (qcint stays perf-2026-11-07c).
  Before it, on the laptop: `kernels.py` ALL PASS (the five VV10 arrays within 1.7e-15 of pyscf-base); PySCF's
  tests (dft scf df grad hessian tdscf solvent sgx) 1063 passed, the same 7 known failures. No fresh-clone rerun
  (Python-only changes since perf-2026-11-07d).

### The wB97M-V Hessian: VV10's terms rewritten (pyscf `perf` e526b08ca, local), 2026-11-07
The user: "Could you see the memory usage for the wB97M-V functional for calculating the hessian on the hydrocarbon
system", then, at an estimate of 15 h for n-C20H42/def2-TZVP: "are there issues with the hessian in this code
path?" and "Let's stop it and work on fixing it". The exact Hessian (SGX has gradients, no Hessian), VV10 grid
level 1, max_memory 4000 MB, monitored by phase with `bench/diag/hess_mem.py`.
- **Where the time went.** propane/def2-SVP: 213 s, of it about 210 s in the three VV10 terms that PySCF took from
  GPU4PySCF (Liang et al., JCP 158, 204109 (2023)): `_get_enlc_deriv2` (energy second derivative), `_get_vnlc_deriv1`
  (Fock derivative, with grid response), `get_vnlc_resp1` (the response, every CPHF iteration, and TDDFT's).
  `bench/diag/vv10_hess_parts.py` timed them:
  - the pair kernels: `VXC_vv10nlc_hessian_eval_f_t` looped over all pairs of points once per group of 6 trial
    densities (for n-C20H42's 186 perturbations every pair 31 times, scalar), `_EUW_with_weight1` once per weight
    derivative, `_EUW_grid_response` visited every pair once per atom;
  - the AO work: `contract = numpy.einsum` (no BLAS, one core) per atom and per atom pair, with AO values to second
    and third derivatives evaluated again per atom: the Fock derivative alone ~5e14 flops for n-C20H42;
  - the batches assumed max(16 GB, max_memory/2) free (AO batches of 7.3 GB for nao 872 in the second derivative).
  - the stopped run: SCF 332 s (peak 3.6 GB), the two-electron part 254 s; the rest estimated from propane at ~15 h.
- **Change** (e526b08ca):
  - C: the pair kernels evaluate a block of 128 x 256 pairs once and apply it to all trials (or weight derivatives)
    in dgemm (each thread owns 128 output rows); the grid response sums each pair once into its atoms.
  - The ground-state quantities, with the O(N^2) U, W, A, B, C, E (`_VV10HessData`), are kept on the NLC grid for
    the calls with the same density (the CPHF iterations, TDDFT's Davidson iterations).
  - The densities and potential matrices of the perturbations through the fused kernels, all sets per block of
    points; the second derivative from the XC Hessian's pieces (the AO-diagonal `dot_terms`, the ipip pairs of
    `_get_vxc_deriv2_dm`, atom-resolved density derivatives by `_atom_pair_sum` once per block); the Fock
    derivative's AO-derivative terms from the gradient's `dot_terms` (for the AOs of each atom, and per atom for its
    points: the grids are sorted spatially, `sort_grids=True`, so an atom's points are not contiguous).
  - Batches follow max_memory.
- **Against the code before** (`vv10_hess_parts.py --compare`, `vv10_hess_ref.py`):

| | before | after | agreement |
|---|---|---|---|
| propane/def2-SVP Hessian | 220.4 s | 19.6 s | 4.0e-13 (max abs H 0.65) |
| propane TDA, VV10 in the response (`exclude_nlc = False`) | 594.9 s | 46.1 s | 7.9e-14 Eh |
| propane TDDFT, same | 417.4 s | 36.9 s | 7.3e-14 Eh |
| propane: energy 2nd derivative / Fock derivative / response of 33 densities | 15.5 / 50.3 / 20.4 s | 1.8 / 3.5 / 1.5 s | 5e-13 / 3e-14 / 3e-13 relative |
| water/def2-SVP Hessian, VV10 level 1 / level 3 | 4.6 / 37.2 s | 0.9 / 7.4 s | 6.2e-13 / 3.1e-12 |
| water TDA and TDDFT with VV10 | | | 2.4e-13 Eh |

  - n-C8H18/def2-TZVP (356 AOs, 85,936 VV10 points): second derivative 17.6 s, Fock derivative 37.9 s (f_t 12.8 s,
    the 78 potential matrices 9.7 s, EUW_w 9.0 s, EUW_gr 5.6 s, the AO-derivative terms 5.0 s), a response of 78
    densities 19.0 s. f_t runs at the dgemm rate (about 4.6e12 flops in 12.8 s); the CPHF passes almost all the
    perturbations in every iteration (propane: 33, 33, 33, 30, 30, 30, 5, 33).
  - Tests: test_vv10_hessian with its high-cost tests (9 passed), test_tdrks_vv10, test_response_function, hessian
    test_rks, dft test_numint, grad test_rks: pass.
- **n-C20H42/def2-TZVP wB97M-V Hessian, e526b08ca**: stopped by the user after the SCF (330 s, peak 3.60 GB) and the
  full-range two-electron terms (291.5 s, `_partial_hess_2e` 254.8 s, peak 3.84 GB), to work on the low-hanging
  fruit first.
- **Low-hanging fruit** (the user, of eight options: "Sure let's stop the current run and work on 1,2,5"):
  1. **No extra fvind after the Krylov solver** (pyscf `perf` 571affb7d). `cphf.solve_withs1` called fvind once
     more on the converged solution, for e1 and the last update of its virtual block. The solver now starts from x0
     (by default the uncoupled solution) with the occupied block set to -1/2 S1, so every Krylov vector has no
     occupied rows and the solution keeps that block exactly; fvind of the solution is the same combination of the
     responses already computed (`_krylov_coefficients`, `_krylov_combination`; checked against a call: 5e-16, 4e-13
     with VV10). One call fewer per CPHF (water RHF 9 -> 8, B3LYP 7 -> 6, wB97M-V 8 -> 7; propane wB97M-V 8 -> 7,
     vectors 227 -> 196). x0 also takes a guess from outside (`cphf.solve(..., x0=)`). hessian, scf, df and solvent
     tests pass (the known test_smd_grad).
  2. **One pair-kernel pass per group of dm1s in the VV10 response** (21e80c7e6): each call of `eval_f_t` costs
     about 2 s on n-C8H18/def2-TZVP's 82,054 points whatever the number of trials (1 trial 1.95 s, 31 trials 6.9 s,
     186 trials 31.0 s; dgemm at 345 GFLOP/s), ~12 s on n-C20H42's. The dm1s go to the kernel in groups as large as
     their masked data allow, their full-grid densities and potentials in batches of 32: n-C20H42 at the CPHF's
     2000 MB, 3 kernel calls per response of 186 dm1s instead of 5. One division per pair instead of three changed
     nothing (the loop is AVX2-vectorized; the per-call cost is the kernel blocks' traffic) and is not in.
- **Found on the way: PySCF's CPHF stops short for DFT** (upstream too, `bench/diag/cphf_residual.py`, one more fvind
  on the returned solution). `lib.krylov` drops and stops on the absolute norms of Krylov vectors that are orthogonal
  but not normalized and shrink by orders of magnitude, and its lindep floor (eps) caps the norm at ~1.5e-8 whatever
  tol; a small but significant direction can carry a large coefficient. True residuals of the returned mo1 against
  tol = 1e-8 * natm:

| | stock solver, before 571affb7d | stock, after | converged to 1e-11 (normalized Krylov, 2 Gram-Schmidt passes) |
|---|---|---|---|
| water/def2-SVP RHF | 3.7e-8 | 3.7e-8 | |
| water/def2-SVP B3LYP | 9.7e-5 | 2.2e-5 | 2.5e-10 / 1.2e-12 in 12-13 cycles, ~100 vectors (stock 6-7 cycles) |
| propane/def2-SVP wB97M-V | 3.2e-6 | 2.0e-6 | 4e-12 / 5e-11 in 28-30 cycles, ~900 vectors (stock 196-227) |

  The Hessians move with this: water B3LYP old against new 2.1e-5 (max abs H 0.71), propane wB97M-V 6.1e-7. Converged,
  the old and the new start give the same Hessian (0.70676300, 0.65438408). Converging to 1e-11 costs ~4x the
  response work for propane; a residual test with a looser tolerance would sit in between.
  **Future work** (the user: "Let's leave it as is for now but flag it as potential future work"): a stopping test
  on the true residual (the response of the solution is free since 571affb7d), a normalized Krylov with
  reorthogonalization, or preconditioned CG for the symmetric orbital Hessian of real perturbations.
  5. **Warm start from a cheap response** (`bench/diag/cphf_warm.py`: the CPHF of the cheap response, DF-J by the
     J-engine + SGX-K on a level-0 grid, the XC kernel on a level-1 grid, no VV10, then the exact solve from it with
     `x0`): two exact calls fewer, and a solution 40-60x closer, but slower in all:

| wB97M-V | cold: exact calls, time, residual | warm: exact calls + cheap calls, total, residual |
|---|---|---|
| propane/def2-SVP (33 perturbations), cheap tol x1000 | 7, 10.5 s, 2.0e-6 | 5 (7.5 s) + 5 (4.9 s), 12.5 s, 3.3e-8 |
| n-C8H18/def2-TZVP (78), cheap tol x1000 | 7, 282.5 s, 3.1e-6 | 5 (182.0 s) + 4 (328.5 s), 511.7 s, 7.0e-8 |

     The cheap response is no cheaper: on n-C8H18 82 s a call for 78 densities against 40 s for the exact one, whose
     J/K the many-density engine takes (SGX handles many densities poorly). A cheap response of the exact J/K and XC
     without VV10 would cost about half an exact call and break even at best. Not taken into the library (x0 is in
     `cphf.solve` from item 1).
  Also considered (the user asked about symmetries before the large run): point-group symmetry (n-C20H42 here is
  C2h, 21 symmetry-unique atoms of 62: the CPHF and make_h1 for 63 coordinates instead of 186; the grids are
  symmetric for this molecule; PySCF has no point-group Hessian), translational invariance (mostly used already),
  the locality of the atomic perturbations in the VV10 terms, the symmetry of the VV10 pair kernel (halves only the
  kernel evaluation and block traffic, ~1-2% of the Hessian). None done; the user chose to measure first.
- **n-C20H42/def2-TZVP wB97M-V Hessian, 21e80c7e6** (`bench/diag/hess_mem.py`, laptop, 10 threads, max_memory
  4000 MB, VV10 grid level 1, balanced power profile; `bench/results/hessian/laptop_c20h42_tzvp_wb97mv_hessian.log`):
  8538 s in all, the Hessian 8208 s (2 h 17 min), peak RSS 13.3 GB.

| phase | time | peak RSS |
|---|---|---|
| SCF (10 cycles) | 329.5 s | 3.61 GB |
| partial Hessian: two-electron terms, full-range J/K | 290.2 s | 3.83 GB |
| partial Hessian: long-range K | 208.0 s | 3.74 GB |
| partial Hessian: XC (meta-GGA) diagonal + second derivative | 13.3 + 63.1 s | 7.57 GB |
| partial Hessian: VV10 second derivative | 209.2 s | 5.60 GB |
| make_h1: XC Fock derivative | 214.5 s | 7.27 GB |
| make_h1: VV10 Fock derivative | 525.7 s | 8.89 GB |
| make_h1: derivative J/K | 316.6 s | |
| CPHF, 7 responses: J + full-range K / long-range K | 2323.8 / 1200.1 s | 13.32 GB |
| CPHF: VV10 response | 1703.2 s | 11.76 GB |
| CPHF: XC response | 1060.5 s | 8.73 GB |
| CPHF: the rest (Krylov, transformations) | 79.8 s | |

  - The CPHF is 78% of the Hessian (6367 s); exact J/K 55% of it. A response of 186 densities: J + K 473 s, long-range
    K 245 s, VV10 294 s, XC 184 s; the last two responses had fewer vectors (575 s and 187 s in all).
  - VV10 in all: 2438 s (30% of the Hessian), estimated at ~15 h before e526b08ca.
  - Memory above max_memory, three sizings: (1) the CPHF takes the 62 atoms in one block (solve_mo1 sizes the block
    by the MO-basis arrays only) and its response holds several stacks of 186 AO matrices, 1.13 GB each (the
    densities, the XC and VV10 potentials, J, K and long-range K), on top of h1ao (1.13 GB) and the SCF's 3.3 GB;
    (2) `_get_vxc_deriv2_dm` and `_get_vxc_deriv1` size their AO blocks (to second derivatives) by the whole budget
    and add the products, AO-dm products and per-atom arrays per block (~4 GB over); (3) the VV10 Fock derivative's
    per-atom grid arrays (~3 GB) beside its 1.13 GB result.
- **Pushed** (the user: "Push it and then work on the memory usage"): PySCF `perf` 4e37cc8fe..21e80c7e6 (e526b08ca,
  571affb7d, 21e80c7e6) + annotated tag perf-2026-11-08; pins and README -> perf-2026-11-08 (qcint stays
  perf-2026-11-07c; the README says which change is not to rounding, the CPHF's). Before it, on the laptop:
  `kernels.py` ALL PASS; PySCF's tests (dft scf df grad hessian tdscf solvent sgx) 1063 passed, the same 7 known
  failures. No fresh-clone rerun (Python and libdft only; the build is the same).

### The Hessian's memory (pyscf `perf` f5ca066cb, c6570dbac, 8e9a5f85a, local), 2026-11-08
The user: "Push it and then work on the memory usage". The n-C20H42/def2-TZVP wB97M-V Hessian above peaked at
13.3 GB under max_memory 4000 MB (nao 872, 186 perturbations: a stack of 186 AO matrices is 1.13 GB).
- **Where it went:**
  - **The SCF's semi-direct ERIs, 2722 MB**, resident through the Hessian (`_init_semi_direct` gives them 3/4 of what
    is left under max_memory). No integral of the Hessian reads them: its derivative integrals are other ones, and
    the CPHF's many-density J/K (`_direct_jk_gemm`, 13 dms or more) evaluates all its quartets. With them the
    Hessian started at 3.3 GB, and every phase's `max(2000, max_memory*.9 - mem_now)` was the 2000 MB floor.
  - **The CPHF J/K (the 13.32 GB peak):** the engine's symmetry test `abs(dms - dms.transpose(0,2,1))` made two
    temporaries of all 186 dms (2.26 GB); J and K were made while the dms, the XC + VV10 potentials and the VV10
    response's own stack were alive; the long-range K was made while J and K were; `vj - .5*vk` temporaries.
  - **The XC Fock derivative and second derivative:** AO blocks (to second derivatives) sized by the whole budget, with
    the per-block products and per-atom arrays on top (~4 GB over).
  - **The VV10 Fock derivative:** drho/dA, dgamma/dA and w f_gamma d(nabla rho)/dA of all atoms on all points
    (~3 GB) beside its 1.13 GB result.
- **Changes** (results to rounding):
  - f5ca066cb:
    - the RKS response adds each J or K stack, scaled in place, before the next is made;
    - the VV10 response adds its matrices to v1 a batch at a time (`get_vnlc_resp*(out=)`);
    - the VV10 Fock derivative keeps drho/dA and dgamma/dA on the masked points only and evaluates d(nabla rho)/dA
      again per block, its blocks sized from max_memory (`_vv10_blksize`);
    - the XC Fock derivative and second derivative size their AO blocks from the memory left, the other arrays of a
      block counted (`_xc_block_memory`, a 500 MB floor).
  - c6570dbac:
    - `HessianBase.kernel` releases the semi-direct ERIs, and keeps get_jk from storing them again, when H1 and the
      CPHF's arrays of all perturbations (about 5 AO matrices each) would not fit beside them under max_memory. The
      next SCF stores them again. Small molecules keep them: their CPHF calls have fewer than 13 dms and read them.
    - The RKS response makes J and K first and adds the XC and VV10 responses to the memory of J; the HF response
      adds -K/2 to J in place (the same numbers bitwise).
    - The direct and incore J/K test the dms' symmetry a few at a time and free each batch's buffers before the next.
  - 8e9a5f85a: the VV10 Fock derivative adds to h1ao (`_get_vnlc_deriv1(..., out=)`: h1ao halved, the half matrices
    accumulated into it, one symmetrization) instead of returning a stack of its own; also in the DF Hessian.
- **Checks:**
  - Old (21e80c7e6) against new, `bench/diag/hess_resp_ref.py`: Hessians (water HF, UHF H2O+, B3LYP with its ERIs
    in memory, direct, and with the release forced, UKS H2O+, HSE06, LRC-wPBE, CAM-B3LYP, wB97M-V; propane wB97M-V,
    the GEMM J/K): within 8.5e-11 relative (CAM-B3LYP's 6e-11 is the CPHF tolerance's noise; HF and UHF 1.5e-15).
    TDA and TDDFT singlets and triplets (HF, B3LYP, HSE06, LRC-wPBE, CAM-B3LYP, wB97M-V with VV10): within 6e-13.
    With the release forced, no semi-direct ERIs after the Hessian, and the next get_jk stores them again.
  - The VV10 Fock derivative of propane against 21e80c7e6: 2.7e-14 relative.
  - PySCF's tests (dft scf df grad hessian tdscf solvent sgx): 1063 passed, the 7 known failures, after f5ca066cb and
    after c6570dbac; after 8e9a5f85a hessian, df and dft (264 passed) and test_vv10_hessian with its high-cost tests
    (9 passed). Two runs of the same tree differ by up to 1.4e-11 in these Hessians (the threads' order of sums), the
    size of the old-against-new differences.
- **n-C8H18/def2-TZVP wB97M-V Hessian, max_memory 4000 MB** (laptop, 10 threads, balanced profile; snapshots, old
  21e80c7e6, new c6570dbac then 8e9a5f85a, run old, new, old, new; `scratch/hess-mem-ab/run.sh`, `run2.sh`;
  `bench/results/hessian/laptop_c8h18_tzvp_wb97mv_hessian_mem_ab.log`, `bench/diag/hess_mem_compare.py`). The SCF's
  semi-direct ERIs: 2461 + 622 MB; after the SCF 3.82 GB resident, so the new Hessian releases them.

| phase | old: time (two runs) | old: peak RSS | new: time (two runs) | new: peak RSS |
|---|---|---|---|---|
| SCF (the same code in both) | 36.8, 41.9 s | 3.86 GB | 44.8, 44.5 s | 3.86 GB |
| partial Hessian | 78.6, 87.6 s | 8.08 GB | 92.3, 93.1 s | 3.24 GB |
| of it `_partial_hess_2e`, full-range J/K and long-range K (the same code) | 45.8, 52.9 s | 4.12 GB | 56.6, 57.1 s | 1.10 GB |
| of it the XC second derivative | 10.1, 10.3 s | 8.08 GB | 10.7, 10.7 s | 3.24 GB |
| of it the VV10 second derivative (the same code) | 18.3, 19.7 s | 4.65 GB | 20.3, 20.5 s | 1.75 GB |
| make_h1 | 105.6, 110.9 s | 6.90 GB | 115.1, 115.9 s | 2.88 GB |
| of it the XC Fock derivative | 29.3, 31.1 s | 6.90 GB | 31.7, 32.2 s | 2.88 GB |
| of it the VV10 Fock derivative | 40.9, 42.9 s | 5.89 GB | 46.6, 47.0 s | 2.80, 2.72 GB |
| CPHF | 304.8, 306.8 s | 5.53 GB | 304.9, 304.2 s | 2.45 GB |
| of it the J/K | 100.0, 100.9 s | 4.98 GB | 100.0, 99.5 s | 1.88, 1.83 GB |
| of it the VV10 response | 134.5, 134.8 s | 5.53 GB | 134.2, 134.0 s | 2.45 GB |
| of it the XC response | 67.8, 68.5 s | 4.52 GB | 68.2, 68.1 s | 1.45 GB |
| Hessian | 489.1, 505.2 s | 8.08 GB | 512.4, 513.3 s | 3.24 GB |
| whole run (ru_maxrss) | 526, 547 s | 7.89, 7.90 GB | 557, 558 s | 3.77 GB |

  - The whole run's peak is now the SCF's (its semi-direct ERIs); the Hessian stays under max_memory.
  - Time: the phases whose code is the same in both trees (the SCF, the two-electron terms, the VV10 second
    derivative) moved by up to 22% between runs, the first run after an idle laptop the fastest; the Hessians'
    489-513 s is mostly that. The new code's one change of time is the VV10 Fock derivative, +4-6 s: d(nabla rho)/dA
    evaluated again per block instead of 9 natm ngrids doubles kept (0.93 GB on n-C20H42). The CPHF, where the
    response changes are, took the same time in all four runs (304-307 s). max|H| the same (0.6161).
- **Projected for n-C20H42/def2-TZVP at 4000 MB** (from the array sizes, not measured): the Hessian starts at about
  0.6 GB instead of 3.3; the XC terms and make_h1 stay near max_memory (3-4 GB); the CPHF peaks at about 7-8.6 GB
  (before 13.3), from what it still holds at once: h1ao, the 186 densities, J and K (1.13 GB each), the J/K engine's
  batch buffers (about 1.25 GB: it batches 41 dms at the 1000 MB its formula gives), and the MO-basis arrays with the
  Krylov space (0.7-2.2 GB over the iterations).
- **Left** (time against memory; for the user to decide):
  - Chunking the CPHF response over the perturbations: the densities, J/K and VV10 by chunks, the XC response from
    the factors for all at once. About 4-5 GB on n-C20H42 at 4000 MB. The J/K engine's integral passes would stay
    (5 per response there either way); the VV10 pair kernel would run once per chunk (about 5 calls of ~12 s per
    response instead of 2, ~+250 s, ~3%). With room under max_memory it is one chunk, as now.
  - h1ao on disk between make_h1, the CPHF and the last contraction: 1.13 GB on n-C20H42, a few seconds of I/O.
  - The UHF/UKS response (`_gen_uhf_response`) has not had the J/K-first change.

### The RIJCOSX-style CPHF response: SGX-K of many densities (pyscf `perf` 0ad1f8318, local), 2026-11-08
The user: "Let's start on the RIJCOSX next and then come back to the direct paths higher memory usage".
- **Approach.** There is no RIJCOSX Hessian (`_SGXHF.Hessian = method_not_implemented`). Here the SCF and every
  derivative integral stay exact and only the CPHF response's J and K are approximated: DF-J by the J-engine and
  SGX-K of an RIJCOSX copy of the SCF object, as an opt-in (not in the library's API yet).
- **Accuracy** (`bench/diag/rijcosx_resp_accuracy.py`, wB97M-V/def2-SVP, the XC and VV10 responses exact, harmonic
  frequencies by `thermo.harmonic_analysis`; `--converge`: every CPHF converged, normalized Krylov and
  conv_tol_cpscf 1e-12):

| response J and K | water: max\|dH\|, max\|df\| | propane: max\|dH\|, max\|df\| (mean) |
|---|---|---|
| DF-J (def2-universal-jfit) + exact K | 1.3e-4, 0.41 cm-1 | 4.3e-5, 0.45 cm-1 (0.08) |
| DF-J + SGX-K, level 0 | 1.3e-4, 0.38 | 4.0e-5, 0.53 (0.09) |
| exact J + SGX-K, level 0 | 1.3e-5, 0.03 | 2.7e-5, 0.11 (0.04) |
| DF-J + SGX-K, level 1 | 1.3e-4, 0.41 | 5.4e-5, 0.46 (0.09) |
| exact J + SGX-K, level 1 | 5.7e-7, 0.00 | 1.1e-5, 0.03 (0.01) |

  - Exact J is direct SCF's (`sgx.dfj = False`, `sgx.direct_j = True`;
    `bench/results/rijcosx/laptop_resp_accuracy_direct_j.log`). The first version of these two rows set only
    `dfj = False`, which leaves J to SGX's grid as well (those runs: level 0 0.20 and 0.33 cm-1, level 1 0.01 and 0.04).
  - DF-J's fitting basis carries most of the error: the response densities of nuclear perturbations have
    core-region character that a J-fitting basis does not describe. DF-J + exact K with def2-universal-jkfit 0.11
    and 0.24 cm-1, PySCF's even-tempered `aug_etb` basis (2.4x jfit's size) 0.02 and 0.05, `autoaux` 0.02 and 0.24
    (stock CPHF).
  - With the stock CPHF, one run of DF-J + SGX-K level 0 on propane gave 3.74 cm-1 (max|dH| 2.0e-3): `lib.krylov`
    stopping short (above, flagged as future work) can move the Hessian more than the approximation, so an
    approximate response needs the converged CPHF.
- **SGX-K of many densities, before** (`bench/diag/sgx_many_dm.py`, n-C8H18/def2-TZVP B3LYP, 78 CPHF-like
  densities, 10 threads): exact J and K 7.7 s, DF-J 3.4 s, SGX-K level 0 21.7 s, level 1 38.8 s. One density took
  0.40 / 0.60 s and every further one 0.26 / 0.51 s: `SGXnr_direct_k_drv` evaluates a batch's shell-pair integrals
  once but contracts them with one density after another, each with accumulators of its own (78 of nao x 224
  doubles per thread), out of cache.
- **Change** (0ad1f8318, `lib/vhf/nr_sgx_many.c`, `sgx_jk._get_k_only_many`): `get_k_only` takes 8 densities or
  more at once. Per block of points, F = X D and K = X^T w G are matrix products over all densities (the density
  index innermost, the AOs with values on the block), and G = A F is `SGXnr_direct_k_many`: per batch the screening
  of `SGXscreen_grid_pair` (shell norms over all densities, so the shell pairs of the old driver on the same
  densities), the integrals of every pair once, stored point-major; per point A gathered by row shell (both
  triangles, flat column lists), then 8 densities at a time with the row's sums in registers (AVX2/FMA picked at
  run time, the file built at -O3). Other screenings keep the old driver. Against the old driver on the same
  densities: within 1.4e-14 relative; `test_sgx_jk.py ManyDensities`. PySCF's tests: 1064 passed, the 7 known
  failures.
  - The contraction on C8H18, level 1: per-density loop 33 s; point-major integrals with an AXPY over the densities
    9.8 s; the sums by row shell 7.4 s; flat columns 5.2 s; -O3 2.7 s (GCC at -O2 kept the accumulators on the
    stack, every FMA through memory; the row kernels then run at 265 GFLOP/s).
  - Tried and dropped: the F and K products on runs of consecutive AOs instead of a gather (2-4x slower, every
    run's product reads all of F or G again).

| SGX-K and DF-J of the CPHF-like densities | exact J + K | DF-J | SGX-K level 0 | SGX-K level 1 |
|---|---|---|---|---|
| n-C8H18/def2-TZVP, 78 densities (from make_h1) | 8.4 s | 3.6 s | 4.9 s | 8.7 s |
| n-C12H26/def2-TZVP, 114 | 48.6 s | 13.7 s | 18.1 s | 34.4 s |
| n-C20H42/def2-TZVP, 186 (`bench/results/rijcosx/laptop_c20h42_sgx_many_dm.log`) | 473 s (the Hessian's) | 62.6 s | 101.1 s | 193.0 s |

  - n-C20H42, level 1: F = X D 35.4 s, G = A F 86.0 s, K = X^T w G 68.3 s. On C8H18 (the make_h1 densities)
    against exact: DF-J 1.7e-3 of max|J|, SGX-K level 0 1.5e-3, level 1 1.6e-4 of max|K|.
  - Exact J and K grow about as N^4.4 here, DF-J and SGX-K as N^3.4: no gain at C8H18, even at C12H26 (level 1).
- **Exact J against DF-J** (the user: "What is the timing difference between exact and DF-J for the hessians?";
  `sgx_many_dm.py --h1 --j-only`, the CPHF's first densities; `bench/results/rijcosx/laptop_exact_j_vs_dfj.log`):

| | exact J alone | DF-J (jfit) | DF-J (`aug_etb`) | exact J + K | exact K alone |
|---|---|---|---|---|---|
| n-C8H18/def2-TZVP, 78 densities | 4.5 s | 3.9 s | 7.9 s | 9.0 s | 6.6 s |
| n-C12H26/def2-TZVP, 114 | 19.4 s | 13.6 s | 27.7 s | 50.4 s | 31.7 s |
| n-C20H42/def2-TZVP, 186, max_memory 4000 MB | 172.6 s | 65.3 s | | 473 s (the Hessian's) | |
| the same, 12000 MB | 136.5 s | 70.8 s | | | |

  - The J engine holds 54 dms at 4000 MB, so n-C20H42's 186 take 4 passes over the integrals; one at 12000 MB, and at
    the two smaller sizes. A power law through C8 and C12 gave ~120 s for n-C20H42. At 12000 MB the ratio to DF-J is
    the expected one (1.93x; that run's SCF and make_h1 were 10-12% slower than the 4000 MB run's), at 4000 MB 2.64x.
  - On these densities DF-J (jfit) is within 1.7e-3 of max|J|, `aug_etb` 1.6e-4.
  - DF-J with exact K saves little (C12H26: 13.6 + 31.7 s against 50.4 s; the whole propane Hessian 19.2 s against
    19.5 s): K is where the time goes.
  - Over the Hessian (its J + K is 4.9 full responses), exact J costs about 530 s more than DF-J at 4000 MB (6% of
    the 8208 s) and 320 s at 12000 MB (4%).
- **Where that leaves the response** (n-C20H42/def2-TZVP wB97M-V, a response of 186 densities): exact J + K 473 s
  and long-range K 245 s; DF-J + SGX-K level 1 63 + 193 s and a long-range SGX-K of about as much (less with F
  shared), so the J/K 1.6-1.9x faster, level 0 2.5-2.9x. With direct J at 4000 MB: 173 + 193 + 193 s at level 1
  (1.3x against 718 s), 173 + 101 + 101 s at level 0 (1.9x); the long-range SGX-K is assumed equal to the full-range
  one, not measured. The XC (151 s) and VV10 (243 s) responses stay: a CPHF iteration from about 1110 s to 650-950 s.
- **Left:** the opt-in response in the Hessian, with the converged CPHF; the F and K products (half of SGX-K at
  C20H42: dense over the block's AOs times all AOs; F shared between the full- and long-range K); AVX-512 row
  kernels. For the J of the response the user, before the measurements above: "Let's do a measurement first, but
  assume it is in line with your estimate I think the direct J is a good call". `aug_etb` is no faster than direct J
  at these sizes.

### The response in the Hessian, and a CPHF solver that stops on the residual (pyscf `perf` cd7fe5bec, local), 2026-11-08
The user: "Yes wire it in" (direct J + SGX-K, level 0 by default, level 1 selectable, with a converged CPHF).
- **What is there now.** `hobj = mf.Hessian(); hobj.sgx_response = True` (`hobj.sgx_response_level = 1` for level 1):
  the J and K of the CPHF response only are direct J (`SGX.get_jk` with `direct_j`, now with the J-only prescreen of
  `SCF.get_jk`) and SGX-K, from an RIJCOSX copy of the SCF object (`rhf._sgx_response_scf`). The SCF, the derivative
  integrals and the XC and VV10 responses stay exact. `hobj.cphf_residual_tol = 1e-4` takes the new solver with any
  response; `sgx_response` uses it with tol 1e-4 unless told otherwise. RHF and RKS only: UHF/UKS and density-fitted
  SCFs raise NotImplementedError. Nothing changes without these switches. Tests:
  `pyscf/hessian/test/test_sgx_response.py` (the solver against dense solves on a toy problem, the options, the
  NotImplementedError cases). `scripts/run_tests.sh`: 1072 passed (the 8 new ones among them), the 7 known failures.
- **Why a new solver.** The "converged CPHF" behind the accuracy tables above (normalized Krylov, tol 1e-12) runs until
  the space is nearly exhausted, ~4x the response work (propane ~900 vectors), more than the approximate response saves.
  With SGX-K the stock solver also misbehaves: its Krylov vectors shrink under SGX's absolute thresholds (propane, level
  0: 42 calls and 250 vectors; level 1: 23 calls, 232 vectors).
- **`cphf.solve_residual`** (`bench/diag/cphf_solver_variants.py`, the prototype with the choices not taken;
  `bench/results/rijcosx/laptop_cphf_solver_variants.log`). One trial space for all perturbations; each cycle adds the
  preconditioned residuals of the perturbations above tol, made orthonormal (two Gram-Schmidt passes, then pivoted QR);
  stops on the true residuals. Three choices the scan settled:
  - the projection in the plain dot on M = (e_a - e_i) + fvind (symmetric), not on the preconditioned operator as
    `lib.krylov`: smaller Hessian errors at the same cost, 3x at tol 3e-3 and 200x at 1e-5 (propane, tol 1e-4: 2.3e-8
    against 6.3e-7);
  - the last update of the virtual block from the response of the solution (free): water at tol 1e-4, 7.7e-9 with it,
    7.1e-6 without;
  - starting from the uncoupled solution in one call (starting from the occupied block alone, which costs one call
    more, is no better).
  The Hessian's error goes about as the square of the residual.

| propane/def2-SVP wB97M-V, 33 perturbations; errors against tol 1e-10 with the same response | response calls | vectors | max\|dH\| | max\|df\| cm-1 |
|---|---|---|---|---|
| stock, exact response | 7 | 196 | 6.9e-7 | 0.0022 |
| stock, direct J + SGX-K level 0 / level 1 | 42 / 23 | 250 / 232 | 1.5e-5 / 2.0e-5 | 0.014 / 0.031 |
| `solve_residual`, tol 3e-3 | 3 | 87 | 1.6e-5 | 0.38 |
| tol 1e-3 | 4 | 97 | 4.5e-6 | 0.017 |
| tol 3e-4 | 4 | 120 | 9.5e-8 | 0.0020 |
| tol 1e-4 | 5 | 130 | 2.3e-8 | 0.0001 |
| tol 1e-5 | 6 | 160 | 6.6e-10 | 0.0000 |

  - The `solve_residual` rows are the same to the digits shown with the exact response and SGX-K on levels 0 and 1, so the
    solver's error does not depend on the approximation. Water/def2-SVP wB97M-V: stock 7 calls, 47 vectors, 2.8e-6;
    tol 1e-4 5 calls, 34 vectors, 7.7e-9.
  - Against an independent solve (normalized Krylov, tol 1e-12; water/def2-SVP): `solve_residual` tol 1e-9 is within
    8.4e-13 (B3LYP) and 4.4e-16 (RHF); the stock solver 7.5e-6 and 3.2e-9; tol 1e-4 5.6e-8 and 2.5e-8.
- **Through the API, n-C5H12/def2-SVP wB97M-V** (nao 130, 51 perturbations; `bench/diag/hess_sgx_response.py`,
  `bench/results/rijcosx/laptop_c5h12_sgx_response.log`; against `cphf_residual_tol` 1e-8 with the exact response):

| | CPHF | response calls | vectors | max\|dH\| | max\|df\| (mean) cm-1 |
|---|---|---|---|---|---|
| stock, exact response | 39.0 s | 7 | 302 | 3.0e-7 | 0.003 (0.000) |
| `solve_residual` 1e-4, exact response | 27.0 s | 5 | 207 | 2.7e-8 | 0.000 (0.000) |
| `solve_residual` 1e-4, direct J + SGX-K level 0 | 30.4 s | 5 | 207 | 2.7e-5 | 0.155 (0.038) |
| `solve_residual` 1e-4, direct J + SGX-K level 1 | 33.6 s | 5 | 207 | 1.3e-5 | 0.031 (0.007) |

  - At this size SGX-K gains nothing (as expected from the N^4.4 against N^3.4 above); the new solver alone is 31% off
    the CPHF.
  - The largest frequency error of level 0 grows with size: water 0.03, propane 0.11, n-C5H12 0.155 cm-1. Level 1: 0.00,
    0.03, 0.03.
- **Projected for n-C20H42/def2-TZVP wB97M-V (before the measurement below, which came out higher)**, from the stock Hessian's CPHF of 6367 s (J/K 3524, VV10
  1703, XC 1060, rest 80), n-C5H12's 207/302 of the vectors, and J/K per response of 718 s exact, ~375 s (level 0),
  ~560 s (level 1), the long-range SGX-K assumed equal to the full-range one: exact response with the new solver ~4390 s
  (24% off the 8208 s Hessian), level 1 ~3860 s (31%), level 0 ~3230 s (38%).
- **Measured, n-C20H42/def2-TZVP wB97M-V** (nao 872, 186 perturbations, VV10 grid level 1, 10 threads, max_memory
  4000 MB, laptop on balanced; `bench/diag/hess_mem.py --residual-tol 1e-4 [--sgx-level 0] --save`,
  `bench/results/hessian/laptop_c20h42_tzvp_wb97mv_hessian_{residual,sgx0}.log`; the two new runs one after the other on
  2026-11-08 from a snapshot of cd7fe5bec. The stock column is the earlier run on 21e80c7e6, before the Hessian's memory
  commits):

| | stock solver, exact response (21e80c7e6) | `solve_residual` 1e-4, exact response | `solve_residual` 1e-4, direct J + SGX-K level 0 |
|---|---|---|---|
| response calls | 7 | 5 | 5 |
| J/K in the response | 3524 s | 3539 s | 1961 s |
| XC response | 1061 s | 912 s | 905 s |
| VV10 response | 1703 s | 1428 s | 1399 s |
| CPHF | 6367 s | 5896 s | 4283 s |
| Hessian | 8208 s | 8043 s | 6413 s |
| whole run | 8538 s | 8431 s | 6763 s |
| peak RSS (sampled) | 13.32 GB | 8.12 GB | 11.55 GB |

  - Level 0 against the exact response, same solver, same tree, same evening: J/K 45% less, CPHF 27% less, Hessian 20%
    less. XC and VV10 are now 54% of level 0's CPHF.
  - Level 0's error at this size, the two saved Hessians compared: max|dH| 8.1e-5; max|df| 0.518 cm-1, at a -18 cm-1
    mode (the geometry is not optimized: 9 imaginary modes in both); 0.175 cm-1 at most above 200 cm-1; mean|df| 0.067 and
    mean signed df -0.067, so the shifts are of one sign; ZPE -0.017 kcal/mol out of 368. The largest error over all
    modes went water 0.03, propane 0.11, n-C5H12 0.155, n-C20H42 0.518, the last from a soft mode (df ~ dlambda/2f).
  - **The new solver saves little at this size with the exact response**: CPHF -7%, Hessian -2%. The Hessian's -2% is
    inside the noise (the SCF, identical work, took 351 s and 388 s in the two runs). All of it is in XC + VV10 (2340 s
    against 2764 s, fewer vectors); J/K shows no saving. The stock solver's J/K per response falls, 717, 670, 634, 590, 533,
    293, 88 s, while over the first five responses its XC (182-185 s) and VV10 (291-295 s) stay flat: the same number of
    vectors, of smaller and smaller norm, most likely screened harder (not isolated). `solve_residual` orthonormalizes its
    trial vectors and its J/K does not fall: 736, 788, 793, 792, 431 s. The tol-1e-4 solver's accuracy is not measured at
    this size (no tight reference; n-C5H12: 2.7e-8 against the stock solver's 3.0e-7).
  - Against the projection: CPHF 5896 s against ~4390 s (exact), 4283 s against ~3230 s (level 0). The projection took
    n-C5H12's 207/302 of the vectors, which implied ~3.4 full-size responses; going by the timings the run took 4 at
    full size and one at about half. And J/K per full response came out at 420-438 s for level 0 (direct J + full-range
    SGX-K 307-322 s, long-range SGX-K 109-118 s; projected ~375 s) and 736-793 s for the exact response (projected 718 s).
  - The phases the solver does not touch were slower than in the stock run (SCF 351-388 s against 330, partial_hess_elec
    885-908 s against 784, make_h1 1239-1244 s against 1057). The memory commits and the machine's state cannot be
    told apart here, so the comparison with the stock column is not like-for-like; the other two columns are.
  - Memory: level 0's peak is 3.4 GB above the exact response's, so that much is SGX-K's own, on top of the direct path's
    8.12 GB (which is itself twice max_memory). The peak comes in the J/K of the response in both.
- **Left:** whether `solve_residual` should be the Hessian's default solver (it changes results by what the stock solver
  leaves unconverged, and at this size it saves only ~7% of the CPHF); SGX-K's and the direct path's peak memory; UHF/UKS.

### Trial vectors at their size in the residuals (pyscf `perf` 155a52ac0, local), 2026-11-08
The user: "Sure try that", on recovering the J/K screening the normalized trial vectors of `solve_residual` give up.
- `cphf.solve_residual(..., scale_trials=True)` gives fvind each trial vector multiplied by its size in the residuals (the
  pivoted QR's diagonal, not below 1e-6) and divides the response by that size. fvind is linear, so only what the density
  screening of the integrals can skip changes. Off by default in the solver. The user: "Sounds good!" to wiring it in: with
  `cphf_residual_tol` the Hessian uses it for direct SCF's J/K (pyscf `perf` b5085f0fa), not for `sgx_response` (SGX's absolute
  thresholds are why the vectors are normalized), a density-fitted or SGX SCF, or a given `fx`.
- n-C8H18/def2-TZVP RHF, where J/K is the whole response (nao 356, 78 perturbations; `bench/diag/hess_sgx_response.py --n 8
  --basis def2-tzvp --xc hf --levels '' --ref-tol 1e-5`, `bench/results/rijcosx/laptop_c8h18_tzvp_rhf_scale_trials.log`;
  errors against `cphf_residual_tol` 1e-5, unscaled):

| | J/K per response (s) | J/K | CPHF | vectors | max\|dH\| |
|---|---|---|---|---|---|
| stock | 8.9, 8.7, 8.6, 8.4, 8.2, 8.0, 3.8 | 54.5 s | 56.5 s | 477 | 3.6e-9 |
| `solve_residual` 1e-4 | 9.4, 8.9, 8.9, 8.9, 7.3 | 43.4 s | 44.4 s | 357 | 4.95e-9 |
| `solve_residual` 1e-4, `scale_trials` | 8.9, 8.7, 8.6, 8.5, 6.8 | 41.5 s | 42.4 s | 357 | 4.95e-9 |

  - The mechanism holds: the scaled vectors have the stock solver's norms (largest 8.4e-2, 1.6e-2, 1.9e-3, 2.1e-4 against
    8.3e-2, 1.7e-2, 1.8e-3, 1.4e-4), and their J/K follows the stock solver's response by response, to 0.1 s over the first
    four. The Hessian's error is unchanged to the digits shown.
  - The gain here is 4% of the J/K, because at this size the stock solver's own J/K falls only 8% by its fifth response.
    At n-C20H42/def2-TZVP wB97M-V it falls 26%. Not measured there; if the scaled J/K follows the stock solver's again, the
    3539 s of the exact response become about 2980 s (CPHF about 5340 s against 5896 s). Measured below: 3083 s and 5411 s.

### The CPHF response by chunks, H1 on disk (pyscf `perf` 78143659c, b1aff30b5, local), 2026-11-09
The user: "Sounds good!", to holding the n-C20H42 rerun until the memory work was done, so that one run measures both this and
the scaled trial vectors.
- `vind_mo(dm1, x)` in `_gen_rhf_response` (singlet RKS with MO coefficients; the Hessian's `gen_vind`) returns the response in
  the MO basis, the dms made from the factors for `dm1=None`. The AO dms and their J, K and VV10 responses exist for a chunk at a
  time and go to the MO basis before the next chunk. The J/K call with J has its own chunks, the K-only calls and VV10 the larger
  ones of the K-only batches (`_cphf_chunk`), so that no J/K call makes more passes over the integrals. Not for density-fitted
  or SGX J/K (SGX-K would repeat its integrals per chunk), not for UHF/UKS.
- `hess_elec` keeps H1 in a temporary file when it and the CPHF would not fit under `max_memory` (`_h1ao_out_of_core`), 1.13 GB here.
- The cost of chunking, n-C6H14/def2-TZVP wB97M-V with the batches patched to n-C20H42's ratio (13 dms for J+K, 60
  perturbations; `bench/diag/cphf_chunks.py`, `bench/results/hessian/laptop_c6h14_tzvp_wb97mv_cphf_chunks.log`): CPHF 111.3,
  123.8 s whole against 120.3, 132.0 s by chunks (+7-8%), nearly all in VV10, whose pair kernel runs once per chunk. A first design
  with one chunk size for everything cost +20-30% (long-range K in 5 passes instead of 3). max|d mo1| 8.9e-7, the CPHF's part of
  the Hessian differs by 1.7e-11.
- n-C20H42/def2-TZVP wB97M-V (`hess_mem.py --n 20 --basis def2-tzvp --xc wb97m-v --nlc-level 1 --residual-tol 1e-4`, 4000 MB, 10
  threads, balanced; `bench/results/hessian/laptop_c20h42_tzvp_wb97mv_hessian_chunks.log`, snapshot of 78143659c):

| | exact response, `solve_residual` (cd7fe5bec) | + scaled trial vectors, chunks, H1 on disk (78143659c) |
|---|---|---|
| responses | 5 | 5 |
| J/K per response (s) | 736, 788, 793, 792, 431 | 821, 693, 656, 606, 306 |
| J/K | 3538.6 s | 3082.8 s (-13%) |
| XC | 911.9 s | 906.6 s |
| VV10 | 1428.0 s | 1398.1 s |
| CPHF | 5896.2 s | 5411.3 s (-8%) |
| Hessian | 8043.4 s | 7621.6 s (-5%) |
| whole run | 8431 s | 8000 s (-5%) |
| peak RSS, sampled | 8.12 GB | 6.15 GB (-24%) |
| SCF / partial / make_h1 | 387.9 / 907.9 / 1239.0 s | 378.2 / 943.8 / 1265.8 s |

  - The same Hessian: max|dH| 2.6e-12 against the unscaled, whole-response run, frequencies equal to 1e-3 cm-1. Scaling leaves the
    subspaces as they were, only the screening of the integrals sees it.
  - From the second response on, the scaled vectors take 12-24% off (693, 656, 606 against 788, 793, 792 s; 306 against 431 s); the
    stock solver's own responses were 670, 634, 590 s there.
  - The peak is short of the 5.3 GB I expected. It is a VV10 response in the fourth cycle: RSS 4.00 GB before it, +2.15 GB within
    it. The largest J/K is 5.34 GB, the rest at most 4.12 GB (make_h1). (The log's `ru_maxrss` "6.01 GB" is KiB / 1e6, the same 6.15 GB.)
- Two defects in 78143659c, read off this log, fixed in b1aff30b5 (+ a test each, failing on 78143659c; measured at n-C20H42 later, with the VV10 response from the factors, under "The CPHF's VV10 response from the factors": J/K 2959 s in 5 + 3 passes):
  1. The chunk was sized before its own dms were in RSS, and from the memory left instead of in batches of the J/K call. At
     the first response's 1.72 GB: chunks of 46 and 93 dms, while the call took 41 and 82 at a time, so 9 + 4 passes over the integrals
     ([41, 5] x 4 + [2]; [82, 11] x 2) instead of 5 + 3, the small ones without the GEMM path. J/K 821 s against 736 s unscaled. Worth
     about 100 s of the 5411 s, which would also put the J/K at the projected 2980 s.
  2. The loop variable of the reduction to the MO basis was a view of the chunk's J/K and kept it alive through the next
     chunk: 0.28 GB in the J+K chunks, 0.5 GB in the K-only chunks, at the peak too (expected peak about 5.65 GB).
- Left: VV10's 2.15 GB inside a chunk (the K array is its output array, so VV10 needs no other), +0.19 GB per response for the subspace,
  SGX-K's own peak at level 0 (11.55 GB; `_get_k_only_many` evaluates the integrals once per grid block for all dms, so chunking would repeat them).

### SGX-K's memory: the K of the CPHF's densities from their factors (pyscf `perf` 5a5a82aff, local), 2026-11-09
The user: "Let's work on the SGX-K".
- **Where level 0's peak came from.** RSS against time of one `get_k_only` of 114 CPHF-like densities (n-C12H26/def2-TZVP, level 0,
  blocks of 224 points as at n-C20H42, which runs above max_memory): one *stack* is nset nao^2 doubles, 1.13 GB at n-C20H42. +2.5
  to +4.4 stacks through the loop (`dmT`, `vkT`, the block's F, G and integrals) and +5.2 at the very end (`dmT` still alive, `vkT`, the
  overlap-fit einsum's temporaries, the symmetrization's two copies). With `vj` made before it that is +6.2 stacks, about 7 GB:
  the +6.87 GB of the Hessian's first J/K at n-C20H42. Chunking the densities would repeat the integrals, which are once per
  batch of points for all of them.
- **Change.** The CPHF's densities are a[x] O^T + O a[x]^T (a = C x, O = mocc) and the response needs only C^T K O. `SGX.get_k_mo`
  (`sgx_jk._get_k_only_many(..., factors=(a, mocc, mo_coeff))`, the same loop over blocks):
  F[g,j,x] = (X P a_x)[g,m] O[j,m] + (X P O)[g,m] a_x[j,m], and C^T K O = .5 (c1^T K' O + (o1^T K' C)^T) from K' contracted on the
  grid with O on either side (c1, o1 = P C, P O under the symmetric overlap fit, else C, O). None of the whole-stack arrays exist: per block
  F and G, and four arrays of nset nao nocc (105 MB each at n-C20H42). The integrals stay once per batch and the screening
  sees the same F. The matrix products take about 3 nocc/nao of the flops. `_gen_rhf_response.vind_mo` takes this path for an SGX
  object with hermi=1 (`k_mo_from_factors`, falling back to the J and K of the dms where `get_k_mo` returns None: fewer than 8 densities,
  another screening, `optk=False`), and SGX's direct J goes by chunks as direct SCF's. The VV10 and XC parts are as before.
  In the path from the dms, `dmT` is released before the end and K symmetrized in place.
- **Timings and peak** (`bench/diag/sgx_k_factors.py`, `bench/results/rijcosx/laptop_sgx_k_factors.log`, 10 threads, two repeats where two
  numbers are given):

| one K of 114 densities, n-C12H26/def2-TZVP, level 0 (26016 points) | wall | CPU | F = X D | G = A F | K = X^T w G | peak above the RSS before |
|---|---|---|---|---|---|---|
| from the dms, blocks of 224 | 24.1, 22.9 s | 193, 184 s | 5.6, 4.7 | 9.4, 9.1 | 8.6, 8.6 | +1.23 GB (+4.84 stacks) |
| from the factors, blocks of 224 | 13.5, 13.5 s | 125 s | 1.9 | 8.9, 9.1 | 2.3, 2.4 | +0.44 GB (+1.75 stacks) |
| from the dms, blocks by the memory left | 17.3 s | 149 s | 4.6 | 8.2 | 4.0 | +3.24 GB |
| from the factors, blocks by the memory left | 11.9 s | 108 s | 1.9 | 7.9 | 1.9 | +2.73 GB |

  - max|dK| between the two 1.6e-14 (max|K| 0.215); `test_sgx_jk.py test_get_k_mo` within 1e-12 relative with the symmetric overlap fit
    on and off, the pair screening on and off, full, long- and short-range K. `test_sgx_response.py test_sgx_response_k_from_factors`:
    the Hessian within 1e-10 of the path through the dms (B3LYP, wB97M-V, LRC-wPBE, HSE06), the path checked as taken.
  - With memory to spare the blocks grow to fill it (`get_loop_data`), so the peak of the two there says nothing about this change.
  - n-C5H12/def2-SVP, level 1 (22064 points, nocc/nao 0.16): 0.70, 0.76 s from the factors against 0.77 s; no gain, no loss.
- The per-point products first went through `numpy.matmul`: numpy's own OpenBLAS (not the one PySCF links) left its threads spinning into
  the OpenMP kernel after it, G = A F 25% slower (11.3 s against 9 s) and CPU 305 s against 180 s. A Python loop of `lib.dot` fixed that
  (15.3 s) and was then overhead at small sizes (n-C5H12: 1.35 s against 0.75 s). `SGXdot_points` in `nr_sgx_many.c` is one OpenMP
  loop of single-thread `dgemm`s: 13.5 s, and even at n-C5H12.
- **The n-C5H12/def2-SVP wB97M-V Hessian** (`hess_sgx_response.py`, 51 perturbations): the errors are those of the earlier
  log to every digit shown (level 0 max|dH| 2.71e-5, max|df| 0.155 cm-1; level 1 1.27e-5, 0.031). CPHF 30.3 s and 33.5 s on the code just before
  the last tidy-up, against 30.4 and 33.6 s before the change. The logged run of 5a5a82aff
  (`bench/results/rijcosx/laptop_c5h12_sgx_response_factors.log`) is 9% slower in every row, the unchanged exact-response rows too. PySCF's
  tests: 1083 passed, the 7 known failures.
- **Measured, n-C20H42/def2-TZVP wB97M-V, level 0** (`solve_residual` 1e-4, 4000 MB, 10 threads, balanced, H1 on real disk, a frozen snapshot of
  5a5a82aff; `bench/results/hessian/laptop_c20h42_tzvp_wb97mv_hessian_sgx0_factors.log`, against `..._hessian_sgx0.log` on cd7fe5bec):

| n-C20H42 level 0 | cd7fe5bec, K from AO stacks | 5a5a82aff, K from the factors |
|---|---|---|
| J and K of the response | 1961.2 s | 1543.4 s (direct J 922.6, SGX-K 620.8) |
| XC response | 905.4 s | 908.4 s |
| VV10 response | 1398.7 s | 1396.2 s |
| CPHF (solve_mo1) | 4283.2 s | 3863.6 s (-10%) |
| SCF, partial Hessian, make_h1 (not touched) | 350.8, 884.9, 1244.1 s | 349.1, 905.8, 1266.8 s |
| Hessian | 6412.5 s | 6036.7 s |
| whole run | 6763 s | 6386 s (-6%) |
| peak RSS, sampled | 11.55 GB | 5.48 GB (-53%) |

  - J and K per response (s): 420, 436, 438, 432, 235 before; 326, 345, 351, 336, 185 now. Within a full response the two SGX-Ks (full and long
    range) take 128-143 s, about 65-72 s each against 109-118 s for the long-range one before, and direct J 193-208 s, unchanged.
  - The Hessian is equal to the one from AO stacks: max|dH| 7.9e-13, rms 1.4e-14. Level 0's error against the exact response is therefore as before: max|dH| 8.1e-5,
    max|df| 0.518 cm-1 at a -18 cm-1 mode, at most 0.175 above 200 cm-1, mean|df| 0.067, ZPE -0.017 of 368 kcal/mol.
  - Peaks by phase: SGX-K 4.62 GB (from an RSS of 2.1-2.4 GB, the blocks grow to the cap), direct J 4.64, XC 3.71, VV10 response 5.48 (fourth response:
    RSS 3.18 before it, +2.30 GB inside). RSS at the start of a response grows by about 0.3 GB per CPHF cycle from the trial vectors, the responses and v1mo held in memory.
  - Against the estimates: CPHF 3864 s (about 3850), Hessian 6037 s (about 5950; the untouched phases were 44 s slower this time), peak 5.48 GB (5.2-5.7).
  - Level 0 is now smaller as well as faster than the exact response on 78143659c: 6386 s and 5.48 GB against 8000 s and 6.15 GB, CPHF 3864 s against 5411 s.
- **Left:** VV10's 2.15-2.30 GB inside a chunk is the peak on both paths; `G = A F` is what remains of SGX-K's time (9 of 13.5 s at n-C12H26), then the integrals and the contraction; UHF/UKS.

### The CPHF's VV10 response from the factors of its densities (pyscf `perf` 229192464, tag `perf-2026-11-09`), 2026-11-09
The next item after the push of 5a5a82aff: VV10's memory inside a chunk, which set the peak on both Hessian paths.
- **Where the peak came from** (`get_vnlc_resp1` at n-C20H42: 82 dms in a chunk, 207,424 points; one number per point and dm is U = 136 MB). In the RSS before the call: the chunk's dms, 0.5 GB. Inside it:
  `rho_t`, `nabla_rho_t` and the kernels (7 U around the pair kernel, 5 U after it), the full-grid `wv` of a batch of 32 dms (0.21 GB) and up to 0.48 GB of temporaries making it, the batch's `v` (0.2 GB),
  `vmat` (0.5 GB), and the partial sums of the fused kernels, 2 per thread of `n nao^2`, kept within half of max_memory (1 GB at the CPHF's floor of 2000 MB).
- **Change.** `get_vnlc_resp_mo` adds P^T v Q for the dms a[k] Q^T + Q a[k]^T from the factors, as the XC response does: rho and nabla rho by `_FusedXC.rho_lowrank`, the pair kernel `f_t` once per group
  of dms (7 ngrids per dm in 60% of max_memory, the groups evened out), the potentials by blocks of points into `v Q` by `dot_ao_mo`, in batches whose partial sums (now `n nao nocc`) stay within a quarter of max_memory. No AO
  matrix of the dms or of the response exists. `vind_mo` takes it where the fused kernels apply to the VV10 grids, otherwise VV10 stays with the K-only chunks. The chunks of the dms are then only for J and K, and in the SGX path only for J.
- **Timings and peak** (`bench/diag/vv10_resp_factors.py`, `bench/results/hessian/laptop_vv10_resp_factors.log`, 10 threads, 2000 MB, one process, two or three repeats):

| one VV10 response | wall | CPU | densities | pair kernel | potentials | peak above the RSS before |
|---|---|---|---|---|---|---|
| n-C12H26/def2-TZVP (528 AOs, 126,432 points, 114 dms), AO matrices by chunks of 50 (the ratio of n-C20H42's 82 of 186; 3 kernel calls) | 71.1, 71.0 s | 701 s | 8.0, 7.8 | 53.1, 53.2 | 9.3, 9.3 | +1.63, +1.61 GB |
| the same from the factors (1 kernel call) | 49.8, 49.8 s | 491 s | 2.9 | 43.3, 43.2 | 3.1 | +1.14, +1.13 GB |
| n-C5H12/def2-SVP (130 AOs, 55,568 points, 51 dms), AO matrices | 5.28, 5.26, 5.23 s | 51 s | 0.26 | 4.6 | 0.28 | +0.25 GB |
| the same from the factors | 5.06, 5.01, 4.99 s | 49 s | 0.11 | 4.6 | 0.16 | +0.23-0.26 GB |

  - max|dv| 7.2e-18 of max|v| 1.06e-4 at n-C12H26, 8.6e-19 at n-C5H12; `test_cphf_memory.py` `test_vnlc_from_factors` (groups and batches down to one dm, 1e-11 relative; water and the differences seen by hand 2e-19, CO 7e-19) and
    `test_vind_mo_vnlc_path` (the path taken once, the AO path within 1e-10). PySCF's tests: 1085 passed, 66 skipped, the 7 known failures; `test_vv10_hessian.py`'s 5 high-cost tests pass.
  - The n-C5H12/def2-SVP wB97M-V Hessian (`hess_sgx_response.py`, `bench/results/rijcosx/laptop_c5h12_sgx_response_vv10_factors.log`): the errors of every option equal those of the earlier logs to every digit shown (exact response 2.69e-8; level 0 2.71e-5, 0.155 cm-1; level 1 1.27e-5, 0.031 cm-1).
  - The pair kernel is now 87% of VV10's response at n-C12H26: one call's fixed part 5 s, 0.34 s per dm, scaling to about 13 s and 0.90 s at n-C20H42 (207,424 points).
- **Measured at n-C20H42/def2-TZVP wB97M-V, SGX-K level 0** (`bench/results/hessian/laptop_c20h42_tzvp_wb97mv_hessian_sgx0_vv10factors.log`; 10 threads, max_memory 4000 MB, snapshot of 229192464; 5 responses, 4 full and one of half the dms):

| phase | AO matrices by chunks (5a5a82aff) | from the factors (229192464) |
|---|---|---|
| VV10 of the response | 1396.2 s (14 calls; 133 + 134 + 42 per full response) | 1180.4 s (5 calls; 262 per full response) |
| J and K of the response (direct J + SGX-K) | 1543.4 s (922.6 + 620.8) | 1540.3 s (925.2 + 615.1) |
| XC of the response | 908.4 s | 905.3 s |
| CPHF | 3863.6 s | 3638.9 s |
| SCF / partial_hess_elec / make_h1 | 349.1 / 905.8 / 1266.8 s | 378.4 / 968.6 / 1291.4 s (see below) |
| Hessian | 6036.7 s | 5899.4 s |
| whole run | 6386 s | 6278 s |
| peak RSS (sampled) | 5.48 GB, in VV10 | 4.71 GB, in direct J (SGX-K 4.60, VV10 3.97, make_h1 4.02) |

  - The SCF and the first `_partial_hess_2e` overlapped short 2-thread tests of mine (the first `_partial_hess_2e` 320.8 s, the second 263.0 s), so the whole-run difference understates the change: the phases the change touches are the VV10 response (-216 s) and the CPHF (-225 s).
  - The estimates from the sizes were optimistic on time: 262 s per full response against about 230 s, 216 s off VV10 against about 350 s. On memory they held: 3.97 GB in VV10 against about 3.8, 4.71 GB for the run against about 4.6.
  - The Hessian against 5a5a82aff's: max|dH| 1.1e-12, rms 1.5e-14, the 180 frequencies equal to the 3 decimals printed. Against the exact Hessian: unchanged, max|dH| 8.1e-5, max|df| 0.518 cm-1 at -18 cm-1, mean|df| 0.067 cm-1, ZPE -0.017 of 368 kcal/mol.
- **Measured at n-C20H42, the exact response (direct J and K)** (`bench/results/hessian/laptop_c20h42_tzvp_wb97mv_hessian_exact_vv10factors.log`; same settings, the laptop idle; also the first measurement there of b1aff30b5's chunks):

| phase | 78143659c | 229192464 |
|---|---|---|
| VV10 of the response | 1398.1 s (13 calls) | 1173.3 s (5 calls) |
| J and K of the response | 3082.8 s | 2958.8 s |
| XC of the response | 906.6 s | 902.2 s |
| CPHF | 5411.3 s | 5049.8 s |
| SCF / partial_hess_elec / make_h1 | 378.2 / 943.8 / 1265.8 s | 384.6 / 931.3 / 1276.0 s |
| Hessian | 7621.6 s | 7257.6 s |
| whole run | 8000 s | 7642 s |
| peak RSS (sampled) | 6.15 GB, in VV10 | 5.02 GB, in the J/K of the K-only chunk (VV10 3.94, make_h1 4.11) |

  - The J/K calls are the 5 + 3 passes b1aff30b5 was for (first response 99, 97, 94, 94, 62 s and 106, 103, 45 s), 2959 s in all against the 2980 s projected.
  - The Hessian against the two earlier exact ones (78143659c, and the `--residual` run): max|dH| 5.1e-12 for both, rms 2.0e-13 and 1.8e-13, the 180 frequencies equal to the 3 decimals printed.
  - SGX-K level 0 against exact at the same commit: 6278 against 7642 s (the J and K of the response 1540 against 2959 s), peak 4.71 against 5.02 GB, for the error given above.
- **Left:** the pair kernel itself (`f_t`, at its dgemm rate); direct J's and SGX-K's 2.0 GB floors under max_memory; UHF/UKS.
- **Pushed, tagged `perf-2026-11-09`, pins moved (workspace c6f4111).** A fresh clone of that main on the laptop in a clean environment (`env -i`, Python 3.14.4 of /usr/bin; `bench/results/laptop_fresh_clone_2026-11-09.log`; node2 was
  running the user's ORCA jobs, so no AVX2-only build this time): `cpu_setup.sh --with-base` 21 min, water B3LYP +1.4e-14 Eh from the laptop, `kernels.py` 77 arrays agree; PySCF's tests 1085 passed, the 7 known failures; VV10's 5
  high-cost Hessian tests pass; a wB97M-V water Hessian through `scripts/pyscf-env.sh` equals the working tree's to all digits shown, the VV10 response from the factors in 7 of 7 calls. The clone was removed afterwards.
- **RIJCOSX in geometry optimizations, fixed (pyscf `perf` 2decf7302, tag and pin `perf-2026-11-09b`).** Found while testing a wB97M-V optimization script for the user: `mf.RIJCOSX()` with geomeTRIC, or any gradient
  scanner of SGX with `dfj`, died with a RecursionError. `sgx/grad/rhf.py`'s `get_jk` called `super(mf_grad.__class__, mf_grad).get_jk` (upstream's line, 54c2aa38c), and a scanner's class derives from the SGX gradient class, so that found the same `get_jk` again. Single gradients were
  fine, and the tests only covered energy scanners. Now `super(_GradientsMixin, mf_grad)`. `test_grad_scanner_dfj` (RHF, UHF, RKS, UKS, wB97X) fails with the RecursionError on the old code; the 7 tests of `sgx/grad/test` pass (2 threads, next to the n-C20H42 run;
  afterwards PySCF's full suite on 2decf7302: 1086 passed, 66 skipped, the 7 known failures). wB97M-V/def2-TZVP water from a distorted geometry with RIJCOSX and geomeTRIC (1.1.1, in a scratch directory; it is not in the venv or installed by `cpu_setup.sh`) converges, r(OH) within 5e-5 A of exact J/K.
  `examples/wb97mv_geomopt.py` as pushed (workspace 7f12de7), in a clean environment through `scripts/pyscf-env.sh` with geomeTRIC on PYTHONPATH, writing only the `.out` and `.xyz` its header names: 4 cycles, 2.6 s, E -76.4295961, r(OH) 0.96107 A, angle 105.07 degrees; with its RIJCOSX line on 4 cycles, 3.0 s, E -76.4297424, 0.96102 A, 105.08 degrees.

### Merged into `perf`, tagged perf-2026-11-07c, 2026-11-07
The user: "Yes let's merge it, this sounds very much like what I have been looking for within PySCF".
- **PySCF `perf` fast-forwarded to `rijcosx` 0e7843bfd** (with it the unpushed refactor commits c9bfd2ea5 and
  28d60a20e); qcint `perf` stays at e25a81f (the refactor's template). Both tagged perf-2026-11-07c; pins and README
  updated.
- **Checks on the merged tree (laptop):**
  - `kernels.py`: ALL PASS.
  - AddressSanitizer (`pyscf-rx` with `-fsanitize=address -fno-omit-frame-pointer -g`, `LD_PRELOAD` libasan,
    pytest `-s`): df_jk, sgx and sgx/grad tests 31 passed, `rij_engine_check.py` within 1.5e-13, no report.
  - `validate.py` full and hessian suites: all pass (21 + 21 cases), energies within 5.5e-12, gradients 1.5e-12,
    Hessians 6.4e-11; the tight SCFs' cycle counts scatter by 1-2 as before.
  - PySCF's tests (dft scf df grad hessian tdscf solvent sgx): 1061 passed, the same 7 known failures.
- **Pushed:** PySCF `perf` 43838f635..0e7843bfd and qcint `perf` cd07a5d..e25a81f with their tags; workspace main
  eba7254 (pins and README).
- **node2, a fresh clone of eba7254** (`bench/results/node2/node2_fresh_clone_2026-11-07c.log`):
  `cpu_setup.sh --with-base` 41 min; water B3LYP -2.8e-14 Eh from the laptop; `kernels.py` 77 arrays agree; PySCF's
  tests 1061 passed, the same 7 known failures; `rij_engine_check.py` within 1.6e-13 (AVX2); caffeine/def2-TZVP
  RIJCOSX 47.3 + 5.0 s, the energy of the earlier node2 run to the last digit, peak RSS 2.0 GB, no disk. The clone
  was removed afterwards.

## wB97M-V/def2-TZVPD: the review and what came of it, 2026-11-09
The user: "read through this work specifically focusing on the wB97M-V/def2-TZVPD energies gradients and hessians to see
if there is room for improvement in speed by rewriting the code or introducing more efficient approximations", then
"go through and implement the improvements and modifications you suggested". Their production settings: `grids.atom_grid
= (99,590)`, `nlcgrids.atom_grid = (50,194)`, ~1000 functions. Everything here is caffeine/def2-TZVPD (614 functions), the
laptop, 10 threads, max_memory 12000 MB, balanced power profile, single runs, unless said otherwise. Scripts:
`bench/diag/wb97mv/` (run with its `run.sh THREADS MAXMEM script.py ...`); logs: `bench/results/wb97mv-tzvpd/`.

### Where the time went (before the changes; `prof_scf_grad.py`, `hess_variants.py`)
| | exact | `mf.RIJCOSX()` |
|---|---|---|
| SCF | 451 s, 13 cycles = 15 Fock builds: J + K 185, long-range K 162, XC 66, VV10 37 | 194 s, -5.6e-4 Eh: XC 82, K 63, VV10 44, J 3 |
| gradient | 156 s: J + K 70, long-range K 68, XC 14, VV10 4 | 51 s: K 28, XC 16, VV10 4, J 3 |
| Hessian | 3176 s: second-derivative integrals 343 + 305 (long range), `make_h1` J/K 349, XC Fock derivative 270, VV10 Fock derivative 184, XC second derivative 105, VV10 second derivative 76; CPHF 1541 (6 calls: J + K 449, long-range K 329, XC 436, VV10 324) | no RIJCOSX Hessian |

- **Screening does little with diffuse functions** (`k_accuracy.py`): `direct_scf_tol` 1e-13 -> 1e-9 takes a J + K pass from
  18.2 to 14.3 s; the SCF's incremental builds go from 14 to 10 s. J alone 13.6 s, K alone 15.3 s, together 18.2 s. The cost
  of an exact SCF is the number of its Fock builds.
- **RIJCOSX's error is the J-fitting basis** (`k_accuracy.py`, `rij_aux.py`): SGX-K of wB97M-V (0.15 K + 0.85 K_LR) is off by
  -1.2e-5 Eh on level 1, +5.5e-7 on level 2, -1.1e-7 on level 3; RI-J by -5.6e-4 (def2-universal-jfit, 796 functions, 0.19 s
  a build), -2.8e-4 (jkfit), -3.1e-5 (aug-cc-pVQZ-jkfit), -1.0e-5 (`df.aug_etb`, 3142 functions, 0.45 s), against 13.9 s for
  the exact J.
- **Grids** (`xc_grids.py`, fixed density, against (150,974) unpruned): XC level 3 +6.6e-6 Eh, level 4 +3.9e-7 (554k points),
  (99,590) +8.4e-7 (767k); VV10 level 0 -6.6e-5, level 1 -9.2e-7 (97k points), (50,194) +2.6e-6 (157k).
- **The analytical Hessian is less converged in its XC grid than in any approximation below** (`hess_gridconv.py`,
  consistent SCF + Hessian per grid; the CPU code has no weight derivatives): water dimer, (99,590) against (150,974): 0.58
  cm^-1; H2PO4-, (99,590) against (150,590), (200,590), (250,590): 2.14 cm^-1 (mean 0.77), the three agreeing to 0.002:
  phosphorus needs 150 radial points. Levels 4 and 5 are 2-3 cm^-1 off for H2PO4- (their phosphorus grids), and `nlcgrids`
  level 1, as good as (50,194) for energies, moves the Hessian's VV10 derivative terms by 0.5-0.6 cm^-1.

### Approximations of the CPHF response, measured (`hess_variants.py`)
Optimized geometries (`opt.py`; the glycine structure is a saddle point, one imaginary mode), XC (99,590), VV10 (50,194),
reference: exact response, `cphf_residual_tol` 1e-7. Largest change of a harmonic frequency, cm^-1:

| response | water dimer | H2PO4- | glycine |
|---|---|---|---|
| stock Krylov solver, exact response | 0.048 | 0.003 | 0.027 |
| XC kernel on `second_grids` level 1 / SG-1 / 2 / 3 | 0.39 / 0.16 / 0.018 / 0.031 | 0.23 / 0.04 / 0.012 / 0.004 | 0.11 / 0.06 / 0.007 / 0.004 |
| VV10 kernel on level 0 / 1 / SG-1 (now `second_nlcgrids`) | 0.062 / 0.009 / 0.005 | 0.071 / 0.000 / 0.001 | 0.013 / 0.002 / 0.002 |
| no VV10 in the response (`with_nlc=False`) | 2.66 | 2.16 | 1.68 |
| `sgx_response` level 0 / 1 (direct J) | 0.12 / 0.007 | 0.41 / 0.027 | 1.18 / 0.022 |
| exact J + K, only the long-range K from SGX, level 0 / 1 | 0.13 / 0.008 | 0.27 / 0.015 | 0.95 / 0.015 |
| `sgx_response` level 1 with RI-J: `aug_etb` / jkfit / jfit | 0.11 / 0.54 / 4.0 | 0.11 / 0.36 / 2.1 | 0.05 / 0.37 / 2.3 |
| `second_grids` 2 + VV10 level 0 + `sgx_response` level 1 | 0.045 | 0.099 | 0.023 |

- The VV10 response cannot be dropped; on a level-0 grid it costs 1/54 of the pairs for 0.07 cm^-1.
- SGX level 0, the default of `sgx_response` until now, is too coarse for def2-TZVPD (0.03-0.5 cm^-1 with def2-SVP/TZVP
  before). The SCF's J-fitting bases cannot describe the response densities of the nuclei; the even-tempered basis can.
- Caffeine, the last row: CPHF 662 s against 1541 s, 0.068 cm^-1 (direct J 244, SGX-K 138 + 138, XC 127, VV10 13).

### Changes (pyscf `perf` 85c9151a7..7bb8d8cad, qcint `perf` 3474509; pushed on 2026-11-10 in the tags perf-2026-11-10)
1. **`init_guess='pre_scf'`** (85c9151a7): its coarse grids when `atom_grid` is set (it lowered `grids.level`, which
   `atom_grid` overrides: the pre-SCF ran on all 767,472 points); `pre_scf_fit` 'auto' / 'df' / 'rijcosx'.
2. **`mf.set_second_nlcgrids(level)`** (cb81adcc2): the VV10 part of the response functions on a grid of its own, as
   `second_grids` for the XC kernel. `Hessian.sgx_response_level` is 1 by default.
3. **RIJCOSX's energy on the larger grid from K alone** (098d74362): no XC, VV10 and J again (7.6 of 17.8 s here).
4. **The XC and VV10 terms of the gradient contracted with the density on the grid** (d887583fa,
   `VXCfused_dot_terms_q`, `grad.rks.XC_DM`): 14.5 -> 4.9 s (VV10 3.6 -> 2.6 s); n-C20H42/def2-TZVP r2SCAN 7.2 -> 2.9 s; equal
   to 5e-15. RKS only (direct, density-fitted, RIJCOSX); UKS keeps the matrices.
5. **The J-engine for many densities in one pass** (3ba8d841d, `RIJdrv_many`): 72 densities, jfit 10.5 -> 1.4 s, `aug_etb`
   29.5 -> 3.4 s (exact direct J 42.9 s); n-C20H42/def2-TZVP, 186 densities, jfit 76.5 -> 10.7 s. `Hessian.sgx_response_auxbasis`
   (5cd5c5eac; default None = direct J) takes RI-J in the response: 'aug_etb' for 0.05-0.11 cm^-1.
6. **`mf.two_level = True`** (8c66bbd4f, `scf/two_level.py`): the SCF iterates on F = h + V[D_ref] + (V_cheap[D] -
   V_cheap[D_ref]), the cheap model being RI-J(`aug_etb`) + SGX-K on XC level 2 and VV10 level 1; each reference density
   costs one Fock build of the model, which gives its energy and orbital gradient there. Caffeine: **178.7 s against 451 s,
   2 Fock builds, the plain SCF's energy to 1.3e-10 Eh**. Ten small models (RHF, UHF, RKS, UKS, ROKS, density-fitted, PCM,
   RIJCOSX) within 5e-11 Eh with 2 builds. A custom loop must leave out the overlap's eigenvectors below 1e-6 as
   `SCF.kernel` does (`check_linear_dependency`; 2 of 614 here, 1.6e-5 Eh): the first prototype did not.
7. **The exchange of a range-separated hybrid in one SGX pass** (qcint 3474509, pyscf d3d1b5fa0): `int1e_grids` with the
   operator c_full/r + c_lr erf(omega r)/r (`PTR_RANGE_COEFF_FULL`/`LR`, env slots 13 and 14; the roots of the two operators
   together). In the SCF, the gradients, the energy on the larger grid and the response from the factors. Against the two
   passes: SCFs within 1.6e-10 Eh in the same cycles, gradients 2e-9, Hessians 1e-10. The K of 72 response densities 38.9 ->
   20.6 s; one density 3.26 -> 2.93 s on level 1 and 8.70 -> 7.26 s on level 2: with twice the roots a single-density build
   stays near two passes of integrals. Needs the new qcint (`sgx_jk.mixed_range_supported()` checks; otherwise the two
   passes). `install/qcint-pgo` is the new profile-guided build; the old one is `install/qcint-pgo-e25a81f`.
8. **H1's XC and VV10 kernel potentials as products with the occupied orbitals** (7bb8d8cad, `rks._make_h1_split`,
   `rks.H1_OCC`): `hess_elec` uses H1 only as H1 mocc. Hessians equal to 1e-14 (LDA, GGA, meta-GGA, VV10, PCM).

### After the changes
| | before | now |
|---|---|---|
| exact SCF | 451 s | 178.7 s with `two_level`, E within 1.3e-10 Eh |
| RIJCOSX SCF, production grids | 194 s, -5.6e-4 Eh (jfit) | 176 s, -9.7e-6 Eh (`aug_etb`); 157 s with `two_level` (2 builds on the production grids, 4e-11 Eh from the plain one) |
| RIJCOSX gradient | 50.7 s, max error 1.1e-4 Eh/Bohr | 42.9 s, 4.5e-5 (`aug_etb`) |
| XC term of the gradient | 14.5 s | 4.9 s |
| Hessian | 3176 s exact | **1867 s**, 0.068 cm^-1 (mean 0.009), max 2.3e-5 in a Hessian element: `second_grids` 2, `second_nlcgrids` 0, `sgx_response` (level 1, direct J). Second-derivative terms 771 s, H1 598 s (XC 92 from 270, VV10 167 from 184, J/K 339), CPHF 498 s from 1541; peak RSS 11 GB |

- The exact gradient ran in 160 s (156 s before): 88% of it is the two passes over the derivative integrals, and the 10 s
  less of XC are inside the run-to-run drift.
- PySCF's tests on the final state (dft scf df grad hessian tdscf solvent sgx): 1095 passed, the 7 known failures;
  `kernels.py` ALL PASS with the new qcint build.
- A test of mine asked for every AO pair of caffeine on 1503 points with three derivative components (tens of GB) and
  took the session down. `bench/diag/wb97mv/run.sh` caps the address space (`VMEM_KB`), and `guard.sh` kills a run above
  a resident size: PySCF's direct J/K reserves 3.2 GB of address space per thread whatever the molecule (`nr_direct.c`, 400e6 doubles; untouched pages cost nothing), so with 10 threads the cap must be lifted (`VMEM_KB=unlimited`) and the guard used: under an 18 GB cap even the water example fails in `CVHFallocate_JKArray`.

### Not done, and what was ruled out
- **One n-point Rys rule for the mixed-range kernel** exists and is computable in double precision (`mixed_roots.py`:
  Lanczos compression of the 2n-point rule, moments to 1e-14 for n <= 9). It would make the single-density SGX-K one pass
  of integrals instead of nearly two, and with J from RI every exact two-electron step one pass. Not built.
- The derivative integrals are now the wall of the Hessian (about 1000 s of the 1867 here) and of the exact gradient.
- UKS: the gradient's XC term, `two_level` beyond the energies checked, `sgx_response`.
- Ruled out: J and K in separate quartet passes; looser thresholds (1e-11: -11%, 3e-10 Eh); the exact full-range K with
  SGX for the long-range part only (no better than SGX for both); `nlcgrids` level 1 or XC level 4 for Hessians.

## SMD Hessians, UKS and the rest of the wB97M-V list, 2026-11-10
The user, on the "not done" list of the section above: "Could you work on that isn't done yet". The laptop, 10 threads,
balanced profile, single runs. pyscf `perf` ad53ed420..9acee0ae5 (pushed in tag perf-2026-11-10, below); scripts `bench/diag/wb97mv/`, logs
`bench/results/wb97mv-tzvpd/`.

### The solvent terms of the SMD/PCM Hessian (ad53ed420; `smd_hess_prof.py`)
Never profiled before. They were the largest cost of an SMD Hessian, and its memory:

| solvent Hessian + solvent part of H1 | before | now |
|---|---|---|
| glycine/def2-TZVPD (10 atoms, 236 AOs, 2725 surface points) | 117 + 25 s, 6 GB | 5.8 + 0.5 s, 1 GB |
| caffeine/def2-TZVPD (24 atoms, 614 AOs, 5525 points) | killed above 16 GB in the first term (would be hours) | 26.4 + 5.7 s, 9 GB with the SCF |
| caffeine, the solvent term of the gradient | 45.0 s, 10 GB peak | 6.5 s |

Equal to 1e-11 (glycine, H2PO4-; C-PCM, IEF-PCM, SMD), caffeine's gradient to 1.1e-11; `pyscf/solvent` tests as before.
- **3 natm passes over all AO pairs x surface charges, twice.** `analytical_hess_qv` called `grad_qv` once per nuclear
  coordinate (104 of glycine's 117 s) and `analytical_grad_vmat` built the potential of each charge derivative with its
  own pass. `grad_nuc` and `grad_qv` are linear in the charges: products with what `get_dvgrids` has. The potentials of
  all charge derivatives: one pass (`_int1e_grids_dot` with many sets of charges). `get_dqsym_dx` was computed 4 times;
  kept per density now (`_hess_intermediate`).
- **Blocks of derivative integrals the size of `max_memory`**, and per-atom calls with no block at all (9 x nao^2 x 302
  points = 8 GB for caffeine). Now through `int1e_grids_ip/ipip/ipvip` in the batched SGX driver
  (`pcm._int1e_grids_deriv`, the new operator `SGXnrs1_ijg_ji_gi`), contracted as they are made; the derivatives of a
  charge's position from translational invariance, (ij|dg) = -(di j|g) - (i dj|g) and its second-order forms, so two
  passes of second derivatives instead of four.
- **[3,3,n,n] and [n,n,3] surface arrays** (the derivatives of S and D; by their sizes about 17 GB of temporaries at 10,000 points, in
  the gradient as well): contracted by blocks of rows over the threads (`_d2_contract`, `_LazyD1`, `_d1_antisym`); d2A and
  d2Sii one atom's points at a time.
- **`numpy.dot` of a 3-index array with a matrix is a loop of dot products**, and `numpy.linalg.solve(K, ...)` factorized
  K at every call: single gemm calls, and the factorization the SCF keeps (caffeine: 16 -> 6 s in `get_dqsym_dx`).
- What is left of caffeine's 32 s (`smd_caf_final2.log`): the q.V term 13.1 s (the two second-derivative passes are most
  of it), the solver term 7.6 s, the nuclear term 5.7 s, the potentials of the charge derivatives in H1 5.7 s. The
  solvent's response in the CPHF: 4.4 s for 72 densities per call (both after 47f668552, below; 10.6 and 9.1 s before).

### SMD end to end (`smd_hess_e2e.py`, `smd_hess_variants.py`)
H2PO4-/def2-TZVPD wB97M-V in SMD water (gas-phase geometry: two imaginary modes), XC (99,590) with 150 radial points on
P, VV10 (50,194); against the exact response, CPHF residual 1e-7:

| response | Hessian time | max abs(df), cm^-1 | real modes above 300 cm^-1 |
|---|---|---|---|
| exact, residual 1e-4 | 109 s | 0.001 | 0.000 |
| `second_grids` 2 | 93 s | 0.016 | 0.012 |
| `second_nlcgrids` 0 / 1 | 121 / 129 s | 0.175 / 0.001 | 0.008 / 0.000 |
| `sgx_response` level 1 / 2 | 113 / 122 s | 0.066 / 0.002 | 0.005 / 0.000 |
| `second_grids` 2 + `second_nlcgrids` 0 + `sgx_response` 1 | 73 s | 0.257 | 0.026 |

The largest change is always the imaginary mode at -82 cm^-1, and of that the VV10 kernel on level 0: a soft mode takes
a change of the Hessian five times as hard as one at 400 cm^-1. `examples/wb97mv_hessian.py` now sets
`set_second_nlcgrids(1)`.

### Caffeine in SMD water end to end, and the CPHF of a solvated model (272624d21, 47f668552)
`smd_hess_e2e.py caffeine --skip-exact`, `max_memory` 12000, the gas-phase geometry of the benchmarks (one imaginary
mode, -123.6 cm^-1, then 31.5, 108.4, ...); response on `second_grids` 2, `second_nlcgrids` 1, `sgx_response` level 1:

| step | ad53ed420 | 272624d21 | 47f668552 |
|---|---|---|---|
| two-level SCF (2 Fock builds, E -680.3716132024) | 191.6 s | 189.6 s | 180.1 s |
| gradient | 175.0 s | 175.6 s | 174.4 s |
| `partial_hess_elec` | 846.4 s | 845.0 s | 843.8 s |
| `solve_mo1` | 1548.6 s | 690.3 s | 668.4 s |
| solvent Hessian | 22.7 s | 22.8 s | 22.8 s |
| Hessian | 3042.3 s | 2185.4 s | 2155.9 s |
| peak resident memory (`guard.sh`: whole GB, a sample every 3 s) | 12 GB | 16 GB | 12 GB |

The three Hessians agree to 4.2e-10 (frequencies to 0.0000 cm^-1). `make_h1` is the rest, about 620 s. The gas-phase
Hessian of the section above: 1867 s with `solve_mo1` 498 s (VV10 response on level 0 there, level 1 here).
- **Every PCM/SMD Hessian solved its CPHF with AO matrices.** `_Solvation.gen_response` wraps the gas-phase response
  function and returned a plain function: `hessian.rhf` looks for `vind_mo` on it (the response from the factors, the
  occupied-virtual blocks only) and did not find it, with or without the options above. `_attach_solvent` now gives the
  wrapper a `vind_mo` (`_solvent_vind_mo`, RHF/RKS and UHF/UKS): the gas-phase one plus the solvent's response of the
  same densities, in blocks of `max_memory`/(3 x 8 x nao^2) perturbations. `check_solvent_vind_mo.py`: Hessians equal to
  7e-11 (RHF, RKS and UKS in PCM and SMD, exact and `sgx_response`), the CPHF of the DFT tests 3-6 times faster (RHF
  as before); here 1549 -> 690 s.
- **A matrix per set of charges per thread.** The solvent's response is the potential of one set of surface charges per
  perturbation; the driver behind `_int1e_grids_dot(charges=...)` kept [nao,nao] for each set in each thread (72 sets x
  10 threads x 614^2: 2.2 GB) and added them at the end, on top of the response's own blocks: the 16 GB of the middle
  column, 4 GB over `max_memory`. `SGXnr_g_ij_drv_batches` threads over shell pairs and sums into the matrices: the
  response of 72 densities 9.1 -> 4.4 s, the charge-derivative potentials of H1 10.6 -> 5.7 s, same numbers (1e-10), and
  the peak back at 12 GB. Where in the run the peak falls was not measured (the sampler of the last run read the
  wrong process).

### UKS (b8525934e, dd9a38ce2)
- **Gradients**: the XC and VV10 terms contracted on the grid as for RKS (`grad.uks._get_vxc_de`,
  `_FusedXC.get_vxc_grad_q_uks`); 2e-14 against the matrices (`check_xcgrad_uks.py`: a radical cation and a triplet, five
  functionals, direct, density-fitted, RIJCOSX).
- **UKS Hessians of VV10 functionals did not exist** (`NotImplementedError('UKS Hessian for NLC functional')` upstream).
  VV10 is a functional of the total density: its two derivative terms are `hessian.rks`'s for the orbitals
  (C_alpha, C_beta)/sqrt(2) with occupation 2 (`uks._total_density_orbitals`); the response functions had it. A closed
  shell as UKS: the RKS Hessian to 1.4e-8. A radical cation against finite differences of gradients: 8e-5 (wB97M-V,
  wB97X-V), B3LYP 3.6e-5; the same test for RKS: 5.6e-5 and 3.0e-5 (the missing weight derivatives).
- **`ucphf.solve_residual`**, and with it `cphf_residual_tol` and `sgx_response` for UHF/UKS. Radical cation/def2-SVPD
  against residual 1e-9 (`check_uks_response.py`): residual 1e-4 2e-9 in the Hessian; `sgx_response` level 1 0.004-0.014
  cm^-1, level 2 0.001-0.002, with `aug_etb` RI-J 0.02-0.05.
- **`ucphf.solve`'s Krylov solver stops short for DFT, more than cphf's**: UKS/B3LYP 1.8e-4 in a Hessian element and
  **1.18 cm^-1** in a frequency at the default `conv_tol_cpscf`; PBE 0.09, wB97M-V 0.02, UHF 0.000.
  `hobj.cphf_residual_tol = 1e-4` costs no more, and is the default since 9acee0ae5 (below).

### The default CPHF solver, and the VV10 response on level 1 (9acee0ae5; `check_default_solver.py`)
The user, on the two open questions of the report: "Let's set the residual solver as the default and do the level 1
recommendation you proposed."
- **`HessianBase.cphf_residual_tol = 1e-4`** (was `None`, which still selects `cphf.solve` to `mf.conv_tol_cpscf`).
  A water-ammonia complex and its radical cation, def2-SVPD, against the residual solver at 1e-9; the time is
  `solve_mo1`'s:

  | | Krylov, `conv_tol_cpscf` 1e-8: max abs(dH), max abs(df) cm^-1, time | residual 1e-4: the same |
  |---|---|---|
  | RHF | 3.3e-08, 0.000, 0.1 s | 1.6e-08, 0.000, 0.1 s |
  | RKS PBE | 1.5e-06, 0.008, 0.3 s | 1.9e-10, 0.000, 0.2 s |
  | RKS B3LYP | 3.6e-06, 0.016, 0.3 s | 1.2e-08, 0.000, 0.2 s |
  | RKS wB97M-V | 1.2e-06, 0.026, 3.2 s | 1.7e-08, 0.000, 2.4 s |
  | RKS B3LYP, density fitting | 3.6e-06, 0.016, 0.7 s | 1.2e-08, 0.000, 0.4 s |
  | RKS B3LYP, PCM | 3.2e-06, 0.007, 0.5 s | 1.4e-08, 0.000, 0.3 s |
  | RKS wB97M-V, SMD | **5.9e-05, 0.300**, 3.5 s | 5.3e-08, 0.000, 2.5 s |
  | UHF | 3.2e-08, 0.000, 0.2 s | 1.8e-08, 0.001, 0.1 s |
  | UKS PBE | 3.0e-05, 0.094, 0.8 s | 2.1e-09, 0.000, 0.5 s |
  | UKS B3LYP | **1.8e-04, 1.183**, 1.0 s | 1.7e-09, 0.000, 0.6 s |
  | UKS wB97M-V | 5.7e-06, 0.021, 6.0 s | 1.4e-08, 0.000, 3.8 s |
  | UKS B3LYP, density fitting | 1.8e-04, 1.192, 1.7 s | 1.7e-09, 0.000, 1.1 s |
  | UKS B3LYP, PCM | 6.0e-05, 0.243, 1.1 s | 2.0e-09, 0.000, 0.7 s |

  The closed-shell wB97M-V Hessian in SMD, the user's production model, was 0.3 cm^-1 off with the stock solver.
  Under `sgx_response` the residual solver was already the one in use, so the caffeine runs above do not change.
- **`mf.conv_tol_cpscf` is not used by default any more**: a warning says so when the SCF object's value differs from
  the class default (`rhf._cphf_residual_tol`).
- **`pyscf.eph` keeps `cphf.solve`** (`cphf_residual_tol = None` on its four classes): the electron-phonon matrix is
  linear in the CPHF solution, where the Hessian's error goes as the square of the residual. The same holds for
  anything outside the tree that takes `hobj.solve_mo1`'s solution for a linear property (dipole derivatives for IR
  intensities): tighten `cphf_residual_tol` there.
- **`validate.py` compares Hessians at converged CPHF solutions now** (`bench/cases.py` `_converged_cphf`,
  `_refined_solve`; the timing runs take each tree's default). With `cphf.solve` on both sides, three closed-shell
  cases of the hessian suite fail at 1e-7 (`validate_hessian_krylov_both.log`: LDA 9.6e-6, CAM-B3LYP 2.9e-5, B3LYP
  with density fitting 2.2e-5), and have since 571affb7d of 2026-11-08 (in the pushed tags perf-2026-11-08 to 09b):
  that commit starts the Krylov solver from x0, and two unconverged solutions of different starts are as far from
  each other as from the converged one (its parent: 1e-11 from stock; "The Hessians move with this" in the section of
  that day). No run of the suite is recorded after perf-2026-11-07c. The Krylov Hessians of the pushed trees are no
  further from the converged ones than stock's (these three cases: 7.0e-7, 2.4e-5, 7.6e-6 against 1.0e-5, 4.2e-5,
  2.9e-5); the comparison had stopped meaning anything. In validation a tree with `solve_residual` solves to a residual of 1e-9; the others (stock)
  repeat their own `cphf.solve`/`ucphf.solve` on the true residual of the solution until it is below 1e-9, with the
  first-order energies taken from the final solution (those `solve` returns belong to the Krylov solution before its
  last update: refining mo1 alone left 1e-5 in the Hessian). Cached references of the Hessian cases have a new key
  (`ref_version`).
  - hessian suite, 21 cases: all pass, Hessians within 1.4e-10 of stock (UKS 7.3e-11).
  - `hess_benzene_svp_b3lyp`, `_pbe`, `hess_benzene+_svp_b3lyp_uks`: 9.7e-11, 6.9e-12, 7.0e-9.
  - quick suite, 7 cases: all pass.
- Tests: `test_default_solver` (`test_sgx_response.py`), the two `test_cphf_iterations_are_logged` for both solvers.
  hessian, eph, solvent, tools, x2c, df, sgx, gto, geomopt: 536 passed, the 3 known failures (`test_smd_grad`, the
  two `test_dm_screening`). No reference value of a Hessian test moved beyond its tolerance.
- **VV10 response on level 1**: the docstring of `set_second_nlcgrids`, the example and the README say level 1.
  Caffeine in the gas phase with it (`e2e_caf.py hess SCRATCH 1`, `e2e_hess_nlc1.log`; level 0 is the 1867 s run of
  the section above):

  | VV10 response | Hessian | `solve_mo1` | max / mean abs(df) against the exact response | max abs(dH) |
  |---|---|---|---|---|
  | level 0 | 1866.6 s | 497.8 s | 0.068 / 0.009 cm^-1 | 2.3e-5 |
  | level 1 | 2041.5 s | 637.7 s | 0.044 / 0.009 cm^-1 | 2.9e-5 |

  140 s more in the CPHF (the other steps of the two runs differ by 35 s: drift), 7% of the Hessian; 3176 s with
  the exact response. Peak resident memory 11 GB in both (`max_memory` 12000).

### `two_level`: the cheap model's grids (6b1cd0357; `two_level_rijcosx.py`, `two_level_exact.py`)
| cheap model's XC / VV10 level | RIJCOSX(aug_etb) model | exact model |
|---|---|---|
| 2 / 1 (the default until now) | 158.4 s, 2 builds | 201.9 s, 2 builds |
| 1 / 1 | 146.7 s, 2 | |
| 1 / 0 (the default now) | 125.8 s, 2 | 170.2 s, 2 |
| 0 / 0 | 167.2 s, 3 | |

Energies within 1e-10 Eh of each other and of the plain SCFs (RIJCOSX 176 s, exact 451 s). The ten small models of
`check_two.py`: 2 builds each, within 4e-11 Eh.

### The n-point rule for the mixed-range kernel: measured, not built (`mixed_rootcost_time.py`)
A qcint whose mixed mode evaluates both sets of roots and runs the recurrences on one (wrong numbers, the cost of an
n-point rule before its compression step), non-PGO builds, one density of caffeine:

| SGX-K | K | K_LR | mixed, 2n roots | both root sets, n-root recurrences |
|---|---|---|---|---|
| level 1 | 2.07 s | 2.47 s | 3.76 s | 2.94 s |
| level 2 | 4.46 s | 5.32 s | 8.26 s | 6.48 s |

At most 22% of a single-density K, before a Lanczos compression and a tridiagonal eigenproblem per shell pair and point,
which cost about what a second set of roots does (0.85 s here). Left over: a few percent of a RIJCOSX SCF. Not built.

### Still open
- The second-derivative integrals (771 s of caffeine's 1867 s Hessian) and `make_h1`'s J/K (339 s): exact, two passes each.
- ROKS: no gradient-contracted XC term, no Hessian.
- SMD at the production size (about 1000 AOs, 10,000 surface points, 180 perturbations): not run. The per-atom surface
  arrays (natm x 9 x n per atom block) and what is left of the n^2 surface algebra are unprofiled there, and so is the
  block size of the solvent's response.

### Validated and pushed: perf-2026-11-10
The user, asked whether to run the full suite first: "Sure validate and then push it".
- **`validate.py new=pyscf --suite full`** on pyscf 9acee0ae5 with qcint 3474509 (`install/qcint-pgo`) against stock
  PySCF and libcint (`bench/results/wb97mv-tzvpd/validate_full.log`): 21 cases, all pass. Energies within 6.8e-12 Eh,
  gradients 1.5e-12, Hessians 7.0e-9 (converged CPHF on both sides), excitation energies 8.1e-14. With the hessian suite
  (21 cases, 1.4e-10) and the quick suite of the section above, every suite has run on the pushed state.
- **Pushed:** PySCF `perf` 2decf7302..9acee0ae5 (16 commits) and qcint `perf` e25a81f..3474509 (1 commit), each with the
  annotated tag `perf-2026-11-10`; `scripts/pins.txt` and the README's table moved to them. The two tags go together:
  PySCF's one-pass exchange of a range-separated hybrid asks qcint for the mixed-range operator
  (`sgx_jk.mixed_range_supported()`) and takes the two passes with an older qcint.
- **A fresh clone of the pushed main (0156dd7) on the laptop**, clean environment (`env -i`, `PATH=/usr/bin:/bin`;
  `bench/results/laptop_fresh_clone_2026-11-10.log`): `cpu_setup.sh --with-base` 22 min (the qcint profile-guided
  build 602 s), both trees at their `perf-2026-11-10` tags, water B3LYP +1.4e-14 Eh from the laptop, `kernels.py` 77
  arrays agree, `mixed_range_supported()` True, `HessianBase.cphf_residual_tol` 1e-4. `examples/wb97mv_hessian.py`
  through `scripts/pyscf-env.sh`: E -76.4334439938, frequencies 1623.9 3859.4 3954.0, the same as the working tree.
  PySCF's tests (dft scf df grad hessian tdscf solvent sgx eph): 1104 passed, the 7 known failures. node2 (AVX2 only)
  was not used this time.
- **Found in that run (cosmetic), fixed in a72443310, tag and pin `perf-2026-11-10b`:** with `mol.output` set and `verbose` 4, the grid summary of the coarse
  grids of `two_level` and `init_guess='pre_scf'` goes to the terminal, not to the output file: `hf._pre_scf_grids`
  copies the grids with `copy.copy`, and the copy's `stdout` is `sys.stdout` (`cheap.grids.stdout`; the model and its
  `mol` keep the file). One line (`g.stdout = grids.stdout`); numbers are not affected. The user: "Feel free to fix
  that. No need to run verification for a fix that straighforward": pushed after a check that the coarse grids of a
  model with an output file have that file as `stdout`; no suite, tests or fresh clone on perf-2026-11-10b.

## A production-size energy and gradient: NAD+ in SMD water, 1916 basis functions, 2026-11-10
The user: "perform an SCF and gradient calculation on an ~2000 orbital system with wB97M-V as a production use case
example ... 10 cores and 24 gb of memory", then "SMD(water) as well and have it be verbose=4". NAD+ (C21H26N7O14P2-, 70
atoms, 344 electrons, charge -1; an extended conformer from RDKit ETKDG + MMFF94, `bench/diag/wb97mv/nad+_mmff.xyz`),
wB97M-V/def2-TZVPD, grids (99,590) and (50,194): 1916 basis functions (8 overlap eigenvectors below 1e-6), 2,231,808 XC
and 457,720 VV10 points, 14,934 surface points. `prod_scf_grad.py` (verbose 4 with `logger.TIMER_LEVEL = 4`, a line per
phase with the resident memory and its peak), the laptop, 10 threads, `max_memory` 16000 MB (2/3 of 24 GB, as
`pyscf-env.sh` sets it in a 24 GB Slurm job), balanced profile, pyscf a72443310 + the SMD fix below; the last column
bc3b9543f. Logs: `bench/results/wb97mv-tzvpd/nad_scf_grad.log`, `nad_smd_grad_terms.log`, `nad_rijcosx_scf_grad.log`,
`nad_rijcosx_scf_grad_2.log`.

| | exact J and K, `two_level` | `mf.RIJCOSX(auxbasis=df.aug_etb(mol))`, `two_level` | the same after the two fixes below (bc3b9543f) |
|---|---|---|---|
| solvent surface | 27 s, peak 11.8 GB, 6.8 GB resident after (8.6 GB with the factorization of K) | the same | the same |
| SCF | 4666 s: 3 Fock builds of the model, 14 of the cheap one after its SCF of 13 cycles | 1807 s: 2 builds, 7 cheap ones after 13 cycles | 1707 s, the same builds |
| - the cheap model's SCF | 763 s | 897 s (107 s of it its energy on the larger SGX grid, which nothing uses) | 802 s |
| - a Fock build of the model | about 950 s: J + K 488-500, long-range K 373-384, XC + VV10 75 | 142 s: XC + VV10 75, K 47, J 8 | 142, 140 s |
| - cheap builds between them | 743 + 297 s | 520 s | 517 s |
| - energy on the larger SGX grid | | 106 s | 105 s |
| E | -2935.7838459590 | -2935.7838893459 (-4.3e-5 Eh) | the same to 4e-11 |
| gradient | XC 69 s, two-electron derivative integrals 4220 s, then stopped (below); solvent terms 43 s measured separately: about 4330 s | 681 s: K 286, RI-J 265, XC 69, solvent terms and the rest 61 | 448 s: K 282, RI-J 37, XC 69, the rest 60; the same to 8e-11 Eh/Bohr |
| total with the surface | about 9020 s | 2516 s | 2183 s |
| peak resident memory | 14.4 GB in the SCF | 14.2 GB in the SCF, 16.6 GB in the gradient | 14.3 GB, 16.4 GB |

- **The exact run did not finish.** About a minute into the solvent terms of the gradient, 2 h 30 min in, Claude Code
  stopped it because the laptop was critically low on memory; the gradient array was lost (the density had been
  saved). The process was at 11.5 GB three minutes before. `solvent/grad/smd.py` has its own `grad_solver`, upstream's,
  which calls `get_dD_dS` for the full [n,n,3] derivatives of S and D: with their temporaries about 26 [n,n] arrays, 45
  GB at 14,934 points (20 GB at 10,000). Only PCM's `grad_solver` had been rewritten (ad53ed420). And the watchdog
  was set to 24 GiB with 23 GB free.
- **Fix (db33e18a8):** `smd.grad_solver` as PCM's IEF-PCM branch, by blocks of rows
  (`_d1_antisym`) with the factorization of K the SCF keeps; and `vK_1_DA = vK_1_D * A` instead of the [n,n] product D*A
  in both. `check_smd_grad_solver.py`: equal to the old one to 1.3e-17 (H2PO4-, glycine; water, toluene), PCM gradients
  against finite differences 9e-8; `pyscf/solvent` tests 175 passed, `test_grad_solvent` failing as before.
- **The solvent terms alone from the saved density** (`smd_grad_terms.py`, `nad_smd_grad_terms.log`): the reaction field
  16 s, `grad_qv` 28.5 s (peak 10.0 GB), `grad_solver` 13.9 s (9.8 GB, 1.2 GB above what is resident), `grad_nuc` and
  CDS 0.1 s. The surface build is the memory peak of the solvent code now: S, D, K, R and K's factors are 5 [n,n]
  arrays kept (8.6 GB here), 8 alive in `build`.
- **RIJCOSX + SMD + `two_level` + gradient** had not been run together before: H2PO4- first, -5.5e-6 Eh and at most
  5.8e-5 Eh/Bohr from the exact model. For NAD+ there is no exact gradient to compare with.
- **Scaling from caffeine (614 functions):** an exact Fock build 34 -> 862 s (25x, N^2.8), the two-electron part of the
  exact gradient 138 -> 4220 s (31x, N^3.0). My estimate before the run (one to two hours for both) assumed N^2.5 and
  two Fock builds. A plain exact SCF of 13-15 cycles would be about 4 hours here (estimate: 15 builds of 950 s).
- **The user, on what the logs showed: "Let's fix the 2 inefficiencies first and then commit and push".**
  - **The RI-J gradient by the J-engine (4e8484239).** `df.grad.rhf.get_j` made three passes over libcint's
    three-center integrals as arrays ((ij|P), `int3c2e_ip1`, `int3c2e_ip2`), and held (d/dX P|Q) whole (2.4 GB here):
    265 s of the 681 s gradient, where the J of an SCF cycle takes 8 s. The engine has no derivative integrals and
    needed none: the derivative of a Cartesian AO is a combination of the functions of two shells, of l+1 (coefficients
    -2 e c) and l-1, so (d/dX i j|P) rho_P is the engine's J matrix between those shells and the shells of the molecule
    (pass 2 on these pairs, their Schwarz weights from libcint); a spherical auxiliary function is S_lm(d/dC) of a
    Gaussian, so its derivative with its center has the Hermite components of order l+1 that the engine's pass 1
    already forms for a shell of l+1, given a table in place of c2s (three passes, x, y, z). No C changed.
    `check_rij_grad.py`: the derivative J matrices within 2.5e-11 and the auxiliary terms within 6e-11 of the libcint
    path (H2PO4-, glycine; def2-SVP, TZVPD, QZVP; def2-universal-jfit, `aug_etb`; RKS and UKS), whole RIJCOSX gradients
    within 1.3e-12. NAD+ from the saved density (`rij_grad_nad.py`, `rij_grad_nad.log`): **232.5 -> 31 s, peak 8.3 ->
    1.9 GB**, the J gradient per atom within 8.0e-11 (the largest 46.6), single elements of the derivative J matrix
    within 2.0e-8 (the largest 300). With a random matrix as the density the auxiliary terms of the two paths differ by
    1e-8 in `aug_etb`: two terms that cancel, of a fit in a nearly dependent basis.
  - **No energy on the larger SGX grid for the cheap model (bc3b9543f):** `two_level.kernel` takes
    `grids_level_energy` off the shared SGX object while the cheap model's SCF runs.
  - NAD+ again end to end (`nad_rijcosx_scf_grad_2.log`): the last column of the table, 2183 s against 2516 s.
  - Tests: `test_get_j_engine`, `test_two_level_rijcosx`, `test_grad_solver_blocks`; dft scf df grad hessian tdscf
    solvent sgx eph: 1109 passed, 5 failed (the four of `test_tdrks` and `test_smd_grad`'s `test_grad_solvent`, as
    before). The two `test_dm_screening` failures are gone: the translational invariance of the SGX gradient with
    RI-J, 7.08e-12 against 5e-12 with qcint's `int3c2e_ip1/ip2` since It6, holds with the engine's J gradient.
    `validate.py --suite quick` and `hess_water_svp_b3lyp_df`: all pass.
  - **Pushed:** PySCF `perf` a72443310..bc3b9543f with the annotated tag `perf-2026-11-10c`; pin and README moved.
- **Still as it was:** the exact gradient prints nothing for 70 minutes between its XC part and the end of its two
  passes; SGX-K is 1048 s of the RIJCOSX SCF's 1807 s (two of its calls, 105 s each, were the larger-grid
  energies), XC + VV10 319 s, RI-J 168 s; the surface build holds 8 [n,n] arrays at its peak.

### The three things left open there, 2026-11-11 (pyscf fc3467392, 7d83eef21, de29d15f2; tag and pin `perf-2026-11-11`, pushed)
The user: "Could you look into those?" (the silent exact gradient, SGX-K's 58% of the RIJCOSX SCF, the surface build's
memory). NAD+ as above; logs `nad_rijcosx_scf_grad_3.log`, `nad_scf_grad_2.log`.

| | exact, before | exact, now | RIJCOSX, before | RIJCOSX, now |
|---|---|---|---|---|
| SCF | 4666 s, 3 builds | **3540 s, 2 builds** | 1707 s | 1697 s |
| gradient | about 4330 s (not completed) | 4366 s | 448 s | 454 s |
| solvent matrices kept | 8.6 GB | 3.5 GB (1.8 GB until K is factorized) | 8.6 GB | 3.5 GB |
| peak, SCF / gradient | 14.4 GB / - | 11.5 / 7.7 GB | 14.3 / 16.4 GB | 13.0 / 17.9 GB |

E exact -2935.7838459589 (1e-10 from the first run), RIJCOSX the same to 1.3e-11. **RIJCOSX against the exact model, now
that there is an exact gradient: -4.34e-5 Eh, gradient max 9.8e-5, rms 1.8e-5 Eh/Bohr.**
- **A reference build spent on a prediction (`two_level.SECOND_ORDER_TEST`).** The exact run's reference 2 had the
  energy of reference 3 to 14 digits and its own orbital gradient at 7.3e-6, but missed the predicted energy by 2.3e-9
  (conv_tol 1e-9): a third Fock build (948 s) and 297 s of micro cycles. The reference build gives the model's own
  energy and gradient, so a reference is also converged when 2 |g|^2 / gap < conv_tol (`_energy_left`; no bound without
  a gap: ROHF open shells, fractional occupations). Ten small models (`check_two.py`): 2 builds, within 1.9e-11 Eh.
- **Progress of the two-electron passes (`_vhf.oe_progress`, `CVHFoe_progress`).** The orbit engine counts its chunks of
  shell pairs; a thread logs every 10% once a pass has run 30 s (gradients and the Hessians' second derivatives).
  Here: J and K 2236 s, long-range K 1996 s, 10 lines each; the percentages are linear in time within a few percent.
- **The surface matrices (`pcm._SurfaceMatrices`).** S, D, K, R and K's factors were kept (5 [n,n], 8 at the peak of
  `build`). The charges need two solves and two products with R = -f (1 - D A / 2 pi): D and the factors of K, the
  latter made in K's memory (LU of K^T in place). S, K and R are made on request (S in the gradients, all in the
  Hessians). `smd_grad_terms.py` at 14,934 points: surface 9.8 s (27), the reaction field with the K build 37 s (16),
  same numbers to 1.3e-15. SGX's K gradient sizes its blocks by the memory left under `max_memory`, so the RIJCOSX
  gradient's peak did not fall (17.9 GB with `max_memory` 16000).
- **SGX-K.** One build at level 1 (`sgx_k_nad.py`): 43-45 s, 39 s of it `int1e_grids`, CPU/wall 9.9: the kernel's rate.
  Tried on the number and cost of the builds (`two_level_conv.py`, `two_level_sgx0.py`, caffeine; then NAD+):
  - the cheap model with the J and K of its model (a RIJCOSX model: the same SGX object) takes them from the reference
    build (`_veff_at_reference`, an incremental build with no change of the density): 47 -> 3 s per reference but the
    last. Kept.
  - a looser SCF of the cheap model (1e-5 for 1e-7): caffeine 8 + 9 cheap builds for 11 + 7, NAD+ 11 + 8 for 13 + 7,
    and its level-0 K builds 26 s for 17-24 (SGX stops its incremental builds 1000 conv_tol from convergence). No
    gain; not kept.
  - SGX level 0 only for the cheap model's K: a third reference build with either model (caffeine: exact 190 s for
    150, RIJCOSX 108 for 109). Not kept.
  - two_level now puts a shared SGX object on its final grid after the cheap SCF, which that SCF's thresholds did not
    guarantee.
- Tests: `test_two_level_second_order`, `test_surface_matrices`, `test_oe_progress`, more of `test_two_level_rijcosx`;
  dft scf df grad hessian tdscf solvent sgx eph: 1112 passed, the 5 known failures. `validate.py` quick and hessian
  suites: all pass (21 Hessian cases).

### One pass for the exact exchange of a range-separated hybrid: looked at, not built (2026-11-11)
The user, after the comparison of one and two passes: "let's work on this next". Before any integral code, what it
could save (`sr_lr_split.py`, caffeine/def2-TZVPD, minao density, 10 threads, no semi-direct cache):
full-range J + K 12.5 s, long-range K 11.0 s (the two passes of a Fock build now), long-range J + K 15.5 s,
short-range J + K (omega < 0) 40.9 s; J_sr + J_lr = J to 5.8e-12.
- A pass over 1/r = erf/r + erfc/r (long-range J + K for all quartets, short-range J + K where it survives the
  screening) is slower as the code stands: the short-range integrals take 3 times a full-range pass.
- One loop with both operators needs both integrals of each quartet (J takes 1/r, K the mix), so the roots, the 2D
  recurrences, the assembly, the transform and the contraction are done twice in it as well; what is shared is the
  pair set-up and the screening. By the profile of It-A (CINT2e_loop 21%, env 3% of a pass, before the batched
  kernels took most of the per-quartet overhead) that is at most a quarter of the second pass, about a tenth of the
  two, for dual-output versions of every batched kernel. perf is not usable here (perf_event_paranoid 4).

### Approximations of the integrals: two measurements, nothing built (2026-11-11)
The user: "Are there approximations to the integrals themselves that may be worthwhile exploring?", then "Sure run those
measurements".
- **Quartets small enough for single precision** (`small_integrals.py`: a pass with `direct_scf_tol` at a bound leaves
  the quartets below it out; converged densities, 10 threads, no semi-direct cache). Share of the time in quartets
  whose density-weighted Schwarz bound is below the bound:

  | | J + K pass | long-range K pass | both | energy of what is below |
  |---|---|---|---|---|
  | caffeine, below 1e-8 / 1e-6 / 1e-4 | 9 / 34 / 68% of 12.9 s | 26 / 57 / 90% of 11.7 s | - / 45 / 79% | 2.9e-7 / 3.6e-6 / 2.0e-4 Eh |
  | NAD+, below 1e-6 / 1e-4 | 62 / 85% of 436 s | 82 / 97% of 383 s | 71 / 90% | 1.3e-4 / 5.3e-2 Eh |

  Single precision (6e-8 relative) on the quartets below 1e-6 would be an error near 1e-11 Eh for NAD+; if the kernels ran
  1.7 times faster there (an assumption), an exact Fock build of NAD+ would take 0.71 of its time (1.4x). Below 1e-4 the
  error would be near 3e-9 Eh. Not built: single-precision versions of the batched kernels and a dispatch by bound.
- **RI-J against the even-tempered basis** (`rij_aux_beta.py`, caffeine, fixed density, exact J 12.3 s): E_J error
  -5.6e-4 Eh (def2-universal-jfit, 796 functions), `df.aug_etb(mol, beta)`: 2.3 -3.4e-5 (2652), 2.0 -1.0e-5 (3142, 0.42
  s), 1.8 -1.2e-5, 1.6 -6.0e-6, 1.5 -3.8e-6 (5222, 0.70 s), 1.3 -2.8e-6 (7900, 3.1 s, the metric no longer positive
  definite for Cholesky), 1.2 -2.7e-6. It levels off near 3e-6: beta 1.5 is a third of the error of the default for
  1.7 times the functions.

### ORCA 6.1.1 on the same NAD+ workflow, the laptop (2026-11-11)
The user: "There should be a copy of orca on this laptop somewhere" (after the estimate from the node2 comparisons).
ORCA 6.1.1 in `~/Chemistry/Orca/orca_6_1_1/`, 10 MPI ranks on the system OpenMPI 5.0.10 (`OMPI_MCA_osc=^ucx` for a
harmless UCX warning), `%maxcore 1600`; `bench/orca/nad/nad_{rijcosx,exact}.inp`, `scripts/laptop_orca.sh` (with
`rss_watch.py` on ORCA's own executables only: a prefix of /usr/bin would have put every process of the user under the
watchdog), summary `bench/results/wb97mv-tzvpd/orca_nad.log`; raw outputs in `scratch/orca/` (not in git, EULA 3c/3d).
Matched: wB97M-V/def2-TZVPD, charge -1, SMD water, VV10 self-consistent (SCNL), energy and gradient. Not matched: the
grids (ORCA DefGrid3: 881,182 XC points and 192,327 NL points against 2,231,808 and 457,720; ORCA enlarges its COSX grids
for a diffuse basis, 108k/238k/431k against PySCF's SGX 55k/105k and 237k for the final energy), the fitting basis of
RIJCOSX (def2/J, 2,446 functions, against `aug_etb`, 9,944), the cavity (4,967 points against 14,934), TightSCF against
conv_tol 1e-9. Single runs.

| NAD+, 10 cores | ORCA RIJCOSX | PySCF RIJCOSX | ORCA exact | PySCF exact (`two_level`) |
|---|---|---|---|---|
| SCF | 4260 s, 13 cycles (COSX 2961, XC 1148, RI-J 62, CPCM 59) | 1697 s | 18578 s, 13 cycles (~1000-1230 s each) | 3540 s |
| gradient | 908 s (COSX 718, XC 80, CPCM 16) | 454 s | 4965 s (two-electron 4796) | 4366 s (4232) |
| total | 5192 s | 2161 s | 23560 s | 7915 s |
| peak memory | 5.6 GB (PSS) | 17.9 GB | 11.5 GB (PSS) | 11.5 GB |
| E (Eh) | -2935.785440306 | -2935.783889346 | -2935.783603192 | -2935.783845959 |
| against the same code's exact | -1.84 mEh; gradient max 1.2e-4, rms 3.3e-5 | -0.043 mEh; 9.8e-5, 1.8e-5 | | |

- The exact energies differ by 0.24 mEh (the dielectric term by 0.13 mEh: the cavities; the SMD CDS term the same to
  1e-8 Eh), the exact gradients by up to 3.0e-4 Eh/Bohr (rms 7.5e-5): between the codes the grids and the cavity weigh
  more than either code's RIJCOSX. ORCA's RIJCOSX error in the energy is its def2/J fit (`AutoAux` not tried).
- PySCF 2.4x faster with RIJCOSX (its K on fewer points, its XC 3.6x faster on 2.5x the points), 3.0x with exact
  J/K: the exact SCF 5.2x (2 exact builds against 13 cycles at about the same cost per build), the exact gradient 1.14x.
  PySCF's RIJCOSX takes 3.2x ORCA's memory.

### Transition-state searches with RIJCOSX and geomeTRIC: they work; the analytical DFT Hessian has no grid response (2026-11-23)
The user: "validate that transition state optimization works with the RIJCOSX workflow ... on a smaller system".
`bench/diag/wb97mv/ts_rijcosx.py`: geomeTRIC 1.1.1 (in a scratch directory, not in the venv), `transition=True,
hessian=True`, wB97M-V/def2-TZVPD, grids (99,590)/(50,194), two-level SCF, SMD water; pyscf `perf` de29d15f2, 10
threads. `bench/results/wb97mv-tzvpd/ts_geometric.log`.
- RIJCOSX has no analytical Hessian. `hessian=True` hits `NotImplementedError`, PySCF warns, and geomeTRIC computes
  its finite-difference Hessian (2 x 3N gradients, step 1e-3 Bohr) at the first step: no code change was needed.
- **HCN <-> HNC** (83 AOs): RIJCOSX 41 s, 27 gradients (18 of them the Hessian); exact 20 s, 8 gradients plus the
  analytical Hessian. Same saddle point within 1e-4 A, energy -1.2e-6 Eh RIJCOSX - exact, one imaginary mode each
  (-1115.9 / -1110.6 cm-1, the H between C and N).
- **Cl- + CH3Cl, charge -1** (156 AOs, off-centre start): both reach the D3h saddle point (C-Cl 2.3181/2.3183 and
  2.3182 A); RIJCOSX 185 s, 42 gradients (36 the Hessian); exact 76 s, 8. Energy -8.6e-6 Eh; one imaginary mode,
  -546.3 / -543.9 cm-1.
- The scanner's state carries over correctly: a new SCF object at each saddle point reproduces the last scanner
  energy to 1e-11 Eh and its gradient to 5e-7 Eh/Bohr.
- RIJCOSX's finite-difference Hessian agrees with finite differences of the exact gradient to 6e-5 Eh/Bohr^2 on every
  row tested (asymmetry 2.7e-5).
- **Found on the way, upstream as well** (implemented since: next section): the analytical RKS Hessian leaves out the grid response
  (`grid_response=True` raises NotImplementedError on CPU). At the SN2 saddle point its Cl diagonal is +0.026
  Eh/Bohr^2 off, in gas phase and SMD alike, so its low modes read 206/207/258 cm-1 against the true 197/198/217.
  On HCl/def2-TZVPD with the same grids, H[Cl z, Cl z]:
  - HF analytical equals FD to 1e-6.
  - B3LYP is -4.1e-3.
  - wB97M-V is +2.62e-2: 0.355399 against 0.329178 from the energy's second difference, 8% too stiff.
  Stock PySCF (`pyscf-base`) gives the same values. The translational sum rule is broken by the same amount.
  Hydrogens and C/N/O were only slightly affected here: 2.5e-4 on HCN.
- For large molecules the start Hessian is what costs: 6N gradients (420 for NAD+). Options: `hessian='file:...'`
  from a cheaper level, or geomeTRIC's work queue.

### The grid response of the analytical DFT Hessian, implemented (2026-11-23; pyscf 7f992f952, tag and pin `perf-2026-11-24`, pushed)
The user: "Implement the grid response for the analytical Hessian". `Hessian.grid_response = True` was
NotImplementedError on the CPU (RKS, UKS, and their density-fitted versions). It now works for LDA, GGA, meta-GGA, hybrids,
RSH and VV10. The Hessian is then the second derivative of the energy as computed, i.e. of the gradient with
`grid_response = True`. The default stays False, as upstream. `bench/results/wb97mv-tzvpd/hessian_grid_response.log`.
- **What it adds** (`hessian/rks.py`):
  - The points of each atom's grid move with it, and the Becke weights depend on all atoms. A point's own atom
    follows from translational invariance: its motion changes the density by nabla rho, minus the sum of the
    orbital responses, and every derivative of a weight sums to zero over the atoms.
  - Energy, `_get_exc_deriv2_grid_response`: d2w eps, dw x vxc drho + transpose, w fxc (full minus orbital
    drho drho), and w vxc times the motion applied to the orbital response. The existing orbital-only functions
    are unchanged. The same function serves UKS, given the spin density matrices.
  - Fock derivative, inside `_get_vxc_deriv1` (RKS and UKS): the potentials of the 3*natm perturbations get
    `wv[owner] -= sum_B wv[B]` and `-dw vxc`. Each owner atom's points add the AO-derivative matrix of the
    ground-state potential (`_grid_motion_vmat_`). No extra potential builds.
  - VV10: the density responses of `_get_enlc_deriv2` get the motion of the points, and
    `_vv10_grid_response_terms` adds Liang et al.'s Eqs. 32-37 (as gpu4pyscf). The VV10 Fock derivative already had
    its grid response.
- **C kernels:**
  - `VXCbecke_weight_derivs` (grid_basis.c): first derivatives of the Becke weights and the contraction
    sum_g eps d2w. It visits only the atoms that shape a point's partition. It replaces upstream's O(natm^3)-per-point
    first-derivative kernel behind `get_dweight_dA`: same values to 2e-14 relative.
  - `VXCgrid_d2rho_dot`: the d2rho point-motion terms; 40 s of numpy -> 4.5 s on paracetamol.
  - `VXC_vv10nlc_hessian_grid_response_sorted` (nr_numint.c): one pass over the pairs, points sorted by atom, giving
    E/U/W of the motion of the other point together with the double-motion term (gpu4pyscf's D_B). It replaces the old
    scalar `EUW_grid_response` call in the VV10 Fock derivative too, with or without grid response (equal to 1e-15).
  - The energy terms hand the VV10 pair results (weights and motion) to the Fock derivative when 6 x natm*3 x VV10
    points doubles fit in half the free `max_memory`.
- **Validation** (`hess_grid_response_fd.py`): against Richardson-extrapolated central differences of the
  grid-response gradient on coarse grids (30,110)/(20,50), def2-SVP.
  - RKS HOCl, SVWN/PBE/B3LYP/TPSS/M06-L/wB97X/r2SCAN/wB97M-V/B97M-V: 1e-8 to 3e-8 (FD noise about 1e-6).
    Without grid response, 1 to 1600 at these grids.
  - UKS CH2Cl radical, SVWN/B3LYP/M06-L/wB97M-V: 3e-8 to 7e-8.
  - The translational sum rule holds to 1e-10.
- **Production settings**, wB97M-V/def2-TZVPD (99,590)/(50,194):
  - HCl: H[Cl z, Cl z] 0.329173 against the energy's second difference 0.329178. It was 0.355399.
  - The SN2 saddle point in SMD water, exact J/K: -546.3, 197.2, 197.8, 217.0 cm-1, the RIJCOSX FD values to 0.1
    cm-1. They were 205.9/206.5/258.2.
  - At optimized geometries, the shift from leaving the grid response out is at most 0.3 cm-1 for water, methanol,
    H2S and PH3, and 3.7 cm-1 for CH3Cl's C-Cl stretch. The missing terms matter for soft modes of heavier atoms.
- **Cost**, paracetamol/def2-SVP: about +60 s on a ~350 s Hessian (XC energy terms 28 s, VV10 energy +50 s, make_h1
  -18 s when the VV10 pair terms are handed over). Not measured on NAD+.
- **Tests:**
  - `test_rks.py`: `test_grid_response` (LDA, GGA with DF, meta-GGA, VV10) and `test_becke_weight_derivs`.
  - `test_uks.py`: `test_grid_response` (B3LYP, M06-L with DF, wB97M-V).
  - `test_unsupported_grid_response` removed.
  - dft scf df grad hessian tdscf solvent sgx eph: 1114 passed, the 5 known failures.
- **Not done:**
  - Becke schemes other than original Becke with Treutler/Becke radii: NotImplementedError.
  - Grids with symmetry: not tested.
  - The GPU tree: gpu4pyscf already had the grid response.
  - Pair pruning in the Becke kernel: O(natm^2) per point, unmeasured at NAD+ size.

### The radial grid with the grid response, and a transition-state example (2026-11-24; pyscf fcef7f8ff, tag and pin `perf-2026-11-24b`, pushed)
The user: "Yes" (to the H2PO4- check), "also ... create a new example which shows the standard production
wB97M-V/def2-TZVP setup for transition state geometry optimizations".
- **The radial grid** (`hess_gridconv.py --grid-response`, gas phase, uniform grids, VV10 (50,194);
  `bench/results/wb97mv-tzvpd/gridconv_grid_response.log`). Largest change of a harmonic frequency, 99 radial points
  against 150 and 250:

  | molecule | without grid response | with it |
  |---|---|---|
  | H2PO4- (P) | 2.14 cm-1 (`gridconv2_h2po4.log`) | 0.08 cm-1 |
  | H2S (S) | 0.008 cm-1 | 0.009 cm-1 |
  | CH3Cl (Cl) | 4.04 cm-1 | 0.03 cm-1 |

  The 150 radial points on P, S and Cl made up for the missing grid response. `examples/wb97mv_hessian.py` now uses
  (99,590) on every atom, with `grid_response = True`.
- **`geometric_solver.kernel(..., hessian=array)`** (pyscf `geomopt/geometric_solver.py`). The start Hessian could
  only be `method.Hessian().kernel()` with its defaults: `hessian='file:path'` recomputed it into that path. An array
  ([natm,natm,3,3] or [3N,3N], Eh/Bohr^2) is now written to geomeTRIC's file as given: a Hessian with grid response, or
  an exact one for a RIJCOSX search. Test `test_optimize_with_hessian_array`; the file's 4 tests pass (geomeTRIC
  1.1.1 from the scratch directory).
- **`examples/wb97mv_ts.py`**: one model for the search, the start Hessian and the frequencies (wB97M-V/def2-TZVP,
  (99,590)/(50,194), two-level SCF, response grids 2/1). Analytical start Hessian with grid response, geomeTRIC
  `transition=True`, then a new SCF, gradient and Hessian at the saddle point, and the count of imaginary modes.
  `RIJCOSX = True` runs the search on RIJCOSX (aug_etb) gradients, with the exact start Hessian and frequencies.
  HCN <-> HNC, laptop, 10 threads:
  - exact: 30 s, 14 steps, -1114.6 / 2110.5 / 2664.7 cm-1, max |g| 1.2e-5 Eh/Bohr at the end;
  - RIJCOSX: 27 s, 10 steps, -1114.5 / 2110.5 / 2664.6 cm-1, exact max |g| 5.2e-5 there; bonds within 2e-4 A.

## A UKS transition-state Hessian at production size: the audit (laptop), 2026-11-24/25
The user: "I am running a system with 57 atoms with a spin of 1 and charge 0 at the wB97M-C/def2-tzvp level of
theory giving 1212 basis functions. It is a UKS transition state optimization with mf.grids.atom_grid = (99,590)
RIJCOSX with the aug_etb basis mf.nlcgrids.atom_grid = (50,194) SMD water solvent. mf.two_level = True.
Mf.set_second_grids(2) mf.set_second_nlcgrids(1). The analytic hessian is being calculated with grid_response = True
and sgx_response = True. Pretty much in line with the TS state example in the examples folder. However, this seems
notable slower than it should be. Could you work on auditing this work flow? It is all on the CPU." (wB97M-V taken.)
No Hessian had been run at that size (the tuning was on caffeine, closed shell, 494-614 functions), and the UKS
paths of the Hessian had not had the work the RKS paths had.
- **Workloads** (`examples/wb97mv_ts.py`'s settings: wB97M-V/def2-TZVP, XC (99,590), VV10 (50,194), SMD water,
  `two_level`, response grids 2/1, `grid_response`, `sgx_response`; 10 threads):
  - the FMNH radical with an HNCO beside it (`bench/diag/wb97mv/uks_ts_audit/fmnh_hnco.xyz`, an MMFF geometry):
    C18H23N5O10P, 57 atoms, doublet, 1198 functions, 171 nuclear perturbations; 1,822,368 XC points, 373,288 VV10
    points, 12,812 surface points, 74,952 points of the response's seminumerical K; `max_memory` 14000;
  - a methoxyphenoxyl radical (16 atoms, 321 functions, UKS) and methoxyphenol (17 atoms, 327 functions, RKS).
- **Tools** (`bench/diag/wb97mv/`): `ts_workflow_profile.py` (the example's steps timed by their parts; `--steps
  cphf`: one call of the CPHF's response function from saved orbitals, and the RI-J of the same densities;
  `--rx-profile`: a step of the search under cProfile); `uks_ts_audit/`: `mem_h1.py` (the resident memory of the
  solvent's Hessian terms, with the lines the main thread is on at every new high), `dd_big.py`,
  `dd_screen_check.py`, `tol_scan.py`, `h1jk_big.py` (the screening of the two-electron derivative integrals),
  `xc_h1_big.py` (the XC and VV10 Fock derivatives by their parts), `solv_cmp.py` and `hess_ref.py` (the solvent's
  terms and 18 small Hessians, to compare two trees).
- **Data:** `bench/results/uks-ts-audit/`.
- **Commits:** pyscf `perf` 5a663aecc (the solvent's terms), f6ecee1ef (the screening, the thresholds, the
  one-electron blocks), 8b5cdf24c (the rest); tag and pin `perf-2026-11-25`, pushed on 2026-11-25 at the user's
  word ("Please commit and push this").

### What was wrong (tag perf-2026-11-24b)
1. **The solvent's Fock derivative took memory that grew with the thread count.** `solvent/hessian/pcm.py`
   contracts the derivatives of the surface matrices S and D by blocks of rows on a thread pool
   (`_map_row_blocks`), which returned the list of every block's result. A block is `D1_BLOCK_MEMORY` / threads
   rows, and for the transposed products each result was a dense [3,n,natm] array: n/10 arrays of 17.5 MB for
   12,812 points and 57 atoms on 8 threads, 22.5 GB, and as many times more as there are more threads. Beside it
   the function held K, R, D A and A S as [n,n] arrays (1.3 GB each; two of them never used) and one matrix
   [3,nao,nao] per atom. The 57-atom run was at 23 GB when the guard stopped it, on its way to about 35.
   The second derivatives' `_d2_contract` kept a [pairs,natm,natm,9] array per block of 3 rows the same way (6 GB),
   the gradient's `_d1_antisym` an [n,3] array per block (0.4 GB). None of this showed at caffeine's 5525 points.
2. **The UKS CPHF built the AO matrices of all 2 x 171 perturbed densities at once** (4 GB for each array of
   them at 1198 functions), ran the seminumerical K on them twice per iteration (full range, then long range) and
   took the VV10 response from AO matrices: `hessian.uhf.gen_vind` and `_gen_uhf_response` had the factored XC
   response only.
3. **The UKS Fock derivative built the kernel terms of XC and VV10 as AO matrices** for the 342 spin
   perturbations, where RKS keeps them as products with the occupied orbitals (`_MAKE_H1_SPLIT`); the solvent's
   wrapper fell back to AO matrices for every unrestricted model.
4. **The grid response's "points move with their atom" term** of the XC and VV10 Fock derivatives was a Python
   loop over the atoms of every grid block (`_grid_motion_vmat_`): half of the XC Fock derivative of the small
   radical once item 3 was done.
5. **The energy-type contractions of the two-electron derivative integrals were screened like Fock matrices**,
   by the integral bound times one density element, although each integral meets two.
6. **The VV10 kernel of the 3 natm density responses was applied twice**, in the energy's second derivative and in
   the Fock derivative (the GPU tree shares it since part 40).
7. **The UKS XC terms sized their grid blocks for the AO values alone** (RKS counts the other arrays of a block,
   `_xc_block_memory`): a block of the meta-GGA pair term held 2.2 times its budget, 15.5 GB at 1198 functions
   whatever `max_memory` said.
8. **The one-electron second derivatives** contracted a [3,3,nao,nao] matrix for each pair of atoms.
9. **Configuration.** `sgx_response = True` leaves the Coulomb response direct: a third of each response of the
   CPHF at this size (below). The TS example did not show `sgx_response_auxbasis`.

### What was done
All exact (to rounding) except the two screening thresholds of item 5.
1. **The solvent's terms** (`solvent/grad/pcm.py`, `solvent/hessian/pcm.py`). `_map_row_blocks(..., consume)`
   hands each block's result to a function in the blocks' order, a few times the thread count at a time
   (`_sum_row_blocks` adds them up); the transposed product returns a column [3,n] for each atom a block's rows
   belong to (one or two) instead of the [3,n,natm] array that is zero elsewhere. K, R, D A and A S enter
   `get_dqsym_dx_fix_vgrids`, `get_dqsym_dx_fix_K_R` and `analytical_hess_solver` as products with D, one S
   and the factors of K (`_K_solve`, `_R_dot`); `analytical_grad_vmat` adds each atom's integrals to its
   output as they are made.
2. **The UKS CPHF response from the factors of the densities** (`scf/_response_functions.py`
   `_gen_uhf_response.vind_mo`, `hessian/uhf.py` `gen_vind`): XC as before; SGX's K of both spins from one
   evaluation of the integrals with the mixed-range operator (`sgx_jk._get_k_only_many` takes groups of densities
   with orbitals of their own, the driver `SGXnr_direct_k_many_groups`); the VV10 response of the total density
   from the factors of both spins (`get_vnlc_resp_mo(..., ao_out=True)`); J of the total density (one per
   perturbation, not one per spin) by chunks. No AO matrix of a density or a response beyond a chunk.
3. **The UKS Fock derivative in the split form** (`hessian/uks.py` `_make_h1_split`, `uhf.py` `hess_elec`,
   `solve_mo1`; the solvent's `_make_h1_split` for unrestricted models): the kernel terms of XC and of VV10 (for
   the total density, through the orbitals of both spins scaled by 1/sqrt 2) as products with the occupied
   orbitals.
4. **The points of each atom in one compiled pass** (`VXCfused_dot_terms_owner_mo`, `_FusedXC.dot_terms_owner_mo`):
   out[A] += (v_A + v_A^T) Q for the gradient-type matrices v_A of the points of every atom A, the threads
   taking atoms. RKS, UKS and VV10. The fused kernels also skip the sets whose potentials are zero on a group
   of points.
5. **The screening by two density elements** (`lib/vhf/hess_jk_energy.c`, `grad_jk_energy.c`;
   `hessian.rhf.JK_ENERGY_DD_SCREEN`, `grad.rhf.JK_ENERGY_DD_SCREEN`, on): a shell quartet is computed if its
   integral bound times 2 D_ij D_kl (Coulomb) or D_ik D_jl, D_il D_jk (exchange) is above the threshold.
   `JK_ENERGY_TOL` 1e-14 -> 1e-13, `MAKE_H1_TOL` (the Fock derivative's J/K, a Fock-type bound) 1e-14 -> 1e-12.
6. **The VV10 kernel terms of the density responses kept** for the Fock derivative when the energy term made
   them with the grid response (`_VV10HessData._f_t_dA`), as the pair terms of the weights already were.
7. **`rks_hess._xc_block_memory` in the UKS XC terms** (`uks._get_vxc_deriv1`, `_get_vxc_deriv2_dm`), with a
   floor: below 2000 MB the fused kernels take few perturbations per pass and many passes.
8. **The one-electron second derivatives from the blocks of each pair of atoms** (`rhf._hcore_deriv2_dm_`).
9. **`examples/wb97mv_ts.py`** (the user: "ensure that the transition state example is updated with the latest
   options/recommendations"): three switches for larger molecules, off, each with what was measured: `RIJCOSX`
   (the search's gradients, as before), `SGX_RESPONSE` (seminumerical K and RI-J in the CPHF response of the
   Hessians), `START_HESSIAN_BASIS` (the start Hessian in a smaller basis); unrestricted orbitals when `mol.spin`
   is not zero; the 57-atom numbers and `PYSCF_TMPDIR` in its header. `wb97mv_hessian.py`: the cost of the direct J
   beside `sgx_response_auxbasis`.

### Measured
**The 57-atom doublet by its parts** (seconds, 10 threads). "First two changes" is one run of the SCF and the
Hessian with items 2 and 3 only, beside a 2-thread job (about 10% slower than alone), which the guard stopped at
23 GB in the solvent's Fock derivative; "now" is each part run by itself from the saved orbitals. The tag's code
was not run at this size: by the sizes of its arrays its CPHF and Fock derivative hold the AO matrices of 342
densities (about 25 GB beside the rest) and its solvent term 35 GB, and from the small radical's ratios its
Hessian would take about 11 h.

| part | first two changes | now |
|---|---|---|
| exact two-level SCF (14 cheap cycles, 2 builds) | 1274 | |
| two-electron second derivatives, J and full-range K | 2039 (1856 alone) | 943 |
| the same, long-range K | 1688 | 506 |
| one-electron terms | 60 | |
| XC energy: diagonal, pair terms, grid response | 235 + 755 + 1165 | |
| VV10 energy second derivatives | 1666 | 1491 |
| XC Fock derivative | 3333 | 2119 |
| VV10 Fock derivative | 1394 | 238 (870 where its pair terms are not kept, below) |
| J/K Fock derivative (57 passes over the integrals of an atom's shells) | about 2400 (not timed by itself) | 20% less (two atoms) |
| solvent's Fock derivative | above 23 GB, stopped | 125, 6.7 GB at its peak |
| one response of the CPHF, 171 perturbations | | 2742 |
| solvent's Hessian terms | | 173, 6.9 GB at their peak |

- **The response of the CPHF** (`cphf_big.log`): direct J 942 s (three passes over the integrals: 84 + 84 + 3
  densities fit in half of the memory left; a pass costs 120-210 s and each density 2.4 s more), XC on the level-2
  grid 692 s, SGX's K of the 342 spin densities 613 s (65 s of integrals), VV10 on level 1 410 s, solvent 76 s.
  For 18 perturbations: 503 s (J 210, K 123, VV10 87, XC 72).
  - **RI-J (`sgx_response_auxbasis = 'aug_etb'`) of the same 171 total densities: 78 s** against 942 (in three
    chunks, 25 s each); the norms of the J matrices agree to 3e-5. The measured cost in frequencies is 0.05-0.11
    cm^-1 ("Approximations of the CPHF response" above).
  - The small radical's CPHF takes 6 responses for 48 perturbations (48, 48, 48, 47, 27, 6 trial vectors:
    4.7 responses of all), residuals 0.44, 0.12, 0.045, 0.0096, 0.0016, 2e-4, 8e-5. At that count the 57-atom
    CPHF is about 3.6 h with direct J and 2.5 h with RI-J: half of the Hessian or more.
  - Each term runs near the rate of this machine's matrix products (the XC response at about 180 Gflop/s); a
    two-level CPHF as on the GPU would need a cheap model of all four terms, which at a third of the cost each
    saves little here.
- **The Hessian from these parts:** second derivatives at fixed orbitals 5150 s, Fock derivative 4400 s, solvent
  terms 170 s, CPHF about 13,050 s with direct J (4 responses of 171 perturbations, one of 96 and one of 21) or
  8800 s with RI-J: 6.3 h, or 5.2 h with RI-J. By kind of work, with direct J: XC 33%, the Coulomb response 20%,
  VV10 16%, the exact derivative integrals 15%, the seminumerical K of the response 13%, the solvent 3%.
  An estimated 15-20 GB at its peak (the XC Fock derivative, with `max_memory` 14000). Not run in one piece
  with the final code.
- **The VV10 terms** (`xc_h1_big.log`): the energy term 1491 s (the kernel of the 171 density responses 623 s, the
  pair terms of the weights 442 + 205 s, the ground-state data 69 s). The Fock derivative reuses all three where
  they fit in memory: 238 s (the potentials times the orbitals 177 s, the points of each atom 31 s). In the probe
  with `max_memory` 8000 the pair terms did not fit beside the kept kernel terms and were made again (435 + 197 s:
  870 s); with 14000 inside a Hessian both should be (6 and 2 arrays of 0.5 GB: the first run kept the pair
  terms with 6.0 GB resident at that point, and the kernel terms add 1 GB).
- **The two-density screening** (`dd_big.log`, `h1jk_big.log`, `dd_small.log`; J and full-range K second
  derivatives of the 57 atoms):

  | bound | threshold | time | shell quartet orbits | largest change of a block |
  |---|---|---|---|---|
  | one density element | 1e-14 (before) | 1856 s | 1.85e9 | |
  | two | 1e-13 (now) | 943 s | 1.06e9 | 7.3e-10 (J 7.9e-10, K 7.8e-11) |
  | two | 1e-12 | 767 s | 8.9e8 | 1.1e-8 |
  | two | 1e-11 | 609 s | 7.2e8 | 9.1e-8 |

  The Coulomb part sets the error: its neglected terms have one sign. The long-range pass at 1e-13: 506 s, 7.1e8
  orbits (1.64e9 before). On the 16-atom radical the bound saves 16-22% at 1e-14 and changes the blocks by 8e-12;
  the gradient's energy-type contraction takes 12.2 s instead of 15.3 (4.5e-11). `MAKE_H1_TOL` 1e-12: 26.0 and
  52.2 s instead of 32.8 and 64.1 s for the two atoms, matrices within 1.3e-10. Both thresholds at 1e-12 with the
  old bound moved the Hessians of the two small molecules by 1.5e-11 and 1.0e-11, at 1e-10 by 2.8e-9 (frequencies
  below 5e-5 cm^-1; `tol_scan_*.log`).
- **The XC Fock derivative, 2119 s** (`xc_h1_big.log`): the products of the 342 kernel potentials with the
  occupied orbitals 1470 s (about 220 Gflop/s: their cost is that of 342 sets x 1.8 M points x the AOs on a
  block x 131 orbitals), the points of each atom 206 s, the gradient-type terms about 330 s.
- **The solvent's memory** (`mem_solvent_h1_*.log`, 8 threads): the Fock derivative stopped at 21-23 GB while the
  list of block results grew by 0.6 GB every 50 ms; now 6.7 GB at its peak and 125 s. Its terms agree with the
  tag's to 5e-15 for C-PCM, IEF-PCM, SS(V)PE and SMD (`solv_cmp.log`, 16 atoms, 6 threads).
- **A step of the search** (`rx_big.log`; the RIJCOSX model with `two_level`, whose cheap model differs in the
  grids only): the SCF from the exact model's density 789 s; a displaced geometry (0.02 Bohr rms per coordinate)
  987 and 1042 s. The second, under cProfile: SCF 843 s (25 potential builds: 11 cycles of the cheap model, 2
  builds of the model, 9 cheap builds between them; SGX's K 439 s, 14 s a build; XC 160 s; the solvent 141 s, 112 of
  them the two passes over the surface integrals of every build; RI-J 67 s; VV10 43 s; the energy on SGX's larger
  grid 42 s), gradient 199 s (K 99, XC 32, RI-J 20, VV10 15, solvent 30). No single term to fix: the count of
  builds times a K-dominated build. A search of 50 steps is 14 h, more than its two Hessians.

**The two small workflows end to end** (10 threads, `max_memory` 12000; `small_*_pushed.log`, `small_*_final.log`):

| seconds | radical, tag | radical, now | closed shell, tag | closed shell, now |
|---|---|---|---|---|
| exact gradient | 19.2 | 17.5 | 23.1 | 17.8 |
| **Hessian** | **627.8** | **442.9** | **400.0** | **349.0** |
| second derivatives at fixed orbitals | 208.8 | 204.5 | 190.6 | 179.3 |
| - of them the two-electron passes | 56.7 | 45.6 | 65.0 | 48.5 |
| XC Fock derivative | 118.5 | 45.3 | 46.0 | 27.2 |
| VV10 Fock derivative | 24.5 | 4.1 | 27.0 | 3.5 |
| J/K Fock derivative | 35.8 | 35.3 | 30.5 | 29.9 |
| CPHF | 227.8 (7 responses) | 142.3 (7) | 91.9 (5) | 97.0 (5) |
| - K of the response | about 170 (two passes on AO matrices) | 32.3 | | 18.1 |

The radical with RI-J in the response: 423.6 s; in def2-SVP (161 functions) 207.3 s.

**`examples/wb97mv_ts.py` with its switches** (`ts_example_variants.log`; HCN <-> HNC, and H + H2 as a doublet;
steps of the search with step 0):

| | HCN: steps | frequencies, cm^-1 | H + H2: steps | frequencies, cm^-1 |
|---|---|---|---|---|
| as it is | 14 | -1114.6, 2110.5, 2664.7 | 5 | -1039.7, 902.4 (2), 2072.9 |
| `SGX_RESPONSE` | 14 | -1114.6, 2110.5, 2664.7 | 5 | -1039.9, 902.4, 2072.9 |
| `START_HESSIAN_BASIS = 'def2-svp'` | 13 | -1114.6, 2110.5, 2664.8 | 10 | -1038.5, 902.2, 2073.1 |
| `RIJCOSX` | 10 | -1114.5, 2110.5, 2664.6 | 5 | -1039.8, 902.5, 2072.9 |
| all three | 11 | -1114.8, 2110.5, 2665.7 | 10 | -1038.7, 902.2, 2073.1 |
| all three, SMD water | 9 | -1109.8, 2073.7, 2584.1 | 10 | -1040.6, 881.9, 2070.3 |

- Every run ends at a first-order saddle point. The frequencies differ by up to 1.2 cm^-1 between the runs: by
  where each search stops (exact gradients of 2e-6 to 8e-5 Eh/Bohr there, within geomeTRIC's thresholds, and
  RIJCOSX's saddle point is not the exact model's). At one geometry the response approximations change them by
  0.01 cm^-1 (`hcn_resp.py`: seminumerical K 5e-7 in the Hessian, with RI-J 2e-6).
- A def2-SVP start Hessian cost the H + H2 search five more steps (hydrogen's def2-SVP is 2s1p) and saved HCN one.

### Validation
- **Unit tests** (`tests.log`; `scripts/run_tests.sh pyscf hessian grad sgx solvent` and `... scf dft df tdscf`):
  1119 pass. Five fail, in the tag's tree too: `test_smd_grad.py::test_grad_solvent` (1.17e-4 from its reference,
  tolerance 1e-4) and four of `test_tdrks.py` that need xcfun. New: `test_hess_jk_energy_dd_screen`,
  `test_jk_energy_per_atom_dd_screen`, `test_row_blocks_threads` (the solvent's block sums on several threads
  against the whole arrays), `test_vnlc_deriv1_kept_kernel_terms`, `ManyDensities.test_get_k_mo_groups`,
  `UKSKnownValues` (`test_h1_split`, `test_vind_mo_chunks`, `test_hcore_deriv2_blocks`,
  `test_grid_motion_owner_mo`); `test_make_h1_screening` checks 1e-14 against no screening and the default to 9
  digits.
- **18 small Hessians against the tag's** (`cmp_final.log`: 9 UKS, 9 RKS; LDA to wB97M-V, SMD, grid response,
  `sgx_response`, RI-J response, two-level SCF): within 4.3e-10 with the old screening and with the defaults.
  Three RKS cases came out 2e-9 to 1e-7 off when run on 5 threads against the tag's 2: their SCFs end 1e-12 apart
  in energy, and the Hessians follow; on 2 threads they agree to 3e-10.
- **The 16-atom radical end to end**: the Hessian within 7.2e-10 of the tag's, frequencies within 1e-4 cm^-1.
- **The solvent's terms** to 5e-15 (above); the UKS response from factors against the AO path to 3e-15 (exact J/K)
  and 2.5e-11 (SGX) for PBE, B3LYP, HSE06, CAM-B3LYP, M06-L and wB97M-V (`test_vind.py` during the work).

### Not done
- **The Hessian of the 57 atoms in one piece with the final code**: the one run of this audit was stopped by the
  guard, and the parts were then measured one at a time (the user: "I'm assuming that your running of each
  individual part individually is accurate enough so no need to run the whole thing").
- **The J/K Fock derivative** (about 30 min at 57 atoms): 57 passes, each over the quartets with a shell of one
  atom; an orbit-based contraction with the derivatives on all four centres would compute 3/4 of the integrals.
- **Direct J for many densities**: 2.4 s a density in its contraction (17 Gflop/s) and a third array per density
  for D + D^T; RI-J is the way at this size.
- **The kernel term of the XC Fock derivative on the response grid** (`second_grids`, roughly a quarter of the
  points): most of its 1470 s; needs its own accuracy measurement. The same for SGX's K contraction with the
  first-order densities screened by magnitude.
- **The VV10 pair kernels** (the density responses' 623 s, the weights' pair terms 442 + 205 s, each response of
  the CPHF 410 s) are matrix products at the machine's rate; the weight derivatives of Becke's partition are not
  sparse (by a rough estimate 1e-3 of the weight from an atom 10 Bohr away).
- **The search step's build count**: starting the two-level scheme with a build of the model at the last
  geometry's density would trade 5 cheap builds for one of the model (about 5%); the solvent's surface integrals
  through the fitting basis of RI-J would take them out of every build (11% of a step), with a gradient to match.
- `PYSCF_TMPDIR`: the laptop's and node2's `/tmp` are tmpfs, so the Fock derivatives a Hessian moves "out of core"
  (3.9 GB here) stay in RAM unless it points to a disk.
- UKS without a solvent or with other functionals was validated on small molecules only; the hyb = 0 class
  (long-range exchange only) has no test: libxc here has no such functional.

## Progress lines of the analytical Hessian, and a quieter CDS term (laptop), 2026-11-25
The user, with a 57-atom Hessian running: "Could you help me understand what is happening after the long range K
derivatives are computed for the hessian? The output becomes sparse at that point", and then: "for the CPU hessian
progress could we have something like the percentage done which is currently active for the integrals? Also I don't
think that at verbose = 4 we need to have every finite displacement geometry printed for the CDS contribution".
At `verbose = 4` only the two integral passes of the second derivatives wrote progress (`scf._vhf.oe_progress`);
everything after them, hours at that size, wrote one line, the CPHF's summary. The SMD term at the end then wrote
6 natm geometries of natm lines each (`Mole.set_geom_` writes every new geometry with `logger.info`) and its
[natm,natm,3,3] array.
- **`lib.logger.Progress(rec, label, total, unit)`**: lines in the integral drivers' form,
  `    XC second derivatives, grid response: 45% of the grid after 31 s` and `...: done in 63 s`, with `Logger.info`.
  Nothing before a loop has run for `logger.PROGRESS_AFTER` = 30 s, then one line at once and one at every
  `PROGRESS_STEP` = 10 percent (both can be set in the PySCF configuration file): a short step prints nothing.
  `blocks(ni.block_loop(...))` counts grid points, `ranges(...)` and `items(...)` chunks and items, and
  `with Progress(rec, label, 0):` times a step without a count. `oe_progress` takes its two settings from there,
  and the counter of another compiled library (`progress`, `unit`).
- **Where** (RKS and UKS; `hobj.verbose` and `mf.verbose` at 4 or more):
  - the XC second derivatives: diagonal terms, pair terms, grid response, each by the grid;
  - the XC Fock matrix derivatives by the grid; the J and K Fock matrix derivatives by the atoms;
  - VV10: the loops of the density derivatives, of the motion of the grid points and of the potentials by the VV10
    grid, and the three compiled pair kernels (`VV10 pair kernel, 48 densities: 47% of the grid after 6 s`) through a
    counter in `lib/dft/nr_numint.c` (`VXC_vv10nlc_hessian_progress`): these lines need the rebuilt libdft, and
    are left out, without an error, with an older library;
  - the CPHF equations: the line of a cycle (`CPHF cycle 1 after 40 s: max residual 0.117931, 48 of 48
    perturbations left`) with `logger.info` once the solver has run for 30 s (it was a debug line), and inside a
    response of many densities its terms: XC, Coulomb and the solvent by the densities, the seminumerical K by its
    grid, the VV10 kernels as above, and a line `response of N densities, exchange: done in T s` for a term that
    took 30 s or more;
  - the solvent's Fock matrix derivatives and second derivatives when they end, the CDS finite differences by the
    atoms.
- **The CDS term** (`solvent/hessian/smd.py::get_cds`): the geometries of its finite differences at `verbose` 6
  and above only, the array too, and one line with its largest element. The same for the geometries in the GPU
  tree (`gpu4pyscf/solvent/hessian/smd.py`).
- **The 16-atom radical's Hessian at `verbose = 4`** (def2-TZVP, SMD, the production settings; 394 s, 10 threads):

  ```
      XC second derivatives, pair terms: 91% of the grid after 30 s
      XC second derivatives, pair terms: done in 32 s
      XC second derivatives, grid response: 45% of the grid after 31 s
      ...
      XC second derivatives, grid response: done in 63 s
      XC Fock matrix derivatives: 91% of the grid after 31 s
      XC Fock matrix derivatives: done in 33 s
      J and K Fock matrix derivatives: 81% of the atoms after 30 s
      J and K Fock matrix derivatives: done in 32 s
      CPHF cycle 1 after 40 s: max residual 0.117931, 48 of 48 perturbations left
      ...
      CPHF cycle 6 after 113 s: max residual 8.17125e-05, 0 of 48 perturbations left
  CPHF: 6 cycles, 213 trial vectors, max residual 8.17e-05
  Cavitation, Dispersion and Solvent structure contribution to the Hessian: largest element 3.385e-02
  ```

  With every line forced (`PROGRESS_AFTER = 0`) a 7-atom radical on the production grids shows the XC, J and K,
  CPHF, solvent and CDS lines in their order, and the radical's VV10 terms those of their loops and of the three
  pair kernels (`VV10 pair kernel, 48 densities: 15% of the grid after 2 s` ... `done in 12 s`).
- **Nothing else changes**: the radical's Hessian with the exact response is the tag's to 3.5e-11 a.u. (energy
  2e-13, gradient 2e-13), in 474 s (489 s before).
- **Tests**: `lib/test/test_logger.py` (new, 4), `hessian/test/test_rks.py::test_progress_lines` (none for a small
  molecule, the lines when forced, the same Hessian), `solvent/test/test_smd_hessian.py::test_cds_output`; the
  suites dft, scf, df, grad, hessian, tdscf, solvent, sgx, lib: 1282 passed, the 5 known failures (4 xcfun tests of
  test_tdrks, test_smd_grad's tolerance). GPU: test_smd_hessian 16 (1 new).
- **Not covered:** a step's first 30 s; inside the compiled grid-motion term of the XC Fock derivative and inside
  one atom's pass of the J and K Fock derivative; the direct J of a response beyond its chunks of densities (three
  at 57 atoms); the gradient's CDS array, still written with `logger.info` (natm lines a gradient).
- `scripts/gpu_setup.sh --python EXE` (or `PYTHON=`): the interpreter of the GPU venv, for machines whose python3
  is 3.14, for which the pinned CuPy 13.4.1 has no wheel (the user's report); checked for syntax only.
- **Commits:** pyscf `perf` cb615f9ea (`lib.logger.Progress`), 46248da91 (the Hessian's steps), 73321c396 (the CDS
  term), tag and pin `perf-2026-11-25b`; gpu4pyscf `perf` a3f43c16, merged into `exp/prim-screen` a963519f, tag and
  pin `perf-2026-11-25b`; pushed on 2026-11-25 at the user's word ("Please commit and push"). One C file changed
  (`lib/dft/nr_numint.c`): rebuild with `cpu_setup.sh` for the VV10 kernels' lines.

## GPU4PySCF, part 36: what the CPU tree gained since perf-2026-11-03, on the GPU (node1), 2026-11-21/22
The user, after the read-only audit of 2026-11-21 (gpu4pyscf had not moved since part 35; the CPU tree had gained the
two-level SCF, the solvent rewrites, the residual CPHF solver, RIJCOSX): "The GPU on node1 is now available so we can
begin modifying the GPU4PySCF with what you found wasn't yet ported from the CPU code". This part does the energy and
gradient path of the production settings; the Hessian items stay open (the user avoids Hessians for now).
- **Workload:** caffeine, wB97M-V, XC grid (99,590), VV10 grid (50,194), SMD water (5525 surface points), def2-SVP
  (246 functions), def2-TZVP (494) and, at the end, def2-TZVPD (614), conv_tol 1e-10; the GTX 1650 Super at
  1860-1905 MHz (it boosts these days), everything a 1650 Super number. The production size (NAD+, 1916 functions,
  14,934 surface points) does not fit the 4 GB card: K's factors alone need 3.6 GB while they are made.
- **Tools:** `bench/gpu/prod_parts.py` (the job with every part timed between device synchronizations, inclusive and
  exclusive; `--set two_level=True`), `rsh_grad_passes.py`, `two_level_check.py`, `rsh_hess_ejk.py`,
  `pcm_grad_proto.py`, `pcm_int_proto.py`; node1 `scratch/p36_{base,a,b,c,d,e,f,tests}.sh`, baseline tree
  `scratch/tree_p35`.
- **Data:** `bench/results/node1/p36_ports.txt`.

### Where the time went before (part 35's build)
| | def2-SVP | def2-TZVP |
|---|---|---|
| SCF, 14 cycles (15 Fock builds) | 127.0 s | 379.7 s |
| - VV10 on (50,194): pair sums / the rest | 60.0 / 2.9 s | 62.2 / 7.1 s |
| - XC on (99,590) | 32.9 s | 92.1 s |
| - K (one pass of 2n roots) | 16.0 s | 164.3 s |
| - J | 3.2 s | 26.8 s |
| - solvent (surface build 3.4 s, the two integrals per cycle) | 11.6 s | 26.3 s |
| gradient | 15.4 s | out of memory after 76 s |
| - two-electron derivatives (two passes) | 5.29 s | 58.2 s |
| - VV10 pair sums, again / XC | 4.04 / 1.89 s | 4.15 / 3.19 s |
| - solvent: integrals, solver term, and three repeats of the SCF's charges | 2.21 + 1.66 s | 6.41 + 4.6 s |

- With the production grids the grid terms are 3/4 of a def2-SVP cycle and still 42% at def2-TZVP, where K is 43%.
- The def2-TZVP gradient died in the SMD solver term: its [3,n,n] derivative arrays of D and S (1.46 GB) next to the
  SCF's dense S, D and LU factors (0.73 GB), on a 4 GB card.

### The changes (gpu4pyscf `perf` 15160e0, c5b7c09, c219fa7, 8a50179, 24e1808, merged into `exp/prim-screen` 22ab82f; pushed on 2026-11-22 as tag `perf-2026-11-22`)
1. **The gradient reuses what the last SCF cycle evaluated** (exact).
   - `solvent/pcm.py`: `_get_vind` records the density of its charges (`_intermediates['dm']`); the gradient and
     Hessian functions asked for that key at 7 places and nothing ever set it, upstream included, so each of
     `grad_qv`, `grad_solver`, `grad_nuc` evaluated the potential and the charges again. `has_intermediates_for`
     replaces the 7 copies of the test. `_get_vind` itself returns its kept energy and potential for the density of
     its last call.
   - `dft/numint.py` `_vv10nlc(..., memo=ni)`: the last result is kept on the NumInt object (7 numbers per VV10 grid
     point) and returned for the same points, weights, parameters and bit-identical density; the gradient's density
     on the VV10 grid is that of the SCF's last cycle bit for bit.
2. **The solvent's memory.** `_factorized_K` assembles K with three n x n arrays at most (six before) and only its LU
   factors stay (S and D were kept too: 3 n^2 -> n^2). D and S act on vectors from the surface data
   (`left_multiply_D`, `left_multiply_S`); `_Intermediates` builds both on the first read of `['D']` or `['S']`
   (the Hessian, the TDDFT A/B matrices, R applied to many vectors). The solver term of the gradient uses the
   on-the-fly products for dD and dS in every mode: no [3,n,n] arrays. At the NAD+ surface (14,934 points) that is
   1.8 GB kept instead of 5.4, and no 10.7 GB in the gradient.
   - Cost on this card: R on a vector takes 66 ms instead of 5 (D applied from the surface, 2 per cycle: +2 s per
     SCF), the solver term 0.69 s instead of 0.25 s.
3. **Range-separated hybrids' gradients: two passes of n roots** (exact). `grad/rks.py` `_jk_energy_per_atom`:
   J + hyb K of the full range, then (alpha - hyb) K_LR, instead of J + alpha K and then (hyb - alpha) K_SR with 2n
   roots; for functionals with one range alone, J by itself (the J engine) and one pass of that range. The same in
   the Hessian's second-derivative term (`hessian/rks.py`, `uks.py`).
   `jk_energy_per_atom` now takes `lr_factor`/`sr_factor` (the kernels always did): the shared-memory scheme follows
   the kernel's omega instead of the molecule's, and a mixed pass screens with the full-range bounds.
4. **Two-level SCF** (`scf/two_level.py`, `mf.two_level = True`, off by default), the CPU tree's scheme with the
   cheap model that exists on a GPU: the same J, K and solvent terms, XC and VV10 on grids of levels 1 and 0.
   - A reference therefore costs the XC and VV10 terms on the model's grids only: `get_veff` with an unchanged
     density takes J and K from the last potential and launches nothing.
   - Every cycle still builds J and K, so the cycle count is what matters. The first reference comes when the cheap
     model is converged to `two_level_conv_tol` = 1e-5 only, and the DIIS history continues across references
     (`_KeepsDensities.add_to_fock`: the constant correction is added to the stored Fock matrices and their error
     vectors follow exactly, each density being kept next to its Fock matrix); the micro cycles stop at the SCF's own
     thresholds.
   - For plain RKS and UKS, with density fitting and solvents; other variants run the plain SCF. `max_cycle`
     bounds the cheap model's cycles and the micro cycles together.
5. **The solvent gradient's integral term in one pass** (exact). `grad_qv` took the derivatives of the surface
   charges' integrals from two passes of the int3c1e (gint) kernels, the first through a [3,nao,nao] matrix. For a
   symmetric density it now calls the kernel of the density-fitted Coulomb gradient (`sum_ejk_int3c2e_ip1`) with
   the charges as the auxiliary vector, one center each; the charges' own derivatives come from translational
   invariance. The TDDFT gradient's non-symmetric densities keep the old path.

### Measured
- **Pass structures of a range-separated gradient** (`rsh_grad_passes.py`, wB97X, caffeine, at the converged
  density, best of 2 after a warm call; NAD+ once, no warm call):

  | pass | caffeine def2-SVP | caffeine def2-TZVP | NAD+ def2-SVP (754 functions) |
  |---|---|---|---|
  | J + alpha K, full range (Rys) | 1.889 s | 20.99 s | 24.57 s |
  | J + hyb K, full range | 1.887 s | 20.98 s | 24.50 s |
  | K alone, full range | 1.848 s | 20.34 s | 19.21 s |
  | J alone, the J engine | 0.459 s | 4.09 s | 6.50 s |
  | K_SR, 2n roots | 3.371 s | 37.65 s | 25.60 s |
  | K_LR, n roots | 1.784 s | 19.01 s | 17.84 s |
  | K of alpha erf + hyb erfc in one pass, 2n roots | 3.467 s | 38.53 s | 36.58 s |
  | **A** (before): (J + alpha K) + K_SR | 5.260 s | 58.64 s | 50.17 s |
  | **B** (now): (J + hyb K) + K_LR | 3.671 s (0.70) | 39.99 s (0.68) | 42.34 s (0.84) |
  | **C**: J engine + the one-pass K | 3.926 s (0.75) | 42.62 s (0.73) | 43.08 s (0.86) |
  | D: J engine + hyb K + K_LR | 4.091 s | 43.45 s | 43.56 s |
  | E: J engine + alpha K + K_SR | 5.678 s | 62.08 s | 51.31 s |

  - For caffeine J rides along free in a Rys J + K pass (1.89 against 1.85 s), so the J engine's 0.46 s is extra
    wherever a full-range K pass exists; the one-pass mixed kernel costs 1.88 full-range passes, two n-root passes
    1.97, and the difference does not pay for the J engine.
  - At NAD+ the short-range pass is 1.33 K passes instead of 1.82: its distance screening starts to remove
    quartets, and J in the Rys pass costs 5.3 s. B is still ahead (0.84); the old structure would win only where
    K_SR falls below K_LR, well beyond this size.
  - The sums agree with A's to 6e-11 (B) and 2.6e-10 (those with the J engine, whose J is the more accurate one),
    def2-TZVP 1.4e-10 and 9e-10, values up to 31.

- **End to end** (caffeine, wB97M-V, (99,590)/(50,194), SMD water; one run each, 1860-1905 MHz; "exact changes"
  is everything but `two_level`):

  | | def2-SVP before | exact changes | + two_level | def2-TZVP before | exact changes | + two_level |
  |---|---|---|---|---|---|---|
  | SCF | 127.0 s | 131.1 s | **53.3 s** | 379.7 s | 382.1 s | **272.5 s** |
  | - cycles / references | 14 | 14 | 14 / 2 | 14 | 14 | 15 / 2 |
  | - K | 16.0 | 16.3 | 16.2 | 164.3 | 164.5 | 173.5 |
  | - J | 3.2 | 3.2 | 3.2 | 26.8 | 26.9 | 28.3 |
  | - XC: model's grid / coarse | 32.9 | 33.4 | 4.6 / 4.9 | 92.1 | 92.2 | 12.5 / 15.2 |
  | - VV10: model's grid / coarse | 62.9 | 64.1 | 8.5 / 1.8 | 69.3 | 69.4 | 9.3 / 2.9 |
  | - solvent | 11.6 | 13.7 | 13.6 | 26.3 | 28.2 | 29.8 |
  | gradient | 15.44 s | **7.42 s** | 7.37 s | out of memory (> 76 s) | **47.1 s** | 47.1 s |
  | - two-electron derivatives | 5.29 | 3.70 | 3.67 | 58.2 | 39.8 | 39.8 |
  | - VV10 / XC | 4.33 / 1.89 | 0.30 / 1.90 | 0.29 / 1.89 | 4.66 / 3.19 | 0.51 / 3.19 | 0.51 / 3.19 |
  | - solvent | 3.85 | 1.45 | 1.45 | (9.6 until it failed) | 3.42 | 3.42 |
  | SCF + gradient | 142.4 s | 138.5 s | **60.7 s** | | 429.2 s | **319.6 s** |
  | GPU memory pool, peak | 425 MiB | 430 MiB | 408 MiB | 588 MiB at the failure | 565 MiB | 452 MiB |

  - The plain SCF is 2-4 s slower than before: D applied from the surface data (2 s) and the clock.
  - The two-level SCF takes the plain SCF's cycles (one more at def2-TZVP) and two evaluations on the model's
    grids; its def2-TZVP gain is smaller because K, which it does not touch, is 43% of the plain cycle there.
  - The def2-TZVP gradient of the "exact changes" column is the two-level run's (the same code and density to
    9e-7); the plain run of that column was timed before item 5 (50.7 s with the old integral term).

- **Two-level convergence** (def2-SVP; the plain SCF takes 14 cycles):

  | first reference when the cheap model is at | micro thresholds (energy, gradient) | cycles | references | SCF |
  |---|---|---|---|---|
  | 1e-6 | 0.1, 0.3 | 9 + 7 | 2 | 57.7 s |
  | 1e-6 | 1, 0.7 | 9 + 6 | 2 | 55.7 s |
  | 1e-5 | 1, 0.7 | 8 + 6 | 2 | 53.6 s |
  | 1e-4 | 1, 0.7 | 6 + 8 | 2 (the second passes at 9.97e-11 of 1e-10) | 53.6 s |

  With the reference at 1e-6 the correction (an orbital gradient of 7.6e-4, twice the cheap model's own at that
  point) sets the iterations back by one; at 1e-4 the energy predicted for the second reference is 6.6e-10 off.
- **Exactness.** The exact changes: E to 2.3e-13 Eh, gradient to 6.8e-11 Eh/Bohr (def2-SVP). Two-level against the
  plain SCF: E within 1.2e-11 (def2-SVP) and 5.9e-12 Eh (def2-TZVP); gradients within 8.8e-7 Eh/Bohr, two SCFs
  converged to the same thresholds by different paths. `two_level_check.py`, 16 cases on water (RKS/UKS, pure to
  range-separated, VV10, DF, C-PCM, IEF-PCM, SMD, level shift): |dE| <= 7.4e-13, gradients within 1.5e-7, 2
  references each; 5 on benzene: |dE| <= 3.3e-11, gradients within 8.4e-7 (wB97M-V in SMD on the default grids
  37.0 -> 13.4 s, the UKS cation 52.7 -> 16.6 s: GPU4PySCF's default VV10 grid is level 3).
- **Unit tests** (the modified tree; `p36_tests.sh`): test_two_level (new, 19), test_scf_reuse (new, 8), and
  upstream's test_pcm, test_pcm_grad, test_smd, test_smd_grad, test_pcm_lowmem, test_pcm_lowmem_grad, test_pcm_tdscf,
  test_pcm_tdscf_grad, test_pcm_hessian, test_smd_hessian, test_rks_grad, test_uks_grad, test_rhf_grad,
  test_uhf_grad, test_vv10_grid, test_grid_response, test_level_shift_grad, test_lowmem_grad, test_geomopt, test_rks,
  test_uks, test_numint, test_rks_lowmem, test_rhf, test_uhf, test_scf_jk, test_jk_one_pass, test_rks_hessian and
  test_uks_hessian all pass.
  - test_scf_reuse first failed for UKS: its SCF evaluated the VV10 density from the density matrix (get_veff
    stripped the orbitals) and the gradient from the orbitals, so the two were not bit-identical and the potential
    was evaluated again. `dft/uks.py` now passes the orbitals on.
- **The solvent gradient's integral term** (`pcm_grad_proto.py`): 1.95 -> 0.64 s (def2-SVP), 6.35 -> 2.54 s
  (def2-TZVP), plus 0.11-0.14 s of set-up; -2 times the kernel's two outputs equals the old term to 2.8e-14.
- **The Hessian's second-derivative J/K term** (`rsh_hess_ejk.py`, benzene def2-SVP): wB97X 8.12 -> 5.57 s (UKS
  8.03 -> 5.51 s), CAM-B3LYP 8.12 -> 5.58 s; within 3.1e-10 of the old passes (values up to 5.5).
- **The production basis, def2-TZVPD** (caffeine, 614 functions; the final code, one run each):

  | | plain SCF | two_level |
  |---|---|---|
  | SCF | 727.1 s, 14 cycles | **584.0 s**, 15 cycles, 2 references |
  | - K | 385.4 s (53%) | 408.9 s (70%) |
  | - J | 70.1 s | 74.3 s |
  | - XC: model's grid / coarse | 157.7 s | 21.2 / 24.7 s |
  | - VV10: model's grid / coarse | 75.1 s | 10.1 / 3.5 s |
  | - solvent | 37.6 s | 39.8 s |
  | gradient | 107.8 s | 107.8 s |
  | - two-electron derivatives | 98.1 s (91%) | 98.2 s |
  | GPU memory pool, peak | 642 MiB | 530 MiB |

  - E within 3.8e-11 Eh, gradients within 7.9e-7 Eh/Bohr. A K build is 25.6 s against 11 s on def2-TZVP, and J
    4.6 s against 1.8 s: the diffuse functions. The two-level SCF gains 1.25x here.
  - The CPU tree on the laptop (10 threads; "Caffeine in SMD water end to end" above) takes 180 s for its two-level
    SCF of the same job and 174 s for the gradient: its cheap model has RI-J and seminumerical K, this one 16 exact
    K builds.
- **An anion with diffuse functions** (H2PO4-, def2-TZVPD, 221 functions, same grids and SMD): the plain SCF takes
  72.9 s, 52.7 s of it K (72%; 4.4 s per build, four times caffeine/def2-SVP's at about the same size), the
  two-level SCF 62.0 s with the same 12 builds and 2 references, E within 7.6e-12 Eh. The gradient takes 15.2 s.
- **Surface integrals of the SCF through the 3-center J engine** (`pcm_int_proto.py`, not built): the potential at
  the charges 1.05-1.09x, the Fock matrix of the charges 1.5-1.6x faster than `int1e_grids`, equal to 8e-14; 2% of
  the two-level def2-TZVP SCF.
- **NAD+ needs 40 SCF cycles** in the pass timings (wB97X/def2-SVP, gas phase, MMFF geometry): CPU PySCF takes 41
  for the same case, so it is the case and not the GPU code (in SMD water with def2-TZVPD the CPU run took 13).

### What is left of the time
- def2-TZVPD two-level SCF, 584 s: K 409 s (70%), J 74 s, XC 46 s, solvent 40 s, VV10 14 s. Gradient 108 s: the
  two-electron derivatives 98 s (91%).
- def2-TZVP two-level SCF, 273 s: K 174 s (64%), solvent 33 s, J 28 s, XC 28 s, VV10 11 s. Gradient 47 s: the
  two-electron derivatives 40 s (85%), XC 3.2 s, the solvent 3.4 s.
- def2-SVP two-level SCF, 53 s: K 16 s, solvent 17 s (the surface build 3.4 s is an n^3 product and an LU on this
  card's FP64), VV10 on the model's grid at the 2 references 8.5 s, XC 9.5 s.
- So exact K is what remains for hybrids beyond double zeta: the cheap model has none on a GPU (no seminumerical
  exchange; density-fitted K keeps a tensor of 117 GB at NAD+ size).

### Not done
- The Hessian side of the audit: the response build after the CPHF's Krylov solve, the residual solver, the
  solvated CPHF's per-density passes, a coarser VV10 grid for the response.
- `init_guess='pre_scf'`: the two-level SCF's cheap phase is that guess for the grids; a fitted K for it does not
  scale to the production sizes.
- A GPU seminumerical exchange (COSX), the step that would take K out of the cheap cycles.
- Nothing here has run on a datacenter card or at the production size. `scripts/gpu_bench.sh` now runs
  `prod_parts.py` (v1.9.0, the modified tree, its two-level SCF; def2-SVP to def2-TZVPD; `--large` adds NAD+ on
  def2-TZVPD) and the new tests for that day; it sees part 36 once a tag of it is pushed and the pin moved.

## GPU4PySCF, part 37: a seminumerical exchange for the GPU, and the two-level SCF on it (node1), 2026-11-22
The user, after part 36 (exact K was 64-70% of its two-level SCF; the CPU tree's cheap model has RI-J and a
seminumerical K, the GPU had neither): "Please push and then work on COSX". Part 36 went out first (gpu4pyscf tag
`perf-2026-11-22`, pins and README). Upstream GPU4PySCF has no seminumerical exchange (checked at origin/master
4d8962fe, v1.9.1-30), so this is new code: a package `gpu4pyscf/sgx`, Python only (its CUDA kernels are generated and
compiled at run time through `cupy.RawKernel`, as `lib/cupy_helper.py` and `hessian/rks.py` do theirs), so nothing is
rebuilt.
- **Workload:** as part 36: caffeine, wB97M-V, XC grid (99,590), VV10 grid (50,194), SMD water (5525 surface points),
  def2-SVP (246 functions), def2-TZVP (494), def2-TZVPD (614), conv_tol 1e-10; also gas-phase B3LYP and wB97X on the
  default grids, H2PO4- in def2-TZVPD, NAD+ in def2-SVP (71 atoms, 754 functions). The GTX 1650 Super at 1815-1920
  MHz: everything a 1650 Super number. It is a consumer card, bound by its double-precision rate in the integral
  kernels (part 34); the kernels of this part run 8-10 times faster in single precision, which decides several
  things below and need not carry over to a card with fast FP64.
- **Tools:** `bench/gpu/cosx_kernel_check.py` (the kernels against `int1e_grids`), `cosx_kernel_time.py` (by class),
  `cosx_k_check.py` (the driver against a dense reference, PySCF's sgx and the exact K), `cosx_k_time.py` (the steps of
  a K build), `two_level_cosx.py` (plain / two-level variants side by side), `prod_parts.py` (the production-like job,
  every part timed; now also the SGX parts); node1 `scratch/p37_{a,b,c,d,e,f}.sh`.
- **Data:** `bench/results/node1/p37_cosx.txt`; the production-like job's parts in `p37_parts.jsonl`
  (`p37_parts_micro_left_0.1.jsonl`: with `MICRO_LEFT` 0.1).
- **Commits:** gpu4pyscf `perf` 1e9803a8 (the `only_dfj` J), 5266c71a (`sgx`), 5d7e69ea (the two-level SCF),
  merged into `exp/prim-screen` 79c4a633; pushed on 2026-11-22 as tag `perf-2026-11-22b`.

### What it is
K[mu,nu] = sum_g X[mu,g] G[nu,g] with G[nu,g] = sum_sigma A[nu,sigma](g) F[sigma,g] and F[sigma,g] = w_g sum_lambda
D[lambda,sigma] X[lambda,g]: X the AO values on a grid, A[nu,sigma](g) the potential of an AO pair at a grid point.
- **Grid and fit: PySCF's.** The grid is `pyscf.sgx`'s (the ORCA-like one, level 1 by default: 32,256 points for
  caffeine), made on the CPU (0.3 s), sorted by box so that a block of 128 points is compact; the overlap fit is PySCF's
  symmetric one. K equals PySCF 2.14's sgx K to 3.6e-14, and a dense numpy evaluation of the formula to 3.7e-14.
- **The kernels** (`sgx/kernels.py`, one per class of shell pairs (li, lj), per operator and precision): one thread
  takes one grid point and goes through the shell pairs, so the threads of a warp are on the same pair, read its data
  with one load each, and read F and add to G in their own, adjacent columns: no atomics, no stored integrals.
  - Obara-Saika with Boys functions, not Rys roots: the base values of erf(omega r)/r are those of 1/r at theta T
    scaled by theta^(m+1/2), so the operator of a range-separated hybrid, c/r + c' erf(omega r)/r, costs a second
    set of Boys functions and one recurrence (2n Rys roots would double the recurrence). Measured: the mixed kernel
    takes 1.4 times the full-range one in double precision, 1.08 times in single.
  - Boys functions from a table (step 1/8, a 7-term Taylor series for the highest order, downward recursion with
    exp(-T) from the same row; asymptotic form beyond T = 30 + 4 L).
  - The vertical recurrence only, to [e|0] at the center of shell i, summed over the primitive pairs; the horizontal
    one is folded into the contraction: (a|b) = sum_k w(b,k) [a+k|0] with w from the binomial expansion of x_B = x_A +
    AB, so sum_b (a|b) F[b] = sum_k T[k] [a+k|0] with T made from F[b] once per pair and point, and the other side
    likewise. (ff): 164 terms of the vertical recurrence and 400 multiply-adds of the contraction; no integral is
    formed.
  - Generated straight-line code per class (the (ff) kernel is 560 lines), through g functions; primitive pairs and
    shell pairs below 1e-15 / 1e-13 in a bound of their integrals are left out of the lists.
- **The driver** (`sgx/sgx.py`, `SGX.get_k`): F = w D X and K = X G as matrix products in the AO basis, F and G
  through the sorted mol's transformations (`apply_C_dot`, `apply_CT_dot`) to the Cartesian functions the kernels
  work in; in batches of grid points sized by the free memory. `kernel_dtype = 'float'` runs the kernels and the two
  matrix products in single precision.
- **`mf.COSX()`** (`sgx.cosx`): the approximate model, K seminumerical and J unchanged (the J engine, or density
  fitting below it). Energies only: gradients and Hessians raise.

### The kernels and the K build, measured
- **Against libcint** (CH2O, 400 points at and near the nuclei and far, random F): 3.1e-13 relative through f
  functions, 2.8e-13 through g, for 1/r, erf(omega r)/r and the mix; single precision 6e-7 to 7e-6.
- **By class** (caffeine def2-TZVP, 32,256 points, every pair on every block; seconds):

  | | (ss) | (ps) | (pp) | (ds) | (dp) | (dd) | (fs) | (fp) | (fd) | (ff) | all |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | shell pairs / primitive pairs | 4066 / 10605 | 4480 / 11387 | 1255 / 3198 | 2379 / 4207 | 1324 / 2174 | 375 | 1162 / 1965 | 648 / 1047 | 356 | 93 | 16138 / 35407 |
  | double, 1/r | 0.097 | 0.190 | 0.121 | 0.137 | 0.168 | 0.071 | 0.115 | 0.136 | 0.108 | 0.052 | 1.196 |
  | double, mixed | 0.176 | 0.346 | 0.175 | 0.207 | 0.210 | 0.080 | 0.154 | 0.160 | 0.117 | 0.055 | 1.678 |
  | single, 1/r | 0.013 | 0.021 | 0.013 | 0.020 | 0.024 | 0.009 | 0.025 | 0.015 | 0.013 | 0.004 | 0.155 |
  | single, mixed | 0.017 | 0.025 | 0.013 | 0.020 | 0.024 | 0.009 | 0.025 | 0.016 | 0.013 | 0.004 | 0.167 |

  In double precision a primitive pair on a point costs 0.29 ns for (ss) to 17 ns for (ff), roughly what the
  operation counts of the formulas give at the FP64 rate this card showed in part 34 (59 GFLOP/s at 1530 MHz). Single
  precision is 7.7 times faster (1/r) and 10 times (mixed).
- **A K build** (converged densities; SGX level 1; the exact K is a full build of GPU4PySCF's Rys kernels):

  | | points | seminumerical, double | single | exact K | error of K, of the exchange energy |
  |---|---|---|---|---|---|
  | caffeine def2-TZVP, B3LYP | 32,256 | 1.47 s (kernels 1.21, the two products 0.24) | 0.21 s | 8.70 s | 5.7e-05, +1.1e-05 Eh |
  | caffeine def2-TZVP, wB97X (mixed operator) | 32,256 | 1.95 s | 0.22 s | 14.83 s | 4.5e-05, +5.7e-06 |
  | the same on level 2 | 71,205 | 4.33 s | | 14.82 s | 7.2e-06, +1.4e-06 |
  | caffeine def2-TZVPD, wB97X | 32,358 | 3.07 s | 0.39 s | 32.8 s | 4.4e-05, -8.8e-06 |
  | NAD+ def2-SVP (71 atoms, 754 functions), wB97X | 92,314 | 8.3 s | 0.97 s | 18.6 s | 5.4e-05, +1.1e-05 |

  - Against the exact K: 6-11 times faster in double precision for caffeine, 40-84 times in single.
  - NAD+ shows the limit of evaluating every pair on every block: the exact K screens its quartets by the density
    and grows more slowly with the molecule, so the double-precision build is only 2.2 times faster there (single:
    19 times). A screening that is safe for the potential (below) is what a larger molecule would need.
  - Grid on the CPU and overlap fit: 0.3 s for caffeine, 1.5 s for NAD+, once per SCF.
- **Accuracy by grid level** (CH2O def2-TZVP, PBE0 density; exchange energy against the exact K): level 0 -5.4e-05
  Eh, level 1 +1.5e-05, level 2 +2.3e-06, level 3 -4.1e-07; for wB97M-V's operator -1.8e-05, +1.2e-06, +4.4e-07,
  -7.3e-08. Single precision changes these by 2e-07 to 8e-07.
- **`mf.COSX()` alone** (caffeine def2-SVP B3LYP, 15 cycles as the exact SCF): level 1 +1.25e-05 Eh in 15.5 s
  against 20.1 s; level 2 -1.2e-06 Eh in 23.2 s; level 1 in single precision +1.9e-05 Eh in 10.6 s (its first build
  is of the whole density, whose rounding stays in the energy).

### Density screening: measured, unsafe, removed
The CPU tree screens each shell pair on each batch of points by a bound of the exchange energy it carries there,
q_ij f_i f_j with f the weighted norms of F of the two shells (for a change of the density, q_ij (f_i F_j + F_i f_j)
with the norms F of the full density). Built here first (`block_lists`, per block of 128 points).
- **What it saved** (caffeine def2-TZVP, double precision, 1.46 s unscreened): at a tolerance of 1e-11, 81% of the
  pairs on blocks kept in a full build (1.32 s) and 47-65% in the late incremental ones (0.91-1.13 s), with 1e-11 to
  3e-10 Eh left out in all (the tolerance is per pair and block: 10 to 25 of them add up).
- **What broke:** the production-like job took 46 cheap builds where 16 do, and `mf.COSX()` alone converged to an
  energy 7e-2 Eh off. The initial-guess density has no d components, so the norms of F of the d shells are zero, the
  energy bound of every pair with a d shell is zero, and its part of G (sum_s (d s|g) F[s,g], not small: 3e-2) never
  enters the Fock matrix, and the incremental builds never bring it back. An energy bound cannot screen a potential:
  the Fock matrix needs the elements the current density does not weight. (Two wrong turns first: "the screening's
  noise stalls the micro cycles", then the norms of the full density being kept per batch of grid points while the
  batches follow the free memory, which was a real defect and whose repair changed nothing. The d shells showed
  when the screened and unscreened builds were compared outside the SCF, density by density and class by class.)
- **Why it was dropped rather than repaired:** the safe form is a bound of the matrix elements (q_ij times the
  larger of the two norms), which has one small factor where the energy bound has two and would keep far more (not
  built, not measured); and in single precision the kernels are 0.2-0.3 s of a cheap cycle of 5-9 s. The kernels
  still take per-block pair lists (`contract(..., lists=)`, tested); nothing makes any.

### The two-level SCF with it
`scf/two_level.py`. Part 36's cheap model built the model's own J and K in every cycle; now, for a hybrid,
- **K of the cheap model is the seminumerical one** (`two_level_sgx_level` = 1, on by default; `None` for part
  36's), in single precision (`two_level_sgx_dtype` = 'float'). Single precision is safe here by construction: every
  build after the first is of the change of the density (`get_veff`'s incremental path), so its rounding falls with
  the change, and what the first build's rounding leaves in the cheap potential cancels in V_cheap[D] -
  V_cheap[D_ref].
- **A reference builds the model's own K**, as the change from its K of the last reference density (`_own_jk`). J
  stays shared: `rks.get_veff` and `uks.get_veff` now tag the exchange part of their potential (`vk`) next to `vj`,
  so that J = vj + vk comes out of the cheap potential to rounding, however the seminumerical K was accumulated.
- **Micro cycles until the second-order bound** (`MICRO_LEFT` = 0.5): where a reference builds J or K it costs far
  more than a micro cycle, and the references that failed did so by little (def2-SVP with a fitted J: 2 |g|^2/gap
  = 1.08e-10 against conv_tol 1e-10 and E - predicted = -2.7e-10: a third reference; without the fit it passed by the
  prediction alone, with 1.12e-10 left). The micro cycles now go on until the energy left in their gradient is below
  half of conv_tol. A tenth was measured too: a micro cycle more (3% of the SCF), the same references and energies.
- **Optionally a fitted J** (`two_level_auxbasis`, off by default): `_FittedJ` puts `df_jk.get_j` (the 3-center J
  engine, no stored tensor) under `rks.get_veff`'s incremental builds (`density_fit()` replaces `get_veff` by one
  that builds the whole potential every cycle and tags nothing); a reference then builds the model's J too, also as
  a change. The fit has to be good: with PySCF's even-tempered `aug_etb` 2 references, with def2-universal-jfit a
  third at def2-SVP and def2-TZVP, with def2-universal-jkfit a third at def2-TZVP.
- **Fixed on the way:** `df_jk._DFHF.get_jk` called `with_df.get_jk(mol, dm, hermi, with_k=False)` for `only_dfj`
  (mol in the place of dm; the audit's open item, upstream #1004).

### Results (GTX 1650 Super; `bench/results/node1/p37_cosx.txt`)
- **The production-like job, SCF** (caffeine, wB97M-V, (99,590)/(50,194), SMD water, conv_tol 1e-10; the plain SCF
  and part 36's two-level SCF from part 36's tables):

  | SCF | plain | two-level, part 36 | two-level, seminumerical K | and a fitted J (`aug_etb`) |
  |---|---|---|---|---|
  | def2-SVP | 131.1 s | 53.3 s | 42.5 s | 41.2 s |
  | def2-TZVP | 382.1 s | 272.5 s | 129.6 s | 111.7 s |
  | def2-TZVPD | 727.1 s | 584.0 s | 246.1 s | 192.1 s |
  | H2PO4- def2-TZVPD (221 functions) | 72.9 s | 62.0 s | 19.4 s | 18.2 s |
  | cheap builds, references (def2-TZVP) | 14 cycles | 16, 2 | 16, 2 | 16, 2 |
  | E - E(plain), def2-SVP / TZVP / TZVPD / H2PO4- | | -2e-12 / -5e-12 / +3.8e-11 / +7.6e-12 | -2.2e-11 / +8.7e-11 / +1.66e-10 / -3.1e-11 | -1.2e-10 / +5.4e-11 / +1.1e-10 / +1.5e-11 |
  | largest change of the gradient (Eh/Bohr) | | 8.8e-07 / 8.9e-07 / 7.9e-07 / 1.4e-07 | 9.1e-07 / 8.7e-07 / 3.2e-08 from part 36's two-level run / 2.1e-07 | |

  - Against the plain SCF of caffeine: 3 times with the seminumerical K, 3.2 to 3.8 with the fitted J too. Against
    part 36's two-level SCF: 1.3 times at def2-SVP, 2.1-2.4 at def2-TZVP and def2-TZVPD, 2.4-3.0 with the fitted J.
  - The energies are within 1.7e-10 Eh of the plain SCF's at conv_tol 1e-10 (def2-TZVPD the largest; the tests at a
    reference accept up to conv_tol of energy left, and the plain SCF has its own remainder). The gradients differ as
    those of two SCFs at the same thresholds do. The gradient itself is unchanged: 7.4, 46.8 and 107.3 s.
- **Gas phase, default grids** (caffeine def2-TZVP; plain, seminumerical K, and the fitted J too): B3LYP 151.0 s,
  60.2 s, 39.1 s (2 references, E within 2e-11); wB97X 217.5 s, 80.5 s, 61.7 s (3 references, E within 8e-11).
  - wB97X takes a third reference with part 36's cheap model as well (223.9 s there): on the level-1 XC grid the
    cheap model's energy is 5e-4 Eh from the model's, the first reference finds |g| = 4.4e-3, and the second, after
    micro cycles converged to 6e-7, finds 1.4e-5 with the energy 2.5e-8 from its prediction. The XC grids' difference,
    not the K.
- **Where the def2-TZVPD SCF is now** (two-level, 16 cheap builds, 2 references; seconds):

  | part | seminumerical K: 246.1 | with the fitted J: 192.1 |
  |---|---|---|
  | J | 76.1 (16 builds of the J engine) | 22.2 (16 fitted, 10.4; the model's own at the 2 references, 11.8) |
  | the model's own K at the 2 references | 62.2 | 62.3 |
  | XC on the cheap grid (16) / on (99,590) (2) | 24.8 / 21.1 | 24.8 / 21.1 |
  | solvent: the two surface integrals per cycle, R, the surface | 16.1 + 18.0 + 2.1 + 3.5 | the same |
  | VV10: pair sums / the rest | 9.9 / 3.7 | the same |
  | seminumerical K (16 builds) | 6.9 | 7.0 |
  | diagonalization, DIIS, the rest | 1.5 | 1.5 |

  - The cheap model's K went from 409 s (70% of part 36's SCF) to 6.9 s. What it left: the model's own K at the two
    references (62 s together, where one full build takes 32.8 s for wB97X in the gas phase: building the second
    as a change of the density gains little from the Rys kernels' screening), XC, the solvent's surface
    integrals, J.
- **Memory:** pool peak 576 MiB at def2-TZVPD (563 MiB for the plain SCF), 761 MiB with the fitted J.

### Unit tests (node1, the final files)
All pass, 367 tests in 25 files (4 skipped): `test_sgx` (18, new: the kernels against libcint through g functions,
K against a dense evaluation, PySCF's sgx and the exact K, batches and pair lists, `mf.COSX()` for RHF, RKS, UKS,
wB97X, a solvent and a fitted J), `test_two_level` (48: part 36's 19, its 14 models with the old cheap model set by
hand; the seminumerical K for 9 models in both precisions, the fitted J for 7, the models the options apply to, a
gradient), and the suites of
what was touched: `dft` test_rks, test_uks, test_rks_lowmem; `grad` test_rks_grad, test_uks_grad, test_scf_reuse;
`solvent` test_pcm, test_smd, test_pcm_grad, test_smd_grad; `df` test_df_jk, test_df_rks, test_df_uks, test_df_rhf,
test_df_rks_grad; `scf` test_addons, test_rhf, test_uhf, test_scf_jk, test_jk_one_pass, test_scf_j_engine; `hessian`
test_rks_hessian, test_uks_hessian.

### Not done
- **A gradient for `mf.COSX()`**, and its energy on a larger grid after the SCF (the CPU tree's
  `grids_level_energy`): the exact gradient is untouched by this part, and with the SCF at 192-246 s it is the next
  wall of an optimization step at def2-TZVPD (107 s, 91% of it the two-electron derivatives). A seminumerical K
  gradient would be an approximation (the CPU tree's: 1e-4 Eh/Bohr).
- **The second reference's K without the Rys kernels.** E[D2] needs K[D2] only through tr(D2 K[D2]) = tr(D1 K[D1]) +
  2 tr(dD K[D1]) + tr(dD K[dD]): with the exact K[D1] kept, only the last term, second order in the change of the
  density, takes K[dD], and a seminumerical K[dD] is off by a fraction of 1e-4 of it. The orbital gradient at D2
  would be known to that fraction of K[dD] as well, which its test can live with. One build of the Rys kernels per
  SCF instead of two: about 30 of the 192 s at def2-TZVPD. Not measured, and it puts an approximation, however
  small, into the model's own energy: not taken without asking.
- **The solvent's surface integrals through kernels of this kind** (potential of the density at the surface points,
  matrix of the surface charges: the J-type contractions of the same integrals, with a Gaussian exponent per point):
  each of the two takes 1.0-1.1 s per cycle at def2-TZVPD for 5525 points (34 of the 192 s), about twice the cost
  per point of the K kernels here in double precision, which also contract.
- **Screening for larger molecules:** every pair on every block is right for caffeine and loses to the exact K's
  density screening with size (NAD+ def2-SVP: 8.3 s against 18.6 s in double precision). A bound of the matrix
  elements, per block, is the safe form.
- **Other cards:** one thread per grid point gives 32,000 threads for caffeine, enough for this card's 20 SMs; a
  card with many more may want several threads per point, which needs atomics on G or a split of the pair lists.
  And where single precision gains less than here, the double-precision cost per pair matters more (not tried:
  pairs grouped by their first shell, to halve the reads and writes of G).
- **The XC grid of the cheap model for functionals that need a finer one** (wB97X's third reference above).
- NAD+ at the production size: still not on a 4 GB card.

## GPU4PySCF, part 38: the solvent's surface integrals on the new kernels, and the K of the later references (node1), 2026-11-22
The user, after part 37 (the def2-TZVPD two-level SCF at 192 s: the model's own K at the two references 62 s, XC 46 s,
the solvent's surface integrals 40 s, J 22 s): "Please push and work on the next steps your recommended" (part 37 went
out as gpu4pyscf tag `perf-2026-11-22b`; the recommendation was the solvent's integrals), then "Let's commit the
solvent work and let's try that second reference idea" (the K of the second reference from a seminumerical K of the
change of the density, with the energy in a form that takes it at second order).
- **Workload:** as parts 36 and 37 (caffeine, wB97M-V, XC grid (99,590), VV10 grid (50,194), SMD water with 5525
  surface points, def2-SVP / def2-TZVP / def2-TZVPD, conv_tol 1e-10; H2PO4- in def2-TZVPD; wB97X in the gas phase).
  The GTX 1650 Super at 1800-1890 MHz; everything a 1650 Super number, and its double-precision rate decides the
  second half of this part.
- **Tools:** `bench/gpu/grid_int_check.py` (the two contractions against libcint and `int3c1e`, and their time on a
  molecule's surface), `two_level_k_identity.py` (the K of a later reference: the kernel's, the second-order form,
  a seminumerical K of the change, each against a tight build), `two_level_energy_check.py` (an SCF's energy against
  one build of the potential of its final density, by terms), `prod_parts.py`; node1 `scratch/p38_{a..i}.sh`.
- **Data:** `bench/results/node1/p38_solvent_refk.txt`, `p38_parts.jsonl`, `p38_ref_parts.jsonl`.
- **Commits:** gpu4pyscf `perf` 749e4f2a (the solvent's integrals) and 33e04727 (the two-level SCF's references),
  merged into `exp/prim-screen` 90118c61 and 064243b4; pushed on 2026-11-22 as tag `perf-2026-11-22c`.

### The solvent's surface integrals
Every SCF cycle of a PCM or SMD model contracts the integrals of the AO pairs with the surface charges twice: with
the density, for the potential at the surface points (`_get_v`), and with the charges, for their matrix
(`_get_vmat`). Both went through `gto/int3c1e.py` (Rys roots, the gint kernels): 1.0 and 1.1 s per cycle at
def2-TZVPD.
- **Two kernels more from part 37's generator** (`sgx/kernels.py`, `sgx/int1e_grids.py`): the same Boys functions
  and vertical recurrence to [e|0], with the horizontal recurrence folded into what is contracted.
  - The potential of a density: the density block of each shell pair goes through the horizontal recurrence once,
    before the kernel, into H[e]; a thread takes a grid point and a slice of the primitive pairs and adds
    H[e] [e|0]: one multiply-add per power e.
  - The matrix of charges: a thread takes a primitive pair and a slice of the grid points and sums c[g] [e|0]_g
    into M[e], its data in registers for the whole loop; the primitive pairs of a shell pair are added and the
    horizontal recurrence turns M into the pair's block.
  - The other index is cut into slices (the second dimension of the launch) so that a launch has 32,768 threads or
    more: 5525 surface points alone would leave this card idle.
- **Gaussian charges:** the surface charges are normalized Gaussians of an exponent per point, erf(omega r)/r with
  theta = zeta / (zeta + p): one reciprocal square root per primitive pair and point gives sqrt(theta), then the
  long-range form of part 37.
- **Accuracy:** these stand in for integrals in double precision, so their Boys functions take two terms more of
  the Taylor series and the asymptotic form later than the seminumerical K's (1e-15 instead of 1e-12). The K
  kernels' sources are unchanged (checked by hash).
- **Where they are used:** `PCM._grid_integrals` (and SMD, which borrows PCM's methods) keeps the data per
  molecule; beyond g functions `int3c1e` as before. The derivative integrals of the gradients and Hessians are not
  touched.

| caffeine, SMD surface, 5525 points | int3c1e, potential / matrix | these, double | these, single |
|---|---|---|---|
| def2-SVP | 0.268 / 0.268 s | 0.071 / 0.080 s | 0.004 / 0.003 s |
| def2-TZVP | 0.703 / 0.793 s | 0.221 / 0.250 s | 0.010 / 0.010 s |
| def2-TZVPD | 0.999 / 1.117 s | 0.318 / 0.360 s | 0.014 / 0.014 s |

- **Against libcint** (CH2O, 300 random points, random density and charges; point charges against `int1e_grids`,
  Gaussian charges against `int3c2e` with one s function per point): 1e-14 to 3e-14 relative through g functions;
  the `int3c1e` contractions are off by 1e-13 to 2e-13. On caffeine's surface the two agree to 3e-14 (potentials of
  21) and 3e-14 (matrix elements of 0.1).
- **The plain SCF is unchanged:** def2-SVP -2.3e-13 Eh and 3.7e-13 in the gradient against part 36's run, def2-TZVP
  the same energy to the last digit printed; 131.1 -> 124.7 s and 382.1 -> 366.6 s (the two integrals 8.6 -> 2.3 s
  and 24.1 -> 7.2 s).
- **The two-level SCF** (seminumerical K in the cheap model): def2-SVP 42.5 -> 36.5 s, def2-TZVP 129.6 -> 113.3 s,
  def2-TZVPD 246.1 -> 223.1 s, and 192.1 -> 168.8 s with the fitted J; energies as in part 37.
- **What is left of the solvent** at def2-TZVPD: 16.7 s, the two integrals 11.0 s, the surface's matrices 3.5 s
  (`_factorized_K`: the n^3 product and the LU of 5525 points, 3.2 s of FP64 whatever the basis), R on the vectors
  2.1 s.
- **Single precision** (0.014 s) would need the cheap model to evaluate its reaction field from the changes of the
  density, as its K, and a solvent object of its own: about 9 s of the 169 s. Not built.
- **A test that fails with or without this:** `solvent/tests/test_pcm_tdscf_nac.py::test_nac_tda_singlet_ee_ref_IEFPCM`
  misses its reference by 1.0605e-6 against a tolerance of 1e-6 on this machine: with the old integrals
  (1.06047460e-6), with the new ones (1.06047497e-6), and with the tree as it was at part 35 (1.06047441e-6). The
  file is not in `gpu_bench.sh`'s list; its 27 other tests pass.

### The K of the later references
At the second reference density D2 = D1 + dD the kernel built K[dD] with the Rys kernels and added it to the K[D1] of
the first reference: 29 of the 62 s of K at def2-TZVPD, since the screening gains little from a small dD. The energy
needs K[D2] only through
    tr(D2 K[D2]) = tr(D1 K[D1]) + 2 tr(dD K[D1]) + tr(dD K[dD])
(K is a symmetric bilinear form, so tr(D1 K[dD]) = tr(dD K[D1])): with the model's own K[D1] kept, a seminumerical
K[dD] enters the energy at second order in dD, and the Fock matrix, whose orbital gradient is only tested, at first
order.
- **Measured first, on the SCF as it was** (`two_level_k_identity.py`: D1, D2 and the kernel's K taken from the
  references, K[dD] rebuilt seminumerically; the error of the energy in the form above against the same form with
  the kernel's K[dD], and the time of the build of K[dD]):

| | max abs dD | -tr(dD K[dD])/4 | Rys kernels | SGX level 2, double | level 3, double | level 2, single |
|---|---|---|---|---|---|---|
| caffeine def2-SVP | 5.5e-4 | -7.2e-7 Eh | 1.13 s | 1.27 s, -5.6e-13 | 2.49 s, +1.2e-13 | 0.14 s, -2.8e-13 |
| caffeine def2-TZVP | 1.1e-2 | -9.7e-7 | 11.83 s | 4.41 s, -1.4e-12 | 8.39 s, +2.3e-13 | 0.55 s, -1.9e-12 |
| caffeine def2-TZVPD | 5.1e-2 | -1.08e-6 | 29.4 s | 6.22 s, -3.1e-11 | 12.38 s, -2.3e-12 | 0.76 s, -2.35e-10 |
| H2PO4- def2-TZVPD | 6.8e-4 | -5.6e-8 | 4.59 s | 0.32 s, -7.4e-13 | 0.62 s, +5.6e-14 | 0.05 s, -8.0e-13 |
| caffeine def2-TZVP, wB97X, gas phase | 1.7e-2 | -1.17e-6 | 12.12 s | 4.20 s, -7.7e-13 | 8.36 s, -3.2e-13 | 0.52 s, -2.5e-12 |

  A plain replacement of K[dD] in the potential, without the form, would cost 1e-9 to 4e-9 Eh on level 2 (first
  order); the orbital gradient is off by 1e-8 to 4e-7 (conv_tol_grad 1e-5).
- **Single precision does not carry to diffuse functions:** 2e-10 Eh at def2-TZVPD on every grid (-3.8e-10, -2.3e-10,
  -2.1e-10 on levels 1 to 3, the double-precision errors being -1.9e-10, -3.1e-11, -2.3e-12): a bias of the kernels,
  not of the grid. The two matrix products in double precision change nothing (-2.29e-10); one more term in the
  Taylor series of the single-precision Boys functions (order 3: a truncation of up to 6e-7 relative, of one sign)
  takes it to -1.4e-10, more terms no further. What is left is single-precision arithmetic on K matrices whose
  trace with dD cancels from 5e-4 per term to 4e-6: the same change of the density that the cheap model follows in
  single precision without harm, because there the references correct it.
- **What the test against a tight build showed** (one build of K at direct_scf_tol 1e-16; the exchange energy
  -tr(D K)/4 of a later reference):

| | K[D1], one build at 1e-13 | the kernel's K[D1] + K[dD], traced as tr(D2 K) | the same two matrices in the form |
|---|---|---|---|
| caffeine def2-SVP | +7.2e-13 Eh | -1.8e-12 | +7.2e-13 |
| caffeine def2-TZVP | +2.0e-12 | +1.57e-11 | +2.0e-12 |
| caffeine def2-TZVPD | +2.8e-12 | -9.8e-13 | +2.8e-12 |
| H2PO4- def2-TZVPD | -5.1e-13 | +1.35e-11 | -5.0e-13 |
| wB97X, reference 2 | +2.3e-12 | +8.8e-12 | +2.3e-12 |
| wB97X, reference 3 | | +3.35e-11 | +2.3e-12 |

  The Rys build of K[dD] is screened for dD, and what it leaves out, traced with the whole D1, is a first-order
  error of up to 1.6e-11 Eh (3.4e-11 after two such builds); in the form it is traced with dD, and what remains is
  the error of the one build of K[D1]. So the form is the better way to take the energy of the model's own K as
  well, at the cost of two traces.
- **Built** (`scf/two_level.py`):
  - `_own_jk` puts the energy of every part a reference builds as a change (the model's K, and its J where the
    cheap model's is fitted) into the form, through the tags of the potential (`e_shift`, `ecoul`); the K and J
    matrices are as before.
  - `two_level_sgx_ref_level` (None by default) with `two_level_sgx_ref_dtype` ('double'): with an SGX level, only
    the first reference builds the model's own K; every later one takes K[D1] plus the seminumerical K of its change
    from D1 on that grid (`_reference_k_change`; the cheap model's own SGX object where it is that level and
    precision), in the same form.

- **End to end** (the final files; `two_level_energy_check.py`: SCF seconds, and the K term of the reported energy
  against a tight build of the same density, with the XC terms in it):

| | the model's K at every reference | level 2, double | level 3, double | level 2, single |
|---|---|---|---|---|
| caffeine def2-SVP | 36.5 s, +7e-13 Eh | 36.6 s, 0 | 38.1 s, +9e-13 | 35.6 s, +7e-13 |
| caffeine def2-TZVP | 113.5 s, +1.6e-12 | 106.3 s, +7e-13 | 111.2 s, +2.1e-12 | 102.5 s, -2e-13 |
| caffeine def2-TZVPD | 223.2 s, +3.0e-12 | 200.8 s, -2.98e-11 | 208.3 s, +7e-13 | 195.2 s (the option's first form), -2.3e-10 |
| the same with the fitted J | 168.7 s | | 154.3 s | 142.0 s (the first form) |
| H2PO4- def2-TZVPD | 17.8 s, -7e-13 | 13.6 s, -1.1e-12 | 14.0 s, -5e-13 | 13.3 s, -1.3e-12 |
| caffeine def2-TZVP, wB97X, gas phase (3 references) | 80.6 s, +2.1e-12 | 69.1 s, +1.6e-12 | 78.3 s, +2.3e-12 | |

  The densities are the same in every column (their tight energies within 1.1e-12 Eh of each other), as are the
  cycles (2 references; 3 for wB97X); the nuclear gradient is unchanged (def2-SVP 9.123e-7 from the plain SCF's with
  or without the option, def2-TZVP 8.750e-7): the orbitals and their energies come from the micro cycles' Fock
  matrix, not from the reference's.
- **What it is worth on this card:** on level 3 in double precision, where the energy is that of the model's own K
  to the error of one build everywhere measured, 2% at def2-TZVP, 7% at def2-TZVPD (9% with the fitted J), 21% for
  the anion, and 4% the other way at def2-SVP, where the Rys kernels need 1.1 s for the change and the seminumerical
  K in double precision 2.5 s. Level 2 in double precision: 6%, 10%, 24%, and 14% for wB97X's three references, at
  3e-11 Eh for def2-TZVPD and 1e-12 otherwise. Single precision would give 10% and 13% (16% with the fitted J) but
  costs 2e-10 Eh with diffuse functions. This card's kernels run 8-10 times slower in double precision than in
  single (part 37), which is what the trade turns on here; not measured on a card with fast FP64. **Off by default.**

### What an SCF's energy is against one build of the potential of its density
`two_level_energy_check.py` evaluates the potential of an SCF's final density in one build with direct_scf_tol 1e-16
and compares the terms of the energy with those the SCF reported (the solvent term agrees to the last digit; XC and
VV10, evaluated the same way in both, are counted with K; a one-build potential at the model's 1e-13 is 6e-12 Eh from
the tight one at def2-SVP).

| the SCF's energy against a tight build of its density | in all | J | K, with the XC terms |
|---|---|---|---|
| def2-SVP, plain SCF | +1.07e-10 Eh | +1.02e-10 | +4.8e-12 |
| def2-SVP, two-level | +9.4e-11 | +9.4e-11 | +7e-13 |
| def2-SVP, two-level with the fitted J | -5.7e-12 | | |
| def2-TZVP, plain SCF | -7.2e-11 | +4.1e-11 | -1.13e-10 |
| def2-TZVP, two-level | +2.0e-11 | +1.8e-11 | +1.6e-12 |
| def2-TZVP, two-level with the fitted J | -7.3e-12 | | |
| def2-TZVPD, plain SCF (703.6 s) | -1.26e-10 | +4.6e-11 | -1.73e-10 |
| def2-TZVPD, two-level | +4.5e-11 | +4.2e-11 | +3.0e-12 |
| def2-TZVPD, two-level with the fitted J | -2.3e-12 | | |
| H2PO4- def2-TZVPD, plain SCF | -1.4e-12 | -8.7e-11 | +8.6e-11 |
| H2PO4- def2-TZVPD, two-level | -4.9e-11 | -4.9e-11 | -7e-13 |
| def2-TZVP, wB97X, gas phase, plain SCF | -2.3e-11 | +4.7e-11 | -7.0e-11 |
| def2-TZVP, wB97X, gas phase, two-level | +2.6e-11 | +2.4e-11 | +2.1e-12 |

- **The plain SCF reports an energy up to 1e-10 Eh from that of its own density**, of either sign: J and K are
  summed over the cycles' builds, each screened for the change of the density of its cycle, and what each leaves
  out is traced with the whole density. It is upstream's scheme (v1.9.0 `rks.get_veff`: the potential summed over
  the cycles, traced with the density), not something of this tree; at conv_tol 1e-10 it is as large as the
  threshold, and where it is small (the anion) two terms of 9e-11 cancel. The differences between the plain and the
  two-level SCF that parts 36 and 37 reported (2e-11 to 1.7e-10) are mostly this: the two densities themselves are
  within 1.4e-11 Eh (their energies from tight builds).
- **The two-level SCF** has the model's K right to the error of one build now (the K column), and its J too where
  the cheap model's is fitted: -6e-12, -7e-12 and -2e-12 Eh in all, against +9.4e-11, +2.0e-11 and +4.5e-11 with the
  shared J, which the cheap model sums over its cycles as the plain SCF does. (For J at def2-TZVP the form takes
  -2.1e-11 to about -9e-12.)
- **The same form through the cycles** (E2 += tr(dD V_last) + tr(dD dV)/2 in `get_veff`, in place of tr(D V)/2 with
  the summed potential) was followed in the script for the plain SCF, from the first cycle it sees: def2-TZVP
  -7.2e-11 -> -1.3e-11, wB97X -2.3e-11 -> -1.1e-11, the anion -1.4e-12 (the cancellation) -> -7.1e-12,
  def2-TZVPD -1.26e-10 -> -8.0e-12. Not changed in the tree: it would move every plain SCF energy in the tenth
  decimal.

### Unit tests (node1, the final files)
- The solvent's files as committed (`p38_b`): test_pcm 26, test_smd 26, test_pcm_grad 11, test_smd_grad 14,
  test_pcm_lowmem 6, test_pcm_lowmem_grad 7, test_pcm_tdscf 6, test_pcm_tdscf_grad 11 (1 skipped),
  test_pcm_hessian 20, test_smd_hessian 15, test_scf_reuse 8, test_sgx 18, test_int1e_grids 8 (new), test_two_level
  48 passed; test_pcm_tdscf_nac 27 passed, 1 skipped, 1 failed (above).
- The two-level files as committed (`p38_h`, `p38_i`): test_two_level 54 (6 new: the form at the level of
  `_own_jk` with a K of the change that is off by a known factor, with the model's own K of a change, and for J;
  the option for RKS and UKS, B3LYP and wB97M-V, in SMD, in both precisions: one build of the four-center K per
  SCF and the energy of the plain SCF), test_sgx 18, test_int1e_grids 8, test_scf_reuse 8, test_pcm 26, test_smd 26,
  test_rks 17 (1 skipped), test_uks 10 passed.

### Not done
- **The second-order form of the energy in `get_veff` itself** (above): the user's decision.
- **Single precision for the change of K where the basis has diffuse functions:** would need the kernels' error in
  the cancelling trace below 1e-11, which single precision does not give.
- **The reaction field in single precision in the cheap model** (above): 9 s of 169 s.
- **J at the later references from the fitted J**: the same form holds, with the fit's error at second order: not
  measured; the model's own J costs 12 s of 169 s at def2-TZVPD.
- From part 37, unchanged: a gradient for `mf.COSX()` (the exact gradient is 107 s at def2-TZVPD and is now the
  larger half of an optimization step), a screening for larger molecules, other cards, the XC grid of the cheap
  model for wB97X in the gas phase, NAD+ at the production size.

## GPU4PySCF, part 39: the two-electron energy of a direct SCF at second order (node1), 2026-11-22
Part 38 had measured that every SCF's energy, the plain SCF's included, is up to 1.3e-10 Eh from the energy of its own
final density built in one piece, and that the second-order form it had given the two-level references would take that
to about 1e-11 if it ran through the cycles. The user: "What is the benefit/trade off of the second order energy
form?", and to the answer (the printed energy right to 1e-11 instead of 1e-10 and exactness comparisons sharp, against
every plain SCF energy moving in the tenth decimal with respect to upstream; on by default with a switch back):
"Sure do it".
- **Workload:** as part 38 (caffeine, wB97M-V, XC grid (99,590), VV10 grid (50,194), SMD water, def2-SVP / def2-TZVP /
  def2-TZVPD, conv_tol 1e-10, direct_scf_tol 1e-13; H2PO4- in def2-TZVPD; wB97X in the gas phase). A GTX 1650 Super.
- **Tools:** `bench/gpu/two_level_energy_check.py` (runs with ":off" for the upstream form; the column J is now the
  energy the SCF takes for J), `prod_parts.py`; node1 `scratch/p39_{a,b,c}.sh`.
- **Data:** `bench/results/node1/p39_second_order_energy.txt`, `p39_parts.jsonl`.
- **Commits:** gpu4pyscf `perf` 02f92312, merged into `exp/prim-screen` 8c6a42fa; pushed on 2026-11-22 as tag
  `perf-2026-11-22d`.

### What it is
A direct SCF builds J and K for the change dD of the density of each cycle and adds them to those of the cycle
before. The energy was tr(D V)/2 with the summed V = J - K/2 (`rks.get_veff`; without exact exchange, a Coulomb energy
that traces each new J[dD] with the whole previous density, `hf._trace_ecoul`). A build for dD is screened for dD:
what it leaves out is harmless in the Fock matrix, but traced with the whole density it stays in the energy, and
every cycle adds its own. Now
    tr(D V)/2 = E2_last + tr(dD V_last) + tr(dD dV)/2        (`hf._e2_of_change`),
where the build dV of a change meets only that change (tr(D_last dV) = tr(dD V_last) for the integrals themselves).
- **Where:** `get_veff` of RHF, UHF, RKS and UKS, and so of ROHF, ROKS, DFT+U, the SMD/PCM models and the Newton
  solver. The potential carries the energy as a tag (`e2`, and `ecoul` for the part of J in the same form where the
  last potential has J by itself); HF's `energy_elec`, which traces the potential with the density it is given,
  gets `e2_shift`, what the form adds to that trace.
- **What does not change:** the Fock matrices, so the orbitals, the densities of the cycles, the gradients; the
  first build of an SCF (its error stays: that of one build, about 1e-11 Eh).
- **The switch:** `mf.second_order_energy` (True; `scf_hf_SCF_second_order_energy` in the config). False is upstream's
  energy to the last bit: the def2-SVP SCF is then within 4.5e-13 Eh of part 36's and its gradient within 3.8e-13,
  as before this part. `gpu_bench.sh` compares with v1.9.0 that way.
- **The two-level SCF:** `_own_jk` takes the energies of what it leaves to the cheap potential (J, where it is not
  fitted; K, where only J is fitted) from that potential's tags, at second order through the cheap model's cycles;
  its own parts keep part 38's form across the references. With the switch off the two-level SCF is part 38's.
- **Not changed:** GHF/GKS, the lowmem classes and PBC have their own `get_veff`; density-fitted models build J and K
  of the whole density in every cycle and have nothing to gain.

### Measured
The SCF's energy against one build of the potential of its final density with direct_scf_tol 1e-16
(`two_level_energy_check.py`; in all, and the parts of J and of K with the XC terms):

| | before (part 38) | now, in all | J | K, with the XC terms |
|---|---|---|---|---|
| def2-SVP, plain SCF | +1.07e-10 Eh | -6.8e-12 | -9.1e-12 | +2.3e-12 |
| def2-SVP, two-level | +9.4e-11 | -8.4e-12 | -9.1e-12 | +7e-13 |
| def2-SVP, two-level with the fitted J | -5.7e-12 | -5.7e-12 | -6.4e-12 | +7e-13 |
| def2-TZVP, plain SCF | -7.2e-11 | -8.2e-12 | -9.6e-12 | +1.4e-12 |
| def2-TZVP, two-level | +2.0e-11 | -8.4e-12 | -1.0e-11 | +1.8e-12 |
| def2-TZVP, two-level with the fitted J | -7.3e-12 | -7.1e-12 | -9.1e-12 | +2.1e-12 |
| def2-TZVPD, plain SCF | -1.26e-10 | -5.7e-12 | -9.1e-12 | +3.4e-12 |
| def2-TZVPD, two-level | +4.5e-11 | -6.6e-12 | -9.3e-12 | +2.7e-12 |
| def2-TZVPD, two-level with the fitted J | -2.3e-12 | -2.7e-12 | -5.5e-12 | +2.7e-12 |
| H2PO4- def2-TZVPD, plain SCF | -1.4e-12 (J -8.7e-11, K +8.6e-11) | -1.8e-12 | -1.5e-12 | -3e-13 |
| H2PO4- def2-TZVPD, two-level | -4.9e-11 | -1.6e-12 | -1.1e-12 | -5e-13 |
| def2-TZVP, wB97X, gas phase, plain SCF | -2.3e-11 | -7.1e-12 | -1.1e-11 | +3.9e-12 |
| def2-TZVP, wB97X, gas phase, two-level | +2.6e-11 | -8.6e-12 | -1.1e-11 | +2.1e-12 |

- **The plain SCF:** from up to 1.3e-10 Eh to 2e-12 to 8e-12. With the switch off the same runs give the old numbers
  (def2-SVP +1.07e-10; the anion's J -8.75e-11 and K +8.62e-11), and so does the script's own trace with the summed
  potential of the runs with the switch on (def2-TZVPD -1.26e-10): the Fock matrices are the same.
- **The two-level SCF:** from up to 9.4e-11 Eh to 2e-12 to 9e-12: the J it takes from the cheap potential now comes
  with its energy at second order through the cheap model's cycles. With the fitted J nothing changed (that J was the
  model's own, in the form since part 38). With the switch off, part 38's energy (def2-SVP +9.4e-11).
- **What is left** is J's: -9e-12 Eh in every caffeine run with the J engine's builds through the cycles, -5e-12 to
  -9e-12 with the model's own J at two references: the error of one build of J at direct_scf_tol 1e-13 (a one-build
  potential at 1e-13 is 6e-12 Eh from the tight one at def2-SVP, part 38), which the first build of a chain carries.
- **Cost and cycles:** two traces per cycle; def2-SVP 124.3 s either way, 14 cycles either way (11 for the anion);
  against part 36's run the def2-SVP energy is -1.135e-10 Eh with the switch on and +4.5e-13 with it off, the
  gradient within 4e-13 both ways.
- **The plain and the two-level SCF** now differ by what their densities differ by: def2-SVP 8e-12 Eh in the printed
  energies and 6.4e-12 between the tight builds, def2-TZVP 1.4e-11 and 1.36e-11, def2-TZVPD 1.4e-11 and 1.32e-11
  (parts 36 to 38 printed 2e-11 to 1.7e-10).

### Unit tests (node1, the final files)
- The final files (`p39_c`): test_second_order_energy 22 (new: SCF energies with the form and without, and against
  one build, for RHF, UHF, ROHF, RKS, UKS, ROKS, pure, global and range-separated hybrids, `jk_one_pass`; the tags of
  a change against the formula; a K of the change that is off by a known factor, where the form is off at second
  order and the trace with the sum at first), test_two_level 58 (4 new: the two-level SCF with the switch off; the
  references' energies from the cheap potential's tags), test_rhf 17, test_uhf 13 (3 skipped), test_jk_one_pass 9,
  test_soscf 14, test_rks 17 (1 skipped), test_uks 10, test_scf_reuse 8, test_rks_grad 15, test_smd 26 passed.
- Before the last comments and docstrings (`p39_a`, `p39_b`), the same code: also test_scf 7, test_scf_jk 11,
  test_pcm 26, test_sgx 18, test_dftu 2, test_ucdft 16, test_ghf 6, test_gks 4 (7 skipped), test_hf_lowmem 2,
  test_rks_lowmem 4, test_fermi_smearing 3 passed. In the first run two cases of the new file failed on an assertion
  of the test itself (how far apart the two forms are in the unrestricted cases: 73 and 75 times, 100 asked), which
  was relaxed to 20.

### Not done
- **The error of one build of J** (the 9e-12 Eh above): a tighter threshold for the J engine alone, or for the
  first build, should take it; not measured.
- GHF/GKS, the lowmem classes, PBC.

## GPU4PySCF, part 40: the analytical Hessian at production settings (node1), 2026-11-22/23
The user: "Is the hessian optimized?" The CPU tree's was; the GPU tree's only up to part 35, the later CPU items
(the CPHF solver, the solvent's terms) never ported because Hessians had been left alone. To the plan (profile a GPU
Hessian at production settings, then port the CPU items in the order the profile gives): "Sounds good. Please
proceed".
- **Workload:** caffeine, wB97M-V, XC grid (99,590) = 767,488 points, VV10 grid (50,194) = 157,440 points, SMD water
  (5525 surface points), conv_tol 1e-10, def2-SVP (246 functions; 72 nuclear perturbations) and def2-TZVP (494). A GTX
  1650 Super (4 GB, FP64 at 1/32 of its FP32 rate).
- **Tools:** `bench/gpu/prod_parts.py --tasks scf,hess` (the parts of the Hessian, the compiled VV10 kernels, the
  solvent's terms; `--hset`; `--save/--compare` with the Hessian and the frequencies; prints the traceback of a task
  that fails), `bench/gpu/cphf_bench.py` (the CPHF solvers on one saved SCF and right-hand side); node1
  `scratch/p40_{a..i}.sh`.
- **Data:** `bench/results/node1/p40_hessian.txt`, `p40_parts.jsonl`, `p40_cphf.jsonl`.
- **Commits:** gpu4pyscf `perf` e13bec93 (allocator), 0e5c383a (solvent), 590cb496 (Hessian), merged into
  `exp/prim-screen` 78142840, the kernel by atom b7c5b048 there; pushed on 2026-11-23 as tag `perf-2026-11-23` at
  the user's word ("Could you push what we have?"), while the last two runs of `p40_i` (below) were still going.

### The profile (tag perf-2026-11-22d)
- **With SMD the Hessian did not run** on the 4 GB card: out of memory 520 s in, in the solvent's term of the
  first-order Fock matrices. Not for lack of memory: gpu4pyscf's allocator sends every allocation above 100 MB
  straight to the device (`lib/cupy_helper.py::set_conditional_mempool_malloc`, upstream's), and that path did not
  give back the memory that the CuPy pool holds in blocks it no longer uses (2.5 GB after the XC and VV10 terms),
  which `get_avail_mem` counts as available. The same job in the gas phase ran.
- **Gas phase, 1464 s** (after an SCF of 124 s): second derivatives at fixed orbitals 193 s (VV10 119, XC 38, J/K
  36), first-order Fock matrices 326 s (VV10 240, XC 69, J/K 17), CPHF 945 s: 7 responses of 72 trial densities (6
  Krylov cycles and one after the solve), each VV10 116 s, XC 10 s, J/K 8 s. VV10 is 1180 of the 1464 s, nearly all
  of it the all-pairs kernels in double precision, which this card runs at its FP64 rate (about 80 G operations/s):
  one pass over the 157,440^2 pairs for 36 trial densities is about 50 s.

### What was done
1. **The allocator** frees the pool's unused blocks and tries again where the device refuses a large allocation,
   and raises CuPy's OutOfMemoryError if that does not help (as the pool does for its own allocations).
2. **The solvent's Hessian terms without the dense derivative matrices** (IEF-PCM, SMD): dD, dS [3,n,n] and d2D,
   d2S [3,3,n,n] (0.7 and 2.2 GB each at 5525 points) are used only in products with vectors, which now come
   from the surface data where the matrices do not fit (`solvent/hessian/pcm.py`: kernels for dD and d2D by atom,
   `DENSE_DERIVATIVE_MEMORY_FRACTION`). The first-order charges are computed once for the three terms that take them.
3. **The residual CPHF solver** (`scf/cphf.py::solve_residual`, `scf/ucphf.py`; the CPU tree's): one space of trial
   vectors for all perturbations, converged on the true residual of each (`HessianBase.cphf_residual_tol` = 1e-4,
   None for the Krylov solver), no response after the solve. IR and Raman, which are linear in the solution, ask
   for 1e-6.
4. **The second-order term**: the terms that `hess_elec` makes of the first-order orbitals are right to second
   order in the residuals only if the residuals are orthogonal to x - x0 (x0 the uncoupled solution), which holds
   for the plain solver on one block of atoms. `solve_mo1` now hands `hess_elec` the rest, -4 (x_A - x0_A) r_B (2
   per spin for UHF): zero there, and what makes a start from another model's solution, or several blocks, as good.
5. **Two-level CPHF** (`HessianBase.cphf_two_level`, on; `cphf_two_level_parts = ('nlc',)`): the equations of a
   cheap model are solved first, then the model's own response is built for that solution; the perturbations whose
   residual is then above the tolerance get a correction step: the preconditioned residuals as trial vectors where
   they are within 4 times the tolerance (a step of the plain solver), the cheap model's solutions for the residuals
   beyond. The default cheap model differs in one thing, the grid of the VV10 response (level 0): the all-pairs
   kernel is 80% of a response at def2-SVP, and the coarse grid leaves the residuals below 1e-4 there, so the
   model's own response is built once. Cheap XC grids ('xc') and the seminumerical K ('k') are options; each costs
   a second response of the model. Without a VV10 term there is no cheap model by default, and the solver is the
   plain one.
6. **The dense all-pairs pass f_t is shared** between the VV10 energy second derivative and the VV10 Fock
   derivative inside `hess_elec`: both need it for the orbital response of the density, the Fock derivative also for
   the grid response, whose trial densities are nonzero on the displaced atom's points only: a new compiled kernel
   over (point, atom) does those in one pass over the pairs (`VXC_vv10nlc_hess_eval_f_t_by_atom`).
7. **The solvent's response from stored integrals**: (p i|g) for the surface charges g, all orbitals p and the
   occupied ones i (`sgx/int1e_grids.py::orbital_contracted`, a kernel that returns the integrals of a batch of
   points; `solvent/hessian/pcm.py::SurfaceMOIntegrals`, on the device or the host). The response to the 72
   densities of a CPHF step and the 72 matrices of derivative charges become matrix products.
8. **The VV10 response from the first-order orbitals** (as the XC response already was), and its batches of trial
   densities in whole passes of the kernel.
9. **Two switches for what is not exact, both off:** `hobj.nlc_fock_grid_response = False` leaves out the grid
   response of the VV10 Fock derivative, which upstream always includes although all other terms follow
   `grid_response` (off; its comment explains it with Hessians that changed by 1e-3 without it, "likely because the
   CPHF converged to a different solution": the Krylov solver's stop). `hobj.cphf_nlcgrids_level` puts the VV10
   response of the CPHF on coarser grids, as `mf.set_second_nlcgrids` does in the CPU tree (the XC response is on
   upstream's `mf.cphf_grids` already).

### Measured
All on the GTX 1650 Super, caffeine, def2-SVP, after an SCF of 124 s; `prod_parts.py --tasks scf,hess`.

**The Hessian in the gas phase** (the baseline runs only there):

| | tag perf-2026-11-22d | now |
|---|---|---|
| second derivatives at fixed orbitals | 193.3 s | 196.4 s |
| first-order Fock matrices | 326.2 s | 239.5 s |
| CPHF | 944.9 s (7 responses) | 273.6 s (1 response, 6 of the cheap model) |
| **Hessian** | **1464.3 s** | **709.6 s** |

- **Against the baseline's Hessian:** max 4.8e-4 a.u., frequencies within 0.30 cm^-1: what the Krylov solver was
  short of convergence (the two new solvers agree to 2.5e-8, below).
- **CPHF:** the VV10 response was 812.9 of the 944.9 s. Now 126.9 s for the cheap model's solve (6 responses: XC
  58.8, J/K 45.6, VV10 on the level-0 grid 21.3) and 146.7 s for the model's own response (VV10 116.4 + 8.1, XC
  12.3, J/K 9.9).
- **Fock derivative:** VV10 240.0 -> 153.3 s (the dense pass of 103 s replaced by the kernel by atom, 16.3 s).

**With SMD** (water, 5525 surface points; the final files give 737.5 s and the Hessian of the fourth line to 1e-11):

| | Hessian | CPHF | against the plain residual solver's Hessian |
|---|---|---|---|
| tag perf-2026-11-22d | out of memory after 520 s | | |
| allocator, solvent terms without the dense matrices, residual solver | 1463.7 s | 894.2 s (6 responses) | |
| + two-level CPHF, shared f_t, solvent integrals with the orbital products | 780.5 s | 319.1 s | 2.5e-8 a.u., 0.000 cm^-1 |
| + VV10 response from the orbitals: **the defaults** | **737.7 s** | 276.6 s | 2.5e-8 a.u., 0.000 cm^-1 |
| `nlc_fock_grid_response = False` | 621.3 s | 276.2 s | 1.1e-5 a.u., 0.030 cm^-1 |
| `cphf_nlcgrids_level = 0` | 590.3 s | 129.0 s | 2.6e-5 a.u., 0.022 cm^-1 |

- **The solvent's terms:** the response of a CPHF step 8.7 -> 0.7 s (72 densities: 144 passes of the surface
  integrals -> two products with (p i|g), which take 1.1 s to make and 402 MB, here on the host); the solvent's
  term of the Fock derivative 25.2 -> 6.0 s; the solvent's own Hessian terms 25.7 -> 19.2 s.
- **The defaults, 737.7 s:** second derivatives 195.8 (VV10 122.0, XC 37.9, J/K 35.9), Fock derivative 238.9 + 7.1
  (VV10 152.7, XC 68.7, J/K 17.2, solvent 7.1), CPHF 276.6, the solvent's Hessian 19.2. The VV10 all-pairs
  kernels are 345 s of it: f_t 205.7 (two dense passes: the second derivative and the one response), the weight
  derivatives 76.4, by atom 16.3 + 11.8, U/W 24.0, the cheap model's 11.0.
- **The two options** are not exact and off: the grid response of the VV10 Fock derivative (116 s for 0.03 cm^-1
  here), and the VV10 response of the CPHF on a coarse grid as the CPU tree's `set_second_nlcgrids` (148 s for 0.02
  cm^-1 at level 0; the CPU tree's notes have 0.2 cm^-1 for a soft mode of H2PO4- at level 0).

**The CPHF solvers on one right-hand side** (`cphf_bench.py`, SMD, with the solvent's response):

| solver | responses of the model | of the cheap model | time |
|---|---|---|---|
| residual solver | 6 | | 793.5 s |
| two-level, cheap VV10 grid (the default) | 1 | 6 | 325.2 s |

and without the solvent's response in the equations (an earlier run of the script, VV10 batches of 30):

| solver | responses of the model | of the cheap model | time |
|---|---|---|---|
| residual solver | 5 | | 829.6 s |
| two-level, cheap VV10 grid | 1 | 5 | 327.1 s |
| two-level, cheap VV10 and XC grids | 2 | 9 | 519.5 s |
| two-level, cheap VV10 and XC grids, seminumerical K | 2 | 9 | 560.2 s |

- **Why only VV10:** after the cheap model's solve the residual of the model itself is 5.5e-5 with the VV10 grid
  alone (below the tolerance: one response) and 1.3e-3 with the level-0 XC grid (a correction: 4 more cheap
  responses and a second response of the model). The cheap XC response saves 6.5 s a step, the seminumerical K
  nothing at this size (J engine 8.3 s and seminumerical K 4.7 s for 72 densities, against 8.6 s for the exact
  J and K, a pass for J with the full-range K and one for the long-range K).
- **Second order:** the two solvers' first-order orbitals differ by 1.6e-5, the terms of the Hessian made of
  them by 2.5e-8 with the second-order term (1.3e-5 for the part h1.mo1 alone).

**def2-TZVP** (494 functions; SMD; after an SCF of 367 s):
- **First run, 3418 s and then out of memory** in the last of the solvent's Hessian terms: the branch with the
  dense dD and dS made a copy of dD for its transposed product, which the estimate of that branch did not count;
  the product is now taken from dD as it is, and a branch whose matrices cannot be allocated falls back to the
  surface data.
- **Where the time goes there:** J and K. Second derivatives 1137.5 s (J/K 887.9, VV10 142.2, XC 107.1), Fock
  derivative 625.3 + 17.2 s (J/K 306.2, VV10 185.4, XC 133.4, solvent 17.2), CPHF 1573.2 s, the solvent's Hessian
  about 62 s. A response's J and K take about 100 s whatever the number of trial vectors (54 s a pass over the
  integrals, two passes), where VV10 is 122 s for 72 and little for a few.
- **The two-level CPHF there:** 11 responses of the cheap model and 2 of the model (J/K 1001.8 + 216.4 s): the
  model's residual after the cheap solve was above the tolerance for some perturbations, and the correction went
  through the cheap model again, five responses with the model's own J and K. A correction step now takes the
  preconditioned residuals as trial vectors where the residuals are within 4 times the tolerance
  (`hessian.rhf.TWO_LEVEL_PLAIN_STEP`): one response of the model for those vectors and none of the cheap model;
  the cheap model's solve of the residuals, for larger ones, stops at a fifth of the tolerance.
- **The rerun with these two changes** was still running when this was committed and pushed (section 9 of the
  results file has what it had written); its numbers are to be added.

### What changes in the numbers
- **The CPHF tolerance.** Upstream's Krylov solver stops on the size of its vectors (conv_tol_cpscf times the atoms
  of a block). On the molecule of `test_level_shift_hessian.py` (CH2O2, wB97X/6-31G) its frequencies are 1.7 cm^-1
  (RKS) and 2.5 cm^-1 (UKS) from the converged ones, 0.001 and 0.06 cm^-1 for RHF and UHF; for caffeine 0.30 cm^-1.
  The residual solver at 1e-4 is within 0.0002 cm^-1 on the small molecule. Hessians therefore move with respect to
  upstream's defaults by what upstream was short of convergence; the references of that test were replaced by
  converged values. A run of the gas-phase Hessian with upstream's solver on the new code, against the baseline's
  Hessian (what everything but the solver changes), was queued behind the def2-TZVP rerun when this was pushed.
- **The two-level CPHF** converges the same equations to the same tolerance: the production Hessian is within 2.5e-8
  a.u. of the plain residual solver's (frequencies within 0.001 cm^-1).

### Unit tests (node1, the final files)
- The final files (`p40_i`), 32 test files, all passed: test_cphf_solvers 37 (new: the residual solver against a
  residual of 1e-9 and against the Krylov solver for RHF, UHF, RKS, UKS, with SMD, with density fitting; the
  two-level CPHF with all parts and with each; the default; the two kinds of correction steps; the second-order
  term with and without; `cphf_nlcgrids_level`), test_cphf 5 (2 new), test_vv10_hessian 16 (2 new: the shared
  pass for both grid-response settings of both terms, without the kernel by atom, for stale data; the response
  from the orbitals, RKS and UKS), test_level_shift_hessian 4 (converged references), test_pcm_hessian 23 (3 new),
  test_int1e_grids 12 (4 new), test_cupy_helper 18 (1 new), test_rhf_hessian 8, test_rks_hessian 12,
  test_uhf_hessian 5, test_uks_hessian 12, test_rks_hessian_grid_response 17, test_uks_hessian_grid_response 16,
  test_large_exponent 7, the density-fitted Hessians 8 + 5 + 8 + 4 and test_df_hessian 21, test_smd_hessian 15,
  test_pcm 26, test_smd 26, test_pcm_grad 11, test_smd_grad 14, test_pcm_lowmem 6, test_pcm_lowmem_grad 7,
  test_sgx 18, test_two_level 58, test_ir_intensity 2, test_raman_intensity 7, test_polarizability 7,
  test_numint 24.
- On the way: the first version of the allocator's fix read a constant that CuPy does not export (every import
  failed; caught by the next batch within minutes); `eval_rho4` with xctype "NLC" returns five components where
  its NLC branch fills four (the VV10 tests failed, the batch was stopped and rerun with "GGA").

### Not done
- **The remaining VV10 kernel passes** (the dense f_t of the energy second derivative, the model's own response
  once, the weight-derivative sums of the Fock derivative): about 330 s of the def2-SVP Hessian on this card, bound
  by its FP64 rate. The U/W sums are still made three times (24 s).
- **J and K at def2-TZVP and beyond**: the second-derivative integrals (two passes for the range-separated hybrid),
  the Fock derivative's, and about 100 s for each response of the CPHF. Ideas, none built: J with the mixed-range K
  in one pass over the integrals; a seminumerical K that contracts many densities per pass (it takes one density at
  a time: 4.7 s for 72 at def2-SVP, where the exact J and K take 8.6 s); J of many densities through the Rys
  kernel (the J engine takes 8.3 s for 72 densities at def2-SVP, as long as J and K together, which also slows
  the Hessians of pure functionals).
- **Upstream's IR intensities with a solvent** solve their CPHF equations outside the solvent Hessian's kernel,
  which is where the solvent's response is switched on (`equilibrium_solvation`): seen, not touched.
- GHF/GKS, PBC; the solvent's terms of SS(V)PE keep their dense matrices.

## GPU4PySCF, part 41: the UKS transition-state workflow of the CPU audit on the GPU (node1), 2026-11-25
The user, after the CPU audit of the 57-atom UKS transition-state Hessian (above, "A UKS transition-state Hessian at
production size: the audit"): "Could you work on making sure that the GPU4PySCF also has these enhancements when
running the same example UKS TS state calculation?" The GPU tree had been tuned on a closed-shell molecule only
(parts 36-40), its UKS Hessian had never been profiled, and no transition-state search had been run on it.
- **Workload:** the two small molecules of the CPU audit with the settings of `examples/wb97mv_ts.py`: a
  methoxyphenoxyl radical (16 atoms, doublet, UKS; 161 functions in def2-SVP, 321 in def2-TZVP) and methoxyphenol
  (17 atoms, RKS; 166 / 327); wB97M-V, XC (99,590) = 514,304 / 547,328 points, VV10 (50,194) = 105,216 / 111,872
  points, SMD water (3933 / 4135 surface points), two-level SCF, `grid_response`, conv_tol 1e-10, the XC kernel of
  the CPHF on GPU4PySCF's default `cphf_grids` (SG-1). The GTX 1650 Super (4 GB): the 57-atom molecule does not fit
  it, so nothing here is measured at production size.
- **Tools:** `bench/gpu/prod_parts.py --spin N` (UKS, with the parts of its Hessian timed as the RKS ones);
  `bench/gpu/cpu_ref.py` and `cmp_cpu_gpu.py` (the CPU tree with the GPU runs' settings, and the comparison);
  `bench/gpu/ts_example_variants.sh` and, for the CPU example, `bench/diag/wb97mv/uks_ts_audit/ts_example_variants.sh`
  (now with `VARIANTS`); `bench/diag/wb97mv/uks_ts_audit/smd_rotation/`; node1 `scratch/p41_{a..g}.sh`.
- **Data:** `bench/results/node1/p41_uks_ts.txt`, `p41_parts.jsonl`.
- **Commits:** gpu4pyscf `perf` 61d3b569 (the UKS XC response), 809c26ce (the CPHF blocks), 3daec168 (the
  solvent's limits), 1f518bcb (the geomeTRIC interface), merged into `exp/prim-screen` 0e673e0c; pushed on
  2026-11-25 as tag `perf-2026-11-25` at the user's word ("Please commit and push"). Only the final state of the
  four was tested.

### The CPU audit's items on the GPU (tag perf-2026-11-23)
| CPU audit | GPU tree |
|---|---|
| 1. the solvent's Hessian terms: memory growing with the threads, [n,n] matrices | no thread pool; the surface matrices as products since parts 36 and 40. **The stored integrals (p i\|g) of the solvent's response were limited per spin** (below) |
| 2. the UKS CPHF on AO matrices of all perturbations | atoms in blocks sized by the device memory (upstream); K of both spins from one pass over the integrals; VV10 from the first-order orbitals (part 40). **The XC response built AO matrices for both spins** (`NumInt.nr_uks_fxc`; RKS has `nr_rks_fxc_mo`) |
| 3. the UKS Fock derivative's kernel terms as AO matrices | in the MO basis for both spins (upstream) |
| 4. the grid response's Python loop over atoms | upstream's grid-response XC terms contract on the device in a loop over the atoms for every block of grid points; VV10's are compiled kernels (part 40). Not looked at (below) |
| 5. energy-type integral contractions screened with one density element | the kernels' bound has two (`_fill_ejk_tasks`) |
| 6. the VV10 kernel applied twice | shared since part 40, RKS and UKS |
| 7. UKS XC blocks sized for the AO values alone | fixed blocks of grid points; nothing sized by `max_memory` |
| 8. one-electron second derivatives | 0.1 s |
| 9. `sgx_response`, RI-J in the response, RIJCOSX searches | **none of the three**: the tree's seminumerical K serves the cheap model of the two-level SCF (and, as an option, of the two-level CPHF) and has no gradient; there is no RI-J beside the density-fitted models |

Beside these: **no geomeTRIC interface that takes a Hessian** (PySCF 2.14's computes the method's own with its
defaults; the array option is this workspace's CPU tree's), **no GPU version of the example**, and two things that only
a larger job meets: **the CPHF equations refused to start unless 16 atoms fit at once**, and **their path for several
blocks of atoms had never run** (every job on this card fits one block; no test forced more).

### What was done
1. **The UKS XC response of the CPHF in the MO basis** (`hessian.uks.nr_uks_fxc_mo`). The response densities of both
   spins and the potentials times the occupied orbitals from the first-order orbitals that `hessian.uhf.gen_vind`
   tags its densities with, as `hessian.rks.nr_rks_fxc_mo` does for RKS: GEMMs of nao_sub x nocc per density and
   spin instead of nao_sub x nao_sub, and no [2,nset,nao,nao] potential matrices (3.9 GB for the 171 perturbations
   of 1198 functions). The grid block's part moved into `hessian.rks._fxc_mo_add_block`, shared by the two (the
   count of GEMMs that decides between the MO and the AO form of a block is the table `_FXC_MO_GEMMS`). A spin
   without electrons is skipped. `hessian.uks.NR_UKS_FXC_MO = False` gives the old path.
2. **The stored surface integrals of the two spins share their limits.** `solvent.hessian.pcm.surface_mo_integrals`
   keeps (p i|g) on the device up to 10% of its free memory, else on the host up to half of `mol.max_memory`; for
   unrestricted orbitals each spin had that share to itself: all of `max_memory` for the pair. Each spin now has
   half of it, and beta's are not made where alpha's did not fit. (At 57 atoms, 1198 functions and 12,812 surface
   points the pair is 32 GB (131 + 130 occupied orbitals): kept only if `mol.max_memory` is 64 GB or more,
   otherwise the response contracts the surface integrals for every density, as before part 40.)
3. **The CPHF equations in blocks of any size.** `solve_mo1` (RHF and UHF) sizes the atoms of a block by the free
   device memory and stopped with "GPU memory insufficient" below 16 atoms (`ALIGNED**2`), also for a molecule of
   fewer atoms: 11 GB free for UKS with 1198 functions. `hessian.rhf._cphf_atom_block`: all atoms, or a multiple of
   16, or below that what fits (more blocks, each with its own responses: slower, not refused).
4. **`gpu4pyscf.geomopt.geometric_solver`**: `kernel` and `optimize` of PySCF's geomeTRIC interface, with `hessian`
   also an array ([natm,natm,3,3] or [3N,3N], host or device), written to the file geomeTRIC reads; anything else
   goes to PySCF's solver as it is.
5. **`examples/wb97mv_ts_gpu.py`**: the search of `examples/wb97mv_ts.py` on the GPU. Exact J and K everywhere
   (no `RIJCOSX` and `SGX_RESPONSE` switches), UKS when `mol.spin`, the CPHF's XC kernel on `mf.cphf_grids` of
   level 2 (GPU4PySCF's default is SG-1; the CPU example has `set_second_grids(2)`), `START_HESSIAN_BASIS`.
6. The tools above.

### Measured
GTX 1650 Super; SMD water, two-level SCF, `grid_response`; "before" is tag perf-2026-11-23.

**The UKS Hessian against the RKS one and against the CPU tree** (before any change):

| | SCF | gradient | Hessian | against the CPU tree: E, gradient, Hessian, frequencies |
|---|---|---|---|---|
| radical, UKS, def2-SVP | 25.8 s | 3.6 s | 500.1 s | +2.3e-8 Eh, 5.8e-7, 6.7e-7 a.u., 0.002 cm^-1 |
| closed shell, RKS, def2-SVP | 16.2 s | 3.3 s | 402.2 s | +2.5e-8 Eh, 3.7e-7, 3.5e-7 a.u., 0.002 cm^-1 |
| radical, UKS, def2-TZVP | 78.9 s | 16.7 s | 1669.4 s | +2.6e-8 Eh, 6.4e-7, 1.4e-6 a.u., 0.001 cm^-1 |
| closed shell, RKS, def2-TZVP | 42.4 s | 16.3 s | 1109.8 s | +2.3e-8 Eh, 1.8e-7, 2.4e-7 a.u., 0.001 cm^-1 |

  The UKS Hessian is 1.24 times the RKS one of a molecule of the same size in def2-SVP and 1.50 times in
  def2-TZVP (1.37 with the change below): the XC terms 1.5 to 1.7 times for two spin densities, the VV10 terms no
  more, the Fock derivative's J and K twice (`_get_jk_ip1` takes one density a pass), a response's J and K 1.4
  times (45 s against 32 s in def2-TZVP), 7 responses of the cheap model against 5. Only the XC response was out
  of proportion: 29.1 s a response in def2-TZVP against 7.3 s for RKS. The two trees agree as closely for UKS as
  for RKS. The laptop's 10 threads take 488.7 s for the def2-TZVP UKS Hessian (SCF 49.1 s, gradient 16.4 s) and
  443.7 s for the RKS one: this card runs double precision at 1/32 of its single-precision rate.

**The UKS XC response in the MO basis** (the radical; the Hessian and its CPHF equations):

| | Hessian | CPHF | XC response of the 7 cheap-model and the 1 own response | against the Hessian before |
|---|---|---|---|---|
| def2-SVP, before | 500.1 s | 160.4 s | 67.9 + 12.7 s | |
| def2-SVP, now | 468.1 s | 126.0 s | 38.5 + 7.1 s | 1.1e-10 a.u., 0.000 cm^-1 (E 6e-13, gradient 8e-11) |
| def2-TZVP, before | 1669.4 s | 696.6 s | 203.5 + 37.4 s | |
| def2-TZVP, now | 1515.7 s | 542.4 s | 72.5 + 13.2 s | 1.3e-9 a.u., 0.000 cm^-1 (E 2e-13, gradient 3e-10) |

- A response of 48 perturbations of both spins takes 5.5 s (def2-SVP) and 10.4 s (def2-TZVP) where the AO form
  took 9.7 and 29.1 s; the RKS one of 51 perturbations 4.0 s (def2-SVP). The closed-shell Hessian is unchanged by
  the shared block function (402.2 -> 402.1 s, 3e-11 a.u.).
- **Where the def2-TZVP UKS Hessian's time is now** (1515.7 s): J and K 791.8 s (second derivatives 252.6, Fock
  derivative 159.9 in 4 passes, the 8 responses 379.3), XC 456.6 s (second derivatives 190.6, Fock derivative
  180.3, response 85.7), VV10 221.2 s (89.3 + 65.1 + 66.8), the solvent's terms 38 s.

**The seminumerical K in the cheap model of the two-level CPHF** (`cphf_two_level_parts = ('nlc', 'k')`; the
radical, def2-TZVP, with the change above):

| | Hessian | CPHF | J and K of the 7 cheap-model responses | against the Hessian before |
|---|---|---|---|---|
| the default, `('nlc',)` | 1515.7 s | 542.4 s | 318.4 s (14 passes over the integrals) | 1.3e-9 a.u., 0.000 cm^-1 |
| `('nlc', 'k')` | 1365.0 s | 392.0 s | 113.2 s (J engine) + 55.0 s (K, level 1, single precision) | 6.1e-9 a.u., 0.000 cm^-1 |

- Still one response of the model itself after the cheap model's solve, so the same result for 10% less. Part 40
  found no gain in def2-SVP (the exact J and K of 72 densities took 8.6 s there, the J engine 8.3 s and this K
  4.7 s). Left off by default: the K runs in single precision, which this card does 32 times faster than double;
  on a card with fast double precision the exact kernels lose less. `examples/wb97mv_ts_gpu.py` has the line,
  commented out.
- What the CPHF's 392 s are then: the J engine for the cheap responses 113 s (16 s for 48 densities, twice the K
  of 96), XC 86 s, VV10 66 s, the model's own J and K 61 s, the cheap K 55 s.

**The example on both trees** (`bench/gpu/ts_example_variants.sh` on node1, `examples/wb97mv_ts_gpu.py`;
`bench/diag/wb97mv/uks_ts_audit/ts_example_variants.sh` on the laptop, `examples/wb97mv_ts.py` with its switches
off): steps of the search, frequencies at its end (cm^-1), largest gradient component there (Eh/Bohr).

| | GPU | CPU |
|---|---|---|
| HCN <-> HNC, as it is | 12, -1114.6 2110.5 2664.8, 1.1e-5 | 14, -1114.6 2110.5 2664.7, 1.2e-5 |
| start Hessian in def2-SVP | 13, -1114.6 2110.5 2664.8, 2.3e-6 | 13, -1114.6 2110.5 2664.8, 2.0e-6 |
| SMD water | 8, -1118.3 2073.5 2578.2, 2.4e-5 | 8, -1118.3 2073.5 2578.3, 2.2e-5 |
| SMD water, start Hessian in def2-SVP | 9, -1110.0 2073.7 2584.1, 1.2e-5 | 9, -1110.0 2073.6 2584.1, 1.2e-5 |
| H + H2 (doublet, UKS), as it is | 5, -1039.8 902.5 902.5 2072.9, 5.7e-5 | 5, -1039.7 902.4 902.4 2072.9, 5.9e-5 |
| start Hessian in def2-SVP | 10, -1038.4 902.2 902.2 2073.2, 4.2e-6 | 10, -1038.5 902.2 902.2 2073.1, 4.1e-6 |
| SMD water | 6, -1040.7 882.0 882.0 2070.2, 1.3e-6 | 6, -1040.7 882.0 882.0 2070.2, 1.6e-6 |
| SMD water, start Hessian in def2-SVP | 10, -1040.3 881.9 881.9 2070.3, 8.3e-6 | 10, -1040.3 881.9 881.9 2070.3, 7.8e-6 |

  The same saddle points within 0.1 cm^-1, in the same number of steps but for the first. On this card a run takes
  25 to 31 s for H + H2 and 99 to 224 s for HCN (the laptop: 9 to 35 s). The final example file, run again as it
  is, with SMD, and with its optional line on (`cphf_two_level_parts = ('nlc', 'k')`), gives the same steps and
  frequencies for both molecules (`p41_g`).

### In SMD the frequencies depend on the molecule's orientation (CPU and GPU alike)
The two CPU searches of HCN <-> HNC in SMD water above end 1.4e-4 A apart in their bond lengths and 2e-7 Eh apart in
energy, and 8 and 6 cm^-1 apart in two frequencies. It is not the geometry (`smd_rotation/rot_smd.py`, CPU tree, the
example's model at the first run's saddle point):

| the same geometry | E (Eh) | frequencies (cm^-1) |
|---|---|---|
| SMD water, as the search left it | -93.360032016 | -1118.32 2073.45 2578.25 |
| rotated (three random rotations) | -93.360024419, ...24556, ...25475 | -1111.31 2073.24 2583.00; -1110.54 2073.29 2580.79; -1113.16 2073.30 2581.37 |
| shifted by (0.3, 0.2, 0.1) A | -93.360032016 | -1118.32 2073.45 2578.25 |
| gas phase, the four orientations | within 1e-7 | -1096.48 +- 0.01, 2111.15 to 2111.20, 2588.52 to 2588.53 |

- **It is the cavity's surface**: the Lebedev points of each atomic sphere are laid out in the laboratory frame and
  switched off smoothly where another sphere covers them, so a rotation is another discretization: 7.6e-6 Eh in the
  energy here, and a second derivative of that noise on a light atom's mode. The XC and VV10 grids do the same at
  the 0.05 cm^-1 level.
- **A finer surface does not remove it** (`rot_smd_leb.py`; the spread, max - min, over the four orientations):

  | `with_solvent.lebedev_order` | surface points | energy | the three frequencies |
  |---|---|---|---|
  | 29 (PCM's default, 302 points a sphere) | 546 | 2.6e-5 Eh | 24.8, 0.7, 4.1 cm^-1 |
  | 41 (SMD's default, 590) | 1018 | 7.6e-6 Eh | 7.8, 0.2, 4.7 cm^-1 |
  | 53 (974) | 1632 | 6.2e-6 Eh | 11.7, 0.5, 3.4 cm^-1 |
  | 65 (1454) | 2395 | 3.3e-6 Eh | 9.1, 0.4, 3.0 cm^-1 |

- **What it means here:** at one geometry in one orientation the two trees agree to 0.002 cm^-1 with SMD (above),
  and two searches from one guess follow the same steps; but frequencies of two SMD runs that end in different
  orientations (another guess, another optimizer history) can differ by several cm^-1 on the modes of a hydrogen
  near other atoms' spheres (the bridging H here), which is more than any approximation of the response in
  these notes. Not looked at: larger molecules, other radii or switching widths.

### Unit tests (node1, the final files)
- 24 test files, 260 tests, all passed (`p41_f`): test_geometric_solver 2 (new: a saddle-point search from the
  Hessian as the Hessian object returns it, as a device array and as a [3N,3N] host array, with the method's own
  Hessian forbidden; the other options passed through), test_uks_hessian 13 (1 new: `nr_uks_fxc_mo` against the AO
  form for LDA, GGA and meta-GGA with the blocks in the MO form, in the AO form and as counted, and through the
  CPHF's response function), test_cphf_solvers 47 (10 new: the CPHF equations in blocks of 2 and 4 of 6 atoms for
  RHF, UHF, RKS with SMD, density-fitted RKS and UKS with VV10, the Hessian within 7e-8 of the converged one; the
  second-order term across blocks with loose residuals, with the two-level scheme and with the plain solver, which
  needs it once there are several blocks: 1.3e-5 with it against 1.5e-4 and 1.1e-5 against 5.8e-5 without;
  `_cphf_atom_block`), test_pcm_hessian 23 (the shared limits of the two spins, in the existing test), test_cphf
  5, test_rhf_hessian 8, test_uhf_hessian 5, test_rks_hessian 12, the two grid-response files 17 + 16,
  test_level_shift_hessian 4, test_large_exponent 7, test_vv10_hessian 16, the density-fitted Hessians 8 + 8 + 5 +
  4 and test_df_hessian 21, test_smd_hessian 15, test_ir_intensity 2, test_raman_intensity 7,
  test_polarizability 7, test_geomopt 4, test_df_geomopt 4.
- On the way: the first test of the solver took the Hessian object's result for a device array (it is a host
  array), and the block tests counted the cheap model's solves as blocks (both the tests'). A check of the two
  forms of the response on the OH radical gave Hessians 2.9e-4 apart with wB97M-V and 1e-14 with PBE and r2SCAN:
  each form had run its own SCF, and the two SCFs of that radical (the hole in one of two degenerate orbitals) had
  ended in different states. On one SCF solution the forms agree to 4e-12 (OH, H2O+, NH2).

### Not done
- **Nothing at production size.** The card has 4 GB; the largest UKS Hessian run is the 16-atom radical in
  def2-TZVP (1.2 GB at its peak). For the 57-atom doublet (1198 functions, 12,812 surface points), from the sizes of
  the arrays: the CPHF equations take 1.4 atoms per GB of free device memory (blocks of 16 atoms from 11 GB on; the
  path for several blocks is now tested, with forced blocks, not met by a real job); the solvent keeps the LU factors
  of K (1.3 GB) on the device, and its integrals with the orbital products on the host if `mol.max_memory` allows 32
  GB in half of it; the all-pairs VV10 kernels are 45 times the small radical's work.
- **No RIJCOSX gradient, no `sgx_response`, no RI-J in the response.** The search and the Hessians use exact J and
  K. In def2-TZVP they are half of the UKS Hessian on this card (792 of 1516 s), and after the cheap K of the table
  above the J engine of the cheap model's responses is the largest part of the CPHF: a fitted J in the cheap model
  (the two-level SCF has one, `two_level_auxbasis`) would be the counterpart of the CPU tree's RI-J response with
  the result unchanged. Not built.
- **The Fock derivative's J and K of the two spins in one pass**: `RYS_build_jk_ip1` contracts one density (the
  general kernel and its eight unrolled ones); 160 of the 1516 s.
- **The grid-response XC terms at many atoms.** Upstream's `_get_exc_deriv2_grid_response` and
  `_get_vxc_deriv1_grid_response` contract, for every block of grid points, the terms of every atom in a loop (371 of
  the def2-TZVP radical's 1516 s for the two). Their work per grid point grows with the atoms, the occupied orbitals
  and the AOs near the block: for the 57-atom doublet of the order of 1e14 floating-point operations for the Fock
  derivative, a minute on a card with fast double precision and half an hour on this one. An estimate from the
  shapes; not measured, and no atom screening tried.
- **A spin without electrons** (H2+): the UKS Hessian fails in a reshape, before this part and after.
- **The solvent's Fock derivative builds its integrals once per spin** (`analytical_grad_vmat` is called for each):
  3 of the 1516 s.
- The cheap K by default where it pays (a rule by basis set or by the card's double-precision rate), and the closed
  shell with it: one measurement, on one card.

## GPU4PySCF, part 42: RIJCOSX gradients and an approximate CPHF response on the GPU (node1), 2026-11-25
The user, after part 41: "You had previously mentioned that RIJCOSX gradients and an approximate (RI-J or
seminumerical-K) response were lacking from gpu4pyscf. Could you work on those?" The GPU tree's seminumerical K
(`gpu4pyscf.sgx`, part 37) served the cheap models of the two-level SCF and CPHF only: a COSX model had no gradient,
and the CPHF response was exact or, in the cheap model, exact in the result. The CPU tree has both (`mf.RIJCOSX()` with
analytical gradients, `hobj.sgx_response` with `sgx_response_auxbasis`), and `examples/wb97mv_ts.py` switches them
on for larger molecules (`RIJCOSX`, `SGX_RESPONSE`).
- **Workload:** the radical of part 41 (methoxyphenoxyl, 16 atoms, UKS, 321 functions in def2-TZVP), wB97M-V, XC
  (99,590), VV10 (50,194), SMD water, two-level SCF; HCN <-> HNC and H + H2 (doublet) for the example; small molecules
  for finite differences. The GTX 1650 Super.
- **Tools:** node1 `scratch/p42/` (`ip1_check.py`, `kgrad_check.py`, `kgrad_split.py`, `kgrad_step.py`, `dw_check.py`,
  `grad_fd.py`, `conv_tight.py`, `cycles.py`, `rx_bench.py`, `rij_check.py`, `hcn_resp_gpu.py`), `p42_{a,b,c}.sh`;
  `bench/gpu/prod_parts.py --model cosx|rijcosx --sgx-dtype`; `bench/gpu/ts_example_variants.sh` (new variants).
- **Data:** `bench/results/node1/p42_rijcosx.txt`, `p42_parts.jsonl`.
- **Commits:** gpu4pyscf `perf` 350aa335 (the gradients, `mf.RIJCOSX`), a0b60aa7 (`sgx_response`), merged into
  `exp/prim-screen` 985b0fb7; pyscf `perf` 8b430d696 (the LKO weight derivative); both tagged and pinned
  `perf-2026-11-25c`, pushed on 2026-11-25 at the user's word ("Yes please commit and push and make a note file of
  the bug so we can work on reporting that later"). The note for upstream:
  `upstream/pyscf-lko-weight-derivative.md`
  with `upstream/pyscf_lko_dw_repro.py`.

### What was done
1. **The derivative integrals of the seminumerical K from the existing kernels** (`sgx_jk.deriv_pair_data`,
   `contract_ip1`). The derivative of a Cartesian Gaussian with respect to its centre is a sum of Gaussians of the
   same exponent with one power more (coefficient 2a) and one less (coefficient -l_x), so sum_b (d_x a|b)_g F[b,g]
   is the output of the K kernels for shells of l+1 and l-1 beside those of the molecule: one more index space of
   "up" and "down" shells, about 3.4 times the Cartesian functions, no new kernel. Against libcint's int1e_grids_ip
   to 1e-10 (double) and 3e-5 (single) of the largest element, through f functions; g functions (l+1 = 5) are beyond
   the kernels (LMAX 4).
2. **`SGX.get_k_grad(dm, omega, lr_factor, sr_factor, grid_response=True)`**: the derivative of sum_n tr(D_n K[D_n])
   at fixed densities, [natm,3]: with f_g = D P^T X_g (X the AO values, P the symmetric overlap fit),
   tr(D K[D]) = sum_g w_g f_g^T A_g f_g, and its derivative has the AO centres and the integrals' centres, the points
   (which move with their atoms: in X and, by translational invariance, in A_g), the weights, and the overlap fit (the
   overlap on the grid S_n and the analytical S: 2 tr(dP^T K D) = tr(dS C) - tr(dS_n C Q^T), C = S_n^-1 K D,
   Q = S_n^-1 S). The integrals and their derivatives in the SGX object's kernel_dtype, the rest in double.
3. **The weights' derivatives on the GPU, and a bug in PySCF's** (`sgx.lko_weight_derivs_dot`, a CUDA kernel, one
   thread per point, contracted with the energy density on the fly). The SGX grids use the LKO partition (Becke's with
   the distance of two atoms R replaced by a saturated f(R) = 5 (1 - exp(-sum_{m<=12} (R/5)^m / m))). PySCF's
   `VXCgen_grid_lko_deriv` (`lib/dft/grid_basis.c`) takes the derivative of 1/f(R) as f'(R)/f(R)^3, which is the one
   of 1/R; it is f'(R)/(f(R)^2 R). The two agree where f(R) = R: to 1e-5 at 2.5 Bohr, 1e-3 at 4 Bohr, not at all
   from 5 Bohr on. Found by splitting the gradient: the AO-centre part agreed with finite differences to 1e-8, the
   grid part was 0.04% off (0.1% without the overlap fit), and a fixed smooth function's quadrature,
   sum_g w_g phi(r_g), showed it in the weights alone: 3.5e-6 against finite differences with PySCF's routine,
   2.8e-10 with the corrected formula. It is the routine of the CPU tree's RIJCOSX gradients: fixed there too (below).
4. **COSX gradients** (`sgx._COSXGradients`, `_COSX.Gradients()`): the gradient object of the method below the mixin
   (its J from the J engine or density fitting, solvent, dispersion), with the exchange terms of
   `jk_energy_per_atom` from `get_k_grad` (1/4 tr(D K[D]) of one density, 1/2 sum_s of two);
   `sgx_grid_response = False` drops the grid's terms. A range-separated hybrid's K in one pass of the mixed-range
   kernels: `_COSX.range_separated_mode = 'mix_inside_kernel'` (which the density-fitted SCF and gradient already
   read), and `grad.rks._jk_energy_per_atom` takes both ranges in one call for a gradient object with
   `_k_mixed_range`.
5. **`mf.RIJCOSX(auxbasis='def2-universal-jfit')`** on the GPU SCF classes, as PySCF's: `density_fit(auxbasis,
   only_dfj=True).COSX()`; 'aug_etb' for pyscf.df.aug_etb.
6. **The approximate CPHF response** (`HessianBase.sgx_response`, `sgx_response_level` 1, `sgx_response_dtype`
   'float', `sgx_response_auxbasis` None; RKS and UKS, Hartree-Fock raises): the K of every response of the CPHF
   equations from an SGX object on the level-1 grid, J exact or RI-J (`df_jk.get_j` of all the densities), through the
   path the two-level CPHF's cheap model had for its K (`_sgx_response_k`, `_response_j_mo`); the cheap model then
   takes the same K. The SCF, the derivative integrals and the XC and VV10 responses stay exact.
7. **`examples/wb97mv_ts_gpu.py`**: the CPU example's switches `RIJCOSX` and `SGX_RESPONSE`.

### Measured
GTX 1650 Super unless noted.

**Against finite differences** (`kgrad_check.py`, `grad_fd.py`; water, methyl-water pairs, def2-SVP; steps of 1e-4
Bohr):

| what | largest deviation |
|---|---|
| derivative integrals (fixed points), the three operators | 1e-8 of 20 (`ip1_check.py`); libcint 1e-10 (unit test) |
| weights of the SGX grid, PySCF's derivative / the corrected one | 3.5e-6 / 2.8e-10 |
| d tr(D K[D]), RHF and UHF densities, with and without the overlap fit, full-range, long-range, short-range and mixed operators | 1.6e-9 to 1.1e-8 of 0.3 to 2.1, falling as h^2 (1.7e-7, 4.3e-8, 1.1e-8, 2.5e-9 for h = 4, 2, 1, 0.5e-4) |
| the same with PySCF's weight derivative | a floor of 1.7e-7 whatever h |
| SCF gradients at conv_tol 1e-12: RKS B3LYP COSX; RKS wB97M-V RIJCOSX SMD | 2.4e-8; 4.6e-8 Eh/Bohr |
| UKS at conv_tol 1e-12: COSX wB97M-V; the exact model; RIJCOSX SMD two-level | 2.8e-7; 3.4e-7; 3.9e-7 (the SCF's convergence) |
| UKS at conv_tol 1e-14: COSX B3LYP, COSX wB97X, exact wB97X, exact wB97M-V | 2.0e-9, 1.4e-9, 1.4e-9, 1.7e-9 |

  COSX wB97M-V UKS at 1e-14 stayed at 3.3e-8: none of its 19 SCFs met the threshold in 50 cycles (130 cycles in a
  longer run, where the exact model took 35; both sit at the energy's noise floor of about 5e-14 there until a step
  happens to fall below 1e-14).

**SCF cycles at conv_tol 1e-10** (the radical, def2-SVP, SMD; `cycles.py`): every model in double precision 19 cycles
plain, 2 references and 20 cheap builds two-level (exact, density fitting, COSX, RIJCOSX); COSX in single precision
the same; RIJCOSX in single precision not converged in 50 cycles plain, 32 cheap builds two-level (and not converged
in def2-TZVP, below): a density-fitted SCF builds the whole potential at every cycle, so the single-precision error
of K does not shrink with the changes of the density as in the incremental builds.

**A step of the search** (the radical, def2-TZVP, SMD, two-level SCF; `rx_bench.py` at the default conv_tol, the
profile `p42b` at 1e-10):

| model | SCF | gradient | step | E - E(exact) | max \|dgrad\| |
|---|---|---|---|---|---|
| exact | 75.0 s | 17.9 s | 92.9 s | | |
| COSX (J engine), double | 87.3 s | 15.3 s | 102.6 s | +5.2e-7 Eh | 5.0e-5 |
| RIJCOSX (aug_etb), double, before the one-pass range separation | 89.4 s | 16.1 s | 105.5 s | -9.6e-6 Eh | 5.0e-5 |
| RIJCOSX, double, one pass (`p42b`) | 79.9 s | 12.0 s | 91.9 s | -9.6e-6 Eh | 5.0e-5 |
| RIJCOSX, single (`p42b`, conv_tol 1e-10) | 115.4 s, not converged | 6.4 s | | -4.2e-6 Eh | 5.0e-5 |

  On this card a RIJCOSX step costs what an exact one does at 16 atoms: the exact model's two-level SCF already
  builds its K seminumerically in every cheap cycle (in single precision, as changes of the density) and builds the
  exact K twice (8.4 s of its 75 s; the SCF is XC-bound on the (99,590) grid), and the exact gradient's J and K are
  12.3 s, the COSX gradient's 6.7 s (its derivative integrals 5.1 s; the index space of l+1 and l-1 shells is 3.4
  times the functions). RIJCOSX is for molecules where the exact K of the references and of the gradient dominate a
  step; at 57 atoms neither fits this card, so that is not measured.

**The approximate response** (the radical's def2-TZVP Hessian, SMD, grid response; against the exact one):

| response | Hessian | CPHF | max \|dH\| | max \|dfreq\| |
|---|---|---|---|---|
| exact (part 41's final code) | 1515.7 s | 542.4 s | | |
| `sgx_response` (exact J, K level 1, single) | 1336.0 s | | 4.2e-6 | 0.007 cm^-1 |
| `sgx_response` + `sgx_response_auxbasis = 'aug_etb'` | 1240.5 s | 267.2 s | 5.8e-6 | 0.016 cm^-1 |

  HCN <-> HNC at the GPU example's saddle point (def2-TZVP, `hcn_resp_gpu.py`), against the CPU tree's
  `hcn_resp.py`: `sgx_response` 6.4e-7 (CPU 5.2e-7), with RI-J 2.2e-6 (CPU 2.1e-6), frequencies within 0.01 cm^-1 in
  both trees; single and double precision of the K the same to 1e-8. What is left of the 1240 s: the second
  derivatives at fixed orbitals 533 s (the J and K integrals 253, XC 191, VV10 89) and the Fock derivatives 406 s
  (XC 180, J and K 160, VV10 65), which the response does not touch.

**The example with the new switches** (`bench/gpu/ts_example_variants.sh`, `VARIANTS="rijcosx sgx allon
allon_smd"`; the CPU example's runs of the same switches, `bench/results/uks-ts-audit/ts_example_variants.log`):

| | GPU | CPU |
|---|---|---|
| HCN, RIJCOSX | 9 steps, -1113.9 2110.5 2662.2, 1.6e-4 | 10 steps, -1114.5 2110.5 2664.6, 5.2e-5 |
| HCN, SGX_RESPONSE | 12, -1114.6 2110.4 2664.8, 1.1e-5 | 14, -1114.6 2110.5 2664.7, 1.2e-5 |
| HCN, all three | 13, -1114.6 2110.5 2664.8, 5.3e-6 | 11, -1114.8 2110.5 2665.7, 7.9e-5 |
| HCN, all three, SMD | 9, -1109.8 2073.7 2584.2, 9.7e-6 | 9, -1109.8 2073.7 2584.1, 9.3e-6 |
| H + H2, RIJCOSX | 5, -1039.9 902.5 902.5 2072.9, 5.7e-5 | 5, -1039.8 902.5 902.5 2072.9, 5.9e-5 |
| H + H2, SGX_RESPONSE | 5, -1039.9 902.5 902.5 2072.9, 5.7e-5 | 5, -1039.9 902.4 902.4 2072.9, 5.9e-5 |
| H + H2, all three | 10, -1038.7 902.2 902.2 2073.1, 3.2e-6 | 10, -1038.7 902.2 902.2 2073.1, 3.1e-6 |
| H + H2, all three, SMD | 10, -1040.6 881.9 881.9 2070.3, 6.7e-6 | 10, -1040.6 881.9 881.9 2070.2, 6.8e-6 |

  (steps, frequencies in cm^-1, largest component of the exact gradient at the end in Eh/Bohr.) The GPU's RIJCOSX
  search of HCN stopped at step 8 with its gradient at 1.6e-4 (geomeTRIC's gmax threshold 4.5e-4); the exact
  gradient there is the same, so the two surfaces agree and the 2.6 cm^-1 in the CH stretch is where that search
  stopped. Run times 24 to 115 s (the CPU: 9 to 35 s).

### The CPU tree
- **The weight derivative**: `lib/dft/grid_basis.c` `VXCgen_grid_lko_deriv` with f'(R)/(f(R)^2 R); the reference of
  `grad/test/test_rks.py::test_grid_response` had the same factor and evaluated f' at f(R) instead of R; corrected,
  with a finite-difference check of the LKO weights beside the Becke one. The fixed-function quadrature check
  (`dw_cpu.py`) goes from 3.5e-6 to 2.6e-10. It is in the gradients of every RIJCOSX and COSX model of the CPU tree
  (and of DFT with `becke_lko` grids), by 1e-8 to 1e-7 Eh/Bohr on these molecules; upstream PySCF has it too.
- One C file changed: rebuild with `scripts/cpu_setup.sh`.
- Suites dft, scf, df, grad, hessian, tdscf, solvent, sgx, lib: 1282 passed, the 5 known failures.

### Unit tests (node1, the final files)
- 24 files, all passed (`p42_c`): test_sgx 28 (9 new: the derivative integrals against libcint for the three
  operators, the LKO weight derivatives against finite differences, get_k_grad against finite differences for RHF
  and UHF densities with and without the overlap fit and in single precision, COSX and RIJCOSX-with-SMD gradients
  against finite differences and without the grid response), test_cphf_solvers 50 (2 new: `sgx_response` with and
  without RI-J in both precisions, RKS and UKS; Hartree-Fock refused), test_int1e_grids 12, test_rks_hessian 12,
  test_uks_hessian 13, test_vv10_hessian 16, the two grid-response Hessian files 17 + 16, test_rks_grad 15,
  test_uks_grad 12, test_rhf_grad 7, test_uhf_grad 6, test_vv10_grid 20, test_grid_response 7, test_geomopt 4,
  test_df_rks_grad 11, test_df_uks_grad 11, test_df_rks 12, test_df_geomopt 4, test_two_level 58, test_smd_grad 14,
  test_pcm_grad 11, test_smd_hessian 16, test_geometric_solver 2.

### Not done
- **A COSX step that is cheaper than an exact one on this card.** The SCF is XC-bound and the exact two-level SCF
  already takes its iterations' K from the seminumerical kernels in single precision; RIJCOSX's own K in single
  precision would need incremental builds in the density-fitted SCF (it rebuilds the whole potential each cycle).
- **Screening of the seminumerical K**: every shell pair is evaluated on every block of points (part 37); its cost
  grows as the pairs times the points, so its gain over the exact K at 57 atoms is not known.
- **Gradients with g functions** (the derivative needs l+1 = 5 beyond the kernels' LMAX 4: def2-QZVP and the like).
- **Hessians of COSX models** (`_COSX.Hessian` still raises): the example uses exact Hessians.
- `sgx_response` of Hartree-Fock Hessians.

## The TS examples: the free energy, and each SCF from the converged density of the one before (2026-11-25)
The user, after part 42: "Is there an example of the full transition state optimization and free energy calculation
with the GPU in the examples folder? Also can you have it take the converged 1RDM from earlier parts of the
calculation and use that in later parts? I noticed this is missing from the CPU example". Neither example computed a
free energy: both stopped at the harmonic frequencies. Both started the SCF at the saddle point from the default guess,
and with `RIJCOSX` or `START_HESSIAN_BASIS` the search's first SCF too; only within the search did PySCF's scanner
carry each geometry's density to the next.
- **Files:** `examples/wb97mv_ts.py`, `examples/wb97mv_ts_gpu.py`; `bench/diag/thermo/check_thermo.py` (the
  thermochemistry against ORCA's), `bench/diag/scf_work.py` (the SCF work of each run from its log);
  `bench/gpu/ts_example_variants.sh` and `bench/diag/wb97mv/uks_ts_audit/ts_example_variants.sh` take `EXAMPLE` (the
  script to run) and print G. Runs: node1 `scratch/p43_{old,new}`, the laptop `scratch/p43_cpu_{old,new}`,
  `scratch/p43/p43_{gpu,cpu}.sh`; ORCA's reference in `scratch/orca/thermo_w2/` (raw output, not in git).

### What the examples do now
1. **The densities.** The start Hessian's SCF runs as before. The search's model starts from its converged orbitals:
   in the default case it is the same object (as before); with `RIJCOSX` the RIJCOSX model is given the exact model's
   orbitals, and with `START_HESSIAN_BASIS` the small basis's orbitals projected into the full basis
   (`pyscf.scf.addons.project_mo_nr2nr`) and orthonormalized there (`lo.orth.vec_lowdin`), in `orbitals_in_basis`.
   PySCF's SCF scanner starts its SCF from the orbitals its model holds (`make_rdm1()` when the basis is the same),
   so its first SCF, at the guess, starts from them; the examples now build the gradient scanner themselves
   (`mf_opt.Gradients().as_scanner()`) and pass it to `geometric_solver.kernel`, which takes a scanner as it is. After
   the search the scanner's SCF holds the converged density of the last geometry, which is the returned `mol_ts`
   (the engine moves one `Mole` through the search and returns it): the SCF at the saddle point is
   `mf_ts.kernel(dm0=g_scanner.base.make_rdm1())`. Without `RIJCOSX` the search's last gradient is the model's own
   there (`g_scanner.de`), so it is not computed again.
   - Not done: handing the density over through `mf.init_guess`, which both trees accept as a density matrix
     (`get_init_guess` returns a non-string key as it is): `dump_flags` writes `initial guess = <the array>` to the
     output, which the user does not want at verbose 4.
   - Not avoidable from the example: geomeTRIC's first step evaluates the guess again, so the search's first SCF
     repeats the start Hessian's SCF from its converged density (two Fock builds of the model in the two-level SCF).
2. **The free energy** (`thermochemistry`): `pyscf.hessian.thermo.thermo` (ideal gas, rigid rotor, harmonic
   oscillator) at `TEMPERATURE` (298.15 K) from the frequencies of `harmonic_analysis`; the imaginary mode, as a
   negative number, is left out by `thermo` itself (`freq.real > 0`), as transition-state theory has it. The
   vibrational entropy by Grimme's quasi-RRHO, `QRRHO_FREQ0` = 100 cm^-1 (None: harmonic), as ORCA's default; G with
   the harmonic entropy is printed as well. The standard state 1 atm, or 1 mol/L with a solvent model (an ideal gas at
   the pressure c R T: G higher by R T ln 24.46 = 1.894 kcal/mol at 298.15 K), whose solvation free energy is for
   1 mol/L in both phases. The full table goes to the .out file (`thermo.dump_thermo`).
   - The CPU example calls the CPU tree's `thermo(qrrho=True, qrrho_freq0=...)` (upstream PySCF #3491, 2026-10-09).
     The GPU environment has PySCF 2.14, whose `thermo` has no such option: the GPU example has the same formula in
     `quasi_rrho_entropy` and corrects S and G of `thermo`'s RRHO with it.

### Measured
**The thermochemistry against ORCA 6.1.1** (`check_thermo.py`; ORCA's water dimer B3LYP/def2-SVP, which its TightOpt
left at a Cs saddle point, -72.70 cm^-1, the other 11 modes from 129.15 cm^-1; ORCA's default thermochemistry:
quasi-RRHO, freq0 100 cm^-1, the imaginary mode left out; the examples' functions taken from their files and fed
ORCA's geometry, energy and frequencies from its .hess file):

| term (Eh) | ORCA | the examples | difference |
|---|---|---|---|
| ZPE | 0.04581307 | 0.04581307 | -2.9e-9 |
| thermal vibrational | 0.00222049 | 0.00222039 | -9.7e-8 |
| thermal rotational, translational | 0.00141627 | 0.00141628 | +6.8e-9 |
| kT (H - U) | 0.00094421 | 0.00094418 | -2.5e-8 |
| T S_vib (quasi-RRHO) | 0.00399543 | 0.00399571 | +2.8e-7 |
| T S_rot | 0.01003201 | 0.01003204 | +3.1e-8 |
| T S_trans | 0.01742549 | 0.01742554 | +4.8e-8 |
| G | -152.63545480 | -152.63545527 | -4.7e-7 (0.0003 kcal/mol) |

  The two examples give the same numbers to every digit; the GPU example's `quasi_rrho_entropy` equals the CPU tree's
  `thermo(qrrho=True)` to 2e-16 (relative) on modes from 1 to 3000 cm^-1 with freq0 50, 100 and 200 cm^-1, and its
  harmonic limit (freq0 -> 0) equals thermo's RRHO entropy to 4e-16. The residual against ORCA is not one constant:
  the thermal vibrational energy would need the reduced frequencies hc nu / kT scaled by -6.2e-5 and the entropy by
  +8.0e-5, and ORCA's own kT of the enthalpy is 2.5e-8 above two thirds of its 3/2 kT. With the frequencies of the
  output (0.01 cm^-1) instead of the .hess file G is 4.4e-7 off. The 1 mol/L state: +0.00301880 Eh = 1.8943 kcal/mol
  at 298.15 K in both examples, R T ln(c R T / 1 atm).

**The CPU example, old against new** (the laptop, 10 threads; `ts_example_variants.sh` with `EXAMPLE`, the eight
variants of the GPU script on HCN <-> HNC and H + H2): the same steps in all 16 runs and the same frequencies to the
0.1 cm^-1 printed (hcn_rijcosx's 2110.5 -> 2110.4: rounding); the largest gradient component at the end within 4e-7
Eh/Bohr (the search's last gradient instead of one at a separately converged density). The SCF work (`scf_work.py`;
Fock builds of the model + builds of the cheap model + cycles of its SCF):

| run | the search's first SCF, old -> new | the SCF at the saddle point, old -> new | all SCFs, old -> new |
|---|---|---|---|
| hcn_default | 2+5+2 -> 2+5+2 | 2+5+8 -> 2+4+2 | 32+83+95 -> 32+82+89 |
| hcn_rijcosx | 2+5+7 -> 2+5+2 | 2+5+8 -> 2+5+2 | 24+60+77 -> 24+60+66 |
| hcn_svp | 2+5+7 -> 2+6+6 | 2+5+8 -> 2+4+2 | 30+77+87 -> 30+77+80 |
| hcn_allon | 2+5+7 -> 2+6+6 | 2+5+8 -> 2+4+2 | 26+66+80 -> 26+66+73 |
| h3_default | 2+4+2 -> 2+4+2 | 2+4+6 -> 2+3+2 | 14+30+33 -> 14+29+29 |
| h3_rijcosx | 2+5+7 -> 2+4+2 | 2+4+6 -> 2+3+2 | 14+31+38 -> 14+29+29 |
| h3_svp | 2+5+7 -> 2+5+4 | 2+4+6 -> 2+3+2 | 24+44+63 -> 24+44+56 |

  (smd, svp_smd, sgx, allon_smd alike.) The wall times are the same (8 to 34 s a run): the two Fock builds of the
  model that every two-level SCF takes are most of an SCF of these molecules, and they stay. The projected def2-SVP
  orbitals start the def2-TZVP SCF about as well as PySCF's default guess for HCN (6 cycles of the cheap model
  against 7) and better for H + H2 (4 against 7).

**The GPU example, old against new** (node1, GTX 1650 Super; the same eight variants): the same steps in all 16 runs,
the same frequencies to the 0.1 cm^-1 printed (three last digits move by 0.1), the largest gradient component within
3e-6 Eh/Bohr. The SCF work:

| run | the search's first SCF, old -> new | the SCF at the saddle point, old -> new | all SCFs, old -> new | wall |
|---|---|---|---|---|
| hcn_default | 2+4+1 -> 2+4+1 | 2+3+6 -> 2+4+1 | 28+60+49 -> 28+61+44 | 127 -> 127 s |
| hcn_rijcosx | 2+3+6 -> 2+4+1 | 2+3+6 -> 2+4+1 | 22+45+48 -> 22+47+38 | 96 -> 96 s |
| hcn_svp | 2+3+6 -> 2+4+5 | 2+3+6 -> 2+4+1 | 30+65+51 -> 30+67+45 | 106 -> 105 s |
| h3_default | 2+2+1 -> 2+2+1 | 2+2+5 -> 2+2+1 | 14+21+23 -> 14+21+19 | 25 -> 25 s |
| h3_rijcosx | 2+3+5 -> 2+2+1 | 2+2+5 -> 2+2+1 | 14+22+27 -> 14+21+19 | 24 -> 24 s |
| h3_svp | 2+3+5 -> 2+3+3 | 2+2+5 -> 2+2+1 | 24+38+41 -> 24+38+35 | 27 -> 27 s |

**The symmetry number.** The new runs' G showed one outlier: GPU h3_smd 6.5e-4 Eh (0.41 kcal/mol, R T ln 2) above the
other SMD runs of H + H2 at the same frequencies. Its saddle point came out symmetric to 4.8e-6 Angstrom, D-infinity-h
within PySCF's tolerance of symmetry (`symm.geom.TOLERANCE` 1e-5 Bohr, divided by sqrt(1 + natm) in `detect_symm`),
symmetry number 2; the 15 others stopped 7e-5 to 2.2e-3 Angstrom from symmetric (geomeTRIC's dmax is 1.8e-3), C-
infinity-v, 1. The saddle point is D-infinity-h: 2 is right, and PySCF's tolerance gives it by chance. The point groups
of all 16 saddle points at other tolerances (the other molecules for false positives):

| tolerance (Bohr) | 1e-5 | 1e-3 | 1e-2 | 2e-2 | 5e-2 |
|---|---|---|---|---|---|
| H + H2, 16 saddle points | 1 Dooh, 15 Coov | 11 Dooh, 5 Coov | 16 Dooh | 16 Dooh | 16 Dooh |
| HCN <-> HNC | Cs | Cs | Cs | Cs | Cs |
| ORCA's water dimer | C1 | Cs | Cs | Cs | Cs |
| water, 0.002 Angstrom of noise | Cs | Cs | Cs | Cs | C2v |
| CHFClBr | C1 | C1 | C1 | C1 | C1 |

  The examples now take the point group within 0.01 Bohr (`lib.temporary_env(symm.geom, TOLERANCE=1e-2)` around
  `thermo`, whose `rotational_symmetry_number` reads it), print it with its symmetry number beside G, and take
  `SYMMETRY_NUMBER` in its place where it is set (the rotational entropy corrected by R ln(sigma_detected / sigma)).
  The tolerance is not a guarantee (water with 0.002 Angstrom of noise stays Cs at 0.01 and 0.02), and a larger
  molecule meets a smaller one (sqrt(1 + natm)): for a symmetric saddle point the printed group is to be checked. A
  large molecule's transition state is almost always C1, where none of this matters.

**The final examples** (the point group within 0.01 Bohr; `p43_final` on node1, `p43_cpu_final` on the laptop): the
searches as before; every H + H2 saddle point D-infinity-h, symmetry number 2, every HCN one Cs, 1. G of one saddle
point now agrees between the variants that find it: H + H2 within 6e-7 Eh in the gas phase (-1.64679014 to
-1.64679081) and 3e-7 in SMD water (-1.64042287 to -1.64042308), HCN within 3e-7 except allon (2.4e-6, a saddle point
1 cm^-1 apart in the CH stretch) and the GPU's rijcosx (6e-6, the search that stopped at 1.6e-4 Eh/Bohr, part 42). GPU
against CPU for the same variant: 7e-9 to 2.2e-7 Eh (hcn_smd -93.36742301 both; h3_default -1.64679014 and
-1.64679020). The thermochemistry check on node1's PySCF 2.14 gives the GPU example's numbers of the laptop to every
digit. HCN <-> HNC at 298.15 K: in the gas phase, 1 atm, G - E = -0.010115 Eh (ZPE 0.010879, thermal enthalpy
0.003777, -T S -0.024771); in SMD water, 1 mol/L, -0.007391 Eh (ZPE 0.010597, thermal enthalpy 0.003777, -T S
-0.021766). Its quasi-RRHO entropy is the harmonic one within 1e-9 Eh: no real mode below 2000 cm^-1.
- **Data:** `bench/results/node1/p43_ts_examples.txt` (the check against ORCA, the point groups, the four batches of
  runs with their SCF work).

### Not done
- **The free energy of activation itself**: the examples give G of the saddle point; the reactant's minimum, with the
  same model and thermochemistry, is a run of its own (no example has the minimum's free energy yet).
- **Removing the first SCF of the search**: geomeTRIC evaluates the guess again at its first step, which the start
  Hessian's SCF has converged; PySCF's engine has no way to hand it the energy and gradient of that SCF.
- **Hindered rotors and other anharmonic corrections**: the quasi-RRHO entropy is the only treatment of the soft modes.

## Pruning: low-density grid points and a VV10 pair cutoff, measured on a Hessian (laptop), 2026-11-26
The user, after the transition-state workflow: "Is any form of pruning being used or does that introduce unacceptably
large errors?", then "Yes please do that" to measuring the two prunings not in use, on the 16-atom radical's Hessian
(each one's frequency error and time saved) before anything goes near the 57-atom runs.
- **In use already**: the angular pruning of every grid (PySCF's NWChem scheme, the default of both trees; ORCA-like
  for the COSX grids). On caffeine, wB97M-V/def2-TZVPD at a fixed density, it moves E_xc on (99,590) by 5e-9 Eh with
  55% of the points and E_nlc on (50,194) by 2e-8 with 68% (`bench/results/wb97mv-tzvpd/xc_grids.log`); Treutler's
  pruning has 40 times the potential error, SG-1 on the VV10 grid 7 times (opt-in only, the user's decision of
  2026-11-02). The integrals are screened (the Hessian's two-density bound at 1e-13).
- **Not in use**: density-based pruning (`small_rho_cutoff`, 0 by default since upstream #3192 of 2026-04-20, whose
  commit gives no reason) and any cutoff in the VV10 pair kernels, which take every pair of points.
- **Files:** `bench/diag/prune/prune_check.py` (the variants of one Hessian; `--opt` the minimum first; `--big` the
  grids of a molecule from its initial guess, an XC potential on the full and the pruned grids, and the VV10 kernel
  with and without the cutoff), `vv10_cut.c` (the cutoff kernels), `summarize.py`. Data: `bench/results/prune/`.
- **Workload:** the audit's 4-methoxyphenoxyl radical (16 atoms, 321 functions, doublet) at the model's minimum
  (geomeTRIC, 10 steps, max gradient 1.4e-5; lowest mode 90.1 cm^-1), the model of `examples/wb97mv_ts.py`
  (wB97M-V/def2-TZVP, (99,590), (50,194), SMD water, two_level, response grids 2/1), Hessian with `grid_response`
  and `sgx_response` (RI-J in aug_etb); 10 threads, `max_memory` 12000. The 57-atom doublet of the audit
  (`fmnh_hnco.xyz`) for the point counts and kernel times. Power profile 'balanced' (not benchmark-ready): compare
  within a run.

### The two prunings
- **Low-density points** (`mf.small_rho_cutoff = c`): when the SCF builds its grids (at its first Fock build, from
  that density), PySCF drops the points where |rho w| < c / npoints, so that at most c electrons go. That covers
  the XC and VV10 grids of the SCF and of the two-level cheap model (a copy); the gradient and the Hessian then use
  the same points, and the Hessian's grid response is that of the energy on them. The response grids
  (`second_grids`, `second_nlcgrids`) are separate and stay whole; variant `rhoall` prunes them too, from the
  converged density (in the script; no option does it).
- **VV10 pair cutoff** (`vv10:R`): the Hessian's two pair kernels of many densities, `eval_f_t` (the density
  responses of the energy term and of every CPHF iteration) and `eval_EUW_with_weight1` (the weight derivatives),
  from a scratch library (`vv10_cut.c`, the tree's kernels except for the skip): a pair of blocks of 128 points is
  left out when their bounding spheres are more than R Bohr apart, the same decision for (i, j) and (j, i). The
  points go to the kernel in the order of a k-d split into blocks of 128 (compact blocks). The SCF, the gradient and
  the other VV10 terms (ground-state sums, the points' motion) are exact. With every pair kept the library's kernel
  is bitwise the tree's in the tree's order, and in the k-d order within 3e-17 (weight terms 5e-15); the Hessian of
  `vv10:0` is the reference's within 1.5e-12.

### Errors (the radical)
The variants of the low-density cutoff start their SCF from the reference's density, the reference from the initial
guess. The two converge to points 2e-11 Eh apart that differ by 0.0023 cm^-1 in a frequency (754 cm^-1) and 1.2e-6 in
a Hessian element: the control `rho:0` (the variants' path, nothing pruned) shows exactly that, and is the base for
the low-density rows below. A second reference at the end (`ref2`) is the first within 1.3e-12.

| pruning | points kept: XC, VV10 kernels | dE (Eh) | largest frequency change | dG (kcal/mol) |
|---|---|---|---|---|
| low density 1e-7 | 0.857, 0.904 | +7e-11 | < 5e-5 cm^-1 | +1e-6 |
| low density 1e-6 | 0.842, 0.886 | +9e-10 | 0.0003 | +5e-6 |
| low density 1e-5 | 0.823, 0.869 | +1.2e-8 | 0.0029 | +5e-5 |
| low density 1e-4 | 0.801, 0.851 | +2.7e-7 | 0.026 (the mode at 244 cm^-1) | +6e-4 |
| 1e-6, response grids too (0.830 and 0.892 of their points) | | +9e-10 | 0.0003 | +5e-6 |
| VV10 pairs beyond 12 Bohr (0.999 of the block pairs kept) | | 0 | < 5e-5 | 0 |
| VV10 9 Bohr (0.956; 0.983 on the response grid) | | 0 | < 5e-5 (Hessian 3.7e-7) | 0 |
| VV10 6 Bohr (0.774; 0.883) | | 0 | 0.0012 (1537 cm^-1) | -2e-6 |

The gradient of every low-density variant is within 1.07e-6 Eh/Bohr of the reference's, and so is the control's:
that too is the convergence point, not the pruning.

### Time
- **The radical's Hessians are a poor clock**: 391-447 s for the same work. Consecutive Hessians drifted by 5-10%,
  and two artifacts of the script showed: the low-density variants' VV10 Fock derivative (3.9 -> 29 s) made its pair
  data again because the reference SCF, kept alive beside each variant, left no room under `max_memory` for keeping
  it (`hessian/rks.py`: kept if 6 arrays fit in half the free memory), and the XC grid response of `vv10:0` took 93 s
  for 58 (a cache of the other variant's grids). Against parts no pruning touches (the two-electron terms, the CPHF
  solver), the XC on the pruned grid took 0.88 (1e-7), 0.86, 0.83, 0.82 of the control's time, and the VV10 kernel
  calls 0.81, 0.79, 0.76, 0.74 (the square of the points kept: 0.82, 0.78, 0.76, 0.72).
- **The 57-atom grids** (initial guess's density; `fmnh_hnco_grids.log`): at 1e-7 the XC grid keeps 0.832 of
  1,822,368 points (1e-6 0.819, 1e-5 0.803, 1e-4 0.785), the VV10 kernels 0.861 of 361,016 (0.848, 0.831, 0.814), the
  response grids 0.824 (XC level 2) and 0.866 (VV10 level 1), the cheap model's 0.847 (XC level 1). One XC
  potential, alternated (ABBA): full grid 49.4 and 49.8 s, 1e-7 42.7 and 42.9 s (0.863), 1e-6 0.853, 1e-5 0.841,
  1e-4 0.827; E_xc moves by 1e-10, 7e-10, 2.7e-8, 1.7e-7 Eh.
- **The VV10 kernel at 57 atoms** (`eval_f_t`, 16 densities; the tree before and after: 83.6 and 82.1 s on the SCF's
  VV10 grid, 32.4 and 32.2 s on the response grid):

  | cutoff | block pairs kept, time: SCF's VV10 grid | response grid | largest relative change of the result |
  |---|---|---|---|
  | none (the library) | 1.000, 83.2 s | 1.000, 32.5 s | 7e-18 |
  | 16 Bohr | 0.944, 77.9 s | 0.972, 31.4 s | 8e-10, 1.5e-9 |
  | 12 Bohr | 0.777, 64.0 s | 0.845, 27.4 s | 4.5e-9, 6.4e-9 |
  | 9 Bohr | 0.557, 46.0 s | 0.640, 20.8 s | 2.4e-8, 3.2e-8 |
  | 6 Bohr | 0.318, 26.3 s | 0.389, 12.6 s | 5.3e-8, 8.3e-8 |

  The time is the fraction of pairs kept. The same measure on the radical (`radical_kernels.log`): 8e-10 at 12 Bohr,
  7.5e-9 at 9, 3.5e-8 at 6, where its frequencies moved by at most 0.0012 cm^-1: the 57 atoms at 9 Bohr change the
  kernel as much as the radical at 6.
- **Projected on the 57-atom Hessian** (the audit's parts, about 18,500 s with the RI-J response): the low-density
  cutoff at 1e-7 on the SCF's grids takes about 590 s from its XC terms (4300 s on that grid, 0.863), 350 s from the
  VV10 pair terms on that grid (1340 s, 0.741 of the pairs) and 30 s from the Fock derivative: about 16 min (5%).
  With the response grids pruned too, another 450 s from the CPHF's XC (3240 s) and 435 s from its VV10 (1920 s):
  about 31 min (10%). A step of the search (RIJCOSX, about 1040 s; XC 192 s, VV10 58 s): about 42 s (4%); the SGX
  grids are not pruned. The VV10 pair cutoff, alone: about 8 min at 12 Bohr, 17 at 9, 28 at 6 (the energy term's
  623 + 442 s of these two kernels and the CPHF's, of which `eval_f_t` is about 80%); on the pruned grids three
  quarters of that. The whole workflow (two Hessians, 30 steps, about 18 h): about 53 min from the low-density
  cutoff on the SCF's grids, 83 min with the response grids, and 30 min more from VV10 pairs beyond 9 Bohr.

### At two saddle points, with soft modes
The user: "Could you perform some of this on a system with low frequencies and an imaginary one?" Two symmetric
hydrogen exchanges, doublets, the same model, found with `prune_check.py --ts` (the example's search from the exact
Hessian at a guess, tighter thresholds: max gradient 1e-4): CH3. + CH4 (9 atoms; imaginary mode -1763.8 cm^-1, the
torsion of the two methyls 55.6 cm^-1) and CH3O. + HOCH3 (11 atoms; -2596.7 cm^-1, the torsion of the two molecules
about the O...O axis 34.1 cm^-1, methyl torsions 146-180 cm^-1). A third, ArO. + CH4 (21 atoms), was stopped after
23 steps: from a guess with O-H 1.10 and H-C 1.42 Angstrom the search moved the H onto O (1.00) and the methyl away
(2.48) while the energy rose by 17 kcal/mol, no path to a saddle point of the ground state (`<S^2>` 0.765-0.769
throughout); the guess was poor for so endothermic a reaction (`aro_ch4_search_stopped.log`).

Changes against the control rho:0 (the SCF from ref's density, nothing pruned), cm^-1 and kcal/mol; the VV10 rows
against ref (the same SCF):

| | CH3. + CH4: imaginary, 55.6 torsion, dG | CH3O. + HOCH3: imaginary, 34.1 torsion, dG |
|---|---|---|
| ref against rho:0 (the SCF's convergence point) | 0.0009, 0.0019, 1e-5 | 0.018, 0.005, 5e-5 |
| low density 1e-7 | 0.0000, 0.0003, 2e-6 | 0.0001, 0.0002, 3e-6 |
| low density 1e-6 | 0.0001, 0.0026, 1.5e-5 | 0.0002, 0.0017, 2.4e-5 |
| low density 1e-5 | 0.0018, 0.028, 1.6e-4 | 0.0013, 0.013, 1.9e-4 |
| low density 1e-4 | 0.016, 0.25, 1.5e-3 | 0.010, 0.12, 1.8e-3 |
| VV10 9 Bohr (0.999 of the block pairs kept in both) | 0, 0, 0 | 0, 0, 0 |
| VV10 6 Bohr (0.989; 0.963) | 0.0000, 0.0001, 0 | 0.0001, 0.0008, 0 |
| VV10 4 Bohr (0.899; 0.858) | 0.0006, 0.0015, 4e-6 | 0.0045, 0.0020, 1e-5 |

The soft modes are the most sensitive to the low-density cutoff, about ten times the radical's modes (0.0026 against
0.0003 cm^-1 at 1e-6), and the error grows tenfold per decade of the cutoff; at 1e-7 and 1e-6 it stays below what the
SCF's own convergence point does to the same modes. The imaginary modes move less than the soft ones. The VV10
cutoff at 4 Bohr, which leaves out 10-14% of the pairs of these small molecules, moves no imaginary or soft mode by
more than 0.005 cm^-1 (a C-H stretch by 0.03). The XC on the pruned grids took 0.91 and 0.89 (1e-7) of the control's
time against the untouched parts. Data: `ch3_ch4_*`, `meo_meoh_*` in `bench/results/prune/` (search logs, the
Hessians, summaries, the guesses and saddle points).

### In the examples
The user: "Yes please do that" to "Should I commit and push it, and add the 1e-7 cutoff to both examples?". `make_mf`
of `examples/wb97mv_ts.py` and of `examples/wb97mv_ts_gpu.py` sets `mf.small_rho_cutoff = 1e-7`. Every SCF of the
workflow (the start Hessian's, the search's, the saddle point's) prunes its grids from the density it starts from:
with the examples' reuse of densities, the converged one of the geometry before (the first SCF from its guess).
- **GPU4PySCF's pruning** (read in the tree: `dft/rks.py`, `dft/uks.py`, `dft/gen_grid.py`): the same rule at the
  same moment, from the total density for UKS. `prune_by_density_` keeps `atm_idx` and `quadrature_weights` with the
  points, pads to the alignment and clears the cache of AO indices. The two-level cheap model prunes grids of its own
  (reset copies), `mf.cphf_grids` stays whole, and the Hessian's grid-response terms work on whole copies that they
  build again (`grids.copy()` then `build(sort_grids_of_each_atom=True)`): the GPU Hessian's grid response is then
  that of the whole grid and its other XC terms those of the pruned points, a difference of the size of the pruning
  (the CPU tree's grid response is on the pruned points). A latent bug there that the examples do not reach:
  `rks.initialize_grids` sets `ground_state` only where it builds `mf.grids`, so with a cutoff an SCF whose VV10 grid
  alone was reset (`mf.nlcgrids.atom_grid = ...` after a first run) would stop with an UnboundLocalError.
- **PySCF's UKS prunes only from the two spins' densities**: its `initialize_grids` given their sum builds the grids
  whole without a word (the first count of points below fell into it; the SCF passes the two spins).
- **Old against new** (the committed examples against these, eight variants each on HCN <-> HNC and H + H2 with
  `ts_example_variants.sh`, compared by `bench/diag/prune/compare_runs.py`; `bench/results/prune/examples_ab.txt`).
  CPU (the laptop): the same steps, SCF work and frequencies (to the printed 0.1 cm^-1) in all 16 runs, E at the
  saddle point within 1e-10 Eh, G within 2.4e-9 Eh (1.5e-6 kcal/mol); 8-33 s a run either way. At the saddle points
  (`count_points.py`, the converged density) HCN keeps 0.906 of the XC grid's points and 0.909 of the VV10 grid's,
  H + H2 0.929 and 0.933. GPU (node1): the same steps, SCF work and frequencies in all 16 runs, E within 1e-10 Eh, G
  within 2e-10 Eh (unchanged in 10 runs), 24-128 s a run either way. That is less than the CPU's change, so the GPU's
  points were counted after its SCFs (`count_points_gpu.py`): it prunes as much (HCN 0.908 and 0.911 of the nonzero
  weights, H + H2 0.929 and 0.933, the two-level SCF alike). One difference: its Hessian's grid response stays on
  whole grids (above).

### Not done
- **No 57-atom Hessian with either pruning**; the projections are from the parts measured in the audit.
- **A cutoff in the tree**: `mf.small_rho_cutoff` is an existing option (the SCF's grids); pruning the response grids
  and the VV10 block cutoff (two kernels in `lib/dft/nr_numint.c`, a sorted point order in `_VV10HessData`) would
  be code, on the GPU too, where only the examples' runs above were made (nothing timed there).
- **A larger complex**: the two saddle points have soft modes between their molecules, but are too small for a VV10
  cutoff of 9-12 Bohr to leave anything out; at 57 atoms the kernel's error was measured, not its frequencies.
- The SCF's own VV10 kernel (`VXC_vv10nlc_sym`, 43 s of a search step) and the points' motion (`grid_response_sorted`,
  205 s of the 57-atom Hessian) without the cutoff.

## The CPHF: fewer trial vectors per cycle, measured (laptop), 2026-11-26
The user: "For the CPHF is there an alternative approach to solving those equations that is more performant?". The
answer listed five candidates on top of `solve_residual` (one trial space for all perturbations, the Hessian's error
quadratic in the residual). The user, to the first: "Sure check into one first to see if it's worthwhile". That
candidate: each cycle adds one direction per perturbation still above tol (the block of preconditioned residuals,
orthonormalized against the trial space by a pivoted QR, a direction dropped below 1e-2 tol). If the residuals of
all perturbations gathered on a few slow directions, the block would be of low rank, and keeping only its large
directions would save responses.
- **Method** (`bench/diag/cphf/trial_rank.py`; `bench/results/cphf/`): the 4-methoxyphenoxyl radical at its minimum
  (16 atoms, 48 perturbations) and the model of `examples/wb97mv_ts.py` (SMD water, the grid cutoff 1e-7, two-level
  SCF, response grids 2/1, `grid_response`, SGX_RESPONSE). The Hessian's CPHF was solved eight times from the same
  H1 with the same response function:
  - ref and, at the end, ref2: the tree's solver;
  - abs:1e-5, abs:3e-5: directions below that size dropped;
  - rel:1e-3, rel:1e-2, rel:1e-1: directions below that fraction of the cycle's largest residual dropped;
  - tight: tol 1e-6.

  Every variant stops on the true residuals at tol 1e-4. A variant's Hessian is ref's plus the difference of the
  terms of the CPHF solution (`_hess_elec_mo1` of both spins).
- **The blocks are nearly of full rank.** The sizes of ref's cycles (the pivoted QR's diagonal):

  | cycle | largest residual | block | directions above 1e-6 / 1e-5 / 3e-5 / 1e-4 | 1e-3 / 1e-2 / 1e-1 of the largest |
  |---|---|---|---|---|
  | 1 | 0.51 | 48 | 45 / 45 / 45 / 45 | 45 / 45 / 24 |
  | 2 | 0.10 | 48 | 45 / 45 / 45 / 45 | 45 / 45 / 24 |
  | 3 | 0.030 | 48 | 45 / 45 / 45 / 45 | 45 / 39 / 16 |
  | 4 | 0.0077 | 47 | 45 / 45 / 40 / 31 | 45 / 34 / 8 |
  | 5 | 0.0013 | 24 | 24 / 23 / 22 / 8 | 24 / 23 / 8 |
  | 6 | 1.7e-4 | 4 | 4 / 4 / 2 / 2 | 4 / 4 / 3 |

  The directions of a full cycle span two to three decades (cycle 2: largest 0.096, median 0.0097), with none near
  any threshold that keeps the accuracy. The three of 48 always missing are the translations (size 2e-11): the
  pivoted QR already leaves them out, so translational invariance is already used, except in the first call (the
  uncoupled solutions of all 48, 1% of the vectors).
- **The variants**:

  | | calls | vectors | response | max\|df\| against tight (cm^-1) |
  |---|---|---|---|---|
  | ref | 7 | 256 (48, 45, 45, 45, 45, 24, 4) | 111.9 s | 0.0001 |
  | abs:1e-5 | 7 | 255 | 112.4 s | 0.0001 |
  | abs:3e-5 | 7 | 248 | 109.7 s | 0.0001 |
  | rel:1e-3 | 7 | 256 | 112.5 s | 0.0001 |
  | rel:1e-2 | 7 | 249 | 114.3 s | 0.0004 |
  | rel:1e-1 | 8 | 230 | 112.5 s | 0.0007 |
  | tight (tol 1e-6) | 9 | 366 | 170.2 s | 0 |
  | ref2 | 7 | 256 | 120.6 s | 0.0001 |

- **A call of the response costs 3.3 s plus 0.36 s per vector** (least squares over the 59 calls; 4 vectors 4.6 s, 45
  vectors 19.1 s). Ref's seven calls carry 22 s of fixed cost, a fifth of its 112 s. What it is was not measured
  (per-call setup of the responses: the AO values of the response grids and of SGX's grid, VV10's ground-state
  terms). A solver that needs fewer cycles saves that too.
- **Verdict: not worth it.** At most 3% fewer vectors, inside the laptop's drift (ref2 took 8% longer than ref for
  the same work). The most aggressive rule took 10% fewer vectors but one call more, for the same time and 0.0007
  cm^-1. The tolerance has no slack either: tight costs 43% more vectors for 0.0001 cm^-1. At the audit's starting
  geometry (not a minimum) the same radical took 224 vectors in six calls; this minimum takes 256 in seven.
- **Not done**: 57 atoms (171 perturbations), whose blocks were not looked at; the radical's show no sign of low rank.
  The other candidates: a preconditioner that handles the coupling, single-precision responses, a start from the
  other Hessian of the workflow.

## SGX and a solvent model: their order, and upstream's guard (laptop), 2026-12-01
Upstream merged the fork's fix of the SGX gradient scanner on 2026-11-30 (pyscf/pyscf#3693, the user's first pull
request: `2decf7302`'s line with a smaller test). Its maintainer followed with #3695, which makes
`_SGXHF.nuc_grad_method` raise when the solvent model was applied before SGX. The user: "Add the #3695 guard to the
fork".
- **The trap.** With the solvent on first (`mf.PCM().RIJCOSX()`, `sgx_fit(mf.PCM())`) the SGX class is the outer
  one, its `nuc_grad_method` returns the SGX gradients of the solvated SCF, and the solvent's terms are left out
  without a word. dE/dz of O in water, def2-SVP, minus a central difference of the energy (step 2.5e-4 A), Eh/Bohr:

  | | SGX, then the solvent | the solvent, then SGX |
  |---|---|---|
  | upstream master + #3693: RHF, `sgx_fit(pjs=True)`, PCM | -1.2e-8 | -1.2e-2 |
  | the fork (`8b430d696`): RKS PBE0, `RIJCOSX()`, PCM | -2.1e-6 | -1.1e-2 |
  | the fork: RKS PBE0, `RIJCOSX()`, SMD | 3.3e-6 | 14 |

  The examples apply `RIJCOSX()` and then `SMD()`, the order that is right.
- **The change** (the PySCF fork, `954577c52` on `perf`; pushed on 2026-12-01 at the user's word, "can you push, tag,
  and pin?", as tag `perf-2026-12-01`, the pin of workspace `15242fd`): upstream's six lines word for
  word in `pyscf/sgx/sgx.py`, so that a rebase onto a master with #3695 merges them. `mf.PCM().RIJCOSX()`,
  `sgx_fit(mf.PCM())` and `mf.SMD().COSX()` raise NotImplementedError ("Solvent must be applied after SGX"); the
  right order gives the numbers of the table as before.
  `sgx/test/test_sgx.py::test_grad_solvent_order` (HF/STO-3G, 0.4 s): both spellings of the refused order, and for
  the allowed one the gradient against a central difference to 5e-8 (measured 4e-9; the solvent moves that component
  by 3e-3). It fails without the guard. The test sets `grids_level_energy = None`: with RIJCOSX's energy step on
  grid level 2 the gradients are those of the SCF's grid (`test_rijcosx_grad`), 3e-4 Eh/Bohr from the derivative of
  the reported energy for this molecule in STO-3G.
- **Checks**: the fork's `sgx solvent grad` tests, 466 passed and the known `test_smd_grad::test_grad_solvent`
  (1.17e-4 against 1e-4, in unmodified PySCF too); `examples/wb97mv_ts.py` on HCN <-> HNC and H + H2 with `smd`,
  `rijcosx`, `allon` and `allon_smd` (`ts_example_variants.sh`, `scratch/guard_ts`): steps, frequencies, largest
  gradient and G as in `scratch/p45/p45_cpu.log`, to every digit printed. flake8 on the added lines: clean; it
  reports two older lines of the fork's `pyscf/sgx` (`sgx.py:298` E125, `sgx_jk.py:1229` F841, an unused `nmo`).
- The GPU tree builds its COSX gradients on those of the model below it (`_COSX.Gradients` wraps
  `super().Gradients()`), so by its code either order keeps the solvent's terms. Not run.
  - **Run on 2026-12-06** (node1, tag `perf-2026-12-06`; water, wB97X/def2-SVP, PCM and SMD, COSX and RIJCOSX): the
    reading above was wrong, the reverse order does not run there, and it never gives a gradient without the
    solvent's terms. A solvent model and then `.RIJCOSX()` is refused by `density_fit()` (`RuntimeError: It is
    recommended to call density_fit() before applying a solvent model ...`). A solvent model and then `.COSX()`
    gives the energy of the other order (to all digits), and `mf.Gradients()` stops with `TypeError: Cannot create
    a consistent method resolution order (MRO) for bases _COSXGradients, PCM_COSXGradientsGradients`: safe, with a
    message that does not say what to do. With SGX first the gradients agree with central differences of the
    energy to 5e-8 Eh/Bohr in the three combinations the check reached (COSX with PCM, COSX with SMD, RIJCOSX
    with PCM; it stopped at the refusal before RIJCOSX with SMD, which the unit test
    `test_cosx_gradients[uks_wb97x_rijcosx_smd]` of sgx/tests/test_sgx.py has against central differences).
- **Also seen on upstream master** (`df3ecc07f`, still in `307b0c86b`): every SMD calculation raises
  `AttributeError: 'SMD' object has no attribute 'rfroot'` since #3536 (2026-11-14, in no release);
  `SMD.__init__` does not set the two attributes `PCM.__init__` gained. Upstream's CI builds without `ENABLE_SMD`
  and skips the SMD tests. The fork's base is older and does not have it; a rebase will meet it.

## node1 after its upgrade to Ubuntu 26.04: the venv and the CUDA build, 2026-12-03
node1 came back on 2026-12-03 as Ubuntu 26.04.1: kernel 7.0, python3 3.14.4, gcc 15.2, glibc 2.43, cmake 4.2.3,
the same driver branch (595). The trees built before still loaded, but nothing started or built the usual way.
Both repairs are in the scripts; neither changes `~/opt/cuda-12.9.1`.
- **The venv.** `.venv-gpu/bin/python3` linked to `/usr/bin/python3`, now 3.14, while the packages are in
  `lib/python3.12`: after `source scripts/node1-gpu-env.sh` python found no numpy, CuPy or PySCF. At the user's
  word ("feel free to repoint the venv python") the link and `pyvenv.cfg` point at uv's CPython 3.12.13
  (`uv python install 3.12`; the old file is kept as `pyvenv.cfg.before-2026-12-03`). The packages import as they
  are. For a new venv `scripts/node1_gpu_venv.sh` takes `PYTHON="$(uv python find 3.12)"`.
- **The CUDA build** failed for two reasons:
  - nvcc 12.9 refuses gcc above 14, and with `-allow-unsupported-compiler` it cannot parse the headers of gcc 15.
    The user installed `g++-14`. It is nvcc's host compiler now (`CMAKE_CUDA_HOST_COMPILER`), and gcc-14 and
    g++-14 compile the C and C++ files.
  - glibc 2.43 declares `rsqrt`, `sinpi`, `cospi` and their float versions with `noexcept`, and the toolkit's
    `crt/math_functions.h` declares them without: "exception specification is incompatible with that of previous
    function" in every CUDA file, with g++-14 as well. nvcc takes its headers from next to itself
    (`nvcc.profile`: `TOP = $(_HERE_)/..`), so the build runs the nvcc of a copy, `build/cuda-12.9.1-glibc-2.43`
    on node1 (49 MB): `nvcc`, `nvcc.profile` and `include/` are copied, the six declarations say
    `noexcept (true)`, and everything else links to the toolkit.

  `scripts/node1_gpu4pyscf_tree.sh` makes the copy when it is missing, configures with these compilers, and starts
  a build directory over that was configured before the upgrade, so the next builds of `gpu4pyscf` and
  `gpu4pyscf-base` are full ones. It also takes `gpu4pyscf-pr`, the staging tree for upstream pull requests
  (`source scripts/node1-gpu-env.sh pr`). `scripts/gpu_setup.sh` (other machines) is unchanged; on a system this
  new it would need the same two things.
- **Checked** by running the script from nothing on upstream master (`4007fbda` with the allocator change prepared
  for upstream; master has 11 CUDA libraries, without v1.9.0's `libmgrid_v2`): built in about 2 minutes, a second
  run takes 1 s; `gpu4pyscf/lib/tests/test_cupy_helper.py` 30 passed; water B3LYP/def2-TZVP -76.4629276109 Eh, as
  from the v1.9.0 tree built before the upgrade.
- **Open.** `nvidia-smi` stops with "Driver/library version mismatch" until node1 is rebooted: an `apt upgrade` of
  2026-12-03 installed the 595.112.07 libraries while the 595.99.02 kernel module is loaded (DKMS has 595.112.07
  for the running kernel). CUDA programs ran meanwhile.

## GPU4PySCF, part 43: the saddle-point workflow of the GPU example at wB97M-V/def2-TZVPD, its time and its memory (node1), 2026-12-04/06
The user: "Could you audit the gpu4pyscf transition state optimization workflow given in the example files? It will
be the wb97m-v/def-tzvpd one. I am interested in where the time is spent and if it can be speed up as well as memory
usage and where it can be lowered." `examples/wb97mv_ts_gpu.py` had been run on HCN <-> HNC and H + H2, and its
Hessian on a 16-atom radical (parts 41 and 42, def2-TZVP). Its phases had not been timed against each other on one
molecule, its search had not been profiled, and the device memory of its parts had not been recorded.
- **Workload:** the example as it is, in def2-TZVPD, on a hydrogen transfer between two heavy-atom fragments, CH3O +
  HOCH3 -> CH3OH + OCH3 (11 atoms, a doublet, UKS; 217 functions, 18 + 17 electrons), from a guess with the H halfway
  between the two O atoms (`bench/geom/meo_meoh_ts_guess.xyz`): XC grid (99,590), 319,232 points, VV10 grid (50,194),
  65,536 points (both after `small_rho_cutoff`), `cphf_grids` level 2, the two-level SCF and CPHF, `grid_response`,
  exact J and K, gas phase; single points in def2-SVP, in SMD water and of the 16-atom radical of part 41. The GTX
  1650 Super: 3713 MiB, 175 MiB of them held by the desktop; double precision at about 135 GFLOPS in a GEMM.
- **Tools:** `bench/gpu/ts_audit.py` runs the example's own text (`ts_example.py` replaces the molecule, the basis and
  the switches) with the parts of `prod_parts.py` timed between device synchronizations and the memory sampled every
  50 ms: the device memory in use (what the process holds less the free blocks of CuPy's pool; the CUDA context,
  about 250 MiB, is in it), charged to the phase of the workflow and to the innermost timed part. `--single-point`;
  `--h0 FILE --stop-after-search` for a search alone; `--on`, `--conv`, `--mfset`, `--hset`; `--ballast MIB` holds that
  much device memory for the whole run, so that the job sees a smaller card (`--ballast-from hessian`: from the
  start of the Hessian on, after the SCF of a run without it). `scf_path.py`: the SCFs of a finished
  search's first steps again, through a scanner, with other settings. `xc_parts.py`: the parts of a build of the XC
  potential. `hess_gr_parts.py`: the helpers of the XC Hessian terms with and without the grid response (`--old`,
  `--ao-pairs`: the same terms by the code before, on the same orbitals). `gr_weights.py`: the second derivatives of
  the weights at any geometry, without an SCF. `syrkx_bench.py`: symmetric products against GEMMs.
  `scf_conv_pair.py`: the SCF at several thresholds on the whole card and under a ballast, where the two end and by
  which orbital rotation their densities differ (`--k-ranges`: the cheap model's first energy against the ranges of
  grid points of its K).
- **Data:** `bench/results/node1/p45_ts_audit.txt` (the reports), `p45_ts_audit.jsonl` (every run's parts and peaks).
- **Commits:** gpu4pyscf `perf` 158da4fa (the UKS density from the orbitals), c8724c71 (the Hessian's grid-response
  terms), 606f4a91 (`two_level_confirm`), c5439b19 (`launch_with_pool_released`), 87fff2ee (two unused
  assignments), merged into `exp/prim-screen` 25ffd869 and tagged `perf-2026-12-06` (19 files, Python only: the
  libraries of perf-2026-11-25c serve), which `scripts/pins.txt` and the README's table name now. Committed on
  2026-12-06 at the user's word ("Could you commit this updated work and update the gpu4pyscf-env.sh and any
  necessary pinning?") and pushed the same day at their word ("Please push it"). No script is named
  `gpu4pyscf-env.sh`: `scripts/gpu-env.sh` names no version (it puts the tree that `gpu_setup.sh` checked out at
  the pin first on PYTHONPATH), so the pin is what moved, and `gpu_bench.sh` runs the unit tests of this part's
  files too (the two grid-response files, `gto/tests/test_int1e_grids*.py`).

### Where the time went (tag perf-2026-11-25c)
2060 s and 34 steps to E = -230.7510405795 Eh, with the frequencies -2107.0, 48.1, 119.9, ... cm^-1:

| phase | s | share | |
|---|---|---|---|
| start SCF | 27.8 | 1.3% | 2 Fock builds of the model, 22 of the cheap model |
| start Hessian | 483.7 | 23.5% | |
| search, 34 steps | 1038.0 | 50.4% | 35 SCFs 847.7 s (24.2 s each), 35 gradients 188.9 s (5.4 s each) |
| final SCF | 17.6 | 0.9% | |
| final Hessian | 492.5 | 23.9% | |

**A step of the search (29.6 s).** The SCF, 24.2 s: the XC potential on the model's grid 7.2 s (2 builds of 3.6 s),
on the cheap model's grid 6.5 s (15 builds of 0.43 s), J 3.0 s (15 builds), the exact K 3.0 s (2 builds, both ranges
in each), the VV10 kernel 2.0 s, the seminumerical K 0.9 s, the rest 1.5 s. The gradient, 5.4 s: J and K 4.2 s (two
passes over the derivative integrals: J + hyb K of the full range, then the long-range K), XC 1.0 s, VV10 0.1 s. The
SCFs of this radical are slow ones: from the density of the step before, the cheap model's SCF gains a factor of
about 1.4 per cycle along one soft rotation (what an SCF leaves at its end is the beta hole turning into the other
2p lone pair of an O atom: "Memory" below), and an SCF of the search takes
15 builds of the cheap model on average (19 in the first steps) where those of HCN <-> HNC take 8.

**The search itself** is a slide down a flat valley: the energy falls at every step but one, by 7.2e-3 Eh in all;
steps 5 to 21 are as long as geomeTRIC lets a step of a saddle-point search be (`tmax`, 0.03 A), and the last ten
steps, after the gradient criteria were first met at step 24, still lower the energy by 8.2e-5 Eh (1e-5 Eh a step:
criteria of the Q-Chem kind, the gradient with the energy or the displacement, would not have ended it earlier).

**A Hessian (486 s; the single point at the guess).**

| part | s | share | |
|---|---|---|---|
| XC terms with the grid response | 166.7 | 34% | the second derivative 91.1 s, the Fock derivative 75.6 s; without the grid response 36.2 + 29.6 s |
| CPHF | 152.7 | 31% | 7 responses of the cheap model 115.1 s (J and K 65.5 s in 14 passes, the XC kernel 43.3 s, VV10 5.4 s), 1 of the model 37.5 s (VV10 16.6 s, J and K 11.3 s, XC 7.7 s) |
| J and K derivative integrals | 104.2 | 21% | second derivatives 64.6 s (2 passes), first derivatives 39.5 s (4 passes: 2 spins, 2 ranges) |
| VV10 terms | 62.2 | 13% | the second derivative 36.6 s, the Fock derivative 25.6 s; their all-pairs kernels 45.1 s |

What the profiles showed in these numbers:
1. **The UKS density on the grid came from the density matrices** (`dft.uks.get_veff` handed `nr_uks` plain arrays,
   where RKS hands `nr_rks` the density with its orbitals): for a meta-GGA four products of nao x nao x ngrids per
   spin, as many as the potential's matrix elements take, where the occupied orbitals need four of nocc x nao x
   ngrids. 1.63 s of a 3.29 s build on the model's grid (`xc_parts.py`).
2. **`get_drho_dA_sparse`, the derivatives of the density with respect to the atoms, took 51 s of each of the two XC
   terms with grid response**: four products that the contraction engine evaluated element by element into
   [3,2,nao,ngrids] and [3,2,3,nao,ngrids] arrays, which were then scatter-added to the atoms (`hess_gr_parts.py`).
   With it the grid response cost 2.5 times the terms without it.
3. **`contract_d2rho_dAdB_sparse` formed matrices of AO pairs**, [2,3,3,nao,nao], for the terms in which each of
   the two AOs of the density is differentiated once: 45 GEMMs of nao x nao x ngrids per spin and block of grid
   points (22 s), whose elements were summed with the density over the atoms afterwards.
4. **Two of the VV10 all-pairs kernels ran twice with the same arguments**, in the second derivative and in the
   Fock derivative (the weight-derivative sums and the grid-point sums of the grid response, 10.1 + 2.65 s each
   time). Part 40 had shared the f_t kernel between the two functions, not these.
5. **Memory.** The Hessian peaked at 2966 MiB in use, 84% of what the card had free, in the VV10 second derivative:
   the second derivatives of the weights, [natm,natm,3,3,ngrids], for as many grid points as half of the free device
   memory takes, and then their copy without the points of no density. On any card that peak is most of the card.
   The XC second derivative peaked at 1258 MiB and the Fock derivative at 960 MiB, in the density derivatives of
   point 2. The SCF (405 MiB) and the gradient (311 MiB) are small: about 250 MiB of each is the CUDA context.
6. **The loops of the grid-response terms took whole steps of 4096 grid points whatever was free**: on the card with
   1238 MiB free (`--ballast 2300`) the Hessian ran out of memory in `get_drho_dA_sparse` after 71 s, with 738 MiB in
   the third derivatives of the AOs. The kernel responses of the CPHF take their trial densities in batches of "256
   MB of intermediates", again whatever is free.

### What was done
All exact: the defaults give the numbers of before to the SCF's convergence. One option that is not exact, off by
default (8); one change for jobs that have little device memory left (10).
1. **The UKS density from the occupied orbitals** (`dft.uks._dm_with_uks_orbitals`): `get_veff` hands `nr_uks` the
   density with the orbitals it carries (those of a determinant; ROKS through `rohf._to_uhf_dm`), and
   `numint._eval_rho2` takes a spin without electrons. Electrons, energy and potential the same to 4e-15, 4e-15 and
   4e-16; a build on the model's grid 3.29 -> 1.93 s, on the cheap model's 0.405 -> 0.231 s. What is left of a build
   are the potential's matrix elements (the tau term 1.19 s, the others 0.39 s).
2. **`get_drho_dA_sparse` on the kernels of the Fock derivative** (`_drho_dA_atom_sums`: `_dR_rho1_terms`, and
   `_atom_sums`, which sums the AOs of each atom in one kernel, now with the AOs in any order): 51.4 -> 2.06 s in each
   of the two terms; on the same orbitals the second derivative differs by 6e-14 (of 0.32) and the Fock derivative
   by 1e-15 (of 2.7).
3. **The second derivatives of the density from the occupied orbitals** (`_d2rho_pair_terms`, in both
   `contract_d2rho_dAdB_sparse` and in the VV10 term; `occ_coeff_masked`): with psi_A^c[g,o] = sum over the AOs i of
   atom A of mu_i^c(g) C[i,o], the terms of point 3 are five GEMMs of 3 natm x 3 natm x (ngrids nocc), after nine of
   nocc x nao x ngrids for psi: fewer operations by nao^2 / (natm^2 nocc) for the AOs and atoms of a block, 22 times
   here, 3 to 4 for a 57-atom doublet with 115 occupied orbitals. The XC second derivative 41.8 -> 25.5 s, the same
   to 8e-13 (of 0.32) on the same orbitals. psi is larger than the matrices of AO pairs were (natm ngrids nocc
   against nao^2), so the occupied orbitals come in batches of `D2RHO_PAIR_BYTES` (256 MB, or a quarter of the free
   device memory where that is less).
4. **The weights' second derivatives contracted in sub-blocks** (`contract_d2weight_dAdB`, `D2WEIGHT_BYTES` 256 MB
   at a time; the derivatives with respect to the atom of a grid point from the translational invariance of each
   sub-block's sum): for a step of a 57-atom molecule 185 MiB where the arrays took 845 MiB, the same sums to 3e-13.
   The kernel itself is unchanged (see "Not done").
   - **Corrected on 2026-12-06 (part 44):** 258 MiB where the arrays took 918 MiB. `gr_weights.py` sampled the
     device memory against that at its start, when the pool held free blocks of the grid's build, so both figures
     were 73 MiB low; it now counts the pool's bytes at every allocation.
5. **Steps cut to what fits** (`_grid_response_blocks`, `GRID_RESPONSE_MEM_FRACTION` .5): a step of the loops of the
   grid-response terms (XC and VV10) whose arrays over the grid points would take more than half of the free device
   memory is cut into pieces of fewer points, 128 at least. The terms are sums over grid points and the points of a
   step belong to one atom, so a piece is treated as a step is.
6. **The two VV10 kernels of point 4 evaluated once** (`_keep_nlc_grid_terms`, `_kept_nlc_grid_terms`, through
   `hessobj._nlc_shared` as f_t is): the Fock derivative takes the two sums that the second derivative has made, if
   the orbitals and the mask of the points are the same. The VV10 Fock derivative 22.9 -> 10.1 s.
7. **The response batches bounded by the free memory** (`_response_batch_words`: 256 MB, or a quarter of what is
   free where that is less; a query of the free memory takes 5 microseconds), in `_fxc_mo_add_block` and
   `nr_rks_fnlc_mo`.
8. **`SCF.two_level_confirm`** (True; an approximation of the energy, for the steps of an optimization): with False
   a two-level SCF ends at the density that the micro cycles after its first reference converge to, with the energy
   predicted for it, without the Fock build of the model that confirms both: one build of the model per SCF instead
   of two. The orbitals are those the second build would have tested, the gradient computed from them is the
   model's. Where the energy moved by more than 1e-4 Eh since the reference (`two_level.UNCONFIRMED_DE`), and with a
   level shift, the second build is kept.
9. **`examples/wb97mv_ts_gpu.py`**: the switch `SEARCH_SCF_CONFIRM` (True; False sets `two_level_confirm = False` on
   the scanner of the search alone, and the gradient printed at the end is then computed again at the saddle point);
   the measurements of this part at its switches and in its text.
10. **A kernel launched again after the pool's unused blocks went back to the device**
   (`lib.cupy_helper.launch_with_pool_released`, at the twelve kernel calls of the point-charge integrals,
   `gto/int3c1e.py`, `int3c1e_ip.py`, `int3c1e_ipip.py`). A kernel takes device memory of its own when it is
   launched (its stack, for every thread the device can run at once), from the device and not from CuPy's pool.
   With 1238 MiB free the SMD Hessian lost its last term to that after six minutes: the second derivatives of the
   solvent's integrals failed with "out of memory" while the pool kept 475 MiB in blocks it no longer used and the
   device had 180 MiB free. Each of these calls is one launch, which has written nothing when it fails, so it is
   repeated once after `free_all_blocks()`. With it that Hessian runs (`meo_smd_sp6_b2300`): 368.2 s for 366.8 s on
   the whole card, the same to 5.9e-8 Eh/Bohr^2 and 0.0002 cm^-1.

### Measured
**The workflow, exact, the example's settings** (`meo_gas` -> `meo_gas3`):

| phase | before | after | |
|---|---|---|---|
| start SCF | 27.8 s | 21.5 s | |
| start Hessian | 483.7 s | 350.6 s | |
| search, 34 steps | 1038.0 s | 833.5 s | 35 SCFs 847.7 -> 643.3 s, 35 gradients 188.9 -> 188.8 s |
| final SCF | 17.6 s | 13.4 s | |
| final Hessian | 492.5 s | 352.0 s | |
| all | 2060 s | 1571 s | -24% |

The same 34 steps; E = -230.7510405795 -> -230.7510405794 Eh, G = -230.6952494035 -> -230.6952494006 Eh, the 27
frequencies the same as printed (0.1 cm^-1).

**A Hessian by part** (the single points at the guess, `meo_gas_sp` -> `meo_gas_sp5`: seconds, and the peak of the
device memory in use while the part ran, MiB). The two Hessians differ by 9e-9 Eh/Bohr^2 at most (largest element
0.555), each from its own SCF.

| part | before | after | peak before | peak after |
|---|---|---|---|---|
| XC second derivative | 91.1 | 25.0 | 1258 | 1111 |
| XC Fock derivative | 75.6 | 26.1 | 960 | 598 |
| VV10 second derivative | 36.6 | 32.8 | 2966 | 923 |
| VV10 Fock derivative | 25.6 | 10.1 | 616 | 633 |
| J and K, second-derivative integrals (2 passes) | 64.6 | 64.1 | 274 | 272 |
| J and K, first-derivative integrals (4 passes) | 39.5 | 39.5 | 357 | 354 |
| CPHF | 152.7 | 152.2 | 762 | 766 |
| Hessian | 486.3 | 350.4 | 2966 | 1111 |

What a Hessian is made of now: the CPHF 43% (the cheap model's J and K 65.3 s, its XC kernel 43.1 s, the model's own
response 37.3 s), the J and K derivative integrals 30%, the XC terms 15%, the VV10 terms 12% (32.1 s of their 42.9 s
in the all-pairs kernels). With the grid response the XC second derivative is now faster than without it (36.2 s:
that path, `_get_vxc_deriv2`, still forms the products of AO pairs).

**A step of the search** (`meo_gas` -> `meo_gas3`, seconds per step over the 35 SCFs and gradients):

| | before | after |
|---|---|---|
| XC on the model's grid (2 builds) | 7.18 | 4.16 |
| XC on the cheap model's grid (15 builds) | 6.52 | 3.70 |
| J (15 builds) | 3.04 | 3.04 |
| exact K, both ranges (2 builds) | 3.01 | 3.01 |
| VV10, kernel and matrix elements | 2.49 | 2.49 |
| seminumerical K | 0.98 | 0.94 |
| the rest of the SCF (diagonalizations, bookkeeping) | 0.99 | 0.99 |
| SCF | 24.2 | 18.4 |
| gradient: J and K (2 passes) | 4.19 | 4.19 |
| gradient: XC, VV10 | 1.21 | 1.20 |
| step | 29.6 | 23.8 |

Of a step now: the gradient's J and K 18%, the XC on the model's grid 17%, on the cheap model's 16%, the cheap
model's J 13%, the model's exact K 13%, VV10 11%.

**Memory** (the peak of the device memory in use; about 250 MiB of every number is the CUDA context, with the
stacks of the kernels): SCF 375 to 410 MiB, gradient 310 MiB and search 420 MiB, before and after; Hessian 2966 ->
1111 MiB (the table above). On smaller cards (`--ballast`; the single point):

| free on the device at the start | before | after |
|---|---|---|
| 3538 MiB (the card) | Hessian 486 s, peak 2966 MiB | 350 s, peak 1111 MiB |
| 1238 MiB | out of memory in the XC second derivative (`get_drho_dA_sparse`), 71 s into the Hessian | Hessian 384.9 s where 382.0 s then (the tree after items 1, 2, 4, 5), peak 897 MiB, the same Hessian to 2.3e-9 Eh/Bohr^2 |
| 738 MiB | out of memory in the XC second derivative (the third derivatives of the AOs) | the edge: of four runs three ran through (Hessian 360.6 to 362.7 s, peak 658 to 668 MiB) and one failed 341 s into the Hessian (below) |
| 638 MiB | | the J and K kernel of the gradient fails at its launch |

The steps of the grid-response terms follow what is free: with 738 MiB free the XC second derivative takes 24.4 s
for 25.0 s (peak 549 MiB for 1111 MiB) and the Fock derivative 29.1 s for 26.1 s (422 MiB for 598 MiB). 490 MB are
left for arrays there after the CUDA context. The runs that failed did so in the model's own VV10 response of the
CPHF: an array of 62 MiB, a quarter of what `get_avail_mem` reported as `_response_batch_words` asks, was not found
while the pool held 464 MiB for about 320 MiB of arrays. CuPy's pool keeps the remainders of the blocks it splits,
and `get_avail_mem` counts them as available.

The SCF of a run with less memory is another SCF, and its Hessian differs for that reason alone
(`scf_conv_pair.py`; `meo_gas_sp7_c14`, `meo_gas_sp7_c14_b2800`):
- **Another path.** The seminumerical K of the cheap model is evaluated in single precision and summed over ranges
  of grid points sized to a fifth of the free memory (`sgx.SGX._batches`): the products over the points of a range
  are single-precision GEMMs, the ranges are added in double precision. The 14,860 points of this molecule are one
  range on the whole card and with 1238 MiB free, two with 938 MiB free and less. With the ranges forced, the cheap
  model's first energy moves by -1.2e-6 to -2.3e-6 Eh for 2 to 8 ranges, and with the code's own two ranges by 4e-9
  to -1.2e-6 Eh as the place of their border moves; with double-precision kernels it is the same to the 12 digits
  printed for any ranges, 3.1e-6 Eh below the single-precision one. One range gives the first energy of the runs on
  the whole card to the last digit.
- **Both SCFs end within the threshold, at different densities.** The threshold is PySCF's default, conv_tol 1e-9:
  an orbital gradient below 3.2e-5 and an estimate of the energy left below 1e-9 Eh (2 |g|^2/gap, which with the
  beta gap of 0.269 Eh asks |g| < 1.2e-5; or the difference from the energy predicted for the reference density).
  The run on the whole card ends at E = -230.743806030325 (|g| 6.5e-6) and the one with 738 MiB free at
  -230.743806030094 (|g| 8.5e-6): 1.5e-10 and 3.8e-10 Eh above the converged -230.743806030472. The density of the
  first is 1.4e-4 from the converged one (the norm of the difference in the overlap metric), nearly all of it one
  rotation of the beta orbitals by 1.0e-4 (99% of the beta block is one pair of orbitals; the alpha block is 6e-6):
  the beta hole, which is the O 2p orbital that points to the transferred H, on both O atoms, takes in the occupied
  2p lone pair of an O atom perpendicular to it (perpendicular to the O-C bond as well). No atom's Mulliken
  population, charge or spin, changes by more than 2.2e-5. These are the two 2p orbitals that are degenerate in the
  free methoxy radical, and the rotation is soft: the energy rises by 1.5e-10 Eh for it, a curvature of 0.014 Eh
  where the beta orbital energies are at least 0.269 Eh apart. It is what the SCFs of this radical converge last,
  and along it an energy within 1e-10 Eh leaves the density known to 1e-4.
- **The Hessian is first order in what the SCF leaves.** Against the Hessian of an SCF taken to an orbital gradient
  of 7e-8 (conv_tol 1e-14: 40.1 s for 21.5 s, 3 evaluations of the model for 2; it stops at the limit of 50 cycles
  and is reported as not converged), the Hessian of the default SCF on the whole card differs by 1.6e-5 Eh/Bohr^2
  (0.08 cm^-1 at the 2780i mode of the guess, 0.03 cm^-1 at the 255i one, 0.013 cm^-1 at most at the real ones) and
  that of the default SCF with 738 MiB free by 3.3e-5 Eh/Bohr^2 (0.17, 0.06 and 0.03 cm^-1), both most in the
  element of the transferred H along the O-O line (-0.2804), with opposite signs there: 4.9e-5 Eh/Bohr^2 and 0.25
  cm^-1 between the two. Two runs on the same path agree to 1.9e-7 Eh/Bohr^2 and 0.002 cm^-1.
- **Not the memory of the Hessian.** From the SCF of the run without ballast (`--ballast-from hessian`) the Hessian
  with 738 MiB free is that of the whole card to 2.8e-9 Eh/Bohr^2 and 2e-5 cm^-1, and with 838 MiB free to 1.7e-8
  Eh/Bohr^2 (354.1 s, peak 783 MiB).
- **A tighter SCF brings the two together.** The SCF on the whole card and with 2800 MiB held (`scf_conv_pair.py`;
  the second path is not that of the run above, the ranges of its K fall elsewhere):

  | conv_tol | SCF, s | evaluations of the model | density from the converged one | between the two |
  |---|---|---|---|---|
  | 1e-9 (the default) | 21.6, 21.9 | 2, 2 | 1.4e-4, 1.1e-4 | 2.3e-4 |
  | 1e-10 | 27.5, 22.5 | 3, 2 | 4.5e-5, 5.7e-5 | 1.3e-5 |
  | 1e-11 | 29.5, 29.3 | 3, 3 | 4.2e-5, 3.4e-5 | 7.4e-5 |
  | 1e-12 | 31.6, 31.3 | 3, 3 | 3.1e-5, 1.9e-5 | 5.0e-5 |
  | 1e-13 | 38.7, 32.8 | 3, 3 | 2.3e-6, 5.9e-6 | 7.9e-6 |
  | 1e-14 (the limit of 50 cycles, not converged) | 40.7, 40.1 | 3, 3 | the reference, 8.2e-6 | 8.2e-6 |

  Down to 1e-12 the place where an SCF stops along the soft rotations is an accident of its path (the two default
  SCFs of this table end 2.3e-4 apart, the first with the lone pair of one O atom in the hole and the second with
  that of the other); at 1e-13 and 1e-14 the two end 8e-6 apart. With the SCF at conv_tol 1e-14 the Hessians of the
  whole card and of 738 MiB free agree to 5.3e-7 Eh/Bohr^2 and 0.004 cm^-1. The example keeps the default threshold:
  0.03 cm^-1 at the real modes is nothing in a free energy. `mf.conv_tol = 1e-13` before a Hessian (11 to 17 s more
  here; it converges within the limit of cycles, and its two densities are as close as those of 1e-14) is for
  comparing Hessians between machines; the Hessians at 1e-13 were not computed.

**The options**, each against the defaults:

| option | measured |
|---|---|
| `SEARCH_SCF_CONFIRM = False` (`two_level_confirm = False` in the search; `meo_gas3_unconf`) | the same 34 steps to E = -230.7510405794 Eh, the same frequencies as printed, G 1.2e-9 Eh apart. The search 707 s for 834 s (-15%): an SCF 13.9 s for 18.4 s (one exact K and one XC potential on the model's grid less), a gradient 6.3 s for 5.4 s (it evaluates the VV10 kernel that the second build left for it); 5.4 s for the gradient at the saddle point. The workflow 1451 s for 1571 s (-8%). HCN <-> HNC as shipped (def2-TZVP): 101 s for 108 s, the same E and G as printed. |
| `hobj.cphf_two_level_parts = ('nlc', 'k')` (the example's optional line: the K of the cheap CPHF model seminumerical, single precision; `meo_gas_sp5_cheapk`) | the Hessian 315.7 s for 350.4 s (-10%), the same to 2.5e-8 Eh/Bohr^2: the CPHF 116.9 s for 152.2 s, with the same 7 responses of the cheap model and 1 of the model (the cheap model's J and K 29.3 s for 65.3 s: J alone in 7 passes 18.5 s, the seminumerical K 10.8 s). For the 16-atom radical below: -19%. |
| geomeTRIC's `tmax` 0.1 A (0.03 A for a saddle-point search by default) | 31 steps for 34, the search 767 s for 834 s; the trust radius reaches 0.08 A, two steps of quality 0.35 and 0.25 follow, and it is cut back to 0.02 A; the end point 4.5e-7 Eh above the default's. 0.3 A: the same 31 steps. |
| `START_HESSIAN_BASIS = 'def2-svp'` | the start SCF and Hessian 116 s for 402 s (def2-SVP: 6.9 + 108.8 s, peak 543 MiB), but 50 steps for 34 (1166 s for 834 s): from step 35 on, with the gradient at 3e-5 Eh/Bohr and the energy within 6e-6 Eh of the end, 15 steps of 1 to 3e-3 A for the displacement criteria. No gain at this size (1290 s for 1236 s before the SCF at the saddle point). |
| SMD water (3004 surface points; `meo_smd_sp5`, `meo_smd_sp6_b2300`) | the single point: SCF 23.8 s for 21.5 s (662 MiB), gradient 5.8 s for 5.2 s (386 MiB), Hessian 366.8 s for 350.4 s. Its peak, 2203 MiB, is the solver of the solvent's response (`analytical_hess_solver`, 1.2 s: the dense path, which it takes when that fits in 80% of the free memory); the rest of the Hessian stays below 1190 MiB. With 1238 MiB free the solver takes its other path: Hessian 368.2 s, peak 1127 MiB, the same Hessian to 5.9e-8 Eh/Bohr^2 (item 10). |

**Not adopted:**
- **An extrapolated start density for the SCFs of the search** (`SCF.scanner_extrapolation`: the last density plus
  the changes between the last n, with the coefficients that fit the new step by the steps before; kept as
  `bench/gpu/scanner_extrapolation.diff`). The 7 SCFs after the first two of this search (`scf_path.py`): 143.9 s
  and 48 + 82 builds of the cheap model without it; 149.9 s (41 + 97), 153.7 s (57 + 87), 150.3 s (56 + 82) with n =
  1, 2, 3. The SCF of this radical converges at its slow rate from any start. HCN <-> HNC, 9 SCFs: 22.0 s (29 + 42
  builds) against 21.4 s (24 + 37): the two Fock builds of the model are most of an SCF there. (On three equal steps
  of a 6-atom molecule, def2-SVP, the builds went from 10, 11, 11 to 10, 6, 6.)
- **A larger DIIS space** (16 for 8): 140.7 s for 143.9 s on the same 7 SCFs (124 builds for 130).
- **Symmetric rank-k products for the potential's matrix elements** (`syrkx_bench.py`; sum_g a[i,g] w[g] a[j,g], n
  functions, 4096 points): `cublasDsyrkx` runs at 0.35, 0.63, 0.63, 0.72 times the GEMM's rate for n = 150, 217, 300,
  400 and at 1.52, 1.58, 1.78 times for n = 600, 800, 1200; one triangle from GEMMs of blocks at 1.0 to 1.2 times up
  to n = 400 and 1.3 to 1.45 times above. Nothing to gain for the blocks of this molecule; a candidate for blocks of
  600 functions and more.
- **A looser SCF in the search**: the SCFs end with an orbital gradient of 1.5e-6 to 9.3e-6 (conv_tol 1e-9, the
  default, through the SCF's estimate of the energy left), below the 1e-5 that ORCA's TightSCF, its setting for
  optimizations, asks.

**A larger radical** (methoxyphenoxyl, 16 atoms, 402 functions, 33 + 32 electrons; XC grid 447,232 points, VV10 grid
92,672; the single point with the Python files of the tag and with those of now, `mph_gas_sp_before` ->
`mph_gas_sp5`: seconds and peaks in MiB). The same SCF energy to 1e-12 Eh, the same Hessian to 3.3e-9 Eh/Bohr^2 (of
0.665) and 1e-5 cm^-1.

| | before | after | peak before | peak after |
|---|---|---|---|---|
| SCF | 117.9 | 94.3 | 548 | 584 |
| gradient | 29.4 | 29.4 | 411 | 412 |
| XC second derivative | 274.3 | 78.2 | 2045 | 1773 |
| XC Fock derivative | 239.2 | 119.2 | 1508 | 800 |
| VV10 second derivative | 96.4 | 86.3 | 3385 | 1557 |
| VV10 Fock derivative | 75.8 | 39.4 | 1306 | 959 |
| J and K, second-derivative integrals (2 passes) | 524.1 | 527.0 | 285 | 286 |
| J and K, first-derivative integrals (4 passes) | 340.8 | 341.4 | 756 | 754 |
| CPHF | 1275.6 | 1276.7 | 1255 | 1236 |
| Hessian | 2827.1 | 2469.0 | 3385 | 1773 |

The old peak was 96% of what the card had free. The Hessian is 13% shorter where that of the 11-atom radical is 28%
shorter: J and K, which this part left as they were, are 75% of it (1841 s: the cheap CPHF model's 821 s in 14
passes, the second-derivative integrals 527 s, the first-derivative integrals 341 s, the model's own response 152
s) against 51% for the 11-atom radical. From 217 to 402 functions the J and K of a Hessian grew 10.2 times, its XC
terms 3.9 times and its VV10 terms 2.9 times. With `hobj.cphf_two_level_parts = ('nlc', 'k')` (`mph_gas_sp6_cheapk`)
this Hessian takes 2000.1 s for 2469.0 s (-19%; the same to 1.8e-8 Eh/Bohr^2 and 1e-4 cm^-1, peak 1776 MiB): the
CPHF 811.5 s for 1276.7 s, the cheap model's J in 7 passes 271.2 s and its seminumerical K 84.4 s where its J and K
took 820.6 s in 14 passes.


### Unit tests (node1)
New: `test_uks_density_from_orbitals` (dft/tests/test_uks.py: electrons, energy and potential from the orbitals of a
density against its matrices, for UKS, for a spin without electrons and for ROKS; LDA, GGA, meta-GGA);
`test_grid_response_blocks`, `test_hessian_grid_response_blocks_in_pieces` (RKS and UKS: the XC terms over pieces of
the grid steps against whole steps), `test_d2rho_from_occupied_orbitals`, `test_uks_d2rho_from_occupied_orbitals` (the
pair terms from the orbitals against the matrices of AO pairs, with batches of one orbital and of a few);
`test_vv10_terms_blocks_in_pieces`, `test_becke_weight_second_derivative_contracted` (test_vv10_hessian.py: the
contraction in sub-blocks of 16 points and of all, for a grid in PySCF's order and one sorted by atoms); the XC
kernel response with one trial density at a time (test_uks_hessian.py); `test_two_level_unconfirmed`
(scf/tests/test_two_level.py: the density, its energy and its gradient against the confirmed SCF; a level shift keeps
the confirmation); `test_launch_with_pool_released` (lib/tests/test_cupy_helper.py).

Run, all passing: hessian/tests test_rks_hessian_grid_response 20, test_uks_hessian_grid_response 18,
test_vv10_hessian 18, test_rks_hessian 12, test_uks_hessian 13, test_cphf_solvers 50, test_level_shift_hessian +
test_uhf_hessian + test_rhf_hessian + test_large_exponent 24 (1 skipped); scf/tests test_two_level 63,
test_second_order_energy + test_soscf + test_scf_j_engine + test_addons + test_jk_one_pass 79; dft/tests test_uks 11,
test_rks 17 (1 skipped), test_numint + test_ucdft + test_dftu 42; grad/tests test_uks_grad 12, test_rks_grad 15,
test_geomopt + test_scf_reuse + geomopt test_geometric_solver 14, test_grad_ukspu + test_ucdft_grad +
test_grid_response + test_vv10_grid + test_level_shift_grad 39; df (test_df_uks, test_df_uks_grad, test_df_rks_grad,
test_df_geomopt, test_df_ucdft) 39, the df Hessians (test_df_uks_hessian, test_df_rks_hessian, test_df_hessian) 30;
sgx test_sgx 28; tdscf test_tduks + test_sftddft + test_tdrks_vv10 + grad test_tduks_grad 41; properties
test_polarizability 7 (1 skipped). After item 10: lib test_cupy_helper 19, gto test_int1e_grids + _ip + _ipip 51,
solvent test_pcm + test_pcm_grad + test_pcm_hessian + test_smd + test_smd_grad + test_smd_hessian 116. The example as
shipped (HCN <-> HNC): E = -93.3611233591 Eh, G = -93.3712385194 Eh, 107 s. The fork's linters (ruff 0.15 with its
`.ruff.toml`, as its CI runs it, and flake8 with `.flake8`) pass on the package; for that, three unused assignments
of earlier parts went as well (`sgx/kernels.py`, `solvent/tests/test_pcm_hessian.py`, `lib/tests/test_cupy_helper.py`)
and a line of `hessian/rks.py` was wrapped. The tests of what item 10 and these last edits touch (lib, gto, solvent,
sgx, test_vv10_hessian and the two grid-response files) ran on the final files; the others ran on the files before
them and, before the tag, once more on the final ones (2026-12-06: the same counts, 778 passed in all, 3 skipped).
The 560 Python files of node1's tree are those of tag perf-2026-12-06 by md5.

### Not done
- **The first-derivative integrals of UKS in two passes instead of four** (`_get_jk_ip1` runs J + K and the
  long-range K once per spin; 39.5 s, 11% of the Hessian): the kernel (`RYS_build_jk_ip1`) contracts one density per
  pass and its unrolled code is generated for that.
  - **Done in part 44 (2026-12-06):** the kernels contract K with a second density; 39.5 -> 22.9 s.
- **The J of the cheap model** (106 s of the 834 s search, 0.2 s a build, exact and in double precision, where its K
  is seminumerical and in single precision): RI-J or single precision there would leave the SCF's result unchanged,
  as the model's own builds correct the cheap one.
  - **Measured on 2026-12-06, after the tag:** a fitted J needs no new code, it is part 37's option
    (`mf.two_level_auxbasis = 'aug_etb'`, off by default; the CPU tree's cheap model fits its J by default). The
    SCFs of the first steps of this search (`scf_path.py`, 7 SCFs after the first two): 142.0 s -> 126.2 s (20.28
    -> 18.02 s each, 11% less), with the same builds (14 of the model, 48 cycles of the cheap SCF and 82 cheap
    builds after it) and the energies equal to 1e-10 Eh. Its memory was not measured here (caffeine, part 37: pool
    peak 576 -> 761 MiB). The example does not set it.
  - **Set by the example from part 44 on (2026-12-06):** the whole workflow 1571 -> 1500 s on this tag, its memory
    measured there.
- **The SCF's convergence for this radical** (15 builds of the cheap model per SCF where HCN takes 8): a
  second-order step along the soft rotation.
- **The VV10 all-pairs kernels** run in double precision: 13% of a Hessian (46.7 s, the CPHF's included) and 8% of
  the search (69.6 s) on this card, whose single precision is 32 times faster.
- **`contract_d2weight_dAdB` for large molecules**: the kernel does natm^3 work for every grid point; for the
  57-atom molecule of the CPU audit 1.86 s for a step of 4096 points, 890 s for its XC grid of 1.96 million points on
  this card (`gr_weights.py`), before and after this part.
  - **Done in part 44 (2026-12-06):** `hessian/weight_deriv2.py`, the work of the atoms that share a grid point; 28 s
    for that grid.
- **`_d2rho_pair_terms`** takes 7.4 s of the XC second derivative where its GEMMs are 1.3 s of work: the rest are
  passes over the arrays (scaling by the weights, the selection of the components) and 4180 small products.
- **The pool's fragments** (above): with less than about 800 MiB free an array of a response batch may not be found
  among the remainders of the blocks that CuPy's pool has split. Batches of an eighth of the free memory, or a second
  try with half the batch, would move that edge.
- **The kernels of J and K at their launch**: they fail as the point-charge integrals did (the gradient's with 0.64
  GB free), but one call runs several launches that add to its result, so item 10 is not for them as it is.

## GPU4PySCF, part 44: what the CPU pathway of the saddle-point workflow had and the GPU one lacked (node1), 2026-12-06
The user, after part 43 was pushed: "Awesome! Do you see anything in the CPU pathway that isn't in the GPU one for
this type of calculation and vice versa or are they at parity?" The answer named four things of the CPU pathway that
the GPU one lacked, in an order (the fitted J of the cheap SCF model, progress lines, the UKS Fock-derivative
integrals in one pass, the weights' second derivatives for large molecules); the user: "That all sounds good. Please
proceed". This part is those four.
- **Workload:** part 43's: `examples/wb97mv_ts_gpu.py` in def2-TZVPD on CH3O + HOCH3 (11 atoms, a doublet, 217
  functions), the whole workflow and single points at its guess, one of them in SMD water; the Hessian of the 16-atom
  radical of part 41 (402 functions); for the weights also the 57 atoms of the CPU audit's molecule
  (`bench/diag/wb97mv/uks_ts_audit/fmnh_hnco.xyz`). node1's GTX 1650 Super.
- **Tools:** `bench/gpu/ts_audit.py` (part 43). New: `jk_class_times.py` (the time of every class of shell quartets
  in the two drivers of the derivative integrals of J and K, the device synchronized after each) and
  `jk_cost_fit.py` (forms of a cost of a class against those times, on any machine); `weights_dump.py` (GPU: a grid
  with the contracted second derivatives of its weights from both kernels) and `weights_reference.py` (numpy, on any
  machine: the same sums in extended precision); `ip1_second_density.py` (the edit of the generated kernels of
  item 3) and `jk_ip1_passes.py` (those integrals with both spin densities in one pass, with a pass for each spin
  and with one density). `gr_weights.py` now reports what the arrays of each routine hold at most: the bytes that
  CuPy's pool has given out, counted at every allocation and release (a `MemoryHook`), on CuPy's own allocator
  (gpu4pyscf's takes an array above 100 MB from the device directly, past the pool). Its column before was the
  device memory sampled every 10 ms less that at the script's start, which had the pool's free blocks of the grid's
  build in it, and came out low: part 43's "185 MiB where the arrays took 845 MiB" at 57 atoms are 258 MiB and
  918 MiB (73 MiB more each; corrected there).
- **Data:** `bench/results/node1/p46_parity_gaps.txt` (the reports), `p46_parity_gaps.jsonl` (every run's parts and
  peaks), `p46_jk_class_times_meo.json`, `p46_jk_class_times_mph.json` (the classes' times, for `jk_cost_fit.py`).
- **Commits:** gpu4pyscf `perf` c428f736 (the progress lines), 10959927 (the Fock-derivative integrals of both
  spins from one pass, the Python side), 4dce485f (the weights' second derivatives), merged into `exp/prim-screen`
  ffc5788d, the kernels of item 3 there in fce89af5, tagged `perf-2026-12-06b`, which `scripts/pins.txt` and the
  README's table name now. Two `.cu` files changed since `perf-2026-12-06`, so the libraries are rebuilt
  (`scripts/gpu_setup.sh` does it when rerun). Committed on 2026-12-06 at the user's word ("Commit") and pushed
  the same day at their word ("Push").

### The two pathways compared (pyscf perf-2026-12-01, gpu4pyscf perf-2026-12-06)
From the code of the two trees and of the two examples (`examples/wb97mv_ts.py`, `wb97mv_ts_gpu.py`).
- **The same on both:** the workflow and its switches (RIJCOSX, SGX_RESPONSE, START_HESSIAN_BASIS, the free energy
  at the saddle point), the two-level SCF and the reuse of converged densities, Hessians with `grid_response` (RKS
  and UKS), the residual CPHF solver, the seminumerical-K and RI-J response, `small_rho_cutoff` 1e-7, the XC
  response on a level-2 grid, the screening of the second-derivative integrals with two density elements (the GPU
  kernels had it), the VV10 pass shared by the two derivative terms, the SMD terms.
- **The CPU had, the GPU lacked.** Closed here: percent progress lines (`lib.logger.Progress`; the GPU Hessian wrote
  the cycles of its CPHF and nothing else for minutes); a fitted J in the cheap model of the two-level SCF (the
  CPU's default; on the GPU an option, which the example did not set); the Fock-derivative integrals of J and K for
  both spins from one pass; second derivatives of the weights whose work at a grid point is that of the atoms that
  share it (`VXCbecke_weight_derivs`). Left: `scripts/pyscf-env.sh` follows a Slurm allocation, `scripts/gpu-env.sh`
  takes the physical cores that lscpu shows and sets no memory; the PySCF of the GPU environment (2.14) has no
  `thermo(qrrho=True)`, so the GPU example computes the quasi-RRHO entropy itself (the same numbers).
- **The GPU has, the CPU lacks:** the two-level CPHF (the model's own VV10 response; the CPU example approximates
  that response with `set_second_nlcgrids(1)`), `two_level_confirm = False` (the example's `SEARCH_SCF_CONFIRM`),
  `second_order_energy`. None of these was ported to the CPU tree or measured there in this part.

### What was done
Four changes, all with the model's own result (the defaults stay exact). The first is a line of the example, the
others are in the tree.
1. **The cheap model's J fitted, in the example** (`examples/wb97mv_ts_gpu.py`, `make_mf`:
   `mf.two_level_auxbasis = 'aug_etb'`, part 37's option, which stays off in the tree): the cheap model of the
   two-level SCF takes its J from an even-tempered fitting basis (no stored tensor) besides its seminumerical K, as
   the CPU tree's cheap model does by default. The model's own Fock builds and the reference densities are exact as
   before, so the SCF converges to the same solution. Without effect with `RIJCOSX = True`, whose J is fitted
   already (`cheap_scf` leaves a density-fitted model's J as it is); with a solvent the cheap model shares the
   model's solvent object.
2. **Progress lines** (`gpu4pyscf.lib.logger.Progress`, the CPU tree's `lib.logger.Progress`): with verbose 4 a loop
   that has run for `PROGRESS_AFTER` seconds (30) writes `    LABEL: 40% of the grid after 302 s`, then a line at
   every `PROGRESS_STEP` percent (10) and `    LABEL: done in 755 s`; both constants from PySCF's config file
   (`PYSCF_CONFIG_FILE`). Below verbose 4 nothing is written and nothing is asked of the device. Where a line is due
   the current stream is synchronized first, so that its time is that of the work it counts.
   - **The loops over the grid** of the Hessian's XC and VV10 terms (`hessian.rks._blocks`, 26 loops of
     `hessian/rks.py` and 18 of `hessian/uks.py`, the labels in `_PROGRESS_LABELS`): the diagonal and pair terms and
     the Fock derivatives without the grid response, the term of the weights and the rest with it, the VV10 terms by
     what they compute (the density, its derivatives, the potentials, the grid response). The eleven VV10 kernels
     over the pairs of grid points are one launch each and get a line when one that took 30 s ends.
   - **The derivative integrals of J and K** (`_partial_ejk_ip2`, `_get_jk_ip1`): the drivers queue the kernels of
     their classes of shell quartets without waiting, so `Progress(..., sync=True)` waits for the device each time
     the count has grown by half a percent, and the count is a cost of each class, `_quartets_cost`: the pairs of
     shell pairs times their primitive quartets, the Cartesian components (to the power 1.25 for the second
     derivatives) and the roots of the quadrature (to the power of the derivative order), plus a constant for the
     launch of a class. The powers and constants are fitted to the times of the classes of the two radicals
     (`jk_class_times.py`, `jk_cost_fit.py`); the kernels screen the quartets of a class as they go, so the number
     they compute is not known before.
   - **The solvent's steps**: its second derivatives and its Fock derivatives (one line each when they end), and
     the CDS term of SMD, finite differences over the atoms (percent of the atoms).

   The CPHF equations had their lines already (a line per cycle, with the perturbations left).
3. **The Fock-derivative integrals of both spins in one pass** (`hessian.rhf._get_jk_ip1` with a density
   `[2,nao,nao]`; `uks.make_h1`, `uhf.make_h1`): J of the sum of the two densities and K of each from one pass over
   the integrals, where UKS made one pass per spin (and two more for the long-range K). The kernels
   (`RYS_build_jk_ip1`: the 37 unrolled ones of `unrolled_rys_jk_ip1.cu` and the general one) contract K with a
   second density, `vk [natm*3, n_dm, nao, nao]`, and J with the first alone; they get the sum and the difference
   of the spin densities, and K_a, K_b are half the sum and half the difference of the two K. The screening takes
   the larger of the two elements, |D_a + D_b| or |D_a - D_b|, which is |D_a| + |D_b|: no quartet that a pass of one
   spin keeps is dropped. The unrolled file is generated code whose generator is not in the tree:
   `bench/gpu/ip1_second_density.py` is the edit, in each kernel the block that contracts K written a second time.
   The library exports `RYS_jk_ip1_n_dm_max`; without that symbol (`rhf.JK_IP1_TWO_DENSITIES`: the Python tree on
   unmodified libraries, the `perf` branch) `_get_jk_ip1` makes a pass per spin as before.
4. **The second derivatives of the weights from the atoms that share a grid point** (`hessian/weight_deriv2.py`,
   behind `rks.contract_d2weight_dAdB`; `rks.D2WEIGHT_LOCAL = False` gives the kernel over the triples of atoms,
   now `contract_d2weight_dAdB_by_array`). With L_C = log P_C of the cell functions, the shares p_C = P_C / sum P
   and the weight w = q p_G of a point of atom G,
   d2w/dAdB = w sum_C (delta_CG - p_C) (a'_C a'_C^T + d2L_C/dAdB), a'_C = dL_C/dA - sum_C' p_C' dL_C'/dA.
   Only the atoms C with a share above 1e-20 enter (`OWNER_TOL`; a handful at a point). The first term is a matrix
   product of the rows a'_C, one row per such atom and grid point (a kernel writes the rows, a GEMM contracts them);
   the second is a sum over the pairs of atoms, blocks on the two atoms of a pair, by a kernel with one block of 32
   threads per pair. Derivatives are taken at a fixed grid point with respect to the atoms other than its own; those
   with respect to its own atom follow from translational invariance. The work of a grid point is natm^2 light
   operations and a few rows, where the old kernel does natm^3.
   - **The switch function without cancellation**: s = (1 - g)/2 is small where an atom is about to lose a grid
     point, and the rows divide by it. From g it keeps few digits there, so the module forms s and 1 - s as products
     (Becke: 1 - f(x) = u^2 (3 - u)/2 with u = 1 - x, three times; Stratmann: 1 - g = (1 - x)^4 (16 + 29 x + 20 x^2
     + 5 x^3)/16), and computes the cell functions with the same function (not `GDFTbecke_eval_PB`).
   - **Its arrays** stay within `D2WEIGHT_BYTES` (256 MB), as those of the routine before: the rows and their copy
     scaled by the factors a third of that each (more rows are contracted in several products), the arrays over the
     atoms and the grid points of a chunk a sixteenth each, two at a time.

### Measured
**The fitted J of the cheap model, on the tag** (`--mfset two_level_auxbasis=aug_etb`; `meo_gas3` -> `meo_gas3_etb`,
and the same pair with `SEARCH_SCF_CONFIRM = False`):

| | exact J in the cheap model | fitted | |
|---|---|---|---|
| the workflow | 1571.0 s | 1500.1 s | -4.5% |
| the search | 833.5 s | 769.0 s | -7.7% |
| its 35 SCFs | 643.3 s, 18.4 s each | 578.6 s, 16.5 s each | -10.1% |
| the J of the cheap model in them, 461 builds | 90.9 s, 197 ms each | 26.4 s, 57 ms each | |
| the SCF of the start Hessian, that of the final one | 21.5 s, 13.4 s | 18.5 s, 12.9 s | |
| the workflow with `SEARCH_SCF_CONFIRM = False` | 1451.1 s | 1374.7 s | -5.3% |
| its search | 707.3 s | 635.2 s | -10.2% |
| device memory in use: the first SCF, the search, the last SCF | 374, 423, 398 MiB | 405, 437, 442 MiB | |

Both take 34 steps. The saddle points are within 8.4e-4 Bohr, the energies there -230.7510405682 and -230.7510405794
Eh (1.1e-8), the frequencies within 0.15 cm^-1 (2106.92i and 2106.95i), G within 3.7e-7 Eh; the two start Hessians,
at the same geometry, within 3.3e-7 Eh/Bohr^2. These are the differences of two SCFs that stop at the default
threshold on different paths (part 43, the paragraph on runs with little memory), and of two searches that stop
inside the optimizer's thresholds: with `conv_tol = 1e-14` (which ends at the cycle limit here, as in part 43) the
Hessian after the SCF with the fitted J in its cheap model is that after the SCF with the exact one to 4.5e-8
Eh/Bohr^2, the frequencies to 1e-4 cm^-1 (`meo_gas_sp9_c14` against `meo_gas_sp7_c14`; that SCF 40.1 -> 34.4 s).
With `RIJCOSX = True` the line changes nothing in the searches, whose J is fitted already: the example's HCN takes
78.4 s with it and 78.6 s without (`hcn_rij_etb`, `hcn_rij_none`), 8 steps each, the energies within 7e-10 Eh, the
frequencies within 0.007 cm^-1, the saddle points the same to 2.4e-6 Bohr in the interatomic distances (1.7e-3 Bohr
in the Cartesians: the two searches leave the molecule turned differently).

**The Fock-derivative integrals in one pass** (the single point at the guess with `conv_tol = 1e-14`, the tag
`meo_gas_sp7_c14` -> the new tree `meo_gas_sp8_c14`, both with the example's text of the tag):

| part of the Hessian | tag | new | |
|---|---|---|---|
| `_get_jk_ip1` | 39.55 s in 4 passes | 22.92 s in 2 | -16.6 s |
| the Fock derivatives (`make_h1`) | 76.44 s | 59.60 s | |
| the XC second derivative (the weights' term in it) | 24.93 s | 23.61 s | -1.3 s |
| the VV10 second derivative | 32.81 s | 32.29 s | |
| the two-electron second derivatives | 64.05 s | 63.80 s | |
| the CPHF | 151.73 s | 152.20 s | |
| the Hessian | 350.1 s | 331.7 s | -5.3% |

The two Hessians agree to 2.65e-9 Eh/Bohr^2 (rms 2.8e-10; the frequencies to 1e-4 cm^-1) and peak at the same 1111
MiB in use. The progress lines cost nothing that shows: 350.1 - 16.6 - 1.3 = 332.2 s for the 331.7 s measured, at
verbose 4 with the device synchronized 200 times in each pass of the integrals.

**The workflow on the new tree, the example as it is now** (the tag's `meo_gas3` -> `meo_gas5`, the final files):

| phase | tag, s | new, s | |
|---|---|---|---|
| the SCF at the guess | 21.5 | 18.7 | the cheap model's J |
| the start Hessian | 350.6 | 332.3 | the Fock-derivative integrals, the weights |
| the search, 35 SCFs and gradients | 833.5 | 769.0 | the cheap model's J; 18.4 -> 16.5 s an SCF, 5.4 s a gradient |
| the SCF at the saddle point | 13.4 | 12.9 | |
| the final Hessian | 352.0 | 332.9 | |
| the workflow | 1571.0 | 1465.9 | -6.7% |

The same 34 steps; E = -230.7510405683 Eh, the frequencies -2106.9, 48.2, 119.9, ... cm^-1, G = -230.69525 Eh: the
tag's results with a fitted J (above) to 3.6e-6 Bohr in the saddle point, 5.3e-7 Eh/Bohr^2 in the final Hessian,
0.001 cm^-1 in the frequencies and 1e-10 Eh in the energy. The device memory in use is as before: 1116 and 1141 MiB
in the Hessians, 366, 437 and 474 MiB in the SCF phases. On the files before the last two edits (the bound of the
rows in `weight_deriv2.py`, the place of the device wait in `Progress.add`) the same workflow took 1466.7 s
(`meo_gas4`), and with `SEARCH_SCF_CONFIRM = False` 1338.4 s for the tag's 1451.1 s (-7.8%; the search 635.7 s;
`meo_gas4_unconf`), the same steps and frequencies. Of a Hessian now (333 s): the CPHF 46%, the derivative integrals
of J and K 26%, the XC terms 15%, the VV10 terms 13%; of the search: the SCFs 75%, the gradients 25%. Against the
workflow before part 43 (2060 s): -29%.

**The second derivatives of the weights** (`gr_weights.py`: the term of every block of 4096 points of the XC grid,
with random values; the time for the whole grid from the blocks taken, the arrays from the pool's bytes):

| | the kernel over the triples, its array held (before part 43) | the same in sub-blocks (part 43) | the atoms that share a point |
|---|---|---|---|
| 11 atoms, 389,120 points | 2.1 s, 35 MiB | 1.8 s, 35 MiB | 0.5 s, 18 MiB |
| 57 atoms, 1,961,984 points | 914 s, 918 MiB | 880 s, 258 MiB | 28 s, 122 MiB |

The bound of the arrays (`D2WEIGHT_BYTES`, 256 MiB) holds for the two routines that have it. With 64 MiB the
sub-blocks take 65 MiB and the new routine 47 MiB, in the same time (889 s and 27.4 s); with 1 GiB the sub-blocks
take the kernel's whole array (918 MiB) and the new routine the 122 MiB that a block of this grid needs. Part 43
gave 845 and 185 MiB for the first two at 57 atoms: both 73 MiB low (the tool's baseline then, see "Tools").

The sums agree with the kernel over the triples to 6e-11 of 161 (11 atoms) and 7e-13 of 99 (57 atoms). Which of the
two is right where they differ, from the same sums in extended precision (`weights_reference.py`, the grid of the
unit test, elements up to 2817): `weight_deriv2` is within 5.8e-12 for the four partitions (Becke and Stratmann, with
and without the radii table), the kernel over the triples within 2.3e-11 to 4.7e-11 for three of them and 2.0e-8 for
Stratmann's function with the radii table, where it forms s = (1 - g)/2 from g (the same formula in numpy: 3.5e-9
from g, 4.7e-12 as a product). On the radical's XC grid the two differ by 3.1e-10 of 399, nearly all of it in one
block of 4096 points, where `weight_deriv2` is 4.5e-13 from the reference and the kernel over the triples 3.1e-10.
In the Hessian of the radical the XC second derivative takes 24.9 -> 23.6 s.

**The progress lines.** The Hessian of the radical at the defaults (30 s, 10%) writes four:

    two-electron second derivatives, J and K: 92% of the integrals after 30 s
    two-electron second derivatives, J and K: done in 32 s
    two-electron second derivatives, K (long range): 94% of the integrals after 30 s
    two-electron second derivatives, K (long range): done in 31 s

The Hessian of the 16-atom radical writes 55: the two passes of the second-derivative integrals (270 s and 257 s,
50% after 141 s and 134 s), the XC second derivatives (63 s), one VV10 kernel over the pairs of grid points (36 s),
the XC Fock derivatives (119 s) and the two passes of the Fock-derivative integrals (109 s and 97 s, 50% after 50 s
and 46 s). In SMD water the radical's Hessian writes the four lines of the gas phase: none of the solvent's steps
takes 30 s at this size (its second derivatives 10 s). The solvent's lines are seen with a line from the start, in a
single point of the example's HCN in SMD water (`hcn_smd_prog`) and in a unit test:

    the solvent's Fock matrix derivatives: done in 0 s
    the solvent's second derivatives: done in 2 s
    CDS second derivatives by finite differences: 33% of the atoms after 0 s
    CDS second derivatives by finite differences: 66% of the atoms after 0 s
    CDS second derivatives by finite differences: done in 0 s

With a line at every 5% from the start (`meo_gas_sp9_prog`, 300 lines) the second derivatives of J and K show 25%
after 8 s, 50% after 16 s, 75% after 26 s and end at 32 s. The cost of a class (`_quartets_cost`) is fitted to the
times of the 750 classes of the second derivatives and the 2304 of the Fock derivatives of the two radicals
(`jk_class_times.py`, `jk_cost_fit.py`): the percent shown stays within 0.09 of the fraction of the time for the
second derivatives (11 atoms, both passes, and 16 atoms: 0.091, 0.087, 0.079) and within 0.06 for the Fock
derivatives (0.034, 0.048, 0.059), with 48% to 54% shown at half of the time. The count it replaced (the pairs of
shell pairs times the components and primitives) was within 0.24 and showed 65% at half of the time of the second
derivatives. The Hessian with those 300 lines takes 334.4 s for 332.7 s and is the same to 1.6e-9 Eh/Bohr^2.

**With little memory** (`--ballast 2800`: 738 MiB of the device free, the least that part 43's Hessian ran with,
in 3 of 4 runs): the Hessian of the radical takes 344.2 s (the tag 361.9 s) and peaks at 675 MiB in use (666 MiB),
732 MiB held. It is 9.6e-7 Eh/Bohr^2 from the one on the whole card (0.001 cm^-1): the two SCFs, as in part 43.

**The 16-atom radical** (402 functions; the tag's `mph_gas_sp5` -> `mph_gas_sp9`):

| | tag | new | |
|---|---|---|---|
| the SCF | 94.3 s | 75.5 s | the cheap model's J |
| `_get_jk_ip1` | 341.4 s in 4 passes | 207.8 s in 2 | -133.7 s |
| the XC second derivative | 78.2 s | 73.1 s | the weights |
| the two-electron second derivatives | 527.0 s | 527.4 s | |
| the CPHF | 1276.7 s | 1273.7 s | |
| the Hessian | 2469.0 s | 2326.3 s | -5.8% |
| its peak of device memory in use | 1773 MiB | 1777 MiB | |

The same Hessian to 1.8e-8 Eh/Bohr^2 (the frequencies to 1e-4 cm^-1).

**A pass with one density on the kernels that have the second** (`jk_ip1_passes.py`, at the converged SCF of each
radical, in one process): what a closed-shell Hessian runs, and what the tag ran for each spin.

| the two calls of `_get_jk_ip1` (J and K, the long-range K) | 11 atoms | 16 atoms |
|---|---|---|
| a pass for each spin, 4 passes: the tag's library (in its Hessians) | 39.55 s | 341.4 s |
| the same on the new library | 39.67 s | 342.7 s |
| both spins in one pass, 2 passes | 22.75 s | 207.7 s |
| one density (the sum of the two), 2 passes: a closed shell | 19.92 s | 173.0 s |

A pass with one density takes what it took (+0.3%, +0.4%); one with two densities costs 15% more than it at 11
atoms and 21% more at 16. From one pass and from a pass for each spin, J agrees to 7e-11 (of 8.9) and K to 9e-12.

**In SMD water** (the radical; `meo_smd_sp5` -> `meo_smd_sp9`): the SCF 23.8 -> 21.1 s (the cheap model with the
fitted J shares the model's solvent object), the Hessian 366.8 -> 348.9 s, the same to 1.4e-7 Eh/Bohr^2 (0.001
cm^-1), its peak 2203 -> 2205 MiB (the solver of the solvent's response, as before).

### Unit tests (node1, the final files)
New: `lib/tests/test_logger.py` (the lines of `Progress`: its thresholds, the wrappers of the loops over grid blocks,
ranges and items, nothing below verbose 4 or for a short step, the form `with Progress(...)`; and a Hessian of water
with wB97X-V, with and without the grid response: every step's label with its time, a percent line of the
integrals, the labels of the other variant absent, nothing at verbose 3); `test_becke_weight_second_derivative_local`
(test_vv10_hessian.py: `weight_deriv2` against the contraction of the kernel over the triples, for seven atoms and a
ghost atom, both switch functions with and without the radii table, a grid in PySCF's order and one sorted by atoms,
a part of the grid, chunks of 16 points against one chunk, the symmetry of the result, and the switch
`D2WEIGHT_LOCAL`); `test_jk_ip1_two_densities` (test_uhf_hessian.py: J of the sum and K of each of two random
densities from one pass against a pass for each, with s to f functions, for a slice of the atoms, for the long-range
K alone, and the fallback of a library without the kernel); `test_progress_lines` (solvent/tests/test_smd_hessian.py:
the lines of the solvent's three steps with a line from the start, and none at the defaults for steps this short).

The 25 groups of files of part 43's run, with the new tests in them, on files whose md5 sums are those of the
laptop's tree (562 Python files, the same before and after the runs; the libraries built from the same sources): 785
passed, 3 skipped (as before), none failed. The solvent group ran again after the others with `test_progress_lines`
added (117 passed, 116 before it). The six files of `scripts/gpu_bench.sh`'s list that are in none of those groups
(the J/K kernels of the SCF, the solvent integrals on the seminumerical kernels, the CPHF of `scf/`, TDDFT and its
gradients) ran after them: 74 passed, 1 skipped. In all 859 passed, 4 skipped, none failed. That list gained
`hessian/tests/test_uhf_hessian.py` and `lib/tests/test_logger.py`. The fork's two ruff checks pass, and flake8 on
the changed files (test_vv10_hessian.py keeps the 149 lines it had at the tag).

Before the commits went onto the fork's branches, the Hessian's test files (test_logger, the RKS, UKS, UHF and RHF
Hessians, the two grid-response files, the PCM and SMD Hessians, test_vv10_hessian) ran on the files of the first
commit of `perf` alone (138 passed), four of them on those of the first two (41 passed), and all on the head of
`perf` with the libraries of the v1.9.0 wheel, where `JK_IP1_TWO_DENSITIES` is False and a UKS Hessian makes a pass
for each spin (140 passed). The tag's 562 Python files are those of the runs above by md5, its two `.cu` files those
that node1's library was built from.

### Not done
- **Progress lines within a pass of the CPHF response.** The CPHF writes a line per cycle; the CPU tree also counts
  the densities of a response. A pass of the GPU's response is one pass of the J/K kernels over all its densities
  (the drivers of `scf/jk.py`, which every Fock build of an SCF runs too), then the XC kernel and the VV10 response:
  at 16 atoms 59 s of J and K in each of the 14 passes of the cheap model and 76 s in each of the 2 of the model's
  own, at 11 atoms 5 s. A percent line there needs the label of the caller in those drivers and a fitted cost for
  three more kinds of classes (J and K, K alone, the J engine).
- **The first line of a step can come a second before the next one** ("9% ... after 32 s", "10% ... after 32 s"):
  the line that is due once a step has run for 30 s is written whatever its percent, as in the CPU tree.
- **The two gaps of the comparison that are left:** `scripts/gpu-env.sh` does not follow a Slurm allocation (it
  takes the physical cores of lscpu; the device memory needs no setting), and `thermo(qrrho=True)` is not in the
  PySCF of the GPU environment (the example has the formula).
- **The fitted J of the cheap model as the tree's default.** `two_level_auxbasis` stays None in the tree and is set
  by the example: with it the SCF phases of the workflow held 366 to 474 MiB of device memory in five runs, 374 to
  435 MiB without it in two (one setting differs as much between two runs: the last SCF 392 to 474 MiB), and part
  37 measured 185 MiB more of the pool for caffeine. A Hessian's 1.1 GB stays the workflow's peak either way.
- **The CPU side of the comparison:** the two-level CPHF, `two_level_confirm` and `second_order_energy` were not
  ported to the CPU tree, and their gain there is not measured.
- **The J and K of a Hessian**, three quarters of it at 16 atoms, are as they were, apart from the two passes that
  item 3 saves.

## TDDFT (TDA) at wB97M-V/def2-TZVPD: the audit and what came of it (laptop, node1), 2026-12-13
The user: "Could you perform a quick audit of the my-pyscf TDDFT(TDA)/wB97M-V/def2-TZVPD path?" The audit (below)
ended with five follow-ups; the user: "All of those sounds good, and let's limit the core count on the laptop to 6 for
this work". The audit's own runs used 10 threads; every laptop run after that used 6 threads, one job at a time.
node1 (the GPU) is outside that limit.
- **Workload:** caffeine (24 atoms; 614 functions in def2-TZVPD), gas phase, TDA and full TDDFT, 5 singlets;
  formaldehyde in def2-TZVPD, gas and SMD water (non-equilibrium). For the gradients: formaldehyde in def2-SVP (its
  cation for UKS), water in cc-pVDZ (its cation for UKS), HF in 6-31G (its cation for UKS). wB97M-V with grids
  (99,590) and VV10 grids (50,194) throughout; the SCF at conv_tol 1e-10 (timings) or 1e-12 (gradients).
- **Trees:** PySCF `perf` at `954577c52` (tag `perf-2026-12-01`) plus the changes below, uncommitted; GPU4PySCF
  `exp/prim-screen` at `fce89af5` (tag `perf-2026-12-06b`) plus the changes below, uncommitted, on node1 through
  `scripts/node1_gpu4pyscf_tree.sh`; upstream GPU4PySCF v1.9.0 (`gpu4pyscf-base`) for one measurement; node1's
  PySCF 2.14.0 wheel (in `.venv-gpu`) for the CPU checks of upstream's UKS gradients.
- **Tools** (new, `bench/diag/tda/`): `tda_audit.py`, `xc_path_bench.py`, `td_grad_fd.py`, `check_two_level.py`,
  `gpu_uks_nlc_kernel.py`, `gpu_td_cycles.py`, `td_symmetry.py`, `davidson_block.py`, `davidson_synthetic.py`,
  `davidson_lindep.py`, `davidson_lindep_eig.py`, `sgx_td_layout.py`, `n2_symmetry_guess.py`,
  `rpa_symmetry_instability.py`, `benzene_roots.py`, `caffeine_s1.py`, `pbc_diamond_tdhf.py`,
  `guess_irrep_scan.py`; see the README.
- **Data:** `bench/results/tda-audit/` (the outputs named below).
- **Commits:** pushed 2026-12-13 (the user: "We can commit and push this on the perf branch so that I don't need to
  recompile if switching between ground state and excited state work"): PySCF `perf` 954577c52..be6460260, six
  commits (the SGX layout, the solvated `vind_lowrank`, the Davidson, `min_guess`, `two_level`, the VV10 gradient
  terms); GPU4PySCF `perf` 4dce485f..953e7880, four (the Davidson, the UKS `exclude_nlc`, `min_guess`, the VV10
  gradient terms), merged into `exp/prim-screen` as d4353013; annotated tags `perf-2026-12-13` (GPU4PySCF: on the
  merge), pinned in `scripts/pins.txt`. Python only: the libraries built for `perf-2026-12-01` and
  `perf-2026-12-06b` stand.

### The audit (10 threads)
caffeine/def2-TZVPD TDA, 5 singlets, gas phase, the TDA's default conv_tol (1e-5): the energies 4.99894204,
5.17085980, 5.59386195, 5.83592672, 6.05766634 eV in every variant below.

| variant | total | Davidson calls / trial vectors | J+K | long-range K | XC |
|---|---|---|---|---|---|
| the tree as it was (block 20) | 1657 s | 16 / 284 | 727 s | 611 s | 310 s |
| block = nstates (`_lr_eig.MAX_SPACE_INC = None`) | 1180 s | 21 / 105 | 617 s | 443 s | 117 s |
| two-level, prototype (by hand): cheap model, then exact | 210 + 557 = 766 s | 95 vectors; then 9 / 45 | | | |

What it found:
1. **The solvated TDA computed its XC response on AO matrices.** `TDSCFWithSolvent.gen_response` wrapped the gas-phase
   response without its `vind_lowrank`, so the solvated TDDFT took the XC response of the AO matrices (`nr_rks_fxc_st`)
   instead of the one from the factors (`_FusedXC.rks_fxc_mo`). Per trial vector on caffeine: 5.3 s against
   1.0-1.1 s, the same matrices (max |difference| 1e-16); the SMD response itself 0.08-0.5 s per vector. Formaldehyde
   in SMD: the XC response 6.7 s against 0.8 s, the same energies.
2. **The Davidson added 20 trial vectors per cycle** (`MAX_SPACE_INC = 20`): corrections of 15 Ritz vectors above the
   5 roots besides those of the roots. With block = nstates: -29% (the table). (Block = nstates alone then turned
   out to stall at tight conv_tol, from a flaw of the solvers' dependence test: below.)
3. **A two-level TDA** (the excitations of the two-level SCF's cheap model, RI-J and seminumerical K on coarser
   grids, as the guess of the exact Davidson): -54% against the tree as it was, -35% against block = nstates, the
   same energies to 1e-8 eV. The cheap model's energies (4.999003, 5.170723, 5.588721, 5.835965, 6.055909 eV)
   are within 5.2 meV of the exact ones. Peak RSS 11 GB.
4. **GPU4PySCF's excited-state gradients of VV10 functionals had no VV10 term** (exclude_nlc = True, the default:
   no VV10 kernel in the excitation energy, but the orbitals are those of a Fock matrix with the VV10 potential).
   Against central differences (formaldehyde, def2-SVP, first TDA singlet): 5.7e-4, 5.0e-4, 8.9e-4 Eh/Bohr off; the
   ground-state gradient of the same runs within 1.8e-6. The CPU tree refused them, with a message that asked for
   exclude_nlc = True, which was set.
5. Not changed: the VV10 kernel in the excitation energies (exclude_nlc = False) moves formaldehyde's by up to
   1.6 meV and makes the TDA 4.5x slower (6.4 s against 1.4 s), so exclude_nlc = True stays.

### What was done
1. **The solvated TD response keeps `vind_lowrank`** (PySCF `solvent/_attach_solvent.py`,
   `TDSCFWithSolvent.gen_response`): the factored response of the gas-phase model gets the solvent's B x on its AO
   part (RHF singlets: B of the response density; UHF: of the sum of both spins; triplets: none), as the plain
   response does. Test: `solvent/test/test_pcm_tdscf.py::test_lowrank_xc_response` (RKS TDA singlet, triplet,
   TDDFT, UKS TDA and TDDFT in PCM: the factored XC path runs, `_FusedXC.rks_fxc_mo`/`uks_fxc_mo` counted, and the
   energies equal those of the response without `vind_lowrank` to 1e-9).
2. **Davidson block = nstates by default, after a fix of the solvers' dependence test** (PySCF `tdscf/_lr_eig.py`).
   - Block = nstates (`MAX_SPACE_INC = None`, as GPU4PySCF since pyscf/gpu4pyscf#704) is the faster at the
     default conv_tol (1e-5) everywhere measured: caffeine TDA -29% (the table above); full TDDFT, checked first
     (6 threads): formaldehyde/def2-TZVPD 5 singlets, block 20: 24 calls, 382 vectors, 4.3 s; 10: 22, 196, 2.5 s;
     nstates: 29, 101, 1.6 s; caffeine (the solver before the fix) block 20: 59 calls, 911 vectors, 8876 s (J+K
     4033 s, long-range K 3419 s, XC 1402 s); nstates: 65 calls, 244 vectors, 5471 s (J+K 2817 s, long-range K
     2230 s, XC 418 s), -38%; the same energies (4.96619643, 4.97603494, 5.57098861, 5.67891647, 6.02821520 eV).
     With the fix (block = nstates): 65 calls, 259 vectors, 5459 s (J+K 2821 s, long-range K 2206 s, XC 425 s),
     the same energies (`caffeine_rpa_fixed.out`); at 1e-5 the fix changes nothing here.
   - But at tight conv_tol it stalled or stopped unconverged, on the CPU and on the GPU (the table below). The
     cause: each solver judges whether a preconditioned correction depends on the trial space by the length of
     what its projection leaves (eigh: `xt_norm**2 > lindep`; eig: `xt_norm > max(lindep**.5, tol_residual)`;
     real_eig: the overlap eigenvalues of `VW_Gram_Schmidt_fill_holder` against lindep), without normalizing it
     first. Its length goes with the residual, so once |r| falls below about sqrt(lindep) = 1e-6, independent
     corrections are dropped. With block 20 the corrections of the Ritz vectors above the roots (larger residuals)
     keep the space growing; with block = nstates nothing does, and real_eig stops ("Linear dependency in trial
     subspace", converged False). Not the operator: the computed TDA operator is symmetric (x_i.Ax_j - x_j.Ax_i
     below 1.4e-15; RKS and UKS; wB97M-V, B3LYP, HF, PBE, wB97X-V; `td_symmetry.py`), and random symmetric matrices
     show the same with numpy alone (`davidson_synthetic.py`: at 1e-7 block 5 took 41-186 calls and failed twice,
     block 20 8-42; at 1e-9 all 12 failed).
   - **Fixed:** each correction is normalized before its projection (eigh and eig project twice), so lindep
     measures how much of it lies outside the space, as `lib.davidson1` does; eig keeps a correction whose relative
     length passes sqrt(lindep) (GPU4PySCF master changed its test the same way on 2026-12-11, without the
     normalization). Random matrices: at 1e-5 the same calls, vectors and eigenvalues; at 1e-7 block 5 takes 10-49
     calls, block 20 8-28; at 1e-9 all 12 converge (`davidson_lindep.py`). PySCF's #3315 (2026-07) restarts
     real_eig when its corrections turn out dependent; that stays.

     | formaldehyde, def2-SVP, 5 states, calls / vectors (node1 CPU, PySCF 2.14 = the tree's solver) | before, block 20 | before, nstates | fixed, block 20 | fixed, nstates |
     |---|---|---|---|---|
     | cation UKS TDA, conv_tol 1e-5 | 8 / 120 | 9 / 45 | 8 / 120 | 9 / 45 |
     | UKS TDA 1e-7 | 17 / 300 | 80 / 400 | 10 / 160 | 12 / 60 |
     | UKS full TDDFT 1e-5 | 23 / 330 | 27 / 89 | 22 / 355 | 20 / 85 |
     | UKS full TDDFT 1e-7 | 30 / 366 | 34 / 118, not converged | 25 / 412 | 24 / 109 |
     | neutral RKS TDA 1e-5 | 8 / 120 | 11 / 55 | 8 / 120 | 11 / 55 |
     | RKS TDA 1e-7 | 11 / 180 | 42 / 210, not converged | 10 / 160 | 13 / 65 |
     | RKS full TDDFT 1e-5 | 17 / 238 | 21 / 84 | 20 / 240 | 18 / 80 |
     | RKS full TDDFT 1e-7 | 19 / 240 | 28 / 112, not converged | 24 / 339 | 24 / 106 |

     The same energies in every cell (`davidson_lindep.py`, `bench/results/tda-audit/davidson_lindep_molecules.out`;
     times there, node1's vary by 40% between identical runs).
   - eig (complex orbitals: GHF, k-points) keeps block 20 (`MAX_SPACE_INC_EIG`): on a random RPA problem it finds a
     spurious root with block = nstates, before the fix and after it; with the fix and block 20 it converges where
     it did not before (`davidson_lindep_eig.py`).
   - Tests: `tdscf/test/test_lr_eig.py::TightTolerance` (eigh and real_eig with both blocks, eig with 20, to a
     residual of 1e-9 on a random TDA/RPA problem of 300 excitations); all three fail without the fix.
   - **The first block takes the whole guess** (eigh; as GPU4PySCF since pyscf/gpu4pyscf#731, 2026-05). eigh cut
     every block to space_inc, the first too. `get_init_guess` adds the excitations degenerate with its last one,
     and corrections keep the irreps of their roots, so with block = nstates an irrep cut from the first block
     never entered. N2/6-31G (1.2 A), one state: in HF the HOMO is 1pi_u, the guess is the four pi_u -> pi_g
     excitations (Au, B1u, B1u, Au), the cut kept Au, and the triplet TDA returned 0.1848240527 Eh, converged,
     instead of 0.1414732672, RHF and UHF (`test_tdrhf.py`, `test_tduhf.py::test_symmetry_init_guess` failed in
     the suites). Before and after the dependence fix alike, and stock 2.14 with block = nstates too. With the
     whole guess first: all found, 7 calls (block 20: 5); without symmetry block = nstates had found the root in
     11 calls, now 7 (`n2_symmetry_guess.py`, node1). Guesses without degeneracies (caffeine, formaldehyde) give
     the same first block as before. eig and real_eig took the whole guess already.
   - **And it follows the whole guess** (eigh and real_eig, both trees): block = nstates now means max(nstates,
     the guess's vectors). pyscf/gpu4pyscf#1105 (opened 2026-12-12, not ours) reports benzene B3LYP/def2-SVP full
     TDDFT with 8 states losing its bright E1u pair (7.3325 eV, f = 0.59) with block = nstates: the guess has 10
     vectors (8 gaps and their degenerate partners), the solver follows 8 Ritz vectors after its first cycle, and
     the pair starts above them; it converges without it. Reproduced (`benzene_roots.py`; benzene, 8 states):

     | benzene B3LYP/def2-SVP, 8 states | TDA | full TDDFT |
     |---|---|---|
     | CPU (node1, 8 threads), block 20 | all; 7 calls, 120 vectors, 23.6 s | all; 15, 252, 49.3 s |
     | CPU, block = nstates (before and after the dependence fix) | one of the 7.5902 eV pair lost; 9, 72, 14.4 s | the E1u pair lost; 14, 97, 19.6 s |
     | CPU, + the whole guess in the first block | all; 9, 74, 14.8 s | the E1u pair lost |
     | CPU, + following the guess's 10 vectors | all; 9, 90, 17.8 s | all; 14, 120, 23.9 s |
     | GPU (node1), block 20 | all; 6, 100, 13.0 s | all; 7, 109, 14.0 s |
     | GPU, block = nstates (the fork before; the issue: master too) | all; 6, 50, 7.0 s | the E1u pair lost; 6, 48, 6.7 s |
     | GPU, following the guess's 10 vectors | all; 6, 60, 8.2 s | all; 7, 60, 8.3 s |

     All lost roots with converged = True. In 6-31G the full TDDFT loses the pair too (2e-2 Eh off; the new
     tests `tdscf/test/test_tdrks.py::test_tddft_degenerate_guess` in both trees); STO-3G and 3-21G lose nothing.
     Guesses with nstates vectors (caffeine, formaldehyde: no degeneracy at the guess's edge) run as before.
     What stays: a root whose excitations have no weight in the trial space never enters it, at any block size
     (the GPU LDA triplet above); block 20 widens the net, by more vectors.
   - Test tolerances the block change exposed:
     - `grad/test/test_tdrks_grad.py::test_tda_singlet_mgga` (HF/6-31G, M06-L, state 3, a reference to 6 places,
       the TD at the default conv_tol 1e-5): the gradient follows the solver's path at that tolerance (block 20:
       2.2e-7 off, block = nstates 7.6e-7, where 5e-7 is allowed; the excitation energy the same to 1e-10). Its TD
       now converges to 1e-9: every solver variant within 3e-8 of the reference.
     - `pbc/tdscf/test/test_uks.py::DiamondPBE0::test_tdhf` asserted that the first two roots of a 5-state UKS
       TDDFT are the full matrix's second and third ("nstates=6 is required to derive the lowest state", since
       pyscf/pyscf#2382): PySCF 2.14 (block 20) returns 4.790434 eV (x3) and 8.7413469 (x2) and misses the lowest,
       4.6853472, converged; the guess has 6 vectors (5 gaps and a degenerate partner). Following them all finds
       it (4.68534716, 4.79043397 x2, 4.79043415), so the test failed; it now asserts the two lowest roots of the
       full matrix. Its fifth root, 8.79886078, still misses the 8.7413 pair, which block 20 finds (the test checks
       two; `pbc_diamond_tdhf.py`, node1).
     - The VV10 finite-difference tests (both trees): their TDs converge to 1e-9 instead of 1e-7. With the fix the
       GPU's UKS full TDDFT at 1e-7 converged with one displaced energy 2-3e-9 off, a difference 1.15e-6 and
       1.47e-6 off at h = 1e-3 in two runs (1e-6 allowed); the solver before the fix had passed by iterating on
       past its test (it returned converged = False). At 1e-9: 5e-8 and 8e-8 (`gpu_uks_tddft_fd.out`).
   - Tried, not adopted: the preconditioner shifted by each root's own Ritz value (without the fix it stalled
     more: the corrections then lie closer to the Ritz vectors); switching to block 20 once the residuals stall
     (UKS TDA at 1e-7 in 25 calls, but it lost the full TDDFT's advantage at 1e-5 and left RKS TDA at 1e-7
     unconverged; `davidson_block.py`).
   - GPU4PySCF (`tdscf/_lr_eig.py`, block = nstates already): the same fix in eigh, eig and real_eig (node1,
     `gpu_td_cycles.py`). The cation's UKS TDA at 1e-7: 10 calls, 50 vectors, 9.0 s, against 70, 350, 93 s
     before; its full TDDFT at 1e-7: 11 calls, 47 vectors, converged, where it had returned converged = False
     after 9 calls (its real_eig has no restart like PySCF's #3315); at 1e-5 the same calls and vectors as before
     (TDA 8/40, TDDFT 8/36); RKS at 1e-7: TDA 11/55, TDDFT 11/51. Block 20 with the fix costs more vectors and
     time in every case (UKS TDA at 1e-5: 7 calls, 100 vectors, 15.0 s against 8.2 s).
     - GPU TD tests (`-m "not slow"`, tdscf and TD gradients): 78 passed, 1 failed, `test_tdrks.py::
       test_tda_lda_triplet`: its second half (HF/6-31G, LDA, triplets, `td.lindep = 1e-6`, 5 states) missed the
       state at 1.079709 Eh for the pi pair above it (0.0092 off). So does the solver before the fix at the default
       lindep, and so does CPU PySCF 2.14 with block 20: the guess of five lacks the sigma excitation the state
       needs, and no pi vector reaches it in the linear molecule; lindep = 1e-6 had found it by chance through
       the corrections the old test dropped. Changed to six states (as the test's first half): both solvers find
       all six to 8e-14; `test_tdrks.py` then 28 passed.
   - nstates = 1 (6 threads, the fixed solver): formaldehyde/def2-TZVPD block 20: 6 calls, 32 vectors, 0.5 s;
     nstates: 7 calls, 7 vectors, 0.3 s; the same energy. caffeine/def2-TZVPD (`caffeine_1state.out`): block 20: 14
     calls, 212 vectors, 1900 s, 4.9989 eV = S1; block = nstates: 17 calls, 17 vectors, 879 s, and 5.1709 eV,
     which is S2, returned as converged.
   - **The guess holds at least five gaps** (`td.min_guess = 5`, both trees, new). Caffeine's geometry has an exact
     mirror plane (z = 0). For one state the guess is one vector, HOMO -> LUMO, pi -> pi* (A'), while S1 is
     n -> pi* (A''); a trial space grown from one A' vector stays in A' but for noise. `caffeine_s1.py` labels each
     root by its mirror parity (from the MOs'); node1, GPU4PySCF, wB97M-V/def2-SVP (HOMO A'', HOMO-1 A' = n,
     LUMO A''; S1 4.9616 eV A'', S2 5.3559 eV A'):

     | caffeine wB97M-V/def2-SVP, nstates = 1, GPU (node1) | root returned | calls / vectors / time |
     |---|---|---|
     | block 20, the one-gap guess (A') | S2, converged | 11 / 132 / 211.8 s |
     | block = nstates, the one-gap guess | S2, converged | 16 / 16 / 48.4 s |
     | block 20, the five lowest gaps (two A'') | S1 | 9 / 140 / 220.8 s |
     | block = nstates following the guess, five gaps | S1 | 11 / 55 / 96.2 s |
     | the solver before this work (v1.9.0's file), block = nstates, one gap | S2, converged | 16 / 16 / 48.5 s |
     | the solver before this work, block 20, one gap | S2, converged | 11 / 132 / 211.7 s |
     | the tree: the kernel's own guess (min_guess = 5) | S1 | 11 / 55 / 96.9 s |

     So the block was not the cause: block 20 reached S1 in def2-TZVPD on the CPU, by noise, and missed it in
     def2-SVP on the GPU. The kernels' own guess now holds the excitations of at least `td.min_guess` = 5 gaps
     (with their degenerate partners) and the solvers follow all of them: PySCF RHF, UHF, GHF and DHF TDA and
     TDDFT and the pure-functional TDDFT, GPU4PySCF RHF and UHF (`tdscf/rhf.py` TDBase; `td.min_guess = 1` gives
     the old guess). Unchanged for nstates >= 5. A root whose excitations lie outside the lowest five gaps can
     still be missed. Upstream PySCF 2.14 at its default block 20 does the same as above (node1,
     `guess_irrep_scan.py`): from one gap uracil B3LYP/6-31G returns 5.2885 eV (A') for S1 4.1948 (A''), uracil
     HF/6-31G 6.3450 for 5.8087, caffeine B3LYP/6-31G 4.7553 for 4.1790, all converged (block = nstates the same);
     uracil B3LYP/STO-3G finds S1 (its HOMO is the n orbital); three or five gaps find S1 everywhere. Tests:
     `tdscf/test/test_tdrhf.py::test_min_guess` (PySCF) and `tdscf/tests/test_tdrhf.py::test_min_guess`
     (GPU4PySCF): uracil HF/6-31G, TDA and TDHF with one state against the full matrices' lowest roots; both fail
     with `min_guess = 1` (S2, 0.0197 Eh above). GPU4PySCF's TDDFT-ris solver (`_krylov_tools`) starts from
     min(nstates + extra_init, 2 nstates) vectors, for the same reason. caffeine/def2-TZVPD, one state, the tree
     (laptop, 6 threads; `caffeine_1state_min_guess.out`): S1, 4.99894204 eV, in 12 calls, 72 vectors (the five
     gaps' guess has 6 here), 1217 s (J+K 627 s, long-range K 474 s, XC 114 s): -36% against block 20 (1900 s),
     +38% against the one-gap run that returned S2 (879 s).
3. **`td.two_level`** (PySCF `tdscf/rhf.py`, `uhf.py`; off by default, like `mf.two_level`): the kernel's guess is the
   excitations of `td.two_level_scf`, by default `scf.two_level.cheap_scf(mf)` (the cheap model of the two-level SCF),
   converged to `td.two_level_conv_tol` (1e-4). RHF/UHF/RKS/UKS TDA and TDDFT, solvated or not (the solvated models
   through the wrapper's kernel); a density-fitted or RIJCOSX SCF shares its fitting with the cheap model (only its
   grids are cheaper); none: the plain guess, with a line in the log. Tests: `tdscf/test/test_tdrks.py`,
   `test_tduks.py::test_two_level` (TDA and TDDFT to 1e-8 of the plain guess),
   `solvent/test/test_pcm_tdscf.py::test_two_level` (PCM, RKS and UKS). `check_two_level.py` (formaldehyde and its
   cation, def2-SVP, wB97M-V, 5 states): RKS TDA, TDDFT and triplet TDA, UKS TDA and TDDFT, SMD RKS and UKS TDA and
   RKS TDDFT, DF and RIJCOSX RKS TDA: the two-level energies within 1.7e-11 eV of the plain guess's (RIJCOSX 8.4e-9
   eV), all converged; at this size nothing to gain (0.4-1.2 s either way). It had stopped in SGX before the layout
   fix (item 6). caffeine (wB97M-V/def2-TZVPD TDA, 5 singlets, block = nstates, 6 threads;
   `caffeine_two_level_1e-4.out`, `caffeine_two_level_1e-3.out`): plain guess 21 calls, 105 vectors, 2114 s; two-level
   at 1e-4: the cheap model 19 calls, 95 vectors, 299 s, then 9 calls, 45 vectors of the exact one, 891 s: 1190 s in
   all (-44%); at 1e-3: the cheap model 15 calls, 75 vectors, 221 s, the exact phase the same 9 calls (895 s): 1116 s
   (-47%). The same energies to 1e-8 eV; peak RSS 11 GB. two_level_conv_tol stays 1e-4: the exact phase took the same
   9 calls, and the looser cheap solution saves only its own 78 s.
4. **The VV10 terms of the excited-state gradients** (exclude_nlc = True), in both trees (PySCF `grad/tdrks.py`,
   `tduks.py`; GPU4PySCF `grad/tdrks.py`, `tduks.py`): the VV10 response of the relaxed difference density (the
   place of f1oo[0]: the Z-vector's right-hand side and the energy-weighted density), the VV10 kernel in the
   Z-vector equations (`gen_response(with_nlc=True)` whatever exclude_nlc says), the derivatives of the
   ground-state VV10 potential (vxc1) and the AO derivatives of the VV10 response of the relaxed density and of the
   orbital response (f1oo[1:], fxcz1[1:]). No derivative of the VV10 kernel enters. UKS: the same terms for both
   spins (VV10 is a functional of the total density). With exclude_nlc = False the gradients raise
   NotImplementedError with what is missing; `_contract_xc_kernel` raises as before for its other callers
   (`casci.py`, `ddcosmo_tdscf_grad.py`). CPU: the Hessian's VV10 helpers (`_vv10_hess_data`, `_vv10_rho`,
   `_vv10_vmat_`, `_vv10_dot_terms`); GPU: `VXC_vv10nlc_hess_eval_f_t`.
   - **Found on the way, GPU4PySCF:** the UKS TD response ignored exclude_nlc (`tdscf/uhf.py`
     `TDBase.gen_response` called the SCF's without `with_nlc`, whose default is True): UKS excitation energies
     had the VV10 kernel by default, unlike RKS, the solvated UKS and the CPU. Fixed (it warns as RHF does). On
     v1.9.0, formaldehyde cation, 5 states: the default energies equal those with exclude_nlc = False to every
     digit and differ from those without the kernel by 0.03-1.6 meV (def2-SVP and def2-TZVPD, TDA and TDDFT).
     Upstream master (`9cb99738`) has the same code.
5. **The scripts** in `bench/diag/tda/` (README rows) and this section.
6. **Found on the way: TD on an SGX SCF stopped** (PySCF `sgx/sgx_jk.py`). `get_k_only` and `get_jk_favorj`
   allocated K like the density matrices (`numpy.zeros_like(dms)`) and wrote it through `lib.dot(c=...)`, which
   needs C order; the RKS TDA/TDDFT response passes stacks that lib.einsum made and that are not C-contiguous (the
   fork's density screening, `_check_arr`, asserted on them too). In the fork only stacks of fewer than 8
   matrices reach that code (more go to `_get_k_only_many`), so with block 20 it had stayed hidden; with block =
   nstates the cheap model of `td.two_level` (RI-J + SGX) stopped in `check_two_level.py`, and so would the RKS
   TD of any RIJCOSX SCF below 800 basis functions. Fixed: the stack made C-contiguous on entry; test
   `sgx/test/test_sgx_jk.py::test_get_k_only_transposed_dms`. Upstream PySCF 2.14 stops in the RKS TDA and TDDFT
   of an SGX SCF at the first K call (`sgx_td_layout.py`; master has the same allocations); UKS is not affected.

### Checks
- **Gradients against central differences** (step 1e-3 Bohr, the largest |analytic - FD| over the coordinates,
  Eh/Bohr). On grids that move with the atoms (the energy as reported):

  | | GPU (node1) | CPU (laptop) | the ground state's own |
  |---|---|---|---|
  | formaldehyde RKS TDA singlet | 2.5e-6 | 2.5e-6 | 1.8e-6 |
  | RKS TDA triplet | 2.1e-6 | 2.1e-6 | |
  | RKS full TDDFT | 2.5e-6 | 2.5e-6 | |
  | formaldehyde+ UKS TDA | 5.0e-6 (1.7e-5 before the exclude_nlc fix) | 5.3e-6 | 2.0e-6 (CPU 2.1e-6) |
  | UKS full TDDFT | 5.2e-6 | 5.5e-6 | |
  | water RKS TDA (cc-pVDZ) | 8.3e-7 | | |
  | water+ UKS TDA (cc-pVDZ) | 3.3e-4 | | 3.2e-6 |

  The UKS formaldehyde control without VV10 (mf.nlc = False): 3.9e-6, so most of the remainder is not VV10's.
  On the grids of the reference geometry (`--fixed-grid`), which the gradients differentiate (they have no grid
  response): water+ B3LYP 1.4e-7 (CPU 2.14 the same digits), water+ wB97M-V 1.25e-7 (GPU); formaldehyde (GPU,
  def2-SVP) RKS TDA 5.1e-7, cation UKS TDA 6.8e-7, UKS full TDDFT 6.8e-7, where the ground state's own
  fixed-grid difference is 5.4e-7 (the differences' truncation).
- **The grid response of UKS excited states.** The water cation's 3.3e-4 is on O alone (z; the H components agree
  to 3e-6), with or without VV10 (3.32e-4 with mf.nlc = False) and for every functional tried: B3LYP 5.9e-4,
  wB97X-V 2.7e-4, TPSS 2.3e-4; upstream PySCF 2.14 on the CPU gives B3LYP's to every digit. With the grid fixed,
  the analytic gradients agree to 1e-7, so the difference is the response of the grid, which the TDDFT gradients
  of both trees leave out (`#TODO: to include the response of grids`). It does not go away on finer grids
  (wB97M-V without VV10: (75,302) -1.4e-4, (99,590) 3.3e-4, (150,974) 2.5e-4, (250,1202) 1.8e-4); the
  ground state's is 7e-6 for B3LYP. Upstream skips its UKS meta-GGA test for this reason ("tduks-mgga has
  large error due to grids response"); this state shows it for a GGA too. The first excited state of H2O+ is
  the beta 3a1 -> 1b1 excitation into the hole (amplitude 0.999). Not changed here: implementing the grid
  response of the TDDFT gradients is a follow-up to offer. The VV10 tests of both trees therefore compare with
  differences on fixed grids (tolerance 1e-6), which isolate the gradients' terms; leaving the VV10 terms out
  costs 5e-4 there.
- r2SCAN's UKS TDA gradient of the water cation is NaN on the GPU, and PySCF 2.14's Z-vector does not converge:
  LibXC 7.1.2 has no third derivatives of r2SCAN (It0's note above), nothing new.
- **Unit tests:** CPU: the new tests pass (chain2: 17 of 19; the two UKS VV10 ones failed on HF+, whose 2Pi ground
  state breaks symmetry in UKS: its first excited state moves the hole within the pi shell, at 0.38 eV, and that
  energy jumps between geometries on the same grids, B3LYP's gradient 4.3e-3 off with no VV10 at all; moved to
  H2O+/6-31G, where the fixed-grid differences agree to 3e-9 (TDA) and 6e-10 (TDDFT); HF2+, a 3Sigma-, 2.8e-7);
  `test_lr_eig.py` 6 passed, the SGX tests 22 passed, `test_tdrhf.py` with `test_min_guess` 7 passed (with `min_guess
  = 1` that test fails: S2, 0.0197 Eh above; GPU the same). The suites (`tdscf/test`, the TD gradient tests,
  `test_pcm_tdscf.py`, `test_ddcosmo_tdscf_grad.py`, `x2c/test/test_tdscf.py`, `pbc/tdscf/test`, `sgx/test`; 6
  threads): before the guess changes 241 passed, 7 failed (the two `test_symmetry_init_guess` and
  `test_tda_singlet_mgga`, item 2; four xcfun tests: this build has no xcfun); with them 244 passed, 5 failed (the
  xcfun four and `DiamondPBE0::test_tdhf`, item 2); after that test's change 245 passed, 4 failed (the xcfun four:
  `module 'pyscf.dft' has no attribute 'xcfun'`). N2 (`n2_symmetry_guess.py`) on the tree: every case finds the lowest
  root at both blocks. `benzene_roots.py` on the laptop stopped at the memory guard (8 GB): `get_ab` of a GGA sizes
  its grid blocks by nao, and its arrays are nocc x nvir per point (over 12 GB for benzene/def2-SVP); node1's runs
  with the same solver (`lr_track.py`) stand, and the tree's `test_tddft_degenerate_guess` (benzene/6-31G) passes.
  GPU (node1), with all the changes (the dependence fix, the guess followed, the tests' tolerances): the TD tests
  (`-m "not slow"`: `tdscf/tests/test_tdrhf.py`, `test_tdrks.py`, `test_tduhf.py`, `test_tduks.py`,
  `test_tdrks_vv10.py`, `grad/tests/test_tdrks_grad.py`, `test_tduks_grad.py`) 80 passed, and again with
  min_guess; `test_tdrhf.py` with the new `test_min_guess` 9 passed; the five VV10
  gradient tests (`-m slow`, on fixed grids) pass, 200 s. On the way: with the dependence fix alone the UKS full
  TDDFT one failed (the TD converged to 1e-7, item 2); on moving grids the three RKS ones had passed and the two
  UKS ones failed by the grid response above (3.6e-4).
  Before the commits, every other test file that runs TD code: CPU (`scf/test/test_response_function.py`,
  `gw/test/test_gw.py`, `tools/test/test_finite_diff.py`, the ddCOSMO, PCM and polarizable-embedding tests, two
  `test_getattr`; 6 threads) 106 passed, 9 skipped (their own skip markers; `tests_cpu_td_other.log`); GPU (node1,
  `-m "not slow"`, the 42 other files: TDDFT-ris, spin-flip, diffuse orbitals, Krylov, PCM TD with its gradients
  and NACs, the TD gradients of RHF, UHF, spin-flip and ris, the DF ones, NACs and MECPs, FSSH, C6) 223 passed,
  3 skipped, none failed (`tests_gpu_td_other.log`). Both forks' CI ruff checks pass (PySCF with the 17 findings
  of untouched files it had), and flake8 on the changed files (one older finding in `sgx_jk.py`).
- **Other GPU4PySCF modules** that compute these XC terms without the VV10 ones and do not refuse a VV10
  functional: `grad/tduks_sf.py`, `grad/tdrks_ris.py`, `nac/tdrks.py`, `nac/tdrks_ris.py`,
  `nac/tdrks_grad_nacv.py`, `nac/tdrks_ris_grad_nacv.py`, `nac/tduks_sf.py`. Not changed, not measured.

### For upstream
The user files issues and pull requests themselves; GPU4PySCF's `AI_POLICY.md`, like PySCF's, asks that the text
of an issue be the reporter's own. The facts, each with sizes, a reproducer and the upstream search, are in
`bench/results/tda-audit/gpu4pyscf_issue_facts.md`:
- GPU4PySCF: A, the TD gradients of VV10 functionals leave out every VV10 term; B, the UKS response ignores
  exclude_nlc; C, context: the TD gradients have no grid response (both codes); D, the Davidson dependence test.
- PySCF: E, the same dependence test, and what block = nstates would need there besides (the whole guess in the
  first block, a tighter conv_tol in one gradient test); F, TDA/TDDFT on an SGX SCF stops (RKS; 2.14 and master);
  G, symmetry-adapted full TDDFT/TDHF on an unstable reference stops with an IndexError (2.14 and master);
  I, `DiamondPBE0::test_tdhf` asserts the roots of a missed lowest state.
- Both: H, with nstates = 1 the guess is one gap, and the root returned as converged can be S2 (caffeine;
  uracil HF/6-31G, under a second).
No issue on any of them was found (searched 2026-12-13); #1105 (benzene, not ours) is the closest to D and H.

## The grid response of the TDDFT gradients, and VV10 guards on the GPU (laptop, node1), 2026-12-13/14
The TDA audit (the section above) left two follow-ups to offer: the response of the XC grids in the excited-state
gradients, which both trees left out (`#TODO: to include the response of grids`; 3.3e-4 Eh/Bohr on O for the water
cation's first state), and a refusal of VV10 functionals in the GPU modules that leave out the VV10 terms. The user:
"Please do the grid response and add the guards". Laptop runs at 6 threads, one at a time, as for the audit.
- **Trees:** PySCF `perf` at `be6460260` (tag `perf-2026-12-13`) plus the changes below, uncommitted; GPU4PySCF
  `exp/prim-screen` at `d4353013` plus the changes below, uncommitted, copied to node1's tree (Python only; md5s
  checked); node1's PySCF 2.14.0 wheel under it.
- **Tools** (`bench/diag/tda/`): `td_grad_fd.py` (new options: `--grid-response`, `--small-rho-cutoff`, `--nlcgrids`,
  `--all-coords`, `--states`, `--td-conv-tol`, `--cphf-conv-tol`); new: `td_grid_response_cost.py`,
  `td_ground_state_limit.py`, `td_vv10_grid_response_parts.py`, `td_rks_triplet_vs_uks.py`,
  `td_ddcosmo_grid_response.py`, `td_grid_response_refs.py`; see the README.
- **Data:** `bench/results/td-grid-response/` (the outputs named below).

### What was done
- **`grid_response`** (default False, as the attribute of the ground-state gradients; `__config__`
  `grad_tdrks_Gradients_grid_response` / `grad_tduks_Gradients_grid_response` on the CPU) on the TDA/TDDFT gradients
  of RKS (singlets and triplets) and UKS, both trees, and the CPU's ddCOSMO TD gradients (their own `grad_elec`
  copies). With it the gradients are those of the energy on grids that move with the atoms, which is what the
  energies report; translational invariance comes back (the sum over the atoms 1e-14 instead of 3e-5 to 1e-3).
- **The terms.** The XC terms of the gradients are the AO derivatives, on fixed grids, of one sum over the points,
  sum_g w_g G(r_g), with G = e_xc[rho0] + v_xc rho_P + rho_T f_xc rho_T (RKS singlet; rho_P the relaxed difference
  density, rho_T = 2 rho[X+Y]; triplet: the spin-resolved kernel with t, -t; UKS: per spin, rho_P,s = rho[dmz1doo_s]/2).
  Checked term by term against the code's contractions before writing the response. The response adds the Becke
  weight derivatives, sum_g dw_g/dR_A G_g, and the motion of each atom's points, sum_{g in A} w_g nabla G_g, with
  nabla G = (v + f rho_P + k rho_T rho_T) nabla rho0 + v nabla rho_P + 2 (f rho_T) nabla rho_T over the components
  (rho, nabla rho, tau; their spatial derivatives from the AO second derivatives); one pass over the grid with
  deriv 3 of the functional.
- **VV10** (exclude_nlc, the default): the Lagrangian E_nlc[rho0] + int v_nlc[rho0] rho_P, on the VV10 grid, has
  three terms: the weights, sum dw [rho (beta + E) + f.q_P + S]; the densities at the moving points,
  sum_{g in A} w [(f + f_t).nabla q + f.nabla q_P]; and the distances of the pairs,
  sum w [(rho/2 + rho_P) dE + rho kappa' rho_P dU + rho (omega_rho rho_P + omega_gamma gamma_P) dW], with the pair
  sums E, U, W of the Hessians, f_t the VV10 kernel on q_P, and S_g the change of point g's pair sums with q_P at
  the other point of each pair alone. S comes from one call of the f_t kernel on two copies of the points (the
  targets of the first copy without trial density and with zero kappa/omega derivatives: the kernel's matrix is
  affine in those), the pair motion from the Hessians' pair kernel (CPU `VXC_vv10nlc_hessian_grid_response_sorted`;
  GPU `VXC_vv10nlc_hess_eval_EUW_grid_response_offdiagonal`, run on chunks of atoms by a modular shift of the
  points' atoms, so its natm x 3 x npoints arrays stay within the device; the GPU's VV10 ground-state record keeps
  the energy pair sum E it used to drop). No kernel was changed.
- **Guards (GPU4PySCF):** `grad/tduks_sf.py`, `grad/tdrks_ris.py`, `nac/tdrks.py` (ground-excited and
  excited-excited), `nac/tdrks_ris.py`, `nac/tdrks_grad_nacv.py`, `nac/tdrks_ris_grad_nacv.py`, `nac/tduks_sf.py`
  raise NotImplementedError for a VV10 functional (`grad.tdrks._raise_if_nlc`), instead of returning results
  without the VV10 terms. The DF classes of these modules reach the same functions.
- MGGA: the warning "TDRKS-MGGA Gradients may be inaccurate due to grids response" (CPU and GPU, RKS and UKS) is
  given only without `grid_response`, and says that it adds it.

### Checks
- **Against central differences on moving grids** (`td_grad_fd.py --grid-response`): water in 6-31G (its cation
  for UKS), grids (50,194), `small_rho_cutoff` 0, the SCF at conv_tol 1e-12, step 1e-3 Bohr; CPU every coordinate,
  GPU three (the others vanish by symmetry). max |analytic - FD| of the excited state's energy:

  | functional | PySCF (laptop) | GPU4PySCF (node1) |
  |---|---|---|
  | SVWN | RKS TDA 6.4e-8, UKS TDA 1.4e-7 | 2.6e-7, 1.2e-7 |
  | PBE | RKS TDA 1.6e-7, triplet 1.6e-7, UKS TDA 1.4e-7 | 1.9e-7, 1.8e-7, 9.2e-8 |
  | B3LYP | RKS TDA 2.0e-7, triplet 1.9e-7, RPA 1.9e-7, UKS TDA 1.4e-7, UKS RPA 1.4e-7 (step 5e-4: RKS 5.8e-8, UKS 3.4e-8) | 1.7e-7, 1.6e-7, 1.7e-7, 1.4e-7, 1.4e-7 |
  | TPSS | RKS TDA 5.7e-7, triplet 5.9e-7, UKS TDA 1.4e-7, UKS RPA 1.4e-7 | RKS TDA 2.5e-5 (below), UKS TDA 1.4e-7, UKS RPA 1.4e-7 |
  | M06-L, grids (75,302) | RKS TDA 5.7e-7, triplet 5.7e-7, UKS TDA 3.7e-8 | |
  | wB97X-V | VV10 grids (26,110): RKS TDA 1.8e-7, UKS TDA 1.4e-7; (14,50), step 5e-4: 4.4e-8, 3.6e-8 | (14,50): 1.8e-7, 1.5e-7 |
  | wB97M-V | (26,110): RKS TDA 1.8e-7, triplet 1.7e-7, RPA 1.8e-7, UKS TDA 1.4e-7, UKS RPA 1.4e-7 | (14,50): 1.8e-7, 1.7e-7, RPA 1.7e-7 (TD conv_tol 1e-8, 4 states: at 1e-9 the TD of one displaced geometry did not converge); UKS TDA 1.5e-7, UKS RPA 1.4e-7 |

  The sums over the atoms are 1e-15 to 1e-14 (without the response 1e-5 to 1e-3). The floor of 1.4e-7 to 2e-7 is
  the step's: B3LYP drops to 5.8e-8 and 3.4e-8 at half the step. How large the response is on these grids: O z
  2.9e-5 for B3LYP's first singlet, 1.3e-3 for the cation's first state; of it, the VV10 terms (wB97X-V) 1.4e-5 on
  VV10 grids (26,110) and 1.8e-5 on (14,50), its two parts (the ground-state energy, int v_nlc rho_P) up to 8.8e-5
  with opposite signs.
- **The ground-state limit** (`td_ground_state_limit.py`): the TD code with the amplitudes of the first state scaled
  by 1e-7 (the amplitudes' terms then 1e-14 of their size) against the ground-state gradient, water and its cation,
  grids (75,302), VV10 grids (26,110). On fixed grids 1.8e-15 to 4.0e-15 (M06-L, wB97X-V, wB97M-V); with
  `grid_response` on both, M06-L 1.1e-14 and 1.2e-14: the e_xc[rho0] part of the TD response is the ground
  state's. The VV10 functionals differ by 1.7e-9 and 9.8e-10 (wB97X-V), 1.8e-9 and 1.0e-9 (wB97M-V), and the
  difference is PySCF's ground-state code's: `grad.rks.get_nlc_vxc_full_response` subtracts beta/2 from the energy
  density of every point after `numint._vv10nlc`, also of the points below that function's density cutoff (1e-8),
  whose energy density it set to zero, so each of them adds -beta rho dw, which the energy has not (523 and 647
  points here). Without that term the codes agree to 1.1e-14 and 9.1e-15 (wB97X-V), 1.5e-14 and 2.7e-15 (wB97M-V).
  Upstream master has the same line (`pyscf/grad/rks.py:472`). GPU (node1): wB97X-V and wB97M-V 1.3e-14 to 1.8e-14 on
  fixed grids and 2.7e-14 to 3.4e-14 with the response (the GPU's ground-state VV10 code builds its grid response
  from the same point sums on the same points, `rho_i * (beta + E_i)`, so there is no 1e-9 there); M06-L 3.1e-12
  on fixed grids already (the GPU's ground-state meta-GGA gradient and the TD code's ground-state terms) and 3.2e-12
  with the response.
- **RKS meta-GGA, 5.7e-7, there before:** RKS TPSS and M06-L stay at 4.5-5.9e-7 with the step halved twice (4.7e-7 at
  5e-4, 4.5e-7 at 2.5e-4; not the step's error), are the same on fixed grids (5.7e-7 against fixed-grid
  differences; not the grid response) and in stock PySCF 2.12.1, and do not change with tighter TD and CPHF
  tolerances. The UKS code gives the RKS triplet's gradient to 1.4e-10 (M06-L, the same state of the neutral
  molecule), so the RKS code is not the cause; the cations (UKS) are at 1.4e-7 (TPSS) and 3.7e-8 (M06-L). Not chased
  further.
- **GPU RKS TPSS, 2.5e-5 at step 1e-3, there before:** on H1 y, and the same on fixed grids without the new terms
  (2.50e-5, triplet 2.54e-5; the UKS cation 1.4e-7). The analytic gradients of the trees agree (0.10122552 and
  0.10122550); the GPU's difference quotient does not (0.10120032, CPU 0.10122607): the GPU's RKS TPSS excitation
  energy differs from the CPU's by 1.2e-7 (B3LYP, PBE, SVWN 1-2e-8; UKS TPSS 1.6e-9) and jumps between H1 y +-1e-3.
  At step 5e-4 the GPU gives 5.73e-7, the CPU's value. The GPU test that compares the TPSS TDDFT gradients with
  PySCF's (1e-8) passes. Not chased further.
- **ddCOSMO** (PySCF, its own copies of the TD gradients; B3LYP TDA, equilibrium solvation): the sums over the atoms
  5e-15 with the response (3.2e-5 RKS, 1.3e-3 UKS without); O z of the response -2.89e-5 (RKS) and -1.33e-3 (the
  cation), in the gas phase on the same grids -2.88e-5 and -1.31e-3.
- **Unit tests, PySCF:** `grad/test/test_tdrks_grad.py` (TDA singlet B3LYP, TDA triplet PBE, TDDFT B3LYP, TDA
  wB97M-V on VV10 grids (14,50)), `test_tduks_grad.py` (the cation: TDA B3LYP, TDDFT TPSS, TDA wB97M-V): each
  against a central difference of O z on moving grids (1e-6), translational invariance (1e-9), and the size of the
  response against a reference: 7 passed. The suites (`test_tdrks_grad`, `test_tduks_grad`, `test_tdrhf_grad`,
  `test_tduhf_grad`, `test_ddcosmo_tdscf_grad`, `test_pcm_tdscf`): 54 passed, 2 skipped, 2 deselected (slow).
- **Unit tests, GPU4PySCF** (node1): the same seven in `grad/tests/`, against PySCF's values on the GPU tests' grids
  (`td_grid_response_refs.py`; tolerance 1e-8, the meta-GGA and VV10 ones 1e-7): 7 passed. The first run took the
  references of PySCF's tests, whose classes switch `ATOM_SPECIFIC_TREUTLER_GRIDS` off, and failed three; the GPU's
  values agreed with PySCF's on the default grids to 3e-13, 3e-13 and 1.5e-10. `nac/tests/test_td_vv10_not_implemented.py`
  (wB97X-V: the ris gradients, NACs ground-excited and excited-excited, `nac_gradient_method`, the ris NACs and
  their multistate class, spin-flip TDA gradients and NACs, the DF variants; and that the TDA gradients still run):
  6 passed. The suites that reach the changed files: the TD gradients of RKS, UKS, RHF, UHF, spin-flip and ris 47
  passed and the three above failed (they pass with the new references), the VV10 response and Hessians (`test_tdrks_vv10`,
  `test_vv10_hessian`, `test_cphf_solvers`, `test_vv10_grid`) 95 passed, the NACs (ge, ee, spin-flip, ris, batch) 40
  passed.

### Cost (`td_grid_response_cost.py`)
Caffeine, wB97M-V/def2-SVP (246 functions), TDA with 3 states, the gradient of the first, the default grids (294,800
points; the VV10 grid as large, since PySCF's default VV10 grid has the main grid's level), the SCF at conv_tol 1e-10:

| | laptop, PySCF, 6 threads | node1, GPU4PySCF |
|---|---|---|
| SCF, TDA | 178 s, 27 s | 260 s, 106 s |
| gradient without `grid_response` | 980.7 s | 1837.4 s |
| gradient with it | 1176.8 s (+196 s, +20%) | 2158.9 s (+322 s, +17.5%) |
| the two parts alone (`--parts`): semilocal, VV10 | 4.1 s, 186.3 s | 3.7 s, 345.1 s |
| with VV10 grids (50,194) (157,224 points; GPU 157,440): SCF; semilocal, VV10 | 64 s; 4.1 s, 57.6 s (54.0 s) | 104 s; 3.7 s, 103.2 s (102.4 s) |

The sums over the atoms 4.7e-5 without and 2.4e-12 with (GPU 4.6e-12); the response max 6.4e-5, rms 1.65e-5 Eh/Bohr
on both. The GPU's gradient is the slower one here (not profiled; this card's double precision is slow, and the VV10
kernels go over all pairs of 294,912 points). The GPU run's UKS half (the cation) was stopped: the CPU has no UKS
timing either. The parts
are timed after an SCF with stand-ins for the difference and transition densities (their cost does not depend on
the values), each the second of two calls: the first VV10 call also builds the VV10 record of the ground state
(228.2 s; 67.6 s on the (50,194) grid), which in a gradient the fixed-grid VV10 terms have built already (PySCF
keeps it on the grid). So on the CPU the VV10 part is nearly all of it: the two pair kernels over the VV10 grid,
on the (50,194) grid the f_t kernel on the two copies of the points (`_vv10_f_t_source`) 39.2 s and the pair
motion 13.4 s of 54.0 s; the semilocal part, one pass with the functional's third derivatives, is 4 s. The GPU's
VV10 part on that grid: the ground-state record 8.0 s (built again in each call of `--parts`; a gradient reuses
the one its fixed-grid VV10 terms built, `nlc_kept`, hence +322 s in the gradient against 349 s for the parts at
the default grids), the f_t kernel on the two copies 81.5 s, the pair motion 11.7 s of 102.4 s. Half of the f_t
kernel's pairs are zero by construction (the first copy's points carry no trial density, as sources too): a
kernel that takes targets and sources apart would save a third (CPU) to 40% (GPU) of the VV10 part. That is a
kernel change, so a rebuild of both libraries; not done.

**The Z-vector's cycles (PySCF, there before):** the first run stopped in the first gradient with "Krylov solver failed
to converge": the Z-vector of this state needs 21 cycles of `lib.krylov` to its criterion (1e-8), and PySCF's TD
gradients allow 20 (`cphf_max_cycle`, upstream too; GPU4PySCF's default has been 50 since 18e5f0a8, 2025-06-24).
The timing runs allow 100 (`--cphf-max-cycle`); not changed in the tree.

### Not done
- The grid response of the NACs and of the ris and spin-flip gradients: they stay on fixed grids, and raise for VV10
  functionals now.
- `grid_response` stays off by default, as in the ground-state gradients.
- The RKS meta-GGA residual of 5.7e-7 (both trees, stock PySCF) and the GPU's RKS TPSS energy jumps: there before,
  not chased.
- A pair kernel for S with targets and sources apart (a third to 40% of the VV10 part; a rebuild).
- PySCF's ground-state VV10 grid response with its -beta rho dw of the points below the cutoff (1e-9 Eh/Bohr here;
  one line: subtract beta/2 only where `_vv10nlc` gave an energy density), and the TD gradients' `cphf_max_cycle`:
  outside the request, not changed; offered.
- Commits (pushed 2026-12-14): PySCF `perf` e6cec7f47, annotated tag `perf-2026-12-14`; GPU4PySCF `perf` 5d0e2330
  (the grid response) and 55720291 (the guards), merged into `exp/prim-screen` 2a0e025d, annotated tag
  `perf-2026-12-14` there. Python only: the libraries built for `perf-2026-12-06b` (GPU) and `perf-2026-12-01`
  (CPU) stand. Before the commits: the forks' CI lint checks on the changed files, and the tag's 653 Python files
  equal node1's tested tree by md5.

## The TD gradients' follow-ups: Z-vector cycles, ground-state VV10 weights, S pair kernel (laptop, node1), 2026-12-14
The grid-response section above offered three follow-ups (its "Not done"). The user: "Commit and push this and then
work on the 3 follow ups. Please try to reuse the same code/ideas as the ground state transition state work we
have previously done when possible for consistency". Laptop runs at 6 threads, one at a time.
- **Trees:** PySCF `perf` at `e6cec7f47` (tag `perf-2026-12-14`) plus the changes below, uncommitted, libdft rebuilt;
  GPU4PySCF `exp/prim-screen` at `2a0e025d` (tag `perf-2026-12-14`) plus the changes below, uncommitted, synced to
  node1 with `node1_gpu4pyscf_tree.sh` (libgdft rebuilt there).
- **Tools** (`bench/diag/tda/`): `td_grid_response_cost.py --parts` times the VV10 part as a gradient runs it (the
  ground-state record and f_t given) and splits it into S, the pair motion and the f_t kernel it no longer runs;
  `td_ground_state_limit.py` reports the size of the old ground-state term instead of subtracting it.
- **Data:** `bench/results/td-followups/`.
- **Commits:** pushed 2026-12-14 (the user: "Let's commit and push these then get started on the other 2 large VV10
  costs you noted"): PySCF `perf` e6cec7f47..9d65c5790, three commits (5b808345c the Z-vector's cycles, the logger
  and the lines; 1731ddc5a the ground-state VV10 weights; 9d65c5790 the S kernel and f_t reused); GPU4PySCF `perf`
  55720291..ee314b57 (the Python, with the fallback below) and on `exp/prim-screen` d234649a (the kernel, in
  `vv10.cu`, as the other kernels of that branch), merged as 627ac5a6; annotated tags `perf-2026-12-14b` (GPU4PySCF:
  on the merge), pinned in `scripts/pins.txt`. Both libraries changed (`nr_numint.c`, `vv10.cu`): rebuild. Before
  the commits: the CI lint checks on the changed files and on the intermediate versions of the PySCF files that
  two commits share, and the merge's 901 source files equal node1's tested tree by md5.

### What was done
- **The Z-vector's cycles (PySCF):** `cphf_max_cycle` of the TD gradients (`grad.tdrhf.Gradients`, so TDHF, TDA and
  TDDFT, RKS and UKS; the `__config__` key is unchanged) 20 -> 50, as GPU4PySCF's TD gradients (50 since 18e5f0a8,
  2025-06-24) and the CPHF of the Hessians (`HessianBase.max_cycle`). Caffeine's first singlet (wB97M-V/def2-SVP,
  TDA) needs 21 cycles and stopped with "Krylov solver failed to converge" at 20.
- **CPHF progress lines (PySCF):** the Krylov path of `scf.cphf.solve` and `scf.ucphf.solve` (`solve_nos1`,
  `solve_withs1`) prints lines in the form of the residual solver's (`_cycle_line`, the Hessians' default) once it
  has run for `PROGRESS_AFTER` (30 s) at `Logger.info`: "CPHF cycle N after T s: Krylov vector X, tol Y" (X the
  largest norm of the cycle's new Krylov vectors, which `lib.krylov` compares with tol) and "CPHF done after T s, N
  cycles" (`cphf._KrylovLines`, a wrapper of the solver's operator; `lib.krylov` prints its own lines at
  `Logger.debug`).
  The TD gradients (`tdrhf`, `tdrks`, `tduhf`, `tduks`, and the four copies in `solvent/grad/ddcosmo_tdscf_grad.py`)
  now pass their logger to the solver (`verbose=log`), as the Hessians do: they passed none, so the solver logged at
  WARN on stdout and no line could appear.
- **The ground-state VV10 weights (PySCF, `grad.rks.get_nlc_vxc_full_response`):** `exc[rho[0] >= 1e-8] -= 0.5*Beta`
  instead of all points: beta/2 is taken off only where `numint._vv10nlc` gave an energy density, so the points
  below its cutoff no longer add -beta rho dw to the weights' term. It reaches the RKS/UKS gradients with
  `grid_response` and VV10 (and their DF classes) and the Hessians' numerical VV10 part
  (`hessian.rks._get_enlc_deriv2_numerical`, a difference of this function); the change is ~1e-9 Eh/Bohr.
- **A pair kernel for S** (CPU `VXC_vv10nlc_hessian_eval_f_t_source` in `nr_numint.c`; GPU
  `VXC_vv10nlc_hess_eval_f_t_source` in `vv10.cu`): with g_ij = omega_i r_ij^2 + kappa_i and
  Phi_ij = -1.5 / (g_ij g_ji (g_ij + g_ji)),

      S_i = rho_i sum_j Phi_ij [a_j - (r_ij^2 b_j + c_j) (1/g_ji + 1/(g_ij + g_ji))],
      a = w rho_t,  b = w rho (omega_rho rho_t + omega_gamma gamma_t),  c = w rho kappa_rho rho_t,

  one point set, each pair once, one division per pair (d = 1/(g_ij g_ji g_sum) gives both sides). It replaces the
  call of the f_t kernel on two copies of the points: (2n)^2 ordered pairs, half of them zero by construction, and
  all of the f_t kernel's terms. The CPU kernel goes over 128-point blocks in the round-robin order of the ground
  state's VV10 Fock kernel (`VXC_vv10nlc_sym`) and counts its block pairs in the Hessian kernels' counter, so
  `_VV10HessData._kernel_progress` gives its progress lines ("VV10 pair kernel, grid response: N% of the grid after
  T s"); the GPU kernel is part 33's lean kernel (`vv10_fock_eval_UWE_lean_kernel`) with other sums: 128-point
  tiles in shared memory packed as four double2 (x,y | z,omega | kappa,a | b,c), the Newton reciprocal, the j-side
  sums carried round the warp's lanes by shuffles, atomics, a scale kernel for the -1.5. The GPU kernel is on
  `exp/prim-screen` with the other kernels of the workspace; the Python, on `perf`, falls back to the two copies
  (`_vv10_f_t_source_two_copies`) for a compiled library without it, as part 44's Hessian does for its f_t kernel
  (`hasattr(libgdft, ...)`).
- **f_t from the fixed-grid VV10 terms** (both trees): the grid response's f_t, the VV10 kernel on q_P, is linear in
  the trial density, and rho_P = (rho_1 + rho_2)/2 with rho_1, rho_2 the densities of the two `_vv10_terms` calls of
  the fixed-grid gradient (RKS: 2 dmzoo and z1ao + z1ao^T; UKS: dmzoo_a + dmzoo_b and the symmetric part of
  z1ao_a + z1ao_b), so f_t(q_P) = (f_t(q_1) + f_t(q_2))/2 from responses those calls computed and dropped. They
  keep them now (`f_t_kept`, `nlc_f_t` in `grad_elec`), as the Hessians keep the VV10 terms of one pass for another
  (`nlc_kept`, part 44's shared pass); `_vv10_grid_response` computes f_t itself when it is not given. The GPU's
  `_vv10_terms` and the fallback share `_vv10_f_t` (which checks the kernel's return code, as `_vv10_f_t_source`).

### Checks
- **The kernel against the two copies** (`s_kernel_check.py`): S of the new kernel against the f_t kernel on two
  copies of the points, for the HOMO -> LUMO difference density, CPU: water 6-31G on VV10 grids (26,110) (5,875
  points) 1.3e-17 of max |S| 1.9e-3, formaldehyde def2-SVP on (50,194) (23,558 points) 1.4e-17 of 8.0e-4, there
  0.06 s against 0.84 s. Unit tests `test_vv10_f_t_source` (PySCF `grad/test/test_tdrks_grad.py`; GPU4PySCF
  `grad/tests/test_tdrks_grad.py`, random trial densities): relative 1e-12.
- **f_t from the fixed-grid terms against f_t computed again** (`f_t_reuse_check.py`, wB97M-V TDA with
  `grid_response`, water and its cation, VV10 grids (26,110)): 5.9e-16 and 1.3e-15. PySCF's test of the VV10 grid
  response (wB97M-V, translational invariance to 1e-9) would fail otherwise too: the f_t of the moving points has to
  cancel that of the fixed-grid AO derivatives in the sum over the atoms.
- **The ground-state limit** (`td_ground_state_limit.py --xc m06l,wb97x-v,wb97m-v`): with `grid_response` the TD
  code and the ground-state code now agree to 4.9e-15 to 1.4e-14 for the VV10 functionals (were 1.7e-9, 9.8e-10,
  1.8e-9, 1.0e-9: the term of the 523 and 647 points below the cutoff, which the run prints, unchanged in size);
  M06-L as before (1.1e-14, 1.2e-14). New tests `test_grid_response_ground_state_limit` (RKS and UKS, wB97X-V,
  1e-11; 1.7e-9 and 9.8e-10 before).
- **Progress lines:** new tests `test_progress_lines` in the TD gradient suites (RKS and UKS: the CPHF lines with
  `PROGRESS_AFTER` 0, none at its default, the gradient the same to 1e-12, as the Hessians' test). The kernel's
  lines, forced with `PROGRESS_AFTER` 0 at caffeine's default VV10 grid (275,681 points, 6 threads,
  `progress_check.py`): 21%, 43%, 64%, 85% of the grid after 2, 4, 6, 8 s, done in 9 s; at the default 30 s it
  prints none.
- **Unit tests, PySCF:** the TD gradient suites (`test_tdrks_grad`, `test_tduks_grad`, `test_tdrhf_grad`,
  `test_tduhf_grad`, `test_ddcosmo_tdscf_grad`, `test_pcm_tdscf`) and `lib/test/test_logger.py`: 63 passed, 2
  skipped, 2 deselected (slow); the ground-state gradients, the VV10 and HF Hessians, CPHF memory and the response
  functions (`grad/test/test_rks`, `test_uks`, `hessian/test/test_vv10_hessian`, `test_cphf_memory`, `test_rhf`,
  `test_uhf`, `scf/test/test_response_function`): 72 passed, 10 skipped; the DFT Hessians (`hessian/test/test_rks`,
  `test_uks`, `test_sgx_response`): 31 passed, 2 skipped; other callers of the CPHF solvers, after the ddCOSMO TD
  gradients got the logger too (`test_ddcosmo_tdscf_grad`, `grad/test/test_mp2`, `test_ump2`, `test_casci`,
  `test_ccsd`): 46 passed. Lint (the CI's ruff and flake8) clean on the changed files but for an unused variable in
  `ucphf.solve_residual`, there since 2026-11-10.
- **Unit tests, GPU4PySCF** (node1, rebuilt libgdft): the VV10 and grid-response tests of the TD gradients
  (`-k "vv10 or grid_response"` in `test_tdrks_grad`, `test_tduks_grad`, the new kernel test with them): 10 passed;
  the central-difference tests of the fixed-grid VV10 terms (wB97M-V: RKS TDA singlet and triplet, TDDFT; UKS TDA,
  TDDFT) and `tdscf/tests/test_tdrks_vv10.py`, with the VV10 tests above: 16 passed. After the fallback was added
  (the kernel test takes it as its reference) the first set again: 10 passed.
- **The GPU fallback** (`gpu_fallback_check.py`, node1): the TD gradient with `grid_response` through the kernel
  and through the two copies, the kernel hidden from `libgdft`, on the same SCF and TDA states (water RKS and its
  cation UKS, wB97M-V/6-31G, VV10 grids (26,110)): 2.4e-15 and 4.4e-15 Eh/Bohr apart.

### Cost (`td_grid_response_cost.py`)
Caffeine, wB97M-V/def2-SVP, as in the grid-response section. `--parts`, each the second of two calls; the VV10 part
now as a gradient runs it (the ground-state record and f_t given), split into S, the pair motion, and the f_t kernel
alone, which the VV10 part no longer runs:

| | laptop, PySCF, 6 threads | node1, GPU4PySCF |
|---|---|---|
| VV10 grids (50,194) (157,224 points, 147,247 kept; GPU 157,440, 139,624 kept): VV10 part, before -> now | 54.0 s -> 18.1 s | 102.4 s (8.0 s of it the record, built again) -> 16.5 s |
| of it now: S; pair motion (f_t alone) | 2.9 s; 13.7 s (10.6 s) | 3.7 s; 11.7 s (20.4 s) |
| before: the f_t kernel on two copies; pair motion | 39.2 s; 13.4 s | 81.5 s; 11.7 s |
| the default grids (294,800 points, 273,420 kept; GPU 294,912, 256,671 kept): VV10 part, before -> now | 186.3 s -> 58.3 s | 345.1 s (with the record, 27.1 s now) -> 54.4 s |
| of it now: S; pair motion (f_t alone) | 10.2 s; 46.8 s (37.0 s) | 12.5 s; 39.8 s (69.4 s) |
| semilocal part | 4.0 s | 3.7 s |
| gradient without / with `grid_response` (before: 980.7 s / 1176.8 s, +20%; GPU 1837.4 s / 2158.9 s, +17.5%) | 982.7 s / 1047.1 s (+64 s, +6.6%) | 1823.5 s / 1880.2 s (+57 s, +3.1%) |

The f_t kernel in the gradient itself: the fixed-grid VV10 terms run it twice per gradient (`_vv10_terms`, before
and after the Z-vector; the second needs its solution, so the two cannot be one call), with or without the
grid response: 2 x 37.0 s on the laptop and 2 x 69.4 s on node1 at the default grids, more than the whole VV10
part of the grid response now. The GPU's kernel is the wide one of the Hessians (`VXC_vv10nlc_hess_eval_f_t`: six
trial slots per thread, no tiles) and takes twice the laptop's time. The response itself is the same as before
(max 6.41e-5, rms 1.65e-5 Eh/Bohr on both; the sums over the atoms 2.4e-12 laptop, 5.0e-12 node1).

### Not done
- The f_t kernel of the fixed-grid VV10 terms (above): a lean kernel for one trial density (tiles, each pair once
  for the parts of the kernel that allow it) would cut both trees' TD gradients; a kernel change, not asked for.
- The pair motion (`VXC_vv10nlc_hessian_grid_response_sorted`; GPU
  `VXC_vv10nlc_hess_eval_EUW_grid_response_offdiagonal` on chunks of atoms) is now the largest part of the VV10 grid
  response (46.8 s of 58.3 s on the laptop, 39.8 s of 54.4 s on node1); not touched.
- GPU4PySCF's TD gradients pass no logger to their CPHF either (`cphf.solve` without `verbose`), so the Z-vector is
  silent there at verbose 4; given one, the GPU's `krylov` prints a line every cycle at INFO (upstream code, which
  the GPU's other CPHF callers share), not after 30 s. Left as it is.
- The unused `ndim` in `ucphf.solve_residual` (ruff F841; there since 2026-11-10).

### For upstream
- `pyscf/grad/rks.py` `get_nlc_vxc_full_response` (upstream master has the line: `exc -= 0.5 * Beta`): the weights'
  term of the points below `numint._vv10nlc`'s cutoff (1e-8), whose energy density that function sets to zero, gets
  exc = -beta/2, so the gradient with `grid_response` has -beta sum rho dw/dR over them, which the energy has not.
  Size: 1.7e-9 Eh/Bohr (wB97X-V, water 6-31G, VV10 grid (26,110), 523 points) and 9.8e-10 (the cation, 647
  points); below what central differences resolve, shown here by the TD code at zero amplitude, which has no such
  term (`td_ground_state_limit.py`). The fix: subtract beta/2 only where rho >= 1e-8 (the cutoff of `_vv10nlc`).
- The TD gradients' `cphf_max_cycle` = 20 (upstream PySCF; GPU4PySCF has 50): caffeine's first singlet,
  wB97M-V/def2-SVP TDA, needs 21 Krylov cycles to the default 1e-8 and stops with "Krylov solver failed to converge".

## The TD gradients' VV10 pair kernels: f_t of one density and the pair motion, each pair once (laptop, node1), 2026-12-14
The follow-ups section above left the two largest VV10 costs of the TD gradients (its "Not done"): the f_t kernel,
which the fixed-grid VV10 terms run twice per gradient with or without `grid_response` (2 x 37.0 s laptop, 2 x 69.4 s
node1 at caffeine's default grids), and the pair motion of the grid response (46.8 s of 58.3 s, 39.8 s of 54.4 s).
The user: "Let's commit and push these then get started on the other 2 large VV10 costs you noted". Laptop runs at
6 threads, one at a time.
- **Trees:** PySCF `perf` at `9d65c5790` (tag `perf-2026-12-14b`) plus the changes below, uncommitted, libdft
  rebuilt; GPU4PySCF `exp/prim-screen` at `627ac5a6` (tag `perf-2026-12-14b`) plus the changes below, uncommitted,
  synced to node1 with `node1_gpu4pyscf_tree.sh` (libgdft rebuilt there).
- **Tools:** `td_grid_response_cost.py --parts` now times the new kernels and, in the same run, the kernels they
  replace.
- **Data:** `bench/results/td-vv10-kernels/`.
- **Commits:** pushed 2026-12-14 (the user, asked whether to commit and push: "Yes"): PySCF `perf`
  9d65c5790..e2fecb57d, one commit; GPU4PySCF `perf` ee314b57..dd3f6a5e (the Python, with the fallbacks below) and
  on `exp/prim-screen` bb5a38f6 (the kernels, in `vv10.cu`), merged as fd04a4f8; annotated tags `perf-2026-12-14c`
  (GPU4PySCF: on the merge), pinned in `scripts/pins.txt`. Both libraries changed (`nr_numint.c`, `vv10.cu`):
  rebuild. Before the commits: the CI lint checks on the changed files, and the merge's 901 source files equal
  node1's tested tree by md5.

### What was done
- **f_t of one density, each pair once** (CPU `VXC_vv10nlc_hessian_eval_f_t_one` in `nr_numint.c`, GPU
  `VXC_vv10nlc_hess_eval_f_t_one` in `vv10.cu`). With g_ij = omega_i r_ij^2 + kappa_i, g_t = g_ij + g_ji and
  Phi_ij = -1.5 / (g_ij g_ji g_t), the f_t kernel's sums over the pairs reduce to three per point:

      f_rho_t,i   = X0_i + rho_i (omega_rho,i X2_i + kappa_rho,i X1_i) + local terms,
      f_gamma_t,i = rho_i omega_gamma,i X2_i + local terms,
      X0_i = sum_j Phi_ij [a_j - dg_j (1/g_ji + 1/g_t)],
      X1_i = sum_j Phi_ij [-a_j (1/g_ij + 1/g_t) + 2 dg_j (1/g_t^2 + 1/(g_ij g_ji))],   X2_i: X1_i with r_ij^2,
      a = w rho_t,  dg_j = r_ij^2 b_j + c_j,  b = w rho (omega_rho rho_t + omega_gamma gamma_t),  c = w rho kappa_rho rho_t,

  and one reciprocal per pair, d = 1/(g_ij g_ji g_t), gives every inverse for both points (1/g_ij = g_ji g_t d,
  1/g_t = g_ij g_ji d). The kernel goes over each pair once and adds to the sums of both points; the old kernel
  (the Hessians', `VXC_vv10nlc_hessian_eval_f_t`, several trial densities) goes over the ordered pairs, n^2 instead
  of n^2/2, with its full terms. X0 is the S of the follow-ups (S = rho X0): the kernel returns it, so the
  separate S kernel (`VXC_vv10nlc_hessian_eval_f_t_source`, GPU `VXC_vv10nlc_hess_eval_f_t_source`) is gone and
  the grid response takes f_t and S from the two `_vv10_terms` calls (`f_t_kept` now keeps (f_rho_t, f_gamma_t,
  S)). `_vv10_terms` uses it for one density (the calls of `grad_elec`); several densities still go to the old
  kernel, as the Hessians.
- **The pair motion, each pair once** (CPU `VXC_vv10nlc_hessian_eval_pair_motion`, GPU
  `VXC_vv10nlc_hess_eval_pair_motion`): the grid response's sum_g w_g [(rho_g/2 + rho_P,g) dE_g + rho_g (dkappa_g
  dU_g + domega_g dW_g)] over the motion of the points, contracted inside the kernel. With rw = w rho,
  al = 1/2 + rho_P/rho, dk = kappa_rho rho_P, dw = omega_rho rho_P + omega_gamma gamma_P:

      de_B = sum_{p on B} V_p,   V_p = sum_{q: atom(q) != atom(p)} K_pq (r_p - r_q),
      K_pq = -3 d^2 rw_p rw_q [d ((dk_p + r^2 dw_p) h_p + (dk_q + r^2 dw_q) h_q) - (al_p + al_q) o
                               - (dw_p f_p + dw_q f_q)],
      o = omega_p g_qp g_t + omega_q g_pq g_t + (omega_p + omega_q) g_pq g_qp,   f_p = g_pq g_qp + g_qp g_t,
      h_p = o f_p + omega_p (g_qp g_t)^2 + (omega_p + omega_q) (g_pq g_qp)^2,

  derived from the Hessians' E, U, W derivatives (`VXC_vv10nlc_hessian_grid_response_sorted`, GPU
  `VXC_vv10nlc_hess_eval_EUW_grid_response_offdiagonal`), which give dE, dU, dW [natm*3, ngrids] over the ordered
  pairs for the contraction after them; K is symmetric, so each pair adds K (r_p - r_q) to one point and its
  negative to the other. The two points of a pair on one atom move together and keep their distance: the kernel
  leaves those pairs out by the atom index.
- **The code, as the ground state's and the follow-ups' kernels:** CPU: 128-point blocks, 8 lanes, the round-robin
  rounds of `VXC_vv10nlc_sym` (in a macro, `VV10_ROUND_ROBIN`, which both new kernels use; the sums in the same
  order for any number of threads), the Hessian kernels' progress counter (`_VV10HessData.f_t_one`, `.pair_motion`:
  "VV10 pair kernel, 1 density", "VV10 pair kernel, motion of the grid points"). The atom test of the pair motion
  is a min of doubles, min(|atom_p - atom_q|, 1), because gcc did not vectorize the loop with the comparison
  ("unsupported control flow in loop") and does with the min (32-byte vectors, `-fopt-info-vec`). GPU: part 33's
  lean kernel (`vv10_fock_eval_UWE_lean_kernel`): 128-point tiles in shared memory packed as double2 (four for
  f_t: x,y | z,omega | kappa,a | b,c; five for the motion: x,y | z,omega | kappa,rw | al,dk | dw,atom), the Newton
  reciprocal, the j-side sums carried round the warp by shuffles (three each), atomics, then a kernel for the local
  terms and S (f_t) or the factor -3 rw (motion). The kernels are on `exp/prim-screen`; the Python on `perf` falls
  back where a compiled library lacks them (`hasattr(libgdft, ...)`): f_t to the Hessians' kernel with S from the two
  copies (`_vv10_f_t_source_two_copies`), the motion to the Hessians' kernel on chunks of atoms
  (`_vv10_pair_motion_hessian_kernel`, the old `_vv10_pair_motion`).

### Checks
- **The kernels against those they replace:** unit tests `test_vv10_f_t_one` (f_rho_t, f_gamma_t against the
  Hessians' kernel; S against that kernel on two copies of the points) and `test_vv10_pair_motion` (against E, U,
  W of the Hessians' kernel, contracted after it), PySCF `grad/test/test_tdrks_grad.py` and GPU4PySCF
  `grad/tests/test_tdrks_grad.py` (random trial densities and coefficients there): relative 1e-12. At caffeine's
  default grids (`--parts`, the stand-in densities): the pair motion 1.3e-14 of its largest value on the laptop,
  5.8e-15 on node1 (on (50,194): 7.1e-15, 3.1e-15); f_t 1.4e-16, 1.7e-16 (1.3e-16, 1.9e-16).
- **End to end** (`cpu_kernel_check.py`, `gpu_kernel_check.py`): the wB97M-V/6-31G TDA gradient of water (RKS) and
  its cation (UKS), VV10 grids (26,110), through the new kernels and through the old ones (CPU: patched in on
  `_VV10HessData`; GPU: the kernels hidden from `libgdft`, so the fallbacks), the same states: laptop 8.9e-16 and
  6.7e-16 Eh/Bohr without `grid_response`, 1.3e-15 and 1.3e-15 with it; node1 8.9e-16 and 8.9e-16 without,
  5.5e-15 and 1.0e-14 with it (the GPU kernels add with atomics, in no fixed order: the sums over the atoms of
  the two gradients themselves differ by as much, 8.9e-15 and 3.2e-15 for the cation).
- **The CPU kernels' progress lines and threads** (`cpu_props_check.py`): forced with `PROGRESS_AFTER` 0 at
  caffeine's default VV10 grid (275,681 points): "VV10 pair kernel, 1 density: 13% of the grid after 2 s" ... "done
  in 14 s", "VV10 pair kernel, motion of the grid points: 9% of the grid after 2 s" ... "done in 19 s"; the results
  at 1, 2 and 3 threads bitwise equal to those at 6 (48,991 points).
- **Unit tests, PySCF:** the TD gradient suites (`test_tdrks_grad`, `test_tduks_grad`, `test_tdrhf_grad`,
  `test_tduhf_grad`, `test_ddcosmo_tdscf_grad`, `test_pcm_tdscf`) and `hessian/test/test_vv10_hessian`: 64 passed,
  2 skipped, 7 deselected (slow). Lint (the CI's ruff and flake8) clean on the changed files but for an unused
  variable in `hessian.rks`, there since 2026-11-07. gcc builds `nr_numint.c` with the one warning it had before
  (`SIMDD` redefined, from `gto/grid_ao_drv.h`); nvcc builds `vv10.cu` without warnings, the two pair kernels
  without spills (64 and 88 registers; the ground state's lean kernel 62).
- **Unit tests, GPU4PySCF** (node1, rebuilt libgdft): `-k "vv10 or grid_response"` in `test_tdrks_grad`,
  `test_tduks_grad` (the two new kernel tests with them): 11 passed; `-k "wb97mv or vv10"` with
  `tdscf/tests/test_tdrks_vv10.py` (the central-difference tests of the fixed-grid VV10 terms: wB97M-V RKS TDA
  singlet and triplet, TDDFT; UKS TDA, TDDFT): 17 passed.

### Cost (`td_grid_response_cost.py`)
Caffeine, wB97M-V/def2-SVP, as in the sections above. `--parts`: the VV10 part of the response as a gradient runs it
(the second of two calls; before: the follow-ups' runs), then each kernel alone, the new ones and those they
replaced in the same run:

| | laptop, PySCF, 6 threads | node1, GPU4PySCF |
|---|---|---|
| VV10 grids (50,194) (157,224 points, 147,247 kept; GPU 157,440, 139,624 kept): VV10 part, before -> now | 18.1 s -> 7.2 s | 16.5 s -> 8.6 s |
| pair motion, before -> now | 13.6 s -> 6.0 s | 11.7 s -> 7.5 s |
| f_t of one density, before -> now (with S, which took 2.9 s, GPU 3.7 s, more before) | 10.3 s -> 4.4 s | 20.4 s -> 5.9 s |
| the default grids (294,800 points, 273,420 kept; GPU 294,912, 256,671 kept): VV10 part, before -> now | 58.3 s -> 23.1 s | 54.4 s -> 27.6 s |
| pair motion, before -> now | 45.0 s -> 20.5 s | 39.8 s -> 25.5 s |
| f_t of one density, before -> now (with S, which took 10.2 s, GPU 12.5 s, more before) | 35.8 s -> 15.3 s | 69.4 s -> 20.0 s |
| gradient without `grid_response`, before -> now | 982.7 s -> 942.4 s | 1823.5 s -> 1738.5 s |
| gradient with `grid_response`, before -> now | 1047.1 s -> 971.7 s | 1880.2 s -> 1769.6 s |
| the grid response's cost in the gradient | +29.3 s, +3.1% (was +64.4 s, +6.6%; +196.1 s, +20%, at its first version) | +31.1 s, +1.8% (was +56.7 s, +3.1%; +321.5 s, +17.5%) |

Both gradients gain the two f_t calls of the fixed-grid VV10 terms (laptop 2 x 20.5 s, measured -40.3 s; node1
2 x 49.4 s, measured -85.0 s); the one with `grid_response` also the S kernel and the pair motion. The response is
the same as before (max 6.41e-5, rms 1.65e-5 Eh/Bohr on both; the sums over the atoms 2.2e-12 laptop, 4.6e-12
node1). The GPU kernels run at the FP64 rate of the GTX 1650 Super: by count the f_t kernel does about 43 FP64
operations per pair and the motion kernel about 53, which at its ~69 G FP64 FMA/s give 20.5 s and 25 s for the
default grid's 3.3e10 pairs, the times measured. The CPU kernels at 6 threads take 2.5 and 3.3 ns per pair and
thread, about 11 and 15 cycles of a ~4.5 GHz core.

### Not done
- The Hessians' f_t of several densities (`_VV10HessData.f_t`, GPU `_vv10_f_t`, the CPHF's VV10 response) still
  goes over the ordered pairs with its full terms. The same three sums per point and density, each pair once,
  would apply there, with the pair's reciprocal and its factors shared by the densities; not measured.
- Fewer operations per pair on the GPU (the kernels are at the card's FP64 rate): not tried.

### For upstream
Nothing new: upstream PySCF raises for VV10 in the TD gradients (`exclude_nlc` has to be set) and upstream
GPU4PySCF has no VV10 there, so the kernels serve the forks' code alone.

## The VV10 f_t kernel of several densities, each pair once; one density to the kernel of one (laptop, node1), 2026-12-14
The TD gradients' VV10 pair kernels section left the Hessians' f_t kernel of several densities (its "Not done"):
`VXC_vv10nlc_hessian_eval_f_t`, which the energy's second derivative (3 natm densities), the Fock derivative (when
the energy term's are not kept) and every CPHF response (the perturbations left) call, went over the ordered pairs
with three divisions each. The user: "Continue with the hessians f_t". Laptop runs at 6 threads, one at a time;
node1 for the GPU.

In a Hessian the new kernel gains little: its calls carry many densities, and the part per density is the dgemm's,
as before. The larger effect turned up in the log of the calls. The Z-vector of a TDA/TDDFT gradient calls the
kernel with one density in every Krylov cycle (caffeine: 22 calls, 93 s of the gradient's 175 s), and one density
now goes to the kernel of one density (each pair once; CPU in C, GPU in `nr_rks_fnlc_mo`, which went to a pass of
its wide kernel): caffeine's TDA gradient at the VV10 grid (50,194) 316.8 s -> 175.1 s on the laptop,
587.2 s -> 264.8 s on node1; at the default grids 942.4 s -> 465.6 s and 1738.5 s -> 651.4 s (without
`grid_response`).
- **Trees:** PySCF `perf` at `e2fecb57d` (tag `perf-2026-12-14c`) plus the changes below, uncommitted, libdft
  rebuilt. GPU4PySCF `exp/prim-screen` at `fd04a4f8` (tag `perf-2026-12-14c`) plus the Python changes below,
  uncommitted, synced to node1 with `node1_gpu4pyscf_tree.sh` (no library changed).
- **Tools:** `bench/diag/vv10_f_t_cost.py` (new): the kernel's time against the number of densities; with
  `--compare-lib PATH` also the kernel of another build of libdft, on the same densities in the same run (here the
  library of tag `perf-2026-12-14c`: its `nr_numint.c` compiled with the build's flags and linked with the other
  objects of the current build into a copy). In the data folder: `td_f_t_calls.py` (the f_t calls of a TDA
  gradient, logged), `td_f_t_ab.py` (a TDA gradient with f_t through this library and through the copy, one
  process), `gpu_td_ab.py` (node1: a TDA gradient with the response of one density through either GPU kernel).
- **Data:** `bench/results/hessian-vv10-f-t/`.
- **Commits:** pushed 2026-12-14 (the user, asked whether to commit and push: "Yes"): PySCF `perf`
  e2fecb57d..d5deb5e45, one commit; GPU4PySCF `perf` dd3f6a5e..1fbb2d4f, one commit (Python only), merged into
  `exp/prim-screen` as 42cbb0e4; annotated tags `perf-2026-12-14d` (GPU4PySCF: on the merge), pinned in
  `scripts/pins.txt`. PySCF's library changed (`nr_numint.c`): rebuild; GPU4PySCF's did not. Before the commits:
  the CI lint checks on the changed files, and the merge's 1023 tracked files equal node1's tested tree by md5.

### What was done
- **One symmetric matrix per pair of blocks** (`VXC_vv10nlc_hessian_eval_f_t` in `nr_numint.c`). The kernel's four
  pair kernels are -1.5 times

      M_rr,ij = s_i (s_j e - h2) - s_j h1 + d,    M_rg,ij = t_j (s_i e - h1),
      M_gr,ij = t_i (s_j e - h2),                 M_gg,ij = t_i t_j e,
      s = rho (r_ij^2 omega_rho + kappa_rho),  t = rho omega_gamma r_ij^2,  d = 1/(g_ij g_ji g_t),
      h1 = d (1/g_ji + 1/g_t) = d^2 g_ij (g_ji + g_t),  h2 = d (1/g_ij + 1/g_t),  e = d (2/g_t^2 + 2/(g_ij g_ji)),

  one division per pair, as in f_t_one. They are symmetric (M_rr,ji = M_rr,ij, M_rg,ji = M_gr,ij), so a pair of
  128-point blocks A, B gives one matrix M [256, 256] (rows: f_rho, then f_gamma, at the points of A; columns:
  w rho_t, then w gamma_t, at those of B), and the trial densities of both blocks go through it in dgemm: those of B
  to the sums of A (NN), those of A through its transpose to the sums of B (TN). The weights go with the trial
  densities (a weighted copy of each block's, per tile and thread); the factor -1.5 and the local terms come after
  the pairs. The dgemm work per density is what it was (8 multiply-adds per pair, 4 per ordered pair). What changes
  is the cost of the pairs themselves: n^2/2 pairs with one division instead of n^2 ordered pairs with three.
- **The code, as the TD gradients' kernels:** `VV10TrialPoints` (f_t_one's padded points), the rounds of
  `VV10_ROUND_ROBIN` (each block once per round, so the sums of a block come in the same order for any number of
  threads), the progress counter ("VV10 pair kernel, N densities"), one buffer per thread (the matrix, 512 kB, and
  two weighted blocks, 4 kB per density). The function keeps its name and arguments, so the Python changed only in
  docstrings; the old kernel is gone. Two comments in `nr_numint.c` brought up to date: the blocks of `VV10_BI` x
  `VV10_BJ` serve `eval_EUW_with_weight1` alone now, and the progress counter counts blocks and pairs of blocks for
  the round-robin kernels (stale since the TD kernels).
- **One density to the kernel of one density.** CPU: `VXC_vv10nlc_hessian_eval_f_t` sends one density to
  `VXC_vv10nlc_hessian_eval_f_t_one` (S = NULL), so every caller gains, above all the TD gradients' Z-vector
  (`get_vnlc_resp` -> `_VV10HessData.f_t`, one density per Krylov cycle). GPU (`nr_rks_fnlc_mo` in
  `hessian/rks.py`, the VV10 response): a batch of one density goes to `grad.tdrks._vv10_f_t_one` (the TD
  gradients' kernel of one density, tag `perf-2026-12-14c`; new argument `with_s`, False passing S = NULL, which the
  kernel already took) instead of a pass of `VXC_vv10nlc_hess_eval_f_t`, which serves up to 36 densities and costs
  about as much for one. A library without the kernel keeps the wide one. Python only.
- **Tried and not kept:**
  - the rounds under `schedule(dynamic, 1)`, for the laptop's cores of two speeds (`ab_variants.py`, one process,
    the least of two calls): f_t of 72 densities 57.6 s against 59.2 s static, of 8 densities 9.6 s against 8.8 s;
    f_t_one and the pair motion, which use the same rounds, 5.0 s against 4.3 s and 6.5 s against 5.4 s. Static
    kept;
  - each side's two outputs from one dgemm (m = 256) into a buffer of the thread, then added to the outputs:
    64.3 s at 72 densities against 59.9 s (separate runs, `dev_cmp_stacked.out`);
  - the old loop order (the outputs of a block of rows kept while all the blocks of columns go through it) with the
    new pair kernels: 12.5 s at 8 densities (the old kernel 13.5 s, each pair once 8.8 s), 60.2 s at 72 (59.9 s,
    59.2 s). The ordered pairs are twice the pairs, whatever their divisions cost.

### Checks
- **The kernel:** against the old kernel (development library, `dev_f_t_check.out`) within 2.2e-16 of the largest
  value at 1, 2, 5 and 33 densities, on water at (14,50) and (26,110) and caffeine at (14,50) (2469, 5897 and
  20,404 points; last blocks of 37, 9 and 52). Against f_t_one of each density within 3.3e-16 (the library
  committed, `cpu_f_t_check.out`). At caffeine's (50,194) within 3.1e-16 of the tag's kernel (`cost50.out`), at
  171 densities 1.7e-16 (`cost50_171.out`).
- **On the trial densities of whole Hessians** (`cpu_hess_check.py`): every f_t call of a water RKS and a cation
  UKS wB97M-V/def2-SVP Hessian ((26,110); 7 calls each, of 4 to 9 densities) through both kernels: within 8.0e-16.
- **Whole Hessians** through each kernel alone: 4.4e-16 to 1.5e-11 Eh/Bohr^2 apart. That spread is not the
  kernel's. Hessians of one SCF, repeated in one process, land on one of a few values (2.4e-12 and 5.0e-12 apart
  for this RKS, 1.5e-11 for the UKS), through either kernel and with the same f_t calls (`hess_repeat.out`: the
  new kernel twice gave 5.0e-12 and 1.5e-11 in two runs of three, 4e-15 and 2e-16 in the third). Not investigated
  ("Not done").
- **TDA gradients through either path** (caffeine at (50,194), one process): laptop 1.95e-14 Eh/Bohr apart
  (largest element 0.1225), node1 2.4e-13 (the GPU's sums with atomics).
- **Threads and progress:** 33 densities at 1, 2 and 3 threads bitwise equal to 6 (the three grids). Forced
  progress lines at caffeine's default VV10 grid (275,681 points, 24 densities): "VV10 pair kernel, 24 densities:
  2% of the grid after 2 s" ... "done in 83 s".
- **Unit tests, PySCF:** `test_vv10_f_t_many` (new, `hessian/test/test_vv10_hessian.py`: 3 densities against
  f_t_one of each, 1e-12, a partial last block). `test_vv10_f_t_one` (`grad/test/test_tdrks_grad.py`) now compares
  f_t_one with f_t of two copies of the density, and S with f_t on two copies of the points through two densities,
  since f_t of one density is f_t_one itself. With the TD gradient suites, the RKS, UKS and VV10 Hessians,
  `test_cphf_memory`, `test_sgx_response`, `tdscf/test/test_tdrks_vv10.py` and `scf/test/test_response_function.py`:
  121 passed, 4 skipped, 26 deselected (slow). Lint (the CI's ruff and flake8) clean on the changed files but for
  the unused variable in `hessian.rks`, there since 2026-11-07. gcc builds `nr_numint.c` with its one warning
  (`SIMDD` redefined); the matrix loop is vectorized (32-byte vectors).
- **Unit tests, GPU4PySCF** (node1, `gpu_tests.out`): `test_vv10_response_from_orbitals`
  (`hessian/tests/test_vv10_hessian.py`) now also takes the response of one density (two of its five, one at a
  time) against the five through the wide kernel, 1e-12. With `-k "vv10 or grid_response"` in `test_tdrks_grad`
  and `test_tduks_grad`, and `-k "wb97mv or vv10"` there and in `tdscf/tests/test_tdrks_vv10.py` (the
  central-difference tests of the TD gradients, whose Z-vectors now take the kernel of one density): 1 + 11 + 17
  passed. Lint clean (ruff; flake8 with the counts of before on the test file).

### Cost: the TD gradients
The f_t calls of caffeine's TDA gradient (`td_f_t_calls.out`; wB97M-V/def2-SVP, VV10 grid (50,194), 3 states, the
gradient of state 1, without `grid_response`): 22 calls of one density (the Z-vector's right-hand side and its 21
Krylov cycles) and 2 of `f_t_one` (the fixed-grid VV10 terms), 102 s of the gradient's 176 s. The same gradient
with each path in turn, in one process (`td_f_t_ab.out`, `gpu_td_ab50.out`), and this morning's runs of
`td_grid_response_cost.py` at the default grids (the VV10 grid as large as the main one) again (`cpu_td_cost.out`,
`gpu_td_cost.out`; before: the TD VV10 pair kernels' runs):

| caffeine TDA gradient | laptop, PySCF, 6 threads | node1, GPU4PySCF |
|---|---|---|
| VV10 grid (50,194): gradient, before -> now | 316.8 s -> 175.1 s | 587.2 s -> 264.8 s |
| its responses of one density, before -> now | 22 x 10.1 s -> 22 x 4.2 s | 22 x 20.6 s -> 22 x 5.9 s |
| default grids: gradient without `grid_response`, before -> now | 942.4 s -> 465.6 s | 1738.5 s -> 651.4 s |
| gradient with `grid_response`, before -> now | 971.7 s -> 488.5 s | 1769.6 s -> 682.5 s |

Per call the response of one density took 10.1 s -> 4.2 s on the laptop (the kernel alone in `cost50.out`:
8.85 s -> 4.08 s) and 20.6 s -> 5.9 s on node1, where a pass of the wide kernel costs about as much for one
density as for 36. The rest of the gradient is as before. At the default grids the 22 calls took about 36 s
(laptop) and 69 s (node1) each before, this morning's f_t of one density, and about 15 s and 20 s now: the
gradients lose 477 s and 1087 s (22 x 49.4 s on node1, as counted). The grid response adds 22.9 s (4.9%) on the
laptop and 31.1 s (4.8%) on node1, the seconds of before in a smaller gradient; its values are those of before
(max 6.41e-5, rms 1.65e-5 Eh/Bohr; the sums over the atoms 2.4e-12 laptop, 4.7e-12 node1). node1's SCF and TDA
took the seconds of the run before (261 s, 106 s); the laptop's SCF 166 s against 179 s, so part of its gain at
the default grids is the machine's (the comparison in one process, at (50,194), is the clean one).

### Cost: the kernel and the Hessians (`vv10_f_t_cost.py --compare-lib`, `cost50.out`, `cost50_171.out`)
Caffeine wB97M-V/def2-SVP at the VV10 grid (50,194) (148,515 points kept), random trial densities; the kernel of
tag `perf-2026-12-14c` and the new one on the same densities, the least of two calls each, in turn (171: one call
each):

| densities | perf-2026-12-14c | now | |
|---|---|---|---|
| 1 | 8.85 s | 4.08 s | 2.17x |
| 2 | 9.85 s | 6.47 s | 1.52x |
| 4 | 11.02 s | 6.78 s | 1.63x |
| 8 | 13.95 s | 9.63 s | 1.45x |
| 16 | 19.23 s | 17.20 s | 1.12x |
| 32 | 33.99 s | 30.60 s | 1.11x |
| 72 | 61.19 s | 59.36 s | 1.03x |
| 171 | 137.23 s | 139.14 s | 0.99x |
| fit over 2 to 72 densities | 8.27 s + 0.744 s per density | 4.45 s + 0.771 s per density | |

The fixed part of a call (the pairs) halves, 8.3 s -> 4.5 s; the part per density is the dgemm's in both (the
fits' 0.744 and 0.771 s are within the laptop's noise of each other: the separate runs of `dev_cmp_*.out` scatter
by up to 8%). At 171 densities, the energy term of the 57-atom Hessian of the UKS audit, the two are equal within
that noise. At 6 threads the dgemm runs at about 230 GFLOP/s, ~38 per thread, against ~60 (Zen 5 core) and ~42
(Zen 5c core) for one thread at these shapes.

For a Hessian this is small. The fixed part scales with the square of the points and is paid once per call: about
8 calls in the small UKS transition-state Hessian of the audit (the energy term's 48 densities on its 105,136 VV10
points, and the 7 CPHF responses of 48 down to 6 densities on the level-1 response grid, `set_second_nlcgrids(1)`),
a few seconds of its 443 s. Calls with few densities, such as a CPHF's last cycles, gain up to 2x, and those with
many gain nothing.

### Not done
- **GPU4PySCF's f_t of several densities:** no new kernel. Its wide f_t kernel (part 29) evaluates each ordered
  pair's kernels once for up to 36 trial densities per thread, about 50 FP64 operations per ordered pair plus 4 per
  density. All f_t calls of the last GPU Hessian log took about 75 s of 2326 s. A kernel over each pair once would
  halve the fixed operations but hold fewer densities per pass; by count about 1.2x at 36 densities and more, 1.7x
  at 6: some 15 s per Hessian. Batches of two to five densities, rare, still take a pass of the wide kernel (two
  calls of the kernel of one would be faster for two).
- **The Z-vector's VV10 response is still the largest part of the TD gradient** (93 s of 175 s on the laptop at
  (50,194)). The CPU's response takes `mf.second_nlcgrids` when set (`set_second_nlcgrids`, as the TS workflow's
  Hessians do for the CPHF), and a TD gradient's Z-vector would too; the error that brings to the gradient is not
  measured. GPU4PySCF has no such grid.
- **The Hessians that land on one of a few values** (the whole-Hessian checks above): with the same f_t calls, so
  something else in the Hessian takes one of a few paths. A block size or a keep decision that follows the memory
  in use, in a screened part (the J/K of `make_h1` screens at `MAKE_H1_TOL` 1e-12), would do it. Not investigated.
- **The part per density** is the dgemm's (8 multiply-adds per pair and density, before and now); fewer would need
  another form of the kernel (a low-rank form of the far pairs, say). Not tried.

### For upstream
Upstream PySCF's `VXC_vv10nlc_hessian_eval_f_t` (master `87b2425e3`, 2026-12-13) is still the scalar kernel that
the fork replaced on 2026-11-07 (all ordered pairs once per group of 6 trial densities). The new kernel keeps the
name and arguments of upstream's and is C alone (with `VXC_vv10nlc_hessian_eval_f_t_one`, `VV10TrialPoints`,
`VV10_ROUND_ROBIN` and the progress counter, which upstream's Python would not read). Not measured against
upstream's kernel, and not among the candidates prepared. The GPU change needs the fork's kernel of one density;
upstream GPU4PySCF has no VV10 in the TD gradients.

## The Z-vector's VV10 response on coarser grids (laptop, node1), 2026-12-14
The section before left the Z-vector's VV10 response as the largest part of a TD gradient (its "Not done": 93 s of
caffeine's 175 s at the VV10 grid (50,194)). The user: "Sure check out a smaller Z vector grid". Laptop runs at 6
threads, one at a time; node1 for the GPU.

What a coarser grid moves: only the response calls of the Z-vector (`gen_response`: its Krylov cycles and the
response of the solution, which enters the energy-weighted density; caffeine: 22 calls). The excitation energies
leave VV10 out (`exclude_nlc`), and the gradient's own VV10 terms (`_vv10_terms`: the response of the difference
density, the derivatives of the ground-state potential, the AO derivatives of the response of the solution) stay on
`mf.nlcgrids`, as do the semilocal ones on `mf.grids`. The error is that of the solution z of a Z-vector equation
whose orbital Hessian has its VV10 part on the coarser grid: first order in that part's change, a small part of the
orbital Hessian.
- **Trees:** PySCF `perf` at `d5deb5e45` (tag `perf-2026-12-14d`) plus the changes below (the cache key, tests, a
  docstring; Python only), uncommitted. GPU4PySCF `exp/prim-screen` at `42cbb0e4` (tag `perf-2026-12-14d`) plus
  the Python changes below, uncommitted, synced to node1 with `node1_gpu4pyscf_tree.sh` (no library changed).
- **Tools:** `bench/diag/tda/td_zvector_grids.py` (new; PySCF: the reference and the variants from one SCF and TDA,
  in one process, each gradient building its own ground-state VV10 data; per variant the gradient's time, its
  response and f_t calls, the builds of that data, the difference) and `bench/diag/tda/gpu_td_zvector_grids.py`
  (new; GPU4PySCF, by level, in the order given).
- **Data:** `bench/results/td-zvector-grids/`.
- **Commits:** pushed 2026-12-15 (the user: "Commit and push it please"): PySCF `perf` d5deb5e45..5106cbbe9, one
  commit; GPU4PySCF `perf` 1fbb2d4f..fe0b148d, one commit, merged into `exp/prim-screen` as 665aaf24; annotated tags
  `perf-2026-12-15` (GPU4PySCF: on the merge), pinned in `scripts/pins.txt`. Python only in both trees: nothing to
  rebuild. Before the commits: the CI lint checks on the changed files (clean, but for an unused variable in
  `hessian/rks.py`, F841, from an earlier commit of the fork), and the merge's 1023 tracked files equal node1's
  tested tree by md5.

### What was done
- **PySCF: the switch was there.** The TD gradients' response already took `mf.second_nlcgrids`
  (`KohnShamDFT.set_second_nlcgrids`, the Hessians' CPHF switch: `get_vnlc_resp` -> `_vv10_response_grids`), so
  `mf.set_second_nlcgrids(1)` serves both. New: the tests `test_vv10_second_nlcgrids` (`grad/test/test_tdrks_grad.py`,
  `test_tduks_grad.py`: water and its cation, wB97M-V/6-31G, level 1 against `mf.nlcgrids`, the difference between
  1e-12 and 1e-6), and the numbers below in the docstring of `set_second_nlcgrids`.
- **PySCF: one gradient's VV10 data serve the next** (`hessian/rks.py`, `_vv10_mol_key`). The ground-state VV10 data
  (`_VV10HessData`: the pair sums on a grid, 46 s on caffeine's default VV10 grid) are kept on the grids object and
  compared with the molecule's `_atm`, `_bas` and `_env` before reuse. The derivatives of the nuclear attraction set
  `_env[AS_RINV_ORIG_ATOM]` (slot 17) to each atom in turn and leave it at the last one (upstream's
  `mol.with_rinv_at_nucleus` does not restore it; its comment: required by ECP gradients). So the data of a
  molecule's first TD gradient stopped matching, and its second gradient built them again; from the third on the
  slot stays put. The key now leaves that slot out. Hessians were not affected (their first build comes after their
  nuclear-attraction terms: a Hessian after a fresh SCF, a second Hessian and a TD gradient after both built the data
  once in all). Test `test_vv10_data_kept` (`grad/test/test_tdrks_grad.py`: two TD gradients, one build; it failed
  before). It cost a second TD gradient in one process (another state) one build, and it skewed the first
  comparison here: run in one process, the variants from the third gradient on found the full grid's data built and
  came out too fast by about that build (level 1: 150 s, against 193 s below); the script now clears the data
  before each gradient, and the numbers below are of gradients that each build what they need.
- **GPU4PySCF: `td_grad.cphf_nlcgrids_level`** (`grad/tdrks.py`, `grad/tduks.py`; None, the default: the full grid),
  the name of the Hessians' switch. `_zvector_response_scf` gives the Z-vector's response a copy of the SCF object
  whose `nlcgrids` are `scf.two_level.coarse_grids(mf.nlcgrids, mol, level)`, as the Hessians'
  `_nlc_response_scf` does, made anew for each gradient (a scanner's next geometry gets its own; the Hessians keep
  theirs on the Hessian object). The TD object's `gen_response` runs with its `_scf` swapped for the copy, so the
  solvent models' `gen_response` (which reach `_scf.undo_solvent()` and `_scf.with_solvent`) take it too. Tests:
  `test_cphf_nlcgrids_level` (`grad/tests/test_tdrks_grad.py`, `test_tduks_grad.py`, as the CPU's). The GPU tree
  keeps its ground-state VV10 data per gradient (in lists of `grad_elec` and of the response), so nothing carries
  over between its gradients: level 1 took 225.1 s first in its process and after the reference alike
  (`gpu_order.out`).
- **Tests:** the PySCF TD gradient and Hessian suites, 115 passed, 11 skipped (XCFun, dftd3, dftd4 missing; one
  skipped upstream; `cpu_tests.out`); node1: the TD gradients' VV10, grid-response and `cphf_nlcgrids_level` tests,
  13 passed, and the wB97M-V central-difference tests, 5 passed (`gpu_tests.out`). Lint clean.

### Measured
Caffeine wB97M-V/def2-SVP, TDA (3 states), the gradient of state 1 without `grid_response`; the reference and the
variants from one SCF and TDA in one process, each building its own VV10 data; the largest difference from the
reference over the atoms (Eh/Bohr):

| VV10 grid of the Z-vector's response | laptop, PySCF, 6 threads | node1, GPU4PySCF |
|---|---|---|
| default grids (VV10 grid 294,800 points): the full grid | 477.2 s | 651.3 s |
| level 2 (209,768 points) | 335.9 s, 7.8e-8 | 416.1 s, 7.8e-8 |
| **level 1 (97,000 points)** | **192.6 s, 2.1e-7** | **225.1 s, 2.1e-7** |
| level 0 (21,312 points) | 153.2 s, 2.6e-6 | 169.1 s, 2.6e-6 |
| VV10 grid (50,194) (157,224 points): the full grid | 180.2 s | 264.8 s |
| level 1 | 134.8 s, 3.6e-7 | 175.9 s, 3.6e-7 |
| level 0 | 93.9 s, 3.2e-6 | 119.9 s, 3.2e-6 |
| the cation (UKS), VV10 grid (50,194): the full grid | 247.4 s | 374.4 s |
| level 1 | 194.0 s, 1.4e-7 | 262.1 s, 1.4e-7 |
| level 0 | 144.9 s, 2.6e-6 | 191.9 s, 2.6e-6 |

The two trees give the same differences to the digits shown (their coarse grids are the same; GPU4PySCF pads each to a
multiple of 256 points, of zero weight). The SG-1 grid (102,384 points; first comparison, `cpu_default_first.out`)
moved the gradient by 7.3e-7, 3.5 times as much as level 1 at about its size. Water (`cpu_water.out`, def2-SVP,
default grids): level 1 4.0e-8 (RKS), 1.2e-9 (the cation).
- **Where the time goes** (laptop, default grids): the 22 f_t calls take 330.1 s on the full grid (273,420 points
  kept), 35.6 s on level 1 (91,137 kept; (91/273)^2 of the pairs), 1.9 s on level 0. In the reference the full
  grid's VV10 data (45.8 s) serve the response and the gradient's own VV10 terms; on a coarser grid the gradient
  still needs them, and the response builds its own besides (level 1: 5.0 s). Of level 1's 193 s, 124 s are the
  gradient's terms on the full grids (that build among them) and 68 s the response calls (f_t 36 s; J/K, the
  semilocal response and the coarse grid's data the rest). With the VV10 grid (50,194), level 1 has
  (91/147)^2 = 0.38 of the pairs, so it gains less (180 -> 135 s): the larger the VV10 grid, the more a coarser
  response grid gains. On the GPU the reference builds the full grid's data twice (for `grad_elec`'s terms and in
  the response), and level 1 gains more there (651 -> 225 s; 265 -> 176 s with (50,194)).
- **Against the other errors of the gradient:** the grid response, which the gradients leave out by default, is
  up to 6.4e-5 Eh/Bohr here (the section on it); geomeTRIC's default convergence criteria take a largest gradient
  of 4.5e-4. Level 1's 2-4e-7 is two to three orders below both; level 0's 3e-6 one and two.
- **The semilocal response on a coarser grid** (`mf.second_grids`, upstream's, level 1, set after the TDA so that the
  excitation energies stay; first comparison, `cpu_default_first.out`): 4.0e-6, twenty times the VV10 level 1's, for
  about 7 s (418 s as the sixth gradient, against 425 s for the reference less the 41 s that its build took in that
  run, by the times outside the response calls); with the VV10 one on level 1 too, 4.2e-6. Its kernel (wB97M-V, a
  meta-GGA) wants the finer grid, and its response is cheap; not pursued. Set before the TDA, `second_grids` also
  changes the excitation energies.

### Not done
- **The defaults:** both switches stay off (the full grid), as the Hessians' are; level 1 is the setting to use
  (`mf.set_second_nlcgrids(1)` in PySCF, `td_grad.cphf_nlcgrids_level = 1` in GPU4PySCF). PySCF's switch is on the
  SCF object, so a Hessian and a TD gradient of one SCF share it; GPU4PySCF's are on the Hessian and the gradient
  objects.
- **The GPU reference's second build of the full grid's data** (the response could take `grad_elec`'s list when its
  grid is `mf.nlcgrids`): one pass over the pairs per full-grid gradient, not measured alone; it does not touch the
  coarser grids.
- **A semilocal switch for the Z-vector alone** (the above): not worth it here.

### For upstream
Nothing: the switches and the VV10 data cache are the forks' own (upstream PySCF's TD gradients refuse VV10
functionals, `_contract_xc_kernel`'s `NotImplementedError`; upstream GPU4PySCF has no `cphf_nlcgrids_level`).

## An excited-state example: `examples/wb97mv_tda.py` (laptop), 2026-12-15
The user: "Could you create an example file for doing a single point excited state calculation, along with an excited
state geometry optimization?" A CPU example in the manner of `examples/wb97mv_ts.py`, with the settings of the TD work
of 2026-12-13/15. Laptop runs at 6 threads, one at a time.
- **Tree:** PySCF `perf` at `5106cbbe9` (tag `perf-2026-12-15`), unchanged. geomeTRIC 1.1.1 with networkx 3.6.1 and
  six, copied from the uv cache into a scratch directory on `PYTHONPATH`, as for the earlier geomeTRIC runs (it is
  not in the venv, and `cpu_setup.sh` does not install it). The runs: the user's environment (`scripts/pyscf-env.sh`)
  with `OMP_NUM_THREADS=6` and `PYSCF_MAX_MEMORY=8000`, under `guard.sh` (16 GB).
- **Data:** `bench/results/tda-example/` (its README lists the files).

### What the example does
1. **The single point:** wB97M-V/def2-TZVPD with the grids of the other examples ((99,590), VV10 (50,194)) and the
   two-level SCF; `NSTATES = 5` TDA states (`TDA = False`: full TDDFT) from `td.two_level`'s guess, their orbital
   transitions in the output (`td.analyze()`) and their energies, wavelengths and oscillator strengths on the screen;
   the gradient of `STATE` with `grid_response = True` and the Z-vector's VV10 response on level 1
   (`mf.set_second_nlcgrids(1)`). Unrestricted orbitals and UKS TDA when `mol.spin` is set.
2. **The optimization:** PySCF's TD gradient scanner (`tdg.as_scanner(state=STATE)`, put at the start with
   `g_scanner.reset(mol_start)`, so that its first SCF starts from the single point's density) and geomeTRIC's default
   thresholds, from the geometry above displaced at random by up to `START_DISPLACEMENT = 0.05` A in each coordinate
   (`numpy.random.default_rng(1)`: the same displacement in every run). At the end, from the scanner's TDA at the last
   geometry (the returned `mol_min`): the excitation energies there, the vertical emission energy and its oscillator
   strength, absorption minus emission, and the state's energy there minus the ground state's at the geometry above
   (the adiabatic excitation energy when both are minima; no zero-point energies). It warns when another state lies
   within 0.1 eV of `STATE` at either end, and says so when the optimization did not converge.
3. **Formaldehyde as the molecule,** at its ground-state minimum at this level (geomeTRIC with tight thresholds, 5
   steps, 7.7 s; `s0_and_td_checks.out`): r(CO) 1.1981 A, r(CH) 1.1048 A, HCH 116.40 deg.

### Measured (formaldehyde, def2-TZVPD, 95 functions, 6 threads)
- **The settings, at the ground-state minimum** (`s0_and_td_checks.out`): the TDA of 5 singlets 1.0-1.4 s, the S1
  gradient with `grid_response` 6-7 s; 3.99685, 6.80747, 8.01075, 8.02598, 8.27135 eV, f 0, 0.0156, 0.0726, 0.0657, 0
  (S1, n -> pi*, symmetry-forbidden). Against the TDA at `conv_tol` 1e-8 from the plain guess the S1 gradient moved by
  4.0e-8 Eh/Bohr at the default `conv_tol` (1e-5), by 8.3e-8 with the Z-vector's VV10 response on level 1 as well,
  and by 8.0e-7 with `td.two_level`'s guess as well (the energies within 2.2e-9 eV): all far below geomeTRIC's 4.5e-4.
- **The optimizations of S1:**

  | run | steps | time | emission at the end, f | adiabatic | CO out of the HCH plane | r(CO) |
  |---|---|---|---|---|---|---|
  | the example (TDA; `example.out`) | 12 | 132 s | 3.3077 eV, 0.0005 | 3.7687 eV | 25.4 deg | 1.2798 A |
  | from the planar geometry (`planar.out`) | 7 | 78 s | 3.5250 eV, 0.0000 | 3.7793 eV | 0 | 1.2820 A |
  | full TDDFT (`TDA = False`; `rpa.out`) | 14 | 186 s | 3.2160 eV, 0.0004 | 3.7275 eV | 28.1 deg | 1.2793 A |

  The vertical absorption is 3.9969 eV (TDA) and 3.9618 eV (full TDDFT). From the planar geometry the optimization
  ends at the planar stationary point, the top of S1's inversion barrier: 3.90e-4 Eh (0.0106 eV, 86 cm^-1) above the
  pyramidal minimum, but with an emission energy 0.22 eV higher and symmetry-forbidden. Peak RSS (guard.sh) 2 GB for
  the TDA runs, 4 GB for full TDDFT. Full TDDFT took one step that overshot (its energy up 0.013 Eh, S1 at 2.41 eV),
  which geomeTRIC rejected and recovered from.
- **UKS** (`uks.out`: the cation, `charge=1`, `spin=1`, the optimization cut at 4 steps to run the code): 99 s, the
  excitation energies, gradient, optimization steps and closing lines as for RKS (D1 3.7056 -> 2.7928 eV in 4 steps,
  not converged, as asked). A run cut at 2 steps checked the closing lines of an optimization that did not converge
  (`uks_unconverged.out`).

### Found on the way
- **PySCF's TD gradients refuse PCM and SMD** (`TDSCFWithSolvent.nuc_grad_method`: `NotImplementedError('PCM-TDDFT
  Gradients')`; ddCOSMO has TD gradients) **and density fitting or RIJCOSX** (`tdrhf.Gradients.__init__`: 'Nuclear
  Gradients for DF-TDDFT'). The example runs in the gas phase with exact J and K; its docstring says how to solvate
  the vertical excitations alone (`mf.SMD()`, non-equilibrium, the audit's case). `mf.two_level` and `td.two_level`
  are unaffected: their cheap models only steer, and the gradients are of the exact model.
- **The TD scanner follows the state by its number** (upstream's `# TODO: Check root flip` in `grad/tdrhf.py`), and
  its TDA starts each geometry from the plain guess (or `td.two_level`'s), not from the previous geometry's vectors.
- **`ulimit -v` and the TD gradient:** the first run of the checks, under an 18 GB address-space cap, stopped in the
  gradient's J/K (`malloc(399329120) failed in CVHFallocate_JKArray`) at about 1 GB resident: PySCF's direct J/K
  reserves 3.2 GB of address space per thread (400e6 doubles split among its J/K arrays, `nr_direct.c`), as noted in
  the section on test memory. The runs above used `guard.sh` instead.

### Not done
- **A GPU version.** GPU4PySCF has TD gradients with PCM in equilibrium solvation (`solvent/tdscf/pcm.py`, with its
  tests; not run here with wB97M-V), which PySCF lacks; its switch for the Z-vector's VV10 grid is
  `td_grad.cphf_nlcgrids_level = 1`.
- **Following the state by the overlap of its transition density between steps,** or starting each step's TDA from the
  previous vectors (the scanner's TDA of formaldehyde takes 1-1.4 s here; caffeine's 20 min).

## Next iterations (by measured remaining cost, after It9)
The swarm review above re-ranks these after It13. Its proposed order is the current plan, and the items below are
background.

1. **Integral evaluation is still most of J/K**, even after It8's 1.2-1.3x.
   - Where it is: direct SCF on large molecules, gradients and Hessians.
   - In qcint (see It8):
     - the per-quartet fixed cost (~80 ns), which dominates quartets with few primitive combinations;
     - the scalar Rys roots for 2-3 roots (~10%; evaluating only the x intervals present in a batch might halve them);
     - batching across quartets of one class, a deep change.
   - Gradients: the s2kl loop evaluates 4 `int2e_ip1` quartets per s8 orbit, where 3 would do with translational
     invariance (-25%). That needs a driver that contracts the gradient inside the integral loop.
   - SMT for the direct J/K only (13% in It3) is a configuration choice.
   - Direct SCF (It9): semi-direct removes most of it where the Schwarz-significant quartets fit. What remains:
     - the batched kernels' per-quartet overhead, now the cost of each cycle that reads the cache (kernels
       specialized by block shape);
     - for TZVP-sized molecules, the quartets that do not fit (98 GB for the TZVP alkane).
2. **Remaining XC costs.**
   - The XC response is now the largest part of the caffeine TDA (26 of 35 s).
   - Screened-path `nr_rks`: the zero fill is gone (It10 A), and AO evaluation is fused into the gather kernels
     (It11).
     - What is left of the XC time is the GEMMs and the gather/scatter of dm and XC-matrix blocks.
   - Gradient and Hessian XC terms: done in It12. The RKS CPHF f_xc response from the factors: done in It13.
   - The same factoring for TDA/TDDFT: P = C_vir and Q = C_occ in `rks_fxc_mo`, with nset the number of
     states. The XC response is 26 of the 35 s of the caffeine TDA.
     - For UKS CPHF (`_gen_uhf_response`, `hessian.uhf.gen_vind`), use one A, B, Q per spin.
     - Other `gen_response(hermi=1)` users with orbital-shaped dms (polarizabilities, the TDDFT gradient's
       Z-vector) could call `vind_mo` too.
   - The fused dm path still allocates and sums nthreads·nset private [nao,nao] matrices per grid block (about
     6 s of the alkane's 44 s for 186 dms after It13 A). Accumulating across blocks, or splitting the work by
     AO rows, would remove that.
   - The gradient XC temporaries in `_make_dR_dao_w`.
3. **Extend It5b batching** to `nr_uks_fxc` (UKS TDDFT/CPHF) and the meta-GGA τ term.
4. **Hessian `_get_vxc_deriv1`** (h1ao for the CPHF right-hand side): batch it like It5b.
5. **AO evaluation on the dense path** (`eval_gto`, 5–10%). It is bound by writing the block, not by computing it
   (AO-cache test). Caching AO values helps only after fusion; then cache the radial factors, not the AO values.
6. **Upstream:**
   - The 15 `perf` commits are PR candidates: six from It4/It5, four from It6, five from It7. All of It7's have unit tests.
   - The two qcint `perf` commits (It8) are candidates for sunqm/qcint.
   - Report the LibXC 7.1.2 r2SCAN kxc regression to LibXC.
   - Possible PySCF issues:
     - Direct SCF's incremental J/K drift on large molecules.
     - A TD `conv_tol` below the `lindep` floor silently runs to `max_cycle`.
     - `CVHFnrs8_vj_prescreen_block` tests `q_kl > 4*cutoff/rho`, 16× stricter than its per-quartet J test.
7. **Hardware:**
   - The firmware 2 GHz clamp and boost toggling decide benchmark reliability.
   - Faster code runs at higher average boost clocks, which skews wall-time ratios (It7).
