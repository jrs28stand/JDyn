# Methods audit: which algorithm JDyn runs where Dynare 7.2 chooses one

Audit of `origin/main` at 073d4be **plus the two finished rounds that merge today**, `origin/r6` (Octave `fsolve.m` port, glibc
`sin`/`cos`/`tan` in the interpreter, Dynare's error table, Octave-mode smoother) and `origin/r2` (Dynare's Fortran MEX files in
`libjdyn_mex.so`, `k_order_welfare`, stochastic extended path, order-3 simulation through `k_order_simul`). The three were read as one
tree (a scratch local merge; `estimation.jl` and `optimal_policy.jl` have one small textual conflict each, not in the code paths
audited here). Each row says which branch its behaviour comes from where that is r6 or r2. `wip/r3` (particle filters) is in
progress: its rows say so. 15 December 2026, branch `methods-audit`. **Audit only: no behaviour was changed.** *Update, 15 December, branch `m3`: the rows whose behaviour code was changed by round m3 are marked "(m3 ...)" in the code column; decisions are in `claude/jdyn-methods-audit-decisions-15dec.md`.*

**Rule (Jacob, 14-15 Dec).** At every place where Dynare 7.2 picks a numerical method (an option value, or an Octave routine it calls),
JDyn must (1) run Dynare's method (EXACT), (2) run the same algorithm in another implementation, approved case by case and warned once
per run (EQUIVALENT), or (3) stop with a clear error (REFUSED). Jacob (15 Dec): use existing Julia methods where they implement the
same algorithm and are numerically equivalent; bit-exactness alone is no reason to port a large method. A passing acceptance test is
not taken as evidence of the method.

**How each row is known** (Evidence column): **code** = the code path was read (file and function named); **probe** = a script in
`tools/methods_audit/` was run (plain Julia, no JDyn loaded; see the end of this file); **test** = a named JDyn test checks the method
itself; **TO PROBE (Pn)** = needs a JDyn run, listed in "Rows to probe" for the main session. No JDyn process, test or acceptance run
was started for this audit (machine-sharing rule).

**Current behaviour codes**

| Code | Meaning |
|---|---|
| EXACT | Dynare's method: a port of its .m code, Dynare's own C++/Fortran compiled unchanged, or the same Octave/LAPACK routine. Last-bit differences from BLAS kernels are ignored. |
| EQUIV-W | The same algorithm in another implementation, warned once per run. |
| EQUIV-U | The same algorithm (class) in another implementation, without a warning. |
| SUBST | A different algorithm runs (JDyn's own, a different Dynare routine, or a different formula). "(warned)" when a message says so. |
| IGNORED | The option is accepted and has no effect. |
| REFUSED | JDyn stops with an error naming the option/value or the function. |
| UNREACHED | JDyn never gets there. |
| R3 | Particle-filter work in progress on `wip/r3`; not judged. |
| NOT-EXAMINED | Listed for completeness; the code path was not read in this audit. |

**Target**: 1, 2 or 3 as in the rule. "2: <package>" names the Julia package/function proposed. "1 (S/M/L)" gives the size of a
port: S under a day, M one to three days, L more. "accepted" = a default-path equivalent under JDyn's two-mode policy (Octave-exact
operations behind `JDYN_OCTAVE_EXACT`; Jacob, 2 and 8 Dec), for which a decision on documentation is asked (D23).

The checklist is pydyn's `docs/METHODS_AUDIT.md` (143 rows, from `default_option_values.m` and the dispatchers), extended with JDyn's
own paths: the MATLAB interpreter's built-ins (`JDynCore/src/matlab/`), the compiled model residuals, block/bytecode solvers, OccBin,
the OBC methods, the k-order and MEX libraries and the Octave optimiser ports.

## Summary

### Counts (rows 1-179; a row with two states counts under its first; recomputed by round o1, 15 December, from the Current column of the rows)

| Current | Rows | Which |
|---|---|---|
| EXACT | 102 | rows of 1-179 not listed below |
| FIXED (m1) | 21 | 1, 2, 4, 6, 7, 8, 11, 12, 15, 26, 38, 39, 40, 42, 46, 58, 62, 67, 98, 167, 176 |
| EQUIV-U | 12 | 34, 63, 66, 69, 82, 88, 97, 102, 149, 155, 164, 165 |
| EQUIV-W | 7 | 36, 52, 89, 95, 125, 137, 144 |
| SUBST | 4 | 70, 72, 134, 157 |
| REFUSED | 25 | 16, 18, 19, 20, 27, 29, 48, 55, 59, 64, 71, 103, 107, 117, 120, 124, 127, 129, 133, 142, 145, 168, 169, 170, 179 |
| IGNORED | 0 | none found (see "Notes on IGNORED") |
| UNREACHED | 0 | |
| R3 (particle filters, round r3) | 5 | 138, 139, 140, 141, 143 |
| NOT-EXAMINED | 3 | 90, 93, 135 |
| **Total** | **179** | |

Rows 180-192 (JDyn's own ports, libraries and extensions) are a separate table: 8 run Dynare's or Octave's method (180-186, 191),
5 are documented extensions (187-190, 192). `python3 tools/methods_audit/count_rows.py` recomputes the counts from this file (it
also counts rows 180-192, so its EXACT total is 110).

Second states that are also mismatches: 22 (EQUIV-U: per-period PF restarts draw from Julia's stream), 47 (SUBST: the singular-matrix
fallback), 158 (EQUIV-U on the default path), 174 (EQUIV-U for a non-symmetric `chol` input), 165 (REFUSED for singular and
non-square systems), 43 and 121 and 67 (REFUSED parts).

*Rows 193-194 (round eis, 16 Dec) are not in the counts above: 193 EQUIV-W, 194 EXACT.*

### Mismatch list (every SUBST, EQUIV-U and IGNORED row)

SUBST (a different method runs). "(warned)" where JDyn says so.

1. **`steady` with `solve_algo` 0, 1, 3, 5, 6, 7, 8, 11, 12 (rows 1, 2, 4, 6, 7, 8, 11, 12), warned only as "steady_state does not act
   on ... solve_algo"**: `steady._solve_static` resets the value to 4 and adds a Newton polish and an NLsolve trust-region fallback,
   also under `dynare()`. JDyn already has 0 (r6's `fsolve_octave`), 1/12 (`_dynare_solve1`) and 3 (`csolve`).
2. **`model(block)` steady with `solve_algo=3` (row 15)**: accepted, then `_dynare_solve` has no 3 branch: trust region. Silent.
3. **Ramsey steady state with `solve_algo` 10/11 (row 26)**: reset to 4 on a claim about Dynare that needs a probe (P6).
4. **`stack_solve_algo` 4, 5 without block/bytecode, 7 without lmmcp, 8-10 (rows 38, 39, 40, 42), warned**: stacked Newton with
   sparse LU. Dynare: an error for 4/5, `solve_stacked_problem.m` (dynare_solve on the stacked system) for 7, ParU/PARDISO for 8-10.
5. **Purely backward/forward/static perfect foresight with `solve_algo` 0, 3, 5, 6, 7, 8 (row 46)**: silently 4; a warning claims
   JDyn "does not act on" `solve_algo` when it is given in the statement, although 1, 2, 4, 9, 12-14 are used.
6. **`extended_path` with `ep.stack_solve_algo=7` and `ep.solve_algo` outside 9/10/11, or `ep.stack_solve_algo` 4, 5, 8-10 (rows 58,
   62)**: the perfect-foresight stacked Newton.
7. **`aim_solver` (row 70, warned)**: QZ with AIM's `eigval`; **with order >= 2 or k_order_solver (row 72)** Dynare stops, JDyn runs.
8. **csminwel `NumgradAlgorithm` 5, 13, 15 (row 113)**: central differences (numgrad3), silently.
9. **analytic_derivation with a parameter-changing steady-state file (row 120)**: no `analytic_derivation_mode=-2` switch (P8).
10. **Unseeded gamma/beta/inverse-gamma/Weibull prior draws (rows 125, 134 warned, 144)**: inverse CDF in samplers, SMC and
    `prior_function`; JDyn's Marsaglia-Tsang on its own stream in the `prior` command.
11. **Complex intermediate values in model code (row 157)**: NaN residuals instead of Octave's complex arithmetic (r6's lsFar2 case).
12. **Interpreter `norminv` (row 162)**: `sqrt(2)*erfinv(2p-1)`, 4.4e-7 relative error at p = 1e-12 (probe); `_o_norminv` exists.
13. **`fzero` (row 171)**: JDyn's bracket search and Brent's method, not Octave's fzero.m.
14. **PAC `nls` with `fmincon`/`fminsearch`/`lsqnonlin` (row 176, warned)**: JDyn's projected Levenberg-Marquardt.

EQUIV-U (the same algorithm class, unwarned):

15. Order 2 without `k_order_solver` (row 66): Dynare's k-order C++ library instead of `dyn_second_order_solver.m` + `gensylv`;
    order 2 after a reduction (row 69): a dense Kronecker LU in place of `gensylv`.
16. Order-3 unpruned simulation of a rule without folded tensors (row 82): JDyn's formula instead of `k_order_simul` (P7).
17. Filtered theoretical moments (row 88): JDyn's FFT, not FFTW. `sample_hp_filter` (row 89): dense LU, not Octave's banded Cholesky.
18. Robust linear solve (row 47): JDyn's own BiCGStab/GMRES loops for Octave's bicgstab.m/gmres.m; its singular fallback is a SUBST.
19. Gauss-Hermite nodes (row 137): MRRR eigen-solver, not dsyev.
20. Default-path equivalents under the two-mode policy (rows 34, 63, 97, 102, 149, and 158 second state): Julia's UMFPACK settings,
    OpenBLAS LAPACK, declaration-order smoother, SpecialFunctions' erfcinv, Julia's random generator.
21. Interpreter and compiled-code numerics (rows 151, 155, 156, 159-161, 163-166): Julia's/SpecialFunctions' elementary functions
    instead of glibc's (1-4 ulp, probe), Julia's `sin`/`cos`/`tan` in compiled residuals (glibc only in the interpreter since r6),
    compiled `normpdf` in another operation order, `nthroot` without Octave's correction, pairwise column sums (probe), the
    `quantile` interpolation formula (also row 148), `\`/`/` always by LU.

IGNORED: none found.

### Decisions for Jacob

One line each, with a recommendation ("port" = category 1, "approve" = category 2).

1. **dynare_solve dispatch everywhere** (rows 1-12, 15, 16, 18, 26-29, 46): wire 0 (fsolve port), 1/12 (solve1), 3 (csolve); Dynare's errors for 5/11; port `newton_solve.m` for 6; approve 7/8 with `iter_solvers` as for pydyn. **Recommend: yes (S each); it also fixes the silent block `solve_algo=3`.**
2. **`stack_solve_algo`** (rows 38-42): port `solve_stacked_problem.m` for 7 (the sparse trust region of extended_path.jl exists); Dynare's "Invalid value" for 4/5; refuse 8-10 (pydyn's decision); the same for `ep.stack_solve_algo` (rows 58, 62). **Recommend: yes (S-M).**
3. **`aim_solver`** (rows 70, 72): port AIM (pydyn has; no Julia package implements AIM) or approve QZ as category 2 with the warning it already has; Dynare's errors at order >= 2 / k_order_solver now. **Recommend: errors now (S), port AIM from pydyn (M).**
4. **Order-2 default** (rows 66, 69): Dynare's `dyn_second_order_solver.m` path (ported in reduction.jl) as default with `gensylv` from the k-order library's `sylv` code; k-order library as an option (pydyn's 1 Dec decision). **Recommend: yes (S-M).**
5. **Elementary functions** (rows 151, 155, 156, 159-161, 163): glibc via `ccall` (as exp/log/pow and r6's sin/cos/tan) in the interpreter, compiled residuals and steady_state_model module; Julia's versions are equivalent to 1-4 ulp but nothing needs porting. **Recommend: glibc (S).**
6. **Interpreter `norminv`** (row 162): use `_o_norminv`. **Recommend: yes (S): not numerically equivalent in the tail.**
7. **Sequential sums and Octave's quantile formula** (rows 164, 166, 148). **Recommend: yes (S).**
8. **`fzero`** (row 171): port Octave's fzero.m (pydyn has) or approve Roots.jl `A42()` (ACM 748, the same core, but Octave's bracket search from a scalar start and its stopping test differ: not equivalent). **Recommend: port (S-M).**
9. **mode_compute=6, TaRB block optimisers other than 4, osr `opt_algo` 2/101** (rows 115, 123, 121): port gmhmaxlik, extract the optimiser dispatch for TaRB (pydyn has both), wire osr 2/101. **Recommend: yes.**
10. **csminwel `NumgradAlgorithm` 5/13/15** (row 113): port numgrad5/numgrad3_/numgrad5_. **Recommend: port (S).**
11. **`lik_init` 4/5** (row 95): port (SB02OD through libslicot as JDyn does SB03OD; pydyn ported) or approve MatrixEquations.jl `ared` (generalised-Schur method of the same class; not last-digit equivalent near ill-conditioning). **Recommend: port (M).**
12. **Unseeded gamma/beta/Weibull draws** (rows 125, 129, 134, 144): Distributions.jl samplers (Marsaglia-Tsang, Octave's randg algorithm) with a once-per-run warning, replacing the inverse CDF, as decided for pydyn. **Recommend: yes (S).**
13. **Robust/singular sparse solves** (row 47): send the singular case to the ported Octave dispatch/dmsolve (`octave_sparse.jl`) and approve the Krylov steps (Krylov.jl or JDyn's loops, unpreconditioned, tol 1e-6, Octave's iteration caps) as category 2 with a warning. **Recommend: 1 + 2 as stated.**
14. **`stack_solve_algo` 2/3 preconditioner** (row 36): the approval covered GMRES/BiCGStab; `incomplete_lu` ilutp/crout is a UMFPACK LU with small entries dropped (no Julia ilutp; IncompleteLU.jl is Crout ILU like Octave's `'crout'`). **Recommend: keep, name it in the existing warning.**
15. **Bytecode with `solve_algo` 7/8 or `stack_solve_algo` 2/3** (rows 19, 43): refused; could route the MEX's MATLAB callbacks to `iter_solvers`. **Recommend: leave refused.**
16. **Interpreter `\` and `/`** (row 165): Octave's dense dispatch (triangular, Cholesky, LU; `gelsd` for singular and non-square), code for which exists in octave_la/reflapack. **Recommend: yes (S).**
17. **`fminsearch`/`fminunc`/`fmincon` from MATLAB code and PAC `nls`** (rows 167, 176): wire the existing ports; refuse `lsqnonlin`. **Recommend: yes (S).**
18. **FFT of the filtered theoretical moments** (row 88): approve JDyn's FFT (same DFT, last digits) or add FFTW.jl. **Recommend: approve as 2, documented.**
19. **`sample_hp_filter`** (row 89): `LAPACK.pbtrf!`/`pbtrs!`, the solver Octave's sparse dispatch picks. **Recommend: yes (S).**
20. **Order-3 unpruned simulation without folded tensors** (row 82): after P7, build the tensors or refuse. **Recommend: probe, then refuse.**
21. **Gauss-Hermite nodes** (row 137): approve MRRR as 2, or call the reference dsyev port. **Recommend: approve as 2.**
22. **`optim('UseParallel', true)` outside fmincon** (row 122): refused; under Octave Dynare's fminunc/fminsearch/csminwel do not read it. **Recommend: accept as a documented no-op.**
23. **Default-path equivalents** (rows 34, 63, 97, 102, 149, 158): document, no runtime warning, as decided for pydyn. **Recommend: confirm.**
24. **Estimation options refused although Dynare acts on them** (rows 67, 98; option table): `qz_zero_threshold`, `use_univariate_smoother_if_singularity_is_detected`, `solve_algo`, `aim_solver`. **Recommend: honour after D1/D3 (S).**
25. **Octave optimiser/solver ports** (rows 180-183): keep `fsolve_octave` (r6), `fmincon_octave`, `fminunc_octave`, `fminsearch_octave`: no Julia package runs the same algorithms (NLsolve.jl, MINPACK.jl, Optim.jl, NLopt, Ipopt differ in steps, updates and stopping rules). **Recommend: keep.**
26. **analytic_derivation with a parameter-changing steady-state file** (row 120): after P8, refuse now and port Dynare's mode -2 later (pydyn has). **Recommend: refuse now.**
27. **PF `solve_algo` warning** (row 46): fix the misleading "does not act on" message with D1. **Recommend: yes.**
28. **Complex intermediate values** (row 157): a clear error naming the expression, or complex arithmetic in compiled code (large). **Recommend: clear error now.**
29. **Ramsey steady state with `solve_algo` 10/11** (row 26): keep JDyn's reset to 4 only if P6 shows Dynare does the same. **Recommend: probe.**

### Rows to probe (need a JDyn run; for the main session)

| Id | Rows | What to run | What decides it |
|---|---|---|---|
| P1 | 70, 72 | `stoch_simul(order=1, aim_solver)` and `(order=2, aim_solver)` on a small model under `dynare()` | whether first_order's "always uses its QZ-based solver" warning fires; order 2 should stop with Dynare's error |
| P2 | 1-12 | `steady(solve_algo=k)` for k = 0, 1, 3, 5, 6, 7, 8, 11, 12 with the `_pftrace` trace on | the warning text; that dynare_solve ran with algo 4 and the polish |
| P3 | 15 | `model(block)` + `steady(solve_algo=3)` | trust region runs, no message |
| P4 | 46 | purely backward model, `perfect_foresight_solver` after `options_.solve_algo = 0` (and 3, 6) | dynare_solve runs algo 4, no message |
| P5 | 58, 62 | `extended_path` with `options_.ep.solve_algo = 4`; `options_.ep.stack_solve_algo = 4` | which solver; any warning |
| P6 | 26 | Ramsey steady state with `options_.solve_algo = 10`, against Octave | whether Dynare uses 4 there |
| P7 | 82 | the callers of `simulate(...; order=3)` with Dict rules (forecast.jl `_dr_dict`, MATLAB-callable simult), one run | whether a rule without `g_3` reaches the Julia formula |
| P8 | 120 | estimation with `analytic_derivation` and a steady-state file that changes a parameter, against Octave | score and Hessian against Dynare's mode -2 |
| P9 | 113 | `estimation(mode_compute=4, optim=('NumgradAlgorithm',5))` | central differences run, no message |
| P10 | 22 | purely backward PF from a non-finite guess | random restarts draw from `Random.default_rng()`, not the run's stream |

---

## 1. Steady state and `dynare_solve` (`solve_algo`)

Dynare: `matlab/optimization/dynare_solve.m` (values `[0:4, 6:14]`), called by `evaluate_steady_state.m`, `sim1_purely_*.m`,
`dyn_ramsey_static.m`, `solve_stacked_problem.m`. JDyn: `steady.steady_state` -> `_steady_state` -> `_solve_static` (no block, no
bytecode), `time_recursive._block_steady` (block), `bytecode._bytecode_steady` (bytecode); `_dynare_solve` (steady.jl) implements 1, 2,
4, 9, 12, 13, 14; `_solve_static` sends only 2, 9, 13, 14 (and 4 under `dynare()`, `asis`) there and resets every other value to 4,
with the non-`asis` polish and NLsolve fallback (steady.jl, `algo in (2, 4, 9, 13, 14) || (algo = 4)`). `steady_state` warns
"steady_state does not act on these steady options: solve_algo" for values outside (2, 4, 9, 10, 13, 14). Unchanged by r6 except
the failure code (info 20/22).

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 1 | `solve_algo=0`: Octave `fsolve` (trust-region dogleg) with `options4fsolve`, `fsolve_options` | `steady._solve_static`: algo reset to 4, then Newton polish (3 steps) and `NLsolve.nlsolve(:trust_region)` fallback; warned "does not act on ... solve_algo" **[FIXED m1: m1: dispatched to the Octave fsolve port (`fsolve_octave`, options4fsolve, `fsolve_options` AutoScaling); reset-to-4, polish and NLsolve fallback removed for the dynare driver]** | FIXED (m1) | 1: `matlab/fsolve_octave.jl` (r6) behind `_dynare_solve(algo=0)` (S) | code (steady.jl `_solve_static`, `steady_state` honoured set); TO PROBE P2 |
| 2 | `solve_algo=1`: `solve1.m` on the whole system | as row 1 (algo 4) although `_dynare_solve` has the 1/12 branch (`steady_algos._dynare_solve1`) **[FIXED m1: m1: 1 and 12 run `_dynare_solve1` (sparse Jacobians stay sparse)]** | FIXED (m1) | 1: send 1 to `_dynare_solve` (S) | code; P2 |
| 3 | `solve_algo=2`: dmperm blocks + `solve1.m` | `_dynare_solve(algo=2)` with `dmperm.jl` (CSparse port) and `_dynare_solve1` | EXACT | 1 | code; `steady_algos.jl` header |
| 4 | `solve_algo=3`: `csolve.m` | as row 1 (algo 4); a `csolve.m` port exists (`occbin_filter.csolve`) **[FIXED m1: m1: runs the `csolve` port (sparse gradient kept sparse)]** | FIXED (m1) | 1: wire `csolve` (S) | code; P2 |
| 5 | `solve_algo=4` (default): dmperm + `trust_region.m`, then the whole system | under `dynare()`: `_dynare_solve(algo=4)` as is (`asis`); plain Model API: + polish + NLsolve fallback (extension, row 189) | EXACT | 1 | code |
| 6 | `solve_algo=5` without bytecode: Dynare's error | reset to 4 (row 1) **[FIXED m1: m1: Dynare's DYNARE_SOLVE error (`DynareSolveError`); STEADY error with block and no bytecode]** | FIXED (m1) | 3: Dynare's message (S) | code; P2 |
| 7 | `solve_algo=6`: `newton_solve.m` (Newton, sparse LU) | reset to 4 **[FIXED m1: m1: `newton_solve.m` ported (`_dynare_newton_solve`)]** | FIXED (m1) | 1: port newton_solve.m (S; Julia's sparse `lu` is UMFPACK, as Octave's) | code; P2 |
| 8 | `solve_algo=7`/`8`: `newton_solve.m` with GMRES/BiCGStab and `ilu` | reset to 4 **[FIXED m1: m1: GMRES/BiCGStab equivalents of `iter_solvers` with once-per-run warning (category 2); dense numerical Jacobian gives Dynare's ilu error]** | FIXED (m1) | 2: newton_solve.m with `iter_solvers` (or Krylov.jl `gmres`/`bicgstab`), as stack_solve_algo 2/3 (pydyn: approved) | code; P2 |
| 9 | `solve_algo=9`: `trust_region.m` on the whole system | `_dynare_solve(algo=9)` -> `_dynare_trust_region` | EXACT | 1 | code |
| 10 | `solve_algo=10`: `lmmcp` with the complementarity bounds | `_solve_static`: `lmmcp` port on `complementarity_conditions(m)`; residual check skips bound equations | EXACT | 1 | code |
| 11 | `solve_algo=11`: PATH (`mcppath`) | reset to 4 **[FIXED m1: m1: STEADY error under Octave / PATH error, as Octave]** | FIXED (m1) | 3: refuse naming PATH (S) | code (PF path refuses 11 already: perfect_foresight.jl) |
| 12 | `solve_algo=12`: `solve1.m` on the whole system | reset to 4 although `_dynare_solve` has it **[FIXED m1: m1: 12 runs `_dynare_solve1`]** | FIXED (m1) | 1: wire (S) | code; P2 |
| 13 | `solve_algo=13`/`14`: `block_trust_region` MEX (Fortran), with/without dmperm | `steady_algos._block_trust_region` / `_trust_region_f08!` (port of trust_region.f08) | EXACT | 1 | code |
| 14 | `model(block)` steady, `solve_algo` 1, 2, 4, 9, 12, 13, 14 | `time_recursive._block_steady`: block functions + `_dynare_solve` per block | EXACT | 1 | code |
| 15 | `model(block)` steady, `solve_algo=3` | accepted by `_block_steady`, then `_dynare_solve` has no 3 branch: trust region (4) **[FIXED m1: m1: block steady with solve_algo=3 runs csolve (Octave reference test/ref_m1/b3.mod); 6-8 stay refused (solve_one_boundary not ported)]** | FIXED (m1) | 1: csolve per block (S) | code (time_recursive.jl l.106, steady.jl `_dynare_solve`); P3 |
| 16 | `model(block)` steady, `solve_algo` 0, 5, 6, 7, 8, 10, 11 | `Unsupported("solve_algo=... on a model(block) without the bytecode option")` | REFUSED | 1 for 0/6, 2 for 7/8, 3 for 5/11 (Dynare's errors); 10 as Dynare | code |
| 17 | `model(bytecode)` steady, `solve_algo` 5/6 (inside the MEX) and 1, 2, 4, 9, 12, 13, 14 (dynare_solve on the MEX residuals) | `bytecode._bytecode_steady`: Dynare's MEX compiled unchanged; `_dynare_solve` on `bytecode_static_evaluate` | EXACT | 1 | code |
| 18 | `model(bytecode)` steady, `solve_algo` 0, 3, 10 | `BytecodeError("... not ported ...")` | REFUSED | 1 (wire fsolve/csolve/lmmcp, S) | code |
| 19 | `model(bytecode)` steady, `solve_algo` 7/8 (MEX calls MATLAB's `ilu`, `gmres`, `bicgstab`) | `bytecode_refuse_unsupported` | REFUSED | 3 (or 2 via callbacks: D15) | code |
| 20 | `fsolve_options` (steady, check) | refused unless only Display/AutoScaling/Diagnostics/FunValCheck/OutputFcn/PlotFcns (`option_policy._fsolve_options_harmless`); never applied, since 0 is not dispatched | REFUSED | 1 with row 1 (S) | code (option_policy.jl). Note: `OutputFcn` counted harmless here, refused by `fsolve_octave` |
| 21 | `solve_tolf`, `solve_tolx`, `steady.maxit`, `trust_region_initial_step_bound_factor` | honoured for 2, 4, 9, 10, 13, 14 | EXACT | 1 | code |
| 22 | `solve_randomize_initial_guess` (non-finite guess: random restarts) | `_dynare_solve` with `dynare_rng(m)` (Octave stream in Octave mode); `_pf_solve_period` passes no rng (Julia's default stream) | EXACT / EQUIV-U (PF per-period) | 1: pass `dynare_rng` (S) | code; P10 |
| 23 | `steady(homotopy_mode=1/2/3, homotopy_steps)` | `homotopy.jl`; inner solves as rows 1-13 | EXACT | 1 | code (header) |
| 24 | `steady_state_model`; `<fname>_steadystate.m` | preprocessor's Julia text in a bare module (`model.steady_state_module`); `.m` files by the interpreter (rows 151-179) | EXACT | 1 | code |
| 25 | Ramsey steady state (`dyn_ramsey_static.m`): `dynare_solve` with numerical Jacobian, `solve_algo` 4/9; `csolve` with one instrument and a steady-state file | `optimal_policy.ramsey_steady_state`, `_ramsey_dynare_solve` (4 with `_numjac`, 9), `csolve` | EXACT | 1 | code |
| 26 | Ramsey steady state with `solve_algo` 10/11 | reset to 4 ("Dynare computes the Ramsey steady state before the file sets them") **[FIXED m1: m1: Ramsey steady state calls dynare_solve with solve_algo; Octave probe: 0 1 3 4 6 9 solve, 10 'lb' error, 11 STEADY error, 5 DYNARE_SOLVE error, 7/8 ilu error]** | FIXED (m1) | 1 if Dynare uses 10/11 there, else EXACT | code (optimal_policy.jl `_ramsey_dynare_solve`); TO PROBE P6 |
| 27 | Ramsey steady state with `solve_algo` 0, 1, 2, 3, 6, 7, 8, 12, 13, 14 | `ModelError("only solve_algo 4 and 9 are implemented for the Ramsey problem")` | REFUSED | 1 (wire, S); 2 for 7/8 | code |
| 28 | backward models (`simul_backward_nonlinear_model`, `static_simulate`, inversion): `dynare_solve` | `backward.jl`: 4, 9, 12, 13, 14 | EXACT | 1 | code (backward.jl l.116) |
| 29 | the same with 0, 1, 2, 3, 6, 7, 8, 10 | `Unsupported("solve_algo=... in the backward model routines")` | REFUSED | 1 (wire, S); 2 for 7/8 | code |

## 2. Perfect foresight

Dynare: `perfect_foresight_solver_core.m`, `sim1.m`, `lin_solve.m`, `sim1_lbj.m`, `solve_block_decomposed_problem.m`,
`sim1_purely_*.m`, `solve_stacked_problem.m`, `sim1_linear.m`. JDyn: `perfect_foresight._pf_core` (+ `_pf_core_bytecode`,
`_pf_core_block`), `_pf_sim1`, `_pf_lin_solve`, `iter_solvers.jl`, `lbj.jl`, `block_mfile.jl`, `block_decomposed.jl`.

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 30 | `perfect_foresight_setup`/`solver` homotopy (`homotopy_*`, `endval_steady`, linearisation fallbacks, `homotopy_exclude_varexo`) | `_pf_homotopy`, `_pf_scenario`, `_pf_check_homotopy_options` | EXACT | 1 | code |
| 31 | terminal steady state (`simul.steady_solve_algo`, `steady_tolf/tolx/maxit`, `steady_markowitz`) | `_pf_steady_at` -> `_pf_steady(..., asis=true)`: rows 1-17 apply | EXACT (inherits rows 1-17) | 1 | code |
| 32 | `stack_solve_algo=1`/`6`: `sim1_lbj.m` | `lbj.sim1_lbj` via `_pf_lbj_native` | EXACT | 1 | code |
| 33 | `linear_approximation`: `sim1_linear.m` | `_pf_sim1_linear` | EXACT | 1 | code |
| 34 | `stack_solve_algo=0` (default): `sim1.m` Newton, `lin_solve.m` `A\b` (Octave: sparse dispatch, UMFPACK) | `_pf_sim1` + `_pf_lin_solve`: default `_pf_lu_solve` (Julia's sparse `lu` = UMFPACK with Julia's Control, symbolic analysis reused); Octave mode `octave_sparse.osparse_mldivide` (Octave's dispatch, Control, dmsolve) | EQUIV-U (default) / EXACT (Octave mode) | accepted (D23) | code |
| 35 | `stack_solve_algo=4` (block): `solve_two_boundaries_stacked.m` | `block_mfile.jl` | EXACT | 1 | code |
| 36 | `stack_solve_algo=2`/`3`: GMRES/BiCGStab with `first_iter_lu`, `block_diagonal_lu`, `incomplete_lu` | `iter_solvers._pf_lin_solve_iter`: JDyn's left-preconditioned restarted GMRES (MGS) and right-preconditioned BiCGStab; `incomplete_lu`: ILU(0) for `ilu0`, UMFPACK LU with entries below droptol dropped for `ilutp`/`crout`; once-per-run warning | EQUIV-W (m3: the warning names the `incomplete_lu` replacement) | 2 (approved, 8 Dec); Krylov.jl `gmres`/`bicgstab` would also qualify (same methods); ILU note: D14 | code (perfect_foresight.jl `_pf_normalize_options!` warning) |
| 37 | `simul.preconditioner`, `iter_tol`, `iter_maxit`, `gmres_restart`, `block_diagonal_lu_*` | honoured by `iter_solvers` (option_policy promotes them) | EXACT (with row 36) | 1 | code |
| 38 | `stack_solve_algo=4` without `block`: Dynare's "Invalid value of stack_solve_algo option!" | stacked Newton (`_pf_sim1`), warned "every value of stack_solve_algo is solved that way" **[FIXED m1: m1: Dynare's 'Invalid value of stack_solve_algo option!']** | FIXED (m1) | 3: Dynare's error (S) | code (`_pf_normalize_options!`, `_pf_core`) |
| 39 | `stack_solve_algo=5` without bytecode (non-block): Dynare's error | stacked Newton, warned **[FIXED m1: m1: as row 38]** | FIXED (m1) | 3: Dynare's error (S); block already gives it | code |
| 40 | `stack_solve_algo=7` without lmmcp: `solve_stacked_problem.m` = `dynare_solve(solve_algo)` on the stacked system | stacked Newton with sparse LU, warned **[FIXED m1: m1: `solve_stacked_problem.m` ported (`_pf_solve_stacked_problem`); bit-identical to Octave for solve_algo 1 2 3 4 6 9; 0 is 3.2e-14 away (open); eis: the controlled-paths branch (perfect_foresight_controlled_paths / shock_paths+exogenize: `controlled_paths_wrapper`, `controlled_paths_substitute_stacked_jacobian`) ported, bit-identical to Octave for solve_algo 0 1 2 3 4 9 (test_m1.jl), Dynare's error for linear_approximation with it]** | FIXED (m1) | 1: port solve_stacked_problem.m with the row 1-13 dispatch; sparse trust region exists (`extended_path._ep_trust_region`) (S-M) | code |
| 41 | `stack_solve_algo=7` + `solve_algo=10`: lmmcp on the stacked problem | `_pf_solve_mcp` (lmmcp port) | EXACT | 1 | code |
| 42 | `stack_solve_algo` 8/9/10: ParU / PARDISO / PARDISO+CGS | stacked Newton, warned (non-block); block: `Unsupported` **[FIXED m1: m1: refused (`Unsupported`, Jacob 8 Dec)]** | FIXED (m1) | 3 (pydyn decision; Jacob 8 Dec: refuse, advise 0) | code |
| 43 | bytecode: `bytecode('dynamic', ...)` MEX for every `stack_solve_algo` but 1/6; 1/6 `sim1_lbj.m` with the MEX's `evaluate`; 2/3 make the MEX call MATLAB's ilu/gmres/bicgstab | `_pf_core_bytecode`: MEX compiled unchanged; `_pf_lbj_bytecode`; 2/3 `bytecode_refuse_unsupported`; 8-10 Dynare's error | EXACT / REFUSED (2/3) | 1 / 3 (D15) | code |
| 44 | `model(block)` without bytecode: `solve_block_decomposed_problem.m` for 0, 1, 2, 3, 4, 6; 7 gives Dynare's "not implemented" | `block_mfile.solve_block_decomposed_problem_mfile`; 2/3 with `iter_solvers`; 8-10 `Unsupported` | EXACT (EQUIV-W for 2/3) | 1 / 2 | code (block_mfile.jl l.276-320) |
| 45 | purely backward/forward/static models, `solve_algo` 1, 2, 4, 9, 12 (time-recursive blocks), 13, 14: `sim1_purely_*.m` | `_pf_sim1_recursive` / `_pf_solve_period` -> `_dynare_solve(algo)`; 12/14 `time_recursive_blocks` | EXACT | 1 | code |
| 46 | the same with `solve_algo` 0, 3, 5, 6, 7, 8 | `_dynare_solve` has no branch: dmperm + trust region (4), silently. With `solve_algo` given in the PF statement a warning says JDyn "does not act on" it (misleading) **[FIXED m1: m1: dispatched through `_dynare_solve`; misleading warning removed]** | FIXED (m1) | 1 (0, 3, 6), 2 (7, 8), 3 (5) with D1 | code (perfect_foresight.jl `_pf_solve_period`, `PF_NOTES`); P4 |
| 47 | `simul.robust_lin_solve`: `lin_solve_robust` (sim1.m): `\`, Octave `bicgstab`/`gmres` without preconditioner (tol 1e-6, min(n,20)/min(n,10)), then `pinv` | `_pf_lin_solve_robust`: `_pf_backslash` (LU; on singularity A + 1e-10*max(abs(A))*I with refinement, then dense pivoted QR), JDyn's own BiCGStab/GMRES loops, `pinv` | EXACT (singular case: Octave's dispatch and dmsolve, m3) / EQUIV-W (Krylov steps, warned, m3) | 2 (Krylov.jl or own, warned) / 1 (Octave's dmsolve from `octave_sparse.jl`) (D13) | code |
| 48 | `simul.check_jacobian_singularity` | refused (option_policy) | REFUSED | 1 (diagnostic printing: S) or 3 | code |
| 49 | `endogenous_terminal_period`, `markowitz`, `minimal_solving_periods`, `steady_markowitz` | honoured (MEX options passed to the bytecode MEX) | EXACT | 1 | code |
| 50 | perfect foresight with expectation errors (`pfwee.*`) | the same core | EXACT (inherits rows 30-47) | 1 | code |

## 3. Extended path

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 51 | `ep.stack_solve_algo=7`, `ep.solve_algo=9` (defaults): `trust_region.m` on the stacked system | `extended_path._ep_core0` -> `_ep_trust_region` (sparse) | EXACT | 1 | code |
| 52 | `ep.stack_solve_algo` 2/3 | `_pf_core` -> `iter_solvers` | EQUIV-W | 2 (approved) | code |
| 53 | `ep.stack_solve_algo=0`; `ep.solve_algo=10` | `_pf_core` sim1; lmmcp | EXACT | 1 | code |
| 54 | `ep.stack_solve_algo` 1/6 | `_pf_core` -> LBJ | EXACT | 1 | code |
| 55 | `ep.solve_algo=11`; `use_first_order_solution_as_initial_guess`; `innovation_distribution=calibrated` | `Unsupported` | REFUSED | 3 / 1 | code |
| 56 | stochastic EP (`order>0`): `ep.stochastic.algo` 0/1 (`ep_problem_0/1.m`), integration Tensor-Gaussian / Stroud 3, 5 / unscented, hybrid correction | `extended_path._ep_problem1`, `_ep_solve_tree`, `_ep_hybrid_correction` [r2] | EXACT | 1 | code; R2_PROGRESS (4 ids match) |
| 57 | Stroud cubature with one shock (Dynare warns, Gauss-Hermite 3) | the same, with Dynare's warning [r2] | EXACT | 1 | code |
| 58 | `ep.stack_solve_algo=7` with `ep.solve_algo` 0-8, 12-14 | condition for `_ep_trust_region` fails; `_pf_core` with stack_solve_algo 7 -> stacked Newton (`_pf_sim1`); warning only if the PF options record it as given **[FIXED m1: m1: ep.stack_solve_algo=7 runs solve_stacked_problem with ep.solve_algo]** | FIXED (m1) | 1 with D2 (dynare_solve on the stacked system) | code; P5 |
| 59 | stochastic EP with `ep.solve_algo` other than 9 | `Unsupported("ep.solve_algo = ... in the stochastic extended path (implemented: 9)")` | REFUSED | 1 later / 3 | code |
| 60 | `options_.ep.*` passed to the bytecode MEX (`ep.solve_algo` as `options_.solve_algo`) | as Dynare | EXACT | 1 | code |
| 61 | `extended_path_homotopy.m` (order 0) | `extended_path._ep_homotopy0` | EXACT | 1 | code |
| 62 | `ep.stack_solve_algo` 4, 5, 8, 9, 10 | `_pf_core` stacked Newton (no-op branch in `_ep_core0`: "Dynare's other stacked solvers ... not ported: Newton on the stacked system") **[FIXED m1: m1: ep.stack_solve_algo 4/5 Dynare's error, 8-10 refused]** | FIXED (m1) | 3 (Dynare's errors / refuse) | code; P5 |
| 63 | sparse LU in the EP trust region (`\` on the stacked Jacobian) | Julia `lu` (UMFPACK, Julia's Control settings) | EQUIV-U | accepted (D23) | code |

## 4. First-order solution (`dr`, `aim_solver`, QZ)

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 64 | `partial_information`: `dr1_PI.m` | refused (option tables of stoch_simul, osr, ramsey_policy, discretionary_policy, estimation) | REFUSED | 3 | code |
| 65 | `dr=default`: `dyn_first_order_solver.m`, `mjdgges` (dgges with selection) | `perturbation._ordered_qz` (dgges with a `@cfunction` criterion; fallback `schur`+`ordschur!`); Octave mode `solve_linear_re_octave` (reference LAPACK) | EXACT | 1 | code |
| 66 | `order=2` without `k_order_solver`: `dyn_second_order_solver.m` + `gensylv` MEX | `korder.k_order` (Dynare's k-order C++ library) | EQUIV-U | 1: `reduction.second_order_dynare` with gensylv (D4) / or 2: approve the k-order library | code (results.jl `_stoch_simul`) |
| 67 | `qz_criterium`, `qz_zero_threshold` | honoured (`JDynCore.qz_criterium`, `qz_zero_threshold`); `estimation(qz_zero_threshold=...)` refused by the option table although dyn_first_order_solver.m reads it **[FIXED m1: m1: estimation honours qz_zero_threshold]** | FIXED (m1) | 1 (S for estimation) | code (option_tables.jl) |
| 68 | `dr=cycle_reduction`/`logarithmic_reduction` (+ `_tol`, `_maxiter`) in stoch_simul (orders 1, 2), estimation (order 1), osr, ramsey_policy, calib_smoother | `reduction.jl` ports through `first_order(reduction=...)` / `_ambient_reduction` | EXACT | 1 | code (perturbation.jl, results.jl `_reduction_spec`) |
| 69 | order 2 after a reduction: `dyn_second_order_solver.m` | `reduction.second_order_dynare`: the ghxx Sylvester equation by a dense Kronecker LU (up to 8000 unknowns), not `gensylv` | EQUIV-U | 1: gensylv from libkorder's sylv (S-M) | code (reduction.jl l.255-301) |
| 70 | `aim_solver` (order 1): `AIM_first_order_solver.m` (`dynAIMsolver1`, `SPAmalg`) | QZ; `oo_.dr.eigval` set to AIM's (`results.jl`); `first_order` warns "the .mod file sets aim_solver: JDyn always uses its QZ-based solver" | SUBST (warned) | 1: port AIM (pydyn has) or 2 (no Julia AIM package) (D3) | code; P1 |
| 71 | `dr=` in statements outside the ported dispatch (forecast, conditional_forecast, identification, extended_path, occbin_solver, shock_decomposition, smoother2histval ...) | `option_policy.persisted_reduction_refusal` refuses | REFUSED | 1 later | code |
| 72 | `aim_solver` with order >= 2 or `k_order_solver`: Dynare's errors (`stochastic_solvers.m` l.60, `k_order_pert.m` l.33) | k-order library runs; first_order's warning only | SUBST (warned) | 3: Dynare's errors (S) | code; P1 |
| 73 | `discretionary_policy` (`discretionary_policy_1.m`, `discretionary_tol`), `dr=` ignored as in Dynare | `_first_order_discretion` -> `discretionary_policy` port | EXACT | 1 | code |
| 74 | `k_order_solver`, `order>=3`: `k_order_pert` | `korder.k_order` (Dynare's C++) | EXACT | 1 | code |
| 75 | `order>3` (r2): `k_order_pert` with `dynamic_g4...gk` | `korder.k_order` + `ModelFunctions.hi` [r2] | EXACT | 1 | code; R2_PROGRESS |

## 5. Simulations, IRFs, welfare

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 76 | `simult_.m` order 1 | `simulate.simulate` (Octave mode `_simulate1_octave`) | EXACT | 1 | code |
| 77 | `simult_.m` order 2 (pruned or not) | `simulate.simulate` order-2 branch | EXACT | 1 | code |
| 78 | `simult_.m` order 3 pruned (MATLAB branch) | `simulate.simulate` pruned order-3 branch | EXACT | 1 | code |
| 79 | `simult_.m` `iorder==3 && ~pruning`: `k_order_simul` MEX | `simulate._simulate_korder_mex` when the rule carries `g_0..g_3` [r2] | EXACT | 1 | code; R2_PROGRESS (Octave tensors, 8.9e-16) |
| 80 | `iorder > 3` (pruned or not): `k_order_simul` | `_simulate_korder_mex` [r2] | EXACT | 1 | code |
| 81 | `simul_replic`, `periods`, `drop` | `results._stoch_simul` | EXACT | 1 | code |
| 82 | order 3 unpruned, rule without the k-order solver's folded tensors | JDyn's Julia formula on `ghxxx`... (`simulate.simulate`) | EQUIV-U | 1: refuse or build the tensors (D20) | code; P7 |
| 83 | IRFs at order 1 and simulated GIRFs at order > 1 (`irf.m`, `replic`, `relative_irf`) | `simulate`-based IRFs | EXACT | 1 | code (dispatch only) |
| 84 | `k_order_welfare` (C++), `k_order_mean` (Fortran), `evaluate_planner_objective.m` order > 2 | `korder.k_order_welfare`, `mex_call("k_order_mean")` [r2] | EXACT | 1 | code; R2_PROGRESS (4e-12 from Octave) |
| 85 | `evaluate_planner_objective.m` at orders 1, 2 | `optimal_policy` port (bug `planner-objective-order2-wyu-kron` registered) | EXACT | 1 | code |
| 86 | `folded_to_unfolded_dr`, `local_state_space_iteration_k/_3` MEX | compiled into `libjdyn_mex.so` [r2] | EXACT | 1 | code (users: r3) |

## 6. Moments

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 87 | variances: `th_autocovariances.m` -> `lyapunov_symm.m` (Schur) | `moments.lyapunov_symm` (Octave mode `lyapunov_symm_octave_xu`) | EXACT | 1 | code |
| 88 | filtered theoretical moments (`hp_filter`, `bandpass` theoretical): `ifft` (FFTW) over the frequency grid | `fft.jl`: radix-2 / Bluestein | EQUIV-U (m3: FFTW.jl, `ESTIMATE` planner; the bundled FFTW build differs from the system's in the last bit) | 2: approve (D18) or 1: FFTW.jl | code |
| 89 | simulated `hp_filter`: `sample_hp_filter.m`, `D\y` with sparse pentadiagonal D (Octave: banded Hermitian -> `dpbtrf`/`dpbtrs`) | `moments.hp_filter`: dense `D \ y` (LU) | EQUIV-W (m3: warned once; dense LU kept, approved B25) | 1: `LAPACK.pbtrf!`/`pbtrs!` (S) | code |
| 90 | `SpectralDensity` (`UnivariateSpectralDensity.m`) | honoured (option table) | NOT-EXAMINED | 1 | |
| 91 | `one_sided_hp_filter`; `bandpass` simulated (Baxter-King) | `moments.one_sided_hp_filter`, Baxter-King | EXACT | 1 | code (headers) |
| 92 | pruned moments order 2 (`pruned_state_space_system.m`: `disclyap_fast`, fallback `lyapunov_symm`) and order 3 | `moments._pruned...`, `moments_order3.jl` | EXACT | 1 | code |
| 93 | `conditional_variance_decomposition`, `compute_variance_decomposition.m` | moments.jl | NOT-EXAMINED | 1 | |
| 94 | `disclyap_fast` (doubling MEX) | `moments.disclyap_fast` (Octave mode `disclyap_fast_octave`) | EXACT | 1 | code |

## 7. Kalman filter, likelihood initialisation, smoother

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 95 | `lik_init=4` (Riccati steady state, `kalman_steady_state` MEX = SLICOT SB02OD) / `5` (unit roots) | `EstimationError("lik_init=... is not implemented")`, `SmootherError` | EQUIV-W (m3: `lik_init=4` through MatrixEquations.jl `ared`, warned; `lik_init=5` as dsge_likelihood.m / DsgeSmoother.m; likelihood bit-identical to Octave's on fs2000 and fs2000_ns in octave-exact mode) | 1: SB02OD through libslicot as `lyapunov_srs` does SB03OD (M); 2: MatrixEquations.jl `ared` (D11) | code (estimation.jl l.770, smoother.jl l.934) |
| 96 | `kalman_algo` 0-4; `kalman_filter.m`, univariate, missing observations, `_d` diffuse variants | `kalman.jl` ports | EXACT | 1 | code (header) |
| 97 | Kalman linear algebra (`rcond`, `inv`, `det` of F; products) | default OpenBLAS; Octave mode `octave_la.jl` (reference routines, Octave's MatrixType dispatch) | EQUIV-U (default) / EXACT (Octave mode) | accepted (D23) | code |
| 98 | `use_univariate_smoother_if_singularity_is_detected` | honoured by calib_smoother, shock_decomposition; refused in estimation **[FIXED m1: m1: estimation honours the option]** | FIXED (m1) | 1 (S) | code (option tables) |
| 99 | `lik_init` 1, 2, 3 / `diffuse_filter`; `compute_Pinf_Pstar.m` | estimation.jl, smoother.jl; `compute_Pinf_Pstar` (Octave mode statement for statement) | EXACT | 1 | code |
| 100 | `lyapunov=fixed_point/doubling/square_root_solver` (`lyapunov_symm` method 3 with persistent warm start; `disclyap_fast`; `dlyapchol` = SLICOT SB03OD) | `octave_mode.lyapunov_solver`, `lyapunov_fixed_point!`, `lyapunov_srs` (libslicot SB03OD; refused if missing) | EXACT | 1 | code. Outside estimation these options are refused (`ALWAYS_REFUSED`) |
| 101 | `fast_kalman_filter`, `kalman_tol`, `riccati_tol`, `diffuse_kalman_tol`, `heteroskedastic_filter`, `filter_initial_state`, `use_univariate_filters_if_singularity_is_detected` | honoured | EXACT | 1 | code |
| 102 | smoother (`DsgeSmoother.m`): state vector in `dr.order_var` order | default: declaration order; Octave mode (stationary multivariate, no heteroskedastic): dr order with Octave's products [r6]; diffuse/univariate/PK branches in declaration order | EQUIV-U (default) / EXACT (Octave mode, partly) | accepted (D23) | code; R6_PROGRESS |
| 103 | `kalman_algo=5` (skewed Kalman) | refused | REFUSED | 3 | code |

## 8. Mode finding (`mode_compute`, `optim`, Hessian)

Dynare: `dynare_minimize_objective.m`. JDyn: `estimation.posterior_mode` (dispatch at estimation.jl l.1870-2065), `_OPTIM_KEYS`.

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 104 | `mode_compute=0` (+ `mode_file`) | evaluation only | EXACT | 1 | code |
| 105 | `1`: optim-package `fmincon`, `Algorithm='active-set'` (octave_sqp: Octave `sqp` + `__qp__`) | `fmincon_octave.fmincon_octave` [r4] | EXACT | 1 | code; test_r4 |
| 106 | `1` with `analytic_derivation`: default backend `lm_feasible` | `fmincon_lm_feasible` | EXACT | 1 | code |
| 107 | `1` with other `Algorithm` values | `EstimationError` | REFUSED | 3 | code |
| 108 | `2`: `simulated_annealing.m` | `sa_dynare.simulated_annealing` | EXACT | 1 | code |
| 109 | `3`: Octave `fminunc` | `fminunc_octave` | EXACT | 1 | code |
| 110 | `4`: `csminwel1.m` with numgrad2/3 | `estimation.csminwel` | EXACT | 1 | code |
| 111 | `5` (default): `newrat.m` (Hessian flags 0/1/2) | `optimizers.newrat` | EXACT | 1 | code |
| 112 | `7`: Octave `fminsearch` | `fminsearch_octave` | EXACT | 1 | code |
| 113 | csminwel `NumgradAlgorithm` 5, 13, 15 (`numgrad5`, `numgrad3_`, `numgrad5_`) | `estimation._numgrad`: any value other than 2 runs central differences (numgrad3) | EXACT (m3: numgrad2/3/5/3_/5_ ported; `numgrad5_` leaves x(i) shifted as Dynare's file does) | 1: port the three m-files (S) (D10) | code (estimation.jl l.186); P9 |
| 114 | `8`: `simplex_optimization_routine.m`; `9`: `cmaes.m` (reference dsyev); `10`: `simpsa.m`; `101`: `solvopt.m` | `optimizers.simplex_optimization`, `cmaes`, `sa_dynare.simpsa`, `solvopt_dynare.solvopt` | EXACT | 1 | code |
| 115 | `6`: `gmhmaxlik.m` | not in `_OPTIM_KEYS`: "mode_compute=6 is not implemented" | EXACT (m3: `gmhmaxlik.jl`, run for run identical to Octave's) | 1: port (pydyn has; D9) | code |
| 116 | `mode_compute=<function name>`; `additional_optimizer_steps`; Hessian after each stage and Laplace evaluation (r6) | `posterior_mode` user optimiser via the interpreter; stages | EXACT | 1 | code; R6_PROGRESS (533/533 calls) |
| 117 | `11`, `12` (particleswarm), `13` (lsqnonlin, MoM), `102` (simulannealbnd) | `EstimationError` | REFUSED | 3 | code |
| 118 | `optim` options of each routine | `_OPTIM_KEYS`: unknown keys warned and skipped ("Dynare warns 'Unknown option' and goes on"); fmincon/lm_feasible unknown keys refused | EXACT | 1 | code (not compared key by key with Dynare's switch statements) |
| 119 | Hessian at the mode: `hessian.m`; `analytic_Hessian` full/opg; `cova_compute` | `estimation.hessian`, `analytic_hessian_full` | EXACT | 1 | code |
| 120 | analytic_derivation with a parameter-changing steady-state file (Dynare: `analytic_derivation_mode=-2`, numerical `dYss`, `dg1`) | analytic path without the switch | REFUSED (m3: `AnalyticDerivationError` naming `analytic_derivation_mode = -2`) | 1 or 3 (D26) | code (no `-2` handling in analytic_derivation.jl); P8 |
| 121 | `osr(opt_algo=2, 101)` | `ModelError("osr with opt_algo=... is not implemented")` (5, 6, 10, 11 give Dynare's own error) | EXACT (m3: opt_algo 2 and 101 wired to the simulated-annealing and solvopt ports) | 1: wire the existing ports (S) (D9) | code (optimal_policy.jl l.1340-1345) |
| 122 | `optim('UseParallel', true)` | fmincon (estimation `mode_compute=1`, osr `opt_algo=1`): parallel finite differences [r4]; every other optimiser: `refuse_useparallel` | EXACT (fmincon) / no-op elsewhere (m3, B27: documented, as in Dynare) | 1 / D22 | code (fmincon_octave.jl l.703). Counted as EXACT |
| 123 | TaRB block optimiser (`posterior_sampler_options.tarb.mode_compute`) other than 4 | `EstimationError("TaRB with mode_compute=...: only 4 ...")` | EXACT (m3: block optimisers 1, 2, 3, 4, 7, 8, 9, 10, 101; 5 and 6 refused) | 1 (pydyn has; D9) | code (samplers.jl l.688) |
| 124 | `hessian.use_penalized_objective`, `huge_number` (estimation), `mh_init_scale` | refused by the option table | REFUSED | 1 (S) | code |

## 9. Posterior sampling

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 125 | prior draws in samplers and `prior_function` (`prior_draw.m` / `@dprior/draw.m`: `rand`, `randn`, `gamrnd`, `betarnd`, `wblrnd`) without a recording | `samplers.prior_draw`: uniform/normal from the run's stream; gamma, beta, inverse gamma, Weibull by the inverse CDF of one uniform each; no warning (SMC initial particles `smc.jl` l.79, `estimation_internals.jl` l.127) | EQUIV-W (m3: Distributions.jl samplers, announced once) | 2: Distributions.jl `rand(Gamma/Beta/Weibull)` with a warning (D12) | code |
| 126 | RWMH (normal/Student), TaRB, IMH, slice (rotated, mode_files), `hssmc`, `dsmh` | `mcmc_driver.jl`, `samplers.jl`, `smc.jl` | EXACT | 1 | code (headers) |
| 127 | `dime_mcmc` (DIME ensemble sampler) | `samplers._NOT_PORTED` | REFUSED | 1 later / 3 | code |
| 128 | `mh_tune_jscale`, `MCMC_jumping_covariance`, `mh_initialize_from_previous_mcmc`, `load_mh_file`, `mh_recover`, kernel density bandwidth (0/-1, `mh_optimal_bandwidth.m`) | ported | EXACT | 1 | code |
| 129 | `gamrnd`/`betarnd`/`wblrnd` called by MATLAB code | `replay` only; otherwise `Unsupported` | REFUSED | 2 with D12 | code (builtins_extra.jl l.118) |

## 10. Identification

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 130 | identification order 1 (`analytic_derivation_mode` 0, 1, -1, -2; `advanced`, `checks_via_subsets`, `prior_mc`) | `identification.jl` port | EXACT | 1 | code (header) |
| 131 | Lyapunov solves in identification (`lyapunov_symm`, method 2 reusing the Schur form) | `lyapunov_symm` recomputed each call (the same factorisation of the same matrix) | EXACT | 1 | code (identification.jl l.315, 415, 528) |
| 132 | `svd`, `rank`, `cosn` (`gelsd`) | `_id_svd` (gesvd, QRIteration), `LAPACK.gelsd!` | EXACT | 1 | code |
| 133 | identification orders 2-3 | `IdentificationError` | REFUSED | 3 (decided) | code |
| 134 | `prior_mc` draws of gamma/beta/IG/Weibull priors | inverse CDF, with a message in the output | SUBST (warned) | 2 with D12 | code (identification.jl l.2114, 2291) |
| 135 | `parameter_set` variants, `gsa_sample_file`, `load_ident_files` | partly refused | NOT-EXAMINED | | |

## 11. Nonlinear (particle) estimation: in progress on `wip/r3`

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 136 | `estimation(order=2)` option gating (`particle.*`) | `option_policy.refused_options`: honoured at order 2 only | EXACT | 1 | code |
| 137 | Gauss-Hermite nodes (`gauss_hermite_weights_and_nodes.m`: `eig` of the full Jacobi matrix = dsyev) | `extended_path._ep_gauss_hermite`: `eigen(SymTridiagonal)` (LAPACK MRRR) | EQUIV-W (m3: warned once; approved B26) | 2 (D21) | code |
| 138 | `filter_algorithm=sis/apf/cpf/gf/gmf/nlkf` | `nonlinear_filters.jl` (main) and r3 work | R3 | | in progress (r3) |
| 139 | resampling (`none/systematic/generic`; `kitagawa/stratified/smooth/multinomial/residual`; threshold) | r3 | R3 | | in progress (r3) |
| 140 | `proposal_approximation`, `distribution_approximation` (cubature/unscented/montecarlo), `cpf_weights` | r3 | R3 | | in progress (r3) |
| 141 | `local_state_space_iteration_k` / `_2` MEX in the filters | MEX compiled [r2], used by r3 | R3 | | in progress (r3) |
| 142 | `online` (Liu-West) | refused | REFUSED | 3 (excluded) | code |
| 143 | unscented/cubature sigma points | r3 | R3 | | in progress (r3) |

## 12. Forecasts, shock decompositions, OccBin

| # | Dynare (option=value; file): method | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 144 | `prior` command draws (`prior_sampler`, `prior moments`) without a recording | `prior_command.prior_draw_dynare` -> `replay.gamrnd` etc.: JDyn's Marsaglia-Tsang on a Xoshiro stream (`_REPLAY_RNG`), unwarned | EQUIV-W (m3: Distributions.jl samplers, announced once) | 2 with D12 (the algorithm is Octave's; the stream is not) | code (replay.jl l.86-145) |
| 145 | `filter.particle.*`, `posterior_importance_sampling.*` (occbin_setup) | refused | REFUSED | 3 | code |
| 146 | `forecast` (`dyn_forecast.m`), `conditional_forecast` (`imcforecast.m`), shock decompositions, `smoother2histval` | `forecast.jl`, `shock_decomposition.jl` | EXACT | 1 | code (headers) |
| 147 | `occbin_solver` (`solve_one_constraint`/`solve_two_constraints`), IVF (`csolve`), PKF | `occbin.jl`, `occbin_filter.jl` (csolve port with the global-stream bug registered), `occbin_estimation.jl` | EXACT | 1 | code (headers) |
| 148 | HPD/quantiles in forecasts: Octave `quantile` method 5 | `forecast.quantile_r5` | EXACT (m3) | 1 (row 166) | code |
| 149 | `norminv` in forecast intervals (`-sqrt(2)*erfcinv(2p)`) | `forecast._norminv` with SpecialFunctions' `erfcinv` (not lo-specfun's) | EQUIV-U | accepted (D23) or 1 via `_o_erfcinv` | code |
| 150 | prior bounds and truncation (`prior_bounds.m`: `norminv`, `gaminv`, `betainv`, `wblinv` of the statistics package) | `priors.jl` -> `octave_specfun.jl` ports, both modes | EXACT | 1 | code |
| 193 | `draw_init_state_from_smoother.m` with OccBin (`estimate_initial_states_endogenous_prior`): `occbin.DSGE_smoother` with `smoother_redux` (the restricted state space: observed and predetermined variables) | `init_states._occbin_smoothed_initial_state` -> `occbin_filter.occbin_smoother` on the full state vector (the static variables added), warned once per run (eis, 16 Dec) | EQUIV-W | 1 (S/M: a restricted-state mode of `occbin_smoother`) or accepted | test (test/test_eis.jl: Dynare's bf.mod, every one of the 1103 likelihood evaluations of 20 slice draws at the same point as Octave's, the parameter vectors within 1.3e-16) |
| 194 | `fast_likelihood_evaluation_for_rejection` (`rejection_objective_function.m`, `missing_observations_kalman_filter.m`: early stop of the PKF on an upper bound, `max_data_density`) | `occbin_filter._pkf_forward` (`base_value`), `_max_data_density` (Octave's products, det and inv in Octave mode) (eis, 16 Dec) | EXACT | 1 | test (test/test_eis.jl; call 149 of bf.mod: the bound terms bit-identical to Octave's) |

## 13. Implicit Octave numerics: the MATLAB interpreter, compiled residuals, built-ins

JDyn runs `.mod` files' MATLAB lines, steady-state files, helpers and driver scripts in its interpreter (`JDynCore/src/matlab/`), and
the preprocessor's Julia output for the model (`model.jl`: `MODEL_ARITH_DEFS`, `RUNTIME_DEFS`, `SSM_NAMES`). Probe results: see the
end of the file.

| # | Octave routine (where Dynare/Octave uses it) | JDyn runs (module.function) | Current | Target | Evidence |
|---|---|---|---|---|---|
| 151 | `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `expm1`, `log1p` (glibc) in the interpreter | Julia's Base functions (`builtins.jl` `_elem!` table) | EXACT (m3: glibc through `ccall`) | 1: glibc `ccall` (S) (D5); else 2 | probe `probe_libm.jl` (1-3 ulp in 2.5-20% of arguments) |
| 152 | `exp`, `log`, `log2`, `log10`, scalar `^`/`.^` (glibc), interpreter | `_mexp`, `_mlog`, `_glog2`, `_glog10`, `_gpow` (glibc) | EXACT | 1 | code (octave_arith.jl, values.jl l.279) |
| 153 | `sin`, `cos`, `tan` (glibc), interpreter | `_gsin`, `_gcos`, `_gtan` (glibc) [r6] | EXACT | 1 | code; R6_PROGRESS |
| 154 | compiled residuals/Jacobians: `^`, `exp`, `log` | `MODEL_ARITH_DEFS` -> glibc `pow`/`exp`/`log`; SSM module `_ssm_pow/_ssm_exp/_ssm_log` (glibc) | EXACT | 1 | code (model.jl l.172-180, 231-234) |
| 155 | compiled residuals and steady_state_model: `sin`, `cos`, `tan`, `atan`, `sinh`... `cbrt`, `log10`, `log2` | Julia's Base functions (`SSM_NAMES`, generated code) | EQUIV-U | 1 with D5 | code; probe |
| 156 | `erf`, `erfc`, `gamma`, `gammaln` (glibc `erf`, `erfc`, `tgamma`, `lgamma`), interpreter and compiled code | SpecialFunctions (`erf`, `erfc`, `gamma`, `loggamma`) | EXACT (m3: glibc `erf`, `erfc`, `tgamma`, `lgamma`) | 1 with D5 (`_glgamma` exists) | probe (erfc 4 ulp, gamma 4 ulp in 54% of arguments) |
| 157 | complex intermediate results in model code (Octave: a negative base with a fractional exponent or the log of a negative number is complex; a product with an exact 0 narrows back to a real) | ordinary evaluation real (DomainError -> NaN residuals, the solver rejects the step; no warning, as pydyn: round eis, 16 Dec); at Dynare's checkpoints, in both modes, the generated MATLAB code evaluated again with Octave's scalar semantics (`octave_mode._oc_*`, `_OC`): steady_state_model block and its static residuals (steady.jl `_dynare_ssm_steady`: 19/21/22/23/24 with Dynare's info(2)), dynamic Jacobian (`_dynare_jacobian_check`: 10/6/8); model(block) block functions with a complex value refused | EQUIV (eis: checkpoints EXACT; solvers' NaN rejection documented) | 1 at the checkpoints (done) | code; test/test_complex.jl (Octave references) |
| 158 | `rand`, `randn`, `randi`, `randperm`, `rng`, `set_dynare_seed` | Octave mode: `octave_rng.jl` (Mersenne Twister, ziggurat; bit-exact); default: Julia's generator | EXACT (Octave mode) / EQUIV-U (default) | accepted (D23) | code (matlab/rng.jl `rng_hook`) |
| 159 | `normcdf` (statistics: `0.5*erfc(-z/sqrt(2))`, glibc erfc), interpreter and compiled | `0.5*SpecialFunctions.erfc(-x/sqrt(2))` | EXACT (m3) | 1 with D5 | probe (4 ulp) |
| 160 | `normpdf` in compiled residuals (statistics: `(2*pi)^(-1/2)*exp(-z.^2/2)/sigma` with glibc pow/exp) | `exp(-0.5*x*x)/sqrt(2pi)` (`RUNTIME_DEFS`); the interpreter's `normpdf` is Octave's formula | EXACT (m3: Octave's operation order, glibc `pow` and `exp`) | 1: use the interpreter's formula (S) | code; probe (15 of 40000 differ, in the far tails) |
| 161 | `nthroot` (Octave: `cbrt` for n=3; `abs(x).^(1/n).*sign(x)` then one Newton correction) | `sign.(x).*abs.(x).^(1/n)` (Julia `^`), no correction | EXACT (m3: nthroot.m statement for statement) | 1 (S) | probe (n=3: 3 ulp in 53%; n=5: 2 ulp in 29%) |
| 162 | `norminv` (statistics: `-sqrt(2)*erfcinv(2p)`), interpreter | `sqrt(2)*erfinv(2p-1)` (`_ndtri`) | EXACT (m3: `_o_norminv`) | 1: `_o_norminv` (S) (D6) | probe `probe_norminv.jl` (4.4e-7 relative at p=1e-12) |
| 163 | `cbrt` (glibc) | Julia's `cbrt` | EXACT (m3: glibc `cbrt`) | 1 with D5 | probe (3 ulp in 48%) |
| 164 | `sum`, `mean`, `var`, `std`, `cumsum` (Octave: sequential accumulation) | Julia's `sum(x; dims=d)` (pairwise for columns of 16+ rows) | EQUIV-U | 1: sequential loop (S) (D7) | probe `probe_sum.jl` (columns: 94-99% of sums differ for n >= 1000; rows never) |
| 165 | dense `A\b`, `b/A` (Octave: MatrixType dispatch: triangular `dtrtrs`, Cholesky for symmetric positive-diagonal, LU; singular -> `lssolve` = `dgelsd`); non-square -> `dgelsd` | `values._solve`: LU for every square matrix; singular and non-square `Unsupported` | EQUIV-U (REFUSED for singular/non-square) | 1: Octave's dispatch (exists in octave_la/reflapack) + `LAPACK.gelsd!` (S) (D16) | code (values.jl l.300-324) |
| 166 | `quantile` method 5 (`(1-pr)*x(pi) + pr*x(pi+1)`) | `forecast.quantile_r5`: `x[f] + (h-f)*(x[f+1]-x[f])` | EXACT (m3: quantile.m method 5) | 1 (S) (D7) | code; Octave 8.4 quantile.m l.498-500 |
| 167 | `fminsearch`, `fminunc`, `fmincon` called by MATLAB code | not interpreter built-ins: "unknown function" (`exist` reports 2 for fminsearch/fminunc) **[FIXED m1: m1: `fminsearch`, `fminunc`, `fmincon` are interpreter builtins on the Octave ports (`matlab/builtins_m1.jl`)]** | FIXED (m1) | 1: wire the existing ports (S) (D17) | code (builtins_parity4.jl l.409, interp.jl l.510) |
| 168 | `eig`, `svd`, `schur`, `qz`, `expm`, `pinv`, `lu`, `qr`, `interp1`, `quadgk`, `integral`, `gmres`, `bicgstab`, `ilu`, `lsqnonlin` called by MATLAB code | not built-ins: `Unsupported("unknown function or variable")` | REFUSED | 3 (or 2 with LinearAlgebra/QuadGK.jl/Krylov.jl when a file needs one) | code |
| 169 | `chol` with several outputs or other options; complex numbers (`i`, `complex`, ...) | `Unsupported` | REFUSED | 3 | code |
| 170 | `rng('shuffle')`, old generators | `Unsupported` | REFUSED | 3 | code |
| 171 | `fzero` (Octave fzero.m: bracket search, Alefeld-Potra-Shi) | `builtins.jl` `fzero`: JDyn's bracket search (`dx *= sqrt(2)`), `_brentq` | EXACT (m3: fzero.m ported; complex values refused) | 1: port fzero.m (pydyn has) / 2: Roots.jl `A42()` not equivalent for scalar starts (D8) | code (builtins.jl l.1181-1235) |
| 172 | `fsolve` called by MATLAB code | `matlab/fsolve_octave.jl` (port of Octave 8.4 fsolve.m; refuses MATLAB-only options, OutputFcn, ComplexEqn, Updating with n > 10) [r6] | EXACT | 1 | code; R6_PROGRESS (9/9 probe problems bit-identical) |
| 173 | `csolve` called by MATLAB code | `occbin_filter.csolve` with the interpreter's `randn` | EXACT | 1 | code |
| 174 | `chol` (dpotrf on the upper triangle) | `cholesky(Symmetric(xs))`, `xs = (x+x')/2` when x is nearly symmetric | EXACT (EQUIV-U for a non-symmetric input) | 1: use the upper triangle as Octave (S) | code (builtins.jl l.534-546) |
| 175 | `inv`, `det`, `kron`, `linspace`, `median`, `sort`, `mod`/`rem`, `round` | LAPACK getrf/getri; Julia `kron`; `_olinspace` (Octave 8's construction); sort-based median; MATLAB rounding | EXACT | 1 | code |
| 176 | PAC `pac.estimate.nls` with `fmincon`, `fminsearch`, `lsqnonlin` | `pac_estimate._pe_lm`: projected Levenberg-Marquardt to a tight tolerance, warned **[FIXED m1: m1: fmincon/fminsearch on the Octave ports; lsqnonlin refused]** | FIXED (m1) | 1 for fmincon/fminsearch (ports exist), 3 for lsqnonlin (D17) | code (pac_estimate.jl l.551-557) |
| 177 | PAC `nls` with `csminwel`, `simplex`, `annealing`, `fminunc`, `GaussNewton`; `particleswarm` | ports; particleswarm refused | EXACT | 1 | code |
| 178 | `dmperm` | `dmperm.jl` (CSparse `cs_dmperm` port) | EXACT | 1 | code |
| 179 | `optimset` names of MATLAB (`FunctionTolerance`...) in fsolve | refused [r6] | REFUSED | 3 | code |

## 14. JDyn's own numerical machinery (ports, libraries, extensions)

Not mismatches when they run Dynare's or Octave's method; rows 180-183 answer "does a Julia package implement the same algorithm?"
for Jacob's decision whether to keep the ports (D25).

| # | Routine | JDyn runs | Current | Julia package running the same algorithm? | Evidence |
|---|---|---|---|---|---|
| 180 | Octave 8.4 `fsolve.m` (dogleg trust region, `__fdjac__`, `__dogleg__`, scaling, exit flags) [r6] | `matlab/fsolve_octave.jl` | EXACT | No. NLsolve.jl `:trust_region` and MINPACK.jl (`hybrj`) are Powell-hybrid variants with other radius updates, scaling and stopping tests (MINPACK also Broyden rank-1 updates); iterates and failure behaviour differ. Keep the port. | code |
| 181 | optim 1.6.2 `fmincon` octave_sqp (Octave `sqp.m`, `__qp__`) and `__lm_feasible__` [r4] | `fmincon_octave.jl` | EXACT | No. Optim.jl `IPNewton` and Ipopt are interior-point; NLopt `LD_SLSQP` is Kraft's SLSQP (different QP subproblem and line search). Keep. | code |
| 182 | Octave `fminunc` (trust-region dogleg with BFGS factor updates) | `fminunc_octave.jl` | EXACT | No. Optim.jl `BFGS` is line-search; `NewtonTrustRegion` needs a Hessian. Keep. | code |
| 183 | Octave `fminsearch` (Nelder-Mead after Higham's nmsmax: initial simplex 5%/0.00025, Octave's stopping test) | `fminsearch_octave.jl` | EXACT | No. Optim.jl `NelderMead` uses adaptive parameters, another initial simplex and convergence test (configurable only in part). Keep. | code |
| 184 | Dynare's optimisers (csminwel, newrat, simplex, cmaes, simpsa, SA, solvopt), `trust_region.m`, `solve1.m`, `lmmcp` | ports | EXACT | No Julia equivalents of these Dynare-specific routines. | code |
| 185 | Dynare's C++ k-order library (`k_order_pert`, `k_order_welfare`), Fortran MEX (`k_order_simul`, `k_order_mean`, `folded_to_unfolded_dr`, `local_state_space_iteration_k/_3`), bytecode MEX | compiled unchanged (`libjdyn_korder`, `libjdyn_mex` [r2], `libjdyn_bytecode`) | EXACT | n/a | code |
| 186 | `reflapack.jl`, `lapack_reference.jl`, `octave_la.jl`, `octave_sparse.jl`, `octave_specfun.jl`, `octave_rng.jl` (Octave mode) | transcriptions of the reference routines Octave calls | EXACT | n/a (the default path uses Julia's LAPACK/UMFPACK: D23) | code |
| 187 | OBC `obc_method=news` (DynareOBC: LCP as MILP via YALMIP and an external solver) | `obc.jl`, `obc_regime.jl`: MILP by HiGHS (HiGHS_jll), regime formulation for approximate constraints, cubature (`obc_cubature.jl`), Sobol (`obc_qmc.jl`, Dynare's `qmc_sequence`, exact) | extension | DynareOBC is not part of Dynare 7.2; the solver and default differences are Jacob's decisions (24-25 Nov, 1 Dec) and are documented on the OBC differences page | code (headers) |
| 188 | OBC `obc_method=minnorm` (MacroModelling.jl: NLopt SLSQP from y = 0) | `obc_solvers.jl`: Lemke pivoting, then a descent over neighbouring bases | extension (a different algorithm for the same programme, documented) | not in Dynare 7.2 | code (header) |
| 189 | Plain Model API `steady_state` without `dynare()` | `_solve_static` polish to 1e-14 and NLsolve fallback | extension (API only) | `dynare()` always takes the `asis` path | code |
| 190 | `replicate_dynare_bugs`, Octave mode (`JDYN_OCTAVE_EXACT`), replay of Octave's random numbers | as documented | extension | | code |
| 191 | `perfect_foresight` symbolic-analysis reuse of the sparse LU (`_pf_lu_solve` with `pat`) | UMFPACK refactorisation with the same pattern | EXACT (same LU) | | code |
| 192 | `steady_state_fn` / `_steadystate.jl` (Julia steady-state functions) | user code | extension | | code |

## Notes on IGNORED

No option was found that is accepted and has no effect. Cases checked: `optim` keys unknown to a routine (warned, as Dynare
warns); `mode_check` (warned: plots only); `markowitz`/`minimal_solving_periods` outside bytecode (refused unless at the default);
`solve_algo` in `perfect_foresight_solver` (acted on for purely backward/forward/static models, but the warning says otherwise:
D27).

## Count check

`python3 tools/methods_audit/count_rows.py` (first state of each row; it includes rows 180-192 of the extensions table, 8 of them
EXACT, so its EXACT total is 96 and its total 192):

```
EQUIV-W	2	36, 52
EQUIV-U	23	34, 47, 63, 66, 69, 82, 88, 89, 97, 102, 137, 148, 149, 151, 155, 156, 159, 160, 161, 163, 164, 165, 166
EXACT	96	3, 5, 9, 10, 13, 14, 17, 21, 22, 23, 24, 25, 28, 30, 31, 32, 33, 35, 37, 41, 43, 44, 45, 49, 50, 51, 53, 54, 56, 57, 60, 61, 65, 67, 68, 73, 74, 75, 76, 77, 78, 79, 80, 81, 83, 84, 85, 86, 87, 91, 92, 94, 96, 99, 100, 101, 104, 105, 106, 108, 109, 110, 111, 112, 114, 116, 118, 119, 122, 126, 128, 130, 131, 132, 136, 146, 147, 150, 152, 153, 154, 158, 172, 173, 174, 175, 177, 178, 180, 181, 182, 183, 184, 185, 186, 191
SUBST	28	1, 2, 4, 6, 7, 8, 11, 12, 15, 26, 38, 39, 40, 42, 46, 58, 62, 70, 72, 113, 120, 125, 134, 144, 157, 162, 171, 176
REFUSED	30	16, 18, 19, 20, 27, 29, 48, 55, 59, 64, 71, 95, 98, 103, 107, 115, 117, 121, 123, 124, 127, 129, 133, 142, 145, 167, 168, 169, 170, 179
R3	5	138, 139, 140, 141, 143
NOT-EXAMINED	3	90, 93, 135
extension	5	187, 188, 189, 190, 192
TOTAL 192
```

## Probes in `tools/methods_audit/`

All are plain Julia scripts that do not load JDyn; each runs in a few seconds.

- `probe_libm.jl` (environment with SpecialFunctions, e.g. a copy of a JDyn Manifest): Julia's elementary functions against glibc's,
  40,000 arguments each. Result (Julia 1.12.7):

```
Julia 1.12.7 vs glibc (libm.so.6)
exp                                  400 of 40000 differ; max 1 ulp
log                                   34 of 40000 differ; max 1 ulp
log10                               5392 of 40000 differ; max 2 ulp
log2                                  44 of 40000 differ; max 1 ulp
sin                                 1280 of 40000 differ; max 1 ulp
cos                                 1287 of 40000 differ; max 1 ulp
tan                                 1461 of 40000 differ; max 1 ulp
asin                                2405 of 40000 differ; max 1 ulp
acos                                2992 of 40000 differ; max 1 ulp
atan                                2235 of 40000 differ; max 1 ulp
sinh                                6762 of 40000 differ; max 2 ulp
cosh                                1080 of 40000 differ; max 1 ulp
tanh                                3064 of 40000 differ; max 3 ulp
asinh                                988 of 40000 differ; max 1 ulp
acosh                               1033 of 40000 differ; max 1 ulp
atanh                               8188 of 40000 differ; max 2 ulp
expm1                               2556 of 40000 differ; max 1 ulp
log1p                               2368 of 40000 differ; max 1 ulp
cbrt                               19276 of 40000 differ; max 3 ulp
sqrt                                   0 of 40000 differ; max 0 ulp
x^y (Julia ^) vs pow                 388 of 40000 differ; max 1 ulp
x^2 (x*x) vs pow(x,2)                 20 of 40000 differ; max 1 ulp
x^y, y=-1.5                          410 of 40000 differ; max 1 ulp
SpecialFunctions.erf                2683 of 40000 differ; max 1 ulp
SpecialFunctions.erfc               2724 of 40000 differ; max 4 ulp
SpecialFunctions.gamma vs tgamma   21757 of 40000 differ; max 4 ulp
SpecialFunctions.loggamma vs lgamma  7896 of 40000 differ; max 2 ulp
normcdf: 0.5*erfc(-x/sqrt2) (both glibc erfc vs SF)  2728 of 40000 differ; max 4 ulp
normpdf JDyn form vs Octave form      15 of 40000 differ; max 192 ulp
nthroot(x,3): JDyn vs Octave (cbrt) 21391 of 40000 differ; max 3 ulp
nthroot(x,5): JDyn vs Octave       11769 of 40000 differ; max 2 ulp
```

- `probe_sum.jl`: Julia's `sum(A; dims=d)` against sequential accumulation (Octave's order).

```
n =     8: columns (dims=1) differ in   0 of 600; rows (dims=2) differ in   0 of 600
n =    16: columns (dims=1) differ in 418 of 600; rows (dims=2) differ in   0 of 600
n =    17: columns (dims=1) differ in   0 of 600; rows (dims=2) differ in   0 of 600
n =   100: columns (dims=1) differ in 481 of 600; rows (dims=2) differ in   0 of 600
n =  1000: columns (dims=1) differ in 564 of 600; rows (dims=2) differ in   0 of 600
n = 10000: columns (dims=1) differ in 596 of 600; rows (dims=2) differ in   0 of 600
```

- `probe_norminv.jl`: the interpreter's `norminv` formula against the statistics package's.

```
1.0e-12     interp: -7.034486910047838       stats-form: -7.034483825301133       rel diff: 4.385178474771976e-7
1.0e-10     interp: -6.3613408896974235      stats-form: -6.3613409024040575      rel diff: 1.9974772869724653e-9
1.0e-8      interp: -5.612001244265855       stats-form: -5.6120012441747935      rel diff: 1.6226186826436635e-11
1.0e-6      interp: -4.75342430882831        stats-form: -4.753424308822903       rel diff: 1.1375441929511574e-12
0.0001      interp: -3.719016485455714       stats-form: -3.7190164854556866      rel diff: 7.403444195093486e-15
0.01        interp: -2.326347874040846       stats-form: -2.326347874040846       rel diff: 0.0
0.05        interp: -1.6448536269514729      stats-form: -1.6448536269514729      rel diff: 0.0
0.3         interp: -0.5244005127080408      stats-form: -0.5244005127080408      rel diff: 0.0
0.5         interp: 0.0                      stats-form: -0.0                     rel diff: NaN
0.9         interp: 1.2815515655446004       stats-form: 1.2815515655446004       rel diff: 0.0
0.99        interp: 2.326347874040846        stats-form: 2.326347874040846        rel diff: 0.0
0.999999    interp: 4.753424308817093        stats-form: 4.753424308817093        rel diff: 0.0
```

- `count_rows.py`: recomputes the counts table from this file (`--renumber` renumbers the rows in order of appearance).
