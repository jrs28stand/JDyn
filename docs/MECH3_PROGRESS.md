# mech3 progress log

Branch `mech3` (from main b29eb13). Part A mechanical fidelity, Part B ports. Tests: test/test_mech3.jl.

## A1 vector norm  (DONE)
`_onorm` (liboctave norm_accumulator_2) was already bit-exact (0 differences in 20,000 random vectors against Octave 8.4; Julia's `^2`
is x*x). It now writes `r*r` explicitly. The Julia `norm` (a different scaling) differs from Octave's in 40 % of random vectors: the Octave-path
callers that used it now use `_vnorm` (= `_onorm` for vectors): steady.jl (dogleg / trust region), steady_algos.jl, extended_path.jl,
occbin_filter.jl (csolve), kalman.jl (the diffuse `norm(QT*ST) < 1e-8` tests), perfect_foresight.jl (lmmcp), optimal_policy.jl, samplers.jl
(multimodal directions); the interpreter's `norm(v)`, `norm(v,2)` and `norm(A,'fro')` too. Not touched: obc*.jl (not Dynare code),
the Julia-only linear solvers of perfect_foresight.jl.

## A2 glibc scalar functions  (DONE)
The interpreter (hence parameter expressions, `filter_initial_state`, `observation_trends` coefficients, any .m function such as
fsdat_simul_logged.m) now uses glibc `exp`, `log`, `log2`, `log10` and `pow` as Octave does, and Octave's `elem_xpow` rule: an array `.^ 2`
is x.*x, `.^ -1` is 1./x, every scalar power (also `x^2`) is `pow`. Also: dseries `log`/`exp`, `logdata` (log of the data under
loglinear), `filter_initial_state` under loglinear. No measurable cost (a ccall per element; the model functions already did this).
Evidence (test_mech3.jl, 4,000 values from Octave 8.4): Julia's own functions differ from Octave's in 45 of exp, 3 of log, **751 of log10**,
42 of x.^y, 3 of x^2; all equal now.

## A5 silently ignored options  (DONE)
- `lyapunov=doubling` / `square_root_solver` were accepted as harmless in `estimation` and run as Schur. Now honoured (likelihood Pstar and
  the estimation-driven smoother): `lyapunov_solver` (src/octave_mode.jl) in Dynare's precedence. Doubling = the disclyap_fast MEX file's operations
  (dgemm, dgemm beta=1, maxval, exit test after the first sweep; Octave mode); square root = `R*chol(Q,'lower')`, SLICOT SB03OD from the
  system libslicot (dlmopen with the reference LAPACK), `P = R_P'*R_P`. `lyapunov_doubling_tol` honoured. `lyapunov_fp` stays refused.
  Evidence (test_mech3.jl): disclyap_fast_octave and lyapunov_srs equal Octave's `disclyap_fast` / `dlyapchol` bit for bit on 3 random systems;
  the log posterior of Dynare's fs2000_lyap runs (doubling and srs) evaluated at Dynare's own mode equals Dynare's log_density exactly (diff 0.0).
  Not equal: the csminwel end point (1e-5 relative) - optimiser end point, not the Lyapunov solve.
- `markowitz` in `steady` / `check` (read only by Dynare's bytecode sparse solver, solve_algo=5, which JDyn does not run): any value other than
  the default 0.5 is refused (it moves Octave's steady state by 1.2e-13).
- Duplicate `_glog10` removed from solvopt_dynare.jl (octave_arith.jl has it; duplicate methods break precompilation).
