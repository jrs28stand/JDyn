# Round m1: methods-audit fixes (section A of jdyn-methods-audit-decisions-15dec)

Rule (Jacob): where Dynare picks a numerical method JDyn runs it exactly, or runs an approved equivalent with a once-per-run warning,
or refuses clearly; never a silent substitution. Tests: `test/test_m1.jl` (Octave 8.4 references in `test/ref_m1`).

## Done
1. `solve_algo` dispatch (`_dynare_solve`): 0 Octave fsolve port, 1/12 solve1, 3 csolve, 6 newton_solve, 7/8 GMRES/BiCGStab (equivalent, warned),
   5/11/10 Dynare's errors, 2/4/9/13/14 as before. Applies to steady, block steady, Ramsey steady state, purely backward/forward/static PF, ep.solve_algo.
   Reset-to-4, Newton polish and NLsolve fallback are gone for the dynare driver (kept only for the plain Model API algo 4, row 189).
   Steady states solved numerically are accepted on the solver's own error flag, as Dynare does.
2. `stack_solve_algo` / `ep.stack_solve_algo`: 4/5 Dynare's error, 7 = `solve_stacked_problem`, 8-10 refused.
3. `fminsearch`/`fminunc`/`fmincon` interpreter builtins and PAC nls (fmincon, fminsearch) on the Octave ports; `lsqnonlin` refused; `_pe_lm` removed.
4. Estimation honours `qz_zero_threshold`, `use_univariate_smoother_if_singularity_is_detected`, `solve_algo`, `aim_solver`; QZ-only statements
   (forecast, conditional_forecast, extended_path, occbin, shock decompositions...) run AIM when `options_.aim_solver` is set (Dynare: resol task 0); `check` keeps QZ (task 1).
5. Bug id `osr-initial-check-vector-info` (registry, README regenerated); `check` continues on info 5 and stores `oo_.dr.eigval`.
6. `_SO_TRACE` removed.

## Open
- (closed) solve_algo=0 inside stack_solve_algo=7 was 3.2e-14 off because fsolve_octave densified the sparse Jacobian; it now follows fsolve.m for a sparse Jacobian (no updating, no QR, sparse backslash) and is bit-identical to Octave.
- Block steady with solve_algo 6-8 stays refused (`solve_one_boundary` not ported). Controlled paths with stack_solve_algo=7 refused. Stochastic EP with ep.solve_algo != 9 refused (row 59).
- `check` on info 5 end to end not exercised (no small model found that fails the rank test while passing the BK counts).
- AIM actually being used inside estimation was not separately instrumented (the decision rules agree with QZ).

## Verification
- test/test_m1.jl passes (steady dispatch for 12 algos bit-identical to Octave 8.4; block steady csolve; Ramsey errors; stack-7 PF; fmin* builtins; estimation options; osr bug id; _SO_TRACE gone).
- Existing test files run one at a time after the changes: only stale assertions failed (test_r6 osr, test_review "does not act on solve_algo"), updated with comments; test_matlab corpus ramst_solve_algo_0 needed `fsolve_options` AutoScaling wired for algo 0 (fixed).
- Single-id acceptance (before = main_6592, after = m1): 18 ids in steady_state, solve_algo_12_14, ep, OSR, Ramsey all match -> match; rbc_det and rbc_det_stack_solve_algo_7 (+ exo_lag, exo_lead) match -> match, after two fixes: stack_solve_algo=7 with solve_algo=10 takes the lmmcp path, and the driver passes options_.solve_algo as a keyword (the model-level merge of repeated solver statements gave the first the last one's solve_algo; harmless while solve_algo was ignored).
