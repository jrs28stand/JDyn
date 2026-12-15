# m3 progress (methods-audit fixes, numerics), branch `m3` from main f52a85a

Rule (Jacob): where Dynare picks a numerical method JDyn runs it exactly, or an approved equivalent with a once-per-run warning, or refuses.
Test file: `test/test_m3.jl` (references in `test/ref_m3/`, generators `gen_*.m`, Octave 8.4 + Dynare 7.2).

| Item | What | State |
|---|---|---|
| 1 | glibc elementary functions through cached `dlsym` pointers (`glibc_math.jl`) in the interpreter, compiled residuals/derivatives and the steady_state_model module; normpdf in Octave's operation order; nthroot with the correction step; Julia fallback with a once-per-run warning | done, bit-identical to Octave |
| 2 | `quantile_r5` = quantile.m method 5 | done, bit-identical |
| 3 | `_octave_fzero_full` = fzero.m (bracket, TolX, MaxIter, MaxFunEvals, FunValCheck; OutputFcn and complex values refused), used by the builtin and every caller | done, bit-identical (276 cases) |
| 4 | interpreter `norminv` = `_o_norminv` | done |
| 5 | interpreter `\` and `/` = Octave's dense dispatch (LU + rcond warning, gelsd, `(b.'\a.').'`) | done, bit-identical |
| 6 | filtered theoretical moments through FFTW.jl | done; not bit-identical (bundled FFTW build), bound 4 eps, measured 2 eps |
| 7 | unseeded gamma/beta/inverse gamma/Weibull prior draws from Distributions.jl, once-per-run warning | done |
| 8 | robust linear solve: `A\b` = Octave's sparse dispatch with dmsolve (singular case); Krylov steps and the `incomplete_lu` replacement named in once-per-run warnings | done |
| 9 | `lik_init` 4 (MatrixEquations `ared`, warned) and 5 in `dsge_likelihood` and the smoother; `initial_estimation_checks` reads `options_` | done; likelihood bit-identical to Octave in octave-exact mode |
| 10 | csminwel NumgradAlgorithm 2, 3, 5, 13, 15 | done, bit-identical |
| 11 | `mode_compute=6` (gmhmaxlik), TaRB block optimisers 1, 2, 3, 7, 8, 9, 10, 101, `osr` opt_algo 2 and 101 | done; gmhmaxlik bit-identical |
| 12 | complex intermediate values: announced once per run (NOT a hard error: see decisions); `analytic_derivation` with a parameter-changing steady-state file refused | done, with one deviation |
| 13 | README section, METHODS_AUDIT rows, warnings for B25 (hp_filter) and B26 (Gauss-Hermite), UseParallel a no-op outside fmincon (B27) | done |

Findings
* `fs2000_ns_lik_init_2/3/5` were refused on main f52a85a (not by m3): `initial_estimation_checks` solved with options_ not applied
  (`check(nocheck)` lost, error 19). Fixed by running it under `_with_options` as `dynare_estimation_init` does.
* `numgrad5_.m` does not restore x(i) (believed Dynare bug; reproduced, no registry id added).
* `gmhmaxlik.m` restarts every outer pass from the initial point and initial mean (OldPostMode and MeanPar never updated): kept as Dynare has it.
* `dsge_likelihood.m` case 5 builds `Harvey_scale_factor*eye(nunit)` and writes the stable block with Octave's growing assignment; kept (an error when the result is not np x np).

Tests (single files, one at a time, none of the full suite): test_m3 (778), test_matlab, test_octave_quantiles, test_compile, test_fidelity1/4/5,
test_analytic, test_r4, test_r6, test_moments, test_parity5, test_samplers, test_estimation (2266), test_gaps_ep, test_ports1/2,
test_parity_moments3, test_moments_order2: all pass. Reference/test changes: test_estimation `lik_init=4` refusal now `lik_init=6`;
its `@test_broken` (rho on the qz criterium) passes since the compiled code calls glibc (now `@test`); test_parity5 `osr(opt_algo=2)`
refusal now `opt_algo=12`; test_r4 UseParallel outside fmincon is a no-op (B27). No tolerance was relaxed.
Acceptance (single ids, vs /home/claude/accept_main_6592): kalman/lik_init/fs2000_lik_init_4 and _5 ran ok; the ns ids were killed by OOM
(see the report): to be re-run once the main suite has finished.
