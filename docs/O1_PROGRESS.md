# Round o1: overnight leftovers (15 December 2026)

Branch `o1` = origin/main f52a85a + origin/m1 + origin/m3. Items in the order of the plan (`overnight-15dec-plan.md`, o1).

## 1. estimate_initial_states_endogenous_prior (DONE; acceptance in the report)

Ported as Dynare 7.2 does (pydyn's `init_states.py` as the guide): `src/init_states.jl` (`InitStates`, `set_init_state`, `get_pstar`,
`_smoothed_initial_state`, `draw_init_state`, `_init_state_endogenous_prior`), hooks in `estimation.jl` (one `init <state>` parameter per
state variable, parameter order vx, vn, cx, cn, init, p; `fval = likelihood - lnpriorendoinitstate - (lnprior - lnpriorinitstate)`; the option
forces `lik_init=2`, `Harvey_scale_factor=0`), `samplers.jl` (slice sampler: set_init_state at every trial point, redraw of the initial
states), `mcmc_driver.jl` / `mcmc_stage.jl` (global-stream draw at the start), `smoother.jl` (smoother with the estimated initial state),
`results_estimation.jl` (`oo_.*.init_state`), `mcmc_diagnostics.jl` / `plots_estimation.jl` (names `INIT_<state>` as `get_the_name.m`).
Refused (clear errors): other samplers than slice, loglinear, conditional_likelihood, dsge_var, heteroskedastic_filter, kalman_algo other than
0/1, diffuse_filter, endogenous_prior, order > 1, filter_initial_state, occbin, missing data, trends, several chains / x0 / previous / rotated slice.

Believed Dynare bug (pydyn id `slice-init-state-missing-ys0`, NOT registered here: needs the main session's agreement):
`slice_sampler.m` calls `set_init_state(theta0, varargin{3:end})` without `ys0` in the `neval(it) > 30` block (the `L = XLB` left-end branch and the
`while (isinf(fxl) || isnan(fxl))` loop inside it); Octave stops there ("'ys0' undefined"). The target file never reaches it. JDyn passes `ys0`
there with a once-per-run warning.

## 2. TeX outputs (DONE)

- `tex_trace_plots` / builtin `generate_trace_plots` (`latex_outputs.jl`): `<fname>/graphs/<fname>_TracePlot_<name>_blck_<k>.tex`, the 10 files of
  `estimation/slice/fs2000_slice_use_prior` bit-identical to Dynare's. The figures themselves are not written by the MATLAB call (use `trace_figures`).
- `dyn_latex_table`, `tex_theoretical_moments` (th_moments, th_var_decomp_uncond, th_corr_matrix, th_autocorr_matrix) hooked into `prior moments`;
  `tex_priors_loader` (`<fname>_Priors.tex`, `prior plot`, graph_format eps = Dynare's default). The 5 files of `gsa/ls2003prior` are identical to
  Dynare's (time stamp aside) in Octave mode.
- Upstream difference found by the call-by-call trace of the one differing digit (a `-0.00` against `0.00` in th_var_decomp_uncond): the prior
  hyper-parameters of the inverse gamma (`inverse_gamma_specification`, bisection on `ig1fun`) differed from Octave's in the 14th digit (3.67921242314050
  against 3.6792124231405694) because Octave's `log` and `gammaln` are glibc's. In Octave mode `_ig1fun` now uses glibc `log` and `lgamma`:
  bit-identical to `bayestopt_.p6/p7`, and the prior mode (hence all the `prior` outputs and the draws that start there) is unchanged elsewhere.
- Prior-moment TeX is written for order 1 theoretical moments only; stoch_simul's TeX tables are not implemented in JDyn.

## 3. accept_scope_jdyn.json (DONE)

Removed the entries that the acceptance run flagged `now-runs`: `estimation/univariate/nls/{dynamicmodel1,dynamicmodel2,staticmodel}`,
`bvar_a_la_sims/bvar_and_dsge`, `kalman_skewed/skew_in_shocks_block` (the pattern `kalman_skewed/*` is now the four files JDyn still refuses), and
the two OSR files (not listed any more; the "osr analytic_derivation" part of the feature text is gone). The other entries' `expect` strings match
the current refusal text (no `other-reason` / `not-a-refusal` flag in the 6592 report).

## 4. r3b: particle/first_spec_MCMC (NOT DONE; analysis only)

See the report. JDyn already has the order-2 generalised IRF (`simulate.jl: irf(dr, impulse; Sigma_e, order, replic, drop, draws, rng)`, with Dynare's
draw layout `randn(long+drop, nxs)` per replic) and order-2 pruned theoretical moments (`moments.jl`). Missing: `posterior_irf` at order 2 (per posterior
draw: the order-2 decision rule, `irf` with `relative_irf` normalisation `SS(:,i)./SS(i,i)/100` and the global-stream draws in Dynare's order), the storage of
`oo_.PosteriorIRF`, and `compute_moments_varendo` at order 2 over the draws. The order-2 solver difference (ghx 2.7e-12, R3_PROGRESS.md) would put any
match at the tolerance class, not at bit level.

## 5. planner-objective-det-shocks-empty-exo-simul (DONE)

Registered with pydyn's id (`dynare_bugs.jl`, README section regenerated). `get_initial_state` tests `all(oo_.exo_simul(1,:)==0)` before reading
`M_.det_shocks`; oo_.exo_simul is 0x0 until a stoch_simul has run: Octave 8.4 stops with `oo_(1,_): out of bound 0 (dimensions are 0x0)` (checked on
a pol_osr_planner variant with a `shocks` block with `periods 1; values 0.1;` and no stoch_simul before `osr`). Default: the period-1 deterministic shocks
are used, with the once-per-run warning; `replicate_dynare_bugs=true` stops with Dynare's message. Reached from `evaluate_planner_objective` and `osr` with
a planner objective. A 1x1 `oo_.exo_simul = [x]` assigned in the .mod file is now honoured (it was a scalar and threw an index error).

## 6. Housekeeping (DONE)

- README: `UseParallel` needs Julia started with several threads (`julia -t auto`).
- `docs/METHODS_AUDIT.md` summary recomputed from the rows by `tools/methods_audit/count_rows.py` (rows 1-179: EXACT 102, FIXED (m1) 21, EQUIV-U 12,
  EQUIV-W 7, SUBST 4, REFUSED 25, R3 5, NOT-EXAMINED 3).
- OccBin inversion filter (`_ivf_rng`): read `replicate_dynare_bugs` from `m.options`, where `dynare(...; replicate_dynare_bugs=true)` never puts it
  (it is in `m.matlab_options`): the replicated path was never taken and the warning said `replicate = false`. Both fixed.
- `@test_broken`: the two left (test_occbin_estimation.jl, OPEN ties of 3 Dec) still fail, so they stay; the m3 one in test_estimation.jl is already a `@test`.

## Results (single-id acceptance, `ACCEPT_TAG=o1`, Octave mode, against `/home/claude/accept_main_6592`)

| id | before (6592) | after |
|---|---|---|
| estimation/slice/fs2000_estimate_initial_states | refused | match |
| estimation/slice/fs2000_slice_use_prior | partial (10 TracePlot tex not produced) | match |
| gsa/ls2003prior | partial (tex files not produced) | match |
| occbin/filter/NKM_calib_smoother | refused (m1/m3 merges move it; the `replicate = false` warning is fixed by this round) | match |
| optimal_policy/OSR/osr_example | match | match |

Tests: `test/test_o1.jl` (new: 25 checks, all pass), `test_dynare_bugs.jl`, `test_optimal_policy.jl`, `test_occbin_estimation.jl` pass. The full suite was not run (machine rule).
