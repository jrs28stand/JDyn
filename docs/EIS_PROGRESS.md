# EIS: `estimate_initial_states_endogenous_prior` ported as Dynare 7.2 runs it (agent "eis", 16 Dec)

Jacob's decision (16 Dec): port the option fully. Every combination that Dynare 7.2 runs with it runs in JDyn and is compared with
Octave; only what Dynare itself refuses (or never finishes) is refused, with Dynare's message.

## Step 1: the restrictions JDyn had (branch base 66b6a0a), classified

Sources: matlab/estimation/{dynare_estimation_init, dynare_estimation_1, initial_estimation_checks, check_posterior_sampler_options,
posterior_sampler_initialization, posterior_sampler_iteration, slice_sampler, rotated_slice_sampler, draw_init_state_from_smoother,
set_init_state, get_init_state_prior, dsge_likelihood, rejection_objective_function, compute_mh_covariance_matrix}.m,
kalman/set_Kalman_starting_values.m, kalman/DsgeSmoother.m, kalman/missing_DiffuseKalmanSmoother{H1,H3}_Z.m,
kalman/likelihood/missing_observations_kalman_filter.m, +occbin/DSGE_smoother.m. "Probe" = a variant of
tests/estimation/slice/fs2000_estimate_initial_states.mod (mh_replic=2) run under Octave 8.4 + Dynare 7.2 (/tmp/eis/probes, probes2).

Key facts from the code:
- With the option, check_posterior_sampler_options.m turns on `draw_init_state_from_smoother` unless `draw_init_state_with_rotated_slice`
  is set; posterior_sampler_iteration.m then stops every slice iteration with
  "draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother" when the objective function is not
  `dsge_likelihood` (dsge_conditional_likelihood_1, dsge_var_likelihood, non_linear_dsge_likelihood, occbin.IVF_posterior).
- dynare_estimation_init.m sets lik_init = 2 before the diffuse-filter check, which then stops with
  "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings".
- dsge_likelihood.m checks `options_.endogenous_prior` before the initial-state branch: with lik_init = 2 it stops.
- bf.mod has no occbin_setup, but the preprocessor calls occbin.set_default_options, which sets likelihood.status and smoother.status:
  the likelihood is the piecewise Kalman filter.

| # | Restriction (where) | Dynare 7.2 (evidence) | JDyn now |
|---|---|---|---|
| 1 | loglinear (estimation.jl, init_states.jl) | runs (its test fs2000_estimate_initial_states_log; probe p_log OK) | runs, bit-identical (p_log) |
| 2 | conditional_likelihood | stops at the first slice iteration: "draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother" (probe p_cl) | same message (mcmc_driver.jl) |
| 3 | dsge_var | same stop (probe p_dv2, first_obs=5) | same message |
| 4 | heteroskedastic_filter | stops at initial_estimation_checks: "operator *: nonconformant arguments (op1 is 6x386, op2 is 2x6)" in lyapunov_solver from init_state_endogenous_prior (dsge_likelihood.m line 845 passes the 3-D Qvec) (probe p_het) | refused with that message |
| 5 | kalman_algo 2 | runs (probe p_ka2) | runs, bit-identical (p_ka2; univariate smoother of the draws ported in Octave's order) |
| 5b | kalman_algo 3, 4, diffuse_filter (#6) | stops: "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings" (probe p_ka3) | same message |
| 7 | endogenous_prior | stops at initial_estimation_checks: "Endogenous prior not supported with non-stationary models" (probe p_ep) | same message |
| 8 | order 2, 3 | the objective is non_linear_dsge_likelihood: the "cannot determine" stop (posterior_sampler_iteration.m). The probe p_o2b stopped earlier for a reason of the model (particle filter: initial covariance of fs2000's states not positive definite, info 201) | the "cannot determine" message at the sampler |
| 9 | filter_initial_state block | runs: the likelihood ignores the block (status true), the unconditional smoother of draw_init_state_from_smoother starts from it (probe p_fis) | runs, bit-identical (with bug filter-initial-state reproduced) |
| 10 | OccBin, piecewise Kalman filter | runs (tests/estimation/slice/bf.mod without its isoctave guard, /tmp/eis/bf1, 17 min) | runs: the 20 slice draws agree to 2.5e-16 (see below) |
| 10b | OccBin, inversion filter | the "cannot determine" stop (probe p_ivf) | same message; Estimation/likelihood (mh_replic=0) run as Dynare's (IVF_posterior ignores the initial states, their uniform priors count) |
| 11 | several chains (mcmc_driver.jl) | runs (probe p_nb2) | runs, bit-identical with Octave's randg replayed (p_nb2) |
| 12 | x0 (JDyn's starting points) | not reachable from a .mod file | taken as given |
| 13 | load_mh_file / mh_recover | runs (probe p_load) | runs, bit-identical |
| 14 | mh_initialize_from_previous_mcmc | runs (probe p_prev) | runs, bit-identical |
| 15 | rotated slice | runs, warning "rotated slice ... tends to be very inefficient", only from a previous MCMC with use_mh_covariance_matrix (probe p_rot3): from the mode it stops on the Hessian reshape (#16) (probe p_rot) | runs, bit-identical (p_rot3; recursive_moments.m and Octave's eig ported for the covariance and its eigenvectors) |
| 16 | slice_initialize_with_mode | stops: "reshape: can't reshape 1x169 array to 9x9 array" (dynare_estimation_1.m line 288: nx leaves out the initial states) (probe p_swm) | bug mode-hessian-init-states: corrected by default, Dynare's message under replicate_dynare_bugs |
| 17 | missing observations (init_states.jl) | runs (probe p_miss2) | runs, bit-identical |
| 18 | observation_trends | runs (probes p_trend, p_trend2) | runs: p_trend2 bit-identical; p_trend (an absurd trend, stderr e_a moves to 1527) see "Noise" below |
| 19 | draw_init_state_from_smoother (or _with_rotated_slice) without the option | stops: "structure has no member 'values'" (get_init_state.m) (probe p_dfs) | same message |
| 20 | draw_init_state_with_rotated_slice (samplers.jl) | runs (probe p_dirs) | runs, bit-identical (get_init_state_prior.m ported) |
| 20b | draw_init_state_with_rotated_slice with another objective (conditional_likelihood, dsge_var, order 2, IVF) | runs a mix: the chain's posterior is the other objective, the initial-state draws use dsge_likelihood and the Kalman smoother | refused (decision for Jacob) |
| 21 | fast_likelihood_evaluation_for_rejection (samplers.jl, refused for every model) | runs (bf.mod, probe p_fast); acts only on the PKF (early stop on max_data_density's bound) | runs (p_fast bit-identical; bf) |
| 22 | use_prior_draws with the option | never finishes: slice_sampler.m fixes thetaprior0's rows of the initial states at their values, no prior draw is valid (probe p_upd killed after 1500 s) | refused (explanation in the message) |
| 23 | analytic_derivation | stops (dynare_estimation_init.m) | same message (unchanged) |

## Step 2: what was ported

- OccBin likelihood (occbin_estimation.jl): the PKF from the estimated period-0 state (a_0|-1 = a with first_period_occbin_update = 1,
  P = 0; T a and R Q R' otherwise), fval = likelihood - lnpriorendoinitstate - (lnprior - lnpriorinitstate) with the base-regime T, R;
  options_.likelihood_base_value (rejection_objective_function.m) with its adjustment for the initial states; the "unconditional" evaluation
  of draw_init_state_from_smoother.m (lik_init = 1, the states off).
- PKF early rejection (occbin_filter.jl): max_data_density (Octave's products, det, inv in Octave mode) and the per-period check.
- draw_init_state_from_smoother.m with OccBin: the rejection check of the unconditional PKF (threshold logpost0 - 10), then the OccBin
  smoother (occbin.DSGE_smoother at lik_init 1), the linear smoother when the check fails (313); the fast rejection in its MH loop.
- slice sampler: fast rejection (slice_sampler.m and rotated_slice_sampler.m), the initial-state branches of the rotated slice,
  draw_init_state_with_rotated_slice (get_init_state_prior.m, rotated draws along the prior's eigenvectors).
- several chains (case 1 of posterior_sampler_initialization.m: init draw on each prior candidate, on the reseeded stream; OccBin's
  brute_force_extra_regime_guess off for the starting points), load_mh_file, mh_initialize_from_previous_mcmc, slice_initialize_with_mode.
- loglinear (set_init_state.m, draw_init_state_from_smoother.m: log deviations, exp(log(ys)+a) for the updates).
- the unconditional smoother of the draws: missing observations (data_index), observation_trends, filter_initial_state, the univariate
  smoother (kalman_algo 2, or a singular forecast-error covariance) in Octave's order.
- smoother (smoother.jl): the univariate smoother with the estimated initial states (P0 = 0); OccBin's classical smoother from the
  estimated initial states (it started from 0: the option was silently not acted on there).
- use_mh_covariance_matrix: Dynare's recursive_moments.m; the rotated directions with Octave's eig in Octave mode.
- the mode file is used when no sampler runs (check_posterior_sampler_options.m only runs with mh_replic or load_mh_file).

## Dynare bugs registered (JDynCore/src/dynare_bugs.jl; corrected by default, reproduced under replicate_dynare_bugs)

- `mode-hessian-init-states` (new): dynare_estimation_1.m reshapes the Hessian at the mode with nx = nvx+nvn+ncx+ncn+nsx+np, leaving out
  estim_params_.nendoinit: every mode_compute > 0 with cova_compute stops (probe p_swm).
- `draw-init-state-loglinear-rw-center` (new): draw_init_state_from_smoother.m line 314 sets the random-walk centre to a level deviation
  under loglinear (lines 216-220 use logs).
- `slice-prior-draws-rejection-theta` (new): slice_sampler.m line 146 evaluates the current point, not the prior draw, with
  use_prior_draws and fast_likelihood_evaluation_for_rejection.
- reused: `slice-init-state-missing-ys0` (also reached by the rotated draw_init_state_with_rotated_slice branch, line 359),
  `filter-initial-state` (draw_init_state's unconditional smoother), `mcmc-estimated-params-bounds`.

## Noise (traced)

- bf.mod: all 1103 likelihood evaluations of the 20 draws are at the same points as Octave's (parameter vectors within 1.3e-16); the
  values agree to 3.3e-9 except call 149 (2.6e-7 before, 3.0e-7 after the Octave-exact max_data_density), an evaluation rejected early
  (log posterior 424 against a threshold of 651): Octave's PKF output for that call (kf149.mat) has the same rejection period (5) and
  bit-identical bound terms for periods 6-100; the difference starts in the PKF's period 2 (2.2e-10) and grows with v'F^-1 v (~300) in
  the binding periods 3-5. JDyn's PKF (occbin_filter.jl `_update_multi`, the occbin solver's regime matrices) does not use Octave's operation
  order; this is the case for every OccBin likelihood in JDyn. No accept/reject decision differs (the chain is the same).
- p_trend (observation trend 0.001 on gy_obs, which the data do not have: the sampler moves stderr e_a to 1527): the third unconditional
  smoother call (LSM 2, at stderr e_a = 1527) returns negative smoothed variances in Octave (-1.28e6) and in JDyn (-1.41e6): the state
  covariance there has entries 1.9e10 and 1.7e-5 (an eigenvalue -1.3e-6, condition beyond 1e15); calls 1 and 3 are bit-identical. The
  outputs are rounding at that point; the operation inside the smoother where they part was not isolated. With a trend the data allow
  (p_trend2, 1e-5) the chain is bit-identical.

## Not done / open

- The posterior stage of bf.mod (prior_posterior_statistics with OccBin's smoother per draw, and posterior distributions of
  filter_covariance / smoothed_state_uncertainty) stays refused, as before this round, for every model ("posterior IRFs, moments,
  smoothers and forecasts with OccBin are not supported"; "posterior distributions of filter_covariance / smoothed_state_uncertainty are
  not implemented"): separate features, not specific to the option. bf.mod's MCMC runs and matches; the run then stops there.
- Decisions for Jacob: (a) refuse or port draw_init_state_with_rotated_slice with an objective other than dsge_likelihood (#20b, a mix
  in Dynare); (b) the three new bug ids above; (c) OccBin likelihood.restrict_state_space = false with the option is refused: Dynare 7.2
  writes the initial states at the restricted positions (bayestopt_.mf0) into the full state vector.

## Tests

test/test_eis.jl (new): bf.mod's chain against Octave's; the OccBin classical smoother with estimated initial states; eleven combinations
bit for bit (p_log, p_fast, p_dirs, p_fis, p_ka2, p_trend2, p_load, p_prev, p_rot3, p_miss2, p_nb2 with randg replayed); Dynare's
messages; the three new bug ids in both settings. References: test/ref_eis. OBC tests (test_obc_estimation, test_obc_formulation,
test_obc_horizon, test_occbin_memo): `allow_unsupported=true` removed from the bf.mod calls (the option switched off explicitly for
bf.mod, whose tests evaluate the filters at pydyn's 5-parameter vectors).

## Log

- 16 Dec: bf.mod under Octave with the `if ~isoctave` guard removed (mh_replic=20 kept: sub_draws=10 needs 10 draws after mh_drop=0.5):
  runs to the end in 17 min (/tmp/eis/bf1). Traced copy (shadow wrappers of dsge_likelihood, draw_init_state_from_smoother,
  occbin.DSGE_smoother, DsgeSmoother, with an mlock'ed store): /tmp/eis/bft.
- JDyn's initial log posterior of bf.mod: 573.5022029524675 (Dynare prints 573.5022).

## Complex intermediate values (added to the round by Jacob, 16 Dec): JDyn level with pydyn

Written during the acceptance-sweep PAUSE (no execution yet; to be run after RESUME):
- JDynCore/src/octave_mode.jl: the complex evaluation (`_OC`, Octave 8.4 scalar semantics) is no longer Octave-mode only. `_ensure_octave_m`
  makes the MATLAB-output model files on demand in the default mode (second preprocessor run, arguments recorded by `run_preprocessor` in
  `_PP_ARGS`); `_oc_steady_state`, `_oc_static_resid`, `_oc_dynamic_g1` evaluate steadystate.m / set_auxiliary_variables.m /
  static_resid.m / dynamic_g1.m with `_OC` values (steadystate.m and set_auxiliary_variables.m now accept every function the model files
  do; a function without a complex version falls back to the real verdict); temporaries sized from the files. `_octave_complex_reject`
  (estimation and prior draws, Octave mode only) is replaced by the checkpoints below.
- src/steady.jl `_dynare_ssm_steady`: evaluate_steady_state_file.m / evaluate_steady_state.m for the steady_state_model block in both modes:
  24 and 23 (parameters), 19 (residuals'*residuals, NaN ignored by max, complex residuals through the complex evaluation), 22 (NaN), 21 (sum of
  the squared imaginary parts, the real part kept below 1e-7). A steady-state file or function: 19 with residuals'*residuals and 22 in
  Dynare's order (they were a code-less "not found").
- src/perturbation.jl `first_order` -> `_dynare_jacobian_check`: stochastic_solvers.m's 10 / 6 (squared imaginary parts, column by column) /
  8 where the real Jacobian is not finite; a complex Jacobian with imaginary parts below 1e-15 is replaced by its real part.
- estimation.jl / prior_command.jl: the codes and penalties as dsge_likelihood.m takes them (19, 20, 21, 23 and 3, 4, 5, 6 penalised by info(2)).
- model(block): a block function that computes a complex number was already refused (src/block_mfile.jl).
- The once-per-run warning on complex intermediate values (model.jl) is dropped, as pydyn has none; README ("Complex intermediate values in
  model code") and METHODS_AUDIT row 157 rewritten.
- Not done: pydyn's "loglinear: residual test redone in complex" (the 26 check is before the Jacobian, as resol.m); pydyn's reply note
  (claude/pydyn-reply-to-jdyn-16dec-am.md) was not available locally, so that item was not checked against it.
- Tests: test/test_complex.jl with test/ref_complex (cplx1.mod, cplx2.mod; make_ref.m produces octave_info.mat, to run after RESUME).
- After RESUME: make_ref.m run under Octave 8.4 (octave_info.mat); test_complex.jl 17/17 in Octave mode and in the default mode.

## stack_solve_algo=7 with controlled paths (added to the round by Jacob, 16 Dec 10:56)

Sweep on 0bf9e24: deterministic_simulations/ramst_pf_controlled_paths_ssa7 refused ("... with stack_solve_algo=7 (solve_stacked_problem.m's
controlled_paths_wrapper) is not ported"), ramst_pf_controlled_paths_check WRONG (exo_simul 0.566 away).
- (a) Ported: `_pf_solve_stacked_problem` (src/perfect_foresight.jl) runs solve_stacked_problem.m's third branch. The unknowns z take, in each
  controlled period, the endogenized exogenous values in the exogenized endogenous places; `controlled_paths_wrapper` (put z into the exogenous
  paths, the controlled values into y, `perfect_foresight_problem`, then `controlled_paths_substitute_stacked_jacobian` = the existing
  `_pf_cp_substitute`) goes to the round-m1 `_dynare_solve` dispatch with options_.solve_algo; after the solve the exogenous paths are written
  back and the controlled values put into the endogenous paths; maxerror from the wrapper's residuals at the solver's z (Dynare's `res`).
  perfect_foresight_solver_core.m's error for linear_approximation + stack_solve_algo=7 + controlled paths added (it was missing).
- (b) What Dynare does with _results.mat when a run stops: the driver's `save(..._results.mat)` is its last statement and dynare.m only rethrows
  (no try/catch saving anything), so a run that errors writes no _results.mat (a stale one from an earlier run stays). JDyn already did the same
  (`save_results_mat` only after the file ran; checked: a refused run leaves none). The WRONG verdict came from the next file instead:
  `S7 = load('..._ssa7_results.mat')` on a missing file was an `Unsupported` statement, which JDyn's MATLAB layer skips (the variable tainted),
  so the check skipped its `if ... error(...)` tests and reported the file as run, with the steady-state exo_simul. Fixed: under dynare() a
  `load` of a missing file (function and command forms) is Octave's error "load: unable to find file <name>", which stops the file as in
  Dynare; while a file is only loaded (no execution) it stays `Unsupported` (the file may be written by a run that has not happened yet).
- Evidence: the four ids in one call (ACCEPT_TAG=eis, /home/claude/accept_eis_before, run on the port): 4 match, all bit-identical. Reproduced
  the check problem (ssa7 made to refuse, then the check): before the fix the check ran "ok" with exo_simul all ones; after it the check
  stops on "load: unable to find file ramst_pf_controlled_paths_ssa7/Output/...".
- Tests: test_m1.jl "stack_solve_algo=7 with controlled paths": test/ref_m1/pf/cp7 (cp7.mod = the ssa7 test with solve_algo=a; make_ref.m;
  octave_cp7.mat) for solve_algo 0 1 2 3 4 9, endo_simul and exo_simul bit for bit; the linear_approximation error with Octave's message and no
  _results.mat; the load error (28/28).
