# smallfix progress log

Branch `smallfix` (from main 7aa4fd7).

## Task 1: OBC "horizon too short" long-run check
- `ho_long_run_gaps` and `ho_annotate_horizon` (src/obc_ho.jl), ported from pydyn's `long_run_gaps` / `annotate_horizon`. They work for `ObcHO` (LCP formulation) and `ObcHORegime` (regime formulation).
- Called in the failure path of `obc_ho_simulate` and `obc_hor_simulate`: a `:horizon_too_short` `ObcError` whose bound still binds at the end of the expected path and at the risky mean or the steady state gets the pydyn wording appended to its message. Status, period and `detail` are unchanged; the classification in obc_cubature.jl / obc_filter.jl is untouched; results unchanged.
- Test: test/test_obc_ho.jl, "horizon_too_short: the long-run check ..." (NK model with the bound 2e-5 below the steady-state notional rate: fine at order 1, order-2 risky mean beyond the bound; both formulations; no note when the path leaves the bound).
- docs/OBC_DYNAREOBC_DIFFERENCES.md: one sentence under class (b).

## Task 2: MATLAB driver gaps
- Dynare 7.2's `resol` is `[dr, info, params] = resol(check_flag, M_, options_, dr_in, endo_steady_state, exo_steady_state, exo_det_steady_state)` (stochastic_solver/resol.m), not the older `[dr, info, M_, oo_]` form; implemented as 7.2 has it. It does not store `dr` in `oo_` (the caller assigns it, as in Dynare) and recomputes the steady state at `M_.params`.
- `osr.run(M_, options_, oo_, var_list, params)`: `osr!` gained a `param_names` keyword. Legacy `i_var, W` refused.
- `conditional_forecasts.run(...)` with the 8 arguments the preprocessor writes.
- `perfect_foresight_solver` second output `ts` (dseries, `_simulated_dseries` in results.jl).
- `dynare` in a driver leaves `estim_params_` and `bayestopt_` as `[]` when no estimation filled them (Dynare declares them global), so calls that pass them work.
- Fix: `M_.osr` (param_names, param_indices) survived the end-of-file rebuild of `M_` only now; it was dropped before.
- Tests in test/test_matlab_driver.jl: resol (+ BK failure info), dseries, osr.run, conditional_forecasts.run, dynare_estimation, evaluate_smoother('calibration'), occbin.solver, discretionary_policy, each against the same computation from the .mod file.
