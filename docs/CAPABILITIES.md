# Capabilities and their evidence

What JDyn (Julia port of Dynare 7.2) does, per area, with the test files and acceptance ids behind each claim and the caveats. Style of
pydyn's `docs/CAPABILITIES_EVIDENCE.md`. Written 22 December 2026 on branch `small`.

## What the acceptance numbers mean

Source: the acceptance run of main at 1573b35 (`/home/claude/accept_main_1573b35_new/report.md`): **634 match, of which 317 bit-identical**
and 317 within their tolerance class; 0 partial, 0 refused, 0 wrong; 60 dynare-failed, 28 xfail, 12 no-comparison; 734 compared;
113 excluded. Later commits are not covered by these figures.

- That run is the **testing standard, not the user's default**: Octave mode (`JDYN_OCTAVE_EXACT=1`), Dynare's bugs reproduced
  (`replicate_dynare_bugs=true`), Octave's random numbers. It is not evidence about the default mode: files with their own checks can stop
  there. Traced on 22 Dec (details in `SMALL_PROGRESS.md`): `model-inversion/bk-1/solow_ces`, `model-inversion/bk-2/solow_ces` and
  `occbin/model_irrcap_twoconstraints/dynrbc` (with `dynrbc_0_std_shocks`) depend on the random draws and fail in Dynare too with other draws;
  `particle/dsge_base_gf` fails because JDyn corrects the bug `gf-weight-floor` (Dynare without the floor fails the same way). This is not a
  full check of the default mode.
- `dynare-failed`, `xfail` and `no-comparison` files have no Dynare numbers to compare with and are no evidence.
- A `match` means every stored field of `oo_`, `M_`, `options_` that the comparator checks agreed within its class; not bit for bit.
- "`folder/` (n match)" below counts all acceptance ids under that folder; it shows that files of the area match, not that every option of
  the area is covered.
- Tests named below compare with Dynare/Octave values unless the caveat says otherwise; many are ports of pydyn's tests with its
  references. Naming a test says the file exists and concerns the capability; **the tests were not re-run to write this page**.

## 1 Model input

| capability | evidence | caveats |
|---|---|---|
| Dynare 7.2 preprocessor, `.mod` files, macro processor, on-the-fly declarations, equation tags, `model_info` | acceptance `macro_processor/` (2 match), `on-the-fly/` (6 match), `equation_tags/` (3 match), `model_info/` (3 match), `preprocessor_checks/` (3 match; 3 xfail) | `preprocessor_checks` xfail files are Dynare's own expected failures and say nothing about JDyn |
| `shocks`, `initval`/`histval`, model-local and auxiliary variables | acceptance `histval_initval_file/` (4 match; 2 dynare-failed, 1 no-comparison), `auxiliary_variables/test1`, `smoother2histval/fs2000_simul`; `test/test_auxiliary.jl` |  |
| `external_function` in the model block | acceptance `external_function/` (10 match); `test/test_parity_external.jl` |  |
| Data files: `.m`, `.mat`, `.csv`, `.xlsx`; `xls_sheet`, `xls_range`; `data(...)` with dates | acceptance `data/mod1a`, `recursive/ls2003_bayesian_xls`, `recursive/ls2003_bayesian_csv`; `test/test_datainputs.jl`, `test/test_gaps_data.jl` | old binary `.xls` is not read (Octave does not read it either). Where `data(...)` differs from Dynare: README |
| `dates` and `dseries` objects, including `save`/`load` | acceptance `dates/` (2 match); `test/test_dseries.jl`, `test/test_dsave.jl`, `test/test_parity2_dseries.jl` | not every dseries method is implemented (an unknown one is refused) |
| `write_latex_*` (dynamic, static, original and steady-state model, definitions, parameter table), `stoch_simul(TeX)`: the tables of shocks and moments, `collect_latex_files`; not the prior table, the estimation tables and the loaders of figures | `test/test_o1.jl`, `test/test_audit2_b.jl` | the acceptance folder `TeX/` is dynare-failed: no acceptance evidence |

## 2 MATLAB code in `.mod` files

| capability | evidence | caveats |
|---|---|---|
| Interpreter for a subset of MATLAB: control flow, matrices, N-d arrays, cells, structs, strings, user `.m` functions | `test/test_matlab.jl`, `test/test_gaps_interp.jl`, `test/test_compile.jl` | a subset: unsupported constructs raise an error, or are skipped with a warning only where they cannot write `M_` or parameters (`docs/WORKING_RULES.md`) |
| Value semantics of `oo_` as read from MATLAB code | `test/test_interp_oo_values.jl` | new on branch `small`; not in the accepted run |
| Octave's `rand`, `randn`, `randi`, `randperm`, `rng` | `test/test_gaps_interp.jl`, `test/test_gaps_backward.jl` | compared with Octave 8.4, not MATLAB |
| Driver scripts that call Dynare (`run_matlab`) | `test/test_matlab_driver.jl` |  |
| Plots from `.mod` MATLAB code and Dynare's figures | `test/test_matlab_graphics.jl`, `test/test_plots.jl`, `test/test_plots_auto.jl` | data behind panels is compared; appearance is not. The acceptance run compares no figures |

## 3 Steady state

| capability | evidence | caveats |
|---|---|---|
| `steady_state_model`, numerical `steady`, `_steadystate.m` | acceptance `steady_state/` (14 match; 1 xfail); `test/test_parity_steady.jl` | `steady_state/` includes 1 xfail |
| `<mod>_steadystate.jl` (JDyn extension) | `test/test_steadystate_jl.jl` | no Dynare equivalent |
| `solve_algo` 9, 12, 13, 14; `solve_algo=0` (port of Octave `fsolve`) | acceptance `solve_algo_12_14/` (12 match), `steady_state/example1_trust_region`, `steady_state/example1_block_trust_region`, `steady_state/ramst_solve_algo_0`; `test/test_parity_steady.jl`, `test/test_r6.jl` | which values run, are refused, or are equivalents: `docs/METHODS_AUDIT.md` section 1 |
| Homotopy | acceptance `steady_state/homotopy/homotopy1_test`, `steady_state/homotopy/homotopy2_test`; `test/test_parity_homotopy.jl` |  |

## 4 Perfect foresight and extended path

| capability | evidence | caveats |
|---|---|---|
| Deterministic simulations: stacked Newton, linear approximation, lead/lags, purely backward/forward/static | acceptance `deterministic_simulations/` (72 match; 2 dynare-failed, 2 xfail); `test/test_perfect_foresight.jl` | 2 dynare-failed, 2 xfail in the folder |
| Homotopy in simulations, expectation errors (`learnt_in`), controlled paths | acceptance `deterministic_simulations/homotopy`, `deterministic_simulations/pfwee_learnt_in`, `deterministic_simulations/ramst_pf_controlled_paths`, `deterministic_simulations/ramst_shock_paths_controlled` |  |
| `lmmcp` / mixed complementarity | acceptance `lmmcp/` (8 match), `ep/rbcii_MCP` | PATH (`solve_algo=11`) is not available, as under Octave |
| `model(block)` and `model(bytecode)` (Dynare's MEX file compiled unchanged) | acceptance `block_bytecode/` (5 match); `test/test_blocks.jl`, `test/test_bytecode.jl` | some `solve_algo` / `stack_solve_algo` values are refused with these (METHODS_AUDIT rows 16, 18, 19, 43). Needs the MEX build (README) |
| Extended path, including stochastic (tree, quadrature, unscented) | acceptance `ep/` (13 match; 1 dynare-failed, 3 xfail); `test/test_gaps_ep.jl`, `test/test_r2.jl` | 3 xfail and 1 dynare-failed in `ep/`; order > 0 solves with `ep.solve_algo` 9 or 10 (LMMCP), not 11 (PATH) |

## 5 Local solution, simulation, moments

| capability | evidence | caveats |
|---|---|---|
| Order 1: decision rules (QZ), IRFs, simulation, theoretical and simulated moments | acceptance `decision_rules/` (16 match), `stochastic_simulations/` (15 match), `irfs/` (1 match); `test/test_first_order.jl`, `test/test_moments.jl` |  |
| `aim_solver` (port of Dynare's AIM) | acceptance `AIM/` (10 match), `AIM/ls2003_2L2L_AIM`; `test/test_m2.jl` |  |
| Order 2 (Dynare's `dyn_second_order_solver.m` with `gensylv`), pruning | acceptance `stochastic_simulations/pruning/` (4 match), `decision_rules/second_order/ds1`; `test/test_m2.jl`, `test/test_moments_order2.jl` | without the MEX build a dense solve is used, with a warning |
| Order 3 and above (Dynare's C++ k-order library), simulation and GIRFs | acceptance `decision_rules/third_order/FV2011`, `decision_rules/k_order/burnside_k_order`; `test/test_korder.jl`, `test/test_r2.jl` | needs the k-order library build (README) |
| `dr=cycle_reduction` / `logarithmic_reduction`, also kept in options_ by the commands that follow | acceptance `decision_rules/first_order/walsh`; `test/test_r5.jl`, `test/test_command_sequences.jl` | `identification` and `extended_path` after it are refused |
| `loglinear`, `varexo_det`, `differentiate_forward_vars`, epilogue | acceptance `loglinear/` (6 match), `differentiate_forward_vars/` (1 match), `epilogue/` (1 match); `test/test_parity_varexo_det.jl` |  |
| Model inversion and backward models | acceptance `model-inversion/` (25 match), `stochastic-backward-models/` (3 match); `test/test_gaps_backward.jl` | these acceptance matches are in Octave mode with Octave's random numbers; the two `solow_ces` files stop on their own draw-dependent check in the default mode (see above) |
| Commands and MATLAB lines that share `options_` | `test/test_command_sequences.jl`: 54 files against Dynare under Octave | a loglinear solution that fails (a steady state that is not positive) stops the file with the reason, also under `noprint`; Dynare goes on without the results |
| Conditional variance decomposition; posterior theoretical moments | acceptance `conditional_variance_decomposition/` (2 match), `moments/fs2000_post_moments` |  |

## 6 Estimation

| capability | evidence | caveats |
|---|---|---|
| Priors, Kalman likelihood, mode finding, Metropolis-Hastings, data handling | acceptance `estimation/` (32 match; 11 dynare-failed, 30 excluded, 1 no-comparison, 10 xfail), `fs2000/` (7 match; 1 dynare-failed); `test/test_estimation.jl` | `estimation/`: 11 dynare-failed, 10 xfail, 1 no-comparison |
| `mode_compute` 1-5, 7-10, 101, 102 | acceptance `optimizers/` (14 match; 1 dynare-failed), `gradient/` (5 match); `test/test_optimizers.jl`, `test/test_optimizers_exact.jl` | 1 dynare-failed in `optimizers/` (`fs2000_6`); `gradient/` covers the numerical-gradient variants |
| `mode_compute=6` | `test/test_m3.jl` |  |
| Kalman filter and smoother variants: diffuse, univariate, `lik_init`, `filter_step_ahead`, `heteroskedastic_filter`, initial states | acceptance `kalman_filter_smoother/` (27 match; 1 dynare-failed), `kalman/` (19 match; 1 no-comparison), `filter_step_ahead/` (3 match), `kalman_initial_state/` (4 match; 1 xfail), `estimation/heteroskedastic_shocks/fs2000_het`; `test/test_r4.jl` | `lik_init=4` is an equivalent method (MatrixEquations.jl), warned |
| Estimated initial states with an endogenous prior | acceptance `estimation/slice/fs2000_estimate_initial_states`, `estimation/slice/bf`; `test/test_eis.jl` |  |
| Samplers: random-walk MH, TaRB, independent MH, slice, HSSMC; `mh_recover` | acceptance `estimation/MH_recover/` (6 match), `estimation/TaRB/fs2000_tarb`, `estimation/independent_mh/fs2000_independent_mh`, `estimation/hssmc/dsge_base_hssmc`; `test/test_samplers.jl` | DSMH has no acceptance evidence (`estimation/dsmh/dsge_base_DSMH` is dynare-failed); chains equal Dynare's only with Octave's random numbers |
| DSGE-VAR, endogenous prior | acceptance `dsge-var/` (3 match); `test/test_dsge_var.jl` |  |
| Analytic derivatives (score, Hessian) | acceptance `analytic_derivatives/` (2 match; 1 dynare-failed, 2 excluded); `test/test_analytic.jl` | refused when a steady-state function changes parameters (mode -2) and with `lik_init=4` |
| Nonlinear (particle) filters at orders 2 and 3: sis, apf, cpf, gf, gmf, nlkf | acceptance `particle/` (12 match; 1 dynare-failed, 1 excluded, 2 xfail); `test/test_r3.jl`, `test/test_nonlinear_estimation.jl` | online (Liu-West) excluded; pruned filters at order 3 refused. apf, cpf, gf, gmf, nlkf corrected by default, missing data accepted (docs/NONLINEAR_FILTERS.md); `gmf` with `montecarlo` only without replicate_dynare_bugs |
| Posterior analysis: moments, IRFs, smoother, forecasts over draws; diagnostics | acceptance `prior_posterior_function/fs2000_prior_posterior_function`; `test/test_posterior.jl`, `test/test_posterior_density_repeats.jl` |  |
| Several MCMC chains, parallel options of the test files | acceptance `parallel/` (6 match) | matching results says nothing about speed-up |
| OccBin estimation and smoother | acceptance `occbin/` (7 match; 2 dynare-failed, 1 xfail); `test/test_occbin_estimation.jl` | `occbin/`: 2 dynare-failed, 1 xfail |
| OccBin: Dynare's particle filter and `occbin.posterior_importance_sampling` (`docs/OCCBIN_PPF.md`), `heteroskedastic_filter`, linear likelihood, smoother with trends, k-step forecasts, covariances and the diffuse filter, posterior distributions of the smoother and the regimes | `test/test_occbin_ppf.jl`, `test/test_occbin_is.jl`, `test/test_occbin_lines.jl`, `test/test_occbin_smoother_opts.jl`, `test/test_occbin_posterior_bands.jl` | no acceptance case |

## 7 Forecasts, decompositions, identification, policy

| capability | evidence | caveats |
|---|---|---|
| `forecast`, conditional forecasts | acceptance `forecast/` (10 match; 1 dynare-failed), `conditional_forecasts/` (6 match); `test/test_forecast.jl` | 1 dynare-failed in `forecast/` |
| Shock and historical decompositions, `smoother2histval` | acceptance `shock_decomposition/` (5 match; 2 dynare-failed), `smoother2histval/` (5 match); `test/test_shock_decomposition.jl` | 2 dynare-failed in `shock_decomposition/` |
| Global sensitivity analysis, `irf_calibration` and `moment_calibration` ([GSA.md](GSA.md)); Bayesian VAR à la Sims ([BVAR.md](BVAR.md)) | `test/test_gsa.jl`, `test/test_bvar.jl` | see the guides |
| Skewed shocks and `kalman_algo=5` ([SKEWED_SHOCKS.md](SKEWED_SHOCKS.md)); `stoch_simul(partial_information)` ([PARTIAL_INFORMATION.md](PARTIAL_INFORMATION.md)) | `test/test_skewed_shocks.jl`, `test/test_partial_info.jl` | see the guides |
| Method of moments: GMM, SMM, IRF matching, frequentist and Bayesian ([METHOD_OF_MOMENTS.md](METHOD_OF_MOMENTS.md)) | acceptance `estimation/method_of_moments/`, `discretionary_policy/dennis_1_estim_MoM`; `test/test_mom.jl`, `test/test_mom_rulings.jl` | the chains of `examples/estimation/rbc_irf_matching` start from Octave's unseeded draws and have no recording |
| Identification at orders 1 to 3, figures ([IDENTIFICATION.md](IDENTIFICATION.md)) | acceptance `identification/`, `analytic_derivatives/*_PertParamsDerivs`; `test/test_identification.jl`, `test/test_identification_order.jl` | 2 xfail; not bit-identical |
| Ramsey, discretionary policy, optimal simple rules | acceptance `optimal_policy/` (32 match; 2 xfail), `discretionary_policy/` (6 match; 1 excluded); `test/test_optimal_policy.jl`, `test/test_discretion.jl` | 2 xfail in `optimal_policy/` |

## 8 Semi-structural tools

| capability | evidence | caveats |
|---|---|---|
| `var_model`, `trend_component_model`, `var_expectation_model`, `pac_model` | acceptance `trend-component-and-var-models/` (25 match), `var-expectations/` (22 match; 1 xfail), `pac/` (46 match, before the ten files that call `cherrypick` or `equation.evaluate` came into scope; 17 dynare-failed); `test/test_pac.jl` | `pac/`: 17 dynare-failed (no evidence) |
| Estimation of equations (`dyn_ols`, `sur`, `pooled_ols`, `pooled_fgls`, `olsgibbs`, `surgibbs`), `cherrypick`, `aggregate`, `equation.evaluate`, `plot_contributions` ([SEMI_STRUCTURAL.md](SEMI_STRUCTURAL.md)) | acceptance `ecb/`, `estimation/univariate/`, ten files of `pac/`; `test/test_semistructural.jl` | `create_sur_report` (reporting toolbox) and `estimate.nls` are refused |

## 9 OccBin and occasionally binding constraints

| capability | evidence | caveats |
|---|---|---|
| OccBin simulation, IRFs, forecasts, regime output | acceptance `occbin/` (7 match; 2 dynare-failed, 1 xfail), `examples/occbin/rbc_occbin`; `test/test_occbin.jl`, `test/test_occbin_options.jl`, `test/test_parity2_occbin.jl` |  |
| `occbin.plot_irfs`, `occbin.plot_regimes`, `occbin.make_chart`, spreadsheet of `occbin_write_regimes` | `test/test_occbin_plots.jl` | no acceptance case |
| `obc_method=news` (JDyn extension after DynareOBC): simulation, order 2, cubature, estimation | `test/test_obc_news.jl`, `test/test_obc_ho.jl`, `test/test_obc_estimation.jl` | not a Dynare 7.2 feature; no acceptance ids. Order 2 and cubature compared with DynareOBC under Octave; the regime formulation at order 2 has no external reference (`test/test_obc_regime_ho.jl`) |

## 10 Dynare bugs, modes and option handling

| capability | evidence | caveats |
|---|---|---|
| Believed Dynare bugs corrected by default, reproduced with `replicate_dynare_bugs=true` | `test/test_dynare_bugs.jl` | list and per-bug evidence: README, "Dynare 7.2 bugs" |
| Octave mode (`JDYN_OCTAVE_EXACT=1`): Octave's arithmetic in the solution and likelihood paths | `test/test_fidelity1.jl`, `test/test_o2.jl` | the accepted run used it; bit-identical files are 317 of 634, not all |
| `options_` read by MATLAB lines, under `dynare()`: Dynare 7.2's defaults, what the commands so far set, the file's own assignments (`JDynCore.live_options(ws)` shows it) | `test/test_dynare_functions.jl`; `JDYN_CHECK_OPTIONS=1` makes the acceptance worker compare it with Dynare's final `options_` | a field Dynare sets inside a command and JDyn does not know is refused when read (`options_.occbin.*` details, sampler options) |
| Dynare functions called from MATLAB lines. Ports: `simult_`, `irf`, `forecasts.run`, `sample_hp_filter`, `sample_autocovariance`, `kernel_density_estimate`, `lyapunov_symm`, `identification.get_minimal_state_representation`, `identification.get_perturbation_params_derivs`, `pruned_SS.pruned_state_space_system`, `occbin.unpack_simulations`, `<model>.epilogue_dynamic`/`epilogue_static`, `<model>.var_expectations.<name>.evaluate` and `pac_expectations`, `k_order_simul`, `search`, `evaluate_smoother('calibration', ...)` (the commands in function form, such as `stoch_simul`, `resol`, `check` and `evaluate_steady_state`, are in the MATLAB-commands rows). Dynare's own `.m` files, shipped unchanged in `JDynCore/matlab/` and run by the interpreter (the list is `SHIPPED_MFILES` in `src/matlab/shipped.jl`): accessors (`get_irf`, `get_mean`, `get_shock_stderr_by_name`, `set_param_value_locally`, `set_shock_stderr_value_locally`, `set_parameters`, `get_all_parameters`, `get_posterior_parameters`), moments (`th_autocovariances`, `disp_th_moments`, `conditional_variance_decomposition`, `display_*_variance_decomposition`), `dynare_resolve`, `compute_decision_rules`, `evaluate_static_model`, `dynare_solve`, `one_sided_hp_filter`, `long_run_variance`, matrix helpers (`dyn_vech`, `dyn_unvech`, `vec`, `get_lower_cholesky_covariance`, ...), densities, distribution functions and prior specifications | `test/test_dynare_functions.jl`, `test/test_dynare_callable.jl` (against Dynare 7.2 under Octave) | A file of the same name next to the `.mod` file comes first. Other Dynare functions are refused by name ("Dynare's <name>.m is not available in JDyn", with the JDyn command where there is one). `forecasts.run` with `prefilter` or `varexo_det`, `evaluate_smoother` at anything but `'calibration'`, and theoretical moments with `hp_filter`/`bandpass` through `th_autocovariances` (complex arithmetic) are refused |
| Refusal of options JDyn does not honour (never silently ignored) | `test/test_option_policy.jl`, `test/test_toolbox_refusals.jl` | the policy covers statement options; `options_` fields set from MATLAB code are not all checked by these tests |

## Excluded or refused

**Excluded from the acceptance set (38 files), by decision or because not ported.** Source: the report's "Excluded" section and
`test/acceptance/accept_scope_jdyn.json`. A scope entry excludes a file only when JDyn refuses it. The
Markov-switching refusal is tested in `test/test_toolbox_refusals.jl`; not every row below has a test.

| area | files | why |
|---|---|---|
| Markov-switching SBVAR and DSGE | 11 | toolbox not ported |
| online (Liu-West) particle estimation | 1 | excluded by decision (Jacob, 15 Dec) |

**Refused methods and options** (an error naming the option): rows marked REFUSED in `docs/METHODS_AUDIT.md`. **Equivalent methods**
(run, warned once): README, "Numerical methods".

**Known limits not covered by any evidence above.** MATLAB as a reference (all comparisons are with Octave 8.4); other operating systems
than the Linux machine the runs were made on; MATLAB code outside the interpreter's subset; timing claims (see `docs/RUNTIME_PERF.md`,
not re-measured here).
