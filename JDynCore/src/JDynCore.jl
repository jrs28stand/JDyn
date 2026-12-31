"""
JDynCore: the engine of JDyn (all of the code; the `JDyn` package wraps it and runs the estimation precompile workload).

JDyn: Dynare models in Julia, with the same `.mod` files as MATLAB/Octave Dynare.

The Dynare 7.2 preprocessor (C++) reads the `.mod` file and writes JSON plus Julia code for the model
equations and their derivatives; JDyn runs the statements of the file in order (including the MATLAB
lines between them, through a MATLAB-subset interpreter) and does the numerical work in Julia.
No MATLAB or Octave is needed at run time.
"""
module JDynCore

import JDynStart         # first: no garbage collection while the packages are read
using LinearAlgebra
using SparseArrays
using LinearAlgebra: lu, issuccess, schur, ordschur!, qr, UpperTriangular, opnorm, pinv
using Printf
using Logging
using Random
import JSON
import Zlib_jll, Libdl
import TOML
import Artifacts
import NLsolve
import SpecialFunctions
import FFTW
# MatrixEquations, MAT and XLSX are loaded by the first model that needs them (estimation.jl, matv5.jl, xlsx.jl). That is rare on purpose: a package
# loaded during a run adds methods to Base's functions, and Julia then throws away the compiled code of thousands of JDyn's

include("gc_policy.jl")
include("glibc_math.jl")
include("dynare_bugs.jl")
include("palettes.jl")                # the colours of figures (port of pydyn/palettes.py)
include("dynare_errors.jl")
include("repeated_draws.jl")
include("matv5.jl")
include("matv73.jl")
include("matlab/values.jl")
include("matlab/parser.jl")
include("matlab/builtins.jl")
include("matlab/builtins_extra.jl")
include("matlab/builtins_parity4.jl")
include("matlab/builtins_parity6.jl")
include("matlab/fsolve_octave.jl")
include("matlab/builtins_m1.jl")
include("matlab/builtins_review.jl")
include("matlab/nd.jl")
include("matlab/charmat.jl")
include("matlab/rng.jl")
include("matlab/sarray.jl")
include("matlab/interp.jl")
include("matlab/shipped.jl")
include("matlab/compile.jl")
include("matlab/extern.jl")
include("matlab/dates.jl")
include("matlab/dseries.jl")
include("matlab/objects.jl")
include("matlab/graphics.jl")
include("matlab/builtins_user.jl")
include("matlab/console.jl")
include("octave_rng.jl")
include("tape.jl")
include("model.jl")
include("matlab/session.jl")
include("matlab/shock_lists.jl")
include("steadystate_jl.jl")
include("option_policy.jl")
include("option_fields.jl")
include("pac.jl")
include("model_functions.jl")
include("dmperm.jl")
include("steady.jl")
include("steady_algos.jl")
include("homotopy.jl")
include("tiles.jl")
include("qz_reorder.jl")
include("perturbation.jl")
include("simulate.jl")
include("polynomial_rules.jl")
include("third_order.jl")
include("korder.jl")
include("mex.jl")
include("bytecode.jl")
include("moments.jl")
include("moments_order3.jl")
include("pruned_moments.jl")         # the same moments from tensor equations (default mode), expected variances of finite samples
include("octave_arith.jl")
include("priors.jl")
include("octave_la.jl")
include("reflapack.jl")
include("octave_sparse.jl")
include("octave_specfun.jl")
include("octave_mode.jl")
include("reduction.jl")
include("aim.jl")
include("kalman.jl")
include("skew_normal.jl")            # the closed skew normal distribution (port of pydyn/skew_normal.py)
include("skewed_moments.jl")          # ... the same from the joint moments of states and skewness dimensions, without Dynare's singular inverse
include("skewed_kalman.jl")          # kalman_algo=5: the pruned skewed Kalman filter and smoother
include("heteroskedastic.jl")
include("nonlinear_filters.jl")
include("nonlinear_filters_corrected.jl")
include("nonlinear_mex_functions.jl")
include("xlsx.jl")
include("xlsx_cells.jl")
include("estimation.jl")
include("endogenous_prior.jl")         # the endogenous prior: missing data, lags, finite samples (port of pydyn/endogenous_prior.py)
include("gmhmaxlik.jl")
include("nonlinear_options.jl")        # trends, heteroskedastic shocks and the endogenous prior with the nonlinear filters
include("nonlinear_estimation.jl")
include("optimizers.jl")
include("smoother.jl")
include("init_states.jl")
include("shock_decomposition.jl")
include("forecast_decomp.jl")          # decompositions that go on into a forecast
include("plots_decomp.jl")
include("stacked_lu.jl")
include("perfect_foresight.jl")
include("shock_paths.jl")
include("iter_solvers.jl")
include("lbj.jl")
include("block_decomposed.jl")
include("block_compile.jl")
include("block_mfile.jl")
include("time_recursive.jl")
include("optimal_policy.jl")
include("plotting.jl")
include("figures.jl")
include("occbin.jl")
include("occbin_fast.jl")
include("highs.jl")
include("obc_solvers.jl")
include("obc.jl")
include("obc_regime.jl")
include("obc_qmc.jl")
include("obc_cubature.jl")
include("obc_rss.jl")
include("obc_ho3.jl")
include("obc_ho.jl")
include("obc_regime_ho.jl")
include("obc_irf.jl")
include("fminsearch_octave.jl")
include("occbin_filter.jl")
include("occbin_ppf.jl")
include("occbin_estimation.jl")
include("obc_filter.jl")
include("obc_enkf.jl")                # ensemble Kalman filter and smoother (port of pydyn/enkf.py)
include("obc_lean.jl")                # ... and the particle filter's transition on the numbers they need only (default mode)
include("obc_ahead.jl")               # look-ahead of the particle filter at series that begin late or have gaps (port of pydyn/obc_ahead.py)
include("obc_pf.jl")                  # particle filter for one occasionally binding constraint (port of pydyn/obc_pf.py)
include("obc_pf_lean.jl")             # ... on the numbers it needs only (default mode)
include("obc_ivf.jl")                 # one period of the inversion filter with the news solvers (default mode)
include("sobol.jl")
include("occbin_forecast.jl")
include("results.jl")
include("model_diagnostics.jl")        # model_diagnostics, simul.check_jacobian_singularity
include("results_policy.jl")
include("partial_info.jl")           # stoch_simul(partial_information): the numbers (port of pydyn/partial_info.py)
include("results_pinfo.jl")          # ... and the command
include("results_skew.jl")           # skewed shocks: M_.csn, set_shock_skew_value, the csn_* functions
include("pf_functions.jl")
include("results_parity2.jl")
include("pac_estimate.jl")
include("results_shockdec.jl")
include("shockdec_plot.jl")            # plot_shock_decomposition, its annual squeeze, with_epilogue
include("backward.jl")
include("extended_path.jl")
include("results_estimation.jl")
include("estimation_internals.jl")
include("seeds.jl")
include("replay.jl")
include("varexo_det.jl")
include("epilogue.jl")
include("external.jl")
include("forecast.jl")
include("mcmc_diagnostics.jl")
include("posterior.jl")
include("posterior_forecast.jl")
include("posterior_moments.jl")
include("posterior_stage.jl")
include("posterior_draws.jl")
include("prior_command.jl")
include("plots_estimation.jl")
include("plots_occbin.jl")
include("plots_forecast.jl")
include("plots_hooks.jl")
include("latex_outputs.jl")
include("mh_files.jl")
include("mh_session.jl")
include("samplers.jl")
include("mcmc_driver.jl")
include("smc.jl")
include("dime.jl")                    # posterior_sampling_method = dime_mcmc
include("online.jl")                  # posterior_sampling_method = online
include("mcmc_stage.jl")
include("dsge_var.jl")
include("identification.jl")
include("model_comparison.jl")       # model_comparison: posterior probabilities of estimated models
include("bvar.jl")                  # Bayesian VARs a la Sims (port of pydyn/bvar.py)
include("ms_sbvar_numerics.jl")   # Markov-switching SBVARs (port of pydyn/ms_sbvar): the constant-parameter estimate
include("ms_sbvar_files.jl")      # ... the input files of Dynare's C programs and running them
include("ms_sbvar_sbvar.jl")      # ... the sbvar command
include("ms_sbvar.jl")            # ... the ms_* commands
include("ms_sbvar_figures.jl")
include("ms_sbvar_statements.jl") # ... the statements, MATLAB functions and Julia functions
include("heterogeneity_tape.jl")      # heterogeneous agents (port of pydyn/heterogeneity): the equations as instruction tapes
include("heterogeneity.jl")           # ... the steady-state input and load_steady_state
include("heterogeneity_kernels.jl")   # ... the numerical kernels
include("heterogeneity_steady.jl")    # ... compute_steady_state
include("heterogeneity_solve.jl")     # ... the sequence-space solution
include("heterogeneity_simulate.jl")  # ... simulations and figures
include("heterogeneity_host.jl")      # ... the statements and MATLAB functions
include("gsa.jl")                   # sensitivity analysis: the numerical routines (port of pydyn/gsa.py)
include("gsa_restrictions.jl")      # irf_calibration / moment_calibration
include("gsa_run.jl")               # the sensitivity command: stability mapping, filtering, calibration
include("gsa_mapping.jl")           # reduced-form mapping and screening
include("gsa_rmse.jl")              # fit analysis
include("analytic_derivation.jl")
include("params_derivs_higher.jl")      # parameter derivatives of the solution at orders 2 and 3
include("pruned_system.jl")            # pruned state space with parameter derivatives
include("identification_higher.jl")    # identification at orders 2 and 3
include("identification_plots.jl")
include("mom.jl")                     # method of moments (GMM, SMM, IRF matching): the numbers
include("fmincon_octave.jl")
include("lsqnonlin_octave.jl")
include("matlab_driver.jl")
include("dynare_functions.jl")
include("identification_functions.jl")
include("matlab_commands.jl")
include("occbin_posterior.jl")          # the OccBin smoother at the draws, distributions of the regimes
include("occbin_importance.jl")         # occbin.posterior_importance_sampling, cli.evaluate.posterior_kernel, evaluate_likelihood
include("mom_run.jl")                 # the method_of_moments command
include("semi_parse.jl")              # semi-structural tools (port of pydyn/semistructural): what they share
include("semi_ols.jl")                # dyn_ols, sur, pooled_ols, pooled_fgls
include("semi_gibbs.jl")              # olsgibbs, surgibbs
include("semi_text.jl")               # cherrypick, aggregate
include("semi_eval.jl")               # equation.evaluate, plot_contributions, and the calls from MATLAB lines
include("bgp.jl")                  # +bgp: bgp.write and the balanced growth path problem
include("reporting.jl")            # Dynare's report builder (port of pydyn/reporting)
include("reporting_matlab.jl")     # ... and report(...) in the MATLAB lines of a .mod file
include("obc_sim_estimation.jl")      # obc_filter = enkf / particle and filter_algorithm = enkf in estimation
include("memory.jl")

export ms_command!, sbvar!, load_flat_file, release!, console_output!, set_model_cache_size!, model_cache_info, clear_model_cache!, posterior_irf_dsgevar, dsge_var_posterior, endogenous_log_prior, sample_mcmc, sample_smc, set_mcmc_rng!, mode_from_file, mcmc_diagnostics, posterior_irf, posterior_forecast, posterior_subsample, posterior_theoretical_moments,
       posterior_smoother_statistics,
       run_preprocessor, load, Model, ModelError, steady_state, SteadyStateError, DynareSolveError, first_order, FirstOrderSolution,
       BlanchardKahnError, ghx, ghu, irf, simulate, set_param!, set_params!, get_param, set_shock_stderr!,
       stoch_simul_moments, theoretical_moments, k_order, KOrderError, korder_library, BytecodeError, BytecodeFailure, bytecode_library, bytecode_available, set_preprocessor, plot_irfs, irf_figures, Figure, Panel, Curve, figure_table, save_figures, arrange_figures, graphs_dir, to_figure,
       occbin_irf_figures, occbin_graph_figures, decomposition_figures, plot_shock_decomposition, prior_density, prior_figures, mode_check_data, mode_check_figures,
       prior_posterior_figures, trace_figures, brooks_gelman_figures, bayesian_irf_figures, posterior_series_figures, smoother_figures, forecast_figures, conditional_forecast_figures, rplot_figures, dynare_parameter_name, irf_table, write_csv, pltorg, IRFResult, IRFFigure,
       Occbin, OccbinResult, OccbinIRF, OccbinError, OccbinPeriodicError, OccbinMaxitError, OccbinHorizonError, OccbinLoopError,
       OccbinDynareBug, error_flag, irf_occbin, occbin_graph_table, surprise_shocks, mod_options, check_constraints,
       occbin_filter_options, inversion_filter, piecewise_kalman_filter, occbin_smoother, occbin_shock_decomposition,
       squeeze_occbin_shock_decomposition, regime_table, write_regime_table, OccbinSmootherResult, PKFResult,
       InversionFilterResult, occbin_filter, occbin_at, occbin_write_regimes!, occbin_forecast, OccbinForecast, qmc_sequence,
       Estimation, EstimationError, estimate, posterior_mode, sample_posterior, log_likelihood, log_prior, log_posterior,
       smooth, SmootherResult, SmootherError, check_smoother, parameter_vector, prior_mode,
       shock_decomposition, initial_condition_decomposition, ShockDecomposition, shock_groups, group_shocks, init2shocks, apply_init2shocks,
       squeeze_shock_decomposition, realtime_shock_decomposition, RealtimeDecomposition, select_vintage, decomposition_plot_data,
       DecompositionPlotData, decomposition_table, stack_bars,
       perfect_foresight, PerfectForesightResult, PerfectForesightError, unanticipated_shocks,
       dynare, @dynare, to_workspace, run_matlab, @run_matlab, DynareWorkspace, build_M, build_options, MStruct, Cell,
       stoch_simul!, ramsey_policy!, discretionary_policy!, evaluate_planner_objective!, osr!, steady!, check!, perfect_foresight_setup!, perfect_foresight_solver!, occbin_solver!, set_param_value!,
       estimation!, calib_smoother!, set_dynare_seed!, method_of_moments!, model_comparison, model_comparison!, mom_report, matched_irfs_table,
       simul_backward_model, simul_static_model, backward_model_irf, backward_model_forecast, set_historical_values, model_inversion, BackwardError,
       extended_path, EPError,
       ramsey_info, is_ramsey, is_discretionary, planner_discount, ramsey_steady_state, planner_objective, evaluate_planner_objective,
       PlannerObjectiveValue, discretionary_policy, DiscretionaryResult, osr, osr_objective, OSRResult, OptimalPolicyError, OSRError,
       DiscretionaryPolicyError, variance_of_endogenous_variables,
       forecast, ForecastResult, conditional_forecast, ConditionalForecastResult, conditional_forecast_table, forecast_struct,
       conditional_forecast_struct, forecast!, conditional_forecast!,
       exo_det_names, n_exo_det, exo_det_steady, exo_det_decision_rules, simult_varexo_det, exo_det_paths,
       epilogue, Epilogue, epilogue_dynamic, epilogue_static, epilogue_from_paths, epilogue_names,
       obc_constraints, obc_classification, obc_system, obc_gaps, obc_q, obc_verify, ObcConstraint, ObcSystem, ObcNews, ObcError,
       enkf_filter, enkf_smoother, enkf_smoother_result, enkf_settings, obc_particle_filter, obc_pf_settings, obc_filter_result,
       EnKFSettings, ObcPFSettings, EnKFResult, ObcPFResult, EnKFSmootherResult, EnKFError,
       solve_minnorm, solve_news, solve_active_set, m_diagnostics, obc_diagnostics, RegimeOBC, regime_obc, obc_lcp, single_spell_solutions, highs_lp, highs_milp

const Statements = JDynStart.Statements           # the install-time compile lists: how they are written and read
include("precompile.jl")

__init__() = (_init_libm!(); _init_model_cache!(); _LIBM_TGAMMA[] = C_NULL; _SS_LIBS[] = nothing; _SS_FFTW[] = nothing; empty!(_KDE_POOL); _init_glibc!(); _UNSEEDED_DRAWS_WARNED[] = false; _ARED_WARNED[] = false; _GH_WARNED[] = false; _PF_ROBUST_WARNED[] = false; _PF_ROBUST_SPARSE_WARNED[] = false; empty!(_ARTIFACT_DOWNLOADS); _init_octave_exact!(); _init_compile!(); _init_libm_lgamma(); _init_gc!(); nothing)

end
