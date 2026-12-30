# This file is part of JDyn.
#
# It follows matlab/+mom/*.m of Dynare 7.2 (Copyright (C) 2020-2026 Dynare Team, GPL-3.0-or-later; Willi Mutschler, Johannes Pfeifer) and
# pydyn/results_mom.py, its translation in pydyn (GPL-3.0-or-later); modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.
#
# `method_of_moments` for `dynare`: the statement, its blocks, its options, results and files. The numbers are in mom.jl.
#
#   here                             m-file
#   _mom_run!, _mom_estimate!        mom.run
#   default_option_mom_values!       mom.default_option_mom_values
#   _mom_info                        mom.print_info_on_estimation_settings
#   _mom_mode_irf!                   mom.mode_compute_irf_matching
#   _mom_mode_gmm_smm!               mom.mode_compute_gmm_smm
#   _mom_comparison!                 mom.display_comparison_moments_irfs
#   _mom_graph_irfs!                 mom.graph_comparison_irfs
#
# The command works on a second workspace that shares everything with the first but has options_mom_ for options_ and oo_.mom for oo_, so the
# optimisers, samplers, posterior statistics and figures are those of `estimation`. What Dynare prints is kept as text: `mom_report(ws)`.

# The stages are called by `Base.invokelatest`: a direct call makes Julia compile every method of moments, sampler and optimiser for the first command, whichever it needs.

"What the command needs besides the workspace."
mutable struct MomRun
    ws::DynareWorkspace
    o::MStruct                         # options_mom_
    est::Union{Nothing,Estimation}
    P::Union{Nothing,MomProblem}
    text::Vector{String}
    rng::Any
    replicate::Bool
    bayesian::Bool
    theta::Vector{Float64}
    graph_format::Any                  # as given (options_mom_ holds Dynare's default eps when it is not)
end
_mom_log(R::MomRun, t="") = (push!(R.text, string(t)); nothing)
_mom_stop(msg) = _mom_error(_MOM_E * msg)
_mom_warn(t) = @warn t
"""
    mom_report(ws) -> String

The text Dynare prints for the `method_of_moments` commands of this run: settings, parameter tables, J test and the comparison of the moments or impulse
responses of the data and of the model.
"""
mom_report(ws::DynareWorkspace) = join(get(ws.state, :mom_text, String[]), "\n")

# ---------------------------------------------------------------------------------------------------- options_mom_
_mom_empty(v) = v isa AbstractArray ? isempty(v) : v isa AbstractString ? isempty(v) : v isa Cell ? isempty(v.items) : v isa MStruct ? isempty(keys(v)) : v === nothing
_mom_true(v) = v !== nothing && !_mom_empty(v) && (v isa Bool ? v : v isa Real ? v != 0 : v isa AbstractArray ? all(!=(0), v) : false)
_mom_num(v) = Float64(scalar(v))
"`options = set_default_option(options, field, default)`: absent, empty or NaN"
function _mom_default!(s::MStruct, k::AbstractString, value)
    v = get(s, k, nothing)
    (v === nothing || _mom_empty(v) || (v isa AbstractFloat && isnan(v)) || (v isa AbstractArray{Float64} && all(isnan, v))) && (s[k] = value)
    nothing
end
_mom_struct!(s::MStruct, k) = (v = get(s, k, nothing); v isa MStruct || (v = MStruct(); s[k] = v); v)

const _MOM_SAMPLER_DEFAULTS = Dict(
    RWMH => ("rwmh", ["proposal_distribution" => "rand_multivariate_normal", "student_degrees_of_freedom" => 3.0, "use_mh_covariance_matrix" => false, "save_tmp_file" => false]),
    "tailored_random_block_metropolis_hastings" => ("tarb", ["proposal_distribution" => "rand_multivariate_normal", "student_degrees_of_freedom" => 3.0, "mode_compute" => 4.0,
        "new_block_probability" => 0.25, "optim_opt" => "", "save_tmp_file" => true]),
    SLICE => ("slice", ["proposal_distribution" => "", "rotated" => 0.0, "slice_initialize_with_mode" => false, "use_mh_covariance_matrix" => false, "WR" => zeros(0, 0),
        "mode_files" => zeros(0, 0), "mode" => zeros(0, 0), "maximize" => false, "maximize_using_mh_bounds" => false, "mode_compute" => 5.0,
        "initial_step_size" => 0.8, "save_tmp_file" => true, "save_iter_info_file" => true]),
    "independent_metropolis_hastings" => ("imh", ["proposal_distribution" => "rand_multivariate_normal", "use_mh_covariance_matrix" => false, "save_tmp_file" => false]))

"`options_mom_ = mom.default_option_mom_values(options_mom_, options_, dname, fname, do_bayesian_estimation)`, in place. `O`: options_ with Dynare's defaults."
function default_option_mom_values!(R::MomRun, O::MStruct, dname_::AbstractString)
    o, bayesian = R.o, R.bayesian
    mm = o["mom"]::MStruct
    method = String(mm["mom_method"])
    irfm, smm, gmm = method == "IRF_MATCHING", method == "SMM", method == "GMM"
    log(t) = _mom_log(R, t)
    opt(k) = get(O, k, nothing)
    (_mom_true(opt("logged_steady_state")) || _mom_true(opt("loglinear"))) &&
        _mom_stop("The loglinear option is not supported. Please append the required logged variables as auxiliary equations.")
    o["logged_steady_state"] = 0.0
    o["loglinear"] = false
    h = get(o, "hessian", nothing)
    h isa MStruct && _mom_true(get(h, "use_penalized_objective", nothing)) &&
        _mom_warn(_MOM_E * "The 'use_penalized_objective_for_hessian' option is not supported yet and will be skipped.")
    o["hessian"] = MStruct(["use_penalized_objective" => false])
    (haskey(O, "trend_coeffs") || !isempty(_statements_of(R.ws.model, "observation_trends"))) && _mom_stop("$method does not allow for trend in data")
    ep = opt("endogenous_prior_restrictions")
    given = [ep isa MStruct && !_mom_empty(get(ep, f, nothing)) for f in ("irf", "moment")]            # (set by the blocks irf_calibration, moment_calibration)
    # default_option_mom_values.m asks for both kinds (&&)
    (all(given) || any(given) && !dynare_bug("mom-prior-restriction-warning", R.replicate)) &&
        _mom_warn(_MOM_E * "Endogenous prior restrictions are not supported yet and will be skipped.")
    o["endogenous_prior_restrictions"] = MStruct(["irf" => Cell(Any[], (0, 0)), "moment" => Cell(Any[], (0, 0))])
    _mom_true(get(o, "bayesian_irf", nothing)) && _mom_warn(_MOM_E * "The 'bayesian_irf' option is not supported yet and will be skipped.")
    o["bayesian_irf"] = false
    if irfm
        _mom_true(get(mm, "penalized_estimator", nothing)) &&
            _mom_warn(_MOM_E * "The 'penalized_estimator' option is not supported yet for IRF_MATCHING and will be ignored.")
        mm["penalized_estimator"] = false
    end
    bp = get(o, "bandpass", nothing)
    hp, one, bpf = _mom_true(get(o, "hp_filter", nothing)), _mom_true(get(o, "one_sided_hp_filter", nothing)), bp isa MStruct && _mom_true(get(bp, "indicator", nothing))
    hp + one + bpf > 1 && _mom_stop("can only use one of HP, one-sided HP, and bandpass filters")
    (hp || one || bpf) && !smm && _mom_stop((hp ? "HP" : one ? "One-sided HP" : "Bandpass") * " filtering of data is only supported for SMM.")
    hp || (o["hp_filter"] = 0.0)
    one || (o["one_sided_hp_filter"] = 0.0)
    bp = _mom_struct!(o, "bandpass")
    bpf ? (bp["K"] = 12.0) : (bp["indicator"] = false)
    d(k, v) = _mom_default!(o, k, v)
    dm(k, v) = _mom_default!(mm, k, v)
    d("dirname", dname_)
    d("graph_format", "eps")
    for k in ("nodisplay", "nograph", "noprint", "TeX"); d(k, false); end
    dm("verbose", false)
    bayesian && (d("plot_priors", true); d("prior_trunc", 1e-10))
    if gmm || smm
        dm("bartlett_kernel_lag", 20.0); dm("penalized_estimator", false); dm("se_tolx", 1e-5); dm("weighting_matrix_scaling_factor", 1.0)
        dm("weighting_matrix", Cell(Any["DIAGONAL", "OPTIMAL"], (2, 1)))
    end
    smm && (dm("burnin", 500.0); dm("bounded_shock_support", false); dm("seed", 24051986.0); dm("simulation_multiple", 7.0))
    gmm && dm("analytic_standard_errors", false)
    if irfm
        _mom_default!(_mom_struct!(mm, "irf_matching_file"), "name", "")
        dm("simulation_method", "STOCH_SIMUL")
        d("add_tiny_number_to_cholesky", 1e-14); d("drop", 100.0); d("relative_irf", false)
        d("mode_compute", 5.0)
    else
        d("first_obs", 1.0); d("logdata", false); d("nobs", NaN); d("prefilter", false); d("xls_sheet", 1.0); d("xls_range", ""); d("mode_compute", 13.0)
    end
    d("additional_optimizer_steps", zeros(0, 0)); d("optim_opt", zeros(0, 0)); d("silent_optimizer", false); d("huge_number", 1e7)
    dm("analytic_jacobian", false)
    more = o["additional_optimizer_steps"]
    steps = Any[o["mode_compute"]; (_mom_empty(more) ? Any[] : Any[Float64(v) for v in vec(farr(more))])]
    o["optimizer_vec"] = Cell(steps, (length(steps), 1))
    mm["analytic_jacobian_optimizers"] = _row([1, 3, 4, 13, 101])
    o["analytic_derivation"] = false
    d("mode_file", ""); d("cova_compute", true); d("order", 1.0)
    irfm && d("replic", _mom_num(o["order"]) == 1 ? 1.0 : 50.0)
    for (k, v) in ("pruning" => false, "aim_solver" => false, "k_order_solver" => false, "dr_cycle_reduction" => false, "dr_cycle_reduction_maxiter" => 100.0,
                   "dr_cycle_reduction_tol" => 1e-7, "dr_logarithmic_reduction" => false, "dr_logarithmic_reduction_maxiter" => 100.0,
                   "dr_logarithmic_reduction_tol" => 1e-12, "qz_criterium" => 1 - 1e-6, "qz_zero_threshold" => 1e-6, "schur_vec_tol" => 1e-11,
                   "lyapunov_db" => false, "lyapunov_fp" => false, "lyapunov_srs" => false, "lyapunov_complex_threshold" => 1e-15,
                   "lyapunov_fixed_point_tol" => 1e-10, "lyapunov_doubling_tol" => 1e-16)
        d(k, v)
    end
    if bayesian
        d("mh_replic", 0.0)
        for k in ("mh_posterior_mode_estimation", "load_mh_file", "load_results_after_load_mh"); d(k, false); end
        (_mom_num(o["mh_replic"]) > 0 || _mom_true(o["load_mh_file"])) && _mom_sampler_defaults!(R, O)
    end
    mch = _mom_struct!(o, "mode_check")
    mch["nolik"] = false
    for (k, v) in ("status" => false, "neighbourhood_size" => 0.5, "symmetric_plots" => true, "number_of_points" => 20.0); _mom_default!(mch, k, v); end
    carry(ks...) = for k in ks; haskey(O, k) && (o[k] = O[k]); end
    carry("varobs", "varobs_id")
    o["obs_nbr"] = Float64(length(R.ws.model.varobs))
    carry("discretionary_policy", "discretionary_tol", "dp", "console_mode")
    _mom_true(get(o, "console_mode", nothing)) && (o["nodisplay"] = true)
    carry("parallel", "parallel_info", "debug", "use_calibration_initialization", "linear", "use_dll", "block", "bytecode", "homotopy_force_continue", "homotopy_mode",
          "homotopy_steps", "markowitz", "solve_algo", "solve_tolf", "solve_tolx", "solve_randomize_initial_guess", "steady", "steadystate", "steadystate_flag", "threads")
    rs = opt("DynareRandomStreams")
    rs isa MStruct && (o["DynareRandomStreams"] = MStruct([k => rs[k] for k in ("seed", "algo") if haskey(rs, k)]))
    carry("dataset", "initial_period")
    nums = Int[Int(v) for v in steps if v isa Real]
    for (n, name) in (2 => "saopt", 4 => "csminwel", 5 => "newrat", 6 => "gmhmaxlik", 8 => "simplex", 9 => "cmaes", 10 => "simpsa", 12 => "particleswarm", 101 => "solveopt")
        n in nums && carry(name)
    end
    6 in nums && carry("mh_jscale")
    (4 in nums || 5 in nums) && carry("gradient_method", "gradient_epsilon")
    carry("gstep", "trust_region_initial_step_bound_factor", "MaxNumberOfBytes", "marginal_data_density")
    o["occbin"] = MStruct(["likelihood" => MStruct(["status" => false]), "smoother" => MStruct(["status" => false])])
    mm["compute_derivs"] = false; mm["vector_output"] = false
    o["analytic_derivation_mode"] = 0.0
    o["initialize_estimated_parameters_with_the_prior_mode"] = 0.0
    carry("figures")
    o["ramsey_policy"] = false; o["risky_steadystate"] = false; o["jacobian_flag"] = true; o["use_mh_covariance_matrix"] = false
    order = _mom_num(o["order"])
    if gmm || smm
        for k in ("nobs", "first_obs")
            length(farr(o[k])) > 1 && _mom_stop("Recursive estimation is not supported. Please set an integer as '$k'!")
        end
    end
    order < 1 && _mom_stop("The order of the Taylor approximation cannot be 0!")
    order > 2 && (log("Dynare will use 'k_order_solver' as the order>2"); o["k_order_solver"] = true)
    if smm && _mom_num(mm["simulation_multiple"]) < 1
        log("The simulation horizon is shorter than the data. Dynare resets the simulation_multiple to 7.")
        mm["simulation_multiple"] = 7.0
    end
    if gmm
        order > 1 && !_mom_true(o["pruning"]) && (log("GMM at higher order only works with pruning, so we set pruning option to 1."); o["pruning"] = true)
        order > 3 && _mom_stop("Perturbation orders higher than 3 are not implemented for GMM estimation, try using SMM!")
    end
    if irfm && bayesian
        tj = get(o, "mh_tune_jscale", nothing)
        tj isa MStruct && _mom_true(get(tj, "status", nothing)) && haskey(tj, "maxiter") && _mom_num(tj["maxiter"]) < _mom_num(tj["stepsize"]) &&
            _mom_warn(_MOM_E * "You specified mh_tune_jscale, but the maximum number of iterations is smaller than the step size. No update will take place.")
        if _mom_true(o["load_results_after_load_mh"]) && !isfile(joinpath(R.ws.model.mod_dir, String(o["dirname"]), "method_of_moments", R.ws.model.name * "_mom_results.mat"))
            log("\nYou specified the 'load_results_after_load_mh' option, but no '$(R.ws.model.name)_mom_results.mat' file\nwas found in the folder $(o["dirname"])/method_of_moments.\n" *
                "Results will be recomputed and option 'load_results_after_load_mh' is reset to false.")
            o["load_results_after_load_mh"] = false
        end
        _mom_num(o["mh_replic"]) > 0 && _mom_num(o["mh_nblck"]) < 1 && _mom_stop("Bayesian MCMC estimation cannot be conducted with 'mh_nblocks'=0!")
    end
    if _mom_true(mm["analytic_jacobian"]) && !gmm
        mm["analytic_jacobian"] = false
        log("\n'analytic_jacobian' option will be dismissed as it only works with GMM.")
    end
    irfm && 13 in nums && _mom_stop("lsqnonlin (mode_compute=13) is not yet supported for IRF matching!")
    o
end
function _mom_sampler_defaults!(R::MomRun, O::MStruct)
    o = R.o
    d(k, v) = _mom_default!(o, k, v)
    d("sub_draws", zeros(0, 0)); d("posterior_max_subsample_draws", 1200.0); d("mh_nblck", 2.0); d("mh_drop", 0.5); d("mh_conf_sig", 0.9); d("mh_recover", false)
    d("MCMC_jumping_covariance", "hessian")
    ip = _mom_struct!(o, "mh_initialize_from_previous_mcmc")
    _mom_default!(ip, "status", false)
    for k in ("directory", "record", "prior"); _mom_default!(ip, k, ""); end
    ps = _mom_struct!(o, "posterior_sampler_options")
    _mom_default!(ps, "posterior_sampling_method", RWMH)
    _mom_default!(ps, "sampling_opt", zeros(0, 0))
    sampler = String(ps["posterior_sampling_method"])
    any(k -> haskey(ps, k), ("rwmh", "tarb", "slice", "imh")) &&
        _mom_stop("the samplers' fields of options_mom_.posterior_sampler_options are not read by JDyn: use posterior_sampler_options=(...)")
    # the samplers of estimation that mom.run cannot start: default_option_mom_values.m fills nothing for them and check_posterior_sampler_options.m then fails
    haskey(_MOM_SAMPLER_DEFAULTS, sampler) || _mom_stop("posterior_sampling_method=$sampler is not available for method_of_moments (Dynare 7.2 has " *
        "random_walk_metropolis_hastings, tailored_random_block_metropolis_hastings, independent_metropolis_hastings and slice)")
    name, defaults = _MOM_SAMPLER_DEFAULTS[sampler]
    ps[name] = MStruct([k => v for (k, v) in defaults])
    sampler == SLICE || (d("mh_init_scale_factor", 2.0); d("mh_jscale", zeros(0, 0)))
    if sampler == RWMH
        tj = _mom_struct!(o, "mh_tune_jscale")
        _mom_default!(tj, "status", false); _mom_default!(tj, "target", 0.33); _mom_default!(tj, "guess", zeros(0, 0))
        src = get(O, "mh_tune_jscale", nothing)
        for k in ("maxiter", "rho", "stepsize", "c1", "c2", "c3"); src isa MStruct && haskey(src, k) && (tj[k] = src[k]); end
    end
    d("nodiagnostic", false)
    cv = _mom_struct!(o, "convergence")
    gw, rl, bg = _mom_struct!(cv, "geweke"), _mom_struct!(cv, "rafterylewis"), _mom_struct!(cv, "brooksgelman")
    _mom_default!(gw, "taper_steps", _row([4, 8, 15])); _mom_default!(gw, "geweke_interval", _row([0.2, 0.5]))
    _mom_default!(rl, "indicator", false); _mom_default!(rl, "qrs", _row([0.025, 0.005, 0.95]))
    _mom_default!(bg, "plotrows", 3.0)
end

const _MOM_OPTIMISERS = Dict(0 => "no minimization", 1 => "fmincon", 2 => "continuous simulated annealing", 3 => "fminunc", 4 => "csminwel", 5 => "newrat", 6 => "gmhmaxlik",
    7 => "fminsearch", 8 => "Dynare Nelder-Mead simplex", 9 => "CMA-ES", 10 => "simpsa", 12 => "particleswarm", 13 => "lsqnonlin", 101 => "SolveOpt", 102 => "simulannealbnd")
# numeric options (a value with a Fortran exponent, 1D-6, comes as a string)
const _MOM_NUMBERS = Set(["mom.se_tolx", "mom.weighting_matrix_scaling_factor", "add_tiny_number_to_cholesky", "huge_number", "prior_trunc", "qz_criterium", "qz_zero_threshold",
    "schur_vec_tol", "lyapunov_complex_threshold", "lyapunov_doubling_tol", "lyapunov_fixed_point_tol", "dr_cycle_reduction_tol", "dr_logarithmic_reduction_tol", "mh_jscale",
    "mh_drop", "mh_conf_sig", "mh_init_scale_factor", "mh_tune_jscale.target", "mh_tune_jscale.guess", "hp_filter", "one_sided_hp_filter", "mode_check.neighbourhood_size"])
"The option names of the .mod file's command -> the fields of options_mom_ the preprocessor writes (DynareBison.yy)."
const _MOM_OPTION_FIELDS = merge(Dict(k => "mom." * k for k in ("analytic_jacobian", "analytic_standard_errors", "bartlett_kernel_lag", "bounded_shock_support", "burnin",
        "mom_method", "penalized_estimator", "se_tolx", "seed", "simulation_method", "simulation_multiple", "verbose", "weighting_matrix", "weighting_matrix_scaling_factor")),
    Dict("irf_matching_file" => "mom.irf_matching_file.name", "bandpass_filter" => "bandpass.passband", "brooks_gelman_plotrows" => "convergence.brooksgelman.plotrows",
        "geweke_interval" => "convergence.geweke.geweke_interval", "taper_steps" => "convergence.geweke.taper_steps",
        "raftery_lewis_diagnostics" => "convergence.rafterylewis.indicator", "raftery_lewis_qrs" => "convergence.rafterylewis.qrs",
        "mcmc_jumping_covariance" => "MCMC_jumping_covariance", "mh_initialize_from_previous_mcmc" => "mh_initialize_from_previous_mcmc.status",
        "mh_initialize_from_previous_mcmc_directory" => "mh_initialize_from_previous_mcmc.directory",
        "mh_initialize_from_previous_mcmc_prior" => "mh_initialize_from_previous_mcmc.prior",
        "mh_initialize_from_previous_mcmc_record" => "mh_initialize_from_previous_mcmc.record", "mh_nblocks" => "mh_nblck", "mh_tune_guess" => "mh_tune_jscale.guess",
        "mh_tune_jscale" => "mh_tune_jscale.target", "mode_check" => "mode_check.status", "mode_check_neighbourhood_size" => "mode_check.neighbourhood_size",
        "mode_check_number_of_points" => "mode_check.number_of_points", "mode_check_symmetric_plots" => "mode_check.symmetric_plots", "optim" => "optim_opt",
        "posterior_sampler_options" => "posterior_sampler_options.sampling_opt", "posterior_sampling_method" => "posterior_sampler_options.posterior_sampling_method",
        "tex" => "TeX", "no_posterior_kernel_density" => "estimation.moments_posterior_density.indicator",
        "use_penalized_objective_for_hessian" => "hessian.use_penalized_objective"))
const _MOM_CHOICES = Dict("lyapunov" => Dict("doubling" => "lyapunov_db", "fixed_point" => "lyapunov_fp", "square_root_solver" => "lyapunov_srs", "default" => ""),
                          "dr" => Dict("cycle_reduction" => "dr_cycle_reduction", "logarithmic_reduction" => "dr_logarithmic_reduction", "default" => ""))

"options_mom_ from the statement's options (the fields the preprocessor writes)."
function _mom_statement_options(opts)
    o = MStruct()
    for (k0, v) in opts
        k = String(k0)
        v isa AbstractString && k in _MOM_NUMBERS && (x = tryparse(Float64, replace(lowercase(v), "d" => "e")); x === nothing || (v = x))
        _setpath!(o, k, v isa AbstractVector && k == "mom.weighting_matrix" ? _cellcol(String.(v)) : v isa Function ? v : _option_value(k, v))
    end
    o
end

"""
    method_of_moments!(ws; mom_method, options...) -> ws

Dynare's `method_of_moments(mom_method = GMM, ...)` on a workspace, with the option names of the .mod file's command. `irf_matching_file` may be a Julia function
`f(irfs, M) -> irfs` or `(irfs, failed::Bool)`, `irfs` of size (horizon, endogenous, shocks) and `M` a named tuple with `endo_names`, `exo_names`, `param_names`, `params`,
`Sigma_e` and `ys`. Results: `ws.oo_.mom`, `ws.vars["options_mom_"]`, `mom_report(ws)`, `matched_irfs_table(ws)`.
"""
function method_of_moments!(ws::DynareWorkspace; mom_method, plots=nothing, display=nothing, options...)
    opts = Dict{String,Any}("mom.mom_method" => uppercase(String(mom_method)))
    honoured = GRAMMAR_OPTIONS["method_of_moments"]
    for (k0, v) in options
        k = String(k0)
        if k == "mom_standard_errors_method"
            ws.options_[k] = String(v)
            continue
        end
        if haskey(_MOM_CHOICES, k)
            haskey(_MOM_CHOICES[k], String(v)) || throw(ArgumentError("method_of_moments: $k=$v (one of $(join(keys(_MOM_CHOICES[k]), ", ")))"))
            f = _MOM_CHOICES[k][String(v)]
            isempty(f) || (opts[f] = true)
            continue
        end
        f = get(_MOM_OPTION_FIELDS, k, k in honoured ? k : nothing)
        f === nothing && check_names((k,), union(keys(_MOM_CHOICES), keys(_MOM_OPTION_FIELDS), honoured), "method_of_moments!")
        k == "bandpass_filter" && (opts["bandpass.indicator"] = true)
        k == "mh_tune_jscale" && (opts["mh_tune_jscale.status"] = v !== false; v isa Bool && continue)
        k == "no_posterior_kernel_density" && (v = !v)
        k == "weighting_matrix" && (v isa AbstractString || v isa Symbol) && (v = [String(v)])
        opts[f] = v isa Symbol ? String(v) : v isa Tuple ? collect(v) : v
    end
    _sync_model!(ws)
    _with_plots(ws, plots, display) do
        ws.vars["options_mom_"] = Base.invokelatest(_mom_run!, ws, _mom_statement_options(opts))
    end
    ws
end

"The statement: `options_mom_ = struct(); options_mom_.x = ...; [oo_, options_mom_, M_] = mom.run(...)`."
function _mom_statement!(ws, st, rng)
    ws.model.cache[:jacobian_flag_forced] = true               # default_option_mom_values.m: options_mom_.jacobian_flag = true
    out = try
        Base.invokelatest(_mom_run!, ws, _mom_statement_options(get_or(st, "options", Dict{String,Any}())); rng=rng)
    finally
        delete!(ws.model.cache, :jacobian_flag_forced)
    end
    ws.vars["options_mom_"] = out
    ws.model.session === nothing || (ws.model.session.sc.vars["options_mom_"] = out)
    nothing
end

# ---------------------------------------------------------------------------------------------------- the blocks
_mom_int_range(a, b) = Int(b) >= Int(a) ? ret(_row(Int(a):Int(b))) : zeros(1, 0)
"A cell array (rows x columns) from tuples."
_mom_cell(rows, ncol) = isempty(rows) ? Cell(Any[], (0, 0)) : Cell(Any[r[j] for j in 1:ncol for r in rows], (length(rows), ncol))
function _mom_cell_rows(c)
    (c isa Cell && !isempty(c.items)) || return Vector{Any}[]
    n, k = c.shape
    [Any[c.items[i+n*(j-1)] for j in 1:k] for i in 1:n]
end
_mom_vec(x) = Vector{Float64}(vec(farr(x)))
"`M_.matched_irfs` -> (variable, shock, [(periods, values, weights), ...])"
function _mom_irf_rows(c)
    map(_mom_cell_rows(c)) do (v, s, inner)
        rows = _mom_cell_rows(inner)
        !isempty(rows) && all(r -> all(x -> x isa Cell, r), rows) &&                                  # {[ {[1] [2] [3]}; ... ]}
            (rows = [r2 for r in rows for x in r for r2 in _mom_cell_rows(x)])
        (String(v), String(s), [(_mom_vec(r[1]), _mom_vec(r[2]), _mom_vec(r[3])) for r in rows])
    end
end
_mom_irf_weight_rows(c) = [(String(r[1]), _mom_vec(r[2]), String(r[3]), String(r[4]), _mom_vec(r[5]), String(r[6]), _mom_vec(r[7])) for r in _mom_cell_rows(c)]
_mom_moment_rows(c) = MomentRow[(_mom_vec(r[1]), _mom_vec(r[2]), _mom_vec(r[3])) for r in _mom_cell_rows(c)]
_mom_moments_cell(rows) = _mom_cell([(ret(_row(a)), ret(_row(b)), ret(_row(c))) for (a, b, c) in rows], 3)

"The matched_moments, matched_irfs and matched_irfs_weights blocks: fields of M_, as the driver writes them."
function _mom_block!(ws, kind, st)
    M, m = ws.M_, ws.model
    val(x) = x isa Real ? Float64(x) : ret(farr(eval_value(m.session, string(x); raw=true)))
    old(k) = get(st, "overwrite", false) == true ? Vector{Any}[] : _mom_cell_rows(get(M, k, nothing))
    if kind == "matched_moments"
        M["matched_moments"] = _mom_moments_cell([(Float64.(q["endos"]), Float64.(q["lags"]), Float64.(q["powers"])) for q in st["moments"]])
    elseif kind == "matched_irfs"
        new = map(st["contents"]) do c
            inner = [(_mom_int_range(q["period1"], q["period2"]), val(q["value"]), val(q["weight"])) for q in c["periods_values_weights"]]
            Any[String(c["var"]), String(c["varexo"]), _mom_cell(inner, 3)]
        end
        M["matched_irfs"] = _mom_cell([old("matched_irfs"); new], 3)
    else
        new = [Any[String(c["endo1"]), val(c["periods1"]), String(c["exo1"]), String(c["endo2"]), val(c["periods2"]), String(c["exo2"]), val(c["weight"])] for c in st["contents"]]
        M["matched_irfs_weights"] = _mom_cell([old("matched_irfs_weights"); new], 7)
    end
    nothing
end

# ---------------------------------------------------------------------------------------------------- mom.run
"`[oo_, options_mom_, M_] = mom.run(bayestopt_, options_, oo_, estim_params_, M_, options_mom_)` on the workspace; returns options_mom_."
_mom_uses_optimiser(o, k) = any(v -> v isa Real && v == k, (x = get(o, "mode_compute", 0.0); y = get(o, "additional_optimizer_steps", Any[]);
                                                       vcat(x isa Cell ? x.items : Any[x], y isa Cell ? y.items : y isa AbstractArray ? vec(collect(Any, y)) : Any[y])))
# the options of method_of_moments by the estimator that reads them (default_option_mom_values.m, run.m and objective_function.m); Dynare 7.2 drops the others without a word
const _MOM_GMM_SMM = Set(["mom.bartlett_kernel_lag", "mom.se_tolx", "mom.weighting_matrix", "mom.weighting_matrix_scaling_factor", "datafile", "first_obs", "nobs", "prefilter", "xls_sheet", "xls_range"])
const _MOM_SMM_ONLY = Set(["mom.burnin", "mom.bounded_shock_support", "mom.simulation_multiple", "mom.seed"])
const _MOM_IRF_ONLY = Set(["add_tiny_number_to_cholesky", "drop", "relative_irf", "replic", "mom.simulation_method", "mom.irf_matching_file.name"])
# of the posterior sampling: read only with priors and mh_replic > 0 (or load_mh_file)
const _MOM_SAMPLING = Set(["mh_nblck", "mh_drop", "mh_conf_sig", "mh_jscale", "mh_init_scale_factor", "mh_recover", "MCMC_jumping_covariance", "sub_draws", "posterior_max_subsample_draws",
    "posterior_sampler_options.posterior_sampling_method", "posterior_sampler_options.sampling_opt", "mh_tune_jscale.status", "mh_tune_jscale.target", "mh_tune_jscale.guess", "nodiagnostic",
    "convergence.geweke.taper_steps", "convergence.geweke.geweke_interval", "convergence.rafterylewis.indicator", "convergence.rafterylewis.qrs", "convergence.brooksgelman.plotrows",
    "mh_initialize_from_previous_mcmc.status", "mh_initialize_from_previous_mcmc.directory", "mh_initialize_from_previous_mcmc.prior", "mh_initialize_from_previous_mcmc.record",
    "load_results_after_load_mh", "estimation.moments_posterior_density.indicator"])
# of a Bayesian estimation with or without sampling (mh_replic has a message of its own)
const _MOM_BAYES = Set(["plot_priors", "prior_trunc", "mh_posterior_mode_estimation", "load_mh_file"])

"""
Messages about the options `given` (fields of options_mom_) that Dynare 7.2, and JDyn, do not read for this estimator, with the names of the .mod file. `common`: the objective of IRF
matching uses one set of draws (JDyn's default above order 1), which reads the seed.
"""
function _mom_no_effect(given::Set{String}, method::AbstractString, order::Real, bayesian::Bool, mcmc::Bool, cova_compute::Bool, common::Bool, gmhmaxlik::Bool)
    names = Dict{String,String}(v => k for (k, v) in _MOM_OPTION_FIELDS)
    names["mh_tune_jscale.status"] = names["mh_tune_jscale.target"] = "mh_tune_jscale"
    out = String[]
    function say(keys_, why)
        ks = sort!(unique!(String[get(names, k, k) for k in keys_]))
        isempty(ks) || push!(out, "method_of_moments($(join(ks, ", "))): no effect in Dynare 7.2 or in JDyn: $why")
    end
    if method == "IRF_MATCHING"
        ignored = intersect(given, union(_MOM_GMM_SMM, _MOM_SMM_ONLY))
        order > 1 && common && delete!(ignored, "mom.seed")
        say(ignored, "mom_method=$method does not use it")
        order == 1 && say(intersect(given, Set(["drop", "replic"])), "at order 1 the impulse responses are not simulated")
    else
        say(intersect(given, method == "GMM" ? union(_MOM_IRF_ONLY, _MOM_SMM_ONLY) : _MOM_IRF_ONLY), "mom_method=$method does not use it")
    end
    "logdata" in given && say(("logdata",), "the data are used as they are: there is no loglinear option to take logs for")
    if !bayesian
        say(intersect(given, union(_MOM_SAMPLING, _MOM_BAYES)), "there are no priors")
    elseif !mcmc
        idle = intersect(given, _MOM_SAMPLING)
        gmhmaxlik && delete!(idle, "mh_jscale")
        say(idle, "there is no posterior sampling (mh_replic=0)")
    else                                                       # sub-options of a switch that is not given
        "mh_tune_jscale.status" in given || say(intersect(given, Set(["mh_tune_jscale.guess"])), "mh_tune_jscale is not given")
        "mh_initialize_from_previous_mcmc.status" in given ||
            say(filter(startswith("mh_initialize_from_previous_mcmc."), given), "mh_initialize_from_previous_mcmc is not given")
        "load_mh_file" in given || say(intersect(given, Set(["load_results_after_load_mh"])), "load_mh_file is not given")
    end
    method != "IRF_MATCHING" && !cova_compute && !mcmc && "cova_compute" in given && say(("cova_compute",), "the standard errors of GMM and SMM are computed all the same")
    out
end

function _mom_run!(ws::DynareWorkspace, o::MStruct; rng=nothing)
    m = ws.model
    replicate = _model_replicate_bugs(m) || _optb(ws, "replicate_dynare_bugs", false)
    text = get!(() -> String[], ws.state, :mom_text)::Vector{String}
    R = MomRun(ws, o, nothing, nothing, text, rng === nothing ? dynare_rng(ws) : rng, replicate, false, Float64[], get(o, "graph_format", get(ws.options_, "graph_format", nothing)))
    mm = get(o, "mom", nothing)
    (mm isa MStruct && haskey(mm, "mom_method")) || _mom_stop("the option mom_method (GMM, SMM or IRF_MATCHING) is needed")
    method = String(mm["mom_method"])
    method in ("GMM", "SMM", "IRF_MATCHING") || _mom_stop("unknown mom_method $method")
    given = Set{String}(keys(_flat_options(o)))
    _mom_log(R, "\n==== Method of Moments Estimation ($method) ====\n\n")
    has_estimated_params(m) || _mom_stop("You need to provide an 'estimated_params' block!")
    entries = _estimated_entries(m)[1]
    isempty(entries) && _mom_stop("The 'estimated_params' block must not be empty!")
    block = method == "IRF_MATCHING" ? "matched_irfs" : "matched_moments"
    _mom_empty(get(ws.M_, block, zeros(0, 0))) && _mom_stop("You need to provide a '$block' block for 'mom_method=$method'!")
    method == "GMM" && any(e -> haskey(e, "var") && !haskey(m.ix, e["var"]) || haskey(e, "var1") && !haskey(m.ix, e["var1"]), entries) &&
        _mom_stop("GMM estimation does not support measurement error(s) yet. Please specify them as a structural shock!")
    shapes = Int[Int(e["prior_distribution"]) for e in entries]
    any(==(0), shapes) && any(!=(0), shapes) &&
        _mom_stop("Estimation must be either fully Frequentist or fully Bayesian. Maybe you forgot to specify a prior distribution!")
    R.bayesian = all(!=(0), shapes)
    isempty(m.varobs) && _mom_stop("VAROBS statement is missing!")
    default_option_mom_values!(R, live_options(ws), dname(m))
    _mom_refuse(R, method)
    dir = String(o["dirname"])
    (isabspath(dir) || ".." in splitpath(dir)) && _mom_stop("dirname=$dir is not a folder below the .mod file's folder")
    m.options["M_.dname"] = dir
    ws.M_.dname = dir
    foreach(s -> mkpath(output_folder(m, s)), ("method_of_moments", "graphs"))
    mcmc = R.bayesian && (_mom_num(o["mh_replic"]) > 0 || _mom_true(o["load_mh_file"]))
    foreach(_mom_warn, _mom_no_effect(given, method, _mom_num(o["order"]), R.bayesian, mcmc, _mom_true(o["cova_compute"]), !replicate, _mom_uses_optimiser(o, 6)))
    blocks = [b for b in ("filter_initial_state", "heteroskedastic_shocks") if !isempty(_statements_of(m, b))]
    isempty(blocks) || _mom_warn("method_of_moments does not use these blocks, in Dynare 7.2 or in JDyn: $(join(blocks, ", "))")
    _set_state_space!(ws)
    mom = get(ws.oo_, "mom", nothing)
    mom = mom isa MStruct ? clone(mom) : MStruct()                       # fields of an earlier command stay
    ws.oo_["mom"] = mom
    if R.bayesian
        e = zeros(0, 0)
        post = _mom_struct!(mom, "posterior")
        post["optimization"] = MStruct(["mode" => e, "Variance" => e, "log_density" => e])
    end
    k = "mom_standard_errors_method"                                     # JDyn's own field, from options_
    haskey(ws.options_, k) && (o[k] = ws.options_[k])
    R.ws = DynareWorkspace(m, ws.M_, o, mom, ws.vars, ws.state)          # options_mom_ and oo_.mom stand in for options_ and oo_
    given = R.graph_format !== nothing                                   # otherwise JDyn's own default for the figures; Dynare's eps goes back into options_mom_
    given ? (o["graph_format"] = R.graph_format) : delete!(o, "graph_format")
    replicate && (o["replicate_dynare_bugs"] = true)                      # for the functions of estimation, which read it there
    try
        _with_options(() -> Base.invokelatest(_mom_estimate!, R, method, mcmc, ws.oo_), R.ws, _SOLVE_KINDS)
    finally
        delete!(o, "replicate_dynare_bugs")
        given || (o["graph_format"] = "eps")
        delete!(m.cache, :initial_check)
    end
    o
end

"Option combinations that JDyn does not run (none of them is ignored)."
function _mom_refuse(R::MomRun, method)
    o, mm = R.o, R.o["mom"]
    method == "IRF_MATCHING" && String(mm["simulation_method"]) != "STOCH_SIMUL" &&
        _mom_stop("simulation_method=$(mm["simulation_method"]) is not available (Dynare 7.2 only has STOCH_SIMUL)")
    for v in o["optimizer_vec"].items
        v isa AbstractString && continue
        n = Int(v)
        n == 11 && _mom_stop("online_auxiliary_filter (mode_compute=11) is only supported with likelihood-based estimation techniques!")
        haskey(_MOM_OPTIMISERS, n) || _mom_stop("Unknown optimizer!")
        n in (12, 102) && _mom_stop("mode_compute=$n ($(_MOM_OPTIMISERS[n])) needs MATLAB's Global Optimization Toolbox; it is not available under Octave, which JDyn " *
                                    "reproduces, and JDyn has no version of it")
    end
    _mom_num(o["order"]) >= 2 && n_exo_det(R.ws.model) > 0 && _mom_stop("varexo_det with order > 1 is not supported")
    nothing
end

"The keywords of `Estimation` from options_mom_ (only what mom.run and the functions it calls read)."
function _mom_estimation_kwargs(R::MomRun, method, P::MomProblem)
    ws, o = R.ws, R.o
    kw = Dict{Symbol,Any}(:mom => P, :statement => 0, :order => 1, :lik_init => 1, :kalman_algo => 0, :prefilter => 0, :mode_compute => 0, :loglinear => false)
    take(k, key=k) = (v = _getpath(o, k, nothing); (v === nothing || _mom_empty(v) || (v isa Real && isnan(v))) || (kw[Symbol(key)] = _jval(v)))
    if method != "IRF_MATCHING"
        for k in ("datafile", "first_obs", "nobs", "xls_range"); take(k); end
        _mom_num(o["xls_sheet"]) isa Float64 && _mom_num(o["xls_sheet"]) != 1 && take("xls_sheet")
        kw[:logdata] = _mom_true(o["logdata"])
        _apply_dataset!(ws, kw)
    end
    for k in ("prior_trunc", "optim_opt", "huge_number", "cova_compute", "gstep", "gradient_method", "gradient_epsilon", "silent_optimizer", "mh_replic", "mh_nblck", "mh_drop",
              "mh_conf_sig", "mh_jscale", "mh_init_scale_factor", "load_mh_file", "mh_recover", "MCMC_jumping_covariance", "sub_draws", "posterior_max_subsample_draws",
              "convergence.geweke.geweke_interval", "convergence.geweke.taper_steps", "convergence.rafterylewis.indicator", "convergence.rafterylewis.qrs",
              "convergence.brooksgelman.plotrows", "mh_initialize_from_previous_mcmc.status", "mh_initialize_from_previous_mcmc.directory",
              "mh_initialize_from_previous_mcmc.record", "mh_initialize_from_previous_mcmc.prior", "estimation.moments_posterior_density.indicator", "nodiagnostic")
        take(k)
    end
    take("posterior_sampler_options.sampling_opt", "posterior_sampler_options")
    take("posterior_sampler_options.posterior_sampling_method", "posterior_sampling_method")
    if _mom_true(_getpath(o, "mh_tune_jscale.status", nothing))
        for k in ("status", "target", "maxiter", "rho", "stepsize", "c1", "c2", "c3"); take("mh_tune_jscale." * k); end
        take("mh_tune_jscale.guess")
    end
    haskey(kw, :mh_replic) || (kw[:mh_replic] = 0)
    kw
end

"The estimation object: priors, bounds, start values (run.m, \"estimated parameters: checks and transformations\"). Returns `(est, hessian of the mode file or nothing)`."
function _mom_setup!(R::MomRun, method, oomom::MStruct)
    ws, o = R.ws, R.o
    m, mm, log = ws.model, o["mom"], t -> _mom_log(R, t)
    irfm = method == "IRF_MATCHING"
    P = MomProblem(method=Symbol(method), order=Int(_mom_num(o["order"])), pruning=_mom_true(o["pruning"]), k_order_solver=_mom_true(o["k_order_solver"]), replicate=R.replicate, rng=R.rng)
    obs_decl = Int[m.ie[v] for v in m.varobs]
    place = invperm(dr_ordering(m.lead_lag_incidence)[1])
    mm["obs_var"] = _col(place[obs_decl])
    if irfm
        P.data_moments, P.W, P.irf_index, P.irf = matched_irfs_blocks(_mom_irf_rows(ws.M_["matched_irfs"]), _mom_irf_weight_rows(get(ws.M_, "matched_irfs_weights", nothing)),
                                                                      obs_decl, m.n_exo, m.endo_names, m.exo_names; replicate=R.replicate)
        W = P.W
        P.W_diagonal = isdiag(W) ? diag(W) : nothing
        Winv = P.W_diagonal !== nothing ? Matrix(Diagonal(1 ./ P.W_diagonal)) : octave_exact() ? oinv(W) : (F = lu(W; check=false); issuccess(F) ? inv(F) : fill(Inf, size(W)))
        all(isfinite, Winv) || _mom_stop("There are NaN or Inf values in inv(W), check your weighting matrix!")
        U = P.W_diagonal !== nothing ? (all(>(0), diag(Winv)) ? Diagonal(sqrt.(diag(Winv))) : nothing) : _mom_chol(Winv)
        U === nothing && _mom_stop("Something wrong while computing log(det(inv(W))), check your weighting matrix!")
        P.Winv_logdet = 2 * _ssum(_mlog(Float64(v)) for v in diag(U))
        isfinite(P.Winv_logdet) || _mom_stop("There are NaN or Inf values in log(det(inv(W))), check your weighting matrix!")
        nobs = length(obs_decl)
        P.varobs_id = obs_decl
        P.matched_shocks = sort(unique(Int[div(k - 1, P.irf * nobs) + 1 for k in P.irf_index]))
        P.relative_irf, P.drop, P.replic, P.tiny = _mom_true(o["relative_irf"]), Int(_mom_num(o["drop"])), Int(_mom_num(o["replic"])), _mom_num(o["add_tiny_number_to_cholesky"])
        P.seed = haskey(mm, "seed") ? _mom_num(mm["seed"]) : 24051986.0                                       # for the common draws above order 1
        oomom["data_moments"] = _col(P.data_moments)
        oomom["weighting_info"] = MStruct(["W" => W, "Winv" => Winv, "Winv_logdet" => P.Winv_logdet])
        mm["irfIndex"] = _col(P.irf_index)
        o["irf"] = Float64(P.irf)
        P.transform = Base.invokelatest(_mom_transform!, R)
        nmom = length(P.irf_index)
    else
        P.moments = matched_moments_block(_mom_moment_rows(ws.M_["matched_moments"]), method; log=log)
        ws.M_["matched_moments"] = _mom_moments_cell(P.moments)
        nmom = length(P.moments)
        P.ar = Int(maximum(maximum(l) for (_, l, _) in P.moments) - minimum(minimum(l) for (_, l, _) in P.moments))
        o["ar"] = Float64(P.ar)
        for k in sort(unique(Int[Int(k) for (v, _, _) in P.moments for k in v]); by=k -> place[k])
            k in obs_decl || _mom_stop("You specified moments involving $(m.endo_names[k]), but it is not a varobs!")
        end
        bp = o["bandpass"]
        P.prefilter = _mom_true(o["prefilter"])
        P.scaling, P.se_tolx, P.kernel_lag = _mom_num(mm["weighting_matrix_scaling_factor"]), _mom_num(mm["se_tolx"]), Int(_mom_num(mm["bartlett_kernel_lag"]))
        P.lyapunov = _pruned_options(; qz_criterium=_mom_num(o["qz_criterium"]), lyapunov_complex_threshold=_mom_num(o["lyapunov_complex_threshold"]),
                                     lyapunov_doubling_tol=_mom_num(o["lyapunov_doubling_tol"]), schur_vec_tol=_mom_num(o["schur_vec_tol"]))
        gmm = method == "GMM"
        P.standard_errors_method = _mom_se_method(ws.options_)
        P.analytic_standard_errors, P.analytic_jacobian = gmm && _mom_true(mm["analytic_standard_errors"]), gmm && _mom_true(mm["analytic_jacobian"])
        P.filter = Dict{String,Any}("hp_filter" => _mom_num(o["hp_filter"]), "one_sided_hp_filter" => _mom_num(o["one_sided_hp_filter"]), "bandpass" => _mom_true(bp["indicator"]),
                                    "bandpass_K" => haskey(bp, "K") ? Int(_mom_num(bp["K"])) : 12, "passband" => haskey(bp, "passband") ? Tuple(_mom_vec(bp["passband"])) : (6.0, 32.0))
    end
    mm["mom_nbr"] = Float64(nmom)
    est = _make_estimation(m, Dict{String,Any}(String(k) => v for (k, v) in _mom_estimation_kwargs(R, method, P)))
    R.est, R.P = est, P
    nmom < est.n && _mom_stop("There must be at least as many moments as parameters for a $method estimation!")
    hessian0 = nothing
    mfile = o["mode_file"] isa AbstractString ? String(o["mode_file"]) : ""
    if !isempty(mfile) && !(R.bayesian && _mom_true(o["mh_posterior_mode_estimation"]))
        # check_mode_file.m, whose tests of options_.mode_compute are those of options_mom_
        mc = o["mode_compute"]
        est.x0, hessian0 = match_mode_file(est, read_mode_file(m, mfile); mode_compute=mc isa Real && mc == 0 ? 0 : 5)
    end
    try
        Base.invokelatest(write_prior_definition!, est)                                           # set_prior.m
    catch e
        e isa InterruptException && rethrow()
        @warn "method_of_moments: <dirname>/prior/definition.mat could not be written" exception = e
    end
    if !irfm
        if R.bayesian
            if !_mom_true(mm["penalized_estimator"])
                log("\nPriors were specified, but the penalized_estimator-option was not set.\nDynare sets penalized_estimator to 1. Conducting $method with penalty.")
                mm["penalized_estimator"] = 1.0
            end
            est.prior = Base.invokelatest(laplace_prior, est.prior; log=log, replicate=R.replicate)
            P.penalized = true
        elseif _mom_true(mm["penalized_estimator"])
            log("Penalized estimation turned off as you did not declare priors")
            mm["penalized_estimator"] = 0.0
        end
    end
    g = est.groups
    if !isempty(g.sx)
        n0 = est.n - length(g.sx)
        n0 == 1 || _mom_stop("an estimated skewness of a shock is not supported (Dynare 7.2 stops with 'mx_el_and: nonconformant arguments (op1 is $(est.n)x1, op2 is $(n0)x1)', " *
                             "and its simulated and theoretical moments are those of normal shocks)")
    end
    (size(skew_table(m), 1) > 0 || !isempty(g.sx)) && _warn_skewness_ignored(m, "method_of_moments")
    nstd = length(g.vx) + length(g.vn)
    if R.bayesian && !irfm
        plb, pub = prior_bounds(est.prior, _mom_num(o["prior_trunc"]))
        lb, ub = _mom_user_bounds(est)
        est.lb, est.ub = _matlab_max.(plb, lb), _matlab_min.(pub, ub)
    end
    for i in 1:nstd; est.lb[i] < 0 && (est.lb[i] = 0.0); end                    # set_correct_bounds_for_stderr_corr.m
    _mom_check_bounds(est)
    if irfm && R.bayesian          # (Laplace-type priors are finite wherever the standard deviation is)
        each = logpdf_each(est.prior, est.x0)
        bad = est.names[.!isfinite.(each)]
        isempty(bad) || _mom_stop("The initial value of the prior is -Inf! (the prior density at the initial values is zero or infinite for $(join(bad, ", ")))")
    end
    est, hessian0
end
"The bounds of the estimated_params block (correlations within [-1, 1])."
function _mom_user_bounds(est::Estimation)
    g = est.groups
    entries = [e for grp in (g.vx, g.vn, g.cx, g.cn, g.sx, g.i, g.p) for (e, _, _) in grp]
    lb, ub = Float64[_num(est, e["lower_bound"]) for e in entries], Float64[_num(est, e["upper_bound"]) for e in entries]
    k = length(g.vx)+length(g.vn)+1:length(g.vx)+length(g.vn)+length(g.cx)+length(g.cn)
    lb[k] = clamp.(lb[k], -1, 1); ub[k] = clamp.(ub[k], -1, 1)
    lb, ub
end
"check_prior_bounds.m"
function _mom_check_bounds(est::Estimation)
    bad = Int[i for i in 1:est.n if est.x0[i] < est.lb[i] || est.x0[i] > est.ub[i]]
    if !isempty(bad)
        nm = est.names[bad]
        cc, sk = any(startswith("corr "), nm), any(startswith("skew "), nm)
        _mom_error("Initial value(s) of $(join(nm, ", ")) are outside parameter bounds.\nPotentially, you should set" *
                   (cc ? "\n- correlations to be within theoretical bound of [-1;1]" : "") *
                   (sk ? "\n- skewness coefficients to be within theoretical bound of [-0.9953;0.9953] of the skew normal distribution" : "") *
                   (cc || sk ? "\n- prior_trunc = 0\n" : " prior_trunc = 0. ") *
                   "If you used the mode_file-option, check whether your mode-file is consistent with the priors.")
    end
    ig = est.names[(est.prior.shape .== 4) .& (est.x0 .== 0)]
    isempty(ig) || _mom_error("Initial value(s) of $(join(ig, ", ")) is zero. This is not allowed when using an inverse gamma prior.\n")
    nothing
end

"""
`mom.check_irf_matching_file` and the call of the user's function: a Julia function (`method_of_moments!(ws; irf_matching_file=f)`, or
`dynare(...; functions=Dict(name => f))`) or the .m file (interpreted).
"""
function _mom_transform!(R::MomRun)
    ws, mm = R.ws, R.o["mom"]
    m = ws.model
    given = mm["irf_matching_file"]["name"]
    names = (endo_names=m.endo_names, exo_names=m.exo_names, param_names=m.param_names)
    function julia(f)
        function (irfs, params, Sigma_e, ys, theta)
            r = f(irfs, (; names..., params=params, Sigma_e=Sigma_e, ys=ys))
            r isa Tuple ? (Array{Float64,3}(r[1]), r[2] != 0) : (Array{Float64,3}(r), false)
        end
    end
    if given isa Function
        mm["irf_matching_file"] = MStruct(["name" => string(nameof(given)), "path" => ""])
        return julia(given)
    end
    text = given isa AbstractString ? String(given) : ""
    if isempty(text)
        mm["irf_matching_file"] = MStruct(["name" => "", "path" => ""])
        return nothing
    end
    path, base = dirname(text), basename(text)
    stem, ext = splitext(base)
    mm["irf_matching_file"] = MStruct(["name" => stem, "path" => isempty(path) ? "." : path])
    ext in ("", ".m") || _mom_stop("'irf_matching_file' needs to point towards a MATLAB function with extension '.m'!")
    f = m.functions isa AbstractDict ? get(m.functions, stem, nothing) : nothing
    f isa Function && return julia(f)
    dir = joinpath(m.mod_dir, path)
    isfile(joinpath(dir, stem * ".m")) || _mom_stop("Could not find a 'irf_matching_file' called '$(isempty(path) ? "." : path)/$stem.m'!")
    path in ("", ".") || _mom_log(R, "\nAdding $path to MATLAB's path.")
    call = matlab_function_caller(dir)
    M0 = m.session === nothing ? clone(ws.M_) : snapshot(m.session.host.M)
    haskey(M0, "endo_names") || (M0 = clone(ws.M_))
    function interpreted(irfs, params, Sigma_e, ys, theta)
        M = clone(M0)
        M["params"] = ret(_col(params))
        M["Sigma_e"] = ret(copy(Sigma_e))
        r = call(stem, Any[copy(irfs), M, clone(R.o), ret(_col(ys))], 2)
        length(r) >= 2 || _mom_stop("$stem: the irf_matching_file must return the impulse responses and an error indicator")
        a = r[1]
        a = a isa Array{Float64,3} ? a : Array{Float64,3}(reshape(Float64.(collect(a)), size(irfs)))
        size(a) == size(irfs) || _mom_stop("$stem returned impulse responses of size $(size(a)), expected $(size(irfs))")
        a, any(!=(0), farr(r[2]))
    end
end

# ---------------------------------------------------------------------------------------------------- after the options
"""
`options_.mom_standard_errors_method` (JDyn's own, for GMM and SMM outside Octave mode): "check" (the default: Dynare's standard errors, and a warning where rounding
makes the numerical derivatives unreliable), "adaptive" (`_mom_adaptive_standard_errors`) or "off" (Dynare's, no check).
"""
function _mom_se_method(O::MStruct)
    v = _getpath(O, "mom_standard_errors_method", nothing)
    v === nothing || (v isa AbstractArray && isempty(v)) ? (return "check") : nothing
    v isa AbstractString && lowercase(v) in ("check", "adaptive", "off", "") || _mom_stop("options_.mom_standard_errors_method must be 'check', 'adaptive' or 'off'")
    isempty(v) ? "off" : lowercase(v)
end

"`check_steady_state_changes_parameters` and the steady state at the initial parameters (oo_.steady_state)"
function _mom_steady!(R::MomRun, host_oo::MStruct)
    est, P, m = R.est, R.P, R.ws.model
    p0 = model_params(est, est.x0)
    xs = exo_steady(m)
    local ys, p1
    try
        ys, p1 = steady_state(m; params=copy(p0))
    catch e
        e isa SteadyStateError || rethrow()
        _mom_log(R, "\nThe steady state at the initial parameters cannot be computed.")
        _mom_stop(dynare_error_message(Float64[e.code == 0 ? 20 : e.code, e.penalty]))
    end
    for (i, v) in enumerate(m.endo_names); m.initval[v] = ys[i]; end                    # restored by _with_options after the command
    est.solve_cache = nothing
    host_oo["steady_state"] = _col(ys)
    host_oo["exo_steady_state"] = _col(xs)
    k = Int[i for (_, i, _) in est.groups.p]
    changed, derived = Int[], Int[]
    if !isempty(k)
        p2 = copy(p0); p2[k] = p2[k] .* 1.01
        q2 = try steady_state(m; params=copy(p2))[2] catch e; e isa SteadyStateError || rethrow(); nothing end
        changed = Int[i for i in k if p1[i] != p0[i] || (q2 !== nothing && q2[i] != p2[i])]
        # the parameters that the steady state sets from the estimated ones: Dynare looks at the estimated ones only
        if P.method == :GMM && (P.analytic_standard_errors || P.analytic_jacobian)
            for q in Any[q2, isempty(changed) && any(iszero, p0[k]) ? (p3 = copy(p0); p3[k] .+= 1e-3; try steady_state(m; params=p3)[2] catch e; e isa SteadyStateError || rethrow(); nothing end) : nothing]
                q === nothing || union!(derived, Int[i for i in setdiff(eachindex(p0), k) if !isequal(q[i], p1[i])])
            end
        end
    end
    if isempty(changed) && !isempty(derived) && !dynare_bug("mom-analytic-se-steady-state-parameters", R.replicate)
        _mom_log(R, "\nThe steady state sets $(join(m.param_names[derived], ", ")) from the estimated parameters: for the analytical derivatives of the moments, the derivatives of\n" *
                    "the dynamic model and of the steady state will be computed numerically. Option 'analytic_derivation_mode' reset to -2.")
        R.o["analytic_derivation_mode"] = -2.0
        P.analytic_derivation_mode = -2
    end
    if !isempty(changed)
        _mom_log(R, "\nThe steady state file internally changed the values of the following estimated parameters:\n$(join(m.param_names[changed], ", "))\n" *
                    "This will override the parameter values and may lead to wrong results.\nCheck whether this is really intended.")
        _mom_warn("The steady state file internally changes the values of the estimated parameters.")
        # run.m switches to numerical derivatives for analytic_standard_errors only; analytic_jacobian needs them as well
        if P.method == :GMM && (P.analytic_standard_errors || P.analytic_jacobian && !dynare_bug("mom-jacobian-numerical-switch", R.replicate))
            _mom_log(R, "For analytical standard errors, the parameter-Jacobians of the dynamic model and of the steady-state will be computed numerically,\n" *
                        "because the steady-state changes estimated parameters. Option 'analytic_derivation_mode' reset to -2.")
            R.o["analytic_derivation_mode"] = -2.0
            # fjaco reads options_.dynatol, which default_option_mom_values.m does not hand over to options_mom_
            P.analytic_standard_errors && dynare_bug("mom-analytic-standard-errors-stop", R.replicate) &&
                _mom_stop("structure has no member 'dynatol' (Dynare 7.2 stops here: analytic_standard_errors does not run when the steady state changes estimated " *
                          "parameters; JDyn runs it with replicate_dynare_bugs=false)")
            P.analytic_derivation_mode = -2
        end
    end
    # test_for_deep_parameters_calibration.m, after the steady state set its parameters (Dynare warns before as well)
    nan = m.param_names[isnan.(p1)]
    isempty(nan) || _mom_warn("Some of the parameters have no value ($(join(nan, ", "))) when using method_of_moments. If these parameters are not initialized in a steadystate " *
                              "file or a steady_state_model-block, Dynare may not be able to solve the model.")
    nothing
end

"\"checks for objective function at initial parameters\": the value with the identity weighting matrix (GMM, SMM)"
function _mom_initial_value!(R::MomRun, oomom::MStruct)
    est, P, o = R.est, R.P, R.o
    irfm = P.method == :IRF_MATCHING
    irfm || (_mom_set_Sw!(R, Matrix{Float64}(I, length(P.moments), length(P.moments))); oomom["weighting_info"] = MStruct(["Sw" => copy(P.Sw)]))
    r = _dsge_likelihood(est, est.x0)
    if r[2] != 0
        _mom_log(R, "method_of_moments: Error in computing the objective function for initial parameter values")
        _mom_true(o["noprint"]) || _mom_stop("the objective function cannot be computed at the initial parameter values: " *
            dynare_error_message(Float64[r[2], r[2] == 20 ? r[3] : NaN]; qz_zero_threshold=_mom_num(o["qz_zero_threshold"])))
    end
    isnan(r[1]) && _mom_stop("The initial value of the objective function " * (irfm ? "" : "with identity weighting matrix ") * "is NaN!")
    est.model.cache[:initial_check] = (copy(est.x0), r[2])
    _mom_log(R, "Initial value of the moment objective function" * (irfm ? "" : @sprintf(" with %4.1f times identity weighting matrix", P.scaling)) * @sprintf(": %6.4f \n", r[1]))
    r[1]
end
"The weighting matrix's factor; the values of the objective kept for the optimisers' end points are those of the old one."
_mom_set_Sw!(R::MomRun, Sw::Matrix{Float64}) = (R.P.Sw = Sw; delete!(R.est.model.cache, :disc_evals_est); nothing)

function _mom_info(R::MomRun, method)
    o, mm, P = R.o, R.o["mom"], R.P
    t = "\n---------------------------------------------------\n"
    if method == "IRF_MATCHING"
        t *= (R.bayesian ? "Bayesian" : "Frequentist") * " Impulse Response Function Matching with"
        f = mm["irf_matching_file"]
        isempty(f["name"]) || (t *= "\n  - irf_matching_file: $(f["path"])/$(f["name"]).m")
    else
        t *= (method == "SMM" ? "Simulated" : "General") * " method of moments with"
        t *= P.prefilter ? "\n  - centered moments (prefilter=1)" : "\n  - uncentered moments (prefilter=0)"
        F = P.filter
        F["hp_filter"] != 0 && (t *= @sprintf("\n  - HP filter with lambda=%4.1f", F["hp_filter"]))
        F["one_sided_hp_filter"] != 0 && (t *= @sprintf("\n  - One-sided HP filter with lambda=%4.1f", F["one_sided_hp_filter"]))
        F["bandpass"] && (t *= @sprintf("\n  - Bandpass filter with passband [%4.1f,%4.1f]", F["passband"][1], F["passband"][2]))
        P.penalized && (t *= "\n  - penalized estimation using deviation from prior mean and weighted with prior precision")
    end
    for (i, v) in enumerate(o["optimizer_vec"].items)
        t *= "\n  " * (i == 1 ? "- optimizer (mode_compute" : "            (additional_optimizer_steps") * (v isa AbstractString ? "=$v): user-defined" : "=$(Int(v))): $(_MOM_OPTIMISERS[Int(v)])")
        _mom_true(o["silent_optimizer"]) && (t *= " (silent)")
        P.analytic_jacobian && v isa Real && Int(v) in (1, 3, 4, 13, 101) && (t *= " (using analytical Jacobian)")
    end
    order = Int(_mom_num(o["order"]))
    t *= "\n  - stochastic simulations with perturbation order: $order" * (order > 1 && P.pruning ? " (with pruning)" : "")
    if method != "IRF_MATCHING"
        t *= "\n  - standard errors: " * (P.analytic_standard_errors ? "analytic" : "numerical") * " derivatives\n  - number of matched moments: $(length(P.moments))"
    else
        t *= "\n  - number of matched IRFs: $(length(P.irf_index))"
    end
    _mom_log(R, t * "\n  - number of parameters: $(R.est.n)\n\n")
end

"`M_ = set_all_parameters(xparam, estim_params_, M_)`"
_mom_set_parameters!(R::MomRun, theta) = (R.theta = copy(theta); _apply_theta!(R.ws, R.est, theta); nothing)
_mom_prior_restrictions_file(R::MomRun) = isfile(joinpath(R.ws.model.mod_dir, R.ws.model.name * "_prior_restrictions.m"))

function _mom_estimate!(R::MomRun, method, mcmc::Bool, host_oo::MStruct)
    ws, o = R.ws, R.o
    m, mm, oomom = ws.model, o["mom"], ws.oo_
    irfm = method == "IRF_MATCHING"
    est, hessian0 = Base.invokelatest(_mom_setup!, R, method, oomom)
    P = R.P
    _mom_prior_restrictions_file(R) &&
        _mom_warn("$(m.name)_prior_restrictions.m is not used by method_of_moments (Dynare 7.2 registers the file, its objective function never calls it).")
    if R.bayesian
        Base.invokelatest(_fig_est!, ws, :prior, est)
    elseif haskey(o, "mh_replic") && _mom_num(o["mh_replic"]) > 0
        _mom_log(R, "Setting 'mh_replic=0' as you did not declare priors.")
        o["mh_replic"] = 0.0
    end
    R.bayesian && _store_prior!(oomom, est)
    _mom_set_parameters!(R, est.x0)
    slice_prior = mcmc && Base.invokelatest(_mom_sampler_options!, R)
    mh_mode = R.bayesian && _mom_true(o["mh_posterior_mode_estimation"])
    irfm || Base.invokelatest(_mom_data!, R, method, oomom)
    Base.invokelatest(_mom_steady!, R, host_oo)
    # k_order_perturbation reads options_.verbosity, which default_option_mom_values.m does not hand over to options_mom_
    (P.order > 2 || P.k_order_solver) && dynare_bug("mom-order-3-stops", R.replicate) &&
        _mom_stop("structure has no member 'verbosity' (Dynare 7.2 stops here: method_of_moments with order=3 or k_order_solver does not run; JDyn runs it with " *
                  "replicate_dynare_bugs=false)")
    # the warning says that order 1 is used; objective_function.m goes by options_mom_.order although the rules are of order 1
    P.linear && dynare_bug("mom-linear-higher-order-stops", R.replicate) && !irfm &&
        _mom_stop("structure has no member '$(method == "GMM" ? "ghxx" : "ghs2")' (Dynare 7.2 stops here: GMM and SMM above order 1 do not run for a linear model; JDyn runs " *
                  "them at order 1 with replicate_dynare_bugs=false)")
    _mom_initial_value!(R, oomom)
    Base.invokelatest(_mom_info, R, method)
    cova = _mom_true(o["cova_compute"])
    mode = nothing
    stdh = fill(NaN, est.n)
    if !irfm
        theta = Base.invokelatest(_mom_mode_gmm_smm!, R, method, oomom)
        mode, stdh = Base.invokelatest(_mom_covariance!, R, theta, cova, oomom)
    elseif !mh_mode
        mode = Base.invokelatest(_mom_mode_irf!, R, hessian0, cova, oomom)
        theta = copy(mode.x)
        if R.bayesian
            op = oomom["posterior"]["optimization"]
            op["mode"] = _col(theta); op["log_density"] = mode.log_posterior
            cova && (op["Variance"] = mode.inv_hessian !== nothing ? copy(mode.inv_hessian) : mode.inv_hessian_dyn)
        end
        cova && (stdh = mode.inv_hessian !== nothing ? mode_std(mode) : dynare_std(mode.inv_hessian_dyn))
    else
        theta = prior_mode(est.prior)
        for i in eachindex(theta)
            (isnan(theta[i]) || theta[i] < est.lb[i] || theta[i] > est.ub[i]) && (theta[i] = est.prior.p1[i])
        end
    end
    # display estimation results at the mode
    if R.bayesian && !P.penalized && !mh_mode
        _mom_table!(R, oomom, theta, stdh, "Posterior", "posterior")
        if cova
            lap = mode.inv_hessian === nothing ? NaN : Base.invokelatest(laplace, est, theta, mode.inv_hessian)
            _mom_struct!(oomom, "MarginalDensity")["LaplaceApproximation"] = lap
            _mom_log(R, @sprintf("\nLog data density [Laplace approximation] is %f.", lap))
        end
    elseif !R.bayesian || P.penalized
        _mom_table!(R, oomom, theta, stdh, method, lowercase(method))
    end
    cova && !mh_mode && Base.invokelatest(_mom_check_hessian, R, theta, mode.hessian)
    _mom_true(o["mode_check"]["status"]) && !mh_mode && Base.invokelatest(_mom_mode_check!, R, theta)
    if mcmc
        theta = Base.invokelatest(_mom_mcmc!, R, theta, mode, mh_mode, slice_prior, cova, oomom)
        theta === nothing && return _mom_set_parameters!(R, R.theta)            # the return of run.m after mh_posterior_mode_estimation
    end
    _mom_set_parameters!(R, theta)
    P.want_all_irfs = true
    code = _dsge_likelihood(est, theta)[2]
    last = code == 0 ? P.last : nothing
    _mom_store_final!(oomom, last, irfm)
    if !irfm
        J = last === nothing ? nothing : Base.invokelatest(mom_j_test, est, P, theta, last.Q, last.model_moments)
        oomom["J_test"] = J === nothing ? zeros(0, 0) : MStruct([String(k) => v for (k, v) in pairs(J)])
        J === nothing || _mom_log(R, @sprintf("\nValue of J-test statistic: %f\np-value of J-test statistic: %f", J.j_stat, J.p_val))
    elseif last !== nothing
        Base.invokelatest(_mom_graph_irfs!, R, last)
    end
    last === nothing || Base.invokelatest(_mom_comparison!, R, last, method)
    ws.state[:mom_last] = (est=est, problem=P, mode=mode, theta=copy(theta), last=last)
    # run.m clears the function handle after the save(), so that Octave stops here
    _mom_prior_restrictions_file(R) && dynare_bug("mom-prior-restrictions-file", R.replicate) &&
        _mom_stop("save: error while writing '' to MAT file (Dynare 7.2 in Octave with a prior restrictions file; the estimation itself does not use the file)")
    Base.invokelatest(_mom_save_results, R)
    if P.k_order_solver && !P.pruning && method == "SMM"
        haskey(o, "DynareRandomStreams") && (o["DynareRandomStreams"]["seed"] = mm["seed"])
    end
    _mom_log(R, "\n==== Method of Moments Estimation ($method) Completed ====\n\n")
    f = get(mm, "irf_matching_file", nothing)
    # rmpath(options_mom_.irf_matching_file.path) looks for the field in the wrong place
    irfm && f isa MStruct && !(f["path"] in ("", ".")) && dynare_bug("mom-irf-file-other-folder", R.replicate) &&
        _mom_stop("structure has no member 'irf_matching_file' (Dynare 7.2 stops after the estimation when the irf_matching_file is in another folder; all results are there)")
    nothing
end

# ---------------------------------------------------------------------------------------------------- the optimisers
"`dynare_minimize_objective` for one optimiser of the list: the end point, the value there, the optimiser's Hessian (or `nothing`) and `optimization_info`"
function _mom_minimise!(R::MomRun, step, x::Vector{Float64}, hessian0)
    est, o = R.est, R.o
    eo = est.options
    eo["initial_hessian"] = hessian0
    delete!(eo, "optimizer_hessian")
    # analytic_gradient_wrapper: the optimisers of options_mom_.mom.analytic_jacobian_optimizers
    eo["analytic_derivation"] = R.P.analytic_jacobian && step isa Real && Int(step) in (1, 3, 4, 101)
    n = step isa AbstractString ? -1 : Int(step)
    if step isa AbstractString
        isfile(joinpath(est.model.mod_dir, step * ".m")) || _mom_stop("mode_compute=$step: $step.m was not found next to the .mod file (Dynare: 'Optimization algorithm ... is unknown!')")
        eo["mode_compute_fun"] = String(step)
    end
    est.model.cache[:initial_check] = (copy(x), 0)
    mode = try
        Base.invokelatest(posterior_mode, est; x0=x, mode_compute=n, compute_hessian=false, rng=R.rng, replicate_dynare_bugs=R.replicate)
    finally
        eo["analytic_derivation"] = false
        eo["initial_hessian"] = nothing
    end
    n == 6 && (o["mh_jscale"] = Float64(eo["mh_jscale"]))
    h = get(eo, "optimizer_hessian", nothing)
    h === nothing || (h = reshape(Matrix{Float64}(h), est.n, est.n))
    copy(mode.x), -mode.log_posterior, h, MStruct(["funcCount" => Float64(mode.nfev), "message" => mode.message])
end

"mom.mode_compute_irf_matching: the optimisers one after the other, the Hessian at the end and the mode file"
function _mom_mode_irf!(R::MomRun, hessian0, cova::Bool, oomom::MStruct)
    est, o = R.est, R.o
    x, hh = copy(est.x0), hessian0
    verbose = _mom_true(o["mom"]["verbose"])
    tree = zeros(0, 0)
    fval = NaN
    out = ModeResult(x, est.names, NaN)
    hh_iter = nothing
    for (it, step) in enumerate(o["optimizer_vec"].items)
        info = zeros(0, 0)
        zero_ = step isa Real && step == 0
        if zero_
            fval = _dsge_likelihood(est, x)[1]
        else
            x, fval, hh, info = Base.invokelatest(_mom_minimise!, R, step, x, hh)
        end
        _mom_log(R, @sprintf("\nMode Compute Iteration %d: Value of minimized moment distance objective function: %12.10f.", it, fval))
        if verbose
            sd = Any[NaN for _ in 1:est.n]
            if cova
                hh_iter = zero_ ? hh : Base.invokelatest(hessian, est, x)
                if hh_iter !== nothing
                    _set_inv_hessian!(out, hh_iter)
                    sd = out.inv_hessian !== nothing ? mode_std(out) : dynare_std(out.inv_hessian_dyn)
                end
            end
            name = R.bayesian ? "posterior_iter_$it" : "iter_$it"
            tree isa MStruct || (tree = MStruct())
            T = MStruct()
            _mom_table!(R, T, x, sd, "$(R.bayesian ? "BAYESIAN" : "FREQUENTIST") IRF MATCHING (OPTIM ITERATION $it) VERBOSE", name)
            T["optimization_info"] = info
            tree[name] = T
        end
    end
    out.x = copy(x); out.log_posterior = -fval
    cova && (hh = verbose && hh_iter !== nothing ? hh_iter : Base.invokelatest(hessian, est, x))
    hh === nothing || (out.hessian = Matrix{Float64}(hh))
    cova && _set_inv_hessian!(out, out.hessian)
    oomom["verbose"] = tree
    data = Dict{String,Any}("xparam1" => reshape(copy(x), :, 1), "parameter_names" => reshape(copy(est.names), :, 1), "fval" => fval)
    mc = o["mode_compute"]
    (cova || mc isa Real && Int(mc) in (5, 6)) && (data["hh"] = out.hessian === nothing ? zeros(0, 0) : out.hessian)
    _mom_write_mat(R, "$(est.model.name)_mode.mat", data)
    out
end
"A MAT-file in <dirname>/method_of_moments/"
_mom_write_mat(R::MomRun, name, data; sub="method_of_moments") = (d = output_folder(R.ws.model, sub); mkpath(d); mat_write(joinpath(d, name), data))

# ---------------------------------------------------------------------------------------------------- GMM and SMM
"\"datafile: checks and transformations\" and \"SMM: Get shock series\" of run.m"
function _mom_data!(R::MomRun, method, oomom::MStruct)
    est, P, o, mm, m = R.est, R.P, R.o, R.o["mom"], R.ws.model
    df = get(est.options, "datafile", nothing)
    df isa AbstractString && splitext(basename(df))[1] == m.name &&
        _mom_stop("'datafile' and mod file are not allowed to have the same name; change the name of the 'datafile'!")
    o["nobs"] = Float64(est.nobs)
    P.ar > est.nobs + 1 && _mom_stop("Dataset is too short to compute higher than first moments!")
    F = P.filter
    est.data_index !== nothing && (F["hp_filter"] != 0 || F["one_sided_hp_filter"] != 0 || F["bandpass"]) && _mom_stop("missing data is incompatible with filtering data!")
    _mom_log(R, "Computing data moments. Note that NaN values in the moments (due to leads and lags or missing data) are replaced by the mean of the corresponding moment.")
    mom_set_data_moments!(P, est.rawdata)
    oomom["data_moments"] = _col(P.data_moments)
    oomom["m_data"] = copy(P.m_data)
    method == "SMM" || return nothing
    tau = _mom_num(mm["simulation_multiple"])
    P.long = floor(Int, tau * est.nobs + 0.5)
    burnin = Int(_mom_num(mm["burnin"]))
    P.variance_correction_factor = 1 + 1 / tau
    rng = OctaveRNG(_mom_num(mm["seed"]))                                        # set_dynare_random_generator_state(seed, seed)
    P.shock_series = randn(rng, P.long + burnin, m.n_exo)
    declared = !isempty(est.groups.vn) || !isempty(est.groups.cn)
    H = _me_of(R.ws)
    P.ME_shock_series = randn(rng, P.long, declared || H !== nothing ? length(est.varobs) : 1)
    if _mom_true(mm["bounded_shock_support"])
        P.shock_series .= clamp.(P.shock_series, -2.0, 2.0)
        me = P.ME_shock_series
        me .= max.(me, -2.0)
        # run.m writes the lower cut twice: values above 2 stay.  The draws matter where there are measurement errors
        used = declared || (H !== nothing && any(!=(0), H))
        any(>(2), me) && !(used && dynare_bug("mom-bounded-support-measurement-errors", R.replicate)) && (me .= min.(me, 2.0))
    end
    mm["long"] = Float64(P.long); mm["variance_correction_factor"] = P.variance_correction_factor
    mm["shock_series"] = P.shock_series; mm["ME_shock_series"] = P.ME_shock_series
    nothing
end

"The weighting matrix of one stage and Woptflag"
function _mom_weighting(R::MomRun, name::AbstractString, stage::Int, moments)
    P, log = R.P, t -> _mom_log(R, t)
    n, kind = length(P.moments), lowercase(name)
    if kind == "identity_matrix"
        log("  - identity weighting matrix")
        return Matrix{Float64}(I, n, n), false
    elseif kind in ("diagonal", "optimal")
        log("  - $(kind == "diagonal" ? "diagonal of " : "")optimal weighting matrix (Bartlett kernel with $(P.kernel_lag) lags)")
        log("    and using $(stage == 1 ? "data-moments as initial" : "previous stage") estimate of model-moments")
        W = optimal_weighting_matrix(P.m_data, stage == 1 ? P.data_moments : moments, P.kernel_lag)
        return kind == "diagonal" ? (Matrix(Diagonal(W)), false) : (W, stage > 1)
    end
    log("  - user-specified weighting matrix")
    W = try
        w = mat_read(resolve_mat_file(R.ws.model, name))["weighting_matrix"]
        w isa Real ? fill(Float64(w), 1, 1) : Matrix{Float64}(w)
    catch e
        e isa Union{EstimationError,KeyError} || rethrow()
        _mom_stop("No matrix named 'weighting_matrix' could be found in $name.mat !")
    end
    size(W) == (n, n) || _mom_stop("'weighting_matrix' must be square and have $n rows and columns!")
    W, false
end

"mom.mode_compute_gmm_smm: the stages (weighting matrices) and the optimisers of each; returns the estimates"
function _mom_mode_gmm_smm!(R::MomRun, method, oomom::MStruct)
    est, P, o = R.est, R.P, R.o
    x = copy(est.x0)
    wm = o["mom"]["weighting_matrix"]
    names = wm isa Cell ? String[String(v) for v in vec(wm.items)] : [String(wm)]
    length(names) > 1 && !any(v -> lowercase(v) in ("diagonal", "optimal"), names) &&
        _mom_log(R, "\nYou did not specify the use of an optimal or diagonal weighting matrix. There is no point in running an iterated method of moments.")
    verbose = _mom_true(o["mom"]["verbose"])
    tree, moments = zeros(0, 0), Float64[]
    for (stage, name) in enumerate(names)
        _mom_log(R, "Estimation stage $stage")
        W, P.Woptflag = Base.invokelatest(_mom_weighting, R, name, stage, moments)
        U = _mom_chol(W)
        U === nothing && _mom_stop("Specified 'weighting_matrix' is not positive definite. Check whether your model implies stochastic singularity!")
        _mom_set_Sw!(R, U)
        for (it, step) in enumerate(o["optimizer_vec"].items)
            info = zeros(0, 0)
            if step isa Real && step == 0
                fval = _dsge_likelihood(est, x)[1]
            elseif step isa Real && step == 13
                x, fval, info = Base.invokelatest(_mom_lsqnonlin, R, x)
            else
                x, fval, _, info = Base.invokelatest(_mom_minimise!, R, step, x, nothing)
            end
            _mom_log(R, @sprintf("\nStage %d Iteration %d: Value of minimized moment distance objective function: %12.10f.", stage, it, fval))
            if verbose
                field = "$(lowercase(method))_stage_$(stage)_iter_$it"
                tree isa MStruct || (tree = MStruct())
                T = MStruct()
                _mom_table!(R, T, x, fill(NaN, est.n), "FREQUENTIST $method (STAGE $stage ITERATION $it) VERBOSE", field)
                T["optimization_info"] = info
                tree[field] = T
            end
        end
        _dsge_likelihood(est, x)
        P.last === nothing && _mom_stop("the model has no solution at the end point of the optimiser")
        moments = P.last.model_moments
    end
    oomom["weighting_info"] = MStruct(["Woptflag" => P.Woptflag, "Sw" => copy(P.Sw)])
    oomom["verbose"] = tree
    x
end

"`case 13` of dynare_minimize_objective.m (Octave: the optim package's lsqnonlin)"
function _mom_lsqnonlin(R::MomRun, x::Vector{Float64})
    est, P = R.est, R.P
    opt = _parse_optim_opt(est.options["optim_opt"])
    for k in collect(keys(opt))
        lowercase(k) == "useparallel" || continue
        v = pop!(opt, k)
        (v == 1 || lowercase(string(v)) == "true") && _mom_warn("optim=('UseParallel', true) with mode_compute=13: Octave's lsqnonlin does not know the option (optimset: unrecognized " *
                                                                "option) and the run is serial; the numbers are the same")
    end
    p, resid, flag, out = lsqnonlin_octave(th -> mom_residuals(est, P, th), x, est.lb, est.ub; options=dynare_lsqnonlin_options(opt; silent=_mom_true(R.o["silent_optimizer"]),
        analytic=P.analytic_jacobian), jacobian=P.analytic_jacobian ? (th -> mom_residuals_jacobian(est, P, th)) : nothing)
    p, _sqdot(resid, resid), MStruct(["exitflag" => Float64(flag), "funcCount" => Float64(out.nobjf)])
end

"\"compute standard errors at mode\" of run.m (GMM, SMM): the mode with its Hessian, and the standard errors"
function _mom_covariance!(R::MomRun, theta, cova::Bool, oomom::MStruct)
    est, P = R.est, R.P
    _mom_set_parameters!(R, theta)
    P.compute_derivs = P.analytic_standard_errors
    try
        _dsge_likelihood(est, theta)
    finally
        P.compute_derivs = false
    end
    last = P.last
    last === nothing && _mom_stop("the model has no solution at the end point of the optimiser")
    _mom_store_final!(oomom, last, false)
    se, cov = Base.invokelatest(mom_standard_errors, est, P, theta, last.model_moments, last.derivs; log=t -> _mom_log(R, t), warn=_mom_warn)
    mode = ModeResult(copy(theta), est.names, NaN)
    cova && (mode.hessian = octave_exact() ? oinv(cov) : (all(isfinite, cov) && (F = lu(cov; check=false); issuccess(F)) ? inv(F) : fill(any(isnan, cov) ? NaN : Inf, size(cov))))
    mode, se
end

function _mom_store_final!(oomom::MStruct, last, irfm::Bool)
    e = zeros(0, 0)
    oomom["Q"] = last === nothing ? e : last.Q
    oomom["model_moments"] = last === nothing ? e : _col(last.model_moments)
    oomom["model_moments_params_derivs"] = last === nothing || last.derivs === nothing ? e : copy(last.derivs)
    irfm && (oomom["irf_model_varobs"] = last === nothing ? e : size(last.irf_model_varobs, 3) == 1 ? last.irf_model_varobs[:, :, 1] : copy(last.irf_model_varobs))
    nothing
end

# ---------------------------------------------------------------------------------------------------- tables and checks at the mode
"display_estimation_results_table.m: `<field>_mode` and `<field>_std_at_mode` of `S`, and the table as text"
function _mom_table!(R::MomRun, S::MStruct, x, stdh, title, field)
    est = R.est
    for k in ("_mode", "_std_at_mode"); haskey(S, field * k) && delete!(S, field * k); end
    _fill_by_name!(S, field * "_mode", est, x)
    _fill_by_name!(S, field * "_std_at_mode", est, [v isa Complex && isnan(real(v)) ? NaN : v for v in stdh])
    pr, post = est.prior, occursin("posterior", field)
    sh = ["beta", "gamm", "norm", "invg", "unif", "invg2", "", "weibl"]
    names = [replace(n, r"^(stderr|corr) " => "") for n in est.names]
    w = max(maximum(length, names), 15) + 1
    head = rpad(" ", w) * " " * (post ? "prior mean     mode    s.d.  prior pstdev" : "  Estimate    s.d. t-stat")
    out = ["", "RESULTS FROM $(uppercase(title)) ESTIMATION"]
    g, k = est.groups, 0
    parts = Tuple{String,UnitRange{Int}}[]
    for (grp, what) in ((g.vx, "standard deviation of shocks"), (g.vn, "standard deviation of measurement errors"), (g.cx, "correlation of shocks"),
                        (g.cn, "correlation of measurement errors"), (g.p, "parameters"))
        isempty(grp) || push!(parts, (what, k+1:k+length(grp)))
        k += length(grp)
    end
    isempty(g.p) || (parts = [parts[end:end]; parts[1:end-1]])
    for (what, idx) in parts
        push!(out, what, head)
        for i in idx
            s = real(stdh[i])
            push!(out, rpad(names[i], w) * " " * (post ? @sprintf("%10.4f %8.4f %7.4f %6s %6.4f ", pr.p1[i], x[i], s, sh[pr.shape[i]], pr.p2[i]) :
                                                  @sprintf("%10.4f %7.4f %7.4f ", x[i], s, abs(x[i]) / s)))
        end
        push!(out, "")
    end
    _mom_log(R, join(out, "\n"))
    any(<(0), view(x, 1:length(g.vx)+length(g.vn))) &&
        _mom_warn("Some estimated standard deviations are negative.\n         Dynare internally works with variances so that the sign does not matter.\n         Nevertheless, it is " *
                  "recommended to impose either prior restrictions (Bayesian Estimation)\n         or a lower bound (ML) to assure positive values.")
    S
end

"check_hessian_at_the_mode.m"
function _mom_check_hessian(R::MomRun, x, hh)
    (hh === nothing || _mom_chol(hh) !== nothing) && return nothing
    est = R.est
    at = [n for (n, v, a, b) in zip(est.names, x, est.lb, est.ub) if abs(v - a) < 1e-10 || abs(v - b) < 1e-10]
    _mom_log(R, "\nOPTIMIZATION PROBLEM!\n (minus) the Hessian matrix at the \"mode\" is not positive definite!\n=> variance of the estimated parameters are not positive.\n" *
                "You should try to change the initial values of the parameters using\nthe estimated_params_init block, or use another optimization routine.")
    isempty(at) || _mom_log(R, "The following parameters are at a bound: $(join(at, ", "))")
    _mom_warn("The results below are most likely wrong!")
end

"mode_check.m for the minimum: the figures and `<fname>_check_plot_data.mat`"
function _mom_mode_check!(R::MomRun, x)
    est, mc = R.est, R.o["mode_check"]
    kw = (neighbourhood_size=_mom_num(mc["neighbourhood_size"]), number_of_points=Int(_mom_num(mc["number_of_points"])), symmetric_plots=_mom_true(mc["symmetric_plots"]), nolik=false)
    data = mode_check_data(est, x; kw...)
    cross, emin = Dict{String,Any}(), Dict{String,Any}()
    for d in data
        cross[d.name] = hcat(d.z, -d.logpost, -d.loglik)
        emin[d.name] = d.xmode
    end
    _mom_write_mat(R, est.model.name * "_check_plot_data.mat", Dict{String,Any}("mcheck" => Dict{String,Any}("cross" => cross, "emin" => emin)); sub="graphs")
    _figs_on(R.ws) && _emit_figures!(R.ws, mode_check_figures(est, x; minimum=true, data=data))
    nothing
end
# ---------------------------------------------------------------------------------------------------- MCMC
const _MOM_BARS = Dict(RWMH => (50, 20, "RWMH", "RW Metropolis-Hastings"), "tailored_random_block_metropolis_hastings" => (50, 20, "TaRB-MH", "TaRB Metropolis-Hastings"),
    "independent_metropolis_hastings" => (50, 10, "IMH", "Ind. Metropolis-Hastings"), SLICE => (1, 1, "SLICE", "SLICE"))
"""
The first call of check_posterior_sampler_options: `mh_jscale`, `current_options`, and the slice sampler's consequences for the mode stage. Returns whether the
slice sampler starts from the prior mode (no mode search).
"""
function _mom_sampler_options!(R::MomRun)
    est, o = R.est, R.o
    ps = o["posterior_sampler_options"]
    method = String(ps["posterior_sampling_method"])
    kv = _kv_dict(ps["sampling_opt"] isa AbstractString ? ps["sampling_opt"] : nothing)
    name = _MOM_SAMPLER_DEFAULTS[method][1]
    a, b, t1, t2 = _MOM_BARS[method]
    cur = MStruct(["posterior_sampling_method" => method, "bounds" => MStruct(["lb" => _col(est.lb), "ub" => _col(est.ub)]), "parallel_bar_refresh_rate" => Float64(a),
                   "serial_bar_refresh_rate" => Float64(b), "parallel_bar_title" => t1, "serial_bar_title" => t2])
    for k in keys(ps[name]); cur[k] = ps[name][k]; end
    for (k, v) in kv
        k == "scale_file" || (cur[k == "optim" ? "optim_opt" : k] = v isa AbstractString ? String(v) : v isa AbstractArray ? ret(farr(v)) : v isa Bool ? v : Float64(v))
    end
    flag(k) = _mom_true(get(cur, k, nothing))
    haskey(kv, "use_mh_covariance_matrix") && (o["use_mh_covariance_matrix"] = Float64(kv["use_mh_covariance_matrix"]))
    start_prior = false
    if method != SLICE
        _mom_empty(o["mh_jscale"]) && (o["mh_jscale"] = 2.38 / sqrt(est.n))
        est.options["mh_jscale"] = _mom_num(o["mh_jscale"])
        _est_flag(get(est.options, "mh_tune_jscale", nothing)) && (est.options["mh_jscale"] = nothing)
    else
        start_prior = !flag("slice_initialize_with_mode")
        if !start_prior
            o["mode_compute"] isa Real && o["mode_compute"] == 0 && _mom_empty(o["mode_file"]) &&
                _mom_error("check_posterior_sampler_options:: The option \"slice_initialize_with_mode\" is inconsistent with mode_compute=0 or empty mode_file.")
            o["mh_posterior_mode_estimation"] = false
        else
            o["mh_posterior_mode_estimation"] = true; o["mode_compute"] = 0.0; o["cova_compute"] = 0.0
        end
        any(isinf, est.lb) | any(isinf, est.ub) && _mom_error("The option \"slice\" is inconsistent with prior_trunc=0.")
        flag("use_mh_covariance_matrix") && !flag("rotated") && _mom_stop("Using the slice sampler with the 'use_mh_covariance_matrix' option requires also setting the 'rotated' option!")
        cur["W1"] = _col(_mom_num(cur["initial_step_size"]) .* (est.ub .- est.lb))
    end
    cur["invhess"] = zeros(0, 0)
    ps["current_options"] = cur
    start_prior
end

"\"Bayesian MCMC estimation\" of run.m; returns the posterior mean, or `nothing` after `mh_posterior_mode_estimation`"
function _mom_mcmc!(R::MomRun, theta, mode, mh_mode::Bool, slice_prior::Bool, cova::Bool, oomom::MStruct)
    ws, est, o = R.ws, R.est, R.o
    method = String(o["posterior_sampler_options"]["posterior_sampling_method"])
    kind = String(o["MCMC_jumping_covariance"])
    reuse = _mom_true(o["load_mh_file"]) && _mom_true(get(o["posterior_sampler_options"]["current_options"], "use_mh_covariance_matrix", nothing))
    method != SLICE && !cova && !reuse && kind == "hessian" && !mh_mode &&
        _mom_stop("the MCMC cannot start because the Hessian of the posterior kernel at the mode was not computed (cova_compute=0) and there is no previous MCMC to load; " *
                  "use mcmc_jumping_covariance")
    plb, pub = prior_bounds(est.prior, _mom_num(o["prior_trunc"]))
    bad = est.names[(theta .< plb) .| (theta .> pub)]
    isempty(bad) || _mom_stop("Mode value(s) of $(join(bad, ", ")) are outside parameter bounds." * (_mom_num(o["prior_trunc"]) > 0 ? " Potentially, you should set prior_trunc=0!" : ""))
    final_mode = mh_mode && !slice_prior
    # check_posterior_sampler_options.m, second call: the slice sampler's flag only served to skip the mode stage
    o["mh_posterior_mode_estimation"] = final_mode ? 1.0 : false
    est.options["mh_posterior_mode_estimation"] = final_mode
    est.options["mode_compute"] = 0
    mc, _, mean_ = _mcmc_block!(ws, ws.model, est, slice_prior || mh_mode ? nothing : mode, String[], 0)
    d = get(mc.info, :proposal_chol, nothing)
    d isa AbstractMatrix && !isempty(d) && (o["posterior_sampler_options"]["current_options"]["invhess"] = d' * d)
    ws.state[:mom_mcmc] = mc
    final_mode && (R.theta = copy(theta); return nothing)
    if !_mom_true(o["nograph"])                                      # PlotPosteriorDistributions.m
        S = MStruct()
        for (grp, nm, i) in _slots(est)
            _mom_struct!(S, grp)[nm] = hcat(prior_density(est.prior, i)...)
        end
        oomom["prior_density"] = S
    end
    if _mom_true(o["load_mh_file"]) && _mom_true(o["load_results_after_load_mh"])
        mean_ = Base.invokelatest(_mom_earlier_results!, R, oomom)
    end
    Base.invokelatest(_mom_chain_files, R, mc)
    _mom_empty(get(o, "sub_draws", zeros(0, 0))) && (o["sub_draws"] = Float64(number_of_subdraws(mc, est)))
    Vector{Float64}(mean_)
end
"""
`load_results_after_load_mh`: the fields that the diagnostics, the marginal density and the posterior statistics fill are those of the results file of an earlier run (read
before this one replaces it). Returns the posterior mean.
"""
function _mom_earlier_results!(R::MomRun, oomom::MStruct)
    file = joinpath(output_folder(R.ws.model, "method_of_moments"), R.ws.model.name * "_mom_results.mat")
    old = _mat_value(mat_read(file)["oo_"])
    old = old isa MStruct ? get(old, "mom", nothing) : nothing
    old isa MStruct || _mom_stop("load_results_after_load_mh: $(basename(file)) has no oo_.mom")
    for f in ("convergence", "posterior_mode", "posterior_std_at_mode", "posterior_mean", "posterior_hpdinf", "posterior_hpdsup", "posterior_median", "posterior_variance",
              "posterior_std", "posterior_deciles", "posterior_density", "prior_density")
        haskey(old, f) && (oomom[f] = old[f])
    end
    md, po = get(old, "MarginalDensity", nothing), get(old, "posterior", nothing)
    md isa MStruct && haskey(md, "ModifiedHarmonicMean") && (_mom_struct!(oomom, "MarginalDensity")["ModifiedHarmonicMean"] = md["ModifiedHarmonicMean"])
    po isa MStruct && haskey(po, "metropolis") && (_mom_struct!(oomom, "posterior")["metropolis"] = po["metropolis"])
    x = zeros(R.est.n)
    for (grp, nm, i) in _slots(R.est); x[i] = Float64(oomom["posterior_mean"][grp][nm]); end
    x
end
"<fname>_mh_mode.mat (compute_posterior_covariance_matrix.m) and <fname>_mean.mat (marginal_density.m)"
function _mom_chain_files(R::MomRun, mc::MCMCResult)
    est = R.est
    mu, V = _mh_covariance(mc)
    lp, at = findmax(mc.log_posterior)
    hh = try inv(V) catch e; e isa LinearAlgebra.SingularException || rethrow(); fill(Inf, size(V)) end
    names = reshape(copy(est.names), :, 1)
    _mom_write_mat(R, est.model.name * "_mh_mode.mat", Dict{String,Any}("xparam1" => reshape(mc.draws[at[1], at[2], :], :, 1), "hh" => hh, "fval" => lp, "parameter_names" => names))
    _mom_write_mat(R, est.model.name * "_mean.mat", Dict{String,Any}("xparam1" => reshape(Float64.(vec(mu)), :, 1), "hh" => hh, "parameter_names" => names, "SIGMA" => Matrix{Float64}(V)))
end

# ---------------------------------------------------------------------------------------------------- the end of run.m
"The names of the elements of oo_.mom.data_moments in their order (IRF matching): (endogenous, shock, period)"
function _mom_irf_labels(P::MomProblem, m::Model)
    T, n = P.irf, length(P.varobs_id)
    map(P.irf_index) do k
        r, t = divrem(k - 1, T)
        (m.endo_names[P.varobs_id[rem(r, n)+1]], m.exo_names[div(r, n)+1], t + 1)
    end
end
"mom.display_comparison_moments_irfs"
function _mom_comparison!(R::MomRun, last::MomEvaluation, method)
    ws, P, o = R.ws, R.P, R.o
    m = ws.model
    endo, exo = _tex_var_names(m, :endo), _tex_var_names(m, :exo)
    labels, tex = String[], String[]
    if method == "IRF_MATCHING"
        title, headers = "COMPARISON OF MATCHED DATA IRFS AND MODEL IRFS", ["IRF", "Data", "Model"]
        for (v, s, rows) in _mom_irf_rows(ws.M_["matched_irfs"]), (p, _, _) in rows, t in p
            "$v $s ($(Int(t)))" in labels && continue                          # a period given twice (mom-duplicate-irf-periods) is one number
            push!(labels, "$v $s ($(Int(t)))"); push!(tex, "$(endo[m.ie[v]]) $(exo[m.ix[s]]) ($(Int(t)))")
        end
        right = ["$a $b ($t)" for (a, b, t) in _mom_irf_labels(P, m)]
        if labels != right
            if !dynare_bug("mom-irf-table-row-names", R.replicate)
                tex = tex[Int[findfirst(==(x), labels) for x in right]]
                labels = right
            else
                _mom_warn("the row names of the table that compares the matched IRFs are Dynare 7.2's and are in another order than the numbers (names: matched_irfs, sorted; " *
                          "numbers: by shock, observed variable and period). The figures and oo_.mom are right; matched_irfs_table(ws) gives the table with the right names.")
            end
        end
    else
        title, headers = "Comparison of matched data moments and model moments ($method)", ["Moment", "Data", "Model"]
        for (v, lag, p) in P.moments
            a, b = "E[", "E \\left[ "
            for j in eachindex(v)
                i, l, q = Int(v[j]), Int(lag[j]), Int(p[j])
                a *= m.endo_names[i] * (l != 0 ? "($l)" : "") * (q > 1 ? "^$q" : "")
                b *= "{" * endo[i] * "}" * (l != 0 ? "_{t$l}" : "_{t}") * (q > 1 ? "^{$q}" : "")
                a *= j == length(v) ? "]" : "*"
                b *= j == length(v) ? " \\right]" : " \\times "
            end
            push!(labels, a); push!(tex, b)
        end
    end
    values = hcat(P.data_moments, last.model_moments)
    w = maximum(length, labels) + 2
    if !_mom_true(o["noprint"])
        lines = [title, rpad(headers[1], w) * join(lpad.(headers[2:3], 14))]
        for i in eachindex(labels); push!(lines, rpad(labels[i], w) * @sprintf("%14.7f%14.7f", values[i, 1], values[i, 2])); end
        _mom_log(R, "\n" * join(lines, "\n"))
    end
    _mom_true(o["TeX"]) && dyn_latex_table(m, title, "comparison_moments_" * method, headers, tex, values, w, 10, 7; caller="display_comparison_moments_irfs")
    nothing
end

"""
    matched_irfs_table(ws) -> Vector{NamedTuple}

The matched impulse responses after `method_of_moments(mom_method=irf_matching)`: `(endogenous, shock, period, data, model)`, one per matched number, in the order of
`oo_.mom.data_moments`. (The table that Dynare prints has its row names in another order than the numbers as soon as there are two shocks or the names are not in
alphabetical order.)
"""
function matched_irfs_table(ws::DynareWorkspace)
    s = get(ws.state, :mom_last, nothing)
    (s === nothing || s.problem.method != :IRF_MATCHING || s.last === nothing) && throw(EstimationError("matched_irfs_table: no method_of_moments(mom_method=irf_matching) has run"))
    [(endogenous=a, shock=b, period=t, data=d, model=v) for ((a, b, t), d, v) in zip(_mom_irf_labels(s.problem, ws.model), s.problem.data_moments, s.last.model_moments)]
end

"mom.graph_comparison_irfs: data points and model responses, one figure (or more) per shock; with TeX the eps-loader"
function _mom_graph_irfs!(R::MomRun, last::MomEvaluation)
    ws, P, o = R.ws, R.P, R.o
    m = ws.model
    fmt = R.graph_format === nothing ? "eps" : R.graph_format
    loader = _mom_true(o["TeX"]) && !_mom_true(o["nograph"]) && occursin("eps", lowercase(string(fmt isa Cell ? join(fmt.items, " ") : fmt isa MStruct ? _jval(get(fmt, "symbol_list", "")) : fmt)))
    (_figs_on(ws) || loader) || return nothing
    rows = _mom_irf_rows(ws.M_["matched_irfs"])
    T = P.irf
    endo_tex, exo_tex = _tex_var_names(m, :endo), _tex_var_names(m, :exo)
    figs = Figure[]
    io = IOBuffer()
    loader && print(io, "% TeX eps-loader file generated by mom.run.m (Dynare).\n% ", _tex_datestr(), "\n \n")
    width = _mom_num(something(_getpath(o, "figures.textwidth", nothing), 0.8))
    for shock in sort(unique(r[2] for r in rows))
        names = sort(unique(r[1] for r in rows if r[2] == shock))
        nbplt, nr, nc, lr, lc, nstar = pltorg(length(names))
        for f in 1:nbplt
            chunk = names[(f-1)*nstar+1:min(f * nstar, length(names))]
            panels = map(chunk) do v
                sel = [q for r in rows if r[1] == v && r[2] == shock for q in r[3]]
                per = reduce(vcat, [p for (p, _, _) in sel])
                val = reduce(vcat, [length(y) == 1 ? fill(y[1], length(p)) : y for (p, y, _) in sel])
                y = last.irf_model_varobs[:, findfirst(==(m.ie[v]), P.varobs_id), m.ix[shock]]
                Panel(v, Curve[Curve(1:T, zeros(T); color="#c0392b"), Curve(1:T, y; color="#000000", label="Model"), Curve(per, val; kind=:scatter, color="#4d4d4d", label="Data")])
            end
            r, c = nbplt > 1 && f == nbplt ? (lr, lc) : (nr, nc)
            push!(figs, Figure("$(m.name)_matched_irf_$shock$f", "IRF matching shock to $shock figure $f", r, c, panels, [("Data", "#4d4d4d"), ("Model", "#000000")]))
            loader && print(io, "\\begin{figure}[H]\n\\centering \n\\includegraphics[width=", @sprintf("%2.2f", width * min(length(chunk) / nc, 1)), "\\textwidth]{", dname(m), "/graphs/", m.name,
                "_matched_irf_", shock, f, "}\n\\caption{", P.relative_irf ? "Relative impulse" : "Impulse", " response functions (orthogonalized shock to \$", exo_tex[m.ix[shock]] == "" ? shock : shock,
                "\$).}\\label{Fig:MatchedIRF:", shock, ":", f, "}\n\\end{figure}\n \n")
        end
    end
    if loader
        dir = output_folder(m, "latex"); mkpath(dir)
        write(joinpath(dir, m.name * "_irf_matching_plot.tex"), take!(io))
    end
    _emit_figures!(ws, figs)
    nothing
end

"`save([M_.dname '/method_of_moments/' M_.fname '_mom_results.mat'], 'oo_', 'options_mom_', 'M_', 'estim_params_', 'bayestopt_')`"
function _mom_save_results(R::MomRun)
    ws, est = R.ws, R.est
    data = Dict{String,Any}()
    oo = MStruct(["mom" => ws.oo_])
    for (n, v) in (("oo_", oo), ("options_mom_", R.o), ("M_", ws.M_))
        try
            data[n] = _to_mat(v)
        catch e
            e isa InterruptException && rethrow()
            @warn "$(est.model.name)_mom_results.mat: $n was not saved ($(first(replace(sprint(showerror, e), r"\s+" => " "), 200)))"
        end
    end
    data["estim_params_"] = Dict{String,Any}(String(k) => (v isa AbstractArray ? Matrix{Float64}(v) : v) for (k, v) in _estim_params_pairs(est))
    pr = est.prior
    c(v) = reshape(Float64.(v), :, 1)
    js = [isnan(j) ? (est.options["mh_jscale"] === nothing ? NaN : Float64(est.options["mh_jscale"])) : j for j in est.jscale_individual]
    data["bayestopt_"] = Dict{String,Any}("pshape" => c(pr.shape), "p1" => c(pr.p1), "p2" => c(pr.p2), "p3" => c(pr.p3), "p4" => c(pr.p4), "p5" => c(prior_mode(pr)), "p6" => c(pr.p6),
                                          "p7" => c(pr.p7), "jscale" => c(js), "name" => reshape(copy(est.names), :, 1))
    _mom_write_mat(R, est.model.name * "_mom_results.mat", data)
end

# ---------------------------------------------------------------------------------------------------- mom.* and importdata from MATLAB lines
"The text file branch of Octave's importdata.m: header lines, then rows of numbers with one delimiter"
function _mom_importdata_ascii(path)
    lines = split(replace(read(path, String), "\r\n" => "\n"), "\n")
    while !isempty(lines) && isempty(strip(lines[end])); pop!(lines); end
    num = "[-+]?\\d*[.]?\\d+(?:[ed][-+]?\\d+)?[ij]?"
    rx = Regex(num * "([^-+\\d.deij])\\1*" * num, "i")
    value(t) = (t = strip(t); x = tryparse(Float64, replace(lowercase(t), "d" => "e")); x !== nothing ? x : lowercase(t) == "na" ? NaN : nothing)
    delim, k, first_ = nothing, 0, Any[]
    cut(t) = delim === nothing ? [t] : delim == " " ? split(strip(t), r" +") : split(t, delim)
    for (i, line) in enumerate(lines)
        delim === nothing && (mt = match(rx, line); mt === nothing || (delim = String(mt.captures[1])))
        first_ = [value(t) for t in cut(line)]
        any(v -> v !== nothing && !isnan(v), first_) && (k = i; break)
        i > 25 && break
    end
    k == 0 && throw(Unsupported("importdata: no numbers in the first lines of $(basename(path))", "file"))
    data = zeros(length(lines) - k + 1, length(first_))
    for (i, line) in enumerate(lines[k:end])
        vals = [isempty(strip(t)) ? NaN : value(t) for t in cut(line)]
        (length(vals) == size(data, 2) && all(!=(nothing), vals)) ||
            throw(Unsupported("importdata: $(basename(path)) holds text or rows of different lengths below the header", "file"))
        data[i, :] = vals
    end
    k == 1 && return ret(data)
    text = String.(lines[1:k-1])
    out = MStruct(["data" => ret(data), "textdata" => _cellcol(text)])
    heads = String.(cut(text[end]))
    length(heads) == size(data, 2) && (out["colheaders"] = _cellrow(heads))
    out
end

function _mom_matlab_run(I, a)
    who = "mom.run"
    length(a) == 6 || merr("Invalid call to $who")
    ws = _pfo_ws(I)
    O, oo, M = _df_struct(a, 2, who, "options_"), _df_struct(a, 3, who, "oo_"), _df_struct(a, 5, who, "M_")
    o = deepcopy(_df_struct(a, 6, who, "options_mom_"))
    a[4] isa DynareOpaque || throw(Unsupported("mom.run: estim_params_ must be the .mod file's own", "function"))
    _on_structs(I, ws, M, O, oo, who) do
        for k in ("matched_moments", "matched_irfs", "matched_irfs_weights"); haskey(M, k) && (ws.M_[k] = deepcopy(M[k])); end
        out = try
            Base.invokelatest(_mom_run!, ws, o)
        catch e
            e isa EstimationError ? merr(e.msg) : rethrow()
        end
        Mout = _M_out(ws, M)
        for k in ("matched_moments", "Sigma_e", "H", "Correlation_matrix", "dname"); haskey(Mout, k) && haskey(ws.M_, k) && (Mout[k] = _like(Mout[k], deepcopy(ws.M_[k]))); end
        Any[deepcopy(ws.oo_), out, Mout]
    end
end

function _register_mom_functions!()
    bi!("importdata") do I, a, nout
        (length(a) == 1 && a[1] isa AbstractString && nout <= 1) || throw(Unsupported("importdata with more than a file name", "file"))
        name = String(a[1])
        (isabspath(name) || ".." in splitpath(name)) && throw(Unsupported("importdata: $name is not in the .mod file's folder", "file"))
        path = joinpath(_pfo_ws(I).model.mod_dir, name)
        isfile(path) || merr("importdata: unable to find file $name")
        ext = lowercase(splitext(path)[2])
        ext == ".mat" && return BUILTINS["load"](I, Any[name], 1)
        ext in (".xls", ".xlsx", ".ods") && throw(Unsupported("importdata of a spreadsheet file", "file"))
        Any[_mom_importdata_ascii(path)]
    end
    PKG_FUNCS["mom.run"] = (I, a, nout) -> _mom_matlab_run(I, a)[1:max(nout, 1)]
    PKG_FUNCS["mom.matched_irfs_blocks"] = function (I, a, nout)
        length(a) == 7 || merr("Invalid call to matched_irfs_blocks")
        names(c) = String[String(x) for x in vec(c.items)]
        d, W, ix, T = try
            matched_irfs_blocks(_mom_irf_rows(a[1]), _mom_irf_weight_rows(a[2]), Int.(_mom_vec(a[3])), Int(scalar(a[5])), names(a[6]), names(a[7]))
        catch e
            e isa EstimationError ? merr(e.msg) : rethrow()
        end
        Any[ret(_col(d)), ret(W), ret(_col(ix)), Float64(T)][1:max(nout, 1)]
    end
    PKG_FUNCS["mom.matched_moments_block"] = function (I, a, nout)
        length(a) == 2 || merr("Invalid call to matched_moments_block")
        try
            Any[_mom_moments_cell(matched_moments_block(_mom_moment_rows(a[1]), String(a[2])))]
        catch e
            e isa EstimationError ? merr(e.msg) : rethrow()
        end
    end
end
_register_mom_functions!()
