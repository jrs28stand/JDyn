# `options_.<path> = value;` written by MATLAB lines of a .mod file: honoured or refused, never ignored (the statements' options:
# src/option_policy.jl).
#
# data/dynare_option_fields.json lists the fields of options_ that Dynare 7.2 knows (the same file as pydyn's).  Each of them is
# one that JDyn acts on where Dynare does, or stands in `_UNREAD_OPTIONS` below.  `dynare()` checks the leaf fields that a line has
# given a new value (`_apply_matlab_options!`, src/results.jl):
#   :display   only what is printed, drawn or how fast: said once;
#   :noeffect  Dynare has no use for it either: said once;
#   :refused   it can change results or saved files: the run stops.
# A field that neither Dynare nor JDyn knows is said once (the value is kept for MATLAB code that reads it back).

const _OPTION_FIELDS_FILE = joinpath(@__DIR__, "data", "dynare_option_fields.json")
include_dependency(_OPTION_FIELDS_FILE)
const DYNARE_OPTION_FIELDS = Set{String}(String(k) for k in keys(JSON.parse(read(_OPTION_FIELDS_FILE, String); dicttype=Dict{String,Any})))
"Fields that have others under them (`particle.resampling.status`)."
const _OPTION_PARENTS = let s = Set{String}()
    for f in DYNARE_OPTION_FIELDS
        p = split(f, '.')
        for i in 1:length(p)-1
            push!(s, join(p[1:i], '.'))
        end
    end
    s
end

"Toolboxes whose commands JDyn refuses: their settings need no message."
_toolbox_field(path) = first(split(path, '.')) in ("ms", "heterogeneity")

# Read by JDyn and not in Dynare's list (JDyn's own settings, and fields Dynare creates on the way).
const _JDYN_FIELDS = Set(["replicate_dynare_bugs", "occbin.forecast.SHOCKS0", "occbin.forecast.frcst_regimes", "lmmcp.TolFun",
    "lmmcp.tolfun", "lmmcp.maxiter", "partial_information_measurement_error", "sampling_draws", "recursive_estimation_restart", "cmaes.MaxIter", "cmaes.MaxFunEvals"])
const _JDYN_PREFIXES = ("occbin.obc_", "particle.enkf", "posterior_sampler_options.")

const _UNREAD_OPTIONS = (
    (:display, "figures and graph files only",
     "ME_plot_tol SpectralDensity.plot XTick XTickLabel figures.textwidth graph_save_formats.eps graph_save_formats.fig " *
     "graph_save_formats.pdf graphics.line_types graphics.line_width graphics.ncols graphics.nrows impulse_responses.plot_threshold " *
     "initial_condition_decomp.colormap initial_condition_decomp.detail_plot initial_condition_decomp.diff " *
     "initial_condition_decomp.fig_name initial_condition_decomp.flip initial_condition_decomp.graph_format " *
     "initial_condition_decomp.init2shocks initial_condition_decomp.max_nrows initial_condition_decomp.nodisplay " *
     "initial_condition_decomp.plot_end_date initial_condition_decomp.plot_init_date initial_condition_decomp.steadystate " *
     "initial_condition_decomp.type initial_date.freq initial_date.time irf_opt.irf_shock_graphtitles " *
     "no_graph.plot_shock_decomposition no_graph.posterior occbin.filter.particle.diagnostics.nograph occbin.graph.steady_state " *
     "occbin.plot_irf.add_steadystate occbin.plot_irf.endo_scaling_factor occbin.plot_irf.grid occbin.plot_irf.ncols " *
     "occbin.plot_irf.nrows occbin.plot_irf.shocksigns occbin.plot_irf.simulname occbin.smoother.plot plot_shock_decomp.colormap " *
     "plot_shock_decomp.detail_plot plot_shock_decomp.diff plot_shock_decomp.fig_name plot_shock_decomp.flip " *
     "plot_shock_decomp.forecast_length plot_shock_decomp.graph_format plot_shock_decomp.init2shocks plot_shock_decomp.interactive " *
     "plot_shock_decomp.max_nrows plot_shock_decomp.nodisplay plot_shock_decomp.plot_end_date plot_shock_decomp.plot_init_date " *
     "plot_shock_decomp.realtime plot_shock_decomp.screen_shocks plot_shock_decomp.steadystate plot_shock_decomp.type " *
     "plot_shock_decomp.use_shock_groups plot_shock_decomp.vintage shock_decomp.colormap trace_plot_ma use_shock_groups"),
    (:display, "printing only",
     "cmaes.DispFinal cmaes.DispModulo console_mode csminwel.Save_files csminwel.verbosity dr_display_tol ep.debug " *
     "gmhmaxlik.console_mode gmhmaxlik.silent newrat.Save_files newrat.verbosity nofunctions nointeractive nomodelsummary " *
     "occbin.forecast.waitbar occbin.likelihood.full_output occbin.likelihood.waitbar occbin.simul.full_output occbin.simul.waitbar " *
     "occbin.smoother.debug occbin.smoother.full_output occbin.smoother.waitbar particleswarm.Display " *
     "particleswarm.DisplayInterval saopt.verbosity silent_optimizer simplex.verbosity simpsa.DISPLAY " *
     "solveopt.verbosity steady.non_zero timing verbosity warning_for_steadystate"),
    (:display, "speed and memory only",
     "ep.parallel kalman_filter_mex parallel parallel_info.RemoteTmpFolder parallel_info.isHybridMatlabOctave " *
     "parallel_info.leaveSlaveOpen parallel_info.parallel_recover parallel_info.use_pct.estimation.dime " *
     "parallel_info.use_pct.estimation.sampler parallel_info.use_pct.estimation.smc_initialization parallel_info.use_psexec " *
     "particleswarm.UseParallel particleswarm.UseVectorized threads.k_order_perturbation " *
     "threads.kronecker.sparse_hessian_times_B_kronecker_C threads.local_state_space_iteration_2 " *
     "threads.local_state_space_iteration_3 threads.local_state_space_iteration_k threads.pardiso " *
     "threads.perfect_foresight_block_problem threads.perfect_foresight_problem use_dll"),
    (:noeffect, "Dynare 7.2 sets it itself or reads it nowhere",
     "B ParamSubSet SpectralDensity.cutoff SpectralDensity.sdl bayesian_th_moments conditional_forecast.conf_sig " *
     "conditional_variance_decomposition_dates current_optimizer data identification_check_endogenous_params_with_no_prior " *
     "irf_opt.diagonal_only irf_opt.irf_shocks irf_opt.stderr_multiples lcppath.A lcppath.b lcppath.mu0 lcppath.t " *
     "minimal_solving_period noconstant nonlinear_filter number_of_grid_points_for_kde occbin.solver.solve_tolx one_step.gradient " *
     "one_step.hessian one_step.outer_product optimizer_vec risky_steadystate rwgmh.init_scale rwgmh.scale_chain " *
     "rwgmh.scale_shock timeless variance_correction_factor vector_output"),
    (:noeffect, "under Octave Dynare leaves it empty and nothing reads it", "DynareRandomStreams.global_stream"),
    (:noeffect, "Dynare 7.2 never uses what a MATLAB line writes there: it reads it nowhere or sets it itself first",
     "ep.replic_nbr ep.stochastic.method global_init_file irf_matching_file.path lmmcp.lb lmmcp.ub " *
     "number_of_observed_variables obs_nbr plot_shock_decomp.endo_names plot_shock_decomp.endo_names_tex " *
     "plot_shock_decomp.filepath plot_shock_decomp.initval " *
     "plot_shock_decomp.orig_varlist plot_shock_decomp.steady_state plot_shock_decomp.zfull trunc options_ident " *
     "options_ident.ar options_ident.load_ident_files options_ident.useautocorr"),
    (:noeffect, "Dynare 7.2 chooses it itself wherever it computes a Hessian", "analytic_Hessian"),
    (:noeffect, "solvopt reads it for constraints given as functions only, which Dynare never passes", "solveopt.TolXConstraint"),
    (:noeffect, "no particle filter of Dynare 7.2 reads it", "particle.mixture_measurement_shocks"),
    (:noeffect, "estimation(order=2 or 3) switches the particle filter on; the field alone selects nothing", "particle.status"),
    (:refused, "Dynare's estimation and smoother commands work it out from their options: use filtered_vars and filter_step_ahead", "nk"),
    (:refused, "use the observation_trends block", "trend_coeffs"),
    (:refused, "it is the place of the observed variables, which the varobs statement sets: use varobs", "varobs_id"),
    (:refused, "use the statement initval_file, or perfect_foresight_setup(datafile=...)", "initval_file"),
    (:refused, "use the statement discretionary_policy", "discretionary_policy"),
    (:refused, "use the statement ramsey_model or ramsey_policy", "ramsey_policy"),
    (:refused, "a private flag between Dynare's decomposition functions (the menus of a figure window set it), not a setting",
     "plot_shock_decomp.expand plot_shock_decomp.init_cond_decomp"),
    (:refused, "Dynare acts on it and JDyn does not read it",
     "block bytecode conditional_likelihood.order dataset.file dataset.first_obs.freq " *
     "dataset.first_obs.time dataset.last_obs.freq dataset.last_obs.time dataset.nobs dataset.series dataset.xls_range " *
     "dataset.xls_sheet ep.accuracy.stochastic.order hessian.use_penalized_objective " *
     "initialize_estimated_parameters_with_the_prior_mode " *
     "likelihood_base_value marginal_data_density.harmonic_mean.tolerance mc_marginal_density mcppath.A " *
     "mcppath.b mcppath.lb mcppath.mu0 mcppath.t mcppath.ub mh_autocorrelation_function_size mh_init_scale " *
     "occbin.filter.guess_regime occbin.likelihood.piecewise_only " *
     "occbin.likelihood.status occbin.shock_decomp.i_var occbin.simul.irfshock " *
     "occbin.smoother.linear_smoother occbin.smoother.store_results " *
     "prior_restrictions.routine prior_restrictions.status shock_decomp.forecast_params simul.first_simulation_period.freq " *
     "simul.first_simulation_period.time simul.last_simulation_period.freq " *
     "simul.last_simulation_period.time smc_posterior_mode_estimation " *
     "steadystate_flag"),
    (:refused, "no key of optim=(...) sets it and JDyn's optimiser does not read it",
     "cmaes.LogModulo cmaes.LogTime cmaes.Resume cmaes.SaveVariables cmaes.WarnOnEqualFunctionValues saopt.maximizer_indicator " *
     "simpsa.COOL_RATE simpsa.INITIAL_ACCEPTANCE_RATIO simpsa.MAX_ITER_TEMP simpsa.MAX_ITER_TEMP_FIRST simpsa.MAX_ITER_TEMP_LAST " *
     "simpsa.MAX_TIME simpsa.MIN_COOLING_FACTOR solveopt.minimizer_indicator"),
    (:refused, "a particle filter setting that JDyn takes from the estimation statement only",
     "particle.algorithm particle.approximation_method particle.cpf_weights_method.amisanotristani " *
     "particle.cpf_weights_method.murrayjonesparslow particle.distribution_approximation.cubature " *
     "particle.distribution_approximation.montecarlo particle.distribution_approximation.unscented " *
     "particle.proposal_approximation.cubature particle.proposal_approximation.montecarlo " *
     "particle.proposal_approximation.unscented particle.resampling.method.kitagawa particle.resampling.method.smooth " *
     "particle.resampling.method.stratified particle.resampling.number_of_partitions particle.resampling.status.generic " *
     "particle.resampling.status.none particle.resampling.status.systematic particle.smolyak_accuracy"),
    (:noeffect, "only the OccBin particle filter reads it, and occbin.filter.particle.status (which JDyn refuses) switches that on",
     "occbin.filter.particle.diagnostics.graph_periods occbin.filter.particle.diagnostics.status " *
     "occbin.filter.particle.draw_states_from_empirical_density occbin.filter.particle.empirical_data_density.status " *
     "occbin.filter.particle.ensemble_kalman_filter occbin.filter.particle.number_of_particles " *
     "occbin.filter.particle.state_importance_sampling.logpost_crit_threshold " *
     "occbin.filter.particle.state_importance_sampling.pkf_init occbin.filter.particle.state_importance_sampling.slice_burnin " *
     "occbin.filter.particle.state_importance_sampling.slice_override_iteration occbin.filter.particle.tobit " *
     "occbin.filter.particle.use_pkf_updated_state_threshold occbin.filter.state_covariance"),
    (:noeffect, "only occbin.posterior_importance_sampling reads it, which JDyn does not run",
     "occbin.posterior_importance_sampling.filter occbin.posterior_importance_sampling.orig_dname " *
     "occbin.posterior_importance_sampling.orig_filter occbin.posterior_importance_sampling.orig_fname " *
     "occbin.posterior_importance_sampling.sub_draws"),
    (:refused, "the particle swarm optimiser is not ported",
     "particleswarm.FunValCheck particleswarm.FunctionTolerance particleswarm.HybridFcn particleswarm.InertiaRange " *
     "particleswarm.MaxIterations particleswarm.MaxStallIterations particleswarm.MaxStallTime particleswarm.MaxTime " *
     "particleswarm.MinNeighborsFraction particleswarm.ObjectiveLimit"),
)

"`field => (class, reason)` for the fields JDyn does not act on."
const UNREAD_OPTION_FIELDS = Dict{String,Tuple{Symbol,String}}(String(f) => (c, why) for (c, why, fs) in _UNREAD_OPTIONS
                                                                 for f in split(fs))

"What becomes of `options_.<path> = value;`: `nothing` when JDyn acts on it, else `(class, reason)` (`:unknown`: nobody knows the field)."
function classify_option_field(path::AbstractString)
    haskey(UNREAD_OPTION_FIELDS, path) && return UNREAD_OPTION_FIELDS[path]
    startswith(path, "opt_gsa.") && return (:noeffect, "the sensitivity command puts its own options there (as Dynare's run.m)")
    (path in DYNARE_OPTION_FIELDS || path in _OPTION_PARENTS || path in _JDYN_FIELDS || _toolbox_field(path) ||
     any(p -> startswith(path, p), _JDYN_PREFIXES)) && return nothing
    # OccBin's options that Dynare reads without listing a default
    startswith(path, "occbin.") && (haskey(OCCBIN_FILTER_DEFAULTS, path[8:end]) || haskey(_OCCBIN_MOD_OPTIONS, path[8:end])) && return nothing
    (:unknown, "neither Dynare 7.2 nor JDyn knows this field")
end

_empty_field(v) = v isa Union{AbstractArray,AbstractString} ? isempty(v) : v isa Cell && isempty(v.items)

"The value at `path` of a nested struct, or `missing`."
function _field_at(s, path)
    for p in path
        s isa MStruct && haskey(s, p) || return missing
        s = s[p]
        s isa Function && (s = s())
    end
    s
end

"Leaf paths of an assigned value (a struct's fields, else the value itself)."
function _option_leaves!(out, path::Vector{String}, v)
    if v isa MStruct && !isempty(keys(v))
        for k in keys(v)
            _option_leaves!(out, [path; String(k)], v[k])
        end
    else
        push!(out, (path, v))
    end
    out
end

"""
`dynare()`: a MATLAB line has just assigned `options_.<name>` (`v`: the value, or the sub-fields that changed).  Only the leaves
that get a value they did not have are looked at; `before` is options_ as it stood, `defaults` Dynare's.
"""
function check_option_fields(m, name::AbstractString, v, before::MStruct, defaults::MStruct)
    for (path, x) in _option_leaves!(Tuple{Vector{String},Any}[], String[name], v)
        field = join(path, '.')
        found = classify_option_field(field)
        # a number or a name written over a struct of settings (options_.particle.resampling.status = 'systematic') replaces none of them
        found === nothing && field in _OPTION_PARENTS && !(field in DYNARE_OPTION_FIELDS) && !(x isa MStruct) && !_empty_field(x) &&
            !_toolbox_field(field) && (found = (:noeffect, "JDyn reads the fields under it, which this assignment does not set"))
        found === nothing && continue
        class, why = found
        old = _field_at(before, path)
        default = _field_at(defaults, path)
        old === missing && (old = default)
        old !== missing && (_same_value(old, x) || (_empty_field(old) && _empty_field(x))) && continue
        if class === :refused
            # back to Dynare's default (a saved copy of options_ restored), or an absent field set to off
            default !== missing && _same_value(default, x) && continue
            old === missing && (x === false || _empty_field(x)) && continue
            if any(st -> haskey(TOOLBOX_STATEMENTS, get(st, "statementName", "")), get_or(m.raw, "statements", []))
                # the run stops at that statement in any case, and its message says more
                warn_once(m, "MATLAB code in the .mod file: options_.$field is set and JDyn does not act on it: $why")
                continue
            end
            throw(ModelError("options_.$field is set by a MATLAB line, and JDyn does not act on it: $why. It could change results or " *
                             "saved files, so JDyn stops instead of ignoring it (remove the line)"))
        end
        warn_once(m, "MATLAB code in the .mod file: options_.$field" *
                     (class === :unknown ? ": $why; the value is kept for MATLAB code that reads it back" :
                      class === :noeffect ? " is ignored: $why" : " is ignored by JDyn: it affects $why"))
    end
    nothing
end

"Whether the model was read by `load` (the Julia API): `dynare()` hands the live `options_` to every command itself."
_api_route(m) = m.session === nothing || m.session.on_command === nothing

"(field, value) of every `options_` field that a MATLAB line of the file has set, under `prefix` (left out of the names)."
function line_fields(m, prefix::AbstractString="")
    top = isempty(prefix) ? m.matlab_options : get(m.matlab_options, prefix, nothing)
    top isa MStruct || return Tuple{String,Any}[]
    out = Tuple{Vector{String},Any}[]
    for k in keys(top)
        _option_leaves!(out, String[String(k)], top[k])
    end
    Tuple{String,Any}[(join(p, '.'), v) for (p, v) in out]
end

# lines that other parts of the Julia API read from the model themselves
const _API_LINE_FIELDS = Set(["DynareRandomStreams", "replicate_dynare_bugs", "solve_algo", "noprint", "use_mh_covariance_matrix", "instruments", "logged_steady_state"])

"""
`Estimation(m)` of a model read by `load`: the `options_.x = ...` lines of the file that estimation reads, as options that the `estimation`
statement and the keywords override. The others are named in one warning: `dynare()` hands them to the commands they belong to.
"""
function _line_estimation_options(m, allowed)
    out, rest = Dict{String,Any}(), String[]
    for (field, v) in line_fields(m)
        startswith(field, "occbin.") && continue                       # occbin_filter_options, obc_* (src/obc_filter.jl)
        if field in allowed && field != "order"                        # estimation resets options_.order
            x = _jval(v)
            x isa AbstractMatrix && (x = size(x, 1) == 1 || size(x, 2) == 1 ? Any[y for y in vec(x)] : x)
            (x === nothing || (x isa Real && isnan(x))) || (out[field] = x)
        elseif !(field in _API_LINE_FIELDS || startswith(field, "posterior_sampler_options.") || startswith(field, "lmmcp.") ||
                 any(ps -> any(p -> p[1] == field, ps), values(_LINE_OPTIM)) || _toolbox_field(field))
            class = classify_option_field(field)
            class !== nothing && class[1] in (:display, :noeffect) || push!(rest, "options_." * field)
        end
    end
    isempty(rest) || warn_once(m, "MATLAB lines of the .mod file that Estimation(m) does not read (dynare() does; or pass what you need as a keyword): " *
                                  join(sort(rest), ", "))
    out
end

# The fields of options_ that set an optimiser, under the optim=(...) key that sets the same thing, by mode_compute
const _LINE_OPTIM = Dict{Int,Vector{Pair{String,String}}}(
    2 => ["saopt.$k" => k for k in ("neps", "rt", "MaxIter", "TolFun", "initial_temperature", "ns", "nt", "step_length_c", "initial_step_length")],
    4 => ["csminwel.maxiter" => "MaxIter", "csminwel.tolerance.f" => "TolFun", "gradient_method" => "NumgradAlgorithm",
          "gradient_epsilon" => "NumgradEpsilon"],
    5 => ["newrat.maxiter" => "MaxIter", "newrat.tolerance.f" => "TolFun", "newrat.robust" => "robust", "newrat.hess" => "Hessian",
          "newrat.tolerance.gstep" => "TolGstep", "newrat.tolerance.gstep_rel" => "TolGstepRel"],
    6 => ["gmhmaxlik.iterations" => "NumberOfMh", "gmhmaxlik.number" => "ncov-mh", "gmhmaxlik.nscale" => "nscale-mh",
          "gmhmaxlik.nclimb" => "nclimb-mh", "gmhmaxlik.target" => "AcceptanceRateTarget"],
    8 => ["simplex.maxiter" => "MaxIter", "simplex.tolerance.f" => "TolFun", "simplex.tolerance.x" => "TolX",
          "simplex.maxfcall" => "MaxFunEvals", "simplex.maxfcallfactor" => "MaxFunEvalFactor", "simplex.delta_factor" => "InitialSimplexSize"],
    9 => ["cmaes.$k" => k for k in ("MaxIter", "TolFun", "TolX", "MaxFunEvals")],
    10 => ["simpsa.MAX_ITER_TOTAL" => "MaxIter", "simpsa.TOLFUN" => "TolFun", "simpsa.TOLX" => "TolX", "simpsa.TEMP_END" => "EndTemperature",
           "simpsa.MAX_FUN_EVALS" => "MaxFunEvals"],
    101 => ["solveopt.$k" => k for k in ("TolX", "TolFun", "MaxIter", "SpaceDilation", "LBGradientStep")])

"""
The optimiser settings that MATLAB lines gave in `options_`, as `optim=(...)` keys.  `dynare_minimize_objective.m` reads them first
and `options_.optim_opt` afterwards, so a caller merges `optim` over these.  With analytic_derivation newrat takes its tolerance
from `newrat.tolerance.f_analytic` and ignores `newrat.hess`.
"""
function line_optim(m, mode; analytic::Bool=false)
    out = Dict{String,Any}()
    mode = Int(mode)
    pairs = get(_LINE_OPTIM, mode, Pair{String,String}[])
    if mode == 5 && analytic
        pairs = [p for p in pairs if !(p[1] in ("newrat.tolerance.f", "newrat.hess"))]
        push!(pairs, "newrat.tolerance.f_analytic" => "TolFun")
    end
    for (field, key) in pairs
        v = _field_at(m.matlab_options, split(field, '.'))
        (v === missing || _empty_field(v)) && continue
        x = v isa Bool ? Float64(v) : v isa AbstractString ? something(tryparse(Float64, v), v) : Float64(scalar(v, "options_.$field"))
        x isa Real && isnan(x) && continue                  # NaN: Dynare's "not set" (newrat.tolerance.gstep)
        out[key] = x
    end
    out
end
