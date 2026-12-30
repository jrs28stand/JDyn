# Which options of each Dynare statement JDyn acts on: nothing is silently ignored.
#
# Every option the Dynare 7.2 preprocessor can emit for a statement (src/option_tables.jl, read from DynareBison.yy by
# tools/gen_option_policy.py) is in exactly one of three sets of `OPTION_SPECS[statement]`:
#   honoured: JDyn reads it and the results depend on it (tools/options_probe*.jl, the sweep, or review);
#   harmless: it cannot change a number or a field JDyn computes (printing, figures, the name of an output folder, an algorithm that
#             gives the same solution), with the reason in `HARMLESS_REASONS`;
#   refused:  Dynare acts on it and JDyn does not; `dynare()` stops with an error naming the statement and the option.
# An option in none of them (unknown to Dynare 7.2's grammar for that statement, e.g. from a later Dynare) is refused as well.
# Statements in `UNIMPLEMENTED_STATEMENTS` are not run at all (JDyn says so when one is reached); their options are not classified.
# The plain Model API warns (once) about refused options of the file's statements instead of stopping, since it may be used for the
# parts of the file JDyn supports.

include("option_tables.jl")

_num_of(v) = v isa Real ? Float64(v) : v isa AbstractString ? something(tryparse(Float64, strip(v)), NaN) :
             (v isa AbstractVector && length(v) == 1) ? _num_of(v[1]) : NaN
_at_most(limit) = v -> (x = _num_of(v); !isnan(x) && x <= limit)
_at_least(limit) = v -> (x = _num_of(v); !isnan(x) && x >= limit)

"""
Options refused unless their value cannot change the result. Dynare's defaults (default_option_values.m): a looser tolerance (or
fewer iterations) changes the stored solution (decision_rules/first_order/walsh.mod: cycle reduction at tol 1e-1 differs from QZ); at
the default or tighter, cycle and logarithmic reduction agree with QZ to 4e-15 (pydyn checked under Octave).
"""
const VALUE_OK = Dict{String,Function}(
    "dr_cycle_reduction_tol" => _at_most(1e-7), "dr_cycle_reduction_maxiter" => _at_least(100),
    "dr_logarithmic_reduction_tol" => _at_most(1e-12), "dr_logarithmic_reduction_maxiter" => _at_least(100),
    # markowitz is read by the bytecode solvers only (mex/sources/bytecode: the pivot threshold of solve_algo=5); steady(solve_algo=5,
    # markowitz=50) moves Octave's steady state by 1.2e-13 (pydyn). `steady` honours it through the bytecode MEX file (src/bytecode.jl, `_promote!` below);
    # in the other statements any other value than the default is refused
    "markowitz" => (v -> (x = v isa Real ? Float64(v) : tryparse(Float64, string(v)); x !== nothing && x == 0.5)))
"lyapunov=fixed_point at its default tolerance is 1.6e-8 away from the doubling algorithm (pydyn, Octave): it is run exactly (Dynare's persistent warm start, src/octave_mode.jl) where JDyn implements it (estimation) and refused elsewhere."
const ALWAYS_REFUSED = ("lyapunov_fp", "lyapunov_fixed_point_tol")

const _REFUSAL_REASONS = (
    ("posterior_sampler_options.posterior_sampling_method.proposal_distribution",
     "Dynare 7.2 stops on this option too, at the line it generates for it; give posterior_sampler_options=('proposal_distribution', ...)"),
    ("ms.free_parameters", "no code of Dynare 7.2 reads it"),
    ("particle.", "particle filters need order=2 (nonlinear filters); at order 1 they have no meaning"),
    ("skewed_kalman.", "this statement does not run the pruned skewed Kalman filter (kalman_algo=5 in estimation, calib_smoother and shock_decomposition)"),
    ("irf_opt.", "generalised impulse responses (EM / analytical GIRF) are not implemented"),
    ("shock_decomp.", "this realtime shock decomposition option is not implemented"))
_reason(key) = (for (p, why) in _REFUSAL_REASONS; startswith(key, p) && return why; end; "JDyn does not implement it")

# the tables, with the value-aware options and the always-refused ones moved out of `harmless` (see above)
for (st, s) in collect(OPTION_SPECS)
    h, r = copy(s.harmless), copy(s.refused)
    for k in (ALWAYS_REFUSED..., keys(VALUE_OK)...)
        if k in h; delete!(h, k); push!(r, k); end
    end
    OPTION_SPECS[st] = (honoured=s.honoured, harmless=h, refused=r)
end

# statements ported after the table was generated: every option of their grammar rules is acted on
for st in ("bvar_density", "bvar_forecast")
    OPTION_SPECS[st] = (honoured=Set(get(GRAMMAR_OPTIONS, st, String[])), harmless=Set{String}(), refused=Set{String}())
    delete!(UNIMPLEMENTED_STATEMENTS, st)
end

# the Markov-switching SBVARs (src/ms_sbvar_statements.jl): every option of the grammar is acted on, or without effect as in Dynare
# (NO_EFFECT_OPTIONS below), except free_parameters
for st in ("markov_switching", "svar", "svar_identification", "svar_global_identification", "sbvar", "ms_sbvar_estimation", "ms_sbvar_simulation",
           "ms_sbvar_compute_mdd", "ms_sbvar_compute_probabilities", "ms_sbvar_irf", "ms_sbvar_forecast", "ms_sbvar_variance_decomposition")
    r = Set(filter(==("ms.free_parameters"), get(GRAMMAR_OPTIONS, st, String[])))
    OPTION_SPECS[st] = (honoured=setdiff(Set(get(GRAMMAR_OPTIONS, st, String[])), r), harmless=Set{String}(), refused=r)
    delete!(UNIMPLEMENTED_STATEMENTS, st)
end

# heterogeneous agents (src/heterogeneity_host.jl): every option of the grammar is acted on, or without effect as in Dynare
for st in ("heterogeneity_load_steady_state", "heterogeneity_compute_steady_state", "heterogeneity_solve", "heterogeneity_simulate")
    OPTION_SPECS[st] = (honoured=Set(get(GRAMMAR_OPTIONS, st, String[])), harmless=Set{String}(), refused=Set{String}())
    delete!(UNIMPLEMENTED_STATEMENTS, st)
end

# sensitivity (src/gsa_run.jl) and the calibration blocks
let grammar = GRAMMAR_OPTIONS["dynare_sensitivity"]
    GRAMMAR_OPTIONS["sensitivity"] = grammar
    for st in ("sensitivity", "dynare_sensitivity")
        OPTION_SPECS[st] = (honoured=Set(grammar), harmless=Set{String}(), refused=Set{String}())
    end
end
OPTION_SPECS["irf_calibration"] = (honoured=Set(["relative_irf"]), harmless=Set{String}(), refused=Set{String}())
for st in ("sensitivity", "dynare_sensitivity", "irf_calibration")
    delete!(UNIMPLEMENTED_STATEMENTS, st)
end

# options JDyn acts on now that the generated table lists as harmless or refused
function _promote!(st, ks)
    s = OPTION_SPECS[st]
    h, r, o = copy(s.harmless), copy(s.refused), copy(s.honoured)
    for k in ks
        delete!(h, k); delete!(r, k); push!(o, k)
    end
    OPTION_SPECS[st] = (honoured=o, harmless=h, refused=r)
end
_promote!("estimation", ["fast_kalman_filter", "conditional_likelihood.status", "convergence.geweke.geweke_interval", "convergence.geweke.taper_steps",
                         "convergence.rafterylewis.indicator", "convergence.rafterylewis.qrs", "convergence.brooksgelman.plotrows", "additional_optimizer_steps", "no_init_estimation_check_first_obs",
                         "lyapunov_db", "lyapunov_srs", "lyapunov_doubling_tol", "lyapunov_fp", "lyapunov_fixed_point_tol", "mh_initialize_from_previous_mcmc.status",
                         "mh_initialize_from_previous_mcmc.directory", "mh_initialize_from_previous_mcmc.record", "mh_initialize_from_previous_mcmc.prior",
                         "estimate_initial_states_endogenous_prior", "dirname", "huge_number", "noconstant"])
# partial_information (src/results_pinfo.jl): stoch_simul and what ends in one; estimation(partial_information) only leaves out the classical smoother
for st in ("stoch_simul", "osr", "ramsey_policy", "estimation")
    _promote!(st, ["partial_information"])
end
# discretionary_policy(partial_information): Dynare stops, and so does JDyn, in the solver (src/results_pinfo.jl)
_promote!("discretionary_policy", ["partial_information"])
# simult.m reads options_.simul_replic for the simulation that each of these commands ends in
for st in ("osr", "ramsey_policy", "discretionary_policy")
    _promote!(st, ["simul_replic"])
end
# kalman_algo=5 (src/skewed_kalman.jl)
for st in ("estimation", "calib_smoother", "shock_decomposition")
    _promote!(st, ["skewed_kalman.prune_tol", "skewed_kalman.mvnlogcdf", "skewed_kalman.rank_deficiency_transform"])
end
# the `data` command: makedataset.m reads them (results_estimation.jl, `_apply_dataset!`)
haskey(OPTION_SPECS, "estimation_data") && _promote!("estimation_data", ["xls_sheet", "xls_range"])

# evaluate_planner_objective(ramsey.periods=, ramsey.drop=): the simulation of the unconditional welfare above order 2 (src/optimal_policy.jl)
_promote!("evaluate_planner_objective", ["ramsey.periods", "ramsey.drop"])

# markowitz changes the static solve of a bytecode model (the MEX file's solve_algo=5 Markowitz pivoting): src/bytecode.jl reads it
_promote!("steady", ["markowitz", "fsolve_options"])
# check(markowitz=...) too: options_.markowitz persists in options_ and resol.m's steady state of check reads it through the same MEX file
_promote!("check", ["markowitz", "fsolve_options"])
# stack_solve_algo = 2 / 3 on the stacked system (src/iter_solvers.jl) read these
for st in ("perfect_foresight_solver", "perfect_foresight_with_expectation_errors_solver")
    haskey(OPTION_SPECS, st) && _promote!(st, ["simul.iter_maxit", "simul.iter_tol", "simul.gmres_restart", "simul.preconditioner", "simul.block_diagonal_lu_maxlu",
                                               "simul.block_diagonal_lu_nlu", "simul.block_diagonal_lu_nperiods", "simul.block_diagonal_lu_relu", "simul.check_jacobian_singularity"])
end

# dr=cycle_reduction / dr=logarithmic_reduction: every statement that solves the model reads them (dyn_first_order_solver.m takes them
# from options_): stoch_simul, estimation, osr, ramsey_policy, ... run the ported reductions (src/reduction.jl, `first_order(reduction=:ambient)`).
# discretionary_policy has its own solver (discretionary_policy_1.m) that never reads them. The method of moments (options_mom_) solves through the same functions.
const _DR_REDUCTION_KEYS = ["dr_cycle_reduction", "dr_cycle_reduction_tol", "dr_cycle_reduction_maxiter", "dr_logarithmic_reduction",
                            "dr_logarithmic_reduction_tol", "dr_logarithmic_reduction_maxiter"]
for (st, s) in collect(OPTION_SPECS)
    st == "prior_posterior_function" && continue
    ks = [k for k in _DR_REDUCTION_KEYS if k in s.honoured || k in s.harmless || k in s.refused]
    isempty(ks) || _promote!(st, ks)
end
_promote!("stoch_simul", _DR_REDUCTION_KEYS)

# Statements that solve the model with JDyn's QZ code outside the ported dispatch (they do not go through `first_order`'s ambient reduction,
# or Dynare's use of the reduction there is not ported): refused while dr=cycle_reduction / logarithmic_reduction is set, not run with QZ.
# (forecast solves nothing: +forecasts/run.m uses oo_.dr)
const _QZ_ONLY_STATEMENTS = ("identification", "extended_path")
# These solve at order 1 with the reduction in force (`with_reduction`, results.jl `_run_in_place!`).
const _REDUCTION_STATEMENTS = ("conditional_forecast", "plot_conditional_forecast", "occbin_solver", "shock_decomposition", "initial_condition_decomposition",
                               "realtime_shock_decomposition", "smoother_2_histval", "smoother2histval")
"""
Message (or `nothing`) when `statement` would solve with QZ while options_ holds `dr=cycle_reduction` / `logarithmic_reduction`
(Dynare would use the reduction, JDyn has not ported that statement's path). `get(name)` reads options_ (`nothing` if unset).
"""
function persisted_reduction_refusal(statement::AbstractString, get)
    statement in _QZ_ONLY_STATEMENTS || return nothing
    # options_.aim_solver is not refused here: stochastic_solvers.m solves with AIM_first_order_solver.m (task 0) on every path these statements
    # take (resol/dynare_resolve), and JDyn runs the port (src/aim.jl) for them under `with_aim_solver` (results.jl `_run_in_place!`)
    for kind in ("cycle", "logarithmic")
        v = get("dr_$(kind)_reduction")
        (v === true || (v isa Real && v != 0)) || continue
        return "options_.dr_$(kind)_reduction is set (by an earlier statement): Dynare's $statement would solve with the $(kind) reduction; JDyn has not ported that path and refuses rather than solve with QZ"
    end
    nothing
end

# method_of_moments (src/mom_run.jl) acts on every option of its grammar
OPTION_SPECS["method_of_moments"] = (honoured=Set(GRAMMAR_OPTIONS["method_of_moments"]), harmless=Set{String}(), refused=Set{String}())

# prior_function / posterior_function (src/estimation_internals.jl)
OPTION_SPECS["prior_posterior_function"] = (honoured=Set(GRAMMAR_OPTIONS["prior_posterior_function"]), harmless=Set{String}(), refused=Set{String}())

_promote!("estimation", ["hessian.use_penalized_objective", "mh_init_scale", "updated_covariance"])
for st in ("calib_smoother", "shock_decomposition")
    _promote!(st, ["updated_covariance"])
end
OPTION_SPECS["model_comparison"] = (honoured=Set(["mc_marginal_density"]), harmless=Set{String}(), refused=Set{String}())     # src/model_comparison.jl
delete!(UNIMPLEMENTED_STATEMENTS, "model_comparison")

"Options that Dynare 7.2 accepts and never uses: accepted with a warning. `(statement, option) => reason`."
const NO_EFFECT_OPTIONS = Dict{Tuple{String,String},String}(
    ("estimation", "noconstant") => "dynare_estimation_init.m sets options_.noconstant = 0 on every path",
    ("heterogeneity_simulate", "drop") => "no code of matlab/+heterogeneity reads options_.drop",
    (st => "only the option list of sensitivity names options_.updated_covariance; no filter or smoother reads it" for st in
     (("estimation", "updated_covariance"), ("calib_smoother", "updated_covariance"), ("shock_decomposition", "updated_covariance"),
      ("sensitivity", "updated_covariance"), ("dynare_sensitivity", "updated_covariance")))...,
    (("markov_switching", k) => "Dynare has no estimation of Markov-switching DSGE models; the preprocessor reads the option and writes nothing"
     for k in ("ms.parameters", "ms.number_of_lags"))...,
    (("sbvar", "ms." * k) => "no code of matlab/ms-sbvar reads it for this command" for k in
     ("aband", "alpha", "apband", "beta", "cnum", "data", "flat_prior", "foreband", "gsig2_lmdm", "indxap", "indxfore", "indximf", "indxovr",
      "indxparr", "indxscalesstates", "ninv", "nstates", "nstd", "q_diag", "vlistper"))...,
    ("sbvar", "ms.vlist") => "msstart_setup.m sets it to all observed variables",
    (("sbvar", "ms." * k) => "msstart2.m sets the number of conditions on the forecasts to 0" for k in
     ("eq_cms", "eq_ms", "indxgdls", "ncms", "tlindx", "tlnumber"))...,
    (((st, "median") => "median=number goes to options_.median, which no code of matlab/ms-sbvar reads; write median without a value") for st in
     ("ms_sbvar_irf", "ms_sbvar_forecast"))...)
"Say once per model which options of the statement change nothing in Dynare either."
function warn_no_effect(m, statement::AbstractString, options)
    options isa AbstractDict || return
    for key in keys(options)
        why = get(NO_EFFECT_OPTIONS, (String(statement), String(key)), nothing)
        why === nothing || _unset_value(options[key]) || warn_once(m, "$statement($key): the option has no effect: $why")
    end
end

"`:honoured`, `:harmless` or `:refused` for option `key` of `statement` (`nothing`: JDyn does not run that statement or it is not in the table)."
function classify_option(statement::AbstractString, key::AbstractString)
    s = get(OPTION_SPECS, statement, nothing)
    s === nothing && return nothing
    key in s.honoured && return :honoured
    (key in s.harmless || any(p -> startswith(key, p), keys(HARMLESS_PREFIXES))) && return :harmless
    :refused
end

_unset_value(v) = v === false || v == 0 && !(v isa AbstractString) || v === nothing || v == "false" || v == "0" || v == "" || (v isa AbstractVector && isempty(v))

"""
`[(option, reason)]` for the options of `statement` that JDyn does not act on (empty for a statement outside the table). A refused
option set to false/0 is the same as not set and is let through; `particle.*` options of `estimation` are honoured at order 2 only.
"""
function refused_options(statement::AbstractString, options)
    out = Tuple{String,String}[]
    options isa AbstractDict || return out
    haskey(OPTION_SPECS, statement) || return out
    for key in sort!(String.(collect(keys(options))))
        v = options[key]
        c = classify_option(statement, key)
        if c === :honoured && statement == "estimation" && (startswith(key, "particle.") || key == "pruning")
            o = _num_of(get(options, "order", 1))
            (o in (2, 3) || key != "pruning" && _raw_sampling_method(options) == ONLINE) && continue      # (the online sampler reads options_.particle at order 1 too)
            push!(out, (key, "particle filters belong to order=2 and 3 estimation; at order $(isnan(o) ? 1 : Int(o)) the option has no effect and is refused"))
        elseif c === :refused
            haskey(VALUE_OK, key) && VALUE_OK[key](v) && continue
            known = key in OPTION_SPECS[statement].refused
            if haskey(VALUE_OK, key)
                why = key == "markowitz" ? "markowitz is the pivot threshold of Dynare's bytecode sparse solver (solve_algo=5), which JDyn runs for steady only (steady(markowitz=...) with the bytecode option); in this statement the default value 0.5 is accepted" :
                      "JDyn solves with QZ; a value looser than Dynare's default would make Dynare's stored solution differ from it"
            elseif known
                why = _reason(key)
                _unset_value(v) && continue
            else
                why = "not an option of this statement in Dynare 7.2"
            end
            push!(out, (key, why))
        end
    end
    out
end

"Message refusing the statement because of its options (`nothing`: all of them are acted on)."
function option_policy_message(statement::AbstractString, options)
    bad = refused_options(statement, options)
    isempty(bad) && return nothing
    "JDyn does not act on " * join(["$k ($why)" for (k, why) in bad], ", ") * "; the $statement statement is refused rather than run without it"
end

"Plain Model API: warn (once per model) about the refused options of the file's statements; `dynare()` refuses the statement."
function warn_refused_options(m)
    bad = Dict{String,Set{String}}()
    for st in m.statements
        st isa AbstractDict || continue
        name = String(get(st, "statementName", ""))
        warn_no_effect(m, name, get(st, "options", nothing))
        for (k, _) in refused_options(name, get(st, "options", nothing))
            push!(get!(bad, name, Set{String}()), k)
        end
    end
    for name in sort!(collect(keys(bad)))
        warn_once(m, "JDyn does not act on these $name options of the .mod file: $(join(sort!(collect(bad[name])), ", ")) (dynare() refuses the statement)")
    end
    bad
end
