# `observation_trends`, `heteroskedastic_filter` and `endogenous_prior` with the nonlinear filters (order 2 and above) and with the online sampler:
# extensions of the ports (port of pydyn/nonlinear_options.py). Dynare 7.2 has them for the Kalman filter only: at order > 1 it stops with the first two
# (initial_estimation_checks.m) and ignores the third (non_linear_dsge_likelihood.m never calls endogenous_prior.m); the online sampler ignores all
# three at order 1. Here
#   * the linear trend is taken out of the data before the filter, at every parameter vector;
#   * the innovations of period t have the covariance matrix Q_t of get_Qvec_heteroskedastic_filter.m. `heteroskedastic_expectations`: `normal`
#     (default), the decision rules are those of the normal variances; `permanent`, the rules of period t are solved with Q_t, as if the agents
#     expected these variances for ever;
#   * the endogenous prior compares the sample variances with the model's. `endogenous_prior_variances`: `solution` (default), the variances of the
#     pruned state space at the order of the solution; `first_order`, those of the linear solution.
# The two settings are keywords of `Estimation` or lines `options_.particle.<name> = '...';`. docs/NONLINEAR_FILTERS.md.

"name => (values, the first one is the default), the option the setting belongs to"
const NL_SETTINGS = Dict("heteroskedastic_expectations" => (("normal", "permanent"), "heteroskedastic_filter"),
                         "endogenous_prior_variances" => (("solution", "first_order"), "endogenous_prior"))

"The three options as an estimation honours them. `shocks`: `(Qvalue, Qscale)` of the periods of the sample, or nothing."
struct NLExtensions
    trends::Bool
    endogenous_prior::Bool
    shocks::Union{Nothing,NTuple{2,Matrix{Float64}}}
    permanent::Bool
    first_order_variances::Bool
end
active(e::NLExtensions) = e.trends || e.endogenous_prior || e.shocks !== nothing

"The settings taken out of the raw options (keywords before lines) of an estimation."
function _pop_nl_settings!(raw::AbstractDict)
    out = Dict{String,String}()
    for (name, (values, _)) in NL_SETTINGS
        line = pop!(raw, "particle." * name, nothing)
        v = pop!(raw, name, nothing)
        v === nothing && (v = line)
        v === nothing && continue
        s = lowercase(strip(string(_nl_unwrap1(v)), ['\'', '"', ' ']))
        s in values || throw(EstimationError("$name must be $(join(repr.(values), " or ")) (got $(repr(s)))"))
        out[name] = s
    end
    out
end

const _NL_DYNARE_STOPS = Dict(
    "observation_trends" => "initial_estimation_checks:: particle filtering does not support trends",
    "heteroskedastic_filter" => "initial_estimation_checks:: heteroskedastic shocks are only supported with the Kalman filter/smoother")
const _NL_HERE = Dict("observation_trends" => "JDyn removes the trends from the data before the filter",
                      "heteroskedastic_filter" => "JDyn uses the shock variances of each period",
                      "endogenous_prior" => "JDyn adds the endogenous prior to the posterior")

"The options in force for `est`, whose data are read; says once what Dynare does. `online`: for the online sampler."
function nl_extensions(est::Estimation, order::Int; chosen::Dict{String,String}=Dict{String,String}(), online::Bool=false)
    m, o = est.model, est.options
    on = Dict("observation_trends" => est.trend_expr !== nothing, "heteroskedastic_filter" => _est_flag(get(o, "heteroskedastic_filter", false)),
              "endogenous_prior" => _est_flag(get(o, "endogenous_prior", false)))
    for (name, (_, needs)) in NL_SETTINGS
        haskey(chosen, name) && !on[needs] && throw(EstimationError("$name needs the option $needs"))
    end
    replicate = _model_replicate_bugs(m)
    place = online ? "the online sampler at order $order" : "estimation at order $order"
    for name in ("observation_trends", "heteroskedastic_filter", "endogenous_prior")
        on[name] || continue
        stop = order > 1 ? get(_NL_DYNARE_STOPS, name, nothing) : nothing
        replicate && stop !== nothing && throw(EstimationError("$stop (Dynare 7.2 stops here; leave replicate_dynare_bugs out: $(_NL_HERE[name]))"))
        does = stop === nothing ? "ignores this option without a message" : "stops with this option (\"$stop\")"
        warn_once(m, "$name with $place: Dynare 7.2 $does. " *
                     (replicate ? "It is ignored here too (replicate_dynare_bugs)." : "Here $(_NL_HERE[name]): an extension, see docs/NONLINEAR_FILTERS.md."))
        on[name] = !replicate
    end
    first_order = get(chosen, "endogenous_prior_variances", "solution") == "first_order"
    on["endogenous_prior"] && !first_order && order > 3 &&
        throw(EstimationError("endogenous_prior at order $order: the pruned state space, which gives the variances of the model, exists at orders 2 and 3 only. Use endogenous_prior_variances = 'first_order'"))
    shocks = nothing
    if on["heteroskedastic_filter"]
        Qv, Qs = try
            heteroskedastic_arrays(m, est.nobs, _first_period(o); first_date=get(o, "first_date", nothing))
        catch e
            e isa ModelError ? throw(EstimationError(e.msg)) : rethrow()
        end
        shocks = (Qv[:, 1:est.nobs], Qs[:, 1:est.nobs])                  # (the last column is for the forecast after the sample)
    end
    NLExtensions(on["observation_trends"], on["endogenous_prior"], shocks, get(chosen, "heteroskedastic_expectations", "normal") == "permanent", first_order)
end

# ------------------------------------------------------------------------------------------------ shock variances by period
"`Q_t`: the covariance matrix of the innovations that move the state from t-1 to t, so that of the first observation is t = 1."
shock_covariance(Q::Matrix{Float64}, shocks::NTuple{2,Matrix{Float64}}, t::Int) = heteroskedastic_qvec(Q, shocks[1][:, t:t], shocks[2][:, t:t])[:, :, 1]

"`make(Q_t)` for every period, called once for each different matrix."
function by_period(make::F, Q::Matrix{Float64}, shocks::NTuple{2,Matrix{Float64}}) where {F}
    made = Dict{Matrix{Float64},Any}()
    map(1:size(shocks[1], 2)) do t
        Qt = shock_covariance(Q, shocks, t)
        get!(() -> make(Qt), made, Qt)
    end
end

"`rf` with another covariance matrix of the shocks (the rules are shared)."
function _with_shocks(rf::NLReducedForm, Q::Matrix{Float64})
    NLReducedForm(rf.ghx, rf.ghu, rf.ghxx, rf.ghuu, rf.ghxu, rf.ghs2, rf.steadystate, rf.constant, rf.state_variables_steady_state, rf.mf0, rf.mf1, Q, rf.H,
                  Float64[], zeros(0, 0), rf.order, rf.ghxxx, rf.ghuuu, rf.ghxxu, rf.ghxuu, rf.ghxss, rf.ghuss)
end

"""
`NLReducedForm.path`: the reduced form of every period, or `nothing` when the variances never differ from `rf.Q`. `solve(Q)`: the reduced form for agents who expect
`Q` for ever; `nothing`: the rules of `rf` in all periods.
"""
function reduced_form_path(rf::NLReducedForm, shocks::NTuple{2,Matrix{Float64}}, solve::F) where {F}
    path = Vector{NLReducedForm}(by_period(Q -> Q == rf.Q ? rf : solve === nothing ? _with_shocks(rf, Q) : solve(Q), rf.Q, shocks))
    all(r -> r === rf, path) ? nothing : path
end

# ------------------------------------------------------------------------------------------------------- endogenous prior
"""
The covariance matrix of the observed variables in the pruned state space of the solution `dr` at `order` (1, 2 or 3): what the endogenous prior
compares with the data.
"""
function nl_model_variances(est::Estimation, dr, Q::Matrix{Float64}, order::Int)
    R = Rules(est.model, dr)
    o = _moment_options(est, 0)
    o["lyapunov_doubling_tol"] = est.options["lyapunov_doubling_tol"]
    V = if order == 1
        ix, iy = R.index_states, R.inv_order_var[est.obs_decl]
        hu, gx, gu = R.ghu[ix, :], R.ghx[iy, :], R.ghu[iy, :]
        Vz, unit = lyapunov_symm(R.ghx[ix, :], hu * Q * hu'; qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])
        size(unit, 2) > 0 ? nothing : gx * Vz * gx' .+ gu * Q * gu'
    else
        try
            (order == 3 ? Base.invokelatest(_pruned_order3, R, dr, Q, est.obs_decl, o) : _pruned_order2(R, Q, est.obs_decl, o))[2]
        catch e
            e isa ErrorException && occursin("unit roots", e.msg) ? nothing : rethrow()
        end
    end
    (V === nothing || !all(isfinite, diag(V))) && throw(EstimationError("Endogenous prior not supported with non-stationary models"))       # as dsge_likelihood.m
    Matrix{Float64}(V)
end

"The solution at `order` (1, 2 or 3) as `expected_variances` takes it (src/pruned_moments.jl)."
function nl_finite_sample_model(est::Estimation, dr, Q::Matrix{Float64}, order::Int)
    R = Rules(est.model, dr)
    obs, names = est.obs_decl, est.varobs
    if order == 1
        s, r = R.index_states, R.inv_order_var[obs]
        return _pm_linear_rules(R.ghx[s, :], R.ghu[s, :], R.ghx[r, :], R.ghu[r, :], Q, names)
    end
    order == 3 ? Base.invokelatest(_PMPruned3, R, _as_dr(dr), Q, obs, names) : _PMPruned2(R, Q, obs, names)
end

"The data (observables x periods) without the `observation_trends` at the model parameters `params`."
_nl_data(est::Estimation, e::NLExtensions, params) = e.trends ? permutedims(est.data) .- _trend(est, params, est.nobs) : permutedims(est.data)

"The rules of all variables at `theta`: `(dr, Q, params)`, those of the likelihood just evaluated there or a new solution."
function _nl_solution(est::Estimation, theta::AbstractVector)
    s = get(est.options, "nl_solved", nothing)
    s !== nothing && s[1] == theta && return s[2], s[3], s[4]
    m, o = est.model, est.options
    Q, _ = covariances(est, theta)
    ys, params = steady_state(m; params=model_params(est, theta))
    ys, params = Vector{Float64}(ys), Vector{Float64}(params)
    order = Int(o["order"])
    dr = order == 1 ? as_dr(first_order(m; ys=ys, params=params, qz_criterium=o["qz_criterium"])) :
         solve_decision_rule(m, order; kos=(order >= 3 || get(o, "k_order_solver", false) == true), ys=ys, params=params, pruning=false, loglinear=false,
                             qz_criterium=o["qz_criterium"], Sigma_e=Q)
    dr, Q, params
end

"The log density that `endogenous_prior` adds to the log posterior (0 without the option)."
function _nl_endogenous_prior(est::Estimation, theta::AbstractVector)
    e = est.options["nl_extensions"]::NLExtensions
    e.endogenous_prior || return 0.0
    dr, Q, params = _nl_solution(est, Vector{Float64}(theta))
    delete!(est.options, "nl_solved")                 # (the calibration may change before the next call at the same theta)
    _, H = covariances(est, theta)
    order = e.first_order_variances ? 1 : Int(est.options["order"])
    ep = _endo_prior(est)::EndogenousPrior
    endogenous_log_density(ep, _nl_data(est, e, params), () -> nl_model_variances(est, dr, Q, order), () -> nl_finite_sample_model(est, dr, Q, order), H)
end
