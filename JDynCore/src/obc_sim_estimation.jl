# The simulation filters in estimation: `obc_filter = enkf | particle` for models with occasionally binding constraints
# (src/obc_enkf.jl, src/obc_pf.jl) and `filter_algorithm = enkf` for smooth second-order models. The port of
# pydyn/enkf_estimation.py and of the filter options of pydyn/occbin_estimation.py. docs/OBC_PARTICLE.md, docs/OBC_ENKF.md.

const OBC_FILTERS = (:default, :piecewise_kalman, :inversion, :enkf, :particle)
const _SIM_FILTERS = (:enkf, :particle)

# `options_.occbin.obc_*` lines that shape a simulation: the inversion and piecewise linear filters do not use them
const _SIM_ONLY_LINES = ("obc_periods_of_uncertainty", "obc_qmc_level", "obc_cubature_regions", "obc_cubature_milp_time_limit",
                         "obc_cubature_failure_tolerance", "obc_cubature_undecided_tolerance", "obc_cubature_undecided_period_tolerance",
                         "obc_cubature_undecided_min_points", "obc_cubature_undecided_run_start", "obc_check_ahead", "obc_milp_time_limit")

"The filter settings of an estimation with `obc_filter = enkf` or `particle` (`obc_settings(est).sim`)."
mutable struct ObcSimSettings
    filter::Symbol
    order::Int
    enkf::Union{Nothing,EnKFSettings}
    pf::Union{Nothing,ObcPFSettings}
    news::Dict{Symbol,Any}           # further arguments of `obc_ho` / `obc_ho_regime`
    milp_time_limit::Float64
    draws::Any                       # the fixed draws of the ensemble filter (the same at every parameter vector)
    last_result::Any
end
Base.show(io::IO, s::ObcSimSettings) = print(io, "ObcSimSettings(", s.filter, ", order ", s.order, ", ", s.filter == :enkf ? s.enkf : s.pf, ")")

_sim_unwrap(v) = v isa AbstractArray && length(v) == 1 ? v[1] : v
_obc_filter_value(x) = _sf_symbol(x, "obc_filter", OBC_FILTERS)

# the native `options_.occbin.obc_*` lines of the .mod file
function _sim_native(m::Model)
    o = get(m.matlab_options, "occbin", nothing)
    out = Dict{String,Any}()
    o isa MStruct || return out
    for (k, v) in _flat_options(o)
        startswith(string(k), "obc_") && (out[string(k)] = v)
    end
    out
end

# whether obc_filter (keyword, live override or native line) selects a simulation filter
function _sim_filter_selected(m::Model, live::Dict{String,Any}, kw::Dict{String,Any})
    v = get(kw, "obc_filter", nothing)
    v === nothing && (v = get(live, "obc_filter", nothing))
    v === nothing && (v = get(_sim_native(m), "obc_filter", nothing))
    v !== nothing && _obc_filter_value(v) in _SIM_FILTERS
end

"""
The choice of the likelihood filter and the settings of the simulation filters, from keywords (`kw`), the `obc_*` entries of
`occbin=Dict(...)` (`live`) and the .mod file's lines, in that order of precedence. Returns `(filter, ObcSimSettings or nothing)`.
Options that the chosen filter does not use are refused.
"""
function _sim_est_settings(m::Model, live::Dict{String,Any}, kw::Dict{String,Any}, s)
    native = _sim_native(m)
    given = merge(Dict{String,Any}(k => v for (k, v) in live if startswith(k, "obc_")), kw)
    nat_filter = haskey(native, "obc_filter") ? _obc_filter_value(native["obc_filter"]) : :default
    filt = haskey(given, "obc_filter") && given["obc_filter"] !== nothing ? _obc_filter_value(given["obc_filter"]) : nat_filter
    keys_of(d, p) = sort!([k for k in keys(d) if startswith(k, p)])
    for (prefix, f, label) in (("obc_enkf_", :enkf, "enkf"), ("obc_pf_", :particle, "particle"))
        filt == f && continue
        k = keys_of(given, prefix)
        isempty(k) || throw(ArgumentError("$(join(k, ", ")): options of obc_filter='$label' (the filter here is $filt)"))
        k = keys_of(native, prefix)
        (isempty(k) || nat_filter == f) ||
            throw(ArgumentError("options_.occbin.$(join(k, ", ")): options of obc_filter='$label', which this file does not select; remove them or " *
                                "set options_.occbin.obc_filter = '$label'"))
    end
    haskey(given, "obc_order") && !(filt in _SIM_FILTERS) &&
        throw(ArgumentError("obc_order is an option of obc_filter='enkf' and 'particle' (the inversion filter is the order-1 news solver)"))
    if !(filt in _SIM_FILTERS)
        bad = String[]
        haskey(native, "obc_order") && _obc_order(native["obc_order"]) != 1 && push!(bad, "obc_order")
        haskey(native, "obc_cubature") && _obc_flag(native["obc_cubature"]) && push!(bad, "obc_cubature")
        haskey(native, "obc_linearisation") && _obc_linearisation(native["obc_linearisation"]) != :steady_state && push!(bad, "obc_linearisation")
        haskey(native, "obc_pruning") && _obc_pruning(native["obc_pruning"]) != :dynare && push!(bad, "obc_pruning")
        append!(bad, [k for k in _SIM_ONLY_LINES if haskey(native, k)])
        isempty(bad) ||
            throw(ArgumentError("options_.occbin.$(join(bad, ", ")): options of the simulation (simulate, occbin_solver) or of obc_filter='enkf' / " *
                                "'particle'. The inversion and piecewise linear filters of this estimation do not use them (the inversion " *
                                "filter is the order-1 news solver at the steady state; its integer-programme limit is the keyword " *
                                "obc_milp_time_limit): remove them from a file that estimates"))
        return filt, nothing
    end
    pick(k, default) = haskey(given, k) && given[k] !== nothing ? given[k] : get(native, k, default)
    order = _obc_order(_sim_unwrap(pick("obc_order", 1)))
    who = "obc_filter='$filt'"
    order == 3 && throw(ArgumentError("obc_order=3 is not available with $who"))
    s.selection == :occbin || throw(ArgumentError("obc_selection other than 'occbin' is not available with $who"))
    s.horizon_max == 0 || throw(ArgumentError("obc_horizon_max is an option of the inversion filter; it is not available with $who"))
    s.method in (:news, :occbin) || throw(ArgumentError("obc_method=$(s.method) is not available with $who"))
    enkf = pf = nothing
    opts(prefix) = merge(Dict{String,Any}(k => v for (k, v) in native if startswith(k, prefix)),
                         Dict{String,Any}(k => v for (k, v) in given if startswith(k, prefix) && v !== nothing))
    cubature = haskey(native, "obc_cubature") && _obc_flag(native["obc_cubature"])
    lin = haskey(native, "obc_linearisation") ? _obc_linearisation(native["obc_linearisation"]) : :steady_state
    news = Dict{Symbol,Any}()
    haskey(native, "obc_pruning") && (news[:pruning] = _obc_pruning(native["obc_pruning"]))
    haskey(native, "obc_check_ahead") && (news[:check_ahead] = _obc_int_option(native["obc_check_ahead"], "obc_check_ahead"; min=0))
    cubkeys = [k for k in _SIM_ONLY_LINES if haskey(native, k) && !(k in ("obc_check_ahead", "obc_milp_time_limit"))]
    milp = s.milp_time_limit
    if haskey(native, "obc_milp_time_limit")
        v = _obc_time_limit(native["obc_milp_time_limit"])
        v === nothing || milp != 0 || (milp = v)
    end
    if filt == :particle
        s.method == :news || throw(ArgumentError("$who needs obc_method='news'"))
        nc = length(m.occbin_constraints)
        nc == 1 || throw(ArgumentError("$who takes models with one occasionally binding constraint (this one has $nc): use obc_filter='enkf'"))
        cubature && throw(ArgumentError("obc_cubature is not available with $who: use obc_filter='enkf'"))
        lin == :steady_state || throw(ArgumentError("obc_linearisation is not available with $who: use obc_filter='enkf'"))
        isempty(cubkeys) || throw(ArgumentError("$(join(cubkeys, ", ")): cubature options, not available with $who"))
        pf = obc_pf_settings(opts("obc_pf_"))
    else
        if cubature
            news[:cubature] = true
            for (k, name, f) in (("obc_periods_of_uncertainty", :periods_of_uncertainty, v -> _obc_int_option(v, "obc_periods_of_uncertainty")),
                                 ("obc_qmc_level", :qmc_level, v -> _obc_int_option(v, "obc_qmc_level"; min=0)),
                                 ("obc_cubature_regions", :regions, _obc_regions),
                                 ("obc_cubature_milp_time_limit", :cubature_milp_time_limit,
                                  v -> _obc_nothing_or(x -> _obc_float_option(x, "obc_cubature_milp_time_limit"; lo=0.0), v)),
                                 ("obc_cubature_failure_tolerance", :cubature_failure_tolerance, _sim_unwrap),
                                 ("obc_cubature_undecided_tolerance", :cubature_undecided_tolerance, _sim_unwrap),
                                 ("obc_cubature_undecided_period_tolerance", :cubature_undecided_period_tolerance, _sim_unwrap),
                                 ("obc_cubature_undecided_min_points", :cubature_undecided_min_points, _sim_unwrap),
                                 ("obc_cubature_undecided_run_start", :cubature_undecided_run_start, _sim_unwrap))
                haskey(native, k) && (news[name] = f(native[k]))
            end
        else
            isempty(cubkeys) || throw(ArgumentError("$(join(cubkeys, ", ")): cubature options without obc_cubature = true"))
        end
        lin == :steady_state || (news[:linearisation] = lin)
        s.method == :occbin && order != 1 && throw(ArgumentError("obc_order = 2 with obc_filter='enkf' needs obc_method='news'"))
        s.method == :occbin && !isempty(news) &&
            throw(ArgumentError("$(join(keys(news), ", ")): options of obc_method='news', not of OccBin's own solver"))
        enkf = enkf_settings(opts("obc_enkf_"))
        s.method == :occbin &&
            @warn "obc_filter='enkf' with obc_method='occbin' solves every member separately with OccBin's solver: set obc_method='news' (much faster)"
    end
    filt, ObcSimSettings(filt, order, enkf, pf, news, milp, nothing, nothing)
end

# -------------------------------------------------------------------------------------------------- the problem at theta
struct _SimReject <: Exception
    msg::String
end

_sim_stationary(F) = isempty(F) || maximum(abs, eigvals(F)) < 1 - 1e-8
const _SIM_NO_UNIT_ROOT = "the simulation filters start from the unconditional distribution, which does not exist with a unit root"

"The state of period 0 that a filter_initial_state block sets (deviations from the steady state, declaration order; states that it does not name: zero), or `nothing`."
_sim_start(m::Model, ys, params) = _has_initial_state_block(m) ? _fis_state(m, dr_ordering(m.lead_lag_incidence)[2], ys, params, false) : nothing

"(transition, data in deviations (p x T), H, Sigma_e, steady state) of an OccBin estimation with a simulation filter at `theta`."
function _sim_problem(est::Estimation, theta::AbstractVector)
    st = obc_settings(est)
    s = st.sim
    Q, Hm = covariances(est, theta)
    ob = occbin_at(est, theta)
    if st.method == :news
        h = try
            formulation, note = _resolve_formulation(ob, st.formulation)
            isempty(note) || info_once(ob.model, note)
            make = formulation == :regime ? obc_ho_regime : obc_ho
            kw = Dict{Symbol,Any}(:order => s.order, :horizon => st.horizon, :Sigma_e => Q, s.news...)
            formulation == :regime ? (kw[:milp_time_limit] = s.milp_time_limit) : (kw[:m_diagnostic] = false)
            h_ = make(ob; kw...)
            h_ isa ObcHORegime && (h_.root_milp_time_limit = s.milp_time_limit)
            h_
        catch e
            e isa ObcError || rethrow()
            throw(_SimReject("news solver: $(e.msg)"))
        end
        _sim_stationary(h.ghxs) || throw(_SimReject(_SIM_NO_UNIT_ROOT))
        trans = NewsTransition(h; burnin=200, obc_burnin=s.filter == :enkf ? s.enkf.burnin : s.pf.burnin,
                               initial_scale=s.filter == :enkf ? s.enkf.initial_scale : s.pf.initial_scale, start=_sim_start(est.model, h.ob.ys, h.ob.params))
        ob_t = h.ob
    else
        _sim_stationary(ob.P) || throw(_SimReject(_SIM_NO_UNIT_ROOT))
        o = est.options
        P0 = lyapunov_symm(ob.P, ob.Q * Q * ob.Q'; qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])[1]
        trans = OccbinTransition(ob, _occ_sim(occbin_options(est), "likelihood"), P0, Q, est.state_var; burnin=s.enkf.burnin, initial_scale=s.enkf.initial_scale,
                                  start=_sim_start(est.model, ob.ys, ob.params))
        ob_t = ob
    end
    trans, _occbin_observations(est, ob_t), Hm, Q, Vector{Float64}(ob_t.ys)
end

"""
heteroskedastic_filter: the shocks' covariance matrix of every period (equal ones are one object), or `nothing` where all are `Q`. The decision rules and the distribution of
the state before the sample stay those of the ordinary variances `Q`.
"""
function _sim_shock_path(est::Estimation, Q::Matrix{Float64})
    o = est.options
    _est_flag(get(o, "heteroskedastic_filter", false)) || return nothing
    value, scale = heteroskedastic_arrays(est.model, est.nobs, _first_period(o); first_date=get(o, "first_date", nothing))
    path = Matrix{Float64}[x for x in by_period(identity, Q, (value[:, 1:est.nobs], scale[:, 1:est.nobs]))]
    all(==(Q), path) ? nothing : path
end

function _sim_draws!(s::ObcSimSettings)
    s.draws === nothing && (s.draws = FilterDraws(s.enkf))
    s.draws
end

"""
Run the simulation filter at `theta`: an `EnKFResult` or `ObcPFResult`. Throws `_SimReject` where the likelihood is not defined. `periods = false`: only the total
likelihood is needed (`obc_filter = particle` with series that begin late or return: less time, `NaN` for the periods in between).
"""
function _sim_run(est::Estimation, theta::AbstractVector; store::Bool=false, periods::Bool=true, means::Bool=store)
    st = obc_settings(est)
    s = st.sim
    _with_milp_limit(s.milp_time_limit) do
        trans, Y, H, Q, ys = _sim_problem(est, theta)
        rows = sf_obs_rows(trans, est.obs_decl)
        presample = Int(est.options["presample"])
        Qs = _sim_shock_path(est, Matrix{Float64}(Q))
        res = try
            if s.filter == :enkf
                r = Qs === nothing ? enkf_filter(trans, Y, H, Q, s.enkf; draws=_sim_draws!(s), presample=presample, store=store, obs_rows=rows, means=means) :
                    enkf_filter(trans, Y, H, Q, s.enkf; draws=_sim_draws!(s), presample=presample, store=store, obs_rows=rows, means=means, path=_sf_path(trans, Qs))
                _sf_check_drops(trans)
                r
            else
                seen = findall(i -> any(isfinite, view(Y, i, :)), 1:size(Y, 1))
                isposdef(Symmetric(H[seen, seen])) ||
                    throw(EstimationError("obc_filter='particle' needs measurement error on every observed series (a positive definite " *
                                          "covariance matrix); obc_filter='enkf' does not"))
                _sim_particle(s, trans, Y, H, Q, rows, presample, periods, means, Qs)
            end
        catch e
            e isa EnKFError && throw(_SimReject("$(s.filter == :enkf ? "ensemble Kalman" : "particle") filter: $(e.msg)"))
            e isa ObcError && throw(_SimReject("news solver: $(e.msg)"))
            (e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || e isa LinearAlgebra.PosDefException) &&
                throw(_SimReject("$(s.filter) filter: $(sprint(showerror, e))"))
            rethrow()
        end
        res.ys = ys
        s.last_result = res
        if s.filter == :particle
            message = _sim_particle_failure(s.pf, res)
            isempty(message) || throw(_SimReject(message))
            _opf_warn(res)
            _opf_hide!(res)
        end
        res
    end
end

"The `obc_pf_filters` particle filters and the mean of their likelihoods; the last failure where none of them has a value."
function _sim_particle(s::ObcSimSettings, trans, Y, H, Q, rows, presample::Int, periods::Bool, means::Bool, Qs)
    p = s.pf::ObcPFSettings
    kept = s.draws isa Dict{Int,FilterDraws} ? s.draws : (s.draws = Dict{Int,FilterDraws}())
    results, failure = Union{Nothing,ObcPFResult}[], nothing
    for seed in obc_pf_seeds(p.seed, p.filters)
        draws = get!(kept, seed) do                                  # the same numbers at every parameter vector: kept where they are few
            d = FilterDraws(p.particles, :random, false, seed)
            p.particles * (size(H, 1) + trans.h.nx) * size(Y, 2) * p.filters <= 4_000_000 && (d.cache[:keep_particle] = true)
            d
        end
        haskey(draws.cache, :keep_particle) || empty!(draws.cache)
        r = obc_particle_filter(trans, Y, H, Q; particles=p.particles, seed=seed, draws=draws, means=means, presample=presample, obs_rows=rows, defensive=p.defensive, blind=p.blind,
                                dof=p.dof, scale=p.scale, iterations=p.iterations, threads=p.threads, guided_start=p.guided_start, look_ahead=p.look_ahead,
                                periods=periods, check=false, Qs=Qs)
        p.filters == 1 && return r
        failed = !isempty(_sim_particle_failure(p, r))
        failed && (failure = r)
        push!(results, failed ? nothing : r)                         # a filter without a value counts as likelihood zero in the mean
    end
    all(isnothing, results) ? failure::ObcPFResult : obc_pf_average(results, presample)
end

"Why a particle filter has no value (\"\" if it has one)."
function _sim_particle_failure(p::ObcPFSettings, r::ObcPFResult)
    limit = floor(Int, p.max_failures * p.particles + 1e-9)
    worst = isempty(r.failed_periods) ? (0, 0) : r.failed_periods[argmax(last.(r.failed_periods))]
    worst[2] > limit && return "particle filter: period $(worst[1]): $(worst[2]) of $(p.particles) draws have no solution (obc_pf_max_failures = $(p.max_failures))"
    isfinite(r.LIK) ? "" : "particle filter: the likelihood is zero"
end

"`_occbin_likelihood` for the simulation filters."
function _sim_likelihood(est::Estimation, theta::AbstractVector, with_lik)
    st = obc_settings(est)
    reject(info, pen, msg) = (est.last_info = msg; est.last_info_code = info; (Inf, info, pen, NaN, NaN, Float64[]))
    est.last_filter = st.sim.filter == :enkf ? "ensemble Kalman filter" : "particle filter"
    st.sim.last_result = nothing
    res = try
        _sim_run(est, theta; periods=with_lik !== false)
    catch e
        e isa _SimReject && return reject(320, 0.1, e.msg)
        e isa SteadyStateError && return reject(22, 0.1, "steady state: $(e.msg)")
        e isa BlanchardKahnError && return reject(3, isfinite(e.penalty) ? e.penalty : 0.1, "solution: $(e.msg)")
        e isa DomainError && return reject(22, 0.1, "steady state or solution: $(sprint(showerror, e))")
        rethrow()
    end
    LIK = res.LIK
    lnprior = logpdf(est.prior, theta)
    if isinf(lnprior) || isnan(lnprior)
        info = isnan(lnprior) ? 47 : 40
        est.last_info = "the prior density is zero, infinite or NaN (info $info)"
        est.last_info_code = info
        return Inf, info, 0.1, -LIK, lnprior, Float64[]
    end
    contrib = with_lik !== false ? res.lik[est.options["presample"]+1:end] : Float64[]
    _minus_prior_restrictions(est, theta, LIK - lnprior - _linear_endogenous_prior(est, theta)), 0, 0.0, -LIK, lnprior, contrib
end

"""
    obc_filter_result(est) -> EnKFResult, ObcPFResult or nothing

The result of the simulation filter (`obc_filter = enkf` or `particle`) at the last likelihood evaluation: `ess`,
`binding_share`, `failed_members`, `filtered`, ... `occbin_filter(est, theta)` runs the filter and returns it. After `log_likelihood` the values by
period of the particle filter are `NaN` within a stretch in which a series is missing that returns later: use `occbin_filter` for them.
"""
obc_filter_result(est::Estimation) = (s = obc_settings(est); s === nothing || s.sim === nothing ? nothing : s.sim.last_result)

# ------------------------------------------------------------------------------------------------------ smoother
"""
Result of the ensemble smoother. Deviations from the steady state in declaration order, periods x variables: `smoothed` and
`shocks` (ensemble means) with `smoothed_std`, `shocks_std`; `updated` and `filtered` (filtered and one-step-ahead means);
`smoothed0`; `measurement_errors` (data - smoothed observables, NaN where missing); `binding_share` (forecast);
`piecewise` (levels: the model simulated with the mean smoothed shocks from the mean smoothed initial state), `linear` (the
same without the bounds) and `replay_gap` (root mean square of `piecewise - ys - smoothed`: zero only where the model is linear). `trend` (periods x observables): the
`observation_trends` taken out of the data; the variables are without it.
"""
struct EnKFSmootherResult
    smoothed::Matrix{Float64}
    shocks::Matrix{Float64}
    updated::Matrix{Float64}
    filtered::Matrix{Float64}
    smoothed0::Vector{Float64}
    ys::Vector{Float64}
    smoothed_std::Matrix{Float64}
    shocks_std::Matrix{Float64}
    measurement_errors::Matrix{Float64}
    binding_share::Union{Nothing,Matrix{Float64}}
    piecewise::Matrix{Float64}
    linear::Union{Nothing,Matrix{Float64}}
    replay_gap::Vector{Float64}
    filter::EnKFResult
    trend::Union{Nothing,Matrix{Float64}}
end
Base.show(io::IO, r::EnKFSmootherResult) = print(io, "EnKFSmootherResult(", size(r.smoothed, 1), " periods, log likelihood ", -r.filter.LIK, ")")

_sf_totals(tr::NewsTransition, X) = sf_total(tr, X)
_sf_totals(tr::OccbinTransition, X) = sf_total(tr, X)
_sf_totals(tr::SecondOrderTransition, X) = sf_total(tr, X)

function _sim_smooth(res::EnKFResult, obs_decl)
    tr, ys, Y = res.transition, res.ys, res.data
    kept = getfield(res, :store)
    if kept isa _LeanStore
        got = _sim_smooth_lean(res, kept, obs_decl)
        got === nothing || return got
    end
    Xs, Us, X0 = enkf_smoother(res)
    T, N = length(Xs), size(X0, 2)
    n, ne = length(ys), size(Us[1], 1)
    smoothed, sd = zeros(T, n), zeros(T, n)
    shocks, ssd = zeros(T, ne), zeros(T, ne)
    updated, predicted = zeros(T, n), zeros(T, n)
    spread(M) = (m = _sf_rowmean(M); (m, [sqrt(sum(abs2, view(M, i, :) .- m[i]) / (N - 1)) for i in axes(M, 1)]))
    for t in 1:T
        m, v = spread(_sf_totals(tr, Xs[t])); smoothed[t, :] = m; sd[t, :] = v
        m, v = spread(Us[t]); shocks[t, :] = m; ssd[t, :] = v
        updated[t, :] = _sf_totals(tr, reshape(res.filtered[t, :], :, 1))
        predicted[t, :] = _sf_totals(tr, reshape(res.predicted[t, :], :, 1))
    end
    _sim_smooth_result(res, obs_decl, _sf_rowmean(X0), smoothed, sd, shocks, ssd, updated, predicted)
end
# the ensembles of the lean filter: members by row, and only the totals and the shocks
function _sim_smooth_lean(res::EnKFResult, kept::_LeanStore, obs_decl)
    n, T, N, dim = length(res.ys), length(kept.post), size(kept.initial, 2), kept.dim
    ne = isempty(kept.post) ? 0 : size(kept.post[1], 2) - dim
    smoothed, sd, shocks, ssd, x0 = zeros(T, n), zeros(T, n), zeros(T, ne), zeros(T, ne), zeros(dim)
    function spread!(m, v, t, X)
        @inbounds for j in axes(X, 2)
            a = b = 0.0
            @simd for i in 1:N; a += X[i, j]; end
            a /= N
            @simd for i in 1:N; b += (X[i, j] - a)^2; end
            m[t, j] = a; v[t, j] = sqrt(b / (N - 1))
        end
    end
    done = _lean_smooth(kept, collect(dim-n+1:dim), dim - n) do t, X, U
        t == 0 ? (x0 .= vec(sum(X; dims=1)) ./ N) : (spread!(smoothed, sd, t, X); spread!(shocks, ssd, t, U))
    end
    done === nothing && return nothing
    last_ = dim-n+1:dim
    _sim_smooth_result(res, obs_decl, x0, smoothed, sd, shocks, ssd, res.filtered[:, last_], res.predicted[:, last_])
end
function _sim_smooth_result(res::EnKFResult, obs_decl, x0::Vector{Float64}, smoothed, sd, shocks, ssd, updated, predicted)
    tr, ys, Y = res.transition, res.ys, res.data
    T, n = size(smoothed)
    s0 = vec(_sf_totals(tr, reshape(x0, :, 1)))
    me = permutedims(Y) .- smoothed[:, obs_decl]
    piece, base = fill(NaN, T, n), fill(NaN, T, n)
    x = reshape(x0, :, 1)
    for t in 1:T
        x, _, failed = sf_step(res.path === nothing ? tr : res.path[t], x, reshape(shocks[t, :], :, 1), 1)
        any(failed) && break
        piece[t, :] = ys .+ vec(_sf_totals(tr, x))
        if tr isa NewsTransition
            base[t, :] = tr.h.order == 2 ? ys .+ x[1:n, 1] .+ x[n+1:2n, 1] : ys .+ x[1:n, 1]
        end
    end
    gap = map(1:n) do i
        d = [piece[t, i] - ys[i] - smoothed[t, i] for t in 1:T]
        d = filter(!isnan, d)
        isempty(d) ? NaN : sqrt(sum(abs2, d) / length(d))
    end
    EnKFSmootherResult(smoothed, shocks, updated, predicted, s0, ys, sd, ssd, me, res.binding_share, piece,
                       all(isnan, base) ? nothing : base, gap, res, res.trend)
end

"""
    enkf_smoother_result(est, theta) -> EnKFSmootherResult

The ensemble Rauch-Tung-Striebel smoother at `theta`: for an OccBin estimation with `obc_filter = enkf`, or a second-order
estimation with `filter_algorithm = enkf`.
"""
function enkf_smoother_result(est::Estimation, theta::AbstractVector)
    theta = Float64.(theta)
    res = if haskey(est.options, "nl")
        _sim_run_smooth_model(est, theta; store=true)
    else
        st = obc_settings(est)
        (st !== nothing && st.sim !== nothing && st.sim.filter == :enkf) ||
            throw(EstimationError(st !== nothing && st.sim !== nothing ?
                                  "obc_filter='particle' has no smoother: obc_filter_result(est).filtered holds the filtered means; for smoothed values use obc_filter='enkf'" :
                                  "enkf_smoother_result needs obc_filter='enkf' or filter_algorithm='enkf'"))
        try
            _sim_run(est, theta; store=true)
        catch e
            e isa _SimReject || rethrow()
            throw(EstimationError("the smoother cannot be run at theta: $(e.msg)"))
        end
    end
    _sim_smooth(res, est.obs_decl)
end

# the OccBin smoother's result (for `smooth`, dynare(), oo_) from the ensemble smoother; majority regime per period
function _sim_occbin_smoother(est::Estimation, theta::AbstractVector, m::Model)
    r = enkf_smoother_result(est, theta)
    share = r.binding_share
    regimes = share === nothing ? OccRegime[] :
              OccRegime[OccRegime([x > 0.5 ? ([1], [1]) : ([0], [1]) for x in view(share, t, :)]) for t in axes(share, 1)]
    OccbinSmootherResult(smoothed=r.smoothed, shocks=r.shocks, updated=r.updated, filtered=r.filtered, smoothed0=r.smoothed0,
                         regime_history=regimes, realtime_regime_history=OccRegime[], piecewise=r.piecewise, linear=r.linear,
                         ys=r.ys, endo_names=copy(m.endo_names), exo_names=copy(m.exo_names),
                         order_var=dr_ordering(m.lead_lag_incidence)[1])
end

# ------------------------------------------------------------------------------- smooth models at second order
"(transition, data in deviations, H, Sigma_e, steady state, path of the transitions, trend) of a model without constraints (filter_algorithm = enkf)."
function _sim_smooth_problem(est::Estimation, theta::AbstractVector, Q, H)
    m = est.model
    o = est.options
    ys, params = steady_state(m; params=model_params(est, theta))
    params = Vector{Float64}(params)
    ys = Vector{Float64}(ys)
    ext = o["nl_extensions"]::NLExtensions
    solve(Qt) = solve_decision_rule(m, 2; kos=get(o, "k_order_solver", false) == true, ys=ys, params=params, pruning=false, loglinear=false,
                                    qz_criterium=o["qz_criterium"], Sigma_e=Qt)
    dr = solve(Q)
    active(ext) && (o["nl_solved"] = (Vector{Float64}(theta), dr, Q, params))
    ov = Vector{Int}(dr["order_var"])
    sv = Vector{Int}(dr["state_var"])
    function rules(d)
        g2 = Vector{Float64}(vec(d["ghs2"]))
        g = similar(g2); g[ov] = g2
        (map(k -> _dr_rows(d[k], ov), ("ghx", "ghu", "ghxx", "ghxu", "ghuu"))..., g)
    end
    ghx, ghu, ghxx, ghxu, ghuu, ghs2 = rules(dr)
    all(A -> all(isfinite, A), (ghx, ghu, ghxx, ghxu, ghuu, ghs2)) || throw(_SimReject("the decision rule contains NaN or Inf"))
    _sim_stationary(ghx[sv, :]) || throw(_SimReject(_SIM_NO_UNIT_ROOT))
    P0 = isempty(sv) ? zeros(0, 0) : _obc_lyapunov(ghx[sv, :], ghu[sv, :] * Q * ghu[sv, :]')
    tr = SecondOrderTransition(ghx, ghu, ghxx, ghxu, ghuu, ghs2, sv, Matrix{Float64}(Q), 2 * length(ys) .+ est.obs_decl, (P0 .+ P0') ./ 2, 200, _sim_start(m, ys, params))
    path = nothing
    if ext.shocks !== nothing                              # heteroskedastic_filter: the transition and the root of Q_t of every period
        path = by_period(Q, ext.shocks) do Qt
            t = ext.permanent && Qt != Q ? SecondOrderTransition(rules(solve(Qt))..., sv, Qt, tr.obs_rows, tr.P0s, 200) : tr
            (t, _sf_sym_root(Qt))
        end
        path = Vector{Tuple{SecondOrderTransition,Matrix{Float64}}}(path)
    end
    trend = ext.trends ? permutedims(_trend(est, params, est.nobs)) : nothing
    tr, _nl_data(est, ext, params) .- ys[est.obs_decl], H, Q, ys, path, trend
end

function _sim_run_smooth_model(est::Estimation, theta::AbstractVector; store::Bool=false)
    Q, H = covariances(est, theta)
    s::EnKFSettings = est.options["enkf"]
    tr, Y, H, Q, ys, path, trend = try
        _sim_smooth_problem(est, theta, Q, H)
    catch e
        e isa SteadyStateError && throw(_SimReject("steady state: $(e.msg)"))
        e isa Union{KOrderError,BlanchardKahnError} && throw(_SimReject("solution: $(e.msg)"))
        rethrow()
    end
    draws = get!(() -> FilterDraws(s), est.options, "enkf_draws")
    res = try
        enkf_filter(tr, Y, H, Q, s; draws=draws, presample=Int(est.options["presample"]), store=store, path=path)
    catch e
        e isa EnKFError && throw(_SimReject("ensemble Kalman filter: $(e.msg)"))
        rethrow()
    end
    res.ys = ys
    res.trend = trend
    res
end

function _sim_nonlinear_likelihood(est::Estimation, theta::AbstractVector, with_lik)
    reject(info, pen, msg) = (est.last_info = msg; est.last_info_code = info; (Inf, info, pen, NaN, NaN, Float64[]))
    res = try
        _sim_run_smooth_model(est, theta)
    catch e
        e isa _SimReject && return reject(320, 0.1, e.msg)
        e isa DomainError && return reject(22, 0.1, "steady state or solution: $(sprint(showerror, e))")
        rethrow()
    end
    est.options["enkf_last"] = res
    LIK = res.LIK
    lnprior = logpdf(est.prior, theta)
    if isinf(lnprior) || isnan(lnprior)
        info = isnan(lnprior) ? 47 : 40
        est.last_info = "the prior density is zero, infinite or NaN (info $info)"
        est.last_info_code = info
        return Inf, info, 0.1, -LIK, lnprior, Float64[]
    end
    contrib = with_lik !== false ? res.lik[Int(est.options["presample"])+1:end] : Float64[]
    LIK - lnprior - _nl_endogenous_prior(est, theta), 0, 0.0, -LIK, lnprior, contrib
end
