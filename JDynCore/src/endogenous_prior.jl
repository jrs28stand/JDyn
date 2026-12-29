# Endogenous prior of Christiano, Trabandt and Walentin (2011), Dynare's `endogenous_prior` option: matlab/estimation/endogenous_prior.m of Dynare 7.2
# (Copyright (C) 2011-2025 Dynare Team, GPL-3.0-or-later) and what the ports add to it, a Julia port of pydyn/endogenous_prior.py.
#
# The log density of the sample variances of the observed variables, given the variances the model implies at theta, with a Newey-West estimate (two lags,
# Bartlett weights) of the covariance matrix of the sample variances. It is added to the log posterior kernel (dsge_likelihood.m).
#
# Dynare uses the periods after the last missing observation only, and stationary models only. The settings (docs/NONLINEAR_FILTERS.md, "endogenous_prior"),
# keywords of `Estimation` or lines `options_.<name> = ...;` of a .mod file:
#   endogenous_prior_observations   `all` (default): every observation, each series over the periods in which it is observed; `after_last_gap`: Dynare's way
#                                   (default in Octave mode and with replicate_dynare_bugs)
#   endogenous_prior_finite_sample  the model's variance is replaced by the expected variance of a sample with these observed periods around its own mean
#                                   (src/pruned_moments.jl); random walks are then allowed
#   endogenous_prior_lags           number of lags of the Newey-West estimate (default 2), or `andrews`: the rule of Andrews (1991)

const ENDOGENOUS_PRIOR_SETTINGS = ("endogenous_prior_observations", "endogenous_prior_finite_sample", "endogenous_prior_lags")
"Below this ratio of the expected sample variance to the model's variance the finite-sample option is recommended."
const _EP_ADVICE_BELOW = 0.7
"Observations that a series needs (Dynare asks for the same number of complete periods)."
const _EP_MIN_OBSERVATIONS = 10

"Dynare's stop in initial_estimation_checks.m where log(det(Shat)) is complex."
_ep_complex(det) = EstimationError("The initial value of the likelihood is complex (endogenous_prior.m: the covariance matrix of the sample variances is not " *
                                   "positive definite, det(Shat) = $(round(det; sigdigits=6)))")

# ------------------------------------------------------------------------------------------------ endogenous_prior.m
"The sum of `h_t h_{t-k}'` over t = k+1..T for the rows of `h` (T x n), each term times `w`."
function _ep_lagged(h::Matrix{Float64}, k::Int, w::Float64)
    T, n = size(h)
    C = zeros(n, n)
    for j in 1:n, i in 1:n
        s = 0.0
        @inbounds for t in k+1:T; s += (w * h[t, i]) * h[t-k, j]; end                    # in Dynare's order
        C[i, j] = s
    end
    C
end
"`(Fhat, h, Shat)` for complete data `Y` (T x n): the statements of endogenous_prior.m (for `lags = 2`)."
function _ep_moments(Y::Matrix{Float64}, lags::Int=2)
    T, n = size(Y)
    d = Y .- [_ssum(view(Y, :, j)) / T for j in 1:n]'
    F = octave_exact() ? diag(omtimes(d, d; ta=true, same=true)) ./ T : vec(sum(abs2, d; dims=1)) ./ T
    h = d .* d .- F'
    S = _ep_lagged(h, 0, 1 / T)
    for k in 1:lags
        C = _ep_lagged(h, k, 1 / (T - k))
        S = S .+ (1 - k / (lags + 1)) .* (C .+ C')
    end
    F, h, S
end
function _ep_log_density(T::Int, d::Vector{Float64}, S::Matrix{Float64})
    n = length(d)
    D = det(S)
    logdet_ = D > 0 && isfinite(D) ? log(D) : D < 0 ? NaN : (l = logabsdet(S); l[2] < 0 ? NaN : l[1])
    0.5 * n * log(T / (2pi)) - 0.5 * logdet_ - 0.5 * T * dot(d, S \ d)
end
"The m-file with Octave's operators, bit for bit; `nothing` where the determinant is negative and `stop` is false."
function _ep_octave(Y::Matrix{Float64}, Ftheta::Vector{Float64}, stop::Bool)
    T, n = size(Y)
    F, _, S = _ep_moments(Y)
    D = n == 1 ? S[1, 1] : all(isfinite, S) ? Float64(octave_inv_det_rcond(S, false)[2]) : NaN
    D < 0 && (stop ? throw(_ep_complex(D)) : return nothing)
    d = reshape(F .- Ftheta, :, 1)
    q = omtimes(omrdivide(Matrix((0.5 * T .* d)'), S), d)[1]
    0.5 * n * _glog(T / (2pi)) - 0.5 * (D == 0 ? -Inf : isnan(D) ? NaN : _glog(D)) - q
end

"""
    endogenous_log_prior(Y, Pstar, mf, H) -> Float64

`endogenous_prior.m`: log density of the sample variances of the observed variables (`Y`, n x T, complete) given the variances the model implies (`Pstar`, the state
covariance; `mf` the observed positions; `H` the measurement-error covariance), with a Newey-West estimate (two lags, Bartlett weights) of the covariance of the estimates.
"""
function endogenous_log_prior(Y::AbstractMatrix, Pstar::AbstractMatrix, mf, H::AbstractMatrix)
    Yt, Ftheta = Matrix{Float64}(Y'), Vector{Float64}(diag(Pstar[mf, mf] + H))
    octave_exact() && return _ep_octave(Yt, Ftheta, true)::Float64
    F, _, S = _ep_moments(Yt)
    _ep_log_density(size(Yt, 1), F .- Ftheta, S)
end

# ------------------------------------------------------------------------------------------------ settings
function _ep_flag(x)
    x === nothing && return false
    s = lowercase(strip(string(x), ['\'', '"', ' ']))
    s in ("1", "1.0", "true", "on", "yes") && return true
    s in ("0", "0.0", "false", "off", "no") && return false
    throw(EstimationError("endogenous_prior_finite_sample must be true or false (got $(repr(x)))"))
end
"""
The three settings, checked. `given`: their values (`nothing`: not given); `keyword`: whether they are keywords of `Estimation`, not lines; `on`: whether `endogenous_prior`
is.
"""
function _ep_settings(given::Dict{String,Any}, keyword, on::Bool, replicate::Bool, warn)
    v = Any[(x = get(given, k, nothing); x isa AbstractArray && length(x) == 1 ? first(x) : x) for k in ENDOGENOUS_PRIOR_SETTINGS]
    named = [k for (k, x) in zip(ENDOGENOUS_PRIOR_SETTINGS, v) if x !== nothing]
    if !isempty(named) && !on
        any(keyword, named) && throw(EstimationError("$(named[1]) needs the option endogenous_prior"))
        warn("$(join(named, ", ")): no effect in an estimation without the option endogenous_prior")
    end
    obs, lags = nothing, 2
    if v[1] !== nothing
        obs = lowercase(strip(string(v[1]), ['\'', '"', ' ']))
        obs in ("all", "after_last_gap") || throw(EstimationError("endogenous_prior_observations must be 'all' or 'after_last_gap' (got '$obs')"))
    end
    fs = _ep_flag(v[2])
    if v[3] !== nothing
        if v[3] isa AbstractString && lowercase(strip(v[3], ['\'', '"', ' '])) == "andrews"
            lags = -1
        else
            x = v[3] isa Real ? Float64(v[3]) : v[3] isa AbstractString ? something(tryparse(Float64, v[3]), NaN) : NaN
            x >= 0 && isinteger(x) || throw(EstimationError("endogenous_prior_lags must be a whole number of at least 0, or 'andrews' (got $(repr(v[3])))"))
            lags = Int(x)
        end
    end
    if replicate && on
        wrong = String[]
        obs == "all" && push!(wrong, "endogenous_prior_observations = 'all'")
        fs && push!(wrong, "endogenous_prior_finite_sample")
        lags == 2 || push!(wrong, "endogenous_prior_lags = $(lags < 0 ? "andrews" : lags)")
        isempty(wrong) || throw(EstimationError("$(join(wrong, ", ")): Dynare 7.2 does not have this (leave replicate_dynare_bugs or the setting out)"))
    end
    (all=(obs === nothing ? !(replicate || octave_exact()) : obs == "all"), finite_sample=fs, lags=lags)
end

"""
The lag length of Andrews (1991) for Bartlett weights with an AR(1) for each series of `h` (periods x series, zero where not `seen`): `1.1447 (a T)^(1/3)`, `a` the average
over the series of `4 r^2/(1 - r^2)^2`. `r` is at most 0.97; at most a third of the periods. A series observed every `d` periods gives `r` from its pairs `d` periods apart.
"""
function _andrews_lags(h::Matrix{Float64}, seen::AbstractMatrix{Bool})
    T, n = size(h)
    a = 0.0
    for i in 1:n
        r, m = 0.0, count(view(seen, :, i))
        for d in 1:T-1
            pairs = count(t -> seen[t, i] && seen[t-d, i], d+1:T)
            2 * pairs >= m - d || continue
            c = pairs == 0 ? 0.0 : (dot(view(h, d+1:T, i), view(h, 1:T-d, i)) / pairs) / (sum(abs2, view(h, :, i)) / m)
            r = min(max(c, 0.0), 0.97^d)^(1 / d)
            break
        end
        a += 4 * r^2 / (1 - r^2)^2
    end
    floor(Int, min(1.1447 * (a / n * T)^(1 / 3), T ÷ 3))
end

# ------------------------------------------------------------------------------------------------ the data
"The endogenous prior of one estimation: its settings and the periods of the data it uses. `warn(text, key)` gives a note, once per run."
mutable struct EndogenousPrior
    names::Vector{String}
    replicate::Bool
    all::Bool
    finite_sample::Bool
    lags::Int                              # -1: andrews
    first::Int                             # the periods used
    last::Int
    seen::BitMatrix                        # (periods used, series)
    n::Vector{Int}                         # observations of each series
    complete::Bool
    counts::Matrix{Float64}                # pair_counts, made when first used
    advised::Bool
    warn::Function
end
function EndogenousPrior(s::NamedTuple, data::AbstractMatrix, names, replicate::Bool, warn)
    seen = .!isnan.(data)
    nobs = size(seen, 1)
    rows = findall(t -> !all(view(seen, t, :)), 1:nobs)
    gaps = !isempty(rows)
    after = gaps ? rows[end] : 0                                                         # periods up to the last missing observation
    dynare_stops = gaps && after + 1 >= nobs - 10                                        # dynare_estimation_init.m
    first_, last_ = after + 1, nobs
    if !s.all
        dynare_stops && throw(EstimationError("The endogenous_prior-option does not support your missing data. (There are too many missing observations: it needs a " *
            "consistent sample of at least 10 full observations at the end)" * (replicate ? "" : ". endogenous_prior_observations = 'all' uses the observations there are")))
        if !replicate && after > nobs / 4
            last_gap(i) = something(findlast(!, view(seen, :, i)), 0)
            late = ["$(names[i]) (missing in period $(last_gap(i)))" for i in eachindex(names) if last_gap(i) > nobs / 4]
            warn("endogenous_prior: only the $(nobs - after) periods after the last missing observation are used, of $nobs (Dynare's way). " *
                 "The reason: $(join(late, ", ")). endogenous_prior_observations = 'all' uses every observation.", "data")
        end
    elseif gaps
        some = findall(t -> any(view(seen, t, :)), 1:nobs)
        first_, last_ = isempty(some) ? (1, 0) : (some[1], some[end])
    end
    seen = seen[first_:last_, :]
    n = vec(sum(seen; dims=1))
    complete = all(seen)
    T = last_ - first_ + 1
    few = ["$(v) ($k)" for (v, k) in zip(names, n) if k < _EP_MIN_OBSERVATIONS && gaps]
    isempty(few) || throw(EstimationError("endogenous_prior needs at least $_EP_MIN_OBSERVATIONS observations of every series: $(join(few, ", "))"))
    s.lags >= max(T, 3) && throw(EstimationError("endogenous_prior_lags = $(s.lags): must be below the number of periods ($T)"))
    if s.all && !(complete && first_ == after + 1 && last_ == nobs)
        uses = complete ? "all $T periods" : join(("$v $k" for (v, k) in zip(names, n)), ", ")
        text = "endogenous_prior with missing observations: the sample variances use every observation ($uses). Dynare 7.2 " *
               (dynare_stops ? "would stop with these data." : "would use only the $(nobs - after) periods after the last missing observation. " *
                "For Dynare's way: endogenous_prior_observations = 'after_last_gap'.")
        if s.lags > 0
            alone(i) = !any(k -> any(t -> seen[t, i] && seen[t-k, i], k+1:T), 1:s.lags)
            sparse = [names[i] for i in eachindex(names) if alone(i)]
            isempty(sparse) || (text *= " $(join(sparse, ", ")): no two observations within $(s.lags) periods, so that endogenous_prior_lags = $(s.lags) " *
                                        "sees no autocorrelation of this series.")
        end
        warn(text, "data")
    end
    EndogenousPrior(collect(String, names), replicate, s.all, s.finite_sample, s.lags, first_, last_, seen, n, complete, zeros(0, 0), s.finite_sample || replicate, warn)
end

"`1/T sum_t h_t h_t' + ...` with Bartlett weights; `T - k` in place of `T` in the term of lag `k` with `dynare_divisors`."
function _ep_newey_west(h::Matrix{Float64}, q::Int, dynare_divisors::Bool)
    T = size(h, 1)
    S = _ep_lagged(h, 0, 1 / T)
    for k in 1:min(q, T - 1)
        C = _ep_lagged(h, k, 1 / (dynare_divisors ? T - k : T))
        S = S .+ (1 - k / (q + 1)) .* (C .+ C')
    end
    S
end
"Whether the correlation matrix of `S` is positive definite (smallest eigenvalue above 1e-14)."
function _ep_positive_definite(S::Matrix{Float64})
    d = diag(S)
    all(isfinite, S) && all(>(0), d) || return false
    s = sqrt.(d)
    eigmin(Symmetric(S ./ s ./ s')) > 1e-14
end

"""
`(T, Fhat, Shat)` for the data `Y` (series x periods, the whole sample). `Shat / T` is the covariance matrix of the sample variances `Fhat`: with `h` zero where a series is
missing, `sum_l w_l T/(T-l) sum_t h_it h_j,t-l / (n_i n_j)`; without gaps that is Dynare's formula.
"""
function sample_moments(e::EndogenousPrior, Y::AbstractMatrix)
    y = Matrix{Float64}(Y[:, e.first:e.last]')
    T = size(y, 1)
    scale = (T ./ e.n) .* (T ./ e.n)'
    if e.complete
        q = e.lags
        F, h, S = _ep_moments(y, max(q, 0))
        q < 0 && (q = _andrews_lags(h, e.seen); S = _ep_moments(y, q)[3])
    else
        for i in eachindex(y); e.seen[i] || (y[i] = 0.0); end
        d = y .- sum(y; dims=1) ./ e.n'
        d[.!e.seen] .= 0.0
        F = vec(sum(abs2, d; dims=1)) ./ e.n
        h = d .* d .- F'
        h[.!e.seen] .= 0.0
        q = e.lags < 0 ? _andrews_lags(h, e.seen) : e.lags
        S = _ep_newey_west(h, q, true) .* scale
    end
    if !e.replicate && !_ep_positive_definite(S)
        S = _ep_newey_west(h, q, false) .* scale
        _ep_positive_definite(S) ||
            throw(EstimationError("endogenous_prior: the covariance matrix of the sample variances is singular. A series is constant, two series are the same up to scale, " *
                                  "or there are too few observations for so many series"))
        e.warn("endogenous_prior: the covariance matrix of the sample variances is not positive definite with Dynare's divisors (periods minus lags). The divisor of " *
               "all terms is now the number of periods: that matrix is always positive semidefinite, and its lag terms are slightly smaller. Dynare 7.2 would go on " *
               "with the first matrix, or stop with a complex likelihood.", "divisors")
    end
    T, F, S
end

# ------------------------------------------------------------------------------------------------ the model
"The expected sample variances given `model` (with `_increments`; src/pruned_moments.jl)."
function expected_variances(e::EndogenousPrior, model, noise::Vector{Float64})
    size(e.counts, 1) == 0 && (e.counts = pair_counts(e.seen))
    expected_sample_variance(model, e.counts, e.n, noise)
end

"""
The term of the log posterior for the data `Y` (series x periods): `variances()` gives the model's covariance matrix of the series, `model()` the object for
`expected_variances`, `H` the covariance matrix of the measurement errors.
"""
function endogenous_log_density(e::EndogenousPrior, Y::AbstractMatrix, variances, model, H::AbstractMatrix)::Float64
    noise = Vector{Float64}(diag(H))
    if e.finite_sample
        F0 = try
            expected_variances(e, model(), noise)
        catch x
            x isa MomentsNotDefined || rethrow()
            throw(EstimationError("endogenous_prior_finite_sample: the expected sample variance is not defined: $(x.msg)"))
        end
    else
        V = variances()::Matrix{Float64}
        F0 = Vector{Float64}(diag(V + H))
        if octave_exact() && e.complete && e.lags == 2 && !e.all
            v = _ep_octave(Matrix{Float64}(Y[:, e.first:e.last]'), F0, e.replicate)
            v === nothing || (_ep_advise(e, V, model, noise); return v)                  # (not positive definite: as in the default mode, with the note)
        end
        _ep_advise(e, V, model, noise)
    end
    T, F, S = sample_moments(e, Y)
    v = _ep_log_density(T, F .- F0, S)
    e.replicate && isnan(v) && det(S) < 0 && throw(_ep_complex(det(S)))
    v
end
"Once: the option endogenous_prior_finite_sample where the sample variance is expected far below the model's."
function _ep_advise(e::EndogenousPrior, V::Matrix{Float64}, model, noise::Vector{Float64})
    e.advised && return
    e.advised = true
    ratio = try
        expected_variances(e, model(), noise) ./ (diag(V) .+ noise)
    catch x
        x isa Union{MomentsNotDefined,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,ArgumentError,DimensionMismatch} || rethrow()
        return
    end
    low = ["$v $(round(r; digits=2))" for (v, r) in zip(e.names, ratio) if r < _EP_ADVICE_BELOW]
    isempty(low) || e.warn("endogenous_prior: at the first parameter values the expected variance of a sample of this length is far below the variance of the model, which is " *
        "the target (ratio: $(join(low, ", "))). These series are persistent. endogenous_prior_finite_sample = true makes the expected sample variance the target.", "advice")
    nothing
end

# ------------------------------------------------------------------------------------------------ in the estimation
"`warn` of the endogenous prior: one note of each kind (`key`) per run."
_ep_warner(m::Model) = (text, key="") -> begin
    id = "endogenous_prior: " * (isempty(key) ? text : key)
    id in m.warned && return
    push!(m.warned, id)
    @warn text
    nothing
end

"Reads the settings into `opts` (called while the options are read; `keyword`: the names given as keywords of `Estimation`)."
function _read_endogenous_prior!(opts::Dict{String,Any}, m::Model, keyword)
    given = Dict{String,Any}(k => pop!(opts, k) for k in ENDOGENOUS_PRIOR_SETTINGS if haskey(opts, k))
    opts["endogenous_prior_settings"] = _ep_settings(given, keyword, opts["endogenous_prior"], _model_replicate_bugs(m), _ep_warner(m))
    nothing
end

"The `EndogenousPrior` of the data of `est` (`nothing`: the option is off, or ignored as Dynare does with its bugs asked for)."
_endo_prior(est::Estimation) = get(est.options, "endogenous_prior_data", nothing)::Union{Nothing,EndogenousPrior}

"Says that Dynare's `mfile` ignores `endogenous_prior`; true where JDyn does as well (replicate_dynare_bugs)."
function _dynare_ignores_endogenous_prior(est::Estimation, mfile::AbstractString)
    rep = _model_replicate_bugs(est.model)
    warn_once(est.model, "endogenous_prior: Dynare 7.2 ignores this option without a message here ($mfile). " *
                         (rep ? "It is ignored here too (replicate_dynare_bugs)." : "JDyn adds the prior to the posterior."))
    rep
end

function _setup_endogenous_prior!(est::Estimation)
    o, m = est.options, est.model
    o["endogenous_prior_data"] = nothing
    _est_flag(get(o, "endogenous_prior", false)) && haskey(o, "endogenous_prior_settings") || return
    rep = _model_replicate_bugs(m)
    dsge_var_active(est) && _dynare_ignores_endogenous_prior(est, "dsge_var_likelihood.m") && return
    _est_flag(get(o, "conditional_likelihood", false)) && rep &&
        throw(EstimationError("endogenous_prior with conditional_likelihood: Dynare 7.2 stops with an error (dsge_conditional_likelihood_1.m calls endogenous_prior.m " *
                              "without the information on the data)"))
    o["endogenous_prior_data"] = EndogenousPrior(o["endogenous_prior_settings"], est.data, est.varobs, rep, _ep_warner(m))
    nothing
end

"""
`lnpriormom` of a linear state space `s_t = T s_{t-1} + R e_t`, observed at the positions `z`: `Y` the data (series x periods) without constant and trend. `P`: the covariance
matrix of the state when it is known.
"""
function _linear_endogenous_prior(est::Estimation, T, R, Q, z, H, Y; P=nothing)
    e = _endo_prior(est)
    e === nothing && return 0.0
    o = est.options
    o["lik_init"] == 1 || e.finite_sample ||
        throw(EstimationError("Endogenous prior not supported with non-stationary models" * (e.replicate ? "" : " (endogenous_prior_finite_sample = true allows them)")))
    o["lyapunov_fp"] && throw(EstimationError("lyapunov=fixed_point with endogenous_prior is not supported: Dynare reuses the Pstar of the likelihood evaluation, and a second fixed-point solve would change its warm start"))
    variances() = P !== nothing ? Matrix{Float64}(P[z, z]) :
        Matrix{Float64}((octave_exact() ?
            lyapunov_solver(T, R, Q, omtimes(omtimes(R, Q), R; tb=true); db=o["lyapunov_db"], srs=o["lyapunov_srs"], doubling_tol=o["lyapunov_doubling_tol"],
                            qz_criterium=o["qz_criterium"], lyapunov_complex_threshold=o["lyapunov_complex_threshold"], oct=true) :
            lyapunov_symm(T, R * Q * R'; qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])[1])[z, z])
    model() = _PMLinear(Matrix{Float64}(T), Matrix{Float64}(R), Matrix{Float64}(Q), Matrix{Float64}(I, size(T, 1), size(T, 1))[z, :], est.varobs)
    endogenous_log_density(e, Y, variances, model, H)
end
"The same at `theta`, from the linear solution (DSGE-VAR, OccBin: the variances are those of the model without the constraint)."
function _linear_endogenous_prior(est::Estimation, theta::AbstractVector)
    _endo_prior(est) === nothing && return 0.0
    th = Vector{Float64}(theta)
    ys, G, Hs, params = solve(est, th)
    Q, H = covariances(est, th)
    trend = _trend(est, params, est.nobs)
    Y = permutedims(est.data) .- (trend === nothing ? ys[est.obs_decl] : ys[est.obs_decl] .+ trend)
    r = est.restrict
    _linear_endogenous_prior(est, G[r, r], Hs[r, :], Q, est.mf, H, Y)
end
