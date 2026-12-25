# Skewed shocks in the workspace: `M_.Skew_e`, `M_.csn`, `set_shock_skew_value`, `get_shock_skew_by_name` and Dynare's functions of the closed skew
# normal distribution for MATLAB lines (numbers: src/skew_normal.jl).
#
# Ported from pydyn (pydyn/results_skew.py), which follows matlab/accessors/*_shock_skew*.m and matlab/distributions/closed_skew_normal/*.m of Dynare 7.2
# (Copyright (C) Dynare Team, GPL-3.0-or-later). See docs/SKEWED_SHOCKS.md.

# ------------------------------------------------------------------------------------------------- M_.csn
_csn_struct(c::CSN) = MStruct(["mu_e" => _col(c.mu), "Sigma_e" => copy(c.Sigma), "Gamma_e" => copy(c.Gamma), "nu_e" => _col(c.nu), "Delta_e" => copy(c.Delta)])
_csn_sq(x, n) = reshape(Matrix{Float64}(farr(x)), n, n)
"`M_.csn` as a CSN, or nothing."
function _csn_of(M)
    s = get(M, "csn", nothing)
    s isa MStruct && all(k -> haskey(s, k), ("mu_e", "Sigma_e", "Gamma_e", "nu_e", "Delta_e")) || return nothing
    mu = Float64.(vec(farr(s["mu_e"])))
    n = length(mu)
    CSN(mu, _csn_sq(s["Sigma_e"], n), _csn_sq(s["Gamma_e"], n), Float64.(vec(farr(s["nu_e"]))), _csn_sq(s["Delta_e"], n))
end
"`M_.csn = csn_update_specification(M_.Sigma_e, M_.Skew_e)` for the workspace's model."
function _update_csn!(ws)
    m = ws.model
    c = try
        csn_update_specification(m.Sigma_e, skew_table(m))
    catch e
        e isa CSNError || rethrow()
        throw(ModelError(e.msg, :dynare))
    end
    ws.M_["csn"] = _csn_struct(c)
    m.options["csn"] = c
    c
end
"The same on a struct `M` (set_all_parameters.m, set_parameters_locally.m)."
function _with_csn!(M::MStruct)
    S = Matrix{Float64}(farr(M["Sigma_e"]))
    K = haskey(M, "Skew_e") ? Matrix{Float64}(farr(M["Skew_e"])) : zeros(0, 4)
    M["csn"] = _csn_struct(_csn_guard(() -> csn_update_specification(S, _skew_matrix(K))))
    M
end
"`M_.Skew_e` as written by MATLAB code: four columns, or empty."
function _skew_matrix(v)
    A = Matrix{Float64}(farr(v))
    isempty(A) && return zeros(0, 4)
    size(A, 2) == 4 || throw(ModelError("M_.Skew_e must have four columns (three indices of shocks and a value)"))
    A
end

_csn_guard(f) = try
    f()
catch e
    e isa CSNError ? throw(MatlabError(e.msg)) : rethrow()
end

"The distribution of the shocks for calib_smoother at the calibration. Dynare takes `M_.csn` as an earlier command left it and stops without one (`skew-calib-smoother-stale`)."
function _calibrated_csn(m::Model, Q::Matrix{Float64}, replicate::Bool)
    c = try
        csn_update_specification(Q, skew_table(m))
    catch e
        e isa CSNError && replicate && haskey(m.options, "csn") || rethrow()
        nothing
    end
    haskey(m.options, "csn") || return c                       # not a run of a .mod file
    old = m.options["csn"]
    old !== nothing && c !== nothing && old == c && return c
    dynare_bug("skew-calib-smoother-stale", replicate) || return c
    old === nothing && throw(SmootherError("structure has no member 'csn'"))
    old
end

# ------------------------------------------------------------------------------------------------- accessors (matlab/accessors)
function _skew_shock_index(m::Model, name)
    haskey(m.ix, name) || merr("Shock name $name doesn't exist")
    m.ix[name]
end
bi!("get_shock_skew_by_name") do I, a, nout
    (length(a) in (1, 3) && all(x -> x isa AbstractString, a)) || merr("get_shock_skew_by_name must be called with (exoname) or (exoname1, exoname2, exoname3)")
    m = need_host(I, "get_shock_skew_by_name").model
    ix = sort!([_skew_shock_index(m, x) for x in (length(a) == 3 ? a : (a[1], a[1], a[1]))])
    A = skew_table(m)
    r = findfirst(r -> A[r, 1] == ix[1] && A[r, 2] == ix[2] && A[r, 3] == ix[3], axes(A, 1))
    Any[r === nothing ? 0.0 : A[r, 4]]
end
bi!("set_shock_skew_value") do I, a, nout
    (length(a) in (2, 4) && all(x -> x isa AbstractString, a[1:end-1])) ||
        merr("set_shock_skew_value must be called with (exoname, value) or (exoname1, exoname2, exoname3, value)")
    h = need_host(I, "set_shock_skew_value")
    h.readonly && _unsup("a steady-state file or helper function calls set_shock_skew_value")
    names = length(a) == 4 ? a[1:3] : [a[1], a[1], a[1]]
    ix = [_skew_shock_index(h.model, x) for x in names]
    set_skew_table!(h.model, with_skewness(skew_table(h.model), ix, scalar(a[end])))
    h.nwrites += 1
    ws = _pf_host_ws(h)
    ws isa DynareWorkspace && (ws.M_["Skew_e"] = copy(skew_table(h.model)); ws.state[:Skew_e] = copy(skew_table(h.model)))
    Any[]
end

# ------------------------------------------------------------------------------------------------- matlab/distributions
_csn_vec(x) = Float64.(vec(farr(x)))
_csn_mat(x) = Matrix{Float64}(farr(x))
"The arguments mu (unless `mu` is false), Sigma, Gamma, nu, Delta from position `k` on."
function _csn_params(a, k::Int, mu::Bool=true)
    out = Any[]
    mu && (push!(out, _csn_vec(a[k])); k += 1)
    S, nu, D = _csn_mat(a[k]), _csn_vec(a[k+2]), _csn_mat(a[k+3])
    push!(out, S, reshape(_csn_mat(a[k+1]), length(nu), size(S, 1)), nu, isempty(D) ? zeros(0, 0) : D)
end
_csn_rng(I) = _octave_rng(I)
_csn_replicate(I) = I.host !== nothing && _model_replicate_bugs(I.host.model)
_csn_nargs(a, lo, hi, name) = lo <= length(a) <= hi || merr("Invalid call to $name")

bi!("csn_update_specification") do I, a, nout
    _csn_nargs(a, 2, 2, "csn_update_specification")
    Any[_csn_struct(_csn_guard(() -> csn_update_specification(_csn_mat(a[1]), _skew_matrix(a[2]))))]
end
bi!("csn_mean") do I, a, nout
    _csn_nargs(a, 6, 6, "csn_mean")
    Any[ret(_col(_csn_guard(() -> csn_mean(_csn_params(a, 1)..., string(a[6]); rng=_csn_rng(I), replicate=_csn_replicate(I)))))]
end
bi!("csn_variance") do I, a, nout
    _csn_nargs(a, 5, 5, "csn_variance")
    Any[ret(_csn_guard(() -> csn_variance(_csn_params(a, 1, false)..., string(a[5]); rng=_csn_rng(I), replicate=_csn_replicate(I))))]
end
bi!("csn_quantile") do I, a, nout
    _csn_nargs(a, 6, 8, "csn_quantile")
    rest = [string(x) for x in a[7:end]]
    Any[ret(_col(_csn_guard(() -> csn_quantile(scalar(a[1]), _csn_params(a, 2)..., rest...; rng=_csn_rng(I), replicate=_csn_replicate(I)))))]
end
bi!("csn_prune_distribution") do I, a, nout
    _csn_nargs(a, 5, 5, "csn_prune_distribution")
    S, G, nu, D = csn_prune_distribution(_csn_params(a, 1, false)..., scalar(a[5]))
    Any[ret(S), ret(G), ret(_col(nu)), ret(D)][1:max(nout, 1)]
end
bi!("rand_multivariate_csn") do I, a, nout
    _csn_nargs(a, 6, 6, "rand_multivariate_csn")
    Any[ret(_csn_guard(() -> rand_multivariate_csn(Int(scalar(a[1])), _csn_params(a, 2)..., _csn_rng(I))))]
end
bi!("csn_statespace_linear_transform") do I, a, nout
    _csn_nargs(a, 6, 6, "csn_statespace_linear_transform")
    mu, S, G, nu, D = _csn_guard(() -> csn_statespace_linear_transform(_csn_mat(a[1]), _csn_params(a, 2)...))
    Any[ret(_col(mu)), ret(S), ret(G), ret(_col(nu)), ret(D)][1:max(nout, 1)]
end
bi!("gaussian_log_mvncdf_mendell_elston") do I, a, nout
    _csn_nargs(a, 2, 3, "gaussian_log_mvncdf_mendell_elston")
    cut = length(a) == 3 ? Tuple(_csn_vec(a[3])) : (6.0, 38.0)
    Any[_csn_guard(() -> csn_log_mvncdf_mendell_elston(_csn_vec(a[1]), _csn_mat(a[2]), cut))]
end

# ------------------------------------------------------------------------------------------------- estimation with kalman_algo = 5
"Whether the estimation has skewed shocks: calibrated coefficients or estimated ones."
_has_skewness(est::Estimation) = size(est.Skew_e0, 1) > 0 || !isempty(est.groups.sx)

"dynare_estimation_init.m's checks of skewed shocks for the options `opts` of an estimation (`raw`: the options as given)."
function _skewed_estimation_options!(m::Model, opts::Dict{String,Any}, raw::Dict{String,Any})
    algo = opts["kalman_algo"]
    entries = has_estimated_params(m) ? _estimated_entries(m)[1] : Any[]
    try
        algo == 5 && skewed_filter_options(opts)
        check_skewed_options(k -> k == "kalman_algo" ? algo : _unwrap1(get(opts, k, get(raw, k, nothing))), size(skew_table(m), 1) > 0, any(_is_skew, entries))
    catch e
        e isa SkewedFilterError ? throw(EstimationError(e.msg)) : rethrow()
    end
    what = Int(opts["order"]) > 1 ? "estimation at order > 1 (particle filters)" : _est_flag(get(opts, "dsge_var", nothing)) ? "dsge_var" :
           opts["conditional_likelihood"] ? "conditional_likelihood" : ""
    isempty(what) || (size(skew_table(m), 1) == 0 && !any(_is_skew, entries)) || _warn_skewness_ignored(m, what)
    algo == 5 || return nothing
    isempty(m.occbin_constraints) ||
        throw(EstimationError("the pruned skewed Kalman filter (kalman_algo = 5) is not available with OccBin (Dynare 7.2 runs the piecewise Kalman filter for normal shocks)"))
    opts["use_univariate_filters_if_singularity_is_detected"] = false
    opts["analytic_derivation"] && throw(EstimationError("analytic derivation is incompatible with pruned skewed Kalman filter"))
    opts["lik_init"] == 3 && throw(EstimationError("The model requires Diffuse filter, but you specified a different Kalman filter. You must set options_.kalman_algo to 0 (default), 3 or 4"))
    opts["estimate_initial_states_endogenous_prior"] && throw(EstimationError("estimated initial states with the pruned skewed Kalman filter (kalman_algo = 5) are not supported"))
    nothing
end

"The same checks for a command that reads options_ (the options of the smoother and the forecasts are not among an Estimation's)."
function _check_skewed_command(ws)
    m = ws.model
    entries = has_estimated_params(m) ? _estimated_entries(m)[1] : Any[]
    try
        check_skewed_options(k -> _optf(ws, k, nothing), size(skew_table(m), 1) > 0, any(_is_skew, entries))
    catch e
        e isa SkewedFilterError ? throw(EstimationError(e.msg)) : rethrow()
    end
end

"T, R in decision-rule order (every endogenous variable is a state) and the positions of the variables `obs` there."
function _skewed_state_space(m::Model, G::AbstractMatrix, H::AbstractMatrix, obs)
    ov = dr_ordering(m.lead_lag_incidence)[1]
    Matrix{Float64}(G[ov, ov]), Matrix{Float64}(H[ov, :]), Vector{Int}(invperm(ov)[obs]), Vector{Int}(ov)
end

"""
The likelihood of the pruned skewed Kalman filter (`kalman_algo = 5`; dsge_likelihood.m, kalman_filter_pruned_skewed.m), with missing observations too, and the
posterior kernel: the return value of `_dsge_likelihood_body`.
"""
function _skewed_dsge_likelihood(est::Estimation, theta::Vector{Float64}, G, Hs, Q::Matrix{Float64}, Hm::Matrix{Float64}, Y::Matrix{Float64}, ys, params, with_lik, reject)
    m, o = est.model, est.options
    rep, oct = _model_replicate_bugs(m), octave_exact()
    T, R, z, ov = _skewed_state_space(m, G, Hs, est.obs_decl)
    n = length(ov)
    csn = try
        csn_update_specification(Q, skewness_table(est, theta))
    catch e
        e isa CSNError ? throw(EstimationError(e.msg)) : rethrow()
    end
    QQ = oct ? omtimes(omtimes(R, Q), R; tb=true) : R * Q * R'
    a0 = isempty(_statements_of(m, "filter_initial_state")) ? nothing : _fis_state(m, est.state_var, ys, params, _est_flag(o["loglinear"]))
    a = zeros(n)
    if a0 !== nothing
        a[est.restrict_columns] = a0[est.state_var]              # set_Kalman_starting_values.m: positions in the restricted vector
        a != a0[ov] && !dynare_bug("skew-filter-initial-state", rep) && (a = a0[ov])
    end
    lyap(Tt, Rt, Qt) = lyapunov_solver(Tt, Rt, Qt, oct ? omtimes(omtimes(Rt, Qt), Rt; tb=true) : Rt * Qt * Rt'; db=o["lyapunov_db"], srs=o["lyapunov_srs"],
                                       doubling_tol=o["lyapunov_doubling_tol"], qz_criterium=o["qz_criterium"], lyapunov_complex_threshold=o["lyapunov_complex_threshold"], oct=oct,
                                       fp=o["lyapunov_fp"], fp_tol=o["lyapunov_fixed_point_tol"], fp_state=o["lyapunov_fp"] ? lyapunov_fp_state(m) : nothing)
    harvey, lik_init = o["Harvey_scale_factor"], o["lik_init"]
    P = if lik_init == 1
        lyap(T, R, Q)
    elseif lik_init == 2
        harvey == 0 ? Matrix{Float64}(QQ) : harvey * Matrix{Float64}(I, n, n)
    elseif lik_init == 4
        try
            _kalman_steady_state(T, R, Q, z, Hm)
        catch e
            e isa InterruptException && rethrow()
            println(e isa ErrorException ? e.msg : sprint(showerror, e))
            println("dsge_likelihood:: I am not able to solve the Riccati equation, so I switch to lik_init=1!")
            lik_init = 1
            lyap(T, R, Q)
        end
    else
        _lik_init5_pstar(T, R, Q, harvey, lyap; replicate_dynare_bugs=rep)
    end
    all(isfinite, P) || return reject(45, 0.1, "initial state covariance is not finite")
    pre = o["presample"]
    skewed = _has_skewness(est)
    local LIK::Float64, lik::Vector{Float64}
    if est.data_index !== nothing && (!skewed || dynare_bug("skew-missing-data", rep))
        # dsge_likelihood.m: with missing data missing_observations_kalman_filter runs whatever kalman_algo says, i.e. the Gaussian filter with the variances of the shocks
        a1 = oct ? vec(omtimes(T, a)) : T * a
        LIK, lik = kalman_filter(Y, a1, P, T, QQ, Hm, z; kalman_tol=o["kalman_tol"], riccati_tol=o["riccati_tol"], presample=pre, data_index=est.data_index,
                                 no_more_missing=est.no_more_missing, rescale=o["rescale_prediction_error_covariance"], zflag=true)
    else
        P1, predicted = first_skewed_prediction(lik_init, Matrix{Float64}(P), T, Matrix{Float64}(QQ), z, Hm, harvey, rep)
        predicted && (a = oct ? vec(omtimes(T, a)) : T * a)
        fo = skewed_filter_options(o)
        LIK, lik = skewed_kalman_filter(Y, Vector{Float64}(a), P1, T, R, z, csn, Hm; presample=pre, kalman_tol=o["kalman_tol"], predicted=predicted, replicate=rep,
                                        rescale=o["rescale_prediction_error_covariance"], rng=fo.mvnlogcdf == CSN_MVNCDF ? _skewed_run_stream(m) : nothing, fo...)
    end
    est.last_filter = "pruned skewed"
    isnan(LIK) && return reject(45, 0.1, "the likelihood is NaN (info 45)")
    isinf(LIK) && return reject(50, 0.1, "the forecast-error covariance is singular (info 50)")
    lnprior = logpdf(est.prior, theta)
    if isinf(lnprior) || isnan(lnprior)
        info = isnan(lnprior) ? 47 : 40
        est.last_info = "the prior density is zero, infinite or NaN (info $info)"
        est.last_info_code = info
        return Inf, info, 0.1, -LIK, lnprior, Float64[]
    end
    contrib = with_lik === false ? Float64[] : lik[pre+1:end]
    mom = 0.0
    if o["endogenous_prior"]
        o["lik_init"] == 1 || throw(EstimationError("Endogenous prior not supported with non-stationary models"))
        mom = endogenous_log_prior(Y[:, est.no_more_missing:end], P, z, Hm)
    end
    _minus_prior_restrictions(est, theta, LIK - lnprior - mom), 0, 0.0, -LIK, lnprior, contrib
end
"The run's random stream for mvncdf in the likelihood (a run of a .mod file with Octave's streams), or nothing: then every likelihood starts a new one."
_skewed_run_stream(m::Model) = (r = dynare_rng(m); r isa OctaveRNG ? r : nothing)

# ------------------------------------------------------------------------------------------------- the smoother with kalman_algo = 5
"dynare_estimation_init.m's checks of skewed shocks against the smoother's options."
function _check_skewed_smoother(m::Model, opts)
    entries = has_estimated_params(m) ? _estimated_entries(m)[1] : Any[]
    try
        check_skewed_options(k -> _unwrap_nonempty(get(opts, k, nothing)), size(skew_table(m), 1) > 0, any(_is_skew, entries))
    catch e
        e isa SkewedFilterError ? throw(SmootherError(e.msg)) : rethrow()
    end
end
_unwrap_nonempty(v) = v isa AbstractArray && length(v) == 1 ? v[1] : v

"""
DsgeSmoother.m with `kalman_algo = 5`: the pruned skewed smoother in decision-rule order, mapped back to declaration order. Dynare computes neither updated
variables (NaN) nor forecasts.
"""
function _smooth_skewed(m::Model, opts, est, theta, sol, G, Hs, Q::Matrix{Float64}, Hme::Matrix{Float64}, Yd::Matrix{Float64}, mf, params, loglinear, lik_init::Int, qz)
    rep, oct = opts["replicate_dynare_bugs"], octave_exact()
    T, R, z, ov = _skewed_state_space(m, G, Hs, mf)
    n, smpl = length(ov), size(Yd, 2)
    lct = Float64(solver_option(m, "lyapunov_complex_threshold", 1e-15))
    mul3(A, B) = oct ? omtimes(omtimes(A, B), A; tb=true) : A * B * A'
    lyap(Tt, Rt, Qt) = lyapunov_solver(Tt, Rt, Qt, mul3(Rt, Qt); db=opts["lyapunov_db"], srs=opts["lyapunov_srs"], doubling_tol=opts["lyapunov_doubling_tol"], qz_criterium=qz,
                                       fp=opts["lyapunov_fp"], fp_tol=opts["lyapunov_fixed_point_tol"], fp_state=opts["lyapunov_fp"] ? lyapunov_fp_state(m) : nothing,
                                       lyapunov_complex_threshold=lct, oct=oct)
    harvey = opts["Harvey_scale_factor"]
    r = try
        csn = theta === nothing ? _calibrated_csn(m, Q, rep) : csn_update_specification(Q, skewness_table(est, theta))
        QQ = Matrix{Float64}(mul3(R, Q))
        P = lik_init == 1 ? lyap(T, R, Q) : lik_init == 2 ? harvey * Matrix{Float64}(I, n, n) : lik_init == 4 ? _kalman_steady_state(T, R, Q, z, Hme) :
            _lik_init5_pstar(T, R, Q, harvey, lyap; smoother=true)
        a = _initial_state(m, sol, params, loglinear)
        a = a === nothing ? zeros(n) : Vector{Float64}(a[ov])
        fo = skewed_filter_options(opts)
        P, predicted = first_skewed_prediction(lik_init, Matrix{Float64}(P), T, QQ, z, Hme, harvey, rep; smoother=true)
        skewed_kalman_smoother(Yd, a, P, T, R, z, csn, Hme; kalman_tol=opts["kalman_tol"], prune_tol=fo.prune_tol, mvnlogcdf=fo.mvnlogcdf,
                               rng=fo.mvnlogcdf == CSN_MVNCDF ? _skewed_run_stream(m) : nothing, replicate=rep, Q=predicted ? Q : nothing)
    catch e
        e isa Union{CSNError,SkewedFilterError,EstimationError} ? throw(SmootherError(e.msg)) : rethrow()
    end
    alphahat, _, etahat, alphahat0 = r
    inv = invperm(ov)
    (alphahat=alphahat[inv, :], etahat=etahat, alphahat0=alphahat0[inv], updated=fill(NaN, n, smpl), aK=fill(NaN, 1, n, smpl + 1), P=nothing, PK=nothing, V=nothing, V0=nothing,
     d=0, decomp=nothing)
end
