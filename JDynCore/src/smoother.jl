# Kalman filter and smoother of a calibrated or estimated first-order model: Dynare's `calib_smoother`, the smoother
# `estimation` runs at the posterior mode (`smoother` option) and `evaluate_smoother`'s parameter sets (port of
# pydyn/smoother.py). Derived from Dynare 7.2's matlab/kalman/{DsgeSmoother, evaluate_smoother, store_smoother_results,
# missing_DiffuseKalmanSmootherH1_Z, missing_DiffuseKalmanSmootherH3_Z}.m (GPL-3.0-or-later, Dynare Team).
#
#     m = JDyn.load("model.mod")                    # varobs, calib_smoother(datafile=...) in the file
#     res = smooth(m)                               # what calib_smoother does; options from the file, keywords override
#     res.SmoothedVariables["y"], res.SmoothedShocks["e"], res.UpdatedVariables, res.FilteredVariables
#     est = Estimation(m); smooth(m; estimation=est, theta=mode.x)           # at an estimated parameter vector
#     smooth(m; estimation=est, parameter_set="posterior_mode", mode=mode)  # evaluate_smoother's parameter sets
#
# The state vector holds every endogenous variable in declaration order (Dynare's default, `smoother_redux` off).
# State space (deviations from the steady state, or from its log with `loglinear`):
#     a_{t+1} = T a_t + R eps_{t+1},  y_t = Z a_t + eta_t
# Conventions are Dynare's: variables come back as deviation plus steady state (log steady state under `loglinear`);
# observed variables under `prefilter` get the data mean instead and the trend of an `observation_trends` block;
# `FilteredVariables[v][t]` is the forecast of period t+1 made in period t (Dynare's aK(1,:,2:end)).
#
# Defects of Dynare 7.2 (docs/GAPS.md of pydyn): the multivariate diffuse smoother (kalman_algo=3) drops terms of the
# backward recursion in a diffuse period without observations or with F_inf = 0; the univariate diffuse smoother's
# State_uncertainty is wrong in that situation too; `filter_initial_state` centres the period-0 state on T a. These are
# corrected by default; `replicate_dynare_bugs=true` reproduces Dynare's numbers.

struct SmootherError <: Exception
    msg::String
end
Base.showerror(io::IO, e::SmootherError) = print(io, "SmootherError: ", e.msg)

# ====================================================================== options
const _SM_DEFAULTS = Dict{String,Any}("datafile" => nothing, "xls_sheet" => nothing, "xls_range" => nothing, "first_date" => nothing, "first_period" => nothing, "first_obs" => 1, "nobs" => nothing, "prefilter" => 0,
    "loglinear" => false, "logdata" => false, "presample" => 0, "diffuse_filter" => false, "lik_init" => 1,
    "kalman_algo" => 0, "kalman_tol" => 1e-10, "diffuse_kalman_tol" => 1e-6, "qz_criterium" => nothing,
    "filtered_vars" => false, "filter_step_ahead" => nothing, "filter_covariance" => false,
    "smoothed_state_uncertainty" => false, "filter_decomposition" => false, "parameter_set" => "calibration", "varobs" => nothing,
    "replicate_dynare_bugs" => false, "Harvey_scale_factor" => 10.0, "lyapunov_db" => false, "lyapunov_srs" => false, "lyapunov_doubling_tol" => 1e-16, "lyapunov_fp" => false, "lyapunov_fixed_point_tol" => 1e-10,
    "use_univariate_smoother_if_singularity_is_detected" => false, "noprint" => false, "heteroskedastic_filter" => false, "smoother_redux" => false,
    "skewed_kalman.prune_tol" => 0.01, "skewed_kalman.mvnlogcdf" => CSN_MENDELL, "skewed_kalman.rank_deficiency_transform" => false)
"Set by `_smoother_multivariate` when it stops because F is singular in a stationary period (Dynare's error flag 422)."
const _SINGULAR_F = fill(false, 64)                       # one a thread (posterior draws can be smoothed in several)
_singular_f!(v::Bool) = (_SINGULAR_F[mod1(Threads.threadid(), 64)] = v)
_singular_f() = _SINGULAR_F[mod1(Threads.threadid(), 64)]
const PARAMETER_SETS = ("calibration", "posterior_mode", "posterior_mean", "posterior_median", "mle_mode", "prior_mode", "prior_mean")
# options of the estimation statement that concern the optimiser, the sampler or its output, not the smoother
const _ESTIMATION_ONLY = Set(["estimate_initial_states_endogenous_prior", "directory", "record", "prior", "status",   # mh_initialize_from_previous_mcmc.*
    "mode_compute", "mode_file", "mode_check", "mode_check.status", "mh_replic", "mh_nblck", "mh_nblocks",
    "mh_jscale", "mh_drop", "mh_init_scale", "mh_init_scale_factor", "mh_tune_jscale", "optim", "cova_compute", "posterior_sampling_method",
    "bayesian_irf", "moments_varendo", "irf", "forecast", "conf_sig", "mh_conf_sig", "load_mh_file", "prior_trunc", "smoother", "order",
    "posterior_sampler_options", "additional_optimizer_steps", "nobs_vec", "lyapunov", "sub_draws", "mh_recover", "mcmc_jumping_covariance",
    "use_univariate_filters_if_singularity_is_detected", "rescale_prediction_error_covariance", "riccati_tol", "gstep",
    "lyapunov_complex_threshold", "use_univariate_smoother_if_singularity_is_detected", "dsge_var", "dsge_varlag", "endogenous_prior",
    "endogenous_prior_observations", "endogenous_prior_finite_sample", "endogenous_prior_lags",
    "mh_tune_guess", "load_results_after_load_mh", "geweke.geweke_interval", "geweke.taper_steps", "rafterylewis.indicator",
    "rafterylewis.qrs", "brooksgelman.plotrows", "no_init_estimation_check_first_obs", "MCMC_jumping_covariance",
    "dr_cycle_reduction", "dr_cycle_reduction_tol", "dr_cycle_reduction_maxiter", "dr_logarithmic_reduction", "dr_logarithmic_reduction_tol",
    "dr_logarithmic_reduction_maxiter", "aim_solver", "huge_number", "target", "dirname"])
const _SM_COSMETIC = union(COSMETIC, Set(["use_univariate_smoother_if_singularity_is_detected",
    "consider_all_endogenous", "consider_only_observed", "selected_variables_only", "plot_priors",
    "noconstant"]))                 # dynare_estimation_init.m sets options_.noconstant = 0 in every case: no effect in Dynare 7.2
# options of the decomposition statements that only concern Dynare's figure files and menus
const _DECOMP_COSMETIC = Set(["colormap", "fig_name", "graph_format", "nodisplay", "interactive", "nograph",
    "shock_decomposition", "plot_shock_decomposition"])
# options the code cannot honour: refused rather than ignored
const _SM_REFUSED = Dict(
    "occbin" => "OccBin smoothing", "partial_information" => "partial information")

_unwrap1(v) = (v isa AbstractArray && length(v) == 1) ? v[1] : v
_flag(v) = !(v === false || v === 0 || v === 0.0 || v === nothing || v == "")
_tonum(v) = v isa AbstractString ? parse(Float64, v) : Float64(v)

"""
Options of the statements of `kinds` of the .mod file merged in file order (Dynare accumulates `options_`); the
`shock_decomp.` / `plot_shock_decomp.` / `initial_condition_decomp.` prefixes are removed.
"""
function _statement_options(m::Model, kinds)
    out = Dict{String,Any}()
    for st in executed(m)
        get(st, "statementName", "") in kinds || continue
        for (k, v) in get_or(st, "options", Dict{String,Any}())
            v = _in_force(m, String(k), v)
            name = last(split(k, "."; limit=2)) == k ? k : (startswith(k, "no_graph.") ? k : String(last(split(k, "."; limit=2))))
            v === nothing ? delete!(out, name) : (out[name] = v)
        end
    end
    out
end
"""
The value of a statement's option `k` for a command that comes after it: while `dynare()` runs a file that is options_.<k> now (a line, a later command or a saved copy put back may
have changed it; nothing: it is empty or NaN again), otherwise the statement's own.
"""
function _in_force(m::Model, k::String, v)
    O = m.session === nothing ? nothing : m.session.host.options.results
    O isa MStruct || return v
    w = _getpath(O, k, nothing)
    (w === nothing || _isnan_scalar(w) || w isa AbstractArray && isempty(w)) && return nothing
    w isa Union{Real,AbstractString} && return _jval(w)
    w isa AbstractArray{<:Real} && minimum(size(w)) == 1 || return v                    # a date, a list of names
    x = Any[_jval(y) for y in vec(w)]
    v isa AbstractVector && all(y -> y isa Real, v) && x == v ? v : length(x) == 1 ? x[1] : x
end

function _resolve_options(m::Model, user::Dict{String,Any}; extra_kinds=())
    opts = copy(_SM_DEFAULTS)
    from_file = _statement_options(m, ("estimation", "calib_smoother", extra_kinds...))
    for (k, v) in from_file
        haskey(opts, k) && (opts[k] = v)
    end
    for k in ("logdata", "kalman_tol", "diffuse_kalman_tol", "Harvey_scale_factor")   # MATLAB-side `options_.x = ...;`
        if !haskey(from_file, k) && haskey(m.matlab_options, k)
            try
                opts[k] = scalar(m.matlab_options[k], "options_.$k")
            catch
            end
        end
    end
    for k in keys(from_file)
        haskey(_SM_REFUSED, k) && _flag(_unwrap1(from_file[k])) && throw(SmootherError("the .mod file sets $k; $(_SM_REFUSED[k]) is not implemented"))
    end
    dropped = sort([k for k in keys(from_file) if !haskey(opts, k) && !(k in _SM_COSMETIC) && !(k in _ESTIMATION_ONLY) &&
                    !(k in _DECOMP_COSMETIC) && !startswith(k, "no_graph.") && !haskey(_SM_REFUSED, k) &&
                    !(k in ("init_state", "use_shock_groups", "max_nrows", "forecast", "save_realtime", "fast_realtime",
                            "type", "steadystate", "diff", "flip", "detail_plot", "realtime", "vintage", "init2shocks", "expand", "fig_name"))])
    isempty(dropped) || warn_once(m, "the smoother does not act on these options from the .mod file: " * join(dropped, ", "))
    check_names(keys(user), keys(opts), "smoother"; error=SmootherError)
    for (k, v) in user
        (v !== nothing || k in ("nobs", "filter_step_ahead", "datafile", "qz_criterium", "varobs")) && (opts[k] = v)
    end
    for k in ("first_obs", "nobs", "presample", "lik_init", "kalman_algo", "prefilter")
        v = _unwrap1(opts[k])
        (k == "nobs" && v === nothing) && continue
        v isa AbstractVector && throw(SmootherError("vector-valued $k (recursive estimation) is not supported"))
        opts[k] = Int(_tonum(v))
    end
    for k in ("kalman_tol", "diffuse_kalman_tol", "Harvey_scale_factor")
        opts[k] = _tonum(_unwrap1(opts[k]))
    end
    opts["lyapunov_doubling_tol"] = _tonum(_unwrap1(opts["lyapunov_doubling_tol"]))
    opts["lyapunov_fixed_point_tol"] = _tonum(_unwrap1(opts["lyapunov_fixed_point_tol"]))
    for k in ("smoother_redux", "loglinear", "logdata", "diffuse_filter", "filtered_vars", "filter_covariance", "smoothed_state_uncertainty", "filter_decomposition",
              "replicate_dynare_bugs", "lyapunov_db", "lyapunov_srs", "lyapunov_fp")
        opts[k] = _flag(_unwrap1(opts[k]))
    end
    opts["datafile"] = _unwrap1(opts["datafile"])
    opts["qz_criterium"] = opts["qz_criterium"] === nothing ? nothing : _tonum(_unwrap1(opts["qz_criterium"]))
    opts["parameter_set"] = opts["parameter_set"] === nothing ? "calibration" : String(_unwrap1(opts["parameter_set"]))
    opts["parameter_set"] in PARAMETER_SETS || throw(SmootherError("unknown parameter_set $(repr(opts["parameter_set"])); use one of $(join(PARAMETER_SETS, ", "))"))
    opts["prefilter"] in (0, 1) || throw(SmootherError("prefilter must be 0 or 1"))
    fsa = opts["filter_step_ahead"]
    if fsa !== nothing
        fsa = Int[Int(_tonum(x)) for x in (fsa isa AbstractArray ? vec(fsa) : [fsa])]       # in the user's order, as the rows of Dynare's arrays
        any(<(1), fsa) && throw(SmootherError("filter_step_ahead must hold positive integers"))
    end
    (fsa === nothing || isempty(fsa)) && (fsa = opts["filtered_vars"] ? [1] : Int[])
    opts["filter_step_ahead"] = fsa
    opts
end

# ====================================================================== results
"""
    SmootherResult

Smoother output named after the fields of Dynare's `oo_`. The `Dict`s are keyed by variable or shock name and hold vectors of
length `nobs`. Arrays keep Dynare's layout: `FilteredVariablesKStepAhead` is (steps, n_endo, nobs + max step),
`FilteredVariablesKStepAheadVariances` (steps, n_endo, n_endo, nobs + max step), `Variance` (n_endo, n_endo, nobs + 1) and
`State_uncertainty` (n_endo, n_endo, nobs), all in declaration order. The working arrays `smoothed`, `updated`, `shocks`,
`measurement_errors` and `data` are (periods x variables), in deviations from the constant.
"""
Base.@kwdef mutable struct SmootherResult
    endo_names::Vector{String}
    exo_names::Vector{String}
    varobs::Vector{String}
    SmoothedVariables::Dict{String,Vector{Float64}}
    UpdatedVariables::Dict{String,Vector{Float64}}
    FilteredVariables::Dict{String,Vector{Float64}}
    SmoothedShocks::Dict{String,Vector{Float64}}
    SmoothedMeasurementErrors::Dict{String,Vector{Float64}}
    Constant::Dict{String,Vector{Float64}}
    Init_State::Dict{String,Float64}
    Init_State_Vector::Vector{Float64}
    SteadyState::Vector{Float64}                    # levels
    loglinear::Bool
    FilteredVariablesKStepAhead::Union{Nothing,Array{Float64,3}} = nothing
    FilteredVariablesKStepAheadVariances::Union{Nothing,Array{Float64,4}} = nothing
    FilteredVariablesShockDecomposition::Union{Nothing,Array{Float64,4}} = nothing   # (steps, n_endo, n_shocks, nobs + max step)
    filter_step_ahead::Vector{Int} = Int[]
    Variance::Union{Nothing,Array{Float64,3}} = nothing
    State_uncertainty::Union{Nothing,Array{Float64,3}} = nothing
    Init_State_uncertainty::Union{Nothing,Matrix{Float64}} = nothing
    smoothed::Matrix{Float64} = zeros(0, 0)         # (T, n_endo) smoothed deviations
    updated::Matrix{Float64} = zeros(0, 0)
    filtered_dev::Array{Float64,3} = zeros(0, 0, 0) # (max step, n_endo, T + max step): aK, deviations without constant and trend
    init_state::Vector{Float64} = Float64[]         # smoothed deviation in period 0
    shocks::Matrix{Float64} = zeros(0, 0)           # (T, n_exo)
    measurement_errors::Matrix{Float64} = zeros(0, 0)   # (T, n_obs); NaN where the observation is missing
    data::Matrix{Float64} = zeros(0, 0)             # (T, n_obs): data after log / prefilter, constant and trend removed
    obs_constant::Vector{Float64} = Float64[]
    me_variance::Vector{Float64} = Float64[]
    G::Matrix{Float64} = zeros(0, 0)                # dev_t = G dev_{t-1} + H u_t
    H::Matrix{Float64} = zeros(0, 0)
    obs_index::Vector{Int} = Int[]
    kalman_algo::Int = 0                            # filter actually used: 1, 2 (stationary), 3, 4 (diffuse)
    diffuse_periods::Int = 0
    options::Dict{String,Any} = Dict{String,Any}()
    Trend::Dict{String,Vector{Float64}} = Dict{String,Vector{Float64}}()
    TrendCoeffs::Vector{Float64} = Float64[]
    parameter_set::String = "calibration"
    theta::Union{Nothing,Vector{Float64}} = nothing
    params::Vector{Float64} = Float64[]
    Sigma_e::Matrix{Float64} = zeros(0, 0)
    me_cov::Matrix{Float64} = zeros(0, 0)
    solution::Any = nothing
    sample::Matrix{Float64} = zeros(0, 0)           # observations of the sample: after logs, before prefilter and trends
    first_obs::Int = 1
    occbin::Any = nothing                           # OccBin models: OccbinSmoothing (src/occbin_estimation.jl)
end
nobs(r::SmootherResult) = size(r.smoothed, 1)
Base.show(io::IO, r::SmootherResult) = print(io, "SmootherResult(", nobs(r), " periods, ", length(r.endo_names), " variables, ",
    length(r.exo_names), " shocks, filter ", r.kalman_algo, ", ", r.diffuse_periods, " diffuse periods)")

# ====================================================================== core: multivariate smoother
_rank_(A::AbstractMatrix, tol) = isempty(A) ? 0 : count(>(tol), svdvals(A))
_lowersym(A) = tril(A) + tril(A, -1)'

"""
In Octave mode the multivariate smoother runs on the state vector in Dynare's decision-rule order (`dr.order_var`), as DsgeSmoother.m's
T, R, Z, Pstar are, because the order fixes the summation order of every matrix product (declaration order gave 26-27 of 30 smoothed
values bit for bit on the r6 lsConv model, the dr order 30 of 30); the results go back to declaration order (a re-indexing, exact).
"""
function _smoother_multivariate_dr(m::Model, T, Z, R, Q, H, Pinf1, Pstar1, Y, di, nk, ktol, dtol, want_V, want_PK, compat, a_pred, a_zero; want_decomp=false, P0=nothing,
                                   core=_smoother_multivariate)          # the univariate smoother (H the diagonal) runs in this order too
    if !octave_exact() || Pinf1 !== nothing || size(T, 1) != m.n_endo || ndims(Q) == 3
        return core(T, Z, R, Q, H, Pinf1, Pstar1, Y, di, nk, ktol, dtol, want_V, want_PK, compat, a_pred, a_zero; want_decomp, P0=P0)
    end
    p = collect(Int, dr_ordering(m.lead_lag_incidence)[1])
    ip = invperm(p)
    pv(x) = x === nothing ? nothing : x[p]
    out = core(T[p, p], Z[:, p], R[p, :], Q, H, Pinf1, Pstar1[p, p], Y, di, nk, ktol, dtol, want_V, want_PK, compat, pv(a_pred), pv(a_zero); want_decomp, P0=P0 === nothing ? nothing : P0[p, p])
    out === nothing && return nothing
    u(x, f) = x === nothing ? nothing : f(x)
    (alphahat=out.alphahat[ip, :], etahat=out.etahat, updated=out.updated[ip, :], P=out.P[ip, ip, :], aK=out.aK[:, ip, :],
     PK=u(out.PK, x -> x[:, ip, ip, :]), V=u(out.V, x -> x[ip, ip, :]), V0=u(out.V0, x -> x[ip, ip]), d=out.d,
     alphahat0=u(out.alphahat0, x -> x[ip]), decomp=u(out.decomp, x -> x[:, ip, :, :]))
end

# Octave's A*B (reflapack dgemm/dgemv) in Octave mode, Julia's otherwise: the stationary part of DsgeSmoother's smoother (r6: first divergence
# was P(:,:,2) = T*P*L' + QQ, 5e-15 relative, from OpenBLAS's summation order)
_sm(A, B; ta=false, tb=false) = octave_exact() ? omtimes(Matrix{Float64}(A), Matrix{Float64}(B); ta=ta, tb=tb) : (ta ? A' : A) * (tb ? B' : B)
# rcond(F./(sig*sig')) and inv(F./(sig*sig')) of DsgeSmoother's stationary step: two expressions on a temporary, so rcond and inv factorise
# independently (Octave's rcond/inv, src/octave_la.jl) in Octave mode; a scalar is 1/x
function _sm_inv_rcond(A::AbstractMatrix)
    (octave_exact() && size(A, 1) > 1 && all(isfinite, A)) || return _inv_rcond(A)
    rc, _, iF = octave_inv_det_rcond(Matrix{Float64}(A), true, false)
    iF === nothing ? (nothing, 0.0) : (iF, rc)
end
_smv(A, x; ta=false) = octave_exact() ? vec(omtimes(Matrix{Float64}(A), Vector{Float64}(x); ta=ta)) : (ta ? A' : A) * x

# The stationary part of the smoother in the default mode, written into work arrays and with the zero columns of T left out: only the state variables
# (`sc`, often a quarter of all variables) have non-zero columns, T = Tk S with S selecting them. Dynare's recursions become
#     P(t+1) = T P L' + QQ = Tk (P - P Z' iF Z P)[sc, sc] Tk' + QQ
#     r(t)   = Z' iF v + L' r(t+1) = Z' (iF v - (P Z' iF)' w) + w,   w = T' r(t+1)
# with L = T - T P Z' iF Z, which is formed only when the smoothed state uncertainty is wanted.
struct _SmootherWork
    A::Matrix{Float64}; B::Matrix{Float64}; x::Vector{Float64}; w::Vector{Float64}
    sc::Vector{Int}; Tk::Matrix{Float64}; Tkt::Matrix{Float64}; U::Matrix{Float64}; TU::Matrix{Float64}; xs::Vector{Float64}
    PZI::Vector{Matrix{Float64}}                                 # P Z' iF of each period
    z::Vector{Int}                                               # Z y = y[z]; empty when Z does more than select variables
    M::Vector{Matrix{Float64}}                                   # padded matrices of `_smoother_forward_tiles!`
end
function _SmootherWork(T::Matrix{Float64}, smpl::Int, Z::Matrix{Float64})
    mm, pp = size(T, 1), size(Z, 1)
    sc = findall(j -> any(!=(0.0), view(T, :, j)), 1:mm); k = length(sc)
    z = Int[something(findfirst(==(1.0), view(Z, i, :)), 0) for i in 1:pp]
    all(i -> z[i] > 0 && count(!=(0.0), view(Z, i, :)) == 1, 1:pp) || (z = Int[])
    Tk = T[:, sc]
    _SmootherWork(zeros(mm, mm), zeros(mm, mm), zeros(mm), zeros(mm), sc, Tk, permutedims(Tk), zeros(k, k), zeros(mm, k), zeros(k), Vector{Matrix{Float64}}(undef, smpl),
                  z, [_padded(Tk), _padded(k, k), _padded(mm, k), _padded(mm, mm), _padded(mm, pp), _padded(mm, pp), _padded(mm, pp), _padded(k, pp),
                      _padded(pp, pp), _padded(pp, pp), _padded(pp, pp), _padded(pp, pp), _padded(Matrix{Float64}(I, pp, pp))])
end

"""
`_smoother_forward_step!` where Z selects variables and L is not wanted, with the products of tiles.jl and `P - P Z' iF Z P` as `P - W W'`,
`W = P Z' inv(chol F)'`. 0: not done (the F of this period is near singular; nothing has been changed), 1: done.
"""
function _smoother_forward_tiles!(w::_SmootherWork, a, atilde, v, P::Array{Float64,3}, iFv, Hd::Matrix{Float64}, y::Vector{Float64}, d_::Vector{Int},
                                  QQ::Matrix{Float64}, t::Int, kalman_tol::Float64)
    Tk, U, TU, Pn, PZ, W, PZI, Ws, F, iF, Ui, L, E = w.M
    sc, z = w.sc, w.z
    mm, k, p = size(P, 1), length(sc), length(d_)
    @inbounds begin
        for i in 1:mm; w.x[i] = a[i, t]; end
        if p > 0
            for j in 1:p
                c = z[d_[j]]
                s = P[c, c, t] + Hd[j, j]                       # the diagonal of F
                s < kalman_tol && return 0
                w.w[j] = s = 1.0 / sqrt(s)
                for i in 1:c; PZ[i, j] = P[c, i, t] * s; end     # _lowersym: the lower triangle counts
                for i in c+1:mm; PZ[i, j] = P[i, c, t] * s; end
            end
            for j in 1:p, i in 1:p; F[i, j] = PZ[z[d_[i]], j] * w.w[i] + Hd[i, j] * w.w[i] * w.w[j]; end
            _forecast_error_inverse!(iF, Ui, L, F, E, kalman_tol, p)[2] || return 0
            fill!(W, 0.0); _tmul!(W, PZ, Ui, mm, p, p, 1.0, false, false)
            fill!(PZI, 0.0); _tmul!(PZI, W, Ui, mm, p, p, 1.0, true, false)
            iFt, K = Matrix{Float64}(undef, p, p), Matrix{Float64}(undef, mm, p)
            for j in 1:p
                for i in 1:p; iFt[i, j] = iF[i, j] * w.w[i] * w.w[j]; end
                vt = v[d_[j], t] = y[j] - a[z[d_[j]], t]
                s = w.w[j]
                @simd for i in 1:mm; K[i, j] = PZI[i, j] * s; end
                @simd for i in 1:mm; w.x[i] += K[i, j] * vt; end
                for i in 1:k; Ws[i, j] = W[sc[i], j]; end
            end
            iFv[t] = iFt; w.PZI[t] = K
        end
        for j in 1:mm, i in 1:j-1; P[i, j, t] = P[j, i, t]; end
        for j in 1:k, i in 1:j; U[i, j] = P[sc[i], sc[j], t]; end
        p > 0 && _tmul!(U, Ws, Ws, k, p, k, -1.0, true, true)
        _mirror!(U, k)
        fill!(TU, 0.0); _tmul!(TU, Tk, U, mm, k, k, 1.0, false, false)
        for j in 1:mm; @simd for i in 1:mm; Pn[i, j] = QQ[i, j]; end; end
        _tmul!(Pn, TU, Tk, mm, k, mm, 1.0, true, true)
        for j in 1:mm, i in 1:j; P[i, j, t+1] = P[j, i, t+1] = Pn[i, j]; end
        for i in 1:mm; atilde[i, t] = w.x[i]; end
        for i in 1:k; w.xs[i] = w.x[sc[i]]; end
    end
    mul!(view(a, :, t + 1), w.Tk, w.xs)
    1
end
"Period t of the forward pass (`P[:, :, t]`, `a[:, t]` to t + 1). Returns false for a singular F (errors 420 and 422 of the caller)."
function _smoother_forward_step!(w::_SmootherWork, a, atilde, v, P, L, iFv, T::Matrix{Float64}, Zd::Matrix{Float64}, Hd::Matrix{Float64}, y::Vector{Float64},
                                 d_::Vector{Int}, QQ::Matrix{Float64}, t::Int, kalman_tol::Float64, want_L::Bool)
    !want_L && !isempty(w.z) && _smoother_forward_tiles!(w, a, atilde, v, P, iFv, Hd, y, d_, QQ, t, kalman_tol) == 1 && return true
    mm, sc, k, U = size(T, 1), w.sc, length(w.sc), w.U
    Pt, Pn = view(P, :, :, t), view(P, :, :, t + 1)
    @inbounds for j in 1:mm, i in 1:j-1
        Pt[i, j] = Pt[j, i]                                        # _lowersym
    end
    @inbounds for j in 1:k, i in 1:k
        U[i, j] = Pt[sc[i], sc[j]]
    end
    at, up = view(a, :, t), view(atilde, :, t)
    if isempty(d_)
        up .= at
        want_L && (L[t] = copy(T))
    else
        vt = y .- Zd * at
        for (i, o) in enumerate(d_); v[o, t] = vt[i]; end
        PZ = Pt * Zd'
        F = Zd * PZ .+ Hd
        dF = diag(F)
        any(<(kalman_tol), dF) && return false
        sig = sqrt.(dF)
        ss = sig * sig'
        iFs, rc = _inv_rcond(F ./ ss)
        rc < kalman_tol && return false
        iFt = iFs ./ ss
        iFv[t] = iFt
        PZI = PZ * iFt
        w.PZI[t] = PZI
        mul!(w.x, PZI, vt)
        up .= at .+ w.x
        @inbounds for o in 1:length(d_), j in 1:k
            z = PZ[sc[j], o]
            @simd for i in 1:k
                U[i, j] -= PZI[sc[i], o] * z
            end
        end
        if want_L
            Lt = Matrix{Float64}(undef, mm, mm)
            mul!(w.B, T * PZI, Zd)
            Lt .= T .- w.B
            L[t] = Lt
        end
    end
    mul!(w.TU, w.Tk, U); mul!(w.A, w.TU, w.Tkt); Pn .= w.A .+ QQ
    @inbounds for i in 1:k; w.xs[i] = up[sc[i]]; end
    mul!(view(a, :, t + 1), w.Tk, w.xs)
    true
end
"Period t of the backward pass; N and V only when `want_V`."
function _smoother_backward_step!(w::_SmootherWork, alphahat, etahat, r, N, V, a, P, L, iFv, v, Zd::Matrix{Float64}, d_::Vector{Int}, QRt::Matrix{Float64},
                                  t::Int, want_V::Bool)
    rt, Pt, sc = view(r, :, t), view(P, :, :, t), w.sc
    mul!(w.xs, w.Tkt, view(r, :, t + 1))
    if isempty(d_)
        fill!(rt, 0.0)
        want_V && (Lt = L[t]; mul!(w.A, Lt', N[t+1]); mul!(N[t], w.A, Lt))
    else
        iFt, PZI = iFv[t], w.PZI[t]
        c = iFt * v[d_, t]
        @inbounds for o in eachindex(c)
            x = 0.0
            for i in eachindex(sc); x += PZI[sc[i], o] * w.xs[i]; end
            c[o] -= x
        end
        mul!(rt, Zd', c)
        if want_V
            Lt = L[t]
            mul!(w.A, Lt', N[t+1]); mul!(w.B, w.A, Lt); mul!(w.A, Zd' * iFt, Zd)
            N[t] .= w.A .+ w.B
        end
    end
    @inbounds for i in eachindex(sc); rt[sc[i]] += w.xs[i]; end
    mul!(w.x, Pt, rt)
    alphahat[:, t] .= view(a, :, t) .+ w.x
    mul!(view(etahat, :, t), QRt, rt)
    if want_V
        mul!(w.A, Pt, N[t]); mul!(w.B, w.A, Pt)
        V[:, :, t] .= Pt .- w.B
    end
    nothing
end

"""
Port of `missing_DiffuseKalmanSmootherH1_Z`. `Y` is (n_obs, T), `di[t]` the observed rows of period t. Returns `nothing` when Dynare's
routine reports a singular forecast-error variance (the caller then switches to the univariate smoother). `compat=true` reproduces
three defects of Dynare 7.2 in the diffuse phase. `a_pred` is the state forecast of period 1, `a_zero` the mean of the period-0
state (zero unless `filter_initial_state` is used).
"""
_smoother_multivariate(T, Z, R, Q, H, Pinf1, Pstar1, Y, di, nk, kalman_tol, dk_tol, want_V, want_PK, compat, a_pred, a_zero; want_decomp=false, P0=nothing) =
    _smoother_multivariate_(T, Z, R, Q, H, Pinf1, Pstar1, Y, di, nk, kalman_tol, dk_tol, want_V, want_PK, compat, a_pred, a_zero, want_decomp, P0)
# compiled once, whichever of the optional arguments are given (10 seconds each time otherwise)
function _smoother_multivariate_(T, Z, R, Q, H, @nospecialize(Pinf1), Pstar1, Y, di, nk, kalman_tol, dk_tol, want_V, want_PK, compat, @nospecialize(a_pred), @nospecialize(a_zero),
                     want_decomp, @nospecialize(P0))
    _SMOOTHER_TRACE[] === nothing || _SMOOTHER_TRACE[](T, Z, R, Q, H, Pinf1, Pstar1, Y, di, a_pred, a_zero)
    mm = size(T, 1)
    pp, smpl = size(Y)
    Tt = T'
    a = zeros(mm, smpl + 1)
    atilde = zeros(mm, smpl)
    v = zeros(pp, smpl)
    aK = zeros(nk, mm, smpl + nk)
    PK = want_PK ? zeros(nk, mm, mm, smpl + nk) : nothing
    iFv = Vector{Matrix{Float64}}(undef, smpl)
    L = Vector{Matrix{Float64}}(undef, smpl)
    P = Array{Float64,3}(undef, mm, mm, smpl + 1)               # the periods of the diffuse phase are set to zero below
    # heteroskedastic_filter: Q is (n_exo, n_exo, smpl + 1); period t predicts with Q[:, :, t + 1] and its smoothed shocks use Q[:, :, t]
    qvec = ndims(Q) == 3
    Qv = Q
    qvec && (Q = Qv[:, :, 1])
    # Octave mode: `R*Q*transpose(R)` and `Q*transpose(R)` as Octave's dgemm sequence (the first divergence of the smoother of SW_2007:
    # QQ differed from Octave's in the last bit in 426 of 1600 entries and every P(t+1) inherited it)
    QQp(Rm, Qm) = octave_exact() ? _sm(_sm(Rm, Qm), Rm; tb=true) : Rm * Qm * Rm'
    QRtp(Qm, Rm) = octave_exact() ? _sm(Qm, Rm; tb=true) : Qm * Rm'
    QQ = QQp(R, Q)
    QRt = QRtp(Q, R)
    QQ_at(t) = qvec ? QQp(R, Qv[:, :, t+1]) : QQ
    QRt_at(t) = qvec ? QRtp(Qv[:, :, t], R) : QRt
    a0 = a_zero === nothing ? zeros(mm) : Vector{Float64}(a_zero)
    P0c::Matrix{Float64} = P0 === nothing ? copy(Pstar1) : copy(P0)             # estimated initial states: the period-0 state has no uncertainty
    a_pred === nothing || (a[:, 1] = a_pred)
    diffuse = Pinf1 !== nothing
    Pstar = Dict{Int,Matrix{Float64}}(1 => copy(Pstar1))
    Pinf = diffuse ? Dict{Int,Matrix{Float64}}(1 => copy(Pinf1)) : Dict{Int,Matrix{Float64}}()
    Linf = Dict{Int,Matrix{Float64}}(); Lstar = Dict{Int,Matrix{Float64}}(); Kstar = Dict{Int,Matrix{Float64}}()
    iFinf = Dict{Int,Matrix{Float64}}(); iFstar = Dict{Int,Matrix{Float64}}(); Fstar = Dict{Int,Matrix{Float64}}()
    kind = Dict{Int,Symbol}()
    Pinf_init = Pstar_init = nothing
    a_init = nothing

    t = 1
    new_rank = diffuse ? _rank_(Z * Pinf[1] * Z', dk_tol) : 0
    if new_rank > 0
        # the diffuse step moves the period-0 state to period 1 (a(:,1) = T*a(:,1)); Dynare hands it T*a0 already (T applied twice),
        # corrected here unless compat: the period-0 state a_zero = a0 goes in
        a_start = (!compat && a_zero !== nothing && a_pred !== nothing) ? Vector{Float64}(a_zero) : a[:, 1]
        Pinf_init, Pstar_init, a_init = copy(Pinf[1]), copy(Pstar[1]), copy(a_start)
        a[:, 1] = T * a_start
        Pstar[1] = T * Pstar[1] * Tt + QQ
    end
    while new_rank > 0 && t <= smpl
        d_ = di[t]
        QQ = QQ_at(t)
        store_forecast = true
        if isempty(d_)
            kind[t] = :missing
            atilde[:, t] = a[:, t]
            Linf[t] = T
            Pstar[t+1] = T * Pstar[t] * Tt + QQ
            Pinf[t+1] = T * Pinf[t] * Tt
            store_forecast = !dynare_bug("smoother-multivariate-diffuse", compat)     # Dynare leaves aK at zero here
        else
            ZZ = Z[d_, :]
            vt = Y[d_, t] - ZZ * a[:, t]
            v[d_, t] = vt
            Finf = ZZ * Pinf[t] * ZZ'
            # Dynare tests rcond(Finf) first; a Finf that is zero up to rounding but not exactly zero then passes as regular
            # and is inverted. Test for zero first instead.
            finf_zero = all(x -> abs(x) < dk_tol, Finf)
            iFi, rcF = finf_zero ? (nothing, 0.0) : _inv_rcond(Finf)
            if finf_zero || rcF < dk_tol
                finf_zero || return nothing                                   # error 420
                Fs = ZZ * Pstar[t] * ZZ' + H[d_, d_]
                Fstar[t] = Fs
                iFs, rcs = _inv_rcond(Fs)
                if rcs < kalman_tol
                    all(x -> abs(x) < kalman_tol, Fs) || return nothing        # error 421
                    kind[t] = :skip
                    Pstar[t+1] = T * Pstar[t] * Tt + QQ
                    Pinf[t+1] = T * Pinf[t] * Tt
                    upd = a[:, t]
                    iFstar[t] = zeros(size(Fs))
                    Kstar[t] = zeros(mm, length(d_))
                    Lstar[t] = dynare_bug("smoother-multivariate-diffuse", compat) ? zeros(mm, mm) : Matrix(T)
                else
                    kind[t] = :star
                    iFstar[t] = iFs
                    Kstar[t] = Pstar[t] * ZZ' * iFs
                    Pinf[t+1] = T * Pinf[t] * Tt
                    Lstar[t] = T - T * Kstar[t] * ZZ
                    Pstar[t+1] = T * Pstar[t] * Lstar[t]' + QQ
                    upd = a[:, t] + Kstar[t] * vt
                end
                # Dynare overwrites the state forecast with T*atilde where atilde was never set
                atilde[:, t] = dynare_bug("smoother-multivariate-diffuse", compat) ? zeros(mm) : upd
            else
                kind[t] = :inf
                iFinf[t] = iFi
                Kinf = Pinf[t] * ZZ' * iFi
                atilde[:, t] = a[:, t] + Kinf * vt
                Linf[t] = T - T * Kinf * ZZ
                Fs = ZZ * Pstar[t] * ZZ' + H[d_, d_]
                Fstar[t] = Fs
                Kstar[t] = (Pstar[t] * ZZ' - Kinf * Fs) * iFi
                Pstar[t+1] = T * Pstar[t] * Linf[t]' - T * Kinf * Finf * Kstar[t]' * Tt + QQ
                Pinf[t+1] = T * Pinf[t] * Linf[t]'
            end
        end
        a[:, t+1] = T * atilde[:, t]
        if store_forecast
            aK[1, :, t+1] = a[:, t+1]
            for j in 1:nk-1
                aK[j+1, :, t+1+j] = T * aK[j, :, t+j]
            end
        end
        t += 1
        new_rank = _rank_(Z * Pinf[t] * Z', dk_tol)
    end
    d = t - 1
    fill!(view(P, :, :, 1:d), 0.0)
    P[:, :, d+1] = Pstar[d+1]

    fast = !octave_exact()
    Tm, Zm, Hm = Matrix{Float64}(T), Matrix{Float64}(Z), Matrix{Float64}(H)
    work = _SmootherWork(Tm, smpl, Zm)
    Zd, Hd, d_last = Zm, Hm, collect(1:pp)
    while t <= smpl
        fast || (P[:, :, t] = _lowersym(P[:, :, t]))
        d_ = di[t]
        QQ = QQ_at(t)
        if fast
            d_ == d_last || (Zd = Zm[d_, :]; Hd = Hm[d_, d_]; d_last = d_)
            _smoother_forward_step!(work, a, atilde, v, P, L, iFv, Tm, Zd, Hd, Float64[Y[i, t] for i in d_], d_, convert(Matrix{Float64}, QQ), t, Float64(kalman_tol), want_V) ||
                (_singular_f!(true); return nothing)            # error 422
        elseif isempty(d_)
            atilde[:, t] = a[:, t]
            L[t] = Matrix(T)
            P[:, :, t+1] = _sm(_sm(T, P[:, :, t]), T; tb=true) + QQ
        else
            ZZ = Z[d_, :]
            vt = Y[d_, t] - _smv(ZZ, a[:, t])
            v[d_, t] = vt
            F = _sm(_sm(ZZ, P[:, :, t]), ZZ; tb=true) + H[d_, d_]
            dF = diag(F)
            any(<(kalman_tol), dF) && (_singular_f!(true); return nothing)      # error 422
            sig = sqrt.(dF)
            ss = sig * sig'
            iFs, rc = _sm_inv_rcond(F ./ ss)
            rc < kalman_tol && (_singular_f!(true); return nothing)             # error 422
            iFt = iFs ./ ss
            iFv[t] = iFt
            PZI = _sm(_sm(P[:, :, t], ZZ; tb=true), iFt)
            atilde[:, t] = a[:, t] + _smv(PZI, vt)
            L[t] = T - _sm(_sm(T, PZI), ZZ)
            P[:, :, t+1] = _sm(_sm(T, P[:, :, t]), L[t]; tb=true) + QQ
        end
        fast || (a[:, t+1] = _smv(T, atilde[:, t]))
        Pf = want_PK ? P[:, :, t+1] : nothing
        aK[1, :, t+1] .= view(a, :, t + 1)
        for j in 0:nk-1
            if want_PK
                j > 0 && (Pf = T * Pf * Tt + QQ)
                PK[j+1, :, :, t+1+j] = Pf
            end
            if j > 0 && fast
                work.x .= view(aK, j, :, t + j); mul!(work.w, Tm, work.x); aK[j+1, :, t+1+j] .= work.w
            elseif j > 0
                aK[j+1, :, t+1+j] = T * aK[j, :, t+j]
            end
        end
        t += 1
    end

    # ---- filter decomposition (missing_DiffuseKalmanSmootherH1_Z): shock contributions to the k-step ahead filtered values
    decomp = nothing
    if want_decomp
        rr = size(R, 2)
        decomp = zeros(nk, mm, rr, smpl + nk)
        ZRQinv = inv(Z * (R * Matrix(qvec ? Qv[:, :, 1] : Q) * R') * Z')
        for t in (d == 0 ? 1 : d + 1):smpl          # Dynare: max(d,1):smpl; at t = d (diffuse) its iF / Fi are 0, no contribution
            d_ = di[t]
            isempty(d_) && continue
            ZZ = Z[d_, :]
            eta = QRt_at(t) * (ZZ' * (iFv[t] * v[d_, t]))
            AAA = P[:, :, t] * ZZ' * ZRQinv[d_, d_] * ((ZZ * R) .* eta')
            decomp[1, :, :, t+1] = AAA
            for h in 2:nk
                AAA = T * AAA
                decomp[h, :, :, t+h] = AAA
            end
        end
    end

    # ---- backward pass
    alphahat = zeros(mm, smpl)
    etahat = zeros(size(Q, 1), smpl)
    r = zeros(mm, smpl + 1)
    N = want_V ? [zeros(mm, mm) for _ in 1:smpl+1] : nothing
    V = want_V ? zeros(mm, mm, smpl) : nothing
    V0 = nothing
    alphahat0 = nothing
    d_last = collect(1:pp); Zd = Zm
    for t in smpl:-1:d+1
        d_ = di[t]
        if fast
            d_ == d_last || (Zd = Zm[d_, :]; d_last = d_)
            _smoother_backward_step!(work, alphahat, etahat, r, N, V, a, P, L, iFv, v, Zd, d_, convert(Matrix{Float64}, QRt_at(t)), t, want_V)
            continue
        end
        if isempty(d_)
            r[:, t] = _smv(L[t], r[:, t+1]; ta=true)
            want_V && (N[t] = _sm(_sm(L[t], N[t+1]; ta=true), L[t]))
        else
            ZZ = Z[d_, :]
            iFt = iFv[t]
            r[:, t] = _smv(_sm(ZZ, iFt; ta=true), v[d_, t]) + _smv(L[t], r[:, t+1]; ta=true)
            want_V && (N[t] = _sm(_sm(ZZ, iFt; ta=true), ZZ) + _sm(_sm(L[t], N[t+1]; ta=true), L[t]))
        end
        alphahat[:, t] = a[:, t] + _smv(P[:, :, t], r[:, t])
        etahat[:, t] = _smv(QRt_at(t), r[:, t])
        want_V && (Pt = P[:, :, t]; V[:, :, t] = Pt - _sm(_sm(Pt, N[t]), Pt))          # DK (2012), eq. 4.43, products as Octave's
    end
    if d == 0
        alphahat0 = a0 + _smv(P0c, _smv(T, r[:, 1]; ta=true))       # P0*r0, r0 = L0'*r(:,1) (reference dgemv in Octave mode)
        want_V && (V0 = P0c - _sm(_sm(P0c, _sm(_sm(T, N[1]; ta=true), T)), P0c))
    else
        r0 = zeros(mm, d + 1)
        r1 = zeros(mm, d + 1)
        r0[:, d+1] = r[:, d+1]
        N1 = want_V ? [zeros(mm, mm) for _ in 1:d+1] : nothing
        N2 = want_V ? [zeros(mm, mm) for _ in 1:d+1] : nothing
        for t in d:-1:1
            d_ = di[t]
            k = kind[t]
            if k === :missing || (k === :skip && !compat)
                r1[:, t] = Tt * r1[:, t+1]
                if !compat
                    r0[:, t] = Tt * r0[:, t+1]
                    if want_V
                        N[t] = Tt * N[t+1] * T
                        N1[t] = Tt * N1[t+1] * T
                        N2[t] = Tt * N2[t+1] * T
                    end
                end
            elseif k === :inf
                ZZ = Z[d_, :]
                Li = Linf[t]
                r0[:, t] = Li' * r0[:, t+1]
                r1[:, t] = ZZ' * (iFinf[t] * v[d_, t] - Kstar[t]' * (Tt * r0[:, t+1])) + Li' * r1[:, t+1]
                if want_V
                    L_1 = -T * Kstar[t] * ZZ
                    N[t] = Li' * N[t+1] * Li
                    N1[t] = ZZ' * iFinf[t] * ZZ + Li' * N1[t+1] * Li + L_1' * N[t+1] * Li
                    N2[t] = (ZZ' * (-iFinf[t] * Fstar[t] * iFinf[t]) * ZZ + Li' * N2[t+1] * Li +
                             Li' * N1[t+1] * L_1 + L_1' * N1[t+1]' * Li + L_1' * N[t+1] * L_1)
                end
            else                                                  # F_inf = 0 in this period
                ZZ = Z[d_, :]
                Ls = Lstar[t]
                sgn = compat ? -1.0 : 1.0                         # Dynare has "- Lstar' * r0"
                r0[:, t] = ZZ' * iFstar[t] * v[d_, t] + sgn * (Ls' * r0[:, t+1])
                r1[:, t] = Tt * r1[:, t+1]
                if want_V
                    N[t] = ZZ' * iFstar[t] * ZZ + Ls' * N[t+1] * Ls
                    N1[t] = Tt * N1[t+1] * Ls
                    N2[t] = Tt * N2[t+1] * (compat ? Tt : T)      # Dynare has T' twice
                end
            end
            alphahat[:, t] = a[:, t] + Pstar[t] * r0[:, t] + Pinf[t] * r1[:, t]
            etahat[:, t] = QRt_at(t) * r0[:, t]
            if want_V
                x = Pinf[t] * N1[t] * Pstar[t]
                V[:, :, t] = Pstar[t] - Pstar[t] * N[t] * Pstar[t] - x' - x - Pinf[t] * N2[t] * Pinf[t]
            end
        end
        alphahat0 = a_init + Pstar_init * (Tt * r0[:, 1]) + Pinf_init * (Tt * r1[:, 1])
        if want_V
            x = Pinf_init * (Tt * N1[1] * T) * Pstar_init
            V0 = Pstar_init - Pstar_init * (Tt * N[1] * T) * Pstar_init - x' - x - Pinf_init * (Tt * N2[1] * T) * Pinf_init
        end
    end
    (alphahat=alphahat, etahat=etahat, updated=atilde, P=P, aK=aK, PK=PK, V=V, V0=V0, d=d, alphahat0=alphahat0, decomp=decomp)
end

# ====================================================================== core: univariate smoother
"""
Port of `missing_DiffuseKalmanSmootherH3_Z` (no OccBin): observations are processed one at a time. `Hd` is the diagonal of the
measurement-error covariance (correlated errors are handled by the caller through an enlarged state vector, as Dynare).
`compat=true` keeps a defect of Dynare 7.2 in the smoothed state uncertainty of the diffuse phase.
"""
# Debugging hook (tools/fidelity): called with the inputs of every univariate smoother call; nothing by default
const _SMOOTHER_TRACE = Ref{Any}(nothing)

_smoother_univariate(T, Z, R, Q, Hd, Pinf1, Pstar1, Y, di, nk, kalman_tol, dk_tol, want_V, want_PK, compat, a_pred, a_zero; want_decomp=false, P0=nothing) =
    _smoother_univariate_(T, Z, R, Q, Hd, Pinf1, Pstar1, Y, di, nk, kalman_tol, dk_tol, want_V, want_PK, compat, a_pred, a_zero, want_decomp, P0)
# compiled once, whichever of the optional arguments are given (10 seconds each time otherwise)
function _smoother_univariate_(T, Z, R, Q, Hd, @nospecialize(Pinf1), Pstar1, Y, di, nk, kalman_tol, dk_tol, want_V, want_PK, compat, @nospecialize(a_pred), @nospecialize(a_zero),
                     want_decomp, @nospecialize(P0))
    _SMOOTHER_TRACE[] === nothing || _SMOOTHER_TRACE[](T, Z, R, Q, Hd, Pinf1, Pstar1, Y, di, a_pred, a_zero)
    mm = size(T, 1)
    pp, smpl = size(Y)
    Tt = T'
    Id = Matrix{Float64}(I, mm, mm)
    # Octave mode: every product with the transition, a covariance or L_i by the reference BLAS, as the .m file's (_sm)
    mv(A, x) = octave_exact() ? vec(_sm(A, reshape(x, :, 1))) : A * x                    # A * x
    mtv(A, x) = octave_exact() ? vec(_sm(A, reshape(x, :, 1); ta=true)) : A' * x         # A' * x
    TPT(X) = octave_exact() ? _sm(_sm(T, X), T; tb=true) : T * X * Tt                    # T * X * T'
    tAB(A, X, B) = octave_exact() ? _sm(_sm(A, X; ta=true), B) : A' * X * B              # A' * X * B
    XNX(X, N) = octave_exact() ? _sm(_sm(X, N), X) : X * N * X
    a = zeros(mm, smpl)
    a1 = zeros(mm, smpl + 1)
    v = zeros(pp, smpl)
    aK = zeros(nk, mm, smpl + nk)
    PK = want_PK ? zeros(nk, mm, mm, smpl + nk) : nothing
    Fstar = zeros(pp, smpl); Finf = zeros(pp, smpl); Fi = zeros(pp, smpl)
    Ki = zeros(mm, pp, smpl)
    Kstar = Dict{Int,Matrix{Float64}}(); Kinf = Dict{Int,Matrix{Float64}}()
    P = zeros(mm, mm, smpl + 1)
    P1 = zeros(mm, mm, smpl + 1)
    # heteroskedastic_filter (missing_DiffuseKalmanSmootherH3_Z.m, isqvec): Q is (n_exo, n_exo, smpl + 1); the initial Pstar uses slice 1,
    # the prediction of period t slice t + 1, and the smoothed shocks of period t slice t
    qvec = ndims(Q) == 3
    Qv = Q
    qvec && (Q = Qv[:, :, 1])
    qvec && want_decomp && throw(SmootherError("filter_decomposition with heteroskedastic_filter is not implemented"))
    QQp(Rm, Qm) = octave_exact() ? _sm(_sm(Rm, Qm), Rm; tb=true) : Rm * Qm * Rm'      # as in the multivariate smoother above
    QRtp(Qm, Rm) = octave_exact() ? _sm(Qm, Rm; tb=true) : Qm * Rm'
    QQ = QQp(R, Q)
    QRt = QRtp(Q, R)
    QQ_at(t) = qvec ? QQp(R, Qv[:, :, t+1]) : QQ
    QRt_at(t) = qvec ? QRtp(Qv[:, :, t], R) : QRt
    a_pred === nothing || (a1[:, 1] = a_pred)
    ainit = a_zero === nothing ? a1[:, 1] : Vector{Float64}(a_zero)
    # P0: the covariance of the period-0 state when it is not the first prediction's (lik_init = 2 with Harvey_scale_factor = 0: Pstar(:,:,1))
    Pinit = P0 === nothing ? copy(Pstar1) : Matrix{Float64}(P0)
    diffuse = Pinf1 !== nothing
    Pstar = Dict{Int,Matrix{Float64}}(1 => copy(Pstar1))
    Pinf = diffuse ? Dict{Int,Matrix{Float64}}(1 => copy(Pinf1)) : Dict{Int,Matrix{Float64}}()
    Pstar_pred = Dict{Int,Matrix{Float64}}(); Pinf_pred = Dict{Int,Matrix{Float64}}()
    Pinf_init = Pstar_init = nothing

    t = 1
    new_rank = diffuse ? _rank_(Z * Pinf[1] * Z', dk_tol) : 0
    if new_rank > 0
        Pinf_init, Pstar_init = copy(Pinf[1]), copy(Pstar[1])
        Pstar[1] = TPT(Pstar[1]) + QQ
    end
    while new_rank > 0 && t <= smpl
        a[:, t] = a1[:, t]
        Pstar_pred[t], Pinf_pred[t] = copy(Pstar[t]), copy(Pinf[t])
        Kstar[t], Kinf[t] = zeros(mm, pp), zeros(mm, pp)
        Ps, Pi = Pstar[t], Pinf[t]
        for i in di[t]
            Zi = Z[i, :]
            v[i, t] = Y[i, t] - dot(Zi, a[:, t])
            Fstar[i, t] = dot(Zi, Ps * Zi) + Hd[i]
            Finf[i, t] = dot(Zi, Pi * Zi)
            Ks = Ps * Zi
            Kstar[t][:, i] = Ks
            if Finf[i, t] > dk_tol
                Kf = Pi * Zi
                Kinf[t][:, i] = Kf
                KF = Kf / Finf[i, t]
                a[:, t] = a[:, t] + KF * v[i, t]
                Ps = Ps + (Kf * KF') * (Fstar[i, t] / Finf[i, t]) - Ks * KF' - KF * Ks'
                Pi = Pi - Kf * Kf' / Finf[i, t]
            elseif Fstar[i, t] > kalman_tol
                a[:, t] = a[:, t] + Ks * v[i, t] / Fstar[i, t]
                Ps = Ps - Ks * Ks' / Fstar[i, t]
            end
        end
        a1[:, t+1] = mv(T, a[:, t])
        aK[1, :, t+1] = a1[:, t+1]
        for j in 1:nk-1
            aK[j+1, :, t+1+j] = mv(T, aK[j, :, t+j])
        end
        Pstar[t+1] = TPT(Ps) + QQ_at(t)
        Pinf[t+1] = TPT(Pi)
        t += 1
        new_rank = _rank_(Z * Pinf[t] * Z', dk_tol)
    end
    d = t - 1
    P[:, :, d+1] = Pstar[d+1]

    while t <= smpl
        a[:, t] = a1[:, t]
        P1[:, :, t] = P[:, :, t]
        Pt = P[:, :, t]
        for i in di[t]
            Zi = Z[i, :]
            v[i, t] = Y[i, t] - dot(Zi, a[:, t])
            Fi[i, t] = dot(Zi, Pt * Zi) + Hd[i]
            Ki[:, i, t] = Pt * Zi
            if Fi[i, t] > kalman_tol
                a[:, t] = a[:, t] + Ki[:, i, t] * v[i, t] / Fi[i, t]
                Pt = Pt - Ki[:, i, t] * Ki[:, i, t]' / Fi[i, t]
                Pt = (Pt + Pt') / 2
            end
        end
        a1[:, t+1] = mv(T, a[:, t])
        QQt = QQ_at(t)
        P[:, :, t+1] = TPT(Pt) + QQt
        P[:, :, t+1] = (P[:, :, t+1] + P[:, :, t+1]') / 2
        Pf = P[:, :, t+1]
        aK[1, :, t+1] = a1[:, t+1]
        for j in 0:nk-1
            if want_PK
                j > 0 && (Pf = TPT(Pf) + QQt)
                PK[j+1, :, :, t+1+j] = Pf
            end
            j > 0 && (aK[j+1, :, t+1+j] = mv(T, aK[j, :, t+j]))
        end
        t += 1
    end
    P1[:, :, t] = P[:, :, t]

    # ---- filter decomposition (missing_DiffuseKalmanSmootherH3_Z)
    decomp = nothing
    if want_decomp
        rr = size(R, 2)
        decomp = zeros(nk, mm, rr, smpl + nk)
        ZRQinv = inv(Z * QQ * Z')
        for t in (d == 0 ? 1 : d + 1):smpl          # Dynare: max(d,1):smpl; at t = d (diffuse) its iF / Fi are 0, no contribution
            ri_d = zeros(mm)
            for i in reverse(di[t])
                if Fi[i, t] > kalman_tol
                    Zi = Z[i, :]
                    ri_d = Zi / Fi[i, t] * v[i, t] + ri_d - Zi * (dot(Ki[:, i, t], ri_d) / Fi[i, t])
                end
            end
            eta = QRt * ri_d
            AAA = P1[:, :, t] * Z' * ZRQinv * Z * R
            Ttok = Matrix{Float64}(I, mm, mm)
            for h in 1:nk
                BBB = Ttok * AAA
                for j in 1:rr
                    decomp[h, :, j, t+h] = eta[j] * BBB[:, j]
                end
                Ttok = T * Ttok
            end
        end
    end

    # ---- backward pass
    alphahat = zeros(mm, smpl)
    etahat = zeros(size(Q, 1), smpl)
    V = want_V ? zeros(mm, mm, smpl) : nothing
    V0 = nothing
    alphahat0 = nothing
    ri = zeros(mm)
    Ni = zeros(mm, mm)
    for t in smpl:-1:d+1
        for i in reverse(di[t])
            if Fi[i, t] > kalman_tol
                Zi = Z[i, :]
                Li = Id - Ki[:, i, t] * Zi' / Fi[i, t]
                ri = Zi / Fi[i, t] * v[i, t] + mtv(Li, ri)
                want_V && (Ni = Zi * Zi' / Fi[i, t] + tAB(Li, Ni, Li))
            end
        end
        alphahat[:, t] = a1[:, t] + mv(P1[:, :, t], ri)
        etahat[:, t] = mv(QRt_at(t), ri)
        ri = mtv(T, ri)
        if want_V
            V[:, :, t] = P1[:, :, t] - XNX(P1[:, :, t], Ni)
            Ni = tAB(T, Ni, T)
        end
    end
    if d == 0
        alphahat0 = ainit + mv(Pinit, ri)
        want_V && (V0 = Pinit - XNX(Pinit, Ni))
    else
        r0, r1 = ri, zeros(mm)
        N0, N1, N2 = Ni, zeros(mm, mm), zeros(mm, mm)
        for t in d:-1:1
            for i in reverse(di[t])
                Zi = Z[i, :]
                if Finf[i, t] > dk_tol
                    Kf, Ks = Kinf[t][:, i], Kstar[t][:, i]
                    Li = Id - Kf * Zi' / Finf[i, t]
                    L0 = (Kf * (Fstar[i, t] / Finf[i, t]) - Ks) * Zi' / Finf[i, t]
                    r1 = Zi * v[i, t] / Finf[i, t] + L0' * r0 + Li' * r1
                    r0 = Li' * r0
                    if want_V
                        zz = Zi * Zi'
                        N2 = (-zz / Finf[i, t]^2 * Fstar[i, t] + Li' * N2 * Li + Li' * N1 * L0 + L0' * N1' * Li + L0' * N0 * L0)
                        N1 = zz / Finf[i, t] + Li' * N1 * Li + L0' * N0 * Li
                        N0 = Li' * N0 * Li
                    end
                elseif Fstar[i, t] > kalman_tol
                    Ks = Kstar[t][:, i]
                    Li = Id - Ks * Zi' / Fstar[i, t]
                    r0 = Zi / Fstar[i, t] * v[i, t] + Li' * r0
                    if want_V
                        N0 = Zi * Zi' / Fstar[i, t] + Li' * N0 * Li
                        dynare_bug("smoother-univariate-uncertainty", compat) || (N1 = N1 * Li)     # Dynare keeps N_1 fixed here
                    end
                end
            end
            Ps, Pi = Pstar_pred[t], Pinf_pred[t]
            alphahat[:, t] = a1[:, t] + Ps * r0 + Pi * r1
            etahat[:, t] = QRt_at(t) * r0
            if want_V
                x = Pi * N1 * Ps
                V[:, :, t] = Ps - Ps * N0 * Ps - x' - x - Pi * N2 * Pi
            end
            r0, r1 = Tt * r0, Tt * r1
            want_V && ((N0, N1, N2) = (Tt * N0 * T, Tt * N1 * T, Tt * N2 * T))
        end
        alphahat0 = ainit + Pstar_init * r0 + Pinf_init * r1
        if want_V
            x = Pinf_init * N1 * Pstar_init
            V0 = Pstar_init - Pstar_init * N0 * Pstar_init - x' - x - Pinf_init * N2 * Pinf_init
        end
    end
    (d == smpl && diffuse) && @warn "the diffuse filter never left the diffuse phase: the data do not identify the initial conditions of the non-stationary variables"
    (alphahat=alphahat, etahat=etahat, updated=a, P=P1, aK=aK, PK=PK, V=V, V0=V0, d=d, alphahat0=alphahat0, decomp=decomp)
end

# ====================================================================== parameter sets
"""
    prior_mode(prior) -> Vector

Mode of each prior (Dynare's `bayestopt_.p5`, `compute_prior_mode.m` as called by `set_prior.m`); NaN for a uniform prior,
as in Dynare.
"""
function prior_mode(prior::Prior)
    out = fill(NaN, length(prior))
    for i in eachindex(prior.shape)
        sh, a, b, lo, hi = prior.shape[i], prior.p6[i], prior.p7[i], prior.p3[i], prior.p4[i]
        if sh == 1
            mo = if a > 1 && b > 1
                (a - 1) / (a + b - 2)
            elseif a < 1 && b < 1
                0.0                                     # two modes, 0 and 1: Dynare keeps the first
            elseif (a < 1 && b > 1 - eps()) || (abs(a - 1) < 2eps() && b > 1)
                0.0
            elseif (a > 1 && b < 1 + eps()) || (abs(a - 1) < 2eps() && b < 1)
                1.0
            else
                0.5
            end
            out[i] = mo * (hi - lo) + lo
        elseif sh == 2
            out[i] = (a < 1 ? 0.0 : (a - 1) * b) + lo
        elseif sh == 3
            out[i] = prior.p1[i]
        elseif sh == 4
            out[i] = 1 / sqrt((b + 1) / a) + lo
        elseif sh == 6
            out[i] = a / (b + 2) + lo
        elseif sh == 8
            out[i] = (a <= 1 ? 0.0 : b * ((a - 1) / a)^(1 / a)) + lo
        end
    end
    out
end

function _median_(x)
    s = sort(x)
    n = length(s)
    iseven(n) ? (s[n÷2] + s[n÷2+1]) / 2 : s[(n+1)÷2]
end

"""
    parameter_vector(est, parameter_set; mode=nothing, mcmc=nothing) -> Vector

The estimated-parameter vector Dynare's `evaluate_smoother` uses for `parameter_set`: `mode` (a `ModeResult` or a vector) for
`posterior_mode` / `mle_mode`, `mcmc` (an `MCMCResult`: mean / median of the draws kept after `mh_drop`, or a vector) for
`posterior_mean` / `posterior_median`, the priors for `prior_mean` / `prior_mode`.
"""
function parameter_vector(est::Estimation, pset::AbstractString; mode=nothing, mcmc=nothing)
    asvec(x, what) = x === nothing ? throw(SmootherError("parameter_set=$(repr(pset)): pass $what")) : Vector{Float64}(x isa ModeResult ? x.x : x)
    bayes = is_bayesian(est.prior)
    if pset in ("posterior_mode", "mle_mode")
        (pset == "mle_mode") == bayes && throw(SmootherError("parameter_set=$(repr(pset)) does not fit $(bayes ? "a Bayesian" : "a maximum-likelihood") estimation"))
        return asvec(mode, "mode=<ModeResult from posterior_mode(est)> or mode=<vector>")
    elseif pset in ("posterior_mean", "posterior_median")
        bayes || throw(SmootherError("parameter_set=$(repr(pset)) needs priors"))
        if mcmc isa MCMCResult
            kept = kept_draws(mcmc)
            return pset == "posterior_mean" ? vec(sum(kept; dims=1)) ./ size(kept, 1) : [_median_(kept[:, j]) for j in axes(kept, 2)]
        end
        return asvec(mcmc, "mcmc=<MCMCResult from sample_posterior(est)> or mcmc=<vector>")
    elseif pset in ("prior_mean", "prior_mode")
        bayes || throw(SmootherError("parameter_set=$(repr(pset)) needs priors"))
        x = pset == "prior_mean" ? copy(est.prior.p1) : prior_mode(est.prior)
        if !all(isfinite, x)
            bad = est.names[.!isfinite.(x)]
            throw(SmootherError("parameter_set=$(repr(pset)) is not defined for $bad (Dynare's mode of a uniform prior is NaN and its smoother then fails too)"))
        end
        return x
    end
    throw(SmootherError("unknown parameter_set $(repr(pset))"))
end

# ====================================================================== model-side inputs
_statements_of(m::Model, kind) = [st for st in executed(m) if get(st, "statementName", "") == kind]

"""
The `observation_trends` blocks that count: the last one. Dynare's driver resets `options_.trend_coeff` instead of `trend_coeffs`, so an
observed variable that only an earlier block lists keeps its trend (`observation-trends-not-reset`).
"""
function _trend_blocks(m::Model, replicate)
    blocks = _statements_of(m, "observation_trends")
    length(blocks) < 2 && return blocks
    listed(st) = keys(get_or(st, "trends", Dict{String,Any}()))
    kept = listed(blocks[end])
    all(st -> all(in(kept), listed(st)), blocks[1:end-1]) && return blocks[end:end]
    dynare_bug("observation-trends-not-reset", replicate) ? blocks : blocks[end:end]
end

"Slopes of the `observation_trends` block in `varobs` order (`compute_trend_coefficients.m`); `nothing` without a block."
function _trend_coefficients(m::Model, varobs, params, replicate=_model_replicate_bugs(m))
    blocks = _trend_blocks(m, replicate)
    isempty(blocks) && return nothing
    coeff = zeros(length(varobs))
    locals = Dict{String,Float64}(zip(m.param_names, params))
    for st in blocks
        tr = get_or(st, "trends", Dict{String,Any}())
        unknown = [v for v in keys(tr) if !(v in varobs)]
        isempty(unknown) || throw(SmootherError("observation_trends on non-observed variable(s) $unknown"))
        for (v, e) in tr
            coeff[findfirst(==(v), varobs)] = Float64(_value(m, e; locals=locals))
        end
    end
    coeff
end

"""
Deviation of the period-0 state set by a `filter_initial_state` block (zero elsewhere); `nothing` without a block. Only state
variables are used, as in Dynare.
"""
_initial_state(m::Model, sol::FirstOrderSolution, params, loglinear) = _fis_state(m, sol.state_var, sol.ys, params, loglinear)
function _fis_state(m::Model, state_var, ys, params, loglinear)
    blocks = _statements_of(m, "filter_initial_state")
    isempty(blocks) && return nothing
    a = zeros(m.n_endo)
    states = Set(state_var)
    locals = Dict{String,Float64}(zip(m.param_names, params))
    for st in blocks, d in get_or(st, "states", [])
        lag = Int(get(d, "lag", 0))
        i = m.ie[d["var"]]
        if lag < 0
            # FilterInitialStateStatement::writeOutput: a lagged endogenous variable is replaced by its auxiliary variable (searchAuxiliaryVars)
            k = findfirst(a -> get(a, "type", 0) == 1 && Int(a["orig_index"]) == i && Int(a["orig_lead_lag"]) == lag, get_or(m.raw, "aux_vars", []))
            k === nothing && throw(SmootherError("filter_initial_state: internal error, no auxiliary variable for $(d["var"])($lag)"))
            i = Int(get_or(m.raw, "aux_vars", [])[k]["endo_index"])
        elseif lag > 0
            throw(SmootherError("filter_initial_state on a lead variable is not supported"))
        end
        i in states || continue
        val = Float64(_value(m, rstrip(string(d["value"]), ';'); locals=locals))
        a[i] = loglinear ? _mlog(val) - ys[i] : val - ys[i]
    end
    a
end

"Which of the state variables `state_var` (declaration indices) a filter_initial_state block names, as a mask over all variables. The entries are those of `_fis_state`."
function _fis_named(m::Model, state_var)
    out = falses(m.n_endo)
    for st in _statements_of(m, "filter_initial_state"), d in get_or(st, "states", [])
        lag, i = Int(get(d, "lag", 0)), m.ie[d["var"]]
        if lag < 0
            aux = get_or(m.raw, "aux_vars", [])
            i = Int(aux[findfirst(a -> get(a, "type", 0) == 1 && Int(a["orig_index"]) == i && Int(a["orig_lead_lag"]) == lag, aux)]["endo_index"])
        end
        i in state_var && (out[i] = true)
    end
    out
end

const _FROM_ESTIMATION = ("datafile", "first_date", "first_period", "xls_sheet", "xls_range", "first_obs", "nobs", "prefilter", "loglinear", "logdata", "presample", "lik_init",
    "diffuse_filter", "kalman_algo", "kalman_tol", "diffuse_kalman_tol", "Harvey_scale_factor", "qz_criterium", "heteroskedastic_filter",
    "lyapunov_fp", "lyapunov_fixed_point_tol", "skewed_kalman.prune_tol", "skewed_kalman.mvnlogcdf", "skewed_kalman.rank_deficiency_transform")

"select_qz_criterium_value.m"
function _select_qz(m::Model, lik_init, user_qz)
    qz = user_qz === nothing ? solver_option(m, "qz_criterium", nothing) : user_qz
    qz = qz === nothing ? nothing : Float64(qz)
    if qz === nothing
        return lik_init == 1 ? 1 - 1e-6 : 1 + 1e-6
    elseif lik_init == 1
        qz > 1 - eps() && throw(SmootherError("option qz_criterium is too large for estimating a stationary model. If your model contains unit roots, use option diffuse_filter"))
        return qz
    end
    qz <= 1 ? 1 + 1e-6 : qz
end

_blkdiag(A, B) = [A zeros(size(A, 1), size(B, 2)); zeros(size(B, 1), size(A, 2)) B]

# ====================================================================== the smoother
"""
    smooth(m::Model, data=nothing; sol=nothing, estimation=nothing, theta=nothing, mode=nothing, mcmc=nothing, options...) -> SmootherResult

Kalman filter and smoother of a first-order model (Dynare's `calib_smoother` and `evaluate_smoother`).

`data`: a matrix (columns in `varobs` order), a `Dict` of series or a file name; default the `datafile` option (relative to the
`.mod` file's folder). `sol`: a first-order solution (computed if omitted; calibration only).

Parameters used: the model's current calibration (`parameter_set="calibration"`). With `estimation=` (an `Estimation` of the same
model): `theta=vector` (ordered as `estimation.names`, mapped into structural parameters, shock standard deviations and
measurement-error parameters as `set_all_parameters`), or `parameter_set=` `"posterior_mode"` / `"mle_mode"` (with
`mode=posterior_mode(est)` or a vector), `"posterior_mean"` / `"posterior_median"` (with `mcmc=sample_posterior(est)` or a vector),
`"prior_mean"`, `"prior_mode"`. The model object is never modified.

Options are Dynare's and default to those of the file's `estimation` / `calib_smoother` statements (merged in file order);
keywords take precedence: `datafile first_obs nobs prefilter loglinear logdata diffuse_filter lik_init (1, 2, 3) Harvey_scale_factor
kalman_algo (0-4) filtered_vars filter_step_ahead filter_covariance smoothed_state_uncertainty kalman_tol diffuse_kalman_tol
qz_criterium varobs`. `presample` is accepted and has no effect on the smoother (as in Dynare). Options of Dynare's
statement that the code does not act on give one warning; ones that would change the numbers raise a `SmootherError`.

Blocks of the file: `observation_trends` (linear trends removed from the data, demeaned under `prefilter`; returned in `Trend` /
`TrendCoeffs`), `filter_initial_state` (the filter starts from the given state; stationary initialisations only).

For a model with `occbin_constraints`, the OccBin smoother runs after the linear one (Dynare's occbin.DSGE_smoother, or the
inversion filter with `smoother_inversion_filter`); `res.occbin` holds its output and `occbin=Dict(...)` overrides OccBin options
(src/occbin_estimation.jl).

`replicate_dynare_bugs=true` reproduces Dynare 7.2's defects instead of correcting them (see the head of this file):
the multivariate diffuse smoother (`kalman_algo=3`) when a period of the diffuse phase has no observation or a zero `F_inf`,
and the `filter_initial_state` centring of `Init_State`.
"""
smooth(m::Model, data=nothing; kw...) = _smooth(m, data, _kwdict(values(kw)))
# One compiled body for every combination of options: the keywords are collected in a dictionary first (a method with many keywords is compiled
# again for each set of names and types it is called with, a second or more each time).
function _kwdict(@nospecialize(nt::NamedTuple))
    d = Dict{String,Any}()
    for (i, k) in enumerate(fieldnames(typeof(nt)))
        d[String(k)] = getfield(nt, i)
    end
    d
end
function _smooth(m::Model, @nospecialize(data), kw::Dict{String,Any})
    if haskey(kw, "data")                   # the data of the `data` command (series=...) come as a keyword from the statement drivers
        data === nothing || throw(SmootherError("the data are given twice"))
        data = pop!(kw, "data")
    end
    isempty(m.occbin_constraints) ? _smooth_linear(m, data, kw) : _occbin_smooth(m, data, kw)
end
function _smooth_linear(m::Model, @nospecialize(data), o::Dict{String,Any})
    named = Any[pop!(o, k, d) for (k, d) in (("sol", nothing), ("estimation", nothing), ("theta", nothing), ("mode", nothing), ("mcmc", nothing), ("reuse", nothing), ("no_init_states", false))]
    _smooth_linear_body(m, data, named..., o)
end
function _smooth_linear_body(m::Model, @nospecialize(data), @nospecialize(sol), @nospecialize(estimation), @nospecialize(theta), @nospecialize(mode),
                             @nospecialize(mcmc), @nospecialize(reuse), no_init_states::Bool, user::Dict{String,Any})
    est = estimation
    given_sample = haskey(user, "first_obs") || haskey(user, "nobs")
    kw_qz = Dict{String,Any}(k => v for (k, v) in user if k == "qz_criterium" && v !== nothing)
    if est !== nothing
        est.model === m || est.model.endo_names == m.endo_names || throw(SmootherError("estimation= was built for another model"))
        for k in _FROM_ESTIMATION
            haskey(user, k) || (haskey(est.options, k) && est.options[k] !== nothing && (user[k] = est.options[k]))
        end
    end
    # DSGE-VAR: dynare_estimation_init.m builds dataset_ with makedataset(options_, dsge_var*dsge_varlag): the sample starts dsge_varlag
    # observations before first_obs, and the smoother after the estimation runs on that extended sample (nobs + dsge_varlag periods)
    if est !== nothing && reuse === nothing && dsge_var_active(est) && !given_sample
        nl = Int(est.options["dsge_varlag"])
        user["first_obs"] = Int(user["first_obs"]) - nl
        user["nobs"] = est.nobs + nl
    end
    (est !== nothing && data === nothing && reuse === nothing && haskey(est.options, "_data_source")) && (data = est.options["_data_source"])
    reuse === nothing || (est = nothing)
    opts = _resolve_options(m, user)
    isempty(m.exo_names) && throw(SmootherError("the model has no shocks"))
    varobs = opts["varobs"] === nothing ? copy(m.varobs) : String.(opts["varobs"])
    isempty(varobs) && throw(SmootherError("no observed variables: declare varobs or pass varobs=[...]"))
    for v in varobs
        haskey(m.ie, v) || throw(SmootherError("observed variable $v is not an endogenous variable"))
    end
    n, nx, pp = m.n_endo, m.n_exo, length(varobs)
    mf = Int[m.ie[v] for v in varobs]
    loglinear = opts["loglinear"]
    pset = opts["parameter_set"]
    lik_init = opts["lik_init"]
    algo = opts["kalman_algo"]
    _check_skewed_smoother(m, opts)                               # src/results_skew.jl
    if opts["diffuse_filter"] || algo in (3, 4)
        lik_init == 2 && throw(SmootherError("options diffuse_filter, lik_init and/or kalman_algo have contradictory settings"))
        lik_init = 3
    end
    lik_init in (1, 2, 3, 4, 5) || throw(SmootherError("lik_init=$lik_init is not a Dynare initialization approach (1 to 5)"))
    algo in (0, 1, 2, 3, 4, 5) || throw(SmootherError("kalman_algo=$algo is not implemented"))
    skewed = algo == 5 && lik_init != 3                          # (with lik_init = 3 DsgeSmoother.m runs the Gaussian diffuse smoother)
    algo == 5 && !skewed && size(skew_table(m), 1) > 0 && _warn_skewness_ignored(m, "calib_smoother with diffuse_filter")
    qz = (est !== nothing && !haskey(kw_qz, "qz_criterium") && lik_init == est.options["lik_init"]) ? est.options["qz_criterium"] :
         _select_qz(m, lik_init, get(kw_qz, "qz_criterium", nothing))

    # ---- parameters (Dynare's set_all_parameters when a vector is used)
    if reuse !== nothing
        sol, Q, Hme, theta, pset = reuse.solution, reuse.Sigma_e, reuse.me_cov, reuse.theta, reuse.parameter_set
    else
        if theta === nothing && pset != "calibration"
            est === nothing && throw(SmootherError("parameter_set=$(repr(pset)) needs estimation=<Estimation> (or pass the vector with theta=...)"))
            theta = parameter_vector(est, pset; mode=mode, mcmc=mcmc)
        elseif theta !== nothing
            est === nothing && throw(SmootherError("theta= needs estimation=<Estimation> to map the vector into the model"))
            haskey(user, "parameter_set") || (pset = "theta")
        end
        if theta !== nothing
            sol === nothing || throw(SmootherError("sol= cannot be combined with a parameter vector"))
            varobs == est.varobs || throw(SmootherError("varobs differs from the observed variables of the estimation"))
            theta = Vector{Float64}(theta)
            length(theta) == length(est.names) || throw(SmootherError("theta has $(length(theta)) entries for the $(length(est.names)) estimated parameters"))
            Q, Hme = covariances(est, theta)
            sol = _first_order_checked(m, model_params(est, theta), qz, loglinear, lik_init)
        else
            Q = Matrix{Float64}(m.Sigma_e)
            extra = sort([v for v in keys(m.measurement_errors) if !(v in varobs)])
            isempty(extra) || throw(SmootherError("measurement error declared on non-observed variable(s) $extra"))
            Hme = me_H(m, varobs)
            if sol === nothing
                sol = _first_order_checked(m, nothing, qz, loglinear, lik_init)
            elseif sol.loglinear != loglinear
                throw(SmootherError("sol= was computed with loglinear=$(sol.loglinear), the smoother asks for loglinear=$loglinear"))
            end
        end
    end
    opts["parameter_set"] = pset
    # estimate_initial_states_endogenous_prior: the period-0 state is the 'init' entries of theta, without uncertainty (DsgeSmoother.m, lik_init = 2,
    # Harvey_scale_factor = 0: a_initial = [a_0 T*a_0] and Pstar = cat(3, 0, R*Q*R'))
    endo_init = est !== nothing && reuse === nothing && theta !== nothing && !isempty(est.groups.i) && !no_init_states
    if endo_init
        (lik_init != 2 || opts["Harvey_scale_factor"] != 0 || !(algo in (0, 1, 2))) &&
            throw(SmootherError("estimated initial states need lik_init=2, Harvey_scale_factor=0 and kalman_algo 0, 1 or 2"))
        _flag(_unwrap1(opts["heteroskedastic_filter"])) && throw(SmootherError("estimated initial states with heteroskedastic_filter are not supported"))
    end
    params = Vector{Float64}(sol.params)
    ys_level = Vector{Float64}(sol.steady_state)
    const_all = copy(sol.ys)                   # log steady state under loglinear (for the variables that are logged)
    G, Hs = Matrix{Float64}(sol.G), Matrix{Float64}(sol.H)

    # ---- data (Dynare's makedataset)
    first = opts["first_obs"]
    if reuse !== nothing
        j = something(opts["nobs"], size(reuse.sample, 1))
        j <= size(reuse.sample, 1) || throw(SmootherError("nobs=$j exceeds the sample of the result being re-run"))
        obs = reuse.sample[1:j, :]
        first = reuse.first_obs
    else
        src = data === nothing ? opts["datafile"] : data
        src === nothing && throw(SmootherError("no data: pass data=... or a datafile option"))
        raw = try
            _load_data_once(m, src, varobs; xls_sheet=_unwrap1(opts["xls_sheet"]), xls_range=_unwrap1(opts["xls_range"]))
        catch e
            e isa EstimationError ? throw(SmootherError(e.msg)) : rethrow()
        end
        if loglinear && !opts["logdata"]
            any(x -> !isnan(x) && x <= 0, raw) && throw(SmootherError("loglinear without logdata: the data contain non-positive values"))
            raw = _mlog.(raw)
        end
        nob = opts["nobs"] === nothing ? size(raw, 1) - first + 1 : opts["nobs"]
        (first < 1 || nob < 1 || first - 1 + nob > size(raw, 1)) &&
            throw(SmootherError("first_obs=$first, nobs=$nob do not fit the $(size(raw, 1)) observations in the data"))
        obs = raw[first:first+nob-1, :]
        first = _first_period(opts)            # from here on: what the trends and the periods of heteroskedastic_shocks count from
    end
    smpl = size(obs, 1)
    obs_const = const_all[mf]
    prefilter = opts["prefilter"] == 1
    if prefilter
        any(c -> abs(c) > 1e-9, const_all[mf]) &&
            throw(SmootherError("prefilter=1 is inconsistent with observed variables that have a non-zero steady state (same check as Dynare)"))
        obs_const = Float64[(c = filter(!isnan, obs[:, j]); isempty(c) ? 0.0 : _ssum(c) / length(c)) for j in 1:pp]
    end
    trend_coeff = _trend_coefficients(m, varobs, params, opts["replicate_dynare_bugs"])
    with_trend = trend_coeff !== nothing
    trend_coeff === nothing && (trend_coeff = zeros(pp))
    trend = collect(Float64, first:first+smpl-1) * trend_coeff'              # (T, pp)
    prefilter && (trend = trend .- sum(trend; dims=1) ./ smpl)
    Yd = permutedims(obs .- obs_const' .- trend)                           # (pp, T), deviations
    di = [findall(!isnan, Yd[:, t]) for t in 1:smpl]

    # ---- state space and initial conditions
    Z = zeros(pp, n)
    for (i, k) in enumerate(mf)
        Z[i, k] = 1.0
    end
    Hdiagonal = all(abs.(Hme .- Diagonal(diag(Hme))) .< 1e-14)
    ktol, dtol = opts["kalman_tol"], opts["diffuse_kalman_tol"]
    compat = opts["replicate_dynare_bugs"]
    Pstar = Pinf = nothing
    known_start = false
    ST, R1, Qx, Zx = G, Hs, Q, Z
    expanded = false
    if skewed
    elseif lik_init == 1
        algo = algo == 2 ? 2 : 1
        if octave_exact() && !opts["lyapunov_fp"] && size(G, 1) == m.n_endo && ndims(Q) == 2
            # DsgeSmoother.m: Pstar = lyapunov_solver(T, R, Q, options_) on the decision-rule-ordered T and R, in Octave's arithmetic
            po = collect(Int, dr_ordering(m.lead_lag_incidence)[1])
            Gd, Hd = Matrix{Float64}(G[po, po]), Matrix{Float64}(Hs[po, :])
            Pd = lyapunov_solver(Gd, Hd, Matrix{Float64}(Q), omtimes(omtimes(Hd, Matrix{Float64}(Q)), Hd; tb=true);
                                 db=opts["lyapunov_db"], srs=opts["lyapunov_srs"], doubling_tol=opts["lyapunov_doubling_tol"], qz_criterium=qz,
                                 lyapunov_complex_threshold=Float64(solver_option(m, "lyapunov_complex_threshold", 1e-15)), oct=true)
            Pstar = Pd[invperm(po), invperm(po)]
        else
        Pstar = lyapunov_solver(Matrix{Float64}(G), Matrix{Float64}(Hs), Matrix{Float64}(Q), Matrix{Float64}(Hs * Q * Hs');
                                db=opts["lyapunov_db"], srs=opts["lyapunov_srs"], doubling_tol=opts["lyapunov_doubling_tol"], qz_criterium=qz,
                                fp=opts["lyapunov_fp"], fp_tol=opts["lyapunov_fixed_point_tol"], fp_state=opts["lyapunov_fp"] ? lyapunov_fp_state(m) : nothing,
                                lyapunov_complex_threshold=Float64(solver_option(m, "lyapunov_complex_threshold", 1e-15)), oct=false)
        end
    elseif lik_init == 2
        algo = algo == 2 ? 2 : 1
        # Harvey_scale_factor = 0 (DsgeSmoother.m): the period-0 state is known, Pstar = cat(3, 0, R*Q*R')
        known_start = opts["Harvey_scale_factor"] == 0
        Pstar = known_start ? Matrix{Float64}(Hs * Q * Hs') : opts["Harvey_scale_factor"] * Matrix{Float64}(I, n, n)
        opts["smoother_redux"] && !known_start && (Pstar = _redux_pstar(m, mf, G, Hs, Q, (T, R) -> opts["Harvey_scale_factor"] * Matrix{Float64}(I, size(T)...); replicate=compat))
    elseif lik_init == 4
        # DsgeSmoother.m: Pstar = kalman_steady_state(T', R*Q*R', build_selection_matrix(mf,np,vobs)', H) (no fall-back to lik_init=1 here)
        algo = algo == 2 ? 2 : 1
        Pstar = try
            _kalman_steady_state(G, Hs, Q, mf, Hme)
        catch e
            e isa InterruptException && rethrow()
            throw(SmootherError("lik_init=4: " * (e isa ErrorException ? e.msg : sprint(showerror, e))))
        end
    elseif lik_init == 5
        algo = algo == 2 ? 2 : 1
        pstar5(Tm, Rm) = _lik_init5_pstar(Matrix{Float64}(Tm), Matrix{Float64}(Rm), Matrix{Float64}(Q), opts["Harvey_scale_factor"],
                (Tt, Rt, Qt) -> lyapunov_solver(Tt, Rt, Qt, Rt * Qt * Rt'; db=opts["lyapunov_db"], srs=opts["lyapunov_srs"], doubling_tol=opts["lyapunov_doubling_tol"],
                                qz_criterium=qz, fp=opts["lyapunov_fp"], fp_tol=opts["lyapunov_fixed_point_tol"],
                                fp_state=opts["lyapunov_fp"] ? lyapunov_fp_state(m) : nothing,
                                lyapunov_complex_threshold=Float64(solver_option(m, "lyapunov_complex_threshold", 1e-15)), oct=false); smoother=true)
        Pstar = opts["smoother_redux"] ? _redux_pstar(m, mf, G, Hs, Q, pstar5; replicate=compat) : pstar5(G, Hs)
    else
        my_mf = mf
        if algo != 4
            algo = 3
        elseif !Hdiagonal                   # Dynare augments the state vector (Section 6.4.3 of Durbin and Koopman 2012)
            expanded = true
            ST, Qx, R1, Zx = _blkdiag(G, zeros(pp, pp)), _blkdiag(Q, Hme), _blkdiag(Hs, Matrix{Float64}(I, pp, pp)), [Z Matrix{Float64}(I, pp, pp)]
            my_mf = findall(vec(any(Zx .!= 0; dims=1)))
        end
        Pstar, Pinf = _pinf_pstar_dr(m, my_mf, ST, R1, Qx, qz; sorted_obs=expanded)
    end
    a_init = _initial_state(m, sol, params, loglinear)
    a_pred = a_zero = nothing
    if a_init !== nothing && any(!iszero, a_init) && !skewed
        a_pred = G * a_init
        # diffuse filter: DsgeSmoother.m passes T*a0 and missing_DiffuseKalmanSmootherH1_Z.m (a(:,1) = T*a(:,1) in its diffuse step, a0 = a_initial)
        # applies the transition matrix a second time (a Dynare 7.2 bug: T*T*a0 as the first forecast, T*a0 as the period-0 state);
        # corrected by default (T*a0 and a0), reproduced under replicate_dynare_bugs
        a_zero = dynare_bug("filter-initial-state", compat) ? a_pred : a_init
    end
    P0_init = nothing
    if endo_init || known_start
        endo_init && (a_init = _init_state_deviation(est, theta, const_all))           # log(dr.ys) under loglinear
        a_init === nothing && (a_init = zeros(n))
        a_pred = G * a_init
        a_zero = a_init
        P0_init = zeros(n, n)
    end
    if lik_init == 4 && !skewed && P0_init === nothing
        P0_init = _smoothed_start(Pstar, G, mf, Hme, compat)
        # the reduced smoother takes Pstar for the covariance of period 0 when it rebuilds the variables that depend on the lagged states
        P0_init === nothing && opts["smoother_redux"] && (Pstar = _redux_pstar(m, mf, G, Hs, Q, (T, R) -> (k = _redux_states(m, mf); Pstar[k, k]); replicate=compat))
    end
    fsa = opts["filter_step_ahead"]
    nk = isempty(fsa) ? 1 : maximum(fsa)
    want_V, want_PK = opts["smoothed_state_uncertainty"], opts["filter_covariance"]
    want_decomp = _flag(_unwrap1(opts["filter_decomposition"]))
    want_decomp && isempty(fsa) && (want_decomp = false)         # stored only with filter_step_ahead (store_smoother_results.m)

    # heteroskedastic_filter (src/heteroskedastic.jl): time-varying Q, multivariate smoother only
    het = _flag(_unwrap1(opts["heteroskedastic_filter"]))
    harr = het ? heteroskedastic_arrays(m, smpl, first; first_date=opts["first_date"]) : nothing
    Qs = het ? heteroskedastic_qvec(Q, harr...) : Q
    # what the first prediction lacks. Where the smoother starts with diffuse periods it moves the state of period 0 forward with the shocks of period 1 itself.
    # The state of period 0 keeps the covariance `Pstar`
    steps_itself = Pinf !== nothing && _rank_(Zx * Pinf * Zx', dtol) > 0
    first_period = het && !skewed && !steps_itself ? heteroskedastic_first_period(Hs, Q, Qs, known_start ? nothing : compat) : nothing     # (known state: DsgeSmoother.m has Q(:,:,1))
    P1st, P0st = Pstar, P0_init
    guess = lik_init in (2, 5) && !known_start
    block = sort(union(sol.state_var, collect(Int, mf)))                      # the variables of the likelihood's filter
    if first_period !== nothing
        P1st = copy(Pstar); P1st[1:n, 1:n] = add_first_period(Pstar[1:n, 1:n], first_period, Hs, Q, guess, block)
        P0_init === nothing && (P0st = Pstar)
    end
    out = skewed ? _smooth_skewed(m, opts, est, theta, sol, G, Hs, Matrix{Float64}(Q), Matrix{Float64}(Hme), Yd, mf, params, loglinear, lik_init, qz) : nothing
    if algo in (1, 3)
        _singular_f!(false)
        out = _smoother_multivariate_dr(m, G, Z, Hs, Qs, Hme, Pinf, P1st, Yd, di, nk, ktol, dtol, want_V, want_PK, compat, a_pred, a_zero; want_decomp, P0=P0st)
        if out === nothing
            # DsgeSmoother.m: stochastic singularity in a stationary period is an error (print_info) unless
            # use_univariate_smoother_if_singularity_is_detected is set (or noprint)
            if _singular_f() && !_flag(_unwrap1(opts["use_univariate_smoother_if_singularity_is_detected"])) && !_flag(_unwrap1(opts["noprint"]))
                throw(SmootherError("Kalman filter: F is singular in stationary period. Stochastic singularity detected. " *
                                    "(set use_univariate_smoother_if_singularity_is_detected to switch to the univariate smoother)"))
            end
            algo += 1                              # Dynare: switch to the univariate filter
        end
    end
    if out === nothing
        if !Hdiagonal && !expanded
            expanded = true
            Zx = [Z Matrix{Float64}(I, pp, pp)]
            ST = _blkdiag(G, zeros(pp, pp))
            Qx = _blkdiag(Q, Hme)
            R1 = _blkdiag(Hs, Matrix{Float64}(I, pp, pp))
            if algo == 4
                Pstar, Pinf = _pinf_pstar_dr(m, mf, ST, R1, Qx, qz)
            else
                Pstar = _blkdiag(Pstar, Hme)
                Pinf === nothing || (Pinf = _blkdiag(Pinf, zeros(pp, pp)))
            end
        end
        Hd = expanded ? zeros(pp) : diag(Hme)
        ap = a_pred === nothing ? nothing : (expanded ? vcat(a_pred, zeros(pp)) : a_pred)
        az = a_zero === nothing ? nothing : (expanded ? vcat(a_zero, zeros(pp)) : a_zero)
        if het && expanded && size(Qx, 1) > size(Q, 1)
            # lik_init = 3 with kalman_algo = 4 and correlated measurement errors: DsgeSmoother.m expands Q = blkdiag(Q, H) first and then
            # calls get_Qvec_heteroskedastic_filter on the expanded matrix (the shock scalings act on its first n_exo rows and columns)
            Qx = heteroskedastic_qvec(Qx, harr...)
        elseif het && expanded                   # DsgeSmoother.m: Q(:,:,k) = blkdiag(Qvec(:,:,k), H) for every period
            Qx = zeros(size(Q, 1) + pp, size(Q, 1) + pp, size(Qs, 3))
            for kv in axes(Qs, 3)
                Qx[:, :, kv] = _blkdiag(Qs[:, :, kv], Hme)
            end
        elseif het
            Qx = Qs
        end
        # estimated initial states: P0 = Pstar(:,:,1) = 0 (blkdiag(0, H) when the measurement errors are in the state vector)
        P0u = P0_init === nothing ? nothing : (expanded ? _blkdiag(P0_init, Hme) : P0_init)
        P1st = Pstar
        if first_period !== nothing
            P1st = copy(Pstar); P1st[1:n, 1:n] = add_first_period(Pstar[1:n, 1:n], first_period, Hs, Q, guess, block)
            P0u === nothing && (P0u = Pstar)
        end
        out = _smoother_multivariate_dr(m, ST, Zx, R1, Qx, Hd, Pinf, P1st, Yd, di, nk, ktol, dtol, want_V, want_PK, compat, ap, az; want_decomp, P0=P0u, core=_smoother_univariate)
    end
    alphahat, etahat, updated, aK, Pout = out.alphahat, out.etahat, out.updated, out.aK, out.P
    PKout, Vout, V0out, alpha0 = out.PK, out.V, out.V0, out.alphahat0
    decomp = out.decomp
    eps = permutedims(Yd) .- permutedims(alphahat[mf, :])                 # NaN where the observation is missing
    if expanded && algo in (2, 4)
        k = 1:n
        eps = permutedims(etahat[end-pp+1:end, :])
        etahat = etahat[1:end-pp, :]
        alphahat, updated, alpha0 = alphahat[k, :], updated[k, :], alpha0[k]
        aK = aK[:, k, :]
        PKout === nothing || (PKout = PKout[:, k, k, :])
        decomp === nothing || (decomp = decomp[:, k, :, :])
        Pout = Pout[k, k, :]
        Vout === nothing || (Vout = Vout[k, k, :])
        V0out === nothing || (V0out = V0out[k, k])
    end

    # ---- Dynare's store_smoother_results
    alpha = permutedims(alphahat)                     # (T, n)
    upd = permutedims(updated)
    cst = repeat(const_all', smpl)
    for (i, k) in enumerate(mf)
        cst[:, k] .= obs_const[i]
    end
    full_trend = zeros(smpl, n)
    full_trend[:, mf] = trend
    step = zeros(n)
    step[mf] = trend_coeff
    sv, uv = alpha .+ cst .+ full_trend, upd .+ cst .+ full_trend
    fv = permutedims(aK[1, :, 2:smpl+1]) .+ cst .+ full_trend .+ step'
    kstep = kvar = kdec = nothing
    if !isempty(fsa)
        mx = maximum(fsa)
        kc = reshape(const_all, 1, n, 1)
        kstep = aK[fsa, :, :] .+ kc
        for (j, kk) in enumerate(fsa)                   # observed variables: constant and trend of the data
            hi = size(kstep, 3) - (mx - kk)
            for (i, k) in enumerate(mf)
                kstep[j, k, kk+1:hi] = aK[kk, k, kk+1:hi] .+ obs_const[i] .+ trend[:, i] .+ kk * trend_coeff[i]
            end
        end
        want_PK && (kvar = PKout[fsa, :, :, :])
        kdec = decomp === nothing ? nothing : decomp[fsa, :, :, :]
        decomp === nothing || isempty(m.occbin_constraints) || (opts["filter_decomposition_steps"] = decomp)      # oo_.occbin.linear_smoother.decomp has all steps
    end
    nm = m.endo_names
    cols(M, names) = Dict{String,Vector{Float64}}(v => M[:, i] for (i, v) in enumerate(names))
    me_present = any(!iszero, Hme) || _me_declared(m)             # store_smoother_results.m: `if ~isequal(M_.H,0)`, true for a matrix of zeros
    res = SmootherResult(
        endo_names=copy(nm), exo_names=copy(m.exo_names), varobs=varobs,
        SmoothedVariables=cols(sv, nm), UpdatedVariables=cols(uv, nm), FilteredVariables=cols(fv, nm),
        SmoothedShocks=cols(permutedims(etahat), m.exo_names),
        SmoothedMeasurementErrors=me_present ? cols(eps, varobs) : Dict{String,Vector{Float64}}(),
        Constant=cols(cst, nm),
        Init_State=Dict{String,Float64}(v => alpha0[i] + const_all[i] for (i, v) in enumerate(nm)),
        Init_State_Vector=alpha0 .+ ys_level,        # Dynare adds the level steady state, also with loglinear
        SteadyState=ys_level, loglinear=loglinear,
        FilteredVariablesKStepAhead=kstep, FilteredVariablesKStepAheadVariances=kvar, FilteredVariablesShockDecomposition=kdec, filter_step_ahead=copy(fsa),
        Variance=want_PK ? Pout : nothing, State_uncertainty=want_V ? Vout : nothing,
        Init_State_uncertainty=want_V ? V0out : nothing,
        smoothed=alpha, updated=upd, filtered_dev=aK, init_state=alpha0, shocks=permutedims(etahat), measurement_errors=eps,
        data=permutedims(Yd), obs_constant=obs_const, me_variance=diag(Hme), G=G, H=Hs, obs_index=mf,
        kalman_algo=algo, diffuse_periods=out.d, options=opts,
        Trend=cols(full_trend, nm), TrendCoeffs=step,
        parameter_set=pset, theta=theta === nothing ? nothing : Vector{Float64}(theta), params=params,
        Sigma_e=Q, me_cov=Hme, solution=sol, sample=obs, first_obs=first)
    opts["smoother_redux"] && _apply_redux!(m, res, mf, opts, compat, (P=Pout, aK=aK, a1=a_pred, P0=P0_init === nothing ? Pstar : P0_init, Y=Yd, di=di, Qs=Qs, algo=algo,
                                                                   init=skewed ? nothing : a_init, known=known_start))
    res
end

"Octave's `pinv`: SVD, singular values up to `max(size) * max(s) * eps` dropped."
function _octave_pinv(A::AbstractMatrix)
    F = svd(A)
    tol = max(size(A)...) * (isempty(F.S) ? 0.0 : maximum(F.S)) * eps()
    keep = F.S .> tol
    (F.Vt[keep, :]' ./ F.S[keep]') * F.U[:, keep]'
end

"""
The covariance matrix of the state of period 0 with which a smoother that starts from the fixed point `P` of the Kalman filter (`lik_init = 4`) smooths that state: `P` is the
covariance matrix of a prediction, so the state's own is `P` after the update with the data of its period. `nothing`: `P` itself, as in Dynare (`smoothed-initial-state-lik-init-4`).
"""
function _smoothed_start(P, T, mf, H, replicate::Bool)
    z = collect(Int, mf)
    PZ = P[:, z]
    U = P .- PZ * (Symmetric(P[z, z] .+ H) \ PZ')
    U = (U .+ U') ./ 2
    moved = maximum(abs, (P .- U) * T'; init=0.0) > 1e-13 * maximum(abs, P; init=0.0)
    moved && dynare_bug("smoothed-initial-state-lik-init-4", replicate) ? nothing : U
end

"The variables of the restricted state space (the observed and the predetermined ones), in the decision rules' order."
function _redux_states(m::Model, mf)
    ov, _, cnt = dr_ordering(m.lead_lag_incidence)
    ov[sort(union(invperm(ov)[collect(Int, mf)], cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth))]
end

"""
Initial covariance of the full state vector that makes the smoother over all variables equal to Dynare's with `smoother_redux` when the
initial covariance is not the stationary one (`lik_init` 2 and 5): `pstar(T, R)` on the restricted state space (observed and predetermined
variables), and for the other variables the moments that DsgeSmoother.m's reconstruction implies: `C a_1 + D e_1`, and `Tstar a_0 + Rstar e_1`
(with P0 = P1, as in Dynare) for those that depend on the lagged state beyond the restricted one. `replicate`: no covariances for these (`smoother-redux-zero-variances`).
"""
function _redux_pstar(m::Model, mf, G, H, Q, pstar; replicate::Bool)
    iv = _redux_states(m, mf)
    st = setdiff(dr_ordering(m.lead_lag_incidence)[1], iv)
    T, R = Matrix{Float64}(G[iv, iv]), Matrix{Float64}(H[iv, :])
    P = pstar(T, R)
    out = zeros(size(G))
    out[iv, iv] = P
    isempty(st) && return out
    Ts, Rs = G[st, iv], H[st, :]
    C = Ts * _octave_pinv(T)
    D = Rs - C * R
    RQ = R * Q
    lagged = vec(any(abs.(C * T .- Ts) .> 1e-12; dims=2))
    # (loadings on [first state; shocks], covariance of the first state with the restricted state a_1)
    X = C * P + D * RQ'
    V = C * P * C' + D * Q * D' + C * RQ * D' + D * RQ' * C'
    if any(lagged)
        X[lagged, :] = Ts[lagged, :] * P * T' + Rs[lagged, :] * RQ'
        now = .!lagged
        V[lagged, now] = replicate ? zeros(count(lagged), count(now)) : X[lagged, :] * C[now, :]' + Rs[lagged, :] * Q * D[now, :]'
        V[now, lagged] = V[lagged, now]'
        V[lagged, lagged] = Ts[lagged, :] * P * Ts[lagged, :]' + Rs[lagged, :] * Q * Rs[lagged, :]'
    end
    out[st, iv] = X
    out[iv, st] = X'
    out[st, st] = V
    out
end

"""
`options_.smoother_redux` (`DsgeSmoother.m`, `missing_DiffuseKalmanSmootherH{1,3}_Z.m`): Dynare smooths the restricted state space (the observed variables and the
predetermined ones, `dr.restrict_var_list`) and rebuilds the other (static) variables from it. The restricted block equals the smoother over all variables, which JDyn
runs (the static variables do not feed back), and so do the static variables that depend on the current state and shocks only (`y = C a + D e`; Dynare's own test checks the
equality to 1e-12). What is different after the reconstruction:

- the smoothed period-0 state of every static variable is zero, in both settings of `replicate_dynare_bugs`;
- after a diffuse phase, also in both settings, what `_redux_after_diffuse!` does;
- faults of Dynare, with `replicate` (corrected: the smoother over all variables): the static variables that depend on the lagged state beyond the restricted one
  (`|C T - Tstar| > 1e-12`) have no variances (`smoother-redux-zero-variances`), and wrong updated values after a period without observations
  (`redux-updated-after-missing-period`); with heteroskedastic_filter the shocks of the first period's variances are used (`redux-heteroskedastic`);
  and the same variables in period 1 when an initial state is set (`redux-filter-initial-state`).

`filter_decomposition` and a diffuse phase with correlated measurement errors are refused when static variables lie outside the restricted state space. With correlated
measurement errors and the univariate smoother (which adds the errors to the state) Dynare stops, because alphahat0 and state_uncertainty0 keep the error states
(`smoother-uncertainty-corr-me`); the reconstruction is that of the multivariate smoother. `run`: of the smoother over all variables, the one-step covariances `P` and
predictions `aK` (`a1`: the first), the covariance matrix of the period-0 state `P0`, the data `Y` with the observed series `di` of each period, the shocks' covariance
matrix (by period) `Qs` and Dynare's `algo`.
"""
function _apply_redux!(m::Model, res::SmootherResult, mf, opts, replicate::Bool, run)
    n = length(res.endo_names)
    ov, _sv, cnt = dr_ordering(m.lead_lag_incidence)
    nst, npred, nboth = cnt.nstatic, cnt.npred, cnt.nboth
    inv = invperm(ov)
    iv = sort(union(inv[collect(Int, mf)], nst+1:nst+npred+nboth))
    static = setdiff(1:n, iv)
    isempty(static) && return res                # the restricted state space is the whole state vector
    het = ndims(run.Qs) == 3
    why = nothing
    if _flag(_unwrap1(opts["filter_decomposition"]))
        why = "filter_decomposition"
    elseif res.diffuse_periods > 0 && any(abs(res.me_cov[i, j]) >= 1e-14 for i in axes(res.me_cov, 1), j in axes(res.me_cov, 2) if i != j)
        why = "a diffuse phase and correlated measurement errors"
    end
    why === nothing || throw(SmootherError("smoother_redux with $why and static variables outside the restricted state space is not supported (Dynare's reconstruction of that case is not ported)"))
    Gd, Hd = res.G[ov, ov], res.H[ov, :]
    T, Tstar = Gd[iv, iv], Gd[static, iv]
    C = Tstar * _octave_pinv(T)
    ilagged = vec(any(abs.(C * T .- Tstar) .> 1e-12; dims=2))
    names = res.endo_names
    gone = ov[static]
    for i in gone
        res.Init_State[names[i]] -= res.init_state[i]
    end
    res.Init_State_Vector = copy(res.Init_State_Vector)
    res.Init_State_Vector[gone] .-= res.init_state[gone]
    res.init_state = copy(res.init_state)
    res.init_state[gone] .= 0.0
    lag, now = ov[static[ilagged]], ov[static[.!ilagged]]
    if res.diffuse_periods > 0
        het && replicate && throw(SmootherError("smoother_redux with heteroskedastic_filter and a diffuse phase: Dynare's numbers (replicate_dynare_bugs) are not ported; JDyn's own are, without the option"))
        _redux_after_diffuse!(res, ov[iv], now, lag, C[.!ilagged, :], Hd[iv, :], Hd[static[.!ilagged], :], run.Qs)
    end
    variances = any(!isnothing, (res.Variance, res.State_uncertainty, res.Init_State_uncertainty, res.FilteredVariablesKStepAheadVariances))
    if !isempty(lag) && variances && dynare_bug("smoother-redux-zero-variances", replicate)
        for fld in (:Variance, :State_uncertainty, :Init_State_uncertainty, :FilteredVariablesKStepAheadVariances)
            a = getfield(res, fld)
            a === nothing || setfield!(res, fld, _without!(copy(a), lag))
        end
    end
    het_bug = het && dynare_bug("redux-heteroskedastic", replicate)
    # Dynare's multivariate smoother takes the state of the period before given the data of this one with this period's L where the period before has no observation
    di, d = run.di, res.diffuse_periods
    gap_bug = !isempty(lag) && run.algo in (1, 3) && any(t -> isempty(di[t-1]) && !isempty(di[t]), d+2:length(di)) && dynare_bug("redux-updated-after-missing-period", replicate)
    # the estimate of the state of period 0 from which Dynare computes these variables in period 1 leaves out the initial value, or takes the prediction for period 1 for it
    # (its multivariate smoother with diffuse periods makes the same mistake for all variables: `filter-initial-state`). It also gives that state the uncertainty of the
    # prediction, which is wrong where the state is known exactly
    init_bug = false
    if !isempty(lag) && !(d > 0 && run.algo == 3)
        a0, Tl = run.init === nothing ? zeros(length(iv)) : run.init[ov[iv]], Tstar[ilagged, :]
        moves(x) = any(!iszero, Tl * x)
        init_bug = (moves(a0) || moves(T * a0) || (run.known && !isempty(run.di[1]) && moves(run.P[ov[iv], ov[iv], 1] * T'))) &&
                   dynare_bug("redux-filter-initial-state", replicate)
    end
    het_bug || gap_bug || init_bug || return res
    _redux_dynare!(res, run, (rest=ov[iv], z=[findfirst(==(i), ov[iv]) for i in mf], now=now, lag=lag, T=T, R=Hd[iv, :], C=C[.!ilagged, :], Rnow=Hd[static[.!ilagged], :],
                              Tlag=Tstar[ilagged, :], Rlag=Hd[static[ilagged], :]), het_bug, gap_bug, init_bug)
end
"Zero rows and columns for the variables `who` in covariance matrices."
function _without!(a::AbstractArray, who)
    k = ndims(a) == 4 ? 2 : 1                                    # (steps, n, n, periods), else (n, n) or (n, n, periods)
    for i in who; selectdim(a, k, i) .= 0.0; selectdim(a, k + 1, i) .= 0.0; end
    a
end

"""
Dynare's faults of the reconstruction, `replicate_dynare_bugs` only: the updated static variables from the restricted filter (`e(t|t)` with the first period's variances
under heteroskedastic_filter, `het_bug`; `a(t-1|t)` with a wrong transition after a period without observations, `gap_bug`), the variables `lag` in
period 1 without the initial state that the user set (`init_bug`), and with `het_bug` the smoothed uncertainty with
the first period's variances and no variances of forecasts. `k`: the rows of the variables and of the rules.
"""
function _redux_dynare!(res::SmootherResult, run, k, het_bug::Bool, gap_bug::Bool, init_bug::Bool)
    smpl, d, mm = length(run.di), res.diffuse_periods, length(k.rest)
    T, R, H = k.T, k.R, res.me_cov
    Q(t) = ndims(run.Qs) == 3 ? run.Qs[:, :, t] : run.Qs
    D = k.Rnow - k.C * R
    P(t) = run.P[k.rest, k.rest, t]
    a(t) = t > 1 ? run.aK[1, k.rest, t] : run.a1 === nothing ? zeros(mm) : run.a1[k.rest]
    own = [zeros(mm) for _ in 1:smpl]                              # Z' iF v
    ZiFZ = [zeros(mm, mm) for _ in 1:smpl]
    L = [copy(T) for _ in 1:smpl]
    for t in d+1:smpl
        di = run.di[t]
        isempty(di) && continue
        z, Pt = k.z[di], P(t)
        iF = inv(Pt[z, z] + H[di, di])
        own[t][z] = iF * (run.Y[di, t] - a(t)[z])
        ZiFZ[t][z, z] = iF
        L[t][:, z] -= T * Pt[:, z] * iF
    end
    e(t) = Q(het_bug && run.algo in (1, 3) ? 1 : t) * R' * own[t]   # e(t|t)
    # a(t-1|t); that of period 0 without the initial value, and with the covariance of the first prediction
    before(t) = t == 1 ? P(1) * T' * own[1] : a(t - 1) + P(t - 1) * (own[t-1] + (gap_bug && isempty(run.di[t-1]) ? L[t] : L[t-1])' * own[t])
    new = copy(res.updated)
    for t in d+1:smpl
        new[t, k.now] = k.C * new[t, k.rest] + D * e(t)
        (t == 1 || t > d + 1) && (new[t, k.lag] = k.Tlag * before(t) + k.Rlag * e(t))
    end
    smooth = copy(res.smoothed)
    if het_bug                                                      # (the first period: its prediction has the unconditional variances)
        smooth[1, k.now] = k.C * smooth[1, k.rest] + D * res.shocks[1, :]
    end
    if het_bug || init_bug
        smooth[1, k.lag] = k.Tlag * res.init_state[k.rest] + k.Rlag * res.shocks[1, :]
    end
    for i in vcat(k.now, k.lag)
        nm = res.endo_names[i]
        res.UpdatedVariables[nm] = res.UpdatedVariables[nm] .+ (new[:, i] .- res.updated[:, i])
        res.SmoothedVariables[nm] = res.SmoothedVariables[nm] .+ (smooth[:, i] .- res.smoothed[:, i])
    end
    res.updated, res.smoothed = new, smooth
    het_bug || return res
    W, Q1 = [k.C D], Q(1)
    "The uncertainty of the static variables from that of the restricted state `Pt` with `N`."
    function put!(V, Pt, N)
        J = [Pt R * Q1; (R * Q1)' Q1]
        A = W * (J - J[:, 1:mm] * N * J[1:mm, :])
        V[k.now, k.now] = A * W'
        V[k.now, k.rest] = A[:, 1:mm]; V[k.rest, k.now] = A[:, 1:mm]'
    end
    if res.State_uncertainty !== nothing
        U, N = copy(res.State_uncertainty), zeros(mm, mm)
        for t in smpl:-1:1
            N = ZiFZ[t] + L[t]' * N * L[t]
            put!(view(U, :, :, t), P(t), N)
        end
        U0 = copy(res.Init_State_uncertainty)
        put!(U0, run.P0[k.rest, k.rest], T' * N * T)
        res.State_uncertainty, res.Init_State_uncertainty = U, U0
    end
    if res.Variance !== nothing
        V = copy(res.Variance)
        for t in axes(V, 3)
            Pt, CRQD = P(t), k.C * R * Q(t) * D'
            V[k.now, k.now, t] = k.C * Pt * k.C' + D * Q(t) * D' + CRQD + CRQD'
            V[k.now, k.rest, t] = k.C * Pt + D * Q(t) * R'
            V[k.rest, k.now, t] = V[k.now, k.rest, t]'
        end
        res.Variance = V
    end
    res.FilteredVariablesKStepAheadVariances === nothing || (res.FilteredVariablesKStepAheadVariances = _without!(copy(res.FilteredVariablesKStepAheadVariances), vcat(k.now, k.lag)))
    res
end

"""
The fields of DsgeSmoother.m's reconstruction that differ from the smoother over all variables after a diffuse phase (port of pydyn's
`_redux_after_diffuse`): in the diffuse periods the updated shocks are not computed, so the updated static variables are `C a(t|t)` alone (zero, in
deviations, for the lagged ones, one period longer); the covariances of the static variables are rebuilt from the restricted block. `rest`, `now`,
`lag`: declaration indices of the restricted variables and of the static ones that the current (`C`, `Rstar`) or the lagged state determines; `Qs`: the shocks' covariance
matrix (by period under heteroskedastic_filter).
"""
function _redux_after_diffuse!(res::SmootherResult, rest, now, lag, C, R, Rstar, Qs)
    names, d, T = res.endo_names, res.diffuse_periods, size(res.updated, 1)
    new = copy(res.updated)
    new[1:d, now] = new[1:d, rest] * C'
    new[1:min(d + 1, T), lag] .= 0.0
    for i in vcat(now, lag)
        res.UpdatedVariables[names[i]] = res.UpdatedVariables[names[i]] .+ (new[:, i] .- res.updated[:, i])
    end
    res.updated = new
    D = Rstar - C * R
    function terms(Q)
        CRQD = C * R * Q * D'
        D * Q * D' + CRQD + CRQD', D * Q * R'
    end
    one = ndims(Qs) == 3 ? nothing : terms(res.Sigma_e)
    function rebuild!(P, t)                          # P: (n, n) of one period, the restricted block in place; t: the period of the shocks
        DQD, DQR = one === nothing ? terms(Qs[:, :, t]) : one
        Prr = P[rest, rest]
        P[now, now] = C * Prr * C' + DQD
        P[now, rest] = C * Prr + DQR
        P[rest, now] = P[now, rest]'
    end
    if res.Variance !== nothing
        V = copy(res.Variance)
        foreach(t -> rebuild!(view(V, :, :, t), t), axes(V, 3))
        res.Variance = V
    end
    if res.FilteredVariablesKStepAheadVariances !== nothing
        kv = copy(res.FilteredVariablesKStepAheadVariances)
        for (j, k) in enumerate(res.filter_step_ahead), t in k+1:T+k
            rebuild!(view(kv, j, :, :, t), t - k + 1)
        end
        res.FilteredVariablesKStepAheadVariances = kv
    end
    res
end

"""
`compute_Pinf_Pstar` as DsgeSmoother.m calls it: on the system in decision-rule order (the order of `dynare_resolve`; with the
expanded measurement-error system, the `pp` error states after the variables), mapped back to JDyn's declaration order. The order
matters: with several unit roots the Schur basis of the unit-root block, and so compute_Pinf_Pstar's test
`norm(QT(mf,:)*ST(:,k)) < 1e-8` that keeps or drops a diffuse state, depend on it (docs/FIDELITY1_PROGRESS.md item 5).
`mf`: the observed variables' declaration indices in varobs order (bayestopt_.mf), or with `sorted_obs` the observed columns of
the expanded Z (`find(any(Z))`: increasing, then the error states).
"""
function _pinf_pstar_dr(m::Model, mf, ST, R1, Q, qz; sorted_obs=false)
    n = m.n_endo
    N = size(ST, 1)
    ov = dr_ordering(m.lead_lag_incidence)[1]
    p = vcat(ov, n+1:N)                                   # system position -> declaration index
    ip = invperm(p)
    mf_dr = sorted_obs ? sort(ip[collect(Int, mf)]) : ip[collect(Int, mf)]
    PsD, PiD = compute_Pinf_Pstar(mf_dr, ST[p, p], R1[p, :], Q, qz)
    PsD[ip, ip], PiD[ip, ip]
end

"First-order solution at the steady state with Dynare's checks; a Blanchard-Kahn failure of a stationary initialisation mentions unit roots."
function _first_order_checked(m::Model, params, qz, loglinear, lik_init)
    sol = try
        first_order(m; params=params, qz_criterium=qz, loglinear=loglinear)
    catch e
        if e isa BlanchardKahnError && lik_init != 3
            throw(SmootherError("the model cannot be solved with qz_criterium=$qz ($(e.msg)); if it has unit roots, use diffuse_filter"))
        end
        rethrow()
    end
    (all(isfinite, sol.G) && all(isfinite, sol.H)) || throw(SmootherError("the decision rule contains NaN or Inf"))
    sol
end

"Internal-consistency errors of a smoother result (rounding level): transition, simulation, measurement (and decomposition if given)."
function check_smoother(res::SmootherResult, decomp=nothing; sol=nothing)
    G, Hh = sol === nothing ? (res.G, res.H) : (Matrix(sol.G), Matrix(sol.H))
    (sol !== nothing && res.loglinear) && throw(SmootherError("loglinear result: use the stored (log) decision rules, not sol"))
    prev = vcat(res.init_state', res.smoothed[1:end-1, :])
    one_step = prev * G' + res.shocks * Hh'
    y = copy(res.init_state)
    sim = similar(res.smoothed)
    for t in 1:nobs(res)
        y = G * y + Hh * res.shocks[t, :]
        sim[t, :] = y
    end
    out = Dict{String,Float64}("transition" => maximum(abs.(one_step - res.smoothed)), "simulation" => maximum(abs.(sim - res.smoothed)))
    exact = res.me_variance .== 0
    seen = .!isnan.(res.data[:, exact])
    ee = res.measurement_errors[:, exact]
    out["measurement"] = any(seen) ? maximum(abs.(ee[seen])) : 0.0
    if decomp !== nothing
        z = decomp.z
        nc = size(z, 2) - 2
        out["decomposition"] = max(maximum(abs.(dropdims(sum(z[:, 1:end-1, :]; dims=2); dims=2) - z[:, end, :])),
                                   maximum(abs.(z[:, end, :] - permutedims(res.smoothed))))
        if decomp.kind == "shocks" && decomp.init_state == 0
            y, err = copy(res.init_state), 0.0
            for t in 1:nobs(res)
                y = G * y
                err = max(err, maximum(abs.(z[:, nc+1, t] - y)))
            end
            out["decomposition_initial"] = err
        end
    end
    out
end
