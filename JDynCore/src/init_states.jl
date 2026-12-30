# Estimated initial states (`estimate_initial_states_endogenous_prior`, Dynare 7.2): the routines of matlab/estimation that act on the
# 'init <variable>' parameters, ported statement for statement from Dynare's sources (and checked against pydyn/init_states.py, which was
# compared with Octave call by call):
#
#   init_state_endogenous_prior.m   -> `_init_state_endogenous_prior` (the likelihood's Gaussian prior on the initial state)
#   set_Kalman_starting_values.m    -> `_init_state_deviation` (M_.endo_initial_state.values minus the steady state)
#   get_pstar.m                     -> `get_pstar`
#   set_init_state.m                -> `set_init_state`
#   draw_init_state_from_smoother.m -> `draw_init_state` (with its unconditional smoother, `_smoothed_initial_state`)
#   the initial-state branches of slice_sampler.m are in `slice_iteration` (src/samplers.jl), which calls this file
#
# All vectors over the states are in the order of `dr.state_var` (declaration indices in decision-rule order), which is also the order of
# the 'init ' parameters in the parameter vector and of `bayestopt_.mf0` in the restricted state vector (`est.restrict_columns`). In Octave
# mode the matrix operations are Octave's own (dgesvd, dgemm / dgemv, LU solves, the order of the operations of the smoother).

struct InitStateError <: Exception
    msg::String
end
Base.showerror(io::IO, e::InitStateError) = print(io, "InitStateError: ", e.msg)

"Position of the first 'init ' parameter in the parameter vector (after the standard deviations and correlations)."
_init_offset(est::Estimation) = length(est.groups.vx) + length(est.groups.vn) + length(est.groups.cx) + length(est.groups.cn) + length(est.groups.sx)

"`set_Kalman_starting_values.m` with `M_.endo_initial_state.status`: the deviation of the estimated initial states from the steady state `ys`, in declaration order (zero for the variables that are not states)."
function _init_state_deviation(est::Estimation, theta::AbstractVector, ys::AbstractVector)
    m = est.model
    off = _init_offset(est)
    values = zeros(m.n_endo)
    for (i, (_, k, _)) in enumerate(est.groups.i)
        values[k] = theta[off+i]
    end
    a0 = zeros(m.n_endo)
    st = est.state_var
    # loglinear: `ys` is the log steady state (solve's), Dynare's log(dr.ys)
    a0[st] = _est_flag(est.options["loglinear"]) ? _mlog.(values[st]) .- ys[st] : values[st] .- ys[st]
    a0
end

"The steady state in levels at `theta` (Dynare's dr.ys / evaluate_steady_state; `ys_of` is in logs under loglinear)."
ys_levels_of(is, theta::AbstractVector) = Vector{Float64}(steady_state(is.est.model; params=model_params(is.est, theta))[1])

# `lyapunov_solver(T, R, Q, options_)` of the estimation's options
function _est_pstar(est::Estimation, T, R, Q)
    o = est.options
    oct = octave_exact()
    QQ = oct ? omtimes(omtimes(R, Q), R; tb=true) : R * Q * R'
    lyapunov_solver(Matrix{Float64}(T), Matrix{Float64}(R), Matrix{Float64}(Q), QQ; db=o["lyapunov_db"], srs=o["lyapunov_srs"], doubling_tol=o["lyapunov_doubling_tol"],
                    qz_criterium=o["qz_criterium"], lyapunov_complex_threshold=o["lyapunov_complex_threshold"], oct=oct,
                    fp=o["lyapunov_fp"], fp_tol=o["lyapunov_fixed_point_tol"], fp_state=o["lyapunov_fp"] ? lyapunov_fp_state(est.model) : nothing)
end

# the SVD of a symmetrised covariance: Octave's dgesvd in Octave mode (the order of the singular values and the signs of the vectors follow it)
_isvd(S::AbstractMatrix) = (F = octave_exact() ? osvd_full(Matrix{Float64}(S)) : (F0 = svd(Matrix{Float64}(S); full=true); (F0.U, F0.S, F0.Vt)); (F[1], F[2]))
_imt(A, B; ta=false, tb=false) = octave_exact() ? omtimes(Matrix{Float64}(A), B isa AbstractVector ? Vector{Float64}(B) : Matrix{Float64}(B); ta=ta, tb=tb) :
                                  ((ta ? A' : A) * (tb ? B' : B))

"""
`init_state_endogenous_prior.m`: `(lnpriorendoinitstate, lnpriorinitstate)`, the log density of the initial state `a_tm0` (restricted vector, period 0
given -1) under the Gaussian prior with the model's unconditional covariance (Lyapunov solution restricted to the states, the directions above
`kalman_tol` only), and the log of the declared prior of the 'init ' parameters (which `dsge_likelihood.m` takes out of the log prior).
"""
function _init_state_endogenous_prior(est::Estimation, a_tm0::AbstractVector, T, R, Q, theta::AbstractVector)
    o = est.options
    Pstar = _est_pstar(est, T, R, Q)
    mf0 = est.restrict_columns
    P0 = Pstar[mf0, mf0]
    UP, sv = _isvd(0.5 .* (P0 .+ P0'))
    ns = length(mf0)
    isp = findall(>(o["kalman_tol"]), sv)
    isempty(isp) && throw(InitStateError("index (_,1): out of bound; value 1 out of bound 0 (init_state_endogenous_prior.m: no singular value above kalman_tol)"))
    dd = sv[isp]
    isp = isp[1:count(x -> x > eps(), dd ./ dd[1])]
    UPs = UP[:, isp]
    # log(det(S)) of the diagonal matrix: Octave's det of a diagonal full matrix is the product of the diagonal, left to right
    det_ = 1.0
    for v in sv[isp]
        det_ = det_ * v
    end
    a = Vector{Float64}(a_tm0[mf0])
    vv = Vector{Float64}(vec(_imt(UPs, a; ta=true)))
    if octave_exact()
        S = Matrix(Diagonal(sv[isp]))
        t = omldivide(Matrix(S'), vv)                         # vv' / S = (S' \ vv')'
        quad = Float64(omtimes(reshape(t, 1, :), reshape(vv, :, 1))[1, 1])
        lnendo = -(_mlog(det_) + quad + ns * _mlog(2 * pi)) / 2
    else
        lnendo = -(log(det_) + sum(vv .^ 2 ./ sv[isp]) + ns * log(2 * pi)) / 2
    end
    off = _init_offset(est)
    ni = length(est.groups.i)
    sl = off+1:off+ni
    pr = est.prior
    ip = Prior(fill(5, ni), fill(NaN, ni), fill(NaN, ni), pr.p3[sl], pr.p4[sl]; names=est.names[sl])
    lnendo, logpdf(ip, Float64.(theta[sl]))
end

# ------------------------------------------------------------------------------------------------ the sampler's object
"""
`InitStates(est, kernel_bounds, sampler_bounds)`: the estimated initial states of one sampler run. `kernel_bounds` are the bounds the posterior
kernel and `check_bounds_and_definiteness_estimation` use, `sampler_bounds` those of `sampler_options.bounds` (both `(lb, ub)`).
"""
mutable struct InitStates
    est::Estimation
    mlb::Vector{Float64}
    mub::Vector{Float64}
    slb::Vector{Float64}
    sub::Vector{Float64}
    state_var::Vector{Int}
    mf0::Vector{Int}
    index::Vector{Int}
    kalman_tol::Float64
    n_calls::Dict{Symbol,Int}
    fast_rejection::Bool                 # sampler option fast_likelihood_evaluation_for_rejection
    replicate_bugs::Bool
    occbin::Bool                         # OccBin's piecewise Kalman filter is the likelihood (options_.occbin.likelihood.status)
    last_occbin_smoother::Any
    rotated_draws::Bool                  # sampler option draw_init_state_with_rotated_slice (else draw_init_state_from_smoother)
    tied::Bool                           # exact relations between the states have been seen (`states_tied`)
end

function InitStates(est::Estimation, kernel_bounds, sampler_bounds; fast_rejection::Bool=false, replicate_bugs::Bool=false, rotated_draws::Bool=false)
    o = est.options
    isempty(est.groups.i) && throw(EstimationError("InitStates: the estimation has no 'init' parameters"))
    off = _init_offset(est)
    InitStates(est, Float64.(kernel_bounds[1]), Float64.(kernel_bounds[2]), Float64.(sampler_bounds[1]), Float64.(sampler_bounds[2]),
               est.state_var, est.restrict_columns, collect(off+1:off+length(est.groups.i)), Float64(o["kalman_tol"]),
               Dict(:pstar => 0, :set_init_state => 0, :draw => 0, :smoother => 0), fast_rejection, replicate_bugs,
               _occ_likelihood_options(est) !== nothing && !Bool(occbin_options(est)["likelihood.inversion_filter"]), nothing, rotated_draws, false)
end

"""
`[UP, XP] = get_init_state_prior(xparam1, ...)`: the eigenvectors (columns of `UP`, the restricted states in the order of `dr.state_var`) and the
variances (`XP`, a vector) of the unconditional covariance of the states, the directions above `kalman_tol` only.
"""
function get_init_state_prior(is::InitStates, theta::AbstractVector)
    Pstar, info = get_pstar(is, theta)
    info == 0 || throw(InitStateError("get_init_state_prior.m: the model cannot be solved at the current draw (info $info): its outputs are undefined"))
    P0 = Pstar[is.mf0, is.mf0]
    UP, sv = _isvd(0.5 .* (P0 .+ P0'))
    isp = findall(>(is.kalman_tol), sv)
    isempty(isp) && throw(InitStateError("index (_,1): out of bound; value 1 out of bound 0 (get_init_state_prior.m: no singular value above kalman_tol)"))
    dd = sv[isp]
    isp = isp[1:count(x -> x > eps(), dd ./ dd[1])]
    UP[:, isp], sv[isp]
end

"""
slice_sampler.m with draw_init_state_with_rotated_slice: the initial states are drawn by the rotated slice sampler along the eigenvectors of their
unconditional covariance (3 standard deviations as the step, the 1e-10 quantiles of the normal as the bounds), the other parameters fixed. Under loglinear the
directions, and the density of the states, are those of their logarithms: Dynare moves the levels along them (`slice-loglinear-initial-states-in-levels`).
`logpost`/`rejection` as for `rotated_slice_iteration`. Returns `(theta, fxsim, neval)` (neval over the parameters).
"""
function rotated_init_state_draw(is::InitStates, logpost, theta::AbstractVector, lb, ub, r; rejection=nothing, rejection_penalty::Real=10.0)
    V, D = get_init_state_prior(is, theta)
    nslice = size(V, 2)
    V1 = zeros(length(theta), nslice)
    V1[is.index, :] = V                 # V(IS,:): the 'init' parameters are in the order of the restricted states
    sd = sqrt.(D)
    WR = sd .* 3
    rth = hcat([_o_norminv(1e-10, 0.0, s_) for s_ in sd], [_o_norminv(1 - 1e-10, 0.0, s_) for s_ in sd])
    logs = _est_flag(is.est.options["loglinear"]) && !dynare_bug("slice-loglinear-initial-states-in-levels", is.replicate_bugs) ? is.index : Int[]
    th, fx, nev = rotated_slice_iteration(logpost, theta, lb, ub, V1, WR, r; rejection=rejection, rejection_penalty=rejection_penalty, rthetaprior=rth, logs=logs)
    neval = zeros(length(theta))
    neval[is.index[1:nslice]] = nev[1:nslice]
    th, fx, neval
end

"`evaluate_steady_state` at the parameters of `theta` (`set_all_parameters` first)."
function ys_of(is::InitStates, theta::AbstractVector)
    est = is.est
    try
        return Vector{Float64}(solve(est, theta)[1])
    catch e
        e isa BlanchardKahnError || rethrow()
        return Vector{Float64}(steady_state(est.model; params=model_params(est, theta))[1])
    end
end

"`check_bounds_and_definiteness_estimation.m`, then `dynare_resolve(..., 'restrict')`: `(Q, H, ys, T, R, info)`."
function _is_info(is::InitStates, theta::AbstractVector)
    est = is.est
    x = Float64.(theta)
    any(x .< is.mlb) && return nothing, nothing, nothing, nothing, nothing, 41
    any(x .> is.mub) && return nothing, nothing, nothing, nothing, nothing, 42
    Q, Hm = covariances(est, x)
    if !isempty(est.groups.cx) && !_ispd(Q[est.Q_check, est.Q_check])
        return nothing, nothing, nothing, nothing, nothing, 43
    end
    if (!isempty(est.groups.cn) || !isempty(est.calibrated_cov_ME)) && !_ispd(Hm[est.H_check, est.H_check])
        return nothing, nothing, nothing, nothing, nothing, 44
    end
    if !isempty(est.calibrated_cov_ME) && !_consistent_covariances(Hm)
        return nothing, nothing, nothing, nothing, nothing, 72
    end
    local ys, G, Hs
    try
        ys, G, Hs, _ = solve(est, x)
    catch e
        (e isa SteadyStateError || e isa BlanchardKahnError || e isa LoglinearError || e isa DomainError || e isa LinearAlgebra.SingularException) ||
            rethrow()
        return nothing, nothing, nothing, nothing, nothing, 1
    end
    r = est.restrict
    T, R = G[r, r], Hs[r, :]
    (all(isfinite, T) && all(isfinite, R)) || return nothing, nothing, nothing, nothing, nothing, 6
    Q, Hm, Vector{Float64}(ys), T, R, 0
end

"`[Pstar, info] = get_pstar(xparam1, ...)` with `lik_init = 1`: the unconditional covariance of the restricted state vector, or `(nothing, info)`."
function get_pstar(is::InitStates, theta::AbstractVector)
    is.n_calls[:pstar] += 1
    Q, _, _, T, R, info = _is_info(is, theta)
    info == 0 || return nothing, info
    _est_pstar(is.est, T, R, Q), 0
end

"""
`[xparam1, icheck] = set_init_state(xparam1, ys0, ...)`: the initial states keep their deviations from the steady state `ys0` they had before the other parameters
moved, projected on the null space of the unconditional state covariance; `icheck` is true only if they were projected. In Dynare they keep their values instead unless
they are projected (`slice-initial-states-fixed-values`): the check on the null space then holds for other deviations than those the likelihood gets.
"""
function set_init_state(is::InitStates, xparam1::AbstractVector, ys0::AbstractVector)
    is.n_calls[:set_init_state] += 1
    est = is.est
    x = Float64.(collect(xparam1))
    Q, _, ys, T, R, info = _is_info(is, x)
    info == 0 || return x, false                 # "error code is neither returned nor handled"
    Pstar = _est_pstar(est, T, R, Q)
    mf0 = is.mf0
    P0 = Pstar[mf0, mf0]
    UP, sv = _isvd(0.5 .* (P0 .+ P0'))
    isp = findall(>(is.kalman_tol), sv)
    isempty(isp) && throw(InitStateError("index (_,1): out of bound; value 1 out of bound 0 (set_init_state.m: no singular value above kalman_tol)"))
    dd = sv[isp]
    isp = isp[1:count(x_ -> x_ > eps(), dd ./ dd[1])]
    n = length(sv)
    UPN = UP[:, length(isp)+1:n]
    nn = size(UPN, 2)
    sv_ = is.state_var
    # a = get_init_state(zeros, ...) + dr.ys - ys0, restricted to the states (in decision-rule order)
    values = x[is.index]
    loglin = _est_flag(est.options["loglinear"])
    # get_init_state.m, then + dr.ys - ys0 (loglinear: logs of both; `ys` and `ys0` are solve's log steady states there)
    a = loglin ? ((_mlog.(values) .- ys[sv_]) .+ ys[sv_]) .- ys0[sv_] : ((values .- ys[sv_]) .+ ys[sv_]) .- ys0[sv_]
    levels(d) = loglin ? _mexp.(d) .* ys_levels_of(is, x)[sv_] : d .+ ys[sv_]
    moved(x) = ys[sv_] == ys0[sv_] || dynare_bug("slice-initial-states-fixed-values", is.replicate_bugs) ? x : (y = copy(x); y[is.index] = levels(a); y)
    nn == 0 && return moved(x), false
    im = Int[argmax(abs.(view(UPN, :, k))) for k in 1:nn]                # [~, im] = max(abs(UPN)): the first maximum of each column
    if length(unique(im)) < length(im)
        # make sure we identify as many states as the null singular values
        inn = fill(0, nn)
        for k in 1:nn
            tmp = argmax(abs.(view(UPN, :, k)))
            if !(tmp in inn)
                inn[k] = tmp
            else
                ordr = sortperm(abs.(view(UPN, :, k)); alg=MergeSort)      # [~, tmp] = sort(abs(UPN(:,k))): stable, ascending
                offset = 0
                while true
                    offset += 1
                    offset >= length(ordr) && throw(InitStateError("index out of bound in set_init_state.m (no free state left)"))
                    cand = ordr[length(ordr)-offset]
                    if !(cand in inn)
                        inn[k] = cand
                        break
                    end
                end
            end
        end
        im = inn
    end
    check = vec(_imt(UPN, a; ta=true))
    mycheck = maximum(abs.(check))
    mycheck > is.kalman_tol || return moved(x), false
    ns = length(sv_)
    rest = setdiff(1:ns, im)
    a1 = copy(a)
    A = Matrix(UPN[im, :]')
    rhs = vec(_imt(UPN[rest, :], a[rest]; ta=true))
    sol = octave_exact() ? omldivide(-A, rhs) : (-A) \ rhs
    a1[im] = vec(sol)
    # xparam1(IB) = exp(alphahat01(dr.state_var)).*dr.ys(dr.state_var) under loglinear (dr.ys in levels)
    x[is.index] = levels(a1)
    x, true
end

# ------------------------------------------------------------------------------------------------ states tied to each other by exact relations
"The eigenvectors and the variances of the states' unconditional covariance above set_init_state.m's tolerances."
function _state_range(is::InitStates, Pstar)
    P0 = Pstar[is.mf0, is.mf0]
    U, sv = _isvd(0.5 .* (P0 .+ P0'))
    k = findall(>(is.kalman_tol), sv)
    isempty(k) || (k = k[1:count(>(eps()), sv[k] ./ sv[k[1]])])
    U[:, k], sv[k]
end

"""
Whether the states obey exact relations (`s = y - x + k`, `w = c*y`: their unconditional covariance is singular) at `theta`. The parameter steps of the slice samplers then go
through `standardised`, from the first time on.
"""
function states_tied(is::InitStates, theta::AbstractVector)
    if !is.tied
        Pstar, info = get_pstar(is, theta)
        is.tied = info == 0 && length(_state_range(is, Pstar)[2]) < length(is.mf0)
    end
    is.tied && !dynare_bug("slice-initial-states-fixed-values", is.replicate_bugs)
end

"""
For a slice step in the other parameters when the states are tied: `trial(theta) -> (theta with the states that belong to it, minus the log prior density of the states)`.

The states in deviations from the steady state (logs under loglinear) are `a = P^(1/2) c`, with `P` their unconditional covariance at the parameters and `c` standard normal a
priori, and `c` is held fixed while the parameters move. The prior of `c` does not depend on the parameters, so that the posterior density of the parameters given `c` is the log
posterior less the log prior density of the states, without a Jacobian, and every trial point satisfies the relations between the states of its own parameters. Holding the states'
values or deviations fixed and projecting them, as set_init_state.m does, moves some states with the parameter and leaves that change of variables out: another posterior. `trial`
gives `-Inf` where the model has no solution or a state leaves its bounds. The components of `c` that do not enter `a` are drawn from their distribution. (Port of pydyn's
`InitStates.standardised`.)
"""
function standardised(is::InitStates, theta::AbstractVector, r)
    IB, sv = is.index, is.state_var
    loglin = _est_flag(is.est.options["loglinear"])
    x0 = Float64.(theta)
    Q, _, ys, T, R, info = _is_info(is, x0)
    info == 0 || throw(InitStateError("the model cannot be solved at the current draw (info $info)"))
    U, var = _state_range(is, _est_pstar(is.est, T, R, Q))
    a = (loglin ? _mlog.(x0[IB]) : x0[IB]) .- ys[sv]
    z = vec(randn(r, length(IB)))
    c = U * ((U' * a) ./ sqrt.(var)) .+ z .- U * (U' * z)
    function trial(theta)
        local x, Q, ys, T, R, info, U, var, w, v
        x = Float64.(theta)
        Q, _, ys, T, R, info = _is_info(is, x)
        info == 0 || return x, -Inf
        U, var = _state_range(is, _est_pstar(is.est, T, R, Q))
        w = U' * c
        v = ys[sv] .+ U * (sqrt.(var) .* w)
        x[IB] = loglin ? _mexp.(v) : v
        all(is.slb[IB] .<= x[IB] .<= is.sub[IB]) || return x, -Inf
        x, 0.5 * (sum(log, var) + sum(abs2, w))
    end
end

# ------------------------------------------------------------------------------------------------ the unconditional smoother
"""
`DsgeSmoother.m` (`smoother_redux`, `lik_init = 1`, Kalman algorithm 1, no diffuse periods, complete data) up to `alphahat0` and `state_uncertainty0`:
the forward recursion of `missing_DiffuseKalmanSmootherH1_Z.m` (`P_t`, `v_t`, `F_t^{-1}`, `L_t`) and its backward recursion for `r_t` and `N_t`,
every product as Octave's `*` in Octave mode. Returns the initial state and its covariance restricted to the states (`mf0`); a singular `F_t`
(where Dynare switches to the univariate smoother) is refused.
"""
function _smoothed_initial_state(is::InitStates, theta::AbstractVector)
    is.n_calls[:smoother] += 1
    est = is.est
    Q, Hm, ys, T, R, info = _is_info(is, theta)
    info == 0 || throw(InitStateError("the model cannot be solved at the parameters of the unconditional smoother (info $info)"))
    P0 = _est_pstar(est, T, R, Q)
    mm = size(T, 1)
    z = est.mf
    pp = length(z)
    Z = zeros(pp, mm)
    for (i, k) in enumerate(z)
        Z[i, k] = 1.0
    end
    _, _, _, params = solve(est, theta)
    # DsgeSmoother.m: data1 = Y - trend (the constant, plus observation_trends when there are some)
    trend = _trend(est, params, est.nobs)
    Y = trend === nothing ? permutedims(est.data) .- ys[est.obs_decl] : permutedims(est.data) .- (ys[est.obs_decl] .+ trend)
    smpl = size(Y, 2)
    ktol = Float64(est.options["kalman_tol"])
    rr = size(Q, 1)
    mt = _imt
    QQ = mt(mt(R, Q), R; tb=true)                                   # QQ = R*Q*transpose(R)
    a = zeros(mm)                                                   # a_initial = T*zeros
    a0 = zeros(mm)
    # a filter_initial_state block (set_Kalman_starting_values.m, M_.endo_initial_state.status off here): a_initial = T*a_fis is the first prediction
    # and, in missing_DiffuseKalmanSmootherH1_Z.m, also the period-0 state a0 (Dynare bug filter-initial-state: corrected, a0 = a_fis)
    fis = _statements_of(est.model, "filter_initial_state")
    if !isempty(fis)
        afis = _fis_state(est.model, est.state_var, ys, params, _est_flag(est.options["loglinear"]))[est.restrict]
        if any(!iszero, afis)
            a = vec(mt(T, afis))
            a0 = dynare_bug("filter-initial-state", is.replicate_bugs) ? copy(a) : afis
        end
    end
    H = Matrix{Float64}(Hm)
    dix = est.data_index === nothing ? [collect(1:pp) for _ in 1:smpl] : est.data_index
    mf0 = is.mf0
    # kalman_algo 2 (DsgeSmoother.m: the univariate smoother), or the multivariate one when its forecast-error covariance is singular
    a_pred = copy(a)
    Int(est.options["kalman_algo"]) == 2 && return _smoothed_initial_state_univariate(is, T, R, Q, H, Z, Y, dix, a_pred, a0, P0)
    P = copy(P0)
    vs = Vector{Vector{Float64}}(undef, smpl); iFs = Vector{Matrix{Float64}}(undef, smpl); Ls = Vector{Matrix{Float64}}(undef, smpl)
    for t in 1:smpl
        P = _lowersym(P)                                            # make sure P is symmetric
        di = dix[t]
        if isempty(di)
            # missing_DiffuseKalmanSmootherH1_Z.m: atilde = a, L = T, P = T*P*T' + QQ
            vs[t] = Float64[]; iFs[t] = zeros(0, 0); Ls[t] = Matrix{Float64}(T)
            P = mt(mt(T, P), T; tb=true) .+ QQ
            a = vec(mt(T, a))
            continue
        end
        ZZ = Z[di, :]
        v = Y[di, t] .- vec(mt(ZZ, a))                              # v = Y - ZZ*a
        F = mt(mt(ZZ, P), ZZ; tb=true) .+ H[di, di]                 # F = ZZ*P*ZZ' + H
        dF = diag(F)
        (any(<(ktol), dF) || !all(isfinite, dF)) && return _smoothed_initial_state_univariate(is, T, R, Q, H, Z, Y, dix, a_pred, a0, P0)
        sig = sqrt.(dF)
        ss = sig * sig'
        iFt, rc = _sm_inv_rcond(F ./ ss)
        (iFt === nothing || !(rc >= ktol)) && return _smoothed_initial_state_univariate(is, T, R, Q, H, Z, Y, dix, a_pred, a0, P0)
        iF = iFt ./ ss
        PZI = mt(mt(P, ZZ; tb=true), iF)                            # P*ZZ'*iF
        atilde = a .+ vec(mt(PZI, v))
        K = mt(T, PZI)
        L = T .- mt(K, ZZ)
        P = mt(mt(T, P), L; tb=true) .+ QQ                          # T*P*L' + QQ
        a = vec(mt(T, atilde))
        vs[t] = v; iFs[t] = iF; Ls[t] = L
    end
    r = zeros(mm)
    N = zeros(mm, mm)
    for t in smpl:-1:1
        if isempty(dix[t])
            r = vec(mt(Ls[t], r; ta=true))                          # L = T
            N = mt(mt(Ls[t], N; ta=true), Ls[t])
            continue
        end
        ZiF = mt(Z[dix[t], :], iFs[t]; ta=true)                     # ZZ'*iF
        r = vec(mt(ZiF, vs[t])) .+ vec(mt(Ls[t], r; ta=true))
        N = mt(ZiF, Z[dix[t], :]) .+ mt(mt(Ls[t], N; ta=true), Ls[t])
    end
    r0 = vec(mt(T, r; ta=true))                                     # L0'*r(:,1)
    alphahat0 = a0 .+ vec(mt(P0, r0))                               # a0 + P0*r0
    N0 = mt(mt(T, N; ta=true), T)                                   # L0'*N(:,:,1)*L0
    RQ = mt(R, Q)
    ptmp = [P0 RQ; RQ' Q]
    ntmp = zeros(mm + rr, mm + rr)
    ntmp[1:mm, 1:mm] = N0
    V0 = ptmp .- mt(mt(ptmp, ntmp), ptmp)
    Vs = V0[1:mm, 1:mm]
    alphahat0[mf0], Vs[mf0, mf0]
end

"""
The univariate smoother (missing_DiffuseKalmanSmootherH3_Z.m, `_smoother_univariate`) on the restricted state space, for the period-0 state and
its covariance (restricted to the states): kalman_algo 2, or the multivariate smoother's switch when the forecast-error covariance is singular.
Correlated measurement errors are put in the state vector (Durbin and Koopman, 2012, section 6.4.3), as DsgeSmoother.m does.
"""
function _smoothed_initial_state_univariate(is::InitStates, T, R, Q, H, Z, Y, dix, a_pred, a0, P0)
    est = is.est
    mm, pp = size(T, 1), size(Z, 1)
    ktol = Float64(est.options["kalman_tol"])
    if all(abs.(H .- Diagonal(diag(H))) .< 1e-14)
        alphahat0, V0 = _univariate_period0(Matrix{Float64}(T), Matrix{Float64}(R), Matrix{Float64}(Q), diag(H), Z, Y, dix,
                                            Vector{Float64}(a_pred), Vector{Float64}(a0), Matrix{Float64}(P0), ktol)
    else
        Tx = _blkdiag(Matrix{Float64}(T), zeros(pp, pp)); Rx = _blkdiag(Matrix{Float64}(R), Matrix{Float64}(I, pp, pp))
        Qx = _blkdiag(Matrix{Float64}(Q), H); Zx = [Z Matrix{Float64}(I, pp, pp)]
        alphahat0, V0 = _univariate_period0(Tx, Rx, Qx, zeros(pp), Zx, Y, dix, vcat(a_pred, zeros(pp)), vcat(a0, zeros(pp)),
                                            _blkdiag(Matrix{Float64}(P0), H), ktol)
        alphahat0, V0 = alphahat0[1:mm], V0[1:mm, 1:mm]
    end
    alphahat0[is.mf0], V0[is.mf0, is.mf0]
end

"""
missing_DiffuseKalmanSmootherH3_Z.m (no diffuse periods, no OccBin, smoother_redux, smoothed state uncertainty) up to the period-0 state:
`(alphahat0, V0)`. `a_pred` is the first prediction, `a0`/`P0` the period-0 state and covariance (`P0` is also the first prediction's covariance,
lik_init = 1). Observations are processed one at a time; every product in Octave's order in Octave mode.
"""
function _univariate_period0(T, R, Q, Hd, Z, Y, dix, a_pred, a0, P0, ktol)
    mt = _imt
    mm, smpl, rr = size(T, 1), size(Y, 2), size(Q, 1)
    QQ = mt(mt(R, Q), R; tb=true)                                   # R*Q*transpose(R)
    a = copy(a_pred)
    P = copy(P0)
    vs = [Dict{Int,Float64}() for _ in 1:smpl]; Fs = [Dict{Int,Float64}() for _ in 1:smpl]; Ks = [Dict{Int,Vector{Float64}}() for _ in 1:smpl]
    for t in 1:smpl
        for i in dix[t]
            Zi = Z[i, :]
            v = Y[i, t] - Float64(mt(reshape(Zi, 1, :), a)[1])        # Y(i,t) - Zi*a(:,t)
            F = Float64(mt(mt(reshape(Zi, 1, :), P), Zi)[1]) + Hd[i]   # Zi*P*Zi' + H(i)
            K = vec(mt(P, Zi))                                        # P*Zi'
            vs[t][i] = v; Fs[t][i] = F; Ks[t][i] = K
            if F > ktol
                a = a .+ (K .* v) ./ F
                P = P .- (K * K') ./ F
                P = (P .+ P') ./ 2
            end
        end
        a = vec(mt(T, a))                                            # T*a(:,t) + C
        P = mt(mt(T, P), T; tb=true) .+ QQ
        P = (P .+ P') ./ 2
    end
    ri = zeros(mm)
    Ni = zeros(mm, mm)
    Id = Matrix{Float64}(I, mm, mm)
    for t in smpl:-1:1
        for i in reverse(dix[t])
            F = Fs[t][i]
            F > ktol || continue
            Zi = Z[i, :]
            Li = Id .- (Ks[t][i] * Zi') ./ F                          # eye(mm) - Ki*Z(i,:)/Fi
            ri = (Zi ./ F) .* vs[t][i] .+ vec(mt(Li, ri; ta=true))     # Z(i,:)'/Fi*v + Li'*ri
            Ni = (Zi ./ F) * Zi' .+ mt(mt(Li, Ni; ta=true), Li)        # Z(i,:)'/Fi*Z(i,:) + Li'*Ni*Li
        end
        ri = vec(mt(T, ri; ta=true))                                 # T'*ri
        Ni = mt(mt(T, Ni; ta=true), T)                               # T'*Ni*T
    end
    alphahat0 = a0 .+ vec(mt(P0, ri))                                # a0 + P0*r0
    RQ = mt(R, Q)
    ptmp = [P0 RQ; RQ' Q]
    ntmp = zeros(mm + rr, mm + rr)
    ntmp[1:mm, 1:mm] = Ni
    V0 = ptmp .- mt(mt(ptmp, ntmp), ptmp)
    alphahat0, V0[1:mm, 1:mm]
end

"""
`occbin.DSGE_smoother` at `theta` as draw_init_state_from_smoother.m runs it (lik_init = 1, the estimated initial states off, smoothed state
uncertainty on): the smoothed period-0 state and its covariance restricted to the states, in the order of `dr.state_var`.
"""
function _occbin_smoothed_initial_state(is::InitStates, theta::AbstractVector)
    is.n_calls[:smoother] += 1
    est = is.est
    o = est.options
    # docs/METHODS_AUDIT.md row 193: draw_init_state_from_smoother.m sets smoother_redux (the OccBin smoother on the restricted state space,
    # observed variables and states); JDyn's OccBin smoother runs on every endogenous variable, which gives the same smoothed states
    warn_once(est.model, "draw_init_state_from_smoother: the OccBin smoother runs on the full state vector (Dynare: smoother_redux, the observed " *
                         "and predetermined variables); the smoothed initial states are the same up to rounding")
    Q, Hm = covariances(est, theta)
    ob = occbin_at(est, theta)
    oc = occbin_options(est)
    Y = _occbin_observations(est, ob)
    di = est.data_index === nothing ? nothing : est.data_index
    sm = occbin_smoother(ob, Y, Q, Hm, est.obs_decl, oc; data_index=di, lik_init=1, qz_criterium=o["qz_criterium"],
                         Harvey_scale_factor=Float64(o["Harvey_scale_factor"]), kalman_tol=Float64(o["kalman_tol"]), want_V=true,
                         initial_state=_occbin_initial_state(est.model, ob.ys, ob.params), replicate=is.replicate_bugs)
    is.last_occbin_smoother = sm
    _, _, cnt = dr_ordering(est.model.lead_lag_incidence)
    sdr = collect(cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth)      # positions of dr.state_var in decision-rule order
    sm.smoothed0[is.state_var], Matrix{Float64}(sm.V0[sdr, sdr])
end

# ------------------------------------------------------------------------------------------------ draw_init_state_from_smoother.m
"""
`[xparam1, logpost0, neval] = draw_init_state_from_smoother(init, ...)`: a Metropolis-Hastings draw of the initial states around the smoothed (or
the previous) ones. `init`: `true` (initialisation: one draw, no acceptance step) or `(false, n)` / `false` (`n` draws, default 5: `n` proposals, or as Dynare as many
proposals as it takes to accept `n` of them, `init-state-draw-no-proposal-density`).
`r` is the random source (Dynare's global stream); `logpost0` the log posterior at `xparam1`. Returns `(xparam1, logpost0, neval)`.
"""
# Debugging hook (call-by-call comparison with Octave): a function (event::Symbol, data::NamedTuple) called at the end of draw_init_state
# (:draw) and after each smoother of it (:smoother)
const _DIS_TRACE = Ref{Any}(nothing)

function draw_init_state(is::InitStates, init, xparam1::AbstractVector, logpost0::Real, r)
    tr = _DIS_TRACE[]
    tr === nothing && return _draw_init_state(is, init, xparam1, logpost0, r)
    out = _draw_init_state(is, init, xparam1, logpost0, r)
    tr(:draw, (init=init, x_in=copy(Float64.(xparam1)), lp_in=logpost0, x_out=copy(out[1]), lp_out=out[2], neval=out[3]))
    out
end

function _draw_init_state(is::InitStates, init, xparam1::AbstractVector, logpost0::Real, r)
    is.n_calls[:draw] += 1
    est = is.est
    target = 5
    if !(init isa Bool)
        target = Int(init[2]); init = Bool(init[1])
    end
    init && (target = 1)
    x = Float64.(collect(xparam1))
    neval = 0
    sv_, IB, mf0 = is.state_var, is.index, is.mf0
    ys0 = ys_of(is, x)
    ys_s = ys0[sv_]                                           # log(dr.ys) of the states under loglinear
    loglin = _est_flag(est.options["loglinear"])
    ysl_s = loglin ? ys_levels_of(is, x)[sv_] : ys_s          # dr.ys (levels)
    slb, sub = is.slb, is.sub
    sqrt_eps = sqrt(eps())
    store = x[IB]                                             # store_endo_initial_state.values(dr.state_var)
    if init
        # the Pstar and the zero smoothed state set here are overwritten by the linear DsgeSmoother, which runs in either case at the
        # initialisation (OccBin: "use linear smoother to initialize")
        _, info = get_pstar(is, x)
        info == 0 || return x, logpost0, neval
    end
    init || dynare_bug("init-state-draw-no-proposal-density", is.replicate_bugs) || return _draw_init_state_mh(is, x, Float64(logpost0), target, ys0, r)
    lp_(xp) = log_posterior(est, xp; bounds=(is.mlb, is.mub))
    alphahat0, V0 = if is.occbin && !init
        # OccBin: first check that the PKF with latent states (lik_init = 1, rejection threshold logpost0 - 10) gives a sensible likelihood,
        # then the OccBin smoother; the linear smoother when the check fails (error 313)
        logpost2 = rejection_log_posterior(est, x, logpost0 - 10; bounds=(is.mlb, is.mub), unconditional=true)
        neval += 1
        (logpost0 - logpost2) < 1e3 ? _occbin_smoothed_initial_state(is, x) : _smoothed_initial_state(is, x)
    else
        _smoothed_initial_state(is, x)
    end
    _DIS_TRACE[] === nothing || _DIS_TRACE[](:smoother, (x=copy(x), alphahat0=copy(alphahat0), V0=copy(V0)))
    U, sv = _isvd(0.5 .* (V0 .+ V0'))
    isel = findall(>(is.kalman_tol), sv)
    S = zeros(0, 0)
    if !isempty(isel)
        X = Matrix(Diagonal(sv[isel]))
        Rc = try
            octave_exact() ? ochol(X) : Matrix(cholesky(Symmetric(X)).U)
        catch e
            e isa LinearAlgebra.PosDefException || rethrow()
            throw(InitStateError("chol: input matrix must be positive definite"))
        end
        S = Matrix(Rc')
    end
    rank = size(S, 2)
    U = U[:, isel]
    clip(xp) = begin
        if !(all(xp .>= slb) && all(xp .<= sub))
            lo = xp .< slb; xp[lo] = slb[lo] .+ sqrt_eps
            hi = xp .> sub; xp[hi] = sub[hi] .- sqrt_eps
        end
        xp
    end
    inside(xp) = all(xp .>= slb) && all(xp .<= sub)
    logpost = lp_
    smooth_optimal = true
    logpostSMO = NaN
    if !init
        xproposal = copy(x)
        # alphahat01(dr.state_var) + dr.ys(dr.state_var); loglinear: exp(alphahat01(dr.state_var)).*dr.ys(dr.state_var)
        xproposal[IB] = loglin ? _mexp.(alphahat0) .* ysl_s : alphahat0 .+ ys_s
        xproposal = clip(xproposal)
        xcheck, icheck = set_init_state(is, xproposal, ys0)
        icheck && (xproposal = xcheck)
        logpost1 = logpost(xproposal)
        neval += 1
        logpost1 < logpost0 && (smooth_optimal = false)
        logpostSMO = logpost1
        smooth_optimal || (alphahat0 = loglin ? _mlog.(store) .- ys_s : store .- ys_s)     # store_endo_initial_state.values - dr.ys (logs: log - log)
    end
    naccepted = 0
    nattempts = 0
    xproposal = copy(x)
    while naccepted < target && nattempts < 10
        niter = 0
        nattempts += 1
        while naccepted < target && niter < 20
            niter += 1
            out_of_bounds = true
            icount = 0
            while out_of_bounds && icount < 10
                icount += 1
                draw_base = Random.randn(r, rank)
                yhat = isempty(isel) ? copy(alphahat0) : vec(_imt(_imt(U, S), draw_base)) .+ alphahat0
                xproposal = copy(x)
                # update_parameters_filter_initial_state: dr.ys + alphahat01, or exp(log(dr.ys) + alphahat01) under loglinear
                xproposal[IB] = loglin ? _mexp.(ys_s .+ yhat) : ys_s .+ yhat
                inside(xproposal) && (out_of_bounds = false)
            end
            out_of_bounds && (xproposal = clip(xproposal))
            xcheck, icheck = set_init_state(is, xproposal, ys0)
            icheck && (xproposal = xcheck)
            if init
                naccepted = 1
                x = xproposal
                break
            end
            lnrand = log(rand(r))
            if is.fast_rejection
                # fast_likelihood_evaluation_for_rejection: the likelihood with an early-rejection threshold, recomputed in full when it passes
                fval = lnrand + logpost0 - 10
                logpost1 = rejection_log_posterior(est, xproposal, fval; bounds=(is.mlb, is.mub))
                neval += 1
                if logpost1 >= fval
                    logpost1 = logpost(xproposal)
                    neval += 1
                end
            else
                logpost1 = logpost(xproposal)
                neval += 1
            end
            local accepted
            if logpost1 < logpost0
                rr = logpost1 - logpost0
                if logpost1 > -Inf && lnrand < rr
                    accepted = true
                    x = xproposal
                else
                    accepted = false
                    logpost1 = logpost0
                end
            else
                x = xproposal
                accepted = true
            end
            if accepted
                logpost0 = logpost1
                naccepted += 1
                store = x[IB]
                logpostSMO < logpost0 && (smooth_optimal = false)
                if !smooth_optimal
                    # draw_init_state_from_smoother.m line 314: alphahat0 = store_endo_initial_state.values - dr.ys, in levels also under loglinear
                    # (lines 216-220 take logs): Dynare 7.2 centres the next proposals on a level deviation where the states are log deviations
                    alphahat0 = (loglin && !dynare_bug("draw-init-state-loglinear-rw-center", is.replicate_bugs)) ? _mlog.(store) .- ys_s :
                                (loglin ? store .- ysl_s : store .- ys_s)
                end
            end
        end
        init && break
        naccepted == 0 && (S = S .* 0.66)
    end
    x, logpost0, neval
end

"""
`draw_init_state_from_smoother.m` as a Metropolis-Hastings step that leaves the posterior distribution of the initial states given the other parameters unchanged
(`init-state-draw-no-proposal-density`): `n` proposals, by turns from the smoothed distribution of the period-0 state (accepted with the ratio of the posterior kernels
times the inverse ratio of the proposal densities) and around the current state with the same covariance matrix (a symmetric proposal). In a linear model the smoothed
distribution is the posterior distribution, and every proposal of the first kind is accepted. Dynare leaves out the proposal densities, goes on until `n` proposals are
accepted, and changes the proposal with what was accepted. Returns `(xparam1, logpost0, neval)`.
"""
function _draw_init_state_mh(is::InitStates, x::Vector{Float64}, logpost0::Float64, n::Int, ys0::Vector{Float64}, r)
    est, IB = is.est, is.index
    ys_s, loglin = ys0[is.state_var], _est_flag(est.options["loglinear"])
    # the proposal must not depend on the current states: OccBin's smoother, or the linear one where that fails (Dynare compares the likelihood with that of the current states)
    q = nothing
    if is.occbin
        q = try
            _occbin_smoothed_initial_state(is, x)
        catch e
            e isa Union{EstimationError,OccbinError,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,LinearAlgebra.PosDefException,DomainError} || rethrow()
            nothing
        end
        q === nothing || (all(isfinite, q[1]) && all(isfinite, q[2])) || (q = nothing)
    end
    m, V = q === nothing ? _smoothed_initial_state(is, x) : q
    _DIS_TRACE[] === nothing || _DIS_TRACE[](:smoother, (x=copy(x), alphahat0=copy(m), V0=copy(V)))
    Pstar, _ = get_pstar(is, x)
    U, s = _isvd(0.5 .* (V .+ V'))
    on = findall(>(1e-12 * maximum(diag(Pstar)[is.mf0])), s)                 # (above rounding error)
    W, sd = U[:, on], sqrt.(s[on])
    dev(y) = loglin ? _mlog.(y[IB]) .- ys_s : y[IB] .- ys_s
    lnq(d) = -sum(abs2, (W' * (d .- m)) ./ sd) / 2
    neval = 0
    for k in 1:n
        d0 = dev(x)
        d = (isodd(k) ? m : d0) .+ W * (sd .* Random.randn(r, length(on)))
        lnu = log(rand(r))
        y = copy(x)
        y[IB] = loglin ? _mexp.(ys_s .+ d) : ys_s .+ d
        (all(y .>= is.slb) && all(y .<= is.sub)) || continue
        y, projected = set_init_state(is, y, ys0)
        projected && (d = dev(y))
        lnratio = isodd(k) ? lnq(d0) - lnq(d) : 0.0
        logpost1 = if is.fast_rejection                                       # stops the filter once the proposal cannot be accepted any more
            v = rejection_log_posterior(est, y, lnu + logpost0 - lnratio - 10; bounds=(is.mlb, is.mub))
            neval += 1
            v >= lnu + logpost0 - lnratio - 10 ? (neval += 1; log_posterior(est, y; bounds=(is.mlb, is.mub))) : v
        else
            neval += 1
            log_posterior(est, y; bounds=(is.mlb, is.mub))
        end
        logpost1 > -Inf && lnu < logpost1 - logpost0 + lnratio && ((x, logpost0) = (y, logpost1))
    end
    x, logpost0, neval
end
