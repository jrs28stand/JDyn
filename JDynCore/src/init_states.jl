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
_init_offset(est::Estimation) = length(est.groups.vx) + length(est.groups.vn) + length(est.groups.cx) + length(est.groups.cn)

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
    a0[st] = values[st] .- ys[st]
    a0
end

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
end

function InitStates(est::Estimation, kernel_bounds, sampler_bounds)
    o = est.options
    isempty(est.groups.i) && throw(EstimationError("InitStates: the estimation has no 'init' parameters"))
    _est_flag(o["loglinear"]) && throw(EstimationError("estimate_initial_states_endogenous_prior with loglinear is not supported"))
    est.data_index === nothing || throw(EstimationError("estimate_initial_states_endogenous_prior with missing observations is not supported: draw_init_state_from_smoother's unconditional smoother is only ported for complete data"))
    est.trend_expr === nothing || throw(EstimationError("estimate_initial_states_endogenous_prior with observation_trends is not supported"))
    off = _init_offset(est)
    InitStates(est, Float64.(kernel_bounds[1]), Float64.(kernel_bounds[2]), Float64.(sampler_bounds[1]), Float64.(sampler_bounds[2]),
               est.state_var, est.restrict_columns, collect(off+1:off+length(est.groups.i)), Float64(o["kalman_tol"]),
               Dict(:pstar => 0, :set_init_state => 0, :draw => 0, :smoother => 0))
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
`[xparam1, icheck] = set_init_state(xparam1, ys0, ...)`: projects the initial states on the null space of the unconditional state covariance;
`icheck` is true only if `xparam1` was modified.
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
    a = ((values .- ys[sv_]) .+ ys[sv_]) .- ys0[sv_]
    nn == 0 && return x, false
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
    mycheck > is.kalman_tol || return x, false
    ns = length(sv_)
    rest = setdiff(1:ns, im)
    a1 = copy(a)
    A = Matrix(UPN[im, :]')
    rhs = vec(_imt(UPN[rest, :], a[rest]; ta=true))
    sol = octave_exact() ? omldivide(-A, rhs) : (-A) \ rhs
    a1[im] = vec(sol)
    x[is.index] = a1 .+ ys[sv_]
    x, true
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
    Y = permutedims(est.data) .- ys[est.obs_decl]
    smpl = size(Y, 2)
    ktol = Float64(est.options["kalman_tol"])
    rr = size(Q, 1)
    mt = _imt
    QQ = mt(mt(R, Q), R; tb=true)                                   # QQ = R*Q*transpose(R)
    a = zeros(mm)                                                   # a_initial = T*zeros
    P = copy(P0)
    H = Matrix{Float64}(Hm)
    vs = Vector{Vector{Float64}}(undef, smpl); iFs = Vector{Matrix{Float64}}(undef, smpl); Ls = Vector{Matrix{Float64}}(undef, smpl)
    for t in 1:smpl
        P = _lowersym(P)                                            # make sure P is symmetric
        v = Y[:, t] .- vec(mt(Z, a))                                # v = Y - ZZ*a
        F = mt(mt(Z, P), Z; tb=true) .+ H                           # F = ZZ*P*ZZ' + H
        dF = diag(F)
        (any(<(ktol), dF) || !all(isfinite, dF)) && throw(InitStateError("the forecast-error covariance is singular in draw_init_state_from_smoother's unconditional smoother (Dynare switches to the univariate smoother, which is not ported)"))
        sig = sqrt.(dF)
        ss = sig * sig'
        iFt, rc = _sm_inv_rcond(F ./ ss)
        (iFt === nothing || !(rc >= ktol)) && throw(InitStateError("the forecast-error covariance is singular in draw_init_state_from_smoother's unconditional smoother (Dynare switches to the univariate smoother, which is not ported)"))
        iF = iFt ./ ss
        PZI = mt(mt(P, Z; tb=true), iF)                             # P*ZZ'*iF
        atilde = a .+ vec(mt(PZI, v))
        K = mt(T, PZI)
        L = T .- mt(K, Z)
        P = mt(mt(T, P), L; tb=true) .+ QQ                          # T*P*L' + QQ
        a = vec(mt(T, atilde))
        vs[t] = v; iFs[t] = iF; Ls[t] = L
    end
    r = zeros(mm)
    N = zeros(mm, mm)
    for t in smpl:-1:1
        ZiF = mt(Z, iFs[t]; ta=true)                                # ZZ'*iF
        r = vec(mt(ZiF, vs[t])) .+ vec(mt(Ls[t], r; ta=true))
        N = mt(ZiF, Z) .+ mt(mt(Ls[t], N; ta=true), Ls[t])
    end
    r0 = vec(mt(T, r; ta=true))                                     # L0'*r(:,1)
    alphahat0 = zeros(mm) .+ vec(mt(P0, r0))                        # a0 + P0*r0
    N0 = mt(mt(T, N; ta=true), T)                                   # L0'*N(:,:,1)*L0
    RQ = mt(R, Q)
    ptmp = [P0 RQ; RQ' Q]
    ntmp = zeros(mm + rr, mm + rr)
    ntmp[1:mm, 1:mm] = N0
    V0 = ptmp .- mt(mt(ptmp, ntmp), ptmp)
    mf0 = is.mf0
    Vs = V0[1:mm, 1:mm]
    alphahat0[mf0], Vs[mf0, mf0]
end

# ------------------------------------------------------------------------------------------------ draw_init_state_from_smoother.m
"""
`[xparam1, logpost0, neval] = draw_init_state_from_smoother(init, ...)`: a Metropolis-Hastings draw of the initial states around the smoothed (or
the previous) ones. `init`: `true` (initialisation: one draw, no acceptance step) or `(false, n)` / `false` (`n` accepted draws, default 5).
`r` is the random source (Dynare's global stream); `logpost0` the log posterior at `xparam1`. Returns `(xparam1, logpost0, neval)`.
"""
function draw_init_state(is::InitStates, init, xparam1::AbstractVector, logpost0::Real, r)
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
    ys_s = ys0[sv_]
    slb, sub = is.slb, is.sub
    sqrt_eps = sqrt(eps())
    store = x[IB]                                             # store_endo_initial_state.values(dr.state_var)
    if init
        # the Pstar and the zero smoothed state set here are only used by the OccBin smoother: for the linear one (the only one ported)
        # DsgeSmoother runs in either case and overwrites alphahat0 and state_uncertainty0
        _, info = get_pstar(is, x)
        info == 0 || return x, logpost0, neval
    end
    alphahat0, V0 = _smoothed_initial_state(is, x)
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
    logpost(xp) = log_posterior(est, xp; bounds=(is.mlb, is.mub))
    smooth_optimal = true
    logpostSMO = NaN
    if !init
        xproposal = copy(x)
        xproposal[IB] = alphahat0 .+ ys_s                      # alphahat01(dr.state_var) + dr.ys(dr.state_var)
        xproposal = clip(xproposal)
        xcheck, icheck = set_init_state(is, xproposal, ys0)
        icheck && (xproposal = xcheck)
        logpost1 = logpost(xproposal)
        neval += 1
        logpost1 < logpost0 && (smooth_optimal = false)
        logpostSMO = logpost1
        smooth_optimal || (alphahat0 = store .- ys_s)           # store_endo_initial_state.values - dr.ys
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
                xproposal[IB] = ys_s .+ yhat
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
            logpost1 = logpost(xproposal)
            neval += 1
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
                smooth_optimal || (alphahat0 = store .- ys_s)
            end
        end
        init && break
        naccepted == 0 && (S = S .* 0.66)
    end
    x, logpost0, neval
end
