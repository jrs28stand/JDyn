# The corrected nonlinear filters (JDyn's default) and the dispatch between them and Dynare 7.2's (src/nonlinear_filters.jl,
# the `_dynare_*` functions, reproduced with `replicate_dynare_bugs`). Port of pydyn/nonlinear_filters_corrected.py.
#
# The Gaussian proposal on (previous state, innovations), its importance weights, the Gaussian sum filter built on them, the
# conditional particle filter in the space of the innovations, the predictive density of the nonlinear Kalman filter, the scale
# of the auxiliary filter's first stage and the whitened smooth resampling follow the design of Stephane Adjemian's draft merge
# request "Fixes and improvements for nonlinear filters" (https://git.dynare.org/Dynare/dynare/-/merge_requests/2672, head
# 290f0fc0; Copyright (C) 2009-2026 Dynare Team, GPL-3.0-or-later), written anew with other numerics (square-root updates) and
# with missing observations, which the merge request does not have.
#
# In Dynare's reduced form the observed variables of period t are functions of the state of t-1 and of the innovations of t,
#     s_t = g_s(s_{t-1}, e_t),   y_t = g_y(s_{t-1}, e_t) + v_t,   e_t ~ N(0, Q),   v_t ~ N(0, H),
# so a proposal, and the density of y_t, live in the space of z = (z1, z2) with s_{t-1} = m + S z1 and e_t = L z2.
#
# Missing observations (NaN): each period uses only the observed rows of the data, of g_y and of H (H[i, i] is factorised for
# each pattern). A period without any observation propagates the state distribution with shocks, adds exactly 0 to the log
# likelihood and neither weights nor resamples. docs/NONLINEAR_FILTERS.md.

const _LOG2PI = log(2 * pi)
const _CPF_BLOCK = 200_000            # most columns passed to the law of motion at once by the conditional particle filter
const _CPF_BLOCK_ENTRIES = 4_000_000  # ... and most entries of its regressor matrix (large models)

# ---------------------------------------------------------------------------------------------------- observed rows
"The observed rows of a period: `rows` (empty: nothing), `H[rows, rows]`, its lower Cholesky factor, `p log(2π) + log det`."
struct ObservedRows
    rows::Vector{Int}
    H::Matrix{Float64}
    L::Matrix{Float64}
    cst::Float64
end

"""
    observed_sets(Y, H; factor=true) -> Vector{ObservedRows}, one per period of `Y` (p x T, NaN = missing), computed once per
    pattern. With `factor=false`, H may be singular.
"""
function observed_sets(Y::AbstractMatrix{Float64}, H::Matrix{Float64}; factor::Bool=true)
    cache = Dict{Vector{Int},ObservedRows}()
    map(axes(Y, 2)) do t
        rows = findall(!isnan, view(Y, :, t))
        get!(cache, rows) do
            Hi = H[rows, rows]
            if isempty(rows) || !factor
                ObservedRows(rows, Hi, zeros(0, 0), length(rows) * _LOG2PI)
            else
                F = cholesky(Symmetric(Hi, :L); check=false)
                issuccess(F) || throw(NonlinearFilterError("the measurement-error covariance matrix is not positive definite"))
                L = Matrix(F.L)
                ObservedRows(rows, Hi, L, length(rows) * _LOG2PI + 2 * sum(log, diag(L)))
            end
        end
    end
end

_has_missing(Y) = any(isnan, Y)

function _refuse_missing(Y, replicate::Bool)
    replicate && _has_missing(Y) &&
        throw(NonlinearFilterError("initial_estimation_checks:: particle filtering does not support missing observations " *
                                   "(Dynare 7.2; JDyn's default, without replicate_dynare_bugs, handles them)"))
    nothing
end

# ---------------------------------------------------------------------------------------------------- square roots
"Lower triangular `S` with a non-negative diagonal and `S S' = A'A` (square, as many rows as `A` has columns)."
function _lower_factor(A::AbstractMatrix{Float64})
    k, m = size(A)
    R = Matrix(qr(k < m ? vcat(A, zeros(m - k, m)) : A).R)
    @inbounds for i in 1:m
        R[i, i] < 0 && (R[i, :] .*= -1)
    end
    permutedims(R)
end

"""
    semidefinite_root(P) -> S or nothing

`S` (lower triangular) with `S S' = P` for a positive semi-definite `P`: the Cholesky factor, with a zero column where the pivot
vanishes (its continuous extension: the sigma points keep their number and orientation). `nothing` if `P` is not finite or has a
negative direction beyond rounding. The tolerances are relative to each state's own variance, so that they do not depend on the units. If
that fails, a second try floors the standard deviations at a thousandth of the largest one: a variance that is zero up to rounding, and
may have come out slightly negative, is then judged against the size of the others.
"""
function semidefinite_root(P::AbstractMatrix{Float64})
    all(isfinite, P) || return nothing
    F = cholesky(Symmetric(P, :L); check=false)
    issuccess(F) && return Matrix(F.L)
    d = diag(P)
    if !any(<(0), d)
        L = _semidefinite_root(P, [x > 0 ? sqrt(x) : 1.0 for x in d])
        L === nothing || return L
    end
    dmax = maximum(d; init=0.0)
    dmax > 0 ? _semidefinite_root(P, [sqrt(max(x, 1e-6 * dmax)) for x in d]) : nothing
end

"`semidefinite_root` with the standard deviations `s` as units."
function _semidefinite_root(P::AbstractMatrix{Float64}, s::Vector{Float64})
    n = length(s)
    C = P ./ s ./ s'
    eigmin(Symmetric(0.5 .* (C .+ C'))) < -1e-9 * n && return nothing
    L = zeros(n, n)
    for j in 1:n
        piv = C[j, j]
        for k in 1:j-1
            piv -= L[j, k]^2
        end
        if piv > 1e-13 * n
            L[j, j] = sqrt(piv)
            for i in j+1:n
                v = C[i, j]
                for k in 1:j-1
                    v -= L[i, k] * L[j, k]
                end
                L[i, j] = v / L[j, j]
            end
        end
    end
    L .* s
end

"Mean and lower square root of the covariance of the nodes `X` (n x K); root `nothing` if not positive semi-definite."
function _moments(X::AbstractMatrix{Float64}, w::Vector{Float64}, wc::Vector{Float64}=w)
    m = X * w
    D = X .- m
    all(isfinite, D) || return m, nothing
    all(>=(0), wc) && return m, _lower_factor(permutedims(D) .* sqrt.(wc))
    P = (D .* wc') * D'
    m, semidefinite_root(0.5 .* (P .+ P'))
end

"Nodes (dim x K) of the dim-variate standard normal, weights for means and for covariances."
function _nodes(kind::String, dim::Int, opts::ParticleOptions, stream::ParticleStream, draws::Int, what::String)
    if kind == "montecarlo"
        w = fill(1.0 / draws, draws)
        return stream_randn(stream, dim, draws), w, w
    elseif kind == "cubature"
        x, w1 = spherical_radial_sigma_points(dim)
        w = fill(w1, size(x, 1))
        return permutedims(x), w, w
    elseif kind == "unscented"
        x, w, wc = unscented_sigma_points(dim, opts.unscented_alpha, opts.unscented_beta, opts.unscented_kappa)
        return permutedims(x), w, wc
    end
    throw(NonlinearFilterError("This approximation for the $what is not implemented or unknown!"))
end

"The transitions of a filter run, one workspace per number of columns."
struct LawCache
    rf::NLReducedForm
    tr::Dict{Int,Transition}
end
LawCache(rf::NLReducedForm) = LawCache(rf, Dict{Int,Transition}())

"All restricted variables (levels) at t for the columns of `states` and `shocks`; the result is the workspace's matrix."
function _law!(lc::LawCache, states::AbstractMatrix{Float64}, shocks::AbstractMatrix{Float64})
    tr = get!(() -> Transition(lc.rf, size(shocks, 2)), lc.tr, size(shocks, 2))
    iterate_law_of_motion!(tr, states, shocks)
end

"The models of the periods with `heteroskedastic_filter`: the root of the shock covariance matrix and the transitions (shared by periods with the same rules)."
struct PeriodModels
    rf::Vector{NLReducedForm}
    L::Vector{Matrix{Float64}}
    law::Vector{LawCache}
end
"`PeriodModels` of `rf.path`, or `nothing` when the model is the same in all periods."
function _period_models(rf::NLReducedForm)::Union{Nothing,PeriodModels}
    path = rf.path
    path === nothing && return nothing
    laws = IdDict{Matrix{Float64},LawCache}()              # by ghx: forms that differ by Q only share it
    roots = IdDict{Matrix{Float64},Matrix{Float64}}()
    PeriodModels(path, [get!(() -> _shock_root(r.Q), roots, r.Q) for r in path], [get!(() -> LawCache(r), laws, r.ghx) for r in path])
end
_new_model(pm::PeriodModels, t::Int) = t == 1 || pm.rf[t] !== pm.rf[t-1]
_period_transition(pm::PeriodModels, t::Int, N::Int) = get!(() -> Transition(pm.law[t].rf, N), pm.law[t].tr, N)

# ---------------------------------------------------------------------------------------- Gaussian filter and Gaussian sum filter
"""
The Gaussian update of a vector z from its nodes: deviations `dO` (p x K) of the observables and `dZ` (r x K) of z. Returns the
correction of the mean, the lower square root of the updated covariance and the log predictive density of the prediction error
`err`, or `nothing` if a covariance is not positive definite.
"""
function _joint_update(dO::Matrix{Float64}, dZ::Matrix{Float64}, wc::Vector{Float64}, L::Matrix{Float64}, Hi::Matrix{Float64},
                       err::Vector{Float64})
    p, r = size(dO, 1), size(dZ, 1)
    (all(isfinite, dO) && all(isfinite, err) && all(isfinite, dZ)) || return nothing
    local F, C, S
    if all(>=(0), wc)                                       # square-root form: no cancellation with small measurement errors
        sw = sqrt.(wc)
        top = hcat(permutedims(dO) .* sw, permutedims(dZ) .* sw)
        M = _lower_factor(vcat(top, hcat(permutedims(L), zeros(p, r))))
        F, C, S = M[1:p, 1:p], M[p+1:end, 1:p], M[p+1:end, p+1:end]
        all(>(0), diag(F)) || return nothing
    else
        F = semidefinite_root((dO .* wc') * dO' .+ Hi)
        (F === nothing || !all(>(0), diag(F))) && return nothing
        C = permutedims(LowerTriangular(F) \ ((dO .* wc') * dZ'))
        V = (dZ .* wc') * dZ' .- C * C'
        S = semidefinite_root(0.5 .* (V .+ V'))
        S === nothing && return nothing
    end
    u = LowerTriangular(F) \ err
    C * u, S, -0.5 * (p * _LOG2PI + dot(u, u)) - sum(log, diag(F))
end

"""
One period of the Gaussian filter from N(mean, SS'): `(log density of y, mean, root, cloud)` of the state of t, or `nothing`.

A Gaussian proposal for z given y_t is built with a Kalman update, and the density of y_t and the moments of s_t are computed by
importance sampling at the nodes (or draws) of `distribution_approximation`: with z = mu + R x, the weight is
p(y_t | z) phi(z) / q(z). In a linear model the weights are constant and equal to the exact predictive density.

With `distribution_approximation=montecarlo` the draws of a period without observations are returned as `cloud` and moved on in
the next one: refitting a normal distribution in every empty period loses the dependence between a persistent state and its
quadratic effects, and with it much of the variance.
"""
function _gaussian_step(lc::LawCache, y::AbstractVector{Float64}, obs::ObservedRows, mean::Vector{Float64}, S::Matrix{Float64},
                        Lq::Matrix{Float64}, opts::ParticleOptions, stream::ParticleStream, cloud::Union{Nothing,Matrix{Float64}},
                        collapse::Base.RefValue{Bool})
    rf = lc.rf
    i = obs.rows
    n = length(rf.mf0)
    r = n + size(Lq, 1)
    N = opts.number_of_particles
    mu = zeros(r)
    R = nothing
    if !isempty(i)
        x, w, wc = _nodes(opts.proposal_approximation, r, opts, stream, N, "proposal")
        tmp = _law!(lc, mean .+ S * x[1:n, :], Lq * x[n+1:r, :])
        O = tmp[rf.mf1[i], :]
        zm, om = x * w, O * w                               # the moments of z are those of the nodes (Monte Carlo draws)
        up = _joint_update(O .- om, x .- zm, wc, obs.L, obs.H, y[i] .- om)
        (up === nothing || !all(>(0), diag(up[2]))) && return nothing
        mu, R = zm .+ up[1], up[2]
    end
    x, w, _ = _nodes(opts.distribution_approximation, r, opts, stream, N, "distribution")
    z = R === nothing ? x : mu .+ R * x
    states = (R !== nothing || cloud === nothing) ? mean .+ S * z[1:n, :] : cloud
    tmp = _law!(lc, states, Lq * z[n+1:r, :])
    ll = 0.0
    if R !== nothing
        u = LowerTriangular(obs.L) \ (y[i] .- tmp[rf.mf1[i], :])
        K = size(x, 2)
        lw = Vector{Float64}(undef, K)
        ldR = sum(log, diag(R))
        @inbounds for k in 1:K
            s = obs.cst
            for a in axes(u, 1)
                s += u[a, k]^2
            end
            for a in 1:r
                s += z[a, k]^2 - x[a, k]^2
            end
            lw[k] = -0.5 * s + ldR
        end
        top = maximum(lw)
        isfinite(top) || return nothing
        w = w .* exp.(lw .- top)
        s = sum(w)
        s > 0 || return nothing                             # a negative node weight (small unscented_alpha) can do this
        ll = top + log(s)
        w ./= s
        maximum(abs, w) > 0.95 && opts.distribution_approximation != "montecarlo" && (collapse[] = true)
    end
    X = tmp[rf.mf0, :]
    mean, Sn = _moments(X, w)
    Sn === nothing && return nothing
    cloud = (R === nothing && opts.distribution_approximation == "montecarlo") ? X : nothing
    ll, mean, Sn, cloud
end

function _report_collapse(name::String, collapsed::Base.RefValue{Bool})
    collapsed[] && @warn("$name: in some periods one sigma point has more than 95% of the importance weight, so the filtered " *
                         "covariance collapses and the likelihood is unreliable (it can be wrong by many log points when the model " *
                         "is not close to linear). Use distribution_approximation=montecarlo, or filter_algorithm=nlkf, sis or " *
                         "apf. See docs/NONLINEAR_FILTERS.md.", _id=:sigma_point_collapse, maxlog=1)
    nothing
end

"H, the observed sets, the roots of the initial state variance and of Q; `nothing` if H is (numerically) singular."
function _corrected_setup(rf::NLReducedForm, Y::AbstractMatrix{Float64})
    H = _hmat(rf)
    _rcond(H) >= 1e-12 || return nothing
    S0, Lq = semidefinite_root(rf.StateVectorVariance), semidefinite_root(rf.Q)
    (S0 === nothing || Lq === nothing) &&
        throw(NonlinearFilterError("the covariance matrix of the initial states or of the shocks is not positive semi-definite"))
    observed_sets(Y, H), S0, Lq
end

function _corrected_gaussian_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    T = size(Y, 2)
    lik = fill(NaN, T)
    st = _corrected_setup(rf, Y)
    st === nothing && return NaN, lik, false
    obs, S, Lq = st
    mean = copy(rf.StateVectorMean)
    lc = LawCache(rf)
    cloud = nothing
    collapse = Ref(false)
    pm = _period_models(rf)
    for t in 1:T
        pm === nothing || ((lc, Lq) = (pm.law[t], pm.L[t]))
        out = _gaussian_step(lc, view(Y, :, t), obs[t], mean, S, Lq, opts, stream, cloud, collapse)
        if out === nothing
            _report_collapse("gaussian_filter", collapse)
            return NaN, lik, false
        end
        lik[t], mean, S, cloud = out
    end
    _report_collapse("gaussian_filter", collapse)
    -sum(@view lik[start:end]), lik, false
end

# Gaussian sum filter: each of the mixture_state_variables components runs the Gaussian filter, its weight is multiplied by its
# density of y_t. The initial mixture has the mean and the covariance of the initial distribution.
function _corrected_gaussian_mixture_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    T = size(Y, 2)
    lik = fill(NaN, T)
    st = _corrected_setup(rf, Y)
    st === nothing && return NaN, lik, false
    obs, S0, Lq = st
    G, n = opts.mixture_state_variables, length(rf.mf0)
    lw = fill(-log(G), G)
    spread = [(-(G - 1) / 2 + k) / 10 for k in 0:G-1]
    share = n * sum(abs2, spread) / G                       # of the variance along the direction of the spread
    share > 0.5 && (spread .*= sqrt(0.5 / share))
    direction = S0 * ones(n)
    means = [rf.StateVectorMean .+ direction .* d for d in spread]
    root = S0 * Matrix(cholesky(Symmetric(Matrix(1.0I, n, n) .- sum(abs2, spread) / G)).L)
    roots = [root for _ in 1:G]
    clouds = Vector{Union{Nothing,Matrix{Float64}}}(nothing, G)
    lc = LawCache(rf)
    collapse = Ref(false)
    pm = _period_models(rf)
    for t in 1:T
        o = obs[t]
        pm === nothing || ((lc, Lq) = (pm.law[t], pm.L[t]))
        for g in 1:G
            lw[g] == -Inf && continue
            out = _gaussian_step(lc, view(Y, :, t), o, means[g], roots[g], Lq, opts, stream, clouds[g], collapse)
            if out === nothing                              # the component is dropped
                lw[g] = -Inf
            else
                lw[g] += out[1]
                means[g], roots[g], clouds[g] = out[2], out[3], out[4]
            end
        end
        top = maximum(lw)
        isfinite(top) || return NaN, lik, false
        lik[t] = isempty(o.rows) && all(isfinite, lw) ? 0.0 : top + log(sum(x -> exp(x - top), lw))
        lw .-= lik[t]
    end
    _report_collapse("gaussian_mixture_filter", collapse)
    -sum(@view lik[start:end]), lik, false
end

# ------------------------------------------------------------------------------------------- nonlinear (sigma-point) Kalman filter
function _corrected_nonlinear_kalman_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    T, n = size(Y, 2), length(rf.mf0)
    lik = fill(NaN, T)
    H = isempty(rf.H) ? zeros(size(Y, 1), size(Y, 1)) : rf.H
    S, Lq = semidefinite_root(rf.StateVectorVariance), semidefinite_root(rf.Q)
    (S === nothing || Lq === nothing || semidefinite_root(H) === nothing) &&
        throw(NonlinearFilterError("a covariance matrix (initial states, shocks or measurement errors) is not positive semi-definite"))
    obs = observed_sets(Y, H; factor=false)                 # H may be singular: only the predictive variance must be regular
    roots = Dict{Vector{Int},Matrix{Float64}}()
    mean = copy(rf.StateVectorMean)
    r = n + size(Lq, 1)
    x, w, wc = _nodes(opts.proposal_approximation, r, opts, stream, opts.number_of_particles, "proposal")
    xs, E = x[1:n, :], Lq * x[n+1:r, :]
    lc = LawCache(rf)
    pm = _period_models(rf)
    for t in 1:T
        i = obs[t].rows
        pm === nothing || ((lc, E) = (pm.law[t], pm.L[t] * x[n+1:r, :]))
        tmp = _law!(lc, mean .+ S * xs, E)
        X = tmp[rf.mf0, :]
        if isempty(i)
            mean, Sn = _moments(X, w, wc)
            if Sn === nothing
                lik[t] = -Inf
                return Inf, lik, false
            end
            S = Sn
            lik[t] = 0.0
            continue
        end
        L = get!(() -> semidefinite_root(obs[t].H), roots, i)
        O = tmp[rf.mf1[i], :]
        sm, om = X * w, O * w
        up = _joint_update(O .- om, X .- sm, wc, L, obs[t].H, Y[i, t] .- om)
        if up === nothing
            lik[t] = -Inf
            return Inf, lik, false
        end
        mean, S, lik[t] = sm .+ up[1], up[2], up[3]
    end
    -sum(@view lik[start:end]), lik, false
end

# ---------------------------------------------------------------------------------------------------- particle filters
"""
The initial particles N(StateVectorMean, S0 S0') and, with `pruning`, their pruned first-order part (levels): the Gaussian
deviation around the steady state (the constant `StateVectorMean - steady state` is the second-order part). Dynare 7.2 sets it to
the whole state (`particle-pruned-initial-state`). The deviation of a stated initial state (filter_initial_state) belongs to the first-order part. At order 3 the components of the pruned state add up to the state: the first-order part, the
constant, and zero; Dynare starts all three at the whole state, that is at three times the deviation.
"""
function initial_particles(rf::NLReducedForm, S0::Matrix{Float64}, N::Int, stream::ParticleStream, pruning::Bool, replicate::Bool)
    dev = S0 * stream_randn(stream, size(S0, 2), N)
    X = dev .+ rf.StateVectorMean
    pruning || return X, nothing
    ss = rf.state_variables_steady_state
    (rf.order == 3 || rf.StateVectorMean != ss) && dynare_bug("particle-pruned-initial-state", replicate) &&
        return X, rf.order == 3 ? repeat(X, 3) : copy(X)
    a0 = something(rf.initial_state, zero(ss))
    first = dev .+ (ss .+ a0)
    X, rf.order == 3 ? vcat(first, repeat(rf.StateVectorMean .- a0, 1, N), repeat(ss, 1, N)) : first
end

"The factor of the initial covariance: `chol` in Dynare 7.2, which stops if it is singular; it may be singular here."
function _initial_root(rf::NLReducedForm, replicate::Bool)
    U = _chol_upper(rf.StateVectorVariance)
    U === nothing || return Matrix(U')
    S = semidefinite_root(rf.StateVectorVariance)
    (S === nothing || dynare_bug("nonlinear-singular-initial-covariance", replicate)) &&
        throw(NonlinearFilterError("chol: the initial state variance is not positive definite (Dynare stops with an error)"))
    S
end

# Conditional particle filter: for each particle (state of t-1) a Gaussian approximation of the innovations of t given y_t, in
# units of Lq, from the nodes. amisanotristani: weights = the Gaussian approximation of p(y_t | s_{t-1}), exact in a linear model
# only; murrayjonesparslow: the exact importance weights.
# Loops for the small matrices of one particle's proposal (LAPACK's call overhead dominates at these sizes).
"Cholesky factor of the symmetric `A` (lower triangle read) in its lower triangle; `false` if not positive definite."
function _small_chol!(A::Matrix{Float64})
    n = size(A, 1)
    @inbounds for j in 1:n
        d = A[j, j]
        for k in 1:j-1
            d -= A[j, k]^2
        end
        d > 0 || return false                  # also catches NaN
        d = sqrt(d)
        A[j, j] = d
        for i in j+1:n
            v = A[i, j]
            for k in 1:j-1
                v -= A[i, k] * A[j, k]
            end
            A[i, j] = v / d
        end
    end
    true
end

"`B <- L \\ B` with `L` the lower triangle of the argument."
function _small_forward!(L::Matrix{Float64}, B::AbstractVecOrMat{Float64})
    n = size(L, 1)
    @inbounds for c in axes(B, 2)
        for i in 1:n
            v = B[i, c]
            for k in 1:i-1
                v -= L[i, k] * B[k, c]
            end
            B[i, c] = v / L[i, i]
        end
    end
    B
end

"`C <- A B'` (`sub`: `C <- C - A' B`)."
function _small_abt!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64})
    @inbounds for j in axes(C, 2), i in axes(C, 1)
        v = 0.0
        for k in axes(A, 2)
            v += A[i, k] * B[j, k]
        end
        C[i, j] = v
    end
    C
end

struct ProposalWork
    om::Vector{Float64}; zm::Vector{Float64}; err::Vector{Float64}; u::Vector{Float64}
    dO::Matrix{Float64}; dZ::Matrix{Float64}; wO::Matrix{Float64}; wZ::Matrix{Float64}
    V::Matrix{Float64}; C::Matrix{Float64}; W::Matrix{Float64}
end
ProposalWork(p, q, K) = ProposalWork(zeros(p), zeros(q), zeros(p), zeros(p), zeros(p, K), zeros(q, K), zeros(p, K), zeros(q, K),
                                     zeros(p, p), zeros(p, q), zeros(q, q))

"""
The proposal of one particle: `O` (p x K) the observables at the nodes `x` (q x K). Writes the mean in `mu`, the lower root of the
covariance in `R` and returns `(log predictive density, ok)`.
"""
function _propose!(wk::ProposalWork, mu::AbstractVector{Float64}, R::AbstractMatrix{Float64}, O::AbstractMatrix{Float64},
                   x::AbstractMatrix{Float64}, w::Vector{Float64}, wc::Vector{Float64}, y::Vector{Float64}, o::ObservedRows)
    p, K = size(O)
    q = size(x, 1)
    om, zm, err, u, dO, dZ, wO, wZ, V, C, W = wk.om, wk.zm, wk.err, wk.u, wk.dO, wk.dZ, wk.wO, wk.wZ, wk.V, wk.C, wk.W
    @inbounds for a in 1:p
        v = 0.0
        for k in 1:K
            v += O[a, k] * w[k]
        end
        om[a] = v
    end
    @inbounds for a in 1:q
        v = 0.0
        for k in 1:K
            v += x[a, k] * w[k]
        end
        zm[a] = v
    end
    ok = true
    @inbounds for k in 1:K
        for a in 1:p
            d = O[a, k] - om[a]
            ok &= isfinite(d)
            dO[a, k] = d
            wO[a, k] = d * wc[k]
        end
        for a in 1:q
            dZ[a, k] = x[a, k] - zm[a]
            wZ[a, k] = dZ[a, k] * wc[k]
        end
    end
    @inbounds for a in 1:p
        err[a] = y[a] - om[a]
        ok &= isfinite(err[a])
    end
    ok || return 0.0, false
    _small_abt!(V, wO, dO)
    V .+= o.H
    _small_abt!(C, wO, dZ)
    _small_chol!(V) || return 0.0, false                    # V <- F
    _small_forward!(V, C)                                   # C <- F \ C
    copyto!(u, err)
    _small_forward!(V, u)
    _small_abt!(W, wZ, dZ)
    @inbounds for b in 1:q, a in 1:q
        a >= b || continue
        v = 0.5 * (W[a, b] + W[b, a])
        for k in 1:p
            v -= C[k, a] * C[k, b]
        end
        W[a, b] = v
    end
    if _small_chol!(W)
        @inbounds for b in 1:q, a in 1:q
            R[a, b] = a >= b ? W[a, b] : 0.0
        end
    elseif all(>=(0), wc)                                   # small measurement errors: the difference lost its digits
        sw = sqrt.(wc)
        big = vcat(hcat(permutedims(dO) .* sw, permutedims(dZ) .* sw), hcat(permutedims(o.L), zeros(p, q)))
        M = _lower_factor(big)
        R .= @view M[p+1:end, p+1:end]
        all(i -> R[i, i] > 0, 1:q) || return 0.0, false
    else
        return 0.0, false
    end
    @inbounds for a in 1:q
        v = zm[a]
        for k in 1:p
            v += C[k, a] * u[k]
        end
        mu[a] = v
    end
    ld = -0.5 * (p * _LOG2PI + dot(u, u))
    @inbounds for a in 1:p
        ld -= log(V[a, a])
    end
    ld, true
end

function _corrected_conditional_particle_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    T, N = size(Y, 2), opts.number_of_particles
    lik = fill(NaN, T)
    st = _corrected_setup(rf, Y)
    st === nothing && return NaN, lik, false
    obs, S0, Lq = st
    q, ns = size(Lq, 1), length(rf.mf0)
    X = S0 * stream_randn(stream, size(S0, 1), N) .+ rf.StateVectorMean
    lw = fill(-log(N), N)
    mc = opts.proposal_approximation == "montecarlo"
    nodes, w, wc = mc ? (zeros(q, 0), fill(1.0 / cld(N, 10), cld(N, 10)), fill(1.0 / cld(N, 10), cld(N, 10))) :
                   _nodes(opts.proposal_approximation, q, opts, stream, 0, "proposal")
    K = mc ? cld(N, 10) : size(nodes, 2)
    nz = ns + q + ns * ns + q * q + ns * q
    step = max(1, min(_CPF_BLOCK, div(_CPF_BLOCK_ENTRIES, nz)) ÷ K)
    mu = Matrix{Float64}(undef, q, N)
    R = Array{Float64,3}(undef, q, q, N)
    ld = Vector{Float64}(undef, N)
    ok = fill(true, N)
    z = Matrix{Float64}(undef, q, N)
    lc = LawCache(rf)
    c = Vector{Float64}(undef, N); idx = Vector{Int}(undef, N)
    Xn = Matrix{Float64}(undef, ns, N)
    W = Vector{Float64}(undef, N)
    xi = Matrix{Float64}(undef, q, N)
    eps = Matrix{Float64}(undef, q, N)
    buffers = Dict{Int,NTuple{3,Matrix{Float64}}}()         # per block size: draws, shocks and states of the sigma points
    pm = _period_models(rf)
    for t in 1:T
        o = obs[t]
        if pm !== nothing && _new_model(pm, t)
            lc, Lq = pm.law[t], pm.L[t]
            empty!(buffers)                                 # (they hold Lq times the nodes)
        end
        i = o.rows
        if isempty(i)
            tmp = _law!(lc, X, Lq * stream_randn(stream, q, N))
            X = tmp[rf.mf0, :]
            lik[t] = 0.0
            continue
        end
        p = length(i)
        y = Y[i, t]
        wk = ProposalWork(p, q, K)
        rows = rf.mf1[i]
        O = Matrix{Float64}(undef, p, K)
        for a in 1:step:N
            b = min(a + step - 1, N)
            nb = b - a + 1
            if !haskey(buffers, nb)
                d = mc ? Matrix{Float64}(undef, q, K * nb) : repeat(nodes, 1, nb)
                buffers[nb] = (d, mc ? similar(d) : Lq * d, Matrix{Float64}(undef, ns, K * nb))
            end
            nd, E, SV = buffers[nb]
            if mc
                stream_randn!(stream, nd)
                mul!(E, Lq, nd)
            end
            @inbounds for j in 1:nb, k in 1:K, s in 1:ns
                SV[s, (j-1)*K+k] = X[s, a+j-1]
            end
            tmp = _law!(lc, SV, E)
            @inbounds for j in 1:nb
                base = (j - 1) * K
                for k in 1:K, r in 1:p
                    O[r, k] = tmp[rows[r], base+k]
                end
                x = mc ? view(nd, :, base+1:base+K) : nodes
                part = a + j - 1
                ld[part], ok[part] = _propose!(wk, view(mu, :, part), view(R, :, :, part), O, x, w, wc, y, o)
                if !ok[part]
                    mu[:, part] .= 0.0
                    R[:, :, part] .= 0.0
                    for d in 1:q
                        R[d, d, part] = 1.0
                    end
                end
            end
        end
        stream_randn!(stream, xi)
        @inbounds for j in 1:N, a in 1:q
            s = mu[a, j]
            for b in 1:q
                s += R[a, b, j] * xi[b, j]
            end
            z[a, j] = s
        end
        tmp = _law!(lc, X, mul!(eps, Lq, z))
        mjp = opts.cpf_weights == "murrayjonesparslow"
        u = mjp ? LowerTriangular(o.L) \ (y .- tmp[rows, :]) : zeros(0, 0)
        @inbounds for j in 1:N
            inc = ld[j]
            if mjp
                s = o.cst
                for a in 1:p
                    s += u[a, j]^2
                end
                for a in 1:q
                    s += z[a, j]^2 - xi[a, j]^2
                end
                inc = -0.5 * s
                for a in 1:q
                    inc += log(R[a, a, j])
                end
            end
            lw[j] = ok[j] ? lw[j] + inc : -Inf
        end
        @inbounds for j in 1:N, a in 1:ns
            X[a, j] = tmp[rf.mf0[a], j]
        end
        top = maximum(lw)
        isfinite(top) || return NaN, lik, false
        W .= exp.(lw .- top)
        s = sum(W)
        lik[t] = top + log(s)
        W ./= s
        if must_resample(opts, W, T)
            resample_particles!(Xn, X, W, opts, stream, c, idx)
            X, Xn = Xn, X
            fill!(lw, -log(N))
        else
            lw .= log.(W)
        end
    end
    -sum(@view lik[start:end]), lik, false
end

"Log density of the multivariate Student distribution (scale factor `L`, `nu` degrees of freedom) at the columns of `E`."
function student_log_density!(out::Vector{Float64}, E::Matrix{Float64}, L::Matrix{Float64}, nu::Float64)
    p = size(E, 1)
    ldiv!(LowerTriangular(L), E)
    c = SpecialFunctions.loggamma((nu + p) / 2) - SpecialFunctions.loggamma(nu / 2) - 0.5 * p * log(nu * pi) - sum(log, diag(L))
    @inbounds for j in axes(E, 2)
        s = 0.0
        for a in 1:p
            s += E[a, j]^2
        end
        out[j] = c - 0.5 * (nu + p) * log1p(s / nu)
    end
    out
end

"The covariance of the observables given the state: first order in the innovations, plus H."
function _first_stage_scale(rf::NLReducedForm, H::Matrix{Float64})
    G = rf.ghu[rf.mf1, :]
    scale = G * rf.Q * G' .+ H
    0.5 .* (scale .+ scale')
end

# Auxiliary particle filter: the first stage selects the particles with a Student density (3 degrees of freedom) of the
# prediction errors at zero innovations, whose scale is the covariance of the observables given the state (first order in the
# innovations, plus H); any positive first-stage weight leaves the likelihood estimator unbiased, this one keeps its variance
# low. A period without observations has no first stage.
function _corrected_auxiliary_particle_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    T, N, n = size(Y, 2), opts.number_of_particles, length(rf.mf0)
    lik = fill(NaN, T)
    st = _corrected_setup(rf, Y)
    st === nothing && return NaN, lik, false
    obs, S0, Lq = st
    q = size(Lq, 1)
    pruning = opts.pruning
    X, Xp = initial_particles(rf, S0, N, stream, pruning, opts.replicate_dynare_bugs)
    scale = _first_stage_scale(rf, _hmat(rf))
    scales = Dict{Vector{Int},Matrix{Float64}}()
    lw = fill(-log(N), N)
    zero_q = zeros(q, N)
    tr = Transition(rf, N)
    Xn = Matrix{Float64}(undef, n, N)
    rows_ = _pruned_rows(rf)
    np = length(rows_)
    Xpn = pruning ? Matrix{Float64}(undef, np, N) : nothing
    l1 = Vector{Float64}(undef, N); tau = Vector{Float64}(undef, N); W = Vector{Float64}(undef, N)
    c = Vector{Float64}(undef, N); idx = Vector{Int}(undef, N)
    lwsel = Vector{Float64}(undef, N)
    E0 = Matrix{Float64}(undef, q, N); eps = Matrix{Float64}(undef, q, N)
    errs = Dict{Int,Matrix{Float64}}()                      # prediction errors, one buffer per number of observed series
    pm = _period_models(rf)
    for t in 1:T
        o = obs[t]
        if pm !== nothing && _new_model(pm, t)
            tr, Lq = _period_transition(pm, t, N), pm.L[t]
            scale = _first_stage_scale(pm.rf[t], _hmat(rf))
            empty!(scales)
        end
        i = o.rows
        rows = rf.mf1[i]
        if !isempty(i)
            iterate_law_of_motion!(tr, X, zero_q, Xp)
            E = get!(() -> Matrix{Float64}(undef, length(i), N), errs, length(i))
            @inbounds for j in 1:N, (a, r) in enumerate(rows)
                E[a, j] = Y[i[a], t] - tr.out[r, j]
            end
            haskey(scales, i) || (scales[i] = Matrix(cholesky(Symmetric(scale[i, i])).L))
            Ls = scales[i]
            student_log_density!(l1, E, Ls, 3.0)
            l1 .+= lw
            top = maximum(l1)
            tau .= exp.(l1 .- top)
            tau ./= sum(tau)
            all(isfinite, tau) || return NaN, lik, false
            resample_indices!(idx, c, tau, opts, stream)
            @inbounds for j in 1:N
                k = idx[j]
                lwsel[j] = lw[k] - log(tau[k])
                for a in 1:n
                    Xn[a, j] = X[a, k]
                end
                pruning && for a in 1:np
                    Xpn[a, j] = Xp[a, k]
                end
            end
            copyto!(lw, lwsel)
            X, Xn = Xn, X
            pruning && ((Xp, Xpn) = (Xpn, Xp))
        end
        stream_randn!(stream, E0)
        mul!(eps, Lq, E0)
        iterate_law_of_motion!(tr, X, eps, Xp)
        tmp = tr.out
        @inbounds for j in 1:N, a in 1:n
            X[a, j] = tmp[rf.mf0[a], j]
        end
        if pruning
            @inbounds for j in 1:N, a in 1:np
                Xp[a, j] = tr.pr[rows_[a], j]
            end
        end
        if isempty(i)
            lik[t] = 0.0
            continue
        end
        u = errs[length(i)]
        @inbounds for j in 1:N, (a, r) in enumerate(rows)
            u[a, j] = Y[i[a], t] - tmp[r, j]
        end
        ldiv!(LowerTriangular(o.L), u)
        @inbounds for j in 1:N
            s = o.cst
            for a in axes(u, 1)
                s += u[a, j]^2
            end
            lw[j] -= 0.5 * s
        end
        top = maximum(lw)
        isfinite(top) || return NaN, lik, false
        W .= exp.(lw .- top)
        s = sum(W)
        lik[t] = top + log(s / N)
        W ./= s
        if must_resample(opts, W, T)
            if pruning
                both = vcat(X, Xp)
                new = similar(both)
                resample_particles!(new, both, W, opts, stream, c, idx)
                X .= @view new[1:n, :]
                Xp .= @view new[n+1:end, :]
            else
                resample_particles!(Xn, X, W, opts, stream, c, idx)
                X, Xn = Xn, X
            end
            fill!(lw, -log(N))
        else
            lw .= log.(W)
        end
    end
    -sum(@view lik[start:end]), lik, false
end

# ---------------------------------------------------------------------------------------------------- smooth resampling
"""
Smooth resampling of N x n particles: whitened with their weighted mean and covariance (directions without variance are
dropped, the sign of each eigenvector is fixed), each component resampled with Pitt's smoothed distribution function and the
components paired at random (Dynare 7.2 pairs them by rank, so that all the new particles lie on one monotone curve).
"""
function whitened_smooth_resampling(X::AbstractMatrix{Float64}, weights::AbstractVector{Float64}, stream::ParticleStream)
    N, n = size(X)
    w = weights ./ sum(weights)
    m = permutedims(w) * X
    D = X .- m
    s = vec(sqrt.(permutedims(w) * (D .* D)))
    s = [v > 0 ? v : 1.0 for v in s]                        # principal components of the correlations: free of the units
    D = D ./ s'
    E = eigen(Symmetric(permutedims(D) * (w .* D)))
    lam, P = reverse(E.values), E.vectors[:, end:-1:1]
    for j in 1:n
        P[argmax(abs.(view(P, :, j))), j] < 0 && (P[:, j] .*= -1)
    end
    keep = lam .> 1e-12 * n
    any(keep) || return repeat(m, N, 1)
    r = sqrt.(lam[keep])
    Z = (D * P[:, keep]) ./ r'
    new = Matrix{Float64}(undef, N, size(Z, 2))
    for j in axes(Z, 2)
        o = sortperm(Z[:, j]; alg=MergeSort)
        col = univariate_smooth_resampling(w[o], Z[o, j], N, stream_rand1(stream))
        new[:, j] = j == 1 ? col : col[sortperm(vec(stream_rand(stream, N, 1)); alg=MergeSort)]
    end
    ((new .* r') * permutedims(P[:, keep])) .* s' .+ m
end

# ---------------------------------------------------------------------------------------------------- the filters
"""
    sequential_importance_particle_filter(rf, Y, start, opts, stream) -> (LIK, lik, complex)

`filter_algorithm = sis`. `Y` is observables x periods, NaN = missing (refused with `replicate_dynare_bugs`).
"""
function sequential_importance_particle_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    _refuse_missing(Y, opts.replicate_dynare_bugs)
    _sis_filter(rf, Y, start, opts, stream)
end

"""
    auxiliary_particle_filter(rf, Y, start, opts, stream) -> (LIK, lik, complex)

`filter_algorithm = apf`. Dynare 7.2's first stage (`particle-apf-student-weights`) with `replicate_dynare_bugs`.
"""
function auxiliary_particle_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    _refuse_missing(Y, opts.replicate_dynare_bugs)
    opts.resampling_method == "smooth" && throw(NonlinearFilterError("auxiliary_particle_filter: resampling_method=smooth is not supported (resample(0, ...) stops in Dynare)"))
    rf.order == 3 && opts.pruning && opts.replicate_dynare_bugs &&
        throw(NonlinearFilterError("auxiliary_particle_filter: pruning at order 3: Dynare 7.2 stops here (an undefined variable in auxiliary_particle_filter.m); leave replicate_dynare_bugs out"))
    dynare_bug("particle-apf-student-weights", opts.replicate_dynare_bugs) &&
        return _dynare_auxiliary_particle_filter(rf, Y, start, opts, stream)
    _corrected_auxiliary_particle_filter(rf, Y, start, opts, stream)
end

"""
    conditional_particle_filter(rf, Y, start, opts, stream; model_pruning=false) -> (LIK, lik, complex)

`filter_algorithm = cpf`. Dynare 7.2's proposal in the state space (`cpf-proposal-state-space`) with `replicate_dynare_bugs`.
"""
function conditional_particle_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream;
                                     model_pruning::Bool=false)
    opts.pruning && throw(NonlinearFilterError("conditional_particle_filter: pruning is not yet implemented."))
    model_pruning && throw(NonlinearFilterError("iterate_law_of_motion: with pruning, the components of the augmented pruned state space are an required input (Dynare's cpf passes options_.pruning without the pruned states)"))
    _refuse_missing(Y, opts.replicate_dynare_bugs)
    opts.cpf_weights == "murrayjonesparslow" && dynare_bug("cpf-murrayjonesparslow-timing", opts.replicate_dynare_bugs)
    dynare_bug("cpf-proposal-state-space", opts.replicate_dynare_bugs) &&
        return _dynare_conditional_particle_filter(rf, Y, start, opts, stream)
    _corrected_conditional_particle_filter(rf, Y, start, opts, stream)
end

"""
    gaussian_filter(rf, Y, start, opts, stream) -> (LIK, lik, complex)

`filter_algorithm = gf`. Dynare 7.2's timing and weight floor (`gf-measurement-timing`, `gf-weight-floor`) with
`replicate_dynare_bugs`.
"""
function gaussian_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    opts.pruning && throw(NonlinearFilterError("gaussian_filter: pruning is not yet implemented."))
    _refuse_missing(Y, opts.replicate_dynare_bugs)
    dynare_bug("gf-weight-floor", opts.replicate_dynare_bugs)
    dynare_bug("gf-measurement-timing", opts.replicate_dynare_bugs) && return _dynare_gaussian_filter(rf, Y, start, opts, stream)
    _corrected_gaussian_filter(rf, Y, start, opts, stream)
end

"""
    nonlinear_kalman_filter(rf, Y, start, opts, stream) -> (LIK, lik, complex)

`filter_algorithm = nlkf`. Dynare 7.2's density (`nlkf-predictive-density`) with `replicate_dynare_bugs`.
"""
function nonlinear_kalman_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    opts.pruning && throw(NonlinearFilterError("nonlinear_kalman_filter: pruning is not yet implemented."))
    _refuse_missing(Y, opts.replicate_dynare_bugs)
    dynare_bug("nlkf-predictive-density", opts.replicate_dynare_bugs) &&
        return _dynare_nonlinear_kalman_filter(rf, Y, start, opts, stream)
    _corrected_nonlinear_kalman_filter(rf, Y, start, opts, stream)
end

"""
    gaussian_mixture_filter(rf, Y, start, opts, stream) -> (LIK, lik, complex)

`filter_algorithm = gmf`. Dynare 7.2's filter (`gmf-measurement-timing`, `gmf-component-covariances`,
`gmf-shock-mixture-variance`) with `replicate_dynare_bugs`.
"""
function gaussian_mixture_filter(rf::NLReducedForm, Y::AbstractMatrix{Float64}, start::Int, opts::ParticleOptions, stream::ParticleStream)
    opts.pruning && throw(NonlinearFilterError("gaussian_mixture_filter: pruning is not yet implemented."))
    _refuse_missing(Y, opts.replicate_dynare_bugs)
    opts.mixture_structural_shocks != 0 && dynare_bug("gmf-shock-mixture-variance", opts.replicate_dynare_bugs)
    dynare_bug("gmf-component-covariances", opts.replicate_dynare_bugs)
    dynare_bug("gmf-measurement-timing", opts.replicate_dynare_bugs) &&
        return _dynare_gaussian_mixture_filter(rf, Y, start, opts, stream)
    opts.mixture_structural_shocks > 1 &&
        throw(NonlinearFilterError("gaussian_mixture_filter: mixtures for the structural shocks are not implemented (Dynare 7.2's do not have the covariance matrix of the shocks: gmf-shock-mixture-variance in the README)"))
    _corrected_gaussian_mixture_filter(rf, Y, start, opts, stream)
end

"Dynare's filter_algorithm names."
const NONLINEAR_FILTERS = Dict{String,Function}("sis" => sequential_importance_particle_filter, "apf" => auxiliary_particle_filter,
    "cpf" => conditional_particle_filter, "gf" => gaussian_filter, "nlkf" => nonlinear_kalman_filter,
    "gmf" => gaussian_mixture_filter)
