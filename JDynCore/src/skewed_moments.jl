# The pruned skewed Kalman filter and smoother in terms of joint moments: the same calculation as skewed_kalman.jl (Mendell and Elston's approximation, the
# same pruning rule) in an order that inverts nothing but the variance of the prediction error (`skew-filter-singular-inverse`).
#
# Ported from pydyn (pydyn/_ckernels/csn_ss.c, `_filter_moments` and `_smoother_moments` of pydyn/skewed_kalman.py; GPL-3.0-or-later). See docs/SKEWED_SHOCKS.md.
#
# The closed skew normal state is a normal state x together with q latent normal variables w, conditional on w >= nu (one group of w per period, correlated with
# the shocks of that period only). The matrices of the filter are moments of (x, w): Gamma*Sigma = cov(w, x), Delta + Gamma*Sigma*Gamma' = var(w).
#  - The generalised inverse of the variance of all the variables, which Dynare's formulas take in every period, cancels.
#  - Given the data up to period t, the covariance of w(j) (period sj) and w(k) (period sk > sj) is -m(j, sk)*N*m(k)' with vectors as long as the vector of states, so a pass
#    of the approximation over the q variables, one after the other in the same order, needs a matrix of the size of the states per period (`S` of `_CsnPass`: what the
#    variables passed so far have taught about the state) instead of the q x q matrix: periods * states^3 operations instead of q^3 / 3.
# Of the two distribution functions of a period, the one of the prediction is that of the period before times that of the new w, unless variables have been dropped.
#
# Differences from pydyn's kernel: the prediction error is whitened (inv(Omega) = F F'), so covariances are updated with sums of squares, which stays accurate where
# Omega is badly conditioned (lik_init = 2).

"""
What the variables w of each period need, all given the data so far (first index: the state or the number of w; last index: the period): `L[t]` (padded) the state's transition
given the observations of t; `Mp` cov(state after the period, w); `q`: minus the covariance of w with an earlier w' is u'q, u the covariance of w' with the state before the
period; `E` the covariance matrix and `zz` the mean of w - nu; `live`: not pruned.
"""
struct _CsnGroups
    L::Vector{Matrix{Float64}}
    Mp::Array{Float64,3}
    q::Array{Float64,3}
    E::Array{Float64,3}
    zz::Matrix{Float64}
    live::Matrix{Bool}
    nlive::Vector{Int}
end
_CsnGroups(ns::Int, ne::Int, T::Int) =
    _CsnGroups([_padded(ns, ns) for _ in 1:T], zeros(_pad8(ns), ne, T), zeros(_pad8(ns), ne, T), zeros(ne, ne, T), zeros(ne, T), fill(false, ne, T), zeros(Int, T))

"What the variables passed so far have taught about the state (`S`, `b`; zero while `any` is false), the sum of the logarithms, and work space."
mutable struct _CsnPass
    S::Matrix{Float64}; LS::Matrix{Float64}; Sn::Matrix{Float64}
    b::Vector{Float64}; bn::Vector{Float64}
    Sq::Matrix{Float64}; u::Matrix{Float64}; G::Matrix{Float64}; z::Vector{Float64}
    sum::Float64
    any::Bool
end
_CsnPass(ns::Int, ne::Int) = _CsnPass(_padded(ns, ns), _padded(ns, ns), _padded(ns, ns), zeros(_pad8(ns)), zeros(_pad8(ns)), zeros(_pad8(ns), ne), zeros(_pad8(ns), ne),
                                      zeros(ne, ne), zeros(ne), 0.0, false)

"`y[1:m] += x * A[1:m, j]` and the like: `y` and `a` start at the linear indices `iy`, `ia`."
@inline function _csn_axpy!(y, iy::Int, x::Float64, a, ia::Int, m::Int)
    @inbounds @simd ivdep for i in 0:m-1; y[iy+i] = muladd(x, a[ia+i], y[iy+i]); end
end
@inline function _csn_dot(a, ia::Int, b, ib::Int, m::Int)
    s = 0.0
    @inbounds @simd for i in 0:m-1; s = muladd(a[ia+i], b[ib+i], s); end
    s
end

"""
The approximation of Mendell and Elston over the live variables of one period (`t` in the arrays `Mp`, `q`, `E`, `zz`, `live`), after the state's transition `L`.
True where a conditional variance is negative.
"""
function _csn_step!(v::_CsnPass, L::Matrix{Float64}, Mp::Array{Float64,3}, q::Array{Float64,3}, E::Array{Float64,3}, zz::Matrix{Float64}, live::Matrix{Bool}, nlive::Int, t::Int,
                    ns::Int, ne::Int)
    !v.any && nlive == 0 && return false
    S, LS, Sn, b, bn, Sq, u, G, z, seen = v.S, v.LS, v.Sn, v.b, v.bn, v.Sq, v.u, v.G, v.z, v.any
    M = _pad8(ns)
    fill!(Sn, 0.0)
    fill!(bn, 0.0)
    if seen
        fill!(LS, 0.0)
        _tmul!(LS, L, S, ns, ns, ns, 1.0, false, false)
        _tmul!(Sn, LS, L, ns, ns, ns, 1.0, true, true)
        _mirror!(Sn, ns)
        @inbounds for l in 1:ns; _csn_axpy!(bn, 1, b[l], L, (l - 1) * size(L, 1) + 1, M); end
    end
    if nlive > 0
        @inbounds begin
            lm, lu, l1 = size(Mp, 1), size(u, 1), size(S, 1)
            for k in 1:ne
                live[k, t] || continue
                e = E[k, k, t]
                e >= 0 || return true
                top = 6.0 * sqrt(e)
                x = min(max(zz[k, t], -top), top)
                at, uk = ((t - 1) * ne + k - 1) * lm + 1, (k - 1) * lu + 1
                for i in 0:M-1; u[uk+i] = Mp[at+i]; end
                if seen
                    for i in 0:M-1; Sq[uk+i] = 0.0; end
                    for l in 1:ns
                        c = q[at+l-1]
                        _csn_axpy!(Sq, uk, c, S, (l - 1) * l1 + 1, M)
                        _csn_axpy!(u, uk, c, LS, (l - 1) * l1 + 1, M)
                    end
                    x -= _csn_dot(b, 1, q, at, ns)
                    for j in 1:k; live[j, t] && (G[k, j] = E[k, j, t] - _csn_dot(Sq, (j - 1) * lu + 1, q, at, ns)); end
                else
                    for j in 1:k; G[k, j] = E[k, j, t]; end
                end
                z[k] = x
            end
            for k in 1:ne
                live[k, t] || continue
                d = G[k, k]
                d >= 0 || return true
                sd = sqrt(d)
                x = min(max(z[k] / sd, -38.0), 38.0)
                cdf = _gerfc(-x / _SQRT2) / 2
                v.sum += _csn_log(cdf)
                pdf = _gexp(-x * x / 2) / _SQRT2PI
                pdf < 1e-100 && continue
                a = pdf / cdf
                g, az, uk = (a + x) * a / d, a / sd, (k - 1) * lu + 1
                for i in k+1:ne
                    live[i, t] || continue
                    c = G[i, k]
                    z[i] += az * c
                    for j in k+1:i; live[j, t] && (G[i, j] -= g * c * G[j, k]); end
                    _csn_axpy!(u, (i - 1) * lu + 1, -g * c, u, uk, M)
                end
                _csn_axpy!(bn, 1, az, u, uk, M)
                for j in 1:ns; _csn_axpy!(Sn, (j - 1) * l1 + 1, g * u[j, k], u, uk, M); end
                seen = true
            end
        end
    end
    v.S, v.Sn, v.b, v.bn, v.any = Sn, S, bn, b, seen
    false
end

"The same over the periods `first_:last_`, oldest first: `(logarithm of the distribution function, stopped)`."
function _csn_pass!(v::_CsnPass, g::_CsnGroups, first_::Int, last_::Int, ns::Int, ne::Int)
    v.any, v.sum = false, 0.0
    for t in first_:last_
        _csn_step!(v, g.L[t], g.Mp, g.q, g.E, g.zz, g.live, g.nlive[t], t, ns, ne) && return NaN, true
    end
    v.sum, false
end

"""
`log(det(Omega))` and `F` with `inv(Omega) = F F'` (`F` padded, its leading pp x pp block), with the conditioning tests of kalman_filter_pruned_skewed.m. Status 0; 1: badly
conditioned (Dynare leaves the filter); 2: not finite or not positive definite.
"""
function _skew_whitener!(F::Matrix{Float64}, iO::Matrix{Float64}, FL::Matrix{Float64}, Om::Matrix{Float64}, E::Matrix{Float64}, kalman_tol::Float64, rescale::Bool, pp::Int)
    for j in 1:pp, i in 1:pp; isfinite(Om[i, j]) || return NaN, 2; end
    if !rescale
        logdet, ok = _forecast_error_inverse!(iO, F, FL, Om, E, kalman_tol, pp)
        ok && return logdet, 0
    end
    O = Om[1:pp, 1:pp]
    inn = _skew_innovation(O, kalman_tol, rescale)
    inn === nothing && return NaN, 1
    s = sqrt.(abs.(diag(O)))
    C = cholesky(Symmetric(O ./ (s .* s')); check=false)
    issuccess(C) && isfinite(inn[1]) || return NaN, 2
    Fi = inv(LowerTriangular(Matrix(C.L)))' ./ s
    fill!(F, 0.0)
    for j in 1:pp, i in 1:pp; F[i, j] = Fi[i, j]; end
    inn[1], 0
end

"""
The filter. `B` (n x ns): the columns of the transition matrix that are not zero; those states are the first `ns` variables. `W` (ne x n) = Gamma*Sigma of the shocks' effects, `Ce`
= Delta + Gamma*Sigma*Gamma', `nu_e`: of the skewness dimensions that matter. The other arguments as those of `_skew_filter_work`, the statuses too: `(status, log densities)`,
0; 1 where Dynare leaves the filter; 2 for a matrix that is not finite or not positive definite.
"""
function _skew_moments_filter(Y::Matrix{Float64}, a::Vector{Float64}, P0::Matrix{Float64}, B::Matrix{Float64}, zall::Vector{Int}, H::Matrix{Float64}, predicted::Bool, seen,
                              mu_e::Vector{Float64}, Se::Matrix{Float64}, W::Matrix{Float64}, Ce::Matrix{Float64}, nu_e::Vector{Float64}, kalman_tol::Float64, rescale::Bool,
                              prune_tol::Float64)
    n, ns = size(B)
    PP, smpl = size(Y)
    ne = length(nu_e)
    M = _pad8(ns)
    g, v = _CsnGroups(ns, ne, smpl), _CsnPass(ns, ne)
    mm = zeros(M, ne, smpl)                                     # cov(state, w) now
    Bs = _padded(B[1:ns, :])
    Pf, Pss, Bp, BP = _padded(P0[1:ns, 1:ns]), _padded(ns, ns), _padded(B), _padded(n, ns)
    PZ, Vz, Om, iO, FL, F, E = _padded(ns, PP), _padded(ns, PP), _padded(PP, PP), _padded(PP, PP), _padded(PP, PP), _padded(PP, PP), _padded(PP, PP)
    for i in 1:PP; E[i, i] = 1.0; end
    # transposed: the states along the columns, one column per element of the whitened prediction error
    Hs, Hn = _padded(ns, PP), _padded(ns, PP)
    m, mf, dP, f, cv = zeros(n), a[1:ns], zeros(n), zeros(n), zeros(n)
    e, ew, h, tmp = zeros(PP), zeros(PP), zeros(PP, ne), zeros(M)
    best = ones(Int, ne, smpl)
    kept_new, fresh, last_ = falses(ne), 0.0, 0.0               # last_: the distribution function given the data of the period before
    known_new, first_ = false, 1
    z, row = copy(zall), collect(1:PP)
    lik = zeros(smpl)
    pp = PP
    @inbounds for t in 1:smpl
        start = t == 1 && predicted
        bottom = last_
        if seen !== nothing
            pp = 0
            for i in 1:PP; seen[i, t] && (pp += 1; row[pp] = i; z[pp] = zall[i]); end
        end
        # ---- prediction: the mean and the variances of all the variables, the covariances of the states and the observed variables
        if start
            copyto!(m, a)
            for i in 1:n; dP[i] = P0[i, i]; end
            for j in 1:ns, i in 1:ns; Pss[i, j] = P0[i, j]; end
            for j in 1:pp, i in 1:ns; PZ[i, j] = P0[i, z[j]]; end
            for j in 1:pp, i in 1:pp; Om[i, j] = P0[z[i], z[j]]; end
        else
            for i in 1:n; m[i] = mu_e[i]; dP[i] = 0.0; f[i] = 0.0; end
            for l in 1:ns
                x = mf[l]
                @simd for i in 1:n; m[i] = muladd(x, B[i, l], m[i]); end
            end
            fill!(BP, 0.0)
            _tmul!(BP, Bp, Pf, n, ns, ns, 1.0, false, false)
            for l in 1:ns
                @simd for i in 1:n; x = BP[i, l] * B[i, l]; dP[i] += x; f[i] += abs(x); end
            end
            @simd for i in 1:n; dP[i] += Se[i, i]; f[i] += abs(Se[i, i]); end
            for j in 1:ns
                @simd for i in 1:ns; Pss[i, j] = Se[i, j]; end
            end
            _tmul!(Pss, BP, Bs, ns, ns, ns, 1.0, true, true)
            _mirror!(Pss, ns)
            for j in 1:pp
                zj = z[j]
                for i in 1:ns; PZ[i, j] = Se[i, zj]; end
                for i in 1:pp; Om[i, j] = Se[z[i], zj]; end
                for l in 1:ns
                    x = BP[zj, l]
                    @simd for i in 1:ns; PZ[i, j] = muladd(x, B[i, l], PZ[i, j]); end
                    for i in 1:pp; Om[i, j] = muladd(x, B[z[i], l], Om[i, j]); end
                end
            end
            for j in 1:pp, i in 1:j-1; Om[i, j] = Om[j, i] = 0.5 * (Om[i, j] + Om[j, i]); end
        end
        chk = 0.0
        for j in 1:ns, i in 1:ns; chk += Pss[i, j] * 0.0; end
        for i in 1:n; chk += dP[i] * 0.0 + m[i] * 0.0; end
        chk == 0.0 || return 2, lik
        # ---- csn_prune_distribution: the variables whose correlations with the endogenous variables are all below prune_tol go
        if !start
            dropped = false
            for k in 1:ne; g.live[k, t] = true; end
            g.nlive[t] = ne
            if prune_tol > 0
                # 1/standard deviation; 0 for a constant (a variance that is a rounding error has no correlations)
                for i in 1:n; f[i] = dP[i] > 1e-14 * f[i] ? 1.0 / sqrt(dP[i]) : 0.0; end
                for s in first_:t-1, k in 1:ne
                    g.live[k, s] || continue
                    bound, at = prune_tol * sqrt(abs(g.E[k, k, s])), best[k, s]
                    x = 0.0
                    for l in 1:ns; x += mm[l, k, s] * B[at, l]; end
                    abs(f[at] * x) < bound || continue          # the variable that kept it last time
                    fill!(cv, 0.0)
                    for l in 1:ns; _csn_axpy!(cv, 1, mm[l, k, s], B, (l - 1) * n + 1, n); end
                    top = -1.0
                    for i in 1:n; x = abs(cv[i] * f[i]); x > top && (top = x; best[k, s] = i); end
                    top < bound && (g.live[k, s] = false; g.nlive[s] -= 1; dropped = true)
                end
                for k in 1:ne
                    top = -1.0
                    for i in 1:n; x = abs(W[k, i] * f[i]); x > top && (top = x; best[k, t] = i); end
                    top < prune_tol * sqrt(abs(Ce[k, k])) && (g.live[k, t] = false; g.nlive[t] -= 1)
                end
            end
            while first_ < t && g.nlive[first_] == 0; first_ += 1; end
            if dropped
                bottom, stop = _csn_pass!(v, g, first_, t - 1, ns, ne)
                stop && return 1, lik
            end
            if !known_new || any(k -> kept_new[k] != g.live[k, t], 1:ne)
                o = [k for k in 1:ne if g.live[k, t]]
                fresh = 0.0
                if !isempty(o)
                    fresh, stop = _mendell_elston_unscaled!(0.0 .- nu_e[o], _padded(Ce[o, o]), length(o), 6.0, 38.0, zeros(3 * length(o)), zeros(Int, length(o)), zeros(length(o)))
                    stop && return 1, lik
                end
                for k in 1:ne; kept_new[k] = g.live[k, t]; end
                known_new = true
            end
            bottom += fresh
            for k in 1:ne
                g.zz[k, t] = 0.0 - nu_e[k]
                for i in 1:ne; g.E[i, k, t] = Ce[i, k]; end
                for i in 1:ns; g.Mp[i, k, t] = W[k, i]; g.q[i, k, t] = 0.0; end
            end
        end
        Lt = g.L[t]
        if pp == 0                                              # nothing observed: the prediction is the state of knowledge
            for i in 1:ns; mf[i] = m[i]; end
            copyto!(Pf, Pss)
            copyto!(Lt, Bs)
            last_ = bottom
        else
            # ---- the Gaussian part
            for j in 1:pp
                e[j] = Y[row[j], t] - m[z[j]]
                for i in 1:pp; Om[i, j] += H[row[i], row[j]]; end
            end
            logdet, status = _skew_whitener!(F, iO, FL, Om, E, kalman_tol, rescale, pp)
            status == 0 || return status, lik
            quad = 0.0
            for j in 1:pp
                x = 0.0
                for i in 1:pp; x += F[i, j] * e[i]; end
                ew[j] = x
                quad += x * x
            end
            for j in 1:pp                                       # Vz = cov(state, whitened error), Hs = its coefficients on the state before the period
                for i in 1:M; Vz[i, j] = 0.0; Hs[i, j] = 0.0; end
                for k in 1:pp
                    x = F[k, j]
                    x == 0 && continue
                    zk = z[k]
                    @simd for i in 1:ns; Vz[i, j] = muladd(x, PZ[i, k], Vz[i, j]); Hs[i, j] = muladd(x, B[zk, i], Hs[i, j]); end
                end
            end
            for i in 1:ns; mf[i] = m[i]; end
            copyto!(Pf, Pss)
            for j in 1:pp
                x = ew[j]
                @simd for i in 1:ns; mf[i] = muladd(x, Vz[i, j], mf[i]); end
                for i in ns+1:M; Vz[i, j] = 0.0; end
            end
            pads = _pad4(pp)
            for j in pp+1:pads, i in 1:M; Vz[i, j] = 0.0; Hs[i, j] = 0.0; end
            _tmul!(Pf, Vz, Vz, ns, pp, ns, -1.0, true, true)
            _mirror!(Pf, ns)
            copyto!(Lt, Bs)                                     # the state after the period given the one before it and the observations
            _tmul!(Lt, Vz, Hs, ns, pp, ns, -1.0, true, false)
            for j in ns+1:size(Pf, 2), i in 1:M; Pf[i, j] = 0.0; Lt[i, j] = 0.0; end
            for j in 1:ns, i in ns+1:M; Pf[i, j] = 0.0; Lt[i, j] = 0.0; end
            if !start
                for k in 1:ne, j in 1:pp
                    x = 0.0
                    for i in 1:pp; x += F[i, j] * W[k, z[i]]; end
                    h[j, k] = x
                end
                for k in 1:ne
                    for j in 1:pp
                        x = h[j, k]
                        g.zz[k, t] += x * ew[j]
                        for i in 1:ne; g.E[i, k, t] -= h[j, i] * x; end
                        for l in 1:ns; g.Mp[l, k, t] -= Vz[l, j] * x; g.q[l, k, t] += Hs[l, j] * x; end
                    end
                end
            end
            # ---- what the observations of the period say about the w of the periods before
            for s in t-1:-1:first_
                fill!(Hn, 0.0)
                _csn_backwards!(Hn, g.L[s], Hs, ns, pp)
                if g.nlive[s] > 0
                    for k in 1:ne
                        g.live[k, s] || continue
                        for j in 1:pp; h[j, k] = _csn_dot(Hs, (j - 1) * M + 1, g.Mp, ((s - 1) * ne + k - 1) * M + 1, M); end
                    end
                    for k in 1:ne
                        g.live[k, s] || continue
                        for j in 1:pp
                            x = h[j, k]
                            g.zz[k, s] += x * ew[j]
                            for i in 1:ne; g.live[i, s] && (g.E[i, k, s] -= h[j, i] * x); end
                            _csn_axpy!(g.q, ((s - 1) * ne + k - 1) * M + 1, x, Hn, (j - 1) * M + 1, M)
                        end
                    end
                end
                Hs, Hn = Hn, Hs
            end
            top, stop = _csn_pass!(v, g, first_, t, ns, ne)
            stop && return 1, lik
            lik[t] = top - bottom + (-0.5 * pp * LOG2PI - 0.5 * logdet - 0.5 * quad)
            last_ = top
        end
        # ---- cov(state, w) after the period
        for s in first_:t-1, k in 1:ne
            g.live[k, s] || continue
            fill!(tmp, 0.0)
            for l in 1:ns; _csn_axpy!(tmp, 1, mm[l, k, s], Lt, (l - 1) * M + 1, M); end
            for i in 1:ns; mm[i, k, s] = tmp[i]; end
        end
        start || for k in 1:ne, i in 1:ns; mm[i, k, t] = g.Mp[i, k, t]; end
    end
    0, lik
end

"`C[:, j] += L' * A[:, j]` for the columns `1:p` (padded matrices of `ns` rows)."
@inline function _csn_backwards!(C::Matrix{Float64}, L::Matrix{Float64}, A::Matrix{Float64}, ns::Int, p::Int)
    M = size(L, 1)
    @inbounds for j in 1:p, i in 1:ns; C[i, j] += _csn_dot(L, (i - 1) * M + 1, A, (j - 1) * size(A, 1) + 1, M); end
    C
end

"""
Whether to work with the joint moments. Dynare's formulas invert the variance of all endogenous variables in every period; with more of them than states and shocks it is
singular, and the rounding errors grow (`skew-filter-singular-inverse`). In Octave mode a regular matrix keeps Dynare's steps.
"""
function _skew_without_inverse(P, T, Se, predicted::Bool, mvnlogcdf::String, transform::Bool, replicate::Bool)
    (transform || mvnlogcdf != CSN_MENDELL) && return false
    V = predicted ? Matrix{Float64}(P) : T * P * T' + Se
    singular = false
    if all(isfinite, V)
        s = svdvals(V)
        singular = any(<=(1e-10 * s[1]), s)
    end
    singular && dynare_bug("skew-filter-singular-inverse", replicate) && return false
    !replicate && (singular || !octave_exact())
end

"The skewness dimensions that matter: a normal shock's multiply both distribution functions by the same number."
_csn_used(W, Ce) = [k for k in axes(W, 1) if any(!iszero, view(W, k, :)) || any(i -> i != k && (Ce[k, i] != 0 || Ce[i, k] != 0), axes(Ce, 1))]

# ------------------------------------------------------------------------------------------------- the smoother
"""
The gradient of the distribution function of `N(nu, D)` at zero over its value, as csn_mean.m takes them, for a dense covariance matrix (default mode's arithmetic, the
approximation of Mendell and Elston); in logarithms, so that a value below the smallest double does no harm.
"""
function _csn_gradient_ratio(D::Matrix{Float64}, nu::Vector{Float64})
    q = length(nu)
    lcdf(C, x) = (k = length(x); k == 0 ? (0.0, false) : _mendell_elston_unscaled!(x, _padded(C), k, 6.0, 38.0, zeros(3k), zeros(Int, k), zeros(k)))
    all_, stop = lcdf(D, 0.0 .- nu)
    stop && throw(CSNError(_ME_STOP))
    map(1:q) do j
        o = [1:j-1; j+1:q]
        d = D[j, j]
        d > 0 || return NaN
        r = D[o, j] ./ d
        part, stop1 = lcdf(D[o, o] - r .* D[o, j]', -nu[o] .+ r .* nu[j])
        stop1 && throw(CSNError(_ME_STOP))
        _gexp(part - all_ - nu[j] * nu[j] / d / 2) / sqrt(2 * Float64(pi) * d)
    end
end

"""
The same for variables in groups, one per period, whose covariances go through the states. `C`: the covariance matrix of all the variables. Given w(j) the covariances change by
`-C[:, j] C[j, :] / C[j, j]`: up to the period of j that is one more state, which does not change; from then on it is a change of the covariances with the states.
"""
function _csn_gradient_groups(g::_CsnGroups, C::Matrix{Float64}, ns::Int, ne::Int)
    smpl = length(g.L)
    psi = zeros(ne * smpl)
    first_, last_ = findfirst(>(0), g.nlive), findlast(>(0), g.nlive)
    first_ === nothing && return psi
    n1, M, M1 = ns + 1, _pad8(ns), _pad8(ns + 1)
    x = _CsnPass(ns, ne)
    all_, stop = _csn_pass!(x, g, first_, last_, ns, ne)
    stop && throw(CSNError(_ME_STOP))
    v = _CsnPass(n1, ne)
    L1 = map(1:smpl) do s
        l = _padded(n1, n1)
        for j in 1:ns, i in 1:ns; l[i, j] = g.L[s][i, j]; end
        l[n1, n1] = 1.0
        l
    end
    MA, qA, MB, qB, E1 = zeros(M1, ne, 1), zeros(M1, ne, 1), zeros(M, ne, 1), zeros(M, ne, 1), zeros(ne, ne, 1)
    z1, lv, mj, mn = zeros(ne, 1), fill(false, ne, 1), zeros(M), zeros(M)
    @inbounds for sj in first_:last_, kj in 1:ne
        g.live[kj, sj] || continue
        j = (sj - 1) * ne + kj
        cjj, zj = C[j, j], g.zz[kj, sj]
        cjj > 0 && isfinite(cjj) || throw(CSNError("the variance of a skewness dimension is $cjj"))
        v.any, v.sum = false, 0.0
        for s in first_:last_
            L, before = g.L[s], s <= sj
            if !before
                fill!(mn, 0.0)
                for l in 1:ns; _csn_axpy!(mn, 1, mj[l], L, (l - 1) * M + 1, M); end
                copyto!(mj, mn)
            end
            nl = g.nlive[s]
            if nl > 0
                at = (s - 1) * ne
                for k in 1:ne
                    r = C[at+k, j] / cjj
                    lv[k, 1] = g.live[k, s]
                    z1[k, 1] = g.zz[k, s] - r * zj
                    for i in 1:ne; E1[i, k, 1] = g.E[i, k, s] - C[at+i, j] * r; end
                    if before
                        for i in 1:ns; MA[i, k, 1] = g.Mp[i, k, s]; qA[i, k, 1] = g.q[i, k, s]; end
                        MA[n1, k, 1], qA[n1, k, 1] = C[at+k, j], r
                    else
                        for i in 1:ns; MB[i, k, 1] = g.Mp[i, k, s] - r * mj[i]; qB[i, k, 1] = g.q[i, k, s]; end
                    end
                end
                s == sj && (lv[kj, 1] = false; nl -= 1)
            end
            (before ? _csn_step!(v, L1[s], MA, qA, E1, z1, lv, nl, 1, n1, ne) : _csn_step!(x, L, MB, qB, E1, z1, lv, nl, 1, ns, ne)) && throw(CSNError(_ME_STOP))
            if s == sj                                          # from here on the states alone: S = [I, -m/cjj] * S * [I, -m/cjj]'
                for i in 1:ns; mj[i] = g.Mp[i, kj, sj]; end
                x.any, x.sum = v.any, v.sum
                if v.any
                    saa, ba = v.S[n1, n1], v.b[n1]
                    for k in 1:ns
                        rk = mj[k] / cjj
                        x.b[k] = v.b[k] - rk * ba
                        for i in 1:ns; ri = mj[i] / cjj; x.S[i, k] = v.S[i, k] - ri * v.S[k, n1] - rk * v.S[i, n1] + ri * rk * saa; end
                    end
                end
            end
        end
        psi[j] = _gexp(x.sum - all_ - zj * zj / cjj / 2) / sqrt(2 * Float64(pi) * cjj)
    end
    psi
end

"""
The smoother: `(alphahat, etahat, alphahat0)`, see `skewed_kalman_smoother`.

The skewness dimensions `w` of all periods have one mean and one covariance matrix given all the data, and a smoothed expectation is that of the normal smoother plus
`cov(x(t), w) * psi`, where `psi` (the gradient of the distribution function over its value) depends only on which dimensions the pruning keeps for the period. Few sets occur, so
`psi` is computed once for each. `r`, `N`, `L`: de Jong's backward recursion. `note(A)`: says that Dynare inverts a rounding error of the matrix A.
"""
function _skew_moments_smoother(Y::Matrix{Float64}, mu0::Vector{Float64}, S0::Matrix{Float64}, T::Matrix{Float64}, R::Matrix{Float64}, z::Vector{Int}, csn::CSN, H::Matrix{Float64},
                                eta::CSN, W0::Matrix{Float64}, Ce0::Matrix{Float64}, prune_tol::Float64, seen, Q, note)
    pp, smpl = size(Y)
    n, neta = size(T, 1), length(csn.mu)
    used = _csn_used(W0, Ce0)
    W, Ce, nu_e = W0[used, :], Ce0[used, used], eta.nu[used]
    ne, off = length(used), Q === nothing ? 0 : 1               # with Q the shocks of period 1 count as normal
    toeta = (R' * R) \ Matrix{Float64}(R')
    sym(A) = 0.5 * (A + A')
    V, M_ = Vector{Vector{Float64}}, Vector{Matrix{Float64}}
    mp, Sp, Ls, zs, ies, iOs, TKs = V(), M_(), M_(), Vector{Vector{Int}}(), V(), M_(), M_()
    m, S = mu0, S0
    for t in 1:smpl
        if t == 1 && Q !== nothing
            m = T * mu0
        else
            m, S = T * m + eta.mu, sym(T * S * T' + eta.Sigma)
        end
        push!(mp, m); push!(Sp, S)
        o = seen === nothing ? collect(1:pp) : findall(view(seen, :, t))
        zo = z[o]
        push!(zs, zo)
        if isempty(o)
            push!(Ls, T); push!(ies, Float64[]); push!(iOs, zeros(0, 0))
            continue
        end
        e, Om, PZ = Y[o, t] - m[zo], S[zo, zo] + H[o, o], S[:, zo]
        C = cholesky(Symmetric(Om); check=false)
        if issuccess(C)                                         # P - V V' with V = P Z' inv(chol Omega): more accurate where Omega is badly conditioned
            Vz, iO = PZ / C.U, inv(C)
            ie, S = C \ e, sym(S - Vz * Vz')
            K = Vz / C.L
        else
            iO = inv(Om)
            ie, K = iO * e, PZ * iO
            S = sym(S - K * PZ')
        end
        L = copy(T)
        L[:, zo] -= T * K
        push!(Ls, L); push!(ies, ie); push!(iOs, Matrix{Float64}(iO))
        m = m + PZ * ie
    end
    r, N = V(undef, smpl), M_(undef, smpl)                      # what the data from period t on say about the state of t
    rt, Nt = zeros(n), zeros(n, n)
    for t in smpl:-1:1
        rt, Nt = Ls[t]' * rt, Ls[t]' * Nt * Ls[t]
        rt[zs[t]] += ies[t]
        Nt[zs[t], zs[t]] += iOs[t]
        r[t], N[t] = rt, sym(Nt)
    end
    q = ne * (smpl - off)
    at(t) = ne*(t-off-1)+1:ne*(t-off)
    nu, C = zeros(q), zeros(q, q)
    WN = [W * N_ for N_ in N]
    st = findall(j -> any(!iszero, view(T, :, j)), 1:n)         # the states: the columns of T that are not zero
    ns = length(st)
    Ts, Wt = T[:, st], Matrix{Float64}(W')
    old = M_(undef, smpl)                                       # A' = cov(x(t), w | data before t) for the w up to period t = [Ts * old[t], W']
    A = zeros(n, 0)
    for t in off+1:smpl
        i = at(t)
        if t > off + 1
            zo = zs[t-1]
            old[t] = A[st, :] - Sp[t-1][st, zo] * (iOs[t-1] * A[zo, :])
            A = hcat(Ts * old[t], Wt)
        else
            old[t] = zeros(ns, 0)
            A = Wt
        end
        nu[i] = nu_e - W * r[t]
        C[i, i] = Ce - WN[t] * Wt
        t == off + 1 && continue
        c = -(WN[t] * view(A, :, 1:first(i)-1))
        C[i, 1:first(i)-1] = c
        C[1:first(i)-1, i] = c'
    end
    C = sym(C)
    # the same covariances through the states: transition given the data, cov(state after the period, w), the vectors q
    g = _CsnGroups(ns, ne, smpl - off)
    for t in off+1:smpl
        zo, s = zs[t], t - off
        G = Sp[t][st, zo] * iOs[t]
        g.L[s][1:ns, 1:ns] = T[st, st] - G * T[zo, st]
        g.Mp[1:ns, :, s] = Wt[st, :] - G * Wt[zo, :]
        g.q[1:ns, :, s] = Ts' * WN[t]'
        g.E[:, :, s] = C[at(t), at(t)]
        g.zz[:, s] = -nu[at(t)]
    end
    psi = Dict{BitVector,Vector{Float64}}()
    weights(keep) = get!(psi, keep) do
        if ns > 0 && count(keep) > 2ns
            copyto!(g.live, keep)
            for s in eachindex(g.nlive); g.nlive[s] = count(view(g.live, :, s)); end
            return _csn_gradient_groups(g, C, ns, ne)
        end
        v, k = zeros(q), findall(keep)
        isempty(k) || (v[k] = _csn_gradient_ratio(C[k, k], nu[k]))
        v
    end
    sdw = sqrt.(abs.(diag(C)))
    # the dimensions that matter for variables with the variances `var` and the covariances `cov` (variables x q) with w
    function kept(var, cov, scale)
        prune_tol > 0 || return trues(q)
        varies = [!(var[i] < 1e-10 * scale[i]) for i in eachindex(var)]
        s = [varies[i] ? 1 / sqrt(abs(var[i])) : 0.0 for i in eachindex(var)]
        top = zeros(q)
        @inbounds for j in 1:q, i in eachindex(s)
            varies[i] || continue
            x = abs(cov[i, j]) * s[i]
            x > top[j] && (top[j] = x)
        end
        BitVector([!(top[j] < prune_tol * sdw[j]) for j in 1:q])
    end
    scale_x = Float64[maximum(P[i, i] for P in (Q === nothing ? vcat([S0], Sp) : Sp[2:end])) for i in 1:n]
    scale_e = diag(csn.Sigma)
    alphahat, etahat, alphahat0 = zeros(n, smpl), zeros(neta, smpl), copy(mu0)
    ES, noted = toeta * eta.Sigma, false
    quad_(A, B) = vec(sum(A .* B; dims=2))
    Bt, Bn = zeros(n, q), zeros(n, q)                           # cov(x(t), w | data) = -var(x(t) | data before t) * Bt for the w after period t
    cov, cu = zeros(n, q), zeros(neta, q)
    for t in smpl:-1:1
        upto = ne * max(t - off, 0)
        late = upto+1:q
        if t < smpl
            Bt[:, at(t + 1)] = WN[t+1]'
            mul!(view(Bn, :, late), Ls[t]', view(Bt, :, late))
            Bt, Bn = Bn, Bt
        end
        mul!(view(cov, :, late), Sp[t], view(Bt, :, late), -1.0, 0.0)
        mul!(view(cu, :, late), ES, view(Bt, :, late), -1.0, 0.0)
        if t > off
            A = hcat(Ts * old[t], Wt)
            NA = N[t] * A
            cov[:, 1:upto] = A - Sp[t] * NA
            cu[:, 1:upto] = -(ES * NA)
            cu[:, at(t)] += toeta * Wt
        end
        ms = mp[t] + Sp[t] * r[t]
        noted = noted || note(Sp[t]) || note(ES * toeta' - ES * N[t] * ES')
        w = weights(kept(diag(Sp[t]) - quad_(Sp[t] * N[t], Sp[t]), cov, scale_x))
        alphahat[:, t] = ms + cov * w
        if t > 1 || Q === nothing
            etahat[:, t] = toeta * (eta.mu + eta.Sigma * r[t]) + cu * weights(kept(quad_(ES, toeta) - quad_(ES * N[t], ES), cu, scale_e))
        else                                                    # the projections of the ordinary smoother: alphahat(1) = m(1) + P(1) * rho
            rho = r[1] - Bt * w
            etahat[:, 1] = Q * (R' * rho)
            alphahat0 = mu0 + S0 * (T' * rho)
        end
    end
    if Q === nothing
        TS = S0 * T'
        Bt[:, at(1)] = WN[1]'
        mul!(cov, TS, Bt, -1.0, 0.0)
        alphahat0 = mu0 + TS * r[1] + cov * weights(kept(diag(S0) - quad_(TS * N[1], TS), cov, scale_x))
    end
    alphahat, etahat, alphahat0
end
