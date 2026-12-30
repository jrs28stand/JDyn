# The pruned skewed Kalman filter and smoother of Dynare 7.2 (`kalman_algo = 5`; Guljanov, Mutschler and Trede).
#
# Ported from pydyn (pydyn/skewed_kalman.py and pydyn/_ckernels/csn.c), which follows matlab/kalman/likelihood/kalman_filter_pruned_skewed.m and
# matlab/kalman/kalman_smoother_pruned_skewed.m of Dynare 7.2 (Copyright (C) 2024-2025 Gaygysyz Guljanov, Willi Mutschler, Mark Trede, 2025 Dynare
# Team; GPL-3.0-or-later). See docs/SKEWED_SHOCKS.md.
#
#     x(t) = T x(t-1) + R eta(t),   y(t) = Z x(t) + eps(t)
#
# with closed skew normal eta (src/skew_normal.jl) and normal eps. The state vector holds ALL endogenous variables in decision-rule order, not the
# restricted vector of the Gaussian filters.
#
# `_skew_filter_work` is the recursion without the rank deficiency transform and with the approximation of Mendell and Elston, in two arithmetics:
# `_SeqOps` forms every element of a product as the reference BLAS does (Octave's numbers bit for bit), `_TileOps` uses the products of tiles.jl and
# formulas that are equal but for rounding. `_skew_filter_steps` has the m-file's steps one by one, for the options the first does not cover.

"An error of the skewed Kalman filter's checks (dynare_estimation_init.m)."
struct SkewedFilterError <: Exception
    msg::String
end
Base.showerror(io::IO, e::SkewedFilterError) = print(io, e.msg)

_sk_set(::Nothing) = false
_sk_set(v::AbstractString) = !(lowercase(strip(v)) in ("", "false", "0", "[]"))
_sk_set(v::Number) = v != 0
_sk_set(v) = !isempty(v) && any(x -> _sk_set(x), v)

"""
The checks of dynare_estimation_init.m: `get(name)` returns an option (or nothing), `skewed`: M_.Skew_e is not empty, `estimated`:
estim_params_.skew_exo is not empty.
"""
function check_skewed_options(get_, skewed::Bool, estimated::Bool)
    v = get_("kalman_algo")
    if v isa Real && v == 5
        for name in ("smoother_redux", "smoothed_state_uncertainty", "forecast", "filter_covariance", "filter_decomposition", "filtered_vars",
                     "filter_step_ahead", "heteroskedastic_filter")
            o = get_(name)
            on = name == "filter_step_ahead" ? !(o === nothing || o === false || (o isa AbstractArray && isempty(o)) || (o isa AbstractString && isempty(o))) : _sk_set(o)
            on && throw(SkewedFilterError("dynare_estimation_init: pruned skewed Kalman filter is not yet compatible with the $name option."))
        end
    elseif skewed
        throw(SkewedFilterError("dynare_estimation_init: Skewed shocks have been declared (M_.Skew_e ≠ 0), but estimation with skewed shocks is only supported with the " *
                                "pruned skewed Kalman filter. You need to set kalman_algo=5."))
    elseif estimated
        throw(SkewedFilterError("dynare_estimation_init: Skewness parameters have been declared in the estimated_params block, but estimation of skewness parameters is " *
                                "only supported with the pruned skewed Kalman filter. You need to set kalman_algo=5."))
    end
    nothing
end

"The options `skewed_kalman.*` as keyword arguments of `skewed_kalman_filter`."
function skewed_filter_options(o)
    f = String(get(o, "skewed_kalman.mvnlogcdf", CSN_MENDELL))
    f in (CSN_MENDELL, CSN_MVNCDF) ||
        throw(SkewedFilterError("skewed_kalman_mvnlogcdf = '$f': the possible values are '$CSN_MENDELL' and '$CSN_MVNCDF' (Dynare 7.2 stops with an undefined variable)"))
    (prune_tol=Float64(get(o, "skewed_kalman.prune_tol", 0.01)), mvnlogcdf=f, transform=_sk_set(get(o, "skewed_kalman.rank_deficiency_transform", false)))
end

"A warning where Dynare 7.2 (and so JDyn) takes no account of the skewness of the shocks, without a word in Dynare."
_warn_skewness_ignored(m::Model, what::AbstractString) =
    warn_once(m, "$what: the skewness of the shocks (M_.Skew_e) is not taken into account, as in Dynare 7.2; the results are those for normal shocks")

# ------------------------------------------------------------------------------------------------- the two arithmetics
struct _SeqOps end
struct _TileOps end
"`C[1:m, 1:n] = A[1:m, 1:k] * op(B)`, `op(B) = B'` for `t`; padded matrices, `C` shares no memory with the others."
@inline function _sk_mm!(::_SeqOps, C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}, m::Int, k::Int, n::Int, t::Bool=false)
    @assert m <= size(C, 1) && n <= size(C, 2) && m <= size(A, 1) && k <= size(A, 2) && (t ? n : k) <= size(B, 1) && (t ? k : n) <= size(B, 2)
    @inbounds for j in 1:n
        @simd for i in 1:m; C[i, j] = 0.0; end
        for l in 1:k
            x = t ? B[j, l] : B[l, j]
            @simd ivdep for i in 1:m; C[i, j] = C[i, j] + x * A[i, l]; end
        end
    end
    C
end
@inline function _sk_mm!(::_TileOps, C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}, m::Int, k::Int, n::Int, t::Bool=false)
    (m == 0 || n == 0) && return C
    M = _pad8(m)
    @inbounds for j in 1:_pad4(n)
        @simd for i in 1:M; C[i, j] = 0.0; end
    end
    k == 0 || _tmul!(C, A, B, m, k, n, 1.0, t, false)
    C
end
"`y[1:m] = A[1:m, 1:n] * x`"
@inline function _sk_mv!(y::Vector{Float64}, A::Matrix{Float64}, x::Vector{Float64}, m::Int, n::Int)
    @assert m <= length(y) && m <= size(A, 1) && n <= size(A, 2) && n <= length(x)
    @inbounds begin
        @simd for i in 1:m; y[i] = 0.0; end
        for l in 1:n
            t = x[l]
            @simd ivdep for i in 1:m; y[i] = y[i] + t * A[i, l]; end
        end
    end
    y
end
@inline function _sk_sym!(A::Matrix{Float64}, n::Int)
    @inbounds for j in 1:n, i in 1:j; A[i, j] = A[j, i] = 0.5 * (A[i, j] + A[j, i]); end
end
@inline function _sk_copy!(C::Matrix{Float64}, A::Matrix{Float64}, m::Int, n::Int)
    @inbounds for j in 1:n
        @simd ivdep for i in 1:m; C[i, j] = A[i, j]; end
    end
    C
end

# ---- the generalised inverse of the prediction's covariance matrix
"Workspace of `_ref_pinv!`: the reference dgesvd's arrays for a square matrix of order n."
struct _PinvWork
    a::Matrix{Float64}; u::Matrix{Float64}; vt::Matrix{Float64}; v::Matrix{Float64}; s::Vector{Float64}; work::Vector{Float64}
end
function _PinvWork(n::Int)
    wq = zeros(1)
    info = Ref{Int32}(0)
    a, u, vt = zeros(n, n), zeros(n, n), zeros(n, n)
    s = zeros(n)
    _ref_gesvd!(a, s, u, vt, wq, -1, info, n)
    _PinvWork(a, u, vt, zeros(n, n), s, zeros(max(1, Int(wq[1]))))
end
_ref_gesvd!(a, s, u, vt, work, lwork, info, n::Int) =
    ccall(_rsym(:dgesvd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
          UInt8('S'), UInt8('S'), n, n, a, n, s, u, n, vt, n, work, lwork, info, 1, 1)
"Octave's `pinv(P)` of the leading n x n block into `X`; false when dgesvd fails."
function _ref_pinv!(X::Matrix{Float64}, P::Matrix{Float64}, n::Int, w::_PinvWork)
    @inbounds for j in 1:n, i in 1:n; w.a[i, j] = P[i, j]; end
    info = Ref{Int32}(0)
    _ref_gesvd!(w.a, w.s, w.u, w.vt, w.work, length(w.work), info, n)
    info[] == 0 || return false
    tol = n * w.s[1] * eps()
    tol == 0 && (tol = floatmin())
    r = n
    @inbounds while r > 0 && w.s[r] < tol; r -= 1; end
    @inbounds for k in 1:r
        d = 1.0 / w.s[k]
        for i in 1:n; w.v[i, k] = w.vt[k, i] * d; end
    end
    _sk_mm!(_SeqOps(), X, w.v, w.u, n, r, n, true)
    true
end

"""
Default mode: `U` (n x r) with `U U'` a generalised inverse of the leading block of the positive semidefinite `P` (padded matrices; `L` is a work matrix, `d`
and `s` hold n numbers): Cholesky factorisation with pivoting of the correlation matrix, stopped at pivots below `tol`. The rows of the matrices that multiply
the inverse lie in the row space of `P`, so the filter's results do not depend on which generalised inverse is taken. Returns r.
"""
function _pivoted_ginv!(U::Matrix{Float64}, L::Matrix{Float64}, P::Matrix{Float64}, n::Int, d::Vector{Float64}, s::Vector{Float64}, c::Vector{Float64}, tol::Float64)
    M = _pad8(n)
    @assert M <= size(U, 1) && M <= size(L, 1) && M <= size(P, 1) && n <= size(U, 2) && n <= size(L, 2) && n <= size(P, 2) && n <= min(length(d), length(s), length(c))
    r = 0
    @inbounds begin
        for i in 1:n
            p = P[i, i]
            s[i] = p > 0 ? 1.0 / sqrt(p) : 0.0
            d[i] = p > 0 ? 1.0 : 0.0
        end
        while r < n
            p, top = 0, tol
            for i in 1:n; d[i] > top && (top = d[i]; p = i); end
            p == 0 && break
            q = 1.0 / sqrt(top)
            sp = s[p]
            for k in 1:r; c[k] = L[p, k]; end
            r += 1
            @simd for i in 1:M; L[i, r] = 0.0; U[i, r] = 0.0; end
            @simd for i in 1:n; L[i, r] = P[i, p] * s[i] * sp; end
            U[p, r] = 1.0
            for k in 1:r-1
                t = -c[k]
                @simd ivdep for i in 1:M
                    L[i, r] = muladd(t, L[i, k], L[i, r])
                    U[i, r] = muladd(t, U[i, k], U[i, r])
                end
            end
            @simd for i in 1:M; L[i, r] *= q; U[i, r] *= q; end
            @simd for i in 1:n; d[i] = muladd(-L[i, r], L[i, r], d[i]); end
            d[p] = 0.0
            # the rows of the pivots taken so far are done
        end
        for k in 1:r
            @simd for i in 1:n; U[i, k] *= s[i]; end
        end
    end
    r
end

# ------------------------------------------------------------------------------------------------- pieces of the likelihood
"""
`(log(det(Omega)), inv(Omega))` as steps 2 and 6 of the filter take them: with the conditioning test, on the correlation matrix with `rescale` or when
the first test fails; `nothing` for a badly conditioned matrix.
"""
function _skew_innovation(Om::Matrix{Float64}, kalman_tol::Float64, rescale::Bool)
    n = size(Om, 1)
    all(isfinite, Om) || return NaN, fill(NaN, n, n)
    parts(M) = n == 1 ? (M[1] != 0 ? 1.0 : 0.0, M[1], fill(1.0 / M[1], 1, 1)) : n <= _OLA_KMAX ? octave_inv_det_rcond(M, true, false) :
               (r = _inv_rcond(M); (r[2], det(M), r[1]))
    if !rescale
        rc, d, iM = parts(Om)
        !(rc < kalman_tol) && iM !== nothing && return _csn_log(d), iM
    end
    any(i -> Om[i, i] < kalman_tol, 1:n) && return nothing
    s = Float64[sqrt(Om[i, i]) for i in 1:n]
    ss = s .* s'
    rc, d, iC = parts(Om ./ ss)
    (rc < kalman_tol || iC === nothing) && return nothing
    ls = 0.0
    for x in s; ls += _glog(x); end
    _csn_log(d) + 2 * ls, iC ./ ss
end

"`log(P(N(nu, cov) <= x))`, 0 without skewness dimensions."
function _skew_log_cdf(cov::Matrix{Float64}, x::Vector{Float64}, nu::Vector{Float64}, f::String, rng, replicate::Bool)
    f == CSN_MENDELL && return _csn_log_cdf(cov, x .- nu)
    # kalman_filter_pruned_skewed.m gives mvncdf the columns x and nu; Octave's package reads a column as univariate points, and stops
    length(nu) > 1 && dynare_bug("skew-mvncdf-columns", replicate) && throw(CSNError("mvncdf: MU must be a scalar if SIGMA is a vector."))
    _csn_log(csn_mvncdf(x, nu, cov; rng=rng, replicate=replicate))
end

"The random stream of mvncdf with four and more dimensions: that of the run, else a new one."
_skew_stream(rng, f::String) = rng === nothing && f == CSN_MVNCDF ? OctaveRNG(0) : rng

"The parameters of `R * eta`."
function _shock_parameters(R::Matrix{Float64}, c::CSN, transform::Bool)
    transform && return c
    S = _csn_mul(R, c.Sigma, _csn_t(R))
    G = _csn_mul(_csn_rdiv(c.Gamma, _csn_gram(R)), _csn_t(R))
    CSN(_csn_mulv(R, c.mu), S, G, c.nu, c.Delta)
end

"The state prediction without the rank deficiency transform; `pinv_`: the inverse of its covariance matrix."
function _skew_predict(T, mu, Sigma, Gamma, nu, Delta, eta::CSN, GS_e, D22, pinv_)
    GS = _csn_mul(Gamma, Sigma)
    GST = _csn_mul(GS, _csn_t(T))
    m = _csn_mulv(T, mu) .+ eta.mu
    P = _csn_sym(_csn_mul(T, Sigma, _csn_t(T)) + eta.Sigma)
    iP = pinv_(P)
    G = _csn_mul(vcat(GST, GS_e), iP)
    D11 = Delta + _csn_mul(GS, _csn_t(Gamma)) - _csn_mul(_csn_mul(GST, iP), _csn_t(GST))
    D2 = D22 - _csn_mul(GS_e, iP, _csn_t(GS_e))
    D12 = _csn_mul(-GST, iP, _csn_t(GS_e))
    m, P, G, vcat(nu, eta.nu), _csn_sym([D11 D12; permutedims(D12) D2])
end

"""
    first_skewed_prediction(lik_init, P, T, QQ, z, H, harvey, replicate; smoother=false) -> (P, predicted)

For the filter and the smoother, from the initial covariance matrix `P` that Dynare builds for `lik_init`. For `lik_init` 2, 4 and 5 that matrix belongs to the
prediction for period 1, as in the ordinary filter, but this filter starts with a prediction and so makes it twice (`skew-lik-init-double-prediction`).
Corrected: `lik_init=4` starts in period 0 from the covariance of the steady state's updated state, whose prediction is `P`; `lik_init=2` with `harvey`
(Harvey_scale_factor) 0 from a known state (the smoother does so in Dynare too); otherwise the state in period 1 is normal with covariance `P` (`predicted`), and
the shocks of period 1 count as normal.
"""
function first_skewed_prediction(lik_init::Int, P::Matrix{Float64}, T::Matrix{Float64}, QQ::Matrix{Float64}, z::Vector{Int}, H::AbstractMatrix{Float64}, harvey::Real, replicate::Bool; smoother::Bool=false)
    known = lik_init == 2 && harvey == 0
    (lik_init == 1 || (known && smoother)) && return P, false
    if lik_init == 5                                            # without a unit root the prediction leaves P as it is
        s = sqrt.(abs.(diag(P)))
        all(abs.(T * P * T' + QQ - P) .<= 1e-8 .* (s .* s') .+ 1e-14 * maximum(s; init=0.0)^2) && return P, false
    end
    dynare_bug("skew-lik-init-double-prediction", replicate) && return P, false
    known && return zeros(size(P)), false
    if lik_init == 4
        PZ = P[:, z]
        F = P[z, z] + H
        C = cholesky(Symmetric(F); check=false)                 # W W' with W = P Z' inv(chol F): more accurate where F is badly conditioned
        Pf = if issuccess(C)
            W = PZ / C.U
            P - W * W'
        else
            P - PZ * (F \ PZ')
        end
        return 0.5 * (Pf + Pf'), false
    end
    P, true
end

# ------------------------------------------------------------------------------------------------- the filter
const _SKEW_QMAX = Ref(0)            # the largest number of skewness dimensions met: the size of the next call's work space

"""
The recursion of the filter without the rank deficiency transform and with the approximation of Mendell and Elston. `seen` (as `Y`) is true where there is an
observation, or nothing; `ns`: the columns of `T` that are not zero come first (default mode; n in Octave mode); `Q`: the number of skewness dimensions the work
space allows. Returns `(status, lik, largest number of dimensions)`: 0; 1 where Dynare leaves the filter; 2 for a matrix that is not finite; 3 when `Q` is too small.
"""
function _skew_filter_work(ops::Union{_SeqOps,_TileOps}, Y::Matrix{Float64}, a::Vector{Float64}, P0::Matrix{Float64}, T0::Matrix{Float64}, ns::Int, zall::Vector{Int}, H::Matrix{Float64},
                           predicted::Bool, seen, mu_e::Vector{Float64}, Se::Matrix{Float64}, GSe0::Matrix{Float64}, D22::Matrix{Float64}, nu_e::Vector{Float64},
                           kalman_tol::Float64, rescale::Bool, prune_tol::Float64, Q::Int)
    fast = ops isa _TileOps
    PP, smpl = size(Y)
    n, ne = length(a), length(nu_e)
    T, Sig, P, TS, ZP = _padded(T0), _padded(P0), _padded(n, n), _padded(n, n), _padded(n, n)
    GSe = _padded(GSe0)
    iP, L, U = _padded(n, n), _padded(n, n), _padded(n, n)
    pw = fast ? nothing : _PinvWork(n)
    PZ, K, Ko = _padded(n, PP), _padded(n, PP), _padded(n, PP)
    Om, iO, FL, FU, E = _padded(PP, PP), _padded(PP, PP), _padded(PP, PP), _padded(PP, PP), _padded(PP, PP)
    for i in 1:PP; E[i, i] = 1.0; end
    G, GS, GST, Gn, st, W, X1 = (_padded(Q, n) for _ in 1:7)
    Ks, to, KO = _padded(Q, PP), _padded(Q, PP), _padded(Q, PP)
    D, Dn, Dy, Db, X2 = (_padded(Q, Q) for _ in 1:5)
    Xe = _padded(max(ne, 1), Q)
    mu, m, f, sd, dw, cw = zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n)
    Q8 = _pad8(Q)
    nu, v, Ke, x = zeros(Q8), zeros(Q8), zeros(Q8), zeros(Q8)
    w, wc, col = zeros(3Q8), zeros(Q8), zeros(Int, Q)
    keep = trues(Q)
    e, dmu = zeros(PP), zeros(n)
    z, row, ord = copy(zall), collect(1:PP), sortperm(zall)
    lik = zeros(smpl)
    pp = PP
    konst = -0.5 * pp * LOG2PI
    q = predicted ? 0 : n
    qtop = q
    copyto!(mu, a)
    for i in 1:n; D[i, i] = 1.0; end                            # Gamma = 0, nu = 0, Delta = I
    @inbounds for t in 1:smpl
        q2 = 0
        if t == 1 && predicted
            copyto!(m, a)
            _sk_copy!(P, Sig, n, n)
        else
            # ---- prediction
            N = q + ne
            N > Q && return 3, lik, qtop
            qtop = max(qtop, N)
            _sk_mm!(ops, GS, G, Sig, q, n, n)
            _sk_mm!(ops, GST, GS, T, q, ns, n, true)
            _sk_mv!(m, T, mu, n, ns)
            @simd for i in 1:n; m[i] = m[i] + mu_e[i]; end
            _sk_mm!(ops, TS, T, Sig, n, ns, n)
            _sk_mm!(ops, P, TS, T, n, ns, n, true)
            for j in 1:n
                @simd for i in 1:n; P[i, j] = P[i, j] + Se[i, j]; end
            end
            _sk_sym!(P, n)
            chk = 0.0
            for j in 1:n, i in 1:n; chk += P[i, j] * 0.0; end
            for j in 1:q, i in j:q; chk += D[i, j] * 0.0; end
            chk == 0.0 || return 2, lik, qtop
            if fast
                r = _pivoted_ginv!(U, L, P, n, dw, sd, cw, 16 * n * eps())
                for j in 1:n                                    # [Gamma*Sigma*T'; Gamma_eta*Sigma_eta]: also (new Gamma)*P
                    @simd for i in 1:q; st[i, j] = GST[i, j]; end
                    @simd for i in 1:ne; st[q+i, j] = GSe[i, j]; end
                end
                _sk_mm!(ops, W, st, U, N, n, r)
                _sk_mm!(ops, Gn, W, U, N, r, n, true)
                # Delta + Gamma*Sigma*(Gamma - Gn*T)', the lower triangles count
                _sk_mm!(ops, X1, Gn, T, q, n, ns)
                for j in 1:ns
                    @simd for i in 1:q; X1[i, j] = G[i, j] - X1[i, j]; end
                end
                for j in ns+1:n
                    @simd for i in 1:q; X1[i, j] = G[i, j]; end
                end
                q > 0 && _tmul!(D, GS, X1, q, n, q, 1.0, true, false)
                _sk_copy!(Dn, D, q, q)
                if ne > 0                                       # the rows of the new shocks: -(Gamma_eta*Sigma_eta)*Gn'
                    _sk_mm!(ops, Xe, GSe, Gn, ne, n, N, true)
                    for j in 1:q
                        @simd for i in 1:ne; Dn[q+i, j] = -Xe[i, j]; end
                    end
                    for j in 1:ne
                        @simd for i in 1:ne; Dn[q+i, q+j] = D22[i, j] - Xe[i, q+j]; end
                    end
                end
            else
                _ref_pinv!(iP, P, n, pw::_PinvWork) || return 2, lik, qtop
                _sk_mm!(ops, Gn, GST, iP, q, n, n)
                _sk_mm!(ops, Dy, GS, G, q, n, q, true)
                _sk_mm!(ops, X2, Gn, GST, q, n, q, true)
                for j in 1:q, i in 1:q; Dn[i, j] = D[i, j] + Dy[i, j] - X2[i, j]; end
                _sk_mm!(ops, X2, Gn, GSe, q, n, ne, true)
                for j in 1:ne, i in 1:q; Dn[i, q+j] = Dn[q+j, i] = -X2[i, j]; end
                _sk_mm!(ops, W, GSe, iP, ne, n, n)
                _sk_mm!(ops, X2, W, GSe, ne, n, ne, true)
                for j in 1:ne, i in 1:ne; Dn[q+i, q+j] = D22[i, j] - X2[i, j]; end
                for j in 1:n, i in 1:ne; Gn[q+i, j] = W[i, j]; end
                _sk_sym!(Dn, N)
                _sk_mm!(ops, st, Gn, P, N, n, n)
            end
            for i in 1:q; v[i] = nu[i]; end
            for i in 1:ne; v[q+i] = nu_e[i]; end
            # ---- csn_prune_distribution
            q2 = N
            if prune_tol > 0
                for j in 1:n; f[j] = 1.0 / sqrt(abs(P[j, j])); end
                all_ = true
                if fast
                    @simd for i in 1:N; x[i] = Dn[i, i]; w[i] = 0.0; end
                    for j in 1:n
                        fj = f[j] * f[j]
                        isfinite(fj) || continue
                        @simd for i in 1:N; x[i] = muladd(st[i, j], Gn[i, j], x[i]); w[i] = max(w[i], st[i, j] * st[i, j] * fj); end
                    end
                    for i in 1:N
                        keep[i] = !(w[i] < prune_tol * prune_tol * abs(x[i]))
                        all_ &= keep[i]
                    end
                else
                    for i in 1:N
                        d = 0.0
                        for l in 1:n; d += st[i, l] * Gn[i, l]; end
                        d = 1.0 / sqrt(abs(Dn[i, i] + d))
                        top = NaN
                        for j in 1:n                            # 0.5*(Gamma*Sigma + (Sigma*Gamma')')
                            s2 = 0.0
                            for l in 1:n; s2 += P[j, l] * Gn[i, l]; end
                            c = abs((d * (0.5 * (st[i, j] + s2))) * f[j])
                            (isnan(top) || c > top) && !isnan(c) && (top = c)
                        end
                        keep[i] = !(top < prune_tol)
                        all_ &= keep[i]
                    end
                end
                if !all_
                    q2 = 0
                    for i in 1:N; keep[i] && (q2 += 1; col[q2] = i); end
                    for j in 1:n, i in 1:q2; Gn[i, j] = Gn[col[i], j]; st[i, j] = st[col[i], j]; end
                    for j in 1:q2, i in 1:q2; Dn[i, j] = Dn[col[i], col[j]]; end
                    for i in 1:q2; v[i] = v[col[i]]; end
                end
            end
        end
        # ---- the rows of this period
        if seen !== nothing
            pp = 0
            for i in 1:PP; seen[i, t] && (pp += 1; row[pp] = i; z[pp] = zall[i]); end
            konst = -0.5 * pp * LOG2PI
            for i in 1:pp                                       # the numbers of the observed variables in the order of the state vector
                k = i
                while k > 1 && z[ord[k-1]] > z[i]; ord[k] = ord[k-1]; k -= 1; end
                ord[k] = i
            end
            if pp == 0                                          # nothing observed: the prediction is the state of knowledge
                copyto!(mu, m)
                _sk_copy!(Sig, P, n, n)
                q = q2
                G, Gn = Gn, G
                D, Dn = Dn, D
                nu, v = v, nu
                continue
            end
        end
        # ---- the Gaussian part
        for i in 1:pp
            e[i] = Y[row[i], t] - m[z[i]]
            @simd for j in 1:n; PZ[j, i] = P[j, z[i]]; end
            for j in 1:pp; Om[j, i] = P[z[j], z[i]] + H[row[j], row[i]]; end
        end
        local logdet::Float64
        ok = false
        if fast && !rescale
            logdet, ok = _forecast_error_inverse!(iO, FU, FL, Om, E, kalman_tol, pp)
        end
        if !ok
            inn = _skew_innovation(Om[1:pp, 1:pp], kalman_tol, rescale)
            inn === nothing && return 1, lik, qtop
            logdet = inn[1]
            for j in 1:pp, i in 1:pp; iO[i, j] = inn[2][i, j]; end
        end
        if fast && ok                                           # W = P Z' inv(chol Omega)': P - W W' is more accurate than P - K Z P where Omega is badly conditioned (as in kalman.jl)
            _sk_mm!(ops, Ko, PZ, FU, n, pp, pp)
            _sk_mm!(ops, K, Ko, FU, n, pp, pp, true)
        else
            _sk_mm!(ops, K, PZ, iO, n, pp, pp)
        end
        # ---- the two distribution functions
        if fast
            for k in 1:pp
                @simd for i in 1:q2; to[i, k] = st[i, z[k]]; end
            end
            _sk_mm!(ops, Ks, to, iO, q2, pp, pp)
            _sk_copy!(X1, Gn, q2, n)
            for k in 1:pp
                @simd for i in 1:q2; X1[i, z[k]] -= Ks[i, k]; end
            end
            _sk_copy!(Dy, Dn, q2, q2)
            q2 > 0 && _tmul!(Dy, st, X1, q2, n, q2, 1.0, true, false)
            _sk_copy!(Db, Dy, q2, q2)
            q2 > 0 && _tmul!(Db, to, Ks, q2, pp, q2, 1.0, true, false)
        else
            _sk_mm!(ops, Ks, Gn, K, q2, n, pp)
            _sk_mm!(ops, KO, Ks, Om, q2, pp, pp)
            _sk_mm!(ops, Dy, st, Gn, q2, n, q2, true)
            # Ks*Z*(Gamma*Sigma)': the sums run over the state vector
            for j in 1:q2
                @simd for i in 1:q2; X2[i, j] = 0.0; end
                for k in 1:pp
                    y = st[j, z[ord[k]]]
                    o = ord[k]
                    @simd ivdep for i in 1:q2; X2[i, j] = X2[i, j] + y * Ks[i, o]; end
                end
            end
            for j in 1:q2, i in 1:q2; Dy[i, j] = Dn[i, j] + Dy[i, j] - X2[i, j]; end
            _sk_sym!(Dy, q2)
            _sk_mm!(ops, X2, KO, Ks, q2, pp, q2, true)
            for j in 1:q2, i in 1:q2; Db[i, j] = Dy[i, j] + X2[i, j]; end
            _sk_sym!(Db, q2)
        end
        _sk_mv!(Ke, Ks, e, q2, pp)
        for i in 1:q2; x[i] = 0.0 - v[i]; end
        bottom, stop = _skew_log_cdf_work!(ops, Db, x, q2, w, col, wc)
        stop && return 1, lik, qtop
        for i in 1:q2; x[i] = Ke[i] - v[i]; end
        top, stop = _skew_log_cdf_work!(ops, Dy, x, q2, w, col, wc)
        stop && return 1, lik, qtop
        quad = 0.0
        for j in 1:pp
            s2 = 0.0
            for i in 1:pp; s2 += (0.5 * e[i]) * iO[i, j]; end
            quad += s2 * e[j]
        end
        lik[t] = top - bottom + (konst - 0.5 * logdet - quad)
        # ---- update
        _sk_mv!(dmu, K, e, n, pp)
        for i in 1:n; mu[i] = m[i] + dmu[i]; end
        if fast
            _sk_copy!(Sig, P, n, n)
            ok ? _tmul!(Sig, Ko, Ko, n, pp, n, -1.0, true, false) : _tmul!(Sig, K, PZ, n, pp, n, -1.0, true, false)
        else                                                    # K*Z*P: the sums run over the state vector
            for j in 1:n
                @simd for i in 1:n; TS[i, j] = 0.0; end
                for k in 1:pp
                    o = ord[k]
                    y = P[z[o], j]
                    @simd ivdep for i in 1:n; TS[i, j] = TS[i, j] + y * K[i, o]; end
                end
                @simd for i in 1:n; Sig[i, j] = P[i, j] - TS[i, j]; end
            end
        end
        _sk_sym!(Sig, n)
        q = q2
        G, Gn = Gn, G
        D, Dn = Dn, D
        fast || _sk_sym!(D, q)
        for i in 1:q; nu[i] = v[i] - Ke[i]; end
    end
    0, lik, qtop
end

"log P(N(0, cov) <= x) of the leading block; `cov` and `x` are overwritten. Returns `(value, stopped)`."
@inline function _skew_log_cdf_work!(::_TileOps, cov::Matrix{Float64}, x::Vector{Float64}, n::Int, w::Vector{Float64}, col::Vector{Int}, c::Vector{Float64})
    n == 0 && return 0.0, false
    _mendell_elston_unscaled!(x, cov, n, 6.0, 38.0, w, col, c)
end
@inline function _skew_log_cdf_work!(::_SeqOps, cov::Matrix{Float64}, x::Vector{Float64}, n::Int, w::Vector{Float64}, col::Vector{Int}, c::Vector{Float64})
    n == 0 && return 0.0, false
    @inbounds begin
        for i in 1:n
            d = cov[i, i]
            d < 0 && return NaN, true
            w[i] = 1.0 / sqrt(d)
        end
        for i in 1:n; x[i] = w[i] * x[i]; end
        for j in 1:n
            wj = w[j]
            @simd ivdep for i in 1:n; cov[i, j] = (w[i] * cov[i, j]) * wj; end
        end
        _sk_sym!(cov, n)
    end
    _mendell_elston!(x, cov, n, 6.0, 38.0, w)
end

"""
    skewed_kalman_filter(Y, a, P, T, R, z, csn, H; presample, kalman_tol, rescale, prune_tol, mvnlogcdf, transform, rng, predicted, replicate) -> (LIK, lik)

kalman_filter_pruned_skewed.m from a normal state at `(a, P)` in period 0: minus the log likelihood without the first `presample` periods, and minus the log
density of each period; `(Inf, Float64[])` where Dynare leaves the filter. With `predicted`, `(a, P)` is instead the normal prediction for period 1.

NaN in `Y` is a missing observation (Dynare has no such filter, `skew-missing-data`). A closed skew normal vector stays one when some of its elements are left
out, so each period uses the rows of `Z` and `H` of the variables observed in it; a period without observations is a prediction only, with a density of 1.

`z`: positions of the observed variables in the state vector; `H`: the covariance matrix of the measurement errors; `transform`: rank_deficiency_transform;
`replicate`: Dynare's bugs. Without it the filter works with joint moments (skewed_moments.jl), in Octave mode only where Dynare's formulas invert a singular matrix
(`skew-filter-singular-inverse`); `steps`: the m-file's steps one by one, for the tests.
"""
function skewed_kalman_filter(Y::Matrix{Float64}, a::Vector{Float64}, P::Matrix{Float64}, T::Matrix{Float64}, R::Matrix{Float64}, z::Vector{Int}, csn::CSN, H::Matrix{Float64};
                              presample::Int=0, kalman_tol::Float64=1e-10, rescale::Bool=false, prune_tol::Float64=0.01, mvnlogcdf::String=CSN_MENDELL, transform::Bool=false,
                              rng=nothing, predicted::Bool=false, replicate::Bool=false, steps::Bool=false)
    seen = any(isnan, Y) ? .!isnan.(Y) : nothing
    eta = _shock_parameters(R, csn, transform)
    if !transform && mvnlogcdf == CSN_MENDELL && !steps
        GSe = _csn_mul(eta.Gamma, eta.Sigma)
        D22 = eta.Delta + _csn_mul(GSe, _csn_t(eta.Gamma))
        n, ne = length(a), length(eta.nu)
        if _skew_without_inverse(P, T, eta.Sigma, predicted, mvnlogcdf, transform, replicate)
            s = findall(j -> any(!iszero, view(T, :, j)), 1:n)
            p, k = vcat(s, setdiff(1:n, s)), _csn_used(GSe, D22)
            st, lik = _skew_moments_filter(Y, a[p], P[p, p], T[p, s], invperm(p)[z], H, predicted, seen, eta.mu[p], eta.Sigma[p, p], GSe[k, p], D22[k, k], eta.nu[k],
                                           kalman_tol, rescale, prune_tol)
            st == 1 && return Inf, Float64[]
            st == 0 || return NaN, fill(NaN, length(lik))
            return -1 * _ssum(@view lik[presample+1:end]), -1 .* lik
        end
        Q = max(_SKEW_QMAX[], n + 8 * ne)
        most = n + ne * size(Y, 2)
        # default mode: the state variables come first, the zero columns of T last
        p = octave_exact() ? collect(1:n) : (s = findall(j -> any(!iszero, view(T, :, j)), 1:n); vcat(s, setdiff(1:n, s)))
        ns = octave_exact() ? n : count(j -> any(!iszero, view(T, :, j)), 1:n)
        args = (Y, a[p], P[p, p], T[p, p], ns, invperm(p)[z], H, predicted, seen, eta.mu[p], eta.Sigma[p, p], GSe[:, p], D22, eta.nu, kalman_tol, rescale, prune_tol)
        while true
            st, lik, top = octave_exact() ? _skew_filter_work(_SeqOps(), args..., Q) : _skew_filter_work(_TileOps(), args..., Q)
            if st == 3 && Q < most
                Q = min(2Q, most)
                continue
            end
            _SKEW_QMAX[] = max(_SKEW_QMAX[], min(top, 512))
            st == 1 && return Inf, Float64[]
            st == 0 || return NaN, fill(NaN, length(lik))         # a covariance matrix that is not finite
            return -1 * _ssum(@view lik[presample+1:end]), -1 .* lik
        end
    end
    _skew_filter_steps(Y, a, P, T, R, z, eta, H, seen, presample, kalman_tol, rescale, prune_tol, mvnlogcdf, transform, _skew_stream(rng, mvnlogcdf), predicted, replicate)
end

"kalman_filter_pruned_skewed.m step by step: every option."
function _skew_filter_steps(Y, a, P, T, R, z, eta::CSN, Hall, seen, presample, kalman_tol, rescale, prune_tol, mvnlogcdf, transform, rng, predicted, replicate)
    pp, smpl = size(Y)
    n = size(T, 1)
    Zall = zeros(pp, n)
    for i in 1:pp; Zall[i, z[i]] = 1.0; end
    local Tb, GSe, D22
    if transform
        Tb = hcat(T, R)
    else
        GSe = _csn_mul(eta.Gamma, eta.Sigma)
        D22 = eta.Delta + _csn_mul(GSe, _csn_t(eta.Gamma))
    end
    mu, Sigma, Gamma, nu, Delta = a, P, zeros(n, n), zeros(n), Matrix{Float64}(I, n, n)
    lik = zeros(smpl)
    t_ = _csn_t
    for t in 1:smpl
        if t == 1 && predicted
            m, Pp, G, v, D = a, P, zeros(0, n), Float64[], zeros(0, 0)
        elseif transform
            m, Pp, G, v, D = csn_statespace_linear_transform(Tb, vcat(mu, eta.mu), _csn_blkdiag(Sigma, eta.Sigma), _csn_blkdiag(Gamma, eta.Gamma), vcat(nu, eta.nu),
                                                             _csn_blkdiag(Delta, eta.Delta))
        else
            m, Pp, G, v, D = _skew_predict(T, mu, Sigma, Gamma, nu, Delta, eta, GSe, D22, opinv)
        end
        prune_tol > 0 && ((Pp, G, v, D) = csn_prune_distribution(Pp, G, v, D, prune_tol))
        o = seen === nothing ? collect(1:pp) : findall(view(seen, :, t))
        if isempty(o)
            mu, Sigma, Gamma, nu, Delta = m, _csn_sym(Pp), G, v, _csn_sym(D)
            continue
        end
        y, Z, H = Y[o, t], Zall[o, :], Hall[o, o]
        # Gaussian part
        e = y - _csn_mulv(Z, m)
        Omega = _csn_mul(Z, Pp, t_(Z)) + H
        inn = _skew_innovation(Omega, kalman_tol, rescale)
        inn === nothing && return Inf, Float64[]
        logdet, iO = inn
        K = _csn_mul(Pp, t_(Z), iO)
        Ks = _csn_mul(G, K)
        # the two distribution functions
        tmp = _csn_mul(G, Pp)
        Dy = _csn_sym(D + _csn_mul(tmp, t_(G)) - _csn_mul(Ks, Z, t_(tmp)))
        Db = _csn_sym(Dy + _csn_mul(Ks, Omega, t_(Ks)))
        Ke = _csn_mulv(Ks, e)
        bottom, top = try
            b = _skew_log_cdf(Db, zeros(length(v)), v, mvnlogcdf, rng, replicate)
            b, _skew_log_cdf(Dy, Ke, v, mvnlogcdf, rng, replicate)
        catch err
            err isa CSNError || rethrow()
            return Inf, Float64[]
        end
        w = Matrix{Float64}(permutedims(0.5 .* e))
        lik[t] = top - bottom + (-0.5 * length(o) * LOG2PI - 0.5 * logdet - _csn_mulv(_csn_mul(w, iO), e)[1])
        # update
        mu = m + _csn_mulv(K, e)
        Sigma = _csn_sym(Pp - _csn_mul(K, Z, Pp))
        Gamma, nu, Delta = G, v - Ke, _csn_sym(D)
    end
    -1 * _ssum(@view lik[presample+1:end]), -1 .* lik
end

# ------------------------------------------------------------------------------------------------- the smoother
"""
    skewed_kalman_smoother(Y, a, P, T, R, z, csn, H; kalman_tol, prune_tol, mvnlogcdf, rng, replicate, Q=nothing) -> (alphahat, epsilonhat, etahat, alphahat0)

kalman_smoother_pruned_skewed.m: the expectations of the smoothed states (all endogenous variables, decision-rule order), measurement errors, shocks, and of the
initial state. `prune_tol` prunes the distributions only where their expectations are taken.

NaN in `Y` is a missing observation: the forward pass is that of the filter, and the backward pass does not use the observations; the measurement error of a missing
observation is NaN. With `replicate` every result is NaN then, as in Dynare (`skew-missing-data`), and singular values and variances that are rounding errors count
(`skew-smoother-rounding`); otherwise those below 1e-10 of their scale are zero.

`Q`, the covariance matrix of the shocks: `(a, P)` gives the prediction `(T a, P)` for period 1, as in the filter with `predicted`, and the shocks of period 1 and
the initial state are the projections of the ordinary smoother.
"""
function skewed_kalman_smoother(Y::Matrix{Float64}, a::Vector{Float64}, P::Matrix{Float64}, T::Matrix{Float64}, R::Matrix{Float64}, z::Vector{Int}, csn::CSN, H::Matrix{Float64};
                                kalman_tol::Float64=1e-10, prune_tol::Float64=0.01, mvnlogcdf::String=CSN_MENDELL, rng=nothing, replicate::Bool=false, Q=nothing)
    pp, smpl = size(Y)
    n = size(T, 1)
    t_ = _csn_t
    Zall = zeros(pp, n)
    for i in 1:pp; Zall[i, z[i]] = 1.0; end
    smpl < 2 && throw(CSNError("kalman_smoother_pruned_skewed needs two observations or more"))
    missing_ = any(isnan, Y)
    missing_ && dynare_bug("skew-missing-data", replicate)
    seen = missing_ && !replicate ? .!isnan.(Y) : nothing
    if missing_ && replicate                                    # every number is NaN after the first missing observation enters
        return fill(NaN, n, smpl), fill(NaN, pp, smpl), fill(NaN, length(csn.mu), smpl), fill(NaN, n)
    end
    rng = _skew_stream(rng, mvnlogcdf)
    function pinv_clean(A)
        F = svd(Matrix{Float64}(A))
        k = findall(>(1e-10 * F.S[1]), F.S)
        any(i -> F.S[i] <= 1e-10 * F.S[1] && F.S[i] > maximum(size(A)) * F.S[1] * eps(), eachindex(F.S)) &&      # those that Dynare inverts
            dynare_bug("skew-smoother-rounding", replicate)
        (F.V[:, k] ./ F.S[k]') * F.U[:, k]'
    end
    replicate && dynare_bug("skew-smoother-rounding", replicate)
    pinv_ = replicate ? opinv : pinv_clean
    inverse = _csn_rcond(T) < kalman_tol ? pinv_ : _csn_inv
    eta = _shock_parameters(R, csn, false)
    Ge, De = eta.Gamma, eta.Delta
    ne = size(Ge, 1)
    GSe = _csn_mul(Ge, eta.Sigma)
    D22 = De + _csn_mul(GSe, t_(Ge))
    iRR = _csn_inv(_csn_gram(R))
    if _skew_without_inverse(P, T, eta.Sigma, Q !== nothing, mvnlogcdf, false, replicate)
        note(A) = (s = svdvals(A); d = any(x -> 0.1 * length(s) * s[1] * eps() < x <= 1e-10 * s[1], s); d && dynare_bug("skew-smoother-rounding", replicate); d)
        alphahat, etahat, alphahat0 = _skew_moments_smoother(Y, a, P, T, R, z, csn, H, eta, GSe, D22, prune_tol, seen, Q, note)
        return alphahat, Y - _csn_mul(Zall, alphahat), etahat, alphahat0
    end
    A = hcat(_csn_mul(-iRR, t_(R), T), _csn_mul(iRR, t_(R)))
    G0, n0, D0 = zeros(n, n), zeros(n), Matrix{Float64}(I, n, n)
    V, M_ = Vector{Vector{Float64}}, Vector{Matrix{Float64}}
    m_p, S_p, m_f, S_f, G_f, D_f = V(), M_(), V(), M_(), M_(), M_()
    mu, Sigma, Gamma, nu, Delta = a, P, G0, n0, D0
    for t in 1:smpl                                             # (Dynare makes one more prediction, which nothing uses)
        if t == 1 && Q !== nothing
            m, S, G, v, D = _csn_mulv(T, a), P, zeros(0, n), Float64[], zeros(0, 0)
        else
            m, S, G, v, D = _skew_predict(T, mu, Sigma, Gamma, nu, Delta, eta, GSe, D22, inverse)
        end
        push!(m_p, m); push!(S_p, S)
        o = seen === nothing ? collect(1:pp) : findall(view(seen, :, t))
        if isempty(o)
            mu, Sigma, Gamma, nu, Delta = m, S, G, v, D
        else
            Z, Ho = Zall[o, :], H[o, o]
            K = _csn_mul(S, t_(Z), _csn_inv(_csn_mul(Z, S, t_(Z)) + Ho))
            Ks = _csn_mul(G, K)
            e = Y[o, t] - _csn_mulv(Z, m)
            mu = m + _csn_mulv(K, e)
            Sigma = _csn_sym(S - _csn_mul(K, Z, S))
            Gamma, nu, Delta = G, v - _csn_mulv(Ks, e), _csn_sym(D)
        end
        push!(m_f, mu); push!(S_f, Sigma); push!(G_f, Gamma); push!(D_f, Delta)
    end
    # the scale of each variable; the arbitrary variances of lik_init=2 and 5 say nothing about it
    used = Q === nothing ? vcat([P], S_p) : S_p[2:end]
    scale_x = Float64[maximum(S[i, i] for S in used) for i in 1:n]
    scale_e = diag(csn.Sigma)
    function expect(m, S, G, v, D, scale)
        zero_ = replicate ? nothing : BitVector([S[i, i] < 1e-10 * scale[i] for i in eachindex(scale)])
        S, G, v, D = csn_prune_distribution(S, G, v, D, prune_tol; zero=zero_)
        csn_mean(m, S, G, v, D, mvnlogcdf; rng=rng, replicate=replicate)
    end
    alphahat, etahat = zeros(n, smpl), zeros(length(csn.mu), smpl)
    nu_T = nu
    m1, S1 = m_f[end], S_f[end]                                 # smoothed, period t + 1
    alphahat[:, end] = expect(m1, S1, G_f[end], nu_T, D_f[end], scale_x)
    O, Dt = zeros(0, n), zeros(0, 0)                            # O_t{t+1} and Delta_tilde_t{t+1}
    alphahat0 = zeros(n)
    GeT = _csn_mul(-Ge, T)
    for t in smpl-1:-1:(Q === nothing ? 0 : 1)                  # t = 0: the initial state and the first shocks
        mf, Sf, Gf, Df = t >= 1 ? (m_f[t], S_f[t], G_f[t], D_f[t]) : (a, P, G0, D0)
        J = _csn_mul(Sf, t_(T), pinv_(S_p[t+1]))
        ms = mf + _csn_mulv(J, m1 - m_p[t+1])
        S = Sf + _csn_mul(J, S1 - S_p[t+1], t_(J))
        JS, SJ = _csn_mul(J, S1), _csn_mul(S1, t_(J))
        Sj = [S JS; SJ S1]
        M = _csn_mul(SJ, pinv_(S))
        N = GeT + _csn_mul(Ge, M)
        W = S1 - _csn_mul(M, S, t_(M))
        first_ = size(O, 1) == 0
        X = first_ ? Ge : vcat(Ge, O)
        Dtn = (first_ ? De : _csn_blkdiag(De, Dt)) + _csn_mul(X, W, t_(X))
        q = size(Gf, 1)
        Gj = zeros(q + ne + size(O, 1), 2n)
        Gj[1:q, 1:n] = Gf
        Gj[q+1:q+ne, 1:n] = GeT
        Gj[q+1:q+ne, n+1:end] = Ge
        Gj[q+ne+1:end, n+1:end] = O
        Dj = _csn_blkdiag(_csn_blkdiag(Df, De), Dt)
        On = first_ ? N : vcat(N, _csn_mul(O, M))
        Gs, Ds = vcat(Gf, On), _csn_blkdiag(Df, Dtn)
        my = _csn_mulv(A, vcat(ms, m1))
        Sy = _csn_mul(A, Sj, t_(A))
        GjS = _csn_mul(Gj, Sj)
        GSA = _csn_mul(GjS, t_(A))
        iSy = pinv_(Sy)
        Gy = _csn_mul(GSA, iSy)
        Dy = Dj + _csn_mul(GjS, t_(Gj)) - _csn_mul(Gy, t_(GSA))
        state = expect(ms, S, Gs, nu_T, Ds, scale_x)
        if t >= 1
            alphahat[:, t] = state
        else
            alphahat0 = state
        end
        etahat[:, t+1] = expect(my, Sy, Gy, nu_T, Dy, scale_e)
        m1, S1, O, Dt = ms, S, On, Dtn
    end
    if Q !== nothing
        r = pinv_(S_p[1]) * (alphahat[:, 1] - m_p[1])
        etahat[:, 1] = Q * (R' * r)
        alphahat0 = a + P * (T' * r)
    end
    alphahat, Y - _csn_mul(Zall, alphahat), etahat, alphahat0
end
