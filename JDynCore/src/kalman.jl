# Kalman filters for the likelihood of a linear Gaussian state space (port of pydyn/kalman.py, which follows
# Dynare 7.2's matlab/kalman/likelihood/{kalman_filter, missing_observations_kalman_filter, kalman_filter_d,
# missing_observations_kalman_filter_d, univariate_kalman_filter, univariate_kalman_filter_d}.m,
# matlab/matrix_solver/lyapunov_symm.m and matlab/estimation/compute_Pinf_Pstar.m).
#
# State space (deviations from the steady state):
#     a_{t+1} = T a_t + R eps_{t+1},   eps ~ N(0, Q)
#     y_t     = a_t[z] + eta_t,        eta ~ N(0, H)
# `z` is an index vector (the observed variables are elements of the state vector; 1-based). All filters return
# MINUS the log likelihood, like Dynare, and Inf when the forecast-error covariance is singular.
# `data_index[t]` lists the observed series of period t (missing-observation filters); `no_more_missing` is the
# first period (1-based) after the last one with a missing observation.

const LOG2PI = log(2 * pi)

# heteroskedastic_filter: QQ may be an (n, n, periods + 1) array; the prediction step of period t uses its slice t + 1 and the filters never switch to the
# steady-state gain (Dynare's get_Qvec_heteroskedastic_filter.m)
_qq(QQ::AbstractMatrix, t) = QQ
_qq(QQ::AbstractArray{<:Any,3}, t) = @view QQ[:, :, t+1]
"A covariance matrix for each period (heteroskedastic_filter), of which there are few different ones: period `k` has `mats[at[k]]`. A three-dimensional array to all other code."
struct _QQPath <: AbstractArray{Float64,3}
    mats::Vector{Matrix{Float64}}
    at::Vector{Int}
end
Base.size(p::_QQPath) = (size(p.mats[1])..., length(p.at))
Base.@propagate_inbounds Base.getindex(p::_QQPath, i::Int, j::Int, k::Int) = p.mats[p.at[k]][i, j]
Base.getindex(p::_QQPath, ::Colon, ::Colon, k::Int) = copy(p.mats[p.at[k]])
Base.getindex(p::_QQPath, ::Colon, ::Colon, r::AbstractUnitRange{Int}) = _QQPath(p.mats, p.at[r])
_qq(QQ::_QQPath, t) = QQ.mats[QQ.at[t+1]]

_norm1(A) = isempty(A) ? 0.0 : maximum(sum(abs, A; dims=1))

"`_inv_rcond` of [a c; b d]: elimination with partial pivoting written out."
function _inv_rcond2(a::Float64, b::Float64, c::Float64, d::Float64)
    swap = abs(b) > abs(a)
    p, q, r, s = swap ? (b, a, d, c) : (a, b, c, d)                # rows [p r; q s], |p| >= |q|
    p == 0 && return nothing, 0.0
    l = q / p; u = s - l * r
    u == 0 && return nothing, 0.0
    # columns of the inverse of the (swapped) matrix
    y1 = -l / u; x1 = (1.0 - r * y1) / p
    y2 = 1.0 / u; x2 = -(r * y2) / p
    iF = swap ? [x2 x1; y2 y1] : [x1 x2; y1 y2]
    all(isfinite, iF) || return nothing, 0.0
    iF, 1.0 / (max(abs(a) + abs(b), abs(c) + abs(d)) * max(abs(iF[1, 1]) + abs(iF[2, 1]), abs(iF[1, 2]) + abs(iF[2, 2])))
end
"Inverse and reciprocal 1-norm condition number (what MATLAB's `rcond` estimates); `(nothing, 0.0)` if singular or not finite."
function _inv_rcond(F::AbstractMatrix)
    all(isfinite, F) || return nothing, 0.0
    if size(F, 1) == 1
        F[1, 1] == 0 && return nothing, 0.0
        return reshape([1.0 / F[1, 1]], 1, 1), 1.0
    end
    size(F) == (2, 2) && !octave_exact() && return _inv_rcond2(F[1, 1], F[2, 1], F[1, 2], F[2, 2])
    iF = try
        inv(F)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return nothing, 0.0
    end
    all(isfinite, iF) || return nothing, 0.0
    iF, 1.0 / (_norm1(F) * _norm1(iF))
end
_rcond(F) = _inv_rcond(F)[2]

"Real Schur form with the eigenvalues of modulus above `threshold` ordered first: (U, T, k)."
function _schur_unit_first(a::AbstractMatrix, threshold)
    F = schur(Matrix{Float64}(a))
    sel = abs.(F.values) .> threshold
    ordschur!(F, sel)
    F.Z, F.T, count(sel)
end

"""
Solve `X = S X S' + B` on the trailing block (rows and columns `nk+1:end`) of the quasi-triangular `ST` by
backward substitution (lyapunov_symm.m, compute_Pinf_Pstar.m). The result is zero outside the block.
"""
function _lyap_backsub(ST::AbstractMatrix, B::AbstractMatrix, nk::Int; exact_zero=false, complex_threshold=1e-15)
    n = size(ST, 1)
    X = zeros(n, n)
    i = n
    while i >= nk + 2
        sub = ST[i, i-1]
        real_block = exact_zero ? sub == 0 : abs(sub) < complex_threshold
        r = nk+1:i
        m = length(r)
        if real_block
            if i == n
                c = zeros(m)
            else
                c = ST[r, :] * (X[:, i+1:n] * ST[i, i+1:n]) + ST[i, i] * (ST[r, i+1:n] * X[i+1:n, i])
            end
            q = Matrix{Float64}(I, m, m) - ST[r, r] * ST[i, i]
            X[r, i] = q \ (B[r, i] + c)
            X[i, nk+1:i-1] = X[nk+1:i-1, i]
            i -= 1
        else
            if i == n
                c = zeros(m); c1 = zeros(m)
            else
                c = ST[r, :] * (X[:, i+1:n] * ST[i, i+1:n]) + ST[i, i] * (ST[r, i+1:n] * X[i+1:n, i]) +
                    ST[i, i-1] * (ST[r, i+1:n] * X[i+1:n, i-1])
                c1 = ST[r, :] * (X[:, i+1:n] * ST[i-1, i+1:n]) + ST[i-1, i-1] * (ST[r, i+1:n] * X[i+1:n, i-1]) +
                     ST[i-1, i] * (ST[r, i+1:n] * X[i+1:n, i])
            end
            Id = Matrix{Float64}(I, m, m)
            STr = ST[r, r]
            q = [Id-STr*ST[i, i] -STr*ST[i, i-1]; -STr*ST[i-1, i] Id-STr*ST[i-1, i-1]]
            z = q \ vcat(B[r, i] + c, B[r, i-1] + c1)
            X[r, i] = z[1:m]
            X[r, i-1] = z[m+1:end]
            X[i, nk+1:i-1] = X[nk+1:i-1, i]
            X[i-1, nk+1:i-2] = X[nk+1:i-2, i-1]
            i -= 2
        end
    end
    if i == nk + 1
        j = nk + 1
        c = dot(ST[j, :], X[:, j+1:n] * ST[j, j+1:n]) + ST[j, j] * dot(ST[j, j+1:n], X[j+1:n, j])
        X[j, j] = (B[j, j] + c) / (1 - ST[j, j] * ST[j, j])
    end
    X
end

"""
    compute_Pinf_Pstar(mf, T, R, Q, qz_criterium, restrict_columns=nothing) -> (Pstar, Pinf)

Initial covariance matrices of the diffuse filter (`compute_Pinf_Pstar.m`). `mf` indexes the observed variables in
the state vector, `restrict_columns` the states that enter the transition matrix with a lag.
"""
function compute_Pinf_Pstar(mf, T::AbstractMatrix, R::AbstractMatrix, Q::AbstractMatrix, qz_criterium=1 + 1e-6,
                            restrict_columns=nothing)
    octave_exact() && return compute_Pinf_Pstar_octave(mf, Matrix{Float64}(T), Matrix{Float64}(R), Matrix{Float64}(Q), qz_criterium, restrict_columns)
    T = Matrix{Float64}(T)
    npf = size(T, 1)
    any(!iszero, Q) || return zeros(size(T)), zeros(size(T))
    indx = restrict_columns !== nothing ? collect(Int, restrict_columns) :
           findall(vec(maximum(abs, T; dims=1)) .>= 1e-10)
    indx0 = setdiff(1:npf, indx)
    np0 = length(indx0)
    T0 = T[indx0, indx]
    R0 = R[indx0, :]
    Tr = T[indx, indx]
    Rr = R[indx, :]
    n = size(Tr, 1)
    QT, ST, nk = _schur_unit_first(Tr, 2 - qz_criterium)
    R1 = QT' * Rr
    B = R1 * Q * R1'
    Pstar = _lyap_backsub(ST, B, nk; exact_zero=true)
    order = vcat(indx0, indx)
    obs = [o in mf for o in order]
    if np0 > 0
        Pstar = [zeros(np0, np0) zeros(np0, n); zeros(n, np0) Pstar]
        ST = hcat(zeros(np0 + n, np0), vcat(T0 * QT, ST))
        R1 = vcat(R0, R1)
        STinf = ST[np0+1:np0+nk, np0+1:np0+nk]
        iSTinf = nk > 0 ? inv(STinf) : zeros(0, 0)
        ST0 = copy(ST)
        ST0[:, 1:np0+nk] .= 0
        ST00 = ST[1:np0, np0+1:np0+nk]
        ST0[1:np0, np0+nk+1:end] = ST[1:np0, np0+nk+1:end] - ST00 * (iSTinf * ST[np0+1:np0+nk, np0+nk+1:end])
        R10 = copy(R1)
        R10[1:np0, :] = R1[1:np0, :] - ST00 * (iSTinf * R1[np0+1:np0+nk, :])
        ST0[np0+1:np0+nk, :] .= 0
        R10[np0+1:np0+nk, :] .= 0
        Pstar = ST0 * Pstar * ST0' + R10 * Q * R10'
    end
    Pinf = zeros(n, n)
    for k in 1:nk
        Pinf[k, k] = 1.0
    end
    if np0 > 0
        STtriu = STinf - Matrix{Float64}(I, nk, nk)
        STinf0 = ST00 * (Matrix{Float64}(I, nk, nk) - iSTinf * STtriu)
        Pinf = [zeros(np0, np0) zeros(np0, n); zeros(n, np0) Pinf]
        QT = [Matrix{Float64}(I, np0, np0) zeros(np0, n); zeros(n, np0) QT]
        QTinf = copy(QT)
        QTinf[1:np0, np0+1:np0+nk] = STinf0
        tmp = similar(QTinf)
        tmp[order, :] = QTinf
        QTinf = tmp
        STinf1 = hcat(zeros(np0 + n, np0), vcat(STinf0, Matrix{Float64}(I, nk, nk), zeros(n - nk, nk)), zeros(np0 + n, n - nk))
        for k in 1:nk
            # sic: Dynare indexes the rows with a logical mask over [indx0; indx]
            if _vnorm(QTinf[obs, :] * ST[order, k+np0]) < 1e-8
                Pinf[k+np0, k+np0] = 0
            end
        end
        Pinf = STinf1 * Pinf * STinf1'
        tmp = similar(QT)
        tmp[order, :] = QT
        QT = tmp
    else
        for k in 1:nk
            if _vnorm(QT[collect(Int, mf), :] * ST[:, k]) < 1e-8
                Pinf[k, k] = 0
            end
        end
    end
    QT * Pstar * QT', QT * Pinf * QT'
end

"""
Octave's `transpose(v)*iF*v` (kalman_filter.m): `(v' * iF) * v`, a reference-BLAS `dgemv('T')` (one sequential dot product per column of iF) followed by `ddot`.
"""
function _oct_quad(v::AbstractVector{Float64}, iF::AbstractMatrix{Float64})
    n = length(v)
    q = 0.0
    @inbounds for j in 1:n
        t = 0.0
        for i in 1:n
            t += iF[i, j] * v[i]
        end
        q += t * v[j]
    end
    q
end

"Octave's `sum(sum(M))`: each column summed from the first row down, then the column sums from left to right."
function _seqsum2(M::AbstractMatrix)
    tot = 0.0
    @inbounds for j in 1:size(M, 2)
        s = 0.0
        for i in 1:size(M, 1)
            s += M[i, j]
        end
        tot += s
    end
    tot
end

"""
Default arithmetic: `(log det F, true)` for the positive definite `F` (its lower triangle counts), with `U = inv(chol F)'` (upper triangular, `F = L L'`) and
`iF = U U'`; `(0.0, false)` when F is not positive definite or its reciprocal condition number (1-norm, from the inverse itself) is below `kalman_tol`:
`_forecast_error_inverse` then decides as Dynare does. All are padded matrices (tiles.jl); `L` is a work matrix, `E` the identity.
"""
function _forecast_error_inverse!(iF::Matrix{Float64}, U::Matrix{Float64}, L::Matrix{Float64}, F::Matrix{Float64}, E::Matrix{Float64}, kalman_tol::Float64, n::Int)
    d = 1.0
    M = _pad8(n)
    @inbounds begin
        for j in 1:n
            s = F[j, j]
            for k in 1:j-1; s -= L[j, k]^2; end
            (s > 0 && s < Inf) || return 0.0, false
            d *= s
            r = 1.0 / sqrt(s)
            _elimination_column!(L, F, L, j, r, M)
            _elimination_column!(U, E, L, j, r, M)        # row j of inv(L), as the column j of U
        end
        fill!(iF, 0.0)
        _tmul!(iF, U, U, n, n, n, 1.0, true, false)
        a = b = 0.0
        for j in 1:n
            sa = sb = 0.0
            @simd for i in 1:n; sa += abs(F[i, j]); sb += abs(iF[i, j]); end
            a = max(a, sa); b = max(b, sb)
        end
        (d > 0 && d < Inf && 1.0 / (a * b) >= kalman_tol) || return 0.0, false
    end
    _mlog(d), true
end

"""
Conditioning tests of kalman_filter.m: `(log det F, inverse of F)`, or `nothing` when F is treated as singular.
`rescale` forces the computations on the correlation matrix. `rcond(F)`, `det(F)` and `inv(F)` are those of Octave 8.4
(src/octave_la.jl: Cholesky or LU factorisation by matrix type, dpocon/dgecon estimates) for orders below 64; larger matrices
use Julia's LAPACK.
"""
function _forecast_error_inverse(F::AbstractMatrix, kalman_tol, rescale)
    n = size(F, 1)
    exact = n <= _OLA_KMAX && all(isfinite, F)
    if !rescale
        if n == 1
            f = F[1, 1]
            # rcond of a nonzero finite scalar is 1; f < 0: Octave's log is complex and so is LIK (dsge_likelihood.m: info 46, penalty 0.1):
            # NaN here makes LIK NaN, which is rejected with the same penalty
            (f != 0 && isfinite(f)) && return (f > 0 ? _mlog(f) : NaN), reshape([1.0 / f], 1, 1)
        elseif exact
            rc, dF, iF = octave_inv_det_rcond(F, true, true)
            if iF !== nothing && rc >= kalman_tol
                return (dF >= 0 ? _mlog(dF) : NaN), iF          # det < 0: complex log in Octave (see above)
            end
        else
            iF, rc = _inv_rcond(F)
            if rc >= kalman_tol
                dF = det(F)
                return (dF >= 0 ? _mlog(dF) : NaN), iF
            end
        end
    end
    d = diag(F)
    (any(<(kalman_tol), d) || !all(isfinite, d)) && return nothing
    sig = sqrt.(d)
    ss = sig * sig'
    Fs = F ./ ss
    lsig = 0.0
    for v in sig
        lsig += _mlog(v)                                      # Octave's sum is sequential
    end
    if n <= _OLA_KMAX && all(isfinite, Fs)
        rc, dFs, iFs = octave_inv_det_rcond(Fs, true, false)
        (iFs === nothing || !(rc >= kalman_tol)) && return nothing
        return (dFs >= 0 ? _mlog(dFs) : NaN) + 2 * lsig, iFs ./ ss
    end
    iFs, rc = _inv_rcond(Fs)
    rc < kalman_tol && return nothing
    dFs = det(Fs)
    (dFs >= 0 ? _mlog(dFs) : NaN) + 2 * lsig, iFs ./ ss
end

"`C[1:m, 1:n] = A[1:m, 1:k] * B[1:k, 1:n]` (`t`: `* B[1:n, 1:k]'`) by dgemm on the leading blocks, without views."
function _smul!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}, m::Int, k::Int, n::Int, t::Bool=false)
    (m == 0 || n == 0) && return C
    @assert size(C, 1) >= m && size(C, 2) >= n && size(A, 1) >= m && size(A, 2) >= k && size(B, 1) >= (t ? n : k) && size(B, 2) >= (t ? k : n)
    ccall((LinearAlgebra.BLAS.@blasfunc(dgemm_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
          (Ref{UInt8}, Ref{UInt8}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ref{LinearAlgebra.BlasInt}, Ref{Float64}, Ptr{Float64},
           Ref{LinearAlgebra.BlasInt}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Ref{Float64}, Ptr{Float64}, Ref{LinearAlgebra.BlasInt}, Clong, Clong),
          'N', t ? 'T' : 'N', m, n, k, 1.0, A, max(1, size(A, 1)), B, max(1, size(B, 1)), 0.0, C, max(1, size(C, 1)), 1, 1)
    C
end

"The upper triangle of the symmetric part of `Q`, its variables in the order `perm`."
function _symmetric_padded(Q::Matrix{Float64}, perm::Vector{Int})
    Q0 = _padded(Q)
    @inbounds for j in eachindex(perm), i in 1:j; Q0[i, j] = 0.5 * (Q[perm[i], perm[j]] + Q[perm[j], perm[i]]); end
    Q0
end

"""
The recursion of `kalman_filter` in default arithmetic, without allocations per period. A column of `T` that is zero (an observed variable that
is no state) takes part in no product, so the update runs over the other columns only: `T (P - K P[z,:]) T' = Ts (P - W'W)[s,s] Ts'`.
Returns `nothing` when a forecast-error covariance fails the Cholesky or conditioning test.
"""
function _kalman_filter_work(Y::Matrix{Float64}, a::Vector{Float64}, P::Matrix{Float64}, T::Matrix{Float64}, QQ::Union{Matrix{Float64},_QQPath}, H::Matrix{Float64},
                             z::Vector{Int}, kalman_tol::Float64, riccati_tol::Float64, presample::Int, diffuse_periods::Int, data_index, no_more_missing::Int)
    pp, smpl = size(Y)
    mm = size(T, 1)
    st = Int[j for j in 1:mm if any(!iszero, view(T, :, j))]
    ns = length(st)
    # the states come first: their part of every matrix is then its leading block. Of P the upper triangle counts, with missing observations the lower one
    perm = vcat(st, setdiff(1:mm, st))
    z = invperm(perm)[z]
    Ts = _padded(T[perm, st])
    F, L, iF, U, E = (_padded(pp, pp) for _ in 1:5)
    for j in 1:pp; E[j, j] = 1.0; end
    Pz, W, K, oldK = (_padded(mm, pp) for _ in 1:4)
    X, Y1 = _padded(ns, ns), _padded(mm, ns)
    constant = QQ isa Matrix{Float64}
    Q0s = [_symmetric_padded(Q, perm) for Q in (constant ? [QQ] : QQ.mats)]
    at = constant ? Int[] : QQ.at
    v, as, ac = zeros(pp), zeros(_pad8(ns)), zeros(_pad8(mm))
    lik = zeros(smpl)
    all_obs = collect(1:pp)
    P0, P = P, _padded(mm, mm)
    @inbounds for j in 1:mm, i in 1:j
        r, c = minmax(perm[i], perm[j])
        P[i, j] = data_index === nothing ? P0[r, c] : P0[c, r]
    end
    @inbounds for i in 1:mm; ac[i] = a[perm[i]]; end
    m8, n4 = _pad8(ns), _pad4(ns)
    log_dF = 0.0
    p = pp
    nK = 0                                                # number of columns of the last gain (0: none)
    notsteady = true
    t = 1
    @inbounds while notsteady && t <= smpl
        d = data_index === nothing ? all_obs : convert(Vector{Int}, data_index[t])::Vector{Int}
        p = length(d)
        @simd for i in 1:ns; as[i] = ac[i]; end
        if p > 0
            for j in 1:p
                c = z[d[j]]
                v[j] = Y[d[j], t] - ac[c]
                for i in 1:c; Pz[i, j] = P[i, c]; end
                for i in c+1:mm; Pz[i, j] = P[c, i]; end
            end
            for j in 1:p, i in 1:p; F[i, j] = Pz[z[d[i]], j] + H[d[i], d[j]]; end
            log_dF, ok = _forecast_error_inverse!(iF, U, L, F, E, kalman_tol, p)
            ok || return nothing
            q = 0.0
            for j in 1:p
                s = 0.0
                for i in 1:p; s += iF[i, j] * v[i]; end
                q += s * v[j]
            end
            lik[t] = log_dF + q + p * LOG2PI
            # P - W W' with W = P[:, z] inv(chol F)': where F is badly conditioned this is 10 to 500 times more accurate than P - K P[z, :] (pydyn's finding)
            fill!(W, 0.0)
            _tmul!(W, Pz, U, mm, p, p, 1.0, false, false)
            fill!(K, 0.0)
            _tmul!(K, W, U, mm, p, p, 1.0, true, false)
            for j in 1:p
                u = v[j]
                @simd for i in 1:ns; as[i] += K[i, j] * u; end
            end
        end
        for j in 1:n4
            @simd for i in 1:m8; X[i, j] = P[i, j]; end
        end
        p > 0 && _tmul!(X, W, W, ns, p, ns, -1.0, true, true)
        _mirror!(X, ns)
        fill!(Y1, 0.0)
        _tmul!(Y1, Ts, X, mm, ns, ns, 1.0, false, false)
        copyto!(P, constant ? Q0s[1] : Q0s[at[t+1]])
        _tmul!(P, Y1, Ts, mm, ns, mm, 1.0, true, true)
        _tmulv!(ac, Ts, as, ns)
        if constant && p > 0 && (data_index === nothing || t >= no_more_missing)
            if nK == p
                mx = 0.0
                for j in 1:p, i in 1:mm
                    e = abs(K[i, j] - oldK[i, j])
                    e > riccati_tol && (mx = e; break)
                end
                notsteady = mx > riccati_tol
            end
            nK = p
            K, oldK = oldK, K
        end
        t += 1
    end
    t1 = t - 1
    @inbounds for s in 1:t1; lik[s] *= 0.5; end
    @inbounds for s in t:smpl                             # steady-state gain
        for i in 1:pp; v[i] = Y[i, s] - ac[z[i]]; end
        q = 0.0
        for j in 1:pp
            w = 0.0
            for i in 1:pp; w += iF[i, j] * v[i]; end
            q += w * v[j]
        end
        lik[s] = 0.5 * (q + log_dF + pp * LOG2PI)
        @simd for i in 1:ns; as[i] = ac[i]; end
        for j in 1:pp                                     # oldK: the last gain, after the exchange above
            u = v[j]
            @simd for i in 1:ns; as[i] += oldK[i, j] * u; end
        end
        _tmulv!(ac, Ts, as, ns)
    end
    start = presample > diffuse_periods ? presample - diffuse_periods : 0
    _seqsum(@view lik[start+1:end]), lik
end

"""
    kalman_filter(Y, a, P, T, QQ, H, z; kalman_tol, riccati_tol, presample, rescale, diffuse_periods, data_index, no_more_missing) -> (LIK, lik)

Standard Kalman filter with a switch to the steady-state gain (`kalman_filter.m`, `missing_observations_kalman_filter.m`).
`Y` is (observed variables, periods) with the constant already removed; `a`, `P` the predicted state and covariance of
the first period; `QQ = R Q R'`; `H` the measurement-error covariance matrix. Returns minus the log likelihood summed
after the presample (Inf if singular) and the per-period values (halved, as Dynare).
"""
function kalman_filter(Y::AbstractMatrix, a::AbstractVector, P::AbstractMatrix, T::AbstractMatrix, QQ::AbstractArray,
                       H::AbstractMatrix, z::AbstractVector{<:Integer}; kalman_tol=1e-10, riccati_tol=1e-6, presample=0,
                       rescale=false, diffuse_periods=0, data_index=nothing, no_more_missing=1, zflag::Bool=false)
    if !octave_exact() && (QQ isa AbstractMatrix || QQ isa _QQPath) && size(Y, 1) > 0 && !rescale
        r = _kalman_filter_work(Matrix{Float64}(Y), Vector{Float64}(a), Matrix{Float64}(P), Matrix{Float64}(T), QQ isa _QQPath ? QQ : Matrix{Float64}(QQ), Matrix{Float64}(H),
                                Vector{Int}(z), Float64(kalman_tol), Float64(riccati_tol), Int(presample), Int(diffuse_periods), data_index, Int(no_more_missing))
        r === nothing || return r                          # nothing: an F that is not positive definite or nearly singular: Dynare's own steps below
    end
    pp, smpl = size(Y)
    Tt = T'
    lik = zeros(smpl)
    notsteady = true
    oldK = nothing
    t = 1
    missing_obs = data_index !== nothing
    a = Vector{Float64}(a)
    P = Matrix{Float64}(P)
    missing_obs && (P = tril(P) + tril(P, -1)')
    K = zeros(0, 0); iF = zeros(0, 0); log_dF = 0.0
    Hz = H
    # Octave mode: kalman_filter.m's products as Octave computes them (reference BLAS; src/reflapack.jl)
    oct = octave_exact()
    mm_(A, B) = oct ? omtimes(Matrix{Float64}(A), Matrix{Float64}(B)) : A * B
    mv_(A, x) = oct ? vec(omtimes(Matrix{Float64}(A), Vector{Float64}(x))) : A * x
    while notsteady && t <= smpl
        if missing_obs
            d = data_index[t]
            if isempty(d)
                # missing_observations_kalman_filter.m: a = T*a+C; P = T*P*transpose(T)+QQ (Octave mode: Octave's products)
                a = mv_(T, a)
                P = (oct ? mm_(mm_(T, P), Tt) : T * P * Tt) + _qq(QQ, t)
                t += 1
                continue
            end
            zt = z[d]
            v = Y[d, t] - a[zt]
            F = P[zt, zt] + H[d, d]
        else
            zt = z
            v = Y[:, t] - a[zt]
            F = P[zt, zt] + H
        end
        res = _forecast_error_inverse(F, kalman_tol, rescale)
        res === nothing && return Inf, lik
        log_dF, iF = res
        lik[t] = log_dF + _oct_quad(v, iF) + length(zt) * LOG2PI
        K = mm_(P[:, zt], iF)
        if oct && zflag
            # dsge_likelihood.m sets Zflag = 1 (Z a selection matrix) after the diffuse initialisation: kalman_filter.m forms
            # (K*Z)*P, a sum over the states in their order (K*P(Z,:) sums over the observations in theirs)
            KZ = zeros(size(P, 1), size(P, 1)); KZ[:, zt] = K
            P = mm_(mm_(T, P - mm_(KZ, P)), Tt) + _qq(QQ, t)
        else
            P = oct ? mm_(mm_(T, P - mm_(K, P[zt, :])), Tt) + _qq(QQ, t) : T * (P - K * P[zt, :]) * Tt + _qq(QQ, t)
        end
        a = mv_(T, a + mv_(K, v))
        if ndims(QQ) == 2 && (!missing_obs || t >= no_more_missing)
            Kv = vec(K)
            notsteady = oldK === nothing || length(oldK) != length(Kv) || maximum(abs.(Kv .- oldK)) > riccati_tol
            oldK = Kv
        end
        t += 1
    end
    t1 = t - 1                                          # periods processed with the full recursion
    for s in 1:t1
        lik[s] *= 0.5
    end
    if t1 < smpl                                       # steady-state filter for the remaining periods
        for s in t:smpl
            v = Y[:, s] - a[z]
            lik[s] = _oct_quad(v, iF)
            a = mv_(T, a + mv_(K, v))
        end
        for s in t:smpl
            lik[s] = 0.5 * (lik[s] + log_dF + pp * LOG2PI)
        end
    end
    start = presample > diffuse_periods ? presample - diffuse_periods : 0
    _seqsum(@view lik[start+1:end]), lik
end

"""
    kalman_filter_zmatrix(Y, a, P, T, QQ, H, Z; kalman_tol, riccati_tol, presample, rescale, diffuse_periods, data_index, no_more_missing) -> (LIK, lik)

`kalman_filter.m` / `missing_observations_kalman_filter.m` with Zflag = 1 and any matrix `Z` (`kalman_filter` takes the index vector of a selection
matrix), in Dynare's order of operations. Used where Dynare hands the augmented system to the multivariate filter (`diffuse-corr-me-double-h`).
"""
function kalman_filter_zmatrix(Y::AbstractMatrix, a::AbstractVector, P::AbstractMatrix, T::AbstractMatrix, QQ::AbstractArray, H::AbstractMatrix,
                               Z::AbstractMatrix; kalman_tol=1e-10, riccati_tol=1e-6, presample=0, rescale=false, diffuse_periods=0,
                               data_index=nothing, no_more_missing=1)
    pp, smpl = size(Y)
    oct = octave_exact()
    x(A, B; tb=false) = oct ? omtimes(A, B; tb=tb) : tb ? A * B' : A * B
    xv(A, b) = oct ? vec(omtimes(A, b)) : A * b
    lik = zeros(smpl)
    a, P, T, Z = Vector{Float64}(a), Matrix{Float64}(P), Matrix{Float64}(T), Matrix{Float64}(Z)
    data_index === nothing || (P = tril(P) + tril(P, -1)')
    K = zeros(0, 0); iF = zeros(0, 0); log_dF = 0.0
    oldK = nothing
    notsteady = true
    t = 1
    while notsteady && t <= smpl
        d = data_index === nothing ? (1:pp) : data_index[t]
        if isempty(d)
            a = xv(T, a)
            P = x(x(T, P), T; tb=true) + _qq(QQ, t)
        else
            zt = Z[d, :]
            v = Y[d, t] - xv(zt, a)
            res = _forecast_error_inverse(x(x(zt, P), zt; tb=true) + H[d, d], kalman_tol, rescale)
            res === nothing && return Inf, lik
            log_dF, iF = res
            lik[t] = 0.5 * (log_dF + _oct_quad(v, iF) + length(d) * LOG2PI)
            K = x(x(P, zt; tb=true), iF)
            P = x(x(T, P - x(x(K, zt), P)), T; tb=true) + _qq(QQ, t)
            a = xv(T, a + xv(K, v))
            if ndims(QQ) == 2 && (data_index === nothing || t >= no_more_missing)
                notsteady = oldK === nothing || length(oldK) != length(K) || maximum(abs.(vec(K) .- oldK)) > riccati_tol
                oldK = vec(K)
            end
        end
        t += 1
    end
    for s in t:smpl                                    # kalman_filter_ss.m
        v = Y[:, s] - xv(Z, a)
        lik[s] = 0.5 * (_oct_quad(v, iF) + log_dF + pp * LOG2PI)
        a = xv(T, a + xv(K, v))
    end
    start = presample > diffuse_periods ? presample - diffuse_periods : 0
    _seqsum(@view lik[start+1:end]), lik
end

"""
    kalman_filter_fast(Y, a, P, T, H, z; kalman_tol, presample, diffuse_periods) -> (LIK, lik)

`kalman_filter_fast.m` (Herbst 2015, Chandrasekhar recursions; `z` the index vector of the observed variables in the state):
minus the log likelihood and the per-period values; `Inf` as soon as the forecast-error covariance is ill conditioned.
"""
function kalman_filter_fast(Y::AbstractMatrix, a::AbstractVector, P::AbstractMatrix, T::AbstractMatrix, H::AbstractMatrix,
                            z::AbstractVector{<:Integer}; kalman_tol=1e-10, presample=0, diffuse_periods=0)
    pp, smpl = size(Y)
    lik = zeros(smpl)
    a = Vector{Float64}(a)
    K = T * P[:, z]
    F = P[z, z] + H
    W = K
    iF = inv(F)
    Kg = K * iF
    M = -iF
    for t in 1:smpl
        v = Y[:, t] - a[z]
        _, rc = _inv_rcond(F)
        rc < kalman_tol && return Inf, lik
        dF = det(F)
        dF > 0 || return Inf, lik
        lik[t] = log(dF) + dot(v, iF * v)
        a = T * a + Kg * v
        ZWM = W[z, :] * M
        ZWMWp = ZWM * W'
        M = M + ZWM' * iF * ZWM
        F = F + ZWMWp[:, z]
        iF = inv(F)
        K = K + T * ZWMWp'
        Kg = K * iF
        W = T * W - Kg * W[z, :]
    end
    lik = 0.5 .* (lik .+ pp * LOG2PI)
    start = presample > diffuse_periods ? presample - diffuse_periods : 0
    _seqsum(@view lik[start+1:end]), lik
end

"""
    kalman_filter_d(Y, a, Pinf, Pstar, T, QQ, H, z; kalman_tol, diffuse_kalman_tol, presample, data_index) -> (dLIK, dlik, a, Pstar)

Diffuse stage of the filter (`kalman_filter_d.m`, `missing_observations_kalman_filter_d.m`): minus the log likelihood of
the diffuse periods (after the presample), the per-period values, and the predicted state and covariance of the first
non-diffuse period. `dLIK` is Inf if a singularity stops the filter and NaN if the diffuse stage never ends.
"""
function kalman_filter_d(Y::AbstractMatrix, a::AbstractVector, Pinf::AbstractMatrix, Pstar::AbstractMatrix,
                         T::AbstractMatrix, QQ::AbstractArray, H::AbstractMatrix, z::AbstractVector{<:Integer};
                         kalman_tol=1e-10, diffuse_kalman_tol=1e-6, presample=0, data_index=nothing)
    pp, smpl = size(Y)
    (octave_exact() && !(QQ isa AbstractArray{<:Any,3})) &&
        return (data_index === nothing ?
                _kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, H, z; kalman_tol=kalman_tol, diffuse_kalman_tol=diffuse_kalman_tol, presample=presample) :
                _missing_kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, H, z, data_index; kalman_tol=kalman_tol, diffuse_kalman_tol=diffuse_kalman_tol, presample=presample))
    Tt = T'
    dlik = zeros(smpl)
    missing_obs = data_index !== nothing
    a = Vector{Float64}(a); Pinf = Matrix{Float64}(Pinf); Pstar = Matrix{Float64}(Pstar)
    t = 1
    s = 0
    diffuse_rank(M) = isempty(M) ? 0 : count(>(diffuse_kalman_tol), svdvals(M))
    while t <= smpl && diffuse_rank(missing_obs ? Pinf : Pinf[z, z]) > 0
        s = t
        if missing_obs
            d = data_index[t]
            if isempty(d)
                a = T * a
                Pstar = T * Pstar * Tt + _qq(QQ, t)
                Pinf = T * Pinf * Tt
                t += 1
                continue
            end
            zt, Ht = z[d], H[d, d]
            v = Y[d, t] - a[zt]
        else
            zt, Ht = z, H
            v = Y[:, t] - a[zt]
        end
        const_ = length(zt) * LOG2PI
        Finf = Pinf[zt, zt]
        if _rcond(Finf) < diffuse_kalman_tol
            all(x -> abs(x) < diffuse_kalman_tol, Finf) || return Inf, dlik[1:s], a, Pstar
            Fstar = Pstar[zt, zt] + Ht
            _rcond(Fstar) < kalman_tol && return Inf, dlik[1:s], a, Pstar
            iFstar = inv(Fstar)
            Kstar = Pstar[:, zt] * iFstar
            dlik[t] = log(det(Fstar)) + dot(v, iFstar * v) + const_
            Pinf = T * Pinf * Tt
            Pstar = T * (Pstar - Pstar[:, zt] * Kstar') * Tt + _qq(QQ, t)
            a = T * (a + Kstar * v)
        else
            dlik[t] = log(det(Finf)) + const_
            iFinf = inv(Finf)
            Kinf = Pinf[:, zt] * iFinf
            Fstar = Pstar[zt, zt] + Ht
            Kstar = (Pstar[:, zt] - Kinf * Fstar) * iFinf
            Pstar = T * (Pstar - Pstar[:, zt] * Kinf' - Pinf[:, zt] * Kstar') * Tt + _qq(QQ, t)
            Pinf = T * (Pinf - Pinf[:, zt] * Kinf') * Tt
            a = T * (a + Kinf * v)
        end
        t += 1
    end
    t > smpl && return NaN, dlik, a, Pstar
    dlik = 0.5 .* dlik[1:s]
    _seqsum(@view dlik[presample+1:end]), dlik, a, Pstar
end

# Octave's rank(A, tol): the singular values of dgesvd (Octave's default svd driver) above tol
function _orank(A::Matrix{Float64}, tol::Float64)
    isempty(A) && return 0
    m, n = size(A); k = min(m, n)
    Aw = copy(A); sv = zeros(k); info = Ref{Int32}(0)
    wq = zeros(1)
    f = _rsym(:dgesvd_)
    ccall(f, Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{Int32}, Ref{Int32}, Ptr{Float64}, Ref{Int32}, Ptr{Float64}, Ptr{Float64}, Ref{Int32}, Ptr{Float64}, Ref{Int32},
                     Ptr{Float64}, Ref{Int32}, Ptr{Int32}, Csize_t, Csize_t),
          UInt8('N'), UInt8('N'), m, n, copy(A), max(1, m), sv, zeros(1), 1, zeros(1), 1, wq, -1, info, 1, 1)
    lw = max(1, Int(wq[1]))
    ccall(f, Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{Int32}, Ref{Int32}, Ptr{Float64}, Ref{Int32}, Ptr{Float64}, Ptr{Float64}, Ref{Int32}, Ptr{Float64}, Ref{Int32},
                     Ptr{Float64}, Ref{Int32}, Ptr{Int32}, Csize_t, Csize_t),
          UInt8('N'), UInt8('N'), m, n, Aw, max(1, m), sv, zeros(1), 1, zeros(1), 1, zeros(lw), lw, info, 1, 1)
    count(>(tol), sv)
end

# Octave mode: kalman_filter_d.m in Octave's operations. Z is a selection matrix in Dynare (Z*P*Z' and P*Z' select exactly);
# products in the m-file's order by the reference BLAS, rcond/det/inv as Octave's (src/octave_la.jl), glibc log, the per-period
# terms .5*(dlik + pp*log(2*pi)) summed in order.
function _kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, H, z; kalman_tol, diffuse_kalman_tol, presample)
    pp, smpl = size(Y)
    T = Matrix{Float64}(T); QQ = Matrix{Float64}(QQ); H = Matrix{Float64}(H)
    a = Vector{Float64}(a); Pinf = Matrix{Float64}(Pinf); Pstar = Matrix{Float64}(Pstar)
    mt(A, B; tb=false) = omtimes(Matrix{Float64}(A), Matrix{Float64}(B); tb=tb)
    mv(A, x) = vec(omtimes(Matrix{Float64}(A), Vector{Float64}(x)))
    dlik = zeros(smpl)
    t = 1; s = 0
    while t <= smpl && _orank(Pinf[z, z], diffuse_kalman_tol) > 0
        s = t
        v = Y[:, t] .- a[z]
        Finf = Pinf[z, z]
        rcinf = octave_inv_det_rcond(Finf, false)[1]
        if rcinf < diffuse_kalman_tol
            all(x -> abs(x) < diffuse_kalman_tol, Finf) || return Inf, dlik[1:s], a, Pstar
            Fstar = Pstar[z, z] .+ H
            octave_inv_det_rcond(Fstar, false)[1] < kalman_tol && return Inf, dlik[1:s], a, Pstar
            iFstar = octave_inv_det_rcond(Fstar, true)[3]
            dFstar = octave_inv_det_rcond(Fstar, false)[2]
            Kstar = mt(Pstar[:, z], iFstar)
            dlik[s] = _mlog(dFstar) + _oct_quad(v, iFstar)
            Pinf = mt(mt(T, Pinf), T; tb=true)
            Pstar = mt(mt(T, Pstar .- mt(Pstar[:, z], Kstar; tb=true)), T; tb=true) .+ QQ
            a = mv(T, a .+ mv(Kstar, v))
        else
            dlik[s] = _mlog(octave_inv_det_rcond(Finf, false)[2])
            iFinf = octave_inv_det_rcond(Finf, true)[3]
            Kinf = mt(Pinf[:, z], iFinf)
            Fstar = Pstar[z, z] .+ H
            Kstar = mt(Pstar[:, z] .- mt(Kinf, Fstar), iFinf)
            Pstar = mt(mt(T, Pstar .- mt(Pstar[:, z], Kinf; tb=true) .- mt(Pinf[:, z], Kstar; tb=true)), T; tb=true) .+ QQ
            Pinf = mt(mt(T, Pinf .- mt(Pinf[:, z], Kinf; tb=true)), T; tb=true)
            a = mv(T, a .+ mv(Kinf, v))
        end
        t += 1
    end
    t > smpl && return NaN, dlik, a, Pstar
    dlik = 0.5 .* (dlik[1:s] .+ pp * _mlog(2 * pi))
    _seqsum(@view dlik[presample+1:end]), dlik, a, Pstar
end

# Octave mode: missing_observations_kalman_filter_d.m statement for statement (rank of the whole Pinf, the per-period data_index,
# length(d_index)*log(2*pi) inside the loop, an empty period propagates a, Pstar and Pinf), with the operations of
# _kalman_filter_d_octave (Z is the selection matrix of dsge_likelihood.m's diffuse branch: its products are the slices)
function _missing_kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, H, z, data_index; kalman_tol, diffuse_kalman_tol, presample)
    pp, smpl = size(Y)
    T = Matrix{Float64}(T); QQ = Matrix{Float64}(QQ); H = Matrix{Float64}(H)
    a = Vector{Float64}(a); Pinf = Matrix{Float64}(Pinf); Pstar = Matrix{Float64}(Pstar)
    mt(A, B; tb=false) = omtimes(Matrix{Float64}(A), Matrix{Float64}(B); tb=tb)
    mv(A, x) = vec(omtimes(Matrix{Float64}(A), Vector{Float64}(x)))
    l2pi = _mlog(2 * pi)
    dlik = zeros(smpl)
    t = 1; s = 0
    while _orank(Pinf, diffuse_kalman_tol) > 0 && t <= smpl
        s = t
        d = data_index[t]
        if isempty(d)
            a = mv(T, a)
            Pstar = mt(mt(T, Pstar), T; tb=true) .+ QQ
            Pinf = mt(mt(T, Pinf), T; tb=true)
        else
            zt = z[d]
            Hd = H[d, d]
            v = Y[d, t] .- a[zt]
            Finf = Pinf[zt, zt]
            if octave_inv_det_rcond(Finf, false)[1] < diffuse_kalman_tol
                all(x -> abs(x) < diffuse_kalman_tol, Finf) || return Inf, dlik[1:s], a, Pstar
                Fstar = Pstar[zt, zt] .+ Hd
                octave_inv_det_rcond(Fstar, false)[1] < kalman_tol && return Inf, dlik[1:s], a, Pstar
                iFstar = octave_inv_det_rcond(Fstar, true)[3]
                dFstar = octave_inv_det_rcond(Fstar, false)[2]
                Kstar = mt(Pstar[:, zt], iFstar)
                dlik[s] = _mlog(dFstar) + _oct_quad(v, iFstar) + length(d) * l2pi
                Pinf = mt(mt(T, Pinf), T; tb=true)
                Pstar = mt(mt(T, Pstar .- mt(Pstar[:, zt], Kstar; tb=true)), T; tb=true) .+ QQ
                a = mv(T, a .+ mv(Kstar, v))
            else
                dlik[s] = _mlog(octave_inv_det_rcond(Finf, false)[2]) + length(d) * l2pi
                iFinf = octave_inv_det_rcond(Finf, true)[3]
                Kinf = mt(Pinf[:, zt], iFinf)
                Fstar = Pstar[zt, zt] .+ Hd
                Kstar = mt(Pstar[:, zt] .- mt(Kinf, Fstar), iFinf)
                Pstar = mt(mt(T, Pstar .- mt(Pstar[:, zt], Kinf; tb=true) .- mt(Pinf[:, zt], Kstar; tb=true)), T; tb=true) .+ QQ
                Pinf = mt(mt(T, Pinf .- mt(Pinf[:, zt], Kinf; tb=true)), T; tb=true)
                a = mv(T, a .+ mv(Kinf, v))
            end
        end
        t += 1
    end
    t == smpl + 1 && return NaN, dlik, a, Pstar
    dlik = 0.5 .* dlik[1:s]
    _seqsum(@view dlik[presample+1:end]), dlik, a, Pstar
end

"""
`univariate_kalman_filter` in default arithmetic, without allocations per period. The covariance matrix is updated once a period: with W the
columns `P Z_i' / sqrt(F_i)` of the observations used so far, the next one needs `P Z_i' - W (W' Z_i')` only, and the period's update is `P - W W'`.
States first and zero columns of `T` left out as in `_kalman_filter_work`. Once the gain has converged, `F_i` and `K_i` are constants.
"""
function _univariate_filter_work(Y::Matrix{Float64}, a::Vector{Float64}, P0::Matrix{Float64}, T::Matrix{Float64}, QQ, Hdiag::Vector{Float64}, Z::Matrix{Float64},
                                 kalman_tol::Float64, riccati_tol::Float64, start::Int, data_index, no_more_missing::Int)
    pp, smpl = size(Y)
    mm = size(T, 1)
    st = Int[j for j in 1:mm if any(!iszero, view(T, :, j))]
    ns = length(st)
    perm = vcat(st, setdiff(1:mm, st))
    zc = [Int[c for c in 1:mm if Z[i, perm[c]] != 0] for i in 1:pp]          # the elements of each row of Z
    zx = [Float64[Z[i, perm[c]] for c in zc[i]] for i in 1:pp]
    lik = zeros(smpl, pp)
    done(L) = _seqsum2(@view L[start+1:end, :]), vec(sum(L; dims=2)), L
    Ts, W, K, oldK = _padded(T[perm, st]), _padded(mm, pp), _padded(mm, pp), _padded(mm, pp)
    P, Q0, X, Y1 = _padded(mm, mm), _padded(mm, mm), _padded(ns, ns), _padded(mm, ns)
    pz, ac, as, Fc = zeros(size(P, 1)), zeros(size(P, 1)), zeros(size(X, 1)), zeros(pp)
    constant = ndims(QQ) == 2
    symmetric!(C, A) = @inbounds for j in 1:mm, i in 1:j; C[i, j] = 0.5 * (A[perm[i], perm[j]] + A[perm[j], perm[i]]); end
    symmetric!(P, P0)
    constant && symmetric!(Q0, QQ)
    @inbounds for i in 1:mm; ac[i] = a[perm[i]]; end
    @inbounds for j in 1:pp, i in 1:mm; K[i, j] = NaN; end
    m8, n4 = _pad8(ns), _pad4(ns)
    all_obs = collect(1:pp)
    notsteady, compared, t = true, false, 1
    @inbounds while notsteady && t <= smpl
        d = data_index === nothing ? all_obs : convert(Vector{Int}, data_index[t])::Vector{Int}
        nw = 0
        # K and lik by the position in the period's list of observed variables, as Dynare
        for (ii, di) in enumerate(d)
            c_, x_ = zc[di], zx[di]
            err, f = Y[di, t], Hdiag[di]
            @simd for i in 1:mm; pz[i] = 0.0; end
            for e in eachindex(c_)                        # P Z_i' from the upper triangle
                c, x = c_[e], x_[e]
                err -= x * ac[c]
                @simd for i in 1:c; pz[i] += x * P[i, c]; end
                for i in c+1:mm; pz[i] += x * P[c, i]; end
            end
            for l in 1:nw
                s = 0.0
                for e in eachindex(c_); s += x_[e] * W[c_[e], l]; end
                @simd for i in 1:mm; pz[i] -= s * W[i, l]; end
            end
            for e in eachindex(c_); f += x_[e] * pz[c_[e]]; end
            if f > kalman_tol
                r, r2 = 1 / sqrt(f), 1 / f
                nw += 1
                @simd for i in 1:mm; W[i, nw] = pz[i] * r; end
                t >= no_more_missing && @simd for i in 1:mm; K[i, ii] = pz[i] * r2; end
                lik[t, ii] = _mlog(f) + err * err * r2 + LOG2PI
                u = err * r2
                @simd for i in 1:mm; ac[i] += pz[i] * u; end
            elseif f < 0
                return NaN, vec(sum(lik; dims=2)), lik
            end
        end
        for j in 1:n4
            @simd for i in 1:m8; X[i, j] = P[i, j]; end
        end
        nw > 0 && _tmul!(X, W, W, ns, nw, ns, -1.0, true, true)
        _mirror!(X, ns)
        fill!(Y1, 0.0)
        _tmul!(Y1, Ts, X, mm, ns, ns, 1.0, false, false)
        constant ? copyto!(P, Q0) : symmetric!(P, view(QQ, :, :, t + 1))
        _tmul!(P, Y1, Ts, mm, ns, mm, 1.0, true, true)
        @simd for i in 1:ns; as[i] = ac[i]; end
        _tmulv!(ac, Ts, as, ns)
        if constant && t >= no_more_missing
            notsteady = false
            for j in 1:pp, i in 1:mm
                e = compared ? abs(K[i, j] - oldK[i, j]) : isnan(K[i, j]) ? -1.0 : Inf
                e > riccati_tol && (notsteady = true; break)
            end
            compared = true
            copyto!(oldK, K)
        end
        t += 1
    end
    if t <= smpl                                          # the covariance matrix has converged: W, K and F of one more update serve all periods
        nw = 0
        @inbounds for i in 1:pp
            fill!(pz, 0.0)
            for (c, x) in zip(zc[i], zx[i])
                for k in 1:mm; pz[k] += x * (k <= c ? P[k, c] : P[c, k]); end
            end
            for l in 1:nw
                s = 0.0
                for (c, x) in zip(zc[i], zx[i]); s += x * W[c, l]; end
                for k in 1:mm; pz[k] -= s * W[k, l]; end
            end
            f = Hdiag[i]
            for (c, x) in zip(zc[i], zx[i]); f += x * pz[c]; end
            Fc[i] = f
            f > kalman_tol || continue                    # univariate_kalman_filter_ss.m skips the observation (even for F < 0)
            nw += 1
            for k in 1:mm; W[k, nw] = pz[k] / sqrt(f); K[k, i] = pz[k] / f; end
        end
        logs = Float64[f > kalman_tol ? _mlog(f) : 0.0 for f in Fc]
        @inbounds for s in t:smpl
            for i in 1:pp
                Fc[i] > kalman_tol || continue
                err = Y[i, s]
                c_, x_ = zc[i], zx[i]
                for e in eachindex(c_); err -= x_[e] * ac[c_[e]]; end
                @simd for k in 1:mm; ac[k] += K[k, i] * err; end
                lik[s, i] = logs[i] + err * err / Fc[i] + LOG2PI
            end
            @simd for i in 1:ns; as[i] = ac[i]; end
            _tmulv!(ac, Ts, as, ns)
        end
    end
    lik .*= 0.5
    done(lik)
end

"""
    univariate_kalman_filter(Y, a, P, T, QQ, Hdiag, Z; kalman_tol, riccati_tol, presample, diffuse_periods, data_index, no_more_missing) -> (LIK, lik)

Univariate (sequential) Kalman filter (`univariate_kalman_filter.m`, `univariate_kalman_filter_ss.m`). `Z` is the
(observed, states) measurement matrix and `Hdiag` the vector of measurement-error variances (uncorrelated errors; correlated
errors are handled by the caller through an enlarged state vector, as Dynare). Observations whose forecast-error variance is
below `kalman_tol` are skipped. Returns minus the log likelihood (NaN if a variance is negative) and per-period values.
"""
function univariate_kalman_filter(Y::AbstractMatrix, a::AbstractVector, P::AbstractMatrix, T::AbstractMatrix,
                                  QQ::AbstractArray, Hdiag::AbstractVector, Z::AbstractMatrix; kalman_tol=1e-10,
                                  riccati_tol=1e-6, presample=0, diffuse_periods=0, data_index=nothing, no_more_missing=1)
    if !octave_exact()
        return _univariate_filter_work(Matrix{Float64}(Y), Vector{Float64}(a), Matrix{Float64}(P), Matrix{Float64}(T), QQ, Vector{Float64}(Hdiag), Matrix{Float64}(Z),
                                       Float64(kalman_tol), Float64(riccati_tol), presample > diffuse_periods ? presample - diffuse_periods : 0, data_index, Int(no_more_missing))
    end
    pp, smpl = size(Y)
    mm = size(T, 1)
    Tt = T'
    lik = zeros(smpl, pp)
    K = fill(NaN, mm, pp)
    oldK = nothing
    notsteady = true
    a = Vector{Float64}(a); P = Matrix{Float64}(P)
    t = 1
    oct = octave_exact()       # univariate_kalman_filter.m's products as Octave computes them (src/reflapack.jl)
    mm_(A, B) = oct ? omtimes(Matrix{Float64}(A), Matrix{Float64}(B)) : A * B
    mv_(A, x) = oct ? vec(omtimes(Matrix{Float64}(A), Vector{Float64}(x))) : A * x
    while notsteady && t <= smpl
        d = data_index === nothing ? (1:pp) : data_index[t]
        P = (P + P') / 2
        # univariate_kalman_filter.m stores K(:,i) and lik(s,i) by the position i in data_index{t}, not by the observable: in a period
        # with missing observations the terms sit in other columns, which sum(sum(lik)) adds in another order
        for (ii, di) in enumerate(d)
            Zi = @view Z[di, :]
            err = Y[di, t] - _odot(Zi, a)
            PZ = _gemv(P, Zi)
            Fi = _odot(Zi, PZ) + Hdiag[di]
            if Fi > kalman_tol
                Ki = PZ / Fi
                t >= no_more_missing && (K[:, ii] = Ki)
                lik[t, ii] = _mlog(Fi) + err * err / Fi + LOG2PI
                a = a + Ki * err
                P = P - PZ * Ki'
                P = (P + P') / 2
            elseif Fi < 0
                return NaN, vec(sum(lik; dims=2)), lik
            end
        end
        a = mv_(T, a)
        P = mm_(mm_(T, P), Tt) + _qq(QQ, t)
        if ndims(QQ) == 2 && t >= no_more_missing
            Kv = vec(K)
            if oldK === nothing
                notsteady = any(!isnan, Kv)
            else
                mx = -Inf
                for k in eachindex(Kv)
                    dk = abs(Kv[k] - oldK[k])
                    isnan(dk) || (mx = max(mx, dk))
                end
                notsteady = mx > riccati_tol
            end
            oldK = copy(Kv)
        end
        t += 1
    end
    if t <= smpl                                       # the covariance matrix has converged
        for s in t:smpl
            PP = P
            for i in 1:pp
                Zi = @view Z[i, :]
                err = Y[i, s] - _odot(Zi, a)
                PPZ = _gemv(PP, Zi)
                Fi = _odot(Zi, PPZ) + Hdiag[i]
                if Fi > kalman_tol
                    Ki = PPZ / Fi
                    a = a + Ki * err
                    PP = PP - PPZ * Ki'
                    lik[s, i] = _mlog(Fi) + err * err / Fi + LOG2PI
                end                                     # univariate_kalman_filter_ss.m: Fi <= kalman_tol (even < 0) skips the observation

            end
            a = mv_(T, a)
        end
    end
    lik .*= 0.5
    start = presample > diffuse_periods ? presample - diffuse_periods : 0
    # third value: the (period, observable) terms, whose column-major vector is dsge_likelihood.m's DLIK for the univariate filter
    _seqsum2(@view lik[start+1:end, :]), vec(sum(lik; dims=2)), lik
end

"""
    univariate_kalman_filter_d(Y, a, Pinf, Pstar, T, QQ, Hdiag, Z; kalman_tol, diffuse_kalman_tol, presample, data_index)

Diffuse stage of the univariate filter (`univariate_kalman_filter_d.m`); returns `(dLIK, dlik, a, Pstar)` like `kalman_filter_d`.
"""
function univariate_kalman_filter_d(Y::AbstractMatrix, a::AbstractVector, Pinf::AbstractMatrix, Pstar::AbstractMatrix,
                                    T::AbstractMatrix, QQ::AbstractArray, Hdiag::AbstractVector, Z::AbstractMatrix;
                                    kalman_tol=1e-10, diffuse_kalman_tol=1e-6, presample=0, data_index=nothing)
    pp, smpl = size(Y)
    (octave_exact() && !(QQ isa AbstractArray{<:Any,3})) &&
        return _univariate_kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, Hdiag, Z; kalman_tol=kalman_tol,
                                                  diffuse_kalman_tol=diffuse_kalman_tol, presample=presample, data_index=data_index)
    Tt = T'
    dlik = zeros(smpl)
    a = Vector{Float64}(a); Pinf = Matrix{Float64}(Pinf); Pstar = Matrix{Float64}(Pstar)
    rank_(M) = isempty(M) ? 0 : count(>(diffuse_kalman_tol), svdvals(M))
    new_rank = rank_(Pinf)
    t = 1
    s = 0
    while new_rank > 0 && t <= smpl
        s = t
        d = data_index === nothing ? (1:pp) : data_index[t]
        for di in d
            Zi = Z[di, :]
            err = Y[di, t] - dot(Zi, a)
            Fstar = dot(Zi, Pstar * Zi) + Hdiag[di]
            Finf = dot(Zi, Pinf * Zi)
            Kstar = Pstar * Zi
            if Finf > diffuse_kalman_tol && new_rank > 0
                Kinf = Pinf * Zi
                Kinf_Finf = Kinf / Finf
                a = a + Kinf_Finf * err
                Pstar = Pstar + (Kinf * Kinf_Finf') * (Fstar / Finf) - Kstar * Kinf_Finf' - Kinf_Finf * Kstar'
                Pinf = Pinf - Kinf * Kinf_Finf'
                dlik[t] += log(Finf) + LOG2PI
            elseif Fstar > kalman_tol
                dlik[t] += log(Fstar) + err * err / Fstar + LOG2PI
                a = a + Kstar * (err / Fstar)
                Pstar = Pstar - Kstar * Kstar' / Fstar
            elseif Fstar < 0 || Finf < 0
                return NaN, dlik[1:s], a, Pstar
            end
        end
        a = T * a
        Pstar = T * Pstar * Tt + _qq(QQ, t)
        Pinf = T * Pinf * Tt
        new_rank > 0 && (new_rank = rank_(Z * Pinf * Z'))
        t += 1
    end
    t > smpl && return NaN, dlik, a, Pstar
    dlik = 0.5 .* dlik[1:s]
    _seqsum(@view dlik[presample+1:end]), dlik, a, Pstar
end

# Octave mode: univariate_kalman_filter_d.m statement for statement (pydyn: Pstar's update associates as the m-file does, outer
# products of a column and a row are single multiplications; Z's rows select exactly; products of T by the reference BLAS; rank by
# dgesvd; glibc log; the per-period sums in observation order).
function _univariate_kalman_filter_d_octave(Y, a, Pinf, Pstar, T, QQ, Hdiag, Z; kalman_tol, diffuse_kalman_tol, presample, data_index)
    pp, smpl = size(Y)
    T = Matrix{Float64}(T); QQ = Matrix{Float64}(QQ); Z = Matrix{Float64}(Z)
    a = Vector{Float64}(a); Pinf = Matrix{Float64}(Pinf); Pstar = Matrix{Float64}(Pstar)
    mt(A, B; tb=false) = omtimes(Matrix{Float64}(A), Matrix{Float64}(B); tb=tb)
    l2pi = _mlog(2 * pi)
    dlik = zeros(smpl)
    newrank = _orank(Pinf, diffuse_kalman_tol)
    t = 1; s = 0
    while newrank > 0 && t <= smpl
        s = t
        d = data_index === nothing ? (1:pp) : data_index[t]
        for di in d
            Zi = Z[di, :]
            pe = Y[di, t] - _rddot(Zi, a)
            ZP = vec(omtimes(reshape(Zi, 1, :), Pstar))
            Fstar = _rddot(ZP, Zi) + Hdiag[di]
            Finf = _rddot(vec(omtimes(reshape(Zi, 1, :), Pinf)), Zi)
            Kstar = vec(omtimes(Pstar, Zi))
            if Finf > diffuse_kalman_tol && newrank > 0
                Kinf = vec(omtimes(Pinf, Zi))
                KF = Kinf ./ Finf
                a = a .+ KF .* pe
                row = KF .* (Fstar / Finf)
                Pstar = ((Pstar .+ Kinf .* row') .- Kstar .* KF') .- KF .* Kstar'
                Pinf = Pinf .- Kinf .* KF'
                dlik[s] += _mlog(Finf) + l2pi
            elseif Fstar > kalman_tol
                dlik[s] += _mlog(Fstar) + (pe * pe / Fstar) + l2pi
                a = a .+ Kstar .* (pe / Fstar)
                Pstar = Pstar .- Kstar .* (Kstar ./ Fstar)'
            elseif Fstar < 0 || Finf < 0
                return NaN, dlik[1:s], a, Pstar
            end
        end
        a = vec(omtimes(T, a))
        Pstar = mt(mt(T, Pstar), T; tb=true) .+ QQ
        Pinf = mt(mt(T, Pinf), T; tb=true)
        newrank > 0 && (newrank = _orank(mt(mt(Z, Pinf), Z; tb=true), diffuse_kalman_tol))
        t += 1
    end
    t > smpl && return NaN, dlik, a, Pstar
    dlik = 0.5 .* dlik[1:s]
    _seqsum(@view dlik[presample+1:end]), dlik, a, Pstar
end
