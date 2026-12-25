# The closed skew normal distribution, as Dynare 7.2 uses it for skewed shocks.
#
# `CSN(mu, Sigma, Gamma, nu, Delta)` of dimension p with q skewness dimensions is the law of `W | Z >= 0` with (W, Z) normal, mean (mu, -nu) and
# covariance [Sigma, Sigma Gamma'; Gamma Sigma, Delta + Gamma Sigma Gamma'].
#
# Ported from pydyn (pydyn/skew_normal.py and pydyn/_ckernels/csn.c), which follows Dynare 7.2's matlab/distributions/closed_skew_normal/*.m and
# matlab/distributions/gaussian/*.m (Copyright (C) 2015 Dietmar Bauer, 2022-2025 Gaygysyz Guljanov, Willi Mutschler, Mark Trede, 2025-2026 Dynare
# Team) and mvncdf.m, bvncdf.m, mvtcdfqmc.m of the Octave package statistics 1.6.3 (Copyright (C) 2008 Arno Onken, 2022-2023 Andreas Bertsatos),
# all GPL-3.0-or-later. See docs/SKEWED_SHOCKS.md.
#
# In Octave mode every operation is made as Octave makes it; otherwise Julia's products and factorisations do the same steps.

"An `error()` of the m-files of the closed skew normal distribution (or of a function they call)."
struct CSNError <: Exception
    msg::String
end
Base.showerror(io::IO, e::CSNError) = print(io, e.msg)

"The parameters of a closed skew normal distribution (`M_.csn`)."
struct CSN
    mu::Vector{Float64}
    Sigma::Matrix{Float64}
    Gamma::Matrix{Float64}
    nu::Vector{Float64}
    Delta::Matrix{Float64}
end
Base.:(==)(a::CSN, b::CSN) = all(f -> getfield(a, f) == getfield(b, f), fieldnames(CSN))

const CSN_MENDELL, CSN_MVNCDF = "gaussian_log_mvncdf_mendell_elston", "mvncdf"
"The largest skewness coefficient (in absolute value) of a skew normal variable."
const SKEW_BOUND = abs((sqrt(2) * (pi - 4)) / (pi - 2)^(3 / 2))

# ------------------------------------------------------------------------------------------------- matrix operations: Octave's or Julia's
"`A * B * C ...` from the left."
_csn_mul(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64}) = octave_exact() ? omtimes(A, B) : Matrix{Float64}(A * B)
_csn_mul(A, B, C, D...) = _csn_mul(_csn_mul(A, B), C, D...)
_csn_t(A::AbstractMatrix{Float64}) = Matrix{Float64}(permutedims(A))
_csn_mulv(A::AbstractMatrix{Float64}, x::AbstractVector{Float64}) = octave_exact() ? Vector{Float64}(vec(omtimes(A, x))) : Matrix{Float64}(A) * x
_csn_rdiv(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64}) = octave_exact() ? omrdivide(A, B) : Matrix{Float64}(A / B)
_csn_inv(A::AbstractMatrix{Float64}) = length(A) == 1 ? fill(1.0 / A[1], 1, 1) : octave_exact() ? oinv(A) : inv(Matrix{Float64}(A))
_csn_sym(A::AbstractMatrix{Float64}) = 0.5 * (A + permutedims(A))
function _csn_rcond(A::AbstractMatrix{Float64})
    all(isfinite, A) || return NaN
    octave_exact() ? orcond(A) : _rcond(Matrix{Float64}(A))
end
function _csn_chol_lower(A::AbstractMatrix{Float64})
    if octave_exact()
        L, info = _rpotrf(A, 'L')
        info == 0 || throw(CSNError("chol: input matrix must be positive definite"))
        return tril(L)
    end
    F = cholesky(Hermitian(Matrix{Float64}(A)); check=false)
    issuccess(F) || throw(CSNError("chol: input matrix must be positive definite"))
    Matrix{Float64}(F.L)
end
function _csn_ispd(A::AbstractMatrix{Float64})
    all(isfinite, A) || return false
    octave_exact() ? _rpotrf(Matrix(UpperTriangular(A)), 'U')[2] == 0 : isposdef(Hermitian(Matrix{Float64}(A)))
end

"""
    opinv(A)

Octave's `pinv(A)` (Matrix::pseudo_inverse): the economy SVD, singular values below `max(size(A)) * s[1] * eps` dropped, and `V * inv(D) * U'`. Outside
Octave mode the same steps with Julia's SVD.
"""
function opinv(A::AbstractMatrix{Float64})
    m, n = size(A)
    isempty(A) && return zeros(n, m)
    all(isfinite, A) || throw(CSNError("svd: cannot take SVD of matrix containing Inf or NaN values"))
    U, s, Vt = octave_exact() ? osvd_econ(A) : (F = svd(Matrix{Float64}(A)); (F.U, F.S, Matrix{Float64}(F.Vt)))
    tol = max(m, n) * s[1] * eps()
    tol == 0 && (tol = floatmin())
    r = length(s)
    while r > 0 && s[r] < tol; r -= 1; end
    r == 0 && return zeros(n, m)
    VD = Matrix{Float64}(undef, n, r)
    for k in 1:r
        d = 1.0 / s[k]
        for i in 1:n; VD[i, k] = Vt[k, i] * d; end
    end
    octave_exact() ? _rdgemm('N', 'T', VD, U[:, 1:r]) : VD * U[:, 1:r]'
end

function _csn_blkdiag(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    m, n = size(A)
    out = zeros(m + size(B, 1), n + size(B, 2))
    out[1:m, 1:n] = A
    out[m+1:end, n+1:end] = B
    out
end

# ------------------------------------------------------------------------------------------------- specification of the shocks
"""
    csn_update_specification(Var, Skew) -> CSN

Independent skew normal shocks with the (diagonal) covariance matrix `Var` and the skewness coefficients of `Skew` (rows `i, j, k, value`); the
location is such that their mean is zero (csn_update_specification.m).
"""
function csn_update_specification(Var::AbstractMatrix{Float64}, Skew::AbstractMatrix{Float64})
    n = size(Var, 1)
    out = CSN(zeros(n), Matrix{Float64}(Var), zeros(n, n), zeros(n), Matrix{Float64}(I, n, n))
    size(Skew, 1) == 0 && return out
    any(Var[i, j] != 0 for i in 1:n, j in 1:n if i != j) &&
        throw(CSNError("csn_update_specification: Skewness is currently only supported for independent skew normally distributed shocks, i.e. they cannot be " *
                       "correlated. Remove the corr parameters."))
    any(Skew[r, 1] != Skew[r, 2] || Skew[r, 2] != Skew[r, 3] for r in axes(Skew, 1)) &&
        throw(CSNError("csn_update_specification: Skewness is currently only supported for independent skew normally distributed shocks, i.e. there cannot be " *
                       "co-skewness between shocks."))
    p = Float64(pi)
    for r in axes(Skew, 1)
        j, value = Int(Skew[r, 1]), Skew[r, 4]
        abs(value) > eps() || continue
        a = _gpow(abs(value), 2 / 3)
        delta = sqrt(p / 2 * a / (a + _gpow((4 - p) / 2, 2 / 3)))
        d2 = 1 - _gpow(delta, 2.0)
        d2 < 0 && throw(CSNError("the skewness coefficient $value is beyond the bound of a skew normal distribution (+-$(round(SKEW_BOUND; digits=6)))"))      # Octave goes on with complex numbers
        alpha = sign(value) * delta / sqrt(d2)
        omega = sqrt(Var[j, j] / (1 - 2 / p * _gpow(delta, 2.0)))
        out.Sigma[j, j] = _gpow(omega, 2.0)
        out.Gamma[j, j] = alpha / omega
        out.mu[j] = -omega * alpha / sqrt(1 + _gpow(alpha, 2.0)) * sqrt(2 / p)
    end
    out
end

"""
`M_.Skew_e` with the coefficient of the shocks `triple` (one-based, any order) set to `value`: the old row goes and the new one is appended;
a zero leaves no row unless `keep_zero`.
"""
function with_skewness(table::AbstractMatrix{Float64}, triple, value::Real; keep_zero::Bool=false)
    t = sort!(Float64[x for x in triple])
    keep = [!(table[r, 1] == t[1] && table[r, 2] == t[2] && table[r, 3] == t[3]) for r in axes(table, 1)]
    out = Matrix{Float64}(table[keep, :])
    (value != 0 || keep_zero) ? vcat(out, Float64[t[1] t[2] t[3] value]) : out
end

# ------------------------------------------------------------------------------------------------- normal distribution functions
const _SQRT2, _SQRT2PI = sqrt(2.0), sqrt(2 * Float64(pi))
_csn_log(x::Float64) = x > 0 ? _glog(x) : x == 0 ? -Inf : NaN
"`normpdf(x, 0, sigma)` of the statistics package."
_csn_normpdf(x::Float64, s::Float64) = 0 < s < Inf ? _gpow(2 * Float64(pi), -1 / 2) * _gexp(-_gpow(x / s, 2.0) / 2) / s : NaN

const _ME_STOP = "erfc: not defined for complex matrix"        # Octave's error where a variance is negative

"""
One value of gaussian_log_mvncdf_mendell_elston.m: `Z` (n) and the lower triangle of the correlation matrix `R` are overwritten; `w` holds 2 n numbers.
Returns `(value, stopped)`, `stopped` where Octave's `erfc` meets a complex number. The operations and their order are Octave's.
"""
function _mendell_elston!(Z::Vector{Float64}, R::Matrix{Float64}, n::Int, cut1::Float64, cut2::Float64, w::Vector{Float64})
    r2, r2pi = _SQRT2, _SQRT2PI
    @inbounds begin
        for i in 1:n
            Z[i] > cut1 && (Z[i] = cut1)
            Z[i] < -cut1 && (Z[i] = -cut1)
        end
        z = Z[1]
        cdf, pdf = _gerfc(-z / r2) / 2, _gexp(-_gpow(z, 2.0) / 2) / r2pi
        L = _csn_log(cdf)
        for k in 1:n-1
            a = pdf / cdf
            az = a + z
            neg = false
            @simd for i in k:n; w[i] = R[i, k]; end
            for i in k+1:n
                d = R[i, i] - (w[i] * w[i]) * az * a
                neg |= d < 0
                w[n+i] = sqrt(abs(d))
            end
            neg && return NaN, true
            for i in k+1:n
                x = (Z[i] + a * w[i]) / w[n+i]
                Z[i] = x > cut2 ? cut2 : x < -cut2 ? -cut2 : x
            end
            for j in k+1:n
                rj, sj = w[j], w[n+j]
                @simd ivdep for i in j:n; R[i, j] = (R[i, j] - (w[i] * rj) * az * a) / (w[n+i] * sj); end
            end
            z = Z[k+1]
            cdf, pdf = _gerfc(-z / r2) / 2, _gexp(-_gpow(z, 2.0) / 2) / r2pi
            L += _csn_log(cdf)
        end
        return L, false
    end
end

# u[i] -= sum over l of c[l] * S[i, col[l]] for the vectors of 8 rows from the one that holds row i0 up to M
@inline function _me_column!(S::Matrix{Float64}, k::Int, i0::Int, M::Int, col::Vector{Int}, c::Vector{Float64}, nc::Int)
    ld = 8 * size(S, 1)
    GC.@preserve S col c begin
        s = pointer(S)
        u = s + (k - 1) * ld
        i = (i0 - 1) & ~7
        while i + 32 <= M
            x1, x2, x3, x4 = _vload(u, i), _vload(u, i + 8), _vload(u, i + 16), _vload(u, i + 24)
            for l in 1:nc
                a = s + (unsafe_load(pointer(col), l) - 1) * ld
                t = _vset(-unsafe_load(pointer(c), l))
                x1 = _vfma(_vload(a, i), t, x1); x2 = _vfma(_vload(a, i + 8), t, x2); x3 = _vfma(_vload(a, i + 16), t, x3); x4 = _vfma(_vload(a, i + 24), t, x4)
            end
            _vstore(u, i, x1); _vstore(u, i + 8, x2); _vstore(u, i + 16, x3); _vstore(u, i + 24, x4)
            i += 32
        end
        while i + 16 <= M
            x1, x2 = _vload(u, i), _vload(u, i + 8)
            for l in 1:nc
                a = s + (unsafe_load(pointer(col), l) - 1) * ld
                t = _vset(-unsafe_load(pointer(c), l))
                x1 = _vfma(_vload(a, i), t, x1); x2 = _vfma(_vload(a, i + 8), t, x2)
            end
            _vstore(u, i, x1); _vstore(u, i + 8, x2)
            i += 16
        end
        if i < M
            x1 = _vload(u, i)
            for l in 1:nc
                a = s + (unsafe_load(pointer(col), l) - 1) * ld
                x1 = _vfma(_vload(a, i), _vset(-unsafe_load(pointer(c), l)), x1)
            end
            _vstore(u, i, x1)
        end
    end
end

"""
The same approximation for `log P(N(0, S) <= z)` with a covariance matrix `S` that need not be scaled to correlations (default mode): the conditional
covariances stay unscaled and are formed one column at a time when the column is needed, as in a left-looking factorisation, so nothing is divided
element by element; the last digits differ. A step whose density is below 1e-100 changes nothing in double precision and is left out. `S` is a
padded matrix (tiles.jl) whose lower triangle counts; `S` and `z` are overwritten; `w` holds 3 n numbers, `col` n.
"""
function _mendell_elston_unscaled!(z::Vector{Float64}, S::Matrix{Float64}, n::Int, cut1::Float64, cut2::Float64, w::Vector{Float64}, col::Vector{Int}, c::Vector{Float64})
    M = _pad8(n)
    (size(S, 1) >= M && size(S, 2) >= n && length(z) >= n && length(w) >= 2n && length(col) >= n && length(c) >= n) || throw(DimensionMismatch("_mendell_elston_unscaled!"))
    L, nc = 0.0, 0
    @inbounds begin
        for i in 1:n
            d = S[i, i]
            d < 0 && return NaN, true
            w[i] = d
            top = cut1 * sqrt(d)
            z[i] > top && (z[i] = top)
            z[i] < -top && (z[i] = -top)
        end
        for k in 1:n
            s = sqrt(w[k])
            x = z[k] / s
            cdf = _gerfc(-x / _SQRT2) / 2
            L += _csn_log(cdf)
            k == n && break
            pdf = _gexp(-x * x / 2) / _SQRT2PI
            pdf < 1e-100 && continue
            for l in 1:nc; c[l] = w[n+l] * S[k, col[l]]; end
            nc > 0 && _me_column!(S, k, k + 1, M, col, c, nc)
            a = pdf / cdf
            g = (a + x) * a / w[k]
            nc += 1
            w[n+nc] = g
            col[nc] = k
            b = a / s
            neg = false
            @simd for i in k+1:n
                u = S[i, k]
                z[i] = muladd(b, u, z[i])
                w[i] = muladd(-g * u, u, w[i])
            end
            @simd for i in k+1:n; neg |= w[i] < 0; end
            neg && return NaN, true
            c2, far = cut2 * cut2, false
            @simd for i in k+1:n; far |= z[i] * z[i] > c2 * w[i]; end
            if far
                for i in k+1:n
                    top = cut2 * sqrt(w[i])
                    z[i] > top && (z[i] = top)
                    z[i] < -top && (z[i] = -top)
                end
            end
        end
    end
    L, false
end

"""
    csn_log_mvncdf_mendell_elston(Z, R, cutoff=(6.0, 38.0))

gaussian_log_mvncdf_mendell_elston.m: the logarithm of the distribution function of a normal vector with mean zero and correlation matrix `R` at `Z`,
by the approximation of Mendell and Elston (1974).
"""
function csn_log_mvncdf_mendell_elston(Z::AbstractVector{Float64}, R::AbstractMatrix{Float64}, cutoff=(6.0, 38.0))
    n = length(Z)
    n == 0 && return 0.0
    size(R) == (n, n) || throw(CSNError("operator +: nonconformant arguments (op1 is $(n)x1, op2 is $(size(R, 1))x1)"))
    if n > 1 && !issymmetric(R)                                  # the step of the m-file takes the first column and the first row
        return _mendell_elston_general(Vector{Float64}(Z), Matrix{Float64}(R), Float64(cutoff[1]), Float64(cutoff[2]))
    end
    v, stop = octave_exact() ? _mendell_elston!(Vector{Float64}(Z), Matrix{Float64}(R), n, Float64(cutoff[1]), Float64(cutoff[2]), zeros(2n)) :
              _mendell_elston_unscaled!(Vector{Float64}(Z), _padded(R), n, Float64(cutoff[1]), Float64(cutoff[2]), zeros(3n), zeros(Int, n), zeros(n))
    stop && throw(CSNError(_ME_STOP))
    v
end
function _mendell_elston_general(Z::Vector{Float64}, R::Matrix{Float64}, cut1::Float64, cut2::Float64)
    Z = clamp.(Z, -cut1, cut1)
    z = Z[1]
    cdf, pdf = _gerfc(-z / _SQRT2) / 2, _gexp(-_gpow(z, 2.0) / 2) / _SQRT2PI
    out = _csn_log(cdf)
    for _ in 1:length(Z)-1
        a = pdf / cdf
        tZ = Z .+ a .* R[:, 1]
        tR = R .- (R[:, 1] .* R[1:1, :]) .* (a + z) .* a
        d = diag(tR)
        any(<(0), d[2:end]) && throw(CSNError(_ME_STOP))
        s = sqrt.(abs.(d))
        Z = clamp.((tZ./s)[2:end], -cut2, cut2)
        R = (tR./(s .* s'))[2:end, 2:end]
        z = Z[1]
        cdf, pdf = _gerfc(-z / _SQRT2) / 2, _gexp(-_gpow(z, 2.0) / 2) / _SQRT2PI
        out += _csn_log(cdf)
    end
    out
end

"`log(P(N(0, cov) <= x))` by the approximation, after the scaling to a correlation matrix: `D = diag(1./sqrt(diag(cov)))`, `(D*x, 0.5*(D*cov*D + (D*cov*D)'))`."
function _csn_log_cdf(cov::AbstractMatrix{Float64}, x::AbstractVector{Float64})
    n = length(x)
    n == 0 && return 0.0
    any(i -> cov[i, i] < 0, 1:n) && throw(CSNError(_ME_STOP))
    if !octave_exact()
        v, stop = _mendell_elston_unscaled!(Vector{Float64}(x), _padded(_csn_sym(cov)), n, 6.0, 38.0, zeros(3n), zeros(Int, n), zeros(n))
        stop && throw(CSNError(_ME_STOP))
        return v
    end
    s = Float64[1.0 / sqrt(cov[i, i]) for i in 1:n]
    C = Float64[(s[i] * cov[i, j]) * s[j] for i in 1:n, j in 1:n]
    v, stop = _mendell_elston!(s .* x, _csn_sym(C), n, 6.0, 38.0, zeros(2n))
    stop && throw(CSNError(_ME_STOP))
    v
end

# ---- bvncdf of the statistics package (Drezner and Wesolowsky, Genz)
const _BVN_GL = (([0.1713244923791705, 0.3607615730481384, 0.4679139345726904], [0.9324695142031522, 0.6612093864662647, 0.2386191860831970]),
    ([0.04717533638651177, 0.1069393259953183, 0.1600783285433464, 0.2031674267230659, 0.2334925365383547, 0.2491470458134029],
     [0.9815606342467191, 0.9041172563704750, 0.7699026741943050, 0.5873179542866171, 0.3678314989981802, 0.1252334085114692]),
    ([0.01761400713915212, 0.04060142980038694, 0.06267204833410906, 0.08327674157670475, 0.1019301198172404, 0.1181945319615184,
      0.1316886384491766, 0.1420961093183821, 0.1491729864726037, 0.1527533871307259],
     [0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188, 0.7463319064601508, 0.6360536807265150,
      0.5108670019508271, 0.3737060887154196, 0.2277858511416451, 0.07652652113349733]))

"calculate_bvncdf of bvncdf.m for one point: P(X1 > dh, X2 > dk)."
function _bvn_upper(dh::Float64, dk::Float64, r::Float64)
    w, x = _BVN_GL[abs(r) < 0.3 ? 1 : abs(r) < 0.75 ? 2 : 3]
    p = Float64(pi)
    hk = dh * dk
    ph, pk = 0.5 * _gerfc(dh / _SQRT2), 0.5 * _gerfc(dk / _SQRT2)
    if abs(r) < 0.925
        hs = (dh * dh + dk * dk) / 2
        asr = _gasin(r)
        s = 0.0
        for i in eachindex(w)
            s1, s2 = _gsin(asr * (1 - x[i]) / 2), _gsin(asr * (1 + x[i]) / 2)
            s += w[i] * _gexp((s1 * hk - hs) / (1 - s1 * s1)) + w[i] * _gexp((s2 * hk - hs) / (1 - s2 * s2))
        end
        return max(0.0, min(1.0, s * asr / (4 * p) + ph * pk))
    end
    bvn = 0.0
    r < 0 && (dk = -dk; hk = -hk)
    if abs(r) < 1
        as = (1 - r) * (1 + r)
        a = sqrt(as)
        bs = _gpow(dh - dk, 2.0)
        c, d = (4 - hk) / 8, (12 - hk) / 16
        asr = -(bs / as + hk) / 2
        asr > -100 && (bvn = a * _gexp(asr) * (1 - (c * (bs - as)) * (1 - d * bs / 5) / 3 + (c * d) * _gpow(as, 2.0) / 5))
        b = sqrt(bs)
        if hk > -100
            sp = sqrt(2 * p) * (0.5 * _gerfc((b / a) / _SQRT2))
            bvn -= (_gexp(-hk / 2) * sp) * b * (1 - c * bs * (1 - d * bs / 5) / 3)
        end
        a = a / 2
        for i in (-1, 1)
            s = 0.0
            for l in eachindex(w)
                q = a + a * i * x[l]
                xs = q * q
                rs = sqrt(1 - xs)
                asr1 = -(bs / xs + hk) / 2
                on = asr1 > -100 ? 1.0 : 0.0
                sp1 = 1 + c * xs * (1 + d * xs)
                ep1 = _gexp(-hk * (1 - rs) / (2 * (1 + rs))) / rs
                s += a * w[l] * _gexp(asr1 * on) * (ep1 * on - sp1 * on)
            end
            bvn += s
        end
        bvn = -bvn / (2 * p)
    end
    if r > 0
        bvn += 0.5 * _gerfc(max(dh, dk) / _SQRT2)
    elseif r < 0
        bvn = -bvn + max(0.0, 0.5 * _gerfc(dh / _SQRT2) - 0.5 * _gerfc(dk / _SQRT2))
    end
    max(0.0, min(1.0, bvn))
end

"`bvncdf(x, mu, sigma)` of the statistics package at one point."
function csn_bvncdf(x, mu, S::AbstractMatrix{Float64})
    _csn_ispd(S) || throw(CSNError("bvncdf: the covariance matrix is not positive definite and/or symmetric."))
    s1, s2 = S[1, 1], S[2, 2]
    dh, dk = (x[1] - mu[1]) / sqrt(s1), (x[2] - mu[2]) / sqrt(s2)
    r = S[1, 2] / sqrt(s1 * s2)
    (isnan(dh) || isnan(dk)) && return NaN
    (dh == -Inf || dk == -Inf) && return 0.0
    isinf(dh) && isinf(dk) && return 1.0
    isinf(dk) && return 0.5 * _gerfc(-dh / _SQRT2)
    isinf(dh) && throw(CSNError("=: nonconformant arguments (op1 is 1x1, op2 is 0x0)"))       # the package writes dh(dk == Inf) here, which is empty
    _bvn_upper(-dh, -dk, r)
end

# ---- the trivariate case by adaptive quadrature: tvncdf of mvncdf.m and quadgk('AbsTol', tol, 'RelTol', 0) of Octave 8.4 between finite limits
const _GK_ABSC = [-0.9914553711208126, -0.9491079123427585, -0.8648644233597691, -0.7415311855993944, -0.5860872354676911, -0.4058451513773972,
    -0.2077849550078985, 0.0, 0.2077849550078985, 0.4058451513773972, 0.5860872354676911, 0.7415311855993944, 0.8648644233597691, 0.9491079123427585, 0.9914553711208126]
const _GK_W15 = [0.2293532201052922e-01, 0.6309209262997855e-01, 0.1047900103222502, 0.1406532597155259, 0.1690047266392679, 0.1903505780647854,
    0.2044329400752989, 0.2094821410847278, 0.2044329400752989, 0.1903505780647854, 0.1690047266392679, 0.1406532597155259, 0.1047900103222502,
    0.6309209262997855e-01, 0.2293532201052922e-01]
const _GK_W7 = [0.1294849661688697, 0.2797053914892767, 0.3818300505051889, 0.4179591836734694, 0.3818300505051889, 0.2797053914892767, 0.1294849661688697]

function _csn_quadgk(f, a::Float64, b::Float64, abstol::Float64; maxint::Int=650)
    sg = 1.0
    b < a && ((a, b, sg) = (b, a, -1.0))
    k4 = (b - a) / 4
    g(t) = (c = 3 - t * t; f(k4 * t * c + (b + a) / 2) * 3 * (b - a) / 4 * (1 - t * t))
    function rule(lo, hi)
        half, centre = (hi - lo) / 2, (lo + hi) / 2
        q = 0.0; q7 = 0.0
        for i in 1:15
            y = g(half * _GK_ABSC[i] + centre)
            q += y * _GK_W15[i]
            iseven(i) && (q7 += y * _GK_W7[i>>1])
        end
        q *= half
        q, abs(q7 * half - q)
    end
    grid = Float64[i <= 5 ? -1 + i * (2 / 10) : 1 - (10 - i) * (2 / 10) for i in 0:10]
    lo, hi = grid[1:end-1], grid[2:end]
    r = rule.(lo, hi)
    qs, es = first.(r), last.(r)
    q0, e0, q, err, first_ = _ssum(qs), _ssum(es), 0.0, 0.0, true
    while true
        (!all(isfinite, qs) || e0 <= abstol) && return sg * q0
        ok = abs.(es) .< abstol .* abs.(hi .- lo) ./ 2
        first_ || (q0 = q + _ssum(qs); e0 = err + _ssum(es))
        first_ = false
        q += _ssum(qs[ok])
        err += _ssum(es[ok])
        lo, hi = lo[.!ok], hi[.!ok]
        isempty(lo) && return sg * q
        mid = (lo .+ hi) ./ 2
        lo, hi = vcat(lo, mid), vcat(mid, hi)
        length(lo) > maxint && return sg * (q + _ssum(qs))
        r = rule.(lo, hi)
        qs, es = first.(r), last.(r)
    end
end

function _csn_tvncdf(x::NTuple{3,Float64}, rho::NTuple{3,Float64}, tol::Float64)
    k = argmax(abs.(rho))
    if k == 1
        r21, r31, r32 = rho[3], rho[2], rho[1]
        x = (x[3], x[2], x[1])
    elseif k == 2
        r21, r31, r32 = rho[1], rho[3], rho[2]
        x = (x[2], x[1], x[3])
    else
        r21, r31, r32 = rho
    end
    phi = 0.5 * _gerfc(-x[1] / _SQRT2)
    p1 = phi * csn_bvncdf((x[2], x[3]), (0.0, 0.0), [1.0 r32; r32 1.0])
    b1 = x[1]
    function part(rj, rk, bj, bk)
        (abs(rj) > 0 && isfinite(b1) && isfinite(bj) && !isnan(bk)) || return 0.0
        f(th) = begin
            s = _gsin(th)
            c = _gcos(th)
            c2 = c * c
            u = b1 * s - bj
            ex = (u * u / c2 + b1 * b1) / 2
            sp = s * rk / rj
            num = bk * c2 - b1 * (sp - r32 * s) - bj * (r32 - s * sp)
            den = sqrt(max(0.0, c2 * (c2 - sp * sp - r32 * (r32 - 2 * s * sp))))
            _gexp(-ex) * (0.5 * _gerfc(-(num / den) / _SQRT2))
        end
        _csn_quadgk(f, 0.0, _gasin(rj), tol / 3)
    end
    p1 + (part(r21, r31, x[2], x[3]) + part(r31, r21, x[3], x[2])) / (2 * Float64(pi))
end

# ---- four and more dimensions: mvtcdfqmc of the statistics package (Genz and Bretz)
const _QMC_LATTICE = (173, 263, 397, 593, 907, 1361, 2053, 3079, 4621, 6947, 10427, 15641, 23473, 35221, 52837, 79259, 118891, 178349, 267523,
    401287, 601942, 902933, 1354471, 2031713)

function _csn_qmc_integrand(w::Matrix{Float64}, B::Vector{Float64}, C::Matrix{Float64}, flip::Bool)
    P, m = size(w, 1), length(B)
    start = 0.5 * _gerfc(-B[1] / _SQRT2)
    total = 0.0
    y = zeros(m)
    @inbounds for p in 1:P
        rB = start
        T = rB
        for i in 2:m
            u = flip ? 1 - w[p, i-1] : w[p, i-1]
            z = min(max(0.0 + rB * u, eps() / 2), 1 - eps() / 2)
            y[i-1] = -_SQRT2 * _o_erfcinv(2 * z)
            s = 0.0
            for j in 1:i-1
                C[j, i] != 0 && (s = s + C[j, i] * y[j])
            end
            rB = 0.5 * _gerfc(-(B[i] - s) / _SQRT2)
            T = T * rB
        end
        total += T
    end
    total / P
end

"`mvtcdfqmc(-Inf, B, Rho, Inf, tol)`: randomised quasi-Monte Carlo with a Niederreiter lattice; draws 25 rows of uniforms from `rng` at each step."
function _csn_mvtcdfqmc(B::Vector{Float64}, Rho::Matrix{Float64}, tol::Float64, rng::AbstractRNG; max_evals::Float64=1e7)
    any(isnan, B) && return NaN
    keep = findall(!=(Inf), B)
    any(==(-Inf), B) && return 0.0
    isempty(keep) && return 1.0
    B, Rho = B[keep], Rho[keep, keep]
    m = length(B)
    C = _csn_t(_csn_chol_lower(Rho))
    if octave_exact()
        U, info = _rpotrf(Matrix(UpperTriangular(Rho)), 'U')
        info == 0 || throw(CSNError("chol: input matrix must be positive definite"))
        C = Matrix(UpperTriangular(U))
    end
    c = diag(C)
    B, C = B ./ c, C ./ c'
    dims = m - 1
    gen = Float64[_gpow(2.0, i / (dims + 1)) for i in 1:dims]
    p, sigsq, evals = 0.0, Inf, 0
    est, shift = zeros(25), zeros(1, dims)
    for P in _QMC_LATTICE
        evals + 50 * P > max_evals && break
        w = Matrix{Float64}(undef, P, dims)
        for rep in 1:25
            rand!(rng, shift)
            @inbounds for j in 1:dims, i in 1:P
                u = i * gen[j] + shift[1, j]
                w[i, j] = abs(2 * (u - floor(u)) - 1)
            end
            est[rep] = (_csn_qmc_integrand(w, B, C, false) + _csn_qmc_integrand(w, B, C, true)) / 2
        end
        evals += 50 * P
        mu = _ssum(est) / 25
        s2 = 0.0
        for e in est; s2 += (e - mu) * (e - mu); end
        s2 = s2 / 24 / 25
        p = p + (mu - p) / (1 + s2 / sigsq)
        sigsq = s2 / (1 + s2 / sigsq)
        3.5 * sqrt(sigsq) < tol && break
    end
    p
end

"""
    csn_mvncdf(x, mu, S; rng=nothing, replicate=false)

`mvncdf(x, mu, S)` of the statistics package for one point given as a ROW vector (the package takes a column for a sample of univariate points: the
call of the skewed Kalman filter, `skew-mvncdf-columns`). `replicate`: with the package's wrong scaling for three and more dimensions
(`skew-mvncdf-scaling`).
"""
function csn_mvncdf(x::AbstractVector{Float64}, mu::AbstractVector{Float64}, S::AbstractMatrix{Float64}; rng=nothing, replicate::Bool=false)
    d = length(x)
    d == 0 && return 1.0                                      # isempty(sigma): the product over no dimension
    size(S) == (d, d) || throw(CSNError("mvncdf: covariance matrix SIGMA does not match dimensions in data."))
    (d > 1 ? _csn_ispd(S) : S[1, 1] > 0) || throw(CSNError("mvncdf: covariance matrix SIGMA must be positive semi-definite."))
    s = Float64[sqrt(S[i, i]) for i in 1:d]
    z = (x .- mu) ./ s
    p = if d == 1
        0.5 * _gerfc(-z[1] / _SQRT2) - 0.0
    elseif d == 2
        csn_bvncdf(x, mu, S)
    elseif d >= 26
        throw(CSNError("mvncdf: too many dimensions in data (limit = 25 columns)."))
    else
        # Rho = sigma ./ (s * s') with the ROW s: the scalar sum of the variances
        Rho = dynare_bug("skew-mvncdf-scaling", replicate) ? Matrix{Float64}(S ./ _ssum(s .* s)) : Matrix{Float64}(S ./ (s .* s'))
        if d == 3
            _csn_tvncdf((z[1], z[2], z[3]), (Rho[2, 1], Rho[3, 1], Rho[3, 2]), 1e-8)
        else
            rng === nothing && throw(CSNError("mvncdf: four and more dimensions need a random stream"))
            _csn_mvtcdfqmc(z, Rho, 1e-4, rng)
        end
    end
    p < 0 ? 0.0 : p > 1 ? 1.0 : p
end

# ------------------------------------------------------------------------------------------------- closed skew normal distribution
"""
    csn_prune_distribution(Sigma, Gamma, nu, Delta, tol; zero=nothing) -> (Sigma, Gamma, nu, Delta)

csn_prune_distribution.m: drops the skewness dimensions whose correlations with the normal ones are all below `tol`. `zero` (not in Dynare): a mask of
the normal variables whose variance is zero but for rounding, so that their correlations mean nothing.
"""
function csn_prune_distribution(Sigma::Matrix{Float64}, Gamma::Matrix{Float64}, nu::Vector{Float64}, Delta::Matrix{Float64}, tol::Real; zero=nothing)
    q, p = size(Gamma)
    q == 0 && return Sigma, Gamma, nu, Delta
    GS = _csn_mul(Gamma, Sigma)
    SG = _csn_mul(Sigma, _csn_t(Gamma))
    GSG = _csn_mul(GS, _csn_t(Gamma))
    sx = Float64[1.0 / sqrt(abs(Sigma[j, j])) for j in 1:p]
    keep = trues(q)
    for i in 1:q
        d = 1.0 / sqrt(abs(Delta[i, i] + GSG[i, i]))
        top = NaN
        for j in 1:p
            v = zero !== nothing && zero[j] ? 0.0 : abs((d * (0.5 * (GS[i, j] + SG[j, i]))) * sx[j])
            (isnan(top) || v > top) && !isnan(v) && (top = v)
        end
        p > 0 && top < tol && (keep[i] = false)
    end
    all(keep) && return Sigma, Gamma, nu, Delta
    Sigma, Gamma[keep, :], nu[keep], Delta[keep, keep]
end

"The distribution function of `N(m, cov)` at `x` by the function named `f`."
function _csn_probability(x::Vector{Float64}, cov::AbstractMatrix{Float64}, f::AbstractString, rng, m::Vector{Float64}, replicate::Bool)
    f == CSN_MENDELL && return _gexp(_csn_log_cdf(cov, x .- m))
    f == CSN_MVNCDF && return csn_mvncdf(x, m, cov; rng=rng, replicate=replicate)
    throw(CSNError("unknown function to compute the Gaussian cdf: $f"))
end

"""
    csn_mean(mu, Sigma, Gamma, nu, Delta, f="gaussian_log_mvncdf_mendell_elston"; rng, replicate)

csn_mean.m: the expectation (Dominguez-Molina, Gonzalez-Farias and Gupta 2003, p. 10).
"""
function csn_mean(mu::Vector{Float64}, Sigma::Matrix{Float64}, Gamma::Matrix{Float64}, nu::Vector{Float64}, Delta::Matrix{Float64},
                  f::AbstractString=CSN_MENDELL; rng=nothing, replicate::Bool=false)
    q = size(Delta, 1)
    q == 0 && return copy(mu)
    D1 = Delta + _csn_mul(Gamma, Sigma, _csn_t(Gamma))
    der = zeros(q)
    for j in 1:q
        o = [1:j-1; j+1:q]
        nq, djj = -nu[j], D1[j, j]
        cm = Float64[(D1[i, j] * nq) / djj for i in o]
        cv = Float64[D1[i, l] - (D1[i, j] / djj) * D1[j, l] for i in o, l in o]
        t1 = _csn_normpdf(nq, djj >= 0 ? sqrt(djj) : NaN)
        der[j] = q == 1 ? t1 : t1 * _csn_probability(-nu[o], cv, f, rng, cm, replicate)
    end
    D1 = _csn_sym(D1)
    t3 = f == CSN_MVNCDF ? csn_mvncdf(zeros(q), nu, D1; rng=rng, replicate=replicate) : _csn_probability(0.0 .- nu, D1, f, rng, zeros(q), replicate)
    mu .+ _csn_mulv(_csn_mul(Sigma, _csn_t(Gamma)), der ./ t3)
end

# gaussian_cdf_derivative.m
function _csn_cdf_derivative(mu::Vector{Float64}, S::Matrix{Float64}, k::Int, f, rng, replicate::Bool)
    o = [1:k-1; k+1:length(mu)]
    x, xk, skk = -mu[o], -mu[k], S[k, k]
    mult = S[o, k] ./ skk
    cm = mult .* xk
    cv = Float64[S[i, l] - (S[i, k] / skk) * S[k, l] for i in o, l in o]
    t1 = _csn_normpdf(xk - 0.0, sqrt(skk))
    t2 = isempty(o) ? 1.0 : f == CSN_MENDELL ? _csn_probability(x .- cm, cv, f, rng, zeros(length(o)), replicate) : csn_mvncdf(x, cm, cv; rng=rng, replicate=replicate)
    t1, t2, xk, skk, x .- cm, cv, mult
end

"csn_variance.m: the covariance matrix."
function csn_variance(Sigma::Matrix{Float64}, Gamma::Matrix{Float64}, nu::Vector{Float64}, Delta::Matrix{Float64}, f::AbstractString=CSN_MENDELL;
                      rng=nothing, replicate::Bool=false)
    q = size(Delta, 1)
    D2 = _csn_sym(Delta + _csn_mul(Gamma, Sigma, _csn_t(Gamma)))
    first_, second = zeros(q), zeros(q, q)
    for i in 1:q
        t1, t2, x1, c1, x2, c2, mult = _csn_cdf_derivative(nu, D2, i, f, rng, replicate)
        first_[i] = t1 * t2
        for j in 1:q
            if i != j
                e = _csn_cdf_derivative(-x2, c2, j - (i < j), f, rng, replicate)
                second[i, j] = t1 * e[1] * e[2]
            else
                e3 = -x1 / c1 * t1 * t2
                e5 = 0.0
                for k in 1:q-1
                    e = _csn_cdf_derivative(-x2, c2, k, f, rng, replicate)
                    e5 += (t1 * (e[1] * e[2])) * -mult[k]
                end
                second[j, j] = e3 + e5
            end
        end
    end
    t3 = f == CSN_MVNCDF ? csn_mvncdf(zeros(q), nu, D2; rng=rng, replicate=replicate) : _csn_probability(0.0 .- nu, D2, f, rng, zeros(q), replicate)
    psi, Lam = first_ ./ t3, _csn_sym(second ./ t3)
    SG = _csn_mul(Sigma, _csn_t(Gamma))
    pp = psi .* psi'
    Sigma + _csn_mul(SG, Lam, Gamma, Sigma) - _csn_mul(SG, pp, Gamma, Sigma)
end

"csn_quantile.m: the quantile of a univariate variable (dependable there only, as Dynare warns)."
function csn_quantile(alph::Real, mu::Vector{Float64}, Sigma::Matrix{Float64}, Gamma::Matrix{Float64}, nu::Vector{Float64}, Delta::Matrix{Float64},
                      f::AbstractString=CSN_MENDELL, optim_fct::AbstractString="lsqnonlin"; rng=nothing, replicate::Bool=false)
    p, q = size(Sigma, 1), size(Delta, 1)
    (p > 1 || q > 1) && @warn "'csn_quantile' works reliably only in the univarite case,as there is no consensus on multivariate extensions of quantiles.\n          Results for quantiles are most likely wrong!"
    cov = _csn_mul(-Sigma, _csn_t(Gamma))
    V1 = Delta - _csn_mul(Gamma, cov)
    V2 = [Sigma cov; permutedims(cov) V1]
    la = _csn_log(Float64(alph))
    centre = vcat(mu, nu)
    local cdf1::Float64
    if f == CSN_MENDELL
        cdf1 = _csn_log_cdf(V1, 0.0 .- nu)
    elseif f == CSN_MVNCDF
        cdf1 = _csn_log(csn_mvncdf(zeros(q), nu, V1; rng=rng, replicate=replicate))
    else
        throw(CSNError("unknown function to compute the Gaussian cdf: $f"))
    end
    resid(x) = (y = vcat(Float64.(vec(x)), zeros(q));
                (f == CSN_MENDELL ? _csn_log_cdf(V2, y .- centre) : _csn_log(csn_mvncdf(y, centre, V2; rng=rng, replicate=replicate))) - cdf1 - la)
    square(x) = _gpow(resid(x), 2.0)
    if optim_fct == "lsqnonlin"
        r = lsqnonlin_octave(x -> [resid(x)], mu, fill(-Inf, p), fill(Inf, p); options=Dict{String,Any}("maxiter" => 10000, "maxfunevals" => 10000))
        return Float64.(vec(r[1]))
    elseif optim_fct == "fminunc"
        return Float64.(vec(fminunc_octave(square, mu; maxiter=10000, maxfev=10000, tolx=1e-7, tolf=1e-7)[1]))
    elseif optim_fct == "fminsearch"
        return Float64.(vec(fminsearch_octave(square, mu; max_iter=10000, max_fun_evals=10000)[1]))
    end
    throw(CSNError("csn_quantile: unknown minimization function $optim_fct"))
end

"`L * z` for the columns of `z` (reference dgemv and dgemm: sums in the order of the columns of `L`)."
_csn_apply(L::Matrix{Float64}, z::AbstractMatrix{Float64}) = octave_exact() ? _csn_colwise(L, z) : L * z
function _csn_colwise(L::Matrix{Float64}, z::AbstractMatrix{Float64})
    out = zeros(size(L, 1), size(z, 2))
    @inbounds for t in axes(z, 2), j in axes(L, 2)
        x = z[j, t]
        @simd for i in axes(L, 1); out[i, t] += L[i, j] * x; end
    end
    out
end

"""
    rand_multivariate_csn(n, csn, rng) -> Matrix (one draw per column)

rand_multivariate_csn.m. Each draw needs normals until all skewness variables are positive; they are taken from `rng` in Dynare's order, in blocks.
"""
function rand_multivariate_csn(n::Int, mu::Vector{Float64}, Sigma::Matrix{Float64}, Gamma::Matrix{Float64}, nu::Vector{Float64}, Delta::Matrix{Float64}, rng::AbstractRNG)
    q, p = length(nu), length(mu)
    S2 = Delta + _csn_mul(Gamma, Sigma, _csn_t(Gamma))
    L = _csn_chol_lower(S2)
    v = Matrix{Float64}(undef, q, n)
    done = 0
    while done < n                                             # a draw needs one try at least: n - done tries are never too many
        k = n - done
        d = -nu .+ _csn_apply(L, randn!(rng, Matrix{Float64}(undef, q, k)))
        for j in 1:k
            all(i -> d[i, j] >= 0, 1:q) || continue
            done += 1
            for i in 1:q; v[i, done] = d[i, j]; end
        end
    end
    tmp = _csn_rdiv(_csn_mul(Sigma, _csn_t(Gamma)), S2)
    E = mu .+ _csn_apply(tmp, v .+ nu)
    L = _csn_chol_lower(Sigma - _csn_mul(tmp, Gamma, Sigma))
    E .+ _csn_apply(L, randn!(rng, Matrix{Float64}(undef, p, n)))
end
rand_multivariate_csn(n::Int, c::CSN, rng::AbstractRNG) = rand_multivariate_csn(n, c.mu, c.Sigma, c.Gamma, c.nu, c.Delta, rng)

# ------------------------------------------------------------------------------------------------- linear transformation
"csn_singular_to_csn_proper.m with `hmdel = 0`: `(S_hat, Lambda_hat, Gamma_hat)`."
function _csn_proper(Sigma::Matrix{Float64}, Gamma::Matrix{Float64}, tol::Float64)
    S, Lam = octave_exact() ? oschur(Sigma) : (E = eigen(Symmetric(Sigma)); (Matrix{Float64}(E.vectors), Matrix{Float64}(Diagonal(E.values))))
    k = findall(>(tol), diag(Lam))
    S = S[:, k]
    S, Lam[k, k], _csn_mul(Gamma, S)
end

"""
    csn_statespace_linear_transform(G, mu, Sigma, Gamma, nu, Delta) -> (mu, Sigma, Gamma, nu, Delta)

The law of `G * x` for `x` with the given parameters, also for a singular `Sigma` or a rank deficient `G` (csn_statespace_linear_transform.m and the
functions it calls).
"""
function csn_statespace_linear_transform(G::Matrix{Float64}, mu::Vector{Float64}, Sigma::Matrix{Float64}, Gamma::Matrix{Float64}, nu::Vector{Float64}, Delta::Matrix{Float64})
    tol = 1e-8
    t = _csn_t
    mu_tr = _csn_mulv(G, mu)
    S_tr = _csn_mul(G, Sigma, t(G))
    if _csn_rcond(Sigma) < 1e-10
        S_hat, Sigma, Gamma = _csn_proper(Sigma, Gamma, tol)
        G = _csn_mul(G, S_hat)
    end
    nr, nc = size(G)
    singular = (nr > nc ? _csn_rcond(_csn_gram(G)) : _csn_rcond(S_tr)) < 1e-8
    if singular                                                # csn_statespace_linear_transform_rank_deficient
        U, s, Vt = octave_exact() ? osvd_full(G) : (F = svd(G); (F.U, F.S, Matrix{Float64}(F.Vt)))
        k = findall(x -> abs(x) > tol, s)
        S, T, lam = U[:, k], Matrix{Float64}(permutedims(Vt[k, :])), s[k]
        M = _csn_mul(t(T), Sigma, T)
        M2 = _csn_mul(Gamma, Sigma)
        M3 = _csn_rdiv(_csn_mul(M2, T), M)
        G_tr = _csn_mul(_csn_rdiv(M3 ./ lam', _csn_gram(S)), t(S))
        return mu_tr, S_tr, G_tr, nu, Delta + _csn_mul(M2, t(Gamma)) - _csn_mul(M3, t(T), Sigma, t(Gamma))
    end
    if nr >= nc                                                # csn_statespace_linear_transform_full_rank
        nr == nc && return mu_tr, S_tr, _csn_rdiv(Gamma, G), nu, Delta
        return mu_tr, S_tr, _csn_mul(_csn_rdiv(Gamma, _csn_gram(G)), t(G)), nu, Delta
    end
    M = _csn_rdiv(_csn_mul(Sigma, t(G)), S_tr)
    mu_tr, S_tr, _csn_mul(Gamma, M), nu, Delta + _csn_mul(Gamma, Sigma, t(Gamma)) - _csn_mul(Gamma, M, G, Sigma, t(Gamma))
end
"`X' * X` of one variable (Octave: dsyrk; the sums are those of the ordinary product)."
_csn_gram(X::Matrix{Float64}) = octave_exact() ? omtimes(X, X; ta=true, same=true) : X' * X
