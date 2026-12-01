# rcond, inv and det of a small dense matrix the way Octave 8.4 computes them (reference BLAS/LAPACK 3.12, in pure Julia).
#
# Dynare's kalman_filter.m takes rcond(F), log(det(F)) and inv(F) of the forecast-error variance. Octave classifies the matrix first
# (MatrixType): a triangular (so also a diagonal) matrix goes to the triangular routines, an exactly symmetric one with positive
# diagonal and a_ij^2 < a_ii a_jj to a Cholesky factorisation (dpotrf/dpocon/dpotri), every other matrix to an LU factorisation
# (dgetrf/dgecon/dgetri); a failed Cholesky falls back to the LU route. This is a transcription of those reference routines in their
# operation order (recursive dgetrf2/dpotrf2, unblocked dgetri/dtrti2/dlauu2, the dlacn2 condition estimator with the fast path of
# dlatrs, i.e. dtrsv) without fused multiply-adds, so that the results are bit for bit those of Octave on this system. It follows
# pydyn's octave_la.py (GPL-3.0-or-later). Limits: order below 64 (blocked LAPACK algorithms above; callers fall back to Julia's
# LAPACK) and a growth bound that allows the plain dtrsv solve of dlatrs (otherwise the condition estimate is replaced by the exact
# 1/(|A|_1 |A^-1|_1)).

const _OLA_KMAX = 63
const _OLA_SFMIN = floatmin(Float64)
const _OLA_EPS = eps(Float64) / 2
const _OLA_SMLNUM_TRS = _OLA_SFMIN / (2 * _OLA_EPS)       # dlatrs: safe minimum / precision

function _ola_idamax(x::AbstractVector{Float64})
    best = -1.0; k = 1
    @inbounds for i in eachindex(x)
        v = abs(x[i])
        if v > best
            best = v; k = i
        end
    end
    k - first(eachindex(x)) + 1
end

function _ola_asum(x::AbstractVector{Float64})
    s = 0.0
    @inbounds for v in x
        s += abs(v)
    end
    s
end

"reference dtrsv on the leading n x n part of A (n = length(x))"
function _ola_trsv!(A::AbstractMatrix{Float64}, x::Vector{Float64}, upper::Bool, trans::Bool, unit::Bool)
    n = length(x)
    @inbounds if !trans
        if upper
            for j in n:-1:1
                if x[j] != 0
                    unit || (x[j] = x[j] / A[j, j])
                    t = x[j]
                    for i in j-1:-1:1
                        x[i] = x[i] - t * A[i, j]
                    end
                end
            end
        else
            for j in 1:n
                if x[j] != 0
                    unit || (x[j] = x[j] / A[j, j])
                    t = x[j]
                    for i in j+1:n
                        x[i] = x[i] - t * A[i, j]
                    end
                end
            end
        end
    else
        if upper
            for j in 1:n
                t = x[j]
                for i in 1:j-1
                    t = t - A[i, j] * x[i]
                end
                unit || (t = t / A[j, j])
                x[j] = t
            end
        else
            for j in n:-1:1
                t = x[j]
                for i in n:-1:j+1
                    t = t - A[i, j] * x[i]
                end
                unit || (t = t / A[j, j])
                x[j] = t
            end
        end
    end
    nothing
end

"""dlatrs when its growth bound allows the plain dtrsv solve (scale = 1); returns false when it does not. `cnorm` holds the column
norms of the off-diagonal part after the first call (normin = 'Y')."""
function _ola_latrs!(A::AbstractMatrix{Float64}, x::Vector{Float64}, upper::Bool, trans::Bool, unit::Bool, cnorm::Vector{Float64})
    n = length(x)
    n == 0 && return true
    if isempty(cnorm)
        for j in 1:n
            push!(cnorm, upper ? _ola_asum(view(A, 1:j-1, j)) : _ola_asum(view(A, j+1:n, j)))
        end
    end
    tmax = cnorm[_ola_idamax(cnorm)]
    tmax > 1.0 / _OLA_SMLNUM_TRS && return false
    xbnd = abs(x[_ola_idamax(x)])
    smlnum = _OLA_SMLNUM_TRS
    ok = true
    grow = 0.0
    if !trans
        order = upper ? (n:-1:1) : (1:n)
        if !unit
            grow = 1.0 / max(xbnd, smlnum)
            xbnd = grow
            for j in order
                if grow <= smlnum
                    ok = false; break
                end
                tjj = abs(A[j, j])
                xbnd = min(xbnd, min(1.0, tjj) * grow)
                if tjj + cnorm[j] >= smlnum
                    grow = grow * (tjj / (tjj + cnorm[j]))
                else
                    grow = 0.0
                end
            end
            ok && (grow = xbnd)
        else
            grow = min(1.0, 1.0 / max(xbnd, smlnum))
            for j in order
                if grow <= smlnum
                    ok = false; break
                end
                grow = grow * (1.0 / (1.0 + cnorm[j]))
            end
        end
    else
        order = upper ? (1:n) : (n:-1:1)
        if !unit
            grow = 1.0 / max(xbnd, smlnum)
            xbnd = grow
            for j in order
                if grow <= smlnum
                    ok = false; break
                end
                xj = 1.0 + cnorm[j]
                grow = min(grow, xbnd / xj)
                tjj = abs(A[j, j])
                if xj > tjj
                    xbnd = xbnd * (tjj / xj)
                end
            end
            ok && (grow = min(grow, xbnd))
        else
            grow = min(1.0, 1.0 / max(xbnd, smlnum))
            for j in order
                if grow <= smlnum
                    ok = false; break
                end
                grow = grow / (1.0 + cnorm[j])
            end
        end
    end
    (ok && grow > smlnum) || return false
    _ola_trsv!(A, x, upper, trans, unit)
    true
end

"dlacn2 driven by two callbacks (each overwrites its argument with A x, A' x); the 1-norm estimate, or nothing when a callback reports that the careful dlatrs branch would be needed."
function _ola_lacn2(n::Int, apply_a!, apply_at!)
    x = fill(1.0 / n, n)
    apply_a!(x) || return nothing
    n == 1 && return abs(x[1])
    est = _ola_asum(x)
    isgn = [v >= 0 ? 1 : -1 for v in x]
    x = Float64.(isgn)
    apply_at!(x) || return nothing
    j = _ola_idamax(x)
    it = 2
    while true
        fill!(x, 0.0); x[j] = 1.0
        apply_a!(x) || return nothing
        estold = est
        est = _ola_asum(x)
        same = true
        for i in 1:n
            if (x[i] >= 0 ? 1 : -1) != isgn[i]
                same = false; break
            end
        end
        (same || est <= estold) && break
        for i in 1:n
            isgn[i] = x[i] >= 0 ? 1 : -1
            x[i] = Float64(isgn[i])
        end
        apply_at!(x) || return nothing
        jlast = j
        j = _ola_idamax(x)
        if x[jlast] != abs(x[j]) && it < 5
            it += 1
            continue
        end
        break
    end
    alt = 1.0
    for i in 1:n
        x[i] = alt * (1.0 + (i - 1) / (n - 1))
        alt = -alt
    end
    apply_a!(x) || return nothing
    temp = 2.0 * (_ola_asum(x) / (3 * n))
    temp > est && (est = temp)
    est
end

# ---- LU route ---------------------------------------------------------------------------------------------------------------

"dgetrf2 on the matrix view A (in place); returns (ipiv, info)."
function _ola_getrf2!(A::AbstractMatrix{Float64})
    m, n = size(A)
    if m == 1
        return [1], (A[1, 1] == 0 ? 1 : 0)
    end
    if n == 1
        i = _ola_idamax(view(A, :, 1))
        info = 0
        if A[i, 1] != 0
            if i != 1
                A[1, 1], A[i, 1] = A[i, 1], A[1, 1]
            end
            if abs(A[1, 1]) >= _OLA_SFMIN
                r = 1.0 / A[1, 1]
                for k in 2:m
                    A[k, 1] = A[k, 1] * r
                end
            else
                for k in 2:m
                    A[k, 1] = A[k, 1] / A[1, 1]
                end
            end
        else
            info = 1
        end
        return [i], info
    end
    n1 = min(m, n) ÷ 2
    n2 = n - n1
    ip1, info = _ola_getrf2!(view(A, :, 1:n1))
    @inbounds for k in 1:n1                                 # dlaswp on the right block
        p = ip1[k]
        if p != k
            for c in n1+1:n
                A[k, c], A[p, c] = A[p, c], A[k, c]
            end
        end
    end
    @inbounds for j in 1:n2                                 # dtrsm L,L,N,U
        for k in 1:n1
            b = A[k, n1+j]
            if b != 0
                for i in k+1:n1
                    A[i, n1+j] = A[i, n1+j] - b * A[i, k]
                end
            end
        end
    end
    @inbounds for j in 1:n2                                 # dgemm: A22 = A22 - A21 A12
        for l in 1:n1
            t = -A[l, n1+j]
            for i in n1+1:m
                A[i, n1+j] = A[i, n1+j] + t * A[i, l]
            end
        end
    end
    ip2, i2 = _ola_getrf2!(view(A, n1+1:m, n1+1:n))
    if info == 0 && i2 > 0
        info = i2 + n1
    end
    ipiv = vcat(ip1, ip2 .+ n1)
    @inbounds for k in n1+1:min(m, n)
        p = ipiv[k]
        if p != k
            for c in 1:n1
                A[k, c], A[p, c] = A[p, c], A[k, c]
            end
        end
    end
    ipiv, info
end

function _ola_norm1(A::AbstractMatrix{Float64})
    r = 0.0
    @inbounds for j in 1:size(A, 2)
        s = 0.0
        for i in 1:size(A, 1)
            s += abs(A[i, j])
        end
        s != s && return s
        s > r && (r = s)
    end
    r
end

"dgecon('1') from the LU factors; nothing when the careful dlatrs branch would be needed."
function _ola_gecon(LU::Matrix{Float64}, anorm::Float64)
    n = size(LU, 1)
    anorm == 0 && return 0.0
    cl = Float64[]; cu = Float64[]
    mul!(x) = _ola_latrs!(LU, x, false, false, true, cl) && _ola_latrs!(LU, x, true, false, false, cu)     # inv(U) inv(L) x
    mult!(x) = _ola_latrs!(LU, x, true, true, false, cu) && _ola_latrs!(LU, x, false, true, true, cl)      # inv(L') inv(U') x
    est = _ola_lacn2(n, mul!, mult!)
    est === nothing && return nothing
    est == 0 ? 0.0 : (1.0 / est) / anorm
end

"dtrti2('U','N') in place"
function _ola_trti2_upper!(A::Matrix{Float64})
    n = size(A, 1)
    @inbounds for j in 1:n
        A[j, j] = 1.0 / A[j, j]
        ajj = -A[j, j]
        if j > 1                                            # dtrmv U,N,N on A(1:j-1,1:j-1) x = A(1:j-1, j)
            for c in 1:j-1
                if A[c, j] != 0
                    t = A[c, j]
                    for i in 1:c-1
                        A[i, j] = A[i, j] + t * A[i, c]
                    end
                    A[c, j] = A[c, j] * A[c, c]
                end
            end
            for i in 1:j-1
                A[i, j] = A[i, j] * ajj
            end
        end
    end
    A
end

"dgetri (unblocked) on the LU factors in A (in place); info"
function _ola_getri!(A::Matrix{Float64}, ipiv::Vector{Int})
    n = size(A, 1)
    for i in 1:n
        A[i, i] == 0 && return i
    end
    _ola_trti2_upper!(A)
    work = zeros(n)
    @inbounds for j in n-1:-1:1
        for i in j+1:n
            work[i] = A[i, j]
            A[i, j] = 0.0
        end
        for l in j+1:n                                      # dgemv N: y = y - A(:, j+1:n) work(j+1:n)
            t = -work[l]
            for i in 1:n
                A[i, j] = A[i, j] + t * A[i, l]
            end
        end
    end
    @inbounds for j in n-1:-1:1
        p = ipiv[j]
        if p != j
            for i in 1:n
                A[i, j], A[i, p] = A[i, p], A[i, j]
            end
        end
    end
    0
end

# ---- Cholesky route ---------------------------------------------------------------------------------------------------------

"dpotrf2 'U' on the view A (in place); 0 or the failing order"
function _ola_potrf2_upper!(A::AbstractMatrix{Float64})
    n = size(A, 1)
    if n == 1
        a = A[1, 1]
        (a <= 0 || a != a) && return 1
        A[1, 1] = sqrt(a)
        return 0
    end
    n1 = n ÷ 2
    n2 = n - n1
    i1 = _ola_potrf2_upper!(view(A, 1:n1, 1:n1))
    i1 != 0 && return i1
    @inbounds for j in 1:n2                                 # dtrsm L,U,T,N: A12 = inv(U11') A12
        for i in 1:n1
            t = A[i, n1+j]
            for k in 1:i-1
                t = t - A[k, i] * A[k, n1+j]
            end
            A[i, n1+j] = t / A[i, i]
        end
    end
    @inbounds for j in 1:n2                                 # dsyrk U,T: A22 = A22 - A12' A12 (upper part)
        for i in 1:j
            t = 0.0
            for l in 1:n1
                t = t + A[l, n1+i] * A[l, n1+j]
            end
            A[n1+i, n1+j] = -t + A[n1+i, n1+j]
        end
    end
    i2 = _ola_potrf2_upper!(view(A, n1+1:n, n1+1:n))
    i2 != 0 ? i2 + n1 : 0
end

"dpotrf2 'L' on the view A (in place)"
function _ola_potrf2_lower!(A::AbstractMatrix{Float64})
    n = size(A, 1)
    if n == 1
        a = A[1, 1]
        (a <= 0 || a != a) && return 1
        A[1, 1] = sqrt(a)
        return 0
    end
    n1 = n ÷ 2
    n2 = n - n1
    i1 = _ola_potrf2_lower!(view(A, 1:n1, 1:n1))
    i1 != 0 && return i1
    @inbounds for k in 1:n1                                 # dtrsm R,L,T,N: A21 = A21 inv(L11')
        t = 1.0 / A[k, k]
        for i in n1+1:n
            A[i, k] = t * A[i, k]
        end
        for j in k+1:n1
            if A[j, k] != 0
                c = A[j, k]
                for i in n1+1:n
                    A[i, j] = A[i, j] - c * A[i, k]
                end
            end
        end
    end
    @inbounds for j in 1:n2                                 # dsyrk L,N: A22 = A22 - A21 A21' (lower part)
        for l in 1:n1
            if A[n1+j, l] != 0
                t = -A[n1+j, l]
                for i in n1+j:n
                    A[i, n1+j] = A[i, n1+j] + t * A[i, l]
                end
            end
        end
    end
    i2 = _ola_potrf2_lower!(view(A, n1+1:n, n1+1:n))
    i2 != 0 ? i2 + n1 : 0
end

"dpocon from the Cholesky factor (upper U'U or lower LL'); nothing when the careful dlatrs branch would be needed"
function _ola_pocon(U::Matrix{Float64}, anorm::Float64, upper::Bool)
    n = size(U, 1)
    anorm == 0 && return 0.0
    c = Float64[]
    op!(x) = upper ? (_ola_latrs!(U, x, true, true, false, c) && _ola_latrs!(U, x, true, false, false, c)) :
                     (_ola_latrs!(U, x, false, false, false, c) && _ola_latrs!(U, x, false, true, false, c))
    est = _ola_lacn2(n, op!, op!)
    est === nothing && return nothing
    est == 0 ? 0.0 : (1.0 / est) / anorm
end

"dpotri 'U' in place (inverse of U'U in the upper triangle)"
function _ola_potri_upper!(U::Matrix{Float64})
    n = size(U, 1)
    _ola_trti2_upper!(U)
    @inbounds for i in 1:n                                  # dlauu2 'U'
        aii = U[i, i]
        if i < n
            s = 0.0
            for l in i:n
                s = s + U[i, l] * U[i, l]
            end
            U[i, i] = s
            if i > 1                                        # dgemv N: y = aii * y + A(1:i-1, i+1:n) x
                for r in 1:i-1
                    U[r, i] = U[r, i] * aii
                end
                for l in i+1:n
                    t = U[i, l]
                    for r in 1:i-1
                        U[r, i] = U[r, i] + t * U[r, l]
                    end
                end
            end
        else
            for r in 1:i
                U[r, i] = U[r, i] * aii
            end
        end
    end
    U
end

# ---- Octave's classification and the three functions ----------------------------------------------------------------------

"`:upper` (triangular or diagonal, a non-zero 1 x 1 included), `:lower`, `:hermitian` or `:full` (liboctave matrix_real_probe)"
function _ola_classify(F::AbstractMatrix{Float64})
    n = size(F, 1)
    upper = lower = herm = true
    for j in 1:n
        d = F[j, j]
        upper = upper && d != 0
        lower = lower && d != 0
        herm = herm && d > 0
    end
    for j in 1:n
        (upper || lower || herm) || break
        for i in 1:j-1
            aij, aji = F[i, j], F[j, i]
            lower = lower && aij == 0
            upper = upper && aji == 0
            herm = herm && (aij == aji && aij * aij < F[i, i] * F[j, j])
        end
    end
    upper && return :upper
    lower && n > 1 && return :lower
    herm && return :hermitian
    :full
end

_ola_rcond_exact(F, iF) = 1.0 / (_ola_norm1(F) * _ola_norm1(iF))

function _ola_lu_all(F::Matrix{Float64}, anorm::Float64, want_inv::Bool)
    n = size(F, 1)
    LU = copy(F)
    ipiv, info = _ola_getrf2!(LU)
    info != 0 && return 0.0, 0.0, nothing
    det = 1.0
    for i in 1:n
        c = LU[i, i]
        det = det * (ipiv[i] != i ? -c : c)
    end
    rc = _ola_gecon(LU, anorm)
    iF = nothing
    if rc === nothing || want_inv
        iF = copy(LU)
        _ola_getri!(iF, ipiv)
        rc === nothing && (rc = _ola_rcond_exact(F, iF))
    end
    rc, det, iF
end

"""
    octave_inv_det_rcond(F, want_inv=true, shared_type=false) -> (rcond, det, inv)

rcond, det and inv of the finite square matrix F (order below 64) as Octave 8.4 gives them for `rcond (F)`, `det (F)`, `inv (F)`
(inv is `nothing` where Octave returns an Inf matrix, i.e. for a singular F, whose det is then 0). The three functions classify and
factorise the matrix independently (rcond and det with the lower Cholesky factor, inv with the upper one), as Octave does;
`shared_type = true` is the case of one variable F used by all three: Octave keeps the matrix type found (and downgraded) by
`rcond` with the variable, so a failed lower Cholesky factorisation of `rcond` sends the later `inv` to the LU route.
"""
function octave_inv_det_rcond(F0::AbstractMatrix{Float64}, want_inv::Bool=true, shared_type::Bool=false)
    F = Matrix{Float64}(F0)
    n = size(F, 1)
    typ = _ola_classify(F)
    typ === :lower && (typ = :full)
    anorm = _ola_norm1(F)
    if typ === :upper                                       # triangular (diagonal in practice): dtrcon, dtrtri, product of the diagonal
        det = 1.0
        for i in 1:n
            det = det * F[i, i]
        end
        U = Matrix(UpperTriangular(F))
        iU = copy(U)
        _ola_trti2_upper!(iU)
        c = Float64[]
        est = _ola_lacn2(n, x -> _ola_latrs!(U, x, true, false, false, c), x -> _ola_latrs!(U, x, true, true, false, c))
        rc = est === nothing ? _ola_rcond_exact(U, iU) : (est == 0 ? 0.0 : (1.0 / anorm) / est)
        return rc, det, (want_inv ? Matrix(UpperTriangular(iU)) : nothing)
    end
    rc = nothing; det = 0.0; iF = nothing
    lu = nothing
    if typ === :hermitian
        Lw = Matrix(LowerTriangular(F))
        if _ola_potrf2_lower!(Lw) == 0
            det = 1.0
            for i in 1:n
                det = det * Lw[i, i]
            end
            det = det * det
            rc = _ola_pocon(Lw, anorm, false)
            if rc === nothing                               # careful dlatrs branch: exact condition number
                U = Matrix(UpperTriangular(F))
                rc = 0.0
                if _ola_potrf2_upper!(U) == 0
                    X = copy(U); _ola_potri_upper!(X); X = Matrix(UpperTriangular(X))
                    Xs = copy(X)
                    for j in 1:n, i in j+1:n
                        Xs[i, j] = X[j, i]
                    end
                    rc = _ola_rcond_exact(F, Xs)
                end
            end
        end
        if want_inv && !(shared_type && rc === nothing)
            U = Matrix(UpperTriangular(F))
            if _ola_potrf2_upper!(U) == 0
                iF = copy(U)
                _ola_potri_upper!(iF)
                iF = Matrix(UpperTriangular(iF))
                for j in 1:n, i in j+1:n
                    iF[i, j] = iF[j, i]
                end
            end
        end
    end
    if rc === nothing
        lu = _ola_lu_all(F, anorm, want_inv)
        rc, det = lu[1], lu[2]
    end
    if want_inv && iF === nothing
        lu === nothing && (lu = _ola_lu_all(F, anorm, true))
        iF = lu[3]
    end
    (want_inv && rc == 0.0) && (iF = nothing)
    rc, det, iF
end
