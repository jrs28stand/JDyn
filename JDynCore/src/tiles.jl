# This file is part of JDyn (GPL-3.0-or-later).
#
# Products of the small matrices of the filters (10 to 60 rows) with the sums kept in registers. For these sizes a call of dgemm spends as much
# time on its set-up as on the product. Default mode only: multiply-adds are fused where the processor can, so the last digits are not dgemm's.
#
# The matrices have a number of rows that is a multiple of 8 and a number of columns that is a multiple of 4; the elements beyond the matrix's
# own are zeros or numbers nobody reads.

const _V8 = NTuple{8,VecElement{Float64}}
@inline _vfma(a::_V8, b::_V8, c::_V8) = Base.llvmcall("""
    %4 = fmul contract <8 x double> %0, %1
    %5 = fadd contract <8 x double> %4, %2
    ret <8 x double> %5""", _V8, Tuple{_V8,_V8,_V8}, a, b, c)
@inline _vmul(a::_V8, b::_V8) = Base.llvmcall("""
    %3 = fmul contract <8 x double> %0, %1
    ret <8 x double> %3""", _V8, Tuple{_V8,_V8}, a, b)
@inline _vset(x::Float64) = ntuple(_ -> VecElement(x), Val(8))
@inline _vload(p::Ptr{Float64}, i::Int) = unsafe_load(Ptr{_V8}(p + 8i))
@inline _vstore(p::Ptr{Float64}, i::Int, v::_V8) = unsafe_store!(Ptr{_V8}(p + 8i), v)

_pad8(n::Int) = (n + 7) & ~7
_pad4(n::Int) = (n + 3) & ~3
_padded(m::Int, n::Int) = zeros(_pad8(m), _pad4(n))

"Copy the leading `m` x `n` block of `A` to a padded matrix."
function _padded(A::AbstractMatrix{Float64}, m::Int=size(A, 1), n::Int=size(A, 2))
    C = _padded(m, n)
    @inbounds for j in 1:n, i in 1:m; C[i, j] = A[i, j]; end
    C
end

# two vectors of rows by four columns, one by four: C[i.., j..] += s * sum over k of A[i.., k] * b(k, j..)
# pb: the element b(1, j); bk, bj: distance between the elements of B in k and in j
@inline function _tile24!(c::Ptr{Float64}, ldc::Int, a::Ptr{Float64}, lda::Int, b::Ptr{Float64}, bk::Int, bj::Int, nk::Int, s::Float64)
    c11, c21 = _vload(c, 0), _vload(c, 8)
    c12, c22 = _vload(c, ldc), _vload(c, ldc + 8)
    c13, c23 = _vload(c, 2ldc), _vload(c, 2ldc + 8)
    c14, c24 = _vload(c, 3ldc), _vload(c, 3ldc + 8)
    for k in 0:nk-1
        x, y = _vload(a, k * lda), _vload(a, k * lda + 8)
        q = b + 8 * k * bk
        t = _vset(s * unsafe_load(q)); c11 = _vfma(x, t, c11); c21 = _vfma(y, t, c21)
        t = _vset(s * unsafe_load(q + 8bj)); c12 = _vfma(x, t, c12); c22 = _vfma(y, t, c22)
        t = _vset(s * unsafe_load(q + 16bj)); c13 = _vfma(x, t, c13); c23 = _vfma(y, t, c23)
        t = _vset(s * unsafe_load(q + 24bj)); c14 = _vfma(x, t, c14); c24 = _vfma(y, t, c24)
    end
    _vstore(c, 0, c11); _vstore(c, 8, c21)
    _vstore(c, ldc, c12); _vstore(c, ldc + 8, c22)
    _vstore(c, 2ldc, c13); _vstore(c, 2ldc + 8, c23)
    _vstore(c, 3ldc, c14); _vstore(c, 3ldc + 8, c24)
end
@inline function _tile14!(c::Ptr{Float64}, ldc::Int, a::Ptr{Float64}, lda::Int, b::Ptr{Float64}, bk::Int, bj::Int, nk::Int, s::Float64)
    c1, c2, c3, c4 = _vload(c, 0), _vload(c, ldc), _vload(c, 2ldc), _vload(c, 3ldc)
    for k in 0:nk-1
        x = _vload(a, k * lda)
        q = b + 8 * k * bk
        c1 = _vfma(x, _vset(s * unsafe_load(q)), c1); c2 = _vfma(x, _vset(s * unsafe_load(q + 8bj)), c2)
        c3 = _vfma(x, _vset(s * unsafe_load(q + 16bj)), c3); c4 = _vfma(x, _vset(s * unsafe_load(q + 24bj)), c4)
    end
    _vstore(c, 0, c1); _vstore(c, ldc, c2); _vstore(c, 2ldc, c3); _vstore(c, 3ldc, c4)
end
"""
    _tmul!(C, A, B, m, nk, n, s, t, upper)

`C[1:m, 1:n] += s * A[1:m, 1:nk] * op(B)` with `op(B) = B'` for `t`. `upper`: only the elements on and above the diagonal are wanted (others are
written too). All three are padded matrices, and their elements up to the next multiple of 8 rows and 4 columns take part.
"""
function _tmul!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}, m::Int, nk::Int, n::Int, s::Float64, t::Bool, upper::Bool)
    M, N = _pad8(m), _pad4(n)
    lda, ldb, ldc = size(A, 1), size(B, 1), size(C, 1)
    (M <= lda && M <= ldc && nk <= size(A, 2) && N <= size(C, 2) && (t ? N : nk) <= ldb && (t ? nk : N) <= size(B, 2)) || throw(DimensionMismatch("_tmul!"))
    bk, bj = t ? (ldb, 1) : (1, ldb)
    GC.@preserve A B C begin
        a, b, c = pointer(A), pointer(B), pointer(C)
        for j in 0:4:N-1
            top = upper ? min(M, _pad8(j + 4)) : M
            cj, qb = c + 8 * j * ldc, b + 8 * j * bj
            i = 0
            while i + 16 <= top; _tile24!(cj + 8i, ldc, a + 8i, lda, qb, bk, bj, nk, s); i += 16; end
            i < top && _tile14!(cj + 8i, ldc, a + 8i, lda, qb, bk, bj, nk, s)
        end
    end
    C
end

"`y = A[:, 1:n] * x` for a padded matrix `A` and a vector `y` of its padded number of rows."
function _tmulv!(y::Vector{Float64}, A::Matrix{Float64}, x::Vector{Float64}, n::Int)
    M = size(A, 1)
    (length(y) == M && M & 7 == 0 && n <= length(x) && n <= size(A, 2)) || throw(DimensionMismatch("_tmulv!"))
    GC.@preserve y A x begin
        a, q, c = pointer(A), pointer(x), pointer(y)
        i = 0
        while i + 32 <= M
            c1 = c2 = c3 = c4 = _vset(0.0)
            for k in 0:n-1
                t = _vset(unsafe_load(q + 8k)); r = i + k * M
                c1 = _vfma(_vload(a, r), t, c1); c2 = _vfma(_vload(a, r + 8), t, c2); c3 = _vfma(_vload(a, r + 16), t, c3); c4 = _vfma(_vload(a, r + 24), t, c4)
            end
            _vstore(c, i, c1); _vstore(c, i + 8, c2); _vstore(c, i + 16, c3); _vstore(c, i + 24, c4)
            i += 32
        end
        while i < M
            c1 = _vset(0.0)
            for k in 0:n-1; c1 = _vfma(_vload(a, i + k * M), _vset(unsafe_load(q + 8k)), c1); end
            _vstore(c, i, c1)
            i += 8
        end
    end
    y
end

"Copy the elements above the diagonal of the leading n x n block below it."
@inline function _mirror!(P::Matrix{Float64}, n::Int)
    @inbounds for j in 2:n, i in 1:j-1; P[j, i] = P[i, j]; end
end

"`C[:, j] = r * (A[:, j] - sum over k < j of L[j, k] C[:, k])`, the first `M` (a multiple of 8) rows (`C` may be `L`)."
@inline function _elimination_column!(C::Matrix{Float64}, A::Matrix{Float64}, L::Matrix{Float64}, j::Int, r::Float64, M::Int)
    lc, ll = 8 * size(C, 1), 8 * size(L, 1)
    GC.@preserve C A L begin
        c, a, l = pointer(C), pointer(A, (j - 1) * size(A, 1) + 1), pointer(L, j)
        for i in 0:8:M-1
            x = _vload(a, i)
            for k in 0:j-2; x = _vfma(unsafe_load(Ptr{_V8}(c + 8i + k * lc)), _vset(-unsafe_load(l + k * ll)), x); end
            unsafe_store!(Ptr{_V8}(c + 8i + (j - 1) * lc), _vmul(x, _vset(r)))
        end
    end
end

# ---------------------------------------------------------------- small dense factorisations (up to _SMALL_ORDER rows; LAPACK beyond that)
const _SMALL_ORDER = 72
"`y[i] += s * x[i]` for the vectors of 8 from the one that holds row `i0` up to `M`."
@inline function _axpy_from!(y::Ptr{Float64}, x::Ptr{Float64}, s::Float64, i0::Int, M::Int)
    t = _vset(s)
    for i in ((i0 - 1) & ~7):8:M-1; _vstore(y, i, _vfma(_vload(x, i), t, _vload(y, i))); end
end
@inline function _dot_from(x::Ptr{Float64}, y::Ptr{Float64}, i0::Int, M::Int)
    c = _vset(0.0)
    for i in ((i0 - 1) & ~7):8:M-1; c = _vfma(_vload(x, i), _vload(y, i), c); end
    s = 0.0
    for v in c; s += v.value; end
    s
end

"""
    _solve_small!(A, B, n, r) -> Bool

`B[1:n, 1:r] := A[1:n, 1:n] \\ B[1:n, 1:r]` by elimination with partial pivoting; padded matrices, `A` is overwritten. False for a pivot that is zero or not
finite.
"""
function _solve_small!(A::Matrix{Float64}, B::Matrix{Float64}, n::Int, r::Int)
    M, lda, ldb = _pad8(n), size(A, 1), size(B, 1)
    (M <= lda && M <= ldb && n <= size(A, 2) && r <= size(B, 2)) || throw(DimensionMismatch("_solve_small!"))
    w = zeros(M)
    GC.@preserve A B w begin
        a, b, q = pointer(A), pointer(B), pointer(w)
        @inbounds for k in 1:n
            p = k; mx = abs(A[k, k])
            for i in k+1:n; abs(A[i, k]) > mx && (mx = abs(A[i, k]); p = i); end
            (mx > 0 && mx < Inf) || return false
            if p != k
                for j in k:n; A[k, j], A[p, j] = A[p, j], A[k, j]; end
                for j in 1:r; B[k, j], B[p, j] = B[p, j], B[k, j]; end
            end
            k == n && break
            d = 1.0 / A[k, k]
            for i in 1:k; w[i] = 0.0; end                           # the rows down to the pivot's stay as they are
            for i in k+1:n; w[i] = A[i, k] * d; end
            for j in k+1:n; (s = A[k, j]) == 0 || _axpy_from!(a + 8 * (j - 1) * lda, q, -s, k + 1, M); end
            for j in 1:r; (s = B[k, j]) == 0 || _axpy_from!(b + 8 * (j - 1) * ldb, q, -s, k + 1, M); end
        end
        fill!(w, 0.0)
        @inbounds for k in n:-1:1
            d = 1.0 / A[k, k]
            for i in 1:k-1; w[i] = A[i, k]; end
            w[k] = 0.0
            for j in 1:r
                s = B[k, j] * d
                B[k, j] = s
                s == 0 || k == 1 || _axpy_from!(b + 8 * (j - 1) * ldb, q, -s, 1, _pad8(k - 1))
            end
        end
    end
    true
end

"Householder reflections that make the columns `c1 : c1+k-1` of the padded `A` (m rows) upper triangular, applied to all columns from `j0` on."
function _eliminate_columns!(A::Matrix{Float64}, m::Int, c1::Int, k::Int, ncol::Int)
    M, lda = _pad8(m), size(A, 1)
    v = zeros(M)
    GC.@preserve A v begin
        a, q = pointer(A), pointer(v)
        @inbounds for c in 1:min(k, m - 1)
            jc = c1 + c - 1
            s = 0.0
            for i in c+1:m; s += A[i, jc]^2; end
            s == 0 && continue
            al = A[c, jc]; be = -copysign(sqrt(al * al + s), al); u = 1.0 / (al - be); tau = (be - al) / be
            c > 1 && (v[c-1] = 0.0)
            v[c] = 1.0
            for i in c+1:m; v[i] = A[i, jc] * u; end
            for j in 1:ncol
                c1 <= j <= jc && continue
                y = a + 8 * (j - 1) * lda
                t = _dot_from(q, y, c, M)
                t == 0 || _axpy_from!(y, q, -tau * t, c, M)
            end
            A[c, jc] = be
            for i in c+1:m; A[i, jc] = 0.0; end
        end
    end
    A
end
