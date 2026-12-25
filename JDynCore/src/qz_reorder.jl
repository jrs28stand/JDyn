# This file is part of JDyn. A port of the reordering kernel of pydyn (pydyn/_ckernels/regroup.c), GPL-3.0-or-later.
#
# dgges's ordering of the eigenvalues (LAPACK's dtgsen with ijob = 0 and without the left vectors) after dgges without ordering: the
# selected eigenvalues are moved to the top one after the other by swaps of neighbours, with the steps of LAPACK's dtgexc and dtgex2 (van
# Dooren's method for two 1 x 1 blocks, Kagstrom's with the coupled Sylvester equation otherwise; the weak and the strong stability test
# with their bounds). LAPACK makes a dozen BLAS calls for every swap of blocks of 2 to 4 rows; here these small problems are written out.
# With the 32 roots of Smets and Wouters' model the ordering takes 390 microseconds in LAPACK, twice the decomposition itself.
#
# Default mode only (the last digits differ from dgges's); whatever is unusual (a swap that a stability test rejects, eigenvalues that are no
# longer in order) is handed back to dgges with ordering.

const _BlasInt = LinearAlgebra.BlasInt
const _LAPACK_EPS = 2.220446049250313e-16                    # dlamch('P')
const _LAPACK_SMALL = 2.2250738585072014e-308 / _LAPACK_EPS

"The work matrices of the swaps of blocks (one set for a reordering; made at the first swap that is not of two real eigenvalues)."
struct _SwapWork
    S0::Matrix{Float64}; T0::Matrix{Float64}; S::Matrix{Float64}; T::Matrix{Float64}; LI::Matrix{Float64}; IR::Matrix{Float64}
    Q::Matrix{Float64}; W::Matrix{Float64}; W2::Matrix{Float64}; X::Matrix{Float64}; V::Matrix{Float64}; Q1::Matrix{Float64}
    SR::Matrix{Float64}; SQ::Matrix{Float64}; TQ::Matrix{Float64}; TR::Matrix{Float64}; K::Matrix{Float64}
    b::Vector{Float64}; v::Vector{Float64}; cp::Vector{Int}; e::Vector{Float64}
end
_SwapWork() = _SwapWork((zeros(4, 4) for _ in 1:16)..., zeros(8, 8), zeros(8), zeros(4), zeros(Int, 8), zeros(10))

"The rotation `(c, s; -s, c) (f, g)' = (r, 0)'`; third value false when f or g is so large or small that dlartg would scale."
@inline function _givens(f::Float64, g::Float64)
    g == 0 && return 1.0, 0.0, isfinite(f)
    f == 0 && return 0.0, 1.0, isfinite(g)
    f1, g1 = abs(f), abs(g)
    (f1 > 1e-140 && f1 < 1e140 && g1 > 1e-140 && g1 < 1e140) || return 1.0, 0.0, false
    r = copysign(sqrt(f * f + g * g), f)
    f / r, g / r, true
end

@inline _rot(a::Float64, b::Float64, c::Float64, s::Float64) = (c * a + s * b, c * b - s * a)

"Rotate the first `n` elements of the columns `p` and `q`."
@inline function _rot_cols!(A::Matrix{Float64}, n::Int, p::Int, q::Int, c::Float64, s::Float64)
    @inbounds @simd ivdep for i in 1:n
        a, b = A[i, p], A[i, q]
        A[i, p] = c * a + s * b
        A[i, q] = c * b - s * a
    end
end

"Swap the real eigenvalues in the positions `j` and `j + 1`; false: rejected, nothing changed."
function _swap11!(A::Matrix{Float64}, B::Matrix{Float64}, Z::Matrix{Float64}, j::Int)
    n = size(A, 1)
    @inbounds begin
        A11, A21, A12, A22 = A[j, j], A[j+1, j], A[j, j+1], A[j+1, j+1]
        B11, B21, B12, B22 = B[j, j], B[j+1, j], B[j, j+1], B[j+1, j+1]
    end
    ta = max(20 * _LAPACK_EPS * sqrt(A11^2 + A21^2 + A12^2 + A22^2), _LAPACK_SMALL)
    tb = max(20 * _LAPACK_EPS * sqrt(B11^2 + B21^2 + B12^2 + B22^2), _LAPACK_SMALL)
    f, g = A22 * B11 - B22 * A11, A22 * B12 - B22 * A12
    sa, sb = abs(A22) * abs(B11), abs(A11) * abs(B22)
    x, y, ok = _givens(f, g)
    ok || return false
    cr, sr = y, -x
    s11, s12 = _rot(A11, A12, cr, sr); s21, s22 = _rot(A21, A22, cr, sr)
    t11, t12 = _rot(B11, B12, cr, sr); t21, t22 = _rot(B21, B22, cr, sr)
    cl, sl, ok = sa >= sb ? _givens(s11, s21) : _givens(t11, t21)
    ok || return false
    s11, s21 = _rot(s11, s21, cl, sl); s12, s22 = _rot(s12, s22, cl, sl)
    t11, t21 = _rot(t11, t21, cl, sl); t12, t22 = _rot(t12, t22, cl, sl)
    (abs(s21) <= ta && abs(t21) <= tb) || return false                  # weak test
    (_back_error(A11, A21, A12, A22, s11, s21, s12, s22, cl, sl, cr, sr) <= ta &&      # strong test
     _back_error(B11, B21, B12, B22, t11, t21, t12, t22, cl, sl, cr, sr) <= tb) || return false
    _rot_cols!(A, j + 1, j, j + 1, cr, sr)
    _rot_cols!(B, j + 1, j, j + 1, cr, sr)
    @inbounds for q in j:n
        A[j, q], A[j+1, q] = _rot(A[j, q], A[j+1, q], cl, sl)
        B[j, q], B[j+1, q] = _rot(B[j, q], B[j+1, q], cl, sl)
    end
    @inbounds A[j+1, j] = B[j+1, j] = 0.0
    _rot_cols!(Z, n, j, j + 1, cr, sr)
    true
end

"The Frobenius norm of `E - LI S IR'` for a swap of two real eigenvalues."
@inline function _back_error(e11, e21, e12, e22, s11, s21, s12, s22, cl, sl, cr, sr)
    p11, p21 = _rot(s11, s21, cl, -sl); p12, p22 = _rot(s12, s22, cl, -sl)
    p11, p12 = _rot(p11, p12, cr, -sr); p21, p22 = _rot(p21, p22, cr, -sr)
    sqrt((e11 - p11)^2 + (e21 - p21)^2 + (e12 - p12)^2 + (e22 - p22)^2)
end

"`C = op(A) op(B)` for m x m matrices (`C` is neither `A` nor `B`)."
@inline function _mul4!(C, m::Int, A, B, ta::Bool, tb::Bool)
    @inbounds for j in 1:m, i in 1:m
        t = 0.0
        for k in 1:m; t += (ta ? A[k, i] : A[i, k]) * (tb ? B[j, k] : B[k, j]); end
        C[i, j] = t
    end
    C
end

@inline function _copy4!(C, A, m::Int)
    @inbounds for j in 1:m, i in 1:m; C[i, j] = A[i, j]; end
end

"Householder QR of the first `k` columns of `A` (m x k): `A = Q R`; `A` is overwritten by `R` (zeros below the diagonal)."
function _qr4!(m::Int, k::Int, A, Q, v)
    @inbounds begin
        for j in 1:m, i in 1:m; Q[i, j] = i == j ? 1.0 : 0.0; end
        for c in 1:min(k, m - 1)
            s = 0.0
            for i in c+1:m; s += A[i, c]^2; end
            s == 0 && continue
            a = A[c, c]; r = -copysign(sqrt(a * a + s), a); u = a - r; tau = -u / r      # H = I - tau v v', v[c] = 1
            v[c] = 1.0
            for i in c+1:m; v[i] = A[i, c] / u; end
            for j in c+1:k
                t = 0.0
                for i in c:m; t += v[i] * A[i, j]; end
                for i in c:m; A[i, j] -= tau * t * v[i]; end
            end
            A[c, c] = r
            for i in c+1:m; A[i, c] = 0.0; end
            for i in 1:m
                t = 0.0
                for j in c:m; t += Q[i, j] * v[j]; end
                for j in c:m; Q[i, j] -= tau * t * v[j]; end
            end
        end
    end
end

"`A x = b` by elimination with complete pivoting (dgetc2, dgesc2), `x` in `b`; false where dgetc2 would perturb a pivot."
function _solve8!(n::Int, A, b, cp)
    smin = 0.0
    @inbounds for i in 1:n
        p = q = i
        x = 0.0
        for c in i:n, r in i:n
            if abs(A[r, c]) >= x; x = abs(A[r, c]); p = r; q = c; end
        end
        i == 1 && (smin = max(_LAPACK_EPS * x, _LAPACK_SMALL))
        (x >= smin && x < Inf) || return false
        for c in 1:n; A[i, c], A[p, c] = A[p, c], A[i, c]; end
        b[i], b[p] = b[p], b[i]
        for r in 1:n; A[r, i], A[r, q] = A[r, q], A[r, i]; end
        cp[i] = q
        for r in i+1:n; A[r, i] /= A[i, i]; end
        for c in i+1:n
            t = A[i, c]
            for r in i+1:n; A[r, c] -= A[r, i] * t; end
        end
        for r in i+1:n; b[r] -= A[r, i] * b[i]; end
    end
    @inbounds for i in n:-1:1
        for c in i+1:n; b[i] -= A[i, c] * b[c]; end
        b[i] /= A[i, i]
    end
    @inbounds for i in n:-1:1; b[i], b[cp[i]] = b[cp[i]], b[i]; end
    true
end

@inline function _frob4(A, r::UnitRange{Int}, c::UnitRange{Int})
    t = 0.0
    @inbounds for j in c, i in r; t += A[i, j]^2; end
    sqrt(t)
end

"The first `n` elements of the columns `j+1 : j+m` of `X` := (these columns) `IR'`."
function _right4!(X::Matrix{Float64}, n::Int, j::Int, m::Int, IR)
    @inbounds if m == 3
        a11, a21, a31, a12, a22, a32, a13, a23, a33 = IR[1,1], IR[2,1], IR[3,1], IR[1,2], IR[2,2], IR[3,2], IR[1,3], IR[2,3], IR[3,3]
        @simd ivdep for i in 1:n
            x, y, z = X[i, j+1], X[i, j+2], X[i, j+3]
            X[i, j+1] = a11 * x + a12 * y + a13 * z
            X[i, j+2] = a21 * x + a22 * y + a23 * z
            X[i, j+3] = a31 * x + a32 * y + a33 * z
        end
    else
        a11, a21, a31, a41, a12, a22, a32, a42 = IR[1,1], IR[2,1], IR[3,1], IR[4,1], IR[1,2], IR[2,2], IR[3,2], IR[4,2]
        a13, a23, a33, a43, a14, a24, a34, a44 = IR[1,3], IR[2,3], IR[3,3], IR[4,3], IR[1,4], IR[2,4], IR[3,4], IR[4,4]
        @simd ivdep for i in 1:n
            x, y, z, w = X[i, j+1], X[i, j+2], X[i, j+3], X[i, j+4]
            X[i, j+1] = a11 * x + a12 * y + a13 * z + a14 * w
            X[i, j+2] = a21 * x + a22 * y + a23 * z + a24 * w
            X[i, j+3] = a31 * x + a32 * y + a33 * z + a34 * w
            X[i, j+4] = a41 * x + a42 * y + a43 * z + a44 * w
        end
    end
end

"Swap the blocks (n1 x n1) after position `j` and (n2 x n2) after `j + n1`, not both of one row; false: rejected, nothing changed."
function _swapmn!(A::Matrix{Float64}, B::Matrix{Float64}, Z::Matrix{Float64}, j::Int, n1::Int, n2::Int, w::_SwapWork)
    n = size(A, 1)
    m = n1 + n2; h = n1 * n2; nk = 2h
    S0, T0, S, T, LI, IR, Q, W, X, V, Q1, K, b, v = w.S0, w.T0, w.S, w.T, w.LI, w.IR, w.Q, w.W, w.X, w.V, w.Q1, w.K, w.b, w.v
    @inbounds for c in 1:m, r in 1:m; S0[r, c] = A[j+r, j+c]; T0[r, c] = B[j+r, j+c]; end
    ta = max(20 * _LAPACK_EPS * _frob4(S0, 1:m, 1:m), _LAPACK_SMALL)
    tb = max(20 * _LAPACK_EPS * _frob4(T0, 1:m, 1:m), _LAPACK_SMALL)
    # S11 R - L S22 = S12, T11 R - L T22 = T12
    fill!(K, 0.0)
    @inbounds for r in 0:n1-1, c in 0:n2-1
        e = r * n2 + c + 1
        for q in 0:n1-1; K[e, q*n2+c+1] += S0[r+1, q+1]; K[h+e, q*n2+c+1] += T0[r+1, q+1]; end
        for q in 0:n2-1; K[e, h+r*n2+q+1] -= S0[n1+q+1, n1+c+1]; K[h+e, h+r*n2+q+1] -= T0[n1+q+1, n1+c+1]; end
        b[e] = S0[r+1, n1+c+1]; b[h+e] = T0[r+1, n1+c+1]
    end
    _solve8!(nk, K, b, w.cp) || return false
    fill!(W, 0.0)                                                # LI: orthogonal, its first n2 columns span (-L; I)
    @inbounds for c in 0:n2-1
        for r in 0:n1-1; W[r+1, c+1] = -b[h+r*n2+c+1]; end
        W[n1+c+1, c+1] = 1.0
    end
    _qr4!(m, n2, W, LI, v)
    fill!(W, 0.0)                                                # IR: orthogonal, its last n1 rows span (I, R)
    @inbounds for c in 0:n1-1
        W[c+1, c+1] = 1.0
        for q in 0:n2-1; W[n1+q+1, c+1] = b[c*n2+q+1]; end
    end
    _qr4!(m, n1, W, Q, v)
    @inbounds for c in 0:m-1, r in 0:m-1; IR[(c+n2)%m+1, r+1] = Q[r+1, c+1]; end
    _mul4!(W, m, LI, S0, true, false); _mul4!(S, m, W, IR, false, true)
    _mul4!(W, m, LI, T0, true, false); _mul4!(T, m, W, IR, false, true)
    # triangularise T by RQ or by QR, whichever leaves the smaller block below in S
    SR, SQ, TQ, TR = w.SR, w.SQ, w.TQ, w.TR
    @inbounds for c in 1:m, r in 1:m; X[r, c] = T[m+1-c, m+1-r]; end
    _qr4!(m, m, X, V, v)                                         # T = TR Q1
    @inbounds for c in 1:m, r in 1:m; Q1[r, c] = V[m+1-c, m+1-r]; TR[r, c] = X[m+1-c, m+1-r]; end
    _mul4!(SR, m, S, Q1, false, true)
    _copy4!(TQ, T, m)
    _qr4!(m, m, TQ, V, v)                                        # T = V TQ
    _mul4!(SQ, m, V, S, true, false)
    nr, nq = _frob4(SR, n2+1:m, 1:n2), _frob4(SQ, n2+1:m, 1:n2)
    if nq <= nr && nq <= ta
        _copy4!(S, SQ, m); _copy4!(T, TQ, m)
        _mul4!(W, m, LI, V, false, false); _copy4!(LI, W, m)
    elseif nr < ta
        _copy4!(S, SR, m); _copy4!(T, TR, m)
        _mul4!(W, m, Q1, IR, false, false); _copy4!(IR, W, m)
    else
        return false
    end
    for (M, M0, tol) in ((S, S0, ta), (T, T0, tb))               # strong test
        _mul4!(W, m, LI, M, false, false); _mul4!(w.W2, m, W, IR, false, false)
        d = 0.0
        @inbounds for c in 1:m, r in 1:m; d += (M0[r, c] - w.W2[r, c])^2; end
        sqrt(d) <= tol || return false
    end
    @inbounds for c in 1:n2, r in n2+1:m; S[r, c] = 0.0; end
    # standard form of the 2 x 2 blocks: diagonal T
    @inbounds for (o, sz) in ((1, n2), (n2 + 1, n1))
        sz == 2 || continue
        csl, snl, csr, snr = _lagv2!(S, T, o, w.e)
        for c in 1:m
            if c < o || c > o + 1
                S[o, c], S[o+1, c] = _rot(S[o, c], S[o+1, c], csl, snl); T[o, c], T[o+1, c] = _rot(T[o, c], T[o+1, c], csl, snl)
            end
        end
        for r in 1:m
            if r < o || r > o + 1
                S[r, o], S[r, o+1] = _rot(S[r, o], S[r, o+1], csr, snr); T[r, o], T[r, o+1] = _rot(T[r, o], T[r, o+1], csr, snr)
            end
            LI[r, o], LI[r, o+1] = _rot(LI[r, o], LI[r, o+1], csl, snl)
        end
        for c in 1:m; IR[o, c], IR[o+1, c] = _rot(IR[o, c], IR[o+1, c], csr, snr); end
    end
    @inbounds for q in j+m+1:n                                   # the rest of the block rows: LI' *
        for M in (A, B)
            for c in 1:m
                t = 0.0
                for r in 1:m; t += LI[r, c] * M[j+r, q]; end
                v[c] = t
            end
            for c in 1:m; M[j+c, q] = v[c]; end
        end
    end
    _right4!(A, j, j, m, IR)
    _right4!(B, j, j, m, IR)
    _right4!(Z, n, j, m, IR)
    @inbounds for c in 1:m, r in 1:m; A[j+r, j+c] = S[r, c]; B[j+r, j+c] = r > c ? 0.0 : T[r, c]; end
    true
end

"dlagv2 on the 2 x 2 block of `(S, T)` that begins at `(o, o)`: the block in standard form, and the two rotations."
function _lagv2!(S, T, o::Int, e::Vector{Float64})
    n = Ref{_BlasInt}(4)
    csl, snl, csr, snr = Ref(0.0), Ref(0.0), Ref(0.0), Ref(0.0)
    at = (o - 1) * 4 + o
    GC.@preserve S T e ccall((LinearAlgebra.BLAS.@blasfunc(dlagv2_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
          (Ptr{Float64}, Ref{_BlasInt}, Ptr{Float64}, Ref{_BlasInt}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Float64}),
          pointer(S, at), n, pointer(T, at), n, pointer(e, 1), pointer(e, 3), pointer(e, 5), csl, snl, csr, snr)
    csl[], snl[], csr[], snr[]
end

"""
    _reorder_qz!(S, T, Z, c, ar, ai, be) -> sdim or -1

Move the eigenvalues of modulus below `c` to the top of the generalised Schur form `(S, T)` with right vectors `Z`; `ar`, `ai`, `be` are those
of dgges without ordering on entry, of the ordered pencil on return. -1: dgges with ordering has to decide.
"""
function _reorder_qz!(S::Matrix{Float64}, T::Matrix{Float64}, Z::Matrix{Float64}, c::Float64, ar::Vector{Float64}, ai::Vector{Float64}, be::Vector{Float64})
    n = size(S, 1)
    c2 = c * c
    sel(k) = @inbounds ar[k]^2 + ai[k]^2 < c2 * be[k] * be[k]
    ks = 0
    w = nothing
    k = 1
    @inbounds while k <= n
        pair = k < n && S[k+1, k] != 0
        nb = 1 + pair
        if sel(k) || (pair && sel(k + 1))
            here = k - 1                                          # positions before the block
            while here > ks
                na = here >= 2 && S[here, here-1] != 0 ? 2 : 1
                if na == 1 && nb == 1
                    _swap11!(S, T, Z, here) || return -1
                else
                    w === nothing && (w = _SwapWork())
                    _swapmn!(S, T, Z, here - na, na, nb, w::_SwapWork) || return -1
                end
                here -= na
                nb == 2 && S[here+2, here+1] == 0 && return -1    # the pair became two real eigenvalues
            end
            ks += nb
        end
        k += nb
    end
    k = 1
    @inbounds while k <= n
        if k < n && S[k+1, k] != 0
            s1, s2, w1, w2, wi = Ref(0.0), Ref(0.0), Ref(0.0), Ref(0.0), Ref(0.0)
            at = (k - 1) * n + k
            GC.@preserve S T ccall((LinearAlgebra.BLAS.@blasfunc(dlag2_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
                  (Ptr{Float64}, Ref{_BlasInt}, Ptr{Float64}, Ref{_BlasInt}, Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Float64}),
                  pointer(S, at), n, pointer(T, at), n, 2.2250738585072014e-308, s1, s2, w1, w2, wi)
            be[k], be[k+1], ar[k], ar[k+1], ai[k], ai[k+1] = s1[], s2[], w1[], w2[], wi[], -wi[]
            k += 2
        else
            if signbit(T[k, k])
                for j in k:n; S[k, j] = -S[k, j]; T[k, j] = -T[k, j]; end
            end
            ar[k] = S[k, k]; ai[k] = 0.0; be[k] = T[k, k]
            k += 1
        end
    end
    m = 0
    for k in 1:n                                                  # still in order? (dgges: info = n + 2)
        s = sel(k)
        s == (k <= ks) || return -1
        m += s
    end
    m
end
