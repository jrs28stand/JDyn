# Models solved when agents observe only some variables (Pearlman, Currie and Levine 1986): the numbers.
#
# Ported from pydyn (pydyn/partial_info.py), which follows matlab/partial_information/{PI_gensys,PI_gensys_singularC,PI_qzdiv,PI_qzswitch,
# disc_riccati_fast,PCL_Part_info_irf,PCL_Part_info_moments}.m and the solver part of dr1_PI.m of Dynare 7.2 (Copyright (C) 1993-2009 Christopher Sims,
# Copyright (C) 2006-2026 Dynare Team, GPL-3.0-or-later; written by George Perendia from notes by Joseph Pearlman), modified in 2026. The command, the
# files and the figures are in src/results_pinfo.jl; see docs/PARTIAL_INFORMATION.md.
#
# The model `A0 E_t y(t+1) + A1 y(t) = A2 y(t-1) + PSI eps(t)` is written in the state [eps(t); s(t-1); x(t-1); x(t)] with `y(t) = TT1 s(t) + TT2 x(t)`: x are
# the FL_RANK combinations of y whose expectations matter. `nmat` is the saddle path `E_t x(t+1) = -nmat z(t)`. A Kalman filter on the observed variables
# then gives what agents know.
#
# In Octave mode every step uses Octave's operations; otherwise Julia's do the same steps, with the SVD of the reference LAPACK where it is installed: the
# null space of A0 has no unique basis, and with the same routine the matrices of oo_.dr.PI_* come out in Dynare's.

"An `error()` of the m-files of the partial information solver (the message is Dynare's)."
struct PartialInfoError <: Exception
    msg::String
end
Base.showerror(io::IO, e::PartialInfoError) = print(io, e.msg)

# ------------------------------------------------------------------------------------------------- operators
"`A * B * C ...` from the left, a 1 x 1 matrix being a scalar as in MATLAB."
function _pi_mul(A::Matrix{Float64}, B::Matrix{Float64})
    octave_exact() && return Matrix{Float64}(omtimes(A, B))
    length(A) == 1 ? A[1] .* B : length(B) == 1 ? A .* B[1] : A * B
end
_pi_mul(A, B, C, D...) = _pi_mul(_pi_mul(A, B), C, D...)
"`A * B'` (dsyrk where both are the same variable, as Octave)."
_pi_mult(A::Matrix{Float64}, B::Matrix{Float64}) = octave_exact() ? Matrix{Float64}(omtimes(A, B; tb=true, same=A === B)) : _pi_mul(A, permutedims(B))
"`A' * B`"
_pi_tmul(A::Matrix{Float64}, B::Matrix{Float64}) = octave_exact() ? Matrix{Float64}(omtimes(A, B; ta=true)) : _pi_mul(permutedims(A), B)
function _pi_inv(A::Matrix{Float64})
    isempty(A) && return zeros(0, 0)
    octave_exact() && return oinv(A)
    F = lu(A; check=false)
    issuccess(F) ? inv(F) : fill(Inf, size(A))
end
"`A / B` with `B` square."
function _pi_rdiv(A::Matrix{Float64}, B::Matrix{Float64})
    (isempty(A) || isempty(B)) && return zeros(size(A, 1), size(B, 1))
    length(B) == 1 && return A ./ B[1]
    octave_exact() && return Matrix{Float64}(permutedims(omldivide(permutedims(B), permutedims(A))))
    F = lu(B; check=false)
    issuccess(F) ? A / F : A * pinv(B)
end
_pi_rcond(A::Matrix{Float64}) = isempty(A) ? Inf : octave_exact() ? orcond(A) : _rcond(A)
_pi_eye(n) = Matrix{Float64}(I, n, n)

"Octave's `svd(A)` without vectors: dgesvd with jobu = jobvt = 'N'."
function osvd_values(A::AbstractMatrix{Float64})
    a = Matrix{Float64}(A)
    m, n = size(a)
    k = min(m, n)
    k == 0 && return Float64[]
    ref_available() || return svdvals(a)
    s, u, vt, wq, info = zeros(k), zeros(1), zeros(1), zeros(1), Ref{Int32}(0)
    call(work, lwork) = ccall(_rsym(:dgesvd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI,
                                                       Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
                              UInt8('N'), UInt8('N'), m, n, a, m, s, u, 1, vt, 1, work, lwork, info, 1, 1)
    call(wq, -1)
    lw = max(1, Int(wq[1]))
    call(zeros(lw), lw)
    info[] == 0 || throw(LinearAlgebra.LAPACKException(Int(info[])))
    s
end
"`[U, S, V] = svd(A)`: `(U, s, V)`."
function _pi_svd(A::Matrix{Float64})
    isempty(A) && return _pi_eye(size(A, 1)), Float64[], _pi_eye(size(A, 2))
    U, s, Vt = osvd_full(A)
    Matrix{Float64}(U), s, Matrix{Float64}(permutedims(Vt))
end
function _pi_rank(A::Matrix{Float64})
    isempty(A) && return 0
    s = octave_exact() ? osvd_values(A) : svdvals(A)
    count(>(maximum(size(A)) * s[1] * eps()), s)
end
_pi_dmat(s::Vector{Float64}) = Matrix{Float64}(Diagonal(s))
"null.m of Octave 8.4"
function _pi_null(A::Matrix{Float64})
    n = size(A, 2)
    isempty(A) && return _pi_eye(n)
    if size(A, 1) > n                                           # svd (A, 0): the economy form only for more rows than columns
        _, s, Vt = osvd_econ(A)
        V = Matrix{Float64}(permutedims(Vt))
    else
        _, s, V = _pi_svd(A)
    end
    r = count(>(maximum(size(A)) * s[1] * eps()), s)
    Z = V[:, r+1:n]
    Z[abs.(Z) .< eps()] .= 0
    Z
end

# ---- complex matrices: the reference routines in Octave mode
"The product of two complex matrices by the reference zgemm."
function ozgemm(A::Matrix{ComplexF64}, B::Matrix{ComplexF64}, ta::Char='N')
    ref_available() || return ta == 'N' ? A * B : A' * B
    m, k = ta == 'N' ? size(A) : reverse(size(A))
    n = size(B, 2)
    k == size(B, 1) || throw(DimensionMismatch("operator *: nonconformant arguments (op1 is $(m)x$k, op2 is $(size(B, 1))x$n)"))
    C = zeros(ComplexF64, m, n)
    (m == 0 || n == 0 || k == 0) && return C
    ccall(_rsym(:zgemm_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, _BI, Ref{ComplexF64}, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ref{ComplexF64}, Ptr{ComplexF64}, _BI, Csize_t, Csize_t),
          UInt8(ta), UInt8('N'), m, n, k, 1.0 + 0im, A, size(A, 1), B, size(B, 1), 0.0 + 0im, C, m, 1, 1)
    C
end
_pi_zmul(A::Matrix{ComplexF64}, B::Matrix{ComplexF64}) = octave_exact() ? ozgemm(A, B) : A * B
"""
Octave's `inv(A)` of a complex square matrix: `1 / a` for a scalar, ztrtri for a triangular matrix, zgetrf and zgetri otherwise (Inf after a zero pivot). A
hermitian matrix with positive diagonal, for which Octave takes zpotrf, goes the LU way here.
"""
function ozinv(A::Matrix{ComplexF64})
    n = size(A, 1)
    n == 0 && return copy(A)
    n == 1 && return fill(A[1] == 0 ? complex(Inf) : _ocdiv(1.0, 0.0, real(A[1]), imag(A[1])), 1, 1)
    X = copy(A)
    info = Ref{Int32}(0)
    up, lo = istriu(X), istril(X)
    if all(i -> X[i, i] != 0, 1:n) && (up || lo)
        ccall(_rsym(:ztrtri_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{ComplexF64}, _BI, Ptr{Int32}, Csize_t, Csize_t), UInt8(up ? 'U' : 'L'), UInt8('N'), n, X, n, info, 1, 1)
        return X
    end
    ip = zeros(Int32, n)
    ccall(_rsym(:zgetrf_), Cvoid, (_BI, _BI, Ptr{ComplexF64}, _BI, Ptr{Int32}, Ptr{Int32}), n, n, X, n, ip, info)
    info[] == 0 || return fill(complex(Inf), n, n)
    wq = zeros(ComplexF64, 1)
    getri(work, lw) = ccall(_rsym(:zgetri_), Cvoid, (_BI, Ptr{ComplexF64}, _BI, Ptr{Int32}, Ptr{ComplexF64}, _BI, Ptr{Int32}), n, X, n, ip, work, lw, info)
    getri(wq, -1)
    lw = max(Int(real(wq[1])), 2n)
    getri(zeros(ComplexF64, lw), lw)
    X
end
"""
`[AA, BB, Q, Z] = qz(complex(A), complex(B))` of Octave 8.4 (qz.cc: zggbal 'P', the QR factorisation of `B`, zgghrd, zhgeqz, zggbak): `AA = Q A Z` and
`BB = Q B Z` upper triangular, eigenvalues not reordered.
"""
function oqz_complex(A::Matrix{ComplexF64}, B::Matrix{ComplexF64})
    n = size(A, 1)
    n == 0 && return copy(A), copy(B), copy(A), copy(B)
    a, b = copy(A), copy(B)
    ilo, ihi, info = Ref{Int32}(0), Ref{Int32}(0), Ref{Int32}(0)
    ls, rs, rwork = zeros(n), zeros(n), zeros(6n)
    ccall(_rsym(:zggbal_), Cvoid, (Ref{UInt8}, _BI, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Int32}, Csize_t),
          UInt8('P'), n, a, n, b, n, ilo, ihi, ls, rs, rwork, info, 1)
    tau, wq = zeros(ComplexF64, n), zeros(ComplexF64, 1)
    f = copy(b)
    geqrf(work, lw) = ccall(_rsym(:zgeqrf_), Cvoid, (_BI, _BI, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, Ptr{ComplexF64}, _BI, Ptr{Int32}), n, n, f, n, tau, work, lw, info)
    geqrf(wq, -1)
    lw = max(1, Int(real(wq[1])))
    geqrf(zeros(ComplexF64, lw), lw)
    b = triu(f)
    ungqr(work, lw) = ccall(_rsym(:zungqr_), Cvoid, (_BI, _BI, _BI, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, Ptr{ComplexF64}, _BI, Ptr{Int32}), n, n, n, f, n, tau, work, lw, info)
    ungqr(wq, -1)
    lw = max(1, Int(real(wq[1])))
    ungqr(zeros(ComplexF64, lw), lw)
    a = ozgemm(Matrix{ComplexF64}(f'), a)
    Q = ozgemm(Matrix{ComplexF64}(I, n, n), f)
    Z = Matrix{ComplexF64}(I, n, n)
    ccall(_rsym(:zgghrd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
          UInt8('V'), UInt8('V'), n, ilo, ihi, a, n, b, n, Q, n, Z, n, info, 1, 1)
    al, be, work = zeros(ComplexF64, n), zeros(ComplexF64, n), zeros(ComplexF64, n)
    ccall(_rsym(:zhgeqz_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, Ptr{ComplexF64}, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ptr{ComplexF64}, _BI, Ptr{Float64}, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
          UInt8('S'), UInt8('V'), UInt8('V'), n, ilo, ihi, a, n, b, n, al, be, Q, n, Z, n, work, n, rwork, info, 1, 1, 1)
    for (side, X) in (('L', Q), ('R', Z))
        ccall(_rsym(:zggbak_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{ComplexF64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
              UInt8('P'), UInt8(side), n, ilo, ihi, ls, rs, n, X, n, info, 1, 1)
    end
    a, b, Matrix{ComplexF64}(Q'), Z
end
_cabs(z::ComplexF64) = _ghypot(real(z), imag(z))

# ------------------------------------------------------------------------------------------------- PI_qzswitch.m, PI_qzdiv.m
_pi_over(v, r) = map(z -> complex(real(z) / r, imag(z) / r), v)
"`sqrt(v*v')` of a complex vector of two elements."
_pi_norm(v) = (s = 0.0; for z in v; s += real(z) * real(z) + imag(z) * imag(z); end; sqrt(s))

"PI_qzswitch.m: interchanges the diagonal elements `i` and `i+1` of the triangular pair, in place."
function _pi_qzswitch!(i::Int, A::Matrix{ComplexF64}, B::Matrix{ComplexF64}, Q::Matrix{ComplexF64}, Z::Matrix{ComplexF64})
    small = sqrt(eps()) * 10
    a, d, b, e = A[i, i], B[i, i], A[i, i+1], B[i, i+1]
    c, f = A[i+1, i+1], B[i+1, i+1]
    eye = ComplexF64[1 0; 0 1]
    if _cabs(c) < small && _cabs(f) < small
        _cabs(a) < small && return
        w = _pi_over((b, -a), _pi_norm((b, -a)))
        wz = ComplexF64[w[1] conj(w[2]); w[2] -conj(w[1])]
        xy = eye
    elseif _cabs(a) < small && _cabs(d) < small
        _cabs(c) < small && return
        wz = eye
        x = _pi_over((c, -b), _pi_norm((c, -b)))
        xy = ComplexF64[conj(x[2]) -conj(x[1]); x[1] x[2]]
    else
        w = (c * e - f * b, conj(c * d - f * a))
        x = (conj(b * d - e * a), conj(c * d - f * a))
        n, m = _pi_norm(w), _pi_norm(x)
        m < eps() * 100 && return
        w, x = _pi_over(w, n), _pi_over(x, m)
        wz = ComplexF64[w[1] w[2]; -conj(w[2]) conj(w[1])]
        xy = ComplexF64[x[1] x[2]; -conj(x[2]) conj(x[1])]
    end
    k = i:i+1
    A[k, :] = _pi_zmul(xy, A[k, :]); B[k, :] = _pi_zmul(xy, B[k, :])
    A[:, k] = _pi_zmul(A[:, k], wz); B[:, k] = _pi_zmul(B[:, k], wz)
    Z[:, k] = _pi_zmul(Z[:, k], wz)
    Q[k, :] = _pi_zmul(xy, Q[k, :])
    nothing
end
"PI_qzdiv.m: moves every pair with `|B(i,i)/A(i,i)| > stake` to the lower right corner, in place."
function _pi_qzdiv!(stake::Float64, A, B, Q, Z)
    n = size(A, 1)
    r = zeros(n)
    for i in 1:n
        x, y = _cabs(A[i, i]), _cabs(B[i, i])
        x < 1e-13 && (x = x - (x + y))
        r[i] = y / x
    end
    for i in n:-1:1
        m = 0
        for j in i:-1:1
            (r[j] > stake || r[j] < -0.1) && (m = j; break)
        end
        m == 0 && return
        for k in m:i-1
            _pi_qzswitch!(k, A, B, Q, Z)
            r[k], r[k+1] = r[k+1], r[k]
        end
    end
end

# ------------------------------------------------------------------------------------------------- PI_gensys.m, PI_gensys_singularC.m
"What dr1_PI.m stores in `dr`; `nmat` is nothing where the solver stopped (`eu` then tells why)."
struct PISolution
    G1pi::Matrix{Float64}
    impact::Matrix{Float64}
    nmat::Union{Nothing,Matrix{Float64}}
    TT1::Matrix{Float64}
    TT2::Matrix{Float64}
    gev::Matrix{ComplexF64}
    eu::Vector{Float64}
    FL_RANK::Int
    nunstab::Int
end

"""
`(singular, inv(C2))` as both functions decide it: `rcond(C2) < 1e-8`. `invert()` (not Dynare), called only for such a matrix that `rank` finds regular, tells whether to
invert it all the same, because PI_gensys_singularC.m, which goes by `rank`, would return it unchanged.
"""
function _pi_singular(C2::Matrix{Float64}, invert)
    _pi_rcond(C2) < 1e-8 && !(_pi_rank(C2) == size(C2, 1) && invert()) && return true, zeros(0, 0)
    iC = _pi_inv(C2)
    any(isinf, iC), iC
end

"PI_gensys_singularC.m: replaces the contemporaneous equations that do not determine s(t) by their expected lead."
function _pi_singular_c(C1in, C2in, C3in, C4in, C5in, F1, F2, F3, F4, F5, V01, V02, level::Int, invert)
    level += 1
    level > 100 && throw(PartialInfoError(" PI_gensys_singularC recurssion exceeeded its maximum of 100 iterations! "))
    mul, tmul = _pi_mul, _pi_tmul
    J0, K0, _ = _pi_svd(C2in)
    n = size(C2in, 1)
    J2 = J0[1:n, _pi_rank(_pi_dmat(K0))+1:n]
    J2C1 = tmul(J2, C1in)
    M = Matrix{Float64}(permutedims(_pi_null(J2C1)))
    iMJ = _pi_inv(vcat(M, J2C1))
    sm2, sm1 = size(M)
    M1, M2 = iMJ[1:sm1, 1:sm2], iMJ[1:sm1, sm2+1:end]
    rank_ = _pi_rank(M)
    C5 = vcat(C5in, mul(J2C1, F5))
    C4 = vcat(hcat(C4in, mul(C3in, M2)), hcat(mul(J2C1, F4), mul(J2C1, F3, M2)))
    C3 = vcat(mul(C3in, M1), mul(J2C1, F3, M1))
    C2 = vcat(hcat(C2in, mul(C1in, M2)), hcat(tmul(J2, C4in + mul(C1in, F2)), mul(tmul(J2, C3in + mul(C1in, F1)), M2)))
    C1 = vcat(mul(C1in, M1), mul(tmul(J2, C3in + mul(C1in, F1)), M1))
    F5 = mul(M, F5)
    F4 = hcat(mul(M, F4), mul(M, F3, M2))
    F3 = mul(M, F3, M1)
    F2 = hcat(mul(M, F2), mul(M, F1, M2))
    F1 = mul(M, F1, M1)
    V02 = hcat(V02, mul(V01, M2))
    V01 = mul(V01, M1)
    singular, iC = _pi_singular(C2, invert)
    singular && return _pi_singular_c(C1, C2, C3, C4, C5, F1, F2, F3, F4, F5, V01, V02, level, invert)
    C1, C3, C4, C5, F1, F2, F3, F4, F5, iC, rank_, V01, V02
end

"""
    pi_gensys(a0, a1, a2, PSI, nx; invert=()->false) -> PISolution

PI_gensys.m: the reduced form of `a0 E_t y(t+1) + a1 y(t) = a2 y(t-1) + PSI eps(t)`.
"""
function pi_gensys(a0::Matrix{Float64}, a1::Matrix{Float64}, a2::Matrix{Float64}, PSI::Matrix{Float64}, nx::Int; invert=() -> false)
    mul, tmul = _pi_mul, _pi_tmul
    n = size(a0, 1)
    U0, s0, V0 = _pi_svd(a0)
    r = _pi_rank(_pi_dmat(s0))
    U01, U02, V01, V02 = U0[:, 1:r], U0[:, r+1:end], V0[:, 1:r], V0[:, r+1:end]
    C1, C2, C3, C4 = mul(tmul(U02, a1), V01), mul(tmul(U02, a1), V02), mul(tmul(U02, a2), V01), mul(tmul(U02, a2), V02)
    C5 = tmul(U02, PSI)
    SU = _pi_mult(_pi_dmat(1.0 ./ s0[1:r]), U01)
    F1, F2, F3, F4 = mul(SU, a1, V01), mul(SU, a1, V02), mul(SU, a2, V01), mul(SU, a2, V02)
    F5 = mul(SU, PSI)
    singular, UAV = _pi_singular(C2, invert)
    if singular
        try
            C1, C3, C4, C5, F1, F2, F3, F4, F5, UAV, r, V01, V02 = _pi_singular_c(C1, C2, C3, C4, C5, F1, F2, F3, F4, F5, V01, V02, 0, invert)
        catch e
            e isa Union{PartialInfoError,DimensionMismatch,BoundsError,ArgumentError,LinearAlgebra.LAPACKException} || rethrow()        # any error of PI_gensys_singularC.m ends in this one
            throw(PartialInfoError("'UAVinv' undefined (the equations do not determine all variables)"))
        end
    end
    any(x -> isinf(x) || isnan(x), UAV) && throw(PartialInfoError("PI_gensys: Evading inversion of zero matrix UAVinv=inv(U02'*a1*V02)!"))
    G11, G12, G13 = mul(UAV, C4), mul(UAV, C3), mul(-UAV, C1)
    G31, G32, G33 = mul(-F2, G11) + F4, mul(-F2, G12) + F3, mul(-F2, G13) - F1
    P1 = mul(UAV, C5)
    P3 = mul(-F2, P1) + F5
    ns = n - r
    G1 = vcat(zeros(nx, nx + ns + 2r), hcat(P1, G11, G12, G13), hcat(zeros(r, nx + ns + r), _pi_eye(r)), hcat(P3, G31, G32, G33))
    impact = vcat(_pi_eye(nx), zeros(n + r, nx))
    N = n + r + nx
    all(isfinite, G1) || throw(PartialInfoError("qz: the reduced form has NaN or Inf elements"))
    if octave_exact()
        a, b, q, z = oqz_complex(Matrix{ComplexF64}(I, N, N), Matrix{ComplexF64}(G1))
    else
        F = schur(Matrix{ComplexF64}(I, N, N), Matrix{ComplexF64}(G1))
        a, b, q, z = Matrix{ComplexF64}(F.S), Matrix{ComplexF64}(F.T), Matrix{ComplexF64}(F.Q'), Matrix{ComplexF64}(F.Z)
    end
    small, div_, nunstab, zxz = 1e-6, 1.01, 0, false
    for i in 1:N
        aa, bb = _cabs(a[i, i]), _cabs(b[i, i])
        aa > 0 && 1 + small < bb / aa <= div_ && (div_ = 0.5 * (1 + bb / aa))
        bb > div_ * aa && (nunstab += 1)
        aa < small && bb < small && (zxz = true)
    end
    zxz || _pi_qzdiv!(div_, a, b, q, z)
    gev = hcat(diag(a), diag(b))
    (zxz || r != nunstab) && return PISolution(G1, impact, nothing, V02, V01, gev, [-2.0, -2.0], r, nunstab)
    z2 = Matrix{ComplexF64}(z[:, n+nx+1:end]')
    z12, z22 = z2[:, 1:n+nx], z2[:, n+nx+1:end]
    nmat = if octave_exact()
        any(x -> imag(x) != 0, z) ? real.(ozgemm(ozinv(z22), z12)) : mul(_pi_inv(real.(z22)), real.(z12))
    else
        LUz = lu(z22; check=false)
        isempty(z22) ? zeros(r, n + nx) : issuccess(LUz) ? real.(LUz \ z12) : fill(Inf, r, n + nx)
    end
    PISolution(G1, impact, nmat, V02, V01, gev, [1.0, 1.0], r, nunstab)
end

# ------------------------------------------------------------------------------------------------- disc_riccati_fast.m
"`Z = F Z F' - F Z D' inv(D Z D' + R) D Z F' + H` by the doubling algorithm."
function disc_riccati_fast(F::Matrix{Float64}, D::Matrix{Float64}, R::Matrix{Float64}, H::Matrix{Float64}, tol::Float64=1e-10)
    mul, mult, tmul = _pi_mul, _pi_mult, _pi_tmul
    P0, X0 = H, F
    Y0 = all(iszero, R) ? zeros(size(R)) : mul(_pi_rdiv(Matrix{Float64}(permutedims(D)), R), D)
    E = _pi_eye(size(P0, 1))
    matd, count_ = 1.0, 0
    while matd > tol && count_ < 100
        iPY = _pi_inv(E + mul(P0, Y0))
        XI = mul(X0, iPY)
        P1 = mult(mul(XI, P0), X0) + P0
        Y1 = mul(tmul(X0, Y0), iPY, X0) + Y0
        X0 = mul(XI, X0)
        matd = _seqsum2(abs.(P1 - P0))
        P0, Y0 = P1, Y1
        count_ += 1
    end
    count_ == 100 && throw(PartialInfoError("Riccati not converged fast enough!"))
    (P0 + permutedims(P0)) / 2
end

# ------------------------------------------------------------------------------------------------- PCL_Part_info_irf.m, PCL_Part_info_moments.m
"`Sigma_e^0.5` (Octave's xpow: eigenvectors, powers, inverse of the eigenvectors). Real part where a rounding error makes an eigenvalue negative."
function _pi_sqrt_covariance(S::Matrix{Float64})
    length(S) == 1 && return sqrt.(S)
    if !octave_exact()
        w, Q = issymmetric(S) ? eigen(Symmetric(S)) : eigen(S)
        return real.((Q .* transpose(sqrt.(complex.(w)))) * inv(Matrix(Q)))
    end
    w, Q = _aim_eig(S; vectors=true)
    p = ComplexF64[_occ(_ocpow(_ocn(real(x), imag(x)), 0.5)) for x in w]
    QD = ComplexF64[Q[i, j] * p[j] for i in axes(Q, 1), j in axes(Q, 2)]
    real.(ozgemm(QD, ozinv(Matrix{ComplexF64}(Q))))
end

"The Kalman filter of the agents: matrices of the state z = [eps; s(-1); x(-1)]."
struct PIFilter
    AA::Matrix{Float64}
    C::Matrix{Float64}                         # A11 - A12*nmat: the law of motion under full information
    PP::Matrix{Float64}
    PDPD::Matrix{Float64}                      # PP*DD'*inv(DD*PP*DD'+RR)*DD
    VV::Matrix{Float64}
    sd::Matrix{Float64}                        # Sigma_e^0.5
    scale::Float64                             # the variances are in this unit (1 in Dynare)
    zeroed::Vector{Tuple{Int,Int,Float64}}     # measurement (co)variances given and treated as zero
end

"""
M_.H (in the order of varobs) in the space of the `ny` rows of the measurement equation, of which the first `nobs` are in use. `as_is`: Dynare adds it to an ny x ny matrix as
it stands, which works for ny observed variables only; with one observed variable its variance goes to all elements of the matrix.
"""
function _pi_measurement(H::Matrix{Float64}, ny::Int, nobs::Int, as_is::Bool)
    if as_is
        length(H) > 1 && size(H) != (ny, ny) &&
            throw(PartialInfoError("operator +: nonconformant arguments (op1 is $(ny)x$(ny), op2 is $(size(H, 1))x$(size(H, 2))): Dynare 7.2 takes measurement errors only if every " *
                                   "endogenous variable is observed"))
        return length(H) == 1 ? fill(0.0 + H[1], ny, ny) : copy(H)
    end
    out = zeros(ny, ny)
    if length(H) > 1 || nobs == 1
        out[1:nobs, 1:nobs] .= length(H) == 1 ? H[1] : H
    end
    out
end

"Below this relative size of the smallest singular value of the block A22 rounding errors are visible in the results: their size is about 1e-16 divided by its square."
const PI_A22_SMALL = 1e-6
const PI_A22_MESSAGE = "the method divides by the block A22 of the reduced form (how expectations of the forward-looking variables depend on these variables today), which is singular in this model"
"The smallest singular value of A22 relative to the largest element of the rows [A21 A22]."
function _pi_a22_size(sol::PISolution)
    r = sol.FL_RANK
    r == 0 && return Inf
    rows = sol.G1pi[end-r+1:end, :]
    big = maximum(abs, rows)
    big == 0 ? 0.0 : svdvals(rows[:, end-r+1:end])[end] / big
end

# The filter without added measurement error (_pi_riccati_singular): a row of the measurement equation is left out if the standard deviation of its innovation is below the first
# fraction of the size of the terms it is made of, and a combination of rows if its eigenvalue in the correlation matrix of the innovations is below the second number (rounding
# errors give about 1e-15). Where the measurement errors cannot be used by the doubling algorithm, variances below the last fraction of the largest shock variance are zero.
const _PI_ROW_TOL, _PI_EIG_TOL, _PI_MAX_ITERATIONS, PI_NEGLIGIBLE_ERROR = 1e-10, 1e-13, 100000, 1e-10

"A generalised inverse of the innovation covariance `S` on its informative part (`ref`: the size of the terms of each row)."
function _pi_pinv_covariance(S::Matrix{Float64}, ref::Vector{Float64})
    out = zeros(size(S))
    d = Float64[sqrt(max(S[i, i], 0.0)) for i in axes(S, 1)]
    ok = findall(i -> d[i] > _PI_ROW_TOL * ref[i] && ref[i] > 0, eachindex(d))
    isempty(ok) && return out
    sc = d[ok] .* d[ok]'
    C = S[ok, ok] ./ sc
    F = eigen(Symmetric((C + C') / 2))
    keep = findall(>(_PI_EIG_TOL), F.values)
    V = F.vectors[:, keep]
    out[ok, ok] = (V ./ F.values[keep]') * V' ./ sc
    out
end

"""
`P = A (P - P D' S^+ D P) A' + Q` with `S = D P D' + R`, which may be singular, iterated from `Q` until it changes by rounding errors only: `(P, P D' S^+ D)`. The update is written
in Joseph's form, which keeps P positive semi-definite. (The doubling algorithm needs an invertible R or D Q D'; an observed predetermined variable has neither.)
"""
function _pi_riccati_singular(A, D, Q, R, ref)
    E = _pi_eye(size(Q, 1))
    function step(P)
        K = P * D' * _pi_pinv_covariance(D * P * D' + R, ref)
        L = E - K * D
        N = A * (L * P * L' + K * R * K') * A' + Q
        (N + N') / 2
    end
    P, best, since, extra, finite = copy(Q), Inf, 0, -1, true
    for n in 0:_PI_MAX_ITERATIONS-1
        N = step(P)
        all(isfinite, N) || (finite = false; break)
        big = maximum(abs, N; init=0.0)
        change = big == 0 ? 0.0 : maximum(abs, N - P; init=0.0) / big
        P = N
        if extra >= 0
            extra -= 1
            extra <= 0 && break
            continue
        end
        since = change < 0.5 * best ? 0 : since + 1
        best = min(best, change)
        (change == 0 || (best < 1e-12 && since >= 20)) && (extra = n + 1)        # as many again: parts with small variances, which the norm hides, may converge more slowly
    end
    ((extra < 0 && !(best < 1e-11)) || !finite) &&
        throw(PartialInfoError("the Riccati equation of the agents' Kalman filter did not converge: a unit or explosive root that the observed variables do not reveal, or observed " *
                               "variables that reveal the shocks only in the limit. A measurement error (options_.partial_information_measurement_error) may help"))
    P, P * D' * _pi_pinv_covariance(D * P * D' + R, ref) * D
end

"""
The same equation by the doubling algorithm, as Dynare writes it (`Z = P - Q`), where `D Q D' + R` is well enough conditioned to be inverted: `(P, P D' S^-1 D)`, else nothing. It needs
a measurement error on every observed variable; it converges fast also where the plain iteration crawls (a unit root that only noisy observations inform about).
"""
function _pi_riccati_doubling(A, D, Q, R)
    rr = D * Q * D' + R
    d = Float64[sqrt(max(rr[i, i], 0.0)) for i in axes(rr, 1)]
    (isempty(d) || !all(>(0), d)) && return nothing
    w = eigvals(Symmetric(rr ./ (d .* d')))
    w[1] > 1e-12 * w[end] || return nothing
    AQD = A * Q * D'
    G = AQD / rr
    H = A * Q * A' - G * AQD'
    for tol in (1e-14, 1e-10)
        P = try
            disc_riccati_fast(A - G * D, Matrix{Float64}(D), Matrix{Float64}(rr), (H + H') / 2, tol) + Q
        catch e
            e isa Union{PartialInfoError,LinearAlgebra.SingularException} || rethrow()
            continue
        end
        all(isfinite, P) && return P, P * D' * ((D * P * D' + R) \ D)
    end
    nothing
end

"The variances of the state after 1000 periods of `z = C z(-1) + u`, var u = Q."
function _pi_reachable(C, Q)
    V, X = Q, C
    for _ in 1:10
        V, X = V + X * V * X', X * X
    end
    Float64[isnan(v) ? 0.0 : isinf(v) ? floatmax() * sign(v) : v for v in diag(V)]
end

"""
The part the two m-files share. `obs`: observed variables; `H`: M_.H (0 for Dynare's responses, stoch_simul.m). `added`: variances of a measurement error to add, one for each observed
variable, for those that have none in `H`; nothing: none is given. `as_is`: see `_pi_measurement`.

`dynare` (Dynare 7.2's algorithm): without measurement errors and without `added` every row gets one of variance 1e-6, whatever the size of the shocks; the doubling algorithm stops at
an absolute 1e-10; `for_irf`: PCL_Part_info_irf.m multiplies by inverses where PCL_Part_info_moments.m divides. All entries of `added` must then be positive.

Otherwise variances are measured in units of the largest variance of a shock, nothing is added that was not asked for, observed variables that carry no information of their own are left
out (`_pi_riccati_singular`), and where everything is observed without error there is nothing to filter.
"""
function pi_agents_filter(sol::PISolution, obs::Vector{Int}, Sigma::Matrix{Float64}, H::Matrix{Float64}, for_irf::Bool; dynare::Bool=false, added=nothing, as_is::Bool=false)
    mul, mult = _pi_mul, _pi_mult
    G1, impact, nmat, r = sol.G1pi, sol.impact, sol.nmat::Matrix{Float64}, sol.FL_RANK
    nx, ny, ss = size(impact, 2), size(sol.TT1, 1), size(G1, 1)
    pd, nobs = ss - r, length(obs)
    sd = _pi_sqrt_covariance(Sigma)
    L1, L2 = zeros(size(sol.TT1)), zeros(size(sol.TT2))
    L1[1:nobs, :], L2[1:nobs, :] = sol.TT1[obs, :], sol.TT2[obs, :]
    MM1 = mul(impact, sd)[1:pd, :]
    U11 = mult(MM1, MM1)
    KK1 = ny > r ? mul(L1, G1[nx+1:ss-2r, :]) : zeros(ny, ss)
    K1, K2 = KK1[:, 1:pd], KK1[:, pd+1:end] + L2
    A11, A22, A12, A21 = G1[1:pd, 1:pd], G1[pd+1:end, pd+1:end], G1[1:pd, pd+1:end], G1[pd+1:end, 1:pd]
    C = A11 - mul(A12, nmat)
    RR = _pi_measurement(H, ny, nobs, as_is)
    if added !== nothing
        full = zeros(ny)
        full[1:nobs] = added
        dynare && (full[nobs+1:end] .= full[1])                 # rows that are zero: any variance does
        for i in 1:ny; RR[i, i] == 0 && (RR[i, i] += full[i]); end
    end
    VV = hcat(sol.TT1, sol.TT2)
    !dynare && length(unique(obs)) == ny && all(iszero, RR) && return PIFilter(C, C, U11, _pi_eye(pd), VV, sd, 1.0, [])
    _pi_a22_size(sol) == 0 && throw(PartialInfoError(PI_A22_MESSAGE))          # Dynare: Inf and NaN, then "nonconformant arguments"
    irfdiv = for_irf && dynare
    div_(X, Y) = irfdiv ? mul(X, _pi_inv(Y)) : _pi_rdiv(X, Y)
    BB, FF = irfdiv ? (mul(A12, _pi_inv(A22)), mul(K2, _pi_inv(A22))) : (_pi_rdiv(A12, A22), _pi_rdiv(K2, A22))
    QQ = U11
    AA = A11 - mul(BB, A21)
    DD = K1 - mul(FF, A21)
    if !dynare
        D, R = DD[1:nobs, :], RR[1:nobs, 1:nobs]
        scale = maximum(diag(QQ); init=0.0)
        scale == 0 && (scale = 1.0)
        QQ = QQ ./ scale
        solved = all(>(0), diag(R)) ? _pi_riccati_doubling(AA, D, QQ, R ./ scale) : nothing
        zeroed = Tuple{Int,Int,Float64}[]
        if solved === nothing
            terms = (abs.(K1) + abs.(FF) * abs.(A21))[1:nobs, :]
            ref = terms * sqrt.(abs.(_pi_reachable(C, QQ)))
            V = R ./ scale
            for j in 1:nobs, i in 1:nobs                        # beyond what the generalised inverse resolves
                abs(V[i, j]) < PI_NEGLIGIBLE_ERROR || continue
                V[i, j] != 0 && i <= j && push!(zeroed, (i, j, R[i, j]))
                V[i, j] = 0.0
            end
            solved = _pi_riccati_singular(AA, D, QQ, V, ref)
        end
        return PIFilter(AA, C, Matrix{Float64}(solved[1]), Matrix{Float64}(solved[2]), VV, sd, scale, zeroed)
    end
    added === nothing && all(iszero, RR) && (RR = _pi_eye(ny) .* 1.0e-6)
    AQDS = mult(mul(AA, QQ), DD)
    rr = mult(mul(DD, QQ), DD) + RR
    AQDQ = div_(AQDS, rr)
    ff = AA - mul(AQDQ, DD)
    hh = mult(mul(AA, QQ), AA) - mult(AQDQ, AQDS)
    PP = disc_riccati_fast(ff, DD, rr, hh) + QQ
    PDPD = mul(div_(mult(PP, DD), mult(mul(DD, PP), DD) + RR), DD)
    PIFilter(AA, C, PP, PDPD, VV, sd, 1.0, [])
end

"""
    pi_irf(sol, flt, shock, periods, impulse=nothing) -> (irfmat, irfst)

PCL_Part_info_irf.m: the responses of all variables (ny x periods+1, the last column zero) and of the state. The impulse is the diagonal element of Sigma_e^0.5 for `shock`; `impulse`
(not Dynare): the values of all shocks instead.
"""
function pi_irf(sol::PISolution, flt::PIFilter, shock::Int, periods::Int, impulse=nothing)
    mul = _pi_mul
    nx, r, ss = size(sol.impact, 2), sol.FL_RANK, size(sol.G1pi, 1)
    pd = ss - r
    IP = _pi_eye(pd) - flt.PDPD
    GG = [flt.C mul(flt.AA - flt.C, IP); zeros(pd, pd) mul(flt.AA, IP)]
    imp = vcat(sol.impact[1:pd, :], sol.impact[1:pd, :])
    irfmat, irfst = zeros(size(sol.TT1, 1), periods + 1), zeros(2pd, periods + 1)
    irfst[:, 1] = impulse === nothing ? flt.sd[shock, shock] .* imp[:, shock] : imp * impulse
    for j in 2:periods+1
        irfst[:, j] = mul(GG, irfst[:, j-1:j-1])
        irfmat[:, j-1] = mul(flt.VV, irfst[nx+1:pd, j:j])
    end
    irfmat, irfst
end

"The variables that load on a root of the law of motion of at least `modulus`, a unit root (disp_th_moments.m)."
function _pi_unit_root_rows(flt::PIFilter, modulus::Float64)
    U, _, k = _schur_unit_first(flt.C, modulus)
    n = size(flt.VV, 2)
    vec(any(abs.(flt.VV * U[end-n+1:end, 1:k]) .> 1e-11; dims=2))
end

"""
    pi_moments(sol, flt, ar, lyapunov, bad=nothing) -> (COV_YR0, diagCovYR0, [COV_YRk, k = 1..ar])

PCL_Part_info_moments.m, of all variables. `lyapunov(T, R, Q)`: Dynare's lyapunov_solver, which leaves unit roots out. `bad` (not Dynare's m-file): variables whose moments are NaN.
"""
function pi_moments(sol::PISolution, flt::PIFilter, ar::Int, lyapunov, bad=nothing)
    mul, mult = _pi_mul, _pi_mult
    pd, nn = size(flt.C, 1), size(flt.VV, 2)
    MSIG = lyapunov(flt.C, flt.C, mul(flt.PDPD, flt.PP))
    P = [flt.PP flt.PP; flt.PP flt.PP+MSIG]
    P = (P + permutedims(P)) / 2
    IP = _pi_eye(pd) - flt.PDPD
    GAM = [mul(flt.AA, IP) zeros(pd, pd); mul(flt.AA - flt.C, IP) flt.C]
    cov() = mult(mul(flt.VV, P[end-nn+1:end, end-nn+1:end]), flt.VV)
    C0 = cov()
    d = diag(C0)
    d[abs.(d) .< 1e-10] .= 0
    out = Matrix{Float64}[]
    for _ in 1:ar
        P = mul(GAM, P)
        push!(out, flt.scale != 1 ? cov() .* flt.scale : cov())
    end
    flt.scale != 1 && ((C0, d) = (C0 .* flt.scale, d .* flt.scale))
    if bad !== nothing
        for X in (C0, out...)
            X[bad, :] .= NaN; X[:, bad] .= NaN
        end
        d[bad] .= NaN
    end
    C0, d, out
end
