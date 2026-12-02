# Octave's dense linear algebra operator for operator: the netlib reference BLAS/LAPACK 3.12 that Octave 8.4 links on this system,
# called through ccall with the arguments Octave's liboctave passes. Julia's own `*`, `\`, `inv`, `cholesky` call OpenBLAS (blocked
# kernels with fused multiply-adds, its own getrf/potrf) or pick another algorithm (Julia's `\` of a dense symmetric matrix is an LU
# solve, Octave's a Cholesky one), so their results differ from Octave's in the last bits; an optimiser driven by finite
# differences turns such differences into other iterates. Follows pydyn's reflapack.py (GPL-3.0-or-later), which established
# Octave's choices by experiment.
#
#   omtimes(A, B; ta, tb, same)  Octave's xgemm: ddot / dgemv for vector results, dgemm otherwise, dsyrk ('U', mirrored) for X'*X
#                                and X*X' of one variable (`same`), scalar operands elementwise
#   omldivide(A, B)              A \ B (Matrix::solve): matrix-type probe (upper/lower triangular, symmetric with positive diagonal,
#                                full); dtrtrs; lower Cholesky dpotrf/dpocon/dpotrs with the LU fallback; dgetrf/dgecon/dgetrs;
#                                dgelsd (Octave's lssolve) after an exact zero pivot or for a non-square A
#   oinv(A)                      inv (A) (src/octave_la.jl for orders below 64)
#
# `ref_available()` says whether the libraries were found and pass a self-test (a 17 x 17 dgemm must be the sequential sum bit for
# bit, and no OpenBLAS/MKL/BLIS entry point may be reachable from liblapack); without them every caller keeps its Julia path. JDYN_REFLAPACK=0 disables the libraries, JDYN_REFLAPACK=<blas>:<lapack>
# names them. Where the reference path is cheap (the small matrices of optimisers' own bookkeeping) callers use it whenever it is
# available; where it costs time (the likelihood) it is used only in Octave mode, `octave_exact()` (off by default; on with
# JDYN_OCTAVE_EXACT=1 or `set_octave_exact!(true)`).

const _REFLIBS = Ref{Any}(nothing)          # (blas handle, lapack handle) | false; reset in __init__
const _REFSYMS = Dict{Symbol,Ptr{Cvoid}}()
const _OCTAVE_EXACT = Ref{Bool}(false)

function _reflib_candidates(name)
    out = String[]
    for d in ("/usr/lib/x86_64-linux-gnu/$name", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/lib/aarch64-linux-gnu/$name",
              "/usr/lib/aarch64-linux-gnu")
        p = joinpath(d, "lib$name.so.3")
        isfile(p) && push!(out, p)
    end
    out
end

# dlsym in the namespace of the handle (the library and its dependencies)
_reflib_sym(h::Ptr{Cvoid}, s) = ccall(:dlsym, Ptr{Cvoid}, (Ptr{Cvoid}, Cstring), h, String(s))

function _reflib_is_reference(h::Ptr{Cvoid})
    for s in (:openblas_get_config, :openblas_set_num_threads, :MKL_Get_Version, :mkl_get_version, :bli_init, :ATL_xerbla, :FLA_Init,
              :flexiblas_avail)
        _reflib_sym(h, s) == C_NULL || return false
    end
    true
end

# The reference liblapack is opened with dlmopen in a namespace of its own: in the process's base namespace its dependency
# `libblas.so.3` can bind to another BLAS already loaded under that name (the conda Julia's lib/ holds an OpenBLAS called
# libblas.so.3, which JDyn's k-order library loads), so LAPACK's internal products would not be the reference ones. In the new
# namespace the dependency is found by the system's search (ld.so.cache: the reference libblas.so.3). BLAS entry points are taken
# from the same handle (liblapack's dependency).
function _reflibs()
    r = _REFLIBS[]
    r === nothing || return r
    _REFLIBS[] = false
    empty!(_REFSYMS)
    env = get(ENV, "JDYN_REFLAPACK", "")
    env == "0" && return false
    Sys.islinux() || return false
    try
        lp = occursin(":", env) ? [String(split(env, ":")[2])] : _reflib_candidates("lapack")
        hl = C_NULL
        for p in lp
            h = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, p, 1)      # LM_ID_NEWLM, glibc RTLD_LAZY
            h == C_NULL && continue
            if _reflib_is_reference(h) && _reflib_sym(h, :dgges_) != C_NULL && _reflib_sym(h, :dgemm_) != C_NULL
                hl = h; break
            end
        end
        hl == C_NULL && return false
        _REFLIBS[] = (hl, hl)
        A = [sin(1.7 * i + 0.3 * j) for i in 1:17, j in 1:17]; B = [cos(0.9 * i - 1.1 * j) for i in 1:17, j in 1:17]
        _rdgemm('N', 'N', A, B) == _gemm(A, B) || (_REFLIBS[] = false)
    catch
        _REFLIBS[] = false
    end
    _REFLIBS[]
end

"Whether the reference BLAS/LAPACK (what Octave links here) are loaded and pass the self-test."
ref_available() = _reflibs() !== false

"Octave mode: the likelihood and the solution take Octave's arithmetic (needs `ref_available()`); off by default."
octave_exact() = _OCTAVE_EXACT[] && ref_available()

"Turn Octave mode on or off for the session; returns the previous setting."
function set_octave_exact!(on::Bool)
    prev = _OCTAVE_EXACT[]
    _OCTAVE_EXACT[] = on
    (on && !ref_available()) && @warn "Octave mode requested but the reference BLAS/LAPACK are not available: Julia's linear algebra is used"
    prev
end

_init_octave_exact!() = (_REFLIBS[] = nothing; empty!(_REFSYMS);
    _OCTAVE_EXACT[] = lowercase(strip(get(ENV, "JDYN_OCTAVE_EXACT", "0"))) ∉ ("", "0", "false", "no", "off"))

function _rsym(s::Symbol)
    p = get(_REFSYMS, s, C_NULL)
    p != C_NULL && return p
    libs = _reflibs()
    libs === false && error("reference BLAS/LAPACK not available")
    q = _reflib_sym(libs[2], s)
    q == C_NULL && error("reference BLAS/LAPACK: no symbol $s")
    _REFSYMS[s] = q
end

const _BI = Ref{Int32}      # by-reference Fortran integer
const _BD = Ref{Float64}

# ------------------------------------------------------------------------------------------ BLAS
function _rdgemm(ta::Char, tb::Char, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    A = Matrix{Float64}(A); B = Matrix{Float64}(B)
    m = ta == 'T' ? size(A, 2) : size(A, 1)
    k = ta == 'T' ? size(A, 1) : size(A, 2)
    n = tb == 'T' ? size(B, 1) : size(B, 2)
    C = zeros(m, n)
    (m == 0 || n == 0) && return C
    ccall(_rsym(:dgemm_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, _BI, _BD, Ptr{Float64}, _BI, Ptr{Float64}, _BI, _BD, Ptr{Float64}, _BI, Csize_t, Csize_t),
          UInt8(ta), UInt8(tb), m, n, k, 1.0, A, max(1, size(A, 1)), B, max(1, size(B, 1)), 0.0, C, max(1, m), 1, 1)
    C
end

function _rdgemv(t::Char, A::AbstractMatrix{Float64}, x::AbstractVector{Float64})
    A = Matrix{Float64}(A); x = Vector{Float64}(x)
    m, n = size(A)
    y = zeros(t == 'T' ? n : m)
    isempty(y) && return y
    ccall(_rsym(:dgemv_), Cvoid, (Ref{UInt8}, _BI, _BI, _BD, Ptr{Float64}, _BI, Ptr{Float64}, _BI, _BD, Ptr{Float64}, _BI, Csize_t),
          UInt8(t), m, n, 1.0, A, max(1, m), x, 1, 0.0, y, 1, 1)
    y
end

function _rddot(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    x = Vector{Float64}(x); y = Vector{Float64}(y)
    ccall(_rsym(:ddot_), Float64, (_BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI), length(x), x, 1, y, 1)
end

"A*A' (t = 'N') or A'*A (t = 'T'): Octave's xgemm for one variable on both sides: the upper triangle from dsyrk, mirrored."
function _rdsyrk_upper(t::Char, A::AbstractMatrix{Float64})
    A = Matrix{Float64}(A)
    n = t == 'N' ? size(A, 1) : size(A, 2)
    k = t == 'N' ? size(A, 2) : size(A, 1)
    C = zeros(n, n)
    n == 0 && return C
    ccall(_rsym(:dsyrk_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, _BD, Ptr{Float64}, _BI, _BD, Ptr{Float64}, _BI, Csize_t, Csize_t),
          UInt8('U'), UInt8(t), n, k, 1.0, A, max(1, size(A, 1)), 0.0, C, max(1, n), 1, 1)
    for j in 1:n, i in 1:j-1
        C[j, i] = C[i, j]
    end
    C
end

"""
    omtimes(A, B; ta=false, tb=false, same=false)

Octave's `op(A) * op(B)` (`ta`/`tb`: the operand is transposed, as in `A' * B`); `same` marks one variable on both sides
(`X' * X`, `X * X'`), which Octave computes with dsyrk. Vectors are columns.
"""
function omtimes(A::AbstractVecOrMat{Float64}, B::AbstractVecOrMat{Float64}; ta::Bool=false, tb::Bool=false, same::Bool=false)
    Am = A isa AbstractVector ? reshape(A, :, 1) : A
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    if length(Am) == 1 || length(Bm) == 1                       # scalar operand: elementwise
        Ae = ta ? permutedims(Am) : Am; Be = tb ? permutedims(Bm) : Bm
        return length(Ae) == 1 ? Ae[1] .* Be : Ae .* Be[1]
    end
    a_nr, a_nc = ta ? reverse(size(Am)) : size(Am)
    b_nr, b_nc = tb ? reverse(size(Bm)) : size(Bm)
    a_nc == b_nr || throw(DimensionMismatch("operator *: nonconformant arguments (op1 is $(a_nr)x$(a_nc), op2 is $(b_nr)x$(b_nc))"))
    (a_nr == 0 || a_nc == 0 || b_nc == 0) && return zeros(a_nr, b_nc)
    ref_available() || return (ta ? Am' : Am) * (tb ? Bm' : Bm)
    same && a_nr == b_nc && ta != tb && return _rdsyrk_upper(ta ? 'T' : 'N', Am)
    if b_nc == 1
        a_nr == 1 && return fill(_rddot(vec(Am), vec(Bm)), 1, 1)
        return reshape(_rdgemv(ta ? 'T' : 'N', Am, vec(Bm)), :, 1)
    end
    a_nr == 1 && return reshape(_rdgemv(tb ? 'N' : 'T', Bm, vec(Am)), 1, :)
    _rdgemm(ta ? 'T' : 'N', tb ? 'T' : 'N', Am, Bm)
end

# ------------------------------------------------------------------------------------------ LAPACK and Octave's solve
"Octave's matrix_real_probe: :upper, :lower, :hermitian (exactly symmetric, positive diagonal, a_ij^2 < a_ii a_jj), :full, :rectangular."
function omatrix_type(A::AbstractMatrix{Float64})
    nr, nc = size(A)
    nr == nc || return :rectangular
    nz = all(i -> A[i, i] != 0, 1:nc)
    herm = all(i -> A[i, i] > 0, 1:nc)
    (nz || herm) || return :full
    if nz
        lowerzero = all(A[i, j] == 0 for j in 1:nc for i in j+1:nc)
        lowerzero && return :upper
        upperzero = all(A[i, j] == 0 for j in 1:nc for i in 1:j-1)
        upperzero && return :lower
    end
    if herm
        ok = true
        for j in 1:nc, i in 1:j-1
            (A[i, j] == A[j, i] && A[i, j] * A[i, j] < A[i, i] * A[j, j]) || (ok = false; break)
        end
        ok && return :hermitian
    end
    :full
end

"Octave's norm1: the largest column sum of absolute values (sums from the first row to the last)."
function onorm1(A::AbstractMatrix{Float64})
    an = 0.0
    for j in axes(A, 2)
        s = 0.0
        for i in axes(A, 1)
            s += abs(A[i, j])
        end
        isfinite(s) || return s
        an = max(an, s)
    end
    an
end

function _rgetrf(A::AbstractMatrix{Float64})
    LU = Matrix{Float64}(A); n = size(LU, 1)
    ipiv = zeros(Int32, n); info = Ref{Int32}(0)
    ccall(_rsym(:dgetrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}), n, n, LU, max(1, n), ipiv, info)
    LU, ipiv, Int(info[])
end

function _rgecon(LU::Matrix{Float64}, anorm::Float64)
    n = size(LU, 1); rc = Ref(0.0); info = Ref{Int32}(0)
    ccall(_rsym(:dgecon_), Cvoid, (Ref{UInt8}, _BI, Ptr{Float64}, _BI, _BD, Ptr{Float64}, Ptr{Float64}, Ptr{Int32}, Ptr{Int32}, Csize_t),
          UInt8('1'), n, LU, max(1, n), anorm, rc, zeros(4n), zeros(Int32, n), info, 1)
    rc[]
end

function _rpotrf(A::AbstractMatrix{Float64}, uplo::Char)
    L = Matrix{Float64}(A); n = size(L, 1); info = Ref{Int32}(0)
    ccall(_rsym(:dpotrf_), Cvoid, (Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t), UInt8(uplo), n, L, max(1, n), info, 1)
    L, Int(info[])
end

function _rpocon(L::Matrix{Float64}, uplo::Char, anorm::Float64)
    n = size(L, 1); rc = Ref(0.0); info = Ref{Int32}(0)
    ccall(_rsym(:dpocon_), Cvoid, (Ref{UInt8}, _BI, Ptr{Float64}, _BI, _BD, Ptr{Float64}, Ptr{Float64}, Ptr{Int32}, Ptr{Int32}, Csize_t),
          UInt8(uplo), n, L, max(1, n), anorm, rc, zeros(3n), zeros(Int32, n), info, 1)
    rc[]
end

function _rtrcon(A::AbstractMatrix{Float64}, uplo::Char)
    A = Matrix{Float64}(A); n = size(A, 1); rc = Ref(0.0); info = Ref{Int32}(0)
    ccall(_rsym(:dtrcon_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{Int32}, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
          UInt8('1'), UInt8(uplo), UInt8('N'), n, A, max(1, n), rc, zeros(3n), zeros(Int32, n), info, 1, 1, 1)
    rc[]
end

"Octave's Matrix::lssolve: dgelsd with rcond = -1 and the workspace as Octave sizes it."
function _rlssolve(A0::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    A = Matrix{Float64}(A0)
    m, n = size(A); nrhs = size(B, 2)
    ldb = max(1, m, n)
    Bw = zeros(ldb, nrhs); Bw[1:m, :] = B
    minmn = min(m, n)
    s = zeros(max(1, minmn)); rank = Ref{Int32}(0); info = Ref{Int32}(0)
    smlsiz = 25
    nlvl = minmn > 0 ? max(0, floor(Int, log2(minmn / (smlsiz + 1.0))) + 1) : 0
    liwork = max(1, 3 * minmn * nlvl + 11 * minmn)
    iwork = zeros(Int32, liwork)
    wq = zeros(1)
    f = _rsym(:dgelsd_)
    ccall(f, Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BD, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}),
          m, n, nrhs, copy(A), max(1, m), copy(Bw), ldb, copy(s), -1.0, rank, wq, -1, iwork, info)
    lwork = max(1, Int(wq[1]))
    ccall(f, Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BD, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}),
          m, n, nrhs, A, max(1, m), Bw, ldb, s, -1.0, rank, zeros(lwork), lwork, iwork, info)
    Bw[1:n, :]
end

"""
    omldivide(A, B) -> X

Octave's `A \\ B` (Matrix::solve), operation for operation; a singular matrix draws no warning here (Octave warns). Falls back to
`_octave_solve` (Julia's `\\`) when the reference libraries are not available.
"""
function omldivide(A::AbstractMatrix{Float64}, B::AbstractVecOrMat{Float64})
    isvec = B isa AbstractVector
    Bm = isvec ? reshape(Vector{Float64}(B), :, 1) : Matrix{Float64}(B)
    out(X) = isvec ? vec(X) : X
    length(A) == 1 && return out(Bm ./ A[1])
    ref_available() || return out(_octave_solve(A, Bm))
    n = size(A, 1)
    size(A, 1) == size(A, 2) || return out(_rlssolve(A, Bm))
    size(Bm, 1) == n || throw(DimensionMismatch("operator \\: nonconformant arguments"))
    nrhs = size(Bm, 2)
    t = omatrix_type(A)
    if t === :upper || t === :lower
        Af = Matrix{Float64}(A); X = copy(Bm); info = Ref{Int32}(0)
        ccall(_rsym(:dtrtrs_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
              UInt8(t === :upper ? 'U' : 'L'), UInt8('N'), UInt8('N'), n, nrhs, Af, max(1, n), X, max(1, n), info, 1, 1, 1)
        return out(X)
    end
    anorm = onorm1(Matrix{Float64}(A))
    if t === :hermitian
        L, info = _rpotrf(A, 'L')
        if info == 0
            X = copy(Bm); inf2 = Ref{Int32}(0)
            ccall(_rsym(:dpotrs_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
                  UInt8('L'), n, nrhs, L, max(1, n), X, max(1, n), inf2, 1)
            return out(X)
        end
    end
    LU, ipiv, info = _rgetrf(A)
    info != 0 && return out(_rlssolve(A, Bm))
    X = copy(Bm); inf2 = Ref{Int32}(0)
    ccall(_rsym(:dgetrs_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
          UInt8('N'), n, nrhs, LU, max(1, n), ipiv, X, max(1, n), inf2, 1)
    out(X)
end

"""
    oinv(A) -> Matrix

Octave's `inv (A)` (matrix-type probe; Cholesky/dpotri for a symmetric matrix with positive diagonal, LU/dgetri otherwise; a
singular matrix gives Inf, as Octave): src/octave_la.jl for orders below 64, Julia's `inv` above.
"""
function oinv(A::AbstractMatrix{Float64})
    n = size(A, 1)
    n == 1 && return fill(1.0 / A[1], 1, 1)
    all(isfinite, A) || return fill(NaN, size(A))
    n < _OLA_KMAX + 1 || return inv(A)
    iA = octave_inv_det_rcond(A, true)[3]
    iA === nothing ? fill(Inf, size(A)) : iA
end
