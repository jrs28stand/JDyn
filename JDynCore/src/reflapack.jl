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
# the operands as the Fortran routines read them: a Matrix{Float64} is passed as it is (BLAS does not write to its inputs), anything else
# is copied into one
_rd_dense(A::Matrix{Float64}) = A
_rd_dense(A::AbstractMatrix{Float64}) = Matrix{Float64}(A)
_rd_dense(x::Vector{Float64}) = x
_rd_dense(x::AbstractVector{Float64}) = Vector{Float64}(x)

function _rdgemm(ta::Char, tb::Char, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    A = _rd_dense(A); B = _rd_dense(B)
    m = ta == 'T' ? size(A, 2) : size(A, 1)
    n = tb == 'T' ? size(B, 1) : size(B, 2)
    C = Matrix{Float64}(undef, m, n)          # the reference dgemm with beta = 0 sets C to zero before accumulating (also for k = 0)
    (m == 0 || n == 0) && return C
    _rdgemm!(C, ta, tb, A, B)
end

"""
`C = op(A) * op(B)` by the reference dgemm (beta = 0) into `C`, for operands with unit row stride (a Matrix or a view of whole columns
of one, passed with its leading dimension: no copy). `C` must not share memory with `A` or `B`.
"""
function _rdgemm!(C::StridedMatrix{Float64}, ta::Char, tb::Char, A::StridedMatrix{Float64}, B::StridedMatrix{Float64})
    m = ta == 'T' ? size(A, 2) : size(A, 1)
    k = ta == 'T' ? size(A, 1) : size(A, 2)
    n = tb == 'T' ? size(B, 1) : size(B, 2)
    size(C) == (m, n) || throw(DimensionMismatch("_rdgemm!: C is $(size(C)), op(A) * op(B) is ($m, $n)"))
    (m == 0 || n == 0) && return C
    (stride(A, 1) == 1 && stride(B, 1) == 1 && stride(C, 1) == 1) || throw(ArgumentError("_rdgemm!: operands need unit row stride"))
    lda = max(1, size(A, 2) > 1 ? stride(A, 2) : size(A, 1)); ldb = max(1, size(B, 2) > 1 ? stride(B, 2) : size(B, 1))
    ldc = max(1, size(C, 2) > 1 ? stride(C, 2) : size(C, 1))
    GC.@preserve A B C ccall(_rsym(:dgemm_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, _BI, _BD, Ptr{Float64}, _BI, Ptr{Float64}, _BI, _BD, Ptr{Float64}, _BI, Csize_t, Csize_t),
          UInt8(ta), UInt8(tb), m, n, k, 1.0, pointer(A), lda, pointer(B), ldb, 0.0, pointer(C), ldc, 1, 1)
    C
end

function _rdgemv(t::Char, A::AbstractMatrix{Float64}, x::AbstractVector{Float64})
    A = _rd_dense(A); x = _rd_dense(x)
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

Octave's `A \\ B` (Matrix::solve), operation for operation. Octave's warning for a singular matrix ("matrix singular to machine
precision", with ", rcond = ..." when the condition estimate is what flagged it) goes to `warn(rcond_or_nothing)` when that is given (it
costs the condition estimate of the triangular and LU routes); the result is Octave's (the solution of the factorisation when only the
estimate is negligible, the minimum-norm least-squares solution after an exact zero pivot). Falls back to `_octave_solve` (Julia's
`\\`) when the reference libraries are not available.
"""
function omldivide(A::AbstractMatrix{Float64}, B::AbstractVecOrMat{Float64}; warn=nothing)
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
        if warn !== nothing
            rc = _rtrcon(A, t === :upper ? 'U' : 'L')
            (rc + 1.0 == 1.0 || isnan(rc)) && warn(rc)
        end
        return out(X)
    end
    anorm = onorm1(Matrix{Float64}(A))
    if t === :hermitian
        L, info = _rpotrf(A, 'L')
        # a Cholesky factor whose condition estimate is negligible (rcond + 1 == 1) sends Octave's fsolve to the LU route (checked
        # against Octave 8.4 on a singular outer-product Hessian of newrat: the result is the LU solution, not the Cholesky one)
        if info == 0 && (rc = _rpocon(L, 'L', anorm); !(rc + 1.0 == 1.0 || isnan(rc)) || (warn !== nothing && (warn(rc); false)))
            X = copy(Bm); inf2 = Ref{Int32}(0)
            ccall(_rsym(:dpotrs_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
                  UInt8('L'), n, nrhs, L, max(1, n), X, max(1, n), inf2, 1)
            return out(X)
        end
    end
    LU, ipiv, info = _rgetrf(A)
    if info != 0
        warn === nothing || warn(nothing)
        return out(_rlssolve(A, Bm))
    end
    if warn !== nothing
        rc = _rgecon(LU, anorm)
        (rc + 1.0 == 1.0 || isnan(rc)) && warn(rc)
    end
    X = copy(Bm); inf2 = Ref{Int32}(0)
    ccall(_rsym(:dgetrs_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
          UInt8('N'), n, nrhs, LU, max(1, n), ipiv, X, max(1, n), inf2, 1)
    out(X)
end

"""
    omrdivide(C, A; warn=nothing) -> X

Octave's `C / A` (xdiv.cc: `A.solve (typ, C.', info, rcond, ..., blas_trans)'`): a triangular `A` is solved with dtrtrs 'T' on A itself,
every other type through the transposed matrix, `(A.' \\ C.').'` by `omldivide`.
"""
function omrdivide(C::AbstractMatrix{Float64}, A::AbstractMatrix{Float64}; warn=nothing)
    n = size(A, 1)
    if length(A) != 1 && n == size(A, 2) && ref_available() && size(C, 2) == n
        t = omatrix_type(A)
        if t === :upper || t === :lower
            Ct = Matrix{Float64}(permutedims(C)); Af = Matrix{Float64}(A); info = Ref{Int32}(0)
            ccall(_rsym(:dtrtrs_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
                  UInt8(t === :upper ? 'U' : 'L'), UInt8('T'), UInt8('N'), n, size(Ct, 2), Af, max(1, n), Ct, max(1, n), info, 1, 1, 1)
            if warn !== nothing
                rc = _rtrcon(A, t === :upper ? 'U' : 'L')
                (rc + 1.0 == 1.0 || isnan(rc)) && warn(rc)
            end
            return Matrix{Float64}(permutedims(Ct))
        end
    end
    Matrix{Float64}(permutedims(omldivide(Matrix{Float64}(permutedims(A)), Matrix{Float64}(permutedims(C)); warn=warn)))
end

"""
    oinv(A) -> Matrix

Octave's `inv (A)` (matrix-type probe; Cholesky/dpotri for a symmetric matrix with positive diagonal, LU/dgetri otherwise; a
singular matrix gives Inf, as Octave): src/octave_la.jl for orders below 64, Julia's `inv` above.
"""
function oinv(A::AbstractMatrix{Float64})
    n = size(A, 1)
    n == 0 && return zeros(0, 0)
    n == 1 && return fill(1.0 / A[1], 1, 1)
    # Octave 8.4 (checked): inv of a matrix with a NaN is all NaN, with an Inf (and no NaN) all Inf (rcond 0)
    all(isfinite, A) || return fill(any(isnan, A) ? NaN : Inf, size(A))
    n < _OLA_KMAX + 1 || return inv(A)
    if _ola_classify(A) === :lower && ref_available()
        # Matrix::inverse: a lower triangular matrix goes to tinverse (dtrtri 'L'), not to the LU route of octave_inv_det_rcond (checked against Octave 8.4)
        X = Matrix(LowerTriangular(A)); info = Ref{Int32}(0)
        ccall(_rsym(:dtrtri_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
              UInt8('L'), UInt8('N'), n, X, max(1, n), info, 1, 1)
        info[] == 0 && return X
        return fill(Inf, size(A))
    end
    iA = octave_inv_det_rcond(A, true)[3]
    iA === nothing ? fill(Inf, size(A)) : iA
end

"Octave's rcond (A): dtrcon for a triangular matrix, lower Cholesky + dpocon for a symmetric one with positive diagonal, else LU + dgecon."
function orcond(A::AbstractMatrix{Float64})
    length(A) == 1 && return (v = A[1]; v == 0 ? 0.0 : (isfinite(v) ? 1.0 : 0.0))
    t = omatrix_type(A)
    (t === :upper || t === :lower) && return _rtrcon(A, t === :upper ? 'U' : 'L')
    anorm = onorm1(Matrix{Float64}(A))
    if t === :hermitian
        L, info = _rpotrf(A, 'L')
        info == 0 && return _rpocon(L, 'L', anorm)
    end
    LU, ipiv, info = _rgetrf(A)
    info != 0 && return 0.0
    _rgecon(LU, anorm)
end

"`A' \\ B` with A declared upper triangular (`matrix_type (A, 'upper')`, then a transposed solve): dtrtrs 'U', 'T'."
function omldivide_upper_trans(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    n = size(A, 1); X = Matrix{Float64}(B); info = Ref{Int32}(0)
    ccall(_rsym(:dtrtrs_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
          UInt8('U'), UInt8('T'), UInt8('N'), n, size(X, 2), Matrix{Float64}(A), max(1, n), X, max(1, n), info, 1, 1, 1)
    X
end

"Full Q of `[Q, R] = qr (A)`: dgeqrf + dorgqr with Octave's workspace queries."
function oqr_q(A::AbstractMatrix{Float64})
    m, n = size(A)
    af = zeros(m, max(m, n)); af[:, 1:n] = A
    af = m > n ? af[:, 1:m] : af[:, 1:n]
    minmn = min(m, n); tau = zeros(max(1, minmn)); info = Ref{Int32}(0)
    if m > 0
        wq = zeros(1)
        ccall(_rsym(:dgeqrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, n, af, m, tau, wq, -1, info)
        lw = max(1, Int(wq[1]))
        ccall(_rsym(:dgeqrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, n, af, m, tau, zeros(lw), lw, info)
    end
    q = m >= n ? af : af[:, 1:m]
    k = size(q, 2)
    if m > 0
        wq = zeros(1)
        ccall(_rsym(:dorgqr_), Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, k, minmn, q, m, tau, wq, -1, info)
        lw = max(1, Int(wq[1]))
        ccall(_rsym(:dorgqr_), Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, k, minmn, q, m, tau, zeros(lw), lw, info)
    end
    q
end

"R of `[Q, R] = qr (A, 0)` (economy size): the upper triangle left by dgeqrf with Octave's workspace query."
function oqr_r(A::AbstractMatrix{Float64})
    m, n = size(A)
    af = Matrix{Float64}(A)
    minmn = min(m, n); tau = zeros(max(1, minmn)); info = Ref{Int32}(0)
    if m > 0 && n > 0
        wq = zeros(1)
        ccall(_rsym(:dgeqrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, n, af, m, tau, wq, -1, info)
        lw = max(1, Int(wq[1]))
        ccall(_rsym(:dgeqrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, n, af, m, tau, zeros(lw), lw, info)
    end
    triu(af[1:minmn, 1:n])                          # (a wide A: minmn x n, upper trapezoidal)
end

"`[U, S] = schur (A)` of a real square matrix: dgeesx with jobvs 'V', no ordering, sense 'N', lwork = 8n (Octave's schur)."
function oschur(A::AbstractMatrix{Float64})
    S = Matrix{Float64}(A); n = size(S, 1)
    U = zeros(n, n); wr = zeros(n); wi = zeros(n); lw = max(1, 8n)
    sdim = Ref{Int32}(0); info = Ref{Int32}(0); rce = Ref(0.0); rcv = Ref(0.0)
    ccall(_rsym(:dgeesx_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ptr{Cvoid}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, Ptr{Float64},
                                   Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}, _BI, Ptr{Int32}, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
          UInt8('V'), UInt8('N'), C_NULL, UInt8('N'), n, S, max(1, n), sdim, wr, wi, U, max(1, n), rce, rcv, zeros(lw), lw, zeros(Int32, 1), 1,
          zeros(Int32, max(1, n)), info, 1, 1, 1)
    info[] == 0 || throw(LinearAlgebra.LAPACKException(Int(info[])))
    U, S
end

"`[UR, SR] = ordschur (U, S, select)`: dtrsen with job 'N', compq 'V'."
function oordschur(U0::AbstractMatrix{Float64}, S0::AbstractMatrix{Float64}, select::AbstractVector{Bool})
    U = Matrix{Float64}(U0); S = Matrix{Float64}(S0); n = size(S, 1)
    sel = Int32.(select); wr = zeros(n); wi = zeros(n); m = Ref{Int32}(0); info = Ref{Int32}(0); s_ = Ref(0.0); sep = Ref(0.0)
    ccall(_rsym(:dtrsen_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ptr{Int32}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{Int32},
                                   Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}, _BI, Ptr{Int32}, Csize_t, Csize_t),
          UInt8('N'), UInt8('V'), sel, n, S, max(1, n), U, max(1, n), wr, wi, m, s_, sep, zeros(max(1, n)), max(1, n), zeros(Int32, max(1, n)), max(1, n), info, 1, 1)
    info[] == 0 || throw(LinearAlgebra.LAPACKException(Int(info[])))
    U, S
end

"`(a + ib) / (c + id)` as libgcc's __divdc3 (Smith's algorithm, without the rescaling branches for extreme magnitudes)."
function _ocdiv(a::Float64, b::Float64, c::Float64, d::Float64)
    if abs(c) < abs(d)
        ratio = c / d; denom = (c * ratio) + d
        return complex(((a * ratio) + b) / denom, ((b * ratio) - a) / denom)
    end
    ratio = d / c; denom = (d * ratio) + c
    complex(((b * ratio) + a) / denom, (b - (a * ratio)) / denom)
end

"Octave 8.4's ordeig.m of a real quasi-triangular matrix (B = I)."
function oordeig(A::AbstractMatrix{Float64})
    n = size(A, 1); lam = zeros(ComplexF64, n); i = 1
    while i <= n
        if i == n || A[i+1, i] == 0
            lam[i] = A[i, i] / 1.0
        else
            a = 1.0 * 1.0
            b = -(A[i, i] * 1.0 + A[i+1, i+1] * 1.0)
            c = A[i, i] * A[i+1, i+1] - (A[i, i+1] - 0.0) * (A[i+1, i] - 0.0)
            disc = _gpow(b, 2.0) - 4 * a * c
            sq = disc < 0 ? (0.0, sqrt(-disc)) : (sqrt(disc), 0.0)
            if b > 0
                den = (-b - sq[1], -sq[2])
                lam[i] = den[2] != 0 ? _ocdiv(2 * c, 0.0, den[1], den[2]) : complex(2 * c / den[1])
                i += 1
                lam[i] = complex(den[1] / 2 / a, den[2] / 2 / a)
            else
                num = (-b + sq[1], sq[2])
                lam[i] = complex(num[1] / 2 / a, num[2] / 2 / a)
                i += 1
                lam[i] = num[2] != 0 ? _ocdiv(2 * c, 0.0, num[1], num[2]) : complex(2 * c / num[1])
            end
        end
        i += 1
    end
    lam
end

const _MJDGGES_CRIT = Ref(1.0 + 1e-6)
_mjdgges_select(ar::Ptr{Float64}, ai::Ptr{Float64}, b::Ptr{Float64})::Int32 =
    Int32((unsafe_load(ar) * unsafe_load(ar) + unsafe_load(ai) * unsafe_load(ai)) < (_MJDGGES_CRIT[] * _MJDGGES_CRIT[]) * (unsafe_load(b) * unsafe_load(b)))

"""
    omjdgges(E, D, qz_criterium, zhreshold) -> (ss, tt, w, sdim, eigval, info)

Dynare's mjdgges MEX (mex/sources/mjdgges/mjdgges.f08): dgges('N', 'V', 'S') with the selection alpha_r^2 + alpha_i^2 <
criterium^2 beta^2, lwork = 16n + 16; info = -30 when an eigenvalue is close to 0/0.
"""
function omjdgges(E::AbstractMatrix{Float64}, D::AbstractMatrix{Float64}, qz_criterium::Float64, zhreshold::Float64)
    S = Matrix{Float64}(E); T = Matrix{Float64}(D); n = size(S, 1)
    _MJDGGES_CRIT[] = qz_criterium
    cb = @cfunction(_mjdgges_select, Int32, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}))
    ar = zeros(n); ai = zeros(n); be = zeros(n); vsl = zeros(1); Z = zeros(n, n); lw = 16n + 16
    sdim = Ref{Int32}(0); info = Ref{Int32}(0)
    ccall(_rsym(:dgges_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ptr{Cvoid}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64},
                                  Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
          UInt8('N'), UInt8('V'), UInt8('S'), cb, n, S, max(1, n), T, max(1, n), sdim, ar, ai, be, vsl, max(1, n), Z, max(1, n), zeros(lw), lw,
          zeros(Int32, max(1, n)), info, 1, 1, 1)
    gev = [ai[i] == 0 && be[i] == 0 ? complex(ar[i] / be[i]) : complex(ar[i] / be[i], ai[i] / be[i]) for i in 1:n]
    inf = Int(info[])
    (inf == 0 && any(i -> abs(ar[i]) <= zhreshold && abs(be[i]) <= zhreshold, 1:n)) && (inf = -30)
    S, T, Z, Int(sdim[]), gev, inf
end

"Octave's chol (A) of a symmetric positive definite matrix: dpotrf 'U' on the upper triangle; the upper factor."
function ochol(A::AbstractMatrix{Float64})
    ref_available() || return Matrix(cholesky(Symmetric(A)).U)
    R, info = _rpotrf(Matrix(UpperTriangular(A)), 'U')
    info == 0 || throw(LinearAlgebra.PosDefException(Int(info)))
    Matrix(UpperTriangular(R))
end

"""
    osvd_full(A; econ=false) -> (U, s, Vt)

Octave's `[U, S, V] = svd (A)` (full `U` and `V`, svd_driver `gesvd`): the reference `dgesvd` with jobu = jobvt = 'A' and the workspace of its
query. `s` is the vector of singular values and `Vt = V'`. `econ`: `svd (A, "econ")`
(jobu = jobvt = 'S').  Without the reference libraries Julia's `svd` (LAPACK gesdd).
"""
function osvd_full(A::AbstractMatrix{Float64}; econ::Bool=false)
    ref_available() || (F = svd(Matrix{Float64}(A); full=!econ); return F.U, F.S, Matrix(F.Vt))
    a = Matrix{Float64}(A)
    m, n = size(a)
    k = min(m, n)
    job = econ ? UInt8('S') : UInt8('A')
    ldvt = econ ? k : n
    s = zeros(max(1, k)); u = zeros(m, econ ? k : m); vt = zeros(ldvt, n)
    info = Ref{Int32}(0)
    wq = zeros(1)
    call(work, lwork) = ccall(_rsym(:dgesvd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI,
                                                       Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
                              job, job, m, n, a, max(1, m), s, u, max(1, m), vt, max(1, ldvt), work, lwork, info, 1, 1)
    call(wq, -1)
    lwork = max(1, Int(wq[1]))
    call(zeros(lwork), lwork)
    info[] == 0 || throw(LinearAlgebra.LAPACKException(Int(info[])))
    u, s[1:k], vt
end

"`[U, S, V] = svd (A, \"econ\")` of Octave."
osvd_econ(A::AbstractMatrix{Float64}) = osvd_full(A; econ=true)

"Octave's `svd (A)` with one output (`cond`, `rank`, `norm`): the reference `dgesvd` with jobu = jobvt = 'N', whose values differ in the last bits from those computed with the vectors."
function osvdvals(A::AbstractMatrix{Float64})
    (ref_available() && !isempty(A)) || return svdvals(Matrix{Float64}(A))
    a = Matrix{Float64}(A)
    m, n = size(a)
    s = zeros(min(m, n)); dummy = zeros(1)
    info = Ref{Int32}(0)
    wq = zeros(1)
    call(work, lwork) = ccall(_rsym(:dgesvd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI,
                                                       Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
                              UInt8('N'), UInt8('N'), m, n, a, max(1, m), s, dummy, 1, dummy, 1, work, lwork, info, 1, 1)
    call(wq, -1)
    lwork = max(1, Int(wq[1]))
    call(zeros(lwork), lwork)
    info[] == 0 || throw(LinearAlgebra.LAPACKException(Int(info[])))
    s
end

# ------------------------------------------------------------------------------------------ dgemm with beta = 1, SLICOT
"`C + op(A) * op(B)` by the reference `dgemm` with `beta = 1` (each column of C accumulates the products in place, as a Fortran caller such as Dynare's `matmul_add` gets it)."
function _rdgemm_acc(ta::Char, tb::Char, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64}, C::AbstractMatrix{Float64})
    A = _rd_dense(A); B = _rd_dense(B); C = Matrix{Float64}(C)          # C is updated: always a copy
    m = ta == 'T' ? size(A, 2) : size(A, 1)
    k = ta == 'T' ? size(A, 1) : size(A, 2)
    n = tb == 'T' ? size(B, 1) : size(B, 2)
    (m == 0 || n == 0) && return C
    ccall(_rsym(:dgemm_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, _BI, _BD, Ptr{Float64}, _BI, Ptr{Float64}, _BI, _BD, Ptr{Float64}, _BI, Csize_t, Csize_t),
          UInt8(ta), UInt8(tb), m, n, k, 1.0, A, max(1, size(A, 1)), B, max(1, size(B, 1)), 1.0, C, max(1, m), 1, 1)
    C
end

"`C += op(A) * op(B)` in place: `_rdgemm_acc` without its copies (`C` a Matrix that shares no memory with `A` or `B`)."
function _rdgemm_acc!(C::Matrix{Float64}, ta::Char, tb::Char, A::Matrix{Float64}, B::Matrix{Float64})
    m = ta == 'T' ? size(A, 2) : size(A, 1)
    k = ta == 'T' ? size(A, 1) : size(A, 2)
    n = tb == 'T' ? size(B, 1) : size(B, 2)
    size(C) == (m, n) || throw(DimensionMismatch("_rdgemm_acc!: C is $(size(C)), op(A) * op(B) is ($m, $n)"))
    (m == 0 || n == 0) && return C
    ccall(_rsym(:dgemm_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, _BI, _BD, Ptr{Float64}, _BI, Ptr{Float64}, _BI, _BD, Ptr{Float64}, _BI, Csize_t, Csize_t),
          UInt8(ta), UInt8(tb), m, n, k, 1.0, A, max(1, size(A, 1)), B, max(1, size(B, 1)), 1.0, C, max(1, m), 1, 1)
    C
end

# SLICOT's SB03OD (what the Octave control package's dlyapchol calls) from the system libslicot, opened in a namespace of its own like the
# reference LAPACK above, so that its BLAS/LAPACK are the reference libraries.
const _SLICOT = Ref{Any}(nothing)
function _slicot_sym(s::Symbol)
    if _SLICOT[] === nothing
        _SLICOT[] = false
        for nm in ("/usr/lib/x86_64-linux-gnu/libslicot.so.0", "/usr/lib/aarch64-linux-gnu/libslicot.so.0", "libslicot.so.0")
            h = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, nm, 1)
            h == C_NULL || (_SLICOT[] = h; break)
        end
    end
    _SLICOT[] === false && return C_NULL
    _reflib_sym(_SLICOT[], s)
end

"""
    sb03od_discrete(A, B) -> (U, scale, info) | nothing

The control package's `dlyapchol(A, B)`: `__sl_sb03od__(A.', B.', true)`, SB03OD with DICO='D', FACT='N', TRANS='N'; `U'*U` solves
`A*U'*U*A' - U'*U = -scale^2 * B*B'` (U upper triangular). `nothing` when libslicot or the reference LAPACK is not there.
"""
function sb03od_discrete(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    ref_available() || return nothing
    f = _slicot_sym(:sb03od_)
    f == C_NULL && return nothing
    a = Matrix{Float64}(permutedims(A))
    b0 = Matrix{Float64}(permutedims(B))                # m x n
    n = size(a, 1); m = size(b0, 1)
    ldb = max(1, n, m)
    b = zeros(ldb, n); b[1:m, :] = b0
    q = zeros(max(1, n), n)
    wr = zeros(max(n, 1)); wi = zeros(max(n, 1))
    ldwork = max(1, 4 * n + min(m, n))
    dwork = zeros(ldwork)
    scale = Ref{Float64}(0.0); info = Ref{Int32}(0)
    ccall(f, Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ref{Float64},
                     Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ref{Int32}, Csize_t, Csize_t, Csize_t),
          UInt8('D'), UInt8('N'), UInt8('N'), n, m, a, max(1, n), q, max(1, n), b, ldb, scale, wr, wi, dwork, ldwork, info, 1, 1, 1)
    Matrix{Float64}(b[1:n, 1:n]), scale[], Int(info[])
end

const SB02OD_MESSAGES = Dict(1 => "The computed extended matrix pencil is singular, possibly due to rounding errors.",
    2 => "The QZ (or QR) algorithm failed!", 3 => "The reordering of the (generalized) eigenvalues failed!",
    4 => "After reordering, roundoff changed values of some complex eigenvalues so that leading eigenvalues\n in the (generalized) Schur form no longer " *
         "satisfy the stability condition; this could also be caused due to scaling.",
    5 => "The computed dimension of the solution does not equal n!", 6 => "A singular matrix was encountered during the computation of the solution matrix P!")
"""
    sb02od_discrete(A, B, Q, R) -> (X, info) | nothing

SLICOT's SB02OD exactly as Dynare's kalman_steady_state MEX file calls it (DICO='D', JOBB='B', FACT='N', UPLO='U', JOBL='Z', SORT='S', TOL=1e-16): the
stabilising solution of `X = A'XA - A'XB (R + B'XB)^-1 B'XA + Q` (the arguments of the MEX file: T', the transposed selection matrix, R*Q*R', H).
`nothing` when libslicot or the reference LAPACK is not there. Port of pydyn's reflapack.sb02od_discrete.
"""
function sb02od_discrete(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64}, Q::AbstractMatrix{Float64}, R::AbstractMatrix{Float64})
    ref_available() || return nothing
    f = _slicot_sym(:sb02od_)
    f == C_NULL && return nothing
    a, b, q, r = Matrix{Float64}(A), Matrix{Float64}(B), Matrix{Float64}(Q), Matrix{Float64}(R)
    n, m = size(b)
    nn = 2n
    ldu, lds = max(1, nn), max(1, nn + m)
    ll, x = zeros(max(1, n), max(1, m)), zeros(max(1, n), n)
    wr, wi, beta = zeros(max(1, nn)), zeros(max(1, nn)), zeros(max(1, nn))
    S, T, U = zeros(lds, nn + m), zeros(lds, max(1, nn)), zeros(ldu, max(1, nn))
    iwork, bwork = zeros(Int32, max(1, m, nn)), zeros(Int32, max(1, nn))
    ldwork = max(7 * (2n + 1) + 16, 16n, 2n + m, 3m)
    dwork, rcond_, info = zeros(ldwork), Ref(0.0), Ref{Int32}(0)
    ccall(f, Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI,
                     Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ref{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI,
                     Ptr{Float64}, _BI, _BD, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Ref{Int32}, Csize_t, Csize_t, Csize_t, Csize_t, Csize_t, Csize_t),
          UInt8('D'), UInt8('B'), UInt8('N'), UInt8('U'), UInt8('Z'), UInt8('S'), n, m, m, a, max(1, n), b, max(1, n), q, max(1, n), r, max(1, m), ll, max(1, n), rcond_, x, max(1, n),
          wr, wi, beta, S, lds, T, lds, U, ldu, 1e-16, iwork, dwork, ldwork, bwork, info, 1, 1, 1, 1, 1, 1)
    x[1:n, 1:n], Int(info[])
end
