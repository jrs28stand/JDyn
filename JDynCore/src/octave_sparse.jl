# Octave 8.4's `A \ b` for a square sparse matrix A and a dense right-hand side, operation for operation (Octave mode). Octave's
# SparseMatrix::solve (liboctave/array/dSparse.cc) probes the matrix type (MatrixType.cc: diagonal, triangular, permuted triangular,
# tridiagonal, banded, hermitian, full) and sends each class to its own solver: substitution loops for diagonal and triangular
# matrices, LAPACK's dgtsv/dptsv for tridiagonal ones, dgbtrf/dgbtrs (dpbtrf/dpbtrs for a banded hermitian one) for banded ones,
# CHOLMOD for a full hermitian one and UMFPACK for the others, with the UMFPACK `Control` Octave sets (defaults, pivot tolerances 0.1
# from spparms' piv_tol, FIXQ from autoamd, one step of iterative refinement for the solve). A matrix one of these solvers finds
# singular (UMFPACK: rcond + 1 == 1) goes to dmsolve (sparse-dmsolve.cc): CXSparse's Dulmage-Mendelsohn decomposition, the square
# part solved again (UMFPACK; then SuiteSparseQR when singular), the over- and under-determined parts by SuiteSparseQR's
# least-squares solution (SuiteSparseQR_min2norm, which for a matrix with at least as many rows as columns is its backslash).
#
# The SuiteSparse libraries are the system's (the ones liboctave links), opened with dlmopen in a namespace of their own so that their
# BLAS is the system's reference libblas.so.3 (src/reflapack.jl explains why the base namespace cannot be used). The sources read are
# Octave 8.4's dSparse.cc, MatrixType.cc, sparse-dmsolve.cc and sparse-qr.cc; pydyn's reflapack.py (`sparse_type`,
# `sparse_mldivide`, `umfpack_solve`, GPL-3.0-or-later) found the UMFPACK settings by experiment.
#
#   osparse_mldivide(A, b)   Octave's A \ b (A::SparseMatrixCSC square, b a vector or matrix); explicit zeros of A are dropped first
#   osparse_type(A)          the MatrixType class (:diagonal, :permuted_diagonal, :upper, :lower, :permuted_upper, :permuted_lower,
#                            :tridiagonal, :tridiagonal_hermitian, :banded, :banded_hermitian, :hermitian, :full), with the bands
#                            and the triangular permutation
#
# `osparse_available()` says whether the libraries were found; without them callers keep Julia's sparse LU.

const _SS_LIBS = Ref{Any}(nothing)          # NamedTuple of handles | false; reset in __init__

function _ss_libs()
    r = _SS_LIBS[]
    r === nothing || return r
    _SS_LIBS[] = false
    Sys.islinux() || return false
    get(ENV, "JDYN_REFLAPACK", "") == "0" && return false
    try
        dir = ""
        for d in ("/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/usr/lib")
            isfile(joinpath(d, "libumfpack.so.6")) && (dir = d; break)
        end
        isempty(dir) && return false
        hu = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, joinpath(dir, "libumfpack.so.6"), 1)    # LM_ID_NEWLM, RTLD_LAZY
        hu == C_NULL && return false
        lmid = Ref{Clong}(0)
        ccall(:dlinfo, Cint, (Ptr{Cvoid}, Cint, Ptr{Clong}), hu, 1, lmid) == 0 || return false              # RTLD_DI_LMID
        hq = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), lmid[], joinpath(dir, "libspqr.so.4"), 1)
        hc = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), lmid[], joinpath(dir, "libcxsparse.so.4"), 1)
        (hq == C_NULL || hc == C_NULL) && return false
        _reflib_is_reference(hu) || return false            # the BLAS UMFPACK sees must be the reference one, as Octave's
        _SS_LIBS[] = (umf=hu, spqr=hq, cxs=hc)
    catch
        _SS_LIBS[] = false
    end
    _SS_LIBS[]
end

"Whether the SuiteSparse libraries Octave links are available (Octave's sparse `\\` can be reproduced)."
osparse_available() = _ss_libs() !== false && ref_available()

function _sssym(lib::Symbol, s::Symbol)
    L = _ss_libs()
    L === false && error("SuiteSparse libraries not available")
    p = _reflib_sym(getfield(L, lib), s)
    p == C_NULL && error("SuiteSparse: no symbol $s")
    p
end

# ------------------------------------------------------------------------------------------ the matrix type (MatrixType.cc)
"""
    osparse_type(A) -> (type, lower, upper, perm, dense)

Octave 8.4's `MatrixType (const MSparse<T>& a)` (spparms bandden 0.5) for a square sparse matrix whose entries are all nonzero.
`perm` is the 0-based triangular permutation of the permuted types.
"""
function osparse_type(A::SparseMatrixCSC{Float64})
    nrows, ncols = size(A)
    nm = min(nrows, ncols)
    cp = A.colptr; ri = A.rowval; dv = A.nzval
    cidx(j) = cp[j+1] - 1                        # 0-based column pointer (j 0-based)
    ridx(k) = ri[k+1] - 1                        # 0-based row of 0-based entry k
    nnzA = length(ri)
    sp_bandden = 0.5
    maybe_hermitian = false
    typ = :full
    lower = upper = 0
    perm = Int[]
    dense = false
    if nnzA == nm
        tmp = :diagonal
        i = 0
        while i < nm
            if cidx(i + 1) != cidx(i) + 1
                tmp = :full; break
            end
            if ridx(i) != i
                tmp = :permuted_diagonal; break
            end
            i += 1
        end
        if tmp === :permuted_diagonal
            found = falses(nrows)
            for j in 0:i-1
                found[j+1] = true
            end
            for j in i:nm-1
                if cidx(j + 1) > cidx(j) + 1 || (cidx(j + 1) == cidx(j) + 1 && found[ridx(j)+1])
                    tmp = :full; break
                end
                found[ridx(j)+1] = true
            end
        end
        typ = tmp
    end
    if typ === :full
        singular = false
        for j in 0:ncols-1
            zero_on_diagonal = false
            if j < nrows
                zero_on_diagonal = true
                for k in cidx(j):cidx(j+1)-1
                    if ridx(k) == j
                        zero_on_diagonal = false; break
                    end
                end
            end
            if zero_on_diagonal
                singular = true; break
            end
            if cidx(j + 1) != cidx(j)
                ru = ridx(cidx(j)); rl = ridx(cidx(j + 1) - 1)
                j - ru > upper && (upper = j - ru)
                rl - j > lower && (lower = rl - j)
            end
        end
        if !singular
            bandden = Float64(nnzA) / (Float64(ncols) * (Float64(lower) + Float64(upper)) - 0.5 * Float64(upper + 1) * Float64(upper) -
                                       0.5 * Float64(lower + 1) * Float64(lower))
            if nrows == ncols && sp_bandden != 1.0 && bandden > sp_bandden
                typ = (upper == 1 && lower == 1) ? :tridiagonal : :banded
                nnz_in_band = (upper + lower + 1) * nrows - div((1 + upper) * upper, 2) - div((1 + lower) * lower, 2)
                dense = nnz_in_band == nnzA
            end
            if upper == 0
                typ = :lower
            elseif lower == 0
                typ = :upper
            end
            (upper == lower && nrows == ncols) && (maybe_hermitian = true)
        end
        if typ === :full
            found = false
            perm = fill(-1, ncols)
            for i in 0:nm-1
                found = false
                for j in 0:ncols-1
                    if (cidx(j + 1) - cidx(j)) > 0 && ridx(cidx(j + 1) - 1) == i
                        perm[i+1] = j
                        found = true
                        break
                    end
                end
                found || break
            end
            if found
                typ = :permuted_upper
            elseif cidx(nm) == cidx(ncols)
                perm = fill(-1, nrows); tmpv = fill(-1, nrows)
                for j in 0:ncols-1, k in cidx(j):cidx(j+1)-1
                    perm[ridx(k)+1] = j
                end
                found = true
                for i in 0:nm-1
                    if perm[i+1] == -1
                        found = false; break
                    else
                        tmpv[perm[i+1]+1] = 1
                    end
                end
                if found
                    k = ncols
                    for i in 0:nrows-1
                        if tmpv[i+1] == -1
                            if k < nrows
                                perm[k+1] = i; k += 1
                            else
                                found = false; break
                            end
                        end
                    end
                end
                typ = found ? :permuted_lower : :full
                found || (perm = Int[])
            else
                perm = Int[]
            end
        end
        if maybe_hermitian && typ in (:full, :tridiagonal, :banded)
            is_herm = true
            diagv = zeros(ncols)
            j = 0
            while is_herm && j < ncols
                is_herm = false
                for k in cidx(j):cidx(j+1)-1
                    if ridx(k) == j
                        d = dv[k+1]
                        is_herm = d > 0.0
                        diagv[j+1] = d
                        break
                    end
                end
                j += 1
            end
            j = 0
            while is_herm && j < ncols
                k = cidx(j)
                while is_herm && k < cidx(j + 1)
                    r = ridx(k)
                    is_herm = r == j
                    if !is_herm
                        d = dv[k+1]
                        if d * d < diagv[j+1] * diagv[r+1]
                            for l in cidx(r):cidx(r+1)-1
                                if ridx(l) == j
                                    is_herm = dv[l+1] == d
                                    break
                                end
                            end
                        end
                    end
                    k += 1
                end
                j += 1
            end
            if is_herm
                typ = typ === :full ? :hermitian : typ === :banded ? :banded_hermitian : :tridiagonal_hermitian
            end
        end
    end
    typ, lower, upper, perm, dense
end

# ------------------------------------------------------------------------------------------ the solvers of SparseMatrix::solve
# Each returns (X, ok); ok = false where Octave marks the matrix singular (then dmsolve).

function _os_dsolve(A, B, typ)
    nr, nc = size(A); nm = min(nr, nc)
    X = zeros(nc, size(B, 2))
    if typ === :diagonal
        for j in axes(B, 2), i in 1:nm
            X[i, j] = B[i, j] / A.nzval[i]
        end
    else
        for j in axes(B, 2), k in 1:nc, p in A.colptr[k]:A.colptr[k+1]-1
            X[k, j] = B[A.rowval[p], j] / A.nzval[p]
        end
    end
    X, true          # rcond is not computed by SparseMatrix::solve (calc_cond false)
end

function _os_utsolve(A, B, perm)
    nr, nc = size(A); nm = max(nr, nc)
    cp, ri, dv = A.colptr, A.rowval, A.nzval
    X = zeros(nc, size(B, 2))
    work = zeros(nm)
    for j in axes(B, 2)
        for i in 1:nr; work[i] = B[i, j]; end
        for i in nr+1:nc; work[i] = 0.0; end
        for k in nc-1:-1:0
            kidx = isempty(perm) ? k : perm[k+1]
            if work[k+1] != 0.0
                last = cp[kidx+2] - 1                  # 1-based index of the column's last entry
                (ri[last] - 1 != k || dv[last] == 0.0) && return X, false
                tmp = work[k+1] / dv[last]
                work[k+1] = tmp
                for p in cp[kidx+1]:last-1
                    iidx = ri[p]
                    work[iidx] = work[iidx] - tmp * dv[p]
                end
            end
        end
        for i in 0:nc-1
            X[(isempty(perm) ? i : perm[i+1])+1, j] = work[i+1]
        end
    end
    X, true
end

function _os_ltsolve(A, B, perm)
    nr, nc = size(A); nm = max(nr, nc)
    cp, ri, dv = A.colptr, A.rowval, A.nzval
    X = zeros(nc, size(B, 2))
    work = zeros(nm)
    if isempty(perm)
        for j in axes(B, 2)
            for i in 1:nr; work[i] = B[i, j]; end
            for i in nr+1:nc; work[i] = 0.0; end
            for k in 0:nc-1
                if work[k+1] != 0.0
                    first = cp[k+1]
                    (ri[first] - 1 != k || dv[first] == 0.0) && return X, false
                    tmp = work[k+1] / dv[first]
                    work[k+1] = tmp
                    for p in first+1:cp[k+2]-1
                        iidx = ri[p]
                        work[iidx] = work[iidx] - tmp * dv[p]
                    end
                end
            end
            for i in 1:nc; X[i, j] = work[i]; end
        end
    else
        # Permuted_Lower (dSparse.cc ltsolve): the row permutation found by the type probe
        for j in axes(B, 2)
            for i in 1:nm; work[i] = 0.0; end
            for i in 0:nr-1; work[perm[i+1]+1] = B[i+1, j]; end
            for k in 0:nc-1
                if work[k+1] != 0.0
                    minr = nr; mini = 0
                    for p in cp[k+1]:cp[k+2]-1
                        r = perm[ri[p]]
                        if r < minr
                            minr = r; mini = p
                        end
                    end
                    (minr != k || dv[mini] == 0.0) && return X, false
                    tmp = work[k+1] / dv[mini]
                    work[k+1] = tmp
                    for p in cp[k+1]:cp[k+2]-1
                        p == mini && continue
                        iidx = perm[ri[p]]
                        work[iidx+1] = work[iidx+1] - tmp * dv[p]
                    end
                end
            end
            for i in 1:nc; X[i, j] = work[i]; end
        end
    end
    X, true
end

function _os_trisolve(A, B, typ, dense)
    n = size(A, 1)
    cp, ri, dv = A.colptr, A.rowval, A.nzval
    nrhs = size(B, 2)
    if typ === :tridiagonal_hermitian
        D = zeros(n); DL = zeros(max(n - 1, 1))
        if dense
            ii = 1
            for j in 1:n-1
                D[j] = dv[ii]; ii += 1
                DL[j] = dv[ii]; ii += 2
            end
            D[n] = dv[ii]
        else
            for j in 1:n, p in cp[j]:cp[j+1]-1
                r = ri[p]
                r == j ? (D[j] = dv[p]) : r == j + 1 ? (DL[j] = dv[p]) : nothing
            end
        end
        X = Matrix{Float64}(B); info = Ref{Int32}(0)
        ccall(_rsym(:dptsv_), Cvoid, (_BI, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}),
              n, nrhs, D, DL, X, max(1, n), info)
        info[] == 0 && return X, true
        typ = :tridiagonal                      # mark_as_unsymmetric
    end
    DU = zeros(max(n - 1, 1)); D = zeros(n); DL = zeros(max(n - 1, 1))
    if dense
        ii = 1
        for j in 1:n-1
            D[j] = dv[ii]; ii += 1
            DL[j] = dv[ii]; ii += 1
            DU[j] = dv[ii]; ii += 1
        end
        D[n] = dv[ii]
    else
        for j in 1:n, p in cp[j]:cp[j+1]-1
            r = ri[p]
            if r == j
                D[j] = dv[p]
            elseif r == j + 1
                DL[j] = dv[p]
            elseif r == j - 1
                DU[j-1] = dv[p]
            end
        end
    end
    X = Matrix{Float64}(B); info = Ref{Int32}(0)
    ccall(_rsym(:dgtsv_), Cvoid, (_BI, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}),
          n, nrhs, DL, D, DU, X, max(1, n), info)
    X, info[] == 0
end

function _os_bsolve(A, B, typ, nlower, nupper)
    n = size(A, 1)
    cp, ri, dv = A.colptr, A.rowval, A.nzval
    nrhs = size(B, 2)
    if typ === :banded_hermitian
        ldm = nlower + 1
        mb = zeros(ldm, n)
        for j in 1:n, p in cp[j]:cp[j+1]-1
            r = ri[p]
            r >= j && (mb[r-j+1, j] = dv[p])
        end
        info = Ref{Int32}(0)
        ccall(_rsym(:dpbtrf_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t), UInt8('L'), n, nlower, mb, ldm, info, 1)
        if info[] == 0
            X = Matrix{Float64}(B); inf2 = Ref{Int32}(0)
            ccall(_rsym(:dpbtrs_), Cvoid, (Ref{UInt8}, _BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
                  UInt8('L'), n, nlower, nrhs, mb, ldm, X, max(1, n), inf2, 1)
            return X, true
        end
        typ = :banded
    end
    ldm = nupper + 2 * nlower + 1
    mb = zeros(ldm, n)
    for j in 1:n, p in cp[j]:cp[j+1]-1
        mb[ri[p]-j+nlower+nupper+1, j] = dv[p]
    end
    ipiv = zeros(Int32, n); info = Ref{Int32}(0)
    ccall(_rsym(:dgbtrf_), Cvoid, (_BI, _BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}), n, n, nlower, nupper, mb, ldm, ipiv, info)
    info[] == 0 || return zeros(n, nrhs), false
    X = Matrix{Float64}(B); inf2 = Ref{Int32}(0)
    ccall(_rsym(:dgbtrs_), Cvoid, (Ref{UInt8}, _BI, _BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
          UInt8('N'), n, nlower, nupper, nrhs, mb, ldm, ipiv, X, max(1, n), inf2, 1)
    X, true
end

"""
What `osparse_mldivide` does with the matrix of `hp_filter` (moments.jl) (`_os_bsolve`, banded and hermitian), from its three diagonals: the band is all it needs, and the
sparse matrix takes about 400 bytes more for every observation. `nothing` when the factorisation fails.
"""
function _penta_band_solve(d::Vector{Float64}, e::Vector{Float64}, s::Float64, y::Matrix{Float64})
    T = length(d); mb = zeros(3, T); info = Ref{Int32}(0)
    @inbounds for j in 1:T
        mb[1, j] = d[j]; j < T && (mb[2, j] = e[j]); j < T - 1 && (mb[3, j] = s)
    end
    ccall(_rsym(:dpbtrf_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t), UInt8('L'), T, 2, mb, 3, info, 1)
    info[] == 0 || return nothing
    ccall(_rsym(:dpbtrs_), Cvoid, (Ref{UInt8}, _BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
          UInt8('L'), T, 2, size(y, 2), mb, 3, y, T, info, 1)
    y
end

const _UMF_CONTROL = 20
const _UMF_INFO = 90
const _UMF_RCOND = 67

"SparseMatrix::fsolve's UMFPACK branch (factorize with Octave's Control, then umfpack_dl_solve with IRSTEP = 1): (X, ok)."
function _os_umfpack(A::SparseMatrixCSC{Float64}, B::Matrix{Float64})
    n = size(A, 1)
    Ap = Int64.(A.colptr .- 1); Ai = Int64.(A.rowval .- 1); Ax = Vector{Float64}(A.nzval)
    control = zeros(_UMF_CONTROL); info = zeros(_UMF_INFO)
    ccall(_sssym(:umf, :umfpack_dl_defaults), Cvoid, (Ptr{Float64},), control)
    control[3+1] = 0.1; control[15+1] = 0.1       # spparms piv_tol: UMFPACK_PIVOT_TOLERANCE, UMFPACK_SYM_PIVOT_TOLERANCE
    control[13+1] = 1.0                           # spparms autoamd: UMFPACK_FIXQ
    control[0+1] = 0.0                            # spparms spumoni: UMFPACK_PRL
    sym = Ref{Ptr{Cvoid}}(C_NULL); num = Ref{Ptr{Cvoid}}(C_NULL)
    st = ccall(_sssym(:umf, :umfpack_dl_qsymbolic), Cint, (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Ptr{Float64}),
               n, n, Ap, Ai, Ax, C_NULL, sym, control, info)
    if st < 0
        ccall(_sssym(:umf, :umfpack_dl_free_symbolic), Cvoid, (Ptr{Ptr{Cvoid}},), sym)
        error("SparseMatrix::solve symbolic factorization failed")
    end
    st = ccall(_sssym(:umf, :umfpack_dl_numeric), Cint, (Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Ptr{Float64}),
               Ap, Ai, Ax, sym[], num, control, info)
    ccall(_sssym(:umf, :umfpack_dl_free_symbolic), Cvoid, (Ptr{Ptr{Cvoid}},), sym)
    rcond = info[_UMF_RCOND+1]
    if st == 1 || rcond + 1.0 == 1.0 || isnan(rcond)          # UMFPACK_WARNING_singular_matrix
        ccall(_sssym(:umf, :umfpack_dl_free_numeric), Cvoid, (Ptr{Ptr{Cvoid}},), num)
        return zeros(n, size(B, 2)), false
    end
    if st < 0
        ccall(_sssym(:umf, :umfpack_dl_free_numeric), Cvoid, (Ptr{Ptr{Cvoid}},), num)
        error("SparseMatrix::solve numeric factorization failed")
    end
    control[7+1] = 1.0                            # UMFPACK_IRSTEP: one iterative refinement instead of the default two
    X = zeros(n, size(B, 2))
    xj = zeros(n)
    for j in axes(B, 2)
        bj = Vector{Float64}(B[:, j])
        st = ccall(_sssym(:umf, :umfpack_dl_solve), Cint, (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}),
                   0, Ap, Ai, Ax, xj, bj, num[], control, info)
        st < 0 && (ccall(_sssym(:umf, :umfpack_dl_free_numeric), Cvoid, (Ptr{Ptr{Cvoid}},), num); error("SparseMatrix::solve solve failed"))
        X[:, j] .= xj
    end
    ccall(_sssym(:umf, :umfpack_dl_free_numeric), Cvoid, (Ptr{Ptr{Cvoid}},), num)
    X, true
end

# ------------------------------------------------------------------------------------------ SuiteSparseQR (sparse_qr::solve)
# cholmod_sparse / cholmod_dense of CHOLMOD 5 (cholmod.h), filled as Octave's ros2rcs / rod2rcd do
struct _CholSparse
    nrow::Csize_t; ncol::Csize_t; nzmax::Csize_t
    p::Ptr{Cvoid}; i::Ptr{Cvoid}; nz::Ptr{Cvoid}; x::Ptr{Cvoid}; z::Ptr{Cvoid}
    stype::Cint; itype::Cint; xtype::Cint; dtype::Cint; sorted::Cint; packed::Cint
end
struct _CholDense
    nrow::Csize_t; ncol::Csize_t; nzmax::Csize_t; d::Csize_t
    x::Ptr{Cvoid}; z::Ptr{Cvoid}
    xtype::Cint; dtype::Cint
end

"sparse_qr<SparseMatrix>::solve (SPQR): SuiteSparseQR_min2norm(SPQR_ORDERING_DEFAULT, SPQR_DEFAULT_TOL, A, B); A may hold its rows unsorted."
function _os_qrsolve(Ap::Vector{Int64}, Ai::Vector{Int64}, Ax::Vector{Float64}, m::Int, n::Int, B::Matrix{Float64})
    nrhs = size(B, 2)
    (m == 0 || n == 0 || nrhs == 0) && return zeros(n, nrhs)
    cc = zeros(UInt8, 1 << 16)                    # cholmod_common (about 3 KB in CHOLMOD 5): generously sized
    GC.@preserve Ap Ai Ax B cc begin
        ccall(_sssym(:spqr, :cholmod_l_start), Cint, (Ptr{UInt8},), cc)
        Bc = Matrix{Float64}(B)
        Asp = Ref(_CholSparse(n == 0 ? 0 : m, n, length(Ax), pointer(Ap), pointer(Ai), C_NULL, pointer(Ax), C_NULL, 0, 2, 1, 0, 0, 1))
        Bd = Ref(_CholDense(m, nrhs, m * nrhs, m, pointer(Bc), C_NULL, 1, 0))
        X = GC.@preserve Bc begin
            # SuiteSparseQR_min2norm<double, SuiteSparse_long> (C++ template instance of libspqr), as Octave's min2norm_solve calls it
            ccall(_sssym(:spqr, :_Z22SuiteSparseQR_min2normIdlEP20cholmod_dense_structidP21cholmod_sparse_structS1_P21cholmod_common_struct),
                  Ptr{_CholDense}, (Cint, Float64, Ptr{_CholSparse}, Ptr{_CholDense}, Ptr{UInt8}), 7, -2.0, Asp, Bd, cc)
        end
        X == C_NULL && error("SuiteSparseQR failed")
        Xd = unsafe_load(X)
        out = Matrix{Float64}(undef, n, nrhs)
        xp = Ptr{Float64}(Xd.x)
        for k in 1:n*nrhs
            out[k] = unsafe_load(xp, k)
        end
        ccall(_sssym(:spqr, :cholmod_l_free_dense), Cint, (Ref{Ptr{_CholDense}}, Ptr{UInt8}), Ref(X), cc)
        ccall(_sssym(:spqr, :cholmod_l_finish), Cint, (Ptr{UInt8},), cc)
        out
    end
end
_os_qrsolve(S::SparseMatrixCSC{Float64}, B::Matrix{Float64}) =
    _os_qrsolve(Int64.(S.colptr .- 1), Int64.(S.rowval .- 1), Vector{Float64}(S.nzval), size(S, 1), size(S, 2), B)

# ------------------------------------------------------------------------------------------ dmsolve (sparse-dmsolve.cc)
struct _CsDl
    nzmax::Int64; m::Int64; n::Int64
    p::Ptr{Int64}; i::Ptr{Int64}; x::Ptr{Float64}; nz::Int64
end
struct _CsDld
    p::Ptr{Int64}; q::Ptr{Int64}; r::Ptr{Int64}; s::Ptr{Int64}; nb::Int64
    rr::NTuple{5,Int64}; cc::NTuple{5,Int64}
end

"dmsolve_extract: rows rst..rend-1 of A(p,:) (via pinv) and columns q[cst..cend-1] as 0-based CSC arrays; `lazy`: rows in column order."
function _os_dm_extract(A::SparseMatrixCSC{Float64}, pinv, q, rst, rend, cst, cend, lazy::Bool)
    Bp = Int64[0]; Bi = Int64[]; Bx = Float64[]
    for j in cst:cend-1
        qq = q[j+1]                                # 0-based column of A
        rows = Int64[]; vals = Float64[]
        for p in A.colptr[qq+1]:A.colptr[qq+2]-1
            r = pinv[A.rowval[p]]
            if rst <= r < rend
                push!(rows, r - rst); push!(vals, A.nzval[p])
            end
        end
        if !lazy
            o = sortperm(rows)
            rows = rows[o]; vals = vals[o]
        end
        append!(Bi, rows); append!(Bx, vals); push!(Bp, length(Bi))
    end
    Bp, Bi, Bx, rend - rst, cend - cst
end
_os_csc(Bp, Bi, Bx, m, n) = SparseMatrixCSC(m, n, Int.(Bp .+ 1), Int.(Bi .+ 1), Bx)

"Sparse (0-based CSC) times dense as Octave's SPARSE_FULL_MUL: for each column of B, for each column k of S, C(r) += B(k) * S(r,k)."
function _os_spmul(Bp, Bi, Bx, m, n, X::Matrix{Float64})
    C = zeros(m, size(X, 2))
    for i in axes(X, 2), j in 0:n-1
        t = X[j+1, i]
        for k in Bp[j+1]:Bp[j+2]-1
            C[Bi[k+1]+1, i] += t * Bx[k+1]
        end
    end
    C
end

function _os_dmsolve(A::SparseMatrixCSC{Float64}, B::Matrix{Float64})
    nr, nc = size(A)
    nrhs = size(B, 2)
    (nr == 0 || nc == 0 || nrhs == 0) && return zeros(nc, nrhs)
    Ap = Int64.(A.colptr .- 1); Ai = Int64.(A.rowval .- 1)
    X = zeros(nc, nrhs)
    GC.@preserve Ap Ai begin
        csm = Ref(_CsDl(length(Ai), nr, nc, pointer(Ap), pointer(Ai), Ptr{Float64}(C_NULL), -1))
        dmp = ccall(_sssym(:cxs, :cs_dl_dmperm), Ptr{_CsDld}, (Ptr{_CsDl}, Int64), csm, 0)
        dmp == C_NULL && error("cs_dl_dmperm failed")
        dm = unsafe_load(dmp)
        p = [unsafe_load(dm.p, k) for k in 1:nr]; q = [unsafe_load(dm.q, k) for k in 1:nc]
        rr, cc = dm.rr, dm.cc
        ccall(_sssym(:cxs, :cs_dl_dfree), Ptr{Cvoid}, (Ptr{_CsDld},), dmp)
    end
    pinv = zeros(Int, nr)
    for i in 0:nr-1
        pinv[p[i+1]+1] = i
    end
    pinv1 = pinv                                # pinv[r]: the position in A(p,:) of the (1-based) row r of A
    btmp = zeros(nr, nrhs)
    for i in 1:nr, j in 1:nrhs
        btmp[pinv[i]+1, j] = B[i, j]
    end
    info_ok = true
    ins!(mtmp, c0) = (for i in 1:size(mtmp, 1), j in 1:nrhs; X[q[c0+i]+1, j] = mtmp[i, j]; end)
    # leading over-determined block
    if rr[3] < nr && cc[4] < nc
        e = _os_dm_extract(A, pinv1, q, rr[3], nr, cc[4], nc, true)
        mtmp = _os_qrsolve(e[1], e[2], e[3], e[4], e[5], btmp[rr[3]+1:nr, :])
        ins!(mtmp, cc[4])
        if rr[3] > 0
            e2 = _os_dm_extract(A, pinv1, q, 0, rr[3], cc[4], nc, true)
            btmp[1:rr[3], :] .= btmp[1:rr[3], :] .- _os_spmul(e2..., mtmp)
        end
    end
    # structurally non-singular blocks
    if rr[2] < rr[3] && cc[3] < cc[4]
        e = _os_dm_extract(A, pinv1, q, rr[2], rr[3], cc[3], cc[4], false)
        S = _os_csc(e...)
        b2 = btmp[rr[2]+1:rr[3], :]
        mtmp, ok = _os_fsolve_typed(S, b2, :full)          # MatrixType (MatrixType::Full): fsolve, no type probe
        ok || (mtmp = _os_qrsolve(e[1], e[2], e[3], e[4], e[5], b2))
        ins!(mtmp, cc[3])
        if rr[2] > 0
            e2 = _os_dm_extract(A, pinv1, q, 0, rr[2], cc[3], cc[4], true)
            btmp[1:rr[2], :] .= btmp[1:rr[2], :] .- _os_spmul(e2..., mtmp)
        end
    end
    # trailing under-determined block
    if rr[2] > 0 && cc[3] > 0
        e = _os_dm_extract(A, pinv1, q, 0, rr[2], 0, cc[3], true)
        mtmp = _os_qrsolve(e[1], e[2], e[3], e[4], e[5], btmp[1:rr[2], :])
        ins!(mtmp, 0)
    end
    X
end

# fsolve for a given type (Full or Hermitian); the hermitian branch (CHOLMOD) is not ported: UMFPACK is used, which differs from
# Octave's Cholesky solution in the last bits (no perfect-foresight Jacobian is symmetric with a positive diagonal)
_os_fsolve_typed(S, B, typ) = _os_umfpack(S, B)

"""
    osparse_mldivide(A, b)

Octave 8.4's `A \\ b` for a square sparse `A` (explicit zeros dropped, as Octave stores none) and a dense `b`. A singular matrix
gives what Octave returns after its warning (dmsolve's least-squares solution).
"""
function osparse_mldivide(A0::SparseMatrixCSC, b::AbstractVecOrMat)
    isvec = b isa AbstractVector
    B = isvec ? reshape(Vector{Float64}(b), :, 1) : Matrix{Float64}(b)
    A = dropzeros(SparseMatrixCSC{Float64,Int}(A0))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("osparse_mldivide: square matrices only"))
    size(B, 1) == n || throw(DimensionMismatch("operator \\: nonconformant arguments"))
    out(X) = isvec ? vec(X) : X
    (n == 0 || size(B, 2) == 0) && return out(zeros(n, size(B, 2)))
    typ, nl, nu, perm, dense = osparse_type(A)
    X, ok = if typ === :diagonal || typ === :permuted_diagonal
        _os_dsolve(A, B, typ)
    elseif typ === :upper || typ === :permuted_upper
        _os_utsolve(A, B, typ === :upper ? Int[] : perm)
    elseif typ === :lower || typ === :permuted_lower
        _os_ltsolve(A, B, typ === :lower ? Int[] : perm)
    elseif typ === :banded || typ === :banded_hermitian
        _os_bsolve(A, B, typ, nl, nu)
    elseif typ === :tridiagonal || typ === :tridiagonal_hermitian
        _os_trisolve(A, B, typ, dense)
    else
        _os_fsolve_typed(A, B, typ)
    end
    ok && return out(X)
    out(_os_dmsolve(A, B))               # the solver marked the matrix singular (rectangular): Octave's singular fallback
end
