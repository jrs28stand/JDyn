# Dynare 7.2's AIM first-order solver (options_.aim_solver, `dr=aim`): stochastic_solver/AIM_first_order_solver.m and the ten SP*.m
# files of matlab/AIM (Anderson-Moore algorithm, SPAmalg and its helpers), ported statement for statement. Dynare calls it from
# stochastic_solvers.m in place of dyn_first_order_solver.m when options_.aim_solver is set at order 1 and the call is not a `check`
# (task 0).
#
#   aim_spamalg(h, neq, condn, uprbnd)        SPAmalg with nlag = nlead = 1 (the only call Dynare makes): (b, aimcode)
#   aim_first_order(fm, f0, fp, fu, lli, qz_criterium)   AIM_first_order_solver.m on the Jacobian [fm f0 fp fu] (declaration order)
#                                             -> (G, H, eig, extra) as solve_linear_re_octave; failures are BlanchardKahnError
#
# Octave mode (`octave_exact()`) runs the operators Octave 8.4 runs for the same statements: sparse * sparse accumulated column by
# column in ascending inner index, sparse \ by UMFPACK etc. (osparse_mldivide), qr with column pivoting (dgeqp3 + dorgqr), eig with
# eigenvectors (dgeevx with balancing, dsyev for an exactly symmetric matrix), rcond (LU + dgecon). Outside Octave mode the same
# algorithm runs on Julia's linear algebra.
#
# Dynare's AIM_first_order_solver.m also `disp`s the eigenvalues and the failure reason; JDyn does not print them.

"AIM's SPShiftright (x with its columns moved n places to the right, the first n columns zero)."
function _aim_shiftright(x::AbstractMatrix{Float64}, n::Int)
    rows, cols = size(x)
    y = zeros(rows, cols)
    y[:, n+1:cols] = x[:, 1:cols-n]
    y
end

# Octave's sparse * sparse (SPARSE_SPARSE_MUL in Sparse-op-defs.h): column i of the product accumulates a(:,k)*b(k,i) for the nonzero
# b(k,i) in ascending k, skipping structural zeros of both factors. Dense storage here; zero entries are skipped as a sparse matrix
# would not store them.
function _aim_spmul(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    octave_exact() || return Matrix{Float64}(A) * Matrix{Float64}(B)
    m, ka = size(A); kb, n = size(B)
    ka == kb || throw(DimensionMismatch("operator *: nonconformant arguments (op1 is $(m)x$(ka), op2 is $(kb)x$(n))"))
    X = zeros(m, n)
    @inbounds for i in 1:n
        for k in 1:ka
            b = B[k, i]
            b == 0 && continue
            for r in 1:m
                a = A[r, k]
                a == 0 && continue
                X[r, i] += a * b
            end
        end
    end
    X
end

# sparse A \ B (A square) for sparse operands, as Octave's: UMFPACK etc. in Octave mode (osparse_mldivide), dense LU otherwise
function _aim_spsolve(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    X = if octave_exact() && osparse_available()
        osparse_mldivide(sparse(Matrix{Float64}(A)), Matrix{Float64}(B))
    elseif size(A, 1) == 0
        zeros(0, size(B, 2))
    else
        F = lu(Matrix{Float64}(A); check=false)
        issuccess(F) ? F \ Matrix{Float64}(B) : omldivide(A, B)
    end
    # the result of a sparse solve is sparse: a zero is not stored and reads back as +0 (a -0 would change dgeevx's sign() choices later)
    @inbounds for i in eachindex(X)
        X[i] == 0 && (X[i] = 0.0)
    end
    X
end

# [Q, R, E] = qr (A) of a full square matrix: dgeqp3 (jpvt = 0) and dorgqr with Octave's workspace queries; the diagonal of R is returned
function _aim_qrp(A::Matrix{Float64})
    m, n = size(A)
    if !octave_exact()
        F = qr(A, ColumnNorm())
        return Matrix{Float64}(F.Q), diag(F.R)
    end
    af = copy(A); minmn = min(m, n); tau = zeros(max(1, minmn)); jpvt = zeros(Int32, n); info = Ref{Int32}(0)
    if m > 0
        wq = zeros(1)
        ccall(_rsym(:dgeqp3_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}),
              m, n, af, m, jpvt, tau, wq, -1, info)
        lw = max(1, Int(wq[1]))
        ccall(_rsym(:dgeqp3_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}),
              m, n, af, m, jpvt, tau, zeros(lw), lw, info)
    end
    rd = [af[i, i] for i in 1:minmn]
    q = af[:, 1:m]
    if m > 0
        wq = zeros(1)
        ccall(_rsym(:dorgqr_), Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, m, minmn, q, m, tau, wq, -1, info)
        lw = max(1, Int(wq[1]))
        ccall(_rsym(:dorgqr_), Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, m, minmn, q, m, tau, zeros(lw), lw, info)
    end
    q, rd
end

# Octave's eig (A) of a real square matrix: dsyev for an exactly symmetric matrix, else dgeevx with balancing ('B', sense 'N'); with
# `vectors` the right eigenvectors as well. Returns (eigenvalues, V or nothing), complex.
function _aim_eig(A::Matrix{Float64}; vectors::Bool)
    n = size(A, 1)
    n == 0 && return ComplexF64[], vectors ? zeros(ComplexF64, 0, 0) : nothing
    if !octave_exact()
        F = vectors ? eigen(A) : nothing
        return vectors ? (ComplexF64.(F.values), ComplexF64.(F.vectors)) : (ComplexF64.(eigvals(A)), nothing)
    end
    if any(!isfinite, A)
        error("EIG: matrix contains Inf or NaN values")
    end
    job = vectors ? UInt8('V') : UInt8('N')
    if A == A'
        S = copy(A); w = zeros(n); info = Ref{Int32}(0); wq = zeros(1)
        dsyev(work, lw) = ccall(_rsym(:dsyev_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
                                job, UInt8('U'), n, S, n, w, work, lw, info, 1, 1)
        dsyev(wq, -1)
        lw = max(1, Int(wq[1]))
        dsyev(zeros(lw), lw)
        info[] == 0 || error("dsyev failed to converge")
        return ComplexF64.(w), vectors ? ComplexF64.(S) : nothing
    end
    M = copy(A); wr = zeros(n); wi = zeros(n); vl = zeros(1, 1); vr = zeros(vectors ? n : 1, vectors ? n : 1)
    ilo = Ref{Int32}(0); ihi = Ref{Int32}(0); scale = zeros(n); abnrm = Ref(0.0); rce = zeros(n); rcv = zeros(n)
    iwork = zeros(Int32, max(1, 2n - 2)); info = Ref{Int32}(0); wq = zeros(1)
    dgeevx(work, lw) = ccall(_rsym(:dgeevx_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Float64},
                                                      Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64},
                                                      Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32},
                                                      Csize_t, Csize_t, Csize_t, Csize_t),
                             UInt8('B'), UInt8('N'), job, UInt8('N'), n, M, n, wr, wi, vl, 1, vr, vectors ? n : 1, ilo, ihi,
                             scale, abnrm, rce, rcv, work, lw, iwork, info, 1, 1, 1, 1)
    dgeevx(wq, -1)
    lw = max(1, Int(wq[1]))
    dgeevx(zeros(lw), lw)
    info[] == 0 || error("dgeevx failed to converge")
    lam = ComplexF64.(wr, wi)
    vectors || return lam, nothing
    V = zeros(ComplexF64, n, n)
    j = 1
    while j <= n
        if wi[j] != 0 && j < n           # a complex pair: v_j = vr(:,j) + i vr(:,j+1), v_{j+1} its conjugate
            for i in 1:n
                V[i, j] = ComplexF64(vr[i, j], vr[i, j+1]); V[i, j+1] = ComplexF64(vr[i, j], -vr[i, j+1])
            end
            j += 2
        else
            for i in 1:n; V[i, j] = ComplexF64(vr[i, j], 0.0); end
            j += 1
        end
    end
    lam, V
end

_aim_rcond(A::Matrix{Float64}) = octave_exact() ? orcond(A) : (isempty(A) ? Inf : (F = lu(A; check=false); issuccess(F) ? LinearAlgebra.LAPACK.gecon!('1', F.factors, opnorm(A, 1)) : 0.0))

"SPExact_shift: rows of the leading block with no lead coefficients are moved into q and shifted right."
function _aim_exact_shift(h::Matrix{Float64}, q::Matrix{Float64}, iq::Int, qrows::Int, qcols::Int, neq::Int)
    hs = copy(h)
    nexact = 0
    left = 1:qcols; right = qcols+1:qcols+neq
    zr() = [i for i in 1:size(hs, 1) if all(==(0.0), view(hs, i, right))]
    zerorows = zr()
    while !isempty(zerorows) && iq <= qrows
        nz = length(zerorows)
        iq + nz <= qrows && (q[iq+1:iq+nz, :] = hs[zerorows, left])        # (beyond qrows Octave grows q; SPAmalg then returns code 61)
        hs[zerorows, :] = _aim_shiftright(hs[zerorows, :], neq)
        iq += nz
        nexact += nz
        zerorows = zr()
    end
    hs, iq, nexact
end

"SPNumeric_shift: the same for rows whose lead block is numerically singular (|diag R| <= condn in a pivoted QR)."
function _aim_numeric_shift(h::Matrix{Float64}, q::Matrix{Float64}, iq::Int, qrows::Int, qcols::Int, neq::Int, condn::Float64)
    nnumeric = 0
    left = 1:qcols; right = qcols+1:qcols+neq
    Q, rd = _aim_qrp(Matrix{Float64}(h[:, right]))
    zerorows = findall(x -> abs(x) <= condn, rd)
    while !isempty(zerorows) && iq <= qrows
        h = _aim_spmul(permutedims(Q), h)
        nz = length(zerorows)
        iq + nz <= qrows && (q[iq+1:iq+nz, :] = h[zerorows, left])
        h[zerorows, :] = _aim_shiftright(h[zerorows, :], neq)
        iq += nz
        nnumeric += nz
        Q, rd = _aim_qrp(Matrix{Float64}(h[:, right]))
        zerorows = findall(x -> abs(x) <= condn, rd)
    end
    h, iq, nnumeric
end

"SPBuild_a: the companion matrix of the remaining system, with the zero columns (and the same rows) removed; `js` the columns kept."
function _aim_build_a(h::Matrix{Float64}, qcols::Int, neq::Int)
    left = 1:qcols; right = qcols+1:qcols+neq
    hl = _aim_spsolve(-h[:, right], h[:, left])           # hs(:,left) = -hs(:,right)\hs(:,left)
    a = zeros(qcols, qcols)
    qcols > neq && (a[1:qcols-neq, neq+1:qcols] = Matrix{Float64}(I, qcols - neq, qcols - neq))
    a[qcols-neq+1:qcols, :] = hl
    js = collect(1:qcols)
    # an empty `a` has sum(abs(a)) = 0, a scalar true: Octave's `a(:,true) = []` then stops
    zc(a) = isempty(a) ? throw(ModelError("A(..,I,..) = []: index out of bounds: value 1 out of bound 0")) : vec(sum(abs.(a); dims=1)) .== 0
    zerocols = zc(a)
    while any(zerocols)
        keep = .!zerocols
        a = a[keep, keep]
        js = js[keep]
        zerocols = zc(a)
    end
    a, length(js), js
end

"SPEigensystem: eigenvalues of a' by decreasing modulus and the corresponding left eigenvectors, real part plus imaginary part."
function _aim_eigensystem(a::Matrix{Float64}, uprbnd::Float64)
    lam, W = _aim_eig(Matrix{Float64}(permutedims(a)); vectors=true)
    k = sortperm(-abs.(lam); alg=MergeSort)
    rts = lam[k]
    ws = W[:, k]
    w = real.(ws) .+ imag.(ws)
    w, rts, count(>(uprbnd), abs.(rts))
end

"SPReduced_form: solve q for the reduced form; (nonsing, b)."
function _aim_reduced_form(q::Matrix{Float64}, qrows::Int, qcols::Int, bcols::Int, neq::Int, condn::Float64)
    left = 1:qcols-qrows; right = qcols-qrows+1:qcols
    qr_ = q[:, right]; ql = q[:, left]
    nonsing = _aim_rcond(Matrix{Float64}(qr_)) > condn
    if nonsing
        X = _aim_spsolve(-qr_, ql)
        return true, X[1:neq, 1:bcols]
    end
    # rescale by dividing each row by its maximal element (a zero row gives Inf, which a sparse product never multiplies by a stored zero)
    themax = vec(maximum(abs.(qr_); dims=2))
    oneover = 1 ./ themax
    scale(M) = [(M[i, j] == 0 ? 0.0 : oneover[i] * M[i, j]) for i in 1:size(M, 1), j in 1:size(M, 2)]
    sq = scale(qr_)
    nonsing = _aim_rcond(sq) > condn
    nonsing || return false, Matrix{Float64}(undef, 0, 0)
    X = _aim_spsolve(-sq, scale(ql))
    true, X[1:neq, 1:bcols]
end

"""
    aim_spamalg(h, neq, condn, uprbnd) -> (b, aimcode)

SPAmalg with one lag and one lead on `h = g1(:, 1:3*endo_nbr)` (the Jacobian with respect to the lagged, current and leaded variables, in
declaration order). `aimcode` 1: unique solution `b` (`endo_nbr x endo_nbr`, the coefficients on the lagged variables); 3 too many
explosive roots, 4 too few, 5 singular, 61/62 too many exact/numeric shiftrights, 63 NaN or Inf, 64 problem in the eigensolver. `b` is
`nothing` unless `aimcode == 1`.
"""
function aim_spamalg(h0::AbstractMatrix{Float64}, neq::Int, condn::Float64, uprbnd::Float64)
    qrows = neq; qcols = 2neq; bcols = neq
    q = zeros(qrows, qcols)
    iq = 0
    h, iq, nexact = _aim_exact_shift(Matrix{Float64}(h0), q, iq, qrows, qcols, neq)
    iq > qrows && return nothing, 61
    h, iq, nnumeric = _aim_numeric_shift(h, q, iq, qrows, qcols, neq, condn)
    iq > qrows && return nothing, 62
    a, ia, js = _aim_build_a(h, qcols, neq)
    lgroots = 0
    if ia != 0
        if any(isnan, a) || any(isinf, a)
            return nothing, 63
        end
        w, rts, lgroots = try
            _aim_eigensystem(a, uprbnd)
        catch
            return nothing, 64
        end
        # SPCopy_w: q(lastrows, js) = w(:, 1:length(lastrows))'
        if iq < qrows
            nlast = qrows - iq
            nlast > size(w, 2) && throw(ModelError("index (_,$nlast): out of bound $(size(w, 2)) (dimensions are $(size(w, 1))x$(size(w, 2)))"))
            q[iq+1:qrows, js] = permutedims(w[:, 1:nlast])
        end
    end
    test = nexact + nnumeric + lgroots
    test > qrows && return nothing, 3
    test < qrows && return nothing, 4
    nonsing, b = _aim_reduced_form(q, qrows, qcols, bcols, neq, condn)
    nonsing ? (b, 1) : (nothing, 5)
end

"SPObstruct for one lag and one lead: the matrix `scof` (`neq x 2neq`) of the obstruction to the lagged and current coefficients."
function _aim_obstruct(cof::Matrix{Float64}, cofb::Matrix{Float64}, neq::Int)
    cb = hcat(cofb, -Matrix{Float64}(I, neq, neq))
    qs = zeros(neq, 2neq)
    qs[1:size(cb, 1), 1:size(cb, 2)] = cb
    l = 1:neq; r = neq+1:2neq
    qs[:, l] = _aim_spsolve(-qs[:, r], qs[:, l])
    scof = zeros(neq, 2neq)
    scof[:, neq+1:2neq] = _aim_spmul(cof[:, 2neq+1:3neq], qs[:, l])
    scof + cof[:, 1:2neq]
end

const _AIM_CODE_INFO = Dict(1 => 0, 2 => 102, 3 => 103, 35 => 135, 4 => 104, 45 => 145, 5 => 105, 61 => 161, 62 => 162, 63 => 163, 64 => 164)
const _AIM_MESSAGES = Dict(1 => "Aim: unique solution.", 2 => "Aim: roots not correctly computed by real_schur.", 3 => "Aim: too many big roots.",
                           35 => "Aim: too many big roots, and q(:,right) is singular.", 4 => "Aim: too few big roots.",
                           45 => "Aim: too few big roots, and q(:,right) is singular.", 5 => "Aim: q(:,right) is singular.",
                           61 => "Aim: too many exact shiftrights.", 62 => "Aim: too many numeric shiftrights.")
_aim_message(c) = get(_AIM_MESSAGES, c, "Aimerr: return code not properly specified")

"""
    aim_first_order(fm, f0, fp, fu, lli, qz_criterium; replicate=false) -> (G, H, eig, extra)

`AIM_first_order_solver.m`: `G` (n x n, columns of the states in declaration order) and `H` (n x nexo) as `solve_linear_re` returns
them, the `nspred` eigenvalues of the state transition (`dr.eigval`), `extra` empty (the AIM solver sets no gx, Gy, sdim or edim).
Failures: `ModelError` where Dynare stops with an error (aimcode outside 1..5, or the undefined `aimCode` of the intended info
conversion with `replicate`), `BlanchardKahnError` with Dynare's info(1) otherwise. Dynare 7.2 stops with "'aimCode' undefined"
instead of returning info 102..105 for aimcode 2..5 (bug `aim-code-to-info`): JDyn returns the intended info code by default.
"""
function aim_first_order(fm, f0, fp, fu, lli::AbstractMatrix{<:Integer}, qz_criterium::Real; replicate::Bool=false)
    n, k = size(f0, 1), size(fu, 2)
    order_var, state_var, cnt = dr_ordering(lli)
    ns, nspred, nsfwrd = cnt.nstatic, cnt.npred + cnt.nboth, cnt.nboth + cnt.nfwrd
    nd = nspred + nsfwrd
    g1 = hcat(Matrix{Float64}(fm), Matrix{Float64}(f0), Matrix{Float64}(fp))
    condn = 1.0e-10; uprbnd = 1 + 1.0e-6
    b, aimcode = aim_spamalg(g1, n, condn, uprbnd)
    if aimcode != 1
        if aimcode < 1 || aimcode > 5          # too big exception: error()
            throw(ModelError("Error in AIM: aimcode=$aimcode ; $(_aim_message(aimcode))"))
        end
        dynare_bug("aim-code-to-info", replicate) && throw(ModelError("'aimCode' undefined"))
        info1 = _AIM_CODE_INFO[aimcode]
        throw(BlanchardKahnError("Blanchard-Kahn conditions not satisfied (AIM): " * _aim_message(aimcode), 1.0e8, ComplexF64[], info1))
    end
    ghx = b[order_var, state_var]                         # bb(dr.order_var, dr.order_var(nstatic+(1:nspred)))
    G = zeros(n, n); H = zeros(n, k)
    G[order_var, state_var] = ghx
    if k > 0
        scof = _aim_obstruct(g1, b, n)
        scof1 = scof[:, n+1:end][:, order_var]
        ghu = octave_exact() ? omldivide(-scof1, Matrix{Float64}(fu)) : (-scof1) \ Matrix{Float64}(fu)
        H[order_var, :] = ghu
    end
    # dr.eigval = eig(kalman_transition_matrix(dr, nstatic+(1:nspred), 1:nspred)): ghx(nstatic+(1:nspred), 1:nspred)
    A = nspred > 0 ? Matrix{Float64}(ghx[ns+1:ns+nspred, 1:nspred]) : zeros(0, 0)
    eig = _aim_eig(A; vectors=false)[1]
    nba = nd - count(<(qz_criterium), abs.(eig))
    if nba != nsfwrd
        temp = sort(abs.(eig))
        if nba > nsfwrd
            temp = temp[nd-nba+1:nd-nsfwrd] .- 1 .- qz_criterium
            info1 = 3
        else
            temp = temp[nd-nsfwrd+1:nd-nba] .- 1 .- qz_criterium
            info1 = 4
        end
        pen = isempty(temp) ? 0.0 : (octave_exact() ? omtimes(reshape(temp, 1, :), reshape(temp, :, 1))[1] : sum(abs2, temp))
        kind = nba < nsfwrd ? "indeterminacy" : "no stable solution"
        throw(BlanchardKahnError("Blanchard-Kahn conditions not satisfied ($kind): $nba unstable roots for $nsfwrd forward-looking variables", pen, eig, info1))
    end
    G, H, eig, (aim=true, nd=nd)
end
