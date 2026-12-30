# Cycle reduction and logarithmic reduction for the quadratic matrix equation A0 + A1 X + A2 X^2 = 0
# (`dr=cycle_reduction`, `dr=logarithmic_reduction` of stoch_simul): ports of Dynare 7.2's
# mex/sources/cycle_reduction/mexFunction.f08 and mex/sources/logarithmic_reduction/mexFunction.f08 (what Dynare runs under Octave
# and MATLAB), and of the reduction branch of matlab/stochastic_solver/dyn_first_order_solver.m. Follows pydyn/reduction.py
# (GPL-3.0-or-later).
#
# `info` is 0 or (code, value):
#   401 cycle reduction reached max_it (value: log of the 1-norm of the current A1)
#   402 cycle reduction met NaN or a singular A1 (same value)
#   403 residual check failed (value: log of the residual 1-norm)
#   411 logarithmic reduction reached max_it (value: log of the last increment)
#   412 logarithmic reduction met NaN or a singular matrix (value: 1)
#   413 residual check failed
#
# Differences to the m-files of matlab/missing/mex that the mex files (hence Dynare under Octave) have, and that are kept:
# `logarithmic_reduction` returns the iterate before the last one when it stops, and a singular matrix is reported through `info`.
# The mex `cycle_reduction` does not return when the iteration fails (401, 402): it goes on to compute X and, if the residual check
# is on, reports 403 instead whenever X does not solve the equation to tol.
#
# Dynare 7.2 bug `cycle-reduction-check` (corrected unless replicate_dynare_bugs): the mex reads its fifth argument twice, as
# max_it and as the object `ch` whose presence switches the residual check on, so dyn_first_order_solver.m's call
# `cycle_reduction(A1, B1, C1, tol, maxiter)` always checks the residual and fails with 403 where norm(A0 + A1 X + A2 X^2, 1) > tol
# although the iteration converged (the check is not scale invariant).

const REDUCTION_MESSAGES = Dict{Int,String}(
    401 => "Cycle reduction reached the iteration limit. Try increasing maxit.",
    402 => "Cycle reduction terminated with NaN/Inf.",
    403 => "Cycle reduction converged to a solution that does not solve the matrix equation.",
    411 => "Logarithmic reduction reached the iteration limit. Try increasing maxit.",
    412 => "Logarithmic reduction terminated with NaN/Inf.",
    413 => "Logarithmic reduction converged to a solution that does not solve the matrix equation.")

"A settings record for `first_order(...; reduction=)`: kind `:cycle` or `:logarithmic`."
struct ReductionSpec
    kind::Symbol
    tol::Float64
    maxiter::Int
    check::Bool          # the mex's residual check (Dynare's actual behaviour, the bug; replicate_dynare_bugs)
    dynare_call::Bool    # the call is dyn_first_order_solver.m's (a residual above tol is then a case of the Dynare bug)
    replicate::Bool      # replicate_dynare_bugs, for logarithmic reduction (`logarithmic-reduction-unchecked`)
end
ReductionSpec(kind, tol, maxiter, check, dynare_call) = ReductionSpec(kind, tol, maxiter, check, dynare_call, false)

_rd_norm1(a::AbstractMatrix) = isempty(a) ? 0.0 : maximum(sum(abs, a; dims=1))
_rd_log(x) = x > 0 ? log(x) : (x == 0 ? -Inf : NaN)

"`A \\ B` as LAPACK's dgesv (reference LAPACK in Octave mode): `(X, info)`; with a singular `A` (info > 0) B comes back unchanged."
function _rd_ldiv(A::Matrix{Float64}, B::Matrix{Float64})
    X = similar(B)
    info = _rd_ldiv!(X, similar(A), A, B)
    X, info
end

"""
`X = A \\ B` into `X` (same size as `B`), with `LU` (same size as `A`) as the workspace of the factorisation: the same LAPACK calls as
`_rd_ldiv` (dgetrf on a copy of `A`, dgetrs on a copy of `B`), without allocating them. Returns `info`; a singular `A` leaves `X = B`.
"""
function _rd_ldiv!(X::Matrix{Float64}, LU::Matrix{Float64}, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    n = size(A, 1)
    copyto!(LU, A)
    if octave_exact()
        ipiv = zeros(Int32, n); inf1 = Ref{Int32}(0)
        ccall(_rsym(:dgetrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}), n, n, LU, max(1, n), ipiv, inf1)
        copyto!(X, B)
        inf1[] != 0 && return Int(inf1[])
        inf2 = Ref{Int32}(0)
        ccall(_rsym(:dgetrs_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
              UInt8('N'), n, size(X, 2), LU, max(1, n), ipiv, X, max(1, n), inf2, 1)
        return 0
    end
    F = lu!(LU; check=false)
    copyto!(X, B)
    issuccess(F) || return 1
    ldiv!(F, X)
    0
end
_rd_mul(A, B) = octave_exact() ? omtimes(Matrix{Float64}(A), Matrix{Float64}(B)) : A * B

"""
`C = A * B` into `C` as `_rd_mul` computes it (Octave mode: `omtimes`, i.e. the reference dgemm for a matrix product, here on the operands
in place; otherwise Julia's `*`, i.e. `mul!`), for `A` and `B` that are matrices or views of whole columns of one.
"""
function _rd_mul!(C::StridedMatrix{Float64}, A::StridedMatrix{Float64}, B::StridedMatrix{Float64})
    if octave_exact()
        m, k = size(A); n = size(B, 2)
        if m > 1 && n > 1 && k > 0                      # omtimes' dgemm case (no scalar or vector operand, nothing empty)
            _rdgemm!(C, 'N', 'N', A, B)
        else
            copyto!(C, omtimes(Matrix{Float64}(A), Matrix{Float64}(B)))
        end
    else
        mul!(C, A, B)
    end
    C
end
_rd_asmat(A::Matrix{Float64}) = A
_rd_asmat(A::AbstractMatrix) = Matrix{Float64}(A)

"First to last column with a non-zero."
function _rd_span(A::Matrix{Float64})
    a = findfirst(j -> any(!=(0.0), view(A, :, j)), axes(A, 2))
    a === nothing && return 1:0
    a:findlast(j -> any(!=(0.0), view(A, :, j)), axes(A, 2))
end
_rd_rows(A, S) = [i for i in axes(A, 1) if any(!=(0.0), view(A, i, S))]

"""
The iteration of `cycle_reduction` without the columns and rows of `A0` and `A2` that are zero (they stay zero): the lagged matrix has non-zeros in the columns of the
states only, the led one in those of the jumpers. `(X, iterations)`, or nothing where it does not simply converge (the full version then says what Dynare reports).
Default mode only; as pydyn's `_cycle_reduction_columns`.
"""
function _cycle_reduction_columns(A0::Matrix{Float64}, A1::Matrix{Float64}, A2::Matrix{Float64}, tol::Real, max_it::Integer)
    n = size(A0, 1)
    S, F = _rd_span(A0), _rd_span(A2)
    (isempty(S) || isempty(F)) && return nothing
    s, f = length(S), length(F); m = s + f
    r0, r2 = _rd_rows(A0, S), _rd_rows(A2, F)
    a0, a2 = A0[r0, S], A2[r2, F]
    A1i, Ahat, LU = copy(A1), copy(A1), similar(A1)
    x, Q0, Q2 = zeros(n, m), zeros(length(r0), m), zeros(length(r2), m)
    for it in 0:max_it
        fill!(x, 0.0)
        @inbounds for j in 1:s, i in eachindex(r0); x[r0[i], j] = a0[i, j]; end
        @inbounds for j in 1:f, i in eachindex(r2); x[r2[i], s+j] = a2[i, j]; end
        copyto!(LU, A1i)
        lu_ = lu!(LU; check=false)
        issuccess(lu_) || return nothing
        ldiv!(lu_, x)
        mul!(Q0, a0, view(x, S, :)); mul!(Q2, a2, view(x, F, :))
        @inbounds for j in 1:f, i in eachindex(r0); A1i[r0[i], F[j]] -= Q0[i, s+j]; end
        @inbounds for j in 1:s, i in eachindex(r2)
            A1i[r2[i], S[j]] -= Q2[i, j]; Ahat[r2[i], S[j]] -= Q2[i, j]
        end
        @inbounds for j in 1:s, i in eachindex(r0); a0[i, j] = -Q0[i, j]; end
        @inbounds for j in 1:f, i in eachindex(r2); a2[i, j] = -Q2[i, s+j]; end
        c0, c2 = _rd_norm1(a0), _rd_norm1(a2)
        isfinite(c0 + c2) || return nothing
        if c0 < tol && c2 < tol
            lu_ = lu!(Ahat; check=false)
            issuccess(lu_) || return nothing
            y = ldiv!(lu_, -A0[:, S])
            all(isfinite, y) || return nothing
            X = zeros(n, n); X[:, S] = y
            return X, it + 1
        end
    end
    nothing
end

"The iteration of `logarithmic_reduction` without the zero columns, as `_cycle_reduction_columns`."
function _logarithmic_reduction_columns(A0::Matrix{Float64}, A1::Matrix{Float64}, A2::Matrix{Float64}, tol::Real, max_it::Integer)
    n = size(A0, 1)
    S, F = _rd_span(A0), _rd_span(A2)
    (isempty(S) || isempty(F)) && return nothing
    s = length(S); is, jf = 1:s, s+1:s+length(F)
    solve!(M, B) = (l = lu!(M; check=false); issuccess(l) ? ldiv!(l, B) : nothing)
    d = solve!(-A1, hcat(A0[:, S], A2[:, F]))
    d === nothing && return nothing
    G, P = d[:, is], d[:, jf]
    M, t = zeros(n, n), similar(d)
    for it in 0:max_it
        D0, D2 = view(d, :, is), view(d, :, jf)
        fill!(M, 0.0); for i in 1:n; M[i, i] = 1.0; end
        mul!(view(M, :, F), D0, view(D2, S, :), -1.0, 1.0)
        mul!(view(M, :, S), D2, view(D0, F, :), -1.0, 1.0)
        mul!(view(t, :, is), D0, view(D0, S, :)); mul!(view(t, :, jf), D2, view(D2, F, :))
        solve!(M, t) === nothing && return nothing
        Gn = G + P * view(t, F, is)
        crit = _rd_norm1(Gn - G)
        isfinite(crit) || return nothing
        if crit < tol
            X = zeros(n, n); X[:, S] = G
            return X, it + 1
        end
        G, P = Gn, P * view(t, F, jf)
        d, t = t, d
    end
    nothing
end

"""
    cycle_reduction(A0, A1, A2, tol, max_it; check=false, dynare_call=false, stats=nothing) -> (X, info)

`[X, info] = cycle_reduction(A0, A1, A2, tol, max_it[, ch])` of Dynare's mex: solves `A0 + A1 X + A2 X^2 = 0`.
`check=false`: the m-file's flow (a failed iteration, 401 or 402, returns at once with X zero). `check=true`: the mex's flow when
it is given `max_it` (Dynare's actual behaviour): the loop's failure only leaves the loop, X is still computed and the residual
checked (403 when it exceeds tol). `dynare_call=true`: a residual above tol is a case of the Dynare bug `cycle-reduction-check`
(warned about; `check` says whether it is reproduced). `stats` (a Dict) receives `:iterations`.
"""
function cycle_reduction(A0::AbstractMatrix, A1::AbstractMatrix, A2::AbstractMatrix, tol::Real, max_it::Integer;
                         check::Bool=false, stats=nothing, dynare_call::Bool=false)
    A0, A1, A2 = _rd_asmat(A0), _rd_asmat(A1), _rd_asmat(A2)          # read only
    n = size(A0, 1)
    info = (0, 0.0)
    if !octave_exact() && n > 0
        r = _cycle_reduction_columns(A0, A1, A2, tol, max_it)
        if r !== nothing && !((check || dynare_call) && _rd_norm1(A0 + (A1 + A2 * r[1]) * r[1]) > tol)
            stats === nothing || (stats[:iterations] = r[2])
            return r[1], info
        end
    end
    # the iteration's matrices, updated in place (views of column blocks instead of slices; the same products and solves)
    A02 = hcat(A0, A2)
    Ahat = copy(A1)
    A1i = copy(A1)
    inv_A02 = similar(A02); LU = similar(A1i)
    Q0 = similar(A02); Q2 = similar(A02)
    blk = Matrix{Float64}(undef, n, n)                 # a column block copied out for the norm (as the slice it replaces)
    c1, c2 = 1:n, n+1:2n
    it = 0
    while true
        info_inv = _rd_ldiv!(inv_A02, LU, A1i, A02)
        _rd_mul!(Q0, view(A02, :, c1), inv_A02)
        _rd_mul!(Q2, view(A02, :, c2), inv_A02)
        A1i .= A1i .- view(Q0, :, c2) .- view(Q2, :, c1)
        view(A02, :, c1) .= .-view(Q0, :, c1)
        view(A02, :, c2) .= .-view(Q2, :, c2)
        Ahat .= Ahat .- view(Q2, :, c1)
        crit = _rd_norm1(copyto!(blk, view(A02, :, c1)))
        if crit < tol
            _rd_norm1(copyto!(blk, view(A02, :, c2))) < tol && break
        elseif it == max_it
            info = (401, _rd_log(_rd_norm1(A1i)))
            break
        elseif isnan(crit) || info_inv != 0
            info = (402, _rd_log(_rd_norm1(A1i)))
            break
        end
        it += 1
    end
    stats === nothing || (stats[:iterations] = it + 1)
    solveX() = first(_rd_ldiv(Ahat, -A0))
    resid(X) = _rd_norm1(A0 + _rd_mul(A1 + _rd_mul(A2, X), X))
    if info[1] != 0 && !check
        if dynare_call          # would the mex (which goes on and checks the residual) have reported 403?
            resid(solveX()) > tol && dynare_bug("cycle-reduction-check", false)
        end
        return zeros(n, n), info
    end
    X = solveX()
    if check || dynare_call
        res = resid(X)
        if res > tol && dynare_bug("cycle-reduction-check", check)
            info = (403, _rd_log(res))
        end
    end
    X, info
end

"""
    logarithmic_reduction(A, B, C, tol, max_it; check=false, stats=nothing) -> (G, info)

`[G, info] = logarithmic_reduction(A, B, C, tol, max_it[, ch])` of Dynare's mex: solves `A G^2 + B G + C = 0`
(`dyn_first_order_solver.m` calls it with `(C1, B1, A1)`).
"""
function logarithmic_reduction(A::AbstractMatrix, B::AbstractMatrix, C::AbstractMatrix, tol::Real, max_it::Integer;
                               check::Bool=false, stats=nothing)
    A2, A1, A0 = _rd_asmat(A), _rd_asmat(B), _rd_asmat(C)     # the mex's names: A0 + A1 G + A2 G^2 = 0 (read only)
    n = size(A0, 1)
    info = (0, 0.0)
    if !octave_exact() && n > 0
        r = _logarithmic_reduction_columns(A0, A1, A2, tol, max_it)
        if r !== nothing && !(check && _rd_norm1(A0 + (A1 + A2 * r[1]) * r[1]) > tol)
            stats === nothing || (stats[:iterations] = r[2])
            return r[1], info
        end
    end
    Id = Matrix{Float64}(I, n, n)
    acc = octave_exact() && ref_available()
    D02, _ = _rd_ldiv(-A1, hcat(A0, A2))
    G = D02[:, 1:n]
    P = D02[:, n+1:end]
    c1, c2 = 1:n, n+1:2n
    # buffers: products, the right-hand side and solution of the solve, the next G and P (swapped with G and P), the factorisation
    M1 = Matrix{Float64}(undef, n, n); M2 = similar(M1)
    tmp_inv = similar(M1); LU = similar(M1)
    rhs = Matrix{Float64}(undef, n, 2n); tmp = similar(rhs)
    G_new = similar(M1); P_new = similar(M1); dG = similar(M1)
    it = 0
    while true
        D0, D2 = view(D02, :, c1), view(D02, :, c2)
        if acc                                          # matmul_add with beta = 1: the products are added to Id one by one (the sums differ in the last bit)
            copyto!(tmp_inv, _rdgemm_acc('N', 'N', D2, .-D0, _rdgemm_acc('N', 'N', D0, .-D2, Id)))
        else
            _rd_mul!(M1, D0, D2); _rd_mul!(M2, D2, D0)
            tmp_inv .= Id .- M1 .- M2
        end
        _rd_mul!(view(rhs, :, c1), D0, D0); _rd_mul!(view(rhs, :, c2), D2, D2)
        info_inv = _rd_ldiv!(tmp, LU, tmp_inv, rhs)
        if acc
            copyto!(G_new, _rdgemm_acc('N', 'N', P, view(tmp, :, c1), G))
        else
            _rd_mul!(M1, P, view(tmp, :, c1))
            G_new .= G .+ M1
        end
        _rd_mul!(P_new, P, view(tmp, :, c2))
        dG .= G_new .- G
        crit = _rd_norm1(dG)
        if crit < tol
            break
        elseif it == max_it
            info = (411, _rd_log(crit))
            break
        elseif isnan(crit) || info_inv != 0
            info = (412, 1.0)
            break
        end
        it += 1
        G, G_new = G_new, G
        P, P_new = P_new, P
        D02, tmp = tmp, D02
    end
    stats === nothing || (stats[:iterations] = it + 1)
    if check
        res = _rd_norm1(A0 + _rd_mul(A1 + _rd_mul(A2, G), G))
        res > tol && (info = (413, _rd_log(res)))
    end
    G, info
end

"A Blanchard-Kahn style failure of the reduction solvers: `info` = (code, value) of Dynare."
struct ReductionError <: Exception
    msg::String
    info::Tuple{Int,Float64}
end
Base.showerror(io::IO, e::ReductionError) = print(io, "ReductionError: ", e.msg)

"""
The mex of logarithmic reduction stops on the size of its last increment and checks no residual, so it can return matrices that do not solve
`A X^2 + B X + C = 0` without an error (`logarithmic-reduction-unchecked`). Corrected: stop when the residual is not small against the terms
of the equation.
"""
function _check_logarithmic_reduction(A, B, C, X, replicate::Bool)
    BX, AXX = B * X, A * (X * X)
    res = _rd_norm1(C + BX + AXX)
    scale = _rd_norm1(C) + _rd_norm1(BX) + _rd_norm1(AXX)
    res <= 1e-6 * scale && return
    dynare_bug("logarithmic-reduction-unchecked", replicate) && return
    # Dynare's code and text for a reduction that did not solve the equation: an estimation gives the draw its penalty
    throw(ReductionError(REDUCTION_MESSAGES[413] * " Use the default solver or dr=cycle_reduction.", (413, log1p(res))))
end

"""
    solve_linear_re_reduction(fm, f0, fp, fu, lli, red::ReductionSpec) -> (G, H, eig, extra)

The reduction branch of `dyn_first_order_solver.m` (`task ~= 1`): the dynamic block's quadratic matrix equation is solved by cycle or
logarithmic reduction instead of QZ. Dynare computes no eigenvalues, `sdim` or `edim` there, and does not check the Blanchard-Kahn
conditions; `extra.reduced` is true.
"""
function solve_linear_re_reduction(fm, f0, fp, fu, lli::AbstractMatrix{<:Integer}, red::ReductionSpec)
    n, k = size(f0, 1), size(fu, 2)
    S = _octave_structure(lli, k)
    ov, ns, npred, nboth, nfwrd = S.ov, S.ns, S.npred, S.nboth, S.nfwrd
    nspred, nsfwrd, ndyn = S.nspred, S.nsfwrd, S.ndyn
    kindname = red.kind === :cycle ? "cycle" : "logarithmic"
    sv = ov[ns+1:ns+nspred]
    c1, c2, c3 = S.jcols
    jac = hcat(fm[:, c1], f0[:, c2], fp[:, c3], fu)
    all(isfinite, jac) || throw(BlanchardKahnError("the Jacobian of the dynamic model contains NaN or Inf"))
    S.n_current < n && throw(ReductionError("The $kindname reduction algorithm can't be used when the coefficient matrix for current " *
                                            "variables isn't invertible", (0, 0.0)))
    oct = octave_exact()
    local Q = nothing
    if ns > 0
        Q = oct ? oqr_q(jac[:, S.index_s]) : qr(jac[:, S.index_s]).Q
        aa = oct ? omtimes(Q, jac; ta=true) : Q' * jac
    else
        aa = jac
    end
    A = aa[:, S.index_m]
    B = zeros(n, n); B[:, S.cols_b] = aa[:, S.index_c]
    C = aa[:, S.index_p]
    r = S.row_indx
    A1 = hcat(aa[r, S.index_m], zeros(ndyn, nfwrd))
    npred0 = length(S.index_0m)
    B1 = hcat(aa[r, S.index_0m], aa[r, S.index_0p])
    C1 = hcat(zeros(ndyn, npred), aa[r, S.index_p])
    stats = nothing
    X, info = if red.kind === :cycle
        cycle_reduction(A1, B1, C1, red.tol, red.maxiter; check=red.check, dynare_call=red.dynare_call)
    else
        logarithmic_reduction(C1, B1, A1, red.tol, red.maxiter; check=red.check)
    end
    if info[1] != 0
        throw(ReductionError(REDUCTION_MESSAGES[info[1]], (info[1], Float64(info[2]))))
    end
    red.kind === :logarithmic && _check_logarithmic_reduction(C1, B1, A1, X, red.replicate)
    ghx = X[:, 1:nspred]
    hx = ghx[1:nspred, :]
    gx = ghx[npred+1:end, :]
    mt(a, b) = oct ? omtimes(a, b) : a * b
    if ns > 0
        temp = mt(mt(-C[1:ns, :], gx), hx)
        b10, b11 = B[1:ns, 1:ns], B[1:ns, ns+1:end]
        temp = temp - A[1:ns, :]
        rhs = temp - mt(b11, ghx)
        temp = oct ? omldivide(b10, rhs) : b10 \ rhs
        ghx = vcat(temp, ghx)
    end
    A_ = hcat(B[:, 1:ns], mt(C, gx) + B[:, ns+1:ns+nspred], B[:, ns+nspred+1:end])
    H = zeros(n, k)
    G = zeros(n, n)
    if k > 0
        fu_ = ns > 0 ? (oct ? omtimes(Q, jac[:, S.innov]; ta=true) : Q' * jac[:, S.innov]) : jac[:, S.innov]
        H[ov, :] = oct ? omldivide(-A_, fu_) : -A_ \ fu_
    end
    G[ov, sv] = ghx
    G, H, ComplexF64[], (gx=Matrix{Float64}(gx), hx=Matrix{Float64}(hx), sdim=0, edim=0, nd=S.nd, full_rank=true, backward=false, reduced=true)
end

# ------------------------------------------------------------------------------------------ order 2 on Dynare's MATLAB path
"""
The model's Hessian as the sparse matrix `g2(:, kk2(idx, idx))` of dyn_second_order_solver.m: `n x length(idx)^2`, the symmetric entries
(`build_two_dim_hessian.m` stores both orderings), in Octave's compressed-column order, for the columns `idx` of the model's
`[y(-1), y, y(+1), u]` layout.
"""
function _hessian_columns(r, c, v, n::Int, nk::Int, idx::AbstractVector{<:Integer})
    pos = zeros(Int, nk); for (p, i) in enumerate(idx); pos[i] = p; end
    ni = length(idx)
    I = Int[]; Jc = Int[]; V = Float64[]
    for k in eachindex(r)
        p, q = pos[c[k, 1]], pos[c[k, 2]]
        (p == 0 || q == 0) && continue
        push!(I, r[k]); push!(Jc, (q - 1) * ni + p); push!(V, v[k])
        if c[k, 1] != c[k, 2]
            push!(I, r[k]); push!(Jc, (p - 1) * ni + q); push!(V, v[k])
        end
    end
    sparse(I, Jc, V, n, ni * ni)
end

"""
    second_order_dynare(m, sol::FirstOrderSolution; Sigma_e=nothing, threads=1, route=nothing) -> Dict

`dyn_second_order_solver.m` (stochastic_solver/), Dynare's default order-2 path (k_order_solver unset): the second-order terms `ghxx`,
`ghxu`, `ghuu`, `ghs2` and `fuu` from a first-order solution, by Dynare's own MEX files compiled unchanged into libjdyn_mex
(deps/korder/build_mex.sh): `gensylv` (the Sylvester equation of ghxx, libkorder's sylv), `sparse_hessian_times_B_kronecker_C` and
`A_times_B_kronecker_C`; the other products and solves are Octave's (`omtimes`, `omldivide`, sparse times full) in Octave mode.
Without the library (`mex_available()` false) the dense Kronecker form of the ghxx equation is solved (up to 8000 unknowns) with a warning.
In the default mode, models with `_PRODUCTS_FROM_STATES` states or more solve the same equations by the matrix products of third_order.jl (`route`: `:dynare`, `:products`, or
nothing for this rule).
"""
function second_order_dynare(m::Model, sol::FirstOrderSolution; Sigma_e=nothing, threads::Int=1, route::Union{Nothing,Symbol}=nothing)
    n, nx = m.n_endo, m.n_exo
    sol.loglinear && throw(KOrderError("Loglinear options currently only works at order 1"))
    lli = m.lead_lag_incidence
    _check_order_against_leads_lags(m, 2)
    ov, sv, cnt = dr_ordering(lli)
    nstatic, npred, nboth, nfwrd = cnt.nstatic, cnt.npred, cnt.nboth, cnt.nfwrd
    nspred, nsfwrd = npred + nboth, nboth + nfwrd
    oct = octave_exact()
    mul(A, B) = oct ? omtimes(A, B) : A * B                                   # Octave's full * full (dgemm, dgemv)
    ldiv(A, B) = oct ? omldivide(A, B) : A \ B
    spmul(S, B) = oct ? _aim_spmul(S, B) : S * B                              # g1 is sparse in Dynare: sparse * full
    ghx = Matrix{Float64}(sol.G[ov, sv]); ghu = Matrix{Float64}(sol.H[ov, :])
    g1 = sol.jacobian
    klag = nstatic .+ (1:nspred)
    kcurr = findall(>(0), lli[ov, 2])
    klead = nstatic + npred .+ (1:nsfwrd)
    ilag, icurr, ilead = ov[klag], n .+ ov[kcurr], 2n .+ ov[klead]
    kk1 = vcat(ilag, icurr, ilead, 3n .+ (1:nx))
    nk = 3n + nx
    r, c, v = dynamic_sparse_derivs(m, 2, repeat(sol.ys, 3), exo_steady(m), sol.params, sol.ys)
    all(isfinite, v) || throw(ModelError("The Hessian of the dynamic model used for second order solutions must not contain Inf or NaN"))
    if route === :products || route === nothing && !oct && _PRODUCTS[] && nspred >= _PRODUCTS_FROM_STATES && n_exo_det(m) == 0
        got = solve_by_products(m, ((Int[], zeros(Int, 0, 1), Float64[]), (r, c, v)), Matrix{Float64}(Sigma_e === nothing ? m.Sigma_e : Sigma_e), 1.0; first=(ghx, ghu), g1=Matrix{Float64}(g1[:, 1:nk]))
        if got !== nothing
            return merge!(Dict{String,Any}(k => got[k] for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "fuu", "_risk")),
                          Dict{String,Any}("ys" => sol.ys, "order_var" => ov, "state_var" => sv, "order" => 2, "params" => copy(sol.params), "_counts" => cnt))
        end
    end
    G1 = _hessian_columns(r, c, v, n, nk, kk1)                                 # g2(:, kk2(kk1, kk1))
    A = zeros(n, n)
    A[:, kcurr] = g1[:, icurr]
    A[:, klag] = A[:, klag] + spmul(g1[:, ilead], ghx[klead, :])
    B = zeros(n, n)
    B[:, nstatic+npred+1:end] = g1[:, ilead]
    C = ghx[klag, :]
    zx = vcat(Matrix{Float64}(I, nspred, nspred), ghx[kcurr, :], mul(ghx[klead, :], ghx[klag, :]), zeros(nx, nspred))
    zu = vcat(zeros(nspred, nx), ghu[kcurr, :], mul(ghx[klead, :], ghu[klag, :]), Matrix{Float64}(I, nx, nx))
    use_mex = mex_available()
    use_mex || warn_once(m, "Dynare's MEX files of the second-order solver (gensylv, sparse_hessian_times_B_kronecker_C, A_times_B_kronecker_C) are not available (deps/korder/build_mex.sh): JDyn solves the second-order equations densely")
    shk(S, Bm...) = use_mex ? mex_call("sparse_hessian_times_B_kronecker_C", 1, S, Bm..., threads)[1] : _dense_hessian_kron(S, Bm...)
    akron(Am, Bm...) = use_mex ? mex_call("A_times_B_kronecker_C", 1, Am, Bm...)[1] : Am * (length(Bm) == 1 ? kron(Bm[1], Bm[1]) : kron(Bm[1], Bm[2]))
    # ghxx = gensylv(2, A, B, C, -rhs)
    rhs = -shk(G1, zx)
    ghxx = if use_mex
        mex_call("gensylv", 1, 2, A, B, C, rhs)[1]
    else
        K = kron(C, C)
        nunk = n * size(K, 1)
        nunk > 8000 && throw(ModelError("the second-order system has $nunk unknowns, more than JDyn's dense solver takes (8000) without Dynare's gensylv"))
        reshape((kron(Matrix{Float64}(I, size(K, 1), size(K, 1)), A) + kron(permutedims(K), B)) \ vec(rhs), n, size(K, 1))
    end
    # ghxu
    rhs = shk(G1, zx, zu)
    abcOut = akron(ghxx, ghx[klag, :], ghu[klag, :])
    rhs = -rhs - mul(B, abcOut)
    ghxu = ldiv(A, rhs)
    # ghuu
    rhs = shk(G1, zu)
    B1 = akron(mul(B, ghxx), ghu[klag, :])
    rhs = -rhs - B1
    ghuu = ldiv(A, rhs)
    # ghs2
    O1 = zeros(n, nstatic); O2 = zeros(n, nfwrd)
    LHS = zeros(n, n)
    LHS[:, kcurr] = g1[:, icurr]
    E = Matrix{Float64}(I, n, n)
    Gl = _hessian_columns(r, c, v, n, nk, ilead)                               # g2(:, kk2(ilead, ilead))
    B1 = shk(Gl, ghu[klead, :])
    RHS = zeros(n, nx^2)
    RHS = RHS + spmul(g1[:, ilead], ghuu[klead, :]) + B1
    LHS = LHS + spmul(g1[:, ilead], E[klead, :] + hcat(O1[klead, :], ghx[klead, :], O2[klead, :]))
    Sg = Sigma_e === nothing ? m.Sigma_e : Sigma_e
    fuu = vec(mul(RHS, reshape(vec(Matrix{Float64}(Sg)), :, 1)))
    ghs2 = vec(ldiv(LHS, reshape(-fuu, :, 1)))
    Dict{String,Any}("ys" => sol.ys, "order_var" => ov, "state_var" => sv, "ghx" => ghx, "ghu" => ghu, "ghxx" => ghxx, "ghxu" => ghxu,
                     "ghuu" => ghuu, "ghs2" => ghs2, "fuu" => fuu, "order" => 2, "params" => copy(sol.params), "_counts" => cnt, "_risk" => (LHS, RHS))
end

# A * (B kron C) (or B kron B) for the dense fallback, A a sparse Hessian that is symmetric in the way the MEX file assumes
_dense_hessian_kron(S, Bm) = Matrix(S) * kron(Bm, Bm)
_dense_hessian_kron(S, Bm, Cm) = Matrix(S) * kron(Bm, Cm)

"""
    second_order_dr(m; ys=nothing, params=nothing, qz_criterium=nothing, loglinear=nothing, Sigma_e=nothing, pruning=nothing, sol=nothing) -> Dict

Dynare's default order-2 decision rule (`options_.k_order_solver` unset): the first-order solution (given as `sol`, else computed as
`first_order` does, with the statement's dr=/aim_solver options) and `second_order_dynare` on it, as a Dict that `simulate`, `irf`, the
moments and the estimation take like `k_order`'s at order 2 (no folded tensors `g_i`).
"""
function second_order_dr(m::Model; ys=nothing, params=nothing, qz_criterium=nothing, loglinear=nothing, Sigma_e=nothing, pruning=nothing, sol=nothing)
    so = stoch_options(m)
    pruning === nothing && (pruning = get(so, "pruning", false) == true)
    2 > m.max_deriv_order && throw(KOrderError("the preprocessor output only has derivatives up to order " *
        "$(m.max_deriv_order); load the model with `JDyn.load(file; output=\"third\")` (or \"second\") or set order in the .mod file"))
    sol === nothing && (sol = first_order(m; ys=ys, params=params, qz_criterium=qz_criterium, loglinear=loglinear))
    d = second_order_dynare(m, sol; Sigma_e=Sigma_e)
    d["pruning"] = pruning
    d
end

"""
    solve_decision_rule(m, order; pruning=nothing, kos=nothing, kw...) -> Dict

The decision rule Dynare's `resol` gives at `order` (the Dict `simulate`, `irf` and the moments take): `as_dr(first_order(m))` at order 1,
Dynare's MATLAB solver (`second_order_dr`, dyn_second_order_solver.m with gensylv) at order 2, and the k-order library
(`k_order_solver` set, or order >= 3). `kos` defaults to the `k_order_solver` option of the model's statements.
"""
function solve_decision_rule(m::Model, order::Integer; pruning=nothing, kos=nothing, ys=nothing, params=nothing, qz_criterium=nothing,
                             loglinear=nothing, Sigma_e=nothing)
    kos === nothing && (kos = get(stoch_options(m), "k_order_solver", false) == true)
    if order == 1 && !kos
        return as_dr(first_order(m; ys=ys, params=params, qz_criterium=qz_criterium, loglinear=loglinear))
    elseif order == 2 && !kos
        return second_order_dr(m; ys=ys, params=params, qz_criterium=qz_criterium, loglinear=loglinear, Sigma_e=Sigma_e, pruning=pruning)
    end
    k_order(m; order=order, ys=ys, params=params, qz_criterium=qz_criterium, loglinear=loglinear, Sigma_e=Sigma_e, pruning=pruning)
end
