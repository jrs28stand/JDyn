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
end

_rd_norm1(a::AbstractMatrix) = isempty(a) ? 0.0 : maximum(sum(abs, a; dims=1))
_rd_log(x) = x > 0 ? log(x) : (x == 0 ? -Inf : NaN)

"`A \\ B` as LAPACK's dgesv (reference LAPACK in Octave mode): `(X, info)`; with a singular `A` (info > 0) B comes back unchanged."
function _rd_ldiv(A::Matrix{Float64}, B::Matrix{Float64})
    n = size(A, 1)
    if octave_exact()
        LU, ipiv, info = _rgetrf(A)
        info != 0 && return copy(B), info
        X = copy(B); inf2 = Ref{Int32}(0)
        ccall(_rsym(:dgetrs_), Cvoid, (Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t),
              UInt8('N'), n, size(B, 2), LU, max(1, n), ipiv, X, max(1, n), inf2, 1)
        return X, 0
    end
    F = lu(A; check=false)
    issuccess(F) ? (F \ B, 0) : (copy(B), 1)
end
_rd_mul(A, B) = octave_exact() ? omtimes(Matrix{Float64}(A), Matrix{Float64}(B)) : A * B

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
    A0, A1, A2 = Matrix{Float64}(A0), Matrix{Float64}(A1), Matrix{Float64}(A2)
    n = size(A0, 1)
    info = (0, 0.0)
    A02 = hcat(A0, A2)
    Ahat = copy(A1)
    A1i = copy(A1)
    it = 0
    while true
        inv_A02, info_inv = _rd_ldiv(A1i, A02)
        Q0 = _rd_mul(A02[:, 1:n], inv_A02)
        Q2 = _rd_mul(A02[:, n+1:end], inv_A02)
        A1i = A1i - Q0[:, n+1:end] - Q2[:, 1:n]
        A02 = hcat(-Q0[:, 1:n], -Q2[:, n+1:end])
        Ahat = Ahat - Q2[:, 1:n]
        crit = _rd_norm1(A02[:, 1:n])
        if crit < tol
            _rd_norm1(A02[:, n+1:end]) < tol && break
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
    A2, A1, A0 = Matrix{Float64}(A), Matrix{Float64}(B), Matrix{Float64}(C)     # the mex's names: A0 + A1 G + A2 G^2 = 0
    n = size(A0, 1)
    Id = Matrix{Float64}(I, n, n)
    info = (0, 0.0)
    D02, _ = _rd_ldiv(-A1, hcat(A0, A2))
    G = D02[:, 1:n]
    P = D02[:, n+1:end]
    it = 0
    while true
        D0, D2 = D02[:, 1:n], D02[:, n+1:end]
        tmp_inv = Id - _rd_mul(D0, D2) - _rd_mul(D2, D0)
        tmp = hcat(_rd_mul(D0, D0), _rd_mul(D2, D2))
        tmp, info_inv = _rd_ldiv(tmp_inv, tmp)
        G_new = G + _rd_mul(P, tmp[:, 1:n])
        P_new = _rd_mul(P, tmp[:, n+1:end])
        crit = _rd_norm1(G_new - G)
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
        G, P, D02 = G_new, P_new, tmp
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
        Q = oct ? oqr_q(jac[:, S.index_s]) : Matrix{Float64}(qr(jac[:, S.index_s]).Q)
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
