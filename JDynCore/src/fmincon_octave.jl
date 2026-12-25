# Port of the optim package 1.6.2 (Octave Forge) fmincon.m and what it calls for the problems Dynare poses (bound constraints only),
# with Octave 8.4's sqp.m / qp.m and the active-set QP solver __qp__ of libinterp/corefcn/__qp__.cc.
# Dynare under Octave (dynare_minimize_objective.m, case 1; osr with opt_algo=1) calls
#     fmincon (func, x0, [], [], [], [], lb, ub, [], optimset ('display', 'iter', 'MaxFunEvals', 100000, 'TolFun', 1e-8, 'TolX', 1e-6,
#                                                              'Algorithm', 'active-set'))
# i.e. the `octave_sqp` backend (private/__octave_sqp_wrapper__.m: Octave's `sqp`, with the finite-difference gradient of
# private/__dfdp__.m). (With analytic_derivation Dynare replaces the options and the default backend lm_feasible runs: src/analytic_derivation.jl.)
#
# Written from the published algorithms and the m-files shipped with Octave 8.4 and optim 1.6.2 (GPL-3.0-or-later; Copyright (C)
# 2005-2023 The Octave Project Developers, Copyright (C) 2009-2019 Olaf Till), following pydyn's port (src/pydyn/fmincon.py) and
# modified for Julia. Every product, sum and association is the one Octave's code makes: matrix products and norms in the order of the
# reference BLAS (`_sq`, `_sqvt`, `_sqdot`, `_onorm`), the factorisations (dgesvd, dpotrf, dpotri, dsyev) by the reference LAPACK that
# Octave links (src/reflapack.jl). In `__qp__.cc`, `pz = -rHinv * Zt * g` is ((-rHinv)*Zt)*g, and in sqp.m `(1-theta)*B*delx` is
# ((1-theta)*B)*delx.
#
# Only bound constraints are supported (the linear and nonlinear constraint arguments of the original are not ported); options other than
# Algorithm, Display, FinDiffRelStep, FinDiffType, MaxIter, TolFun, TolX, TypicalX, GradObj and MaxFunEvals are refused.

struct FminconError <: Exception
    msg::String
end
Base.showerror(io::IO, e::FminconError) = print(io, e.msg)

const _FM_WARNED = Ref(false)
function _fm_check_reference()
    if !ref_available() && !_FM_WARNED[]
        _FM_WARNED[] = true
        @warn "fmincon (active-set): the reference BLAS/LAPACK that Octave links were not found; JDyn's own LAPACK is used for the SVD, Cholesky and eigenvalue steps, so the iterates can differ from Octave's in the last digits"
    end
end

# ----------------------------------------------------------------------------------------------------------------- helpers
_fm_mv(A::AbstractMatrix{Float64}, x::AbstractVector{Float64}) = size(A, 2) == 0 ? zeros(size(A, 1)) : _sq(A, x)
_fm_mtv(A::AbstractMatrix{Float64}, x::AbstractVector{Float64}) = size(A, 1) == 0 ? zeros(size(A, 2)) : _sqvt(x, A)     # A' * x
_fm_mm(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64}) = size(A, 2) == 0 ? zeros(size(A, 1), size(B, 2)) : _sq(A, B)
_fm_norm2(x::AbstractVector{Float64}) = isempty(x) ? 0.0 : _onorm(x)
_fm_norm1(x::AbstractVector{Float64}) = isempty(x) ? 0.0 : _ssum(abs.(x))
_fm_norminf(x::AbstractVector{Float64}) = isempty(x) ? 0.0 : maximum(abs.(x))

"Octave's `[V, S, Wt] = svd (A)` for the jobs 'A'/'A' (full) or 'S'/'S' (economy): reference dgesvd with Octave's workspace query. Returns (U, s, V)."
function _fm_svd(A::Matrix{Float64}, full::Bool)
    m, n = size(A)
    if !ref_available()
        F = svd(A; full=full)
        return F.U, F.S, Matrix(F.V)
    end
    job = UInt8(full ? 'A' : 'S')
    k = min(m, n)
    ucols = full ? m : k
    vtrows = full ? n : k
    a = copy(A); s = zeros(k); U = zeros(m, ucols); VT = zeros(vtrows, n); info = Ref{Int32}(0); wq = zeros(1)
    call(work, lw) = ccall(_rsym(:dgesvd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI,
                                                    Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
                           job, job, m, n, a, max(1, m), s, U, max(1, m), VT, max(1, vtrows), work, lw, info, 1, 1)
    call(wq, -1)
    lw = max(1, Int(wq[1]))
    call(zeros(lw), lw)
    info[] == 0 || throw(FminconError("svd: dgesvd failed (info = $(info[]))"))
    U, s, Matrix(VT')
end

"`null` of __qp__.cc: orthonormal basis of the null space from the SVD (the columns of V after the rank), entries below eps set to zero. Returns (Z, rank)."
function _fm_null(A::Matrix{Float64})
    nr, nc = size(A)
    isempty(A) && return zeros(nc, 0), 0
    _, s, V = _fm_svd(A, true)
    tol = max(nr, nc) * s[1] * eps()
    rank = 0
    for v in s
        v > tol && (rank += 1)
    end
    Z = rank < nc ? V[:, rank+1:nc] : zeros(nc, 0)
    for i in eachindex(Z)
        abs(Z[i]) < eps() && (Z[i] = 0.0)
    end
    Z, rank
end

"`Matrix::pseudo_inverse` of liboctave (economy SVD; singular values below `max (nr, nc) * sigma_1 * eps` dropped; `Vr * D * Ur'`)."
function _fm_pinv(A::Matrix{Float64})
    nr, nc = size(A)
    isempty(A) && return zeros(nc, nr)
    U, s, V = _fm_svd(A, false)
    tol = max(nr, nc) * s[1] * eps()
    tol == 0 && (tol = floatmin(Float64))
    r = length(s)
    while r >= 1 && s[r] < tol
        r -= 1
    end
    r < 1 && return zeros(nc, nr)
    Vr = V[:, 1:r] .* reshape(1.0 ./ s[1:r], 1, :)           # Vr * D (DiagMatrix)
    _sq(Vr, Matrix(U[:, 1:r]'))
end

"`[R, p] = chol (A)` as Octave (dpotrf on the upper triangle): the upper factor and `p` (0 if positive definite)."
function _fm_chol(A::AbstractMatrix{Float64})
    a = Matrix{Float64}(UpperTriangular(A))
    n = size(a, 1)
    if ref_available()
        R, info = _rpotrf(a, 'U')
        return Matrix{Float64}(UpperTriangular(R)), info
    end
    R, info = LinearAlgebra.LAPACK.potrf!('U', a)
    Matrix{Float64}(UpperTriangular(R)), Int(info)
end

"`chol2inv (R)`: the inverse of `R' * R` by dpotri ('U'), the lower triangle filled from the upper as liboctave does."
function _fm_chol2inv(R::Matrix{Float64})
    n = size(R, 1)
    a = copy(R)
    if ref_available()
        info = Ref{Int32}(0)
        ccall(_rsym(:dpotri_), Cvoid, (Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t), UInt8('U'), n, a, max(1, n), info, 1)
        info[] == 0 || throw(FminconError("chol2inv: dpotri failed"))
    else
        LinearAlgebra.LAPACK.potri!('U', a)
    end
    for j in 1:n, i in j+1:n
        a[i, j] = a[j, i]
    end
    a
end

"Octave 8.4's `isdefinite (H)` (true for a positive definite matrix, with the tolerance `100 * eps * norm (H, 'fro')`)."
function _fm_isdefinite(H::Matrix{Float64})
    tol = 100 * eps() * _onorm(vec(H))
    # ishermitian (H, tol): norm (H - H', Inf) / norm (H, Inf) <= tol
    nh(M) = maximum(sum(abs.(M); dims=2))
    d = nh(H - H')
    (d == 0 || d / nh(H) <= tol) || return false
    A = H - tol * Matrix{Float64}(I, size(H, 1), size(H, 1))
    _fm_chol(A)[2] == 0
end

# ------------------------------------------------------------------------------------------------------ __dfdp__ (Jacobian row)
"""
Octave's `__dfdp__ (p, func, hook)` for a scalar function (one row of the Jacobian) as `__octave_sqp_wrapper__` calls it (no `f` in the
hook: the function is evaluated at `p` first), without the parallel branches. `diffp` and `typicalx` hold NaN for Octave's NA.
`f(p)` is evaluated at the points in the order Octave does.
"""
function _fm_dfdp(func, p::Vector{Float64}, diffp::Vector{Float64}, typicalx::Vector{Float64}, onesided::BitVector,
                  lbound::Vector{Float64}, ubound::Vector{Float64}, fixed::BitVector; f=nothing, gather=nothing)
    n = length(p)
    f === nothing && (f = Float64(func(copy(p))))
    pts, idxs, del = _fm_dfdp_points(p, diffp, typicalx, onesided, lbound, ubound, fixed)
    vals = gather === nothing ? Float64[Float64(func(pt)) for pt in pts] : gather(pts)
    prt = zeros(n)
    k = 0
    for j in 1:n
        fixed[j] && continue
        k += 1
        if idxs[j]
            prt[j] = (vals[k] - f) / del[j]
        else
            prt[j] = (vals[k] - vals[k+1]) / del[j]
            k += 1
        end
    end
    prt
end
"The evaluation points of `__dfdp__.m`, in Octave's order (one-sided j: one point; centred j: two), which parameters are one-sided, and the steps."
function _fm_dfdp_points(p::Vector{Float64}, diffp::Vector{Float64}, typicalx::Vector{Float64}, onesided::BitVector,
                         lbound::Vector{Float64}, ubound::Vector{Float64}, fixed::BitVector)
    n = length(p)
    dp = [isnan(v) ? 0.001 : v for v in diffp]
    tx = [isnan(v) ? 0.0001 : abs(v) for v in typicalx]
    del = dp .* max.(abs.(p), tx)
    for i in 1:n
        p[i] < 0 && (del[i] = -del[i])
    end
    for i in 1:n
        onesided[i] && (del[i] = -del[i])
    end
    absdel = abs.(del)
    idxd = .!(onesided .| fixed)
    p1 = zeros(n); p2 = zeros(n)
    idxvs = falses(n); idx1g2w = falses(n); idx1le2w = falses(n)
    idxvl = p .<= lbound
    idxvg = p .>= ubound
    for i in findall(idxvl)
        p1[i] = min(p[i] + absdel[i], ubound[i])
        idxd[i] = false
    end
    for i in findall(idxvg)
        p1[i] = max(p[i] - absdel[i], lbound[i])
        idxd[i] = false
    end
    idxs = .!(fixed .| idxd)
    idxnv = .!(idxvl .| idxvg)
    idxnvs = idxs .& idxnv
    idxnvd = idxd .& idxnv
    for i in findall(idxnvs)
        p1[i] = p[i] + del[i]
        idxvs[i] = (p1[i] < lbound[i]) | (p1[i] > ubound[i])
    end
    for i in findall(idxvs)
        if (p[i] - lbound[i]) > (ubound[i] - p[i])
            idx1g2w[i] = true
        else
            idx1le2w[i] = true
        end
    end
    for i in findall(idx1g2w); p1[i] = max(p[i] - absdel[i], lbound[i]); end
    for i in findall(idx1le2w); p1[i] = min(p[i] + absdel[i], ubound[i]); end
    for i in findall(idxnvd)
        p1[i] = min(p[i] + absdel[i], ubound[i])
        p2[i] = max(p[i] - absdel[i], lbound[i])
    end
    for i in findall(idxs); del[i] = p1[i] - p[i]; end
    for i in findall(idxd); del[i] = p1[i] - p2[i]; end
    # the evaluation points, in Octave's order: single-sided j: p1; centred j: p1 then p2
    pts = Vector{Float64}[]
    for j in 1:n
        fixed[j] && continue
        ps = copy(p); ps[j] = p1[j]; push!(pts, ps)
        if !idxs[j]
            ps2 = copy(p); ps2[j] = p2[j]; push!(pts, ps2)
        end
    end
    pts, idxs, del
end

# ------------------------------------------------------------------------------------------------------------- qp (__qp__)
"""
`__qp__` of libinterp/corefcn/__qp__.cc for inequality constraints `Ain * x >= bin` only (no equality constraints): the active-set method
with null-space steps. `x0` is a feasible start. Returns `(x, lambda, info, iter)`.
"""
function _fm_qp_main(x0::Vector{Float64}, H::Matrix{Float64}, q::Vector{Float64}, Ain::Matrix{Float64}, bin::Vector{Float64}, maxit::Int, rtol::Float64)
    x = copy(x0)
    n = length(x)
    n_in = length(bin)
    n_act = 0
    Aact = zeros(0, n)
    bact = Float64[]
    Wact = Int[]
    if n_in > 0
        res = _fm_mv(Ain, x) .- bin
        for i in 1:n_in
            res[i] /= (1.0 + abs(bin[i]))
            if res[i] < rtol
                n_act += 1
                Aact = vcat(Aact, Ain[i:i, :])
                push!(bact, bin[i])
                push!(Wact, i)
            end
        end
    end
    eigw, eigv = _oeig_real(H; force=true)
    minReal = minimum(eigw)
    indminR = findfirst(==(minReal), eigw)
    Y = nothing
    lambda_tmp = zeros(n_in)
    p = zeros(n)
    it = 0
    info = 0
    done = false
    g = zeros(n)
    while !done
        it += 1
        g = q .+ _fm_mv(H, x)
        if n_act == 0
            if minReal > 0.0
                R, _ = _fm_chol(H)
                Hinv = _fm_chol2inv(R)
                p = -_fm_mv(Hinv, g)
                info = 0
            else
                p = eigv[:, indminR]
                _sqdot(p, g) > eps() && (p = -p)
                info = 1
            end
            lambda_tmp = zeros(n_in)
        else
            Z, rank = _fm_null(Aact)
            dimZ = n - rank
            Y = _fm_pinv(Aact)
            Zt = Matrix{Float64}(Z')
            rH = _fm_mm(_fm_mm(Zt, H), Z)
            pR = 0
            R = nothing
            if dimZ > 0
                tR, pR = _fm_chol(rH)
                pR == 0 && (R = tR)
            end
            if pR == 0
                info = 0
                if dimZ > 0
                    rHinv = _fm_chol2inv(R)
                    pz = _fm_mv(_fm_mm(-rHinv, Zt), g)             # -rHinv * Zt * g: ((-rHinv)*Zt)*g
                    p = _fm_mv(Z, pz)
                else
                    p = zeros(n)
                end
            else
                info = 1
                rH == rH' || throw(FminconError("fmincon: the reduced Hessian of the QP subproblem is not positive definite and not symmetric (the eig of a general matrix is not ported)"))
                ew, ev = _oeig_real(rH; force=true)
                mRrH = minimum(ew)
                idx = findfirst(==(mRrH), ew)
                p = _fm_mv(Z, ev[:, idx])
                _sqdot(p, g) > eps() && (p = -p)
            end
        end
        max_p = maximum(abs.(p))
        if max_p < rtol
            if n_act == 0
                done = true
            else
                Y = _fm_pinv(Aact)
                Yt = Matrix{Float64}(Y')
                lambda_tmp = _fm_mv(Yt, g .+ _fm_mv(H, p))
                min_lambda = minimum(lambda_tmp)
                if min_lambda >= 0
                    done = true
                else
                    which = findfirst(==(min_lambda), lambda_tmp)
                    n_act -= 1
                    deleteat!(Wact, which)
                    keep = [i for i in 1:size(Aact, 1) if i != which]
                    Aact = Aact[keep, :]
                    bact = bact[keep]
                end
            end
        else
            if n_act == n_in
                x = x .+ p
            else
                alpha = 1.0
                is_block = 0
                for i in 1:n_in
                    if !(i in Wact)
                        tmp_row = Ain[i, :]
                        tmp = _sqdot(tmp_row, p)
                        res = _sqdot(tmp_row, x)
                        if tmp < 0.0
                            alpha_tmp = (bin[i] - res) / tmp
                            if alpha_tmp < alpha
                                alpha = alpha_tmp
                                is_block = i
                            end
                        end
                    end
                end
                if is_block > 0
                    n_act += 1
                    Aact = vcat(Aact, Ain[is_block:is_block, :])
                    push!(bact, bin[is_block])
                    push!(Wact, is_block)
                    x = x .+ alpha .* p
                else
                    x = x .+ p
                end
            end
        end
        if it == maxit
            done = true
            info = 3
        end
    end
    if n_act == 0 || Y === nothing
        lambda_tmp = zeros(n_act)
    else
        lambda_tmp = _fm_mv(Matrix{Float64}(Y'), g .+ _fm_mv(H, p))
    end
    lam = zeros(n_in)
    for i in 1:n_in
        for j in 1:n_act
            if Wact[j] == i
                lam[i] = lambda_tmp[j]
                break
            end
        end
    end
    x, lam, info, it
end

"""
The phase-1 linear program of `qp.m` (glpk with its presolver): minimise the sum of the slacks s.t. `Ain*x + s >= bin, s >= 0`, x free. For the
box constraints of Dynare (every row `+x_i >= lo_i` or `-x_i >= -hi_i`) the problem is separable and GLPK's answer (checked against
Octave's `glpk` on 600 random patterns of lower-only, upper-only, two-sided and absent bounds, `/test/test_r4.jl`) is, per variable: the
bound itself when only one row exists (`lo` or `hi`), the point of the box nearest to the origin, `min (max (0, lo), hi)`, when both do, and
0 when none does. An empty box (lower bound above upper bound, which fmincon rejects before) is refused. Rows that are not box rows are
not supported.
"""
function _fm_glpk_start(Ain::Matrix{Float64}, bin::Vector{Float64})
    n_in, n = size(Ain)
    lo = fill(-Inf, n); hi = fill(Inf, n)
    for i in 1:n_in
        nz = findall(!=(0.0), Ain[i, :])
        (length(nz) == 1 && abs(Ain[i, nz[1]]) == 1.0) || throw(FminconError("qp: an infeasible start with general linear constraints needs glpk, which is not ported"))
        j = nz[1]
        if Ain[i, j] > 0
            lo[j] = max(lo[j], bin[i])
        else
            hi[j] = min(hi[j], -bin[i])
        end
    end
    P = zeros(n)
    for j in 1:n
        if isfinite(lo[j]) && isfinite(hi[j])
            lo[j] > hi[j] && throw(FminconError("qp: the start is infeasible and the constraints' box is empty (lower bound above upper bound): Octave's glpk phase 1 is not ported for that"))
            P[j] = min(max(0.0, lo[j]), hi[j])
        elseif isfinite(lo[j])
            P[j] = lo[j]
        elseif isfinite(hi[j])
            P[j] = hi[j]
        end
    end
    P
end

"""
Octave's `[x, obj, info, lambda, iter] = qp (x0, H, q, [], [], [], [], A_lb, A_in, A_ub = Inf, struct ("MaxIter", maxit, "TolX", tol))`
for the form `sqp` uses (inequality constraints `Ain x >= bin`, with the equality constraints absent).
"""
function qp_octave(x0::AbstractVector{Float64}, H::AbstractMatrix{Float64}, q::AbstractVector{Float64}, Ain::AbstractMatrix{Float64},
                   bin::AbstractVector{Float64}; maxit::Int=200, tol::Float64=sqrt(eps()))
    H = Matrix{Float64}(H)
    n = size(H, 1)
    H == H' || (H = (H + H') / 2)
    x0 = Vector{Float64}(x0)
    q = isempty(q) ? zeros(n) : Vector{Float64}(q)
    Ain = isempty(Ain) ? zeros(0, n) : Matrix{Float64}(Ain)
    bin = Vector{Float64}(bin)
    n_in = length(bin)
    rtol = tol
    in_infeasible = n_in > 0 && any(_fm_mv(Ain, x0) .- bin .< -rtol .* (1 .+ abs.(bin)))
    info = 0
    _fm_isdefinite(H) || (info = 2)
    if info == 0 && in_infeasible
        x0 = _fm_glpk_start(Ain, bin)
    end
    if info == 0
        x, lam, info, it = _fm_qp_main(x0, H, q, Ain, bin, maxit, rtol)
    else
        it = 0; x = x0; lam = Float64[]
    end
    obj = 0.5 * _sqdot(x, _fm_mv(H, x)) + _sqdot(q, x)
    x, obj, info, lam, it
end

# ----------------------------------------------------------------------------------------------------------- sqp (sqp.m)
function _fm_phi_l1(obj, obj_fcn, ce_fcn, ci_fcn, x, mu)
    ce = ce_fcn(x)
    ci = ci_fcn(x)
    con = vcat(ce, ci[ci .< 0])
    obj === nothing && (obj = obj_fcn(x))
    merit = obj
    isempty(con) || (merit += _fm_norm1(con) / mu)
    merit, obj
end

function _fm_linesearch_l1(x, p, obj_fcn, ce_fcn, ci_fcn, lam, obj, c)
    eta = 0.25
    tau = 0.5
    delta_bar = sqrt(eps())
    mu = isempty(lam) ? 1 / delta_bar : 1 / (_fm_norminf(lam) + delta_bar)
    alpha = 1.0
    ce = ce_fcn(x)
    phi_x_mu, obj = _fm_phi_l1(obj, obj_fcn, ce_fcn, ci_fcn, x, mu)
    D_phi_x_mu = _sqdot(c, p)
    d = ci_fcn(x)
    con = vcat(ce, d[d .< 0])
    isempty(con) || (D_phi_x_mu += -_fm_norm1(con) / mu)
    while true
        p1, obj = _fm_phi_l1(nothing, obj_fcn, ce_fcn, ci_fcn, x .+ alpha .* p, mu)
        p2 = phi_x_mu + eta * alpha * D_phi_x_mu
        if p1 > p2
            alpha = 0.9 * tau * alpha
            alpha == 0.0 && throw(FminconError("sqp: line search step length underflow (Octave's sqp does not terminate here)"))
        else
            break
        end
    end
    x .+ alpha .* p, alpha, obj
end

"""
    sqp_octave(x0, obj_fcn, obj_grd, ci_fcn, ci_grd; maxiter=nothing, tolerance=nothing, debug=nothing) -> (x, obj, info, iter, nfev, lambda)

Octave 8.4's `sqp (x0, {obj_fcn, obj_grd}, {ce, dce}, {ci_fcn, ci_grd}, -Inf, Inf, maxiter, tolerance)` without equality constraints (the
form the optim package's `__octave_sqp_wrapper__` calls). `ci >= 0`.
"""
function sqp_octave(x0::AbstractVector{Float64}, obj_fcn, obj_grd, ci_fcn, ci_grd; maxiter=nothing, tolerance=nothing, debug=nothing)
    n = length(x0)
    nfev = Ref(0)
    counted(x) = (nfev[] += 1; Float64(obj_fcn(copy(x))))
    ce_fcn(x) = zeros(0)
    iter_max = maxiter === nothing ? 100 : Int(maxiter)
    tol = tolerance === nothing ? sqrt(eps()) : Float64(tolerance)
    x = Vector{Float64}(x0)
    obj = counted(x)
    c = Vector{Float64}(vec(obj_grd(copy(x))))
    B = Matrix{Float64}(I, n, n)
    ce = zeros(0)
    F = zeros(0, n)
    ci = Vector{Float64}(vec(ci_fcn(x)))
    C = Matrix{Float64}(ci_grd(x))
    A = C
    lam = fill(100.0, size(A, 1))
    info = 0
    it = 0
    while true
        it += 1
        it < iter_max || break
        lambda_i = lam
        con = ci
        t0 = _fm_norm2(c .- _fm_mtv(A, lam))
        t1 = _fm_norm2(ce)
        t2 = all(ci .>= 0)
        t3 = all(lambda_i .>= 0)
        t4 = _fm_norm2(lam .* con)
        if t2 && t3 && max(t0, t1, t4) < tol
            info = 101
            break
        end
        d = -ci
        old_lambda = lam
        p, _, qinfo, lam, _ = qp_octave(x, B, c, C, d; maxit=200, tol=tol)
        info = qinfo
        if info == 2
            @warn "sqp: QP subproblem is non-convex and unbounded"
        elseif info == 3
            @warn "sqp: QP subproblem failed to converge in 200 iterations"
        elseif info == 6
            @warn "sqp: QP subproblem is infeasible"
            lam = old_lambda
        end
        length(lam) == size(A, 1) || throw(FminconError("operator *: nonconformant arguments (sqp: the QP subproblem returned no multipliers)"))
        x_new, alpha, obj_new = _fm_linesearch_l1(x, p, counted, ce_fcn, ci_fcn, lam, obj, c)
        delx = x_new .- x
        if _fm_norm2(delx) < tol * _fm_norm2(x)
            info = 104
            break
        end
        c_new = Vector{Float64}(vec(obj_grd(copy(x_new))))
        ci_new = Vector{Float64}(vec(ci_fcn(x_new)))
        C_new = Matrix{Float64}(ci_grd(x_new))
        A_new = C_new
        y = c_new .- c
        if !isempty(A)
            t = _fm_mtv(A_new .- A, lam)
            y = y .- t
        end
        d1 = _sqdot(_fm_mtv(B, delx), delx)                 # delxt*B*delx = (delx'*B)*delx
        t1_ = 0.2 * d1
        t2_ = _sqdot(delx, y)
        theta = t2_ < t1_ ? 0.8 * d1 / (d1 - t2_) : 1.0
        r = theta .* y .+ _fm_mv((1 - theta) .* B, delx)    # theta*y + (1-theta)*B*delx = theta*y + ((1-theta)*B)*delx
        d2 = _sqdot(delx, r)
        if d1 == 0 || d2 == 0
            info = 102
            break
        end
        Bd = _fm_mv(B, delx)
        BdD = _fm_mm(_fm_mm(reshape(Bd, :, 1), reshape(delx, 1, :)), B)       # B*delx*delxt*B: ((B*delx)*delxt)*B
        B = (B .- BdD ./ d1) .+ _fm_mm(reshape(r, :, 1), reshape(r, 1, :)) ./ d2
        debug === nothing || push!(debug, (copy(x_new), obj_new, copy(B), alpha, qinfo))
        x = x_new; obj = obj_new; c = c_new; ci = ci_new; C = C_new; A = A_new
    end
    it >= iter_max && (info = 103)
    x, obj, info, it, nfev[], lam
end

# ---------------------------------------------------------------------------------------------------------------- fmincon
"Development aid: a vector that `fmincon_octave` pushes `(x, obj, B, alpha, qpinfo)` of every SQP iteration to."
const FMINCON_DEBUG = Ref{Any}(nothing)

const _FMINCON_HONOURED = Set(["useparallel", "algorithm", "display", "findiffrelstep", "findifftype", "maxiter", "tolfun", "tolx", "typicalx", "gradobj", "maxfunevals"])

"""
    fmincon_octave(fun, x0, lb, ub; options=Dict(), grad=nothing, gather=nothing) -> (p, objf, cvg, outp)

`[p, objf, cvg, outp] = fmincon (fun, x0, [], [], [], [], lb, ub, [], options)` of the optim package 1.6.2 with `Algorithm` "active-set"
(the `octave_sqp` backend). `options` is the `optimset` structure as a Dict (case-insensitive keys). `outp` is a NamedTuple (`niter`, `nobjf`,
`lambda`, `constrviolation`). `gather(points)` may evaluate the points of one finite-difference gradient (in parallel); it must return the
values in the order given.
"""
function fmincon_octave(fun, x0::AbstractVector, lb::AbstractVector, ub::AbstractVector; options=Dict{String,Any}(), grad=nothing, gather=nothing, debug=nothing)
    _fm_check_reference()
    debug === nothing && (debug = FMINCON_DEBUG[])
    opts = Dict{String,Any}(lowercase(String(k)) => v for (k, v) in options)
    bad = sort!([k for k in keys(opts) if k ∉ _FMINCON_HONOURED])
    isempty(bad) || throw(FminconError("fmincon: option(s) $(join(bad, ", ")) are not supported by JDyn's port (supported: Algorithm, Display, FinDiffRelStep, FinDiffType, MaxIter, TolFun, TolX, TypicalX, GradObj, MaxFunEvals)"))
    pin = Vector{Float64}(x0)
    n = length(pin)
    lbound = Vector{Float64}(lb); ubound = Vector{Float64}(ub)
    (length(lbound) == n && length(ubound) == n) || throw(FminconError("fmincon: wrong dimensions of the bounds"))
    algorithm = string(get(opts, "algorithm", "lm_feasible"))
    algorithm == "active-set" || throw(FminconError("fmincon_octave: the algorithm '$algorithm' is not the active-set (octave_sqp) backend"))
    findiff = get(opts, "findifftype", nothing)
    onesided = falses(n)
    if findiff !== nothing && !(findiff isa AbstractString && isempty(findiff))
        f = lowercase(string(findiff))
        f == "forward" ? (onesided .= true) : f == "central" ? (onesided .= false) : throw(FminconError("invalid value of 'FinDiffType'"))
    end
    diffp = fill(NaN, n)
    rel = get(opts, "findiffrelstep", nothing)
    if rel !== nothing && !isempty(rel)
        r = rel isa Real ? fill(Float64(rel), n) : Float64.(vec(collect(rel)))
        length(r) == n || length(r) == 1 || throw(FminconError("FinDiffRelStep: wrong dimensions"))
        length(r) == 1 && (r = fill(r[1], n))
        all(isnan, r) || (diffp = [onesided[i] ? r[i] : r[i] / 2 for i in 1:n])
    end
    typical = fill(NaN, n)
    tx = get(opts, "typicalx", nothing)
    if tx !== nothing && !isempty(tx)
        t = tx isa Real ? fill(Float64(tx), n) : Float64.(vec(collect(tx)))
        length(t) == 1 && (t = fill(t[1], n))
        length(t) == n || throw(FminconError("TypicalX: wrong dimensions"))
        all(!=(0), t) || throw(FminconError("TypicalX must not be zero."))
        typical = t
    end
    any(lbound .> ubound) && throw(FminconError("some lower bounds larger than upper bounds"))
    any(<=(0), [v for v in diffp if !isnan(v)]) && throw(FminconError("some elements of 'diffp' non-positive"))
    tf = get(opts, "tolfun", nothing)
    (tf === nothing || (tf isa AbstractArray && isempty(tf)) || Float64(tf) >= 0) || throw(FminconError("'TolFun' negative"))
    mi = get(opts, "maxiter", nothing)
    maxiter = (mi === nothing || (mi isa AbstractArray && isempty(mi))) ? nothing : Int(mi)
    gradobj = lowercase(string(get(opts, "gradobj", "off"))) == "on"
    gradobj && grad === nothing && throw(FminconError("fmincon: GradObj is 'on' but no gradient function was given"))
    lidx = findall(!=(-Inf), lbound); uidx = findall(!=(Inf), ubound)
    # linear constraints from the bounds, lower first (x - lb >= 0), then upper (ub - x >= 0): `mc' * p + vc`
    E = Matrix{Float64}(I, n, n)
    mcT = vcat(E[lidx, :], -E[uidx, :])
    vc = vcat(-lbound[lidx], ubound[uidx])
    fixed0 = falses(n)
    fobj(p) = Float64(fun(copy(p)))
    function grad_f(p)
        gradobj && return Vector{Float64}(vec(grad(copy(p))))
        _fm_dfdp(fobj, Vector{Float64}(p), diffp, typical, onesided, lbound, ubound, fixed0; gather=gather)
    end
    ci(p) = vcat(Float64[p[j] + (-lbound[j]) for j in lidx], Float64[-p[j] + ubound[j] for j in uidx])
    dci(p) = copy(mcT)
    x, objf, info, niter, nobjf, lam = sqp_octave(pin, fobj, grad_f, ci, dci; maxiter=maxiter, tolerance=nothing, debug=debug)
    cvg = get(Dict(101 => 1, 102 => -4, 103 => 0, 104 => 2), info, nothing)
    if cvg === nothing
        @warn "return code $info of sqp not recognized"
        cvg = NaN
    end
    cv = isempty(vc) ? 0.0 : max(0.0, maximum(-(_fm_mv(mcT, x) .+ vc)))
    x, objf, cvg, (niter=niter, nobjf=nobjf, lambda=lam, constrviolation=cv)
end

# ------------------------------------------------------------------------------------------------------------- UseParallel
# The compiled model functions (module-level functions of generated code that take their temporaries as arguments) are shared by the
# copies of an objective that `fd_parallel_gather` makes; `deepcopy` cannot copy a Module and need not.
Base.deepcopy_internal(x::ModelFunctions, d::IdDict) = (d[x] = x)

"Development aid: the number of gradients `fd_parallel_gather` evaluated and the thread ids that evaluated points."
const FD_GATHER_STATS = (calls=Ref(0), threads=Set{Int}(), lock=ReentrantLock())

"""
    fd_parallel_gather(worker, x_warm) -> gather

The `gather` argument of [`fmincon_octave`](@ref) for `optim=('UseParallel', true)`: the points of one finite-difference gradient are
evaluated by the Julia threads, one independent copy of the objective per thread (`worker(k)` returns the objective of thread `k`; `worker(1)`
is the caller's own), and the values come back in the order of the points, so that the gradient is assembled by `_fm_dfdp` with the
serial arithmetic and is bit for bit the serial one. The copies are made on first use and evaluated once at `x_warm` (the lazily filled
shared caches are populated before the threads run). If a point raises, the error of the first such point in serial order is thrown.
Only for objectives that do not carry state from one evaluation to the next (see `parallel_objections`).
"""
function fd_parallel_gather(worker, x_warm::Vector{Float64})
    nt = Threads.maxthreadid()
    fns = Vector{Any}(undef, nt)
    ready = falses(nt)
    fns[1] = worker(1); ready[1] = true
    function gather(pts)
        vals = Vector{Float64}(undef, length(pts))
        errs = Vector{Any}(nothing, length(pts))
        for k in 2:nt
            ready[k] && continue
            fns[k] = worker(k)
            with_logger(NullLogger()) do
                fns[k](x_warm)
            end
            ready[k] = true
        end
        FD_GATHER_STATS.calls[] += 1
        Threads.@threads :static for i in eachindex(pts)
            try
                lock(FD_GATHER_STATS.lock) do
                    push!(FD_GATHER_STATS.threads, Threads.threadid())
                end
                vals[i] = Float64(fns[Threads.threadid()](pts[i]))
            catch e
                errs[i] = e
            end
        end
        for e in errs
            e === nothing || throw(e)
        end
        vals
    end
end

"`optim`'s UseParallel as a Bool (MATLAB option names are not case sensitive; `true`, `false`, 1, 0, or their text)."
function optim_useparallel(opt::AbstractDict)
    for (k, v) in opt
        lowercase(string(k)) == "useparallel" || continue
        s = lowercase(strip(string(v)))
        s in ("true", "1", "1.0", "on") && return true
        s in ("false", "0", "0.0", "off") && return false
        throw(FminconError("optim: UseParallel must be true or false, not $(repr(v))"))
    end
    false
end

"`UseParallel` outside fmincon: a documented no-op (kept under its old name; it used to refuse)."
function refuse_useparallel(opt::AbstractDict, what::AbstractString)
    # m3 (audit decision B27): outside fmincon the option is a documented no-op, as in Dynare: Octave's other optimisers (fminunc,
    # fminsearch, csminwel, ...) do not read optim's UseParallel. JDyn evaluates the finite-difference points in parallel for fmincon only
    nothing
end
