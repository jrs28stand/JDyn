# stack_solve_algo = 2 (GMRES) and 3 (BiCGStab) on the stacked system: lin_solve.m with Dynare's three preconditioners
# (first_iter_lu, block_diagonal_lu, incomplete_lu). These are not Octave's gmres.m / bicgstab.m / ilu: the Krylov
# iterations below are standard restarted GMRES (Arnoldi with modified Gram-Schmidt, left preconditioned, stopping on the
# preconditioned relative residual like Octave) and right-preconditioned BiCGStab (true relative residual), and the
# incomplete LU is Octave's ILU(0) for type "nofill" and a UMFPACK LU with the factor entries below droptol dropped for "ilutp"
# (whose default droptol 1e-12 makes it a nearly complete factorisation); "crout" is refused. JDyn warns once.

const PF_ITER_DEFAULTS = Dict{String,Any}("simul.preconditioner" => "first_iter_lu", "simul.iter_tol" => nothing,
    "simul.iter_maxit" => 500, "simul.gmres_restart" => 100, "simul.block_diagonal_lu_maxlu" => 20000,
    "simul.block_diagonal_lu_nperiods" => 0, "simul.block_diagonal_lu_nlu" => 0, "simul.block_diagonal_lu_relu" => 0.5,
    "simul.incomplete_lu" => SIMUL_ILU)

"A preconditioner is a function x -> M x with M approximating the inverse of A."
function _pf_lu_apply(F)
    p, q, Rs = F.p, F.q, F.Rs
    function (x)
        y = F.U \ (F.L \ ((Rs .* x)[p]))
        out = similar(y); out[q] = y
        out
    end
end

"""
`[L, U] = ilu (A, struct ("type", "nofill"))`: Octave 8.4's ILU(0) (`ilu_0` of `__ilu__.cc`, `milu` off, the JKI variant), statement for
statement (port of pydyn's `iter_solve.ilu0`): the sparsity pattern of `A` is kept, there is no pivoting, and `udiag` does not apply.
`L` is unit lower triangular.
"""
function octave_ilu0(A0::SparseMatrixCSC{Float64})
    A = copy(A0)
    n = size(A, 2)
    cidx, ridx, data = A.colptr, A.rowval, A.nzval
    iw, uptr = zeros(Int, n), zeros(Int, n)
    for k in 1:n
        j1, j2 = cidx[k], cidx[k+1]
        j1 == j2 && throw(DynareSolveError("ilu: A has a zero on the diagonal"))
        for j in j1:j2-1
            iw[ridx[j]] = j
        end
        j = j1; jrow = ridx[j1]
        while jrow < k && j < j2
            for jj in uptr[jrow]+1:cidx[jrow+1]-1
                jw = iw[ridx[jj]]
                jw == 0 || (data[jw] -= data[j] * data[jj])
            end
            j += 1
            jrow = j < j2 ? ridx[j] : 0
        end
        uptr[k] = j
        jrow == k || throw(DynareSolveError("ilu: A has a zero on the diagonal"))
        for jj in j+1:j2-1
            data[jj] /= data[j]
        end
        data[j] == 0 && throw(DynareSolveError("ilu: encountered a pivot equal to 0"))
        for i in j1:j2-1
            iw[ridx[i]] = 0
        end
    end
    tril(A, -1) + sparse(1.0I, n, n), triu(A)
end

"""
The preconditioner of `ilu (A, opts)` as a function `x -> U \\ (L \\ x)`. `nofill` is Octave's ILU(0). `ilutp` is JDyn's own: UMFPACK's LU factors
without the entries below `droptol` (Octave's threshold rule: relative to the norm of the column of `A`); with `udiag` a zero pivot is
replaced by `droptol`, as in Octave, instead of stopping.
"""
function _pf_incomplete_lu(A::SparseMatrixCSC, opts)
    if opts.type == "nofill"
        L, U = octave_ilu0(A)
        Lt, Ut = LinearAlgebra.UnitLowerTriangular(L), UpperTriangular(U)
        return x -> Ut \ (Lt \ x)
    end
    opts.type == "ilutp" || throw(Unsupported("ilu: JDyn has the types nofill and ilutp, not '$(opts.type)'", "option"))
    F = lu(A; check=false)
    droptol = opts.droptol
    if !issuccess(F)
        (opts.udiag && droptol > 0) || throw(PerfectForesightError("The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner."))
        U = copy(F.U)
        U = U + spdiagm(0 => [d == 0 ? droptol : 0.0 for d in diag(U)])
        return _pf_dropped_lu(A, F, copy(F.L), U, droptol)
    end
    droptol > 0 ? _pf_dropped_lu(A, F, copy(F.L), copy(F.U), droptol) : _pf_lu_apply(F)
end
function _pf_dropped_lu(A, F, L, U, droptol::Float64)
    cn = vec(sqrt.(sum(abs2, Diagonal(F.Rs) * A; dims=1)))         # L and U are the factors of the matrix with UMFPACK's row scaling
    for S in (L, U)
        for j in 1:size(S, 2), t in S.colptr[j]:S.colptr[j+1]-1
            S.rowval[t] != j && abs(S.nzval[t]) < droptol * cn[F.q[j]] && (S.nzval[t] = 0.0)
        end
        dropzeros!(S)
    end
    p, q, Rs = F.p, F.q, F.Rs
    x -> (y = U \ (L \ ((Rs .* x)[p])); out = similar(y); out[q] = y; out)
end

function _pf_block_diagonal_lu(A::SparseMatrixCSC, o, periods::Int)
    N = size(A, 1)
    ny = N ÷ periods
    maxlu, nper, nlu, relu = o["simul.block_diagonal_lu_maxlu"], o["simul.block_diagonal_lu_nperiods"], o["simul.block_diagonal_lu_nlu"], o["simul.block_diagonal_lu_relu"]
    if nper > 0
        nper = round(Int, nper)
        nper > periods && throw(PerfectForesightError("block_diagonal_lu preconditioner: block_diagonal_lu_nperiods option is greater than the periods options"))
        lusize = ny * nper
    elseif nlu != 0
        nlu < 0 && throw(PerfectForesightError("block_diagonal_lu preconditioner: negative value of block_diagonal_lu_nlu option is not supported"))
        lusize = (N ÷ round(Int, nlu)) ÷ ny * ny
        lusize == 0 && throw(PerfectForesightError("block_diagonal_lu preconditioner: block_diagonal_lu_nlu option is too large"))
    else
        N < maxlu && throw(PerfectForesightError("block_diagonal_lu preconditioner: too small problem; either decrease block_diagonal_lu_maxlu option, or use block_diagonal_lu_nperiods or block_diagonal_lu_nlu options"))
        ny > maxlu && throw(PerfectForesightError("block_diagonal_lu preconditioner: too large problem; either increase block_diagonal_lu_maxlu option, or use block_diagonal_lu_nperiods or block_diagonal_lu_nlu options"))
        lusize = (round(Int, maxlu) ÷ ny) * ny
    end
    (relu < 0 || relu > 1) && throw(PerfectForesightError("block_diagonal_lu preconditioner: block_diagonal_lu_relu option must be between 0 and 1"))
    nb = N ÷ lusize
    start = floor(Int, (nb - 1) * relu) * lusize
    F1 = lu(A[start+1:start+lusize, start+1:start+lusize]; check=false)
    issuccess(F1) || throw(PerfectForesightError("The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner."))
    S1 = _pf_lu_apply(F1)
    r = N - nb * lusize
    S2 = nothing
    if r > 0
        F2 = lu(A[end-r+1:end, end-r+1:end]; check=false)
        issuccess(F2) || throw(PerfectForesightError("The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner."))
        S2 = _pf_lu_apply(F2)
    end
    function (x)
        out = similar(x)
        for k in 0:nb-1
            out[k*lusize+1:(k+1)*lusize] = S1(x[k*lusize+1:(k+1)*lusize])
        end
        r > 0 && (out[nb*lusize+1:end] = S2(x[nb*lusize+1:end]))
        out
    end
end

"Restarted GMRES, left preconditioned by `M` (x0 = 0). Returns (x, flag) with Octave's flags: 0 converged, 1 maxit, 3 stagnation."
function _pf_gmres_prec(A, b, M, restart::Int, tol::Float64, maxit::Int)
    n = length(b)
    nb = norm(M(b))
    nb == 0 && return zeros(n), 0
    x = zeros(n)
    total = 0
    maxtotal = restart * maxit
    xmin, resmin = copy(x), Inf
    while total < maxtotal
        r = M(b - A * x)
        beta = norm(r)
        beta <= tol * nb && return x, 0
        V = zeros(n, restart + 1); H = zeros(restart + 1, restart)
        V[:, 1] = r / beta
        xold = copy(x)
        y = Float64[]
        for j in 1:restart
            w = M(A * V[:, j])
            for i in 1:j
                H[i, j] = dot(V[:, i], w)
                w -= H[i, j] * V[:, i]
            end
            H[j+1, j] = norm(w)
            e1 = zeros(j + 1); e1[1] = beta
            y = H[1:j+1, 1:j] \ e1
            est = norm(e1 - H[1:j+1, 1:j] * y)
            xn = xold + V[:, 1:j] * y
            total += 1
            if est < resmin
                resmin = est; xmin = xn
            end
            x = xn
            est <= tol * nb && return x, 0
            if norm(xn - xold) <= eps() * norm(xn) && j > 1
                return xmin, 3
            end
            (H[j+1, j] == 0 || !isfinite(H[j+1, j])) && return xmin, (est <= tol * nb ? 0 : 3)
            V[:, j+1] = w / H[j+1, j]
            total >= maxtotal && break
        end
    end
    xmin, 1
end

"Right-preconditioned BiCGStab (x0 = 0). Flags: 0 converged, 1 maxit, 3 stagnation, 4 breakdown."
function _pf_bicgstab_prec(A, b, M, tol::Float64, maxit::Int)
    n = length(b)
    nb = norm(b)
    nb == 0 && return zeros(n), 0
    x = zeros(n); r = copy(b); rt = copy(r)
    rho = alpha = omega = 1.0
    v = zeros(n); p = zeros(n)
    best, bestres = copy(x), norm(r)
    for it in 1:maxit
        rho1 = dot(rt, r)
        (rho1 == 0 || !isfinite(rho1)) && return best, 4
        beta = (rho1 / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        ph = M(p)
        v = A * ph
        d = dot(rt, v)
        (d == 0 || !isfinite(d)) && return best, 4
        alpha = rho1 / d
        s = r - alpha * v
        if norm(s) <= tol * nb
            x += alpha * ph
            return x, 0
        end
        sh = M(s)
        t = A * sh
        tt = dot(t, t)
        (tt == 0 || !isfinite(tt)) && return best, 4
        omega = dot(t, s) / tt
        xn = x + alpha * ph + omega * sh
        r = s - omega * t
        rho = rho1
        if norm(xn - x) <= eps() * norm(xn)
            return xn, 3
        end
        x = xn
        nr = norm(r)
        if nr < bestres
            best, bestres = x, nr
        end
        nr <= tol * nb && return x, 0
        (omega == 0 || !isfinite(omega)) && return best, 4
    end
    best, 1
end

"""
lin_solve.m for stack_solve_algo 2 and 3. `state` is a `Ref` holding first_iter_lu (the factorisation of the first
Jacobian, kept for the later iterations as Dynare does). Returns the Newton step.
"""
function _pf_lin_solve_iter(A::SparseMatrixCSC, b::AbstractVector, o, state::Base.RefValue, periods::Int, tolf::Real)
    _pf_zero_step(norm(b), b, o) && return zeros(length(b))
    pre = o["simul.preconditioner"]
    pre in ("first_iter_lu", "block_diagonal_lu", "incomplete_lu") || throw(PerfectForesightError("perfect_foresight_solver: unknown preconditioner '$pre'"))
    first_iter = pre == "first_iter_lu" && state[] === nothing
    if pre == "first_iter_lu"
        if state[] === nothing
            F = lu(A; check=false)
            issuccess(F) || throw(PerfectForesightError("The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner."))
            state[] = _pf_lu_apply(F)
        end
        M = state[]
    elseif pre == "block_diagonal_lu"
        M = _pf_block_diagonal_lu(A, o, periods)
    else
        M = _pf_incomplete_lu(A, o["simul.incomplete_lu"])
    end
    if first_iter
        x = M(b)
    else
        tol = o["simul.iter_tol"] === nothing ? tolf / norm(b, Inf) / 10 : Float64(o["simul.iter_tol"])
        maxit = min(round(Int, o["simul.iter_maxit"]), size(A, 1))
        x, flag = if o["stack_solve_algo"] == 2
            _pf_gmres_prec(A, b, M, min(round(Int, o["simul.gmres_restart"]), size(A, 1)), tol, maxit)
        else
            _pf_bicgstab_prec(A, b, M, tol, maxit)
        end
        flag == 1 && throw(PerfectForesightError("Maximum number of iterations exceeded in GMRES/BiCGStab. You may want to increase the iter_maxit option or the gmres_restart option (if using stack_solve_algo=2 for the latter), or decrease iter_tol."))
        flag == 2 && throw(PerfectForesightError("The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner."))
        flag == 3 && throw(PerfectForesightError("No progress between two successive iterations in GMRES/BiCGStab. You may want to increase the iter_tol option."))
        flag == 4 && throw(PerfectForesightError("One of the scalar quantities calculated by GMRES/BiCGStab became too small or too large. Try another preconditioner or algorithm."))
    end
    o["simul.allow_nonfinite_values"] || (x = map(v -> isfinite(v) ? v : 0.0, x))
    x
end
