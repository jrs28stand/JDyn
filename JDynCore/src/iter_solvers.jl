# stack_solve_algo = 2 (GMRES) and 3 (BiCGStab) on the stacked system: lin_solve.m with Dynare's three preconditioners
# (first_iter_lu, block_diagonal_lu, incomplete_lu). These are not Octave's gmres.m / bicgstab.m / ilu: the Krylov
# iterations below are standard restarted GMRES (Arnoldi with modified Gram-Schmidt, left preconditioned, stopping on the
# preconditioned relative residual like Octave) and right-preconditioned BiCGStab (true relative residual), and the
# incomplete LU is ILU(0) for type "ilu0" and a UMFPACK LU with the factor entries below droptol dropped otherwise
# ("ilutp" and "crout", whose default droptol 1e-12 makes them nearly complete factorisations). JDyn warns once.

const PF_ITER_DEFAULTS = Dict{String,Any}("simul.preconditioner" => "first_iter_lu", "simul.iter_tol" => nothing,
    "simul.iter_maxit" => 500, "simul.gmres_restart" => 100, "simul.block_diagonal_lu_maxlu" => 20000,
    "simul.block_diagonal_lu_nperiods" => 0, "simul.block_diagonal_lu_nlu" => 0, "simul.block_diagonal_lu_relu" => 0.5,
    "simul.incomplete_lu.type" => "ilutp", "simul.incomplete_lu.droptol" => 1e-12)

"A preconditioner is a function x -> M x with M approximating the inverse of A."
function _pf_lu_apply(F)
    p, q, Rs = F.p, F.q, F.Rs
    function (x)
        y = F.U \ (F.L \ ((Rs .* x)[p]))
        out = similar(y); out[q] = y
        out
    end
end

function _pf_ilu0(A::SparseMatrixCSC)
    n = size(A, 1)
    B = sparse(transpose(A))                     # CSC of A' = rows of A
    rp, ci, nz = B.colptr, B.rowval, copy(B.nzval)
    diagpos = zeros(Int, n)
    pos = zeros(Int, n)
    for i in 1:n
        for t in rp[i]:rp[i+1]-1
            pos[ci[t]] = t
        end
        for t in rp[i]:rp[i+1]-1
            k = ci[t]
            k >= i && continue
            nz[t] /= nz[diagpos[k]]
            lik = nz[t]
            for s in diagpos[k]+1:rp[k+1]-1
                j = ci[s]
                pj = pos[j]
                pj != 0 && (nz[pj] -= lik * nz[s])
            end
        end
        for t in rp[i]:rp[i+1]-1
            ci[t] == i && (diagpos[i] = t)
            pos[ci[t]] = 0
        end
        diagpos[i] == 0 && return nothing
        nz[diagpos[i]] == 0 && return nothing
    end
    # rows i of L (strict, unit diagonal) and U (upper incl. diagonal), by rows
    function (x)
        y = copy(x)
        for i in 1:n
            s = y[i]
            for t in rp[i]:rp[i+1]-1
                ci[t] < i && (s -= nz[t] * y[ci[t]])
            end
            y[i] = s
        end
        for i in n:-1:1
            s = y[i]
            for t in rp[i]:rp[i+1]-1
                ci[t] > i && (s -= nz[t] * y[ci[t]])
            end
            y[i] = s / nz[diagpos[i]]
        end
        y
    end
end

function _pf_incomplete_lu(A::SparseMatrixCSC, o)
    type, droptol = o["simul.incomplete_lu.type"], Float64(o["simul.incomplete_lu.droptol"])
    if type == "ilu0"
        M = _pf_ilu0(A)
        M === nothing && throw(PerfectForesightError("The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner."))
        return M
    end
    F = lu(A; check=false)
    issuccess(F) || throw(PerfectForesightError("The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner."))
    if droptol > 0
        cn = vec(sqrt.(sum(abs2, A; dims=1)))
        L, U = copy(F.L), copy(F.U)
        for (S, scale) in ((L, :col), (U, :col))
            for j in 1:size(S, 2), t in S.colptr[j]:S.colptr[j+1]-1
                S.rowval[t] != j && abs(S.nzval[t]) < droptol * cn[F.q[j]] && (S.nzval[t] = 0.0)
            end
            dropzeros!(S)
        end
        p, q, Rs = F.p, F.q, F.Rs
        return x -> (y = U \ (L \ ((Rs .* x)[p])); out = similar(y); out[q] = y; out)
    end
    _pf_lu_apply(F)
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
        M = _pf_incomplete_lu(A, o)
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
