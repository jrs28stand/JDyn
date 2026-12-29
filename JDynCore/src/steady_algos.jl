# Dynare's other steady-state solvers: `solve_algo = 9` (trust_region.m on the whole system) and `solve_algo = 13`, `14` (the
# `block_trust_region` MEX, mex/sources/block_trust_region/trust_region.f08, with and without the Dulmage-Mendelsohn blocks).
# Ports of pydyn/steady.py (`_trust_region_f08`, `dynare_solve`); the iterates are Dynare's to rounding.

# The kernels of trust_region.f08 as the MEX file computes them: gfortran's NORM2 intrinsic and the reference BLAS/LAPACK it is linked
# with (dgemv, dgesv, dgelsd) in Octave mode (`octave_exact()`); Julia's own otherwise. pydyn's `_f08_kernels` (steady.py) established
# these: gfortran expands NORM2 inline as a running scale (starting at 1) and a sum of squares of x/scale.
function _gf_norm2(v::AbstractVector{Float64})
    scale = 1.0; res = 0.0
    for a0 in v
        a = abs(a0)
        if a != 0
            if scale < a
                q = scale / a
                res = 1.0 + res * (q * q)
                scale = a
            else
                q = a / scale
                res += q * q
            end
        end
    end
    scale * sqrt(res)
end
_f08_norm(v) = octave_exact() ? _gf_norm2(Vector{Float64}(v)) : norm(v)
_f08_colnorms(A) = octave_exact() ? [_gf_norm2(Vector{Float64}(view(A, :, j))) for j in axes(A, 2)] : vec(sqrt.(sum(abs2, A; dims=1)))
"dgemv(op, 1, A, x, beta, y) of the reference BLAS (y returned; beta 0 or 1), Julia's product outside Octave mode."
function _f08_gemv(op::Char, A::Matrix{Float64}, x::Vector{Float64}, beta::Float64=0.0, y::Vector{Float64}=zeros(op == 'T' ? size(A, 2) : size(A, 1)))
    if !octave_exact()
        r = op == 'T' ? A' * x : A * x
        return beta == 0 ? r : y .+ r
    end
    m, n = size(A)
    yy = beta == 0 ? zeros(op == 'T' ? n : m) : copy(y)
    isempty(yy) && return yy
    ccall(_rsym(:dgemv_), Cvoid, (Ref{UInt8}, Ref{Int32}, Ref{Int32}, Ref{Float64}, Ptr{Float64}, Ref{Int32}, Ptr{Float64}, Ref{Int32}, Ref{Float64}, Ptr{Float64}, Ref{Int32}, Csize_t),
          UInt8(op), m, n, 1.0, A, max(1, m), x, 1, beta, yy, 1, 1)
    yy
end

"""
`trust_region_solve` of `trust_region.f08` (`solve_algo` 13 and 14) on `fv(x)` (residuals) and `jac(x)`; `x` is updated in
place. Returns Dynare's exit code: -1 the guess is a solution, 0 ill-behaved at the guess, 1 success, 2 maxiter, 3 spurious
convergence, 4 slow progress, 5 `tolx` too small.
"""
function _trust_region_f08!(x::Vector{Float64}, fv, jac; tolx, tolf, maxiter, factor=1.0)
    maxslowiter = 15
    niter = 1; ncsucc = 0; ncslow = 0; info = 0
    fvec = fv(x); fjac = Matrix{Float64}(jac(x))
    fn = _f08_norm(fvec)
    jcn = _f08_colnorms(fjac)
    recompute_gn = true
    gn = zeros(length(x))
    (any(isnan, fvec) || any(isnan, fjac)) && return 0
    fn < tolf && return -1
    dg = ones(length(x))
    delta = 0.0
    xnorm = 0.0
    while info == 0
        if niter == 1
            dg = [c != 0 ? c : 1.0 for c in jcn]
        else
            dg = max.(0.1 .* dg, jcn)
        end
        xnorm = _f08_norm(dg .* x)
        niter == 1 && (delta = (xnorm > 0 ? xnorm : 1.0) * factor)
        if recompute_gn
            gn = _f08_gauss_newton(fjac, fvec)
        end
        recompute_gn = false
        p = -_dogleg_f08(fjac, fvec, dg, delta, gn)
        pnorm = _f08_norm(dg .* p)
        x2 = x .+ p
        fvec2 = fv(x2)
        fn2 = _f08_norm(fvec2)
        if fn2 < tolf
            x .= x2
            info = 1
            continue
        end
        actred = fn2 < fn ? 1 - (fn2 / fn)^2 : -1.0
        t = _f08_norm(_f08_gemv('N', fjac, p, 1.0, fvec))
        prered = t < fn ? 1 - (t / fn)^2 : 0.0
        ratio = prered > 0 ? actred / prered : 0.0
        niter == 1 && (delta = min(delta, pnorm))
        if ratio < 0.1
            delta /= 2
            ncsucc = 0
        else
            ncsucc += 1
            if abs(1 - ratio) <= 0.1
                delta = 2 * pnorm
            elseif ratio >= 0.5 || ncsucc > 1
                delta = max(delta, 2 * pnorm)
            end
        end
        if ratio >= 1e-4
            x0 = copy(x)
            x .= x2
            fvec = fv(x); fjac = Matrix{Float64}(jac(x))
            recompute_gn = true
            fn = _f08_norm(fvec)
            jcn = _f08_colnorms(fjac)
            if any(isnan, fvec) || any(isnan, fjac)
                x .= x0
                fvec = fv(x); fjac = Matrix{Float64}(jac(x))
                recompute_gn = true
                fn = _f08_norm(fvec)
                jcn = _f08_colnorms(fjac)
                delta /= 2
                ncslow += 1
                niter += 1
                continue
            end
            xnorm = _f08_norm(dg .* x)
        end
        ncslow += 1
        actred >= 0.001 && (ncslow = 0)
        niter += 1
        if niter == maxiter
            info = 2
            continue
        end
        if delta <= tolx * xnorm
            info = 3
            continue
        end
        if tolx > 0 && max(0.1 * delta, pnorm) <= 10 * eps(1.0) * xnorm
            info = 5
            continue
        end
        ncslow == maxslowiter && (info = 4)
    end
    info
end

"Gauss-Newton direction `r \\ b` by LU (LAPACK dgesv); the minimum-norm least-squares solution (dgelsd, rcond = -1) when `r` is singular."
function _f08_gauss_newton(r::Matrix{Float64}, b::Vector{Float64})
    if octave_exact()
        n = length(b)
        LU, ipiv, info = _rgetrf(r)                 # dgesv = dgetrf + dgetrs; info > 0: an exact zero pivot
        if info == 0
            X = copy(b); inf2 = Ref{Int32}(0)
            ccall(_rsym(:dgetrs_), Cvoid, (Ref{UInt8}, Ref{Int32}, Ref{Int32}, Ptr{Float64}, Ref{Int32}, Ptr{Int32}, Ptr{Float64}, Ref{Int32}, Ptr{Int32}, Csize_t),
                  UInt8('N'), n, 1, LU, max(1, n), ipiv, X, max(1, n), inf2, 1)
            return X
        end
        return vec(_rlssolve(r, reshape(copy(b), :, 1)))
    end
    all(isfinite, r) && all(isfinite, b) || return fill(NaN, length(b))
    F = lu(r; check=false)
    issuccess(F) && return F \ b
    sol, _ = LinearAlgebra.LAPACK.gelsd!(copy(r), copy(b), -1.0)
    sol[1:length(b)]
end

"The double dogleg of `trust_region.f08` given the Gauss-Newton direction `gn`."
function _dogleg_f08(r, b, d, delta, gn)
    xn = _f08_norm(d .* gn)
    xn <= delta && return copy(gn)
    s = _f08_gemv('T', Matrix{Float64}(r), Vector{Float64}(b)) ./ d
    sn = _f08_norm(s)
    if sn > 0
        s = s ./ sn ./ d
        tn = _f08_norm(_f08_gemv('N', Matrix{Float64}(r), s))
        snm = sn / tn^2
        if snm < delta
            bn = _f08_norm(b); dxn = delta / xn; snmd = snm / delta
            tmp = (bn / sn) * (bn / xn) * snmd
            alpha = dxn * (1 - snmd^2) / (tmp - dxn * snmd^2 + sqrt((tmp - dxn)^2 + (1 - dxn^2) * (1 - snmd^2)))
        else
            alpha = 0.0
        end
    else
        alpha = delta / xn
        snm = 0.0
    end
    alpha .* gn .+ ((1 - alpha) * min(snm, delta)) .* s
end

"""
`block_trust_region` (`solve_algo` 13: with the Dulmage-Mendelsohn blocks, solved from the last to the first; 14: on the whole system).
Returns `(x, errorflag, info)`. A non-square block whose equations hold at the guess is skipped, otherwise Dynare's MEX stops with an error
(here: `SteadyStateError`).
"""
function _block_trust_region(fun, jac, x0::Vector{Float64}, fvec0::Vector{Float64}, fjac0::Matrix{Float64}; tolf, tolx, maxit, factor, decompose::Bool)
    x = copy(x0)
    n = length(x)
    info = 0
    if decompose
        j1, j2, r, s = dmperm(fjac0)
        for i in length(r)-1:-1:1
            rows = j1[r[i]:r[i+1]-1]
            cols = j2[s[i]:s[i+1]-1]
            if length(rows) != length(cols)
                _f08_norm(fvec0[rows]) < tolf && continue
                throw(SteadyStateError("DYNARE_SOLVE (solve_algo=13): the Dulmage-Mendelsohn decomposition returned a non-square block. This means that the Jacobian is singular. You may want to try another value for solve_algo."))
            end
            function fsub(z)
                y = copy(x); y[cols] .= z
                fun(y)[rows]
            end
            function jsub(z)
                y = copy(x); y[cols] .= z
                jac(y)[rows, cols]
            end
            z = x[cols]
            info = _trust_region_f08!(z, fsub, jsub; tolx=tolx, tolf=tolf, maxiter=maxit, factor=factor)
            x[cols] .= z
        end
        fv = fun(x)
        # gfortran's MAXVAL skips NaN (NaN only when every element is NaN, and NaN > tolf is false)
        fin = [abs(v) for v in fv if !isnan(v)]
        if !isempty(fin) && maximum(fin) > tolf
            info = _trust_region_f08!(x, fun, jac; tolx=tolx, tolf=tolf, maxiter=maxit, factor=factor)
        elseif length(r) - 1 > 1
            info = 1
        end
    else
        info = _trust_region_f08!(x, fun, jac; tolx=tolx, tolf=tolf, maxiter=maxit, factor=factor)
    end
    x, !(info == 1 || info == -1), info
end

# ---------------------------------------------------------------------------------------------------- solve_algo = 2 (solve1.m, lnsrch1.m)
"Dynare's `lnsrch1.m`: back-tracking line search along `p`; returns `(x, f, fvec, check)` (`check` true: no acceptable step)."
function _lnsrch1(xold, fold, g, p, stpmax, fun, j1, j2, tolx)
    alf = 1e-4; alam = 1.0
    x = copy(xold); nn = length(j2)
    summ = sqrt(dot(p, p))
    isfinite(summ) || error("Some element of Newton direction isn't finite. Jacobian maybe singular or there is a problem with initial values")
    summ > stpmax && (p = p .* (stpmax / summ))
    slope = dot(g, p)
    test = maximum(abs.(p) ./ max.(abs.(xold[j2]), 1.0))
    alamin = min(tolx / test, 0.1)
    alam2 = f2 = fold2 = 0.0
    f = 0.0; fvec = Float64[]
    while true
        alam < alamin && return x, f, fvec, true
        x[j2] = xold[j2] .+ alam .* p
        fvec = fun(x)[j1]
        f = 0.5 * dot(fvec, fvec)
        if any(isnan, fvec)
            alam /= 2; alam2 = alam; f2 = f; fold2 = fold
        elseif f <= fold + alf * alam * slope
            return x, f, fvec, false
        else
            if alam == 1
                tmplam = -slope / (2 * (f - fold - slope))
            else
                rhs1 = f - fold - alam * slope
                rhs2 = f2 - fold2 - alam2 * slope
                a = (rhs1 / alam^2 - rhs2 / alam2^2) / (alam - alam2)
                b = (-alam2 * rhs1 / alam^2 + alam * rhs2 / alam2^2) / (alam - alam2)
                if a == 0
                    tmplam = -slope / (2 * b)
                else
                    disc = b^2 - 3 * a * slope
                    disc < 0 && error("Roundoff problem in nlsearch")
                    tmplam = (-b + sqrt(disc)) / (3 * a)
                end
                tmplam > 0.5 * alam && (tmplam = 0.5 * alam)
            end
            alam2 = alam; f2 = f; fold2 = fold
            alam = max(tmplam, 0.1 * alam)
        end
    end
end

"""
Dynare's `solve1.m` (`solve_algo = 2` on each Dulmage-Mendelsohn block, `solve_algo = 1` on the whole system): damped Newton with a
line search on the equations `j1` and the unknowns `j2` of `fun(x)` with the analytic Jacobian `jac(x)`. Returns `(x, errorflag)`.
"""
function _dynare_solve1(fun, jac, x::Vector{Float64}, j1, j2; tolf, tolx, maxit)
    x = copy(x); nn = length(j1); stpmx = 100.0
    fvec = fun(x)[j1]
    (any(isinf, fvec) || any(isnan, fvec)) && return x, true
    f = 0.5 * dot(fvec, fvec)
    norm(fvec, Inf) < tolf * tolf && return x, false            # the initial guess is a solution (errorcode -1)
    stpmax = stpmx * max(sqrt(dot(x, x)), nn)
    for _ in 1:maxit
        J0 = jac(x)[j1, j2]
        fjac = J0 isa SparseMatrixCSC ? J0 : Matrix(J0)          # a sparse Jacobian (the stacked system of solve_stacked_problem.m) stays sparse, as in Octave
        fvec = fun(x)[j1]
        g = fjac' * fvec
        rc = try; 1 / cond(Matrix(fjac), 1); catch; 0.0; end
        if rc < sqrt(eps())
            fj2 = fjac' * fjac
            temp = maximum(sum(abs, fj2; dims=1))
            temp > 0 || return x, true                           # zero Jacobian
            p = -((fj2 + sqrt(nn * eps()) * temp * I) \ (fjac' * fvec))
        else
            p = fjac isa SparseMatrixCSC ? -_ns_backslash(fjac, fvec) : -(fjac \ fvec)
        end
        xold = x; fold = f
        x, f, fvec, lnsearchflag = _lnsrch1(xold, fold, g, p, stpmax, fun, j1, j2, tolx)
        if lnsearchflag
            den = max(f, 0.5 * nn)
            if maximum(abs.(g) .* max.(abs.(x[j2]), 1.0)) / den < tolx
                maximum(abs.(x[j2] .- xold[j2]) ./ max.(abs.(x[j2]), 1.0)) < tolx && return x, true       # convergence on dX (errorflag, as Dynare)
            else
                return x, true                                   # spurious convergence
            end
        elseif norm(fvec, Inf) < tolf
            return x, false
        end
    end
    x, true                                                      # maxit reached
end

# ------------------------------------------------------------------------------------------------ dynare_solve.m: solve_algo 0, 6, 7, 8
"""
`solve_algo = 0` of dynare_solve.m: Octave's `fsolve` (src/matlab/fsolve_octave.jl) with `options4fsolve` = `optimset('fsolve')` plus
MaxFunEvals = 50000, MaxIter = maxit, TolFun = tolf, TolX = tolx, Jacobian on/off, then `options_.fsolve_options` (a Dict with lowercase keys,
applied last so that the user can override Dynare). Exit code 1 is success; a code above 1 is success only when `norm(fvec, Inf) <= tolf`.
Returns `(x, errorflag)`.
"""
function _dynare_solve_fsolve(fun, jac, x::Vector{Float64}; tolf, tolx, maxit, jacflag::Bool, fsolve_options=nothing)
    o = Dict{String,Any}("maxfunevals" => 50000.0, "maxiter" => Float64(maxit), "tolfun" => Float64(tolf), "tolx" => Float64(tolx),
                         "jacobian" => jacflag ? "on" : "off")
    if fsolve_options !== nothing
        for (k, v) in fsolve_options
            k = lowercase(String(k))
            k in ("diagnostics", "plotfcns") || (o[k] = v)               # Octave's fsolve reads neither
        end
        _fsolve_check_options(o, length(x))
        !jacflag && lowercase(string(o["jacobian"])) == "on" &&
            throw(DynareSolveError("fsolve_options asks for Jacobian='on', but there is no analytic Jacobian here (Dynare's fsolve would fail)"))
    end
    F = z -> Vector{Float64}(fun(z))
    J = jacflag ? (z -> (Vector{Float64}(fun(z)), (g = jac(z); g isa SparseMatrixCSC ? g : Matrix{Float64}(g)))) : nothing
    xs, fv, info, = fsolve_octave(F, x, o; J=J)
    errorflag = if info == 1
        false
    elseif info > 1
        (octave_exact() ? _onorm_inf(fv) : maximum(abs, fv; init=0.0)) > tolf
    else
        true
    end
    xs, errorflag
end
_onorm_inf(v) = maximum(abs, v; init=0.0)

"`A \\ b` of newton_solve.m's `p = fjac\\fvec` (a sparse Jacobian in Dynare): Octave's sparse dispatch in Octave mode, Julia's sparse LU otherwise."
function _ns_backslash(A::AbstractMatrix, b::Vector{Float64})
    S = A isa SparseMatrixCSC ? A : sparse(Matrix{Float64}(A))
    (octave_exact() && osparse_available()) ? osparse_mldivide(S, b) : _pf_lu_solve(S, b)
end

"""
`newton_solve.m` (dynare_solve.m, `solve_algo` 6, 7, 8): Newton's method with a sparse LU (6), GMRES (7) or BiCGStab (8) on
the Jacobian preconditioned by `ilu(fjac, options_.steady.incomplete_lu)`. For 7 and 8 JDyn's own preconditioned GMRES/BiCGStab
(src/iter_solvers.jl; the approved category-2 equivalents of Octave's `gmres`/`bicgstab` with the defaults tol = 1e-6, maxit = min(n, 10) /
min(n, 20), a non-zero exit flag only a warning in Octave) run with a once-per-run warning (`warn`); the ILU factor is `_pf_incomplete_lu`
(UMFPACK LU with entries below droptol dropped for `ilutp`). Returns `(x, errorflag)`.
"""
function _dynare_newton_solve(fun, jac, x0::Vector{Float64}; jacflag::Bool, tolf, maxit, algo::Int, ilu=STEADY_ILU, warn=nothing, gstep1::Float64=GSTEP1)
    x = copy(x0)
    nn = length(x)
    fvec = Float64[]; fjac = zeros(0, 0)
    function update!()
        if jacflag
            fvec = Vector{Float64}(fun(x)); fjac = Matrix{Float64}(jac(x))
        else
            fvec = Vector{Float64}(fun(x))
            dh = max.(abs.(x), gstep1) .* eps(Float64)^(1 / 3)
            fjac = zeros(nn, nn)
            for j in 1:nn
                xdh = copy(x); xdh[j] += dh[j]
                fjac[:, j] = (Vector{Float64}(fun(xdh)) .- fvec) ./ dh[j]
            end
        end
    end
    update!()
    if any(isinf, fvec)
        println("newton_solve: during the resolution of the non-linear system, the evaluation of the following equation(s) resulted in a non-finite number:")
        println(join(Int.(isinf.(fvec)), " "))
        return x, true
    end
    if any(isnan, fvec)
        println("newton_solve: during the resolution of the non-linear system, the evaluation of the following equation(s) resulted in a nan:")
        println(join(Int.(isnan.(fvec)), " "))
        return x, true
    end
    maximum(abs, fvec; init=0.0) < tolf && return x, false          # errorcode -1: the initial guess is a solution
    if algo != 6 && warn !== nothing
        warn("solve_algo=$algo (newton_solve.m): JDyn's own preconditioned " * (algo == 7 ? "GMRES" : "BiCGStab") * " on the Jacobian with " *
             (ilu.type == "nofill" ? "Octave's ILU(0)" : "UMFPACK LU factors with entries below droptol dropped") * " preconditioner replaces Octave's " *
             (algo == 7 ? "gmres" : "bicgstab") * (ilu.type == "nofill" ? "" : " and ilu($(ilu.type))") * ": the same Krylov method, numerically equivalent but not bit-identical")
    end
    # without an analytic Jacobian newton_solve.m builds a full matrix and ilu errors on it (Octave 8.4: "ilu: A must be a sparse square matrix")
    (algo != 6 && !jacflag) && throw(DynareSolveError("ilu: A must be a sparse square matrix (newton_solve.m, solve_algo = $algo, numerical Jacobian)"))
    for _ in 1:maxit
        p = if algo == 6
            _ns_backslash(fjac, fvec)
        else
            A = sparse(fjac)
            M = _pf_incomplete_lu(A, ilu)
            if algo == 7
                _pf_gmres_prec(A, fvec, M, nn, 1e-6, 1)[1]            # gmres(A, b, [], [], [], L1, U1): no restart, tol 1e-6, maxit = min(n, 10)
            else
                _pf_bicgstab_prec(A, fvec, M, 1e-6, min(nn, 20))[1]
            end
        end
        x = x .- p
        update!()
        maximum(abs, fvec; init=0.0) < tolf && return x, false
    end
    x, true
end
