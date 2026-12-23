# Mode-finding algorithms of Dynare's `estimation(mode_compute=...)` besides csminwel (src/estimation.jl): ports of
# Dynare 7.2's matlab/optimization/{newrat, mr_hessian, mr_gstep, simplex_optimization_routine, cmaes}.m (GPL-3.0-or-later,
# Dynare Team) and MATLAB's documented Nelder-Mead `fminsearch` algorithm (Lagarias et al. 1998).
#
#   mode_compute = 5   newrat (Dynare's own): deterministic; same iterates as Dynare (outer-product-gradient Hessian
#                      from the likelihood contributions, csminit line searches, univariate gradient steps)
#   mode_compute = 7   fminsearch (MATLAB's Nelder-Mead; Dynare under Octave calls Octave's different fminsearch)
#   mode_compute = 8   Dynare's simplex_optimization_routine (Nelder-Mead with restarts)
#   mode_compute = 9   CMA-ES (Dynare's cmaes.m defaults; random)
# Objective functions follow `_dsge_likelihood`: `fcn(x) -> (fval, info, penalty[, contributions])`.

# ====================================================================== newrat (mode_compute=5)
mutable struct _HessInfo
    h1::Vector{Float64}
    htol::Float64
    htol_rel::Float64
    robust::Bool
end

"`penalty_objective_function` with the third output (the likelihood contributions, empty for a rejected point)."
function _penalty_full(fcn, x, penalty)
    r = fcn(x)
    fval, info, pen = r[1], r[2], r[3]
    info != 0 ? (penalty + pen, 0, Float64[]) : (fval, 1, length(r) >= 4 ? r[4] : Float64[])
end

_sel(v, mask) = v[findall(mask)]                  # MATLAB v(mask) with a mask that may be shorter than v

"""
`mr_hessian.m` with `hflag = 0`, as newrat uses it: two-sided gradient with steps adapted so that the function changes by
about `htol`, and the outer product of the gradients of the likelihood contributions. Returns `(hessian_mat (vec), gg, htol1,
ihh, hh_mat0, h1, fcount)`; `hessian_mat` is empty without contributions.
"""
function _mr_hessian(fcn, x, penalty, hflag, htol0, hi::_HessInfo, lb, ub; prior_std=nothing)
    (hflag == 0 || hflag == 1) || throw(EstimationError("mr_hessian with hflag=$hflag is not implemented (dynare_estimation_1.m only calls it with 0 or 1)"))
    fcount = 0
    n = length(x)
    f0, _, ff0 = _penalty_full(fcn, x, penalty)
    fcount += 1
    h2 = ub - lb
    hmax = min.(ub - x, x - lb)
    opg = !isempty(ff0)
    hi.h1 = min.(hi.h1, 0.9 .* hmax)
    htol0 < hi.htol && (hi.htol = htol0)
    htol1 = nothing
    if !isnan(hi.htol_rel)
        htol1 = hi.htol
        hi.htol = abs(hi.htol_rel * f0)
    end
    xh1 = copy(x)
    f1, f_1 = zeros(n), zeros(n)
    ff1 = opg ? zeros(length(ff0)) : Float64[]
    ff_1 = copy(ff1)
    ggh = opg ? zeros(length(ff0), n) : zeros(0, 0)
    i = 0
    hhtol = fill(hi.htol, n)
    while i < n
        i += 1
        hi.htol = hhtol[i]
        h10 = hi.h1[i]
        hcheck = false
        xh1[i] = x[i] + hi.h1[i]
        fx, _, ffx = _penalty_full(fcn, xh1, penalty); fcount += 1
        it = 1
        dx = [fx - f0]
        ic = false
        icount = 0
        h0 = [hi.h1[i]]
        istoobig = [false]
        istoosmall = [false]
        give_it_up = false
        while (abs(dx[it]) < 0.5 * hi.htol || abs(dx[it]) > 3 * hi.htol) && icount < 10 && !ic && hmax[i] > 2e-10 && !give_it_up
            icount += 1
            _setgrow!(istoobig, it, false)
            _setgrow!(istoosmall, it, false)
            if abs(dx[it]) < 0.5 * hi.htol
                istoosmall[it] = true
                hi.h1[i] == 0.9 * hmax[i] && (give_it_up = true)
                htmp = abs(dx[it]) != 0 ? 0.9 * hi.htol / abs(dx[it]) * hi.h1[i] : 2.1 * hi.h1[i]
                htmp = min(htmp, 0.9 * hmax[i])
                if any(!=(0), _sel(h0, istoobig[1:it]))
                    htmp = 0.5 * (minimum(_sel(h0, istoobig)) + maximum(_sel(h0, istoosmall)))
                end
                hi.h1[i] = max(htmp, 1e-10)
                xh1[i] = x[i] + hi.h1[i]
                fx, _, ffx = _penalty_full(fcn, xh1, penalty); fcount += 1
            end
            if abs(dx[it]) > 3 * hi.htol
                istoobig[it] = true
                htmp = hi.htol / abs(dx[it]) * hi.h1[i]
                if any(!=(0), _sel(h0, istoosmall[1:it]))
                    htmp = 0.5 * (minimum(_sel(h0, istoobig)) + maximum(_sel(h0, istoosmall)))
                end
                hi.h1[i] = max(htmp, 1e-10)
                xh1[i] = x[i] + hi.h1[i]
                fx, _, ffx = _penalty_full(fcn, xh1, penalty); fcount += 1
                iter = 0
                while fx - f0 == 0 && iter < 50
                    hi.h1[i] *= 2
                    xh1[i] = x[i] + hi.h1[i]
                    fx, _, ffx = _penalty_full(fcn, xh1, penalty); fcount += 1
                    ic = true
                    iter += 1
                end
            end
            it += 1
            _setgrow!(dx, it, fx - f0)
            _setgrow!(h0, it, hi.h1[i])
            if hi.h1[i] < 1e-12 * min(1, h2[i]) && hi.h1[i] < 0.9 * hmax[i]
                ic = true
                hcheck = true
            end
        end
        if icount == 10 || hi.h1[i] == 1e-10
            _setgrow!(istoobig, it, false)
            _setgrow!(istoosmall, it, false)
            abs(dx[it]) < 0.5 * hi.htol && (istoosmall[it] = true)
            abs(dx[it]) > 3 * hi.htol && (istoobig[it] = true)
            if any(istoobig) && (istoosmall[it] || istoobig[it])
                ddx, ij = findmin(_sel(dx, istoobig))
                fx = f0 + ddx
                hi.h1[i] = h0[ij]                  # as Dynare: ij is a position among the 'too big' steps
            end
        end
        f1[i] = fx
        if opg
            ff1 = (isempty(ffx) || any(isnan, ffx)) ? fill(fx / length(ff0), length(ff0)) : ffx
        end
        xh1[i] = x[i] - hi.h1[i]
        fx, _, ffx = _penalty_full(fcn, xh1, penalty); fcount += 1
        f_1[i] = fx
        if opg
            ff_1 = (isempty(ffx) || any(isnan, ffx)) ? fill(fx / length(ff0), length(ff0)) : ffx
            ggh[:, i] = (ff1 - ff_1) ./ (2 * hi.h1[i])
        end
        xh1[i] = x[i]
        if hcheck && hi.htol < 1
            hi.htol = min(1, max(minimum(abs.(dx)) * 2, hi.htol * 10))
            hi.h1[i] = h10
            hhtol[i] = hi.htol
            i -= 1
        end
    end
    gg = (f1 - f_1) ./ (2 .* hi.h1)
    if opg
        # Octave's operators (src/reflapack.jl): gga'*gga and ggh'*ggh are dsyrk, hh_mat\A Octave's solve (Cholesky for this symmetric
        # matrix), and A = diag(2 h1) is a diagonal matrix in Octave, so A'*X scales the rows of X
        gga = ggh .* (2 .* hi.h1')
        hh_mat = omtimes(gga, gga; ta=true, same=true)
        hh_mat0 = omtimes(ggh, ggh; ta=true, same=true)
        A = Matrix(Diagonal(2 .* hi.h1))
        ihh = (2 .* hi.h1) .* omldivide(hh_mat, A)
        if hflag == 1                       # diagonal second derivatives, then the rescaled outer product with the 'true' standard deviations
            hm = zeros(n, n)
            h_1 = copy(hi.h1)
            for i in 1:n
                dum_ = (f1[i] + f_1[i] - 2 * f0) / (hi.h1[i] * h_1[i])
                hm[i, i] = dum_
                dum_ <= eps() && (hm[i, i] = max(eps(), gg[i]^2))
            end
            if minimum(eigvals(Symmetric(hm))) > 0
                hh0 = A * hm * A'
                sd0 = sqrt.(diag(hh0))
                sd = sqrt.(diag(hh_mat))
                hh_mat = hh_mat ./ (sd * sd') .* (sd0 * sd0')
                ihh = (2 .* hi.h1) .* omldivide(hh_mat, A)
                sd = sqrt.(diag(ihh))
                sdh = sqrt.(1 ./ diag(hm))
                sd0 = zeros(n)
                for j in 1:n
                    sd0[j] = min(prior_std[j], sd[j])
                    sd0[j] = 10^(0.5 * (log10(sd0[j]) + log10(sdh[j])))
                end
                inv_A = inv(A)
                ihh = ihh ./ (sd * sd') .* (sd0 * sd0')
                igg = inv_A' * ihh * inv_A
                hh_mat0 = (inv_A' / igg) * inv_A
            end
        end
        hessian_mat = vec(hh_mat0)
        if any(isnan, hessian_mat)
            hh_mat0 = Matrix{Float64}(I, n, n)
            ihh = copy(hh_mat0)
            hessian_mat = vec(hh_mat0)
        end
        hh1 = copy(hi.h1)
    else
        hessian_mat, ihh, hh_mat0, hh1 = Float64[], zeros(0, 0), zeros(0, 0), Float64[]
    end
    isnan(hi.htol_rel) && (htol1 = hhtol)
    hessian_mat, gg, htol1, ihh, hh_mat0, hh1, fcount
end
"""
`A \\ B` as Octave (the reference of the sweeps) computes it for a singular square `A`: a warning and the minimum-norm
least-squares solution, instead of Julia's `SingularException`.
"""
function _octave_solve(A::AbstractMatrix, B::AbstractVecOrMat)
    try
        return A \ B
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return LinearAlgebra.pinv(A) * B
    end
end
_setgrow!(v, i, x) = (i > length(v) ? (append!(v, fill(zero(eltype(v)), i - length(v) - 1)); push!(v, x)) : (v[i] = x); v)

_check_bounds(x, lb, ub, tol) = (y = copy(x); y[y .>= ub] = ub[y .>= ub] .- tol; y[y .<= lb] = lb[y .<= lb] .+ tol; y)

"`mr_gstep.m`: a sequence of univariate (gradient) steps, one parameter at a time."
function _mr_gstep(h1, x, lb, ub, fcn, penalty, htol0, gradient_epsilon, robust)
    fcount = 0
    n = length(x)
    h1 = isempty(h1) ? fill(gradient_epsilon, n) : copy(h1)
    htol = htol0 === nothing ? fill(1e-6, n) : (length(htol0) == 1 ? fill(Float64(htol0[1]), n) : copy(htol0))
    x = copy(x)
    f0 = _penalty_full(fcn, x, penalty)[1]; fcount += 1
    xh1 = copy(x)
    f1, f_1 = zeros(n), zeros(n)
    ig = zeros(Int, n)
    cb(z) = _check_bounds(z, lb, ub, 1e-10)
    for i in 1:n
        xh1[i] = x[i] + h1[i]
        f1[i] = _penalty_full(fcn, xh1, penalty)[1]; fcount += 1
        xh1[i] = x[i] - h1[i]
        f_1[i] = _penalty_full(fcn, xh1, penalty)[1]; fcount += 1
        gg = zeros(n)
        hh = zeros(n)
        gg[i] = (f1[i] - f_1[i]) / (2 * h1[i])
        hh[i] = 1 / max(1e-9, abs((f1[i] + f_1[i] - 2 * f0) / (h1[i] * h1[i])))
        if gg[i] * (hh[i] * gg[i]) / 2 > htol[i]
            ff, xx, fc, retcode = _csminit(fcn, x, penalty, f0, gg, false, Matrix(Diagonal(hh)))
            fcount += fc
            if retcode != 0 && robust
                xa = abs(x[i]) < 1e-6 ? _olinspace(x[i] / 2, sign(x[i]) * 1e-6 * 3 / 2, 7) : _olinspace(x[i] / 2, x[i] * 3 / 2, 7)
                fa = fill(NaN, 7)
                for k in 1:7
                    xh1[i] = xa[k]
                    fa[k] = _penalty_full(fcn, xh1, penalty)[1]; fcount += 1
                end
                b = omldivide([ones(7) xa xa .* xa ./ 2], fa)          # Octave: least squares by dgelsd (lssolve)
                gg[i] = x[i] * b[3] + b[2]
                hh[i] = 1 / b[3]
                ff2, xx2, fc, _ = _csminit(fcn, x, penalty, f0, gg, false, Matrix(Diagonal(hh)))
                fcount += fc
                if ff2 < ff
                    ff, xx = ff2, xx2
                end
                fmin_, im_ = _onanmin(fa)                             # Octave's min ignores NaN
                if fmin_ < ff
                    ff, im = fmin_, im_
                    xx = copy(xx); xx[i] = xa[im]
                end
            end
            ig[i] = 1
            if robust
                if xx != cb(xx)
                    xx = cb(xx)
                    xx[i] = xx[i] < x[i] ? min(xx[i] + h1[i], 0.5 * (xx[i] + x[i])) : max(xx[i] - h1[i], 0.5 * (xx[i] + x[i]))
                    ff, ef, _ = _penalty_full(fcn, xx, penalty); fcount += 1
                    if ef == 1 && ff < f0
                        f0, x = ff, xx
                    end
                else
                    if abs(f0 - ff) < abs(gg[i] * (hh[i] * gg[i]) / 2 / 100) || abs(x[i] - xx[i]) < 1e-10
                        ff1, xx1, fc, _ = _csminit(fcn, x, penalty, f0, -gg, false, Matrix(Diagonal(hh)))
                        fcount += fc
                        if xx1 != cb(xx1)
                            xx1 = cb(xx1)
                            xx1[i] = xx1[i] < x[i] ? min(xx1[i] + h1[i], 0.5 * (xx1[i] + x[i])) : max(xx1[i] - h1[i], 0.5 * (xx1[i] + x[i]))
                            ff1, _, _ = _penalty_full(fcn, xx1, penalty); fcount += 1
                        end
                        if ff1 < ff
                            ff, xx = ff1, xx1
                        end
                    end
                    f0, x = ff, xx
                end
            else
                f0 = ff
                x = cb(xx)
            end
        end
        xh1 = copy(x)
    end
    f0, x, ig, fcount
end

"""
    newrat(fcn, x, lb, ub; ftol=1e-5, nit=1000, htol=NaN, htol_rel=NaN, robust=false, gradient_epsilon=1e-6)
        -> (x, hh, gg, fval, igg, iterations, fcount, exitflag, message, hess_info)

Dynare's `newrat.m` (mode_compute=5) as `dynare_minimize_objective` calls it (`flagg = 0`, outer-product-gradient Hessian
in each iteration). `fcn(x) -> (fval, info, penalty, contributions)` where `contributions` are the terms Dynare's
`dsge_likelihood` returns as its fourth output (`[-log prior; minus log-likelihood of each period]`). `htol` is Dynare's
`TolGstep` (NaN: `ftol`).
"""
function newrat(fcn, x::AbstractVector, lb::AbstractVector, ub::AbstractVector; ftol=1e-5, nit=1000, htol=NaN, htol_rel=NaN,
                robust=false, gradient_epsilon=1e-6, scorefcn=nothing)
    # compiled once for every objective function
    fcn isa _Fn && (scorefcn === nothing || scorefcn isa _Fn) ||
        return newrat(fcn isa _Fn ? fcn : _Fn{Any}(fcn), x, lb, ub; ftol, nit, htol, htol_rel, robust, gradient_epsilon, scorefcn=scorefcn === nothing ? nothing : _Fn{Any}(scorefcn))
    # analytic_derivation (newrat.m with analytic_derivation = 1): `scorefcn(x) -> (fval, info, penalty, gg, hh)`, dsge_likelihood's
    # analytic gradient and outer-product Hessian (analytic_Hessian = 'opg'), returned through penalty_objective_function
    analytic = scorefcn !== nothing
    apen(z, pen) = (r = scorefcn(z); (r[2] != 0 ? pen + r[3] : r[1], r[2] == 0 ? 1 : 0, Vector{Float64}(vec(r[4])), r[5]))
    penalty = 1e8
    fcount = 0
    nx = length(x)
    x = Float64.(x)
    xparam1 = copy(x)
    gstep_crit = isnan(htol) ? Float64(ftol) : Float64(htol)
    hi = _HessInfo(fill(Float64(gradient_epsilon), nx), gstep_crit, Float64(htol_rel), robust)
    htol_base = max(1e-7, gstep_crit)
    gtol = 1e-3
    if analytic
        fval0, exit_flag, gg, hh = apen(x, penalty)
    else
        fval0, exit_flag, _ = _penalty_full(fcn, x, penalty)
        hh = nothing
    end
    fcount += 1
    exit_flag == 0 && return x, nothing, nothing, fval0, nothing, 0, fcount, -2, "Bad initial parameter.", hi
    opg = true
    dum = Float64[]
    if hh === nothing
        penalty = fval0
        dum, gg, htol0, igg, hhg, h1, fc = _mr_hessian(fcn, x, penalty, 0, htol_base, hi, lb, ub)
        fcount += fc
        hh = hhg
        if isempty(dum)
            opg = false
            igg = 1e-4 * Matrix{Float64}(I, nx, nx)
        end
    else
        hh = Matrix{Float64}(hh); hhg = hh; igg = oinv(hh); h1 = Float64[]; htol0 = htol_base
    end
    H = igg
    fvals = [fval0]
    xs = [copy(x)]
    gs = [copy(gg)]
    check = false
    igrad = true
    inx = Matrix{Float64}(I, nx, nx)
    jit = 0
    ig = ones(Int, nx)
    ggx = zeros(nx)
    message = ""
    exitflag = -3
    cbn(z) = _check_bounds(z, lb, ub, eps())
    fval = fval0
    while _onorm(gg) > gtol && !check && jit < nit
        jit += 1
        icount = jit
        penalty = fvals[icount]
        fval, x0, fc, _ = _csminit(fcn, xparam1, penalty, fvals[icount], gg, false, H)
        fcount += fc
        if igrad
            fval1, x01, fc, _ = _csminit(fcn, x0, penalty, fval, gg, false, inx)
            fcount += fc
            fval - fval1 > 1 || (igrad = false)
            fval, x0 = fval1, x01
        end
        ig_pos = findall(!=(0), ig)
        if length(ig_pos) < nx
            ggx .= 0.0
            ggx[ig_pos] = gg[ig_pos]
            hhx = (analytic || !opg) ? hh : reshape(dum, nx, nx)
            iggx = Matrix{Float64}(I, nx, nx)
            iggx[ig_pos, ig_pos] = oinv(hhx[ig_pos, ig_pos])
            _, x0, fc, _ = _csminit(fcn, x0, penalty, fval, ggx, false, iggx)     # as Dynare: fval is not updated
            fcount += fc
        end
        if x0 != cbn(x0)
            x0 = cbn(x0)
            fvala, ef, _ = _penalty_full(fcn, x0, penalty); fcount += 1
            ef == 1 && (penalty = fvala)
        end
        fvala, x0, ig, fc = _mr_gstep(h1, x0, lb, ub, fcn, penalty, htol0, gradient_epsilon, robust)
        fcount += fc
        if x0 != cbn(x0)
            x0 = cbn(x0)
            fvala, ef, _ = _penalty_full(fcn, x0, penalty); fcount += 1
            ef == 1 && (penalty = fvala)
        end
        fval = fvala
        if fvals[icount] - fval < ftol
            ihh = Matrix(Diagonal(1 ./ diag(hhg)))
            fval2, x0, fc, _ = _csminit(fcn, x0, penalty, fval, gg, false, ihh)
            fcount += fc
            x0 = cbn(x0)
            fval = fval2
        end
        if fvals[icount] - fval < ftol
            fval3, x0, fc, _ = _csminit(fcn, x0, penalty, fval, gg, false, inx .* 1e-4)
            fcount += fc
            x0 = cbn(x0)
            fval = fval3
        end
        xparam1 = x0
        push!(xs, copy(xparam1))
        push!(fvals, fval)
        if fvals[icount] - fval < ftol
            message = "No further improvement is possible!"
            check = true
            if analytic
                _, _, gg, hh = apen(xparam1, penalty); fcount += 1
                hhg = hh; H = oinv(hh)
            end
        else
            if analytic
                _, _, gg, hh = apen(xparam1, penalty); fcount += 1
                hhg = hh; H = oinv(hh)
            elseif _onorm(xs[icount] - xparam1) > 1e-12
                dum, gg, htol0, igg, hhg, h1, fc = _mr_hessian(fcn, xparam1, penalty, 0, htol_base, hi, lb, ub)
                fcount += fc
                isempty(dum) && (opg = false)
                if !opg
                    H = _bfgsi(H, gg - gs[icount], xparam1 - xs[icount])
                    hh = oinv(H)
                    hhg = hh
                else
                    hh = hhg
                    H = igg
                end
            end
        end
        push!(gs, copy(gg))
    end
    if jit == nit
        message = strip(message * " Maximum number of iterations reached.")
        exitflag = 0
    end
    if _onorm(gg) <= gtol
        message = strip(message * " Estimation ended: Gradient norm < $gtol")
        exitflag = -1
    end
    if check
        message = strip(message * " Estimation successful.")
        exitflag = 1
    end
    xparam1, hh, gg, fval, igg, jit, fcount, exitflag, message, hi
end

# ====================================================================== simplex (mode_compute=8)
_stable_sortperm(v) = sortperm(v; alg=Base.Sort.DEFAULT_STABLE)

function _simplex_init(fcn, point, point_score, delta, zero_delta, check_delta)
    fc = 0
    n = length(point)
    v = zeros(n, n + 1)
    v[:, 1] = point
    fv = zeros(n + 1)
    fv[1] = point_score
    delta = length(delta) == 1 ? fill(Float64(delta[1]), n) : copy(delta)
    for j in 1:n
        mk(j) = (y = copy(point); y[j] = y[j] != 0 ? (1 + delta[j]) * y[j] : zero_delta; y)
        y = mk(j)
        v[:, j+1] = y
        fv[j+1], ok = fcn(y)
        fc += 1
        if check_delta
            while !ok
                point[j] != 0 ? (delta[j] /= 1.1) : (zero_delta /= 1.1)
                y = mk(j)
                v[:, j+1] = y
                fv[j+1], ok = fcn(y)
                fc += 1
            end
        end
    end
    p = _stable_sortperm(fv)
    v[:, p], fv[p], delta, fc
end

"""
    simplex_optimization(fcn, x; maxiter=10000, tolx=1e-4, tolf=1e-4, maxfcall=nothing, maxfcallfactor=500, delta_factor=0.05)
        -> (x, fval, exitflag, iterations, fcount, message)

Dynare's `simplex_optimization_routine.m` (mode_compute=8): Nelder-Mead with an optimised expansion step and up to three
restarts from the best point. `fcn(x) -> (fval, ok)`, `fval = Inf` at a rejected point. Deterministic.
"""
function simplex_optimization(fcn, x0::AbstractVector; maxiter=10000, tolx=1e-4, tolf=1e-4, maxfcall=nothing, maxfcallfactor=500,
                              delta_factor=0.05)
    x = Float64.(x0)
    iter_total = 0
    fc_total = 0
    n = length(x)
    max_func_calls = maxfcall === nothing ? maxfcallfactor * n : maxfcall
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    optimize_expansion = true
    delta = delta_factor
    DELTA = delta
    zero_delta = delta / 200
    max_no_improvements = n * 10
    tv1, tv2 = 1:n, 2:n+1
    score0, ok = fcn(x)
    fc_total += 1
    ok || throw(EstimationError("simplex_optimization_routine:: Initial condition is wrong!"))
    v, fv, delta, fci = _simplex_init(fcn, x, score0, delta, zero_delta, true)
    fc_total += fci
    func_count = n + 1
    iter_count = 1
    no_improvements = 0
    simplex_iterations = 1
    max_algo = 3
    algo_iter = 1
    best_point, best_score = v[:, 1], fv[1]
    convergence = false
    tooslow = false
    nib = 0
    max_nib = 1
    critF = critX = 1.0
    f(z) = (fc_total += 1; fcn(z)[1])
    while func_count < max_func_calls && iter_count < maxiter && algo_iter <= max_algo
        if critF <= max(tolf, 10 * eps(fv[1])) && critX <= max(tolx, 10 * eps(maximum(v[:, 1])))
            convergence = true
        end
        if critX <= tolx^2 && critF > 1
            tooslow = true
        end
        xbar = vec(sum(v[:, tv1]; dims=2)) ./ n
        xr = xbar + rho * (xbar - v[:, end])
        fxr = f(xr); func_count += 1
        if fxr < fv[1]
            xe = xbar + rho * chi * (xbar - v[:, end])
            fxe = f(xe); func_count += 1
            if fxe < fxr
                if optimize_expansion
                    xee = xbar + rho * chi * 1.01 * (xbar - v[:, end])
                    fxee = f(xee); func_count += 1
                    if fxee < fxe
                        weight = rho * chi * 1.02
                        fold, xold = fxee, xee
                        while true
                            weight *= 1.02
                            xeee = xbar + weight * (xbar - v[:, end])
                            fxeee = f(xeee); func_count += 1
                            if fxeee < fold && -(fxeee - fold) > tolf * 10 * fold
                                fold, xold = fxeee, xeee
                            else
                                break
                            end
                        end
                        xe, fxe = xold, fold
                    else
                        weight = rho * chi
                        fold, xold = fxee, xee
                        while true
                            weight /= 1.02
                            xeee = xbar + weight * (xbar - v[:, end])
                            fxeee = f(xeee); func_count += 1
                            if fxeee < fold && -(fxeee - fold) > tolf * 10 * fold
                                fold, xold = fxeee, xeee
                            else
                                break
                            end
                        end
                        xe, fxe = xold, fold
                    end
                end
                v[:, end] = xe; fv[end] = fxe
            else
                v[:, end] = xr; fv[end] = fxr
            end
        else
            if fxr < fv[n]
                v[:, end] = xr; fv[end] = fxr
            else
                shrink = false
                if fxr < fv[end]
                    xc = (1 + psi * rho) * xbar - psi * rho * v[:, end]
                    fxc = f(xc); func_count += 1
                    fxc <= fxr ? (v[:, end] = xc; fv[end] = fxc) : (shrink = true)
                else
                    xcc = (1 - psi) * xbar + psi * v[:, end]
                    fxcc = f(xcc); func_count += 1
                    fxcc < fv[end] ? (v[:, end] = xcc; fv[end] = fxcc) : (shrink = true)
                end
                if shrink
                    for j in tv2
                        v[:, j] = v[:, 1] + sigma * (v[:, j] - v[:, 1])
                        fv[j] = f(v[:, j])
                    end
                    func_count += n
                end
            end
        end
        p = _stable_sortperm(fv)
        fv, v = fv[p], v[:, p]
        critF = maximum(abs.(fv[1] .- fv[tv2]))
        critX = maximum(abs.(v[:, tv2] .- v[:, 1]))
        iter_count += 1
        iter_total += 1
        simplex_iterations += 1
        no_improvements = abs(best_score - fv[1]) < tolf ? no_improvements + 1 : 0
        best_point, best_score = v[:, 1], fv[1]
        if no_improvements > max_no_improvements
            delta = delta * 1.05
            v, fv, delta, fci = _simplex_init(fcn, best_point, best_score, delta, zero_delta, true)
            fc_total += fci
            no_improvements = 0
            func_count += n
            iter_count += 1
            iter_total += 1
            nib += 1
            simplex_iterations += 1
        end
        if func_count == max_func_calls || iter_count == maxiter || nib == max_nib || convergence || tooslow
            v, fv, delta, fci = _simplex_init(fcn, best_point, best_score, DELTA, zero_delta, true)
            fc_total += fci
            if !(func_count == max_func_calls) && !(iter_count == maxiter) && nib == max_nib
                nib = 0
                if algo_iter == max_algo
                    max_no_improvements = Inf
                    continue
                end
            end
            if algo_iter < max_algo
                delta = delta * 1.05
                v, fv, delta, fci = _simplex_init(fcn, best_point, best_score, delta, zero_delta, true)
                fc_total += fci
                func_count = n
                iter_count = 1
                convergence = false
                no_improvements = 0
                simplex_iterations += 1
                algo_iter += 1
            else
                break
            end
        end
    end
    exitflag = 1
    msg = "The function converged to a solution x."
    func_count >= max_func_calls && (msg = "Maximum number of objective function calls has been exceeded!"; exitflag = 0)
    iter_count >= maxiter && (msg = "Maximum number of iterations has been exceeded!"; exitflag = 0)
    v[:, 1], fv[1], exitflag, iter_total, fc_total, msg
end

# ====================================================================== fminsearch (mode_compute=7)
"""
    fminsearch(fcn, x; maxiter=6000, maxfunevals=1e6, tolx=1e-6, tolf=1e-8) -> (x, fval, exitflag, iterations, fcount)

MATLAB's `fminsearch` (Nelder-Mead of Lagarias et al. 1998: reflection 1, expansion 2, contraction 0.5, shrink 0.5; initial
simplex 5% steps, 0.00025 for zero coordinates) with Dynare's options for mode_compute=7. `fcn(x) -> fval`.
"""
function fminsearch(fcn, x0::AbstractVector; maxiter=6000, maxfunevals=1_000_000, tolx=1e-6, tolf=1e-8)
    n = length(x0)
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    v = zeros(n, n + 1)
    fv = zeros(n + 1)
    x = Float64.(x0)
    v[:, 1] = x
    fv[1] = fcn(x)
    for j in 1:n
        y = copy(x)
        y[j] = y[j] != 0 ? (1 + 0.05) * y[j] : 0.00025
        v[:, j+1] = y
        fv[j+1] = fcn(y)
    end
    p = _stable_sortperm(fv); fv, v = fv[p], v[:, p]
    itercount = 1
    func_evals = n + 1
    converged = false
    while func_evals < maxfunevals && itercount < maxiter
        if maximum(abs.(fv[1] .- fv[2:end])) <= max(tolf, 10 * eps(fv[1])) &&
           maximum(abs.(v[:, 2:end] .- v[:, 1])) <= max(tolx, 10 * eps(maximum(v[:, 1])))
            converged = true
            break
        end
        xbar = vec(sum(v[:, 1:n]; dims=2)) ./ n
        xr = (1 + rho) * xbar - rho * v[:, end]
        fxr = fcn(xr); func_evals += 1
        if fxr < fv[1]
            xe = (1 + rho * chi) * xbar - rho * chi * v[:, end]
            fxe = fcn(xe); func_evals += 1
            fxe < fxr ? (v[:, end] = xe; fv[end] = fxe) : (v[:, end] = xr; fv[end] = fxr)
        elseif fxr < fv[n]
            v[:, end] = xr; fv[end] = fxr
        else
            shrink = false
            if fxr < fv[end]
                xc = (1 + psi * rho) * xbar - psi * rho * v[:, end]
                fxc = fcn(xc); func_evals += 1
                fxc <= fxr ? (v[:, end] = xc; fv[end] = fxc) : (shrink = true)
            else
                xcc = (1 - psi) * xbar + psi * v[:, end]
                fxcc = fcn(xcc); func_evals += 1
                fxcc < fv[end] ? (v[:, end] = xcc; fv[end] = fxcc) : (shrink = true)
            end
            if shrink
                for j in 2:n+1
                    v[:, j] = v[:, 1] + sigma * (v[:, j] - v[:, 1])
                    fv[j] = fcn(v[:, j])
                end
                func_evals += n
            end
        end
        p = _stable_sortperm(fv); fv, v = fv[p], v[:, p]
        itercount += 1
    end
    v[:, 1], fv[1], converged ? 1 : 0, itercount, func_evals
end

# ====================================================================== CMA-ES (mode_compute=9)
# `cmaes` is in src/cmaes_dynare.jl (a transcription of Dynare's matlab/optimization/cmaes.m)
include("cmaes_dynare.jl")
include("sa_dynare.jl")
include("solvopt_dynare.jl")
include("fminunc_octave.jl")
include("lapack_reference.jl")
