# This file is part of JDyn.
#
# `lsqnonlin` of Octave's optim package 1.6.2 (lsqnonlin.m, private/__nonlin_residmin__.m, __lm_svd__.m, __dfdp__.m, cpiv_bard.m; Copyright (C) 1992-1994
# Richard Shrager, Arthur Jutan, Ray Muzic; 2010-2019 Olaf Till; GPL-3.0-or-later), as `mode_compute = 13` of Dynare calls it, after pydyn/lsqnonlin.py;
# modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.

"options of lsqnonlin (optimset names, lower case); tolx and maxfunevals are accepted and not read, as in the package"
const _LSQ_OPTIONS = Set(["findiffrelstep", "findifftype", "typicalx", "tolfun", "maxiter", "display", "jacobian", "tolx", "maxfunevals", "algorithm"])

"""
    lsqnonlin_octave(fun, x0, lb, ub; options=Dict(), jacobian=nothing) -> (p, resid, cvg, (niter, nobjf))

Minimises `sum(fun(p).^2)` within the bounds as the package's `lm_svd_feasible` does. `options`: the `optimset` structure (lower-case names);
`jacobian(p)` returns the Jacobian (used with `jacobian = "on"`).
"""
function lsqnonlin_octave(fun, x0::AbstractVector, lb::AbstractVector, ub::AbstractVector; options=Dict{String,Any}(), jacobian=nothing)
    fail(msg) = throw(EstimationError(msg))
    for k in keys(options)
        k in _LSQ_OPTIONS || fail("lsqnonlin: $k is not an option of the optim package's lsqnonlin")
    end
    string(get(options, "algorithm", "lm_svd_feasible")) in ("lm_svd_feasible", "levenberg-marquardt", "trust-region-reflective") ||
        fail("lsqnonlin: Algorithm=$(options["algorithm"]) (only the package's lm_svd_feasible)")
    oct = octave_exact()
    mul(A, B) = oct ? _sq(A, B) : A * B
    vec_(k, default, n) = (v = get(options, k, default); v isa AbstractArray ? Vector{Float64}(vec(v)) : fill(Float64(v), n))
    p = Vector{Float64}(x0)
    n = length(p)
    lbound, ubound = Vector{Float64}(lb), Vector{Float64}(ub)
    any(lbound .> ubound) && fail("some lower bounds larger than upper bounds")
    kind = lowercase(string(get(options, "findifftype", "forward")))
    kind in ("forward", "central") || fail("unknown value of option 'FinDiffType': $kind")
    rel = vec_("findiffrelstep", kind == "forward" ? sqrt(eps()) : _gpow(eps(), 1 / 3), n)
    typical = vec_("typicalx", 1.0, n)
    all(!=(0), typical) || fail("TypicalX must not be zero.")
    onesided = BitVector(fill(kind == "forward", n))
    stol, niter = Float64(get(options, "tolfun", 1e-6)), Int(get(options, "maxiter", 400))
    stol < 0 && fail("'TolFun' negative")
    use_jac = lowercase(string(get(options, "jacobian", "off"))) == "on" && jacobian !== nothing
    nobjf = Ref(0)
    F(q) = (nobjf[] += 1; Vector{Float64}(fun(copy(q))))
    diffp = kind == "forward" ? rel : rel ./ 2
    lidx, uidx = findall(!=(-Inf), lbound), findall(!=(Inf), ubound)
    E = Matrix{Float64}(I, n, n)
    mc = hcat(E[:, lidx], -E[:, uidx])
    vc = vcat(-lbound[lidx], ubound[uidx])
    ncs = length(vc)
    f = F(p)                                               # f_pin, at the start as given
    fixed = BitVector(lbound .== ubound)
    any(fixed) && @warn "lower and upper bounds identical for some parameters, fixing the respective parameters"
    all(fixed) && fail("no free parameters")
    for (out, bound, what) in ((p .< lbound, lbound, "lower"), (p .> ubound, ubound, "upper"))
        any(out) && (@warn "some initial parameters set to $what bound"; p[out] = bound[out])
    end
    nz = 200 * eps()
    fbest, pbest = f, copy(p)
    m = length(f)
    ss = _sqdot(f, f)
    sbest = ss
    chgprev = fill(Inf, n)
    cvg, eps_last, it = 0, 1.0, 0
    function fd_jacobian(p, f0)
        pts, idxs, del = _fm_dfdp_points(p, diffp, typical, onesided, lbound, ubound, fixed)
        J = zeros(length(f0), n)
        k = 1
        for j in 1:n
            fixed[j] && continue
            if idxs[j]
                J[:, j] = (F(pts[k]) .- f0) ./ del[j]; k += 1
            else
                a = F(pts[k]); b = F(pts[k+1])
                J[:, j] = (a .- b) ./ del[j]; k += 2
            end
        end
        J
    end
    while it < niter
        it += 1
        v_cstr = ncs > 0 ? _sqvt(p, mc) .+ vc : Float64[]
        c_act = BitVector(v_cstr .< nz)
        dcat, dca = zeros(0, n), zeros(n, 0)
        if any(c_act)
            dcat = Matrix(mc[:, c_act]'); dcat[:, fixed] .= 0
            dca = Matrix(dcat')
        end
        pprev = pbest
        prt = use_jac ? Matrix{Float64}(jacobian(copy(p))) : fd_jacobian(p, fbest)
        prt[:, fixed] .= 0
        r = -fbest
        sprev = sbest
        sgoal = (1 - stol) * sprev
        nrm = zeros(n)
        for j in 1:n
            fixed[j] && continue
            s2 = _sqdot(view(prt, :, j), view(prt, :, j))
            nrm[j] = s2 > 0 ? 1 / sqrt(s2) : s2
        end
        prt = prt .* nrm'
        all(isfinite, prt) || fail("svd: cannot take SVD of matrix containing Inf or NaN values")
        U, s, Vt = osvd_econ(prt)
        V = Matrix(Vt')
        g = _sqvt(r, U)
        skipped = false
        local chg, epsL
        for eps_j in (0.1, 1.0, 1e2, 1e4, 1e6)
            epsL = max(eps_last * eps_j, 1e-7)
            ser = 1 ./ sqrt.(s .* s .+ epsL)
            tp1 = _sq(V, g .* ser) .* nrm
            c_inact = .!c_act
            chg = tp1
            if any(c_act)
                mfc1 = mul((nrm .* V) .* (ser .* ser)', Vt) .* nrm'
                tp2 = mul(mfc1, dca)
                lb_, bidx, _, _ = _cpiv_bard(_sq(dcat, tp1), mul(dcat, tp2), falses(count(c_act)))
                any(bidx) && (chg = tp1 .+ _sq(tp2[:, bidx], lb_))
            end
            step = 1.0
            mcit, vci = Matrix(mc[:, c_inact]'), vc[c_inact]
            if !isempty(vci)
                h = _sq(mcit, chg)
                ix = h .< 0
                any(ix) && (step = min(1.0, minimum(-(vci[ix] .+ _sq(mcit[ix, :], pprev)) ./ h[ix])))
            end
            chg = step .* chg
            any(x -> abs(x) > 0, chg) || (skipped = true; break)          # 0.1*aprec with fract_prec = 0
            p = chg .+ pprev
            lo, hi = p .< lbound, p .> ubound
            p[lo] = lbound[lo]; p[hi] = ubound[hi]
            chg[lo] = p[lo] .- pprev[lo]; chg[hi] = p[hi] .- pprev[hi]
            f = F(p)
            length(f) == m || fail("operator .*: nonconformant arguments (op1 is $(m)x1, op2 is $(length(f))x1)")
            ss = _sqdot(f, f)
            ss < sbest && ((pbest, fbest, sbest) = (copy(p), f, ss))
            ss < sgoal && break
        end
        eps_last = epsL
        skipped && (cvg = 2; break)
        (ss < eps() || ss >= sgoal) && (cvg = 3; break)
        all(==(0), chg) && all(==(0), chgprev) && (cvg = 2; break)
        chgprev = chg
    end
    pbest, fbest, cvg, (niter=it, nobjf=nobjf[])
end

"The `optimset` structure of dynare_minimize_objective.m, `case 13`, under Octave, with the user's `optim` pairs."
function dynare_lsqnonlin_options(optim::AbstractDict; silent::Bool=false, analytic::Bool=false)
    o = Dict{String,Any}("display" => "iter", "maxfunevals" => 5000, "maxiter" => 5000, "tolfun" => 1e-6, "tolx" => 1e-6)
    for (k, v) in optim
        key = lowercase(String(k))
        key in _LSQ_OPTIONS || throw(EstimationError("optim: '$k' is not an option of Octave's lsqnonlin (mode_compute=13)"))
        o[key] = v
    end
    silent && (o["display"] = "off")
    analytic && (o["jacobian"] = "on")
    o
end
