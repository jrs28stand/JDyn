# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Heterogeneous agents: matlab/+heterogeneity/compute_steady_state.m and mex/sources/heterogeneity/{compute_steady_state_tensor,
# utils/{time_iteration_tensor,aggregate_residuals_tensor,calibration,broyden_solver,fischer_burmeister}}.f08 of Dynare 7.2 (Copyright
# (C) 2025-2026 Dynare Team, author Normann Rion) with mex/sources/block_trust_region/trust_region.f08, GPL-3.0-or-later, ported from
# pydyn/heterogeneity/steady.py and pydyn/_ckernels/hank.c, modified in 2026. Policies by time iteration (a trust-region solver at every
# grid point, bounds in the Fischer-Burmeister form), the distribution by forward iteration, free parameters by Broyden's method.

_hsp(fmt::String, args...) = BUILTINS["sprintf"](nothing, Any[fmt, args...], 1)::String

"The Fortran format ESw.d."
function _het_es(v::Float64, w::Int, d::Int)
    isnan(v) && return lpad("NaN", w)
    isinf(v) && return lpad(v > 0 ? (w >= 8 ? "Infinity" : "Inf") : (w >= 9 ? "-Infinity" : "-Inf"), w)
    s = Printf.format(Printf.Format("%.$(d)E"), v)
    m, e = split(s, 'E')
    k = parse(Int, e)
    lpad(m * (abs(k) < 100 ? "E" : "") * (k < 0 ? "-" : "+") * lpad(string(abs(k)), abs(k) < 100 ? 2 : 3, '0'), w)
end

# ------------------------------------------------------------------------------------------------ the agents' problem
"A tape and where its outputs go."
struct HetOut
    ins::Vector{HetIns}
    reg::Vector{Int32}
    pos::Vector{Int}
end

"The agents' problem for given parameters and aggregates, with the work space of the solver (hank.c's `hk_model`)."
mutable struct HetHouse
    nh::Int
    no::Int
    ns::Int
    nx::Int
    Ne::Int
    Na::Int
    maxiter::Int
    tolx::Float64
    tolf::Float64
    factor::Float64
    state::Vector{Int}
    mult::Vector{Int}
    btype::Vector{Int}
    dims::Vector{Int}
    lb::Vector{Float64}
    ub::Vector{Float64}
    grids::Vector{Float64}
    sm::Matrix{Float64}
    mu::Matrix{Float64}
    ryh::Int                                    # registers before yh (3nh) and xh (nx)
    rxh::Int
    fixed::Vector{HetIns}                       # the same at every point
    aux::Vector{HetOut}
    resid::HetOut
    jac::HetOut
    r::Vector{Float64}
    exact::Bool
    # work
    W::Matrix{Float64}
    dpol::Matrix{Float64}
    res::Vector{Float64}
    A::Matrix{Float64}
    B::Matrix{Float64}
    x::Vector{Float64}
    xfull::Vector{Float64}
    fvec::Vector{Float64}
    f2::Vector{Float64}
    x2::Vector{Float64}
    x0::Vector{Float64}
    p::Vector{Float64}
    jcn::Vector{Float64}
    dg::Vector{Float64}
    gn::Vector{Float64}
    s::Vector{Float64}
    t::Vector{Float64}
    J::Matrix{Float64}
    R::Matrix{Float64}
    ipiv::Vector{Int32}
    stride::Vector{Int}
    ind::Vector{Int}
    w::Vector{Float64}
    invh::Vector{Float64}
    db::Vector{Float64}
    dz::Vector{Int}
    up::Vector{Bool}
    j::Int                                      # the point (0-based) and its shock
    e::Int
end

function HetHouse(H::HetContext, A::HetArrays, lb, ub, o)
    nh, no, ns = H.nh, H.n_orig, length(H.states)
    b = H.eqs.het
    lbo, ubo = lb[1:no], ub[1:no]
    btype = Int[isfinite(lbo[i]) ? (isfinite(ubo[i]) ? 3 : 1) : (isfinite(ubo[i]) ? 2 : 0) for i in 1:no]
    yh, xh = b.first["yh"], b.first["xh"]
    varying = BitSet(yh+1:yh+3nh)
    union!(varying, xh+1:xh+b.sizes["xh"])
    fixed = HetIns[q for q in b.ins if isdisjoint(b.deps[q.t], varying)]     # the same at every point
    done = BitSet(Int(q.t) for q in fixed)
    mult = Set(nh .+ H.mult)
    aux = HetOut[]
    for out in (H.set_auxiliary ? H.eqs.het_aux : Dict{Int,Int32}[])        # Dynare sets the multipliers to zero afterwards
        keys_ = sort!(Int[i for i in keys(out) if !(i in mult)])
        regs = Int32[out[i] for i in keys_]
        push!(aux, HetOut(_het_tape(b, regs, done), regs, keys_))
    end
    # what the first level computes from the choices of the point holds when the residuals are evaluated
    late = BitSet(yh+2nh+1:yh+3nh)
    union!(late, xh+1:xh+H.nx)
    for a in aux
        union!(late, yh .+ a.pos)
    end
    known = copy(done)
    isempty(aux) || union!(known, Int(q.t) for q in aux[1].ins if isdisjoint(b.deps[q.t], late))
    regs = Int32[H.eqs.het_resid[H.eq[i]] for i in 1:no]
    resid = HetOut(_het_tape(b, regs, known), regs, collect(1:no))
    union!(known, Int(q.t) for q in resid.ins)
    inv = zeros(Int, nh)
    for k in 1:nh
        inv[H.eq[k]] = k
    end
    jregs, jpos = Int32[], Int[]
    for (k, (i, j)) in enumerate(zip(H.g1_row, H.g1_col))
        i, j = inv[i] - 1, j - 1 - nh
        if i < no && (0 <= j < no || nh <= j < 2nh)
            push!(jregs, H.eqs.het_g1[k])
            push!(jpos, i + nh * j)
        end
    end
    jac = HetOut(_het_tape(b, jregs, known), jregs, jpos)
    exact = octave_exact()
    N = A.Nsp
    HetHouse(nh, no, ns, H.nx, A.Ne, N ÷ A.Ne, Int(o.solver_max_iter), o.solver_tolx, o.solver_tolf, o.solver_factor, H.state_var, H.mult,
             btype, A.pol_dims, lbo, ubo, reduce(vcat, A.pgrid; init=Float64[]), A.sm, A.Mu, yh, xh, fixed, aux, resid, jac, Float64[], exact,
             zeros(N, nh), zeros(nh, ns), zeros(nh), zeros(nh, nh), zeros(nh, nh), zeros(no), zeros(nh), zeros(no), zeros(no), zeros(no),
             zeros(no), zeros(no), zeros(no), zeros(no), zeros(no), zeros(no), zeros(no), zeros(no, no), zeros(no, no), zeros(Int32, no),
             zeros(Int, ns), zeros(Int, ns), zeros(ns), zeros(ns), zeros(ns), zeros(Int, ns), fill(false, ns), 0, 0)
end

"The register file for these aggregates and parameters (the MEX file hands M_.params to paramsh and y to steady_state)."
function _het_prepare!(P::HetHouse, H::HetContext, x::Vector{Float64}, y::Vector{Float64}, params::Vector{Float64})
    P.r = _het_registers(H.eqs.het, "y" => y, "x" => x, "params" => params, "steady_state" => y, "paramsh" => params)
    _het_run!(P.r, P.fixed)
    nothing
end

# norm2 as gfortran 13 compiles it
@inline function _het_norm2_step(scale::Float64, r::Float64, v0::Float64)
    a = abs(v0)
    if a > scale
        v = scale / a
        return a, v * v * r + 1.0
    end
    v = a / scale
    scale, v * v + r
end
function _het_norm2(x::Vector{Float64})
    scale, r = 1.0, 0.0
    @inbounds for i in eachindex(x)
        x[i] != 0.0 && ((scale, r) = _het_norm2_step(scale, r, x[i]))
    end
    sqrt(r) * scale
end
function _het_norm2s(d::Vector{Float64}, x::Vector{Float64})
    scale, r = 1.0, 0.0
    @inbounds for i in eachindex(x)
        v = d[i] * x[i]
        v != 0.0 && ((scale, r) = _het_norm2_step(scale, r, v))
    end
    sqrt(r) * scale
end

# time_iteration_tensor.f08, set_het_input: the variables of the point and the expectation of the policies at the state the choice leads to
function _het_set_input!(P::HetHouse, x::Vector{Float64})
    nh, ns, nx, r, ryh = P.nh, P.ns, P.nx, P.r, P.ryh
    N = P.Ne * P.Na
    j = P.j + 1
    @inbounds begin
        for i in 1:3nh
            r[ryh+i] = 0.0
        end
        for k in 1:ns
            r[ryh+P.state[k]] = P.sm[nx+k, j]
        end
        for i in 1:P.no
            r[ryh+nh+i] = x[i]
        end
        if !isempty(P.aux)                      # the shocks of the point come after this call, as in Dynare
            a = P.aux[1]
            _het_run!(r, a.ins)
            for i in eachindex(a.reg)
                r[ryh+a.pos[i]] = r[a.reg[i]]
            end
        end
        for m in P.mult
            r[ryh+nh+m] = 0.0
        end
        for i in 1:nx
            r[P.rxh+i] = P.sm[i, j]
        end
        o, l, z, b = 0, 0, 0, 1.0
        for k in 1:ns
            n = P.dims[k]
            ind, w = _het_bracket1(P.grids, o, n, x[P.state[k]])
            P.ind[k], P.w[k] = ind, w
            P.invh[k] = 1.0 / (P.grids[o+ind+2] - P.grids[o+ind+1])
            o += n
            P.stride[k] = k == 1 ? P.Ne : P.stride[k-1] * P.dims[k-1]
            l += P.stride[k] * ind
            w == 0.0 ? (z += 1) : (b = b * w)
        end
        l += P.e
        nxt, D, W = ryh + 2nh, P.dpol, P.W
        for k in 1:ns
            P.db[k] = -P.invh[k] * b
            P.w[k] != 0.0 && (P.db[k] = P.db[k] / P.w[k])
            P.dz[k] = z - (P.w[k] == 0.0)
            P.up[k] = false
        end
        if z == 0
            for i in 1:nh
                r[nxt+i] = r[nxt+i] + b * W[l+1, i]
            end
        end
        fill!(D, 0.0)
        for k in 1:ns
            P.dz[k] == 0 || continue
            for i in 1:nh
                D[i, k] = D[i, k] + P.db[k] * W[l+1, i]
            end
        end
        for t in 1:(1<<ns)-1
            f = _het_flip(t)
            P.db[f] = -P.db[f]
            l += P.up[f] ? -P.stride[f] : P.stride[f]
            P.up[f] = !P.up[f]
            wf = P.w[f]
            if wf == 1.0 || wf == 0.0
                s = (wf == 1.0) == P.up[f] ? 1 : -1
                z += s
                for k in 1:ns
                    k != f && (P.dz[k] += s)
                end
            else
                q = P.up[f] ? (1.0 - wf) / wf : wf / (1.0 - wf)
                b = b * q
                for k in 1:ns
                    k != f && (P.db[k] = P.db[k] * q)
                end
            end
            if z == 0
                for i in 1:nh
                    r[nxt+i] = r[nxt+i] + b * W[l+1, i]
                end
            end
            for k in 1:ns
                P.dz[k] == 0 || continue
                for i in 1:nh
                    D[i, k] = D[i, k] + P.db[k] * W[l+1, i]
                end
            end
        end
    end
    nothing
end

# fischer_burmeister.f08
const _HET_FB_EPS = 1.0e-14
@inline _het_fb(a, b) = a + b - sqrt(a * a + b * b + _HET_FB_EPS)
@inline function _het_fb_d(a, b)
    r = sqrt(a * a + b * b + _HET_FB_EPS)
    1.0 - a / r, 1.0 - b / r
end

"The residuals of the point at x, with the bounds in the Fischer-Burmeister form."
function _het_residual!(P::HetHouse, x::Vector{Float64}, f::Vector{Float64})
    _het_set_input!(P, x)
    r = P.r
    _het_run!(r, P.resid.ins)
    @inbounds for i in 1:P.no
        v = r[P.resid.reg[i]]
        P.res[i] = v
        bt = P.btype[i]
        f[i] = bt == 0 ? -v : bt == 1 ? _het_fb(x[i] - P.lb[i], v) : bt == 2 ? _het_fb(P.ub[i] - x[i], -v) :
               _het_fb(x[i] - P.lb[i], _het_fb(P.ub[i] - x[i], -v))
    end
    nothing
end

"Their derivatives; `_het_residual!` has run at the same x."
function _het_jacobian!(P::HetHouse, x::Vector{Float64}, J::Matrix{Float64})
    nh, n, A, B, r = P.nh, P.no, P.A, P.B, P.r
    fill!(A, 0.0)
    fill!(B, 0.0)
    _het_run!(r, P.jac.ins)
    @inbounds for i in eachindex(P.jac.reg)
        v = r[P.jac.reg[i]]
        v == 0.0 && continue                                # sparse() keeps no zeros
        p = P.jac.pos[i]
        p < nh * nh ? (A[p+1] = v) : (B[p-nh*nh+1] = v)
    end
    @inbounds for k in 1:P.ns
        c = P.state[k]
        for j in 1:nh
            t = P.dpol[j, k]
            for i in 1:nh
                A[i, c] += t * B[i, j]
            end
        end
    end
    @inbounds for i in 1:n
        v = P.res[i]
        bt = P.btype[i]
        if bt == 0
            for j in 1:n
                J[i, j] = -A[i, j]
            end
        elseif bt == 1
            da, db = _het_fb_d(x[i] - P.lb[i], v)
            for j in 1:n
                J[i, j] = i == j ? da + db * A[i, j] : db * A[i, j]
            end
        elseif bt == 2
            da, db = _het_fb_d(P.ub[i] - x[i], -v)
            for j in 1:n
                J[i, j] = i == j ? da * -1.0 + db * -A[i, j] : db * -A[i, j]
            end
        else
            u = P.ub[i] - x[i]
            da, db = _het_fb_d(u, -v)
            oa, ob = _het_fb_d(x[i] - P.lb[i], _het_fb(u, -v))
            for j in 1:n
                t = i == j ? da * -1.0 + db * -A[i, j] : db * -A[i, j]
                J[i, j] = i == j ? oa + ob * t : ob * t
            end
        end
    end
    nothing
end

"LU with partial pivoting and the two substitutions; true where a pivot is exactly zero."
function _het_lu_solve!(A::Matrix{Float64}, b::Vector{Float64})
    n = length(b)
    @inbounds for k in 1:n
        p, m = k, abs(A[k, k])
        for i in k+1:n
            abs(A[i, k]) > m && ((m, p) = (abs(A[i, k]), i))
        end
        m == 0.0 && return true
        if p != k
            for j in 1:n
                A[k, j], A[p, j] = A[p, j], A[k, j]
            end
            b[k], b[p] = b[p], b[k]
        end
        q = 1.0 / A[k, k]
        for i in k+1:n
            A[i, k] *= q
        end
        for j in k+1:n
            t = A[k, j]
            if t != 0.0
                for i in k+1:n
                    A[i, j] -= t * A[i, k]
                end
            end
        end
        for i in k+1:n
            b[i] -= b[k] * A[i, k]
        end
    end
    @inbounds for k in n:-1:1
        b[k] /= A[k, k]
        for i in 1:k-1
            b[i] -= b[k] * A[i, k]
        end
    end
    false
end

"Reference dgesv: the solution in `b`; false for a singular matrix."
function _het_dgesv!(A::Matrix{Float64}, b::Vector{Float64}, ipiv::Vector{Int32})
    n = Int32(length(b))
    info = Ref{Int32}(0)
    ccall(_rsym(:dgesv_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Int32}), n, 1, A, n, ipiv, b, n, info)
    info[] == 0
end

"Newton's step into P.gn: the reference dgesv in Octave mode; the least-squares solution (dgelsd) for a singular matrix."
function _het_newton!(P::HetHouse)
    copyto!(P.gn, P.fvec)
    copyto!(P.R, P.J)
    ok = P.exact ? _het_dgesv!(P.R, P.gn, P.ipiv) : !_het_lu_solve!(P.R, P.gn)
    ok || _het_min_norm!(P)
    nothing
end

@noinline function _het_min_norm!(P::HetHouse)
    if P.exact
        copyto!(P.gn, vec(_rlssolve(P.J, reshape(copy(P.fvec), :, 1))))
    else
        x, _ = LinearAlgebra.LAPACK.gelsd!(copy(P.J), copy(P.fvec), -1.0)
        copyto!(P.gn, view(x, 1:P.no))
    end
    nothing
end

"Residuals (unless known) and derivatives at x; the norm of the residuals and the norms of the columns."
function _het_norms!(P::HetHouse, x::Vector{Float64}, have::Bool)
    have || _het_residual!(P, x, P.fvec)
    _het_jacobian!(P, x, P.J)
    @inbounds for i in 1:P.no
        scale, r = 1.0, 0.0
        for k in 1:P.no
            v = P.J[k, i]
            v != 0.0 && ((scale, r) = _het_norm2_step(scale, r, v))
        end
        P.jcn[i] = sqrt(r) * scale
    end
    _het_norm2(P.fvec)
end

_het_anynan(P::HetHouse) = any(isnan, P.fvec) || any(isnan, P.J)

"""
trust_region.f08: trust_region_solve with its dogleg, from `P.x`. Returns the exit code of the Fortran code (1 solved, -1 solved at the
start, 0 ill-behaved, 2 too many iterations, 3 trust region too small, 4 no progress, 5 tolerance too small).
"""
function _het_trust_region!(P::HetHouse)
    n = P.no
    x, fvec, J, dg, gn, p, x2, f2, s, t, jcn = P.x, P.fvec, P.J, P.dg, P.gn, P.p, P.x2, P.f2, P.s, P.t, P.jcn
    delta, xnorm, ncsucc, ncslow, info, niter = 0.0, 0.0, 0, 0, 0, 1
    fn = _het_norms!(P, x, false)
    fresh = true
    _het_anynan(P) && return 0
    _het_norm2(fvec) < P.tolf && return -1
    while info == 0
        @inbounds if niter == 1
            for i in 1:n
                dg[i] = jcn[i] != 0.0 ? jcn[i] : 1.0
            end
        else
            for i in 1:n
                v = 0.1 * dg[i]
                dg[i] = v > jcn[i] ? v : jcn[i]
            end
        end
        xnorm = _het_norm2s(dg, x)
        if niter == 1
            delta = xnorm > 0 ? xnorm : 1.0
            delta = delta * P.factor
        end
        # dogleg
        fresh && _het_newton!(P)
        fresh = false
        xn = _het_norm2s(dg, gn)
        if xn <= delta
            copyto!(p, gn)
        else
            local alpha::Float64, snm::Float64
            @inbounds for j in 1:n
                c = 0.0
                for i in 1:n
                    c += J[i, j] * fvec[i]
                end
                s[j] = c / dg[j]
            end
            sn = _het_norm2(s)
            if sn > 0
                @inbounds for i in 1:n
                    s[i] = s[i] / sn / dg[i]
                end
                fill!(t, 0.0)
                @inbounds for j in 1:n, i in 1:n
                    t[i] += s[j] * J[i, j]
                end
                tn = _het_norm2(t)
                snm = sn / (tn * tn)
                if snm < delta
                    bn = _het_norm2(fvec)
                    dxn, snmd = delta / xn, snm / delta
                    tmp = bn / sn * (bn / xn) * snmd
                    alpha = dxn * (1 - snmd * snmd) /
                            (tmp - dxn * (snmd * snmd) + sqrt((tmp - dxn) * (tmp - dxn) + (1 - dxn * dxn) * (1 - snmd * snmd)))
                else
                    alpha = 0.0
                end
            else
                alpha, snm = delta / xn, 0.0
            end
            c = (1 - alpha) * (snm < delta ? snm : delta)
            @inbounds for i in 1:n
                p[i] = alpha * gn[i] + c * s[i]
            end
        end
        @inbounds for i in 1:n
            p[i] = -p[i]
        end
        pnorm = _het_norm2s(dg, p)
        @inbounds for i in 1:n
            x2[i] = x[i] + p[i]
        end
        _het_residual!(P, x2, f2)
        fn2 = _het_norm2(f2)
        if fn2 < P.tolf
            copyto!(x, x2)
            return 1
        end
        actred = -1.0
        if fn2 < fn
            q = fn2 / fn
            actred = 1 - q * q
        end
        w = P.t
        copyto!(w, fvec)
        @inbounds for j in 1:n, i in 1:n
            w[i] += p[j] * J[i, j]
        end
        tt = _het_norm2(w)
        prered = 0.0
        if tt < fn
            q = tt / fn
            prered = 1 - q * q
        end
        ratio = prered > 0 ? actred / prered : 0.0
        niter == 1 && pnorm < delta && (delta = pnorm)
        if ratio < 0.1
            delta = delta / 2
            ncsucc = 0
        else
            ncsucc += 1
            if abs(1 - ratio) <= 0.1
                delta = 2 * pnorm
            elseif ratio >= 0.5 || ncsucc > 1
                delta = delta > 2 * pnorm ? delta : 2 * pnorm
            end
        end
        if ratio >= 1e-4
            copyto!(P.x0, x)
            copyto!(x, x2)
            copyto!(fvec, f2)                                # the residual at x is known: only the derivatives are new
            fn = _het_norms!(P, x, true)
            fresh = true
            if _het_anynan(P)
                copyto!(x, P.x0)
                fn = _het_norms!(P, x, false)
                delta = delta / 2
                ncslow += 1
                niter += 1
                continue
            end
            xnorm = _het_norm2s(dg, x)
        end
        ncslow += 1
        actred >= 0.001 && (ncslow = 0)
        niter += 1
        if niter == P.maxiter
            info = 2
            continue
        end
        if delta <= P.tolx * xnorm
            info = 3
            continue
        end
        if P.tolx > 0 && (0.1 * delta > pnorm ? 0.1 * delta : pnorm) <= 10 * 2.220446049250313e-16 * xnorm
            info = 5
            continue
        end
        ncslow == 15 && (info = 4)
    end
    info
end

"""
time_iteration_tensor.f08, solve_household_all_points: one step of the time iteration, `old` (nh x N_sp) -> `new`. Stops at the first
point whose solver fails if `stop` is set: its number (0: all done) and the exit code.
"""
function _het_sweep!(P::HetHouse, old::Matrix{Float64}, new_::Matrix{Float64}, stop::Bool)
    nh, Ne, W = P.nh, P.Ne, P.W
    N = Ne * P.Na
    mu = P.mu
    @inbounds for i in 1:nh, a in 0:P.Na-1, e in 1:Ne
        v = 0.0
        for l in 1:Ne
            v += old[i, l+Ne*a] * mu[e, l]
        end
        W[e+Ne*a, i] = v
    end
    r, ryh, x = P.r, P.ryh, P.x
    code = 0
    @inbounds for j in 1:N
        P.j = j - 1
        P.e = (j - 1) % Ne
        for i in 1:P.no
            x[i] = old[i, j]
        end
        info = _het_trust_region!(P)
        if info != 1 && info != -1
            code = info
            if stop
                for i in 1:P.no
                    new_[i, j] = x[i]
                end
                return j, code
            end
        end
        r = P.r
        for i in 1:P.no
            r[ryh+nh+i] = x[i]
        end
        for a in P.aux
            _het_run!(r, a.ins)
            for i in eachindex(a.reg)
                r[ryh+a.pos[i]] = r[a.reg[i]]
            end
        end
        for i in 1:nh
            new_[i, j] = r[ryh+nh+i]
        end
        for m in P.mult
            new_[m, j] = 0.0
        end
    end
    0, code
end

# ------------------------------------------------------------------------------------------------ the solver
const _HET_REASONS = Dict(0 => "Nonlinear system ill-behaved at the initial guess", 2 => "Maximum number of iterations reached",
    3 => "Spurious convergence (trust region radius too small)", 4 => "Iteration not making good progress",
    5 => "Tolerance too small, no further improvement possible")

"What an iteration ended with."
mutable struct HetIter
    converged::Bool
    iterations::Int
    residual_norm::Float64
end

"compute_steady_state_tensor: the state that persists between the evaluations of the calibration."
mutable struct HetSolver{O}
    H::HetContext
    A::HetArrays
    opt::O
    out::Any
    target::Vector{Int}
    free::Vector{Int}
    params::Vector{Float64}
    y::Vector{Float64}
    house::HetHouse
    old::Matrix{Float64}
    ti::HetIter
    dist::HetIter
    hist::Vector{Float64}
    Ix::Vector{Float64}
    residuals::Vector{Float64}
    on_idx::Vector{Int32}
    on_beta::Vector{Float64}
    p::Vector{Float64}
    policies::Matrix{Float64}
    ended::Bool
end

_het_say(S::HetSolver, level, text) = (S.out !== nothing && level != 0 && S.out(rstrip(text) * "\n"); nothing)

function HetSolver(H::HetContext, A::HetArrays, lb, ub, opt, target, free, out)
    house = HetHouse(H, A, lb, ub, opt.time_iteration)
    old = copy(A.x_bar)
    old[H.mult, :] .= 0.0
    idx, beta = _het_corners(A.on_ind, A.on_w, A.pol_dims)
    p, ok = _het_stationary(A.Mu, opt.forward.tol, Int(opt.forward.max_iter))
    ok || merr("compute_steady_state_tensor: Stationary distribution of heterogeneous shocks: convergence failed!")
    HetSolver(H, A, opt, out, target, free, copy(H.params), copy(A.y), house, old, HetIter(false, 0, 0.0), HetIter(false, 0, 0.0), Float64[],
              zeros(H.nh), Float64[], idx, beta, p, zeros(0, 0), false)
end

"solve_time_iteration_tensor"
function _het_time_iteration!(S::HetSolver)
    H, o, ti = S.H, S.opt.time_iteration, S.ti
    v = Int(o.verbosity) == 2
    lr, tol, early = o.learning_rate, o.tol, Int(o.early_stopping)
    _het_prepare!(S.house, H, S.A.x, S.y, S.params)
    _het_say(S, v, "  === Time Iteration ===")
    prev, rises, diff = floatmax(), 0, 0.0
    old = S.old
    new_ = similar(old)
    ended, ran = false, false
    for it in 1:Int(o.max_iter)
        at, code = _het_sweep!(S.house, old, new_, o.solver_stop_on_error)
        ran = true
        if at != 0
            _het_point(S, new_, old, at, code)
            merr("compute_steady_state_tensor: Time iteration failed: Household solver did not converge")
        end
        diff = NaN
        @inbounds for k in eachindex(old)
            d = abs(new_[k] - old[k])
            (d > diff || (isnan(diff) && !isnan(d))) && (diff = d)
        end
        _het_say(S, v, "  Iter $(lpad(it, 4)): ||Δpolicy|| = $(_het_es(diff, 12, 4)), tol = $(_het_es(tol, 12, 4))")
        rises = diff > prev ? rises + 1 : 0
        prev = diff
        if early > 0 && rises >= early
            _het_say(S, v, "  Early stopping: $(lpad(rises, 3)) consecutive increases in ||Δpolicy||")
            ti.converged, ti.iterations, ti.residual_norm = false, it, diff
            old, new_, ended = new_, old, true
            break
        end
        if diff < tol
            _het_say(S, v, "  Converged in $(lpad(it, 4)) iterations")
            ti.converged, ti.iterations, ti.residual_norm = true, it, diff
            old, new_, ended = new_, old, true
            break
        end
        @inbounds for k in eachindex(old)
            old[k] = lr * new_[k] + (1.0 - lr) * old[k]
        end
    end
    if !ti.converged
        _het_say(S, v, "    Warning: Time iteration did not converge")
        if ti.iterations == 0
            ti.iterations, ti.residual_norm = Int(o.max_iter), diff
            ran && (old = new_)
        end
    end
    S.ended = ended && ti.converged
    old = copy(old)
    h = S.house
    @inbounds for i in 1:H.n_orig                                  # a binding bound holds exactly
        if h.btype[i] == 1 || h.btype[i] == 3
            for j in axes(old, 2)
                old[i, j] - h.lb[i] < sqrt(1e-14) && (old[i, j] = h.lb[i])
            end
        end
        if h.btype[i] == 2 || h.btype[i] == 3
            for j in axes(old, 2)
                h.ub[i] - old[i, j] < sqrt(1e-14) && (old[i, j] = h.ub[i])
            end
        end
    end
    S.old = old
    nothing
end

"What Dynare prints about the point where solver_stop_on_error stops."
function _het_point(S::HetSolver, x, old, j, code)
    H, A = S.H, S.A
    say = S.out === nothing ? (t -> nothing) : S.out
    sm, no, h = A.sm, H.n_orig, S.house
    es(v) = _het_es(Float64(v), 15, 6)
    t = String["    Trust region failed at grid point (j_e=$((j - 1) % A.Ne + 1), j_a=$((j - 1) ÷ A.Ne + 1))",
               "    Reason: $(get(_HET_REASONS, code, ""))", "    Initial guess (x_orig):"]
    append!(t, ["      x($i) = $(es(x[i, j]))" for i in 1:no])
    push!(t, "    Grid point states:")
    append!(t, ["      state($i) = $(es(sm[H.nx+i, j]))" for i in eachindex(H.states)])
    push!(t, "    Shocks:")
    append!(t, ["      shock($i) = $(es(sm[i, j]))" for i in 1:H.nx])
    push!(t, "    Bounds:")
    append!(t, ["      var $i: [$(_het_es(h.lb[i], 12, 4)), $(_het_es(h.ub[i], 12, 4))], type=$(h.btype[i])" for i in 1:no])
    push!(t, "    Evaluating residuals at failed point...", "    Full residuals (before extraction):")
    Ne, nh = A.Ne, H.nh
    yh = zeros(3nh, 1)
    yh[H.state_var, 1] = sm[H.nx+1:end, j]
    yh[nh+1:nh+no, 1] = x[1:no, j]
    xh = sm[1:H.nx, j:j]
    aux = H.set_auxiliary && !isempty(H.eqs.het_aux) ? H.eqs.het_aux[1] : Dict{Int,Int32}()
    for i in sort!(collect(keys(aux)))
        yh[i, 1] = _het_points(H, Int32[aux[i]], S.y, A.x, yh, xh; params=S.params, steady=S.y)[1]
    end
    yh[nh .+ H.mult, 1] .= 0.0
    ns = length(H.states)
    ind, w = zeros(Int32, 1, ns), zeros(1, ns)
    for (k, g) in enumerate(A.pgrid)
        ind[1, k], w[1, k] = _het_bracket1(g, 0, length(g), x[H.state_var[k], j])
    end
    idx, beta = _het_corners(ind, w, A.pol_dims)
    Na = size(old, 2) ÷ Ne
    e = (j - 1) % Ne + 1
    for (i, b) in zip(idx, beta)
        i >= 0 || continue
        for v in 1:nh
            acc = 0.0
            for l in 1:Ne
                acc += old[v, l+Ne*Int(i)] * A.Mu[e, l]
            end
            yh[2nh+v, 1] += b * acc
        end
    end
    R = H.eqs.het_resid
    res = _het_points(H, Int32[R[i] for i in sort!(collect(keys(R)))], S.y, A.x, yh, xh; params=S.params, steady=S.y)
    append!(t, ["      resid($i) = $(es(res[i, 1]))" for i in 1:size(res, 1)])
    say(join(t, "\n") * "\n")
    nothing
end

"solve_distribution_tensor: false where the distribution did not converge."
function _het_distribution!(S::HetSolver)
    H, A, o = S.H, S.A, S.opt.forward
    nh, Ne, N = H.nh, A.Ne, A.Nom
    verb = Int(o.verbosity)
    V = reshape(S.old, nh * Ne, :)
    pol = Matrix{Float64}(undef, nh * Ne, N ÷ Ne)
    _het_interpolate!(pol, S.on_idx, S.on_beta, V)
    S.policies = reshape(pol, nh, N)
    ns = length(H.states)
    ind, w = zeros(Int32, N, ns), zeros(N, ns)
    for k in 1:ns
        ind[:, k], w[:, k] = _het_bracket(A.dgrid[k], S.policies[H.state_var[k], :])
    end
    idx, beta = _het_corners(ind, w, A.d_dims)
    ratio = _het_ratios(w)
    Na, every, most, tol = N ÷ Ne, Int(o.check_every), Int(o.max_iter), o.tol
    every < 1 && merr("forward_check_every must be positive")
    d = repeat(S.p ./ Na; outer=Na)
    _het_say(S, verb == 2, "  === Forward Iteration ===")
    it, ok, diff = 0, false, 0.0
    mut = permutedims(A.Mu)
    acc, nx, inc = zeros(N), zeros(N), zeros(N)
    while it < most && !ok
        k = min(every - it % every, most - it)
        diff = _het_forward!(d, idx, ratio, mut, k, acc, nx, inc)
        it += k
        _het_say(S, verb == 2, "  Forward iter $(lpad(it, 6)): ||ΔD|| = $(_het_es(diff, 10, 3)), tol = $(_het_es(tol, 10, 3))")
        ok = diff < tol
    end
    if ok
        _het_say(S, verb == 2, "  Distribution converged in $it iterations (norm: $(_het_es(diff, 10, 3)))")
    else
        _het_say(S, verb >= 1, "    WARNING: Distribution did not converge after $most iterations (norm: $(_het_es(diff, 10, 3)))")
    end
    S.dist.converged, S.dist.iterations, S.dist.residual_norm, S.hist = ok, ok ? it : most, diff, d
    ok
end

_het_maxabs(v) = (m = NaN; for x in v; a = abs(x); (a > m || (isnan(m) && !isnan(a))) && (m = a); end; m)

"agg_resid_tensor: false where the distribution did not converge."
function _het_evaluate!(S::HetSolver)
    H, A, verb = S.H, S.A, Int(S.opt.calibration.verbosity) == 2
    _het_time_iteration!(S)
    ok = _het_distribution!(S)
    _het_say(S, verb, "  === Aggregate variables and residuals ===")
    S.Ix = _het_gemv(S.policies, S.hist)
    yagg = Float64[]
    if H.n_Ix > 0
        yagg = S.Ix[Int[a[3] for a in H.aggregates]]
        S.y[H.n_agg .+ Int[e for (t, e) in H.aux_vars if t == 14]] = yagg
    end
    if H.n_agg > 0
        b = H.eqs.agg
        regs = Int32[H.eqs.agg_resid[i] for i in sort!(collect(keys(H.eqs.agg_resid)))]
        r = _het_registers(b, "y" => S.y, "x" => A.x, "params" => S.params, "steady_state" => S.y, "yagg" => yagg)
        _het_run!(r, _het_tape(b, regs))
        S.residuals = r[regs]
    end
    if verb
        _het_say(S, 1, "  Aggregate residuals:")
        for i in 1:H.n_agg_orig
            _het_say(S, 1, "    $(get(H.tags, i, string(i))): $(_het_es(S.residuals[i], 15, 6))")
        end
        most = H.n_agg > 0 ? _het_maxabs(S.residuals) : -floatmax()
        _het_say(S, 1, "  Max norm: $(_het_es(most, 15, 6)), tol = $(_het_es(S.opt.calibration.tolf, 15, 6))")
        isempty(S.free) || _het_say(S, 1, "  Calibration iteration complete")
    end
    ok
end

"calibration.f08"
function _het_calibrate!(S::HetSolver, names, x0, bounds)
    o = S.opt.calibration
    verb = Int(o.verbosity) == 2
    if isempty(S.free)
        ok = _het_evaluate!(S)
        nrm_ = isempty(S.residuals) ? -floatmax() : _het_maxabs(S.residuals)
        _het_say(S, verb, "No calibration parameters - computing residuals only")
        return (converged=ok, iterations=1, residual_norm=nrm_, params=nothing)
    end
    _het_say(S, verb, "=== Parameter Calibration (Broyden) ===")
    _het_say(S, verb, "  Initial parameter guesses:")
    for (i, n) in enumerate(names)
        _het_say(S, verb, "    $n = $(_het_es(x0[i], 12, 5)) (lb=$(_het_es(bounds[1, i], 12, 5)), ub=$(_het_es(bounds[2, i], 12, 5)))")
    end
    function fcn(x)
        S.params[S.free] = x
        _het_evaluate!(S) || return nothing
        f = S.residuals[S.target]
        for (n, i) in zip(names, S.free)
            _het_say(S, verb, "  $n = $(_het_es(S.params[i], 12, 5))")
        end
        f
    end
    x, f, info, nfev = _het_broyden(fcn, x0, o.tolf, Int(o.max_iter), bounds, verb ? (l, t) -> _het_say(S, l, t) : nothing, S.house.exact)
    _het_say(S, verb, info == 0 ? "Calibration converged successfully!" : "Calibration failed to converge")
    if info != 0
        _het_say(S, verb, "    Broyden: " * ("", "Maximum iterations exceeded", "Singular Jacobian encountered", "Too many backtracks",
                                              "Function evaluation error")[info+1])
    elseif verb
        _het_say(S, 1, "Calibrated parameters:")
        for (n, v) in zip(names, x)
            _het_say(S, 1, "  $n = $(_het_es(v, 12, 5))")
        end
        _het_say(S, 1, "Converged in $(lpad(nfev, 4)) function evaluations")
    end
    _het_say(S, verb, "Calibration complete")
    (converged=info == 0, iterations=nfev, residual_norm=_het_maxabs(f), params=x)
end

"""
broyden_solver.f08: `(x, f, info, evaluations)`; info 0 success, 1 too many iterations, 2 singular Jacobian, 3 too many backtracks, 4 the
function failed.
"""
function _het_broyden(fcn, x0, tol, max_iter, bounds, say, exact)
    n, x, h = length(x0), copy(x0), 1e-5
    f = fcn(x)
    nfev = 1
    f === nothing && return x, zeros(n), 4, nfev
    J = zeros(n, n)
    for it in 1:max_iter
        _het_maxabs(f) < tol && return x, f, 0, nfev
        if it == 1
            say === nothing || say(1, "  Computing initial Jacobian via finite differences...")
            for i in 1:n
                xp = copy(x)
                xp[i] = x[i] + h
                fp = fcn(xp)
                nfev += 1
                fp === nothing && return x, f, 4, nfev
                J[:, i] = (fp .- f) ./ h
                if say !== nothing
                    say(1, "    FD[$(lpad(i, 2))]: x=$(_het_es(x[i], 12, 5)), h=$(_het_es(h, 12, 5)), f=$(_het_es(f[1], 12, 5)), " *
                           "f_pert=$(_het_es(fp[1], 12, 5))")
                    say(1, "           J=$(_het_es(J[1, i], 12, 5))")
                end
            end
        end
        LU = copy(J)
        dx = -f
        singular = exact ? !_het_dgesv!(LU, dx, zeros(Int32, n)) : _het_lu_solve!(LU, dx)
        singular && return x, f, 2, nfev
        local fn, xn
        found = false
        for _ in 1:30
            xn = x .+ dx
            for i in 1:n
                isfinite(bounds[1, i]) && (xn[i] = max(xn[i], bounds[1, i]))
                isfinite(bounds[2, i]) && (xn[i] = min(xn[i], bounds[2, i]))
            end
            fn = fcn(xn)
            nfev += 1
            if fn !== nothing
                found = true
                break
            end
            dx = dx .* 0.5
        end
        found || return x, f, 3, nfev
        df, dx = fn .- f, xn .- x
        f, x = fn, xn
        q = 0.0
        for i in 1:n
            q += dx[i] * dx[i]
        end
        if q >= 1e-30
            v = (df .- _het_gemv(J, dx)) .* (1.0 / q)
            J .+= v .* permutedims(dx)
        end
    end
    x, f, 1, nfev
end

# ------------------------------------------------------------------------------------------------ compute_steady_state.m
"indices.target_equations: the equations the user names, or those with a SUM."
function _het_targets(H::HetContext, given::Vector{Any})
    if !isempty(given)
        out = Int[]
        for e in given
            if e isa AbstractString
                at = Int[i for i in sort!(collect(keys(H.tags))) if H.tags[i] == e]
                isempty(at) && merr("Equation name '$e' not found in M_.equations_tags.")
                at[1] > H.n_agg_orig && merr("Equation '$e' (index $(at[1])) is not an aggregate equation (must be <= $(H.n_agg_orig)).")
                push!(out, at[1])
            elseif e isa Real || (e isa AbstractArray{<:Real} && length(e) == 1)
                k = Float64(first(e))
                1 <= k <= H.n_agg_orig ||
                    merr(_hsp("Invalid calibration target equation index %g. Must be between 1 and %d.", k, Float64(H.n_agg_orig)))
                push!(out, Int(k))
            else
                merr("Calibration target equation must be a number or string, got cell.")
            end
        end
        return sort!(unique(out)), "user-specified"
    end
    cols = Set(H.n_agg + e for (t, e) in H.aux_vars if t == 14)
    rows = Int[r for (r, c) in zip(H.agg_row, H.agg_col) if c in cols]
    sort!(unique(Int[r for r in rows if r <= H.n_agg_orig])), "auto-detected (SUM operators)"
end

"""
    `[oo_het, M_params] = compute_steady_state(M_, options_het, oo_het, steady_state)`: `(fields, arrays, parameters)`.
"""
function _het_compute(H::HetContext, opt, given, warn, out)
    fields, A = _het_load(H, opt, given, true, warn)
    ss, sizes = fields["steady_state"], fields["sizes"]
    lb, ub = _het_complementarity(H)
    free = get(ss, "free_parameters", nothing)
    free === nothing && (free = MStruct())
    keys_ = free isa MStruct ? String[keys(free)...] : String[]
    ind = Int[i for (i, n) in enumerate(H.param_names) if n in keys_]
    names = H.param_names[ind]
    # the message of the m-file indexes the names it found with a mask over the fields of free_parameters
    length(names) == length(keys_) || merr("Misspecified steady-state input `steady_state.free_parameters`. The following parameters are " *
        "missing in `M_.param_names`: $(join(String[k for k in keys_ if !(k in H.param_names)], ' ')).")
    n = length(names)
    bounds, x0 = repeat([-Inf, Inf], 1, n), fill(NaN, n)
    for (i, p) in enumerate(names)
        q = free[p]
        (q isa MStruct && haskey(q, "initial_guess")) || merr("Misspecified steady-state input `steady_state`: the " *
            "`steady_state.free_parameters.$p.initial_guess` field is missing.")
        x0[i] = _het_scalar(q["initial_guess"])
        for (k, b) in enumerate(("lower_bound", "upper_bound"))
            haskey(q, b) && (bounds[k, i] = _het_scalar(q[b]))
        end
        isfinite(bounds[1, i]) && isfinite(bounds[2, i]) && bounds[1, i] > bounds[2, i] &&
            merr("Misspecified steady-state input: incompatible values for `steady_state.free_parameters.$p.lower_bound` and " *
                 "`steady_state.free_parameters.$p.upper_bound`.")
    end
    cal, ti = opt.calibration, opt.time_iteration
    t = cal.target_equations
    given_t = t isa Cell ? Any[t.items...] : t isa AbstractString ? (isempty(t) ? Any[] : Any[t]) :
              t isa Real ? Any[Float64(t)] : t isa AbstractArray{<:Real} ? Any[Float64(v) for v in vec(t)] : Any[]
    target, source = _het_targets(H, given_t)
    n > 0 && length(target) != n && merr("Number of calibration target equations ($(length(target))) must match number of unknown " *
        "parameters ($n).\nTarget equations: [$(join(target, ", "))]\nUnknown parameters: [$(join(names, ", "))]")
    n > 0 && cal.tolf < ti.tol && warn(_hsp("Calibration tolerance (calibration_tolf=%.2e) is smaller than time iteration tolerance " *
        "(time_iteration_tol=%.2e).\nThe calibration step may attempt to match noise in the inner solver. Consider increasing " *
        "calibration_tolf or decreasing time_iteration_tol.", cal.tolf, ti.tol))
    verb = Int(cal.verbosity)
    label(i) = haskey(H.tags, i) ? " ($(H.tags[i]))" : ""
    verb == 1 && n > 0 && out("\n=== Calibration Target Equations ===\n" *
                             join(["  Equation $(lpad(i, 3))$(label(i))\n" for i in target]) * "Source: $source\n\n")
    S = HetSolver(H, A, lb, ub, opt, target, ind, out)
    r = _het_calibrate!(S, names, x0, bounds)
    H.last_solver = (result=r, solver=S)
    yes(b) = b ? "true" : "false"
    r.converged && !S.ended && !dynare_bug("het-time-iteration-unconverged", _model_replicate_bugs(H.model)) &&
        merr(_hsp("Steady-state computation failed: the policy functions of the time iteration have not converged (residual %.3e after %d iterations, " *
                  "tolerance %.3e). Increase time_iteration_max_iter or change the other time_iteration options. (Dynare 7.2 accepts such policies " *
                  "without a word.)", S.ti.residual_norm, Float64(S.ti.iterations), ti.tol))
    r.converged || merr(_hsp("Steady-state computation failed to converge after %d iterations.\nFinal residual norm: %.6e\nTime iteration: " *
        "%s (iter=%d, resid=%.3e)\nDistribution: %s (iter=%d, resid=%.3e)", Float64(r.iterations), r.residual_norm, yes(S.ti.converged),
        Float64(S.ti.iterations), S.ti.residual_norm, yes(S.dist.converged), Float64(S.dist.iterations), S.dist.residual_norm))
    if n > 0
        H.params = copy(H.params)
        H.params[ind] = r.params
        verb >= 1 && out("\n=== Calibrated Parameters ===\n" * join([_hsp("  %-20s = %12.6f\n", p, v) for (p, v) in zip(names, r.params)]) * "\n")
    end
    shape = Int[Int(sizes["shocks"][s]) for s in H.shocks]
    pshape, dshape = [shape; A.pol_dims], [shape; A.d_dims]
    ss = _het_clone(ss)
    ss["pol"] = _het_clone(ss["pol"])
    val = _het_clone(ss["pol"]["values"])
    ss["pol"]["values"] = val
    for i in 1:H.n_orig
        val[H.names[i]] = ndret(reshape(S.old[i, :], Tuple(pshape)))
    end
    ss["d"] = _het_clone(ss["d"])
    ss["d"]["hist"] = ndret(reshape(copy(S.hist), Tuple(dshape)))
    haskey(ss, "free_parameters") || (ss["free_parameters"] = MStruct())
    if verb == 1
        if n > 0
            out(_hsp("\n=== Steady-State Convergence ===\nOverall: %s after %d calibration iterations\nTarget equations residual norm: %.6e\n\n",
                     yes(r.converged), Float64(r.iterations), r.residual_norm))
        else
            out(_hsp("\n=== Heterogeneous Block Computation ===\nAggregate residual norm: %.6e\n\n", r.residual_norm))
        end
        for (head, d, what) in (("Time Iteration (Backward)", S.ti, "sup"), ("Distribution (Forward)", S.dist, "L1"))
            out(_hsp("%s:\n  Converged: %s\n  Iterations: %d\n  Residual norm (%s): %.6e\n\n", head, yes(d.converged), Float64(d.iterations), what,
                     d.residual_norm))
        end
    end
    n > 0 && r.residual_norm > cal.tolf && merr(_hsp("Target equations residual (%.6e) exceeds tolerance (%.6e).\nSteady state may not be " *
                                                     "accurate.", r.residual_norm, cal.tolf))
    if verb == 1
        list = n > 0 ? target : collect(1:length(S.residuals))
        out("=== Aggregate Equation Residuals ===\n" *
            join([_hsp("  Equation %3d%s: %12.6e\n", Float64(i), label(i), S.residuals[i]) for i in list]) * "\n")
    end
    opt2 = merge(opt, (check=merge(opt.check, (tolf=Inf,)),))
    fields, A = _het_load(H, opt2, ss, false, warn, out)
    H.n_agg_orig > 0 && _het_refuse_nan(H, A.G, "heterogeneity_compute_steady_state")
    H.n_agg_orig > 0 && !any(isnan, A.G) && maximum(abs, A.G) > cal.tolf &&
        merr("heterogeneity_compute_steady_state: residuals too large on aggregate equations. This likely means that you did not give the " *
             "right value for aggregate endogenous variables (they are not recomputed by this command). Alternatively, if you want to go " *
             "ahead with those values, you can increase the value of the \"calibration_tolf\" option.")
    fields, A, H.params
end
