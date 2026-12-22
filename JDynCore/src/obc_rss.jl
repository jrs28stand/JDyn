# obc_linearisation = rss | mean: DynareOBC's FirstOrderAroundRSS / FirstOrderAroundMean (T. D. Holden; after A. Meyer-Gohde's risky
# linearisation). Port of pydyn/obc_rss.py (the executable specification; docs/OBC_ACCURACY.md), GPL-3.0-or-later.
#
# From the order-2 or order-3 solution at the deterministic steady state ys:
#   * the point p: `rss`, the fixed point of the second-order rule with no shock realised (but agents expecting them),
#     x = (I - ghx_s)^-1 ghs2_s / 2, p = ys + ghx x + ghs2 / 2; `mean`, the mean of the pruned second-order solution, which adds
#     (ghuu vec(Sigma) + ghxx vec(V)) / 2 (V the first-order unconditional variance of the states);
#   * the decision rule: (ghx, ghu) over an order-2 solution; over an order-3 one the slopes at p,
#     ghx + ghxx (x (x) I) + ghxss / 2 and ghu + ghxu (x (x) I) + ghuss / 2;
#   * the equations of both regimes are linearised at p, and the constant of a switched equation in the alternative regime is its
#     expected residual at p to second order.
# The news-shock method then runs at first order around p: an `Occbin` object whose `ys`, `P`, `Q`, regime matrices and constraint
# objects are those at p (the deterministic steady state is kept in `extra[:ys_det]` for steady_state() in the conditions).

const OBC_LINEARISATIONS = (:steady_state, :rss, :mean)
const OBC_PRUNINGS = (:dynare, :lan_meyer_gohde)

function _obc_symbol_option(x, name::AbstractString, allowed)
    v = x isa AbstractArray && length(x) == 1 ? x[1] : x
    s = v isa Union{AbstractString,Symbol} ? Symbol(lowercase(strip(string(v)))) : nothing
    s in allowed || throw(ArgumentError("unknown $name '$v': use $(join(allowed, ", "))"))
    s
end
_obc_linearisation(x) = _obc_symbol_option(x, "obc_linearisation", OBC_LINEARISATIONS)
_obc_pruning(x) = _obc_symbol_option(x, "obc_pruning", OBC_PRUNINGS)

"The deterministic steady state of an `Occbin` object (`ob.ys`, except for one deflected to an approximation point)."
_ss_det(ob::Occbin) = get(ob.extra, :ys_det, ob.ys)::Vector{Float64}

# (d, x): the approximation point's deviation from the steady state (declaration order) and its state part; `ghx` etc. declaration order
function _obc_point(ghx, ghu, ghxx, ghuu, ghs2, sv, Sigma, mode::Symbol)
    ns = length(sv)
    ghxs = ghx[sv, :]
    c = 0.5 .* ghs2
    ns > 0 && maximum(abs, eigvals(ghxs)) >= 1 - 1e-6 &&
        throw(ObcError(:approximation_point, 0, "obc_linearisation = $mode needs a stationary first-order solution: the state transition has a root of modulus " *
                       ">= 1 - 1e-6, so the risky steady state and the ergodic mean are not defined"))
    if mode == :mean
        ghus = ghu[sv, :]
        V = _obc_lyapunov(ghxs, ghus * Sigma * ghus')
        c = c .+ 0.5 .* (ghuu * vec(Sigma) .+ ghxx * vec(V))
    end
    x = (I - ghxs) \ c[sv]
    ghx * x .+ c, x
end

# V = F V F' + S for a stable F, by doubling (quadratic convergence, to the last bit)
function _obc_lyapunov(F::AbstractMatrix, S::AbstractMatrix)
    size(F, 1) == 0 && return zeros(0, 0)
    V, A = Matrix{Float64}(S), Matrix{Float64}(F)
    for _ in 1:80
        Vn = V .+ A * V * A'
        d = maximum(abs, Vn .- V)
        V = Vn
        d <= eps() * maximum(abs, V) && break
        A = A * A
    end
    0.5 .* (V .+ V')
end

# f(ys) + J E[w] + tr(H E[w w']) / 2 with w = (y(-1), y, y(+1), u), E[w] = (d, d, d + Ew_lead, 0) and E[w w'] = W
function _obc_expected_residual(m::Model, params, ys, d, Ew_lead, W::AbstractMatrix)
    n = m.n_endo
    yy, x0 = vcat(ys, ys, ys), exo_steady(m)
    f = dynamic_resid(m, yy, x0, params, ys)
    J = dynamic_jac(m, yy, x0, params, ys)
    Ew = zeros(size(J, 2))
    Ew[1:n] = d
    Ew[n+1:2n] = d
    Ew[2n+1:3n] = d .+ Ew_lead
    out = f .+ J * Ew
    r, c, v = dynamic_sparse_derivs(m, 2, yy, x0, params, ys)
    @inbounds for k in eachindex(r)
        out[r[k]] += (c[k, 1] == c[k, 2] ? 0.5 : 1.0) * v[k] * W[c[k, 1], c[k, 2]]        # each symmetric pair appears once
    end
    out
end

"""
    _obc_deflect(ob, dr, Sigma, mode) -> (ob_p, ghx, ghu)

The deflected `Occbin` of `mode` (`:rss` or `:mean`) from the order-2 or order-3 solution `dr` (`k_order`) of `ob`'s model at `ob.ys`,
and the first-order rule there (declaration-order rows). Throws `ObcError` (`:approximation_point`) when the point violates a bound,
as DynareOBC does.
"""
function _obc_deflect(ob::Occbin, dr, Sigma::Matrix{Float64}, mode::Symbol)
    m, n, nx, k = ob.model, ob.n, ob.n_exo, ob.k
    ov, sv = Vector{Int}(dr["order_var"]), Vector{Int}(dr["state_var"])
    ns = length(sv)
    ghx, ghu = _dr_rows(dr["ghx"], ov), _dr_rows(dr["ghu"], ov)
    ghxx, ghuu = _dr_rows(dr["ghxx"], ov), _dr_rows(dr["ghuu"], ov)
    ghs2 = zeros(n); ghs2[ov] = vec(dr["ghs2"])
    d, x = _obc_point(ghx, ghu, ghxx, ghuu, ghs2, sv, Sigma, mode)
    y_x, y_u = copy(ghx), copy(ghu)
    if haskey(dr, "ghxxx")                                   # order 3 underneath: slopes at the point
        ghxss, ghuss, ghxu = _dr_rows(dr["ghxss"], ov), _dr_rows(dr["ghuss"], ov), _dr_rows(dr["ghxu"], ov)
        for b in 1:ns, a in 1:ns
            @views y_x[:, b] .+= x[a] .* ghxx[:, (a-1)*ns+b]
        end
        for e in 1:nx, a in 1:ns
            @views y_u[:, e] .+= x[a] .* ghxu[:, (a-1)*nx+e]
        end
        y_x .+= 0.5 .* ghxss
        y_u .+= 0.5 .* ghuss
    end
    ys = ob.ys
    p = ys .+ d
    # moments of w = (y(-1), y, y(+1), u) used for the expected residuals
    Ew_lead = zeros(n)
    nw = 3n + nx
    if mode == :rss                                          # states at the point, no shock now, future shocks expected
        A = zeros(nw, nx)
        A[2n+1:3n, :] = ghu
        Sw = Matrix{Float64}(Sigma)
        Ew_lead = 0.5 .* (ghuu * vec(Sigma))
    else                                                     # base vector (x(t-2), u(t-1), u(t), u(t+1))
        nb = ns + 3nx
        lag = zeros(n, nb)
        lag[:, 1:ns] = ghx
        lag[:, ns+1:ns+nx] = ghu
        cur = ghx * lag[sv, :]
        cur[:, ns+nx+1:ns+2nx] .+= ghu
        lead = ghx * cur[sv, :]
        lead[:, ns+2nx+1:end] .+= ghu
        u = zeros(nx, nb)
        u[:, ns+nx+1:ns+2nx] = Matrix{Float64}(I, nx, nx)
        A = vcat(lag, cur, lead, u)
        ghus = ghu[sv, :]
        Sw = zeros(nb, nb)
        Sw[1:ns, 1:ns] = _obc_lyapunov(ghx[sv, :], ghus * Sigma * ghus')
        for j in 0:2
            r = ns+j*nx+1:ns+(j+1)*nx
            Sw[r, r] = Sigma
        end
    end
    W = A * Sw * A'
    # the regime matrices at p
    none = ntuple(_ -> false, k)
    regimes = Dict{Tuple,Any}()
    yy, x0 = vcat(p, p, p), exo_steady(m)
    base_matrices(regime) = hcat(regime_matrices(ob, regime)[1:4]...)
    for code in 0:(1<<k)-1
        regime = ntuple(i -> (code >> (i - 1)) & 1 == 1, k)
        params = copy(ob.params)
        for (s, on) in zip(ob.switch, regime)
            params[s] = on ? 1.0 : 0.0
        end
        J = dynamic_jac(m, yy, x0, params, ys)
        D = zeros(n)
        if any(regime)
            base, alt = base_matrices(none), base_matrices(regime)
            E = _obc_expected_residual(m, params, ys, d, Ew_lead, W)
            for r in 1:n                                     # the switched equations (at ys)
                scale = max(maximum(abs, view(base, r, :)), maximum(abs, view(alt, r, :)), 1.0)
                maximum(abs, view(alt, r, :) .- view(base, r, :)) > 1e-12 * scale && (D[r] = E[r])
            end
        end
        regimes[regime] = (J[:, 1:n], J[:, n+1:2n], J[:, 2n+1:3n], J[:, 3n+1:end], D)
    end
    P, Q = zeros(n, n), Matrix{Float64}(y_u)
    P[:, sv] = y_x
    out = Occbin(m, ob.names, k, ob.switch, p, ob.params, ob.ref, P, Q, n, nx, regimes, ob.cons, Dict{Symbol,Any}(:ys_det => copy(ys)))
    what = mode == :rss ? "risky steady state" : "ergodic mean"
    bad = String[]
    for (j, c) in enumerate(ob.cons)
        _truth(Base.invokelatest(_call_now, c.bind, p, ob.params, ys)) && push!(bad, ob.names[j])
    end
    if isempty(bad)
        cons = _constraints_at_point(out, get!(() -> obc_constraints(ob), _OBC_CONS_CACHE, ob))
        for c in cons
            c.class == :complementarity && !(c.g_ss > 0) && push!(bad, c.name)
        end
        _OBC_CONS_CACHE[out] = cons
    end
    isempty(bad) || throw(ObcError(:approximation_point, 0, "obc_linearisation = $mode: the $what violates the constraint$(length(bad) > 1 ? "s" : "") " *
        join(("'$b'" for b in bad), ", ") * " (the bound already binds at the point of approximation), so there is no reference regime to linearise around. " *
        "DynareOBC stops here too unless the model has another steady state with the constraint flipped, which JDyn does not look for. " *
        "Use obc_linearisation = steady_state."))
    out, y_x, y_u
end

# class, orientation and signs of each constraint are those at the deterministic steady state (a property of the model); the affine
# residuals are those at the point
function _constraints_at_point(out::Occbin, cons::Vector{ObcConstraint})
    n, k = out.n, out.k
    ref = hcat(regime_matrices(out, ntuple(_ -> false, k))[1:4]...)
    map(enumerate(cons)) do (j, c)
        c.class == :complementarity || return c
        e = c.equations[1]
        R = regime_matrices(out, ntuple(i -> i == j, k))
        g = vcat(R[1][e, :], R[2][e, :], R[3][e, :], R[4][e, :])
        ObcConstraint(c.name, c.param, c.equations, c.eq_names, c.inert_equations, ObcAffine[ObcAffine(0.0, ref[e, :])], ObcAffine[ObcAffine(R[5][e], g)],
                      c.bind, c.relax, c.s_g, c.s_y, c.entry, c.exit, c.fit_err, c.approx, c.s_g * R[5][e], c.class, c.why)
    end
end
