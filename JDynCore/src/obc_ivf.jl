# One period of the inversion filter with the news solvers (`obc_method = news`, obc_filter.jl) on the numbers that it needs (default mode, `obc_selection = occbin`).
#
# `filter_solve` is the definition: the same iterations, tests and rules. A trial point needs the path that decides the regimes, the wedge equations' residuals where a guess has
# a wedge, and the first period's rule of the regime found, which is kept. Every point that this search leaves open goes through `filter_solve`, which counts and explains it.

"What `_lean_search!` reads of the regime formulation."
struct _LeanShape
    rg::RegimeOBC
    N::Int
    T::Int
    nc::Int
    nb::Int
    nws::Int
end
"What `_lean_lcp!` reads of the LCP formulation."
struct _LcpShape
    nT::Int
    NR::Int
    tol::Float64
    M::Matrix{Float64}
    Mf::Matrix{Float64}
    least::Float64
end
_lcp_M(h::_LcpShape) = h.M
_lcp_least(h::_LcpShape) = h.least
_lcp_M(h::ObcHO) = h.sys.M
_lcp_least(h::ObcHO) = OBC_PIVOT_RTOL * h.cub.Mscale

"The first period's rule of a regime: the variables are `S [states; shocks] + s0`; `E`, `Eo`: the effect of the shocks in use on all variables and on the series (`_ivf_series!`)."
mutable struct _IvfRule
    S::Matrix{Float64}
    s0::Vector{Float64}
    regime::OccRegime
    pattern::Int
    E::Matrix{Float64}
    Eo::Matrix{Float64}
end
mutable struct _IvfLean{V<:NewsFilterSolver,H}
    sv::V
    h::H
    c::_NewsRules                        # the path as `cd + Gd xs` with xs = [states; shocks], the residuals of the wedge equations as `ca + Ga' xs`
    w::_LeanWork
    cols::Vector{Int}                    # xs among [variables of last period; shocks]
    ns::Int
    V0::Matrix{Float64}
    A::Matrix{Float64}                   # residuals on xs, by rows
    S0::Matrix{Float64}
    xs::Vector{Float64}
    y0::Vector{Float64}                  # the state for which `d0` holds
    d0::Vector{Float64}
    d::Vector{Float64}
    rules::Vector{Union{Nothing,_IvfRule}}          # by number of the factor (+ 1)
    cleared::Int
    pattern::Int                         # the series and shocks in use
    oi::Vector{Int}
    ep::Vector{Int}
end
"The solution of a trial point, for `inversion_filter`."
struct _IvfOut; rule::_IvfRule; end
_first_regime(o::_IvfOut) = o.rule.regime

function _ivf_lean(sv::RegimeFilterSolver)
    rg, ob = sv.rg, sv.ob
    (_sf_lean_on() && sv.selection == :occbin) || return nothing
    fun = _affine_conditions(rg)
    fun === nothing && return nothing
    n, nf, k, N = ob.n, length(fun.f0), length(rg.cv), rg.N
    cols = vcat(rg.st, n+1:n+ob.n_exo)
    path(M) = (out = zeros(nf * N, size(M, 2)); for f in 1:nf, j in 1:k, t in 1:N; (a = fun.cf[j, f]) == 0 || (view(out, (f - 1) * N + t, :) .+= a .* view(M, (t - 1) * k + j, :)); end; out)
    c = _NewsRules(true, Int[], Int[], Int[], path(rg.Bx), repeat(fun.f0; inner=N), permutedims(rg.Ax), rg.a0, zeros(0, length(rg.cols)), fun, path(rg.Wcv), nothing)
    _IvfLean(sv, _LeanShape(rg, N, rg.T, rg.nc, length(rg.cols), length(rg.a0)), c, cols, length(rg.st), rg.V0, rg.Ax, sv.S0)
end
function _ivf_lean(sv::LCPFilterSolver)
    ob = sv.ob
    (_sf_lean_on() && sv.selection == :occbin) || return nothing
    n = ob.n
    st = [j for j in 1:n if any(!iszero, view(sv.S0, :, j)) || any(!iszero, view(sv.Qxf, :, j))]
    cols = vcat(st, n+1:n+ob.n_exo)
    Q = sv.Qxf[:, cols]
    c = _NewsRules(true, Int[], Int[], Int[], Q, sv.q0f, zeros(0, 0), sv.q0f, zeros(0, 0), nothing, zeros(0, 0), nothing)
    _IvfLean(sv, _LcpShape(sv.nT, sv.Nr, sv.tol, sv.MT, sv.Mf, OBC_PIVOT_RTOL * maximum(abs, sv.MT)), c, cols, length(st), sv.V0, Q[1:sv.nT, :], sv.S0)
end
_IvfLean(sv, h, c, cols, ns, V0, A, S0) = _IvfLean(sv, h, c, _LeanWork(), cols, ns, V0, A, S0[:, cols], zeros(length(cols)), Float64[], zeros(length(c.cd)), zeros(length(c.cd)),
                                                   Union{Nothing,_IvfRule}[], 0, 0, Int[], Int[])

_ivf_search!(q::_IvfLean{RegimeFilterSolver}) = _lean_search!(q.w, q.h, q.c, q.d, _LeanInputs(q.c, q.xs, q.y0, q.h.T))
_ivf_search!(q::_IvfLean{LCPFilterSolver}) = _lean_lcp!(q.w, q.h, q.d)
function _ivf_regime(q::_IvfLean{RegimeFilterSolver}, ix::Vector{Int})
    T, jb = q.h.T, q.h.rg.jb
    z = falses(T, q.h.nc)
    for s in ix; (b, t) = divrem(s - 1, T); z[t+1, jb[b+1]] = true; end
    [_map_regime(view(z, :, j)) for j in 1:q.h.nc]
end
function _ivf_regime(q::_IvfLean{LCPFilterSolver}, ix::Vector{Int})
    T = q.sv.T
    on = falses(q.sv.nT); on[ix] .= true
    [_map_regime(view(on, (j-1)*T+1:j*T)) for j in 1:q.sv.nT÷T]
end
function _ivf_rule(q::_IvfLean, e::Union{Nothing,_LeanFactor})
    if q.cleared != q.w.cleared
        empty!(q.rules); q.cleared = q.w.cleared
    end
    id = e === nothing ? 1 : e.id + 1
    while length(q.rules) < id; push!(q.rules, nothing); end
    r = q.rules[id]
    if r === nothing
        r = if e === nothing
            _IvfRule(q.S0, zeros(size(q.S0, 1)), _ivf_regime(q, Int[]), 0, zeros(0, 0), zeros(0, 0))
        else
            V = q.V0[:, e.ix] * e.X
            _IvfRule(q.S0 .+ V * q.A[e.ix, :], V * q.c.ca[e.ix], _ivf_regime(q, e.ix), 0, zeros(0, 0), zeros(0, 0))
        end
        q.rules[id] = r
    end
    if r.pattern != q.pattern
        r.E = r.S[:, q.ns.+q.ep]; r.Eo = r.E[q.oi, :]; r.pattern = q.pattern
    end
    r
end

"`inversion_filter`'s residuals, derivatives, state and solution at the shocks `err`, or `nothing`: `filter_solve` has to do it."
function _ivf_match_lean(q::_IvfLean, err::Vector{Float64}, y0::Vector{Float64}, ep, oi, cur::Vector{Float64}, ys::Vector{Float64})
    ns, xs, G, d = q.ns, q.xs, q.c.Gd, q.d
    if ep != q.ep || oi != q.oi
        q.ep, q.oi, q.pattern = collect(Int, ep), collect(Int, oi), q.pattern + 1
    end
    if y0 != q.y0
        q.y0 = copy(y0)
        for i in 1:ns; xs[i] = y0[q.cols[i]]; end
        copyto!(q.d0, q.c.cd)
        _pf_gemv!(q.d0, length(d), G, 0, length(d), xs, ns)
    end
    @inbounds for i in ns+1:length(xs); xs[i] = 0.0; end
    @inbounds for (i, e) in enumerate(ep); xs[ns+e] = err[i]; end
    copyto!(d, q.d0)
    mul!(d, view(G, :, ns+1:length(xs)), view(xs, ns+1:length(xs)), 1.0, 1.0)
    code = _ivf_search!(q)
    e = q.w.e
    code == 1 || return nothing
    if e !== nothing && q.sv isa LCPFilterSolver                 # a wedge of (almost) zero does not bind there
        x, m, big = q.w.x, length(e.ix), 1.0
        for i in 1:m; big = max(big, abs(x[i])); end
        all(i -> x[i] > 1e-9 * big, 1:m) || return nothing
    end
    q.sv.stats.calls += 1
    r = _ivf_rule(q, e)
    state = copy(r.s0)
    mul!(state, r.S, xs, 1.0, 1.0)
    res = Vector{Float64}(undef, length(oi))
    @inbounds for (i, v) in enumerate(oi); res[i] = (state[v] + ys[v]) - cur[i]; end
    res, r.Eo, state, r.E, _IvfOut(r)
end
