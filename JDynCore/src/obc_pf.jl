# Particle filter with a regime-by-regime proposal for models with ONE occasionally binding constraint, solved with the news
# method at order 1 or 2 (`NewsTransition`): the port of pydyn/obc_pf.py. Design, checks and limits: docs/OBC_PARTICLE.md.
#
# For every particle and each side of the bound (binding this period or not) a constrained Gauss-Newton search finds the shocks
# that explain the period's data, with analytic derivatives of the solver's active set. The linearised problem of a side is a
# Gaussian truncated at the bound; its mass estimates p(y_t | particle, side). Particles are chosen by that estimate (auxiliary
# particle filter) and shocks drawn from a Student mixture over the sides plus a share of prior draws. The weights use the full
# mixture density and the true transition, so the likelihood estimate is unbiased however poor the proposal. With one linear
# piece per side this is the conditionally optimal proposal of Aruoba, Cuba-Borda, Higa-Flores, Schorfheide and Villalvazo
# (IFDP 1272), up to the Student tails and the moment matching of the truncation.
#
# The particles are handled in blocks of `_SF_CHUNK` whatever the number of threads, and each block has its own work space, so
# the result does not depend on the number of threads.

"`obc_pf_<name>`. `threads` is JDyn's own (results do not depend on it)."
struct ObcPFSettings
    particles::Int
    seed::Int
    defensive::Float64
    blind::Float64
    dof::Float64
    scale::Float64
    iterations::Int
    burnin::Int
    max_failures::Float64
    threads::Int
    guided_start::Bool
    initial_scale::Float64
    look_ahead::Bool
    filters::Int
end
const _OPF_DEFAULTS = (particles=1000, filters=1, seed=0, defensive=0.05, blind=0.05, dof=8.0, scale=1.1, iterations=10, burnin=0,
                       max_failures=0.05, threads=1, guided_start=true, initial_scale=1.0, look_ahead=true)
"rule of `obc_pf_lost_from`: number of periods, limit for the mean of `shock_size` over them"
const _OPF_LOST = (10, 3.0)

"Validated settings from `(\"obc_pf_\" * name => value)` pairs; unknown names and values are errors."
function obc_pf_settings(given::AbstractDict=Dict{String,Any}())
    out = Dict{Symbol,Any}(pairs(_OPF_DEFAULTS))
    for (key, v) in given
        k = string(key)
        name = startswith(k, "obc_pf_") ? Symbol(k[8:end]) : Symbol(k)
        haskey(out, name) || throw(ArgumentError("unknown particle filter option $(repr(k)): use " *
                                                 join(("obc_pf_" * string(n) for n in keys(_OPF_DEFAULTS)), ", ")))
        out[name] = name === :particles ? _sf_int(v, k, 2) :
                    name === :guided_start || name === :look_ahead ? _sf_flag(v, k) :
                    name === :initial_scale ? _sf_float(v, k, 0.0, 1.0) :
                    name === :iterations || name === :threads || name === :filters ? _sf_int(v, k, 1) :
                    name === :seed || name === :burnin ? _sf_int(v, k, 0) :
                    name in (:defensive, :blind, :max_failures) ? _sf_float(v, k, 0.0, 1.0; open_hi=true) :
                    _sf_float(v, k, name === :scale ? 1.0 : 2.0)
    end
    ObcPFSettings((out[f] for f in fieldnames(ObcPFSettings))...)
end

"""
Result of the particle filter: `LIK` (minus the log likelihood after the presample), `lik` (minus the log density of each
period, 0 where nothing is observed), `filtered` (periods x carried rows), `ess` (effective sample size after each period),
`binding_share` (filtered probability that the bound binds), `failed_members` / `failed_periods` (draws without a solution:
weight zero), `unguided` (weight of the particles for which the search found nothing on either side of the bound), `shock_size`
(filtered mean of z'z / k for the k standardised shocks: 1 on average if all is well), `filters` (log likelihood of each filter with
`obc_pf_filters` above 1, else empty), `lumped` (stretches `(a, b)` of periods whose likelihood is known in total only: `NaN` in `lik`,
`filtered` and `binding_share`; see `periods` of `obc_particle_filter`).
"""
mutable struct ObcPFResult
    LIK::Float64
    lik::Vector{Float64}
    filtered::Matrix{Float64}          # after a likelihood evaluation empty until it is read (`later`)
    ess::Vector{Float64}
    binding_share::Vector{Float64}
    failed_members::Int
    failed_periods::Vector{Tuple{Int,Int}}
    transition::Any
    ys::Vector{Float64}
    data::Matrix{Float64}
    unguided::Vector{Float64}
    shock_size::Vector{Float64}
    filters::Vector{Float64}
    lumped::Vector{Tuple{Int,Int}}
    later::Any                         # how to find the filtered means: the general filter with the same draws
end
ObcPFResult(args::Vararg{Any,14}) = ObcPFResult(args..., nothing)
function Base.getproperty(r::ObcPFResult, name::Symbol)
    if name === :filtered && getfield(r, :later) !== nothing
        full = getfield(r, :later)()::ObcPFResult
        setfield!(r, :filtered, getfield(full, :filtered)); setfield!(r, :later, nothing)
    end
    getfield(r, name)
end
Base.show(io::IO, r::ObcPFResult) = print(io, "ObcPFResult(log likelihood ", -r.LIK, ", ", length(r.lik), " periods, smallest effective sample size ",
                                          isempty(r.ess) ? 0.0 : round(minimum(r.ess); digits=1), ", ", r.failed_members, " failed draws)")

# ------------------------------------------------------------------------------------------------ local derivatives
# Everything the search needs of a particle is quadratic in the period's shocks z: the observables without the bound and the solver's inputs (LCP: the gaps
# `q`; regime: the right-hand sides of the wedge equations and the path of the condition variables). With these stacked in `F` (`nr` rows),
#
#     F(z) = F0 + FL z + sum over pairs b <= c of F2[:, (b, c)] z_b z_c ,
#
# where F0 is a fixed linear function of the particle's carried rows and their products, FL of its lagged states (constant at order 1), and F2 is constant.
# F0 and FL are computed once per particle and period (`_OpfParticles`), so that an evaluation costs a few short vector operations.
struct _OpfModel{H}
    h::H
    regime::Bool
    k::Int                       # shock directions
    nw::Int                      # wedges
    two::Bool
    p::Int                       # observed series: rows 1:p of F, the observables without wedges
    nr::Int
    kk::Int                      # regime: condition variables of the current period, rows p + nw + (1:kk)
    first::Vector{Int}           # first wedge equation of each block
    c::Vector{Float64}           # F0 = c + A u, u[j] = X[ia[j], i] (ib[j] = 0) or X[ia[j], i] X[ib[j], i]
    A::Matrix{Float64}
    ia::Vector{Int}
    ib::Vector{Int}
    sv::Vector{Int}
    FL0::Matrix{Float64}         # (nr, k)
    FLs::Matrix{Float64}         # (nr k, ns): FL = FL0 + sum_a X[sv[a], i] FLs[:, a]
    F2::Matrix{Float64}          # (nr, pairs)
    V0o::Matrix{Float64}         # (p, nw): response of the observables to the wedges
    M::Matrix{Float64}           # (nw, nw)
    Wcv0::Matrix{Float64}        # (kk, nw)
    np::Int                      # rows of F for the wedge equations and the paths of the condition variables (LCP: the gaps); regime: then come
    nd::Int                      # ... the paths of the functions that decide affine conditions (0: none, or the general code runs)
    rules::_NewsRules            # obc_lean.jl
end
_opf_pair(b::Int, c::Int) = b <= c ? c * (c - 1) ÷ 2 + b : b * (b - 1) ÷ 2 + c

function _OpfModel(tr::NewsTransition, rows::Vector{Int}, B::Matrix{Float64})
    h = tr.h
    h.nc == 1 || throw(ArgumentError("the regime-by-regime particle filter takes models with one constraint"))
    (h.order <= 2 && !h.cubature) || throw(ArgumentError("the regime-by-regime particle filter takes orders 1 and 2 without cubature"))
    n, ns, k, sv, p = h.n, h.ns, size(B, 2), h.sv, length(rows)
    two = h.order == 2
    regime = h isa ObcHORegime
    obs = rows .- (tr.blocks - 1) * n
    # rows of F as functions of y = y1 + y2 (all variables), kron(x1, x1), P o(-1), the previous total and the shocks
    nk2 = two ? ns^2 : 0
    if regime
        rg = h.rg
        N, T, nb, kk, nw = h.N, h.T, h.nb, h.nk, h.nws
        rr = vcat([(b - 1) * N + t for b in 1:nb for t in 1:T], [(nb + j - 1) * N + t for t in 1:N for j in 1:kk])
        Sy, Sk, So, c0 = h.Gall[rr, 1:n], h.Gall[rr, n+1:n+nk2], h.Gall[rr, n+nk2+1:2n+nk2], h.c0all[rr]
        for b in 1:nb, t in 1:T
            c0[(b-1)*T+t] += rg.alt_rows[b, end]
        end
        first_ = [(b - 1) * T + 1 for b in 1:nb]
        lag, aJB = rg.alt_rows[:, 1:n], rg.alt_rows[:, 3n+1:3n+h.nx] * B
        M, Wcv0 = Matrix{Float64}(rg.R), Matrix{Float64}(rg.Wcv[1:kk, :])
        rules = tr.rules::_NewsRules
        np = length(c0)
        if rules.ok && rules.fun !== nothing                 # function f of the path is f0[f] + cf[:, f]' (condition variables)
            fun = rules.fun::_AffineConditions
            blocks(X) = [sum(fun.cf[j, f] .* view(X, (nw + j):kk:np, :) for j in 1:kk) for f in eachindex(fun.f0)]
            Sy, Sk, So = (vcat(X, blocks(X)...) for X in (Sy, Sk, So))
            c0 = vcat(c0, (fun.f0[f] .+ vec(b) for (f, b) in enumerate(blocks(reshape(c0, :, 1))))...)
        end
    else
        kk, nw, np, rules = 0, h.nT, h.NR, _NO_RULES
        Sy, Sk, So, c0 = h.Q1, two ? h.Qw : zeros(h.NR, 0), h.Qo, h.qc
        first_ = h.rows[1, :]
        lag, aJB = h.aC, h.aJ * B
        M, Wcv0 = Matrix{Float64}(h.sys.M), zeros(0, nw)
    end
    nr = p + length(c0)
    Rv, Rk, Ro = zeros(nr, n), zeros(nr, nk2), zeros(nr, n)
    for (a, j) in enumerate(obs)
        Rv[a, j] = 1.0; Ro[a, j] = 1.0
    end
    Rv[p+1:end, :] = Sy; Rk[p+1:end, :] = Sk; Ro[p+1:end, :] = So
    Rl = zeros(nr, n)
    Rl[p .+ first_, :] = lag
    c = vcat(zeros(p), c0)
    # F0 = c + A u
    gB, sB = h.ghu * B, h.ghus * B
    parts, ia, ib = Matrix{Float64}[], Int[], Int[]
    add!(R, i, j) = (push!(parts, R); append!(ia, i); append!(ib, j))
    add!(Rv * h.ghx, sv, zeros(Int, ns))
    npairs = k * (k + 1) ÷ 2
    FLs, F2 = zeros(nr * k, two ? ns : 0), zeros(nr, two ? npairs : 0)
    if two
        c .+= Rv * h.cst2
        add!(Rv * h.ghx, n .+ sv, zeros(Int, ns))
        K = 0.5 .* (Rv * h.ghxx) .+ Rk * kron(h.ghxs, h.ghxs)
        prs = [(a, b) for b in 1:ns for a in 1:b]
        add!(reduce(hcat, [a == b ? K[:, (a-1)*ns+b] : K[:, (a-1)*ns+b] .+ K[:, (b-1)*ns+a] for (a, b) in prs]; init=zeros(nr, 0)),
             [sv[a] for (a, _) in prs], [sv[b] for (_, b) in prs])
        nx = size(h.ghu, 2)
        for a in 1:ns                              # ghxu columns: (state a, shock e), e fastest
            Fa = Rv * (h.ghxu[:, (a-1)*nx+1:a*nx] * B)
            for e in 1:k
                Fa[:, e] .+= Rk * (kron(h.ghxs[:, a], sB[:, e]) .+ kron(sB[:, e], h.ghxs[:, a]))
            end
            FLs[:, a] = vec(Fa)
        end
        quad = zeros(n, k, k)
        for i in 1:n
            G = permutedims(reshape(h.ghuu[i, :], nx, nx))
            Q = B' * G * B
            quad[i, :, :] = 0.5 .* (Q .+ Q')
        end
        for e in 1:k, b in 1:e
            f = Rv * quad[:, b, e] .+ Rk * (kron(sB[:, b], sB[:, e]) .+ kron(sB[:, e], sB[:, b]))
            F2[:, _opf_pair(b, e)] = b == e ? 0.5 .* f : f
        end
    end
    orow = (tr.blocks - 2) * n
    add!(Ro * h.P, orow .+ (1:n), zeros(Int, n))
    add!(Rl, orow + n .+ (1:n), zeros(Int, n))
    A = reduce(hcat, parts)
    use = [j for j in axes(A, 2) if any(!=(0), view(A, :, j))]
    FL0 = Rv * gB
    FL0[p .+ first_, :] .+= aJB
    _OpfModel(h, regime, k, nw, two, p, nr, kk, collect(Int, first_), c, A[:, use], ia[use], ib[use], collect(Int, sv), FL0, FLs, F2,
              _engine_V0(h)[obs, :], M, Wcv0, np, length(c0) - np, rules)
end

"""
The model `b` of the series observed and then the `ns` state variables (rows `p + 1` to `p + ns` of `F`), with `C` times the states' deviations from `mean` in
place of the states: the search then treats what psi says about them as further observations.
"""
function _opf_extend(b::_OpfModel{H}, p::Int, C::Matrix{Float64}, mean::Vector{Float64}) where {H}
    q, ns = size(C)
    P = p + q
    nr = b.nr - ns + q
    s, tail, tail2 = p+1:p+ns, p+ns+1:b.nr, P+1:nr
    function rows(A::Matrix{Float64})
        R = Matrix{Float64}(undef, nr, size(A, 2))
        @views copyto!(R[1:p, :], A[1:p, :])
        @views mul!(R[p+1:P, :], C, A[s, :])
        @views copyto!(R[tail2, :], A[tail, :])
        R
    end
    c = vcat(b.c[1:p], C * (b.c[s] .- mean), b.c[tail])
    FLs = reshape(rows(reshape(b.FLs, b.nr, :)), nr * b.k, size(b.FLs, 2))
    V0o = vcat(b.V0o[1:p, :], C * b.V0o[s, :])
    _OpfModel{H}(b.h, b.regime, b.k, b.nw, b.two, P, nr, b.kk, b.first, c, rows(b.A), b.ia, b.ib, b.sv, rows(b.FL0), FLs, rows(b.F2), V0o, b.M, b.Wcv0, b.np, b.nd, b.rules)
end

# The particles of one period
struct _OpfParticles
    F0::Matrix{Float64}          # (nr, N)
    FL::Array{Float64,3}         # (nr, k, N), at order 1 (nr, k, 1)
end
_OpfParticles(m::_OpfModel, N::Int) = _OpfParticles(Matrix{Float64}(undef, m.nr, N), m.two ? Array{Float64}(undef, m.nr, m.k, N) : reshape(copy(m.FL0), m.nr, m.k, 1))

"F0 and FL of the particles `cols` with the carried rows `X`."
function _opf_prepare!(P::_OpfParticles, m::_OpfModel, X::Matrix{Float64}, cols::UnitRange{Int})
    R = length(cols)
    U = Matrix{Float64}(undef, length(m.ia), R)
    @inbounds for (r, i) in enumerate(cols), j in eachindex(m.ia)
        U[j, r] = m.ib[j] == 0 ? X[m.ia[j], i] : X[m.ia[j], i] * X[m.ib[j], i]
    end
    F0 = view(P.F0, :, cols)
    @inbounds for r in 1:R, j in 1:m.nr
        F0[j, r] = m.c[j]
    end
    mul!(F0, m.A, U, 1.0, 1.0)
    if m.two
        nl = m.nr * m.k
        L = unsafe_wrap(Matrix{Float64}, pointer(P.FL, (first(cols) - 1) * nl + 1), (nl, R))
        GC.@preserve P begin
            @inbounds for r in 1:R, j in 1:nl
                L[j, r] = m.FL0[j]
            end
            mul!(L, m.FLs, X[m.sv, cols], 1.0, 1.0)
        end
    end
    nothing
end
_opf_prepare(m::_OpfModel, tr::NewsTransition, X::Matrix{Float64}) = (P = _OpfParticles(m, size(X, 2)); _opf_prepare!(P, m, X, 1:size(X, 2)); P)

# An active set: the periods with a wedge, and what the wedges there add to the derivatives. With dw_S = -M_SS \ dq_S,
# d(observables) = V dq_S and d(extra) = G dq_S; extra: LCP the first wedge and the first gap without its own dq, regime the condition variables.
# At order 1 the derivatives of the model's rows do not depend on the point, so those of a set are the same for every particle: `J` the whitened Jacobian of the
# observables, `D` the derivatives of the extra rows, `L`, `Ld`, `C` the Cholesky factor of I + J'J, the inverse of its diagonal and the covariance (I + J'J)^-1
# (`_opf_constant!`, the operations of `_opf_eval!`, `_opf_gauss!` and `_opf_cov!`).
mutable struct _OpfSet
    S::Vector{Int}
    V::Matrix{Float64}
    G::Matrix{Float64}
    J::Matrix{Float64}
    D::Matrix{Float64}
    L::Matrix{Float64}
    Ld::Vector{Float64}
    C::Matrix{Float64}
end
function _OpfSet(m::_OpfModel, S::Vector{Int})
    nS = length(S)
    ne = m.regime ? m.kk : 2
    B = zeros(nS, m.p + ne)
    for (b, q) in enumerate(S)
        for a in 1:m.p
            B[b, a] = -m.V0o[a, q]
        end
        if m.regime
            for a in 1:m.kk
                B[b, m.p+a] = -m.Wcv0[a, q]
            end
        else
            q == 1 && (B[b, m.p+1] = -1.0)
            B[b, m.p+2] = -m.M[m.first[1], q]
        end
    end
    F = lu(m.M[S, S]; check=false)
    issuccess(F) ? ldiv!(transpose(F), B) : fill!(B, 0.0)
    e = zeros(0, 0)
    _OpfSet(S, permutedims(B[:, 1:m.p]), permutedims(B[:, m.p+1:end]), e, e, e, Float64[], e)
end
"Order 1: what a set has in common for all particles (`Li`: the whitening of the period's series)."
function _opf_constant!(st::_OpfSet, m::_OpfModel, Li::Matrix{Float64})
    p, k, nw, S, nS = m.p, m.k, m.nw, st.S, length(st.S)
    Jr, dq = Matrix{Float64}(undef, p, k), Matrix{Float64}(undef, nS, k)
    f1 = p + m.first[1]
    st.D = zeros(m.regime ? m.kk : 2, k)
    @inbounds for c in 1:k
        for b in 1:nS; dq[b, c] = m.FL0[p+S[b], c]; end
        for a in 1:p
            s = m.FL0[a, c]
            for b in 1:nS; s += st.V[a, b] * dq[b, c]; end
            Jr[a, c] = s
        end
        for j in axes(st.D, 1)                            # LCP: 1 the first wedge, 2 the first gap
            s = m.regime ? m.FL0[p+nw+j, c] : j == 1 ? 0.0 : m.FL0[f1, c]
            for b in 1:nS; s += st.G[j, b] * dq[b, c]; end
            st.D[j, c] = s
        end
    end
    J = st.J = Matrix{Float64}(undef, p, k)
    @inbounds for a in 1:p, c in 1:k
        t = 0.0
        for b in 1:a; t += Li[a, b] * Jr[b, c]; end
        J[a, c] = t
    end
    A, L, d = Matrix{Float64}(I, k, k), zeros(k, k), zeros(k)
    @inbounds for w in 1:p, j in 1:k, i in j:k; A[i, j] += J[w, i] * J[w, j]; end
    @inbounds for j in 1:k
        x = A[j, j]
        for q in 1:j-1; x -= L[j, q] * L[j, q]; end
        L[j, j] = x > 0 ? sqrt(x) : NaN
        d[j] = 1 / L[j, j]
        for i in j+1:k
            y = A[i, j]
            for q in 1:j-1; y -= L[i, q] * L[j, q]; end
            L[i, j] = y * d[j]
        end
    end
    st.L, st.Ld, st.C = L, d, _opf_cholinv!(zeros(k, k), L, zeros(k, k))
    st
end

# Work space of one block (one thread)
mutable struct _OpfWork{H}
    h::H                         # the solver copy of the thread
    F::Matrix{Float64}           # (nr, R)
    W::Matrix{Float64}           # (nw, R)
    sets::Dict{Vector{UInt64},_OpfSet}                     # of the series observed this period
    store::Dict{Vector{Int},Dict{Vector{UInt64},_OpfSet}}  # ... by the series observed
    key::Vector{UInt64}
    err::Base.RefValue{String}
    lean::_LeanWork
    evals::Dict{NTuple{3,Int},NTuple{3,Any}}               # the evaluations of `_opf_sides!`, by (p, k, R)
end
_OpfWork(h, n, ns, nx, k, nw) = _OpfWork(h, zeros(0, 0), zeros(nw, 0), Dict{Vector{UInt64},_OpfSet}(), Dict{Vector{Int},Dict{Vector{UInt64},_OpfSet}}(),
                                         zeros(UInt64, cld(nw, 64)), Ref(""), _LeanWork(), Dict{NTuple{3,Int},NTuple{3,Any}}())

# values of an evaluation at some particles
struct _OpfEval
    phi::Vector{Float64}
    r::Matrix{Float64}           # (p, R) whitened residual
    J::Array{Float64,3}          # (p, k, R) whitened Jacobian
    fl::Vector{Bool}
    c::Vector{Float64}           # margin to the other side, in the units of this side
    b::Matrix{Float64}           # (k, R) its gradient
    set::Vector{_OpfSet}         # order 1: the set of each particle, which holds the Jacobian (`J` is not used then)
end
_OpfEval(p, k, R, two::Bool=true) = _OpfEval(zeros(R), zeros(p, R), zeros(p, k, two ? R : 0), zeros(Bool, R), zeros(R), zeros(k, R), Vector{_OpfSet}(undef, two ? 0 : R))

# The rows `rows` of F at the shocks `z`
function _opf_inputs!(F, m::_OpfModel, P::_OpfParticles, ix, z, rows::UnitRange{Int})
    k = m.k
    @inbounds for r in eachindex(ix)
        i = ix[r]
        il = m.two ? i : 1
        @simd for j in rows
            F[j, r] = P.F0[j, i]
        end
        for c in 1:k
            x = z[c, r]
            @simd for j in rows
                F[j, r] += P.FL[j, c, il] * x
            end
        end
        if m.two
            q = 0
            for c in 1:k, b in 1:c
                q += 1
                x = z[b, r] * z[c, r]
                @simd for j in rows
                    F[j, r] += m.F2[j, q] * x
                end
            end
        end
    end
    nothing
end
"dF[j] / dz_c of the particle in column `r` of `z` (`il` its place in `P.FL`)."
@inline function _opf_dF(m::_OpfModel, P::_OpfParticles, j::Int, c::Int, il::Int, z, r::Int)
    @inbounds begin
        s = P.FL[j, c, il]
        if m.two
            for b in 1:m.k
                f = m.F2[j, _opf_pair(b, c)] * z[b, r]
                s += b == c ? 2f : f
            end
        end
    end
    s
end
function _opf_room!(w::_OpfWork, m::_OpfModel, R::Int)
    (size(w.F, 1) != m.nr || size(w.F, 2) < R) && (w.F = Matrix{Float64}(undef, m.nr, max(R, _SF_CHUNK)))
    size(w.W, 2) < R && (w.W = Matrix{Float64}(undef, m.nw, max(R, _SF_CHUNK)))
    nothing
end

# the residuals of the wedge equations of particle `i` at the shocks `z[:, r]`
struct _OpfInputs{M<:_OpfModel,Z}
    m::M
    P::_OpfParticles
    i::Int
    z::Z
    r::Int
end
function _lean_residuals!(w::_LeanWork, src::_OpfInputs, ix::Vector{Int})
    m, P, i, z, r = src.m, src.P, src.i, src.z, src.r
    il = m.two ? i : 1
    @inbounds for s in ix
        w.have[s] == w.member && continue
        w.have[s] = w.member
        j = m.p + s
        v = P.F0[j, i]
        for c in 1:m.k; v += P.FL[j, c, il] * z[c, r]; end
        if m.two
            q = 0
            for c in 1:m.k, b in 1:c
                q += 1
                v += m.F2[j, q] * (z[b, r] * z[c, r])
            end
        end
        w.r[s] = v
    end
end

"""
The wedges `W` of the particles `ix` at the shocks `z`, without the complete search (`ok` false: open), and the rows of `F` that the observables and the conditions of the
current period need. Affine conditions: `_lean_search!`; other rows only for points close to a tie, whose conditions are then tested as they are written.
"""
function _opf_solve!(W, ok, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix, z)
    F, p, nw, h = w.F, m.p, m.nw, w.h
    fill!(W, 0.0)
    if m.nd == 0
        _opf_inputs!(F, m, P, ix, z, 1:m.nr)
        m.regime ? _hor_solve!(W, ok, h, view(F, p+1:p+nw, 1:length(ix)), view(F, p+nw+1:p+m.np, 1:length(ix))) :
                   _sf_lcp!(W, ok, h, view(F, p+1:m.nr, 1:length(ix)), w.err; search=false)
        return nothing
    end
    _opf_solve_affine!(W, ok, w, h, m, P, ix, z)
end
function _opf_solve_affine!(W, ok, w::_OpfWork, h::ObcHORegime, m::_OpfModel, P::_OpfParticles, ix, z)
    F, p, nw = w.F, m.p, m.nw
    _opf_inputs!(F, m, P, ix, z, 1:p)
    _opf_inputs!(F, m, P, ix, z, p+nw+1:p+nw+m.kk)
    _opf_inputs!(F, m, P, ix, z, p+m.np+1:m.nr)
    slow = Int[]
    for r in eachindex(ix)
        code = _lean_search!(w.lean, h, m.rules, view(F, p+m.np+1:m.nr, r), _OpfInputs(m, P, ix[r], z, r))
        e = w.lean.e
        ok[r] = code == 1
        code == 2 && push!(slow, r)
        (code == 1 && e !== nothing) || continue
        x = w.lean.x
        @inbounds for (q, s) in enumerate(e.ix); W[s, r] = x[q]; end
    end
    if !isempty(slow)
        ids, zs = ix[slow], z[:, slow]
        G = Matrix{Float64}(undef, m.nr, length(slow))
        _opf_inputs!(G, m, P, ids, zs, p+1:p+m.np)
        Ws, oks = zeros(nw, length(slow)), Vector{Bool}(undef, length(slow))
        _hor_solve!(Ws, oks, h, view(G, p+1:p+nw, :), view(G, p+nw+1:p+m.np, :))
        for (s, r) in enumerate(slow); W[:, r] = view(Ws, :, s); ok[r] = oks[s]; end
    end
    nothing
end
_opf_solve_affine!(W, ok, w::_OpfWork, h, m::_OpfModel, P::_OpfParticles, ix, z) = error("the functions of affine conditions belong to the regime formulation")

"The observables with the bound of the particles `cols` at the shocks `z[:, cols]`; `ok` is false where the fast solver leaves the point open."
function _opf_observe!(H, ok, w::_OpfWork, m::_OpfModel, P::_OpfParticles, cols::UnitRange{Int}, z)
    R, p, nw = length(cols), m.p, m.nw
    _opf_room!(w, m, R)
    F, W, okb = view(w.F, :, 1:R), view(w.W, :, 1:R), view(ok, cols)
    _opf_solve!(W, okb, w, m, P, cols, view(z, :, cols))
    @inbounds for (r, i) in enumerate(cols), a in 1:p
        s = F[a, r]
        for q in 1:nw
            x = W[q, r]
            x != 0 && (s += m.V0o[a, q] * x)
        end
        H[a, i] = s
    end
    nothing
end

# observables without the bound, whitened: (r, J)
function _opf_base!(E::_OpfEval, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix, z, y, Li)
    p, k = m.p, m.k
    _opf_room!(w, m, length(ix))
    F = w.F
    _opf_inputs!(F, m, P, ix, z, 1:p)
    h = Vector{Float64}(undef, p)
    if !m.two
        set = _opf_set!(w, m, zeros(UInt64, length(w.key)), Int[], Li)
        @inbounds for r in eachindex(ix)
            for a in 1:p; h[a] = y[a] - F[a, r]; end
            _opf_whiten!(E, r, Li, h)
            E.set[r] = set
        end
        return nothing
    end
    Jr = Matrix{Float64}(undef, p, k)
    @inbounds for r in eachindex(ix)
        il = m.two ? ix[r] : 1
        for a in 1:p
            h[a] = y[a] - F[a, r]
            for c in 1:k
                Jr[a, c] = _opf_dF(m, P, a, c, il, z, r)
            end
        end
        _opf_whiten!(E, r, Li, h, Jr)
    end
    nothing
end

"The active set `S` (packed as `key`) among those of the series observed."
function _opf_set!(w::_OpfWork, m::_OpfModel, key::Vector{UInt64}, S, Li::Matrix{Float64})
    st = get(w.sets, key, nothing)
    if st === nothing
        length(w.sets) > 3000 && empty!(w.sets)
        st = _OpfSet(m, collect(Int, S))
        m.two || _opf_constant!(st, m, Li)
        w.sets[copy(key)] = st
    end
    st
end

# r = Li e
function _opf_whiten!(E::_OpfEval, r, Li, e)
    @inbounds for a in eachindex(e)
        s = 0.0
        for b in 1:a; s += Li[a, b] * e[b]; end
        E.r[a, r] = s
    end
    nothing
end
# r = Li e, J = Li Jr
function _opf_whiten!(E::_OpfEval, r, Li, e, Jr)
    p, k = size(Jr)
    @inbounds for a in 1:p
        s = 0.0
        for b in 1:a
            s += Li[a, b] * e[b]
        end
        E.r[a, r] = s
        for c in 1:k
            t = 0.0
            for b in 1:a
                t += Li[a, b] * Jr[b, c]
            end
            E.J[a, c, r] = t
        end
    end
    nothing
end

"""
Observables, Jacobian, side, margin and its gradient at the particles `ix` with shocks `z` (k, R), the solver's active set held
fixed (one-sided derivatives). `E.phi` is the objective (Inf where unsolved). `raw` (tests): a NamedTuple of preallocated
arrays `(obs, J, ok)` that receive the unwhitened observables and Jacobian.
"""
function _opf_eval!(E::_OpfEval, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix::AbstractVector{Int}, z::AbstractMatrix{Float64},
                    y::Vector{Float64}, Li::Matrix{Float64}; raw=nothing)
    h = w.h
    p, k, nw, R = m.p, m.k, m.nw, length(ix)
    _opf_room!(w, m, R)
    F = view(w.F, :, 1:R)
    W = view(w.W, :, 1:R)
    ok = fill(true, R)
    # regime: points that the batched guess-and-verify leaves open count as unsolved. They can still be drawn, and are then solved by the true transition.
    _opf_solve!(W, ok, w, m, P, ix, z)
    e = Vector{Float64}(undef, p)
    Jr = Matrix{Float64}(undef, p, k)
    kk = m.kk
    cv = zeros(kk, R)
    dcv = zeros(kk, k, m.two ? R : 0)                       # order 1: `D` of the sets
    fls = Vector{Bool}(undef, R)
    dq = zeros(nw)
    T = m.regime ? h.T : nw
    nb = nw ÷ T
    f1 = p + m.first[1]
    set = nothing
    key = w.key
    lastkey = zeros(UInt64, length(key))
    @inbounds for r in 1:R
        i = ix[r]
        il = m.two ? i : 1
        big = 1.0
        fill!(key, 0)
        for s in 1:nw
            x = W[s, r]
            big = max(big, abs(x))
            x != 0 && (key[(s-1)>>6+1] |= UInt64(1) << ((s - 1) & 63))
        end
        fl = false
        for b in 1:nb
            x = W[(b-1)*T+1, r]
            (m.regime ? abs(x) : x) > 1e-9 * big && (fl = true)
        end
        fls[r] = fl
        if set === nothing || key != lastkey
            set = _opf_set!(w, m, key, (s for s in 1:nw if W[s, r] != 0), Li)
            copyto!(lastkey, key)
        end
        st = set::_OpfSet
        S, nS = st.S, length(st.S)
        for a in 1:p
            s = F[a, r]
            for q in S
                s += m.V0o[a, q] * W[q, r]
            end
            e[a] = s
        end
        for j in 1:kk
            s = F[p+nw+j, r]
            for q in S
                s += m.Wcv0[j, q] * W[q, r]
            end
            cv[j, r] = s
        end
        if !m.regime
            if fl
                E.c[r] = W[1, r]
            else
                s = F[f1, r]
                for q in S
                    s += m.M[f1-p, q] * W[q, r]
                end
                E.c[r] = s
            end
        end
        if !m.two                                           # the derivatives are those of the set
            E.set[r] = st
            m.regime || for c in 1:k; E.b[c, r] = st.D[fl ? 1 : 2, c]; end
        end
        for c in 1:(m.two ? k : 0)
            for b in 1:nS
                dq[b] = _opf_dF(m, P, p + S[b], c, il, z, r)
            end
            for a in 1:p
                s = _opf_dF(m, P, a, c, il, z, r)
                for b in 1:nS
                    s += st.V[a, b] * dq[b]
                end
                Jr[a, c] = s
            end
            if m.regime
                for j in 1:kk
                    s = _opf_dF(m, P, p + nw + j, c, il, z, r)
                    for b in 1:nS
                        s += st.G[j, b] * dq[b]
                    end
                    dcv[j, c, r] = s
                end
            else
                s = fl ? 0.0 : _opf_dF(m, P, f1, c, il, z, r)
                g = fl ? 1 : 2
                for b in 1:nS
                    s += st.G[g, b] * dq[b]
                end
                E.b[c, r] = s
            end
        end
        if raw !== nothing
            raw.obs[:, r] = e; raw.J[:, :, r] = m.two ? Jr : Li \ st.J; raw.ok[r] = ok[r]
        end
        for a in 1:p
            e[a] = y[a] - e[a]
        end
        m.two ? _opf_whiten!(E, r, Li, e, Jr) : _opf_whiten!(E, r, Li, e)
        phi = 0.0
        for a in 1:p
            phi += 0.5 * E.r[a, r]^2
        end
        for a in 1:k
            phi += 0.5 * z[a, r]^2
        end
        E.phi[r] = (ok[r] && isfinite(phi)) ? phi : Inf
        E.fl[r] = fl
    end
    m.regime && Base.invokelatest(_opf_condition!, E, h.rg, cv, dcv, fls)::Nothing
    nothing
end

# Signed distance to OccBin's relax (binding columns) or bind condition and its gradient w.r.t. z
function _opf_condition!(E::_OpfEval, rg::RegimeOBC, cv::Matrix{Float64}, dcv::Array{Float64,3}, fl::Vector{Bool})
    ob = rg.ob
    cons = ob.cons[1]
    try
        _opf_distance!(E, cons.margin, copy(ob.ys), rg.cv, ob.ys, _ss_det(ob), ob.params, cv, dcv, fl)
    catch e
        e isa DomainError || rethrow()                               # a condition without a real value: NaN, one evaluation at a time
        slow = _OpfMargin(cons)
        _opf_distance!(E, slow, copy(ob.ys), rg.cv, ob.ys, _ss_det(ob), ob.params, cv, dcv, fl)
    end
end
struct _OpfMargin{C}; c::C; end
function (f::_OpfMargin)(z, params, yss, binding)
    ib = _truth(_call_now(f.c.bind, z, params, yss))
    eb = abs(Float64(_call_now(f.c.ebind, z, params, yss)))
    nb = ib ? -eb : eb
    f.c.relax === nothing && return binding ? -nb : nb
    binding || return nb
    ir = _truth(_call_now(f.c.relax, z, params, yss))
    er = abs(Float64(_call_now(f.c.erelax, z, params, yss)))
    ir ? -er : er
end
function _opf_distance!(E, margin::F, zl, cvi, ys, yss, params, cv, dcv, fl) where {F}
    kk, k = size(dcv)
    R, own = size(cv, 2), size(dcv, 3) > 0
    @inbounds for r in 1:R
        for (j, i) in enumerate(cvi)
            zl[i] = cv[j, r] + ys[i]
        end
        E.c[r] = margin(zl, params, yss, fl[r])::Float64
        for c in 1:k
            E.b[c, r] = 0.0
        end
        for (j, i) in enumerate(cvi)
            x = cv[j, r]
            zl[i] = (x + 1e-6) + ys[i]
            up = margin(zl, params, yss, fl[r])::Float64
            zl[i] = (x - 1e-6) + ys[i]
            dn = margin(zl, params, yss, fl[r])::Float64
            zl[i] = x + ys[i]
            g = (up - dn) / 2e-6
            if own
                for c in 1:k; E.b[c, r] += g * dcv[j, c, r]; end
            else
                D = E.set[r].D
                @simd for c in 1:k; E.b[c, r] += g * D[j, c]; end
            end
        end
    end
    nothing
end

# ------------------------------------------------------------------------------------------------ the proposal
# Cholesky factor of a small SPD matrix, in place (lower); false if not positive definite
function _opf_chol!(A::AbstractMatrix{Float64})
    n = size(A, 1)
    @inbounds for j in 1:n
        d = A[j, j]
        for k in 1:j-1
            d -= A[j, k]^2
        end
        d > 0 || return false
        d = sqrt(d)
        A[j, j] = d
        for i in j+1:n
            s = A[i, j]
            for k in 1:j-1
                s -= A[i, k] * A[j, k]
            end
            A[i, j] = s / d
        end
    end
    true
end
# S = (L L')^-1
function _opf_cholinv!(S, L, Li)
    n = size(L, 1)
    fill!(Li, 0.0)
    @inbounds for j in 1:n
        Li[j, j] = 1 / L[j, j]
        for i in j+1:n
            s = 0.0
            for k in j:i-1
                s += L[i, k] * Li[k, j]
            end
            Li[i, j] = -s / L[i, i]
        end
    end
    @inbounds for j in 1:n, i in 1:n
        s = 0.0
        for k in max(i, j):n
            s += Li[k, i] * Li[k, j]
        end
        S[i, j] = s
    end
    S
end

# Linearised problem at z: precision A, covariance S, gradient g, step d to the mode, margin there and its sd
struct _OpfGauss
    L::Matrix{Float64}
    Li::Matrix{Float64}
    S::Matrix{Float64}
    g::Vector{Float64}
    d::Vector{Float64}
    Sb::Vector{Float64}
end
_OpfGauss(k) = _OpfGauss(zeros(k, k), zeros(k, k), zeros(k, k), zeros(k), zeros(k), zeros(k))

"""
The linearised problem of column `r` of `E` at `z[:, zi]`: fills `G.g` (gradient), `G.d` (step to the mode), `G.Sb` = S b, `G.L` (Cholesky factor of the precision A = I + J'J, `NaN`
where it is not positive definite) and returns `(sqrt(b' S b), margin at the mode, d' A d, d' b)`. `K` shocks: straight-line code, as loops this short cost three times as much.
"""
_opf_gauss!(G::_OpfGauss, E::_OpfEval, r::Int, z::AbstractMatrix{Float64}, zi::Int, kv::Val) =
    isempty(E.set) ? _opf_gauss!(G, E, r, z, zi, kv, Val(false)) : _opf_gauss!(G, E, r, z, zi, kv, Val(true))
# `Own`: order 1, the factor and the Jacobian are those of the particle's set
@generated function _opf_gauss!(G::_OpfGauss, E::_OpfEval, r::Int, z::AbstractMatrix{Float64}, zi::Int, ::Val{K}, ::Val{Own}) where {K,Own}
    v(x, i...) = Symbol(x, :_, join(i, "_"))
    q = Expr[]
    sum_(terms) = isempty(terms) ? 0.0 : foldl((a, b) -> :($a + $b), terms)
    if Own
        for i in 1:K
            push!(q, :(s = z[$i, zi]), :(for w in 1:size(J, 1); s -= J[w, $i] * Er[w, r]; end), :($(v(:g, i)) = s))
        end
        append!(q, [:($(v(:l, i, j)) = L[$i, $j]) for j in 1:K for i in j:K])
        append!(q, [:($(v(:i, i)) = Ld[$i]) for i in 1:K])
    end
    Own || append!(q, [:($(v(:a, i, j)) = $(i == j ? 1.0 : 0.0)) for j in 1:K for i in j:K])
    Own || append!(q, [:($(v(:g, i)) = z[$i, zi]) for i in 1:K])
    Own || push!(q, quote
        for w in 1:size(J, 1)
            $([:($(v(:x, i)) = J[w, $i, r]) for i in 1:K]...)
            e = Er[w, r]
            $([:($(v(:a, i, j)) += $(v(:x, i)) * $(v(:x, j))) for j in 1:K for i in j:K]...)
            $([:($(v(:g, i)) -= $(v(:x, i)) * e) for i in 1:K]...)
        end
    end)
    for j in 1:(Own ? 0 : K)
        push!(q, :(x = $(foldl((a, b) -> :($a - $b), Any[v(:a, j, j); [:($(v(:l, j, m)) * $(v(:l, j, m))) for m in 1:j-1]]))))
        push!(q, :($(v(:l, j, j)) = x > 0 ? sqrt(x) : NaN), :($(v(:i, j)) = 1 / $(v(:l, j, j))))
        for i in j+1:K
            push!(q, :($(v(:l, i, j)) = $(foldl((a, b) -> :($a - $b), Any[v(:a, i, j); [:($(v(:l, i, m)) * $(v(:l, j, m))) for m in 1:j-1]])) * $(v(:i, j))))
        end
    end
    for (x, y) in ((:u, :g), (:w, :b))                     # u = A \ g, w = A \ b
        x === :w && append!(q, [:($(v(:b, i)) = Eb[$i, r]) for i in 1:K])
        for i in 1:K
            push!(q, :($(v(x, i)) = $(foldl((a, b) -> :($a - $b), Any[v(y, i); [:($(v(:l, i, m)) * $(v(x, m))) for m in 1:i-1]])) * $(v(:i, i))))
        end
        for i in K:-1:1
            push!(q, :($(v(x, i)) = $(foldl((a, b) -> :($a - $b), Any[v(x, i); [:($(v(:l, m, i)) * $(v(x, m))) for m in i+1:K]])) * $(v(:i, i))))
        end
    end
    append!(q, [:(G.g[$i] = $(v(:g, i))) for i in 1:K])
    append!(q, [:(G.d[$i] = -$(v(:u, i))) for i in 1:K])
    append!(q, [:(G.Sb[$i] = $(v(:w, i))) for i in 1:K])
    Own || append!(q, [:(G.L[$i, $j] = $(v(:l, i, j))) for j in 1:K for i in j:K])
    quote
        @inbounds begin
            $(Own ? :(st = E.set[r]; J = st.J; L = st.L; Ld = st.Ld) : :(J = E.J))
            Er, Eb = E.r, E.b
            $(q...)
            ss = $(sum_([:($(v(:w, i)) * $(v(:b, i))) for i in 1:K]))
            db = -$(sum_([:($(v(:u, i)) * $(v(:b, i))) for i in 1:K]))
            dd = $(sum_([:($(v(:u, i)) * $(v(:g, i))) for i in 1:K]))
            sqrt(max(ss, 1e-300)), E.c[r] + db, dd, db
        end
    end
end
_opf_cov!(G::_OpfGauss) = _opf_cholinv!(G.S, G.L, G.Li)

# log of the normal distribution function
_opf_logcdf(x) = x < 0 ? SpecialFunctions.logerfc(-x / sqrt(2.0)) - log(2.0) : log1p(-SpecialFunctions.erfc(x / sqrt(2.0)) / 2)

function _opf_put!(E::_OpfEval, zc, j, zt, Et::_OpfEval, s)
    @inbounds begin
        for a in axes(zc, 1)
            zc[a, j] = zt[a, s]
        end
        E.phi[j] = Et.phi[s]; E.fl[j] = Et.fl[s]; E.c[j] = Et.c[s]
        for a in axes(E.r, 1)
            E.r[a, j] = Et.r[a, s]
        end
        if isempty(E.set)
            for c in axes(E.J, 2), a in axes(E.J, 1)
                E.J[a, c, j] = Et.J[a, c, s]
            end
        else
            E.set[j] = Et.set[s]
        end
        for a in axes(E.b, 1)
            E.b[a, j] = Et.b[a, s]
        end
    end
    nothing
end

# For every particle of the block `ix` and side: log evidence (2, N), mean (k, 2, N), covariance (k, k, 2, N)
_opf_sides!(logZ, mean, cov, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix::UnitRange{Int}, y, Li, const_, iterations) =
    _opf_sides!(logZ, mean, cov, w, m, P, ix, y, Li, const_, iterations, Val(m.k))
function _opf_sides!(logZ, mean, cov, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix::UnitRange{Int}, y, Li, const_, iterations, kv::Val{k}) where {k}
    p, R = length(y), length(ix)
    ids = collect(ix)
    G = _OpfGauss(k)
    # mode without the bound: no model solutions needed
    z0 = zeros(k, R)
    E0, E, Et = get!(() -> ntuple(_ -> _OpfEval(p, k, R, m.two), 3), w.evals, (p, k, R))::NTuple{3,_OpfEval}
    for _ in 1:(m.two ? 3 : 1)
        _opf_base!(E0, w, m, P, ids, z0, y, Li)
        fill!(E0.b, 0.0); fill!(E0.c, 0.0)
        for r in 1:R
            _opf_gauss!(G, E0, r, z0, r, kv)
            for a in 1:k
                z0[a, r] += G.d[a]
            end
        end
    end
    _opf_eval!(E0, w, m, P, ids, z0, y, Li)
    zt = zeros(k, R)
    stuck = findall(!isfinite, E0.phi)                               # no model solution there: start closer to zero shocks
    for frac in (0.5, 0.25, 0.0)
        isempty(stuck) && break
        for (s, r) in enumerate(stuck), a in 1:k
            zt[a, s] = z0[a, r] * frac
        end
        _opf_eval!(Et, w, m, P, ids[stuck], view(zt, :, 1:length(stuck)), y, Li)
        for (s, r) in enumerate(stuck)
            isfinite(Et.phi[s]) && _opf_put!(E0, z0, r, zt, Et, s)
        end
        stuck = [r for (s, r) in enumerate(stuck) if !isfinite(Et.phi[s])]
    end
    best = copy(E0.phi)                                              # smallest objective seen
    zc = zeros(k, R)
    for side in 1:2
        binding = side == 2
        copyto!(zc, z0)
        for f in fieldnames(_OpfEval)
            copyto!(getfield(E, f), getfield(E0, f))
        end
        have = [E.fl[r] == binding && isfinite(E.phi[r]) for r in 1:R]
        # start on this side: move across the bound, in the metric of the linearised problem
        todo = Int[]
        for r in 1:R
            (!have[r] && isfinite(E.phi[r])) || continue             # no mass there: squared distance to the bound under the prior
            nb = 0.0
            for a in 1:k
                nb += E.b[a, r]^2
            end
            dist = abs(E.c[r]) / max(sqrt(nb), 1e-300)
            0.5 * dist^2 < best[r] + 20 && push!(todo, r)
        end
        for push_ in (0.1, 0.5, 2.0, 5.0)
            isempty(todo) && break
            nt = 0
            for r in todo
                s, = _opf_gauss!(G, E, r, zc, r, kv)
                fac = (E.c[r] / s + push_) / s
                bad = false
                for a in 1:k
                    x = zc[a, r] - G.Sb[a] * fac
                    (isfinite(x) && abs(x) <= 40) || (bad = true)
                    zt[a, nt+1] = x
                end
                bad && continue
                nt += 1
                todo[nt] = r
            end
            resize!(todo, nt)
            isempty(todo) && break
            _opf_eval!(Et, w, m, P, ids[todo], view(zt, :, 1:nt), y, Li)
            for (s, r) in enumerate(todo)
                isfinite(Et.phi[s]) || continue
                _opf_put!(E, zc, r, zt, Et, s)
                Et.fl[s] == binding && (have[r] = true)
            end
            # only the solved points still on the wrong side are pushed further; a point without a solution is given up
            todo = [r for (s, r) in enumerate(todo) if isfinite(Et.phi[s]) && Et.fl[s] != binding]
        end
        # constrained Gauss-Newton on this side
        act = findall(have)
        alpha = ones(R)
        conv = falses(R)
        for _ in 1:iterations
            isempty(act) && break
            nt = 0
            for r in act
                s, cm, dd, db = _opf_gauss!(G, E, r, zc, r, kv)
                lift = max(0.02 * s - cm, 0.0) / (s * s)
                for a in 1:k
                    G.d[a] += G.Sb[a] * lift
                end
                len2 = dd + 2 * lift * db + (lift * s)^2             # d' A d of the lifted step
                len2 < 0.02 && (conv[r] = true)
                (len2 >= 0.02 && alpha[r] > 0.02) || continue
                nt += 1
                act[nt] = r
                for a in 1:k
                    zt[a, nt] = zc[a, r] + alpha[r] * G.d[a]
                end
            end
            resize!(act, nt)
            isempty(act) && break
            _opf_eval!(Et, w, m, P, ids[act], view(zt, :, 1:nt), y, Li)
            for (s, r) in enumerate(act)
                if Et.phi[s] < E.phi[r] && Et.fl[s] == binding
                    _opf_put!(E, zc, r, zt, Et, s)
                    alpha[r] = min(1.0, 2 * alpha[r])
                else
                    alpha[r] *= 0.35
                end
            end
        end
        for r in 1:R
            have[r] || continue
            best[r] = min(best[r], E.phi[r])
            s, cm = _opf_gauss!(G, E, r, zc, r, kv)
            C, L = m.two ? (_opf_cov!(G), G.L) : (E.set[r].C, E.set[r].L)
            delta = cm / s
            lPhi = _opf_logcdf(delta)
            gain = 0.0
            for i in 1:k, j in 1:k
                gain += 0.5 * G.g[i] * C[i, j] * G.g[j]
            end
            logdetS = 0.0
            for i in 1:k
                logdetS -= 2 * log(L[i, i])
            end
            lz = -E.phi[r] + (conv[r] ? gain + lPhi : 0.0) + 0.5 * logdetS
            lam = exp(-0.5 * delta^2 - 0.5 * _SF_LOG2PI - lPhi)
            shr = clamp(lam * (lam + delta), 0.0, 0.999)
            fin = isfinite(lz)
            t = ids[r]
            for a in 1:k
                x = conv[r] ? zc[a, r] + G.d[a] + G.Sb[a] * (lam / s) : zc[a, r]     # not converged: around the best point found
                isfinite(x) || (fin = false)
                mean[a, side, t] = x
            end
            if fin
                logZ[side, t] = lz + const_
                for i in 1:k, j in 1:k
                    cov[i, j, side, t] = conv[r] ? C[i, j] - G.Sb[i] * G.Sb[j] * (shr / (s * s)) : C[i, j]
                end
            else
                for i in 1:k
                    mean[i, side, t] = 0.0
                end
            end
        end
    end
    nothing
end

"Shocks of the particles `cols` from component `comp` of their ancestor's mixture, with their log densities under the prior (`lp`) and the mixture (`lq_`)."
function _opf_draw!(z, lp, lq_, bad, cols, anc, comp, mean_, cov_, mix, eta, chi, dof::Float64, scale::Float64)
    k = size(z, 1)
    L, ld, lq, e = zeros(k, k, 2), zeros(2), zeros(3), zeros(k)
    cg = isfinite(dof) ? SpecialFunctions.loggamma(0.5 * (dof + k)) - SpecialFunctions.loggamma(0.5 * dof) - 0.5 * k * log(dof * pi) : 0.0
    sc = scale^2
    @inbounds for n in cols
        a = anc[n]
        for c in 1:2                                     # Cholesky factors of the two covariances
            x = 0.0
            for j in 1:k
                d = cov_[j, j, c, a] * sc
                for q in 1:j-1
                    d -= L[j, q, c]^2
                end
                d > 0 || (bad[n] = true; d = NaN)
                d = sqrt(d)
                L[j, j, c] = d
                x += log(d)
                for i in j+1:k
                    s = cov_[i, j, c, a] * sc
                    for q in 1:j-1
                        s -= L[i, q, c] * L[j, q, c]
                    end
                    L[i, j, c] = s / d
                end
            end
            ld[c] = x
        end
        c = comp[n]
        if c < 3
            sq = sqrt(chi[n])
            for i in 1:k
                s = mean_[i, c, a]
                for j in 1:i
                    s += L[i, j, c] * (eta[j, n] / sq)
                end
                z[i, n] = s
            end
        end
        s = 0.0
        for i in 1:k
            s += z[i, n]^2
        end
        lp[n] = -0.5 * s - 0.5 * k * _SF_LOG2PI
        lq[3] = log(mix[3, a]) + lp[n]
        for c in 1:2
            e2 = 0.0
            for i in 1:k
                s = z[i, n] - mean_[i, c, a]
                for j in 1:i-1
                    s -= L[i, j, c] * e[j]
                end
                e[i] = s / L[i, i, c]
                e2 += e[i]^2
            end
            dens = isfinite(dof) ? cg - ld[c] - 0.5 * (dof + k) * log1p(e2 / dof) : -0.5 * e2 - ld[c] - 0.5 * k * _SF_LOG2PI
            lq[c] = log(mix[c, a]) + dens
        end
        mx = max(lq[1], lq[2], lq[3])
        lq_[n] = mx + log(exp(lq[1] - mx) + exp(lq[2] - mx) + exp(lq[3] - mx))
    end
    nothing
end

function _opf_systematic(p::Vector{Float64}, u::Float64, N::Int)
    c = cumsum(p)
    total = c[end]
    c ./= total
    [min(searchsortedlast(c, (u + i) / N) + 1, length(p)) for i in 0:N-1]
end

"The random numbers of period t (from 0): the systematic-resampling uniform, normals (k, N), chi-square / dof (N,) and the components' uniform."
const _PfDraws = Tuple{Float64,Matrix{Float64},Vector{Float64},Float64}
function draws_particle(d::FilterDraws, t, k, dof)
    haskey(d.cache, :keep_particle) || return _draws_particle(d, t, k, dof)       # (kept for estimation: `_sim_particle`)
    get!(() -> _draws_particle(d, t, k, dof), d.cache, (:particle, t, k, dof))::_PfDraws
end
function _draws_particle(d::FilterDraws, t, k, dof)
    rng = _sf_rng(d.seed, 7, t)
    u0 = rand(rng)
    eta = randn(rng, k, d.N)
    chi = isfinite(dof) ? Float64[_sf_chi(rng, dof) for _ in 1:d.N] : ones(d.N)
    u0, eta, chi, rand(rng)
end
function draws_particle(d::InjectedDraws, t, k, dof)
    u = d.pf[t]
    u[1]::Float64, u[2]::Matrix{Float64}, u[3]::Vector{Float64}, length(u) > 3 ? u[4]::Float64 : nothing
end

# The normals of `sf_initial` moved to their distribution given the first observations (`_opf_guided_start`)
struct _StartDraws{D<:SFDraws} <: SFDraws
    N::Int
    draws::D
    S0::Matrix{Float64}
    S::Vector{Matrix{Float64}}
    W::Matrix{Float64}
end
draws_initial(d::_StartDraws, dim) = draws_initial(d.draws, dim) .+ d.S0' * d.W
draws_burnin(d::_StartDraws, t, nx) = draws_burnin(d.draws, t, nx) .+ d.S[t+1]' * d.W

# longest spell at the bound and largest number of spells in the proposal of the start; components with a smaller share are left out
const _START_SPELLS, _START_COUNT, _START_SMALL = 60, 8, 0.002
const _START_ZERO = 750.0                    # exp(-750) is zero
const _START_PAIRS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)

"""
First-order rules of the observables `r` (declaration indices) in the first period with data, as functions of the variables of the period before (deviations from their
mean `m`) and of the shocks: `(c, Zy (p, n), Zu (p, n_exo), effect of the bound)`. The first is the model without the bound; the others have the bound binding from this
period on for k periods, where the model is linear too: the wedges of those periods solve q_S + M_SS w_S = 0 and the others are zero. Several constraints: each of them
alone, and every pair for the lengths `_START_PAIRS`. `effect`: `(a, Ay, Au)`, the bound's part of the rule. `cov`: covariance of the state variables (for the products
of the states at order 2).
"""
function _start_rules(tr::NewsTransition, r::Vector{Int}, cov::Matrix{Float64}, m::Vector{Float64})
    h = tr.h
    n, nk2 = h.n, h.order == 2 ? h.ns^2 : 0
    Fy = zeros(n, n)
    Fy[:, h.sv] = h.ghx
    c, Zy, Zu = m[r], Fy[r, :], h.ghu[r, :]
    p = length(r)
    out = [(c=c, Zy=Zy, Zu=Zu, a=zeros(p), Ay=zeros(p, n), Au=zeros(p, h.nx))]
    # the gaps q0 + Gy y + Gk vec(products of the states) of the wedge equations (as in `_OpfModel`), equation and wedge of constraint block b in period t
    if h isa ObcHORegime
        rg = h.rg
        T, of, M = h.T, rg.jb, rg.R
        rr = [(b - 1) * h.N + t for b in 1:h.nb for t in 1:T]
        Gy, Gk, q0 = h.Gall[rr, 1:n], h.Gall[rr, n+1:n+nk2], h.c0all[rr]
        for b in 1:h.nb, t in 1:T; q0[(b-1)*T+t] += rg.alt_rows[b, end]; end
        first_ = [(b - 1) * T + 1 for b in 1:h.nb]
        lag, aJ = rg.alt_rows[:, 1:n], rg.alt_rows[:, 3n+1:3n+h.nx]
        eqn = (b, t) -> (b - 1) * T + t
    else
        T, of, M = h.nT ÷ h.nc, collect(1:h.nc), h.sys.M
        Gy, Gk, q0 = h.Q1, h.order == 2 ? h.Qw : zeros(h.NR, 0), copy(h.qc)
        first_ = h.rows[1, :]
        lag, aJ = h.aC, h.aJ
        eqn = (b, t) -> h.rows[t, b]
    end
    V0 = _engine_V0(h)[r, :]
    q0 .+= Gy * m
    nk2 > 0 && (q0 .+= Gk * vec(cov))
    Qy, Qu = Gy * Fy, Gy * h.ghu
    q0[first_] .+= lag * m
    Qy[first_, :] .+= lag
    Qu[first_, :] .+= aJ
    top = min(T, _START_SPELLS)
    spells = [Dict(j => k) for j in 1:h.nc for k in 1:top]
    append!(spells, [Dict(a => i, b => k) for a in 1:h.nc for b in a+1:h.nc for i in _START_PAIRS for k in _START_PAIRS if max(i, k) <= top])
    for spell in spells
        S = [(b - 1) * T + t for (b, j) in enumerate(of) if haskey(spell, j) for t in 1:spell[j]]
        E = [eqn(b, t) for (b, j) in enumerate(of) if haskey(spell, j) for t in 1:spell[j]]
        F = lu(M[S, S]; check=false)
        issuccess(F) || continue
        K = -(V0[:, S] / F)                                     # effect of the gaps on the observables
        a, Ay, Au = K * q0[E], K * Qy[E, :], K * Qu[E, :]
        all(isfinite, a) && all(isfinite, Ay) && all(isfinite, Au) && push!(out, (c=c .+ a, Zy=Zy .+ Ay, Zu=Zu .+ Au, a=a, Ay=Ay, Au=Au))
    end
    out
end

"The mean of the start (all variables, deviations from the deterministic steady state)."
function _start_mean(tr::NewsTransition)
    h = tr.h
    h.order == 2 || return zeros(h.n)
    c2 = 0.5 .* (h.ghxx * vec(tr.P0s) .+ h.ghuu * vec(h.Sigma)) .+ h.cst2
    h.ns == 0 ? c2 : c2 .+ h.ghx * ((I - h.ghx[h.sv, :]) \ c2[h.sv])
end

# A linear model behind the start: data, constant, effect of last period's variables and of the shocks, the bound's part of these three, noise, log prior share, and
# `M`: the data as functions of the period's variables (observed ones, then states), `nothing` where they are the observed ones
const _StartModel = @NamedTuple{y::Vector{Float64}, c::Vector{Float64}, Zy::Matrix{Float64}, Zu::Matrix{Float64}, a::Vector{Float64}, Ay::Matrix{Float64},
                                Au::Matrix{Float64}, noise::Matrix{Float64}, extra::Float64, M::Union{Nothing,Matrix{Float64}}}

"One model for each rule of `_start_rules`; with `psi` (the late series after the first period with data) two, with its values and, with the share `eps`, without."
function _start_models(trans::NewsTransition, y::Vector{Float64}, r::Vector{Int}, now::Matrix{Float64}, m::Vector{Float64}, Ho::Matrix{Float64},
                       psi::Union{Nothing,_AheadPsi}, eps::Float64)
    out = _StartModel[]
    if psi === nothing
        for q in _start_rules(trans, r, now, m)
            push!(out, (y=y, c=q.c, Zy=q.Zy, Zu=q.Zu, a=q.a, Ay=q.Ay, Au=q.Au, noise=Ho, extra=0.0, M=nothing))
        end
        return out
    end
    sv = trans.h.sv
    p, k = length(y), length(psi.y)
    M, noise = zeros(p + k, p + length(sv)), zeros(p + k, p + k)
    M[1:p, 1:p], M[p+1:end, p+1:end] = Matrix{Float64}(I, p, p), psi.C
    noise[1:p, 1:p], noise[p+1:end, p+1:end] = Ho, psi.V
    both = vcat(y, psi.y .+ psi.C * m[sv])
    for q in _start_rules(trans, vcat(r, sv), now, m)
        push!(out, (y=both, c=M * q.c, Zy=M * q.Zy, Zu=M * q.Zu, a=M * q.a, Ay=M * q.Ay, Au=M * q.Au, noise=noise, extra=log1p(-eps), M=M))
        eps > 0 && push!(out, (y=y, c=q.c[1:p], Zy=q.Zy[1:p, :], Zu=q.Zu[1:p, :], a=q.a[1:p], Ay=q.Ay[1:p, :], Au=q.Au[1:p, :], noise=Ho,
                               extra=log(eps) + psi.blind, M=nothing))
    end
    out
end

"""
A stated state of period 0 (`NewsTransition.start`) `gap` periods later, without shocks: the means of the first-order and the second-order part, and what the square of the first
adds in the next period (order 2). `m`: `_start_mean`.
"""
function _start_moved(tr::NewsTransition, gap::Int, m::Vector{Float64})
    h, two = tr.h, tr.h.order == 2
    a1, a2 = copy(tr.start::Vector{Float64}), zeros(tr.h.n)
    bend(a) = two ? 0.5 .* (h.ghxx * vec(a[h.sv] * a[h.sv]')) : zeros(h.n)
    for _ in 1:gap
        two && (a2 = m .+ h.ghx * (a2 .- m)[h.sv] .+ bend(a1))
        a1 = h.ghx * a1[h.sv]
    end
    a1, a2, bend(a1)
end

"""
    _opf_guided_start(trans, draws, Y, H, rows, defensive; threads=1, ahead=nothing) -> (X, log weights, log of their sum) or nothing

Particles for the period before the sample, chosen with the first observations in view (pydyn's `obc_pf._guided_start`). The unconditional distribution of persistent
states is many times wider than one period's shocks, so that with several observed series hardly any draw from it is near the data, and the likelihood of the first period,
a mean over these few, comes out far too low whatever the number of particles.

`sf_initial` makes a particle from independent standard normals xi: the first-order states one or (order 2) `burnin` periods earlier and the shocks since. In a linear
model of the first period with data, y = c + C xi + noise, noise ~ N(0, V). So p(xi | y) is normal, and p(xi | y) / p(xi) = N(y; c + C xi, V) / N(y; c, C C' + V) by Bayes'
rule: only the p predicted observables matter, however long xi is. The model without the bound is one such model. If the sample starts at the bound it points to the wrong
states, so there is one linear model for each length of the spell in that period (`_start_rules`). Their shares are the evidence of each, times a penalty where the
solution at the model's best point is not the one with that spell. A share `defensive` comes from p(xi) itself, and the weights are p(xi) over the density of the whole
mixture: exact whatever the shares and the quality of the linear models.

`ahead` (an `_Ahead`): the values of other series that arrive later join the first data, as functions of that period's states (psi). They come with the two parts of
psi: a second model for each rule leaves them out. `Qs`: the shocks' covariance matrix of every period of the sample, if they differ. `nothing` (the plain start): a burn-in with the bound, nothing observed, no state variables.
"""
function _opf_guided_start(trans::NewsTransition, draws::SFDraws, Y::Matrix{Float64}, H::Matrix{Float64}, rows::Vector{Int}, defensive::Float64; threads::Int=1,
                           ahead::Union{Nothing,_Ahead}=nothing, Qs::Union{Nothing,Vector{Matrix{Float64}}}=nothing)
    h = trans.h
    t1 = findfirst(t -> any(isfinite, view(Y, :, t)), axes(Y, 2))
    (t1 === nothing || trans.obc_burnin > 0 || h.ns == 0) && return nothing
    n, N, sv, gap = h.n, draws.N, h.sv, t1 - 1                                   # gap: periods without data before the first observation
    o = findall(isfinite, view(Y, :, t1))
    y, Ho = Y[o, t1], H[o, o]
    first_, scale = h.order == 2 ? max(trans.burnin, 1) : 1, trans.initial_scale
    root = _sf_sym_root(h.Sigma)
    m, r = _start_mean(trans), rows[o] .- (trans.blocks - 1) * n
    gu = h.ghu * root
    # covariance of all variables in the period before the first data, and the part of it that later shocks add (periods without data)
    cov, late = scale^2 .* (h.ghx * trans.P0s * h.ghx' .+ gu * gu'), zeros(n, n)
    for t in 1:gap
        g1 = Qs === nothing ? gu : h.ghu * _sf_sym_root(Qs[t])
        cov, late = h.ghx * cov[sv, sv] * h.ghx' .+ g1 * g1', h.ghx * late[sv, sv] * h.ghx' .+ g1 * g1'
    end
    Q1 = Qs === nothing ? h.Sigma : Qs[t1]                                       # of the first period with data
    root1 = Qs === nothing ? root : _sf_sym_root(Q1)
    now = h.ghxs * cov[sv, sv] * h.ghxs' .+ (Qs === nothing ? h.SigS : h.ghus * Q1 * h.ghus')
    psi = ahead === nothing ? nothing : _ahead_at(ahead, t1)                     # values of other series that arrive later
    # filter_initial_state: the means of the two parts of last period's variables, the distance of their sum from `m`, and the curvature
    a1, a2, bend = trans.start === nothing ? (zeros(n), h.order == 2 ? m : zeros(n), zeros(n)) : _start_moved(trans, gap, m)
    off = trans.start === nothing ? zeros(n) : a1 .+ a2 .- m
    trans.start === nothing || h.order == 1 || (b = h.ghxs * a1[sv]; now = now .+ b .* b')
    models = _start_models(trans, y, r, now, m, Ho, psi, ahead === nothing ? 0.0 : ahead.eps)
    K = length(models)
    X, U, ev, bounds, Vs, es = zeros(sf_dim(trans), K), zeros(h.nx, K), zeros(K), Vector{Float64}[], Matrix{Float64}[], Vector{Float64}[]
    for (i, q) in enumerate(models)
        Zr = q.Zu * root1
        V = q.noise .+ Zr * Zr'
        e = q.y .- q.c
        trans.start === nothing || (e = e .- q.Zy * off .- (q.M === nothing ? bend[r] : q.M * bend[vcat(r, sv)]))
        S = Symmetric(q.Zy * cov * q.Zy' .+ V)
        F = cholesky(S; check=false)
        issuccess(F) || return nothing
        g = F \ e
        dy, u = off .+ cov * (q.Zy' * g), Q1 * (q.Zu' * g)                   # best point: last period's variables, shocks
        ev[i] = -0.5 * (dot(e, g) + logdet(F)) + q.extra
        push!(bounds, q.a .+ q.Ay * dy .+ q.Au * u)
        push!(Vs, V); push!(es, e)
        X[1:n, i] = dy .- off .+ a1
        h.order == 2 && (X[n+1:2n, i] = a2)
        X[end-n+1:end, i] = m .+ dy
        U[:, i] = u
    end
    # is the bound's effect at the best point the one of this spell?
    if K > 1
        fit_, ev = ev, fill(-Inf, K)
        asked, least = falses(K), maximum(fit_) - _START_ZERO
        while true                                                # a penalty only lowers `ev`: rules this far below the best have a share of exactly zero. Not solved:
            ask = [i for i in 1:K if !asked[i] && fit_[i] >= least]      # with the bound far out of reach their points are extreme and need the integer programme
            isempty(ask) && break
            Xn, _, failed = sf_step(trans, X[:, ask], U[:, ask]; threads=threads)
            orow = (trans.blocks - 2) * n
            for (c, i) in enumerate(ask)
                M = models[i].M
                d = (M === nothing ? Xn[orow.+r, c] : M * Xn[orow.+vcat(r, sv), c]) .- bounds[i]
                ev[i] = failed[c] || !all(isfinite, d) ? -Inf : fit_[i] - 0.5 * dot(d, Symmetric(Vs[i]) \ d)
                asked[i] = true
            end
            least = maximum(ev) - _START_ZERO
        end
        any(isfinite, ev) || (ev[1] = 0.0)
    end
    share = exp.(ev .- maximum(ev))
    share ./= sum(share)
    keep = sort(sortperm(-share; alg=MergeSort)[1:min(K, _START_COUNT)])
    keep = [i for i in keep if share[i] > _START_SMALL]
    share = share[keep] ./ sum(share[keep])
    K = length(keep)
    # C xi of every component, whitened (V = 1), period by period: S0 for the states at the beginning, S[t] for the shocks of period t
    at = cumsum(vcat(0, [length(es[q]) for q in keep]))                          # component i: the rows at[i] + 1 to at[i + 1]
    D, S, E = zeros(at[end], n), Vector{Matrix{Float64}}(undef, first_), Vector{Float64}[]
    for (i, q) in enumerate(keep)
        Zy = models[q].Zy
        Li = inv(cholesky(Symmetric(Vs[q] .+ Zy * late * Zy')).L)
        D[at[i]+1:at[i+1], :] = scale .* (Li * Zy)
        push!(E, Li * es[q])
    end
    for _ in 1:gap
        D2 = zeros(at[end], n)
        D2[:, sv] = D * h.ghx
        D = D2
    end
    S[first_] = D * gu
    Ds = D * h.ghx
    Gr = h.ghus * root
    for t in first_-1:-1:1
        S[t] = Ds * Gr
        Ds = Ds * h.ghxs
    end
    S0 = Ds * _sf_start_root(trans.P0s)
    cross = S0 * S0'
    fit = S0 * draws_initial(draws, h.ns)
    for t in 1:first_
        mul!(cross, S[t], S[t]', 1.0, 1.0)
        mul!(fit, S[t], draws_burnin(draws, t - 1, h.nx), 1.0, 1.0)
    end
    # which particle comes from which component: fixed numbers, the unconditional distribution first
    own = clamp(round(Int, defensive * N), 1, N - 1)
    ends = own .+ vcat(0, round.(Int, cumsum(share) .* (N - own)))
    ends[end] = N
    W, half = zeros(at[end], N), zeros(K)                                        # half: log normalising constants of the density ratios
    for i in 1:K
        a, j = at[i]+1:at[i+1], ends[i]+1:ends[i+1]
        lam, Q = eigen(Symmetric(cross[a, a]))
        lam = max.(lam, 0.0)
        q = 1 ./ sqrt.(1 .+ lam)
        # z -> m + (I + S'S)^(-1/2) z = z + S'W, with S of low rank
        W[a, j] = (Q .* (-q ./ (1 .+ 1 ./ q))') * (Q' * fit[a, j]) .+ (Q ./ (1 .+ lam)') * (Q' * E[i])
        g = Q' * E[i]
        half[i] = 0.5 * (sum(log1p, lam) + sum(g .* g ./ (1 .+ lam)))
    end
    X = sf_initial(trans, _StartDraws(N, draws, S0, S, W); threads=threads)
    mul!(fit, cross, W, 1.0, 1.0)                                                # C xi of the particles drawn
    lw = Vector{Float64}(undef, N)
    for c in 1:N
        mix = log(own / N)
        for i in 1:K
            count_ = ends[i+1] - ends[i]
            count_ > 0 || continue
            s2 = 0.0
            for b in eachindex(E[i]); s2 += (E[i][b] - fit[at[i]+b, c])^2; end
            mix = _sf_logaddexp(mix, log(count_ / N) + half[i] - 0.5 * s2)
        end
        lw[c] = -mix - log(N)
    end
    top = maximum(lw)
    tot = top + log(sum(x -> exp(x - top), lw))
    X, lw .- tot, tot
end

# What the periods of one filter share: the model and data, the settings, the draws and the work space
struct _OpfRun{TR<:NewsTransition,H,D<:SFDraws}
    trans::TR
    Y::Matrix{Float64}
    H::Matrix{Float64}
    rows::Vector{Int}
    B::Vector{Matrix{Float64}}                                       # the different bases of the shocks,
    which::Vector{Int}                                               # which of them holds in each period,
    Qs::Union{Nothing,Vector{Matrix{Float64}}}                       # and with heteroskedastic_filter the shocks' covariance matrix of every period
    N::Int
    k::Int
    defensive::Float64
    blind::Float64
    dof::Float64
    scale::Float64
    iterations::Int
    threads::Int
    draws::D
    works::Vector{_OpfWork{H}}
    models::Dict{Vector{Int},Tuple{_OpfModel{H},_OpfParticles}}      # by the basis and the series observed
    wide::Dict{Vector{Int},_OpfModel{H}}                             # ... with the state variables as further observables (look-ahead)
    room::Dict{Int,_OpfParticles}                                    # ... and room for their particles, by the number of rows
    logZ::Matrix{Float64}
    mean::Array{Float64,3}
    cov::Array{Float64,4}
end

"The particles after a period: carried rows, normalised log weights, and the log of the sum that the starting weights had until it is part of a period's likelihood."
struct _OpfState
    X::Matrix{Float64}
    lW::Vector{Float64}
    log_start::Float64
end

_opf_result(trans, Y, dim::Int=sf_dim(trans)) = (T = size(Y, 2); ObcPFResult(0.0, zeros(T), Matrix{Float64}(undef, T, dim), zeros(T), zeros(T), 0, Tuple{Int,Int}[], trans, Float64[], Y,
                                                     zeros(T), zeros(T), Float64[], Tuple{Int,Int}[]))

"The particles before the sample; with `psi` their weights contain psi of the start."
_opf_begin(c::_OpfRun, guided_start::Bool, psi::Union{Nothing,_Ahead}) = _opf_begin_(c, guided_start, psi, c.Qs)
function _opf_begin_(c, guided_start::Bool, psi::Union{Nothing,_Ahead}, Qs::Union{Nothing,Vector{Matrix{Float64}}}=nothing)
    start = guided_start ? _opf_guided_start(c.trans, c.draws, c.Y, c.H, c.rows, c.defensive; threads=c.threads, ahead=psi, Qs=Qs) : nothing
    X, lW, log_start = start === nothing ? (sf_initial(c.trans, c.draws; threads=c.threads), fill(-log(c.N), c.N), 0.0) : start
    if psi !== nothing
        lW = lW .+ _ahead_logpsi(psi, 0, X)
        total = _opf_logsum(lW)
        lW, log_start = lW .- total, log_start + total
    end
    _OpfState(X, lW, log_start)
end
_opf_logsum(a::Vector{Float64}) = (top = maximum(a); isfinite(top) ? top + log(sum(x -> exp(x - top), a)) : -Inf)

# the model of the search in a period with a pending series: psi's values are further observations
function _opf_ahead_model(c::_OpfRun, which::Int, o::Vector{Int}, a::_Ahead, r::_AheadPsi)
    base = get!(() -> _OpfModel(c.trans, vcat(c.rows[o], a.rows), c.B[which]), c.wide, vcat(which, o))
    m = _opf_extend(base, length(o), r.D, a.mean)
    P = get!(() -> _OpfParticles(m, c.N), c.room, m.nr)
    m, m.two ? P : _OpfParticles(P.F0, reshape(copy(m.FL0), m.nr, m.k, 1))
end

"""
The periods `first_` to `last_` from the particles `st`: the state after them, or `nothing` (all weights zero). With `psi` the weights contain psi, and only the sum of
`res.lik` over the stretch is a likelihood.
"""
function _opf_periods!(res::ObcPFResult, c::_OpfRun, first_::Int, last_::Int, st::_OpfState, psi::Union{Nothing,_Ahead})
    trans, Y, rows, N, k, nt = c.trans, c.Y, c.rows, c.N, c.k, c.threads
    defensive, blind, logZ, mean_, cov_ = c.defensive, c.blind, c.logZ, c.mean, c.cov
    X, lW, first_period = st.X, st.lW, st.log_start
    before = psi === nothing ? Float64[] : _ahead_logpsi(psi, first_ - 1, X)      # log psi of the period before
    for t in first_:last_
        u0, eta, chi, u1 = draws_particle(c.draws, t - 1, k, c.dof)  # the same draws at every parameter vector
        o = findall(isfinite, view(Y, :, t))
        which = c.which[t]
        B = c.B[which]
        later = psi === nothing || t <= psi.gap ? nothing : _ahead_at(psi, t)     # (before the first data nothing is resampled)
        local lw, failed, flags, z
        if isempty(o) && later === nothing
            z = eta
            X, flags, failed = sf_step(trans, X, B * eta; threads=nt)
            lw = psi === nothing ? copy(lW) : lW .- before
        else
            Li = Matrix(inv(cholesky(Symmetric(c.H[o, o])).L))
            y = Y[o, t]
            local m, P
            if later === nothing
                key = vcat(which, o)
                m, P = get!(() -> (md = _OpfModel(trans, rows[o], B); (md, _OpfParticles(md, N))), c.models, key)
                target, whiten = y, Li
                foreach(w -> (w.sets = get!(() -> Dict{Vector{UInt64},_OpfSet}(), w.store, key)), c.works)
            else
                m, P = _opf_ahead_model(c, which, o, psi, later)
                target, whiten = vcat(y, later.e), Matrix{Float64}(I, m.p, m.p)
                whiten[1:length(o), 1:length(o)] = Li
                foreach(w -> (w.sets = Dict{Vector{UInt64},_OpfSet}()), c.works)
            end
            fill!(logZ, -Inf); fill!(mean_, 0.0); fill!(cov_, 0.0)
            for n in 1:N, side in 1:2, i in 1:k
                cov_[i, i, side, n] = 1.0
            end
            logdet_ = isempty(o) ? 0.0 : sum(log, diag(Li))
            const_ = logdet_ - 0.5 * length(target) * _SF_LOG2PI
            _opf_search!(c, m, P, X, target, whiten, const_)
            lev = [_sf_logaddexp(logZ[1, n], logZ[2, n]) for n in 1:N]
            mix = zeros(3, N)
            for n in 1:N
                if !isfinite(lev[n])
                    mix[3, n] = 1.0
                else
                    mix[1, n] = exp(logZ[1, n] - lev[n]) * (1 - defensive)
                    mix[2, n] = exp(logZ[2, n] - lev[n]) * (1 - defensive)
                    mix[3, n] = defensive
                end
            end
            W = exp.(lW)
            res.unguided[t] = sum(W[n] for n in 1:N if !isfinite(lev[n]); init=0.0)
            a1 = psi === nothing ? lW .+ lev : lW .- before .+ lev
            top = maximum(a1)
            pi_ = if isfinite(top)
                weight = exp.(a1 .- top)
                (1 - blind) .* weight ./ sum(weight) .+ blind .* W
            else
                copy(W)
            end
            anc, comp = _opf_choose(pi_, mix, u0, u1)
            z = copy(eta)
            lq_, lp = zeros(N), zeros(N)
            bad = zeros(Bool, N)
            _opf_draw_all!(c, z, lp, lq_, bad, anc, comp, mix, eta, chi)
            any(bad) && throw(EnKFError("period $t: a proposal covariance of the particle filter is not positive definite", :singular, t))
            X, flags, failed = sf_step(trans, X[:, anc], B * z; threads=nt)
            resid = Li * (y .- X[rows[o], :])
            cly = -0.5 * length(o) * _SF_LOG2PI + logdet_
            lw = Vector{Float64}(undef, N)
            for n in 1:N
                a = anc[n]
                s2 = 0.0
                for i in axes(resid, 1)
                    s2 += resid[i, n]^2
                end
                lw[n] = lW[a] - log(pi_[a]) - 0.5 * s2 + cly + lp[n] - lq_[n] - log(N)
            end
            if psi !== nothing
                for n in 1:N
                    lw[n] -= before[anc[n]]
                end
            end
        end
        if psi !== nothing
            before = _ahead_logpsi(psi, t, X)
            lw .+= before
        end
        for n in 1:N
            isfinite(lw[n]) || (lw[n] = -Inf)
        end
        nf = count(failed)
        if nf > 0
            lw[failed] .= -Inf
            res.failed_members += nf
            push!(res.failed_periods, (t, nf))
        end
        mx = maximum(lw)
        if !isfinite(mx)
            res.LIK = Inf
            res.lik[t] = Inf
            return nothing
        end
        sw = 0.0
        for x in lw
            sw += exp(x - mx)
        end
        tot = mx + log(sw)
        lnorm = tot
        if !isempty(o)                                                   # the sum of the starting weights: the likelihood of the first period with data
            tot += first_period
            first_period = 0.0
        end
        (psi !== nothing || !isempty(o) || any(==(-Inf), lw)) && (res.lik[t] = -tot)
        lW = lw .- lnorm
        wn = exp.(lW)
        res.filtered[t, :] = X * wn
        res.ess[t] = 1.0 / dot(wn, wn)
        sb = sz = 0.0
        for n in 1:N
            sb += wn[n] * flags[n, 1]
            for i in 1:k
                sz += wn[n] * z[i, n]^2
            end
        end
        res.binding_share[t] = sb
        res.shock_size[t] = sz / k
        replace!(x -> isfinite(x) ? x : 0.0, X)
    end
    _OpfState(X, lW, first_period)
end

# the searches of all particles
function _opf_search!(c::_OpfRun, m::_OpfModel, P::_OpfParticles, X::Matrix{Float64}, y::Vector{Float64}, Li::Matrix{Float64}, const_::Float64)
    _sf_blocks(c.N, c.threads) do w, cols
        _opf_prepare!(P, m, X, cols)
        _opf_sides!(c.logZ, c.mean, c.cov, c.works[w], m, P, cols, y, Li, const_, c.iterations)
    end
end
function _opf_draw_all!(c::_OpfRun, z, lp, lq_, bad, anc, comp, mix, eta, chi)
    _sf_blocks(c.N, c.threads) do _, cols
        _opf_draw!(z, lp, lq_, bad, cols, anc, comp, c.mean, c.cov, mix, eta, chi, c.dof, c.scale)
    end
end

"Ancestors and components (1, 2: the sides of the bound, 3: the shocks' own law) of the draws."
function _opf_choose(pi_::Vector{Float64}, mix::Matrix{Float64}, u0::Float64, u1::Union{Nothing,Float64})
    N = length(pi_)
    if u1 === nothing                                                    # one sweep over (particle, component), for comparisons
        flat = Vector{Float64}(undef, 3N)
        for n in 1:N, c in 1:3
            flat[3(n-1)+c] = pi_[n] * mix[c, n]
        end
        pick = _opf_systematic(flat, u0, N)
        return [(q - 1) ÷ 3 + 1 for q in pick], [(q - 1) % 3 + 1 for q in pick]
    end
    # The component has a uniform number of its own. In one sweep, particles of equal weight would all be hit at the same place of their
    # interval and take the same component: the share `defensive` of all periods would have nothing but draws made without looking at the data
    anc = _opf_systematic(pi_, u0, N)
    comp = Vector{Int}(undef, N)
    for n in 1:N
        x = mod(u1 + n * 0.6180339887498949, 1.0) * (mix[1, anc[n]] + mix[2, anc[n]] + mix[3, anc[n]])
        comp[n] = x < mix[1, anc[n]] ? 1 : x < mix[1, anc[n]] + mix[2, anc[n]] ? 2 : 3
    end
    anc, comp
end

"""
    obc_particle_filter(trans, Y, H, Sigma_e; particles=1000, seed=0, presample=0, obs_rows, defensive=0.05, blind=0.05, dof=8.0,
                        scale=1.1, iterations=10, threads=1, draws=nothing, guided_start=false, look_ahead=true, periods=true, check=true) -> ObcPFResult

The filter of the file's header on a `NewsTransition`. `Y` (p, T) in deviations, NaN = missing; `H` must be positive definite on
the observed rows. `defensive`: share of draws from the shock distribution; `blind`: share of ancestors chosen without looking at
the observation; `dof`, `scale`: tails and width of the Student components (`dof = Inf`: Gaussian). `guided_start`: see `_opf_guided_start`.

`look_ahead` (with `guided_start`): while a series is missing that returns later, its next value guides the particles (`_Ahead`). The filter then runs on a changed
model: the shocks' law times psi_t(x_t) / E[...], the weights divided by the same, with the same likelihood at the end of the stretch (twisted particle filter). Inside
the stretch its particles know later data. What a period's output needs, log p(y_t | y_1..t-1) and filtered means, therefore comes from a second run without psi
through the stretch, from the same particles; the period in which the stretch ends gets the rest, so that the sum is the better estimate. `periods = false` skips the
second run where the total does not need it: within a stretch `lik`, `filtered` and `binding_share` are then `NaN` (`lumped` lists the stretches). `check`: warnings
about unreliable results. `Qs`: the shocks' covariance matrix of every period (heteroskedastic_filter). The shocks are drawn and weighted with that of their period, which
also enters the search, the start and the look-ahead; `Sigma_e` is then that of the time before the sample.
`means = false`: only the state variables are carried (obc_pf_lean.jl, several times faster); `filtered` is found by a second run when it is read.
"""
function obc_particle_filter(trans::NewsTransition, Y::AbstractMatrix, H::AbstractMatrix, Sigma_e::AbstractMatrix; particles::Integer=1000,
                             seed::Integer=0, presample::Integer=0, obs_rows, defensive::Real=0.05, blind::Real=0.05, dof::Real=8.0,
                             scale::Real=1.1, iterations::Integer=10, threads::Integer=1, draws=nothing, guided_start::Bool=false,
                             look_ahead::Bool=true, periods::Bool=true, check::Bool=true, means::Bool=true,
                             Qs::Union{Nothing,Vector{Matrix{Float64}}}=nothing)
    N = Int(particles)
    Sig = Matrix{Float64}(Sigma_e)
    root = all(i -> i[1] == i[2] || Sig[i] == 0, CartesianIndices(Sig)) ? Matrix(Diagonal(sqrt.(diag(Sig)))) :
           Matrix(cholesky(Symmetric(Sig)).L)
    bases, which = [Matrix{Float64}(_sf_shock_basis(root))], ones(Int, size(Y, 2))
    if Qs !== nothing                                                    # as many columns in every period, zeros at the end
        made = unique(Qs)
        which = Int[findfirst(==(Q), made) for Q in Qs]
        bases = [Matrix{Float64}(_sf_shock_basis(_sf_sym_root(Q))) for Q in made]
        k_ = maximum(b -> size(b, 2), bases)
        bases = [hcat(b, zeros(size(b, 1), k_ - size(b, 2))) for b in bases]
    end
    k = size(bases[1], 2)
    d = draws === nothing ? FilterDraws(N, :random, false, Int(seed)) : draws
    h = trans.h
    nt = max(1, min(Int(threads), Threads.nthreads()))
    works = [_OpfWork(i == 1 ? h : _sf_worker(h), h.n, h.ns, h.nx, k, h isa ObcHO ? h.nT : h.nws) for i in 1:nt]
    c = _OpfRun(trans, Matrix{Float64}(Y), Matrix{Float64}(H), collect(Int, obs_rows), bases, which, Qs, N, k, Float64(defensive), Float64(blind), Float64(dof), Float64(scale),
                Int(iterations), nt, d, works, Dict{Vector{Int},Tuple{_OpfModel{typeof(h)},_OpfParticles}}(), Dict{Vector{Int},_OpfModel{typeof(h)}}(),
                Dict{Int,_OpfParticles}(), zeros(2, N), zeros(k, 2, N), zeros(k, k, 2, N))
    psi = look_ahead && guided_start ? _ahead(trans, c.Y, c.H, c.rows; Qs=Qs) : nothing
    lean = !means && _pf_lean(trans, k)
    run = lean ? _PfRun(c) : c
    res = _opf_blank(run)
    psi === nothing ? _opf_plain!(res, run, guided_start, Int(presample)) : _opf_led!(res, run, psi, guided_start, Int(presample), periods)
    if lean
        limit = REGIME_MILP_TIME_LIMIT[]                 # that of this run (`enkf_filter`)
        setfield!(res, :later, () -> _with_milp_limit(limit) do
            full = obc_particle_filter(trans, Y, H, Sigma_e; particles=N, seed=seed, presample=presample, obs_rows=obs_rows, defensive=defensive, blind=blind, dof=dof, scale=scale,
                                       iterations=iterations, threads=threads, draws=d, guided_start=guided_start, look_ahead=look_ahead, periods=periods, check=false, Qs=Qs)
            _opf_hide!(full)
            full
        end)
    end
    if check && isfinite(res.LIK)
        _opf_warn(res)
        _opf_hide!(res)
    end
    res
end

function _opf_plain!(res::ObcPFResult, c, guided_start::Bool, presample::Int)
    T = size(c.Y, 2)
    _opf_periods!(res, c, 1, T, _opf_begin(c, guided_start, nothing), nothing) === nothing && return nothing
    res.LIK = sum(view(res.lik, presample+1:T); init=0.0)
    nothing
end

# with series that begin late or return
function _opf_led!(res::ObcPFResult, c, psi::_Ahead, guided_start::Bool, presample::Int, periods::Bool)
    T, t = size(c.Y, 2), 1
    state = psi.windows[1][1] > 1 ? _opf_begin(c, guided_start, nothing) : nothing
    from(p) = state === nothing ? _opf_begin(c, guided_start, p) : state
    for (a, b) in psi.windows
        if t < a
            state = _opf_periods!(res, c, t, a - 1, from(nothing), nothing)
            state === nothing && return nothing
        end
        led = _opf_blank(c)
        inside = a <= presample < b                                      # the presample ends within the stretch: the total needs the terms of its periods
        plain = nothing
        if periods || inside
            plain = _opf_blank(c)
            _opf_periods!(plain, c, a, b - 1, from(nothing), nothing)
        end
        state = _opf_periods!(led, c, a, b, from(psi), psi)
        for f in (:lik, :ess, :binding_share, :unguided, :shock_size)
            getfield(res, f)[a:b] = getfield(led, f)[a:b]
        end
        means = !isempty(getfield(res, :filtered))
        means && (res.filtered[a:b, :] = led.filtered[a:b, :])
        res.failed_members += led.failed_members
        append!(res.failed_periods, led.failed_periods)
        if state === nothing
            res.LIK = Inf
            return nothing
        end
        total = sum(view(led.lik, a:b))
        if plain !== nothing && all(isfinite, view(plain.lik, a:b-1))
            res.lik[a:b-1] = plain.lik[a:b-1]
            res.binding_share[a:b-1] = plain.binding_share[a:b-1]
            means && (res.filtered[a:b-1, :] = plain.filtered[a:b-1, :])
            res.lik[b] = total - sum(view(plain.lik, a:b-1))
        elseif inside                                                    # no particle fits the presample
            res.LIK = res.lik[b] = Inf
            return nothing
        else                                                             # (`_opf_hide!` makes them NaN: the sums need the total)
            res.lik[a:b-1] .= 0.0
            res.lik[b] = total
            push!(res.lumped, (a, b))
        end
        t = b + 1
    end
    t <= T && _opf_periods!(res, c, t, T, something(state), nothing) === nothing && return nothing
    res.LIK = sum(view(res.lik, presample+1:T); init=0.0)
    nothing
end

"NaN for the values by period inside the stretches of `lumped`."
function _opf_hide!(r::ObcPFResult)
    for (a, b) in r.lumped
        r.lik[a:b] .= NaN
        isempty(getfield(r, :filtered)) || (r.filtered[a:b-1, :] .= NaN)
        r.binding_share[a:b-1] .= NaN
    end
end

"""
    obc_pf_lost_from(res) -> Int or nothing

First period of a stretch in which the particle filter seems to have lost the state: over 10 periods the standardised shocks it needs are on
average more than 3 times their variance (docs/OBC_PARTICLE.md).
"""
function obc_pf_lost_from(r::ObcPFResult)
    n, limit = _OPF_LOST
    c = vcat(0.0, cumsum(r.shock_size))
    findfirst(i -> (c[i+n] - c[i]) / n > limit, 1:length(c)-n)
end

function _opf_warn(r::ObcPFResult)
    maximum(r.unguided; init=0.0) > 0.5 &&
        @warn "particle filter: in some periods the search found no solution near the data for more than half of the particles, so the likelihood is unreliable at these parameters (see the result's `unguided` and `ess`)" maxlog = 1
    obc_pf_lost_from(r) === nothing ||
        @warn "particle filter: over a stretch of periods the filter needs shocks far larger than the model's. Either the parameters fit the data very badly or the filter has lost the state, and then the likelihood is far too low: try another obc_pf_seed, more obc_pf_particles or obc_pf_filters = 4 (see the result's `shock_size`)" maxlog = 1
    nothing
end

"The seeds of the independent filters: the first is `seed` itself."
obc_pf_seeds(seed::Integer, filters::Integer) = [Int(seed) + 1_000_003 * m for m in 0:filters-1]

"""
    obc_pf_average(results, presample=0) -> ObcPFResult

One result from independent filters of the same data: the MEAN of their likelihoods, which is unbiased like each of them. The density of period t is the ratio of the
mean likelihoods up to t and up to t - 1; filtered values are weighted by the likelihoods up to t, so a filter that has lost the state no longer counts. `nothing` = a
filter without a value (likelihood zero).
"""
function obc_pf_average(results::AbstractVector, presample::Integer=0)
    ok = ObcPFResult[r for r in results if r !== nothing]
    M, K, T = length(results), length(ok), length(ok[1].lik)
    cum = -reduce(hcat, [cumsum(r.lik) for r in ok])                     # (T, K), -Inf after a filter has died
    W, total = zeros(T, K), zeros(T)
    for t in 1:T
        top = maximum(view(cum, t, :))
        for j in 1:K
            W[t, j] = isfinite(top) ? exp(cum[t, j] - top) : 0.0
        end
        s = max(sum(view(W, t, :)), 1e-300)
        total[t] = top + log(s) - log(M)
        W[t, :] ./= s
    end
    alive = isfinite(total[T])
    lik = alive ? -(total .- vcat(0.0, total[1:end-1])) : fill(Inf, T)
    fin(x) = isfinite(x) ? x : 0.0
    mean_(f) = [sum(W[t, j] * fin(getfield(ok[j], f)[t]) for j in 1:K) for t in 1:T]
    lean = any(r -> getfield(r, :later) !== nothing, ok)                 # means that nobody has asked for yet
    filtered = lean ? zeros(0, 0) : zeros(size(ok[1].filtered))
    for j in 1:K, i in axes(filtered, 2), t in 1:T
        filtered[t, i] += W[t, j] * fin(ok[j].filtered[t, i])
    end
    ess = [1 / sum(ok[j].ess[t] > 0 ? W[t, j]^2 / ok[j].ess[t] : 0.0 for j in 1:K) for t in 1:T]
    worst = Dict{Int,Int}()
    for r in ok, (t, n) in r.failed_periods
        worst[t] = max(get(worst, t, 0), n)
    end
    ObcPFResult(alive ? sum(view(lik, presample+1:T); init=0.0) : Inf, lik, filtered, ess, mean_(:binding_share), sum(r.failed_members for r in ok),
                sort!([(t, n) for (t, n) in worst]), ok[1].transition, ok[1].ys, ok[1].data, mean_(:unguided), mean_(:shock_size),
                [r === nothing ? -Inf : -r.LIK for r in results], sort!(unique!(reduce(vcat, [r.lumped for r in ok]))),
                lean ? () -> (foreach(r -> r.filtered, ok); full = obc_pf_average(results, presample); _opf_hide!(full); full) : nothing)
end
