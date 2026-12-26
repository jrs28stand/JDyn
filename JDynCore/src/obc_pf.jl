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
end
const _OPF_DEFAULTS = (particles=1000, seed=0, defensive=0.05, blind=0.05, dof=8.0, scale=1.1, iterations=10, burnin=0,
                       max_failures=0.05, threads=1, guided_start=true, initial_scale=1.0)

"Validated settings from `(\"obc_pf_\" * name => value)` pairs; unknown names and values are errors."
function obc_pf_settings(given::AbstractDict=Dict{String,Any}())
    out = Dict{Symbol,Any}(pairs(_OPF_DEFAULTS))
    for (key, v) in given
        k = string(key)
        name = startswith(k, "obc_pf_") ? Symbol(k[8:end]) : Symbol(k)
        haskey(out, name) || throw(ArgumentError("unknown particle filter option $(repr(k)): use " *
                                                 join(("obc_pf_" * string(n) for n in keys(_OPF_DEFAULTS)), ", ")))
        out[name] = name === :particles ? _sf_int(v, k, 2) :
                    name === :guided_start ? _sf_flag(v, k) :
                    name === :initial_scale ? _sf_float(v, k, 0.0, 1.0) :
                    name === :iterations || name === :threads ? _sf_int(v, k, 1) :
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
weight zero), `unguided` (weight of the particles for which the search found nothing on either side of the bound).
"""
mutable struct ObcPFResult
    LIK::Float64
    lik::Vector{Float64}
    filtered::Matrix{Float64}
    ess::Vector{Float64}
    binding_share::Vector{Float64}
    failed_members::Int
    failed_periods::Vector{Tuple{Int,Int}}
    transition::Any
    ys::Vector{Float64}
    data::Matrix{Float64}
    unguided::Vector{Float64}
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
    else
        kk, nw = 0, h.nT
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
    np = k * (k + 1) ÷ 2
    FLs, F2 = zeros(nr * k, two ? ns : 0), zeros(nr, two ? np : 0)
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
              _engine_V0(h)[obs, :], M, Wcv0)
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
struct _OpfSet
    S::Vector{Int}
    V::Matrix{Float64}
    G::Matrix{Float64}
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
    _OpfSet(S, permutedims(B[:, 1:m.p]), permutedims(B[:, m.p+1:end]))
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
    evals::Dict{NTuple{3,Int},NTuple{3,Any}}               # the evaluations of `_opf_sides!`, by (p, k, R)
end
_OpfWork(h, n, ns, nx, k, nw) = _OpfWork(h, zeros(0, 0), zeros(nw, 0), Dict{Vector{UInt64},_OpfSet}(), Dict{Vector{Int},Dict{Vector{UInt64},_OpfSet}}(),
                                         zeros(UInt64, cld(nw, 64)), Ref(""), Dict{NTuple{3,Int},NTuple{3,Any}}())

# values of an evaluation at some particles
struct _OpfEval
    phi::Vector{Float64}
    r::Matrix{Float64}           # (p, R) whitened residual
    J::Array{Float64,3}          # (p, k, R) whitened Jacobian
    fl::Vector{Bool}
    c::Vector{Float64}           # margin to the other side, in the units of this side
    b::Matrix{Float64}           # (k, R) its gradient
end
_OpfEval(p, k, R) = _OpfEval(zeros(R), zeros(p, R), zeros(p, k, R), zeros(Bool, R), zeros(R), zeros(k, R))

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

"The observables with the bound of the particles `cols` at the shocks `z[:, cols]`; `ok` is false where the fast solver leaves the point open."
function _opf_observe!(H, ok, w::_OpfWork, m::_OpfModel, P::_OpfParticles, cols::UnitRange{Int}, z)
    R, p, nw = length(cols), m.p, m.nw
    _opf_room!(w, m, R)
    F, W, okb = view(w.F, :, 1:R), view(w.W, :, 1:R), view(ok, cols)
    _opf_inputs!(F, m, P, cols, view(z, :, cols), 1:m.nr)
    fill!(W, 0.0)
    m.regime ? _hor_solve!(W, okb, w.h, view(F, p+1:p+nw, :), view(F, p+nw+1:m.nr, :)) : _sf_lcp!(W, okb, w.h, view(F, p+1:m.nr, :), w.err; search=false)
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
    _opf_inputs!(F, m, P, ix, z, 1:m.nr)
    fill!(W, 0.0)
    ok = fill(true, R)
    # regime: points that the batched guess-and-verify leaves open count as unsolved. They can still be drawn, and are then solved by the true transition.
    m.regime ? _hor_solve!(W, ok, h, view(F, p+1:p+nw, :), view(F, p+nw+1:m.nr, :)) : _sf_lcp!(W, ok, h, view(F, p+1:m.nr, :), w.err; search=false)
    e = Vector{Float64}(undef, p)
    Jr = Matrix{Float64}(undef, p, k)
    kk = m.kk
    cv = zeros(kk, R)
    dcv = zeros(kk, k, R)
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
            set = get(w.sets, key, nothing)
            if set === nothing
                length(w.sets) > 3000 && empty!(w.sets)
                set = _OpfSet(m, Int[s for s in 1:nw if W[s, r] != 0])
                w.sets[copy(key)] = set
            end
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
        for c in 1:k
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
            raw.obs[:, r] = e; raw.J[:, :, r] = Jr; raw.ok[r] = ok[r]
        end
        for a in 1:p
            e[a] = y[a] - e[a]
        end
        _opf_whiten!(E, r, Li, e, Jr)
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
    kk, k, R = size(dcv)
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
            for c in 1:k
                E.b[c, r] += g * dcv[j, c, r]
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
@generated function _opf_gauss!(G::_OpfGauss, E::_OpfEval, r::Int, z::AbstractMatrix{Float64}, zi::Int, ::Val{K}) where {K}
    v(x, i...) = Symbol(x, :_, join(i, "_"))
    q = Expr[]
    sum_(terms) = isempty(terms) ? 0.0 : foldl((a, b) -> :($a + $b), terms)
    append!(q, [:($(v(:a, i, j)) = $(i == j ? 1.0 : 0.0)) for j in 1:K for i in j:K])
    append!(q, [:($(v(:g, i)) = z[$i, zi]) for i in 1:K])
    push!(q, quote
        for w in 1:size(J, 1)
            $([:($(v(:x, i)) = J[w, $i, r]) for i in 1:K]...)
            e = Er[w, r]
            $([:($(v(:a, i, j)) += $(v(:x, i)) * $(v(:x, j))) for j in 1:K for i in j:K]...)
            $([:($(v(:g, i)) -= $(v(:x, i)) * e) for i in 1:K]...)
        end
    end)
    for j in 1:K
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
    append!(q, [:(G.L[$i, $j] = $(v(:l, i, j))) for j in 1:K for i in j:K])
    quote
        @inbounds begin
            J, Er, Eb = E.J, E.r, E.b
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
        for c in axes(E.J, 2), a in axes(E.J, 1)
            E.J[a, c, j] = Et.J[a, c, s]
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
    E0, E, Et = get!(() -> (_OpfEval(p, k, R), _OpfEval(p, k, R), _OpfEval(p, k, R)), w.evals, (p, k, R))::NTuple{3,_OpfEval}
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
            _opf_cov!(G)
            delta = cm / s
            lPhi = _opf_logcdf(delta)
            gain = 0.0
            for i in 1:k, j in 1:k
                gain += 0.5 * G.g[i] * G.S[i, j] * G.g[j]
            end
            logdetS = 0.0
            for i in 1:k
                logdetS -= 2 * log(G.L[i, i])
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
                    cov[i, j, side, t] = conv[r] ? G.S[i, j] - G.Sb[i] * G.Sb[j] * (shr / (s * s)) : G.S[i, j]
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
function draws_particle(d::FilterDraws, t, k, dof)
    rng = _sf_rng(d.seed, 7, t)
    u0 = rand(rng)
    eta = randn(rng, k, d.N)
    chi = isfinite(dof) ? Float64[_sf_chi(rng, dof) for _ in 1:d.N] : ones(d.N)
    u0, eta, chi, rand(rng)
end
draws_particle(d::InjectedDraws, t, k, dof) = (d.pf[t]..., nothing)

"""
    _opf_guided_start(trans, d, y, H, rows, B, defensive) -> (X, log weights, log of their sum) or nothing

Particles for the period before the sample, chosen with the first period's observations in view (order 1). The unconditional distribution of persistent
states is many times wider than one period's shocks, so that with several observed series hardly any draw from it is near the data, and the
likelihood of the first period, a mean over these few, comes out far too low whatever the number of particles. The draws come from a mixture. With the
bound binding for 0, 1, 2, ... periods from the first one the model is linear, and the start given the first observations is normal; each length counts
by how well it explains these observations and by how probable the length is at its own solution (`_opf_spell_check`). The share `defensive` comes from the
unconditional distribution. The weights are the ratio of the unconditional density to the mixture's, so the estimate stays unbiased; without a bound it is
exact. (The mixture over the length of the first spell is pydyn's remedy: with the model without the bound alone, the estimate is very noisy when the
sample begins at the bound.) `nothing` (the plain start): order 2, starting periods with the bound, or nothing observed in the first period.
"""
function _opf_guided_start(trans::NewsTransition, d, y::Vector{Float64}, H::Matrix{Float64}, rows::Vector{Int}, Sigma::Matrix{Float64}, B::Matrix{Float64},
                           defensive::Float64)
    h = trans.h
    o = findall(isfinite, y)
    (h.order == 1 && trans.obc_burnin == 0 && !isempty(o)) || return nothing
    n, ns, nx, N = h.n, h.ns, h.nx, d.N
    # y0 = A xi, xi standard normal
    A = hcat(h.ghx * _sf_sym_root(trans.P0s), h.ghu * _sf_sym_root(Sigma))
    # observables and gaps of the first period's path without the bound: c + C xi + G z, z the first period's shocks
    m = _OpfModel(trans, rows[o], B)
    C, G = m.A * vcat(A, zeros(n, ns + nx), A)[m.ia, :], m.FL0
    nd = clamp(round(Int, defensive * N), 1, N - 1)                    # the first nd draws: the unconditional distribution
    parts = _opf_spells(m, C, G, y[o], H[o, o])
    isempty(parts) && return nothing
    # draws per length: in proportion, rounded; the mixture's density uses the shares as drawn
    lq = [q.lq for q in parts]
    share = exp.(lq .- maximum(lq))
    share ./= sum(share)
    ends = round.(Int, cumsum(share) .* (N - nd))
    ends[end] = N - nd
    counts = diff(vcat(0, ends))
    z = vcat(draws_initial(d, ns), draws_burnin(d, 0, nx))
    xi = copy(z)
    lo = nd
    for (q, c) in zip(parts, counts)
        c > 0 && (xi[:, lo+1:lo+c] = q.m .+ q.M.U \ z[:, lo+1:lo+c])
        lo += c
    end
    # log densities relative to (2 pi)^(-dim/2)
    base = [-sum(abs2, view(xi, :, i)) / 2 for i in 1:N]
    mix = log(nd / N) .+ base
    for (q, c) in zip(parts, counts)
        c > 0 || continue
        u, ld = q.M.U * (xi .- q.m), logdet(q.M) / 2 + log(c / N)
        for i in 1:N; mix[i] = _sf_logaddexp(mix[i], ld - sum(abs2, view(u, :, i)) / 2); end
    end
    lw = base .- mix .- log(N)
    top = maximum(lw)
    tot = top + log(sum(x -> exp(x - top), lw))
    y0 = A * xi
    vcat(y0, zeros(n, N), y0), lw .- tot, tot
end

"The start given the first observations `y`, for each length K of a spell at the bound from the first period on: mean `m`, factor `M` of the inverse covariance, log share `lq`."
function _opf_spells(m::_OpfModel, C::Matrix{Float64}, G::Matrix{Float64}, y::Vector{Float64}, H::Matrix{Float64})
    p, T = m.p, m.regime ? m.h.T : m.nw
    nb = m.regime ? m.h.nb : 1
    out = NamedTuple{(:m, :M, :lq),Tuple{Vector{Float64},Cholesky{Float64,Matrix{Float64}},Float64}}[]
    for K in 0:T
        ix = [(b - 1) * T + t for t in 1:K for b in 1:nb]
        c, D, E = m.c[1:p], C[1:p, :], G[1:p, :]
        if K > 0
            F = lu(m.M[ix, ix]; check=false)                           # the wedges that close the gaps of periods 1 to K
            issuccess(F) || continue
            g = p .+ ix
            Wc, WC, WG = -(F \ m.c[g]), -(F \ C[g, :]), -(F \ G[g, :])
            V0 = m.V0o[:, ix]
            c, D, E = c .+ V0 * Wc, D .+ V0 * WC, E .+ V0 * WG
        end
        V = cholesky(Symmetric(E * E' .+ H); check=false)
        issuccess(V) || continue
        S, e = V.L \ D, V.L \ (y .- c)
        M = cholesky(Symmetric(S' * S + I))                            # the inverse covariance of xi given the observations
        b = S' * e
        mu = M \ b
        lq = -logdet(V) / 2 - logdet(M) / 2 - (dot(e, e) - dot(b, mu)) / 2
        all(isfinite, mu) && isfinite(lq) && push!(out, (m=mu, M=M, lq=lq))
    end
    isempty(out) && return out
    top = maximum(q -> q.lq, out)
    filter(q -> q.lq > top - 7, out)                                   # less than a thousandth: left to the unconditional draws
end
"Log probability (rough: two one-sided normal ones) that a spell of K periods is the model's own answer: the last wedge is positive and the first gap after it too."
_opf_spell_check(m, C, G, V, D, E, e, mu, M, K) = 0.0

"""
    obc_particle_filter(trans, Y, H, Sigma_e; particles=1000, seed=0, presample=0, obs_rows, defensive=0.05, blind=0.05, dof=8.0,
                        scale=1.1, iterations=10, threads=1, draws=nothing, guided_start=false) -> ObcPFResult

The filter of the file's header on a `NewsTransition`. `Y` (p, T) in deviations, NaN = missing; `H` must be positive definite on
the observed rows. `defensive`: share of draws from the shock distribution; `blind`: share of ancestors chosen without looking at
the observation; `dof`, `scale`: tails and width of the Student components (`dof = Inf`: Gaussian). `guided_start`: see `_opf_guided_start`.
"""
function obc_particle_filter(trans::NewsTransition, Y::AbstractMatrix, H::AbstractMatrix, Sigma_e::AbstractMatrix; particles::Integer=1000,
                             seed::Integer=0, presample::Integer=0, obs_rows, defensive::Real=0.05, blind::Real=0.05, dof::Real=8.0,
                             scale::Real=1.1, iterations::Integer=10, threads::Integer=1, draws=nothing, guided_start::Bool=false)
    Y = Matrix{Float64}(Y)
    p, T = size(Y)
    H = Matrix{Float64}(H)
    rows = collect(Int, obs_rows)
    N = Int(particles)
    dof = Float64(dof)
    Sig = Matrix{Float64}(Sigma_e)
    root = all(i -> i[1] == i[2] || Sig[i] == 0, CartesianIndices(Sig)) ? Matrix(Diagonal(sqrt.(diag(Sig)))) :
           Matrix(cholesky(Symmetric(Sig)).L)
    B = _sf_shock_basis(root)
    k = size(B, 2)
    d = draws === nothing ? FilterDraws(N, :random, false, Int(seed)) : draws
    h = trans.h
    start = guided_start ? _opf_guided_start(trans, d, Y[:, 1], H, rows, Sig, B, Float64(defensive)) : nothing
    X = start === nothing ? sf_initial(trans, d; threads=Int(threads)) : start[1]
    nt = max(1, min(Int(threads), Threads.nthreads()))
    works = [_OpfWork(i == 1 ? h : _sf_worker(h), h.n, h.ns, h.nx, k, h isa ObcHO ? h.nT : h.nws) for i in 1:nt]
    models = Dict{Vector{Int},Tuple{_OpfModel{typeof(h)},_OpfParticles}}()       # by the series observed
    lW = start === nothing ? fill(-log(N), N) : start[2]             # normalised log weights
    first_period = start === nothing ? 0.0 : start[3]                # and the logarithm of the sum they had
    res = ObcPFResult(0.0, zeros(T), Matrix{Float64}(undef, T, size(X, 1)), zeros(T), zeros(T), 0, Tuple{Int,Int}[], trans, Float64[], Y, zeros(T))
    logZ = zeros(2, N)
    mean_ = zeros(k, 2, N)
    cov_ = zeros(k, k, 2, N)
    flags = zeros(Bool, N, h.nc)
    for t in 1:T
        u0, eta, chi, u1 = draws_particle(d, t - 1, k, dof)          # the same draws at every parameter vector
        o = findall(isfinite, view(Y, :, t))
        local lw, failed
        if isempty(o)
            X, flags, failed = sf_step(trans, X, B * eta; threads=nt)
            lw = copy(lW)
        else
            Li = Matrix(inv(cholesky(Symmetric(H[o, o])).L))
            m, P = get!(() -> (md = _OpfModel(trans, rows[o], B); (md, _OpfParticles(md, N))), models, o)
            y = Y[o, t]
            fill!(logZ, -Inf); fill!(mean_, 0.0); fill!(cov_, 0.0)
            for n in 1:N, side in 1:2, i in 1:k
                cov_[i, i, side, n] = 1.0
            end
            const_ = sum(log, diag(Li)) - 0.5 * length(o) * _SF_LOG2PI
            foreach(w -> (w.sets = get!(() -> Dict{Vector{UInt64},_OpfSet}(), w.store, o)), works)
            Xt = X
            _sf_blocks(N, nt) do w, cols
                _opf_prepare!(P, m, Xt, cols)
                _opf_sides!(logZ, mean_, cov_, works[w], m, P, cols, y, Li, const_, Int(iterations))
            end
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
            a1 = lW .+ lev
            top = maximum(a1)
            pi_ = if isfinite(top)
                first_ = exp.(a1 .- top)
                (1 - blind) .* first_ ./ sum(first_) .+ blind .* W
            else
                copy(W)
            end
            local anc, comp
            if u1 === nothing                                            # given draws (comparisons with pydyn): one sweep over (particle, component)
                flat = Vector{Float64}(undef, 3N)
                for n in 1:N, c in 1:3
                    flat[3(n-1)+c] = pi_[n] * mix[c, n]
                end
                pick = _opf_systematic(flat, u0, N)
                anc = [(q - 1) ÷ 3 + 1 for q in pick]
                comp = [(q - 1) % 3 + 1 for q in pick]
            else
                # The component has a uniform number of its own. In one sweep, particles of equal weight would all be hit at the same place of their
                # interval and take the same component: the share `defensive` of all periods would have nothing but draws made without looking at the data
                anc = _opf_systematic(pi_, u0, N)
                comp = Vector{Int}(undef, N)
                for n in 1:N
                    x = mod(u1 + n * 0.6180339887498949, 1.0) * (mix[1, anc[n]] + mix[2, anc[n]] + mix[3, anc[n]])
                    comp[n] = x < mix[1, anc[n]] ? 1 : x < mix[1, anc[n]] + mix[2, anc[n]] ? 2 : 3
                end
            end
            z = copy(eta)
            lq_, lp = zeros(N), zeros(N)
            bad = zeros(Bool, N)
            _sf_blocks(N, nt) do _, cols
                _opf_draw!(z, lp, lq_, bad, cols, anc, comp, mean_, cov_, mix, eta, chi, dof, Float64(scale))
            end
            any(bad) && throw(EnKFError("period $t: a proposal covariance of the particle filter is not positive definite", :singular, t))
            X, flags, failed = sf_step(trans, X[:, anc], B * z; threads=nt)
            resid = Li * (Y[o, t] .- X[rows[o], :])
            cly = -0.5 * length(o) * _SF_LOG2PI + sum(log, diag(Li))
            lw = Vector{Float64}(undef, N)
            for n in 1:N
                a = anc[n]
                s2 = 0.0
                for i in axes(resid, 1)
                    s2 += resid[i, n]^2
                end
                lw[n] = lW[a] - log(pi_[a]) - 0.5 * s2 + cly + lp[n] - lq_[n] - log(N)
            end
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
            return res
        end
        sw = 0.0
        for x in lw
            sw += exp(x - mx)
        end
        tot = mx + log(sw)
        lnorm = tot
        t == 1 && (tot += first_period)
        (!isempty(o) || any(==(-Inf), lw)) && (res.lik[t] = -tot)
        lW = lw .- lnorm
        W = exp.(lW)
        res.filtered[t, :] = X * W
        res.ess[t] = 1.0 / dot(W, W)
        sb = 0.0
        for n in 1:N
            sb += W[n] * flags[n, 1]
        end
        res.binding_share[t] = sb
        replace!(x -> isfinite(x) ? x : 0.0, X)
    end
    maximum(res.unguided; init=0.0) > 0.5 &&
        @warn "particle filter: in some periods the search found no solution near the data for more than half of the particles, so the likelihood is unreliable at these parameters (see the result's `unguided` and `ess`)" maxlog = 1
    res.LIK = sum(view(res.lik, presample+1:T); init=0.0)
    res
end
