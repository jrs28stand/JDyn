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
end
const _OPF_DEFAULTS = (particles=1000, seed=0, defensive=0.05, blind=0.05, dof=8.0, scale=1.1, iterations=10, burnin=0,
                       max_failures=0.05, threads=1)

"Validated settings from `(\"obc_pf_\" * name => value)` pairs; unknown names and values are errors."
function obc_pf_settings(given::AbstractDict=Dict{String,Any}())
    out = Dict{Symbol,Any}(pairs(_OPF_DEFAULTS))
    for (key, v) in given
        k = string(key)
        name = startswith(k, "obc_pf_") ? Symbol(k[8:end]) : Symbol(k)
        haskey(out, name) || throw(ArgumentError("unknown particle filter option $(repr(k)): use " *
                                                 join(("obc_pf_" * string(n) for n in keys(_OPF_DEFAULTS)), ", ")))
        out[name] = name === :particles ? _sf_int(v, k, 2) :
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
# Everything that depends on the solver and the set of observed series only.
struct _OpfModel{H}
    h::H
    regime::Bool
    n::Int
    k::Int                       # shock directions
    nw::Int                      # wedges
    two::Bool
    B::Matrix{Float64}           # (nx, k): u = B z
    obs::Vector{Int}             # observed variables (declaration order)
    V0o::Matrix{Float64}         # (p, nw)
    gB::Matrix{Float64}          # (n, k)
    sB::Matrix{Float64}          # (ns, k)
    quad::Array{Float64,3}       # (k, k, n)
    xu::Array{Float64,3}         # (n, k, ns)
    Gv::Matrix{Float64}          # derivative of the wedge equations' constants w.r.t. the variables, transposed (n, nw)
    Gk::Matrix{Float64}          # ... w.r.t. kron(x1, x1), transposed (ns^2, nw)
    aJB::Matrix{Float64}         # (blocks, k): response of the first row of each block to z
    first::Vector{Int}           # ... and those rows
    M::Matrix{Float64}           # (nw, nw)
    cv_v::Matrix{Float64}        # regime: condition variables of the current period w.r.t. the variables, transposed (n, kk)
    cv_k::Matrix{Float64}        # ... kron (ns^2, kk)
    Wcv0::Matrix{Float64}        # (kk, nw)
end

function _OpfModel(tr::NewsTransition, rows::Vector{Int}, B::Matrix{Float64})
    h = tr.h
    h.nc == 1 || throw(ArgumentError("the regime-by-regime particle filter takes models with one constraint"))
    (h.order <= 2 && !h.cubature) || throw(ArgumentError("the regime-by-regime particle filter takes orders 1 and 2 without cubature"))
    n, ns, k = h.n, h.ns, size(B, 2)
    two = h.order == 2
    regime = h isa ObcHORegime
    obs = rows .- (tr.blocks - 1) * n
    gB = h.ghu * B
    sB = h.ghus * B
    quad, xu = zeros(k, k, n), zeros(n, k, ns)
    if two
        nx = size(h.ghu, 2)
        for i in 1:n
            G = permutedims(reshape(h.ghuu[i, :], nx, nx))
            Q = B' * G * B
            quad[:, :, i] = 0.5 .* (Q .+ Q')
        end
        for a in 1:ns                              # ghxu columns: (state a, shock e), e fastest
            xu[:, :, a] = h.ghxu[:, (a-1)*nx+1:a*nx] * B
        end
    end
    nk2 = two ? ns^2 : 0
    if regime
        rg = h.rg
        N, T, nb, kk = h.N, h.T, h.nb, h.nk
        rr = [(b - 1) * N + t for b in 1:nb for t in 1:T]
        Gv = permutedims(h.Gall[rr, 1:n])
        Gk = permutedims(h.Gall[rr, n+1:n+nk2])
        first_ = [(b - 1) * T + 1 for b in 1:nb]
        aJB = rg.alt_rows[:, 3n+1:3n+h.nx] * B
        rcv = [nb * N + N * (j - 1) + 1 for j in 1:kk]                 # condition variables, current period
        cv_v = permutedims(h.Gall[rcv, 1:n])
        cv_k = permutedims(h.Gall[rcv, n+1:n+nk2])
        _OpfModel(h, true, n, k, h.nws, two, B, obs, _engine_V0(h)[obs, :], gB, sB, quad, xu, Gv, Gk, aJB, first_,
                  Matrix{Float64}(rg.R), cv_v, cv_k, Matrix{Float64}(rg.Wcv[1:kk, :]))
    else
        nT = h.nT
        Gv = permutedims(h.Q1[1:nT, :])
        Gk = two ? permutedims(h.Qw[1:nT, :]) : zeros(0, nT)
        first_ = h.rows[1, :]
        aJB = h.aJ * B
        _OpfModel(h, false, n, k, nT, two, B, obs, _engine_V0(h)[obs, :], gB, sB, quad, xu, Gv, Gk, aJB, first_,
                  Matrix{Float64}(h.sys.M), zeros(n, 0), zeros(0, 0), zeros(0, nT))
    end
end

# The particles of one period
struct _OpfParticles
    y1c::Matrix{Float64}         # ghx x1
    vc::Matrix{Float64}          # constant of y1 + y2
    L::Array{Float64,3}          # (n, k, N): d(y1 + y2)/dz at z = 0
    o_pre::Matrix{Float64}
    qpre::Matrix{Float64}        # constants of the solver's inputs that do not depend on z
    cvpre::Matrix{Float64}       # regime: condition variables of the current period (kk, N)
end

function _opf_prepare(m::_OpfModel, tr::NewsTransition, X::Matrix{Float64})
    h = m.h
    n, ns, sv, N, k = m.n, h.ns, h.sv, size(X, 2), m.k
    x1 = X[sv, :]
    orow = (tr.blocks - 2) * n
    o_pre = h.P * X[orow+1:orow+n, :]
    prev = X[orow+n+1:orow+2n, :]
    y1c = h.ghx * x1
    vc = copy(y1c)
    L = zeros(n, k, N)
    for i in 1:N, a in 1:k, j in 1:n
        L[j, a, i] = m.gB[j, a]
    end
    if m.two
        x2 = X[n .+ sv, :]
        mul!(vc, h.ghx, x2, 1.0, 1.0)                    # ghx (x1 + x2)
        kxx = Matrix{Float64}(undef, ns^2, N)
        _sf_kron!(kxx, x1, x1)
        mul!(vc, h.ghxx, kxx, 0.5, 1.0)
        vc .+= h.cst2
        for i in 1:N, a in 1:ns
            x = x1[a, i]
            for b in 1:k, j in 1:n
                L[j, b, i] += m.xu[j, b, a] * x
            end
        end
    end
    local qpre, cvpre
    if m.regime
        rg = h.rg
        NN, T, nb, kk = h.N, h.T, h.nb, h.nk
        oc = size(h.Gall, 2) - n
        nrows = (nb + kk) * NN
        a = h.Gall[1:nrows, oc+1:end] * o_pre
        a .+= h.c0all[1:nrows]
        lag = rg.alt_rows[:, 1:n] * prev
        qpre = a                                         # (nb + kk) N x N_particles, functional blocks
        for i in 1:N, b in 1:nb
            for t in 1:T
                qpre[(b-1)*NN+t, i] += rg.alt_rows[b, end]
            end
            qpre[(b-1)*NN+1, i] += lag[b, i]
        end
        cvpre = Matrix{Float64}(undef, kk, N)
        for i in 1:N, j in 1:kk
            cvpre[j, i] = a[nb*NN+NN*(j-1)+1, i]
        end
    else
        qpre = h.Qo * o_pre
        qpre .+= h.qc
        lag = h.aC * prev
        for i in 1:N, (c, r) in enumerate(m.first)
            qpre[r, i] += lag[c, i]
        end
        cvpre = zeros(0, N)
    end
    _OpfParticles(y1c, vc, L, o_pre, qpre, cvpre)
end

# Work space of one block (one thread)
mutable struct _OpfWork{H}
    h::H                         # the solver copy of the thread
    v::Matrix{Float64}           # (n, R)
    D::Array{Float64,3}          # (n, k, R)
    y1::Matrix{Float64}
    x1::Matrix{Float64}
    U::Matrix{Float64}
    cache::Dict{Vector{UInt64},LU{Float64,Matrix{Float64},Vector{Int}}}
    key::Vector{UInt64}
    S::Vector{Int}
    err::Base.RefValue{String}
end
_OpfWork(h, n, ns, nx, k, nw) = _OpfWork(h, zeros(n, 0), zeros(n, k, 0), zeros(n, 0), zeros(ns, 0), zeros(nx, 0),
                                         Dict{Vector{UInt64},LU{Float64,Matrix{Float64},Vector{Int}}}(), zeros(UInt64, cld(nw, 64)), Int[], Ref(""))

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

# v = y1 + y2 without the bound and D = dv/dz, for the particles `ix` at the shocks `z`
function _opf_smooth!(w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix::AbstractVector{Int}, z::AbstractMatrix{Float64})
    n, k, R = m.n, m.k, length(ix)
    if size(w.v, 2) < R
        w.v = zeros(n, R); w.D = zeros(n, k, R)
    end
    v, D = w.v, w.D
    @inbounds for r in 1:R
        i = ix[r]
        for j in 1:n
            v[j, r] = P.vc[j, i]
        end
        for a in 1:k, j in 1:n
            D[j, a, r] = P.L[j, a, i]
            v[j, r] += P.L[j, a, i] * z[a, r]
        end
        if m.two
            for j in 1:n
                s = 0.0
                for a in 1:k
                    q = 0.0
                    for b in 1:k
                        q += m.quad[a, b, j] * z[b, r]
                    end
                    D[j, a, r] += q
                    s += q * z[a, r]
                end
                v[j, r] += 0.5 * s
            end
        end
    end
    nothing
end

# observables without the bound, whitened: (r, J)
function _opf_base!(E::_OpfEval, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix, z, y, Li)
    _opf_smooth!(w, m, P, ix, z)
    p, k = length(m.obs), m.k
    h = Vector{Float64}(undef, p)
    Jr = Matrix{Float64}(undef, p, k)
    @inbounds for r in eachindex(ix)
        i = ix[r]
        for (a, j) in enumerate(m.obs)
            h[a] = y[a] - w.v[j, r] - P.o_pre[j, i]
            for c in 1:k
                Jr[a, c] = w.D[j, c, r]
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
    n, k, nw, R = m.n, m.k, m.nw, length(ix)
    ns, sv, p = h.ns, h.sv, length(m.obs)
    _opf_smooth!(w, m, P, ix, z)
    v, D = w.v, w.D
    U = m.B * view(z, :, 1:R)
    y1 = Matrix{Float64}(undef, n, R)
    @inbounds for r in 1:R
        i = ix[r]
        for j in 1:n
            s = P.y1c[j, i]
            for a in 1:k
                s += m.gB[j, a] * z[a, r]
            end
            y1[j, r] = s
        end
    end
    x1 = y1[sv, :]
    vR = view(v, :, 1:R)
    kxx = m.two ? _sf_kron!(Matrix{Float64}(undef, ns^2, R), x1, x1) : zeros(0, R)
    W = zeros(nw, R)
    ok = fill(true, R)
    Q = m.regime ? _opf_solve_regime!(W, ok, w, m, P, ix, vR, kxx, U) : _opf_solve_lcp!(W, ok, w, m, P, ix, vR, kxx, U)
    e = Vector{Float64}(undef, p)
    Jr = Matrix{Float64}(undef, p, k)
    kk = m.regime ? h.nk : 0
    cv = zeros(kk, R)
    dcv = zeros(kk, k, R)
    dkr = zeros(m.two ? ns^2 : 0, k)
    dw = zeros(nw, k)            # rows of the active set, packed
    db = zeros(k)
    S = w.S
    fls = Vector{Bool}(undef, R)
    T = m.regime ? h.T : nw
    @inbounds for r in 1:R
        i = ix[r]
        big = 1.0
        empty!(S)
        fill!(w.key, 0)
        for s in 1:nw
            x = W[s, r]
            big = max(big, abs(x))
            x != 0 && (push!(S, s); w.key[(s-1)>>6+1] |= UInt64(1) << ((s - 1) & 63))
        end
        fl = false
        for b in 1:size(W, 1)÷T
            x = W[(b-1)*T+1, r]
            (m.regime ? abs(x) : x) > 1e-9 * big && (fl = true)
        end
        fls[r] = fl
        if m.two
            for c in 1:k, a in 1:ns, b in 1:ns
                dkr[(a-1)*ns+b, c] = m.sB[a, c] * x1[b, r] + x1[a, r] * m.sB[b, c]
            end
        end
        for (a, j) in enumerate(m.obs)
            s = v[j, r] + P.o_pre[j, i]
            for q in S
                s += m.V0o[a, q] * W[q, r]
            end
            e[a] = s
            for c in 1:k
                Jr[a, c] = D[j, c, r]
            end
        end
        # derivative of the wedges on the active set: dw_S = -M_SS \ dQ_S
        nS = length(S)
        if nS > 0
            F = get(w.cache, w.key, nothing)
            if F === nothing
                length(w.cache) > 3000 && empty!(w.cache)
                F = lu(m.M[S, S]; check=false)
                w.cache[copy(w.key)] = F
            end
            for c in 1:k, (a, q) in enumerate(S)
                dw[a, c] = -_opf_dq(m, D, dkr, q, c, r)
            end
            if issuccess(F)
                ldiv!(F, view(dw, 1:nS, 1:k))
            else
                dw[1:nS, :] .= 0.0
            end
            for c in 1:k, (a, j) in enumerate(m.obs)
                s = 0.0
                for (b, q) in enumerate(S)
                    s += m.V0o[a, q] * dw[b, c]
                end
                Jr[a, c] += s
            end
        end
        if m.regime
            for j in 1:kk
                s = P.cvpre[j, i]
                for a in 1:n
                    s += m.cv_v[a, j] * v[a, r]
                end
                if m.two
                    for a in 1:ns^2
                        s += m.cv_k[a, j] * kxx[a, r]
                    end
                end
                for q in S
                    s += m.Wcv0[j, q] * W[q, r]
                end
                cv[j, r] = s
                for c in 1:k
                    t = 0.0
                    for a in 1:n
                        t += m.cv_v[a, j] * D[a, c, r]
                    end
                    if m.two
                        for a in 1:ns^2
                            t += m.cv_k[a, j] * dkr[a, c]
                        end
                    end
                    for (b, q) in enumerate(S)
                        t += m.Wcv0[j, q] * dw[b, c]
                    end
                    dcv[j, c, r] = t
                end
            end
        else
            r0 = m.first[1]
            if fl
                E.c[r] = W[1, r]
                for c in 1:k
                    db[c] = 0.0
                    for (a, q) in enumerate(S)
                        q == 1 && (db[c] = dw[a, c])
                    end
                end
            else
                s = Q[r0, r]
                for q in S
                    s += m.M[r0, q] * W[q, r]
                end
                E.c[r] = s
                for c in 1:k
                    t = _opf_dq(m, D, dkr, r0, c, r)
                    for (a, q) in enumerate(S)
                        t += m.M[r0, q] * dw[a, c]
                    end
                    db[c] = t
                end
            end
            E.b[:, r] .= db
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

# derivative of the constant of wedge equation q with respect to z_c (particle r)
@inline function _opf_dq(m::_OpfModel, D, dkr, q, c, r)
    s = 0.0
    @inbounds for j in 1:m.n
        s += m.Gv[j, q] * D[j, c, r]
    end
    if m.two
        @inbounds for a in 1:size(dkr, 1)
            s += m.Gk[a, q] * dkr[a, c]
        end
    end
    @inbounds for (b, f) in enumerate(m.first)
        f == q && (s += m.aJB[b, c])
    end
    s
end

function _opf_solve_lcp!(W, ok, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix, v, kxx, U)
    h = w.h
    R = length(ix)
    Q = P.qpre[:, ix]
    mul!(Q, h.Q1, v, 1.0, 1.0)
    m.two && mul!(Q, h.Qw, kxx, 1.0, 1.0)
    lead = h.aJ * U
    @inbounds for r in 1:R, (c, row) in enumerate(m.first)
        Q[row, r] += lead[c, r]
    end
    _sf_lcp!(W, ok, h, Q, w.err; search=false)
    Q
end

# `Engine._solve_regime` without its complete search: points that the batched guess-and-verify leaves open count as unsolved.
# They can still be drawn, and are then solved by the true transition.
function _opf_solve_regime!(W, ok, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix, v, kxx, U)
    h = w.h
    N, T, nb, kk, n, R = h.N, h.T, h.nb, h.nk, m.n, length(ix)
    nrows = (nb + kk) * N
    a = P.qpre[:, ix]
    mul!(a, view(h.Gall, 1:nrows, 1:n), v, 1.0, 1.0)
    m.two && mul!(a, view(h.Gall, 1:nrows, n+1:n+h.ns^2), kxx, 1.0, 1.0)
    pa, pY = Matrix{Float64}(undef, h.nws, R), Matrix{Float64}(undef, kk * N, R)
    lead = view(h.rg.alt_rows, :, 3n+1:3n+h.nx) * U
    @inbounds for r in 1:R
        for b in 1:nb
            for t in 1:T
                pa[(b-1)*T+t, r] = a[(b-1)*N+t, r]
            end
            pa[(b-1)*T+1, r] += lead[b, r]
        end
        for t in 1:N, j in 1:kk
            pY[(t-1)*kk+j, r] = a[(nb+j-1)*N+t, r]
        end
    end
    rel, vbs = _hor_relevant(h, pY)
    if !isempty(rel)
        Wr, good = _hor_gv_many(h, pa[:, rel], pY[:, rel], vbs)
        for (j, r) in enumerate(rel)
            good[j] ? (W[:, r] = view(Wr, :, j)) : (ok[r] = false)
        end
    end
    a
end

# Signed distance to OccBin's relax (binding columns) or bind condition and its gradient w.r.t. z
function _opf_condition!(E::_OpfEval, rg::RegimeOBC, cv::Matrix{Float64}, dcv::Array{Float64,3}, fl::Vector{Bool})
    ob = rg.ob
    cons = ob.cons[1]
    _opf_distance!(E, cons.bind, cons.ebind, cons.relax, cons.erelax, copy(ob.ys), rg.cv, ob.ys, _ss_det(ob), ob.params, cv, dcv, fl)
end
function _opf_distance!(E, bind::F1, ebind::F2, relax::F3, erelax::F4, zl, cvi, ys, yss, params, cv, dcv, fl) where {F1,F2,F3,F4}
    kk, k, R = size(dcv)
    function dist(binding)
        for (j, i) in enumerate(cvi)
            zl[i] = cv_buf[j] + ys[i]
        end
        ib = _truth(_call_now(bind, zl, params, yss))
        eb = abs(Float64(_call_now(ebind, zl, params, yss)))
        nb = ib ? -eb : eb
        relax === nothing && return binding ? -nb : nb
        binding || return nb
        ir = _truth(_call_now(relax, zl, params, yss))
        er = abs(Float64(_call_now(erelax, zl, params, yss)))
        ir ? -er : er
    end
    cv_buf = zeros(kk)
    for r in 1:R
        for j in 1:kk
            cv_buf[j] = cv[j, r]
        end
        E.c[r] = dist(fl[r])
        for c in 1:k
            E.b[c, r] = 0.0
        end
        for j in 1:kk
            x = cv_buf[j]
            cv_buf[j] = x + 1e-6
            up = dist(fl[r])
            cv_buf[j] = x - 1e-6
            dn = dist(fl[r])
            cv_buf[j] = x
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
    A::Matrix{Float64}
    L::Matrix{Float64}
    Li::Matrix{Float64}
    S::Matrix{Float64}
    g::Vector{Float64}
    d::Vector{Float64}
    Sb::Vector{Float64}
end
_OpfGauss(k) = _OpfGauss(zeros(k, k), zeros(k, k), zeros(k, k), zeros(k, k), zeros(k), zeros(k), zeros(k))

# returns (s, margin at the mode)
function _opf_gauss!(G::_OpfGauss, E::_OpfEval, r::Int, z::AbstractMatrix, zi::Int)
    p, k = size(E.r, 1), size(z, 1)
    A = G.A
    @inbounds for j in 1:k, i in 1:k
        s = i == j ? 1.0 : 0.0
        for q in 1:p
            s += E.J[q, i, r] * E.J[q, j, r]
        end
        A[i, j] = s
    end
    copyto!(G.L, A)
    _opf_chol!(G.L) || fill!(G.L, NaN)
    _opf_cholinv!(G.S, G.L, G.Li)
    @inbounds for i in 1:k
        s = z[i, zi]
        for q in 1:p
            s -= E.J[q, i, r] * E.r[q, r]
        end
        G.g[i] = s
    end
    ss = 0.0
    cm = E.c[r]
    @inbounds for i in 1:k
        d = 0.0; sb = 0.0
        for j in 1:k
            d += G.S[i, j] * G.g[j]
            sb += G.S[i, j] * E.b[j, r]
        end
        G.d[i] = -d
        G.Sb[i] = sb
        ss += sb * E.b[i, r]
        cm += E.b[i, r] * (-d)
    end
    sqrt(max(ss, 1e-300)), cm
end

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
function _opf_sides!(logZ, mean, cov, w::_OpfWork, m::_OpfModel, P::_OpfParticles, ix::UnitRange{Int}, y, Li, const_, iterations)
    k, p, R = m.k, length(y), length(ix)
    ids = collect(ix)
    G = _OpfGauss(k)
    # mode without the bound: no model solutions needed
    z0 = zeros(k, R)
    E0 = _OpfEval(p, k, R)
    for _ in 1:(m.two ? 3 : 1)
        _opf_base!(E0, w, m, P, ids, z0, y, Li)
        fill!(E0.b, 0.0); fill!(E0.c, 0.0)
        for r in 1:R
            _opf_gauss!(G, E0, r, z0, r)
            for a in 1:k
                z0[a, r] += G.d[a]
            end
        end
    end
    _opf_eval!(E0, w, m, P, ids, z0, y, Li)
    E = _OpfEval(p, k, R)
    Et = _OpfEval(p, k, R)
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
                s, _ = _opf_gauss!(G, E, r, zc, r)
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
                s, cm = _opf_gauss!(G, E, r, zc, r)
                lift = max(0.02 * s - cm, 0.0) / (s * s)
                for a in 1:k
                    G.d[a] += G.Sb[a] * lift
                end
                len2 = 0.0
                for i in 1:k, j in 1:k
                    len2 += G.d[i] * G.A[i, j] * G.d[j]
                end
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
            s, cm = _opf_gauss!(G, E, r, zc, r)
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

function _opf_systematic(p::Vector{Float64}, u::Float64, N::Int)
    c = cumsum(p)
    total = c[end]
    c ./= total
    [min(searchsortedlast(c, (u + i) / N) + 1, length(p)) for i in 0:N-1]
end

"The random numbers of period t (from 0): the systematic-resampling uniform, normals (k, N) and chi-square / dof (N,)."
function draws_particle(d::FilterDraws, t, k, dof)
    rng = _sf_rng(d.seed, 7, t)
    u0 = rand(rng)
    eta = randn(rng, k, d.N)
    chi = isfinite(dof) ? Float64[_sf_chi(rng, dof) for _ in 1:d.N] : ones(d.N)
    u0, eta, chi
end
draws_particle(d::InjectedDraws, t, k, dof) = d.pf[t]

"""
    obc_particle_filter(trans, Y, H, Sigma_e; particles=1000, seed=0, presample=0, obs_rows, defensive=0.05, blind=0.05, dof=8.0,
                        scale=1.1, iterations=10, threads=1, draws=nothing) -> ObcPFResult

The filter of the file's header on a `NewsTransition`. `Y` (p, T) in deviations, NaN = missing; `H` must be positive definite on
the observed rows. `defensive`: share of draws from the shock distribution; `blind`: share of ancestors chosen without looking at
the observation; `dof`, `scale`: tails and width of the Student components (`dof = Inf`: Gaussian).
"""
function obc_particle_filter(trans::NewsTransition, Y::AbstractMatrix, H::AbstractMatrix, Sigma_e::AbstractMatrix; particles::Integer=1000,
                             seed::Integer=0, presample::Integer=0, obs_rows, defensive::Real=0.05, blind::Real=0.05, dof::Real=8.0,
                             scale::Real=1.1, iterations::Integer=10, threads::Integer=1, draws=nothing)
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
    X = sf_initial(trans, d; threads=Int(threads))
    nt = max(1, min(Int(threads), Threads.nthreads()))
    works = [_OpfWork(i == 1 ? h : _sf_worker(h), h.n, h.ns, h.nx, k, h isa ObcHO ? h.nT : h.nws) for i in 1:nt]
    models = Dict{Vector{Int},Any}()
    lW = fill(-log(N), N)                                            # normalised log weights
    res = ObcPFResult(0.0, zeros(T), Matrix{Float64}(undef, T, size(X, 1)), zeros(T), zeros(T), 0, Tuple{Int,Int}[], trans, Float64[], Y, zeros(T))
    logZ = zeros(2, N)
    mean_ = zeros(k, 2, N)
    cov_ = zeros(k, k, 2, N)
    flags = zeros(Bool, N, h.nc)
    for t in 1:T
        u0, eta, chi = draws_particle(d, t - 1, k, dof)              # the same draws at every parameter vector
        o = findall(isfinite, view(Y, :, t))
        local lw, failed
        if isempty(o)
            X, flags, failed = sf_step(trans, X, B * eta; threads=nt)
            lw = copy(lW)
        else
            Li = Matrix(inv(cholesky(Symmetric(H[o, o])).L))
            m = get!(() -> _OpfModel(trans, rows[o], B), models, o)
            P = _opf_prepare(m, trans, X)
            y = Y[o, t]
            fill!(logZ, -Inf); fill!(mean_, 0.0); fill!(cov_, 0.0)
            for n in 1:N, side in 1:2, i in 1:k
                cov_[i, i, side, n] = 1.0
            end
            const_ = sum(log, diag(Li)) - 0.5 * length(o) * _SF_LOG2PI
            _sf_blocks(N, nt) do w, cols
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
            flat = Vector{Float64}(undef, 3N)
            for n in 1:N, c in 1:3
                flat[3(n-1)+c] = pi_[n] * mix[c, n]
            end
            pick = _opf_systematic(flat, u0, N)
            anc = [(q - 1) ÷ 3 + 1 for q in pick]
            comp = [(q - 1) % 3 + 1 for q in pick]
            z = copy(eta)
            lq_ = zeros(N)
            lp = zeros(N)
            L = zeros(k, k, 2)
            lq = zeros(3)
            e = zeros(k)
            cg = isfinite(dof) ? SpecialFunctions.loggamma(0.5 * (dof + k)) - SpecialFunctions.loggamma(0.5 * dof) - 0.5 * k * log(dof * pi) : 0.0
            for n in 1:N
                a = anc[n]
                for c in 1:2
                    for i in 1:k, j in 1:k
                        L[i, j, c] = i >= j ? cov_[i, j, c, a] * scale^2 : 0.0
                    end
                    _opf_chol!(view(L, :, :, c)) ||
                        throw(EnKFError("period $t: a proposal covariance of the particle filter is not positive definite", :singular, t))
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
                    e2 = 0.0; ld = 0.0
                    for i in 1:k
                        s = z[i, n] - mean_[i, c, a]
                        for j in 1:i-1
                            s -= L[i, j, c] * e[j]
                        end
                        e[i] = s / L[i, i, c]
                        e2 += e[i]^2
                        ld += log(L[i, i, c])
                    end
                    dens = isfinite(dof) ? cg - ld - 0.5 * (dof + k) * log1p(e2 / dof) : -0.5 * e2 - ld - 0.5 * k * _SF_LOG2PI
                    lq[c] = log(mix[c, a]) + dens
                end
                mx = max(lq[1], lq[2], lq[3])
                lq_[n] = mx + log(exp(lq[1] - mx) + exp(lq[2] - mx) + exp(lq[3] - mx))
            end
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
        (!isempty(o) || any(==(-Inf), lw)) && (res.lik[t] = -tot)
        lW = lw .- tot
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
