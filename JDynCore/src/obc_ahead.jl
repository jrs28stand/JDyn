# Look-ahead of the particle filter for models with a bound (obc_pf.jl): functions psi_t(x_t) that say how well the variables of period t agree with
# observations that arrive later. The port of pydyn/obc_ahead.py. Design, sources and measurements: docs/OBC_PARTICLE.md, "Series that begin late or have gaps".

"Share of psi that does not depend on the state."
const _AHEAD_SHARE = 0.05

"""
psi of one period: (1 - eps) N(y; C x, V) + eps N(y; 0, V + C P C'), x the state variables' deviations from their mean and P their unconditional covariance.
`D` = L⁻¹ C and `e` = L⁻¹ y with V = L L'; `logdet` the constant of the first part, `blind` and `flat` the logarithm of the second without and with its (2 pi)^(-q/2).
"""
struct _AheadPsi
    C::Matrix{Float64}
    V::Matrix{Float64}
    y::Vector{Float64}
    D::Matrix{Float64}
    e::Vector{Float64}
    logdet::Float64
    blind::Float64
    flat::Float64
end
function _AheadPsi(C::Matrix{Float64}, V::Matrix{Float64}, y::Vector{Float64}, P::Matrix{Float64})
    V = (V .+ V') ./ 2
    Li = Matrix(inv(cholesky(Symmetric(V)).L))
    c = -0.5 * length(y) * _SF_LOG2PI
    W = V .+ C * P * C'
    F = cholesky(Symmetric((W .+ W') ./ 2))
    blind = -0.5 * (dot(y, F \ y) + logdet(F))
    _AheadPsi(C, V, y, Li * C, Li * y, c + sum(log, diag(Li)), blind, c + blind)
end

"""
psi for every period. Pending after period t: the series that are missing in t and observed later. After a period without any data: those that are missing in the last
or in the next period with data (when all return at once nothing is pending: psi would then rest on the linear forecast of everything, which is poor at the bound). In
the linear model without the bound their next values y are, given the state variables x_t (deviations from their mean) and what the OTHER series show until y has
arrived, normal with mean C_t x_t (+ a constant, moved to y) and covariance V_t, by a recursion backwards in time. The other series matter: without them a late value is
ascribed to any state that could explain it, also to one that they rule out.

The part of psi that does not depend on x (`_AheadPsi`) bounds 1 / psi: where the bound makes the linear forecast wrong, no particle is ruled out by it.

`at[t + 1]`: psi of period t (from 0, the start, to T), `nothing` where nothing is pending (psi = 1). `windows`: `(a, b)`, psi is not 1 after the periods a - 1 (only if
a = 1) to b - 1, and the last pending value arrives in b. `gap`: the periods without data before the first observation.
"""
struct _Ahead
    eps::Float64
    at::Vector{Union{Nothing,_AheadPsi}}
    windows::Vector{Tuple{Int,Int}}
    gap::Int
    rows::Vector{Int}            # the state variables' totals in the carried state
    mean::Vector{Float64}
end
_ahead_at(a::_Ahead, t::Int) = @inbounds a.at[t+1]

"The look-ahead for the data `Y` (p, T), or `nothing` where no series is pending in any period. `Qs`: the shocks' covariance matrix of every period, if they differ."
function _ahead(tr::NewsTransition, Y::Matrix{Float64}, H::Matrix{Float64}, rows::Vector{Int}; eps::Float64=_AHEAD_SHARE,
                Qs::Union{Nothing,Vector{Matrix{Float64}}}=nothing)
    h = tr.h
    p, T = size(Y)
    seen = isfinite.(Y)
    h.ns == 0 && return nothing
    pending = _ahead_pending(seen)
    any(pending) || return nothing
    first_ = findfirst(t -> any(view(seen, :, t)), 1:T)::Int
    m, r, sv = _start_mean(tr), rows .- (tr.blocks - 1) * h.n, h.sv
    at = Vector{Union{Nothing,_AheadPsi}}(nothing, T + 1)
    model = (Z=h.ghx[r, :], Zu=h.ghu[r, :], F=Matrix{Float64}(h.ghxs), G=Matrix{Float64}(h.ghus), Q=Qs === nothing ? fill(Matrix{Float64}(h.Sigma), T) : Qs, P=Matrix{Float64}(tr.P0s))
    D = Y .- m[r]
    t = T - 1
    while t >= first_                                             # periods with the same pending series, from the last on
        want = pending[:, t]
        if !any(want)
            t -= 1
            continue
        end
        low = t
        while low > first_ && view(pending, :, low - 1) == want
            low -= 1
        end
        _ahead_stretch!(at, D, H, seen, want, low > first_ ? low : 0, t, model)
        t = low - 1
    end
    windows = Tuple{Int,Int}[]
    t = 0
    while t <= T
        if at[t+1] !== nothing
            a = max(t, 1)
            while at[t+1] !== nothing; t += 1; end                # (nothing is pending after the last period)
            push!(windows, (a, t))
        end
        t += 1
    end
    _Ahead(eps, at, windows, first_ - 1, (tr.blocks - 1) * h.n .+ sv, m[sv])
end

"(p, T): the series that are pending after each period."
function _ahead_pending(seen::AbstractMatrix{Bool})
    p, T = size(seen)
    later, pending = falses(p, T), falses(p, T)                   # later: observed after period t
    for t in T-1:-1:1, i in 1:p
        later[i, t] = later[i, t+1] | seen[i, t+1]
    end
    pending .= later .& .!seen
    data = [any(view(seen, :, t)) for t in 1:T]
    last_ = findlast(data)
    last_ === nothing && return pending
    for t in last_-1:-1:1
        data[t] || (pending[:, t] = pending[:, t+1])
    end
    for t in 2:T
        data[t] || (pending[:, t] .|= view(pending, :, t - 1) .& view(later, :, t))     # a series leaves only when its value arrives
    end
    pending
end

# psi for the periods `low` to `high`, after which the series `want` are pending
function _ahead_stretch!(at, D::Matrix{Float64}, H::Matrix{Float64}, seen, want, low::Int, high::Int, model)
    Z, Zu, F, G, Q, P = model
    ns, T = size(F, 1), size(D, 2)
    arrive = [want[i] ? findfirst(s -> seen[i, s], high+1:T)::Int + high : 0 for i in eachindex(want)]
    C, V, y, late = zeros(0, ns), zeros(0, 0), Float64[], Bool[]
    for t in maximum(arrive)-1:-1:low
        new = [i for i in eachindex(want) if arrive[i] == t + 1 || (seen[i, t+1] && !want[i])]
        q = length(y)
        R = vcat(C * G, Zu[new, :])
        Vn = R * Q[t+1] * R'                                      # Q: the shocks' covariance matrix of each period
        Vn[1:q, 1:q] .+= V
        Vn[q+1:end, q+1:end] .+= H[new, new]
        C, V, y, late = vcat(C * F, Z[new, :]), (Vn .+ Vn') ./ 2, vcat(y, D[new, t+1]), vcat(late, want[new])
        a, b = findall(late), findall(!, late)
        if length(b) > ns                                         # ns numbers carry what the other data say about x_t
            Li = Matrix(inv(cholesky(Symmetric(V[b, b])).L))
            S = svd(Li * C[b, :]; full=true)
            e, K = S.U' * (Li * y[b]), V[a, b] * Li' * S.U
            K1, K2 = K[:, 1:ns], K[:, ns+1:end]
            y = vcat(y[a] .- K2 * e[ns+1:end], e[1:ns])           # the rest is known noise, correlated with the pending values
            V = [V[a, a].-K2*K2' K1; K1' Matrix{Float64}(I, ns, ns)]
            C, late = vcat(C[a, :], S.S .* S.Vt), vcat(fill(true, length(a)), fill(false, ns))
            a, b = findall(late), findall(!, late)
        end
        if t <= high
            g = isempty(b) ? zeros(length(a), 0) : Matrix((cholesky(Symmetric(V[b, b])) \ V[b, a])')
            at[t+1] = _AheadPsi(C[a, :] .- g * C[b, :], V[a, a] .- g * V[b, a], y[a] .- g * y[b], P)
        end
    end
    nothing
end

"log psi `r` at the particles `X`."
function _ahead_logpsi(a::_Ahead, r::_AheadPsi, X::Matrix{Float64})
    q, ns, N = length(r.e), length(a.rows), size(X, 2)
    x = Matrix{Float64}(undef, ns, N)
    @inbounds for n in 1:N, i in 1:ns
        x[i, n] = X[a.rows[i], n] - a.mean[i]
    end
    d = r.D * x
    l1, l2 = log1p(-a.eps), log(a.eps) + r.flat
    out = Vector{Float64}(undef, N)
    @inbounds for n in 1:N
        s = 0.0
        for i in 1:q
            s += (r.e[i] - d[i, n])^2
        end
        v = r.logdet - 0.5 * s
        out[n] = a.eps > 0 ? _sf_logaddexp(l1 + v, l2) : v
    end
    out
end
"log psi of period `t` (from 0, the start) at its particles `X`: zeros where nothing is pending."
_ahead_logpsi(a::_Ahead, t::Int, X::Matrix{Float64}) = (r = _ahead_at(a, t); r === nothing ? zeros(size(X, 2)) : _ahead_logpsi(a, r, X))
