# Ensemble Kalman filter and smoother for models that can only be simulated: the port of pydyn/enkf.py (docs/OBC_ENKF.md).
#
# The filter follows the transposed ensemble Kalman filter of G. Boehl and F. Strobel, "Estimation of DSGE models with the
# effective lower bound" (JEDC), as implemented in their package econsieve (tenkf.py): a Gaussian likelihood of each forecast
# ensemble, an update of the members and an ensemble Rauch-Tung-Striebel smoother. econsieve is under the MIT licence:
#
#     Copyright (c) Gregor Boehl
#     Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#     documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
#     rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
#     persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice
#     and this permission notice shall be included in all copies or substantial portions of the Software.
#     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
#
# The code is written anew (batched transition, missing data, square-root update, failure handling).
#
# A *transition* (`_SFTransition`) advances N members side by side: carried rows `dim x N`, `sf_initial(tr, draws)` and
# `sf_step(tr, X, U) -> (Xn, flags, failed)`. The members are cut into blocks of `_SF_CHUNK` columns whatever the number of
# threads, so the results do not depend on it.

const _SF_CHUNK = 128
const _SF_LOG2PI = log(2pi)

"The filter is not defined at this point (singular forecast covariance, too many failed members, ...)."
struct EnKFError <: Exception
    msg::String
    cause::Symbol
    period::Union{Nothing,Int}
end
EnKFError(msg, cause) = EnKFError(msg, cause, nothing)
Base.showerror(io::IO, e::EnKFError) = print(io, "EnKFError: ", e.msg)

# ------------------------------------------------------------------------------------------------------ options
"`obc_enkf_<name>` (OBC models) / `enkf_<name>` (smooth order-2 models). `threads` is JDyn's own (results do not depend on it)."
struct EnKFSettings
    members::Int
    update::Symbol            # :sqrt, :perturbed
    draws::Symbol             # :lhs, :sobol, :random
    moment_matching::Bool
    orthogonal::Bool
    seed::Int
    unbiased::Bool
    rotation::Bool
    burnin::Int
    max_failures::Float64
    density::Symbol           # :gaussian, :importance
    clip::Float64
    threads::Int
    initial_scale::Float64
    guided_start::Bool        # density = :importance: `_opf_guided_start` for the first period's density
end
const _ENKF_DEFAULTS = (members=400, update=:sqrt, draws=:lhs, moment_matching=true, orthogonal=true, seed=0, unbiased=false,
                        rotation=false, burnin=0, max_failures=0.05, density=:gaussian, clip=0.0, threads=1, initial_scale=1.0,
                        guided_start=true)

function _sf_symbol(x, name, allowed)
    v = x isa AbstractArray && length(x) == 1 ? x[1] : x
    s = v isa Union{AbstractString,Symbol} ? Symbol(lowercase(strip(string(v)))) : nothing
    s in allowed || throw(ArgumentError("unknown $name $(repr(v)): use $(join(("'$a'" for a in allowed), ", "))"))
    s
end
function _sf_flag(x, name)
    v = x isa AbstractArray && length(x) == 1 ? x[1] : x
    v isa Bool && return v
    v isa Real && (v == 0 || v == 1) && return v == 1
    if v isa AbstractString
        s = lowercase(strip(v))
        s in ("true", "1", "yes", "on") && return true
        s in ("false", "0", "no", "off") && return false
    end
    throw(ArgumentError("$name must be true or false (got $x)"))
end
function _sf_int(x, name, lo)
    v = x isa AbstractArray && length(x) == 1 ? x[1] : x
    v isa AbstractString && (v = tryparse(Float64, v))
    (v isa Real && !(v isa Bool) && isfinite(v) && v == round(v) && v >= lo) || throw(ArgumentError("$name must be an integer >= $lo (got $x)"))
    Int(v)
end
function _sf_float(x, name, lo, hi=Inf; open_hi=false)
    v = x isa AbstractArray && length(x) == 1 ? x[1] : x
    v isa AbstractString && (v = tryparse(Float64, v))
    (v isa Real && !(v isa Bool) && isfinite(v) && v >= lo && (open_hi ? v < hi : v <= hi)) ||
        throw(ArgumentError("$name must be a number in [$lo, $hi$(open_hi ? ")" : "]") (got $x)"))
    Float64(v)
end

"Validated settings from `(prefix * name => value)` pairs; unknown names and values are errors."
function enkf_settings(given::AbstractDict=Dict{String,Any}(), prefix::AbstractString="obc_enkf_")
    out = Dict{Symbol,Any}(pairs(_ENKF_DEFAULTS))
    for (key, v) in given
        k = string(key)
        name = startswith(k, prefix) ? Symbol(k[length(prefix)+1:end]) : Symbol(k)
        haskey(out, name) || throw(ArgumentError("unknown ensemble Kalman filter option $(repr(k)): use " *
                                                 join((prefix * string(n) for n in keys(_ENKF_DEFAULTS)), ", ")))
        out[name] = name === :members ? _sf_int(v, k, 2) :
                    name === :update ? _sf_symbol(v, k, (:perturbed, :sqrt)) :
                    name === :draws ? _sf_symbol(v, k, (:lhs, :sobol, :random)) :
                    name === :density ? _sf_symbol(v, k, (:gaussian, :importance)) :
                    name === :seed || name === :burnin ? _sf_int(v, k, 0) :
                    name === :threads ? _sf_int(v, k, 1) :
                    name === :clip ? _sf_float(v, k, 0.0) :
                    name === :initial_scale ? _sf_float(v, k, 0.0, 1.0) :
                    name === :max_failures ? _sf_float(v, k, 0.0, 1.0; open_hi=true) : _sf_flag(v, k)
    end
    out[:density] !== :importance && any(k -> string(k) in ("guided_start", prefix * "guided_start"), keys(given)) &&
        @warn "$(prefix)guided_start is used with $(prefix)density = 'importance' only"
    EnKFSettings((out[f] for f in fieldnames(EnKFSettings))...)
end

# ------------------------------------------------------------------------------------------------------ draws
# A generator whose state depends only on the key (seed, stream, period, dimension): the same draws at every parameter vector,
# in every process, and the draws of period t do not depend on the sample length.
function _sf_splitmix(x::UInt64)
    x += 0x9e3779b97f4a7c15
    z = x
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    z ⊻ (z >> 31)
end
function _sf_rng(key::Vararg{Integer})
    h = 0x243f6a8885a308d3
    for k in key
        h = _sf_splitmix(h ⊻ (k % UInt64))
    end
    s1 = _sf_splitmix(h); s2 = _sf_splitmix(s1); s3 = _sf_splitmix(s2); s4 = _sf_splitmix(s3)
    Random.Xoshiro(s1, s2, s3, s4)
end

# chi-square(dof) / dof (Marsaglia-Tsang gamma, so that the stream does not depend on a package version)
function _sf_chi(rng, dof::Float64)
    a = dof / 2
    d = a - 1 / 3
    c = 1 / sqrt(9d)
    while true
        x = randn(rng)
        v = (1 + c * x)^3
        v > 0 || continue
        u = rand(rng)
        log(u) < 0.5x^2 + d - d * v + d * log(v) && return d * v / a
    end
end

_sf_ndtri(u) = -sqrt(2.0) * SpecialFunctions.erfcinv(2u)

"Sample mean 0 and sample covariance I, exactly (no change when N <= dim + 1)."
function _sf_match(Z::Matrix{Float64})
    dim, N = size(Z)
    N > dim + 1 || return Z
    Z = Z .- sum(Z; dims=2) ./ N
    w, V = eigen(Symmetric(Z * Z' ./ (N - 1)))
    (V ./ sqrt.(w)') * V' * Z
end

"(dim, N) standard normals of the stream `key`: Latin hypercube, scrambled Sobol (digital shift) or independent draws."
function _sf_normals(dim::Int, N::Int, kind::Symbol, key::NTuple, match::Bool)
    dim == 0 && return zeros(0, N)
    rng = _sf_rng(key...)
    if kind === :random
        Z = randn(rng, dim, N)
    elseif kind === :lhs
        Z = Matrix{Float64}(undef, dim, N)
        for i in 1:dim
            p = Random.randperm(rng, N)
            for j in 1:N
                Z[i, j] = _sf_ndtri(clamp((p[j] - 1 + rand(rng)) / N, 1e-12, 1 - 1e-12))
            end
        end
    else                                                    # Dynare's Sobol points, random digital shift, random order
        u = sobol_points(dim, 0, N)[1]
        shift = rand(rng, UInt32, dim)
        perm = Random.randperm(rng, N)                      # a member must not keep its place in the sequence over periods
        Z = Matrix{Float64}(undef, dim, N)
        for j in 1:N, i in 1:dim
            b = floor(UInt64, u[i, perm[j]] * 4294967296.0) % UInt32
            v = (Float64(b ⊻ shift[i]) + 0.5) / 4294967296.0
            Z[i, j] = _sf_ndtri(clamp(v, 1e-12, 1 - 1e-12))
        end
    end
    match ? _sf_match(Z) : Z
end

const _SF_DOF = 5.0                                          # degrees of freedom of the guided proposal

abstract type SFDraws end

"The fixed standard normals of one filter set-up."
struct FilterDraws <: SFDraws
    N::Int
    kind::Symbol
    match::Bool
    seed::Int
    cache::Dict{Any,Any}
end
FilterDraws(N::Int, kind::Symbol, match::Bool, seed::Int) = FilterDraws(N, kind, match, seed, Dict{Any,Any}())
FilterDraws(s::EnKFSettings) = FilterDraws(s.members, s.draws, s.moment_matching, s.seed)
_sf_get(d::FilterDraws, stream, t, dim) =
    get!(() -> _sf_normals(dim, d.N, d.kind, (d.seed, stream, t, dim), d.match), d.cache, (stream, t, dim))::Matrix{Float64}
draws_initial(d::FilterDraws, dim) = _sf_get(d, 0, 0, dim)
draws_shocks(d::FilterDraws, t, nx) = _sf_get(d, 1, t, nx)
draws_measurement(d::FilterDraws, t, p) = _sf_get(d, 6, t, p)          # a stream of its own
draws_burnin(d::FilterDraws, t, nx) = _sf_get(d, 2, t, nx)
function draws_proposal(d::FilterDraws, t, k)
    get!(d.cache, (:proposal, t, k)) do
        rng = _sf_rng(d.seed, 4, t, k)
        eta = _sf_normals(k, d.N, d.kind, (d.seed, 5, t, k), d.match)
        chi = Float64[_sf_chi(rng, _SF_DOF) for _ in 1:d.N]
        (eta, chi, rand(rng, d.N))
    end::Tuple{Matrix{Float64},Vector{Float64},Vector{Float64}}
end
"A fixed N x N orthogonal matrix that keeps the vector of ones."
function draws_rotation(d::FilterDraws)
    get!(d.cache, :rotation) do
        N = d.N
        rng = _sf_rng(d.seed, 3, N)
        B = Matrix(qr(hcat(ones(N), randn(rng, N, N - 1))).Q)[:, 2:N]
        F = qr(randn(rng, N - 1, N - 1))
        R = Matrix(F.Q) .* sign.(diag(F.R))'
        B * R * B' .+ 1 / N
    end::Matrix{Float64}
end

"""
Draws given from outside (tests and cross-checks with pydyn): `initial` (dim => matrix), `shocks[t]`, `measurement[t]`,
`burnin[t]` (t from 0), `proposal[t] = (eta, chi, un)` and, for the particle filter, `pf[t] = (u0, eta, chi)` (t from 0).
"""
Base.@kwdef struct InjectedDraws <: SFDraws
    N::Int
    initial::Matrix{Float64}
    shocks::Dict{Int,Matrix{Float64}} = Dict{Int,Matrix{Float64}}()
    measurement::Dict{Int,Matrix{Float64}} = Dict{Int,Matrix{Float64}}()
    burnin::Dict{Int,Matrix{Float64}} = Dict{Int,Matrix{Float64}}()
    proposal::Dict{Int,Any} = Dict{Int,Any}()
    pf::Dict{Int,Any} = Dict{Int,Any}()
end
draws_initial(d::InjectedDraws, dim) = d.initial
draws_shocks(d::InjectedDraws, t, nx) = d.shocks[t]
draws_measurement(d::InjectedDraws, t, p) = d.measurement[t]
draws_burnin(d::InjectedDraws, t, nx) = d.burnin[t]
draws_proposal(d::InjectedDraws, t, k) = d.proposal[t]

# ------------------------------------------------------------------------------------------------ small algebra
"""
The square root of the covariance matrix `P` of the states before the sample that the starting draws are multiplied by: the standard deviations times the symmetric root of the
correlation matrix. The symmetric root of `P` itself would give other draws when a state is measured in other units; this one moves with them (Jacob, 30 December 2026).
"""
function _sf_start_root(P::AbstractMatrix)
    sd = sqrt.(max.(diag(P), 0.0))
    any(>(0), sd) || return zeros(size(P))
    inverse = [s > 0 ? 1 / s : 0.0 for s in sd]
    sd .* _sf_sym_root(inverse .* P .* inverse')
end
"Symmetric square root of a positive semi-definite matrix (unique, so continuous in the parameters)."
function _sf_sym_root(S::AbstractMatrix)
    d = diag(S)
    (isempty(S) || all(i -> i[1] == i[2] || S[i] == 0, CartesianIndices(S))) && return Matrix(Diagonal(sqrt.(max.(d, 0.0))))
    w, V = eigen(Symmetric((S + S') ./ 2))
    (V .* sqrt.(max.(w, 0.0))') * V'
end

"""
`B` (nx, k) with `B B' = rootQ rootQ'`, k the number of shocks with variance: the eigenvectors times the root of the
eigenvalues, ascending. A diagonal matrix is ordered as LAPACK's selection sort orders it (as NumPy does for pydyn).
"""
function _sf_shock_basis(rootQ::AbstractMatrix)
    A = rootQ * rootQ'
    n = size(A, 1)
    if all(i -> i[1] == i[2] || A[i] == 0, CartesianIndices(A))
        w = diag(A)
        perm = collect(1:n)
        for i in 1:n-1
            m = i
            for j in i+1:n
                w[j] < w[m] && (m = j)
            end
            w[i], w[m] = w[m], w[i]
            perm[i], perm[m] = perm[m], perm[i]
        end
        V = Matrix{Float64}(I, n, n)[:, perm]
    else
        w, V = eigen(Symmetric((A + A') ./ 2))
        for j in 1:n                                        # a fixed sign: the largest entry positive
            V[argmax(abs.(view(V, :, j))), j] < 0 && (V[:, j] .*= -1)
        end
    end
    k = count(>(1e-14 * max(maximum(w; init=0.0), 1e-300)), w)
    V[:, end-k+1:end] .* sqrt.(w[end-k+1:end])'
end

"""
(r, N) matrix `W` with `W' W` the projector on the row space of the centred ensemble rows `A` (d, N), damped smoothly for
directions of relative variance near `lam` (no rank cut-off: the likelihood would jump when a direction crossed it).
"""
function _sf_basis(A::Matrix{Float64}, lam::Float64=1e-7)
    sd = [sqrt(sum(abs2, view(A, i, :))) for i in 1:size(A, 1)]
    top = maximum(sd; init=0.0)
    keep = findall(>(1e-12 * max(1.0, top)), sd)
    isempty(keep) && return zeros(0, size(A, 2))
    F = svd(A[keep, :] ./ sd[keep])
    w = F.S .^ 2
    f = w .^ 2 ./ (w .^ 2 .+ (lam * w[1])^2)
    k = findall(>(1e-12), f)
    sqrt.(f[k]) .* F.Vt[k, :]
end

"The draws `Z` (k, N) orthogonal to the rows of `V` (from `_sf_basis`) and to the constant, with sample covariance I."
function _sf_orthogonalise(Z::Matrix{Float64}, V::Matrix{Float64})
    k, N = size(Z)
    (k == 0 || N <= k + size(V, 1) + 1) && return Z
    Z1 = Z .- sum(Z; dims=2) ./ N
    for _ in 1:2
        C = Z1 * V'
        mul!(Z1, C, V, -1.0, 1.0)
    end
    w, E = eigen(Symmetric(Z1 * Z1' ./ (N - 1)))
    w[1] <= 1e-10 * w[end] && return Z
    (E ./ sqrt.(w)') * E' * Z1
end

_sf_rowmean(X) = vec(sum(X; dims=2)) ./ size(X, 2)

# ------------------------------------------------------------------------------------------------------ transitions
abstract type _SFTransition end

sf_binding_count(::_SFTransition) = 0

"`y_t = T y_{t-1} + R u_t` (deviations), initial ensemble N(0, P0)."
struct LinearTransition <: _SFTransition
    T::Matrix{Float64}
    R::Matrix{Float64}
    root0::Matrix{Float64}
    obs_rows::Vector{Int}
    # an inner constructor only: the default one would take P0 for its own square root
    LinearTransition(T::AbstractMatrix, R::AbstractMatrix, P0::AbstractMatrix, obs_rows) =
        new(Matrix{Float64}(T), Matrix{Float64}(R), _sf_start_root(P0), collect(Int, obs_rows))
end
sf_dim(tr::LinearTransition) = size(tr.T, 1)
sf_initial(tr::LinearTransition, d::SFDraws) = tr.root0 * draws_initial(d, sf_dim(tr))
sf_step(tr::LinearTransition, X, U) = (tr.T * X .+ tr.R * U, falses(size(U, 2), 0), falses(size(U, 2)))
sf_state_of(tr::LinearTransition, X) = X[findall(j -> any(!=(0), view(tr.T, :, j)), 1:size(tr.T, 2)), :]

"Columns `1:R` of `kron(a[:, r], b[:, r])` (the index of `b` fastest: `out[(i-1) nb + j] = a_i b_j`)."
function _sf_kron!(out::AbstractMatrix, a::AbstractMatrix, b::AbstractMatrix)
    na, nb = size(a, 1), size(b, 1)
    @inbounds for r in axes(out, 2)
        for i in 1:na
            ai = a[i, r]
            off = (i - 1) * nb
            for j in 1:nb
                out[off+j, r] = ai * b[j, r]
            end
        end
    end
    out
end

# One period of the pruned second-order rule (declaration order): x1, x2 the states' components, U the shocks
function _sf_pruned!(y1, y2, ghx, ghu, ghxx, ghxu, ghuu, cst2, x1, x2, U, kxx, kuu, kxu)
    _sf_kron!(kxx, x1, x1); _sf_kron!(kuu, U, U); _sf_kron!(kxu, x1, U)
    mul!(y2, ghx, x2)
    mul!(y2, ghxx, kxx, 0.5, 1.0)
    mul!(y2, ghuu, kuu, 0.5, 1.0)
    mul!(y2, ghxu, kxu, 1.0, 1.0)
    y2 .+= cst2
    mul!(y1, ghx, x1)
    mul!(y1, ghu, U, 1.0, 1.0)
    nothing
end

"filter_initial_state: the state of period 0 (`dev`: deviations from the steady state, all variables in declaration order, zero where the block does not name them) and which it names."
struct _StatedStart
    dev::Vector{Float64}
    named::BitVector
end
"""
The pruned second-order rule of a model without constraints. Carried rows: `y1`, `y2` and `total = y1 + y2`, all in
declaration order, deviations from the deterministic steady state.
"""
struct SecondOrderTransition <: _SFTransition
    ghx::Matrix{Float64}
    ghu::Matrix{Float64}
    ghxx::Matrix{Float64}
    ghxu::Matrix{Float64}
    ghuu::Matrix{Float64}
    ghs2::Vector{Float64}
    sv::Vector{Int}
    Sigma::Matrix{Float64}
    obs_rows::Vector{Int}
    P0s::Matrix{Float64}
    burnin::Int
    start::Union{Nothing,_StatedStart}     # filter_initial_state: the state of period 0 (deviations, all variables in declaration order)
end
SecondOrderTransition(args::Vararg{Any,11}) = SecondOrderTransition(args..., nothing)
"""
The members before the sample moved to a stated state of period 0: the mean of the first-order part becomes the stated value, and for the states that the block names that of the
second-order part, `m2`, becomes zero, so that the members lie around the stated value itself. The other states keep their mean. The spread stays as it is.
"""
_sf_move_start!(y1, y2, ::Nothing, m2) = nothing
function _sf_move_start!(y1, y2, a0::_StatedStart, m2)
    y1 .+= a0.dev
    y2 === nothing || (y2 .-= m2 .* a0.named)
    nothing
end
"The mean of the second-order part under the unconditional distribution."
function _sf_second_mean(tr::SecondOrderTransition)
    c2 = 0.5 .* (tr.ghxx * vec(tr.P0s) .+ tr.ghuu * vec(tr.Sigma) .+ tr.ghs2)
    isempty(tr.sv) ? c2 : c2 .+ tr.ghx * ((I - tr.ghx[tr.sv, :]) \ c2[tr.sv])
end
sf_dim(tr::SecondOrderTransition) = 3 * size(tr.ghx, 1)

"(y1, y2) from the unconditional distribution of the pruned system, then `burnin` periods of the pruned recursion."
function _sf_initial_components(tr::SecondOrderTransition, d::SFDraws)
    N, ns, n, nx = d.N, length(tr.sv), size(tr.ghx, 1), size(tr.ghu, 2)
    x1 = _sf_start_root(tr.P0s) * draws_initial(d, ns)
    c2 = 0.5 .* (tr.ghxx * vec(tr.P0s) .+ tr.ghuu * vec(tr.Sigma) .+ tr.ghs2)
    m2s = ns > 0 ? (I - tr.ghx[tr.sv, :]) \ c2[tr.sv] : Float64[]
    x2 = repeat(m2s, 1, N)
    root = _sf_sym_root(tr.Sigma)
    y1, y2 = zeros(n, N), zeros(n, N)
    kxx, kuu, kxu = zeros(ns^2, N), zeros(nx^2, N), zeros(ns * nx, N)
    first_ = 0
    if _sf_lean_on() && ns > 0 && nx > 0 && tr.burnin > 1                  # all but the last period on the state variables only (obc_lean.jl)
        first_ = tr.burnin - 1
        x1, x2 = _lean_burnin(tr, d, x1, x2, root, first_)
    end
    for t in first_:max(tr.burnin, 1)-1
        _sf_pruned!(y1, y2, tr.ghx, tr.ghu, tr.ghxx, tr.ghxu, tr.ghuu, 0.5 .* tr.ghs2, x1, x2, root * draws_burnin(d, t, nx), kxx, kuu, kxu)
        x1, x2 = y1[tr.sv, :], y2[tr.sv, :]
    end
    y1, y2
end
function sf_initial(tr::SecondOrderTransition, d::SFDraws)
    y1, y2 = _sf_initial_components(tr, d)
    tr.start === nothing || _sf_move_start!(y1, y2, tr.start, _sf_second_mean(tr))
    vcat(y1, y2, y1 .+ y2)
end
function sf_step(tr::SecondOrderTransition, X, U)
    n, ns, nx, R = size(tr.ghx, 1), length(tr.sv), size(tr.ghu, 2), size(U, 2)
    x1, x2 = X[tr.sv, :], X[n .+ tr.sv, :]
    y1, y2 = zeros(n, R), zeros(n, R)
    _sf_pruned!(y1, y2, tr.ghx, tr.ghu, tr.ghxx, tr.ghxu, tr.ghuu, 0.5 .* tr.ghs2, x1, x2, U, zeros(ns^2, R), zeros(nx^2, R), zeros(ns * nx, R))
    vcat(y1, y2, y1 .+ y2), falses(R, 0), falses(R)
end
sf_total(tr::SecondOrderTransition, X::AbstractMatrix) = X[2*size(tr.ghx, 1)+1:end, :]
sf_state_of(tr::SecondOrderTransition, X) = X[tr.sv, :]

# ---------------------------------------------------------------------------- the news-shock method (orders 1 and 2)
# Private copies of the solver for concurrent use: everything that is written during a solve is fresh.
function _sf_worker(h::ObcHO)
    c = ObcHO((getfield(h, i) for i in 1:fieldcount(ObcHO))...)
    st = CubState(h.sys.M, h.NR)
    for f in (:milp_time_limit, :tolerance, :undecided_tolerance, :undecided_min_points, :undecided_period_tolerance, :undecided_run_start, :m_diag)
        setfield!(st, f, getfield(h.cub, f))
    end
    c.cub = st
    c.stats = copy(h.stats)
    c
end
function _sf_worker(h::ObcHORegime)
    c = ObcHORegime((getfield(h, i) for i in 1:fieldcount(ObcHORegime))...)
    rg = RegimeOBC((getfield(h.rg, i) for i in 1:fieldcount(RegimeOBC))...)
    rg.zbuf = copy(h.rg.zbuf)
    c.rg = rg
    c.zvec = copy(h.zvec); c.vbuf = copy(h.vbuf)
    c.work = nothing
    c.stats = copy(h.stats)
    c
end

# The solves that may touch shared state (the complete search of the regime formulation, the integer programme) are serialised
const _SF_SEARCH_LOCK = ReentrantLock()

_sf_solve_error(e) = e isa Union{ObcError,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,DomainError}

# LCP formulation: wedges of the columns of Q (NR x R); `ok[r] = false` where no solution is found
function _sf_lcp!(w::AbstractMatrix{Float64}, ok::AbstractVector{Bool}, h::ObcHO, Q::AbstractMatrix{Float64}, err::Ref; search::Bool=true)
    T, N, tol = h.nT, h.NR, h.tol
    R = size(Q, 2)
    need = Int[]
    @inbounds for r in 1:R
        ok[r] = true
        lo, big = Inf, 1.0
        for i in 1:N
            lo = min(lo, Q[i, r]); big = max(big, abs(Q[i, r]))
        end
        lo >= -1e-8 * big || push!(need, r)
    end
    isempty(need) && return w
    st = h.cub
    left = need
    if T <= 128
        m = length(need)
        if size(st.Qn, 2) < m
            c = max(m, _SF_CHUNK)
            st.Qn, st.Yn, st.chk = Matrix{Float64}(undef, N, c), zeros(T, c), Matrix{Float64}(undef, N - T, c)
        end
        length(st.good) < m && (st.good = zeros(Bool, max(m, _SF_CHUNK)))
        Qn, Y, good = st.Qn, st.Yn, st.good
        @inbounds for (j, r) in enumerate(need), i in 1:N
            Qn[i, j] = Q[i, r]
        end
        _cub_group!(st, h.sys.M, st.Mscale, view(Qn, 1:T, 1:m), T, tol, Y, good)
        left = Int[]
        chk = view(st.chk, :, 1:m)
        N > T && mul!(chk, h.Mb, view(Y, :, 1:m))
        for (j, r) in enumerate(need)
            g = good[j]
            if g && N > T
                tolq = tol * _lcp_scale(view(Qn, :, j))
                @inbounds for i in 1:N-T
                    Qn[T+i, j] + chk[i, j] < -tolq && (g = false; break)
                end
            end
            if g
                @inbounds for i in 1:T; w[i, r] = Y[i, j]; end
            else
                push!(left, r)
            end
        end
    end
    if !search                                  # the particle filter's search: open points count as unsolved, no integer programme
        for r in left
            ok[r] = false
            w[:, r] .= 0.0
        end
        return w
    end
    for r in left
        try
            w[:, r] = @lock _SF_SEARCH_LOCK _ho_lcp(h, Q[:, r], 0)
        catch e
            _sf_solve_error(e) || rethrow()
            ok[r] = false
            w[:, r] .= 0.0
            err[] = sprint(showerror, e)
        end
    end
    w
end

"""
The solver's inputs without the lag and shock terms, `c + G v`: LCP the gaps `q`, regime the first `(nb + nk) N` functionals. `v[j] = z[ia[j]]`, or `x[ia[j]] x[ib[j]]`
where `ib[j] > 0`; z = (y1 + y2, P o(-1)), x the first-order states. Columns of zeros are left out and the two of each product `x_a x_b`, a != b, are one.
"""
struct _SFMap
    G::Matrix{Float64}
    c::Vector{Float64}
    ia::Vector{Int}
    ib::Vector{Int}
end
function _SFMap(h)
    n, ns, two = h.n, h.ns, h.order == 2
    if h isa ObcHO
        Gy, Gk, Go, c = h.Q1, two ? h.Qw : zeros(h.NR, 0), h.Qo, h.qc
    else
        rr, nk2 = 1:(h.nb+h.nk)*h.N, two ? ns^2 : 0
        Gy, Gk, Go, c = h.Gall[rr, 1:n], h.Gall[rr, n+1:n+nk2], h.Gall[rr, n+nk2+1:2n+nk2], h.c0all[rr]
    end
    ia, ib = collect(1:2n), zeros(Int, 2n)
    parts = [Gy, Go]
    if two
        for b in 1:ns, a in 1:b
            push!(ia, a); push!(ib, b)
            g = Gk[:, (a-1)*ns+b]
            a == b || (g .+= view(Gk, :, (b-1)*ns+a))
            push!(parts, reshape(g, :, 1))
        end
    end
    G = reduce(hcat, parts)
    use = [j for j in axes(G, 2) if any(!=(0), view(G, :, j))]
    _SFMap(G[:, use], Vector{Float64}(c), ia[use], ib[use])
end
"""
The news-shock method (`obc_method = news`), orders 1 and 2. Carried rows: `y1`, `y2` (order 2 only), `o` (effect of past
news shocks) and `total`, all in declaration order, deviations from the deterministic steady state.
"""
mutable struct NewsTransition{H} <: _SFTransition
    h::H
    blocks::Int
    workers::Vector{H}
    P0s::Matrix{Float64}
    burnin::Int                  # periods of the pruned recursion that start the second-order component
    obc_burnin::Int              # constrained periods before the sample
    counts::Vector{Int}          # cubature points: relevant, dropped, classes a, b, c
    last_error::Any              # text, or the function that finds it out (`_sf_text`)
    map::_SFMap                  # the solver's inputs
    guide::Dict{Vector{Int},Any} # `_sf_observer`: the reduced model and its work space, by the series observed and the basis of the shocks
    initial_scale::Float64       # standard deviations of the starting distribution, relative to the unconditional one (`sf_initial`)
    rules::Any                   # `_NewsRules` (obc_lean.jl): the solver's inputs from the totals before the news shocks
    lean::Vector{Any}            # `_LeanWork` of every worker
    start::Union{Nothing,_StatedStart}   # filter_initial_state: the state of period 0 (deviations, all variables)
end
"`c + G v` for every column of `y` (y1 + y2), `x1` (first-order states) and `o` (P o(-1))."
function _sf_map(mp::_SFMap, y, x1, o)
    R, n = size(y, 2), size(y, 1)
    V = Matrix{Float64}(undef, length(mp.ia), R)
    @inbounds for r in 1:R, j in eachindex(mp.ia)
        a, b = mp.ia[j], mp.ib[j]
        V[j, r] = b > 0 ? x1[a, r] * x1[b, r] : a <= n ? y[a, r] : o[a-n, r]
    end
    Q = Matrix{Float64}(undef, length(mp.c), R)
    @inbounds for r in 1:R, i in eachindex(mp.c)
        Q[i, r] = mp.c[i]
    end
    mul!(Q, mp.G, V, 1.0, 1.0)
end
function NewsTransition(h; burnin::Int=200, obc_burnin::Int=0, initial_scale::Real=1.0, start::Union{Nothing,_StatedStart}=nothing)
    P0 = isempty(h.sv) ? zeros(0, 0) : _obc_lyapunov(h.ghxs, h.SigS)
    mp = _SFMap(h)
    rules = _sf_lean_on() ? _lean_reduce(_news_rules(h, mp, P0)) : _NO_RULES
    _sf_lean_on() && !rules.ok && h.ns > 0 && h.nx > 0 &&
        info_once(h.ob.model, "ensemble and particle filter: this model runs with their general code, which is several times slower (the solution without the bound and the effects of past news " *
                              "shocks do not follow one rule; docs/RUNTIME_PERF.md)")
    NewsTransition{typeof(h)}(h, h.order == 2 ? 4 : 3, [h], (P0 .+ P0') ./ 2, burnin, obc_burnin, zeros(Int, 5), "", mp, Dict{Vector{Int},Any}(), Float64(initial_scale),
                              rules, Any[], start)
end
_sf_nx(tr::NewsTransition) = tr.h.nx
sf_dim(tr::NewsTransition) = tr.blocks * tr.h.n
sf_binding_count(tr::NewsTransition) = tr.h.nc
sf_obs_rows(tr::NewsTransition, obs_decl) = (tr.blocks - 1) * tr.h.n .+ obs_decl
sf_total(tr::NewsTransition, X::AbstractMatrix) = X[(tr.blocks-1)*tr.h.n+1:end, :]
# the rows the shocks are drawn orthogonal to: the state variables only (of the total at order 1, of y1 at order 2)
sf_state_of(tr::NewsTransition, X) = tr.h.order == 1 ? X[(tr.blocks-1)*tr.h.n .+ tr.h.sv, :] : X[tr.h.sv, :]

_sf_cubature(h) = h.cubature && size(h.R, 2) > 0

# one block of columns, without cubature or (serially) with it
function _sf_news_block!(tr::NewsTransition, h, Xn, flags, failed, X, U, cols, err::Ref{Any}, lean)
    n, ns, nx, sv, R = h.n, h.ns, h.nx, h.sv, length(cols)
    two = h.order == 2
    Uc = U[:, cols]
    x1 = X[sv, cols]
    y1 = Matrix{Float64}(undef, n, R)
    y2 = zeros(n, R)
    if two
        x2 = X[n .+ sv, cols]
        _sf_pruned!(y1, y2, h.ghx, h.ghu, h.ghxx, h.ghxu, h.ghuu, h.cst2, x1, x2, Uc,
                    Matrix{Float64}(undef, ns^2, R), Matrix{Float64}(undef, nx^2, R), Matrix{Float64}(undef, ns * nx, R))
    else
        mul!(y1, h.ghx, x1)
        mul!(y1, h.ghu, Uc, 1.0, 1.0)
    end
    orow = (tr.blocks - 2) * n
    o = h.P * X[orow+1:orow+n, cols]
    prev = X[orow+n+1:orow+2n, cols]
    y = two ? y1 .+ y2 : y1
    ok = fill(true, R)
    if lean !== nothing                                  # obc_lean.jl: only what the solver reads
        _lean_block!(tr, h, lean, o, flags, ok, y, y1, prev, Uc, cols, err)
        @inbounds for (r, c) in enumerate(cols)
            failed[c] = !ok[r]
            for i in 1:n
                Xn[i, c] = ok[r] ? y1[i, r] : 0.0
                two && (Xn[n+i, c] = ok[r] ? y2[i, r] : 0.0)
                Xn[orow+i, c] = ok[r] ? o[i, r] : 0.0
                Xn[orow+n+i, c] = ok[r] ? y1[i, r] + y2[i, r] + o[i, r] : 0.0
            end
        end
        return nothing
    end
    w = zeros(h isa ObcHO ? h.nT : h.nws, R)
    _sf_news!(tr, h, w, ok, y, y1[sv, :], o, prev, Uc, err)
    mul!(o, _engine_V0(h), w, 1.0, 1.0)
    T = h isa ObcHO ? h.nT ÷ h.nc : h.T
    nb = size(w, 1) ÷ T
    @inbounds for (r, c) in enumerate(cols)
        failed[c] = !ok[r]
        big = 1.0
        for i in axes(w, 1)
            big = max(big, abs(w[i, r]))
        end
        for j in 1:h.nc
            flags[c, j] = false
        end
        for b in 1:nb
            j = h isa ObcHO ? b : h.rg.jb[b]
            x = w[(b-1)*T+1, r]
            (h isa ObcHO ? x : abs(x)) > 1e-9 * big && (flags[c, j] = true)
        end
        for i in 1:n
            Xn[i, c] = ok[r] ? y1[i, r] : 0.0
            two && (Xn[n+i, c] = ok[r] ? y2[i, r] : 0.0)
            Xn[orow+i, c] = ok[r] ? o[i, r] : 0.0
            Xn[orow+n+i, c] = ok[r] ? y1[i, r] + y2[i, r] + o[i, r] : 0.0
        end
    end
    nothing
end

function _sf_news!(tr::NewsTransition, h::ObcHO, w, ok, y, x1, o, prev, U, err)
    R = size(y, 2)
    Q = _sf_map(tr.map, y, x1, o)
    first = h.rows[1, :]
    Q[first, :] .+= h.aC * prev .+ h.aJ * U
    if !_sf_cubature(h)
        _sf_lcp!(w, ok, h, Q, err)
        return
    end
    for r in 1:R
        try
            w[:, r] = ho_news_shocks(h, Q[:, r], 0)
            _sf_count!(tr, h.cub.relevant_last, h.cub.dropped_last, h.cub.dropped_cls)
        catch e
            _sf_solve_error(e) || rethrow()
            ok[r] = false
            err[] = sprint(showerror, e)
        end
    end
end

function _sf_news!(tr::NewsTransition, h::ObcHORegime, w, ok, y, x1, o, prev, U, err)
    N, T, nk, nb, n, R = h.N, h.T, h.nk, h.nb, h.n, size(y, 2)
    function single(r)                      # the complete search (or the cubature average) of one column
        if !_sf_cubature(h)
            found, msg = _news_complete(h, y[:, r], x1[:, r], o[:, r], prev[:, r], U[:, r])
            found === nothing ? (ok[r] = false; w[:, r] .= 0.0; err[] = msg) : (w[:, r] = found)
            return
        end
        try
            @lock _SF_SEARCH_LOCK begin
                z = vcat(y[:, r], h.order == 2 ? kron(x1[:, r], x1[:, r]) : Float64[], o[:, r])
                a, Ycv, A = _hor_inputs(h, z, prev[:, r], U[:, r])
                w[:, r] = _hor_period(h, a, Ycv, A, 0)[1]
            end
            _sf_count!(tr, h.relevant_last, h.dropped_last, h.dropped_cls)
        catch e
            _sf_solve_error(e) || rethrow()
            ok[r] = false
            w[:, r] .= 0.0
            err[] = sprint(showerror, e)
        end
    end
    if _sf_cubature(h)
        foreach(single, 1:R)
        return
    end
    v = _sf_map(tr.map, y, x1, o)
    pa, pY = zeros(h.nws, R), zeros(nk * N, R)
    lag = view(h.rg.alt_rows, :, 1:n) * prev .+ view(h.rg.alt_rows, :, 3n+1:3n+h.nx) * U
    @inbounds for r in 1:R
        for b in 1:nb
            for t in 1:T
                pa[(b-1)*T+t, r] = v[(b-1)*N+t, r] + h.rg.alt_rows[b, end]
            end
            pa[(b-1)*T+1, r] += lag[b, r]
        end
        for t in 1:N, j in 1:nk
            pY[(t-1)*nk+j, r] = v[(nb+j-1)*N+t, r]
        end
    end
    good = Vector{Bool}(undef, R)
    _hor_solve!(w, good, h, pa, pY)
    for r in 1:R
        good[r] || single(r)
    end
end

function _sf_count!(tr::NewsTransition, relevant, dropped, cls)
    tr.counts[1] += relevant
    tr.counts[2] += dropped
    for k in 1:3
        tr.counts[2+k] += cls[k]
    end
end

"Run `f(k, cols)` over the blocks of `1:N`, on at most `threads` tasks; task `k` runs its blocks in order."
function _sf_blocks(f, N::Int, threads::Int)
    blocks = [a:min(N, a + _SF_CHUNK - 1) for a in 1:_SF_CHUNK:N]
    nt = min(threads, Threads.nthreads(), length(blocks))
    if nt <= 1
        foreach(c -> f(1, c), blocks)
    else
        @sync for k in 1:nt
            Threads.@spawn for i in k:nt:length(blocks)
                f(k, blocks[i])
            end
        end
    end
    nothing
end

function sf_step(tr::NewsTransition, X::AbstractMatrix, U::AbstractMatrix; threads::Int=1)
    N = size(U, 2)
    Xn = Matrix{Float64}(undef, sf_dim(tr), N)
    flags = zeros(Bool, N, tr.h.nc)
    failed = zeros(Bool, N)
    _sf_cubature(tr.h) && (threads = 1)                  # the cubature keeps its work space in the solver
    nt = min(threads, Threads.nthreads())
    while length(tr.workers) < nt
        push!(tr.workers, _sf_worker(tr.h))
    end
    errs = [Ref{Any}("") for _ in 1:max(nt, 1)]
    lean = _sf_lean_on() && !_sf_cubature(tr.h) && (tr.rules::_NewsRules).ok ? _lean_works!(tr, nt) : nothing
    _sf_blocks(N, threads) do k, cols
        _sf_news_block!(tr, tr.workers[k], Xn, flags, failed, X, U, cols, errs[k], lean === nothing ? nothing : lean[k])
    end
    for e in errs
        e[] == "" || (tr.last_error = e[])
    end
    Xn, flags, failed
end

function sf_initial(tr::NewsTransition, d::SFDraws; threads::Int=1)
    h = tr.h
    n, ns, nx, N = h.n, h.ns, h.nx, d.N
    root = _sf_sym_root(h.Sigma)
    if h.order == 1
        # first-order states from their unconditional distribution, one unconstrained period for the rest
        x1 = _sf_start_root(tr.P0s) * draws_initial(d, ns)
        y1 = h.ghx * x1 .+ h.ghu * (root * draws_burnin(d, 0, nx))
        y1 .*= tr.initial_scale
        _sf_move_start!(y1, nothing, tr.start, nothing)
        X = vcat(y1, zeros(n, N), y1)
    else
        st = SecondOrderTransition(h.ghx, h.ghu, h.ghxx, h.ghxu, h.ghuu, 2 .* h.cst2, h.sv, h.Sigma, Int[], tr.P0s, tr.burnin)
        y1, y2 = _sf_initial_components(st, d)
        if tr.initial_scale != 1                         # y2 is quadratic in the shocks, around its mean
            m2 = _start_mean(tr)
            y1 .*= tr.initial_scale
            y2 .= m2 .+ tr.initial_scale^2 .* (y2 .- m2)
        end
        tr.start === nothing || _sf_move_start!(y1, y2, tr.start, _start_mean(tr))
        X = vcat(y1, y2, zeros(n, N), y1 .+ y2)
    end
    for t in 0:tr.obc_burnin-1
        Xn, _, failed = sf_step(tr, X, root * draws_burnin(d, (h.order == 2 ? tr.burnin : 0) + 1 + t, nx); threads=threads)
        any(failed) && _sf_replace_failed!(Xn, failed)
        X = Xn
    end
    X
end

"The whole-run rule of the cubature drops."
function _sf_check_drops(tr::NewsTransition)
    rel, dropped, a, b, c = tr.counts
    rel == 0 && return
    h = tr.h
    st = h isa ObcHO ? h.cub : h
    lim = cubature_run_limit(rel, st.tolerance, st.undecided_tolerance, st.undecided_min_points)
    b + c > lim && throw(ObcError(:not_converged, 0, "$(b + c) of the $rel relevant cubature points of this computation had to be dropped " *
                                  "(horizon too short: $b, undecided: $c), above the limit of $(round(lim; digits=1))"))
    dropped > 0 && @warn "cubature: $dropped of $rel relevant points dropped (proven without a solution: $a, horizon too short: $b, undecided: $c)"
    nothing
end
_sf_check_drops(::_SFTransition) = nothing

# ------------------------------------------------------------------------------------ OccBin's own solver (order 1)
"OccBin's solver, one member at a time. Carried rows: `total` (declaration order, deviations)."
struct OccbinTransition <: _SFTransition
    ob::Occbin
    sim::Dict{Symbol,Any}
    root0::Matrix{Float64}
    Sigma::Matrix{Float64}
    sv::Vector{Int}
    obc_burnin::Int
    initial_scale::Float64
    last_error::Base.RefValue{String}
    start::Union{Nothing,_StatedStart}
end
OccbinTransition(ob::Occbin, sim::Dict{Symbol,Any}, P0::AbstractMatrix, Sigma, state_var; burnin::Int=0, initial_scale::Real=1.0, start=nothing) =
    OccbinTransition(ob, sim, _sf_start_root(P0[state_var, state_var]), Matrix{Float64}(Sigma), collect(Int, state_var), burnin, Float64(initial_scale), Ref(""), start)
sf_dim(tr::OccbinTransition) = tr.ob.n
sf_binding_count(tr::OccbinTransition) = tr.ob.k
sf_obs_rows(tr::OccbinTransition, obs_decl) = collect(Int, obs_decl)
sf_total(::OccbinTransition, X::AbstractMatrix) = X
sf_state_of(tr::OccbinTransition, X) = X[tr.sv, :]

function sf_step(tr::OccbinTransition, X::AbstractMatrix, U::AbstractMatrix; threads::Int=1)       # serial: OccBin's solver keeps state
    ob, N = tr.ob, size(U, 2)
    Xn = zeros(ob.n, N)
    flags = zeros(Bool, N, ob.k)
    failed = zeros(Bool, N)
    fast = !_OCC_FAST[] || octave_exact() || !_fast_sim_ok(tr.sim) ? nothing : _occ_fast(ob)
    for i in 1:N
        if fast !== nothing
            r = _occ_step_fast(fast, U[:, i], X[:, i], tr.sim)
            if r !== nothing
                code, out = r
                if code != 0
                    failed[i] = true
                    tr.last_error[] = "OccBin solver: error $code"
                else
                    Xn[:, i] = _fast_first(fast, out, U[:, i])
                    for c in 1:ob.k; flags[i, c] = out.regime_history[1][c][1][1] != 0; end
                end
                continue
            end
        end
        code, res = _occ_solve(ob, reshape(U[:, i], 1, :), X[:, i], tr.sim)
        if code != 0
            failed[i] = true
            tr.last_error[] = "OccBin solver: error $code"
            continue
        end
        Xn[:, i] = res.piecewise[1, :] .- ob.ys
        for c in 1:ob.k
            flags[i, c] = res.regime_history[1][c][1][1] != 0
        end
    end
    Xn, flags, failed
end

function sf_initial(tr::OccbinTransition, d::SFDraws; threads::Int=1)
    root = _sf_sym_root(tr.Sigma)          # the same initial ensemble as the news transition at order 1
    X = tr.ob.P[:, tr.sv] * (tr.root0 * draws_initial(d, length(tr.sv))) .+ tr.ob.Q * (root * draws_burnin(d, 0, tr.ob.n_exo))
    X .*= tr.initial_scale
    _sf_move_start!(X, nothing, tr.start, nothing)
    for t in 0:tr.obc_burnin-1
        Xn, _, failed = sf_step(tr, X, root * draws_burnin(d, 1 + t, tr.ob.n_exo))
        any(failed) && _sf_replace_failed!(Xn, failed)
        X = Xn
    end
    X
end

# the transitions without threads or a last error of their own
sf_step(tr::Union{LinearTransition,SecondOrderTransition}, X, U, ::Int) = sf_step(tr, X, U)
sf_step(tr::NewsTransition, X, U, threads::Int) = sf_step(tr, X, U; threads=threads)
sf_step(tr::OccbinTransition, X, U, threads::Int) = sf_step(tr, X, U; threads=threads)
sf_initial(tr::Union{LinearTransition,SecondOrderTransition}, d, ::Int) = sf_initial(tr, d)
sf_initial(tr::NewsTransition, d, threads::Int) = sf_initial(tr, d; threads=threads)
sf_initial(tr::OccbinTransition, d, threads::Int) = sf_initial(tr, d; threads=threads)
_sf_last_error(::_SFTransition) = ""
_sf_last_error(tr::NewsTransition) = _sf_text(tr)
_sf_last_error(tr::OccbinTransition) = tr.last_error[]

function _sf_replace_failed!(X::Matrix{Float64}, failed::AbstractVector{Bool})
    ok = findall(!, failed)
    isempty(ok) && throw(EnKFError("no member of the ensemble has a solution", :solve_failure))
    for (i, b) in enumerate(findall(failed))
        X[:, b] = X[:, ok[mod1(i, length(ok))]]
    end
    X
end

# Outlying members are pulled towards the mean: the whole carried state of a member is scaled towards the ensemble mean until no
# observable is further than `c` robust standard deviations (2.5% - 97.5% range / 3.92) from the median.
function _sf_clip(X::Matrix{Float64}, rows, c::Float64)
    Y = X[rows, :]
    p = size(Y, 1)
    med, scale = zeros(p), zeros(p)
    for i in 1:p
        s = sort(Y[i, :])
        lo, med[i], hi = _sf_quantile(s, 0.025), _sf_quantile(s, 0.5), _sf_quantile(s, 0.975)
        scale[i] = (hi - lo) / 3.92
    end
    ok = [i for i in 1:p if scale[i] > 1e-12 * max(1.0, abs(med[i]))]
    isempty(ok) && return X
    d = [maximum(abs(Y[i, j] - med[i]) / scale[i] for i in ok) for j in 1:size(Y, 2)]
    any(>(c), d) || return X
    lam = min.(1.0, c ./ max.(d, c))
    mean = sum(X; dims=2) ./ size(X, 2)
    mean .+ lam' .* (X .- mean)
end
function _sf_quantile(s::Vector{Float64}, q::Float64)       # linear interpolation (NumPy's percentile)
    h = (length(s) - 1) * q
    i = floor(Int, h)
    i >= length(s) - 1 ? s[end] : s[i+1] + (h - i) * (s[i+2] - s[i+1])
end

# ------------------------------------------------------------------------------------------------------ filter
"""
Result of the ensemble filter: `LIK` (minus the log likelihood after the presample), `lik` (minus the log density of each
period, 0 where nothing is observed), `predicted` and `filtered` (periods x carried rows: forecast means and means after the
update), `failed_members` / `failed_periods`, `min_eig` / `near_singular` (innovation correlation matrix), `max_mahalanobis`,
`binding_share` (periods x constraints, forecast) and, with `store = true`, the ensembles for `enkf_smoother`.
"""
mutable struct EnKFResult
    LIK::Float64
    lik::Vector{Float64}
    predicted::Any                     # matrices; after a likelihood evaluation `nothing` until one of them is read (`later`)
    filtered::Any
    failed_members::Int
    failed_periods::Vector{Tuple{Int,Int}}
    min_eig::Float64
    near_singular::Vector{Int}
    max_mahalanobis::Float64
    binding_share::Union{Nothing,Matrix{Float64}}
    last_error::Any
    store::Any
    transition::Any
    ys::Vector{Float64}
    data::Matrix{Float64}
    path::Any                          # heteroskedastic_filter: the transition of every period; nothing: `transition` in all of them
    trend::Union{Nothing,Matrix{Float64}}      # observation_trends taken out of the data (periods x observables)
    later::Any                         # how to find the means: the general filter with the same draws
end
function Base.getproperty(r::EnKFResult, name::Symbol)
    if name === :last_error
        e = getfield(r, :last_error)
        e isa String || setfield!(r, :last_error, _sf_text(e))
    elseif (name === :predicted || name === :filtered) && getfield(r, :later) !== nothing
        full = getfield(r, :later)()::EnKFResult
        setfield!(r, :predicted, getfield(full, :predicted)); setfield!(r, :filtered, getfield(full, :filtered)); setfield!(r, :later, nothing)
    elseif name === :store && getfield(r, :store) isa _LeanStore
        return _lean_store(getfield(r, :store))
    end
    getfield(r, name)
end
Base.show(io::IO, r::EnKFResult) = print(io, "EnKFResult(log likelihood ", -r.LIK, ", ", length(r.lik), " periods, ", r.failed_members, " failed members)")

function _sf_loggamma_c(k, v)
    -0.5 * k * v * log(2.0) - 0.25 * k * (k - 1) * log(pi) - sum(SpecialFunctions.loggamma(0.5 * (v - i)) for i in 0:k-1)
end

# Ghurye and Olkin (1969) unbiased estimator of N(y; mu, Sigma) from N draws; `nothing` if the estimate is zero
function _sf_unbiased_logpdf(v::Vector{Float64}, W::Matrix{Float64}, N::Int)
    p = length(v)
    N <= p + 3 && return nothing
    M = W * W'
    M2 = M .- (v * v') ./ (1 - 1 / N)
    ld1, s1 = logabsdet(M)
    ld2, s2 = logabsdet(M2)
    isposdef(Symmetric(M2)) || return nothing
    (s1 <= 0 || s2 <= 0) && return nothing
    -0.5 * p * _SF_LOG2PI + _sf_loggamma_c(p, N - 2) - _sf_loggamma_c(p, N - 1) - 0.5 * p * log1p(-1 / N) -
    0.5 * (N - p - 2) * ld1 + 0.5 * (N - p - 3) * ld2
end

"""
    enkf_filter(trans, Y, H, Sigma_e, s; draws, presample=0, store=false, injected=NamedTuple(), obs_rows, singular_tol=1e-13)

The ensemble Kalman filter. `Y` (p, T): data in deviations, NaN = missing. `H` (p, p): measurement-error covariance (may be
zero). `s`: `enkf_settings`. `injected`: `initial` (dim, N), `shocks[t]` (n_exo, N), `perturbations[t]` (p, N), used instead
of the filter's own draws. `path`: `(transition, root of the shock covariance matrix)` of every period (heteroskedastic_filter); the initial
ensemble is that of `trans` and `Sigma_e`.
"""
function enkf_filter(trans::_SFTransition, Y::AbstractMatrix, H::AbstractMatrix, Sigma_e::AbstractMatrix, s::EnKFSettings;
                     draws::SFDraws=FilterDraws(s), presample::Integer=0, store::Bool=false, injected=NamedTuple(),
                     obs_rows=trans.obs_rows, singular_tol::Real=1e-13, path::P=nothing, means::Bool=true) where {P}
    Y = Matrix{Float64}(Y)
    p, T = size(Y)
    H = Matrix{Float64}(H)
    rows = collect(Int, obs_rows)
    rootQ, rootH = _sf_sym_root(Sigma_e), _sf_sym_root(H)
    n_exo = size(rootQ, 1)
    X = haskey(injected, :initial) ? Matrix{Float64}(injected.initial) : sf_initial(trans, draws, s.threads)
    dim, N = size(X)
    max_failed = floor(Int, s.max_failures * N + 1e-9)
    nc = sf_binding_count(trans)
    lik = zeros(T)
    share = zeros(T, nc)
    # one model in all periods, with at most the variances of the shocks changing
    if (path === nothing || all(x -> x[1] === trans, path)) && isempty(injected) && _sf_lean(trans, s, N)
        roots = path === nothing ? nothing : Matrix{Float64}[x[2] for x in path]
        if means || store
            res = EnKFResult(0.0, lik, Matrix{Float64}(undef, T, dim), Matrix{Float64}(undef, T, dim), 0, Tuple{Int,Int}[], Inf, Int[], 0.0, nothing, "", nothing, trans, Float64[], Y,
                             nothing, nothing, nothing)
            _sf_lean_filter!(res, trans, X, Y, H, rootQ, s, draws, rows, max_failed, share, Float64(singular_tol), true, store; roots=roots)
            return _enkf_finish!(res, presample, nc > 0 ? share : nothing)
        end
        # with the time limit of this run: the default outside a likelihood is 30 seconds of integer programme for each member without a solution
        limit = REGIME_MILP_TIME_LIMIT[]
        again() = _with_milp_limit(limit) do
            enkf_filter(trans, Y, H, Sigma_e, s; draws=draws, presample=presample, obs_rows=obs_rows, singular_tol=singular_tol, path=path)
        end
        res = EnKFResult(0.0, lik, nothing, nothing, 0, Tuple{Int,Int}[], Inf, Int[], 0.0, nothing, "", nothing, trans, Float64[], Y, nothing, nothing, again)
        _sf_lean_filter!(res, trans, X, Y, H, rootQ, s, draws, rows, max_failed, share, Float64(singular_tol); roots=roots)
        return _enkf_finish!(res, presample, nc > 0 ? share : nothing)
    end
    predicted, filtered = Matrix{Float64}(undef, T, dim), Matrix{Float64}(undef, T, dim)
    res = EnKFResult(0.0, lik, predicted, filtered, 0, Tuple{Int,Int}[], Inf, Int[], 0.0,
                     nothing, "", nothing, trans, Float64[], Y, path === nothing ? nothing : first.(path), nothing, nothing)
    st = store ? (initial=copy(X), prior=Vector{Matrix{Float64}}(undef, T), post=Vector{Matrix{Float64}}(undef, T),
                  shocks_prior=Vector{Matrix{Float64}}(undef, T), shocks=Vector{Matrix{Float64}}(undef, T)) : nothing
    Ut = zeros(n_exo, N)                                 # last period's shocks (updated), for the orthogonal draws
    # the first period's density (`importance`): few members from the unconditional distribution are near the data of many series. Members of its own, chosen with these
    # data in view (`_opf_guided_start`, obc_pf.jl); the ensemble stays a sample of the unconditional distribution, which its update needs
    down = FilterDraws(N, :random, false, s.seed + 7919)
    dstart = s.density === :importance && s.guided_start && !haskey(injected, :initial) && trans isa NewsTransition ?
             _opf_guided_start(trans, down, Y, H, rows, 0.1; threads=s.threads, Qs=path === nothing ? nothing : Matrix{Float64}[x[2] * x[2]' for x in path]) : nothing
    for t in 1:T
        path === nothing || ((trans, rootQ) = path[t])
        if haskey(injected, :shocks)
            U = Matrix{Float64}(injected.shocks[t])
        else
            zu = draws_shocks(draws, t - 1, n_exo)
            if s.orthogonal
                A = sf_state_of(trans, X)
                V = _sf_basis(vcat(A .- sum(A; dims=2) ./ N, Ut .- sum(Ut; dims=2) ./ N))
                zu = _sf_orthogonalise(zu, V)
            end
            U = rootQ * zu
        end
        o = findall(isfinite, view(Y, :, t))
        lp_is = nothing
        if s.density === :importance && !isempty(o)
            Ho = H[o, o]
            isposdef(Symmetric(Ho)) ||
                throw(EnKFError("obc_enkf_density = 'importance' needs measurement error on every observed series", :density, t))
            fixed = draws_proposal(draws, t - 1, size(_sf_shock_basis(rootQ), 2))
            lp_is = dstart === nothing ? _sf_importance_logpdf(trans, X, Y[o, t], rows[o], Ho, rootQ, fixed, s.threads) :
                    dstart[3] + _sf_importance_logpdf(trans, dstart[1], Y[o, t], rows[o], Ho, rootQ, fixed, s.threads, dstart[2])
            dstart = nothing
        elseif dstart !== nothing                         # nothing observed yet: the members of the density go on by themselves
            Xd, _, lost = sf_step(trans, dstart[1], rootQ * draws_shocks(down, t - 1, n_exo), s.threads)
            dstart = (Xd, ifelse.(lost, -Inf, dstart[2]), dstart[3])
        end
        X, flags, failed = sf_step(trans, X, U, s.threads)
        nf = count(failed)
        if nf > 0
            nf > max_failed && _enkf_too_many(trans, s, t, max_failed, N)
            res.failed_members += nf
            push!(res.failed_periods, (t, nf))
            res.last_error = _sf_raw_error(trans)
            _sf_replace_failed!(X, failed)
        end
        s.clip > 0 && (X = _sf_clip(X, rows, s.clip))
        nc > 0 && (share[t, :] = vec(sum(flags; dims=1)) ./ N)
        mean = _sf_rowmean(X)
        all(isfinite, mean) || throw(EnKFError("period $t: the ensemble is not finite (explosive simulation)", :not_finite, t))
        predicted[t, :] = mean
        if store
            st.prior[t] = copy(X)
            st.shocks_prior[t] = copy(U)
        end
        E = nothing
        if haskey(injected, :perturbations)
            E = Matrix{Float64}(injected.perturbations[t])
        elseif s.update === :perturbed || s.unbiased
            ze = draws_measurement(draws, t - 1, p)
            if s.orthogonal && any(!=(0), H)
                ze = _sf_orthogonalise(ze, _sf_basis(vcat(X .- mean, U .- sum(U; dims=2) ./ N)))
            end
            E = rootH * ze
        end
        Ut = U
        if !isempty(o)
            Yf = X[rows[o], :]
            ym = mean[rows[o]]
            Z = Yf .- ym
            Ho = H[o, o]
            S = Z * Z' ./ (N - 1)
            v = Y[o, t] .- ym
            Li, a, lp = _sf_innovation!(res, S, Ho, ym, Y[o, t], o, t, singular_tol)
            if s.unbiased
                W = Z
                if any(!=(0), Ho)
                    W = Z .+ E[o, :]
                    W = W .- sum(W; dims=2) ./ N
                end
                lp = _sf_unbiased_logpdf(v, W, N)
                lp === nothing && throw(EnKFError("period $t: the unbiased density estimate is zero (the observation is outside the " *
                                                  "ensemble's range): use obc_enkf_unbiased = false or more members", :unbiased_zero, t))
            end
            lik[t] = -(lp_is === nothing ? lp : lp_is)
            # ---- update: every carried row (and the shocks, for the smoother) by the same linear map
            G = X .- mean
            um = sum(U; dims=2) ./ N
            Gu = U .- um
            ZL = Li * Z                                   # whitened observation anomalies (q, N)
            if s.update === :perturbed
                innov = Li * (Y[o, t] .- Yf .- E[o, :])
                X = X .+ (G * ZL') * innov ./ (N - 1)
                Ut = U .+ (Gu * ZL') * innov ./ (N - 1)
            else
                # the transform in member space is I + V diag(sqrt(1 - s^2) - 1) V' with the singular values s of A = ZL / sqrt(N - 1) and its right vectors
                # V = A' Q / s: with the eigenvectors Q of the small matrix A A' it is I - A' Q diag(1 / (1 + sqrt(1 - s^2))) Q' A, without a division by s
                A = ZL ./ sqrt(N - 1)
                M = _sf_sqrt_gain(A * A')
                function transform(m, G)
                    GA = G * A'
                    mul!((m .+ GA * (a ./ sqrt(N - 1))) .+ G, GA * M, A, -1.0, 1.0)
                end
                X = transform(mean, G)
                Ut = transform(um, Gu)
            end
        end
        if s.rotation
            Om = draws_rotation(draws)
            m = sum(X; dims=2) ./ N
            X = m .+ (X .- m) * Om
            mu = sum(Ut; dims=2) ./ N
            Ut = mu .+ (Ut .- mu) * Om
        end
        filtered[t, :] = _sf_rowmean(X)
        if store
            st.post[t] = copy(X)
            st.shocks[t] = copy(Ut)
        end
    end
    res.store = st
    _enkf_finish!(res, presample, nc > 0 ? share : nothing)
end
function _enkf_finish!(res::EnKFResult, presample::Integer, share)
    res.LIK = sum(view(res.lik, presample+1:length(res.lik)); init=0.0)
    isfinite(res.LIK) || throw(EnKFError("the likelihood is NaN or Inf", :not_finite))
    res.binding_share = share
    res
end
_enkf_too_many(trans, s::EnKFSettings, t::Int, max_failed::Int, N::Int) =
    throw(EnKFError("period $t: the solver failed for more than $max_failed of $N members (obc_enkf_max_failures = $(s.max_failures)); last error: $(_sf_last_error(trans))",
                    :solve_failure, t))
_sf_raw_error(trans) = _sf_last_error(trans)
_sf_raw_error(trans::NewsTransition) = trans.last_error

"""
The Gaussian density of a period's data `y` (the series `o`) given the forecast mean `ym` and the covariance `S` of the members, with the measurement errors `Ho`:
`(Li, Li (y - ym), log density)`, `Li' Li` the inverse of `S + Ho`. Keeps the statistics of `res`.
"""
function _sf_innovation!(res::EnKFResult, S::Matrix{Float64}, Ho::Matrix{Float64}, ym::Vector{Float64}, y::Vector{Float64}, o::Vector{Int}, t::Int, singular_tol)
    S .+= Ho
    d = sqrt.(diag(S))
    scale_y = max.(abs.(ym), 1.0)
    if any(d .<= 1e-13 .* scale_y)
        throw(EnKFError("period $t: the forecast ensemble of observable $(o[argmin(d ./ scale_y)]) has no spread and no " *
                        "measurement error (a variable pinned at its bound, or no shock moves it): add measurement error", :singular, t))
    end
    w, V = eigen(Symmetric(S ./ (d * d')))
    res.min_eig = min(res.min_eig, w[1])
    w[1] < 1e-8 && push!(res.near_singular, t)
    w[1] < singular_tol && throw(EnKFError("period $t: the forecast covariance of the observables is singular (smallest " *
                                           "eigenvalue of the correlation matrix $(w[1])): more observables than sources of " *
                                           "variation; add measurement error", :singular, t))
    Li = (V ./ sqrt.(w)')' ./ d'                  # Li' Li = S^-1
    a = Li * (y .- ym)
    maha = dot(a, a)
    res.max_mahalanobis = max(res.max_mahalanobis, maha / length(o))
    Matrix{Float64}(Li), a, -0.5 * (length(o) * _SF_LOG2PI + (sum(log, w) + 2 * sum(log, d)) + maha)
end
"`M` of the square-root update `I - A' M A` for `A A'`, the covariance of the whitened observation anomalies."
function _sf_sqrt_gain(AA::AbstractMatrix)
    F = eigen(Symmetric(AA))
    c = [1 - l < 1e-12 ? 1 / l : 1 / (1 + sqrt(1 - max(l, 0.0))) for l in F.values]     # exactly observed: no spread left
    (F.vectors .* c') * F.vectors'
end

"The `path` of `enkf_filter` for one model `trans` with the shocks' covariance matrix `Qs[t]` in period t."
function _sf_path(trans, Qs::Vector{Matrix{Float64}})
    made = IdDict{Matrix{Float64},Matrix{Float64}}()
    [(trans, get!(() -> Matrix{Float64}(_sf_sym_root(Q)), made, Q)) for Q in Qs]
end

"""
Ensemble Rauch-Tung-Striebel pass on the stored ensembles of `enkf_filter(store = true)`: smoothed carried states (per
period, dim x N), smoothed shocks (per period, n_exo x N) and the smoothed period-0 ensemble.
"""
function enkf_smoother(res::EnKFResult; rcond::Real=1e-9)
    kept = getfield(res, :store)
    if kept isa _LeanStore
        T, dim = length(kept.post), kept.dim
        Xs, Us, X0 = Vector{Matrix{Float64}}(undef, T), Vector{Matrix{Float64}}(undef, T), Ref(zeros(0, 0))
        done = _lean_smooth(kept, collect(1:dim), dim - res.transition.h.n; rcond=Float64(rcond)) do t, X, U
            t == 0 ? (X0[] = permutedims(X)) : (Xs[t] = permutedims(X); Us[t] = permutedims(U))
        end
        done === nothing || return Xs, Us, X0[]
    end
    st = res.store
    st === nothing && throw(ArgumentError("enkf_smoother needs enkf_filter(store = true)"))
    post, prior, shocks = st.post, st.prior, st.shocks
    T = length(post)
    Xs, Us = [copy(x) for x in post], [copy(x) for x in shocks]
    X0 = copy(st.initial)
    N = size(X0, 2)
    for t in T-1:-1:0
        Af = prior[t+1] .- sum(prior[t+1]; dims=2) ./ N
        D = Xs[t+1] .- prior[t+1]
        sd = [sqrt(sum(abs2, view(Af, i, :)) / N) for i in 1:size(Af, 1)]
        keep = findall(>(1e-12 * max(1.0, maximum(sd))), sd)
        F = svd(Af[keep, :] ./ sd[keep])
        r = isempty(F.S) ? Int[] : findall(>(rcond * F.S[1]), F.S)
        W = (F.U[:, r]' * (D[keep, :] ./ sd[keep])) ./ F.S[r]            # Af^+ D = V[:, r] W
        base = t >= 1 ? post[t] : st.initial
        A = base .- sum(base; dims=2) ./ N
        V = F.V[:, r]
        if t >= 1
            Xs[t] = base .+ (A * V) * W
            Us[t] = shocks[t] .+ ((shocks[t] .- sum(shocks[t]; dims=2) ./ N) * V) * W
        else
            X0 = base .+ (A * V) * W
        end
    end
    Xs, Us, X0
end

# ---------------------------------------------------------------------------- guided shocks, importance density
"""
`f(z) -> observables (p, N)` after one period from the members `X` with shocks B z: the rows `rows` of `sf_step`. With the news method, one constraint and no
cubature they come from the particle filter's reduced form (`_OpfModel`), which is several times faster; columns its solver leaves open go through `sf_step`.
"""
_sf_observer(trans, X, rows, B, threads) = z -> sf_step(trans, X, B * z, threads)[1][rows, :]
function _sf_observer(tr::NewsTransition, X, rows, B, threads)
    h = tr.h
    (h.nc == 1 && h.order <= 2 && !_sf_cubature(h)) || return z -> sf_step(tr, X, B * z, threads)[1][rows, :]
    N, nt = size(X, 2), max(1, min(threads, Threads.nthreads()))
    while length(tr.workers) < nt
        push!(tr.workers, _sf_worker(h))
    end
    Bm = Matrix{Float64}(B)                                                                 # the basis differs by period with heteroskedastic_filter
    m, P, works = get!(tr.guide, vcat(collect(Int, rows), reinterpret(Int, vec(Bm)))) do
        m = _OpfModel(tr, collect(Int, rows), Bm)
        m, _OpfParticles(m, N), [_OpfWork(i == 1 ? h : _sf_worker(h), h.n, h.ns, h.nx, m.k, m.nw) for i in 1:nt]
    end
    size(P.F0, 2) == N || (P = _OpfParticles(m, N))
    _sf_blocks((w, cols) -> _opf_prepare!(P, m, X, cols), N, nt)
    function (z)
        H, ok = Matrix{Float64}(undef, length(rows), N), Vector{Bool}(undef, N)
        _sf_blocks((w, cols) -> _opf_observe!(H, ok, works[w], m, P, cols, z), N, nt)
        bad = findall(!, ok)
        isempty(bad) || (H[:, bad] = sf_step(tr, X[:, bad], B * z[:, bad], threads)[1][rows, :])
        H
    end
end

# Shocks (n_exo, N) from the guided proposal and log p(u) - log q(u) (N,): `newton` Gauss-Newton steps with a finite-difference
# Jacobian per member, then a Student proposal mixed with draws from the shock distribution. u = B z.
function _sf_guided(trans, X, y::Vector{Float64}, rows, H::Matrix{Float64}, rootQ, fixed, defensive, scale, newton, threads)
    N, p = size(X, 2), length(y)
    B = _sf_shock_basis(rootQ)
    k = size(B, 2)
    Hi = inv(H)
    obs = _sf_observer(trans, X, rows, B, threads)
    m = zeros(k, N)
    step = 1e-4
    J = zeros(p, k, N)
    A = zeros(k, k, N)
    HJ, g, An = zeros(p, k), zeros(k), zeros(k, k)
    for _ in 1:newton
        h0 = obs(m)
        for i in 1:k
            mp = copy(m); mp[i, :] .+= step
            h1 = obs(mp)
            @inbounds for n in 1:N, a in 1:p
                J[a, i, n] = (h1[a, n] - h0[a, n]) / step
            end
        end
        @inbounds for n in 1:N                           # m += (J' Hi J + I) \ (J' Hi (y - h0) - m)
            for i in 1:k, a in 1:p
                s = 0.0
                for b in 1:p; s += Hi[a, b] * J[b, i, n]; end
                HJ[a, i] = s
            end
            for j in 1:k, i in 1:k
                s = i == j ? 1.0 : 0.0
                for a in 1:p; s += J[a, i, n] * HJ[a, j]; end
                A[i, j, n] = s; An[i, j] = s
            end
            for i in 1:k
                s = -m[i, n]
                for a in 1:p; s += HJ[a, i] * (y[a] - h0[a, n]); end
                g[i] = s
            end
            _opf_chol!(An) || fill!(An, NaN)
            for i in 1:k
                s = g[i]
                for q in 1:i-1; s -= An[i, q] * g[q]; end
                g[i] = s / An[i, i]
            end
            for i in k:-1:1
                s = g[i]
                for q in i+1:k; s -= An[q, i] * g[q]; end
                g[i] = s / An[i, i]
                m[i, n] += g[i]
            end
        end
    end
    eta, chi, un = fixed
    z = Matrix{Float64}(undef, k, N)
    lq_ = zeros(N)
    cst = SpecialFunctions.loggamma(0.5 * (_SF_DOF + k)) - SpecialFunctions.loggamma(0.5 * _SF_DOF) - 0.5 * k * log(_SF_DOF * pi)
    S, Li, e = zeros(k, k), zeros(k, k), zeros(k)
    @inbounds for n in 1:N
        An .= view(A, :, :, n)
        ok = _opf_chol!(An)
        ok && (_opf_cholinv!(S, An, Li); ok = _opf_chol!(S))         # S: Cholesky factor of the inverse
        ok || throw(EnKFError("a proposal covariance of the ensemble filter is not positive definite", :singular))
        sq = sqrt(chi[n])
        e2 = lz = ld = 0.0
        for i in 1:k
            if un[n] < defensive
                z[i, n] = eta[i, n]
            else
                s = 0.0
                for j in 1:i; s += S[i, j] * scale * (eta[j, n] / sq); end
                z[i, n] = m[i, n] + s                                 # multivariate Student around m
            end
        end
        for i in 1:k
            s = z[i, n] - m[i, n]
            for j in 1:i-1; s -= S[i, j] * scale * e[j]; end
            e[i] = s / (S[i, i] * scale)
            e2 += e[i]^2; lz += z[i, n]^2; ld += log(S[i, i] * scale)
        end
        lp = -0.5 * lz - 0.5 * k * _SF_LOG2PI
        lg = cst - ld - 0.5 * (_SF_DOF + k) * log1p(e2 / _SF_DOF)
        lq = defensive > 0 ? _sf_logaddexp(log1p(-defensive) + lg, log(defensive) + lp) : lg
        lq_[n] = lp - lq
    end
    B * z, lq_
end

_sf_logaddexp(a, b) = a == -Inf ? b : b == -Inf ? a : max(a, b) + log1p(exp(-abs(a - b)))

# log of the period's predictive density given the members of the previous period (log weights `lw0`), by importance sampling of the shocks
function _sf_importance_logpdf(trans, X, y, rows, H, rootQ, fixed, threads, lw0=fill(-log(size(X, 2)), size(X, 2)))
    U, lq = _sf_guided(trans, X, y, rows, H, rootQ, fixed, 0.1, 1.2, 4, threads)
    Xn, _, failed = sf_step(trans, X, U, threads)
    L = cholesky(Symmetric(H)).L
    e = L \ (y .- Xn[rows, :])
    cst = -0.5 * length(y) * _SF_LOG2PI - sum(log, diag(L))
    lw = [failed[n] ? -Inf : -0.5 * sum(abs2, view(e, :, n)) + cst + lq[n] + lw0[n] for n in axes(e, 2)]
    mx = maximum(lw)
    isfinite(mx) || throw(EnKFError("the importance-sampling density is zero", :density))
    mx + log(sum(x -> exp(x - mx), lw))
end
