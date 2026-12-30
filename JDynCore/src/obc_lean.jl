# The simulation filters with a bound on the numbers they need only (default mode; the news-shock method at orders 1 and 2, without cubature): docs/OBC_ENKF.md, "Speed".
#
# The method, the draws, the tolerances and the order of the solver's guesses are those of obc_enkf.jl, which stays as the definition and runs everything that is not
# covered here; the sums are taken in another order. What is saved (the ideas are those of pydyn/enkf_kernel.py and its obc.c, 29 December 2026):
#   - the total deviations before a period's news shocks obey total' = ghx total_s + ghu u (+ the second-order terms of the first-order states), because the model and the
#     effects of past news shocks follow the same rule: the state variables, the observed ones and those that the solver reads are enough;
#   - the residuals of the wedge equations are computed only where a guess has a wedge, and conditions that are affine in the variables are read off the path of one
#     function each;
#   - the factors of a regime are kept as long as the parameters stay;
#   - a member that needs the integer programme while `obc_milp_time_limit` is 0 (the default in estimation) has no solution: its linear programme is run for the text of
#     the error only, when somebody reads it;
#   - the shocks are made orthogonal with the normal equations, applied twice, in place of a singular value decomposition (`_sf_project!`).

const _SF_LEAN = Ref(true)                       # false: the general code of obc_enkf.jl (tests, comparisons)
_sf_lean_on() = _SF_LEAN[] && !octave_exact()

# ------------------------------------------------------------------------------------------------ the conditions as signs of affine functions
"Whether an expression of the constraints block is affine in the variables; `:const` without any, `:affine`, or `:no`."
function _affine_kind(ex, m::Model)
    ex isa Number && return :const
    ex isa Symbol && return haskey(m.ie, String(ex)) ? :affine : :const
    (ex isa Expr && ex.head == :call) || return :no
    f = ex.args[1]
    f isa Symbol && lowercase(String(f)) == "steady_state" && return :const
    kinds = Symbol[_affine_kind(a, m) for a in ex.args[2:end]]
    all(==(:const), kinds) && return :const
    :no in kinds && return :no
    f in (:+, :-) && return :affine
    f == :* && return count(==(:affine), kinds) == 1 ? :affine : :no
    f == :/ && return kinds[2] == :const ? :affine : :no
    :no
end

"""
The conditions of all constraints as signs of affine functions: function `f` of the path is `f0[f] + cf[:, f]' x` with the condition variables `x` in deviations; constraint
`j` binds where `sb[j] * function fb[j] < 0` and relaxes where `sr[j] * function fr[j] < 0` (`fr = 0`: where it does not bind). Values closer to zero than `tie` are left
to the conditions as they are written. `nothing` where a condition is not affine.
"""
struct _AffineConditions
    cf::Matrix{Float64}
    f0::Vector{Float64}
    fb::Vector{Int}
    fr::Vector{Int}
    sb::Vector{Float64}
    sr::Vector{Float64}
    tie::Vector{Float64}
end
function _affine_conditions(rg::RegimeOBC)
    get!(rg.cache, :affine) do
        ob, m, n = rg.ob, rg.ob.model, rg.ob.n
        cf, f0 = Vector{Float64}[], Float64[]
        fb, fr, sb, sr = Int[], Int[], Float64[], Float64[]
        function add(text)                                       # (function, sign), the same function is used again
            ex = _negative_side(_parse_constraint(text))
            ex === nothing && return nothing
            _affine_kind(ex, m) == :affine || return nothing
            v, g = _linearise_condition(m, ex, ob.ys, ob.params, _ss_det(ob))
            c = g[rg.cv]
            (isfinite(v) && all(isfinite, c)) || return nothing
            for f in eachindex(f0), s in (1.0, -1.0)
                s * v == f0[f] && s .* c == cf[f] && return f, s
            end
            push!(cf, c); push!(f0, v)
            length(f0), 1.0
        end
        for c in m.occbin_constraints
            b = add(string(c["bind"]))
            b === nothing && return nothing
            relax = strip(string(something(get(c, "relax", ""), "")))
            r = isempty(relax) ? (0, 1.0) : add(String(relax))
            r === nothing && return nothing
            push!(fb, b[1]); push!(sb, b[2]); push!(fr, r[1]); push!(sr, r[2])
        end
        _AffineConditions(reduce(hcat, cf), f0, fb, fr, sb, sr, 1e-10 .* abs.(f0))
    end::Union{Nothing,_AffineConditions}
end

# ------------------------------------------------------------------------------------------------ the solver's inputs from the totals
"""
The inputs of the solver as `c + G z` with `z` the totals before the period's news shocks of the variables `vars` and, at order 2, products `x1[xa] x1[xb]` of the
first-order states. `Gd`, `cd`: the paths that every member needs (the functions of affine conditions, function by function; else the condition variables, `(t-1) k + j`; LCP:
the gaps). `Ga` (z by rows), `ca`, `La` (states and shocks by rows): the residuals of the wedge equations, `La` in the first period of each block; LCP: `La` for the
first gap of each constraint.
"""
struct _NewsRules
    ok::Bool
    vars::Vector{Int}
    xa::Vector{Int}
    xb::Vector{Int}
    Gd::Matrix{Float64}
    cd::Vector{Float64}
    Ga::Matrix{Float64}
    ca::Vector{Float64}
    La::Matrix{Float64}
    fun::Union{Nothing,_AffineConditions}
    MD::Matrix{Float64}                  # the wedges' effect on `Gd`'s rows (regime formulation, affine conditions)
    red::Union{Nothing,Matrix{Float64}}  # order 2: the inputs use `red' products` in place of the products (`_lean_reduce`)
end
const _NO_RULES = _NewsRules(false, Int[], Int[], Int[], zeros(0, 0), Float64[], zeros(0, 0), Float64[], zeros(0, 0), nothing, zeros(0, 0), nothing)
"Number of the solver's inputs that a member has."
_lean_nz(c::_NewsRules) = length(c.vars) + (c.red === nothing ? length(c.xa) : size(c.red, 2))

"""
`M` (rows: results, columns: products of variables) as `(L, B)` with `M = L B'` and fewer inner columns, or `nothing` where that saves little: the second-order terms of a
model come from its few equations that are not linear (rank 8 for 39 variables and 300 products in the benchmark), and the paths of a function over the horizon are combinations
of few forms. Rows and columns are first scaled to size 1, so what is dropped is below 1e-15 of the coefficients of the same product and result, whatever the units of the variables.
"""
function _lean_lowrank(M::Matrix{Float64})
    min(size(M)...) >= 8 || return nothing
    one_(x) = x == 0 ? 1.0 : x
    size_ = [one_(maximum(abs, view(M, i, :))) for i in axes(M, 1)]
    A = M ./ size_
    scale = [one_(norm(view(A, :, j))) for j in axes(A, 2)]
    all(isfinite, size_) && all(isfinite, scale) || return nothing
    F = qr!(permutedims(A ./ scale'), ColumnNorm())
    R = F.R
    r = count(i -> abs(R[i, i]) > 1e-15 * abs(R[1, 1]), 1:min(size(R)...))
    (r > 0 && r * (size(M, 1) + size(M, 2)) < 0.8 * length(M)) || return nothing
    L = Matrix{Float64}(undef, size(M, 1), r)
    L[F.p, :] = permutedims(R[1:r, :])
    L .*= size_
    L, Matrix(F.Q)[:, 1:r] .* scale
end
"The rules on combinations of the products of the states."
function _lean_reduce(c::_NewsRules)
    nv, nd = length(c.vars), size(c.Gd, 1)
    (c.ok && length(c.xa) > 8 && (c.fun === nothing || (length(c.fun.f0) == 1 && size(c.fun.cf, 1) == 1))) || return c
    p = nv+1:nv+length(c.xa)
    got = _lean_lowrank(isempty(c.Ga) ? c.Gd[:, p] : vcat(c.Gd[:, p], permutedims(c.Ga[p, :])))
    got === nothing && return c
    L, B = got
    _NewsRules(true, c.vars, c.xa, c.xb, hcat(c.Gd[:, 1:nv], L[1:nd, :]), c.cd, isempty(c.Ga) ? c.Ga : vcat(c.Ga[1:nv, :], permutedims(L[nd+1:end, :])), c.ca, c.La, c.fun, c.MD, B)
end

"""
Whether the model and the effects of past news shocks follow one rule: `ghx` (its columns the states `sv`) and `P`, and the solver's inputs `Gy` and `Go` of either. Judged in
units of the variables' own spread `sd`, so that the answer does not depend on the units of the model, and to 1e-7 of each variable (of each path: `blocks` of rows), or 1e-10 of
the variable's spread where the states have no effect on it (measurement errors: one solver gives zeros, the other 1e-15). At order 2 the two come from different solvers of the first-order problem, which agree to 4e-10 on a model with coefficients of 760,000.
"""
function _one_rule(ghx::Matrix{Float64}, P::AbstractMatrix, sv::Vector{Int}, Gy::Matrix{Float64}, Go::Matrix{Float64}, blocks, sd::Vector{Float64})
    top(A, rows, d) = (x = 0.0; for j in eachindex(d), i in rows; x = max(x, abs(A[i, j]) * d[j]); end; x)
    big = maximum(x -> isfinite(x) ? x : 0.0, sd; init=0.0)
    big > 0 || (big = 1.0)
    unit = [isfinite(x) && x > 1e-13 * big ? x : big for x in sd]   # (a variable that never moves has only rounding errors as its spread)
    us = unit[sv]
    D = ghx .- view(P, :, sv)
    all(i -> top(D, i:i, us) <= max(1e-7 * top(ghx, i:i, us), 1e-10 * unit[i]), axes(ghx, 1)) || return false
    E = Gy .- Go
    all(b -> top(E, b, unit) <= 1e-7 * top(Gy, b, unit), blocks)
end
function _news_rules(h, mp::_SFMap, P0::AbstractMatrix)
    n, ns, sv, P = h.n, h.ns, h.sv, h.P
    (ns > 0 && h.nx > 0 && h.order <= 2) || return _NO_RULES
    regime = h isa ObcHORegime
    aC, aJ = regime ? (h.rg.alt_rows[:, 1:n], h.rg.alt_rows[:, 3n+1:3n+h.nx]) : (h.aC, h.aJ)
    rest = setdiff(1:n, sv)
    Gy, Go = zeros(size(mp.G, 1), n), zeros(size(mp.G, 1), n)
    prods = Int[]
    for (j, (a, b)) in enumerate(zip(mp.ia, mp.ib))
        b > 0 ? push!(prods, j) : a <= n ? (Gy[:, a] = view(mp.G, :, j)) : (Go[:, a-n] = view(mp.G, :, j))
    end
    # the model's own paths and those of past news shocks follow one rule, and only state variables matter for the next period
    sd = sqrt.(max.(diag(h.ghx * P0 * h.ghx') .+ diag(h.ghu * h.Sigma * h.ghu'), 0.0))
    blocks = regime ? [(b-1)*h.N+1:b*h.N for b in 1:h.nb+h.nk] : [h.rows[:, c] for c in 1:h.nc]
    (all(iszero, view(P, :, rest)) && all(iszero, view(aC, :, rest)) && _one_rule(h.ghx, P, sv, Gy, Go, blocks, sd)) || return _NO_RULES
    vars = [j for j in 1:n if any(!iszero, view(Gy, :, j))]
    G = hcat(Gy[:, vars], mp.G[:, prods])
    La = permutedims(hcat(aC[:, sv], aJ))
    xa, xb = mp.ia[prods], mp.ib[prods]
    regime || return _NewsRules(true, vars, xa, xb, G, mp.c, zeros(0, 0), Float64[], La, nothing, zeros(0, 0), nothing)
    N, T, nb, nk, rg = h.N, h.T, h.nb, h.nk, h.rg
    ra = [(b - 1) * N + t for b in 1:nb for t in 1:T]
    ca = [mp.c[(b-1)*N+t] + rg.alt_rows[b, end] for b in 1:nb for t in 1:T]
    Ga = permutedims(G[ra, :])
    fun = _affine_conditions(rg)
    if fun === nothing
        rc = [(nb + j - 1) * N + t for t in 1:N for j in 1:nk]
        return _NewsRules(true, vars, xa, xb, G[rc, :], mp.c[rc], Ga, ca, La, nothing, zeros(0, 0), nothing)
    end
    nf = length(fun.f0)
    Gd, cd, MD = zeros(nf * N, size(G, 2)), zeros(nf * N), zeros(nf * N, h.nws)
    for f in 1:nf, j in 1:nk
        c = fun.cf[j, f]
        c == 0 && continue
        for t in 1:N
            r = (nb + j - 1) * N + t
            cd[(f-1)*N+t] += c * mp.c[r]
            for q in axes(G, 2); Gd[(f-1)*N+t, q] += c * G[r, q]; end
            for q in 1:h.nws; MD[(f-1)*N+t, q] += c * rg.Wcv[(t-1)*nk+j, q]; end
        end
    end
    for f in 1:nf, t in 1:N; cd[(f-1)*N+t] += fun.f0[f]; end
    _NewsRules(true, vars, xa, xb, Gd, cd, Ga, ca, La, fun, MD, nothing)
end

# ------------------------------------------------------------------------------------------------ the regime search of one member
"The solution of a regime: the wedges `ix` are `X` times the residuals of their equations, which change the functions of the path (LCP: the gaps) by `K` times them. `id`: its number."
mutable struct _LeanFactor                      # (never changed; mutable so that it is passed on without copies)
    ix::Vector{Int}
    ok::Bool
    X::Matrix{Float64}
    K::Matrix{Float64}
    id::Int
end
const _LEAN_LIMIT = Ref(128 * 2^20)            # bytes of factors that are kept

mutable struct _LeanWork
    kept::Dict{NTuple{4,UInt64},_LeanFactor}                     # by the guess, up to 256 periods
    long::Dict{Vector{UInt64},_LeanFactor}                       # longer ones
    bytes::Int
    Z::Vector{UInt64}                    # the guess: W words for every constraint
    Y::Vector{UInt64}
    S::Vector{UInt64}                    # signs of the functions, W words each
    seen::Matrix{UInt64}
    g::Vector{Float64}
    r::Vector{Float64}                   # the residuals of the wedge equations of one member, where `have` says so
    have::Vector{Int}
    member::Int
    x::Vector{Float64}
    e::Union{Nothing,_LeanFactor}        # the factors of the last solution (`nothing`: no wedges)
    C::Matrix{Float64}
    bound::Any                           # `_lean_hopeless`
    top::Vector{Float64}                 # `_lean_reach`
    made::Int                            # factors made so far (`id`), and how often all were forgotten
    cleared::Int
end
_LeanWork() = _LeanWork(Dict{NTuple{4,UInt64},_LeanFactor}(), Dict{Vector{UInt64},_LeanFactor}(), 0, UInt64[], UInt64[], UInt64[], zeros(UInt64, 0, 0), Float64[], Float64[], Int[], 0, Float64[], nothing, zeros(0, 0), nothing, Float64[], 0, 0)

function _lean_factor!(w::_LeanWork, h, c::_NewsRules, W::Int)
    e = _lean_kept(w)
    e === nothing || return e
    T, rg = h.T, h.rg
    ix = Int[]
    for b in 1:h.nb, t in 1:T
        (w.Z[(rg.jb[b]-1)*W+(t-1)>>6+1] >> ((t - 1) & 63)) & 1 == 1 && push!(ix, (b - 1) * T + t)
    end
    _lean_keep!(w, ix, rg.R[ix, ix], c.MD, 0.0)
end
"The factor of the guess `w.Z`: the wedges `ix` with the matrix `A` of their equations; `MD`: the effect of all wedges on the path. `least`: smallest pivot allowed."
function _lean_keep!(w::_LeanWork, ix::Vector{Int}, A::Matrix{Float64}, MD::Matrix{Float64}, least::Float64)
    n = length(ix)
    F = lu!(A; check=false)
    ok = issuccess(F) && all(i -> abs(F.factors[i, i]) > least, 1:n)
    X = zeros(0, 0)
    if ok
        X = zeros(n, n)
        for i in 1:n; X[i, i] = -1.0; end
        ldiv!(F, X)
    end
    K = ok ? MD[:, ix] * X : zeros(0, 0)
    ok = ok && all(isfinite, X) && all(isfinite, K)
    size_ = 8 * (length(K) + length(X)) + 400
    if w.bytes + size_ > _LEAN_LIMIT[]
        empty!(w.kept); empty!(w.long); w.bytes = 0; w.made = 0; w.cleared += 1
    end
    w.bytes += size_
    e = _LeanFactor(ix, ok, X, K, w.made += 1)
    length(w.Z) <= 4 ? (w.kept[_lean_key(w.Z)] = e) : (w.long[copy(w.Z)] = e)
    e
end
@inline _lean_key(Z::Vector{UInt64}) = (n = length(Z); @inbounds (Z[1], n > 1 ? Z[2] : UInt64(0), n > 2 ? Z[3] : UInt64(0), n > 3 ? Z[4] : UInt64(0)))
@inline _lean_kept(w::_LeanWork) = length(w.Z) <= 4 ? get(w.kept, _lean_key(w.Z), nothing) : get(w.long, w.Z, nothing)

# g = d + K r[ix] (n rows), four columns at a time
@inline function _lean_combine!(g::Vector{Float64}, d::AbstractVector{Float64}, n::Int, K::Matrix{Float64}, r::AbstractVector{Float64}, ix::Vector{Int})
    m, j = length(ix), 0
    @inbounds begin
        @simd ivdep for i in 1:n; g[i] = d[i]; end
        while j + 4 <= m
            x1, x2, x3, x4 = r[ix[j+1]], r[ix[j+2]], r[ix[j+3]], r[ix[j+4]]
            @simd ivdep for i in 1:n
                g[i] = muladd(K[i, j+4], x4, muladd(K[i, j+3], x3, muladd(K[i, j+2], x2, muladd(K[i, j+1], x1, g[i]))))
            end
            j += 4
        end
        while j < m
            j += 1
            x1 = r[ix[j]]
            @simd ivdep for i in 1:n; g[i] = muladd(K[i, j], x1, g[i]); end
        end
    end
    nothing
end
# the wedges x[1:m] = X r[ix]; false where one is not a number
@inline function _lean_wedge_values!(x::Vector{Float64}, e::_LeanFactor, r::AbstractVector{Float64})
    m, ok = length(e.ix), true
    @inbounds begin
        for i in 1:m; x[i] = 0.0; end
        for j in 1:m
            t = r[e.ix[j]]
            @simd ivdep for i in 1:m; x[i] = muladd(e.X[i, j], t, x[i]); end
        end
        for i in 1:m; ok &= isfinite(x[i]); end
    end
    ok
end

"Bits of `x < 0` for the `N` numbers after `off`; returns whether one is within `tie` of zero or not a number."
@inline function _lean_signs!(S::Vector{UInt64}, at::Int, x::StridedVector{Float64}, off::Int, N::Int, tie::Float64)
    near = 0x00
    k = 0
    GC.@preserve x begin
        p = pointer(x, off + 1)
        @inbounds while k < N
            u, m, j = UInt64(0), min(64, N - k), 0
            while j + 8 <= m
                v = unsafe_load(Ptr{_Vec8}(p + 8 * (k + j)))
                u |= UInt64(_vec_below(v, 0.0)) << j
                near |= _vec_near(v, tie)
                j += 8
            end
            while j < m
                v = unsafe_load(p, k + j + 1)
                u |= UInt64(v < 0.0) << j
                near |= !(abs(v) > tie)
                j += 1
            end
            S[at+k>>6+1] = u
            k += 64
        end
    end
    near != 0x00
end
# eight comparisons at a time, as the bits of a byte
const _Vec8 = NTuple{8,VecElement{Float64}}
@inline _vec_fill(x::Float64) = (v = VecElement(x); (v, v, v, v, v, v, v, v))
@inline _vec_below(x::_Vec8, c::Float64) = Base.llvmcall("%c = fcmp olt <8 x double> %0, %1\n%b = bitcast <8 x i1> %c to i8\nret i8 %b", UInt8, Tuple{_Vec8,_Vec8}, x, _vec_fill(c))
@inline _vec_near(x::_Vec8, t::Float64) =                                 # |x| <= t, or not a number
    Base.llvmcall("%a = fcmp ule <8 x double> %0, %1\n%b = fcmp uge <8 x double> %0, %2\n%c = and <8 x i1> %a, %b\n%d = bitcast <8 x i1> %c to i8\nret i8 %d",
                  UInt8, Tuple{_Vec8,_Vec8,_Vec8}, x, _vec_fill(t), _vec_fill(-t))

"""
OccBin's guess and verify (`_regime_iterate`) of one member from the reference regime: `d` the functions of the path without wedges. 1: solved, with the factors `w.e` of
the regime (`nothing`: no wedges), the wedges in `w.x` and the functions of the path in `w.g`; `src` gives the residuals of the wedge equations (`_lean_residuals!`); 0: not settled; -1: a regime change beyond the horizon is asked for; 2: a value too close to a tie.
"""
function _lean_search!(w::_LeanWork, h, c::_NewsRules, d::AbstractVector{Float64}, src)
    fun = c.fun::_AffineConditions
    N, T, nc, nf = h.N, h.T, h.nc, length(fun.f0)
    none = true                                              # most members: nothing binds
    @inbounds for j in 1:nc
        f, s = fun.fb[j], fun.sb[j]
        tie, off, any_ = fun.tie[f], (f - 1) * N, false
        @simd for t in 1:N; any_ |= !(s * d[off+t] > tie); end
        none &= !any_
    end
    w.e = nothing
    none && return 1
    W = cld(N, 64)
    last_ = N & 63 == 0 ? ~UInt64(0) : (UInt64(1) << (N & 63)) - 1
    if length(w.Z) != nc * W || length(w.S) != nf * W || length(w.g) != nf * N || length(w.r) != h.nws
        w.Z, w.Y, w.S, w.seen = zeros(UInt64, nc * W), zeros(UInt64, nc * W), zeros(UInt64, nf * W), zeros(UInt64, nc * W, _HOR_MAXIT)
        w.g, w.r, w.have, w.x, w.member = zeros(nf * N), zeros(h.nws), zeros(Int, h.nws), zeros(h.nws), 0
    end
    Z, Y, S, seen, g = w.Z, w.Y, w.S, w.seen, w.g
    fill!(Z, 0)
    w.member += 1
    local e::Union{Nothing,_LeanFactor} = nothing
    @inbounds for it in 1:_HOR_MAXIT
        if it > 1
            for j in 1:nc, t in T+1:N                         # a regime change after the last wedge period
                (Z[(j-1)*W+(t-1)>>6+1] >> ((t - 1) & 63)) & 1 == 1 && return -1
            end
            if all(iszero, Z)
                e = nothing
                copyto!(g, d)
            else
                f = _lean_factor!(w, h, c, W)
                f.ok || return 0
                e = f
                _lean_residuals!(w, src, f.ix)
                _lean_combine!(g, d, nf * N, f.K, w.r, f.ix)
            end
        end
        near = false
        for f in 1:nf
            near |= it > 1 ? _lean_signs!(S, (f - 1) * W, g, (f - 1) * N, N, fun.tie[f]) : _lean_signs!(S, (f - 1) * W, d, (f - 1) * N, N, fun.tie[f])
        end
        near && return 2
        changed = false
        for j in 1:nc, q in 1:W
            all_ = q == W ? last_ : ~UInt64(0)
            zj, u = Z[(j-1)*W+q], S[(fun.fb[j]-1)*W+q]
            B = fun.sb[j] > 0 ? u : ~u & all_
            R = ~B
            if fun.fr[j] > 0
                v = S[(fun.fr[j]-1)*W+q]
                R = fun.sr[j] > 0 ? v : ~v & all_
            end
            in_, out = B & ~zj, R & zj
            changed |= (in_ | out) != 0
            Y[(j-1)*W+q] = (zj & ~out) | in_
        end
        if !changed
            e === nothing && return 1
            _lean_wedge_values!(w.x, e, w.r) || return 0
            w.e = e
            return 1
        end
        for k in 1:it-1                                       # the iteration cycles
            same = true
            for q in eachindex(Z); same &= seen[q, k] == Z[q]; end
            same && return 0
        end
        for q in eachindex(Z); seen[q, it] = Z[q]; Z[q] = Y[q]; end
    end
    0
end

"The residuals of the wedge equations from the solver's inputs `z` and last period's states and the shocks `l`."
struct _LeanInputs{Z,L}
    c::_NewsRules
    z::Z
    l::L
    T::Int
end
# the residuals `ix` of the wedge equations of the current member, into `w.r`
function _lean_residuals!(w::_LeanWork, src::_LeanInputs, ix::Vector{Int})
    c, z, l, T = src.c, src.z, src.l, src.T
    @inbounds for s in ix
        w.have[s] == w.member && continue
        w.have[s] = w.member
        v = c.ca[s]
        @simd for q in axes(c.Ga, 1); v += c.Ga[q, s] * z[q]; end
        if (s - 1) % T == 0
            b = (s - 1) ÷ T + 1
            @simd for q in axes(c.La, 1); v += c.La[q, b] * l[q]; end
        end
        w.r[s] = v
    end
end

"""
The iteration of `solve_active_set` (obc_solvers.jl) for one member of the LCP formulation, `q` its gaps without wedges (all rows): the results of `_lean_search!`, with the
gaps in `w.g`; the rows beyond the horizon are checked too.
"""
function _lean_lcp!(w::_LeanWork, h, q::AbstractVector{Float64})
    ns, N, tol = h.nT, h.NR, h.tol
    w.e = nothing
    neg = false
    @inbounds @simd for i in 1:N; neg |= !(q[i] >= 0.0); end
    neg || return 1                                          # most members: nothing binds
    size_ = big = 1.0
    lo, nan_ = Inf, false
    @inbounds begin
        @simd for i in 1:N; nan_ |= isnan(q[i]); end
        nan_ && return 0
        @fastmath @simd for i in 1:ns; size_ = max(size_, abs(q[i])); end
        big = size_
        @fastmath @simd for i in ns+1:N; big = max(big, abs(q[i])); end
        @fastmath @simd for i in 1:N; lo = min(lo, q[i]); end
    end
    lo >= -1e-8 * big && return 1
    (isfinite(size_) && isfinite(big)) || return 0
    W = cld(ns, 64)
    if length(w.Z) != W || length(w.S) != W || length(w.g) != N || length(w.x) != ns
        w.Z, w.Y, w.S, w.seen = zeros(UInt64, W), zeros(UInt64, W), zeros(UInt64, W), zeros(UInt64, W, 60)
        w.g, w.r, w.have, w.x, w.member = zeros(N), zeros(ns), zeros(Int, ns), zeros(ns), 0
    end
    Z, S, seen, g, x, tolq = w.Z, w.S, w.seen, w.g, w.x, tol * size_
    w.member += 1
    _lean_below!(Z, q, ns, -tolq)
    @inbounds for it in 1:60
        for k in 1:it-1                                       # the iteration cycles
            same = true
            for j in 1:W; same &= seen[j, k] == Z[j]; end
            same && return 0
        end
        for j in 1:W; seen[j, it] = Z[j]; end
        if all(iszero, Z)
            _lean_below!(S, q, ns, -tolq)
            if all(iszero, S)                                 # (only gaps within the tolerance, or beyond the horizon)
                return lo >= -tolq || _lean_beyond_ok(q, ns, N, tol * big) ? 1 : 0
            end
            copyto!(Z, S)
            continue
        end
        e = _lean_kept(w)
        if e === nothing
            ix = [i for i in 1:ns if (Z[(i-1)>>6+1] >> ((i - 1) & 63)) & 1 == 1]
            e = _lean_keep!(w, ix, _lcp_M(h)[ix, ix], h.Mf, _lcp_least(h))
        end
        f = e::_LeanFactor
        f.ok || return 0
        _lean_wedge_values!(x, f, q) || return 0
        _lean_combine!(g, q, N, f.K, q, f.ix)
        _lean_below!(S, g, ns, -tolq)
        changed = false
        for j in 1:W
            S[j] &= ~Z[j]
            changed |= S[j] != 0
        end
        for (j, i) in enumerate(f.ix)
            x[j] < -tolq && (changed = true; Z[(i-1)>>6+1] &= ~(UInt64(1) << ((i - 1) & 63)))
        end
        if !changed
            v = 0.0
            for (j, i) in enumerate(f.ix); v = max(v, -g[i] / size_, abs((x[j] / size_) * (g[i] / size_))); end
            v <= tol && _lean_beyond_ok(g, ns, N, tol * big) || return 0
            w.e = f
            return 1
        end
        for j in 1:W; Z[j] |= S[j]; end
    end
    0
end
function _lean_below!(S::Vector{UInt64}, x::StridedVector{Float64}, n::Int, c::Float64)
    k = 0
    GC.@preserve x begin
        p = pointer(x)
        @inbounds while k < n
            u, m, j = UInt64(0), min(64, n - k), 0
            while j + 8 <= m
                u |= UInt64(_vec_below(unsafe_load(Ptr{_Vec8}(p + 8 * (k + j))), c)) << j
                j += 8
            end
            while j < m; u |= UInt64(unsafe_load(p, k + j + 1) < c) << j; j += 1; end
            S[k>>6+1] = u
            k += 64
        end
    end
end
function _lean_beyond_ok(g::AbstractVector{Float64}, ns::Int, N::Int, tol::Float64)
    ok = true
    @inbounds @simd for i in ns+1:N; ok &= g[i] >= -tol; end
    ok
end

"The factors for wedges `W` found by the general code (`w.r`: all residuals, `d`: the path without wedges), as `_lean_search!` leaves them; `nothing`: no wedges."
function _lean_solution!(w::_LeanWork, h::ObcHORegime, c::_NewsRules, W::AbstractVector{Float64}, d::AbstractVector{Float64})
    T, words, n = h.T, cld(h.N, 64), length(d)
    length(w.Z) == h.nc * words || (w.Z = zeros(UInt64, h.nc * words))
    length(w.g) == n || (w.g = zeros(n))
    length(w.x) == h.nws || (w.x = zeros(h.nws))
    fill!(w.Z, 0)
    for s in eachindex(W)
        W[s] == 0 && continue
        b, t = divrem(s - 1, T)
        w.Z[(h.rg.jb[b+1]-1)*words+t>>6+1] |= UInt64(1) << (t & 63)
    end
    all(iszero, w.Z) && return nothing
    e = _lean_factor!(w, h, c, words)
    (e.ok && _lean_wedge_values!(w.x, e, w.r)) || return nothing
    _lean_combine!(w.g, d, n, e.K, w.r, e.ix)
    e
end

# ------------------------------------------------------------------------------------------------ members that the search leaves open
"""
True if the complete search (`_hor_search`) is known to fail for a point that the guess-and-verify iteration left open: what remains needs the integer programme, which
`obc_milp_time_limit = 0` rules out. The linear programme that tells whether there is a proof is then of interest for the message only. `a`, `A`: `_hor_inputs`.
"""
function _hor_hopeless(h::ObcHORegime, a::AbstractVector, A::AbstractMatrix)
    h.root_milp_time_limit > 0 && return false
    rg = h.rg
    tie = _tie(rg)
    (tie === nothing || !tie.mirror) && return true
    # the offsets of the tied wedges: where they are not zero only the integer programme is left
    qmax, T = maximum(abs, view(A, :, tie.primary)), rg.T
    @inbounds for t in 1:T, s in 1:T
        g = 0.0
        for (o, blk) in enumerate(tie.secondary), (e, i) in enumerate(tie.secondary)
            g -= tie.Mblocks[blk][s, t] * tie.Coi[o, e] * a[(i-1)*T+t]
        end
        abs(g) > 1.01e-8 * max(qmax, 1e-300) && return true
    end
    M, q, G = _lcp_from(rg, a, view(A, :, tie.primary))
    G === nothing || return true
    y, st, _ = solve_active_set(view(M, 1:rg.T, :), view(q, 1:rg.T); tol=1e-8)
    !(st == :ok && _verify_lcp(M, q, y, rg.T, 1e-8))
end

"The part of `_hor_hopeless` that does not depend on the point."
_hor_never(h::ObcHORegime) = !(h.root_milp_time_limit > 0) && (tie = _tie(h.rg); tie === nothing || !tie.mirror)

"""
`_hor_hopeless` for a member from the inputs `z`, `l` of `_lean_residuals!`: true where the tied wedges' offsets are too large whatever the size of the path (a bound of it is
used); false: not decided.
"""
function _lean_hopeless(w::_LeanWork, h::ObcHORegime, c::_NewsRules, z, l, x1)
    h.root_milp_time_limit > 0 && return false
    tie = _tie(h.rg)
    (tie === nothing || !tie.mirror) && return true
    (length(tie.secondary) >= 1 && !isempty(c.Ga)) || return false
    T, N, p, nv = h.T, h.N, tie.primary::Int, length(c.vars)
    if w.bound === nothing                                   # the largest coefficients of the primary residual over all periods, a triangle inequality away from its size
        rows = (p-1)*N+1:p*N
        g = Float64[maximum(abs, view(h.Gall, rows, v)) for v in c.vars]
        for (a, b) in zip(c.xa, c.xb)
            x = h.Gall[rows, h.n+(a-1)*h.ns+b]
            a == b || (x .+= view(h.Gall, rows, h.n + (b - 1) * h.ns + a))
            push!(g, maximum(abs, x))
        end
        w.bound = vcat(g, maximum(abs, view(h.c0all, rows)) + abs(h.rg.alt_rows[p, end]))
    end
    top = _lean_top(w.bound::Vector{Float64}, c, z, l, x1, p)
    w.member += 1
    _lean_residuals!(w, _LeanInputs(c, z, l, T), [(i - 1) * T + t for i in tie.secondary for t in 1:T])
    _lean_offsets(tie.Mblocks::Vector{Matrix{Float64}}, tie.Coi::Matrix{Float64}, tie.secondary::Vector{Int}, w.r, T, 1.01e-8 * max(top, 1e-300))
end
# a bound of the primary residual's path
function _lean_top(g::Vector{Float64}, c::_NewsRules, z, l, x1, p::Int)
    top, nv = g[end], length(c.vars)
    @inbounds for j in 1:nv; top += g[j] * abs(z[j]); end
    @inbounds for j in eachindex(c.xa); top += g[nv+j] * abs(x1[c.xa[j]] * x1[c.xb[j]]); end
    @inbounds for q in axes(c.La, 1); top += abs(c.La[q, p] * l[q]); end
    top
end
function _lean_offsets(M::Vector{Matrix{Float64}}, Coi::Matrix{Float64}, sec::Vector{Int}, r::Vector{Float64}, T::Int, lim::Float64)
    @inbounds for t in 1:T, s in 1:T
        v = 0.0
        for (o, blk) in enumerate(sec), (e, i) in enumerate(sec); v -= M[blk][s, t] * Coi[o, e] * r[(i-1)*T+t]; end
        abs(v) > lim && return true
    end
    false
end

"The complete search of one point of the regime formulation: the wedges; `nothing` and how to get the text of the error where there is no solution."
function _news_complete(h::ObcHORegime, y::Vector{Float64}, x1::Vector{Float64}, o::Vector{Float64}, prev::Vector{Float64}, u::Vector{Float64}, beyond::Bool=false)
    function search(give_up::Bool)
        give_up && (beyond || _hor_never(h)) && return nothing
        z = vcat(y, h.order == 2 ? kron(x1, x1) : Float64[], o)
        a, Ycv, A = _hor_inputs(h, z, prev, u)
        give_up && _hor_hopeless(h, a, A) && return nothing
        _hor_period(h, a, Ycv, A, 0)[1]
    end
    try
        w = @lock _SF_SEARCH_LOCK search(true)
        w === nothing || return w, ""
        return nothing, () -> try
            @lock _SF_SEARCH_LOCK search(false)
            ""
        catch e
            _sf_solve_error(e) || rethrow()
            sprint(showerror, e)
        end
    catch e
        _sf_solve_error(e) || rethrow()
        return nothing, sprint(showerror, e)
    end
end

"The text of an error kept as text or as the function that finds it out."
_sf_text(e) = e isa AbstractString ? String(e) : String(e())

# ------------------------------------------------------------------------------------------------ the wedges of a block of members
"""
The last period in which one function `s (cd + Gd z)` of the path (a column `cd`, rows of `Gd`: periods) can be at `tie` or below for one of the members `cols`: the later
values are above it by the triangle inequality with the largest input of these members, so that a member without a binding period up to there has none.
"""
function _lean_reach(w::_LeanWork, Gd::Matrix{Float64}, cd::Vector{Float64}, s::Float64, tie::Float64, Zq, cols::UnitRange{Int})
    n, nz = size(Gd)
    length(w.top) == nz || (w.top = zeros(nz))
    top = w.top
    fill!(top, 0.0)
    @inbounds for m in cols
        @simd for j in 1:nz; a = abs(Zq[j, m]); top[j] = ifelse(a <= top[j], top[j], a); end        # (not a number: stays, and reaches the end)
    end
    @inbounds for t in n:-1:1
        b = 0.0
        @simd for j in 1:nz; b += abs(Gd[t, j]) * top[j]; end
        s * cd[t] - b * (1 + 1e-10) > tie || return t
    end
    0
end
# the rows after `A` of the member `m`, column `r` of C
function _lean_rest!(C::Matrix{Float64}, r::Int, A::Int, Gd::Matrix{Float64}, cd::Vector{Float64}, Zq, m::Int)
    n, nz = size(Gd)
    @inbounds begin
        @simd ivdep for i in A+1:n; C[i, r] = cd[i]; end
        for j in 1:nz
            x = Zq[j, m]
            @simd ivdep for i in A+1:n; C[i, r] = muladd(Gd[i, j], x, C[i, r]); end
        end
    end
end
"`C[1:A, r] = cd + Gd z` for the members `cols`."
function _lean_paths!(C::Matrix{Float64}, A::Int, Gd::Matrix{Float64}, cd::Vector{Float64}, Zq, cols::UnitRange{Int})
    R = length(cols)
    @inbounds for r in 1:R; @simd ivdep for i in 1:A; C[i, r] = cd[i]; end; end
    A > 0 && mul!(view(C, 1:A, 1:R), view(Gd, 1:A, :), view(Zq, :, cols), 1.0, 1.0)
end
"""
The wedges of the members `cols`: `Zq` the solver's inputs, `L` last period's totals of the states and the shocks (columns: members). Adds their effect `V w` to the columns of
`D`, marks the binding constraints in `flags` and lists the members that need the complete search in `open` (`true`: a regime change beyond the horizon).
"""
function _lean_wedges!(w::_LeanWork, h::ObcHORegime, c::_NewsRules, cols::UnitRange{Int}, Zq, L, V::Matrix{Float64}, D, flags, open::Vector{Tuple{Int,Bool}})
    nd = size(c.Gd, 1)
    R = length(cols)
    size(w.C) == (nd, max(R, _SF_CHUNK)) || (w.C = Matrix{Float64}(undef, nd, max(R, _SF_CHUNK)))
    C = w.C
    fun = c.fun
    one_ = fun !== nothing && h.nc == 1 && length(fun.f0) == 1
    A = one_ ? _lean_reach(w, c.Gd, c.cd, fun.sb[1], fun.tie[1], Zq, cols) : nd
    A > 3nd ÷ 4 && (A = nd)
    _lean_paths!(C, A, c.Gd, c.cd, Zq, cols)
    slow = Int[]
    if c.fun === nothing
        append!(slow, 1:R)
    else
        for (r, m) in enumerate(cols)
            if one_
                s, tie, any_ = fun.sb[1], fun.tie[1], false
                @inbounds @simd for t in 1:A; any_ |= !(s * C[t, r] > tie); end
                any_ || continue
                A < nd && _lean_rest!(C, r, A, c.Gd, c.cd, Zq, m)
            end
            code = _lean_search!(w, h, c, view(C, :, r), _LeanInputs(c, view(Zq, :, m), view(L, :, m), h.T))
            e = w.e
            if code == 2
                push!(slow, r)
            elseif code != 1
                push!(open, (m, code == -1))
            elseif e !== nothing
                _lean_add!(D, flags, m, h, V, e.ix, w.x)
            end
        end
    end
    isempty(slow) || _lean_exact!(w, h, c, cols, slow, Zq, L, V, D, flags, open)
    nothing
end

# D[:, m] += V[:, ix] x, and the constraints that bind in the first period
@inline function _lean_add!(D, flags, m::Int, h::ObcHORegime, V::Matrix{Float64}, ix, x)
    big = 1.0
    @inbounds for q in eachindex(ix); big = max(big, abs(x[q])); end
    @inbounds for (q, s) in enumerate(ix)
        v = x[q]
        v == 0.0 && continue
        (s - 1) % h.T == 0 && abs(v) > 1e-9 * big && (flags[m, h.rg.jb[(s-1)÷h.T+1]] = true)
        @simd ivdep for i in axes(V, 1); D[i, m] = muladd(V[i, s], v, D[i, m]); end
    end
end

# members whose conditions are tested as they are written: not affine, or a value close to a tie
function _lean_exact!(w::_LeanWork, h::ObcHORegime, c::_NewsRules, cols, slow::Vector{Int}, Zq, L, V, D, flags, open)
    N, T, nk, nb, R = h.N, h.T, h.nk, h.nb, length(slow)
    pa, pY = Matrix{Float64}(undef, h.nws, R), Matrix{Float64}(undef, nk * N, R)
    for (j, r) in enumerate(slow)
        m = cols[r]
        w.member += 1
        length(w.r) == h.nws || (w.r = zeros(h.nws); w.have = zeros(Int, h.nws))
        _lean_residuals!(w, _LeanInputs(c, view(Zq, :, m), view(L, :, m), T), collect(1:h.nws))
        pa[:, j] = w.r
    end
    if c.fun === nothing
        for (j, r) in enumerate(slow); pY[:, j] = view(w.C, :, r); end
    else
        G, c0 = _lean_condition_paths(h, c)
        mul!(pY, G, Zq[:, cols[slow]])
        pY .+= c0
    end
    W, good = zeros(h.nws, R), Vector{Bool}(undef, R)
    _hor_solve!(W, good, h, pa, pY)
    all_ = 1:h.nws
    for (j, r) in enumerate(slow)
        good[j] ? _lean_add!(D, flags, cols[r], h, V, all_, view(W, :, j)) : push!(open, (cols[r], false))
    end
    nothing
end
"The paths of the condition variables themselves, `(t-1) k + j` by row, on the inputs of `c`."
function _lean_condition_paths(h::ObcHORegime, c::_NewsRules)
    N, nk, nb, n, ns = h.N, h.nk, h.nb, h.n, h.ns
    if c.red !== nothing                                     # one variable and one function of it
        f = c.fun::_AffineConditions
        return c.Gd ./ f.cf[1, 1], (c.cd .- f.f0[1]) ./ f.cf[1, 1]
    end
    rc = [(nb + j - 1) * N + t for t in 1:N for j in 1:nk]
    cols = Vector{Float64}[h.Gall[rc, v] for v in c.vars]
    for (a, b) in zip(c.xa, c.xb)
        g = h.Gall[rc, n+(a-1)*ns+b]
        a == b || (g .+= view(h.Gall, rc, n + (b - 1) * ns + a))
        push!(cols, g)
    end
    reduce(hcat, cols), h.c0all[rc]
end

function _lean_wedges!(w::_LeanWork, h::ObcHO, c::_NewsRules, cols::UnitRange{Int}, Zq, L, V::Matrix{Float64}, D, flags, open::Vector{Tuple{Int,Bool}}, err::Ref{Any}=Ref{Any}(""))
    R, T = length(cols), h.nT ÷ h.nc
    m0 = max(R, _SF_CHUNK)
    size(w.C) == (h.NR, m0) || (w.C = Matrix{Float64}(undef, h.NR, m0))
    Q = view(w.C, :, 1:R)
    A = h.nc == 1 && h.rows[1, 1] == 1 ? max(_lean_reach(w, c.Gd, c.cd, 1.0, 0.0, Zq, cols), 1) : h.NR
    A > 3h.NR ÷ 4 && (A = h.NR)
    _lean_paths!(w.C, A, c.Gd, c.cd, Zq, cols)
    @inbounds for (r, m) in enumerate(cols), j in 1:h.nc
        v = Q[h.rows[1, j], r]
        for q in axes(c.La, 1); v += c.La[q, j] * L[q, m]; end
        Q[h.rows[1, j], r] = v
    end
    all_ = 1:h.nT
    for (r, m) in enumerate(cols)
        neg = false
        @inbounds @simd for i in 1:A; neg |= !(Q[i, r] >= 0.0); end
        neg || continue                                      # nothing binds
        A < h.NR && _lean_rest!(w.C, r, A, c.Gd, c.cd, Zq, m)
        code = _lean_lcp!(w, h, view(Q, :, r))
        e = w.e
        if code == 1
            e === nothing || _lean_add_lcp!(D, flags, m, T, V, e.ix, w.x)
            continue
        end
        try
            x = @lock _SF_SEARCH_LOCK _ho_lcp(h, Q[:, r], 0)
            _lean_add_lcp!(D, flags, m, T, V, all_, x)
        catch er
            _sf_solve_error(er) || rethrow()
            err[] = sprint(showerror, er)
            push!(open, (m, false))
        end
    end
    nothing
end
@inline function _lean_add_lcp!(D, flags, m::Int, T::Int, V::Matrix{Float64}, ix, x)
    big = 1.0
    @inbounds for q in eachindex(ix); big = max(big, abs(x[q])); end
    @inbounds for (q, s) in enumerate(ix)
        v = x[q]
        v == 0.0 && continue
        (s - 1) % T == 0 && v > 1e-9 * big && (flags[m, (s-1)÷T+1] = true)
        @simd ivdep for i in axes(V, 1); D[i, m] = muladd(V[i, s], v, D[i, m]); end
    end
end

# ------------------------------------------------------------------------------------------------ orthogonal draws
"The largest eigenvalue of a positive semi-definite matrix by the power method, to 1e-7 of its size (it sets the damping of `_sf_project!`)."
function _sf_largest(K::Matrix{Float64})
    m = size(K, 1)
    v, u = [1.0 + 0.01 * (i - 1) for i in 1:m], zeros(m)
    old = l = 0.0
    for it in 1:200
        mul!(u, K, v)
        l = dot(u, v) / dot(v, v)
        t = norm(u)
        t > 0 || return 0.0
        v .= u ./ t
        it > 4 && abs(l - old) < 1e-7 * l && return l
        old = l
    end
    eigmax(Symmetric(K))
end

"""
`_sf_basis` (transposed) from the cross products `K = B'B` of the columns `B`, scaled to length one: the eigenvalues of `K` are the squared singular values of `B`, its eigenvectors the
right ones. A direction of relative variance w is known to about 1e-16 / w: 1e-9 where the damping (1e-7) begins to act, and of those below 1e-13 nothing is kept.
"""
function _sf_basis_by_row(B::Matrix{Float64}, K::Matrix{Float64})
    F = eigen(Symmetric(K); alg=LinearAlgebra.DivideAndConquer())
    w = F.values
    f = [x > 0 ? x^2 / (x^2 + (1e-7 * w[end])^2) : 0.0 for x in w]
    k = findall(>(1e-12), f)
    B * (F.vectors[:, k] .* sqrt.(f[k] ./ w[k])')
end

"""
`_sf_basis` and the projections of `_sf_orthogonalise` without a singular value decomposition: `Z` (N x k, centred columns) loses the directions of the centred columns of
`A` (N x m, overwritten). A direction of relative variance w (the largest: w0) keeps the share `(c^2 / (w^2 + c^2))^2` of a draw, `c = 1e-7 w0`. Where every direction is
either well determined (`w > 1e-5 w0`) or an exact linear combination of the others, that is the projection on the complement plus `c^4 (A A')^-4 Z`, from the normal
equations applied twice. Else, with a direction near the damping, `_sf_basis_by_row`. Returns the number of directions removed.
"""
function _sf_project!(A::Matrix{Float64}, Z::Matrix{Float64})
    N, m0 = size(A)
    k = size(Z, 2)
    sd = [norm(view(A, :, i)) for i in 1:m0]
    keep = findall(>(1e-12 * max(1.0, maximum(sd; init=0.0))), sd)
    isempty(keep) && return 0
    m = length(keep)
    B = Matrix{Float64}(undef, N, m)
    @inbounds for (j, i) in enumerate(keep)
        s = 1 / sd[i]
        @simd for r in 1:N; B[r, j] = A[r, i] * s; end
    end
    K = Matrix(Symmetric(BLAS.syrk('U', 'T', 1.0, B), :U))
    # pivoted Cholesky factorisation: the directions that are not combinations of the others
    L, d, pv, r = zeros(m, m), diag(K), collect(1:m), 0
    @inbounds while r < m
        b = r + 1
        for i in r+2:m; d[pv[i]] > d[pv[b]] && (b = i); end
        d[pv[b]] > 1e-12 || break
        pv[b], pv[r+1] = pv[r+1], pv[b]
        t = pv[r+1]
        q = sqrt(d[t])
        L[t, r+1] = q
        for i in r+2:m
            a = pv[i]
            e = K[a, t]
            for j in 1:r; e -= L[a, j] * L[t, j]; end
            L[a, r+1] = e / q
            d[a] -= L[a, r+1]^2
        end
        r += 1
    end
    on, off = pv[1:r], pv[r+1:end]
    F = LowerTriangular(L[on, 1:r])
    Fi = inv(F)
    nrm = norm(Fi' * Fi)                                     # 1 / nrm: a lower bound of the smallest relative variance
    w0 = tr(K)                                               # an upper bound of the largest
    good = isfinite(nrm)
    if good && nrm * w0 > 3e3
        w0 = _sf_largest(K)
        good = nrm * w0 < 1e5
    end
    if good
        Br = B[:, on]
        X = hcat(Z, B[:, off])                               # the exact combinations are checked on the way
        Y1 = ldiv!(F', ldiv!(F, Br' * X))
        mul!(X, Br, Y1, -1.0, 1.0)
        Y2 = ldiv!(F', ldiv!(F, Br' * X))
        mul!(X, Br, Y2, -1.0, 1.0)
        good = all(j -> sum(abs2, view(X, :, k + j)) < 1e-26, eachindex(off))
        if good
            if (1e-7 * w0 * nrm)^4 > 1e-14                   # what the damping leaves of the weakest directions
                # B B' = Br T Br' with T = 1 + Cf Cf'; its inverse on the span: coefficients y -> (F F')^-1 T^-1 y
                Y1 .+= Y2
                Cf = Y1[:, k+1:end]
                T = cholesky!(Symmetric(I + Cf * Cf'))
                y = Y1[:, 1:k] .* (1e-7 * w0)^4
                for _ in 1:4; ldiv!(T, y); ldiv!(F', ldiv!(F, y)); end
                mul!(view(X, :, 1:k), Br, y, 1.0, 1.0)
            end
            N > k + r + 1 && copyto!(Z, view(X, :, 1:k))
            return r
        end
    end
    V = _sf_basis_by_row(B, K)
    N > k + size(V, 2) + 1 || return size(V, 2)
    for _ in 1:2
        C = V' * Z
        mul!(Z, V, C, -1.0, 1.0)
    end
    size(V, 2)
end

"Pivoted Cholesky factorisation of the correlation matrix `K` (overwritten): the pivots, those above `least` first, their number and the factor's columns (rows as in `K`)."
function _sf_pivoted(K::Matrix{Float64}, least::Float64, most::Int=size(K, 1))
    d = size(K, 1)
    L, dg, pv, r = zeros(d, min(d, most)), diag(K), collect(1:d), 0
    @inbounds while r < min(d, most)
        b = r + 1
        for i in r+2:d; dg[pv[i]] > dg[pv[b]] && (b = i); end
        dg[pv[b]] > least || break
        pv[b], pv[r+1] = pv[r+1], pv[b]
        t = pv[r+1]
        q, o = sqrt(dg[t]), (r + 1 - 1) * d
        @simd for i in 1:d; L[o+i] = K[i, t]; end
        for j in 1:r
            x, p = L[t, j], (j - 1) * d
            @simd ivdep for i in 1:d; L[o+i] = muladd(L[p+i], -x, L[o+i]); end
        end
        x = 1 / q
        @simd for i in 1:d; L[o+i] *= x; dg[i] -= L[o+i]^2; end
        r += 1
    end
    pv, r, L
end

"""
`_sf_project!` and the scaling to covariance 1 as one linear map: `A C` are the orthogonal draws, `A` = [the m columns to be orthogonal to; the normals], all centred. From
the matrix of cross products alone, so only where every direction is well determined (the smallest relative variance at least 1e-4 of the largest) or a combination of the
others (relative variance below 1e-12, of which `_sf_project!` removes nothing to 1e-10 of its share): the draws are then orthogonal to about 1e-12 and the damping is below
rounding. `nothing`: `_sf_project!` has to do it.
"""
function _sf_combination(A::Matrix{Float64}, m::Int)
    N, all_ = size(A)
    k = all_ - m
    K = BLAS.syrk('L', 'T', 1.0, A)
    LinearAlgebra.copytri!(K, 'L')
    top = maximum(i -> sqrt(K[i, i]), 1:m; init=0.0)
    some = Int[]
    for i in 1:m; sqrt(K[i, i]) > 1e-12 * max(1.0, top) && push!(some, i); end
    d = length(some)
    B, sd = Matrix{Float64}(undef, d, d), Vector{Float64}(undef, d)
    @inbounds for i in 1:d; sd[i] = 1 / sqrt(K[some[i], some[i]]); end
    @inbounds for j in 1:d, i in 1:d; B[i, j] = K[some[i], some[j]] * sd[i] * sd[j]; end
    pv, r, L = _sf_pivoted(B, 1e-12)
    N > k + r + 1 || return nothing
    Fi = Matrix{Float64}(undef, r, r)
    @inbounds for j in 1:r, i in 1:r; Fi[i, j] = i >= j ? L[pv[i], j] : 0.0; end
    LAPACK.trtri!('L', 'N', Fi)
    Bi = Fi' * Fi
    nrm = norm(Bi)
    nrm * d <= 1e4 || nrm * _sf_largest(B) <= 1e4 || return nothing
    Kz, S = Matrix{Float64}(undef, r, k), Matrix{Float64}(undef, k, k)
    @inbounds for j in 1:k, i in 1:r; Kz[i, j] = K[some[pv[i]], m+j] * sd[pv[i]]; end
    @inbounds for j in 1:k, i in 1:k; S[i, j] = K[m+i, m+j]; end
    Y = Bi * Kz
    mul!(S, Kz', Y, -1 / (N - 1), 1 / (N - 1))
    w, E = LAPACK.syev!('V', 'U', S)::Tuple{Vector{Float64},Matrix{Float64}}
    w[1] <= 1e-10 * w[end] && return nothing
    G = (E ./ sqrt.(w)') * E'
    YG = Y * G
    C = zeros(all_, k)
    @inbounds for j in 1:k
        for i in 1:r; C[some[pv[i]], j] = -sd[pv[i]] * YG[i, j]; end
        for i in 1:k; C[m+i, j] = G[i, j]; end
    end
    C
end

"""
`_sf_innovation!` and the square-root update in one basis: `W` (whitening: `W' W` the inverse of `S + Ho`, up to the factor of the caller) in which the measurement errors' share
is diagonal, and `m`, the diagonal of the gain `M`. The smallest eigenvalue of the correlation matrix is worked out only where a bound says that it may be the smallest so far
or small enough to matter.
"""
function _lean_innovation!(res::EnKFResult, S::Matrix{Float64}, Ho::Matrix{Float64}, ym::Vector{Float64}, y::Vector{Float64}, o::Vector{Int}, t::Int, singular_tol::Float64)
    q = length(ym)
    S .+= Ho
    d = [sqrt(S[i, i]) for i in 1:q]
    if any(i -> d[i] <= 1e-13 * max(abs(ym[i]), 1.0), 1:q)
        return _sf_innovation!(res, S .- Ho, Ho, ym, y, o, t, singular_tol)[3], zeros(0, 0), Float64[], Float64[]      # (throws)
    end
    R = S ./ (d * d')
    F = cholesky(Symmetric(R, :U); check=false)
    Li = issuccess(F) ? Matrix(inv(LowerTriangular(copy(F.U'))) ) : zeros(0, 0)
    least = getfield(res, :min_eig)
    low = issuccess(F) ? 1 / sum(abs2, Li) : 0.0                       # a lower bound of the smallest eigenvalue
    if low < 1e-7 || (low < least && !(least < 0.9 && isposdef!(Symmetric(R - (least * (1 + 1e-12)) * I, :U))))
        v = eigmin(Symmetric(R))
        res.min_eig = min(res.min_eig, v)
        v < 1e-8 && push!(res.near_singular, t)
        (v < singular_tol || !issuccess(F)) && return _sf_innovation!(res, S .- Ho, Ho, ym, y, o, t, max(singular_tol, 1e-300))[3], zeros(0, 0), Float64[], Float64[]
    end
    for j in 1:q, i in 1:q; Li[i, j] /= d[j]; end
    if all(iszero, Ho)
        W, m = Li, ones(q)
    else
        e, E = LAPACK.syev!('V', 'U', Li * Ho * Li')::Tuple{Vector{Float64},Matrix{Float64}}
        W, m = E' * Li, [x < 1e-12 ? 1 / (1 - x) : 1 / (1 + sqrt(x)) for x in e]
    end
    a = W * (y .- ym)
    maha = dot(a, a)
    res.max_mahalanobis = max(res.max_mahalanobis, maha / q)
    ld = 0.0
    for i in 1:q; ld += log(d[i]) + log(F.factors[i, i]); end
    -0.5 * (q * _SF_LOG2PI + 2 * ld + maha), W, m, a
end

function _sf_centre!(out::AbstractVector{Float64}, x::AbstractVector{Float64})
    m = sum(x) / length(x)
    @inbounds @simd for i in eachindex(x); out[i] = x[i] - m; end
    m
end

# ------------------------------------------------------------------------------------------------ the ensemble filter
"Half the sum of the second-order terms as `Q` times products of the rows `a`, `b` of [states; shocks]; only products that occur."
function _lean_quadratic(ghxx::AbstractMatrix, ghxu::AbstractMatrix, ghuu::AbstractMatrix, ns::Int, nx::Int)
    a_, b_, cols = Int[], Int[], Vector{Float64}[]
    function add(a, b, c)
        any(!iszero, c) && (push!(a_, a); push!(b_, b); push!(cols, c))
    end
    for i in 1:ns, j in i:ns
        add(i, j, i == j ? 0.5 .* ghxx[:, (i-1)*ns+j] : 0.5 .* (ghxx[:, (i-1)*ns+j] .+ ghxx[:, (j-1)*ns+i]))
    end
    for i in 1:nx, j in i:nx
        add(ns + i, ns + j, i == j ? 0.5 .* ghuu[:, (i-1)*nx+j] : 0.5 .* (ghuu[:, (i-1)*nx+j] .+ ghuu[:, (j-1)*nx+i]))
    end
    for i in 1:ns, j in 1:nx
        add(i, ns + j, ghxu[:, (i-1)*nx+j])
    end
    (isempty(cols) ? zeros(size(ghxx, 1), 0) : reduce(hcat, cols)), a_, b_
end


"The standard normals of a period with the members by row, kept with the draws."
_lean_shocks(d::SFDraws, t::Int, nx::Int) = permutedims(draws_shocks(d, t, nx))
_lean_shocks(d::FilterDraws, t::Int, nx::Int) = get!(() -> permutedims(draws_shocks(d, t, nx)), d.cache, (:shocks_by_row, t, nx))::Matrix{Float64}
_lean_burnin(d::SFDraws, t::Int, nx::Int) = permutedims(draws_burnin(d, t, nx))
_lean_burnin(d::FilterDraws, t::Int, nx::Int) = get!(() -> permutedims(draws_burnin(d, t, nx)), d.cache, (:burnin_by_row, t, nx))::Matrix{Float64}

"`periods` periods of the recursion of `_sf_initial_components` on the state variables only: the new `(x1, x2)` (states by row)."
function _lean_burnin(tr::SecondOrderTransition, d::SFDraws, x1::Matrix{Float64}, x2::Matrix{Float64}, root::Matrix{Float64}, periods::Int)
    ns, nx, N, sv = length(tr.sv), size(tr.ghu, 2), size(x1, 2), tr.sv
    Q, qa, qb = _lean_quadratic(tr.ghxx[sv, :], tr.ghxu[sv, :], tr.ghuu[sv, :], ns, nx)
    rows = [i for i in 1:ns if any(!iszero, view(Q, i, :))]
    Qd, Ql = Q[rows, :], nothing
    got = _lean_lowrank(Qd)
    got === nothing || ((Qd, Ql) = got)
    W2 = Matrix{Float64}(undef, N, size(Qd, 2))
    Qt, Ft, Fx, c = permutedims(Qd), permutedims(hcat(tr.ghx[sv, :], tr.ghu[sv, :])), permutedims(tr.ghx[sv, :]), 0.5 .* tr.ghs2[sv]
    A1, A2 = permutedims(x1), permutedims(x2)                     # members by row
    B2, V, Z2, D = similar(A2), Matrix{Float64}(undef, N, ns + nx), Matrix{Float64}(undef, N, length(qa)), Matrix{Float64}(undef, N, length(rows))
    for t in 0:periods-1
        copyto!(view(V, :, 1:ns), A1)
        mul!(view(V, :, ns+1:ns+nx), _lean_burnin(d, t, nx), root')
        mul!(B2, A2, Fx)
        if !isempty(qa)
            _lean_products!(Z2, V, qa, qb)
            Ql === nothing ? mul!(D, Z2, Qt) : mul!(D, mul!(W2, Z2, Ql), Qt)
            for (j, i) in enumerate(rows); view(B2, :, i) .+= view(D, :, j); end
        end
        for i in 1:ns; c[i] == 0 || (view(B2, :, i) .+= c[i]); end
        A2, B2 = B2, A2
        mul!(A1, V, Ft)
    end
    permutedims(A1), permutedims(A2)
end
function _lean_products!(Z2, V, qa, qb)
    @inbounds for q in eachindex(qa)
        a, b = qa[q], qb[q]
        @simd for i in axes(V, 1); Z2[i, q] = V[i, a] * V[i, b]; end
    end
    Z2
end

"Whether `enkf_filter` can run on the numbers it needs only."
_sf_lean(::_SFTransition, s::EnKFSettings, N::Int) = false
_sf_lean(tr::NewsTransition, s::EnKFSettings, N::Int) = _sf_lean_on() && tr.h.order <= 2 && !_sf_cubature(tr.h) && s.update === :sqrt && s.density === :gaussian &&
    s.clip == 0 && !s.rotation && !s.unbiased && N > tr.h.ns + 2 * tr.h.nx + 1 && (tr.rules::_NewsRules).ok

"""
One period of many members on the numbers that are needed: `want` (declaration indices) are the variables of the total that are computed, the state variables first.
Members by row: `S` the state variables of last period's total, `X1` (order 2) those of the first-order component, `U` the shocks.
"""
mutable struct _LeanMove
    N::Int
    nt::Int
    vars::Vector{Int}                    # the solver's variables among the columns of `tp`
    B::Matrix{Float64}
    Fs::Matrix{Float64}
    V::Matrix{Float64}
    Qt::Matrix{Float64}
    Ql::Union{Nothing,Matrix{Float64}}   # the second-order terms are `Z2 Ql Qt` (`_lean_lowrank`)
    qa::Vector{Int}
    qb::Vector{Int}
    cst::Vector{Float64}
    SU::Matrix{Float64}
    tp::Matrix{Float64}                  # the result: the totals of `want`
    Z2::Matrix{Float64}
    W2::Matrix{Float64}
    ZX::Matrix{Float64}                  # products of the new first-order states
    Zq::Matrix{Float64}
    L::Matrix{Float64}
    D::Matrix{Float64}
    flags::Matrix{Bool}
    failed::Vector{Bool}
    works::Vector{_LeanWork}
    opens::Vector{Vector{Tuple{Int,Bool}}}
    errs::Vector{Base.RefValue{Any}}
end
function _LeanMove(trans::NewsTransition, seen::Vector{Int}, N::Int, threads::Int)
    h, c = trans.h, trans.rules::_NewsRules
    ns, nx, two = h.ns, h.nx, h.order == 2
    want = vcat(h.sv, seen)
    at = Dict{Int,Int}()
    for (i, v) in enumerate(want); get!(at, v, i); end
    for v in c.vars; haskey(at, v) || (push!(want, v); at[v] = length(want)); end
    nt = length(want)
    Qd, qa, qb = two ? _lean_quadratic(h.ghxx[want, :], h.ghxu[want, :], h.ghuu[want, :], ns, nx) : (zeros(nt, 0), Int[], Int[])
    works = _lean_works!(trans, threads)
    f(i, j) = Matrix{Float64}(undef, i, j)
    Qt, Ql = permutedims(Qd), nothing
    if two
        got = _lean_lowrank(Qd)
        got === nothing || ((Qt, Ql) = (permutedims(got[1]), got[2]))
    end
    _LeanMove(N, nt, [at[v] for v in c.vars], permutedims(hcat(h.ghx[want, :], h.ghu[want, :])), permutedims(hcat(h.ghxs, h.ghus)), _engine_V0(h)[want, :],
              Qt, Ql, qa, qb, two ? h.cst2[want] : zeros(nt), f(N, ns + nx), f(N, nt), f(N, length(qa)), f(N, size(Qt, 1)), f(N, length(c.xa)), f(_lean_nz(c), N), f(ns + nx, N),
              f(nt, N), zeros(Bool, N, h.nc), zeros(Bool, N), works, [Tuple{Int,Bool}[] for _ in works], [Ref{Any}("") for _ in works])
end

"The members' next totals in `m.tp`, `X1` moved on; `m.flags`: the constraints that bind. Returns the number of members without a solution (`m.failed`)."
function _lean_move!(m::_LeanMove, trans::NewsTransition, S::Matrix{Float64}, X1::Matrix{Float64}, U::Matrix{Float64}, threads::Int)
    h, c = trans.h, trans.rules::_NewsRules
    N, ns, nx, two = m.N, h.ns, h.nx, h.order == 2
    SU, tp, Zq, L, D, vars = m.SU, m.tp, m.Zq, m.L, m.D, m.vars
    copyto!(SU, 1, S, 1, N * ns); copyto!(SU, N * ns + 1, U, 1, N * nx)
    mul!(tp, SU, m.B)
    _lean_transpose!(L, SU)
    if two
        copyto!(SU, 1, X1, 1, N * ns)
        _lean_products!(m.Z2, SU, m.qa, m.qb)
        if !isempty(m.qa)
            m.Ql === nothing ? mul!(tp, m.Z2, m.Qt, 1.0, 1.0) : mul!(tp, mul!(m.W2, m.Z2, m.Ql), m.Qt, 1.0, 1.0)
        end
        @inbounds for j in 1:m.nt
            a = m.cst[j]
            a == 0 || @simd for i in 1:N; tp[i, j] += a; end
        end
        mul!(X1, SU, m.Fs)
    end
    nv = length(vars)
    @inbounds for i in 1:N, j in 1:nv; Zq[j, i] = tp[i, vars[j]]; end
    if !isempty(c.xa)
        _lean_products!(m.ZX, X1, c.xa, c.xb)
        W = c.red === nothing ? m.ZX : m.ZX * c.red
        @inbounds for a in 1:8:N, j in axes(W, 2)
            @simd ivdep for i in a:min(a + 7, N); Zq[nv+j, i] = W[i, j]; end
        end
    end
    fill!(D, 0.0); fill!(m.flags, false); fill!(m.failed, false)
    foreach(empty!, m.opens)
    _sf_blocks(N, threads) do k, cols
        h isa ObcHO ? _lean_wedges!(m.works[k], trans.workers[k], c, cols, Zq, L, m.V, D, m.flags, m.opens[k], m.errs[k]) :
                      _lean_wedges!(m.works[k], trans.workers[k], c, cols, Zq, L, m.V, D, m.flags, m.opens[k])
    end
    nf = _lean_settle!(trans, c, m.opens, m.errs, Zq, L, X1, m.V, D, m.flags, m.failed)
    @inbounds for i in 1:N                                   # most members have no wedges
        any_ = false
        @simd for j in 1:m.nt; any_ |= D[j, i] != 0; end
        any_ && for j in 1:m.nt; tp[i, j] += D[j, i]; end
    end
    nf
end
# B = A' in blocks
function _lean_transpose!(B::Matrix{Float64}, A::Matrix{Float64})
    n, m = size(A)
    @inbounds for a in 1:8:n, j in 1:m
        @simd ivdep for i in a:min(a + 7, n); B[j, i] = A[i, j]; end
    end
    B
end

"The ensembles of a filter run, members by row: the carried rows and the shocks of every period before and after the update."
struct _LeanStore
    initial::Matrix{Float64}             # (dim, N)
    prior::Vector{Matrix{Float64}}       # (N, dim + shocks)
    post::Vector{Matrix{Float64}}
    dim::Int
end
"... as `enkf_filter(store = true)` gives them (members by column)."
function _lean_store(s::_LeanStore)
    part(x, cols) = [permutedims(m[:, cols]) for m in x]
    a, b = 1:s.dim, s.dim+1:(isempty(s.prior) ? s.dim : size(s.prior[1], 2))
    (initial=s.initial, prior=part(s.prior, a), post=part(s.post, a), shocks_prior=part(s.prior, b), shocks=part(s.post, b))
end

"""
The filter on the state variables, the series and what the solver reads. `full`: all carried rows are completed in every period, for `res.predicted` and `res.filtered`;
`store`: they are kept (`_LeanStore`).
"""
function _sf_lean_filter!(res::EnKFResult, trans::NewsTransition, X0::Matrix{Float64}, Y::Matrix{Float64}, H::Matrix{Float64}, rootQ::Matrix{Float64}, s::EnKFSettings,
                          draws::SFDraws, rows::Vector{Int}, max_failed::Int, share::Matrix{Float64}, singular_tol::Float64, full::Bool=false, store::Bool=false;
                          roots::Union{Nothing,Vector{Matrix{Float64}}}=nothing)       # heteroskedastic_filter: `rootQ` of every period
    h = trans.h
    n, ns, nx, two, N, T_, sv = h.n, h.ns, h.nx, h.order == 2, size(X0, 2), size(Y, 2), h.sv
    dim, base = trans.blocks * n, (trans.blocks - 1) * n
    obs = rows .- base
    p = length(obs)
    mv = _LeanMove(trans, full ? vcat(obs, 1:n) : obs, N, s.threads)
    tp, nt = mv.tp, mv.nt
    S, X1 = permutedims(X0[base .+ sv, :]), two ? permutedims(X0[sv, :]) : zeros(N, 0)       # members by row from here on
    U = zeros(N, nx)
    A = Matrix{Float64}(undef, N, ns + 2nx)                                                     # states, shocks of the period before, normals
    Yo = Matrix{Float64}(undef, N, p)
    # what the data change: the state variables and the shocks, or all carried rows (y1, [y2], effect of past news shocks, total) and the shocks
    ncol = full ? dim : ns + (two ? ns : 0)
    XU = Matrix{Float64}(undef, N, ncol + nx)
    full && copyto!(XU, 1, permutedims(X0), 1, N * dim)
    F1 = full ? permutedims(hcat(h.ghx, h.ghu)) : zeros(0, 0)
    y1s = full ? permutedims(X0[sv, :]) : zeros(0, 0)                                          # the state variables of y1 and y2
    y2s = full && two ? permutedims(X0[n .+ sv, :]) : zeros(0, 0)
    PT, FT = full ? (permutedims(h.P[:, sv]), permutedims(h.ghx)) : (zeros(0, 0), zeros(0, 0))
    kept = _LeanStore(store ? copy(X0) : zeros(0, 0), Matrix{Float64}[], Matrix{Float64}[], dim)
    for t in 1:T_
        # ---- shocks
        roots === nothing || (rootQ = roots[t])
        zu = _lean_shocks(draws, t - 1, nx)
        T, done = Matrix(rootQ'), false
        if s.orthogonal
            st = two ? X1 : S
            for i in 1:ns; _sf_centre!(view(A, :, i), view(st, :, i)); end
            for i in 1:nx; _sf_centre!(view(A, :, ns + i), view(U, :, i)); end
            for i in 1:nx; _sf_centre!(view(A, :, ns + nx + i), view(zu, :, i)); end
            C = _sf_combination(A, ns + nx)
            if C !== nothing
                mul!(U, A, C * T)
                done = true
            else
                z = A[:, ns+nx+1:end]
                r = _sf_project!(A[:, 1:ns+nx], z)
                if N > nx + r + 1
                    w, E = eigen!(Symmetric(BLAS.syrk('U', 'T', 1 / (N - 1), z), :U))
                    w[1] <= 1e-10 * w[end] || (zu = z; T = ((E ./ sqrt.(w)') * E') * T)
                end
            end
        end
        done || mul!(U, zu, T)
        # ---- the members' next period
        nf = _lean_move!(mv, trans, S, X1, U, s.threads)
        if full
            copyto!(mv.SU, 1, y1s, 1, N * ns); copyto!(mv.SU, N * ns + 1, U, 1, N * nx)
            mul!(view(XU, :, 1:n), mv.SU, F1)
            # every part by its own recursion: a difference of totals would leave rounding errors of the size of the total in small parts, which the smoother scales up
            at, bo = ns + p, dim - 2n
            Po = view(XU, :, bo .+ sv) * PT                                                    # past news shocks one period on, and the period's own
            if two
                mul!(view(XU, :, n+1:2n), y2s, FT)
                Q = mv.Ql === nothing ? mv.Z2 : mv.W2
                isempty(mv.qa) || mul!(view(XU, :, n+1:2n), Q, view(mv.Qt, :, at+1:at+n), 1.0, 1.0)
            end
            @inbounds for j in 1:n
                a = two ? h.cst2[j] : 0.0
                @simd for i in 1:N
                    o_ = Po[i, j] + mv.D[at+j, i]
                    XU[i, bo+j] = o_
                    y = XU[i, j]
                    two && (XU[i, n+j] += a; y += XU[i, n+j])
                    XU[i, base+j] = y + o_
                end
            end
        end
        if nf > 0
            nf > max_failed && _enkf_too_many(trans, s, t, max_failed, N)
            res.failed_members += nf
            push!(res.failed_periods, (t, nf))
            setfield!(res, :last_error, trans.last_error)
            ok = findall(!, mv.failed)
            isempty(ok) && throw(EnKFError("no member of the ensemble has a solution", :solve_failure))
            for (i, b) in enumerate(findall(mv.failed))
                a = ok[mod1(i, length(ok))]
                @inbounds for j in 1:nt; tp[b, j] = tp[a, j]; end
                two && @inbounds for j in 1:ns; X1[b, j] = X1[a, j]; end
                full && @inbounds for j in 1:dim; XU[b, j] = XU[a, j]; end
            end
        end
        for j in 1:h.nc; share[t, j] = count(view(mv.flags, :, j)) / N; end
        isfinite(sum(tp)) || all(isfinite, view(sum(tp; dims=1), :)) || throw(EnKFError("period $t: the ensemble is not finite (explosive simulation)", :not_finite, t))
        # ---- the period's data
        if !full
            copyto!(XU, 1, tp, 1, N * ns)
            two && copyto!(XU, N * ns + 1, X1, 1, N * ns)
        end
        copyto!(XU, N * ncol + 1, U, 1, N * nx)
        full && _lean_means!(res.predicted, t, XU, dim)
        store && push!(kept.prior, copy(XU))
        o = findall(isfinite, view(Y, :, t))
        if !isempty(o)
            q = length(o)
            ym = zeros(q)
            Zo = q == p ? Yo : Yo[:, 1:q]
            for (j, i) in enumerate(o); ym[j] = _sf_centre!(view(Zo, :, j), view(tp, :, ns + i)); end
            Ho = H[o, o]
            # the covariance of the whitened anomalies is 1 - W H W', so the measurement errors give what the data leave without a difference of near equal numbers
            lp, W, M, a = _lean_innovation!(res, Matrix(Symmetric(BLAS.syrk('U', 'T', 1 / (N - 1), Zo), :U)), Ho, ym, Y[o, t], o, t, singular_tol)
            res.lik[t] = -lp
            _lean_update!(XU, Zo, W' ./ sqrt(N - 1), M, a ./ sqrt(N - 1))
        end
        if full
            @inbounds for (j, v) in enumerate(sv), i in 1:N; S[i, j] = XU[i, base+v]; y1s[i, j] = XU[i, v]; end
            two && @inbounds for (j, v) in enumerate(sv), i in 1:N; y2s[i, j] = XU[i, n+v]; end
            two && copyto!(X1, y1s)
            _lean_means!(res.filtered, t, XU, dim)
        else
            copyto!(S, 1, XU, 1, N * ns)
            two && copyto!(X1, 1, XU, N * ns + 1, N * ns)
        end
        copyto!(U, 1, XU, N * ncol + 1, N * nx)
        store && push!(kept.post, copy(XU))
    end
    store && setfield!(res, :store, kept)
    res
end
function _lean_means!(out::Matrix{Float64}, t::Int, X::Matrix{Float64}, dim::Int)
    N = size(X, 1)
    @inbounds for j in 1:dim
        a = 0.0
        @simd for i in 1:N; a += X[i, j]; end
        out[t, j] = a / N
    end
end

# X (members by row) -> mean + X' (gain a) + X' - A M A' X', X' the deviations from the mean, A = Z W and M diagonal
function _lean_update!(X::Matrix{Float64}, Z::Matrix{Float64}, W::Matrix{Float64}, M::Vector{Float64}, a::Vector{Float64})
    m = [_sf_centre!(view(X, :, j), view(X, :, j)) for j in axes(X, 2)]
    G = W' * (Z' * X)
    mul!(X, Z, W * (M .* G), -1.0, 1.0)
    for j in axes(X, 2)
        v = m[j] + dot(a, view(G, :, j))
        @inbounds @simd for i in axes(X, 1); X[i, j] += v; end
    end
    X
end

_sf_text(tr::NewsTransition) = (tr.last_error = _sf_text(tr.last_error))::String

function _lean_works!(tr::NewsTransition, threads::Int)
    nt = max(1, min(threads, Threads.nthreads()))
    while length(tr.workers) < nt; push!(tr.workers, _sf_worker(tr.h)); end
    while length(tr.lean) < nt; push!(tr.lean, _LeanWork()); end
    _LeanWork[w for w in view(tr.lean, 1:nt)]
end

"The complete search of the members in `opens`: their wedges go to `D`, those without a solution are marked; returns how many there are."
function _lean_settle!(tr::NewsTransition, c::_NewsRules, opens, errs, Zq, L, X1, V, D, flags, failed)
    h = tr.h
    nf = 0
    for (k, open) in enumerate(opens), (m, beyond) in open
        if h isa ObcHO                                       # its search has been done with the block
            failed[m] = true; nf += 1
            tr.last_error = errs[k][]
            continue
        end
        y, prev = zeros(h.n), zeros(h.n)
        x1 = h.order == 2 ? X1[m, :] : Float64[]
        if beyond || _lean_hopeless(tr.lean[1]::_LeanWork, h, c, view(Zq, :, m), view(L, :, m), x1)  # the text of the error when somebody asks for it
            failed[m] = true; nf += 1
            z, l = Zq[1:length(c.vars), m], L[:, m]
            tr.last_error = () -> (y[c.vars] = z; prev[h.sv] = l[1:h.ns]; _sf_text(something(_news_complete(h, y, x1, zeros(h.n), prev, l[h.ns+1:end], beyond)[2], "")))
            view(D, :, m) .= 0.0
            continue
        end
        y[c.vars] = Zq[1:length(c.vars), m]
        prev[h.sv] = L[1:h.ns, m]
        w, err = _news_complete(h, y, x1, zeros(h.n), prev, L[h.ns+1:end, m], beyond)
        if w === nothing
            failed[m] = true; nf += 1
            tr.last_error = err
            view(D, :, m) .= 0.0
        else
            _lean_add!(D, flags, m, h, V, 1:h.nws, w)
        end
    end
    nf
end

"The news shocks of a block of `sf_step`: adds their effect to `o` (all variables), sets `flags` for the members `cols` and `ok` by column of the block."
function _lean_block!(tr::NewsTransition, h, w::_LeanWork, o, flags, ok, y, y1, prev, U, cols, err::Ref{Any})
    c = tr.rules::_NewsRules
    R, ns, two = length(cols), h.ns, h.order == 2
    nv = length(c.vars)
    Zq, L = Matrix{Float64}(undef, _lean_nz(c), R), Matrix{Float64}(undef, ns + h.nx, R)
    pr = Matrix{Float64}(undef, length(c.xa), R)
    @inbounds for r in 1:R
        for (j, v) in enumerate(c.vars); Zq[j, r] = y[v, r] + o[v, r]; end
        for j in eachindex(c.xa); pr[j, r] = y1[h.sv[c.xa[j]], r] * y1[h.sv[c.xb[j]], r]; end
        for j in 1:ns; L[j, r] = prev[h.sv[j], r]; end
        for j in 1:h.nx; L[ns+j, r] = U[j, r]; end
    end
    isempty(c.xa) || (Zq[nv+1:end, :] = c.red === nothing ? pr : c.red' * pr)
    fl, open = zeros(Bool, R, h.nc), Tuple{Int,Bool}[]
    V = _engine_V0(h)
    if h isa ObcHO
        _lean_wedges!(w, h, c, 1:R, Zq, L, V, o, fl, open, err)
        for (r, _) in open; ok[r] = false; end
    else
        _lean_wedges!(w, h, c, 1:R, Zq, L, V, o, fl, open)
        for (r, beyond) in open
            found, msg = _news_complete(h, y[:, r], two ? y1[h.sv, r] : Float64[], o[:, r], prev[:, r], U[:, r], beyond)
            found === nothing ? (ok[r] = false; err[] = msg) : _lean_add!(o, fl, r, h, V, 1:h.nws, found)
        end
    end
    @inbounds for j in 1:h.nc, (r, m) in enumerate(cols); flags[m, j] = fl[r, j]; end
    nothing
end

# ------------------------------------------------------------------------------------------------ the smoother
"""
An orthonormal basis `Q` (N x r) of the space of the columns of `M` (N x d, columns of length 1) and columns `at` of `M` with `M[:, at] = Q R`: the normal equations with
pivots give the well determined directions, what they leave is orthogonalised column by column down to 1e-11.
"""
function _lean_basis(M::Matrix{Float64})
    N, d = size(M)
    K = BLAS.syrk('L', 'T', 1.0, M)
    LinearAlgebra.copytri!(K, 'L')
    pv, r, _ = _sf_pivoted(K, 1e-9, N - 1)
    at = pv[1:r]
    Q = M[:, at]
    for _ in 1:2                                                     # Q'Q = 1 from the normal equations, twice
        C = cholesky!(Symmetric(BLAS.syrk('U', 'T', 1.0, Q), :U); check=false)
        issuccess(C) || return nothing
        rdiv!(Q, C.U)
    end
    rest = pv[r+1:end]
    if !isempty(rest)
        E = M[:, rest]
        for _ in 1:2; mul!(E, Q, Q' * E, -1.0, 1.0); end
        e2 = [sum(abs2, view(E, :, j)) for j in axes(E, 2)]
        while true
            m, j = findmax(e2)
            (m > 1e-22 && size(Q, 2) < N - 1) || break
            q = E[:, j] ./ sqrt(m)
            q .-= Q * (Q' * q)
            q ./= norm(q)
            push!(at, rest[j])
            Q = hcat(Q, q)
            mul!(E, q, q' * E, -1.0, 1.0)
            for i in axes(E, 2); e2[i] = sum(abs2, view(E, :, i)); end
            e2[j] = 0.0
        end
    end
    Q, at
end

"What the smoother needs of the ensemble before the data of a period: the basis, its columns and their scale, and W with `ensemble change of the period before = (change of the columns) W ...` (`_lean_back`)."
struct _LeanBack
    cols::Vector{Int}
    V::Matrix{Float64}                   # (N, r): right singular vectors of the scaled deviations, or any basis of their space where none is cut off
    T::Matrix{Float64}                   # changes of the columns `cols` times T: the smoothed change in terms of V
end
function _lean_back(P::Matrix{Float64}, dim::Int, free::Int, rcond::Float64)
    N = size(P, 1)
    Af = Matrix{Float64}(undef, N, dim)
    sd = zeros(dim)
    @inbounds for j in 1:dim
        _sf_centre!(view(Af, :, j), view(P, :, j))
        a = 0.0
        @simd for i in 1:N; a += Af[i, j]^2; end
        sd[j] = sqrt(a / N)
    end
    keep = findall(>(1e-12 * max(1.0, maximum(sd))), sd)
    isempty(keep) && return _LeanBack(Int[], zeros(N, 0), zeros(0, 0))
    M = Matrix{Float64}(undef, N, length(keep))
    @inbounds for (c, j) in enumerate(keep)
        f = 1 / (sd[j] * sqrt(N))
        @simd for i in 1:N; M[i, c] = Af[i, j] * f; end
    end
    first_ = count(<=(free), keep)                                   # the total is the sum of the other carried rows: they span everything
    got = _lean_basis(M[:, 1:first_])
    got === nothing && return nothing
    Q, at = got
    r = length(at)
    R = Q' * M[:, at]
    F = lu!(copy(R); check=false)
    issuccess(F) || return nothing
    Ri = inv(F)
    T = Ri ./ (sd[keep[at]] .* sqrt(N))
    # a direction with little weight: from all rows, with those below rcond times the largest singular value cut off. The rows of the basis alone would scale up more rounding errors
    if 1 / norm(Ri) <= 1e-5 * norm(M)
        G = svd!(M' * Q)
        g = findall(>(rcond * G.S[1]), G.S)
        return _LeanBack(keep, Q * G.V[:, g], (G.U[:, g] ./ G.S[g]') ./ (sd[keep] .* sqrt(N)))
    end
    _LeanBack(keep[at], Q, T)
end

"""
`enkf_smoother` on the ensembles of the lean filter: for every period f(t, X, U) with the smoothed carried rows `rows` and the shocks (members by row), and at last
f(0, X, nothing) with all carried rows of the start. The carried rows after the first `free` are sums of these. The pseudo-inverse of the deviations comes from a basis of the space they span (they are combinations of the states, the
shocks and the wedges: 26 to 51 directions for 117 to 156 rows of the benchmark); the same directions are cut off. `nothing` where the basis cannot be found.
"""
function _lean_smooth(f, st::_LeanStore, rows::Vector{Int}, free::Int; rcond::Float64=1e-9)
    T, dim = length(st.post), st.dim
    ne, N = size(st.post[1], 2) - dim, size(st.post[1], 1)
    shocks = dim+1:dim+ne
    f(T, st.post[T][:, rows], st.post[T][:, shocks])
    back = _lean_back(st.prior[T], dim, free, rcond)
    back === nothing && return nothing
    change = st.post[T][:, back.cols] .- st.prior[T][:, back.cols]
    for t in T-1:-1:0
        base = t >= 1 ? st.post[t] : permutedims(st.initial)
        next_ = t >= 1 ? _lean_back(st.prior[t], dim, free, rcond) : _LeanBack(collect(1:dim), zeros(0, 0), zeros(0, 0))
        next_ === nothing && return nothing
        cols = t >= 1 ? vcat(rows, shocks, next_.cols) : next_.cols
        X = base[:, cols]
        G = back.V' * X                                              # of the deviations from the mean: the columns of V add up to zero up to rounding errors only, which
        LinearAlgebra.BLAS.ger!(-1.0 / N, vec(sum(back.V; dims=1)), vec(sum(X; dims=1)), G)      # are large for a weak direction times a large mean
        mul!(X, change * back.T, G, 1.0, 1.0)
        if t >= 1
            f(t, X[:, 1:length(rows)], X[:, length(rows)+1:length(rows)+ne])
            change = X[:, length(rows)+ne+1:end] .- st.prior[t][:, next_.cols]
        else
            f(0, X, nothing)
        end
        back = next_
    end
    true
end
