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
end
const _NO_RULES = _NewsRules(false, Int[], Int[], Int[], zeros(0, 0), Float64[], zeros(0, 0), Float64[], zeros(0, 0), nothing, zeros(0, 0))

function _news_rules(h, mp::_SFMap)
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
    big(x, y) = maximum(abs, x; init=0.0) <= 1e-10 * max(1.0, maximum(abs, y; init=0.0))
    (big(Gy .- Go, mp.G) && all(iszero, view(P, :, rest)) && all(iszero, view(aC, :, rest)) && big(h.ghx .- view(P, :, sv), h.ghx)) || return _NO_RULES
    vars = [j for j in 1:n if any(!iszero, view(Gy, :, j))]
    G = hcat(Gy[:, vars], mp.G[:, prods])
    La = permutedims(hcat(aC[:, sv], aJ))
    xa, xb = mp.ia[prods], mp.ib[prods]
    regime || return _NewsRules(true, vars, xa, xb, G, mp.c, zeros(0, 0), Float64[], La, nothing, zeros(0, 0))
    N, T, nb, nk, rg = h.N, h.T, h.nb, h.nk, h.rg
    ra = [(b - 1) * N + t for b in 1:nb for t in 1:T]
    ca = [mp.c[(b-1)*N+t] + rg.alt_rows[b, end] for b in 1:nb for t in 1:T]
    Ga = permutedims(G[ra, :])
    fun = _affine_conditions(rg)
    if fun === nothing
        rc = [(nb + j - 1) * N + t for t in 1:N for j in 1:nk]
        return _NewsRules(true, vars, xa, xb, G[rc, :], mp.c[rc], Ga, ca, La, nothing, zeros(0, 0))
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
    _NewsRules(true, vars, xa, xb, Gd, cd, Ga, ca, La, fun, MD)
end

# ------------------------------------------------------------------------------------------------ the regime search of one member
"The factors of a regime: its wedges, the LU of their equations, and the effect of the residuals on the functions of the path."
struct _LeanFactor
    ix::Vector{Int}
    ok::Bool
    F::LU{Float64,Matrix{Float64},Vector{Int}}
    K::Matrix{Float64}
end
const _LEAN_CACHE_BYTES = 128 * 2^20

mutable struct _LeanWork
    kept::Dict{Vector{UInt64},_LeanFactor}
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
    C::Matrix{Float64}
    W::Matrix{Float64}                   # LCP: the wedges of a block
end
_LeanWork() = _LeanWork(Dict{Vector{UInt64},_LeanFactor}(), 0, UInt64[], UInt64[], UInt64[], zeros(UInt64, 0, 0), Float64[], Float64[], Int[], 0, Float64[], zeros(0, 0), zeros(0, 0))

function _lean_factor!(w::_LeanWork, h::ObcHORegime, c::_NewsRules, W::Int)
    e = get(w.kept, w.Z, nothing)
    e === nothing || return e
    T, rg = h.T, h.rg
    ix = Int[]
    for b in 1:h.nb, t in 1:T
        (w.Z[(rg.jb[b]-1)*W+(t-1)>>6+1] >> ((t - 1) & 63)) & 1 == 1 && push!(ix, (b - 1) * T + t)
    end
    F = lu!(rg.R[ix, ix]; check=false)
    ok = issuccess(F)
    K = ok ? rdiv!(c.MD[:, ix], F) : zeros(0, 0)
    ok = ok && all(isfinite, K)
    K .*= -1
    e = _LeanFactor(ix, ok, F, K)
    size_ = 8 * (length(K) + length(ix)^2) + 400
    if w.bytes + size_ > _LEAN_CACHE_BYTES
        empty!(w.kept); w.bytes = 0
    end
    w.bytes += size_
    w.kept[copy(w.Z)] = e
end

"Bits of `x < 0` for the `N` numbers after `off`; returns whether one is within `tie` of zero or not a number."
@inline function _lean_signs!(S::Vector{UInt64}, at::Int, x::AbstractVector{Float64}, off::Int, N::Int, tie::Float64)
    near = false
    k = 0
    @inbounds while k < N
        u = UInt64(0)
        m = min(64, N - k)
        @simd for j in 0:m-1
            v = x[off+k+j+1]
            u |= UInt64(v < 0.0) << j
            near |= !(abs(v) > tie)
        end
        S[at+k>>6+1] = u
        k += 64
    end
    near
end

"""
OccBin's guess and verify (`_regime_iterate`) of one member from the reference regime: `d` the functions of the path without wedges. 1: solved, with the factors of
the regime (`nothing`: no wedges) and the wedges in `w.x`; `src` gives the residuals of the wedge equations (`_lean_residuals!`); 0: not settled; -1: a regime change beyond the horizon is asked for; 2: a value too close to a tie.
"""
function _lean_search!(w::_LeanWork, h::ObcHORegime, c::_NewsRules, d::AbstractVector{Float64}, src)
    fun = c.fun::_AffineConditions
    N, T, nc, nf = h.N, h.T, h.nc, length(fun.f0)
    none = true                                              # most members: nothing binds
    @inbounds for j in 1:nc
        f, s = fun.fb[j], fun.sb[j]
        tie, off, any_ = fun.tie[f], (f - 1) * N, false
        @simd for t in 1:N; any_ |= !(s * d[off+t] > tie); end
        none &= !any_
    end
    none && return 1, nothing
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
                (Z[(j-1)*W+(t-1)>>6+1] >> ((t - 1) & 63)) & 1 == 1 && return -1, nothing
            end
            if all(iszero, Z)
                e = nothing
                copyto!(g, d)
            else
                f = _lean_factor!(w, h, c, W)
                f.ok || return 0, nothing
                e = f
                _lean_residuals!(w, src, f.ix)
                copyto!(g, d)
                for (q, s) in enumerate(f.ix)
                    r = w.r[s]
                    @simd for t in 1:nf*N; g[t] += f.K[t, q] * r; end
                end
            end
        end
        near = false
        for f in 1:nf
            near |= _lean_signs!(S, (f - 1) * W, it > 1 ? g : d, (f - 1) * N, N, fun.tie[f])
        end
        near && return 2, nothing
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
            e === nothing && return 1, nothing
            x = w.x
            for (q, s) in enumerate(e.ix); x[q] = -w.r[s]; end
            ldiv!(e.F, view(x, 1:length(e.ix)))
            for q in eachindex(e.ix); isfinite(x[q]) || return 0, nothing; end
            return 1, e
        end
        for k in 1:it-1                                       # the iteration cycles
            same = true
            for q in eachindex(Z); same &= seen[q, k] == Z[q]; end
            same && return 0, nothing
        end
        for q in eachindex(Z); seen[q, it] = Z[q]; Z[q] = Y[q]; end
    end
    0, nothing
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

"The complete search of one point of the regime formulation: the wedges; `nothing` and how to get the text of the error where there is no solution."
function _news_complete(h::ObcHORegime, y::Vector{Float64}, x1::Vector{Float64}, o::Vector{Float64}, prev::Vector{Float64}, u::Vector{Float64}, beyond::Bool=false)
    function search(give_up::Bool)
        z = vcat(y, h.order == 2 ? kron(x1, x1) : Float64[], o)
        a, Ycv, A = _hor_inputs(h, z, prev, u)
        give_up && (beyond || _hor_hopeless(h, a, A)) && return nothing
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
The wedges of the members `cols`: `Zq` the solver's inputs, `L` last period's totals of the states and the shocks (columns: members). Adds their effect `V w` to the columns of
`D`, marks the binding constraints in `flags` and lists the members that need the complete search in `open` (`true`: a regime change beyond the horizon).
"""
function _lean_wedges!(w::_LeanWork, h::ObcHORegime, c::_NewsRules, cols::UnitRange{Int}, Zq, L, V::Matrix{Float64}, D, flags, open::Vector{Tuple{Int,Bool}})
    nd = size(c.Gd, 1)
    R = length(cols)
    size(w.C) == (nd, max(R, _SF_CHUNK)) || (w.C = Matrix{Float64}(undef, nd, max(R, _SF_CHUNK)))
    C = w.C
    @inbounds for r in 1:R, i in 1:nd; C[i, r] = c.cd[i]; end
    mul!(view(C, :, 1:R), c.Gd, view(Zq, :, cols), 1.0, 1.0)
    slow = Int[]
    if c.fun === nothing
        append!(slow, 1:R)
    else
        for (r, m) in enumerate(cols)
            code, e = _lean_search!(w, h, c, view(C, :, r), _LeanInputs(c, view(Zq, :, m), view(L, :, m), h.T))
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
        @simd for i in axes(V, 1); D[i, m] += V[i, s] * v; end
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
    size(w.W) == (h.nT, m0) || (w.W = Matrix{Float64}(undef, h.nT, m0))
    Q, W = view(w.C, :, 1:R), view(w.W, :, 1:R)
    @inbounds for r in 1:R, i in 1:h.NR; Q[i, r] = c.cd[i]; end
    mul!(Q, c.Gd, view(Zq, :, cols), 1.0, 1.0)
    @inbounds for (r, m) in enumerate(cols), j in 1:h.nc
        v = Q[h.rows[1, j], r]
        for q in axes(c.La, 1); v += c.La[q, j] * L[q, m]; end
        Q[h.rows[1, j], r] = v
    end
    fill!(W, 0.0)
    ok = fill(true, R)
    _sf_lcp!(W, ok, h, Q, err)
    @inbounds for (r, m) in enumerate(cols)
        ok[r] || (push!(open, (m, false)); continue)
        big = 1.0
        for s in 1:h.nT; big = max(big, abs(W[s, r])); end
        for s in 1:h.nT
            v = W[s, r]
            v == 0.0 && continue
            (s - 1) % T == 0 && v > 1e-9 * big && (flags[m, (s-1)÷T+1] = true)
            @simd for i in axes(V, 1); D[i, m] += V[i, s] * v; end
        end
    end
    nothing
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
`_sf_basis` and the projections of `_sf_orthogonalise` without a singular value decomposition: `Z` (N x k, centred columns) loses the directions of the centred columns of
`A` (N x m, overwritten). A direction of relative variance w (the largest: w0) keeps the share `(c^2 / (w^2 + c^2))^2` of a draw, `c = 1e-7 w0`. Where every direction is
either well determined (`w > 1e-5 w0`) or an exact linear combination of the others, that is the projection on the complement plus `c^4 (A A')^-4 Z`, from the normal
equations applied twice. Else, with a direction near the damping, the singular value decomposition as before. Returns the number of directions removed.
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
    V = _sf_basis(permutedims(A))
    N > k + size(V, 1) + 1 || return size(V, 1)
    for _ in 1:2
        C = V * Z
        mul!(Z, V', C, -1.0, 1.0)
    end
    size(V, 1)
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
    Qt, Ft, Fx, c = permutedims(Q[rows, :]), permutedims(hcat(tr.ghx[sv, :], tr.ghu[sv, :])), permutedims(tr.ghx[sv, :]), 0.5 .* tr.ghs2[sv]
    A1, A2 = permutedims(x1), permutedims(x2)                     # members by row
    B2, V, Z2, D = similar(A2), Matrix{Float64}(undef, N, ns + nx), Matrix{Float64}(undef, N, length(qa)), Matrix{Float64}(undef, N, length(rows))
    for t in 0:periods-1
        copyto!(view(V, :, 1:ns), A1)
        mul!(view(V, :, ns+1:ns+nx), _lean_burnin(d, t, nx), root')
        mul!(B2, A2, Fx)
        if !isempty(qa)
            _lean_products!(Z2, V, qa, qb)
            mul!(D, Z2, Qt)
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

function _sf_lean_filter!(res::EnKFResult, trans::NewsTransition, X0::Matrix{Float64}, Y::Matrix{Float64}, H::Matrix{Float64}, rootQ::Matrix{Float64}, s::EnKFSettings,
                          draws::SFDraws, rows::Vector{Int}, max_failed::Int, share::Matrix{Float64}, singular_tol::Float64;
                          roots::Union{Nothing,Vector{Matrix{Float64}}}=nothing)       # heteroskedastic_filter: `rootQ` of every period
    h, c = trans.h, trans.rules::_NewsRules
    n, ns, nx, two, N = h.n, h.ns, h.nx, h.order == 2, size(X0, 2)
    base = (trans.blocks - 1) * n
    obs = rows .- base
    want = vcat(h.sv, obs)
    at = Dict{Int,Int}()
    for (i, v) in enumerate(want); get!(at, v, i); end
    for v in c.vars; haskey(at, v) || (push!(want, v); at[v] = length(want)); end
    vars = [at[v] for v in c.vars]
    nt = length(want)
    B = permutedims(hcat(h.ghx[want, :], h.ghu[want, :]))
    Fs = permutedims(hcat(h.ghxs, h.ghus))
    V = _engine_V0(h)[want, :]
    Qd, qa, qb = two ? _lean_quadratic(h.ghxx[want, :], h.ghxu[want, :], h.ghuu[want, :], ns, nx) : (zeros(nt, 0), Int[], Int[])
    Qt, cst = permutedims(Qd), two ? h.cst2[want] : zeros(nt)
    S, X1 = permutedims(X0[base .+ h.sv, :]), two ? permutedims(X0[h.sv, :]) : zeros(N, 0)       # members by row from here on
    U, A = zeros(N, nx), Matrix{Float64}(undef, N, ns + nx)
    SU, tp, Z2 = Matrix{Float64}(undef, N, ns + nx), Matrix{Float64}(undef, N, nt), Matrix{Float64}(undef, N, length(qa))
    nz = length(vars) + length(c.xa)
    Zq, L, D, D2 = Matrix{Float64}(undef, nz, N), Matrix{Float64}(undef, ns + nx, N), Matrix{Float64}(undef, nt, N), Matrix{Float64}(undef, N, nt)
    flags = zeros(Bool, N, h.nc)
    works = _lean_works!(trans, s.threads)
    opens = [Tuple{Int,Bool}[] for _ in works]
    errs = [Ref{Any}("") for _ in works]
    failed = zeros(Bool, N)
    Yo = Matrix{Float64}(undef, N, length(obs))
    for t in axes(Y, 2)
        # ---- shocks
        roots === nothing || (rootQ = roots[t])
        zu = _lean_shocks(draws, t - 1, nx)
        if s.orthogonal
            st = two ? X1 : S
            for i in 1:ns; _sf_centre!(view(A, :, i), view(st, :, i)); end
            for i in 1:nx; _sf_centre!(view(A, :, ns + i), view(U, :, i)); end
            z = similar(zu)
            for i in 1:nx; _sf_centre!(view(z, :, i), view(zu, :, i)); end
            r = _sf_project!(A, z)
            if N > nx + r + 1
                w, E = eigen!(Symmetric(BLAS.syrk('U', 'T', 1 / (N - 1), z), :U))
                w[1] <= 1e-10 * w[end] || (zu = z * ((E ./ sqrt.(w)') * E'))
            end
        end
        mul!(U, zu, rootQ')
        # ---- the totals before the news shocks, the solver's inputs
        copyto!(view(SU, :, 1:ns), S); copyto!(view(SU, :, ns+1:ns+nx), U)
        mul!(tp, SU, B)
        permutedims!(L, SU, (2, 1))
        if two
            copyto!(view(SU, :, 1:ns), X1)
            _lean_products!(Z2, SU, qa, qb)
            isempty(qa) || mul!(tp, Z2, Qt, 1.0, 1.0)
            for j in 1:nt; cst[j] == 0 || (view(tp, :, j) .+= cst[j]); end
            mul!(X1, SU, Fs)
        end
        @inbounds for i in 1:N, j in eachindex(vars); Zq[j, i] = tp[i, vars[j]]; end
        @inbounds for i in 1:N, j in eachindex(c.xa); Zq[length(vars)+j, i] = X1[i, c.xa[j]] * X1[i, c.xb[j]]; end
        # ---- the news shocks
        fill!(D, 0.0); fill!(flags, false); fill!(failed, false)
        foreach(empty!, opens)
        _sf_blocks(N, s.threads) do k, cols
            h isa ObcHO ? _lean_wedges!(works[k], trans.workers[k], c, cols, Zq, L, V, D, flags, opens[k], errs[k]) :
                          _lean_wedges!(works[k], trans.workers[k], c, cols, Zq, L, V, D, flags, opens[k])
        end
        nf = _lean_settle!(trans, c, opens, errs, Zq, L, X1, V, D, flags, failed)
        permutedims!(D2, D, (2, 1))
        tp .+= D2
        if nf > 0
            nf > max_failed && _enkf_too_many(trans, s, t, max_failed, N)
            res.failed_members += nf
            push!(res.failed_periods, (t, nf))
            setfield!(res, :last_error, trans.last_error)
            ok = findall(!, failed)
            isempty(ok) && throw(EnKFError("no member of the ensemble has a solution", :solve_failure))
            for (i, b) in enumerate(findall(failed))
                a = ok[mod1(i, length(ok))]
                @inbounds for j in 1:nt; tp[b, j] = tp[a, j]; end
                two && @inbounds for j in 1:ns; X1[b, j] = X1[a, j]; end
            end
        end
        for j in 1:h.nc; share[t, j] = count(view(flags, :, j)) / N; end
        all(isfinite, view(sum(tp; dims=1), :)) || throw(EnKFError("period $t: the ensemble is not finite (explosive simulation)", :not_finite, t))
        copyto!(S, view(tp, :, 1:ns))
        # ---- the period's data
        o = findall(isfinite, view(Y, :, t))
        isempty(o) && continue
        q = length(o)
        ym = zeros(q)
        Zo = q == length(obs) ? Yo : Yo[:, 1:q]
        for (j, i) in enumerate(o); ym[j] = _sf_centre!(view(Zo, :, j), view(tp, :, ns + i)); end
        Li, a, lp = _sf_innovation!(res, Matrix(Symmetric(BLAS.syrk('U', 'T', 1 / (N - 1), Zo), :U)), H[o, o], ym, Y[o, t], o, t, singular_tol)
        res.lik[t] = -lp
        ZL = Zo * (Li' ./ sqrt(N - 1))
        M, g = _sf_sqrt_gain(ZL' * ZL), a ./ sqrt(N - 1)
        _lean_update!(S, ZL, M, g)
        two && _lean_update!(X1, ZL, M, g)
        _lean_update!(U, ZL, M, g)
    end
    res
end

# X (members by row) -> mean + X' (gain a) + X' - A M A' X', X' the deviations from the mean
function _lean_update!(X::Matrix{Float64}, A::Matrix{Float64}, M::Matrix{Float64}, a::Vector{Float64})
    m = [_sf_centre!(view(X, :, j), view(X, :, j)) for j in axes(X, 2)]
    G = A' * X
    mul!(X, A, M * G, -1.0, 1.0)
    for j in axes(X, 2)
        v = m[j] + dot(a, view(G, :, j))
        view(X, :, j) .+= v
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
        y[c.vars] = Zq[1:length(c.vars), m]
        prev[h.sv] = L[1:h.ns, m]
        w, err = _news_complete(h, y, h.order == 2 ? X1[m, :] : Float64[], zeros(h.n), prev, L[h.ns+1:end, m], beyond)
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
    Zq, L = Matrix{Float64}(undef, nv + length(c.xa), R), Matrix{Float64}(undef, ns + h.nx, R)
    @inbounds for r in 1:R
        for (j, v) in enumerate(c.vars); Zq[j, r] = y[v, r] + o[v, r]; end
        for j in eachindex(c.xa); Zq[nv+j, r] = y1[h.sv[c.xa[j]], r] * y1[h.sv[c.xb[j]], r]; end
        for j in 1:ns; L[j, r] = prev[h.sv[j], r]; end
        for j in 1:h.nx; L[ns+j, r] = U[j, r]; end
    end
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
