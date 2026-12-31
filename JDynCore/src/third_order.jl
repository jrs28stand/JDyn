# The perturbation solution of orders 2 and 3 in the default mode by matrix products (`solve_by_products`), after pydyn's third_order.py.
#
# The rules solve equations that are linear in the rule itself, for example
#
#     A ghxxx + B ghxxx (f (x) f (x) f) + g3 (zx (x) zx (x) zx) + (three terms with g2 and ghxx) = 0,
#
# the same as those of Dynare's k-order library and of dyn_second_order_solver.m, which Octave mode uses, and the library wherever this file gives no answer (its errors are Dynare's).
# The library works order by order through general tensor code (Faa Di Bruno, one small product per symmetry and column); here the sparse derivatives are contracted one index at a time
# and the generalised Sylvester equation is solved by doubling. The results agree to rounding (test/test_third_order.jl).
#
# Arrays hold the equations or variables in their LAST dimension and the indices of a derivative before it, the last index first: d2y/dx du is (u, x, n), so that `reshape(X, :, n)'`
# has Dynare's columns.

"A model's derivatives of order `K` (distinct entries, any one ordering of their indices): all symmetric entries, sorted by equation and indices, for products with `K` matrices."
struct _Contraction{K}
    n::Int
    src::Vector{Int}                      # the entry of each symmetric one
    last::Vector{Int}                     # its last index
    first::Vector{UnitRange{Int}}         # the entries of each group (equation and the indices before the last)
    cols::Vector{Vector{Int}}             # for each further step: the index that is summed over in each group of the step before,
    groups::Vector{Vector{UnitRange{Int}}}        # and the groups that belong together
    rows::Vector{Int}                     # the equations that have derivatives
end
"Matrix products in the default mode (false: Dynare's library and MEX files there too)."
const _PRODUCTS = Ref(true)
"States from which on order 2 without `k_order_solver` takes the matrix products; smaller models are as fast with Dynare's steps."
const _PRODUCTS_FROM_STATES = 12
"Ranges of equal neighbours of `f(i)`, `i = 1:m`."
function _runs(f, m::Int)
    out = UnitRange{Int}[]
    a = 1
    for i in 2:m+1
        (i > m || f(i) != f(a)) && (i > a && a <= m && push!(out, a:i-1); a = i)
    end
    out
end
"`nothing` for lists that hold an entry twice."
function _Contraction(::Val{K}, rows::AbstractVector{<:Integer}, cols::AbstractMatrix{<:Integer}, n::Int) where {K}
    all_ = Tuple{NTuple{K,Int},Int,Int}[]                    # (indices, equation, entry)
    perms = K == 2 ? ((1, 2), (2, 1)) : ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
    seen = Set{Tuple{Int,NTuple{K,Int}}}()
    for e in eachindex(rows)
        c = ntuple(j -> Int(cols[e, j]), Val(K))
        for p in perms
            q = ntuple(j -> c[p[j]], Val(K))
            (Int(rows[e]), q) in seen || (push!(seen, (Int(rows[e]), q)); push!(all_, (q, Int(rows[e]), e)))
        end
    end
    allunique((Int(rows[e]), Tuple(sort(cols[e, :]))) for e in eachindex(rows)) || return nothing
    sort!(all_; by=t -> (t[2], t[1]))
    key(i, k) = (all_[i][2], all_[i][1][1:k])
    m = length(all_)
    first_ = _runs(i -> key(i, K - 1), m)
    at = Int[first(r) for r in first_]                       # an entry of each group
    cs, gs = Vector{Int}[], Vector{UnitRange{Int}}[]
    for k in K-1:-1:1
        push!(cs, Int[all_[i][1][k] for i in at])
        g = _runs(j -> key(at[j], k - 1), length(at))
        push!(gs, g)
        at = Int[at[first(r)] for r in g]
    end
    _Contraction{K}(n, Int[t[3] for t in all_], Int[t[1][K] for t in all_], first_, cs, gs, Int[all_[i][2] for i in at])
end
"The derivatives `vals` times one matrix (m_j x variables) per index: the array (m_K, ..., m_1, n)."
function (c::_Contraction{K})(vals::Vector{Float64}, z::Vararg{Matrix{Float64},K}) where {K}
    zl = z[K]
    m = size(zl, 1)
    t = zeros(m, length(c.first))
    @inbounds for g in eachindex(c.first), e in c.first[g]
        x, j = vals[c.src[e]], c.last[e]
        iszero(x) && continue
        @simd for i in 1:m; t[i, g] += x * zl[i, j]; end
    end
    for (s, k) in enumerate(K-1:-1:1)
        cs, gs, zz = c.cols[s], c.groups[s], z[k]
        w = size(zz, 1)
        new = zeros(m * w, length(gs))
        W = Matrix{Float64}(undef, w, maximum(length, gs; init=0))
        for (h, r) in enumerate(gs)
            q = 0
            @inbounds for g in r                              # rows of `zz` that are zero add nothing
                j = cs[g]
                any(!iszero, view(zz, :, j)) || continue
                q += 1
                @simd for i in 1:w; W[i, q] = zz[i, j]; end
                q < g - first(r) + 1 && copyto!(view(t, :, first(r) + q - 1), view(t, :, g))
            end
            q > 0 && mul!(reshape(view(new, :, h), m, w), view(t, :, first(r):first(r)+q-1), transpose(view(W, :, 1:q)))
        end
        t, m = new, m * w
    end
    out = zeros(m, c.n)
    for (g, r) in enumerate(c.rows); copyto!(view(out, :, r), view(t, :, g)); end
    reshape(out, reverse(map(x -> size(x, 1), z))..., c.n)
end

const _CONTRACTIONS = WeakKeyDict{ModelFunctions,Dict{Int,Any}}()
"The contraction for the derivatives of order `k` of a model, kept for as long as the model's functions are."
function _contraction(m::Model, k::Int, rows, cols)
    lock(_CONTRACTIONS) do
        kept = get!(() -> Dict{Int,Any}(), _CONTRACTIONS, m.fns)
        old = get(kept, k, nothing)
        old !== nothing && old[1] == rows && old[2] == cols && return old[3]
        c = _Contraction(Val(k), rows, cols, m.n_endo)
        kept[k] = (Vector{Int}(rows), Matrix{Int}(cols), c)
        c
    end
end

"The matrix `f` (d x m) applied to dimension `k` of `X`, which has d elements there."
function _along(X::Array{Float64,N}, f::Matrix{Float64}, k::Int) where {N}
    _along!(Array{Float64,N}(undef, ntuple(i -> i == k ? size(f, 2) : size(X, i), Val(N))), X, f, k)
end
function _along!(out::Array{Float64,N}, X::Array{Float64,N}, f::Matrix{Float64}, k::Int) where {N}
    d, m = size(f)
    p, q = prod(ntuple(i -> i < k ? size(X, i) : 1, Val(N))), prod(ntuple(i -> i > k ? size(X, i) : 1, Val(N)))
    if p == 1
        mul!(reshape(out, m, q), transpose(f), reshape(X, d, q))
    elseif q == 1
        mul!(reshape(out, p, m), reshape(X, p, d), f)
    else
        A, B = reshape(X, p, d, q), reshape(out, p, m, q)
        for j in 1:q; mul!(view(B, :, :, j), view(A, :, :, j), f); end
    end
    out
end
"`P X`: the matrix `P` applied to the equations of `X`."
_rows(P::AbstractMatrix{Float64}, X::Array{Float64,N}) where {N} = reshape(reshape(X, :, size(X, N)) * transpose(P), size(X)[1:N-1]..., size(P, 1))
_pick(X::Array{Float64,N}, r) where {N} = X[ntuple(_ -> Colon(), Val(N - 1))..., r]
_flat(X::Array{Float64,N}) where {N} = reshape(X, :, size(X, N))

"`X = F + P X (C (x) ... (x) C)` by doubling, or nothing where that does not converge."
function _sylvester_doubling(P::Matrix{Float64}, F::Array{Float64,N}, C::Matrix{Float64}) where {N}
    X, D, W, Pt = copy(F), similar(F), similar(F), permutedims(P)
    for _ in 1:50
        copyto!(D, X)
        for k in 1:N                                          # C (at the end P) on the first dimension, which then goes to the end: after N times the order is the old one
            M = k < N ? C : Pt
            mul!(reshape(W, length(X) ÷ size(M, 1), :), transpose(reshape(D, size(M, 1), :)), M)
            D, W = W, D
        end
        size_ = big = 0.0
        @inbounds @simd for i in eachindex(X)
            X[i] += D[i]
            size_ = max(size_, abs(D[i])); big = max(big, abs(X[i]))
        end
        (isfinite(big) && isfinite(size_)) || return nothing
        size_ <= 1e-17 * big && return X
        Pt, C = Pt * Pt, C * C
    end
    nothing
end

"Every element replaced by the one with sorted indices."
function _symmetric!(X::Array{Float64,3})
    m = size(X, 1)
    @inbounds for e in axes(X, 3), j in 1:m, i in 1:j-1; X[i, j, e] = X[j, i, e]; end
    X
end
function _symmetric!(X::Array{Float64,4})
    m = size(X, 1)
    @inbounds for e in axes(X, 4), a in 1:m, b in a:m, c in b:m                 # a <= b <= c, `c` the fastest
        x = X[c, b, a, e]
        X[b, c, a, e] = x; X[c, a, b, e] = x; X[a, c, b, e] = x; X[b, a, c, e] = x; X[a, b, c, e] = x
    end
    X
end
"The mean with the array whose dimensions `k` and `k+1` are exchanged."
function _mean_swapped(X::Array{Float64,4}, k::Int)
    Y = permutedims(X, k == 1 ? (2, 1, 3, 4) : (1, 3, 2, 4))
    @. Y = (X + Y) / 2
end

"Dynare's layout: a row for each equation."
_dr_layout(X::Array{Float64}) = permutedims(_flat(X))
"The sorted index tuples `(a <= b <= ...)` of the arguments (states, shocks), read from the blocks of the derivatives: the folded tensor of the k-order library."
function _folded2(xx, xu, uu, ns::Int, nu::Int, scale::Float64)
    N, n = ns + nu, size(xx, 3)
    out = Matrix{Float64}(undef, n, N * (N + 1) ÷ 2)
    c = 0
    @inbounds for a in 1:N, b in a:N
        c += 1
        for e in 1:n
            out[e, c] = scale * (b <= ns ? xx[b, a, e] : a <= ns ? xu[b-ns, a, e] : uu[b-ns, a-ns, e])
        end
    end
    out
end
function _folded3(xxx, xxu, xuu, uuu, ns::Int, nu::Int, scale::Float64)
    N, n = ns + nu, size(xxx, 4)
    out = Matrix{Float64}(undef, n, N * (N + 1) * (N + 2) ÷ 6)
    @inbounds for e in 1:n
        k = 0
        for a in 1:N, b in a:N, c in b:N
            k += 1
            out[e, k] = scale * (c <= ns ? xxx[c, b, a, e] : b <= ns ? xxu[c-ns, b, a, e] : a <= ns ? xuu[c-ns, b-ns, a, e] : uuu[c-ns, b-ns, a-ns, e])
        end
    end
    out
end
"The full tensors in (states, shocks, sigma), one column per index tuple, the last index fastest, from the blocks of the derivatives; `s0` and `s1`: those with respect to sigma twice."
function _unfolded2(xx::Array{Float64,3}, xu::Array{Float64,3}, uu::Array{Float64,3}, s0::Vector{Float64}, ns::Int, nu::Int, scale::Float64)
    N, n = ns + nu + 1, size(xx, 3)
    out = zeros(n, N * N)
    @inbounds for a in 1:N-1, b in a:N-1, e in 1:n
        x = scale * (b <= ns ? xx[b, a, e] : a <= ns ? xu[b-ns, a, e] : uu[b-ns, a-ns, e])
        out[e, (a-1)*N+b] = x; out[e, (b-1)*N+a] = x
    end
    out[:, N*N] = scale .* s0
    out
end
function _unfolded3(xxx::Array{Float64,4}, xxu::Array{Float64,4}, xuu::Array{Float64,4}, uuu::Array{Float64,4}, s1::Matrix{Float64}, ns::Int, nu::Int, scale::Float64)
    N, n = ns + nu + 1, size(xxx, 4)
    out = zeros(n, N^3)
    v = zeros(n)
    at(a, b, c) = ((a - 1) * N + b - 1) * N + c
    @inbounds for a in 1:N-1, b in a:N-1, c in b:N-1
        if c <= ns
            for e in 1:n; v[e] = xxx[c, b, a, e]; end
        elseif b <= ns
            for e in 1:n; v[e] = xxu[c-ns, b, a, e]; end
        elseif a <= ns
            for e in 1:n; v[e] = xuu[c-ns, b-ns, a, e]; end
        else
            for e in 1:n; v[e] = uuu[c-ns, b-ns, a-ns, e]; end
        end
        for q in (at(a, b, c), at(a, c, b), at(b, a, c), at(b, c, a), at(c, a, b), at(c, b, a)); @simd for e in 1:n; out[e, q] = scale * v[e]; end; end
    end
    @inbounds for a in 1:N-1, q in (at(a, N, N), at(N, a, N), at(N, N, a)), e in 1:n; out[e, q] = scale * s1[e, a]; end
    out
end

"""
    solve_by_products(m, derivatives, Sigma, qz; pruning=false, first=nothing) -> Dict or nothing

The rules and tensors of `k_order` at order 2 or 3 (as many as `derivatives` has), or nothing: Dynare's library has to run. `first`: `(ghx, ghu)` where the first-order solution is known;
`g1`: the dense Jacobian in place of the first list.
`derivatives`: `[(rows, columns, values)]` of the dynamic model, columns (y(-1), y, y(+1), shocks). The Dict also has `fuu` and `_risk` of `second_order_dynare`.
"""
function solve_by_products(m::Model, derivatives, Sigma::Matrix{Float64}, qz::Real; pruning::Bool=false, first=nothing, g1=nothing)
    n, nu = m.n_endo, m.n_exo
    lli = m.lead_lag_incidence
    ov, st, cnt = dr_ordering(lli)
    ns, nl = length(st), cnt.nboth + cnt.nfwrd
    (ns > 0 && nl > 0) || return nothing                # Dynare refuses these models before the library
    nz = 3n + nu
    if g1 === nothing
        g1 = zeros(n, nz)
        (r1, c1, v1) = derivatives[1]
        for e in eachindex(r1); g1[r1[e], c1[e, 1]] = v1[e]; end
    end
    local ghx::Matrix{Float64}, ghu::Matrix{Float64}
    if first === nothing
        G, H = try
            solve_linear_re(g1[:, 1:n], g1[:, n+1:2n], g1[:, 2n+1:3n], g1[:, 3n+1:end]; qz_criterium=qz, qz_zero_threshold=qz_zero_threshold(m), lag=lli[:, 1] .> 0, lead=lli[:, 3] .> 0)
        catch e
            e isa BlanchardKahnError && throw(KOrderError("Kord exception: The model is not Blanchard-Kahn stable"))          # the library's words
            e isa Union{LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
            return nothing
        end
        ghx, ghu = G[ov, st], H[ov, :]
    else
        ghx, ghu = first
    end
    (all(isfinite, ghx) && all(isfinite, ghu)) || return nothing
    c2 = _contraction(m, 2, derivatives[2][1], derivatives[2][2])
    c2 === nothing && return nothing
    c3 = length(derivatives) == 3 ? _contraction(m, 3, derivatives[3][1], derivatives[3][2]) : nothing
    c3 === nothing && length(derivatives) == 3 && return nothing
    _solve_by_products(c2::_Contraction{2}, derivatives[2][3], c3, length(derivatives) == 3 ? derivatives[3][3] : Float64[], g1, ghx, ghu, Sigma, ov, st, cnt.nstatic, cnt.npred, nl, pruning)
end

"The derivatives of the arguments (y(-1), y, y(+1), u) of the model with respect to something: one row for each element of it."
struct _Arguments
    n::Int
    nz::Int
    ov::Vector{Int}
    st::Vector{Int}
    lv::Vector{Int}
end
function (z::_Arguments)(m::Int; cur=nothing, ahead=nothing, lag=nothing, exo=nothing)
    out = zeros(m, z.nz)
    lag === nothing || (out[:, z.st] = lag)
    cur === nothing || (out[:, z.n.+z.ov] = cur)
    ahead === nothing || (out[:, 2 * z.n.+z.lv] = ahead)
    exo === nothing || (out[:, 3*z.n+1:end] = exo)
    out
end
"`-inv(A) D` for the equations of `D`, `A[p, :] = L U`."
function _minus_solve(F::LU{Float64,Matrix{Float64},Vector{LinearAlgebra.BlasInt}}, D::Array{Float64,N}) where {N}
    Y = _flat(D)[:, F.p]
    rdiv!(Y, transpose(UnitLowerTriangular(F.factors)))
    rdiv!(Y, transpose(UpperTriangular(F.factors)))
    Y .*= -1
    reshape(Y, size(D))
end

function _solve_by_products(g2::_Contraction{2}, v2::Vector{Float64}, g3, v3::Vector{Float64}, g1::Matrix{Float64}, ghx::Matrix{Float64}, ghu::Matrix{Float64}, Sigma::Matrix{Float64},
                            ov::Vector{Int}, st::Vector{Int}, nstatic::Int, npred::Int, nl::Int, pruning::Bool)
    n, ns, nu = size(g1, 1), size(ghx, 2), size(ghu, 2)
    s = nstatic .+ (1:ns)                                     # the states and the variables with a lead, among the rows of the rules
    lead = nstatic + npred .+ (1:nl)
    lv = ov[lead]
    B = g1[:, 2n.+lv]
    A = g1[:, n.+ov]
    A[:, s] .+= B * ghx[lead, :]
    F = lu(A; check=false)
    issuccess(F) && LinearAlgebra.LAPACK.gecon!('1', copy(F.factors), opnorm(A, 1)) > eps() || return nothing
    left(D) = _minus_solve(F, D)
    z = _Arguments(n, size(g1, 2), ov, st, lv)
    fx, fu, ghxl = ghx[s, :], ghu[s, :], ghx[lead, :]
    zx = z(ns; cur=transpose(ghx), ahead=transpose(ghxl * fx), lag=I(ns))
    zu = z(nu; cur=transpose(ghu), ahead=transpose(ghxl * fu), exo=I(nu))
    PB = permutedims(left(permutedims(B)))                    # -inv(A) B
    PBl = PB[lead, :]
    xx = left(g2(v2, zx, zx))
    ahead = _sylvester_doubling(PBl, _pick(xx, lead), fx)
    ahead === nothing && return nothing
    xx .+= _rows(PB, _along(_along(ahead, fx, 1), fx, 2))
    _symmetric!(xx)
    Bxx = _rows(B, _pick(xx, lead))
    Bxu = _along(Bxx, fu, 1)
    xu = left(g2(v2, zx, zu) .+ _along(Bxu, fx, 2))
    uu = _symmetric!(left(g2(v2, zu, zu) .+ _along(Bxu, fu, 2)))
    up = z(nu; ahead=transpose(ghu[lead, :]))
    AB = copy(A)
    AB[:, lead] .+= B
    RHS = _dr_layout(g2(v2, up, up) .+ _rows(B, _pick(uu, lead)))
    fuu = RHS * vec(Sigma)
    FB = lu(AB; check=false)
    issuccess(FB) || return nothing
    ss = -(FB \ fuu)
    res = Dict{String,Any}("ghx" => ghx, "ghu" => ghu, "ghxx" => _dr_layout(xx), "ghxu" => _dr_layout(xu), "ghuu" => _dr_layout(uu), "ghs2" => ss, "fuu" => fuu, "_risk" => (AB, RHS))
    lin = hcat(ghx, ghu)
    N, sig = ns + nu, zeros(n, ns + nu)
    third = nothing
    if g3 !== nothing
        third = _third_order(g2, v2, g3::_Contraction{3}, v3, z, left, B, PB, PBl, fx, fu, ghxl, zx, zu, up, xx, xu, uu, Bxx, ss, Sigma, s, lead)
        third === nothing && return nothing
        xxx, xxu, xuu, uuu, xss, uss = third
        for (k, v) in (("ghxxx", xxx), ("ghxxu", xxu), ("ghxuu", xuu), ("ghuuu", uuu), ("ghxss", xss), ("ghuss", uss)); res[k] = _dr_layout(v); end
        sig = hcat(res["ghxss"], res["ghuss"])
        res["g_3"] = _folded3(xxx, xxu, xuu, uuu, ns, nu, 1 / 6)
        if pruning
            res["pruning_g_3"] = _unfolded3(xxx, xxu, xuu, uuu, sig, ns, nu, 1 / 6)
        end
    end
    all(v -> !(v isa Array{Float64}) || all(isfinite, v), values(res)) || return nothing
    res["g_0"] = reshape(ss ./ 2, :, 1)
    res["g_1"] = lin .+ sig ./ 2
    res["g_2"] = _folded2(xx, xu, uu, ns, nu, 0.5)
    if pruning                                                # full tensors in (states, shocks, sigma)
        res["pruning_g_0"] = zeros(n, 1)
        res["pruning_g_1"] = hcat(lin, zeros(n))
        res["pruning_g_2"] = _unfolded2(xx, xu, uu, ss, ns, nu, 0.5)
    end
    res
end

# T[c, b, a, e] plus what the second derivatives give for the other orders of the three indices
function _add_xxx!(T::Array{Float64,4}, q::Array{Float64,4})
    @inbounds for e in axes(T, 4), a in axes(T, 3), b in axes(T, 2)
        @simd for c in axes(T, 1); T[c, b, a, e] += q[c, b, a, e] + q[c, a, b, e] + q[b, a, c, e]; end
    end
    T
end
function _add_xxu!(T::Array{Float64,4}, q::Array{Float64,4}, r::Array{Float64,4})
    @inbounds for e in axes(T, 4), a in axes(T, 3), b in axes(T, 2)
        @simd for c in axes(T, 1); T[c, b, a, e] += q[c, b, a, e] + q[c, a, b, e] + r[b, a, c, e]; end
    end
    T
end
function _add_xuu!(T::Array{Float64,4}, q::Array{Float64,4}, p::Array{Float64,4})
    @inbounds for e in axes(T, 4), a in axes(T, 3), b in axes(T, 2)
        @simd for c in axes(T, 1); T[c, b, a, e] += q[c, b, a, e] + p[c, a, b, e] + p[b, a, c, e]; end
    end
    T
end

function _third_order(g2, v2, g3::_Contraction{3}, v3, z::_Arguments, left, B, PB, PBl, fx, fu, ghxl, zx, zu, up, xx, xu, uu, Bxx, ss, Sigma, s, lead)
    ns, nu, n = size(zx, 1), size(zu, 1), z.n
    # the derivatives of the arguments with respect to two of the states and shocks
    second(v, fb, fc) = z(size(v, 1) * size(v, 2); cur=_flat(v), ahead=_flat(_along(_along(_pick(xx, lead), fc, 1), fb, 2)) .+ _flat(_pick(v, s)) * transpose(ghxl))
    Bf = (_along(Bxx, fx, 2), _along(Bxx, fu, 2))
    "What the second derivatives give for the index `a` and the pair (b, c) with the derivatives `v` (c, b, n) of the rule and `z2` of the arguments."
    function pair(za, Bfa, v, z2)
        t = g2(v2, za, z2)                                    # (c b, a, n)
        mul!(reshape(t, size(z2, 1), :), _flat(_pick(v, s)), reshape(Bfa, ns, :), 1.0, 1.0)
        reshape(t, size(v, 1), size(v, 2), size(za, 1), n)
    end
    zxx, zxu, zuu = second(xx, fx, fx), second(xu, fx, fu), second(uu, fu, fu)
    xxx = left(_add_xxx!(g3(v3, zx, zx, zx), pair(zx, Bf[1], xx, zxx)))
    ahead = _sylvester_doubling(PBl, _pick(xxx, lead), fx)
    ahead === nothing && return nothing
    xxx .+= _rows(PB, _along(_along(_along(ahead, fx, 1), fx, 2), fx, 3))
    _symmetric!(xxx)
    BXu = _along(_rows(B, _pick(xxx, lead)), fu, 1)           # the last index applied to the shocks
    xxu = _add_xxu!(g3(v3, zx, zx, zu), pair(zx, Bf[1], xu, zxu), pair(zu, Bf[2], xx, zxx))
    xxu .+= _along(_along(BXu, fx, 3), fx, 2)
    xxu = _mean_swapped(left(xxu), 2)
    BXuu = _along(BXu, fu, 2)
    xuu = _add_xuu!(g3(v3, zx, zu, zu), pair(zx, Bf[1], uu, zuu), pair(zu, Bf[2], xu, zxu))
    xuu .+= _along(BXuu, fx, 3)
    xuu = _mean_swapped(left(xuu), 1)
    uuu = _add_xxx!(g3(v3, zu, zu, zu), pair(zu, Bf[2], uu, zuu))
    uuu .+= _along(BXuu, fu, 3)
    uuu = _symmetric!(left(uuu))
    # the risk terms that move with the states and the shocks
    zss = z(1; cur=transpose(ss), ahead=transpose(ss[lead] .+ ghxl * ss[s]))
    upup = z(nu * nu; ahead=_flat(_pick(uu, lead)))
    vS = reshape(vec(Sigma), 1, :)
    function risk(za, Bfa, fa)
        m = size(za, 1)
        zup = z(nu * m; ahead=_flat(_along(_pick(xu, lead), fa, 2)))
        T = reshape(g3(v3, za, up, up), nu * nu, m, n)
        T .+= 2 .* reshape(g2(v2, zup, up), nu * nu, m, n)    # with the symmetric Sigma both orders of the two shocks are the same
        T .+= g2(v2, za, upup)
        T .+= reshape(_rows(B, _along(_pick(xuu, lead), fa, 3)), nu * nu, m, n)
        t = reshape(vS * reshape(T, nu * nu, :), m, n)
        t .+= reshape(transpose(ss[s]) * reshape(Bfa, ns, :), m, n)
        t .+= reshape(g2(v2, za, zss), m, n)
    end
    xss = left(risk(zx, Bf[1], fx))
    ahead = _sylvester_doubling(PBl, _pick(xss, lead), fx)
    ahead === nothing && return nothing
    xss .+= _rows(PB, _along(ahead, fx, 1))
    uss = left(risk(zu, Bf[2], fu) .+ _rows(B, _along(_pick(xss, lead), fu, 1)))
    xxx, xxu, xuu, uuu, xss, uss
end
