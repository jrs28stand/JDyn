# Moments of the pruned solution from tensor equations, and the expected variance of a finite sample: a Julia port of pydyn/pruned_moments.py.
#
# pruned_state_space_system.m of Dynare 7.2 stacks the pruned states and their products in one vector and solves one Lyapunov equation of that size
# (x^2 + 2x at order 2 with x states, x^3 + 2x^2 + 3x at order 3).  With Gaussian shocks the first-order states are Gaussian too, so the moments of
# their products are known (Isserlis), and only equations in the pieces of the covariance matrix are left, the largest with x^3 (x^4 at order 3)
# elements.  The results are those of the big equation up to rounding.  Octave mode keeps Dynare's steps (moments.jl, moments_order3.jl,
# pruned_system.jl).
#
# The expectation of the variance of a sample of n observations around its own mean is
#     E[1/n sum_t (y_t - ybar)^2] = 1/n^2 sum_{t > s} E(y_t - y_s)^2          (t, s: observed periods),
# below the variance of the model when the series is persistent, and finite when it has a unit root.  `_increments(model, K)`: E(y_t - y_{t-k})^2, k = 1..K.
#
# Indices of all tensors: the equation first, then the arguments in the order of the kron products.

"Roots with a modulus above this count as unit roots (as the default `qz_criterium` of the diffuse filter has it)."
const _PM_UNIT = 1 - 1e-6

"The expected variance of a sample has no value."
struct MomentsNotDefined <: Exception
    msg::String
end
Base.showerror(io::IO, e::MomentsNotDefined) = print(io, e.msg)

# ------------------------------------------------------------------------------------------------ tensors
"`A` applied to axis `k` of `X`."
function _pm_axis(A::AbstractMatrix{T}, X::Array{T,N}, k::Int) where {T<:Number,N}
    n, m = size(X, k), size(A, 1)
    lead, trail = 1, 1
    for i in 1:k-1; lead *= size(X, i); end
    for i in k+1:N; trail *= size(X, i); end
    dims = ntuple(i -> i == k ? m : size(X, i), Val(N))
    lead == 1 && return reshape(A * reshape(X, n, trail), dims)
    trail == 1 && return reshape(reshape(X, lead, n) * transpose(A), dims)
    if lead <= 32                                                                         # many small blocks: one product between two transpositions is faster
        Y = A * reshape(permutedims(reshape(X, lead, n * trail)), n, trail * lead)
        return reshape(permutedims(reshape(Y, m * trail, lead)), dims)
    end
    out, Xr, At = Array{T,3}(undef, lead, m, trail), reshape(X, lead, n, trail), permutedims(A)
    for t in 1:trail
        mul!(view(out, :, :, t), view(Xr, :, :, t), At)
    end
    reshape(out, dims)
end
"`A` applied to the last two axes."
_pm_both(A, X::Array{<:Number,N}) where {N} = _pm_axis(A, _pm_axis(A, X, N - 1), N)
"`A` applied to every axis."
function _pm_all(A, X::Array{<:Number,N}) where {N}
    for k in 1:N; X = _pm_axis(A, X, k); end
    X
end
"The sum over the axes `ia` of `A` and `ib` of `B`; the remaining axes of `A`, then those of `B`."
function _pm_dot(A::Array{T,N}, B::Array{T,M}, ia::NTuple{K,Int}, ib::NTuple{K,Int}) where {T<:Number,N,M,K}
    fa, fb = Int[i for i in 1:N if !(i in ia)], Int[i for i in 1:M if !(i in ib)]
    pa = ntuple(i -> i <= N - K ? fa[i] : ia[i-N+K], Val(N))
    pb = ntuple(i -> i <= K ? ib[i] : fb[i-K], Val(M))
    c = 1
    for i in ia; c *= size(A, i); end
    a = issorted(pa) ? A : permutedims(A, pa)
    b = issorted(pb) ? B : permutedims(B, pb)
    dims = ntuple(i -> i <= N - K ? size(A, fa[i]) : size(B, fb[i-N+K]), Val(N + M - 2K))
    reshape(reshape(a, :, c) * reshape(b, c, :), dims)
end
"The sum over all axes but the first."
_pm_pair(a::Array{T}, b::Array{T}) where {T<:Number} = reshape(a, size(a, 1), :) * transpose(reshape(b, size(b, 1), :))
"`sum_ij X[a, i, j] Y[i, j]` as a vector."
_pm_trace(X::Array{T,3}, Y::Matrix{T}) where {T<:Number} = reshape(X, size(X, 1), :) * vec(Y)
_pm_big(X) = maximum(abs, X; init=0.0)
_pm_big(X::Array{ComplexF64}) = maximum(z -> abs(real(z)), X; init=0.0)                  # (`_pm_derivatives`: the imaginary part is a derivative times 1e-40)

"`X = A(X) + F` with `A` applied to every axis, by doubling (all roots of `A` inside the unit circle)."
function _pm_solve(A::Matrix{T}, F::Array{T,N}) where {T<:Number,N}
    X, D, W = copy(F), copy(F), similar(F)
    At, An = permutedims(A), similar(A)
    n, q = size(A, 1), length(F) ÷ max(size(A, 1), 1)
    all(==(n), size(F)) || throw(DimensionMismatch("_pm_solve"))
    for _ in 1:64
        copyto!(D, X)
        for _ in 1:N                                                                     # A on the first axis, which then goes to the end: after N times the order is the old one
            mul!(reshape(W, q, n), transpose(reshape(D, n, q)), At)
            D, W = W, D
        end
        X .+= D
        _pm_big(D) > 1e-17 * _pm_big(X) || break
        mul!(An, At, At)
        At, An = An, At
    end
    X
end
_pm_lyap(A::Matrix{T}, V::Matrix{T}) where {T<:Number} = (X = _pm_solve(A, V); (X .+ transpose(X)) ./ 2)

_pm_sym(X::Array{<:Number,3}) = (X .+ permutedims(X, (1, 3, 2))) ./ 2
"Symmetric in the last three axes."
_pm_sym3(K::Array{<:Number,4}) = (K .+ permutedims(K, (1, 2, 4, 3)) .+ permutedims(K, (1, 3, 2, 4)) .+ permutedims(K, (1, 3, 4, 2)) .+
                                 permutedims(K, (1, 4, 2, 3)) .+ permutedims(K, (1, 4, 3, 2))) ./ 6
"The rows `r` of a decision rule whose columns follow `kron(first, ..., last)`, as a tensor with the sizes `dims`."
function _pm_tensor(g, r::AbstractVector{Int}, dims::NTuple{N,Int}) where {N}
    M = Matrix(g[r, :])
    permutedims(reshape(M, length(r), reverse(dims)...), ntuple(i -> i == 1 ? 1 : N + 3 - i, Val(N + 1)))
end

# ------------------------------------------------------------------------------------------------ unit roots
"""
The unit roots of `A` (modulus above `_PM_UNIT`) taken apart: `s = U w + s1` with `w = L s`, `w_t = J w_{t-1} + ...`, and `s1 = P s` stationary, with the
transition matrix `A1`. `k`: their number.
"""
struct _PMSplit
    k::Int
    J::Matrix{Float64}
    U::Matrix{Float64}
    L::Matrix{Float64}
    P::Matrix{Float64}
    A1::Matrix{Float64}
end
function _PMSplit(A::Matrix{Float64})
    n = size(A, 1)
    none = _PMSplit(0, zeros(0, 0), zeros(n, 0), zeros(0, n), Matrix{Float64}(I, n, n), A)
    (n == 0 || maximum(abs, eigvals(A)) <= _PM_UNIT) && return none
    F = schur(A)
    unit = abs.(F.values) .> _PM_UNIT
    F = ordschur(F, unit)
    k = count(unit)
    S, Z = Matrix{Float64}(F.T), Matrix{Float64}(F.Z)
    J = S[1:k, 1:k]
    L = Matrix(Z[:, 1:k]')
    k < n && (L += sylvester(J, -S[k+1:n, k+1:n], -S[1:k, k+1:n]) * Z[:, k+1:n]')
    U = Z[:, 1:k]
    P = Matrix{Float64}(I, n, n) - U * L
    _PMSplit(k, J, U, L, P, P * A * P)
end
"How the rows `C` load on the unit roots; an error unless they are plain random walks."
function _pm_loading(s::_PMSplit, C::Matrix{Float64}, names)
    b = C * s.U
    b[abs.(b) .< 1e-9 * max(1.0, _pm_big(C))] .= 0.0
    d = b * (s.J - I)
    bad = [_pm_big(view(d, i, :)) > 1e-5 * max(1.0, _pm_big(view(b, i, :))) for i in axes(b, 1)]
    any(bad) && throw(MomentsNotDefined("the changes of " * join(names[bad], ", ") * " are not stationary (a second unit root, a seasonal one or an explosive root)"))
    b
end

# ------------------------------------------------------------------------------------------------ order 1
"`y_t = C s_t`, `s_t = A s_{t-1} + B e_t`, `e_t ~ (0, Q)`; unit roots are allowed where they are random walks (`u`: their shocks in `y`)."
struct _PMLinear
    A::Matrix{Float64}
    B::Matrix{Float64}
    C::Matrix{Float64}
    Q::Matrix{Float64}
    S::Matrix{Float64}
    u::Matrix{Float64}                     # no rows: no unit root
    g0::Vector{Float64}
end
function _PMLinear(A::Matrix{Float64}, B::Matrix{Float64}, Q::Matrix{Float64}, C::Matrix{Float64}, names)
    sp = _PMSplit(A)
    B1 = sp.k > 0 ? sp.P * B : B
    u = sp.k > 0 ? _pm_loading(sp, C, names) * sp.L * B : zeros(0, size(B, 2))
    S = _pm_lyap(sp.A1, B1 * Q * B1')
    _PMLinear(sp.A1, B1, C, Q, S, u, vec(sum((C * S) .* C; dims=2)))
end
"For `x_t = hx x_{t-1} + hu e_t`, `y_t = gx x_{t-1} + gu e_t`."
function _pm_linear_rules(hx, hu, gx, gu, Q, names)
    n, p = size(hx, 1), size(gx, 1)
    _PMLinear([hx zeros(n, p); gx zeros(p, p)], [hu; gu], Q, [zeros(p, n) Matrix{Float64}(I, p, p)], names)
end
_unit_root(m::_PMLinear) = size(m.u, 1) == 0 ? falses(length(m.g0)) : vec(any(!iszero, m.u; dims=2))
_rowdot(a, b, i) = (s = 0.0; for j in axes(a, 2); s += a[i, j] * b[j, i]; end; s)        # (a * b)[i, i]
function _increments(m::_PMLinear, K::Int)
    p = length(m.g0)
    D = zeros(K, p)
    W, SC = copy(m.C), m.S * m.C'
    walk = size(m.u, 1) > 0
    uQ = m.u * m.Q
    BuQ, cross = walk ? m.B * uQ' : zeros(0, 0), zeros(p)
    for k in 1:K
        walk && for i in 1:p; cross[i] += _rowdot(W, BuQ, i); end
        W = W * m.A
        for i in 1:p
            D[k, i] = 2 * (m.g0[i] - _rowdot(W, SC, i))
            walk && (D[k, i] += k * dot(view(uQ, i, :), view(m.u, i, :)) + 2 * cross[i])
        end
    end
    D
end

# ------------------------------------------------------------------------------------------------ order 2
"The second-order rules of the states (h) and the variables (g) as tensors: `Hx[a, i, j]`, `Hu[a, i, k]` (state, shock), `Hw[a, k, l]`."
struct _PMRules2{T<:Number}
    hx::Matrix{T}
    hu::Matrix{T}
    Hx::Array{T,3}
    Hu::Array{T,3}
    Hw::Array{T,3}
    gx::Matrix{T}
    gu::Matrix{T}
    Gx::Array{T,3}
    Gu::Array{T,3}
    Gw::Array{T,3}
    hss::Vector{T}
    gss::Vector{T}
end
"The rules for the variables `obs` (declaration order)."
function _PMRules2(R::Rules, obs::AbstractVector{Int})
    s, r = R.index_states, R.inv_order_var[obs]
    n, u = R.nspred, R.nexo
    _PMRules2(R.ghx[s, :], R.ghu[s, :], _pm_sym(_pm_tensor(R.ghxx, s, (n, n))), _pm_tensor(R.ghxu, s, (n, u)), _pm_sym(_pm_tensor(R.ghuu, s, (u, u))),
              R.ghx[r, :], R.ghu[r, :], _pm_sym(_pm_tensor(R.ghxx, r, (n, n))), _pm_tensor(R.ghxu, r, (n, u)), _pm_sym(_pm_tensor(R.ghuu, r, (u, u))),
              vec(R.ghs2)[s], vec(R.ghs2)[r])
end

"The pruned solution at order 2. Everything here is stationary: with unit roots pass the rules of `_pm_without_unit_roots`."
struct _PMOrder2{T<:Number}
    r::_PMRules2
    Q::Matrix{T}
    S::Matrix{T}                     # Var(xf)
    C::Array{T,3}                    # Cov(xs, xf xf')
    Cx::Matrix{T}                    # Cov(xs, the new terms of xs of the next period), Cg: ... of y
    Cg::Matrix{T}
    Vs::Matrix{T}                    # Var(xs)
    qr::Matrix{T}
    SGS::Array{T,3}
    SGQ::Array{T,3}
    QGQ::Array{T,3}
    var1::Matrix{T}
    var2::Matrix{T}
end
function _PMOrder2(r::_PMRules2{T}, Q::Matrix{T}) where {T<:Number}
    hx, hu, gx, gu = r.hx, r.hu, r.gx, r.gu
    S = _pm_lyap(hx, hu * Q * transpose(hu))
    around(A, X, B) = _pm_axis(B, _pm_axis(A, X, 2), 3)                                  # A X[a] B'
    SHS, SUQ, QWQ = around(S, r.Hx, S), around(S, r.Hu, Q), around(Q, r.Hw, Q)
    X = around(hx, SUQ, hu)
    C = _pm_solve(hx, around(hx, SHS, hx) .+ X .+ permutedims(X, (1, 3, 2)) .+ around(hu, QWQ, hu))
    Cx, Cg = 0.5 .* _pm_pair(C, r.Hx), 0.5 .* _pm_pair(C, r.Gx)
    AC = hx * Cx
    Vs = _pm_lyap(hx, 0.5 .* _pm_pair(SHS, r.Hx) .+ _pm_pair(SUQ, r.Hu) .+ 0.5 .* _pm_pair(QWQ, r.Hw) .+ AC .+ transpose(AC))
    qr = 0.5 .* _pm_pair(SHS, r.Gx) .+ _pm_pair(SUQ, r.Gu) .+ 0.5 .* _pm_pair(QWQ, r.Gw)
    SGS, SGQ, QGQ = around(S, r.Gx, S), around(S, r.Gu, Q), around(Q, r.Gw, Q)
    gc = gx * Cg
    var1 = gx * S * transpose(gx) .+ gu * Q * transpose(gu)
    var2 = gx * Vs * transpose(gx) .+ 0.5 .* _pm_pair(SGS, r.Gx) .+ _pm_pair(SGQ, r.Gu) .+ 0.5 .* _pm_pair(QGQ, r.Gw) .+ gc .+ transpose(gc)
    _PMOrder2(r, Q, S, C, Cx, Cg, Vs, qr, SGS, SGQ, QGQ, var1, var2)
end
_pm_var(m::_PMOrder2) = m.var1 .+ m.var2
"`Cov(xs_t, y2_t)` (x by y) and `Cov(xf_t xf_t', y2_t)` (y by x by x)."
function _pm_next(m::_PMOrder2)
    r = m.r
    m2 = r.hx * (m.Vs * transpose(r.gx) .+ m.Cg) .+ transpose(m.Cx) * transpose(r.gx) .+ m.qr
    X = _pm_axis(r.hu, _pm_axis(r.hx, m.SGQ, 2), 3)
    m2, _pm_both(r.hx, _pm_axis(r.gx, m.C, 1) .+ m.SGS) .+ X .+ permutedims(X, (1, 3, 2)) .+ _pm_both(r.hu, m.QGQ)
end
_pm_step(m::_PMOrder2, m2, m3) = (m.r.hx * m2 .+ 0.5 .* _pm_pair(m.r.Hx, m3), _pm_both(m.r.hx, m3))
"`Cov(y_t, y_{t-i})`, i = 1..nlags; the second-order part only without `first`."
function _pm_autocovariances(m::_PMOrder2, nlags::Int; first::Bool=true)
    out = typeof(m.S)[]
    nlags == 0 && return out
    r = m.r
    f = r.hx * m.S * transpose(r.gx) .+ r.hu * m.Q * transpose(r.gu)
    m2, m3 = _pm_next(m)
    for i in 1:nlags
        v = r.gx * m2 .+ 0.5 .* _pm_pair(r.Gx, m3)
        push!(out, first ? r.gx * f .+ v : v)
        i < nlags && ((m2, m3) = _pm_step(m, m2, m3); f = r.hx * f)
    end
    out
end
"""
`Cov(y2_t, y2_{t-k})` of each variable's second-order part, k = 1..K: (K, y). `b` steps of the covariances and `K/b` steps of `b` periods of the row that picks the
variable, with `b` near the square root of `K`.
"""
function _pm_second_order_autocovariances(m::_PMOrder2, K::Int)
    r = m.r
    n, p = size(r.hx, 1), size(r.gx, 1)
    s = max(round(Int, log2(max(K, 1)) / 2), 0)
    b = 2^s
    now = _pm_next(m)
    M2, M3 = zeros(n, p, b), zeros(n * n, p, b)
    for j in 1:b
        j > 1 && (now = _pm_step(m, now[1], now[2]))
        M2[:, :, j] = now[1]
        M3[:, :, j] = reshape(now[2], p, :)'
    end
    A, Hb = r.hx, 0.5 .* r.Hx                                                            # b periods: xs' = A xs + Hb : (xf xf')
    for _ in 1:s
        Hb = _pm_axis(A, Hb, 1) .+ _pm_both(Matrix(transpose(A)), Hb)
        A = A * A
    end
    r2, r3, At = copy(r.gx), 0.5 .* r.Gx, Matrix(transpose(A))
    out = zeros(K, p)
    k = 0
    while k < K
        w2, w3 = Matrix(transpose(r2)), Matrix(reshape(r3, p, :)')
        for j in 1:min(b, K - k), i in 1:p
            out[k+j, i] = dot(view(w2, :, i), view(M2, :, i, j)) + dot(view(w3, :, i), view(M3, :, i, j))
        end
        k += b
        k < K && ((r2, r3) = (r2 * A, _pm_both(At, r3) .+ _pm_axis(r2, Hb, 1)))
    end
    out
end

"""
The rules of the stationary part of a model with unit roots, for its second-order terms. The random walks may enter `y` and the states only linearly, and may not have a
drift of second order: else the variance of the changes depends on the date.
"""
function _pm_without_unit_roots(r::_PMRules2, s::_PMSplit, names)
    b = _pm_loading(s, r.gx, names)
    Ut = Matrix(s.U')
    tol = 1e-8 * max(1.0, _pm_big(r.Hx), _pm_big(r.Hu), _pm_big(r.Gx), _pm_big(r.Gu))
    any(_pm_big(_pm_axis(Ut, X, k)) > tol for (X, k) in ((r.Hx, 3), (r.Gx, 3), (r.Hu, 2), (r.Gu, 2))) &&
        throw(MomentsNotDefined("a variable with a unit root enters the second-order terms, so that the variance of the changes grows with time"))
    c = b * s.L
    tol = 1e-8 * max(1.0, _pm_big(r.Hx), _pm_big(r.Hu), _pm_big(r.Hw), _pm_big(r.hss))
    (any(_pm_big(_pm_axis(c, X, 1)) > tol for X in (r.Hx, r.Hu, r.Hw)) || _pm_big(c * r.hss) > tol) &&
        throw(MomentsNotDefined("the unit root has a drift or a changing trend of second order, i.e. a trend is left in the data"))
    P = s.P
    _PMRules2(s.A1, P * r.hu, _pm_axis(P, r.Hx, 1), _pm_axis(P, r.Hu, 1), _pm_axis(P, r.Hw, 1), r.gx * P, r.gu, r.Gx, r.Gu, r.Gw, P * r.hss, r.gss)
end

"`_increments` of the pruned solution at order 2."
struct _PMPruned2
    linear::_PMLinear
    second::_PMOrder2{Float64}
end
function _PMPruned2(R::Rules, Q::Matrix{Float64}, obs, names)
    r = _PMRules2(R, obs)
    linear = _pm_linear_rules(r.hx, r.hu, r.gx, r.gu, Q, names)
    s = _PMSplit(r.hx)
    s.k > 0 && (r = _pm_without_unit_roots(r, s, names))
    _PMPruned2(linear, _PMOrder2(r, Q))
end
_unit_root(m::_PMPruned2) = _unit_root(m.linear)
_increments(m::_PMPruned2, K::Int) = _increments(m.linear, K) .+ 2 .* (diag(m.second.var2)' .- _pm_second_order_autocovariances(m.second, K))

"Whether the states have a unit root for lyapunov_symm.m."
function _pm_has_unit_roots(hx::Matrix{Float64}, qz_criterium::Float64)
    limit = size(hx, 1) > 1 ? 2 - qz_criterium : 1 - 1e-15                               # lyapunov_symm.m does not look for the root of a scalar
    size(hx, 1) > 0 && maximum(abs, eigvals(hx)) > limit
end
const _PM_UNIT_ROOTS = "pruned_state_space_system: the pruned state space currently does not support unit roots at higher order."
"""
`(E_y, Var_y, Var_yi)` for the variables `ivar` at order 2 (`dr === nothing`) or 3, without Dynare's gap in the autocovariances unless `replicate`; `nothing` when the
states have a unit root.
"""
function _pm_moments(R::Rules, dr, Q::Matrix{Float64}, ivar, nlags::Int, qz_criterium::Float64, replicate::Bool)
    r = _PMRules2(R, ivar)
    _pm_has_unit_roots(r.hx, qz_criterium) && return nothing
    if dr === nothing
        m = _PMOrder2(r, Q)
        V, Vi, S = _pm_var(m), _pm_autocovariances(m, nlags), m.S
    else
        V, Vi, S = Base.invokelatest(_pm_moments3, R, dr, r, Q, ivar, nlags, replicate)::Tuple{Matrix{Float64},Vector{Matrix{Float64}},Matrix{Float64}}
    end
    V[abs.(V) .< 1e-12] .= 0.0
    Exs = (I - r.hx) \ (0.5 .* (_pm_trace(r.Hx, S) .+ _pm_trace(r.Hw, Q) .+ r.hss))
    E_y = R.ys[ivar] .+ r.gx * Exs .+ 0.5 .* (_pm_trace(r.Gx, S) .+ _pm_trace(r.Gw, Q) .+ r.gss)
    E_y, V, Vi
end
"What `_pruned_order2` (`dr === nothing`) and `_pruned_order3` return: `(E_y, Var_y, Corr_y, Corr_yi)`."
function _pm_pruned(R::Rules, dr, Sigma, ivar, o, replicate::Bool)
    m = _pm_moments(R, dr, Matrix{Float64}(Sigma), ivar, Int(o["ar"]), Float64(o["qz_criterium"]), replicate)
    m === nothing && error(_PM_UNIT_ROOTS)
    E_y, V, Vi = m
    sd = _sqrt_nan(diag(V))
    sy = sd * sd'
    E_y, V, V ./ sy, Matrix{Float64}[v ./ sy for v in Vi]
end

# ------------------------------------------------------------------------------------------------ order 3
"The third-order arrays of the states or the variables: xxx, xxu, xuu, uuu, xss, uss."
struct _PMThird{T<:Number}
    xxx::Array{T,4}
    xxu::Array{T,4}
    xuu::Array{T,4}
    uuu::Array{T,4}
    xss::Matrix{T}
    uss::Matrix{T}
end
function _PMThird(dr, r::AbstractVector{Int}, n::Int, u::Int)
    _PMThird(_pm_tensor(dr["ghxxx"], r, (n, n, n)), _pm_tensor(dr["ghxxu"], r, (n, n, u)), _pm_tensor(dr["ghxuu"], r, (n, u, u)), _pm_tensor(dr["ghuuu"], r, (u, u, u)),
             Matrix(dr["ghxss"][r, :]), Matrix(dr["ghuss"][r, :]))
end
"The arrays for the states and for the variables `obs` (declaration order)."
_pm_third_rules(R::Rules, dr, obs) = (_PMThird(dr, R.index_states, R.nspred, R.nexo), _PMThird(dr, R.inv_order_var[obs], R.nspred, R.nexo))

"The second-order arrays on `v = (xf, e)`."
function _pm_square(xx::Array{E,3}, xu::Array{E,3}, uu::Array{E,3}) where {E<:Number}
    n, u = size(xu, 2), size(xu, 3)
    m = n + u
    T = zeros(E, size(xx, 1), m, m)
    T[:, 1:n, 1:n] = xx; T[:, 1:n, n+1:m] = xu
    T[:, n+1:m, 1:n] = permutedims(xu, (1, 3, 2)); T[:, n+1:m, n+1:m] = uu
    T
end
function _pm_cube(g::_PMThird{T}) where {T}
    n, u = size(g.xuu, 2), size(g.xuu, 3)
    m = n + u
    K = zeros(T, size(g.xxx, 1), m, m, m)
    x, e = 1:n, n+1:m
    K[:, x, x, x] = _pm_sym3(g.xxx); K[:, e, e, e] = _pm_sym3(g.uuu)
    a = (g.xxu .+ permutedims(g.xxu, (1, 3, 2, 4))) ./ 2
    b = (g.xuu .+ permutedims(g.xuu, (1, 2, 4, 3))) ./ 2
    K[:, x, x, e] = a; K[:, x, e, x] = permutedims(a, (1, 2, 4, 3)); K[:, e, x, x] = permutedims(a, (1, 4, 2, 3))
    K[:, x, e, e] = b; K[:, e, x, e] = permutedims(b, (1, 3, 2, 4)); K[:, e, e, x] = permutedims(b, (1, 3, 4, 2))
    K
end

const _PMFirst{T} = Tuple{Matrix{T},Matrix{T},Array{T,3}}
const _PMThirdState{T} = Tuple{Matrix{T},Array{T,3},Array{T,4}}
"""
The pruned solution at order 3. With `v_t = (xf_{t-1}, e_t)`, the first-order states before the shocks and the shocks,

    xs_t = hx xs_{t-1} + 1/2 H(v_t, v_t) + 1/2 hss
    xr_t = hx xr_{t-1} + H(v_t, xs_{t-1}) + 1/6 K(v_t, v_t, v_t) + 1/2 l v_t

and `y_t` likewise. All of this is polynomial in Gaussian variables. It splits into uncorrelated pieces: the second-order part (`_PMOrder2`, even in the shocks) and, of
the odd part, what is linear in the shocks of all dates ("first") and what is of third degree without its linear part ("third": products with all contractions taken out).
Products of Gaussian variables have known covariances; `c_t[a, i]`, the linear part of `xf_t[a] (xs_t[i] - E xs[i])`, brings the only equation in x^4 elements, with three
others in x^3 or x^4. No equation is larger; the cost grows with x^5, against x^9 for the state space of pruned_state_space_system.m.
"""
mutable struct _PMOrder3{T<:Number}
    n::Int
    hx::Matrix{T}
    gx::Matrix{T}
    even::_PMOrder2{T}
    V::Matrix{T}
    F::Matrix{T}
    H::Array{T,3}
    H1::Array{T,3}                   # H and G on (v, xs)
    G1::Array{T,3}
    Hx::Array{T,3}
    Gx::Array{T,3}
    hK::Array{T,4}
    gK::Array{T,4}
    hKx::Array{T,4}                  # their part for xf xf xf
    gKx::Array{T,4}
    gxss::Matrix{T}
    mean::Vector{T}
    # the first-degree part
    h1::Matrix{T}
    g1::Matrix{T}
    M::Array{T,3}
    Mx::Array{T,3}
    Cxf::Array{T,3}
    Ccc::Array{T,4}
    Crf::Matrix{T}
    first0::_PMFirst{T}
    third0::_PMThirdState{T}
    var_first::Matrix{T}
    var_third::Matrix{T}
    _PMOrder3{T}() where {T<:Number} = new{T}()
end
_pm_var(m::_PMOrder3) = m.even.var2 .+ m.var_first .+ m.var_third

function _PMOrder3(r::_PMRules2{T}, third::Tuple{_PMThird{T},_PMThird{T}}, Q::Matrix{T}) where {T<:Number}
    o = _PMOrder3{T}()
    n, u = size(r.hx, 1), size(r.hu, 2)
    m = n + u
    o.n, o.hx, o.gx = n, r.hx, r.gx
    o.even = _PMOrder2(r, Q)
    o.V = zeros(T, m, m)
    o.V[1:n, 1:n] = o.even.S; o.V[n+1:m, n+1:m] = Q
    o.F = [r.hx r.hu]
    o.H = _pm_square(r.Hx, r.Hu, r.Hw)
    o.H1, o.G1 = o.H[:, :, 1:n], _pm_square(r.Gx, r.Gu, r.Gw)[:, :, 1:n]
    o.Hx, o.Gx = r.Hx, r.Gx
    o.hK, o.gK = _pm_cube(third[1]), _pm_cube(third[2])
    o.hKx, o.gKx = o.hK[:, 1:n, 1:n, 1:n], o.gK[:, 1:n, 1:n, 1:n]
    o.gxss = third[2].xss
    o.mean = (I - r.hx) \ (0.5 .* (_pm_trace(o.H, o.V) .+ r.hss))
    _pm_first!(o, r, [third[1].xss third[1].uss], [third[2].xss third[2].uss])
    _pm_third!(o)
    o
end

"What one equation of the first-degree part is made of: `a v_t + A : c_{t-1}`, with `Cov(A : c, c)` and `Cov(A : c, v)`."
struct _PMLoad{T<:Number}
    a::Matrix{T}
    A::Array{T,3}
    Ac::Array{T,3}
    Av::Matrix{T}
end
_pm_cov(V, x::_PMLoad, y::_PMLoad) = x.a * V * transpose(y.a) .+ x.a * transpose(y.Av) .+ x.Av * transpose(y.a) .+ _pm_pair(x.Ac, y.A)

"The part that is linear in the shocks: states xf, r = xf + the linear part of xr, c."
function _pm_first!(o::_PMOrder3{T}, r::_PMRules2{T}, hl::Matrix{T}, gl::Matrix{T}) where {T}
    n, V, F, hx, gx, mu = o.n, o.V, o.F, o.hx, o.gx, o.mean
    m = size(V, 1)
    on_mean(X) = reshape(reshape(X, :, n) * mu, size(X, 1), m)
    h1 = on_mean(o.H1) .+ 0.5 .* _pm_dot(o.hK, V, (3, 4), (1, 2)) .+ 0.5 .* hl
    g1 = on_mean(o.G1) .+ 0.5 .* _pm_dot(o.gK, V, (3, 4), (1, 2)) .+ 0.5 .* gl
    h1[:, n+1:m] .+= r.hu; g1[:, n+1:m] .+= r.gu
    M = permutedims(_pm_axis(F * V, o.H, 2), (2, 1, 3))                                  # c_t = hx c_{t-1} hx' + M v_t
    VM = _pm_axis(V, M, 3)
    Cxf = _pm_solve(hx, _pm_axis(F, VM, 3))                                              # Cov(c_t, xf_t)
    cv2 = zeros(T, m, n, n)                                                                 # Cov(v_t, c_{t-1})
    cv2[1:n, :, :] = permutedims(Cxf, (3, 1, 2))
    X = _pm_dot(_pm_both(hx, cv2), M, (1,), (3,))
    Ccc = _pm_solve(hx, X .+ permutedims(X, (3, 4, 1, 2)) .+ _pm_dot(VM, M, (3,), (3,)))
    padded(X) = [X zeros(T, size(X, 1), m - n)]
    h = _PMLoad(h1, o.Hx, _pm_dot(o.Hx, Ccc, (2, 3), (1, 2)), padded(_pm_dot(o.Hx, Cxf, (2, 3), (1, 2))))
    g = _PMLoad(g1, o.Gx, _pm_dot(o.Gx, Ccc, (2, 3), (1, 2)), padded(_pm_dot(o.Gx, Cxf, (2, 3), (1, 2))))
    Crf = _pm_solve(hx, h1 * V * transpose(F) .+ h.Av[:, 1:n] * transpose(hx))
    rv = padded(Crf)
    # Cov(a v_t + A : c_{t-1}, c_t)
    with_c(x::_PMLoad) = _pm_dot(x.a, VM, (2,), (3,)) .+ _pm_both(hx, _pm_dot(x.a, cv2, (2,), (1,)) .+ x.Ac) .+ _pm_dot(x.Av, M, (2,), (3,))
    Crc = _pm_solve(hx, _pm_dot(hx * rv, M, (2,), (3,)) .+ with_c(h))
    rh = rv * transpose(h1) .+ _pm_pair(Crc, o.Hx)                                                 # Cov(r_{t-1}, the new terms of r_t)
    rg = rv * transpose(g1) .+ _pm_pair(Crc, o.Gx)
    a = hx * rh
    Crr = _pm_solve(hx, _pm_cov(V, h, h) .+ a .+ transpose(a))
    b = gx * rg
    o.var_first = gx * Crr * transpose(gx) .+ b .+ transpose(b) .+ _pm_cov(V, g, g)
    # Cov(xf_t, y_t), Cov(r_t, y_t), Cov(c_t, y_t) of the linear part of y
    fy = permutedims(gx * Crf * transpose(hx) .+ g1 * V * transpose(F) .+ g.Av[:, 1:n] * transpose(hx))
    ry = hx * (Crr * transpose(gx) .+ rg) .+ transpose(rh) * transpose(gx) .+ _pm_cov(V, h, g)
    cy = _pm_both(hx, _pm_axis(gx, Crc, 1)) .+ _pm_dot(gx * rv, M, (2,), (3,)) .+ with_c(g)
    o.first0 = (fy, ry, cy)
    o.h1, o.g1, o.M, o.Mx, o.Cxf, o.Ccc, o.Crf = h1, g1, M, M[:, :, 1:n], Cxf, Ccc, Crf
    nothing
end
function _pm_first_step(o::_PMOrder3{T}, s::_PMFirst{T})::_PMFirst{T} where {T}
    xf, r, c = s
    n, hx = o.n, o.hx
    (hx * xf, hx * r .+ o.h1[:, 1:n] * xf .+ _pm_pair(o.Hx, c), _pm_both(hx, c) .+ _pm_dot(xf, o.Mx, (1,), (3,)))
end
_pm_first_y(o::_PMOrder3, s::_PMFirst) = o.gx * s[2] .+ o.g1[:, 1:o.n] * s[1] .+ _pm_pair(o.Gx, s[3])

# the part of third degree: states xr, p = xf xs, t = xf xf xf, all without their linear parts.  Terms: X1 : (v, xs) + 1/6 K : (v, v, v)
"`Cov(terms, xf_t xf_t xf_t)`"
function _pm_with_t(o::_PMOrder3{T}, X1::Array{T,3}, K::Array{T,4}) where {T}
    FV = o.F * o.V
    a = _pm_dot(_pm_axis(FV, X1, 2), _pm_both(o.hx, o.even.C), (3,), (1,))               # (., a, b, c), symmetric in b, c
    for k in 2:4; K = _pm_axis(FV, K, k); end
    a .+ permutedims(a, (1, 3, 2, 4)) .+ permutedims(a, (1, 3, 4, 2)) .+ K
end
"`Cov(terms, xf_t xs_t)`"
function _pm_with_p(o::_PMOrder3{T}, X1::Array{T,3}, K::Array{T,4}) where {T}
    n, hx, V, C, Vs = o.n, o.hx, o.V, o.even.C, o.even.Vs
    FV = o.F * V
    out = _pm_axis(hx * Vs .+ 0.5 .* _pm_pair(o.Hx, C), _pm_axis(FV, X1, 2), 3)
    Y = _pm_dot(X1[:, 1:n, :], o.Ccc, (2, 3), (1, 4))                                    # (., l, c): X[b,k] Ccc[b,l,c,k]
    out = out .+ _pm_both(hx, permutedims(Y, (1, 3, 2)))
    # V_ab H_j,bg C_k,dg F_ad: X1[., a, k] (V H_j)[a, g] (C_k hx')[g, a']
    Z = _pm_dot(X1, _pm_axis(hx, C, 3), (3,), (1,))                                      # (., alpha, g, a')
    out = out .+ _pm_dot(Z, _pm_axis(V, o.H1, 2), (2, 3), (2, 3))
    k = _pm_axis(FV, K, 2)
    out = out .+ 0.5 .* _pm_dot(k, _pm_both(V, o.H), (3, 4), (2, 3))
    out .+ 0.5 .* _pm_axis(hx, _pm_dot(k[:, :, 1:n, 1:n], C, (3, 4), (2, 3)), 3)
end
"`Cov(terms, terms)`"
function _pm_between(o::_PMOrder3{T}, X1::Array{T,3}, K::Array{T,4}, Y1::Array{T,3}, L::Array{T,4}) where {T}
    n, V, C = o.n, o.V, o.even.C
    out = _pm_pair(_pm_axis(o.even.Vs, _pm_axis(V, X1, 2), 3), Y1)
    Z = _pm_dot(X1[:, 1:n, :], o.Ccc, (2, 3), (1, 4))                                    # (., j, b)
    out .+= _pm_pair(permutedims(Z, (1, 3, 2)), Y1[:, 1:n, :])
    mixed(X, W) = _pm_pair(_pm_axis(V, X, 2), 0.5 .* _pm_dot(W[:, :, 1:n, 1:n], C, (3, 4), (2, 3)))
    out .+= mixed(X1, L) .+ transpose(mixed(Y1, K))
    for k in 2:4; K = _pm_axis(V, K, k); end
    out .+ _pm_pair(K, L) ./ 6
end
function _pm_third!(o::_PMOrder3)
    hx, gx = o.hx, o.gx
    E4 = _pm_solve(hx, _pm_with_t(o, o.H1, o.hK))
    B = 0.5 .* _pm_axis(hx, _pm_dot(_pm_axis(hx, E4, 1), o.Hx, (3, 4), (2, 3)), 2)
    E3 = _pm_solve(hx, B .+ _pm_with_p(o, o.H1, o.hK))
    rh = _pm_pair(E3, o.Hx) .+ _pm_pair(E4, o.hKx) ./ 6                                  # Cov(xr_{t-1}, the new terms)
    rg = _pm_pair(E3, o.Gx) .+ _pm_pair(E4, o.gKx) ./ 6
    a = hx * rh
    E = _pm_solve(hx, _pm_between(o, o.H1, o.hK, o.H1, o.hK) .+ a .+ transpose(a))
    b = gx * rg
    o.var_third = gx * E * transpose(gx) .+ b .+ transpose(b) .+ _pm_between(o, o.G1, o.gK, o.G1, o.gK)
    gE4 = _pm_axis(gx, E4, 1)
    t = gE4
    for k in 2:4; t = _pm_axis(hx, t, k); end
    o.third0 = (hx * (E * transpose(gx) .+ rg) .+ transpose(rh) * transpose(gx) .+ _pm_between(o, o.H1, o.hK, o.G1, o.gK),
                _pm_both(hx, _pm_axis(gx, E3, 1)) .+ 0.5 .* _pm_axis(hx, _pm_dot(gE4, o.Hx, (3, 4), (2, 3)), 2) .+ _pm_with_p(o, o.G1, o.gK),
                t .+ _pm_with_t(o, o.G1, o.gK))
    nothing
end
function _pm_third_step(o::_PMOrder3{T}, s::_PMThirdState{T})::_PMThirdState{T} where {T}
    r, q, t = s
    hx = o.hx
    t1 = _pm_axis(hx, t, 2)
    (hx * r .+ _pm_pair(o.Hx, q) .+ _pm_pair(o.hKx, t) ./ 6, _pm_both(hx, q) .+ 0.5 .* _pm_dot(t1, o.Hx, (3, 4), (2, 3)), _pm_both(hx, t1))
end
_pm_third_y(o::_PMOrder3, s::_PMThirdState) = o.gx * s[1] .+ _pm_pair(o.Gx, s[2]) .+ _pm_pair(o.gKx, s[3]) ./ 6

"`Cov(y_t, y_{t-k})` of the odd part, k = 1..K."
function _pm_odd_autocovariances(o::_PMOrder3, K::Int)
    a, b, out = o.first0, o.third0, typeof(o.hx)[]
    for k in 1:K
        push!(out, _pm_first_y(o, a) .+ _pm_third_y(o, b))
        k < K && ((a, b) = (_pm_first_step(o, a), _pm_third_step(o, b)))
    end
    out
end

"The means of kron(e, e) in the third-order terms: `1/2 ghxuu (I, Sigma)` of the states and of the variables, through which the term that Dynare leaves out acts."
function _pm_xuu_loads(o::_PMOrder3)
    n, m = o.n, size(o.V, 1)
    f(K) = 0.5 .* _pm_dot(K[:, 1:n, n+1:m, n+1:m], o.even.Q, (3, 4), (1, 2))
    f(o.hK), f(o.gK)
end
"""
What Dynare 7.2 leaves out of `Var_yi` at order 3 (`pruned-order3-autocovariances`): in pruned_state_space_system.m the products `xf(-1) u u` of the periods after `t` are
taken as uncorrelated with the shocks of `t`, although `xf` contains them.
"""
function _pm_omitted(o::_PMOrder3{T}, nlags::Int) where {T}
    n, hx, gx, S, Q = o.n, o.hx, o.gx, o.even.S, o.even.Q
    m, p = size(o.V, 1), size(gx, 1)
    gxf = reshape(reshape(o.G1[:, 1:n, :], :, n) * o.mean, p, n) .+ 0.5 .* _pm_dot(o.gKx, S, (3, 4), (1, 2)) .+ 0.5 .* o.gxss
    J = o.first0[1] .- hx * transpose(gx * o.Crf .+ gxf * S .+ _pm_dot(o.Gx, o.Cxf, (2, 3), (1, 2)))      # Cov(xf_t, the terms of y_t with shocks of t)
    hq, gq = _pm_xuu_loads(o)
    hu = o.F[:, n+1:m]
    QQ, m0 = hu * Q * transpose(hu), 0.5 .* _pm_trace(o.H[:, n+1:m, n+1:m], Q)
    HQ = _pm_dot(hu * Q, o.H[:, 1:n, n+1:m], (2,), (3,))
    outer(A, B) = reshape(vec(A) * transpose(vec(B)), size(A)..., size(B)...)
    out, state = Matrix{T}[], (zeros(T, n, p), zeros(T, p, n, n), zeros(T, p, n, n, n))::_PMThirdState{T}
    for i in 1:nlags
        push!(out, _pm_third_y(o, state) .+ gq * J)
        i == nlags && break
        r, q, t = _pm_third_step(o, state)
        hJ = hx * J
        a = outer(Matrix(transpose(hJ)), QQ)                                                       # xf u u in xf, xf xs and xf xf xf of the next period
        q1 = reshape(vec(transpose(hJ)) * transpose(m0), p, n, n)
        state = (r .+ hq * J, q .+ q1 .+ _pm_dot(J, HQ, (1,), (3,)), t .+ a .+ permutedims(a, (1, 3, 2, 4)) .+ permutedims(a, (1, 3, 4, 2)))
        J = hJ
    end
    out
end
"`Cov(y_t, y_{t-i})`, i = 1..nlags; with `complete=false` Dynare's (`_pm_omitted`)."
function _pm_autocovariances(o::_PMOrder3, nlags::Int; complete::Bool=true)
    nlags == 0 && return typeof(o.hx)[]
    out = _pm_autocovariances(o.even, nlags; first=false) .+ _pm_odd_autocovariances(o, nlags)
    complete ? out : out .- _pm_omitted(o, nlags)
end

"The covariances of `y_t` with `w_i e_{t-k}` for each variable `i`, k = 0..K-1: (K, y)."
function _pm_shock_responses(o::_PMOrder3{Float64}, w::Matrix{Float64}, K::Int)
    n, m = o.n, size(o.V, 1)
    Qw = o.even.Q * w'
    s = (o.F[:, n+1:m] * Qw, o.h1[:, n+1:m] * Qw, _pm_dot(Qw, o.M[:, :, n+1:m], (1,), (3,)))::_PMFirst{Float64}
    out = zeros(K, size(w, 1))
    out[1, :] = diag(o.g1[:, n+1:m] * Qw)
    for k in 2:K
        out[k, :] = diag(_pm_first_y(o, s))
        k < K && (s = _pm_first_step(o, s))
    end
    out
end

"As `_pm_without_unit_roots` for the third-order arrays; `c`: how the variables load on the states' unit roots."
function _pm_third_without_unit_roots(third::Tuple{_PMThird,_PMThird}, s::_PMSplit, c::Matrix{Float64})
    fields(g) = (g.xxx, g.xxu, g.xuu, g.uuu, g.xss, g.uss)
    tol = 1e-8 * max(1.0, maximum(maximum(_pm_big, fields(g)) for g in third))
    Ut = Matrix(s.U')
    for g in third, (X, axes_) in ((g.xxx, 2:4), (g.xxu, 2:3), (g.xuu, 2:2)), k in axes_
        _pm_big(_pm_axis(Ut, X, k)) > tol && throw(MomentsNotDefined("a variable with a unit root enters the third-order terms, so that the variance of the changes grows with time"))
    end
    any(_pm_big(g.xss * s.U) > tol for g in third) &&
        throw(MomentsNotDefined("a variable with a unit root enters the third-order terms, so that the variance of the changes grows with time"))
    h, P = third[1], s.P
    (any(_pm_big(_pm_axis(c, X, 1)) > tol for X in (h.xxx, h.xxu, h.xuu, h.uuu)) || _pm_big(c * h.xss) > tol || _pm_big(c * h.uss) > tol) &&
        throw(MomentsNotDefined("the unit root moves with terms of third order: not available at order 3"))
    f(X) = _pm_axis(P, X, 1)
    (_PMThird(f(h.xxx), f(h.xxu), f(h.xuu), f(h.uuu), P * h.xss, P * h.uss), third[2])
end

"`_increments` of the pruned solution at order 3 (`K` steps; the products of three states are carried along). `u`: the shocks of the random walks in `y`."
struct _PMPruned3
    all::_PMOrder3{Float64}
    u::Matrix{Float64}
end
function _PMPruned3(R::Rules, dr, Q::Matrix{Float64}, obs, names)
    r, third = _PMRules2(R, obs), _pm_third_rules(R, dr, obs)
    s = _PMSplit(r.hx)
    u = zeros(0, size(Q, 1))
    if s.k > 0
        c = _pm_loading(s, r.gx, names) * s.L
        u = c * r.hu
        third = _pm_third_without_unit_roots(third, s, c)
        r = _pm_without_unit_roots(r, s, names)
    end
    _PMPruned3(_PMOrder3(r, third, Q), u)
end
_unit_root(m::_PMPruned3) = size(m.u, 1) == 0 ? falses(size(m.all.gx, 1)) : vec(any(!iszero, m.u; dims=2))
function _increments(m::_PMPruned3, K::Int)
    o = m.all
    g = _pm_second_order_autocovariances(o.even, K)
    for (k, v) in enumerate(_pm_odd_autocovariances(o, K)); g[k, :] .+= diag(v); end
    D = 2 .* (diag(_pm_var(o))' .- g)
    if size(m.u, 1) > 0
        s2 = vec(sum((m.u * o.even.Q) .* m.u; dims=2))
        f = _pm_shock_responses(o, m.u, K + 1)                                           # y_t holds the random walk of t - 1
        D = D .+ (1:K) .* s2' .+ 2 .* (cumsum(f[2:end, :]; dims=1) .- f[1:1, :])
    end
    D
end

"Order 3 of `_pm_moments`: compiled when used."
function _pm_moments3(R::Rules, dr, r::_PMRules2, Q::Matrix{Float64}, ivar, nlags::Int, replicate::Bool)
    m = _PMOrder3(r, _pm_third_rules(R, dr, ivar), Q)
    complete = true
    if nlags > 0
        hq, gq = _pm_xuu_loads(m)
        reached = any(!iszero, gq) || nlags > 1 && any(!iszero, hq)
        complete = !(reached && dynare_bug("pruned-order3-autocovariances", replicate))
    end
    _pm_var(m), _pm_autocovariances(m, nlags; complete=complete), m.even.S
end

# ------------------------------------------------------------------------------------------------ parameter derivatives
"The step of `_pm_derivatives` along the imaginary axis (its square is far below the last digit of everything)."
const _PM_STEP = 1e-40
"States from which on `pruned_system` takes `_pm_derivatives` at order 2 and at order 3: below, the stacked system is as fast."
const _PM_FROM_STATES = [6, 4]
"`(E_y without the steady state, Var_y, Var_yi, what Dynare leaves out of Var_yi)` for rules `g` with the states in the rows `s` and the variables wanted in the rows `v`."
function _pm_all_moments(g::Dict{String,Matrix{T}}, S::Matrix{T}, s::Vector{Int}, v::Vector{Int}, order::Int, nlags::Int) where {T<:Number}
    n, u = length(s), size(S, 1)
    r = _PMRules2(g["ghx"][s, :], g["ghu"][s, :], _pm_sym(_pm_tensor(g["ghxx"], s, (n, n))), _pm_tensor(g["ghxu"], s, (n, u)), _pm_sym(_pm_tensor(g["ghuu"], s, (u, u))),
                  g["ghx"][v, :], g["ghu"][v, :], _pm_sym(_pm_tensor(g["ghxx"], v, (n, n))), _pm_tensor(g["ghxu"], v, (n, u)), _pm_sym(_pm_tensor(g["ghuu"], v, (u, u))),
                  vec(g["ghs2"])[s], vec(g["ghs2"])[v])
    if order == 2
        m = _PMOrder2(r, S)
        V, Vi, left, Sx = _pm_var(m), _pm_autocovariances(m, nlags), Matrix{T}[], m.S
    else
        o = _PMOrder3(r, (_PMThird(g, s, n, u), _PMThird(g, v, n, u)), S)
        V, Vi, left, Sx = _pm_var(o), _pm_autocovariances(o, nlags), nlags > 0 ? _pm_omitted(o, nlags) : Matrix{T}[], o.even.S
    end
    Exs = (I - r.hx) \ (0.5 .* (_pm_trace(r.Hx, Sx) .+ _pm_trace(r.Hw, S) .+ r.hss))
    r.gx * Exs .+ 0.5 .* (_pm_trace(r.Gx, Sx) .+ _pm_trace(r.Gw, S) .+ r.gss), V, Vi, left
end
"""
What `pruned_system` returns at orders 2 and 3 with `derivs` (without the state space): `:E_y`, `:Var_y`, `:Var_yi` and their parameter derivatives; nothing with a unit root. Everything
above is a polynomial or the limit of one, so a parameter's direction put on the imaginary axis comes out as the derivative, without the error of a difference. The stacked state space
(2,052 states at order 3 for 12 states of the model) is not solved.
"""
function _pm_derivatives(dr, Sigma::Matrix{Float64}, indx, indy, order::Int, nlags::Int, o, derivs)
    s, v = collect(Int, indx), collect(Int, indy)
    names = order == 3 ? ["ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"] : ["ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2"]
    n = size(dr["ghx"], 1)
    val = Dict{String,Matrix{Float64}}(k => reshape(Matrix{Float64}(reshape(Float64.(dr[k]), n, :)), n, :) for k in names)
    _pm_has_unit_roots(val["ghx"][s, :], Float64(o[:qz_criterium])) && return nothing
    np = size(derivs[:dghx], 3)
    der = Dict{String,Array{Float64,3}}(k => reshape(Array{Float64}(derivs[Symbol("d", k)]), n, :, np) for k in names)
    E, V, Vi, left = _pm_all_moments(val, Sigma, s, v, order, nlags)
    V[abs.(V) .< 1e-12] .= 0.0
    y = length(v)
    dE, dV, dVi, dleft = zeros(y, np), zeros(y, y, np), [zeros(y, y, np) for _ in Vi], [zeros(y, y, np) for _ in left]
    im_(x) = imag.(x) ./ _PM_STEP
    for j in 1:np
        g = Dict{String,Matrix{ComplexF64}}(k => complex.(val[k], _PM_STEP .* view(der[k], :, :, j)) for k in names)
        e, w, wi, wl = _pm_all_moments(g, complex.(Sigma, _PM_STEP .* view(derivs[:dSigma_e], :, :, j)), s, v, order, nlags)
        dE[:, j] = im_(e) .+ view(derivs[:dYssfull], v, j)
        dV[:, :, j] = im_(w)
        for i in eachindex(wi); dVi[i][:, :, j] = im_(wi[i]); end
        for i in eachindex(wl); dleft[i][:, :, j] = im_(wl[i]); end
    end
    dV[abs.(dV) .< 1e-12] .= 0.0
    any(X -> any(!iszero, X), left) || any(X -> any(!iszero, X), dleft) ? dynare_bug("pruned-order3-autocovariances", false) : nothing
    Dict{Symbol,Any}(:E_y => Vector{Float64}(dr["ys"])[dr["order_var"]][v] .+ E, :Var_y => V, :Var_yi => Vi, :stationary_vars => collect(1:y), :dE_y => dE, :dVar_y => dV, :dVar_yi => dVi)
end

# ------------------------------------------------------------------------------------------------ finite samples
"How many pairs of observed periods lie `k` periods apart: `observed` (periods, series) -> (periods - 1, series)."
function pair_counts(observed::AbstractMatrix{Bool})
    T, p = size(observed)
    out = zeros(max(T - 1, 0), p)
    for i in 1:p, t in 1:T
        observed[t, i] || continue
        for s in t+1:T
            @inbounds out[s-t, i] += observed[s, i]
        end
    end
    out
end
"""
The expected variance around the sample mean (divisor `n`): `counts` of `pair_counts`, `n` observations of each series, `noise` the variances of measurement errors that are
independent over time.
"""
expected_sample_variance(model, counts::Matrix{Float64}, n::AbstractVector, noise::AbstractVector) =
    vec(sum(counts .* _increments(model, size(counts, 1)); dims=1)) ./ n .^ 2 .+ noise .* (1 .- 1 ./ n)
