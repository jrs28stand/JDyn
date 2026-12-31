# Decision rules of order 3 and higher as polynomials, in Julia. Dynare evaluates them with its Fortran MEX files k_order_simul, k_order_mean,
# local_state_space_iteration_k and local_state_space_iteration_3, which JDyn compiles into libjdyn_mex for its Octave mode only: the default mode uses
# this file and needs no compiled code. Every product of the arguments is formed once, and a block of columns goes through one matrix product.

"The products `y_a y_b ...`, a <= b <= ..., of orders 1 to K of N arguments, in the order of the k-order library's folded tensors."
struct _Monomials
    N::Int
    K::Int
    first::Vector{Int}                # where the products of each order begin
    tail::Vector{Vector{Int}}         # tail[d][a]: how many products of order d come before the first one with all indices >= a
    len::Int
end
function _Monomials(N::Int, K::Int)
    first, tail, at = Int[], Vector{Int}[], 1
    for d in 1:K
        t = [binomial(N + d - 1, d) - binomial(N - a + d, d) for a in 1:N+1]
        push!(first, at); push!(tail, t); at += binomial(N + d - 1, d)
    end
    _Monomials(N, K, first, tail, at - 1)
end

"How often each product stands in the unfolded sum: d!/(product of the factorials of the repetitions)."
function _multiplicities(s::_Monomials)
    out = ones(s.len)
    c = s.N
    run = [(a, 1) for a in 1:s.N]                      # the smallest index of the product and how often it is repeated
    mult = ones(s.N)
    for d in 2:s.K
        nrun, nmult = Tuple{Int,Int}[], Float64[]
        for a in 1:s.N, k in s.tail[d-1][a]+1:length(run)
            b, r = run[k]
            q = b == a ? r + 1 : 1
            push!(nrun, (a, q)); push!(nmult, mult[k] * d / q); out[c += 1] = nmult[end]
        end
        run, mult = nrun, nmult
    end
    out
end

"Fills `z` with the products of the vector `y`."
function _monomials!(z::AbstractVector{Float64}, s::_Monomials, y::AbstractVector{Float64})
    @inbounds begin
        for a in 1:s.N; z[a] = y[a]; end
        c = s.N
        for d in 2:s.K
            lo, hi = s.first[d-1], s.first[d] - 1
            for a in 1:s.N
                x = y[a]; f = lo + s.tail[d-1][a]
                @simd ivdep for k in f:hi; z[c+k-f+1] = x * z[k]; end
                c += hi - f + 1
            end
        end
    end
    z
end

"A rule `g_0 + g_1 y + g_2 y^2 + ...` in (states, shocks), from the folded tensors `g_0 ... g_K` (which hold the 1/d!), for the given rows."
struct PolynomialRule
    s::_Monomials
    c::Vector{Float64}
    G::Matrix{Float64}
end
function PolynomialRule(g, order::Int, N::Int; rows=nothing)
    pick(M) = rows === nothing ? Matrix{Float64}(M) : Matrix{Float64}(M)[rows, :]
    s = _Monomials(N, order)
    G = reduce(hcat, [pick(g["g_$d"]) for d in 1:order])
    size(G, 2) == s.len || throw(DimensionMismatch("the folded tensors g_1 ... g_$order have $(size(G, 2)) columns, not $(s.len)"))
    PolynomialRule(s, vec(pick(g["g_0"])), G .* _multiplicities(s)')
end

"`(T + 1 columns)`: the start and the simulated deviations plus `ysteady`, rows in decision-rule order; Dynare's `k_order_simul` without pruning."
function _polynomial_simulate(g, order::Int, nstatic::Int, nys::Int, y0::Vector{Float64}, shocks::Matrix{Float64}, ysteady::Vector{Float64})
    nu, T, n = size(shocks, 1), size(shocks, 2), length(ysteady)
    p = PolynomialRule(g, order, nys + nu)
    out = Matrix{Float64}(undef, n, T + 1)
    out[:, 1] = y0
    y, z, h = zeros(nys + nu), zeros(p.s.len), zeros(n)
    @inbounds for i in 1:nys; y[i] = y0[nstatic+i] - ysteady[nstatic+i]; end
    @inbounds for t in 1:T
        for j in 1:nu; y[nys+j] = shocks[j, t]; end
        mul!(h, p.G, _monomials!(z, p.s, y))
        for i in 1:n; h[i] += p.c[i]; out[i, t+1] = h[i] + ysteady[i]; end
        for i in 1:nys; y[i] = h[nstatic+i]; end
    end
    out
end

"""
The same with pruning. The states are the sum of components of order 1 to K, the shocks and the scale of the shocks are of order 1, and component q of the result
collects the terms of order q: every argument is a polynomial in the order, cut off at K. `g_l`: the full tensors in (states, shocks, scale), the last index fastest.
"""
function _polynomial_simulate_pruned(g, order::Int, nstatic::Int, nys::Int, y0::Vector{Float64}, shocks::Matrix{Float64}, ysteady::Vector{Float64})
    nu, T, n, K = size(shocks, 1), size(shocks, 2), length(ysteady), order
    N = nys + nu + 1
    s = _Monomials(N, K)
    G = zeros(n, s.len)
    for d in 1:K                                       # full to folded: the columns of all orderings of a product added up
        M = Matrix{Float64}(g["g_$d"])
        size(M, 2) == N^d || throw(DimensionMismatch("pruning.g_$d has $(size(M, 2)) columns, not $(N^d)"))
        at = Dict{Vector{Int},Int}(); c = s.first[d] - 1
        rec(v, a) = length(v) == d ? (at[copy(v)] = (c += 1)) : for b in a:N; push!(v, b); rec(v, b); pop!(v); end
        rec(Int[], 1)
        for k in 1:N^d
            G[:, at[sort!(digits(k - 1; base=N, pad=d) .+ 1)]] .+= view(M, :, k)
        end
    end
    y = zeros(K, N)                                    # y[q, i]: component q of argument i
    y[1, N] = 1.0
    z = [zeros(s.len) for _ in 1:K]                    # z[q]: the terms of order q of the products
    out = Matrix{Float64}(undef, n, T + 1)
    out[:, 1] = y0
    for i in 1:nys; y[1, i] = y0[nstatic+i] - ysteady[nstatic+i]; end
    h = zeros(n, K)
    @inbounds for t in 1:T
        for j in 1:nu; y[1, nys+j] = shocks[j, t]; end
        for q in 1:K, a in 1:N; z[q][a] = y[q, a]; end
        c = N
        for d in 2:K
            lo, hi = s.first[d-1], s.first[d] - 1
            for a in 1:N
                f = lo + s.tail[d-1][a]
                for q in 1:K, k in f:hi
                    x = 0.0
                    for r in 1:q-1; x += y[r, a] * z[q-r][k]; end
                    z[q][c+k-f+1] = x
                end
                c += hi - f + 1
            end
        end
        for i in 1:n; out[i, t+1] = ysteady[i]; end
        for q in 1:K
            hq = view(h, :, q); mul!(hq, G, z[q])
            for i in 1:n; out[i, t+1] += hq[i]; end
        end
        for q in 1:K, i in 1:nys; y[q, i] = h[nstatic+i, q]; end
    end
    out
end

"The arguments of `k_order_simul` (`g` as Dynare's `dr`, or `dr.pruning`): Dynare's compiled routine in Octave mode, else the functions above."
function _k_order_simul(order::Int, nstatic::Int, npred::Int, nboth::Int, nfwrd::Int, nexog::Int, y0::Vector{Float64}, shocks::Matrix{Float64}, ysteady::Vector{Float64}, g, pruning::Bool)
    if octave_exact()
        return mex_call("k_order_simul", 1, Float64(order), Float64(nstatic), Float64(npred), Float64(nboth), Float64(nfwrd), Float64(nexog), y0, shocks, ysteady,
                        pruning ? Dict{String,Any}("pruning" => g) : g, pruning)[1]::Matrix{Float64}
    end
    size(shocks, 1) == nexog && length(y0) == length(ysteady) == nstatic + npred + nboth + nfwrd ||
        throw(DimensionMismatch("k_order_simul: the start, the shocks or the steady state do not have the size of the decision rule"))
    (pruning ? _polynomial_simulate_pruned : _polynomial_simulate)(g, order, nstatic, npred + nboth, y0, shocks, ysteady)
end

# ---- one step for many particles at order 3 (local_state_space_iteration_3)
"The coefficients of all products of states and shocks up to order 3, and with pruning those of the second- and third-order components, side by side."
function _order3_coefficients(rf)
    n, q = size(rf.ghx, 2), size(rf.ghu, 2)
    hcat(rf.ghx, rf.ghu, 0.5 .* _fold2(rf.ghxx, n), 0.5 .* _fold2(rf.ghuu, q), rf.ghxu, _fold3(rf.ghxxx, n) ./ 6, _fold3(rf.ghuuu, q) ./ 6,
         0.5 .* _foldfirst(rf.ghxxu, n, q), 0.5 .* _foldlast(rf.ghxuu, n, q), 0.5 .* rf.ghxss, 0.5 .* rf.ghuss)
end
const _ORDER3_BLOCK = 256             # columns in one matrix product: their products fit the processor's cache

function _order3_step!(out::Matrix{Float64}, G::Matrix{Float64}, rf, Y::Matrix{Float64}, E::AbstractMatrix{Float64})
    n, q, N = size(rf.ghx, 2), size(rf.ghu, 2), size(Y, 2)
    nxx, nuu, nxxx, nuuu = n * (n + 1) ÷ 2, q * (q + 1) ÷ 2, n * (n + 1) * (n + 2) ÷ 6, q * (q + 1) * (q + 2) ÷ 6
    e = cumsum([0, n, q, nxx, nuu, n * q, nxxx, nuuu, nxx * q, n * nuu, n, q])
    c = vec(rf.steadystate) .+ 0.5 .* vec(rf.ghs2)
    Z = Matrix{Float64}(undef, e[end], min(N, _ORDER3_BLOCK))
    for lo in 1:_ORDER3_BLOCK:N
        r = lo:min(N, lo + _ORDER3_BLOCK - 1)
        y, u, z = view(Y, :, r), view(E, :, r), view(Z, :, 1:length(r))
        b(k) = view(z, e[k]+1:e[k+1], :)
        b(1) .= y; b(2) .= u; _colsym2!(b(3), y); _colsym2!(b(4), u); _colkron!(b(5), y, u); _colsym3!(b(6), y); _colsym3!(b(7), u)
        _colkron!(b(8), b(3), u); _colkron!(b(9), y, b(4)); b(10) .= y; b(11) .= u
        o = view(out, :, r)
        mul!(o, G, z); o .+= c
    end
    out
end

"With pruning: `Y` holds the three components one below the other, `pr` receives the new ones (each plus the steady state), `out` their sum."
function _order3_step_pruned!(out::Matrix{Float64}, pr::Matrix{Float64}, G::Matrix{Float64}, rf, Y::Matrix{Float64}, E::AbstractMatrix{Float64})
    n, q, N, m = size(rf.ghx, 2), size(rf.ghu, 2), size(Y, 2), size(rf.ghx, 1)
    nxx, nuu, nxxx, nuuu = n * (n + 1) ÷ 2, q * (q + 1) ÷ 2, n * (n + 1) * (n + 2) ÷ 6, q * (q + 1) * (q + 2) ÷ 6
    e = cumsum([0, n, q, nxx, nuu, n * q, nxxx, nuuu, nxx * q, n * nuu, n, q])
    G1, G2, G3 = view(G, :, 1:e[3]), view(G, :, e[3]+1:e[6]), view(G, :, e[6]+1:e[end])
    ss = vec(rf.steadystate)
    B = min(N, _ORDER3_BLOCK)
    Z, K12, K2u, O = Matrix{Float64}(undef, e[end], B), Matrix{Float64}(undef, n * n, B), Matrix{Float64}(undef, n * q, B), Matrix{Float64}(undef, m, B)
    for lo in 1:_ORDER3_BLOCK:N
        r = lo:min(N, lo + _ORDER3_BLOCK - 1); w = 1:length(r)
        y1, y2, y3, u, z = view(Y, 1:n, r), view(Y, n+1:2n, r), view(Y, 2n+1:3n, r), view(E, :, r), view(Z, :, w)
        b(k) = view(z, e[k]+1:e[k+1], :)
        b(1) .= y1; b(2) .= u; _colsym2!(b(3), y1); _colsym2!(b(4), u); _colkron!(b(5), y1, u); _colsym3!(b(6), y1); _colsym3!(b(7), u)
        _colkron!(b(8), b(3), u); _colkron!(b(9), y1, b(4)); b(10) .= y1; b(11) .= u
        o, t = view(O, :, w), view(out, :, r)
        mul!(o, G1, view(z, 1:e[3], :)); t .= o .+ ss
        view(pr, 1:m, r) .= o .+ ss
        mul!(o, G2, view(z, e[3]+1:e[6], :)); mul!(o, rf.ghx, y2, 1.0, 1.0); o .+= 0.5 .* vec(rf.ghs2); t .+= o
        view(pr, m+1:2m, r) .= o .+ ss
        mul!(o, G3, view(z, e[6]+1:e[end], :)); mul!(o, rf.ghx, y3, 1.0, 1.0)
        mul!(o, rf.ghxx, _colkron!(view(K12, :, w), y1, y2), 1.0, 1.0); mul!(o, rf.ghxu, _colkron!(view(K2u, :, w), y2, u), 1.0, 1.0); t .+= o
        view(pr, 2m+1:3m, r) .= o .+ ss
    end
    out
end
