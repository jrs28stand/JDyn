# The pruned state space of orders 1 to 3 with its parameter derivatives: matlab/+pruned_SS/{pruned_state_space_system, prodmom, prodmom_deriv,
# bivmom, allVL1, commutation}.m of Dynare 7.2 (Copyright (C) 2020-2025 Dynare Team, GPL-3.0-or-later; Willi Mutschler, Raymond Kan), a Julia port
# of pydyn's pruned_octave.py.
#
# The values are computed statement for statement as in the m-file, in Octave mode with Octave's operators.  The derivatives come from the same
# statements by forward differentiation (every quantity carries its derivatives along: `_DM`) instead of Dynare's written-out product rules: the
# same formulas, summed in another order (equal to rounding).  In Octave mode, orders 1 and 2, `_pruned_derivatives_octave!` follows the m-file's
# product rules instead, for the last bits.  moments.jl and moments_order3.jl have another version of the values for stoch_simul.

_pmt(a, b) = octave_exact() ? omtimes(a, b) : a * b
_pmtt(a, b) = octave_exact() ? omtimes(a, b; tb=true) : a * b'

"A matrix `v` with its derivatives `d` (parameters on the last axis; empty: constant)."
struct _DM
    v::Matrix{Float64}
    d::Array{Float64,3}
end
const _DM0 = zeros(0, 0, 0)
_DM(v::AbstractMatrix) = _DM(Matrix{Float64}(v), _DM0)
_dmc(a::_DM) = size(a.d, 3) == 0                                        # constant
_dadd(a::_DM, b::_DM, s::Float64=1.0) = _dmc(a) ? (_dmc(b) ? _DM0 : s == 1.0 ? b.d : s .* b.d) : _dmc(b) ? a.d : s == 1.0 ? a.d .+ b.d : a.d .+ s .* b.d
Base.:+(a::_DM, b::_DM) = _DM(a.v + b.v, _dadd(a, b))
Base.:-(a::_DM, b::_DM) = _DM(a.v - b.v, _dadd(a, b, -1.0))
Base.:*(c::Float64, a::_DM) = _DM(c .* a.v, _dmc(a) ? _DM0 : c .* a.d)
"`dA_j * B` for every page."
function _d_left(da::Array{Float64,3}, b::AbstractMatrix{Float64})
    o = zeros(size(da, 1), size(b, 2), size(da, 3))
    (isempty(o) || isempty(b)) && return o
    for j in axes(da, 3)
        mul!(view(o, :, :, j), view(da, :, :, j), b)
    end
    o
end
"`A * dB_j` for every page (one product)."
function _d_right(a::AbstractMatrix{Float64}, db::Array{Float64,3})
    size(a, 1) == 0 && return zeros(0, size(db, 2), size(db, 3))
    reshape(a * reshape(db, size(db, 1), :), size(a, 1), size(db, 2), size(db, 3))
end
_dT(d::Array{Float64,3}) = permutedims(d, (2, 1, 3))
function Base.:*(a::_DM, b::_DM)
    d = _DM0
    _dmc(a) || (d = _d_left(a.d, b.v))
    _dmc(b) || (e = _d_right(a.v, b.d); d = _dmc(a) ? e : d .+= e)
    _DM(_pmt(a.v, b.v), d)
end
"`a * b'`"
function _dmt(a::_DM, b::_DM)
    d = _DM0
    _dmc(a) || (d = _d_left(a.d, Matrix(b.v')))
    _dmc(b) || (e = _d_right(a.v, _dT(b.d)); d = _dmc(a) ? e : d .+= e)
    _DM(_pmtt(a.v, b.v), d)
end
_dt(a::_DM) = _DM(Matrix(a.v'), _dmc(a) ? _DM0 : _dT(a.d))
_drs(a::_DM, r::Int, c::Int) = _DM(reshape(a.v, r, c), _dmc(a) ? _DM0 : reshape(a.d, r, c, size(a.d, 3)))
_dvec(a::_DM) = _drs(a, length(a.v), 1)
_dix(a::_DM, i, j) = _DM(a.v[i, j], _dmc(a) ? _DM0 : a.d[i, j, :])
_drows(a::_DM, i) = _dix(a, i, :)
_dcols(a::_DM, j) = _dix(a, :, j)
function _dkron(a::_DM, b::_DM)
    v = kron(a.v, b.v)
    np = max(size(a.d, 3), size(b.d, 3))
    np == 0 && return _DM(v)
    d = zeros(size(v, 1), size(v, 2), np)
    for j in 1:np
        dj = view(d, :, :, j)
        _dmc(a) || _addkron!(dj, view(a.d, :, :, j), b.v)
        _dmc(b) || _addkron!(dj, a.v, view(b.d, :, :, j))
    end
    _DM(v, d)
end
function _addkron!(o, a, b)
    p, q = size(b)
    @inbounds for ja in axes(a, 2), jb in 1:q, ia in axes(a, 1)
        x = a[ia, ja]
        iszero(x) && continue
        @simd for ib in 1:p
            o[(ia-1)*p+ib, (ja-1)*q+jb] += x * b[ib, jb]
        end
    end
    o
end
"`zeros(r, c)` filled block by block (derivatives too when `np > 0`)."
_dblocks(r, c, np) = _DM(zeros(r, c), np == 0 ? _DM0 : zeros(r, c, np))
function _dput!(o::_DM, i, j, x::_DM)
    o.v[i, j] = x.v
    _dmc(x) || (o.d[i, j, :] = x.d)
    o
end
function _dstack(np, parts::_DM...)
    v = reduce(vcat, [p.v for p in parts])
    np == 0 && return _DM(v)
    _DM(v, cat((_dmc(p) ? zeros(size(p.v, 1), size(p.v, 2), np) : p.d for p in parts)...; dims=1))
end

"Rows `p` with `commutation(n, m) * X == X[p, :]`, and columns `q` with `X * commutation(n, m) == X[:, q]`."
function _commutation_rows(n::Int, m::Int)
    rows, cols = zeros(Int, n * m), zeros(Int, n * m)
    # reshape(kron(vec(eye(n)), eye(m)), n*m, n*m): the ones stand at row (i-1)*m + k, column (k-1)*n + i
    for i in 1:n, k in 1:m
        r, c = (i - 1) * m + k, (k - 1) * n + i
        rows[r] = c; cols[c] = r
    end
    rows, cols
end

# ------------------------------------------------------------------------------------------------ moments of the Gaussian shocks
_prodrange(r) = prod(Float64, r; init=1.0)
function _bivmom(p, rho::Float64)
    s1, s2 = Int(p[1]), Int(p[2])
    rho2 = rho * rho
    r, s = s1 ÷ 2, s2 ÷ 2
    y = c = 1.0
    odd = 2 * (s1 % 2)
    for j in 1:min(r, s)
        c = 2 * c * (r + 1 - j) * (s + 1 - j) * rho2 / (j * (2j - 1 + odd))
        y = y + c
    end
    odd != 0 && (y = y * rho)
    _prodrange(1:2:s1) * _prodrange(1:2:s2) * y
end
"`dy` of bivmom.m."
function _bivmom_d(p, rho::Float64)
    s1, s2 = Int(p[1]), Int(p[2])
    isodd(s1 + s2) && return 0.0
    rho2, drho2 = rho * rho, 2 * rho
    r, s = s1 ÷ 2, s2 ÷ 2
    y = c = 1.0
    dy = dc = 0.0
    odd = 2 * (s1 % 2)
    for j in 1:min(r, s)
        q = j * (2j - 1 + odd)
        dc = 2 * dc * (r + 1 - j) * (s + 1 - j) * rho2 / q + 2 * c * (r + 1 - j) * (s + 1 - j) * drho2 / q
        c = 2 * c * (r + 1 - j) * (s + 1 - j) * rho2 / q
        y = y + c
        dy = dy + dc
    end
    odd != 0 && (dy = y + dy * rho)
    _prodrange(1:2:s1) * _prodrange(1:2:s2) * dy
end
_pround(t) = floor(abs(t) + 0.5) * sign(t)
_pquad(a, V, b) = (s = 0.0; for j in eachindex(b); t = 0.0; for i in eachindex(a); t += a[i] * V[i, j]; end; s += t * b[j]; end; s)
_pdot(a, V, j) = (s = 0.0; for i in eachindex(a); s += a[i] * V[i, j]; end; s)

"""
`pruned_SS.prodmom(V, 1:n, nu)`: E[prod(u.^nu)] of zero-mean normal variables with covariance `V` (Kan, 2008), and with `dV` (n x n x p) and `dC`
(derivatives of the correlations) `dy` of prodmom_deriv.m.
"""
function _prodmom(V0::AbstractMatrix{Float64}, nu0::Vector{Int}, dV0=nothing, dC=nothing)
    np = dV0 === nothing ? 0 : size(dV0, 3)
    s = sum(nu0)
    s == 0 && return 1.0, zeros(np)
    isodd(s) && return 0.0, zeros(np)
    k = findall(!=(0), nu0)
    nu = nu0[k]
    V = V0[k, k]
    dV = np == 0 ? zeros(length(k), length(k), 0) : dV0[k, k, :]
    s2 = s ÷ 2
    if length(k) == 1
        y = _gpow(V[1, 1], Float64(s2)) * _prodrange(1:2:s-1)
        return y, [s2 * _gpow(V[1, 1], s2 - 1.0) * dV[1, 1, j] * _prodrange(1:2:s-1) for j in 1:np]
    elseif length(k) == 2
        a, b = V[1, 1], V[2, 2]
        (a == 0 || b == 0) && return 0.0, zeros(np)
        n1, n2 = nu[1], nu[2]
        rho = V[1, 2] / sqrt(a * b)
        t = _bivmom(nu, rho)
        y = _gpow(a, n1 / 2) * _gpow(b, n2 / 2) * t
        np == 0 && return y, zeros(0)
        dt = _bivmom_d(nu, rho)
        dy = [((n1 / 2) * _gpow(a, n1 / 2 - 1) * dV[1, 1, j] * _gpow(b, n2 / 2) * t + _gpow(a, n1 / 2) * (n2 / 2) * _gpow(b, n2 / 2 - 1) * dV[2, 2, j] * t +
               _gpow(a, n1 / 2) * _gpow(b, n2 / 2) * dt * dC[k[1], k[2], j]) for j in 1:np]
        return y, dy
    end
    o = sortperm(-nu; alg=MergeSort)
    nu = nu[o]; V = V[o, o] ./ 2; dV = dV[o, o, :] ./ 2
    m = length(nu)
    x = zeros(m)
    nu2 = nu ./ 2
    p = 2.0
    q = _pquad(nu2, V, nu2)
    dq = [_pquad(nu2, view(dV, :, :, j), nu2) for j in 1:np]
    y, dy = 0.0, zeros(np)
    for _ in 1:prod(nu .+ 1)÷2
        y = y + p * _gpow(q, Float64(s2))
        np > 0 && (w = p * s2 * _gpow(q, s2 - 1.0); dy = dy .+ w .* dq)
        for j in 1:m
            if x[j] < nu[j]
                x[j] += 1
                p = -_pround(p * (nu[j] + 1 - x[j]) / x[j])
                a = 2 .* (nu2 .- x)
                q = q - _pdot(a, V, j) - V[j, j]
                for i in 1:np; dq[i] = dq[i] - _pdot(a, view(dV, :, :, i), j) - dV[j, j, i]; end
                break
            end
            x[j] = 0
            isodd(nu[j]) && (p = -p)
            a = 2 .* nu[j] .* (nu2 .- x)
            for i in 1:np; dq[i] = dq[i] + _pdot(a, view(dV, :, :, i), j) - nu[j]^2 * dV[j, j, i]; end
            q = q + _pdot(a, V, j) - nu[j]^2 * V[j, j]
        end
    end
    f = _prodrange(1:s2)
    y / f, dy ./ f
end

"The unique index tuples of `kron(u, ..., u)` (k times) and, for every element of the vector, which one it is."
function _index_multisets(n::Int, k::Int)
    combos = Vector{Int}[]
    function rec(pre, from)
        length(pre) == k && (push!(combos, copy(pre)); return)
        for i in from:n; push!(pre, i); rec(pre, i); pop!(pre); end
    end
    rec(Int[], 1)
    at = Dict(c => i for (i, c) in enumerate(combos))
    where_ = zeros(Int, n^k)
    t = zeros(Int, k)
    for e in 0:n^k-1
        r = e
        for q in k:-1:1; t[q] = r % n + 1; r ÷= n; end
        where_[e+1] = at[sort(t)]
    end
    combos, where_
end
const _INDEX_MULTISETS = Dict{Tuple{Int,Int},Tuple{Vector{Vector{Int}},Vector{Int}}}()
_index_multisets_kept(n, k) = get!(() -> _index_multisets(n, k), _INDEX_MULTISETS, (n, k))

"`(moment, derivative along dS)` of the product of the shocks `idx` (Isserlis)."
function _isserlis_d(S, dS, idx::Vector{Int})
    isempty(idx) && return 1.0, 0.0
    v = d = 0.0
    for j in 2:length(idx)
        a, da = S[idx[1], idx[j]], dS[idx[1], idx[j]]
        b, db = _isserlis_d(S, dS, [idx[2:j-1]; idx[j+1:end]])
        v += a * b
        d += da * b + a * db
    end
    v, d
end
_multiset_counts(c, n) = (nu = zeros(Int, n); for i in c; nu[i] += 1; end; nu)

"E[kron(u, ..., u)] (k times) as a column (`QPu*E_u_u_u_u`, `Q6Pu*E_u_u_u_u_u_u`)."
function _gaussian_kron_moments(Sigma::_DM, k::Int)
    S = Sigma.v
    n = size(S, 1)
    combos, wh = _index_multisets_kept(n, k)
    vals = Float64[_prodmom(S, _multiset_counts(c, n))[1] for c in combos]
    _dmc(Sigma) && return _DM(reshape(vals[wh], :, 1))
    d = zeros(length(wh), 1, size(Sigma.d, 3))
    for p in axes(d, 3)
        dS = Sigma.d[:, :, p]
        any(!=(0), dS) || continue
        dv = Float64[_isserlis_d(S, dS, c)[2] for c in combos]
        d[:, 1, p] = dv[wh]
    end
    _DM(reshape(vals[wh], :, 1), d)
end

# ------------------------------------------------------------------------------------------------ Lyapunov equations
_plyap1(A, Om, o) = lyapunov_symm(A, Om; qz_criterium=o[:qz_criterium], complex_threshold=o[:lyapunov_complex_threshold])
function _plyap_higher(A, Om, o, what; quiet=false)
    V, err = disclyap_fast(A, Om; tol=o[:lyapunov_doubling_tol])
    err || return V
    quiet || println("PRUNED_STATE_SPACE_SYSTEM: error flag in disclyap_fast at order=$what, use lyapunov_symm")
    lyapunov_symm(A, Om; qz_criterium=1.0, complex_threshold=o[:lyapunov_complex_threshold])[1]
end

"`dV = A dV A' + dA V A' + A V dA' + dOm` for every parameter, by doubling (the powers of `A` are shared)."
function _plyap_derivatives(A::_DM, V::Matrix{Float64}, dOm::Array{Float64,3}, tol)
    n, np = size(dOm, 1), size(dOm, 3)
    P = copy(dOm)
    (n == 0 || np == 0) && return P
    if !_dmc(A)
        x = _d_left(A.d, Matrix((A.v * V)'))
        for j in 1:np, b in 1:n, a in 1:n
            @inbounds P[a, b, j] += x[a, b, j] + x[b, a, j]
        end
    end
    B, Bn = copy(A.v), similar(A.v)
    T, inc = zeros(n, n), zeros(n, n)
    live = trues(np)
    for _ in 1:2000
        for j in 1:np
            live[j] || continue
            Pj = view(P, :, :, j)
            mul!(T, B, Pj)
            mul!(inc, T, B')
            Pj .+= inc
            s = maximum(abs, inc)
            (!isfinite(s) || s <= tol * max(1.0, maximum(abs, Pj))) && (live[j] = false)
        end
        any(live) || break
        mul!(Bn, B, B)
        B, Bn = Bn, B
    end
    for j in 1:np, b in 1:n, a in 1:b-1
        @inbounds P[a, b, j] = P[b, a, j] = (P[a, b, j] + P[b, a, j]) / 2
    end
    P
end
function _plyap(A::_DM, Om::_DM, o, order)
    V, U = order == 1 ? _plyap1(A.v, Om.v, o) : (_plyap_higher(A.v, Om.v, o, order), zeros(size(A.v, 1), 0))
    _dmc(Om) && return _DM(V), U
    size(U, 2) > 0 && throw(ModelError("the parameter derivatives of the pruned state space need stationary states (a unit root was found)"))
    _DM(V, _plyap_derivatives(A, V, Om.d, o[:lyapunov_doubling_tol])), U
end
function _psolve_eye(a::Matrix{Float64})
    octave_exact() || return inv(a)
    n = size(a, 1)
    n == 1 ? reshape([1.0 / a[1]], 1, 1) : Matrix{Float64}(omldivide(a, Matrix{Float64}(I, n, n)))
end
function _dinv(a::Matrix{Float64}, minus_d::Array{Float64,3})          # inv(a) where da = -minus_d
    iv = _psolve_eye(a)
    _DM(iv, size(minus_d, 3) == 0 ? _DM0 : _d_left(_d_right(iv, minus_d), iv))
end
function _pclear!(V::_DM, blocks)
    for (i, j) in blocks
        V.v[i, j] .= 0.0
        _dmc(V) || (V.d[i, j, :] .= 0.0)
    end
end

# ------------------------------------------------------------------------------------------------ the system
"Consecutive ranges of the given sizes."
_ranges(sizes...) = (c = 0; map(k -> (r = c+1:c+k; c += k; r), sizes))
_pruned_options(; qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16, schur_vec_tol=1e-11) =
    (; qz_criterium, lyapunov_complex_threshold, lyapunov_doubling_tol, schur_vec_tol)

function _system_matrices(ms, np::Int, c, d::_DM)
    res = Dict{Symbol,Any}(:c => c, :d => vec(d.v), :dr_d => d)
    for (k, q) in zip((:A, :B, :C, :D, :Varinov), ms)
        res[k] = q.v
        np > 0 && (res[Symbol("d", k)] = _dmc(q) ? zeros(size(q.v)..., np) : q.d)
    end
    res
end
"""
The state space of order 3 with innovations that are uncorrelated with the lagged state. Dynare's has `xf(-1)*u*u` among them (columns `xuu`), whose mean given the past is
`xf(-1)*vec(Sigma_e)`: they are correlated with the lagged state and with each other over time, and the usual formula of the spectrum does not hold. Here that mean belongs to the
state's part, `A z(-1) + B inov = (A + B P) z(-1) + B (inov - P z(-1))` with `P = kron(I, vec(Sigma_e))` in the columns `xf` and the rows `xuu`, and the same for `C` and `D`. What is
left, `xf(-1)*(u*u - vec(Sigma_e))`, has mean zero given the past and the covariance `V`. The arguments stay as they are.
"""
function _white_innovations(A::_DM, B::_DM, C::_DM, D::_DM, Vi::_DM, xf, xuu, vS::_DM, V::_DM)
    P = _dkron(_DM(Matrix{Float64}(I, length(xf), length(xf))), vS)
    own(M, np) = _DM(copy(M.v), !_dmc(M) ? copy(M.d) : np > 0 ? zeros(size(M.v)..., np) : _DM0)
    function with_mean(M, load)
        add = _dcols(load, xuu) * P
        out = own(M, size(add.d, 3))
        out.v[:, xf] .+= add.v
        _dmc(add) || (out.d[:, xf, :] .+= add.d)
        out
    end
    W = own(Vi, size(V.d, 3))
    _dput!(W, xuu, xuu, V)
    with_mean(A, B), B, with_mean(C, D), D, W
end

"""
    pruned_system(dr, Sigma, indx, indy, order, nlags, o; derivs=nothing, replicate=false, system=false, white=false) -> Dict

`pruned_state_space = pruned_SS.pruned_state_space_system(M_, options_, dr, indy, nlags, 0, compute_derivs)`.  `dr`: the decision rules in Dynare's
layout; `indx`: the rows of the states, `indy`: those of the variables wanted (decision-rule order).  `derivs`: `solution_derivatives`' result with
`:dYssfull` (rows in decision-rule order, columns for all parameters) and `:n_shock_params`.  Returns `:E_y`, `:Var_y`, `:Var_yi` (a vector by lag)
and with `derivs` `:dE_y`, `:dVar_y`, `:dVar_yi`; with `system` also `:A`, `:B`, `:C`, `:D`, `:Varinov`, `:c`, `:d` (and `:dA` ...).
`only`: the matrices of the state space and nothing else. `white`: at order 3 these matrices are those of `_white_innovations`.
"""
function pruned_system(dr, Sigma::AbstractMatrix, indx, indy, order::Int, nlags::Int, o; derivs=nothing, replicate::Bool=false, system::Bool=false, white::Bool=false, only::Bool=false)
    if derivs !== nothing && order > 1 && length(indx) >= _PM_FROM_STATES[order-1] && !only && !replicate && !octave_exact() && !_PM_BIG[]         # pruned_moments.jl: the moments and their derivatives without the stacked system
        got = Base.invokelatest(_pm_derivatives, dr, Matrix{Float64}(Sigma), indx, indy, order, nlags, o, derivs)
        if got !== nothing
            if order == 3                                             # the mistakes of Dynare that the run would reach here are named
                derivs[:n_shock_params] > 0 && dynare_bug("ident-fourth-moments-last-shock", false)
                nlags > 0 && dynare_bug("ident-autocovariance-derivative-lag", false)
            end
            system && merge!(got, pruned_system(dr, Sigma, indx, indy, order, 0, o; derivs=derivs, system=true, white=white, only=true))
            return got
        end
    end
    octave_derivs = derivs !== nothing && order <= 2 && octave_exact()
    np = (derivs === nothing || octave_derivs) ? 0 : size(derivs[:dghx], 3)
    n = size(dr["ghx"], 1)
    rule(name, rows) = _DM(reshape(Matrix{Float64}(reshape(Float64.(dr[name]), n, :)[rows, :]), length(rows), :),
                           np == 0 ? _DM0 : reshape(Array{Float64}(derivs[Symbol("d", name)]), n, :, np)[rows, :, :])
    ys = Vector{Float64}(dr["ys"])[dr["order_var"]]
    Yss = _DM(reshape(ys[indy], :, 1), np == 0 ? _DM0 : reshape(derivs[:dYssfull][indy, :], length(indy), 1, np))
    S = _DM(Matrix{Float64}(Sigma), np == 0 ? _DM0 : Array{Float64}(derivs[:dSigma_e]))
    x, u, y = length(indx), size(S.v, 1), length(indy)
    zr(r, c) = _DM(zeros(r, c))
    hx, gx, hu, gu = rule("ghx", indx), rule("ghx", indy), rule("ghu", indx), rule("ghu", indy)
    z, ni = x, u
    A, B, C, D, Vi, d, cz = hx, hu, gx, gu, S, zr(y, 1), zeros(x)
    Om = _dmt(B * Vi, B)
    Var_z, U = x == 0 ? (_DM(zeros(0, 0), zeros(0, 0, np)), zeros(0, 0)) : _plyap(A, Om, o, 1)
    st = collect(1:y)
    if size(U, 2) > 0
        order > 1 && throw(ModelError("pruned_state_space_system: the pruned state space currently does not support unit roots at higher order."))
        L = abs.(_pmt(gx.v, U))
        st = findall(r -> all(<(o[:schur_vec_tol]), view(L, r, :)), 1:y)
    end
    Ez = zr(x, 1)
    first_ = nothing
    cross_cov, cross = nothing, nothing                                # E[inov*z(-1)'], not zero at order 3
    if order > 1
        Vx = Var_z
        hxx, gxx, hxu, gxu = rule("ghxx", indx), rule("ghxx", indy), rule("ghxu", indx), rule("ghxu", indy)
        huu, guu, hss, gss = rule("ghuu", indx), rule("ghuu", indy), rule("ghs2", indx), rule("ghs2", indy)
        hx_hx, hx_hu, hu_hu = _dkron(hx, hx), _dkron(hx, hu), _dkron(hu, hu)
        Kr, _ = _commutation_rows(x, x)
        inv1 = _dinv(Matrix{Float64}(I, x, x) - hx.v, hx.d)
        m4 = _gaussian_kron_moments(S, 4)
        vS = _dvec(S)
        c2 = 0.5 * hss + (0.5 * huu) * vS
        E_xs = inv1 * ((0.5 * hxx) * _dvec(Vx) + c2)
        d = 0.5 * gss + (0.5 * guu) * vS
        m22 = _drs(m4, u * u, u * u) - _dmt(vS, vS)
        sym = hx_hu + _drows(hx_hu, Kr)                                 # (I_xx+K_x_x)*hx_hu
        z, ni = 2x + x * x, u + u * u + x * u
        z1, z2, z3 = _ranges(x, x, x * x)
        i1, i2, i3 = _ranges(u, u * u, x * u)
        A = _dblocks(z, z, np)
        for (i, j, b) in ((z1, z1, hx), (z2, z2, hx), (z2, z3, 0.5 * hxx), (z3, z3, hx_hx)); _dput!(A, i, j, b); end
        B = _dblocks(z, ni, np)
        for (i, j, b) in ((z1, i1, hu), (z2, i2, 0.5 * huu), (z2, i3, hxu), (z3, i2, hu_hu), (z3, i3, sym)); _dput!(B, i, j, b); end
        C = _dblocks(y, z, np)
        for (j, b) in ((z1, gx), (z2, gx), (z3, 0.5 * gxx)); _dput!(C, 1:y, j, b); end
        D = _dblocks(y, ni, np)
        for (j, b) in ((i1, gu), (i2, 0.5 * guu), (i3, gxu)); _dput!(D, 1:y, j, b); end
        Vi = _dblocks(ni, ni, np)
        for (i, b) in ((i1, S), (i2, m22), (i3, _dkron(Vx, _dt(S)))); _dput!(Vi, i, i, b); end
        if !(only && order == 2)
            Var_z, _ = _plyap(A, _dmt(B * Vi, B), o, 2)
            _pclear!(Var_z, ((z1, z2), (z1, z3), (z2, z1), (z3, z1)))
        end
        Ez = _dstack(np, zr(x, 1), E_xs, _dvec(Vx))
        cz = system ? vcat(zeros(x), vec(c2.v), vec(_pmt(hu_hu.v, vS.v))) : cz
        octave_derivs && (first_ = (; Vx=Vx.v, E_xs=E_xs.v, inv1=inv1.v, hx=hx.v, hu=hu.v, hxx=hxx.v, huu=huu.v, guu=guu.v, Kr))
    end
    if order > 2
        hxxx, gxxx, hxxu, gxxu = rule("ghxxx", indx), rule("ghxxx", indy), rule("ghxxu", indx), rule("ghxxu", indy)
        hxuu, gxuu, huuu, guuu = rule("ghxuu", indx), rule("ghxuu", indy), rule("ghuuu", indx), rule("ghuuu", indy)
        hxss, gxss, huss, guss = rule("ghxss", indx), rule("ghxss", indy), rule("ghuss", indx), rule("ghuss", indy)
        vV = _dvec(Vx)
        E_xsxs = _dix(Var_z, z2, z2) + _dmt(E_xs, E_xs)
        E_xsxx = _dix(Var_z, z2, z3) + _dmt(E_xs, vV)
        E_xxxs = _dix(Var_z, z3, z2) + _dmt(vV, E_xs)
        E_xxxx = _dix(Var_z, z3, z3) + _dmt(vV, vV)
        inv2 = _dinv(Matrix{Float64}(I, x * x, x * x) - hx_hx.v, hx_hx.d)
        Kxxx, _ = _commutation_rows(x * x, x)
        m4_here = m4
        if np > 0 && derivs[:n_shock_params] > 0 && dynare_bug("ident-fourth-moments-last-shock", replicate)
            # `if jp2 < (stderrparam_nbr+corrparam_nbr)`: the derivative of the fourth moments is left out for the last of them
            keep = copy(m4.d)
            keep[:, :, derivs[:n_shock_params]] .= 0.0
            m4_here = _DM(m4.v, keep)
        end
        tot = _dmt(hxx * _drs(_drows(_dvec(E_xxxs), Kxxx), x * x, x), hx) + _dmt(hxu * _dkron(E_xs, S), hu)
        tot = tot + _dmt((1 / 6 * hxxx) * _drs(E_xxxx, x^3, x), hx) + _dmt((1 / 6 * huuu) * _drs(m4_here, u^3, u), hu)
        tot = tot + _dmt((3 / 6 * hxxu) * _dkron(vV, S), hu) + _dmt((3 / 6 * hxuu) * _dkron(Vx, vS), hx)
        tot = tot + _dmt((3 / 6 * hxss) * Vx, hx) + _dmt((3 / 6 * huss) * S, hu)
        E_xrdx = _drs(inv2 * _dvec(tot), x, x)
        m6 = _gaussian_kron_moments(S, 6)
        z = x + x + x^2 + x + x^2 + x^3
        z1, z2, z3, z4, z5, z6 = _ranges(x, x, x^2, x, x^2, x^3)
        ni = u + u^2 + x * u + x * u + x^2 * u + x * u^2 + u^3
        i1, i2, i3, i4, i5, i6, i7 = _ranges(u, u^2, x * u, x * u, x^2 * u, x * u^2, u^3)
        half_ss, half_xx, half_uu = 0.5 * hss, 0.5 * hxx, 0.5 * huu
        A = _dblocks(z, z, np)
        for (i, j, b) in ((z1, z1, hx), (z2, z2, hx), (z2, z3, half_xx), (z3, z3, hx_hx), (z4, z1, 3 / 6 * hxss), (z4, z4, hx), (z4, z5, hxx),
                          (z4, z6, 1 / 6 * hxxx), (z5, z1, _dkron(hx, half_ss)), (z5, z5, hx_hx), (z5, z6, _dkron(hx, half_xx)), (z6, z6, _dkron(hx, hx_hx)))
            _dput!(A, i, j, b)
        end
        K_uxx = _commutation_rows(u, x * x)[2]                          # X*K = X(:, columns)
        K_uux = _commutation_rows(u, u * x)[2]
        swap = _drows(hx_hu, Kr)
        B = _dblocks(z, ni, np)
        for (i, j, b) in ((z1, i1, hu), (z2, i2, half_uu), (z2, i3, hxu), (z3, i2, hu_hu), (z3, i3, sym), (z4, i1, 3 / 6 * huss), (z4, i4, hxu),
                          (z4, i5, 3 / 6 * hxxu), (z4, i6, 3 / 6 * hxuu), (z4, i7, 1 / 6 * huuu), (z5, i1, _dkron(hu, half_ss)), (z5, i4, swap),
                          (z5, i5, _dkron(hx, hxu) + _drows(_dkron(half_xx, hu), Kr)), (z5, i6, _dkron(hx, half_uu) + _drows(_dkron(hxu, hu), Kr)),
                          (z5, i7, _dkron(hu, half_uu)),
                          (z6, i5, _dkron(hx_hx, hu) + _dkron(hx, swap) + _dcols(_dkron(hu, hx_hx), K_uxx)),
                          (z6, i6, _dkron(hx, hu_hu) + _dcols(_dkron(hu, hx_hu), K_uux) + _dcols(_dkron(hu, swap), K_uux)),
                          (z6, i7, _dkron(hu_hu, hu)))
            _dput!(B, i, j, b)
        end
        C = _dblocks(y, z, np)
        for (j, b) in ((z1, gx + 3 / 6 * gxss), (z2, gx), (z3, 0.5 * gxx), (z4, gx), (z5, gxx), (z6, 1 / 6 * gxxx)); _dput!(C, 1:y, j, b); end
        D = _dblocks(y, ni, np)
        for (j, b) in ((i1, gu + 3 / 6 * guss), (i2, 0.5 * guu), (i3, gxu), (i4, gxu), (i5, 3 / 6 * gxxu), (i6, 3 / 6 * gxuu), (i7, 1 / 6 * guuu)); _dput!(D, 1:y, j, b); end
        m13, m31, m22f = _drs(m4, u, u^3), _drs(m4, u^3, u), _drs(m4, u * u, u * u)
        Vi = _dblocks(ni, ni, np)
        for (i, j, b) in ((i1, i1, S), (i1, i4, _dkron(_dt(E_xs), S)), (i1, i5, _dkron(_dt(vV), S)), (i1, i7, m13), (i2, i2, m22), (i3, i3, _dkron(Vx, _dt(S))),
                          (i4, i1, _dkron(E_xs, S)), (i4, i4, _dkron(E_xsxs, S)), (i4, i5, _dkron(E_xsxx, S)), (i4, i7, _dkron(E_xs, m13)),
                          (i5, i1, _dkron(vV, S)), (i5, i4, _dkron(E_xxxs, S)), (i5, i5, _dkron(E_xxxx, S)), (i5, i7, _dkron(vV, m13)),
                          (i6, i6, _dkron(Vx, m22f)), (i7, i1, m31), (i7, i4, _dkron(_dt(E_xs), m31)), (i7, i5, _dkron(_dt(vV), m31)),
                          (i7, i7, _drs(m6, u^3, u^3)))
            _dput!(Vi, i, j, b)
        end
        only && (cz = vcat(cz, zeros(x), zeros(x * x), zeros(x^3)); @goto matrices)
        Kx, _ = _commutation_rows(x * x, x)
        x_xx = _drs(_drows(_dvec(E_xsxx), Kx), x, x * x)                # reshape(K_xx_x*vec(E_xsxf_xf), x, x^2)
        xxxx3 = _drs(E_xxxx, x, x^3)
        blocks = ((z1, Vx), (z4, _dt(E_xrdx)), (z5, x_xx), (z6, xxxx3))
        cross_cov = let ni = ni, z = z, i6 = i6, blocks = blocks, vS = vS, np = np
            hi -> begin                                                 # E[inov*z(-i)'] with hi = hx^i
                e = _dblocks(ni, z, np)
                for (j, b) in blocks; _dput!(e, i6, j, _dkron(hi === nothing ? b : hi * b, vS)); end
                e
            end
        end
        cross = cross_cov(nothing)
        t = _dmt(B * cross, A)
        Var_z, _ = _plyap(A, _dmt(B * Vi, B) + t + _dt(t), o, 3)
        odd, even = (z1, z4, z5, z6), (z2, z3)                          # odd and even parts are uncorrelated
        _pclear!(Var_z, [[(i, j) for i in odd for j in even]; [(j, i) for i in odd for j in even]])
        Ez = _dstack(np, zr(x, 1), E_xs, vV, zr(x, 1), zr(x * x, 1), zr(x^3, 1))
        cz = system ? vcat(cz, zeros(x), zeros(x * x), zeros(x^3)) : cz
    end
    @label matrices
    only && return _system_matrices(white && order == 3 ? _white_innovations(A, B, C, D, Vi, z1, i6, vS, _dkron(Vx, m22)) : (A, B, C, D, Vi), np, cz, d)
    Cs, Ds = _drows(C, st), _drows(D, st)
    V = _dmt(Cs * Var_z, Cs)
    cross === nothing || (V = V + _dmt(Ds * cross, Cs) + _dmt(Cs * _dt(cross), Ds))
    V = V + _dmt(Ds * Vi, Ds)
    V.v[abs.(V.v) .< 1e-12] .= 0.0
    _dmc(V) || (V.d[abs.(V.d) .< 1e-12] .= 0.0)
    full(m) = length(st) == y ? Matrix{Float64}(m) : (q = fill(NaN, y, y); q[st, st] = m; q)
    fulld(m) = length(st) == y ? Array{Float64,3}(m) : (q = fill(NaN, y, y, np); q[st, st, :] = m; q)
    res = Dict{Symbol,Any}(:Var_y => full(V.v), :Var_yi => Matrix{Float64}[], :stationary_vars => st)
    if system
        merge!(res, _system_matrices(white && order == 3 ? _white_innovations(A, B, C, D, Vi, z1, i6, vS, _dkron(Vx, m22)) : (A, B, C, D, Vi), np, cz, d))
    end
    np > 0 && (res[:dVar_y] = fulld(V.d); res[:dVar_yi] = Array{Float64,3}[])
    tmp = nothing
    if nlags > 0
        tmp = cross === nothing ? _dmt(A * Var_z, Cs) + _dmt(B * Vi, Ds) : _dmt(A * _dt(cross), Ds) + _dmt(B * Vi, Ds)
        Ai, hi, Vzi, ei = _DM(Matrix{Float64}(I, z, z)), nothing, Var_z, cross
        # order 3: kron(xf,u,u) of the periods t + i is correlated with the shocks of period t, since xf contains them.  `W`: E[inov(t+i)*inov(t)'] * D',
        # `Mi`: what it adds to E[z(t+i-1)*inov(t)'] * D'.  The m-file leaves both out (`pruned-order3-autocovariances`).
        W, Mi, complete = nothing, nothing, false
        if cross !== nothing
            J = _dmt(hx * _dt(_dcols(cross, z1)) + hu * _drows(Vi, i1), Ds)               # E[xf(t)*inov(t)'] * D'
            later(J) = (w = _dblocks(ni, length(st), np); _dput!(w, i6, 1:length(st), _dkron(J, vS)); w)
            W = later(J)
            reached = any(!iszero, D.v[st, i6] * W.v[i6, :]) || nlags > 1 && any(!iszero, B.v[:, i6] * W.v[i6, :])
            complete = reached && !dynare_bug("pruned-order3-autocovariances", replicate)
        end
        for lag in 1:nlags
            part = (Cs * Ai) * tmp
            if complete
                part = part + Ds * W
                Mi === nothing || (part = part + Cs * Mi)
                Mi = Mi === nothing ? B * W : A * Mi + B * W
                J = hx * J
                W = later(J)
            end
            if cross !== nothing
                new = A * Vzi + B * ei
                if !_dmc(new) && !_dmc(A) && dynare_bug("ident-autocovariance-derivative-lag", replicate)
                    # the m-file updates Var_zi before it differentiates the update: dA is multiplied with the covariance of the next lag
                    new = _DM(new.v, new.d .+ _d_left(A.d, new.v - Vzi.v))
                end
                Vzi = new
                hi = hi === nothing ? hx : hx * hi
                ei = cross_cov(hi)
                part = _dmt(Cs * Vzi, Cs) + part + _dmt(Ds * ei, Cs)
            end
            push!(res[:Var_yi], full(part.v))
            np > 0 && push!(res[:dVar_yi], fulld(part.d))
            lag < nlags && (Ai = lag == 1 ? A : Ai * A)
        end
    end
    E = Yss + C * Ez + d
    e = E.v[:, 1]
    non = setdiff(1:y, st)
    e[non] .= NaN
    res[:E_y] = e
    if np > 0
        de = E.d[:, 1, :]
        de[non, :] .= NaN
        res[:dE_y] = de
    end
    octave_derivs && _pruned_derivatives_octave!(res, derivs, S.v, indx, indy, order, nlags, o, st, A.v, B.v, C.v, D.v, Vi.v, Var_z.v, Ez.v, tmp === nothing ? nothing : tmp.v, first_, system)
    res
end

"The parameter derivatives of the pruned state space at orders 1 and 2, statement by statement as the m-file writes them (Octave's products)."
function _pruned_derivatives_octave!(res, derivs, S, indx, indy, order, nlags, o, st, A, B, C, D, Vi, Var_z, Ez, tmp, f, system)
    dS_all, n0 = derivs[:dSigma_e], derivs[:n_shock_params]
    np = size(derivs[:dghx], 3)
    x, u, y = length(indx), size(S, 1), length(indy)
    n = size(derivs[:dghx], 1)
    dr_(k, rows, j) = reshape(derivs[k], n, :, np)[rows, :, j]
    cv(q) = reshape(Matrix{Float64}(q), :, 1)
    abt(a, b, c) = omtimes(omtimes(a, b), c; tb=true)
    mt(a, b) = omtimes(a, b)
    vS = cv(S)
    hx, hu = order == 1 ? (A, B) : (f.hx, f.hu)
    Vx, Vi1 = order == 1 ? (Var_z, Vi) : (f.Vx, S)
    z, ni = size(A, 1), size(B, 2)
    local dm4, wh
    if order == 2
        dC = zeros(u, u, max(n0, 1))
        for (i, (a, b)) in enumerate(derivs[:indpcorr])
            j = length(derivs[:indpstderr]) + i
            dC[a, b, j] = dC[b, a, j] = 1.0
        end
        combos, wh = _index_multisets_kept(u, 4)
        dm4 = zeros(length(combos), n0)
        n0 > 0 && for (i, c) in enumerate(combos)
            dm4[i, :] = _prodmom(S, _multiset_counts(c, u), dS_all[:, :, 1:n0], dC)[2]
        end
    end
    Cs, Ds = C[st, :], D[st, :]
    ny = length(st)
    dVar_y = fill(NaN, y, y, np)
    dVar_yi = [fill(NaN, y, y, np) for _ in 1:nlags]
    dEy = fill(NaN, y, np)
    keep = Dict(k => zeros(size(q)..., np) for (k, q) in ((:dA, A), (:dB, B), (:dC, C), (:dD, D), (:dVarinov, Vi)))
    for j in 1:np
        dhx, dgx, dhu, dgu = dr_(:dghx, indx, j), dr_(:dghx, indy, j), dr_(:dghu, indx, j), dr_(:dghu, indy, j)
        rhs = j <= n0 ? abt(hu, dS_all[:, :, j], hu) :
              abt(dhx, Vx, hx) + abt(hx, Vx, dhx) + (abt(dhu, Vi1, hu) + abt(hu, Vi1, dhu))
        dV = x == 0 ? zeros(0, 0) : _plyap1(hx, rhs, o)[1]
        if order == 1
            dA, dB, dC_, dD, dVi, dd, dEz = dhx, dhu, dgx, dgu, dS_all[:, :, j], zeros(y, 1), zeros(x, 1)
        else
            dSj = j <= n0 ? dS_all[:, :, j] : zeros(u, u)
            dm = j <= n0 ? reshape(dm4[wh, j], u * u, u * u) : zeros(u * u, u * u)
            dhxx, dhuu, dhss = dr_(:dghxx, indx, j), dr_(:dghuu, indx, j), dr_(:dghs2, indx, j)
            dguu, dgss = dr_(:dghuu, indy, j), dr_(:dghs2, indy, j)
            z1, z2, z3 = _ranges(x, x, x * x)
            i1, i2, i3 = _ranges(u, u * u, x * u)
            dA, dB, dC_, dD, dVi = zeros(z, z), zeros(z, ni), zeros(y, z), zeros(y, ni), zeros(ni, ni)
            dA[z1, z1] = dA[z2, z2] = dhx
            dA[z2, z3] = 0.5 .* dhxx
            dA[z3, z3] = kron(dhx, hx) + kron(hx, dhx)
            dhx_hu = kron(dhx, hu) + kron(hx, dhu)
            dB[z1, i1] = dhu; dB[z2, i2] = 0.5 .* dhuu; dB[z2, i3] = dr_(:dghxu, indx, j)
            dB[z3, i2] = kron(dhu, hu) + kron(hu, dhu)
            dB[z3, i3] = dhx_hu + dhx_hu[f.Kr, :]                          # (I_xx+K_x_x)*dhx_hu
            dc2 = 0.5 .* dhss + mt(0.5 .* dhuu, vS) + mt(0.5 .* f.huu, cv(dSj))
            dC_[:, z1] = dC_[:, z2] = dgx
            dC_[:, z3] = 0.5 .* dr_(:dghxx, indy, j)
            dD[:, i1] = dgu; dD[:, i2] = 0.5 .* dguu; dD[:, i3] = dr_(:dghxu, indy, j)
            dd = 0.5 .* dgss + mt(0.5 .* f.guu, cv(dSj)) + mt(0.5 .* dguu, vS)
            dVi[i1, i1] = dSj
            dVi[i2, i2] = dm - omtimes(cv(dSj), vS; tb=true) - omtimes(vS, cv(dSj); tb=true)
            dVi[i3, i3] = kron(dV, S) + kron(Vx, dSj)
            dE_xs = mt(f.inv1, mt(dhx, f.E_xs) + mt(0.5 .* dhxx, cv(Vx)) + mt(0.5 .* f.hxx, cv(dV)) + dc2)
            dEz = vcat(zeros(x, 1), dE_xs, cv(dV))
            rhs = abt(dA, Var_z, A) + abt(A, Var_z, dA) + (abt(dB, Vi, B) + abt(B, dVi, B) + abt(B, Vi, dB))
            dV = _plyap_higher(A, rhs, o, 2; quiet=true)
            for (a, b) in ((z1, z2), (z1, z3), (z2, z1), (z3, z1)); dV[a, b] .= 0.0; end
        end
        dCs, dDs = dC_[st, :], dD[st, :]
        v = abt(dCs, Var_z, Cs) + abt(Cs, dV, Cs) + abt(Cs, Var_z, dCs) + abt(dDs, Vi, Ds) + abt(Ds, dVi, Ds) + abt(Ds, Vi, dDs)
        v[abs.(v) .< 1e-12] .= 0.0
        dVar_y[st, st, j] = v
        if nlags > 0
            dtmp = abt(dA, Var_z, Cs) + abt(A, dV, Cs) + abt(A, Var_z, dCs) + abt(dB, Vi, Ds) + abt(B, dVi, Ds) + abt(B, Vi, dDs)
            Ai, dAi = Matrix{Float64}(I, z, z), zeros(z, z)
            for i in 1:nlags
                dVar_yi[i][st, st, j] = mt(mt(dCs, Ai), tmp) + mt(mt(Cs, dAi), tmp) + mt(mt(Cs, Ai), dtmp)
                i < nlags && (dAi = mt(dAi, A) + mt(Ai, dA); Ai = mt(Ai, A))
            end
        end
        e = vec(mt(dC_, Ez) + mt(C, dEz) + dd)
        j > n0 && (e = e + derivs[:dYssfull][indy, j])
        dEy[st, j] = e[st]
        for (k, q) in ((:dA, dA), (:dB, dB), (:dC, dC_), (:dD, dD), (:dVarinov, dVi)); keep[k][:, :, j] = q; end
    end
    res[:dVar_y], res[:dVar_yi], res[:dE_y] = dVar_y, dVar_yi, dEy
    system && merge!(res, keep)
    res
end
