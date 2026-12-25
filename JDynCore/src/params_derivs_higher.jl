# Parameter derivatives of the perturbation solution at orders 2 and 3 (matlab/+identification/get_perturbation_params_derivs.m,
# get_perturbation_params_derivs_numerical_objective.m and fjaco.m of Dynare 7.2, Copyright (C) 2019-2026 Dynare Team, GPL-3.0-or-later),
# a Julia port of pydyn's perturbation_params_derivs.py and of the order-2 part of its analytic_derivation_octave.py.  Order 1 is
# `_id_params_derivs` (identification.jl) or, statement for statement, `_ad_perturbation_params_derivs` (analytic_derivation.jl).
#
# The decision rules of order 2 and 3 solve equations that are linear in the rule itself, for example
#
#     A ghxx + B ghxx (ghx_ (x) ghx_) + g2 (zx (x) zx) = 0 .
#
# Dynare writes out the product rule of every term.  Here the left-hand side is evaluated once on complex numbers whose imaginary part is
# 1e-30 times the derivative of everything that is known already (the model's derivatives, the rules of lower order, Sigma_e), the rule itself
# held fixed: the imaginary part over 1e-30 is the derivative, exact to rounding, and the same linear equation gives the derivative of the
# rule.  The total derivatives of g1, g2 and g3 come from the model's functions on dual numbers at (p, ys(p)), so that no fourth derivatives
# of the model are needed.
#
# `mode` is options_.analytic_derivation_mode: 0 as described (1, Kronecker products, is order 1 only and becomes 0 above, as in Dynare),
# -1 two-sided finite differences of the whole solution, -2 finite differences of the steady state and the model's derivatives only.

"The decision rules by order."
const _HO_RULES = Dict(1 => ("ghx", "ghu"), 2 => ("ghxx", "ghxu", "ghuu", "ghs2"), 3 => ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"))
"The kinds of the columns of a rule, first Kronecker factor first."
const _HO_COLS = Dict("ghx" => "x", "ghu" => "u", "ghxx" => "xx", "ghxu" => "xu", "ghuu" => "uu", "ghs2" => "", "ghxxx" => "xxx", "ghxxu" => "xxu",
    "ghxuu" => "xuu", "ghuuu" => "uuu", "ghxss" => "x", "ghuss" => "u")
_ho_names(order) = String[k for q in 1:order for k in _HO_RULES[q]]
const _HO_STEP = 1e-30

# ------------------------------------------------------------------------------------------------ products with Kronecker products
"`X * kron(f1, f2, ...)` without forming the Kronecker product."
function _kmul(X::AbstractMatrix, fs::AbstractMatrix...)
    T = promote_type(eltype(X), map(eltype, fs)...)
    n = size(X, 1)
    Y = Matrix{T}(X)
    rest = size(X, 2)                                    # the columns not contracted yet (they run fastest), then those that are done
    done = 1
    for f in fs
        r = size(f, 1)
        rest = rest ÷ r
        # Y is [n x rest x r x done]: contract r with f, for every `done`
        Z = Matrix{T}(undef, n * rest, size(f, 2) * done)
        F = Matrix{T}(f)
        for d in 1:done
            mul!(view(Z, :, (d-1)*size(f, 2)+1:d*size(f, 2)), reshape(view(Y, (d-1)*n*rest*r+1:d*n*rest*r), n * rest, r), F)
        end
        done *= size(f, 2)
        Y = Z
    end
    reshape(Y, n, :)
end

"The columns `kron(a, b, ...)` of a matrix in another order of the factors: `perm[k]` is the old position of the new factor k; `dims` the old sizes."
function _kperm(X::AbstractMatrix, dims::NTuple{N,Int}, perm::NTuple{N,Int}) where {N}
    n = size(X, 1)
    A = reshape(X, n, reverse(dims)...)                              # the last factor runs fastest
    q = ntuple(i -> i == 1 ? 1 : N + 2 - perm[N+2-i], N + 1)
    reshape(permutedims(A, q), n, :)
end

"""
The model's second or third derivatives with all their symmetric entries, contracted with dense matrices: `t(vals, z1, z2[, z3])` is
`g * kron(z1, z2[, z3])`.
"""
struct _HoTensor
    n::Int
    k::Int
    src::Vector{Int}                          # the value of the preprocessor's list that an entry takes
    last::Vector{Int}                         # its last index
    group::Vector{Int}                        # the group of its leading indices
    lead::Vector{Tuple{Vector{Int},Vector{Int}}}      # by step: the index contracted and the group it goes to
    ngroups::Vector{Int}
end
function _HoTensor(rows::AbstractVector{<:Integer}, cols::AbstractMatrix{<:Integer}, n::Int, nz::Int)
    k = size(cols, 2)
    all_ = Dict{NTuple{4,Int},Int}()
    perms = k == 2 ? ((1, 2), (2, 1)) : ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
    for e in eachindex(rows), p in perms
        key = k == 2 ? (Int(rows[e]), Int(cols[e, p[1]]), Int(cols[e, p[2]]), 0) : (Int(rows[e]), Int(cols[e, p[1]]), Int(cols[e, p[2]]), Int(cols[e, p[3]]))
        get!(all_, key, e)
    end
    keys_ = sort!(collect(keys(all_)))
    src = Int[all_[q] for q in keys_]
    last = Int[q[k+1] for q in keys_]
    cur = [q[1:k] for q in keys_]
    group = Int[]
    lead = Tuple{Vector{Int},Vector{Int}}[]
    ngroups = Int[]
    level = unique(cur)
    at = Dict(q => i for (i, q) in enumerate(level))
    append!(group, (at[q] for q in cur)); push!(ngroups, length(level))
    for s in k-1:-1:1
        up = [q[1:s] for q in level]
        if s == 1
            push!(lead, (Int[q[s+1] for q in level], Int[q[1] for q in level])); push!(ngroups, n)
        else
            nxt = unique(up); at2 = Dict(q => i for (i, q) in enumerate(nxt))
            push!(lead, (Int[q[s+1] for q in level], Int[at2[q] for q in up])); push!(ngroups, length(nxt))
            level = nxt
        end
    end
    _HoTensor(n, k, src, last, group, lead, ngroups)
end
function _ho_first!(t::Matrix{T}, vals::Vector, zt::Matrix{T}, src, last, group) where {T}
    m = size(zt, 1)
    @inbounds for e in eachindex(src)
        v = vals[src[e]]
        iszero(v) && continue
        c, g = last[e], group[e]
        @simd for i in 1:m
            t[i, g] += v * zt[i, c]
        end
    end
    t
end
function _ho_next!(o::Matrix{T}, t::Matrix{T}, zt::Matrix{T}, idx, to) where {T}
    m, r = size(zt, 1), size(t, 1)
    @inbounds for g in eachindex(idx)
        c, h = idx[g], to[g]
        for b in 1:m
            w = zt[b, c]
            iszero(w) && continue
            off = (b - 1) * r
            @simd for i in 1:r
                o[off+i, h] += w * t[i, g]
            end
        end
    end
    o
end
function (q::_HoTensor)(vals::Vector, zs::AbstractMatrix...)
    T = promote_type(eltype(vals), map(eltype, zs)...)
    z = Matrix{T}(transpose(zs[end]))
    t = _ho_first!(zeros(T, size(z, 1), q.ngroups[1]), vals, z, q.src, q.last, q.group)
    for (s, (idx, to)) in enumerate(q.lead)
        z = Matrix{T}(transpose(zs[end-s]))
        t = _ho_next!(zeros(T, size(t, 1) * size(z, 1), q.ngroups[s+1]), t, z, idx, to)
    end
    Matrix{T}(transpose(t))
end

# ------------------------------------------------------------------------------------------------ the equations of the rules
"The equations of the decision rules, in declaration order (rows and variables), columns of the states in `state_var`."
struct _HoSystem
    n::Int
    nu::Int
    s::Vector{Int}
    ns::Int
    replicate::Bool
end
"Rows of the dynamic model's arguments (y(-1), y, y(+1), exogenous); parts that are not given are zero."
function _ho_z(q::_HoSystem; lag=nothing, cur=nothing, lead=nothing, exo=nothing)
    parts = [p for p in (lag, cur, lead, exo) if p !== nothing]
    T = promote_type(map(eltype, parts)...)
    n = q.n
    z = zeros(T, 3n + q.nu, size(parts[1], 2))
    lag === nothing || (z[q.s, :] = lag)
    cur === nothing || (z[n+1:2n, :] = cur)
    lead === nothing || (z[2n+1:3n, :] = lead)
    exo === nothing || (z[3n+1:3n+q.nu, :] = exo)
    z
end
function _ho_AB(q::_HoSystem, g1, gx)
    n = q.n
    A = g1[:, n+1:2n]
    B = g1[:, 2n+1:3n]
    A[:, q.s] = A[:, q.s] + B * gx
    A, B
end
_ho_f(q, r, c) = c == 'x' ? r["ghx"][q.s, :] : r["ghu"][q.s, :]
function _ho_lowest(q::_HoSystem, r)
    x, u, s = r["ghx"], r["ghu"], q.s
    zx = _ho_z(q; lag=Matrix{Float64}(I, q.ns, q.ns), cur=x, lead=x * x[s, :])
    zu = _ho_z(q; cur=u, lead=x * u[s, :], exo=Matrix{Float64}(I, q.nu, q.nu))
    zx, zu
end
"Left-hand sides of the equations of ghxx, ghxu, ghuu, ghs2 (those in `want`)."
function _ho_order2(q::_HoSystem, g1, G2, r, Sigma, want)
    A, B = _ho_AB(q, g1, r["ghx"])
    zx, zu = _ho_lowest(q, r)
    out = Dict{String,Matrix}()
    for name in want
        if name == "ghs2"
            up = _ho_z(q; lead=r["ghu"])
            out[name] = (A + B) * r[name] + (G2(up, up) + B * r["ghuu"]) * vec(Sigma)[:, :]
            continue
        end
        a, b = _HO_COLS[name]
        out[name] = A * r[name] + B * _kmul(r["ghxx"], _ho_f(q, r, a), _ho_f(q, r, b)) + G2(a == 'x' ? zx : zu, b == 'x' ? zx : zu)
    end
    out
end
"Left-hand sides of the equations of ghxxx ... ghuss."
function _ho_order3(q::_HoSystem, g1, G2, G3, r, Sigma, want)
    A, B = _ho_AB(q, g1, r["ghx"])
    s, x = q.s, r["ghx"]
    zx, zu = _ho_lowest(q, r)
    zz(c) = c == 'x' ? zx : zu
    sz(c) = c == 'x' ? q.ns : q.nu
    f = Dict(c => _ho_f(q, r, c) for c in "xu")
    second = Dict("xx" => r["ghxx"], "xu" => r["ghxu"], "uu" => r["ghuu"], "ux" => _kperm(r["ghxu"], (q.ns, q.nu), (2, 1)))
    Bxx = B * r["ghxx"]
    z2 = Dict{String,Any}()
    zsecond(k) = get!(() -> _ho_z(q; cur=second[k], lead=_kmul(r["ghxx"], f[k[1]], f[k[2]]) + x * second[k][s, :]), z2, k)
    # g2 (z_a (x) z_bc) + fyp ghxx (gh_a (x) gh_bc)
    pair(a, bc) = G2(zz(a), zsecond(bc)) + _kmul(Bxx, f[a], second[bc][s, :])
    out = Dict{String,Matrix}()
    for name in want
        c = _HO_COLS[name]
        length(c) == 3 || continue
        a, b, d = c
        t = A * r[name] + B * _kmul(r["ghxxx"], f[a], f[b], f[d]) + G3(zz(a), zz(b), zz(d))
        t = t + pair(a, string(b, d)) + _kperm(pair(b, string(a, d)), (sz(b), sz(a), sz(d)), (2, 1, 3)) +
            _kperm(pair(d, string(a, b)), (sz(d), sz(a), sz(b)), (2, 3, 1))
        out[name] = t
    end
    any(k -> length(_HO_COLS[k]) == 1, want) || return out
    ss = r["ghs2"]
    zss = _ho_z(q; cur=ss, lead=ss + x * ss[s, :])
    up, upup = _ho_z(q; lead=r["ghu"]), _ho_z(q; lead=r["ghuu"])
    Iu = Matrix{Float64}(I, q.nu, q.nu)
    for name in want
        c = _HO_COLS[name]
        length(c) == 1 || continue
        a = c[1]
        m = sz(a)
        zup = _ho_z(q; lead=_kmul(r["ghxu"], f[a], Iu))                            # a (x) u'
        t = A * r[name] + B * (r["ghxss"] * f[a]) + _kmul(Bxx, f[a], ss[s, :]) + G2(zz(a), zss)
        F = G3(zz(a), up, up)
        w = G2(zup, up)                                                             # a (x) u1 (x) u2
        # the second order of the two shocks; Dynare's permutation P_uu_u shifts all three indices round instead
        other = name == "ghuss" && q.nu > 1 && dynare_bug("ident-ghuss-derivative-permutation", q.replicate) ?
                _kperm(w, (m, q.nu, q.nu), (2, 3, 1)) : _kperm(w, (m, q.nu, q.nu), (1, 3, 2))
        F = F + w + other + G2(zz(a), upup) + B * _kmul(r["ghxuu"], f[a], Iu, Iu)
        out[name] = t + reshape(reshape(permutedims(reshape(F, q.n, q.nu^2, m), (1, 3, 2)), q.n * m, q.nu^2) * vec(Sigma), q.n, m)
    end
    out
end

"`A X + B X (f (x) ... (x) f) = -D` for ghxx, ghxxx and ghxss, `A X = -D` for the others and `(A + B) X = -D` for ghs2."
function _ho_solve(A, B, f, name, D::Matrix{Float64}, luA, luAB)
    k = length(_HO_COLS[name])
    if name in ("ghxx", "ghxxx", "ghxss")
        size(f, 1) == 0 && return -D
        return _gensylv(k, A, B, f, -D)
    end
    -(name == "ghs2" ? luAB \ D : luA \ D)
end
"`gensylv(k, A, B, C, D)`: `A X + B X (C (x) ... (x) C) = D` (Dynare's MEX file; a dense system where it is not available)."
function _gensylv(k::Int, A::Matrix{Float64}, B::Matrix{Float64}, C::Matrix{Float64}, D::Matrix{Float64})
    all(isfinite, D) || return fill(NaN, size(D))
    mex_available() && return Matrix{Float64}(mex_call("gensylv", 1, k, A, B, C, D)[1])
    K = C
    for _ in 2:k
        K = kron(K, C)
    end
    n = size(A, 1)
    reshape((kron(Matrix{Float64}(I, size(K, 1), size(K, 1)), A) + kron(K', B)) \ vec(D), n, :)
end

# ------------------------------------------------------------------------------------------------ the model's derivatives
"The values of the model's derivatives of order `k` on dual numbers (the entries of `dynamic_sparse_derivs`)."
function _id_dual_derivs(m::Model, k::Int, yy::Vector{_IdDual}, x::Vector{_IdDual}, p::Vector{_IdDual}, ss::Vector{_IdDual})
    f = m.fns
    tt, g, len = k == 1 ? (f.dyn_g1_tt, f.dyn_g1, length(f.g1_rows)) : k == 2 ? (f.dyn_g2_tt, f.dyn_g2, size(f.g2_idx, 1)) : (f.dyn_g3_tt, f.dyn_g3, size(f.g3_idx, 1))
    g === nothing && throw(IdentificationError("the derivatives of order $k of the model were not computed by the preprocessor"))
    T = zeros(_IdDual, max(sum(f.dyn_tmp[1:k+1]), 1))
    v = zeros(_IdDual, len)
    try
        Base.invokelatest(tt, T, yy, x, p, ss)
        Base.invokelatest(g, T, v, yy, x, p, ss)
    catch e
        e isa DomainError || rethrow()
        throw(IdentificationError("a derivative of the model is undefined at this point (domain error)"))
    end
    v
end

"`fjaco.m` on `[Yss; g1; g2; g3]`: the steady state and the values of the model's derivatives, two-sided differences."
function _ho_finite_differences(m::Model, indpmodel, params, x, order; dynatol_x=_line_dynatol_x(m))
    dys = zeros(m.n_endo, length(indpmodel))
    dg = Vector{Vector{Float64}}[]
    for (j, jp) in enumerate(indpmodel)
        h = dynatol_x * max(abs(params[jp]), 1.0)
        a, b = params[jp] + h, params[jp] - h
        v = map((a, b)) do t
            p = copy(params); p[jp] = t
            ys, pp = steady_state(m; params=p)
            ys, pp = Vector{Float64}(ys), Vector{Float64}(pp)
            [ys, (Vector{Float64}(dynamic_sparse_derivs(m, k, repeat(ys, 3), x, pp, ys)[3]) for k in 1:order)...]
        end
        d = [(p .- q) ./ (a - b) for (p, q) in zip(v...)]
        dys[:, j] = d[1]
        push!(dg, d[2:end])
    end
    dys, dg
end

# ------------------------------------------------------------------------------------------------ the derivatives
"The entries of dSigma_e of calibrated covariances are zero for the parameters of the standard deviations (they stay where they are)."
function _ho_hold_covariances!(D::Dict{Symbol,Any}, pairs, ghu)
    for (i, k) in enumerate(D[:indpstderr])
        moved = [(a, b) for (a, b) in pairs if a != b && k in (a, b)]
        isempty(moved) && continue
        for (a, b) in moved
            D[:dSigma_e][a, b, i] = D[:dSigma_e][b, a, i] = 0.0
        end
        D[:dOm][:, :, i] = ghu * D[:dSigma_e][:, :, i] * ghu'
    end
    D
end

"""
    solution_derivatives(m, dr, Sigma_e, ys, params, indpmodel, indpstderr, indpcorr; order=1, mode=0, rules=nothing, held=[], replicate=false)

`DERIVS` of get_perturbation_params_derivs.m (without `d2flag`) at the solution `dr` (Dynare's layout, decision-rule order) computed at
`params`, as a Dict: `:dYss`, `:dSigma_e`, `:dghx` ... `:dghuss`, `:dOm`, the parameters on the last axis (standard deviations, correlations,
model parameters).  `held`: pairs of shocks whose covariance is calibrated and stays where it is when a standard deviation moves (Dynare moves it
as if the correlation were fixed).  `rules(params, Sigma_e) -> dr` solves the model, steady state included (only `mode = -1` calls it).
"""
function solution_derivatives(m::Model, dr, Sigma_e, ys, params, indpmodel, indpstderr, indpcorr; order::Int=1, mode::Int=0, rules=nothing,
                              held=Tuple{Int,Int}[], replicate::Bool=false, qz_criterium=nothing, dynatol_x=_line_dynatol_x(m))
    Sigma = Matrix{Float64}(Sigma_e); ys = Vector{Float64}(ys); params = Vector{Float64}(params)
    base = _id_params_derivs(m, indpmodel, indpstderr, indpcorr, Sigma, ys, params; numerical=mode < 0, kron=mode == 1 && order == 1, qz_criterium=qz_criterium, dynatol_x=dynatol_x)
    base[:n_shock_params] = length(indpstderr) + length(indpcorr)
    isempty(held) || _ho_hold_covariances!(base, held, base[:ghu])
    if mode == -1
        return _ho_all_numerical!(base, m, dr, Sigma, order, params, dynatol_x, rules)
    end
    order == 1 && return base
    _ho_higher!(base, m, dr, Sigma, order, params, ys, mode, dynatol_x, replicate)
end

"`analytic_derivation_mode = -1`: `fjaco` on the solution."
function _ho_all_numerical!(out, m, dr, Sigma, order, params, dynatol_x, rules)
    names = _ho_names(order)
    n0, ntot = out[:n_shock_params], size(out[:dSigma_e], 3)
    isd, ico, ipar = out[:indpstderr], out[:indpcorr], out[:indpmodel]
    sd = _id_sqrt.(diag(Sigma))
    corr = Sigma ./ (sd * sd')
    corr[.!isfinite.(corr)] .= 0.0
    corr[diagind(corr)] .= 1.0
    x0 = vcat(sd[isd], Float64[Sigma[i, j] / (sd[i] * sd[j]) for (i, j) in ico], params[ipar])
    function at(j, v)
        p, s, c = copy(params), copy(sd), copy(corr)
        if j <= length(isd)
            s[isd[j]] = v
        elseif j <= n0
            a, b = ico[j-length(isd)]
            c[a, b] = c[b, a] = v
        else
            p[ipar[j-n0]] = v
        end
        S = (s * s') .* c
        d = rules(p, S)
        Any[S, (d[k] for k in names)...]
    end
    for (i, k) in enumerate(["Sigma_e"; names])
        out[Symbol("d", k)] = zeros((k == "Sigma_e" ? size(Sigma) : k == "ghs2" ? (length(dr[k]),) : size(dr[k]))..., ntot)
    end
    for (j, v) in enumerate(x0)
        h = dynatol_x * max(abs(v), 1.0)
        a, b = v + h, v - h
        up, dn = at(j, a), at(j, b)
        for (i, k) in enumerate(["Sigma_e"; names])
            D = out[Symbol("d", k)]
            selectdim(D, ndims(D), j) .= (up[i] .- dn[i]) ./ (a - b)
        end
    end
    ghu = Matrix{Float64}(dr["ghu"])
    for j in 1:ntot
        if j <= n0
            out[:dOm][:, :, j] = ghu * out[:dSigma_e][:, :, j] * ghu'
        else
            t = out[:dghu][:, :, j] * Sigma * ghu'
            out[:dOm][:, :, j] = t + t'
        end
    end
    if order > 1
        x = exo_steady(m)
        ys = Vector{Float64}(dr["ys"])
        out[:model_derivatives] = (Any[dynamic_sparse_derivs(m, k, repeat(ys, 3), x, params, ys) for k in 1:order],
                                   _ho_finite_differences(m, ipar, params, x, order; dynatol_x)[2])
    end
    out
end

function _ho_higher!(out, m::Model, dr, Sigma, order, params, ys, mode, dynatol_x, replicate)
    n, nu = m.n_endo, m.n_exo
    ov, st, _ = dr_ordering(m.lead_lag_incidence)
    ns = length(st)
    inv_ = invperm(ov)
    q = _HoSystem(n, nu, collect(Int, st), ns, replicate)
    nz = 3n + nu
    x = Vector{Float64}(exo_steady(m))
    y3 = repeat(ys, 3)
    names = _ho_names(order)
    r = Dict{String,Matrix{Float64}}(k => reshape(Matrix{Float64}(reshape(Float64.(dr[k]), n, :)), n, :)[inv_, :] for k in names)
    g = Any[dynamic_sparse_derivs(m, k, y3, x, params, ys) for k in 1:order]
    kept = get!(() -> Dict{Int,_HoTensor}(), m.cache, :ho_tensors)::Dict{Int,_HoTensor}         # the positions are the model's
    T = Dict(k => get!(() -> _HoTensor(g[k][1], g[k][2], n, nz), kept, k) for k in 2:order)
    rows1, cols1 = g[1][1], vec(g[1][2])
    dense(v::Vector{E}) where {E} = (M = zeros(E, n, nz); for e in eachindex(v); M[rows1[e], cols1[e]] = v[e]; end; M)
    g1 = dense(Vector{Float64}(g[1][3]))
    n0, nm, ntot = out[:n_shock_params], length(out[:indpmodel]), size(out[:dSigma_e], 3)
    vals = Vector{Float64}[Vector{Float64}(t[3]) for t in g]
    # total derivatives of the model's derivatives
    dvals = if mode == -2
        _ho_finite_differences(m, out[:indpmodel], params, x, order; dynatol_x)[2]
    else
        dys = out[:dYss][inv_, :]
        map(1:nm) do j
            jp = out[:indpmodel][j]
            pd = _IdDual[_IdDual(params[i], i == jp ? 1.0 : 0.0) for i in eachindex(params)]
            sd = _IdDual[_IdDual(ys[i], dys[i, j]) for i in 1:n]
            yd, xd = repeat(sd, 3), _IdDual.(x, 0.0)
            Vector{Float64}[_id_der.(_id_dual_derivs(m, k, yd, xd, pd, sd)) for k in 1:order]
        end
    end
    # entries (rows; columns in the order y(-1), y, y(+1), shocks) and values of g1, g2[, g3], and the values' total derivatives by parameter
    out[:model_derivatives] = (g, dvals)
    A, B = _ho_AB(q, g1, r["ghx"])
    luA, luAB = lu(A), lu(A + B)
    f = r["ghx"][st, :]
    for k in names[3:end]
        out[Symbol("d", k)] = zeros(n, size(r[k], 2), ntot)
    end
    ih = 1im * _HO_STEP
    zero_ = [zeros(length(v)) for v in vals]
    for j in 1:ntot
        dv = j > n0 ? dvals[j-n0] : zero_
        g1c = dense(vals[1] .+ ih .* dv[1])
        gv = [vals[k] .+ ih .* dv[k] for k in 1:order]
        G2 = (z...) -> T[2](gv[2], z...)
        G3 = order > 2 ? ((z...) -> T[3](gv[3], z...)) : nothing
        Sc = Sigma .+ ih .* out[:dSigma_e][:, :, j]
        c = Dict{String,Matrix{ComplexF64}}(k => Matrix{ComplexF64}(v) for (k, v) in r)
        for k in ("ghx", "ghu")
            c[k] = r[k] .+ ih .* out[Symbol("d", k)][:, :, j][inv_, :]
        end
        # solve for the derivative of rule k and carry it along from now on
        absorb(res) = for (k, R) in res
            d = _ho_solve(A, B, f, k, imag.(R) ./ _HO_STEP, luA, luAB)
            c[k] = r[k] .+ ih .* d
            out[Symbol("d", k)][:, :, j] = d[ov, :]
        end
        if j <= n0                                   # only Sigma_e moves: ghs2, ghxss, ghuss
            absorb(_ho_order2(q, g1c, G2, c, Sc, ("ghs2",)))
            order > 2 && for k in ("ghxss", "ghuss"); absorb(_ho_order3(q, g1c, G2, G3, c, Sc, (k,))); end
            continue
        end
        # the rule in x alone enters the equations of the others; ghs2 needs ghuu, ghxss needs ghxuu, ghuss needs ghxss
        for group in (("ghxx",), ("ghxu", "ghuu"), ("ghs2",))
            absorb(_ho_order2(q, g1c, G2, c, Sc, group))
        end
        order > 2 && for group in (("ghxxx",), ("ghxxu", "ghxuu", "ghuuu"), ("ghxss",), ("ghuss",))
            absorb(_ho_order3(q, g1c, G2, G3, c, Sc, group))
        end
    end
    out[:dghs2] = out[:dghs2][:, 1, :]
    out
end

# ------------------------------------------------------------------------------------------------ statement for statement, order 2 (Octave mode)
"""
`fjaco.m` on the 'dynamic_model' output of get_perturbation_params_derivs_numerical_objective.m: `(dys, dg1, dg2)`, the last a vector by parameter of
Dict((equation, var1, var2) => value) in legacy columns.
"""
function _ad_finite_differences(m::Model, indpmodel, params, order; dynatol_x=_line_dynatol_x(m))
    x = Vector{Float64}(exo_steady(m))
    leg = _ad_legacy_cols(m)
    n = m.n_endo
    d, dv = _ho_finite_differences(m, indpmodel, params, x, order; dynatol_x)
    dys = zeros(n, length(params))
    dys[:, indpmodel] = d
    nz = maximum(leg)
    dg1 = zeros(n, nz, length(indpmodel))
    r1, c1, _ = dynamic_sparse_derivs(m, 1, zeros(3n) .+ NaN, x, params, zeros(n) .+ NaN)
    for j in eachindex(indpmodel), k in eachindex(r1)
        dg1[r1[k], leg[c1[k, 1]], j] = dv[j][1][k]
    end
    dg2 = Dict{NTuple{3,Int},Float64}[]
    if order > 1
        r2, c2, _ = dynamic_sparse_derivs(m, 2, zeros(3n) .+ NaN, x, params, zeros(n) .+ NaN)
        for j in eachindex(indpmodel)
            push!(dg2, Dict{NTuple{3,Int},Float64}())
            for k in eachindex(r2)
                a, b, v = leg[c2[k, 1]], leg[c2[k, 2]], dv[j][2][k]
                dg2[j][(Int(r2[k]), a, b)] = v; dg2[j][(Int(r2[k]), b, a)] = v
            end
        end
    end
    (dys=dys, dg1=dg1, dg2=dg2)
end

"""
`dg2 = reshape(g3, ...)*dyy0ex0(:, indpmodel)` (Octave's sparse product: the variables in ascending order) plus `g2p`, as one
Dict((equation, var1, var2) => value) in legacy columns per selected parameter.
"""
function _ad_model_dg2(m::Model, ys, params, dys, indpmodel)
    lli, n = m.lead_lag_incidence, m.n_endo
    leg = _ad_legacy_cols(m)
    yy0 = count(!=(0), lli)
    x, y3n = Vector{Float64}(exo_steady(m)), repeat(ys, 3)
    Ivar = zeros(Int, yy0)
    for c in 1:3, v in 1:n
        lli[v, c] != 0 && (Ivar[lli[v, c]] = v)
    end
    r3, c3, v3 = dynamic_sparse_derivs(m, 3, y3n, x, params, ys)
    g3 = Dict{NTuple{3,Int},Vector{Tuple{Int,Float64}}}()
    for q in eachindex(r3)
        v3[q] == 0 && continue
        l = (leg[c3[q, 1]], leg[c3[q, 2]], leg[c3[q, 3]])
        for (a, b, k) in unique(permutations3(l))
            k <= yy0 && push!(get!(() -> Tuple{Int,Float64}[], g3, (Int(r3[q]), a, b)), (k, v3[q]))
        end
    end
    foreach(sort!, values(g3))
    g2p = _ad_param_eval(m, :dynamic, "g2p", y3n, x, params, ys; dys=dys)
    map(indpmodel) do p
        d = Dict{NTuple{3,Int},Float64}()
        for (key, lst) in g3
            s = 0.0
            for (k, v) in lst
                w = dys[Ivar[k], p]
                w != 0.0 && (s = s + v * w)
            end
            s != 0.0 && (d[key] = s)
        end
        for r in axes(g2p, 1)
            Int(g2p[r, 4]) == p || continue
            e, a, b = Int(g2p[r, 1]), leg[Int(g2p[r, 2])], leg[Int(g2p[r, 3])]
            for key in unique(((e, a, b), (e, b, a)))
                d[key] = get(d, key, 0.0) + g2p[r, 5]
            end
        end
        d
    end
end

"""
The part of get_perturbation_params_derivs.m for order 2 (modes 0 and -2), statement by statement.  `D`: the result of `_ad_perturbation_params_derivs`; `dr`:
`ghxx`, `ghxu`, `ghuu`, `ghs2`; `dg2`: `_ad_model_dg2` or the finite differences.  Returns `(; dghxx, dghxu, dghuu, dghs2)` with the parameters last.
"""
function _ad_second_order_derivs(m::Model, D, dr, ys, params, ghx, ghu, Sigma_e, indpmodel, nshock::Int, dg2; o::_ADOps=_ad_ops())
    lli, n, nexo = m.lead_lag_incidence, m.n_endo, m.n_exo
    order_var, _, cnt = dr_ordering(lli)
    nstatic, ns, nsfwrd = cnt.nstatic, cnt.npred + cnt.nboth, cnt.nboth + cnt.nfwrd
    st = nstatic .+ (1:ns)
    yy0 = ns + n + nsfwrd
    nz = yy0 + nexo
    leg = _ad_legacy_cols(m)
    klag, kcurr, klead = lli[order_var, 1], lli[order_var, 2], lli[order_var, 3]
    cur, lead = findall(!=(0), kcurr), findall(!=(0), klead)
    jlead = klead[lead]
    nm = length(indpmodel)
    g1, dg1, A, B, dA, invA = D.g1, D.dg1, D.A, D.B, D.dA, D.invA
    dghx, dghu = D.dghx[:, :, nshock+1:end], D.dghu[:, :, nshock+1:end]
    ghx = Matrix{Float64}(ghx); ghu = Matrix{Float64}(ghu)
    mat(k) = Matrix{Float64}(reshape(Float64.(dr[k]), n, :))
    ghxx, ghxu, ghuu, ghs2 = mat("ghxx"), mat("ghxu"), mat("ghuu"), mat("ghs2")
    kyy0 = Int[v for v in vec(lli[order_var, :]) if v != 0]
    kall = [kyy0; yy0 .+ (1:nexo)]
    r2, c2, v2 = dynamic_sparse_derivs(m, 2, repeat(ys, 3), Vector{Float64}(exo_steady(m)), params, ys)
    g2 = Dict{NTuple{3,Int},Float64}()
    for q in eachindex(r2)
        a, b = leg[c2[q, 1]], leg[c2[q, 2]]
        g2[(Int(r2[q]), a, b)] = v2[q]; g2[(Int(r2[q]), b, a)] = v2[q]
    end
    # H(:, k2yy0ex0(ord, ord)) as a sparse matrix
    function cut(terms, ord)
        K = length(ord)
        pos = zeros(Int, nz); pos[ord] = 1:K
        I_, J_, V_ = Int[], Int[], Float64[]
        for ((e, a, b), w) in terms
            (pos[a] > 0 && pos[b] > 0 && w != 0) || continue
            push!(I_, e); push!(J_, pos[a] + K * (pos[b] - 1)); push!(V_, w)
        end
        sparse(I_, J_, V_, n, K * K)
    end
    H = Dict(k => (cut(g2, ord), [cut(d, ord) for d in dg2]) for (k, ord) in ((:yy, kyy0), (:all, kall), (:lead, jlead)))
    use_mex = mex_available()
    shbk(S, Bm...) = use_mex ? mex_call("sparse_hessian_times_B_kronecker_C", 1, S, Bm..., 1)[1] : _dense_hessian_kron(S, Bm...)
    abk(Am, Bm...) = use_mex ? mex_call("A_times_B_kronecker_C", 1, Am, Bm...)[1] : _kmul(Am, (length(Bm) == 1 ? (Bm[1], Bm[1]) : Bm)...)
    mt(a, b) = _mul(o, a, b)
    ghx_, ghu_, ghxp, ghup, g1p = ghx[st, :], ghu[st, :], ghx[lead, :], ghu[lead, :], g1[:, jlead]
    zx = vcat(Matrix{Float64}(I, ns, ns), ghx[cur, :], mt(ghxp, ghx_), zeros(nexo, ns))
    zu = vcat(zeros(ns, nexo), ghu[cur, :], mt(ghxp, ghu_), Matrix{Float64}(I, nexo, nexo))
    dB = zeros(n, n, nm)
    dB[:, n-length(jlead)+1:n, :] = dg1[:, jlead, :]
    invS = _inv(o, A + B)
    dS = dA + dB
    G_x_x = kron(ghx_, ghx_)
    dzx = zeros(size(zx)..., nm)
    dRHS = zeros(n, ns * ns, nm)
    zxy = zx[1:yy0, :]
    for jp in 1:nm
        dx = dghx[:, :, jp]
        dzx[:, :, jp] = vcat(zeros(ns, ns), dx[cur, :], mt(dx[lead, :], ghx_) + mt(ghxp, dx[st, :]), zeros(nexo, ns))
        H0, dH = H[:yy][1], H[:yy][2][jp]
        dz = dzx[1:yy0, :, jp]
        r = shbk(dH, zxy) + shbk(H0, dz, zxy) + shbk(H0, zxy, dz)
        dG = kron(dx[st, :], ghx_) + kron(ghx_, dx[st, :])
        dRHS[:, :, jp] = -(r + mt(dA[:, :, jp], ghxx) + mt(mt(dB[:, :, jp], ghxx), G_x_x) + mt(mt(B, ghxx), dG))
    end
    dghxx = _ad_sylvester3(o, A, B, G_x_x, dRHS)
    flag, icount = 1, 0
    while flag != 0 && icount < 4
        dghxx, flag = _ad_sylvester3a(o, dghxx, A, B, G_x_x, dRHS)
        icount += 1
    end
    abc_xu, abc_uu = abk(ghxx, ghx_, ghu_), abk(ghxx, ghu_)
    RHSs2 = shbk(H[:lead][1], ghup)
    RHSs2 = RHSs2 + mt(g1p, ghuu[lead, :])
    dghxu, dghuu, dghs2 = zeros(n, ns * nexo, nm), zeros(n, nexo * nexo, nm), zeros(n, nshock + nm)
    vS = reshape(Matrix{Float64}(Sigma_e), :, 1)
    for jp in 1:nm
        dx, du, dxx = dghx[:, :, jp], dghu[:, :, jp], dghxx[:, :, jp]
        dzu = vcat(zeros(ns, nexo), du[cur, :], mt(dx[lead, :], ghu_) + mt(ghxp, du[st, :]), zeros(nexo, nexo))
        H0, dH = H[:all][1], H[:all][2][jp]
        r = shbk(dH, zx, zu) + shbk(H0, dzx[:, :, jp], zu) + shbk(H0, zx, dzu)
        a = abk(dxx, ghx_, ghu_) + abk(ghxx, dx[st, :], ghu_) + abk(ghxx, ghx_, du[st, :])
        dghxu[:, :, jp] = mt(-invA, mt(dA[:, :, jp], ghxu) + r + mt(dB[:, :, jp], abc_xu) + mt(B, a))
        r = shbk(dH, zu) + shbk(H0, dzu, zu) + shbk(H0, zu, dzu)
        a = abk(dxx, ghu_) + abk(ghxx, du[st, :], ghu_) + abk(ghxx, ghu_, du[st, :])
        dghuu[:, :, jp] = mt(-invA, mt(dA[:, :, jp], ghuu) + r + mt(dB[:, :, jp], abc_uu) + mt(B, a))
        H0, dH = H[:lead][1], H[:lead][2][jp]
        r = shbk(dH, ghup) + shbk(H0, du[lead, :], ghup) + shbk(H0, ghup, du[lead, :])
        r = r + mt(dg1[:, jlead, jp], ghuu[lead, :]) + mt(g1p, dghuu[lead, :, jp])
        dghs2[:, nshock+jp] = mt(-invS, mt(dS[:, :, jp], ghs2) + mt(r, vS))
    end
    for jp in 1:nshock
        dghs2[:, jp] = mt(mt(-invS, RHSs2), reshape(D.dSigma_e[:, :, jp], :, 1))
    end
    pad(v) = cat(zeros(size(v, 1), size(v, 2), nshock), v; dims=3)
    (dghxx=pad(dghxx), dghxu=pad(dghxu), dghuu=pad(dghuu), dghs2=dghs2)
end
