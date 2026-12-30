# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Heterogeneous agents: matlab/+heterogeneity/solve.m of Dynare 7.2 (Copyright (C) 2025-2026 Dynare Team, author Normann Rion,
# GPL-3.0-or-later), ported from pydyn/heterogeneity/solve.py, modified in 2026. The first-order solution in the sequence space (Auclert,
# Bardóczy, Rognlie and Straub 2021):
# 1. the responses of the policies to news about each aggregate input, 0 to T-1 periods ahead, backwards in time; with each the change of
#    the aggregates (curlyYs) and of the distribution (curlyDs). Dynare keeps the responses of all variables at all horizons in one array;
#    here one horizon is kept, and only the variables that matter (states, summed variables, variables with a lead);
# 2. the expectations of the summed variables t periods ahead, the "fake news" matrices F = expectations' * curlyDs, and J_ha, their sums
#    along the diagonals;
# 3. the aggregate equations stacked over T periods, G = -(derivatives by the endogenous) \ (derivatives by the shocks). In Octave mode
#    the full matrix is factorised as Dynare does; the default mode first substitutes the variables whose own block is a multiple of the
#    identity, which leaves a small dense system.

"A(:, :, i) \\ B(:, :, i) for all pages."
function _het_pages(A::Array{Float64,3}, B::Array{Float64,3}, exact::Bool)
    n = size(A, 3)
    X = similar(B)
    if exact
        for i in 1:n
            X[:, :, i] = omldivide(A[:, :, i], B[:, :, i])
        end
        return X
    end
    m, k = size(A, 1), size(B, 2)
    a, b = zeros(m, m), zeros(m, k)
    for i in 1:n
        @views a .= A[:, :, i]
        @views b .= B[:, :, i]
        F = lu!(a; check=false)
        if issuccess(F)
            ldiv!(F, b)
        else
            b .= pinv(A[:, :, i]) * B[:, :, i]
        end
        @views X[:, :, i] .= b
    end
    X
end

"A(:, :, i) * B(:, :, i)"
function _het_product!(P::Matrix{Float64}, A::Array{Float64,3}, B::Array{Float64,3}, i::Int)
    @inbounds for c in axes(P, 2), r in axes(P, 1)
        s = 0.0
        for l in axes(A, 2); s += A[r, l, i] * B[l, c, i]; end
        P[r, c] = s
    end
    P
end

"(curlyYs T x N_Y x N_Ix, curlyDs T x N_om x N_Y, F T x T x N_Y x N_Ix)"
function _het_agents(H::HetContext, A::HetArrays, T::Int)
    nh, Mu, dF = H.nh, A.Mu, A.dF
    exact = octave_exact()
    n = 3nh + H.nx
    inputs = sort!(unique(Int[c for c in H.g1_col if n < c <= n + 3 * H.n_agg + H.n_exo]))
    ny, st = length(inputs), H.state_var
    ix = Int[a[1] == "sum" ? a[3] : 0 for a in H.aggregates]
    any(==(0), ix) && merr("heterogeneity_solve: only SUM() is implemented as an aggregation operator")
    # two states or more, and a choice at the last grid point (its weight on the point below is zero): Dynare loses the slope there
    top = size(A.pol_w, 2) > 1 && any(iszero, A.pol_w) && !dynare_bug("het-top-of-grid-derivative", _model_replicate_bugs(H.model))
    Ex = _het_expected_dx(A.x_bar, A.pol_ind, A.pol_w, A.pol_inv_h, Mu, A.pol_dims, top)
    lead = dF[:, 2nh+1:3nh, :]
    f = dF[:, nh+1:2nh, :]
    Npt = size(dF, 3)
    prod_ = zeros(nh, length(st))
    for i in 1:Npt
        exact ? (prod_ = omtimes(lead[:, :, i], Ex[:, :, i])) : _het_product!(prod_, lead, Ex, i)
        for (k, s) in enumerate(st), r in 1:nh
            f[r, s, i] += prod_[r, k]
        end
    end
    leads = Int[l for l in 1:nh if any(!iszero, view(lead, :, l, :))]
    keep = sort!(unique(Int[st; ix; leads]))
    Z = _het_pages(f, cat(lead[:, leads, :], dF[:, inputs, :]; dims=2), exact)
    Z .= .-Z
    at = Dict(v => i for (i, v) in enumerate(keep))
    Nom = A.Nom
    cY, cD = zeros(T, ny, length(ix)), Array{Float64,3}(undef, T, Nom, ny)
    idx, beta = exact ? (Int32[], Float64[]) : _het_corners(A.pol_ind, A.pol_w, A.pol_dims)
    if ny > 0
        cF = Z[keep, 1:length(leads), :]
        x = Z[keep, length(leads)+1:end, :]
        _het_backward!(exact, cD, cY, Int[at[v] for v in leads], cF, x, idx, beta, Mu, A.Phi_e, A.same_grid ? nothing : A.Phi,
                       Int[at[v] for v in st], Int[at[v] for v in ix], A.hist, A.d_ind, A.d_w, A.d_inv_h, A.d_dims, top)
    end
    F = Array{Float64,4}(undef, T, T, ny, length(ix))
    idx, beta = _het_corners(A.d_ind, A.d_w, A.d_dims)
    E = Array{Float64,3}(undef, Nom, T - 1, length(ix))
    Y, e = zeros(Nom), zeros(Nom)
    for (j, v) in enumerate(ix)
        e0 = A.d_x_bar[v, :]
        for s in 1:T-1
            if s > 1
                _het_expected_y!(e, Y, A.Ne, idx, beta, Mu, e0)
                copyto!(e0, e)
            end
            mean_ = _het_seq(e0) / Nom
            e0 .-= mean_
            E[:, s, j] = e0
        end
    end
    for j in 1:length(ix)
        F[1, :, :, j] = cY[:, :, j]
        Ej = exact ? E[:, :, j] : @view(E[:, :, j])
        for i in 1:ny
            Di = exact ? cD[:, :, i] : @view(cD[:, :, i])
            if exact
                M = Matrix{Float64}(undef, T - 1, T)
                _het_seq_product!(M, Ej, Di)
                F[2:end, :, i, j] = M
            else
                mul!(view(F, 2:T, :, i, j), transpose(Ej), transpose(Di))
            end
        end
    end
    cY, cD, F
end

"compute_heterogeneous_jacobian: every element plus the one before it on its diagonal."
function _het_ha_jacobian(F::Array{Float64,4})
    J = copy(F)
    @inbounds for t in 2:size(J, 1), k in axes(J, 4), i in axes(J, 3)
        for s in 2:size(J, 2)
            J[t, s, i, k] += J[t-1, s-1, i, k]
        end
    end
    J
end

"A dense block of the stacked matrix from the agents: added to the columns `at+1 : at+size(B, 2)` of the block (r, c)."
struct HetDense
    r::Int
    c::Int
    B::Matrix{Float64}
    at::Int
end

"""
The stacked aggregate equations: for each pair (equation, variable) the numbers on the main diagonal, the one below (lag) and the one
above (lead), and the dense blocks of the agents.
"""
struct HetAggregate
    T::Int
    n::Int
    m::Int
    lag::Matrix{Float64}
    cur::Matrix{Float64}
    lead::Matrix{Float64}
    shocks::Matrix{Float64}
    dense::Vector{HetDense}
    dense_x::Vector{HetDense}
end

function HetAggregate(H::HetContext, A::HetArrays, indices, J::Array{Float64,4}, T::Int)
    n, dG = H.n_agg, Matrix(A.dG)
    row = Int[e for (t, e) in H.aux_vars if t == 14]
    Y = indices["Y"]["ind_in_dG"]
    at = Dict(k => Int.(_het_vector(Y[k])) for k in ("lag", "current", "lead", "exo"))
    have = Set(v for v in 1:size(H.lead_lag, 2) if H.lead_lag[1, v] != 0)
    dense, dense_x = HetDense[], HetDense[]
    for (i, r) in enumerate(row)
        k = 1
        for v in at["lag"]
            !(v in have) && dynare_bug("het-lagged-input-stops", _model_replicate_bugs(H.model)) && merr("index (0,_): subscripts must be either integers 1 to (2^63)-1 or logicals (Dynare stops here because " *
                "$(H.agg_names[v]) has a lag in the agents' equations and in no aggregate equation; add the equation $(H.agg_names[v])_lag = " *
                "$(H.agg_names[v])(-1) to the model block and use $(H.agg_names[v])_lag)")
            push!(dense, HetDense(r, v, -J[:, 2:end, k, i], 0))
            k += 1
        end
        for v in at["current"]
            push!(dense, HetDense(r, v, -J[:, :, k, i], 0))
            k += 1
        end
        for v in at["lead"]
            push!(dense, HetDense(r, v, -J[:, 1:end-1, k, i], 1))
            k += 1
        end
        for v in at["exo"]
            push!(dense_x, HetDense(r, v, -J[:, :, k, i], 0))
            k += 1
        end
    end
    HetAggregate(T, n, H.n_exo, dG[:, 1:n], dG[:, n+1:2n], dG[:, 2n+1:3n], dG[:, 3n+1:end], dense, dense_x)
end

"The T x T block of the aggregate equation r and the variable c, without the agents."
function _het_band(S::HetAggregate, r, c)
    T, B = S.T, zeros(S.T, S.T)
    lag, cur, lead = S.lag[r, c], S.cur[r, c], S.lead[r, c]
    for i in 1:T
        B[i, i] = cur
    end
    for i in 1:T-1
        B[i+1, i] = lag
        B[i, i+1] = lead
    end
    B
end

function _het_blocks(S::HetAggregate)
    out = Dict{Tuple{Int,Int},Matrix{Float64}}()
    for r in 1:S.n, c in 1:S.n
        (S.lag[r, c] != 0 || S.cur[r, c] != 0 || S.lead[r, c] != 0) && (out[(r, c)] = _het_band(S, r, c))
    end
    for d in S.dense
        B = get!(() -> zeros(S.T, S.T), out, (d.r, d.c))
        @views B[:, d.at+1:d.at+size(d.B, 2)] .+= d.B
    end
    out
end

function _het_rhs(S::HetAggregate)
    T = S.T
    X = zeros(S.n * T, S.m * T)
    for c in axes(S.shocks, 2), r in axes(S.shocks, 1)
        S.shocks[r, c] == 0 && continue
        for i in 1:T
            X[(r-1)*T+i, (c-1)*T+i] = S.shocks[r, c]
        end
    end
    for d in S.dense_x
        @views X[(d.r-1)*T+1:d.r*T, (d.c-1)*T+1:d.c*T] .+= d.B
    end
    X
end

"The n T x m T matrix G."
function _het_solve_aggregate(S::HetAggregate)
    T, n = S.T, S.n
    blocks, X = _het_blocks(S), _het_rhs(S)
    if octave_exact()
        M = zeros(n * T, n * T)
        for ((r, c), B) in blocks
            M[(r-1)*T+1:r*T, (c-1)*T+1:c*T] = B
        end
        M .= .-M
        return omldivide(M, X)
    end
    _het_substitute(S, blocks, X)
end

"A product with a tridiagonal block as its three diagonals, or nothing if the block is dense."
function _het_banded(L::Matrix{Float64})
    n = size(L, 1)
    (count(!iszero, view(L, :, 1)) > 2 || count(!iszero, L) > 3n - 2) && return nothing
    a, b, c = diag(L), diag(L, -1), diag(L, 1)
    count(!iszero, a) + count(!iszero, b) + count(!iszero, c) != count(!iszero, L) && return nothing
    (b, a, c)
end

# a - b into b (a product that nobody else holds)
_het_minus!(a::Matrix{Float64}, b::Matrix{Float64}) = (b .= a .- b)

"L * B"
function _het_mul(L, B::Matrix{Float64})
    band = _het_banded(L)
    band === nothing && return L * B
    b, a, c = band
    out = similar(B)
    n = size(B, 1)
    @inbounds for j in axes(B, 2)
        for i in 1:n
            out[i, j] = a[i] * B[i, j]
        end
        for i in 2:n
            out[i, j] += b[i-1] * B[i-1, j]
        end
        for i in 1:n-1
            out[i, j] += c[i] * B[i+1, j]
        end
    end
    out
end

function _het_substitute(S::HetAggregate, blocks, X)
    T, n = S.T, S.n
    diag_ = Dict{Tuple{Int,Int},Float64}()                       # (r, c) -> d where the block is d * identity
    for r in 1:n, c in 1:n
        S.cur[r, c] != 0 && S.lag[r, c] == 0 && S.lead[r, c] == 0 && (diag_[(r, c)] = S.cur[r, c])
    end
    for d in S.dense
        delete!(diag_, (d.r, d.c))
    end
    rows = Dict(r => Dict{Int,Matrix{Float64}}() for r in 1:n)
    cols = Dict(c => Set{Int}() for c in 1:n)
    for ((r, c), B) in blocks
        rows[r][c] = B
        push!(cols[c], r)
    end
    rhs = Dict(r => X[(r-1)*T+1:r*T, :] for r in 1:n)
    left, steps = Set(1:n), Any[]
    size_ = Float64[maximum(abs, vcat(S.lag[r, :], S.cur[r, :], S.lead[r, :]); init=0.0) for r in 1:n]
    while true
        # the variable whose substitution makes the fewest new blocks; its coefficient must not be small in its equation
        best, br, bc, bd = typemax(Int), 0, 0, 0.0
        for (r, c) in sort!(collect(keys(diag_)))
            d = diag_[(r, c)]
            abs(d) < 0.05 * size_[r] && continue
            cost = (length(rows[r]) - 1) * (length(cols[c]) - 1)
            cost < best && ((best, br, bc, bd) = (cost, r, c, d))
        end
        br == 0 && break
        r, c, d = br, bc, bd
        piv = pop!(rows, r)
        delete!(piv, c)
        for k in keys(piv)
            delete!(cols[k], r)
        end
        for q in sort!(collect(setdiff(cols[c], (r,))))
            L = pop!(rows[q], c) ./ d
            s = get(diag_, (q, c), nothing)
            mul(B) = s === nothing ? _het_mul(L, B) : (s / d) .* B
            for (k, B) in piv
                if haskey(rows[q], k)
                    rows[q][k] = _het_minus!(rows[q][k], mul(B))
                else
                    rows[q][k] = -mul(B)
                    push!(cols[k], q)
                end
                delete!(diag_, (q, k))
            end
            rhs[q] .-= mul(rhs[r])
        end
        delete!(cols, c)
        push!(steps, (c, d, piv, pop!(rhs, r)))
        delete!(left, c)
        filter!(kv -> kv[1][1] != r && kv[1][2] != c, diag_)
    end
    rest_r, rest_c = sort!(collect(keys(rows))), sort!(collect(left))
    G = Matrix{Float64}(undef, n * T, size(X, 2))
    if !isempty(rest_c)
        pos = Dict(c => i for (i, c) in enumerate(rest_c))
        M = zeros(length(rest_r) * T, length(rest_c) * T)
        Y = Matrix{Float64}(undef, length(rest_r) * T, size(X, 2))
        for (i, r) in enumerate(rest_r)
            for (c, B) in rows[r]
                M[(i-1)*T+1:i*T, (pos[c]-1)*T+1:pos[c]*T] = B
            end
            Y[(i-1)*T+1:i*T, :] = rhs[r]
        end
        Y .= .-Y
        F = lu!(M; check=false)
        if issuccess(F)
            ldiv!(F, Y)
        else
            @warn "heterogeneity_solve: the stacked system of the aggregate equations is singular"
            M2 = zeros(length(rest_r) * T, length(rest_c) * T)
            for (i, r) in enumerate(rest_r), (c, B) in rows[r]
                M2[(i-1)*T+1:i*T, (pos[c]-1)*T+1:pos[c]*T] = B
            end
            Y = pinv(M2) * Y
        end
        for (c, i) in pos
            G[(c-1)*T+1:c*T, :] = Y[(i-1)*T+1:i*T, :]
        end
    end
    for (c, d, piv, y) in Iterators.reverse(steps)
        y = -y
        for (k, B) in piv
            mul!(y, B, view(G, (k-1)*T+1:k*T, :), -1.0, 1.0)
        end
        G[(c-1)*T+1:c*T, :] = y ./ d
    end
    G
end

_het_field(text) = replace(text, r"\W" => "_")

"""
`dr.J`: for each aggregate equation and variable the date and the value of the derivative. Dynare walks through the blocks current (which
it files under date 0), lag (-1), lead (1) and shocks (0); `theirs`: as Dynare, which keeps one entry where a variable has several dates and files the
auxiliary equations under the last equation of the model.
"""
function _het_entries(H::HetContext, A::HetArrays, theirs::Bool)
    dr = MStruct()
    S, n = A.dG, H.n_agg
    rv, nz = rowvals(S), nonzeros(S)
    eq = ""
    for (first_, date, names) in ((n, 0, H.agg_names), (0, -1, H.agg_names), (2n, 1, H.agg_names), (3n, 0, H.exo_names))
        for c in 1:size(S, 2), p in nzrange(S, c)
            first_ < c <= first_ + (first_ < 3n ? n : H.n_exo) || continue
            r, v = rv[p], nz[p]
            if r <= H.n_agg_orig
                eq = _het_field("res_" * get(H.tags, r, string(r)))
            elseif !theirs
                eq = _het_field("res_" * H.agg_names[r])
            end
            isempty(eq) && merr("'eq' undefined")
            haskey(dr, eq) || (dr[eq] = MStruct())
            f, x = dr[eq], [Float64(date) v]
            name = names[c-first_]
            f[name] = haskey(f, name) && (date == -1 || !theirs) ? vcat(f[name], x) : x
        end
    end
    dr
end

"""
`dr.J`, Dynare's with `replicate_dynare_bugs`. No code of Dynare or JDyn reads the field, so the warning comes when MATLAB lines of the .mod file do
(`_read_marked`, src/matlab/interp.jl); a struct without the mark is the same as Dynare's.
"""
function _het_dr_J(H::HetContext, A::HetArrays)
    replicate = _model_replicate_bugs(H.model)
    right = _het_entries(H, A, false)
    theirs = try
        _het_entries(H, A, true)
    catch e
        e isa MatlabError || rethrow()
        replicate && dynare_bug("het-dr-j-overwritten", replicate) && rethrow()                       # Dynare stops here, read or not
        nothing
    end
    theirs !== nothing && _beq(right, theirs) && return right
    J = replicate ? theirs : right
    J._kind = replicate ? "read:het-dr-j-overwritten:dynare" : "read:het-dr-j-overwritten"
    J
end

"`dr = heterogeneity.solve(M_, options_het_solve, oo_het)`"
function _het_solve(H::HetContext, T::Int, fields, A::HetArrays)
    T < 2 && merr("heterogeneity_solve: truncation_horizon must be at least 2")
    isempty(A.dF) && merr("invalid use of undefined value")
    H.n_agg_orig == 0 && merr("heterogeneity_solve: the model has no aggregate equations")
    indices, sizes = fields["indices"], fields["sizes"]
    cY, cD, F = _het_agents(H, A, T)
    J = _het_ha_jacobian(F)
    G = _het_solve_aggregate(HetAggregate(H, A, indices, J, T))
    sub(s::MStruct, k) = haskey(s, k) ? s[k]::MStruct : (s[k] = MStruct())
    dr = MStruct(["G" => MStruct()])
    for (i, v) in enumerate(H.agg_names), (j, e) in enumerate(H.exo_names)
        sub(dr["G"], v)[e] = _het_value(G[(i-1)*T+1:i*T, (j-1)*T+1:j*T])
    end
    names = indices["Y"]["names"]
    inputs = String[v * s for (k, s) in (("lag", "_lag"), ("current", ""), ("lead", "_lead"), ("exo", "")) if haskey(names, k) for v in names[k].items]
    for (j, (op, _, v)) in enumerate(H.aggregates)
        out = "$(uppercase(op))_$(H.names[v])"
        for (k, u) in enumerate(inputs), (f, X) in (("J_ha", J), ("F", F))
            sub(sub(dr, f), out)[u] = _het_value(X[:, :, k, j])
        end
    end
    dr["J"] = _het_dr_J(H, A)
    shape = Int[T; [Int(sizes["shocks"][s]) for s in H.shocks]; [Int(sizes["d"]["states"][s]) for s in H.states]]
    for (j, (_, _, v)) in enumerate(H.aggregates), (k, u) in enumerate(inputs)
        sub(sub(dr, "curlyYs"), u)[H.names[v]] = _het_col(cY[:, k, j])
    end
    for (k, u) in enumerate(inputs)
        sub(dr, "curlyDs")[u] = ndret(reshape(cD[:, :, k], Tuple(shape)))
    end
    dr
end
