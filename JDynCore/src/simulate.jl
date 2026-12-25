# Simulation and impulse responses from perturbation decision rules (port of pydyn/simulate.py, after
# Dynare's simult_.m and irf.m). Decision rules are Dicts with Dynare's oo_.dr fields: "ghx", "ghu",
# "ghxx", ... (rows in decision-rule order), "ys", "order_var", "state_var" (1-based), "order".

"`y = A * x` for one period of a simulation: the call of BLAS costs more than the product of small matrices."
@inline function _period_mul!(y::Vector{Float64}, A::Matrix{Float64}, x::Vector{Float64})
    length(A) > 1000 && return mul!(y, A, x)
    fill!(y, 0.0)
    @inbounds for j in eachindex(x)
        v = x[j]
        @simd for i in eachindex(y); y[i] += A[i, j] * v; end
    end
    y
end

function _simulate1!(out, ghx, ghu, shocks, ys, ov, sv, y0)    # function barrier: concrete types in the loop
    x = y0[sv] - ys[sv]
    nov = length(ov); nsv = length(sv)
    t1 = zeros(nov); t2 = zeros(nov); u = zeros(size(shocks, 2))
    ysov = ys[ov]; yssv = ys[sv]
    for t in 1:size(shocks, 1)
        @inbounds for j in eachindex(u)
            u[j] = shocks[t, j]
        end
        _period_mul!(t1, ghx, x); _period_mul!(t2, ghu, u)
        @inbounds for i in 1:nov
            out[t, ov[i]] = ysov[i] + (t1[i] + t2[i])
        end
        @inbounds for k in 1:nsv
            x[k] = out[t, sv[k]] - yssv[k]
        end
    end
    out
end

"""
Octave mode: simult_.m at order 2 as Octave computes it: per period `constant + ghx*yhat + ghu*epsilon + abcOut1 + abcOut2 + abcOut3` (left to
right) with the three Kronecker products of Dynare's A_times_B_kronecker_C MEX file (`.5*ghxx`, `.5*ghuu`, `ghxu`) and Octave's matrix-vector
products; with pruning the second state `y__` follows the first-order recursion as in simult_.m. Returns the (T, n) levels after the initial value.
"""
function _simulate2_octave(ghx, ghu, ghxx, ghxu, ghuu, ghs2, shocks, ys, ov, sv, y0, pruning)
    n = length(ys); T = size(shocks, 1)
    constant = ys[ov] .+ 0.5 .* ghs2
    gxx5 = 0.5 .* ghxx; guu5 = 0.5 .* ghuu
    y = zeros(n, T + 1)
    y[:, 1] = y0
    ysv = ys[sv]
    y__ = copy(y0)
    mv(A, x) = vec(omtimes(A, reshape(x, :, 1)))
    for i in 2:T+1
        eps = shocks[i-1, :]
        yhat = y[sv, i-1] .- ysv
        if pruning
            yhat1 = y__[sv] .- ysv
            abc1 = vec(mex_call("A_times_B_kronecker_C", 1, gxx5, yhat1)[1])
            abc3 = vec(mex_call("A_times_B_kronecker_C", 1, ghxu, yhat1, eps)[1])
            abc2 = vec(mex_call("A_times_B_kronecker_C", 1, guu5, eps)[1])
            y[ov, i] = constant .+ mv(ghx, yhat) .+ mv(ghu, eps) .+ abc1 .+ abc2 .+ abc3
            y__[ov] = ys[ov] .+ mv(ghx, yhat1) .+ mv(ghu, eps)
        else
            abc1 = vec(mex_call("A_times_B_kronecker_C", 1, gxx5, yhat)[1])
            abc2 = vec(mex_call("A_times_B_kronecker_C", 1, guu5, eps)[1])
            abc3 = vec(mex_call("A_times_B_kronecker_C", 1, ghxu, yhat, eps)[1])
            y[ov, i] = constant .+ mv(ghx, yhat) .+ mv(ghu, eps) .+ abc1 .+ abc2 .+ abc3
        end
    end
    permutedims(y[:, 2:end])
end

"""
Octave mode: simult_.m at order 1 as Octave computes it: deviations from the steady state, epsilon = ghu*ex' (dgemm),
y(order_var, t) = ghx*yhat + epsilon(:, t-1) (dgemv), the steady state added at the end (bsxfun).
"""
function _simulate1_octave(ghx, ghu, shocks, ys, ov, sv, y0)
    n = length(ys); T = size(shocks, 1)
    epsm = isempty(ghu) ? zeros(length(ov), T) : omtimes(ghu, shocks; tb=true)
    yd = zeros(n, T + 1)
    yd[:, 1] = y0 - ys
    for i in 2:T+1
        yhat = yd[sv, i-1]
        yd[ov, i] = (isempty(sv) ? zeros(length(ov)) : vec(omtimes(ghx, yhat))) + epsm[:, i-1]
    end
    permutedims(yd[:, 2:end] .+ ys)
end

_as_dr(dr::FirstOrderSolution) = as_dr(dr)
_as_dr(dr::AbstractDict) = dr

"""
simult_.m's branch `iorder > 3 || (iorder == 3 && ~pruning)`: Dynare's `k_order_simul` MEX file (Fortran, compiled unchanged into libjdyn_mex), pruned or not,
over the folded tensors `g_0 ... g_k` (`pruning_g_1 ... pruning_g_k` with pruning) of the k-order solver. Row t of the result is the
response to `shocks[t, :]` (the columns 2 to T+1 of Dynare's `y_`, `simult.m` dropping the first).
"""
function _simulate_korder_mex(dr, shocks, order, pruning, y0)
    ys, ov = Vector{Float64}(dr["ys"]), Vector{Int}(dr["order_var"])
    cnt = get(dr, "_counts", nothing)
    pre, first = pruning ? ("pruning_g_", 1) : ("g_", 0)
    cnt === nothing || all(i -> haskey(dr, "$pre$i"), first:order) ||
        throw(ArgumentError("simulation at order $order needs the folded tensors $(pre)$first ... $(pre)$order of the k-order solver"))
    cnt === nothing && throw(ArgumentError("simulation at order $order needs a decision rule from the k-order solver (the folded tensors and the counts of static, predetermined, mixed and forward variables, as `k_order` returns them; simult_.m runs the k_order_simul MEX file on them)"))
    tens = Dict{String,Any}("g_$i" => Matrix{Float64}(dr["$pre$i"]) for i in first:order)
    drs = pruning ? Dict{String,Any}("pruning" => tens) : tens
    T, n = size(shocks, 1), length(ys)
    y = mex_call("k_order_simul", 1, Float64(order), Float64(cnt.nstatic), Float64(cnt.npred), Float64(cnt.nboth),
                 Float64(cnt.nfwrd), Float64(size(shocks, 2)), y0[ov], permutedims(shocks), ys[ov], drs, pruning)[1]
    out = zeros(T, n)
    out[:, ov] .= permutedims(y[:, 2:end])
    out
end

# ---- the default mode's simulations at orders 2 and 3: the same formulas with each product of two or three symmetric terms formed once
# (a column of ghxx for (i, j) and one for (j, i) are added up beforehand) and, with pruning, whole blocks of periods in one matrix product:
# the first-order states follow a linear recursion of their own, the second-order ones a linear recursion driven by them, and so on.
_fold2(G::Matrix{Float64}, n::Int) = (F = zeros(size(G, 1), n * (n + 1) ÷ 2); c = 0;
    for i in 1:n, j in i:n; c += 1; F[:, c] .+= view(G, :, (i-1)*n+j); i == j || (F[:, c] .+= view(G, :, (j-1)*n+i)); end; F)
function _fold3(G::Matrix{Float64}, n::Int)
    F = zeros(size(G, 1), n * (n + 1) * (n + 2) ÷ 6)
    pos = Dict{NTuple{3,Int},Int}(); c = 0
    for i in 1:n, j in i:n, k in j:n; pos[(i, j, k)] = (c += 1); end
    for i in 1:n, j in 1:n, k in 1:n
        F[:, pos[Tuple(sort!([i, j, k]))]] .+= view(G, :, ((i-1)*n+j-1)*n+k)
    end
    F
end
# columns (1..na) x (1..nb) of a tensor whose first two indices (n of them each) are symmetric / whose last two are
_foldfirst(G::Matrix{Float64}, n::Int, m::Int) = (F = zeros(size(G, 1), n * (n + 1) ÷ 2 * m); c = 0;
    for i in 1:n, j in i:n, k in 1:m; c += 1; F[:, c] .+= view(G, :, ((i-1)*n+j-1)*m+k); i == j || (F[:, c] .+= view(G, :, ((j-1)*n+i-1)*m+k)); end; F)
_foldlast(G::Matrix{Float64}, m::Int, n::Int) = (F = zeros(size(G, 1), m * (n * (n + 1) ÷ 2)); c = 0;
    for k in 1:m, i in 1:n, j in i:n; c += 1; F[:, c] .+= view(G, :, ((k-1)*n+i-1)*n+j); i == j || (F[:, c] .+= view(G, :, ((k-1)*n+j-1)*n+i)); end; F)
"Column by column: the products `a_i b_j` (the order of `kron(a, b)`), or for one matrix `a_i a_j`, i <= j, and `a_i a_j a_k`, i <= j <= k."
function _colkron!(K, A, B)
    @inbounds for t in axes(K, 2)
        c = 0
        for i in axes(A, 1); a = A[i, t]; for j in axes(B, 1); K[c+=1, t] = a * B[j, t]; end; end
    end
    K
end
function _colsym2!(K, A)
    n = size(A, 1)
    @inbounds for t in axes(K, 2)
        c = 0
        for i in 1:n; a = A[i, t]; for j in i:n; K[c+=1, t] = a * A[j, t]; end; end
    end
    K
end
function _colsym3!(K, A)
    n = size(A, 1)
    @inbounds for t in axes(K, 2)
        c = 0
        for i in 1:n, j in i:n; a = A[i, t] * A[j, t]; for k in j:n; K[c+=1, t] = a * A[k, t]; end; end
    end
    K
end

function _simulate2!(out::Matrix{Float64}, ghx, ghu, ghxx, ghxu, ghuu, ghs2, shocks, ys, ov, sv, y0)
    T, ns, nu, N = size(shocks, 1), length(sv), size(ghu, 2), length(ov)
    nxx, nuu = ns * (ns + 1) ÷ 2, nu * (nu + 1) ÷ 2
    G = hcat(ghx, ghu, 0.5 .* _fold2(ghxx, ns), 0.5 .* _fold2(ghuu, nu), ghxu)      # one product per period
    z = zeros(size(G, 2), 1); yh = zeros(N)
    cst = ys[ov] .+ 0.5 .* ghs2
    x, u = zeros(ns, 1), zeros(nu, 1)
    x[:, 1] .= y0[sv] .- ys[sv]
    r1, r2, r3 = ns + nu, ns + nu + nxx, ns + nu + nxx + nuu
    zxx, zuu, zxu = view(z, r1+1:r2, :), view(z, r2+1:r3, :), view(z, r3+1:r3+ns*nu, :)
    zv = view(z, :, 1)
    @inbounds for t in 1:T
        for j in 1:nu; u[j, 1] = shocks[t, j]; end
        for i in 1:ns; z[i, 1] = x[i, 1]; end
        for j in 1:nu; z[ns+j, 1] = u[j, 1]; end
        _colsym2!(zxx, x); _colsym2!(zuu, u); _colkron!(zxu, x, u)
        mul!(yh, G, zv)
        for i in 1:N; out[t, ov[i]] = cst[i] + yh[i]; end
        for i in 1:ns; x[i, 1] = out[t, sv[i]] - ys[sv[i]]; end
    end
    out
end

"`X[:, t + 1] = hx * X[:, t] + C[ipred, t]` from `x0`; leaves the state after the last period in `x0`."
function _recursion!(X, hx, C, ipred, x0, y)
    @inbounds for t in axes(X, 2)
        for i in eachindex(x0); X[i, t] = x0[i]; end
        _period_mul!(y, hx, x0)
        for i in eachindex(x0); x0[i] = y[i] + C[ipred[i], t]; end
    end
    X
end

function _simulate_pruned!(out::Matrix{Float64}, ghx, ghu, ghxx, ghxu, ghuu, ghs2, third, shocks, ys, ov, sv, y0)
    T, ns, nu, N = size(shocks, 1), length(sv), size(ghu, 2), length(ov)
    pos = Dict{Int,Int}(v => i for (i, v) in enumerate(ov)); ipred = Int[pos[v] for v in sv]
    hx = ghx[ipred, :]
    U = permutedims(shocks)
    Fxx, Fuu = _fold2(ghxx, ns), _fold2(ghuu, nu)
    T == 0 && return out
    B = min(T, 512)
    W(k) = zeros(k, B)
    X1, X2, Y, C1, C2, y = W(ns), W(ns), W(N), W(N), W(N), zeros(ns)
    Kxx, Kuu, Kxu = W(size(Fxx, 2)), W(size(Fuu, 2)), W(ns * nu)
    x1, x2, x3 = y0[sv] .- ys[sv], zeros(ns), zeros(ns)
    if third !== nothing
        Gxxx, Gxxu, Gxuu, Guuu = _fold3(third.xxx, ns), _foldfirst(third.xxu, ns, nu), _foldlast(third.xuu, ns, nu), _fold3(third.uuu, nu)
        X3, C3, K12, K2u = W(ns), W(N), W(ns * ns), W(ns * nu)
        Kxxx, Kxxu, Kxuu, Kuuu = W(size(Gxxx, 2)), W(size(Gxxu, 2)), W(size(Gxuu, 2)), W(size(Guuu, 2))
    end
    for lo in 1:B:T
        b = min(B, T - lo + 1); r = 1:b
        v(M) = view(M, :, r)
        u = view(U, :, lo:lo+b-1)
        mul!(v(C1), ghu, u); _recursion!(v(X1), hx, C1, ipred, x1, y)
        mul!(v(Y), ghx, v(X1)); v(Y) .+= v(C1)
        mul!(v(C2), Fxx, _colsym2!(v(Kxx), X1), 0.5, 0.0); mul!(v(C2), Fuu, _colsym2!(v(Kuu), u), 0.5, 1.0)
        mul!(v(C2), ghxu, _colkron!(v(Kxu), X1, u), 1.0, 1.0); v(C2) .+= 0.5 .* ghs2
        _recursion!(v(X2), hx, C2, ipred, x2, y)
        mul!(v(Y), ghx, v(X2), 1.0, 1.0); v(Y) .+= v(C2)
        if third !== nothing
            mul!(v(C3), ghxx, _colkron!(v(K12), X1, X2)); mul!(v(C3), ghxu, _colkron!(v(K2u), X2, u), 1.0, 1.0)
            mul!(v(C3), Gxxx, _colsym3!(v(Kxxx), X1), 1 / 6, 1.0); mul!(v(C3), Guuu, _colsym3!(v(Kuuu), u), 1 / 6, 1.0)
            mul!(v(C3), Gxxu, _colkron!(v(Kxxu), Kxx, u), 0.5, 1.0); mul!(v(C3), Gxuu, _colkron!(v(Kxuu), X1, Kuu), 0.5, 1.0)
            mul!(v(C3), third.xss, v(X1), 0.5, 1.0); mul!(v(C3), third.uss, u, 0.5, 1.0)
            _recursion!(v(X3), hx, C3, ipred, x3, y)
            mul!(v(Y), ghx, v(X3), 1.0, 1.0); v(Y) .+= v(C3)
        end
        @inbounds for i in 1:N, t in r
            out[lo+t-1, ov[i]] = ys[ov[i]] + Y[i, t]
        end
    end
    out
end

"""
    simulate(dr, shocks; order=dr order, pruning=false, y0=steady state) -> (T, n) levels

Simulate for a (T, n_exo) shock array, variables in declaration order. At order 2 with `pruning` this is
the Kim et al. (2008) scheme; at order 3 the Andreasen et al. (2018) scheme.
"""
function simulate(dr::AbstractDict, shocks::AbstractMatrix; order=nothing, pruning=nothing, y0=nothing)
    order = order === nothing ? get(dr, "order", 1) : order
    pruning = pruning === nothing ? get(dr, "pruning", false) == true : pruning
    order > get(dr, "order", 1) && throw(ArgumentError("decision rule only available up to order $(get(dr, "order", 1))"))
    ys, ov, sv = dr["ys"], dr["order_var"], dr["state_var"]
    T, n = size(shocks, 1), length(ys)
    y0 = y0 === nothing ? copy(ys) : Float64.(y0)
    out = zeros(T, n)
    # simult_.m: `iorder > 3 || (iorder == 3 && ~options_.pruning)` is always Dynare's k_order_simul MEX file, over the folded tensors of the
    # k-order solver; a rule without them (nothing in Dynare reaches that: order 3 is solved by the k-order library, whose oo_.dr carries
    # g_0 ... g_3) is an error, not a Julia formula
    (order > 3 || (order == 3 && !pruning)) &&
        return _simulate_korder_mex(dr, Matrix{Float64}(shocks), order, pruning, y0)
    ghx_, ghu_ = dr["ghx"], dr["ghu"]
    if order == 1 && octave_exact()
        return _simulate1_octave(Matrix{Float64}(ghx_), Matrix{Float64}(ghu_), Matrix{Float64}(shocks), Vector{Float64}(ys),
                                 Vector{Int}(ov), Vector{Int}(sv), Vector{Float64}(y0))
    end
    if order == 1
        # the same arithmetic as `yh = ghx*x + ghu*u; out[t, ov] = ys[ov] + yh; x = out[t, sv] - ys[sv]`, without
        # allocating in the loop (2.5 million periods allocated ~3 GB per run)
        _simulate1!(out, Matrix{Float64}(ghx_), Matrix{Float64}(ghu_), Matrix{Float64}(shocks), Vector{Float64}(ys),
                    Vector{Int}(ov), Vector{Int}(sv), Vector{Float64}(y0))
        return out
    end
    ghxx, ghxu, ghuu, ghs2 = dr["ghxx"], dr["ghxu"], dr["ghuu"], vec(dr["ghs2"])
    if order == 2 && octave_exact() && !isempty(sv) && mex_available()
        return _simulate2_octave(Matrix{Float64}(ghx_), Matrix{Float64}(ghu_), Matrix{Float64}(ghxx), Matrix{Float64}(ghxu),
                                 Matrix{Float64}(ghuu), Vector{Float64}(ghs2), Matrix{Float64}(shocks), Vector{Float64}(ys),
                                 Vector{Int}(ov), Vector{Int}(sv), Vector{Float64}(y0), pruning)
    end
    if !octave_exact()
        third = order == 3 ? map(k -> Matrix{Float64}(dr[k]), (xxx="ghxxx", xxu="ghxxu", xuu="ghxuu", uuu="ghuuu", xss="ghxss", uss="ghuss")) : nothing
        args = (Matrix{Float64}(ghx_), Matrix{Float64}(ghu_), Matrix{Float64}(ghxx), Matrix{Float64}(ghxu), Matrix{Float64}(ghuu), Vector{Float64}(ghs2))
        rest = (Matrix{Float64}(shocks), Vector{Float64}(ys), Vector{Int}(ov), Vector{Int}(sv), Vector{Float64}(y0))
        return pruning ? _simulate_pruned!(out, args..., third, rest...) : _simulate2!(out, args..., rest...)
    end
    if order == 2
        cst = ys[ov] .+ 0.5 .* ghs2
        x = y0[sv] - ys[sv]
        x1 = copy(x)
        for t in 1:T
            u = shocks[t, :]
            xq = pruning ? x1 : x
            quad = 0.5 * ghxx * kron(xq, xq) + 0.5 * ghuu * kron(u, u) + ghxu * kron(xq, u)
            out[t, ov] .= cst + ghx_ * x + ghu_ * u + quad
            if pruning
                y1 = zeros(n)
                y1[ov] .= ghx_ * x1 + ghu_ * u
                x1 = y1[sv]
            end
            x = out[t, sv] - ys[sv]
        end
        return out
    end
    order == 3 || throw(ArgumentError("simulation above third order"))
    ghxxx, ghxxu, ghxuu, ghuuu = dr["ghxxx"], dr["ghxxu"], dr["ghxuu"], dr["ghuuu"]
    ghxss, ghuss = dr["ghxss"], dr["ghuss"]
    pos = Dict(v => i for (i, v) in enumerate(ov))
    ipred = [pos[v] for v in sv]
    if pruning
        x1 = y0[sv] - ys[sv]
        x2 = zeros(length(x1)); x3 = zeros(length(x1))
        for t in 1:T
            u = shocks[t, :]
            yu = kron(x1, u)
            y3 = ghx_ * x3 + ghxx * kron(x1, x2) + ghxu * kron(x2, u) +
                 (ghxxx * kron(kron(x1, x1), x1) + ghuuu * kron(kron(u, u), u) +
                  3 * (ghxxu * kron(x1, yu) + ghxuu * kron(yu, u) + ghxss * x1 + ghuss * u)) / 6
            y2 = ghx_ * x2 + 0.5 * (ghxx * kron(x1, x1) + ghuu * kron(u, u) + 2 * ghxu * yu + ghs2)
            y1 = ghx_ * x1 + ghu_ * u
            out[t, ov] .= ys[ov] + y1 + y2 + y3
            x1, x2, x3 = y1[ipred], y2[ipred], y3[ipred]
        end
        return out
    end
    x = y0[sv] - ys[sv]
    for t in 1:T
        u = shocks[t, :]
        xu = kron(x, u)
        yh = ghx_ * x + ghu_ * u + 0.5 * (ghxx * kron(x, x) + 2 * ghxu * xu + ghuu * kron(u, u) + ghs2) +
             (ghxxx * kron(kron(x, x), x) + ghuuu * kron(kron(u, u), u) +
              3 * (ghxxu * kron(x, xu) + ghxuu * kron(xu, u) + ghxss * x + ghuss * u)) / 6
        out[t, ov] .= ys[ov] + yh
        x = yh[ipred]
    end
    out
end

"""
    irf(dr, impulse; Sigma_e=nothing, periods=40, order=dr order, pruning=nothing, drop=100, replic=50, draws=nothing)

Impulse responses, size (periods, n_endo), deviations as Dynare reports them. At order 1 the exact
linear response; above, Dynare's simulation-based generalised IRF (`draws`, of size
(periods + drop, n shocks with non-zero variance, replic), makes it reproducible).
"""
function irf(dr::AbstractDict, impulse::AbstractVector; Sigma_e=nothing, periods=40, order=nothing, pruning=nothing,
             drop=100, replic=50, draws=nothing, rng=nothing)
    order = order === nothing ? get(dr, "order", 1) : order
    impulse = Float64.(impulse)
    n_exo = length(impulse)
    if order == 1
        ex = zeros(periods, n_exo)
        ex[1, :] .= impulse
        return simulate(dr, ex; order=1) .- dr["ys"]'
    end
    Sigma_e === nothing && throw(ArgumentError("Sigma_e is needed for impulse responses above first order"))
    active = findall(!=(0), diag(Sigma_e))
    chol_u = Matrix(cholesky(Symmetric(Sigma_e[active, active])).U)
    if draws === nothing
        rng = rng === nothing ? Random.default_rng() : rng
        draws = randn(rng, periods + drop, length(active), replic)
    else
        replic = size(draws, 3)
        size(draws, 1) == periods + drop || throw(ArgumentError("draws must have periods + drop rows"))
    end
    acc = zeros(periods, length(dr["ys"]))
    for j in 1:replic
        ex1 = zeros(periods + drop, n_exo)
        ex1[:, active] .= draws[:, :, j] * chol_u
        ex2 = copy(ex1)
        ex2[drop+1, :] .+= impulse
        y1 = simulate(dr, ex1; order=order, pruning=pruning)
        y2 = simulate(dr, ex2; order=order, pruning=pruning)
        acc .+= y2[drop+1:end, :] .- y1[drop+1:end, :]
    end
    acc ./ replic
end
irf(s::FirstOrderSolution, shock::AbstractVector, periods::Int) = irf(s, shock; periods=periods)
