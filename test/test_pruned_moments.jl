# The moments of the pruned solution from tensor equations (src/pruned_moments.jl; port of pydyn/pruned_moments.py): against the state space of
# pruned_state_space_system.m, against exact covariances, and the expected variance of a finite sample against the autocovariances. Bug
# `pruned-order3-autocovariances`.
using Test, Logging, LinearAlgebra, Random
import JDyn
const PC = JDyn.JDynCore

"Random decision rules for `nx` states and three more variables; `walk`: state 1 is a random walk (root `walk`) that enters linearly."
function prules(nx, nu, seed; rho=0.9, size_=0.05, walk=0.0, hx=nothing)
    r = Xoshiro(seed)
    n = nx + 3
    A = randn(r, nx, nx)
    A = hx === nothing ? A .* (rho / maximum(abs, eigvals(A))) : hx
    g = Dict{String,Any}("ghx" => [A; randn(r, 3, nx)], "ghu" => randn(r, n, nu), "ghs2" => size_ .* randn(r, n))
    for name in ("xx", "xu", "uu", "xxx", "xxu", "xuu", "uuu")
        d = Tuple(k == 'x' ? nx : nu for k in name)
        N = length(d)
        t = size_ .* randn(r, n, d...)                                       # equation, then the arguments in order
        perms = N == 2 ? [(1, 2), (2, 1)] : [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]
        ok = [p for p in perms if all(i -> name[p[i]] == name[i], 1:N)]
        t = sum(permutedims(t, (1, (1 .+ p)...)) for p in ok) ./ length(ok)
        if walk != 0
            selectdim(t, 1, 1) .= 0
            for (i, k) in enumerate(name); k == 'x' && (selectdim(t, 1 + i, 1) .= 0); end
        end
        g["gh" * name] = reshape(permutedims(t, (1, (N+1:-1:2)...)), n, :)   # the last argument runs fastest
    end
    g["ghxss"], g["ghuss"] = size_ .* randn(r, n, nx), size_ .* randn(r, n, nu)
    if walk != 0
        g["ghs2"][1] = 0
        g["ghxss"][1, :] .= 0; g["ghuss"][1, :] .= 0; g["ghxss"][:, 1] .= 0
        g["ghx"][1:nx, 1] .= 0; g["ghx"][1, :] .= 0; g["ghx"][1, 1] = walk
    end
    prule(g, nx, nu), g
end
prule(g, nx, nu) = PC.Rules(collect(0:nx+2) ./ 7, g["ghx"], g["ghu"], collect(1:nx+3), collect(1:nx), nx + 3, nx, nu, 0, collect(1:nx+3), collect(1:nx), true,
                            g["ghxx"], g["ghxu"], g["ghuu"], g["ghs2"])
const POPT = Dict{String,Any}("ar" => 4, "qz_criterium" => 1 - 1e-6, "lyapunov_complex_threshold" => 1e-15, "lyapunov_doubling_tol" => 1e-16)
const PQ = [0.5 0.1; 0.1 0.4]
quiet_(f) = with_logger(f, NullLogger())
pmoments(R, g, Q, obs, order; o=POPT, big=false, replicate=false) = quiet_() do
    PC._PM_BIG[] = big
    try
        order == 3 ? PC._pruned_order3(R, g, Q, obs, o; replicate=replicate) : PC._pruned_order2(R, Q, obs, o)
    finally; PC._PM_BIG[] = false; end
end

@testset "tensor equations against the big one (order $order, $nx states)" for (order, nx) in ((2, 1), (2, 4), (2, 9), (3, 1), (3, 2), (3, 4))
    R, g = prules(nx, 2, nx)
    for rep in (false, true)
        a, b = (pmoments(R, g, PQ, 1:nx+3, order; big=x, replicate=rep) for x in (false, true))
        for (x, y) in zip([collect(a[1:3]); a[4]], [collect(b[1:3]); b[4]])
            @test maximum(abs, x .- y) < 1e-12 * maximum(abs, y)
        end
    end
end

@testset "the pruned state space with derivatives has the same autocovariances" begin
    R, g = prules(3, 2, 7)
    dr = merge(g, Dict{String,Any}("ys" => R.ys, "order_var" => R.order_var))
    for rep in (false, true)
        r = quiet_(() -> PC.pruned_system(dr, PQ, 1:3, 1:6, 3, 4, PC._pruned_options(qz_criterium=1 - 1e-6); replicate=rep))
        V = pmoments(R, g, PQ, 1:6, 3; replicate=rep)
        E, W, Wi = quiet_(() -> PC._pm_moments(PC._rules_in_dr_order(dr, 1:3), dr, PQ, collect(1:6), 4, 1 - 1e-6, rep))        # as the method of moments calls it
        @test r[:E_y] ≈ E rtol = 1e-12
        @test r[:Var_y] ≈ W rtol = 1e-12
        @test all(k -> isapprox(r[:Var_yi][k], Wi[k]; rtol=1e-12), 1:4)
        sd = sqrt.(diag(r[:Var_y]))
        for i in 1:4; @test r[:Var_yi][i] ./ (sd * sd') ≈ V[4][i] rtol = 1e-12; end
    end
end

@testset "parameter derivatives: tensor equations against the stacked system (order $order, $nx states)" for (order, nx) in ((2, 1), (2, 4), (2, 7), (3, 1), (3, 2), (3, 4))
    R, g = prules(nx, 2, nx + 20); n, obs = nx + 3, 2:nx+3
    names = filter(k -> order == 3 || !(k in ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")), collect(keys(g)))
    # parameter 1 moves the covariance matrix of the shocks, 2 and 3 the rules in random directions
    dirs = [prules(nx, 2, seed)[2] for seed in (31, 32)]
    derivs = Dict{Symbol,Any}(Symbol("d", k) => cat(zeros(n, length(g[k]) ÷ n), (0.1 .* reshape(d[k], n, :) for d in dirs)...; dims=3) for k in names)
    merge!(derivs, Dict{Symbol,Any}(:dSigma_e => cat([0.3 0.05; 0.05 0.0], zeros(2, 2), zeros(2, 2); dims=3), :dYssfull => randn(Xoshiro(1), n, 3), :n_shock_params => 1))
    dr = merge(g, Dict{String,Any}("ys" => R.ys, "order_var" => R.order_var))
    go(big, system) = quiet_() do
        PC._PM_BIG[] = big; from = copy(PC._PM_FROM_STATES); PC._PM_FROM_STATES .= 1
        try PC.pruned_system(dr, PQ, 1:nx, obs, order, 3, PC._pruned_options(); derivs=derivs, system=system, white=true)
        finally; PC._PM_BIG[] = false; PC._PM_FROM_STATES .= from; end
    end
    a, b = go(false, true), go(true, true)
    @test issubset(keys(b), keys(a)) && !haskey(go(false, false), :A)
    for k in (:E_y, :Var_y, :dE_y, :dVar_y, :A, :B, :C, :D, :Varinov, :dA, :dB, :dC, :dD, :dVarinov, :c, :d)
        @test maximum(abs, a[k] .- b[k]) <= 1e-12 * maximum(abs, b[k])
    end
    for i in 1:3, k in (:Var_yi, :dVar_yi); @test maximum(abs, a[k][i] .- b[k][i]) <= 1e-12 * maximum(abs, b[k][i]); end
end

"""
The exact covariances of a model whose states forget everything after a few periods (`hx` nilpotent, one shock): all variables are polynomials in the shocks of the last
periods, at most of degree 6 in each for a product of two variables, so that four Gauss-Hermite points for each shock integrate them without error.
"""
function finite_memory(g, sigma, lags, periods)
    x, w = [-sqrt(3 + sqrt(6)), -sqrt(3 - sqrt(6)), sqrt(3 - sqrt(6)), sqrt(3 + sqrt(6))], [(3 - sqrt(6)) / 12, (3 + sqrt(6)) / 12, (3 + sqrt(6)) / 12, (3 - sqrt(6)) / 12]
    nx = size(g["ghx"], 2); n = nx + 3
    N = 4^periods
    W = ones(N); f, s, c = (zeros(N, nx) for _ in 1:3)
    Y = Vector{Matrix{Float64}}(undef, periods)
    two(a, b) = reduce(hcat, [a[:, i] .* b[:, j] for i in axes(a, 2) for j in axes(b, 2)])
    for t in 1:periods
        k = [(q ÷ 4^(t - 1)) % 4 + 1 for q in 0:N-1]
        u = reshape(sigma .* x[k], :, 1); W .*= w[k]
        ff, uu = two(f, f), two(u, u)
        y1 = f * g["ghx"]' .+ u * g["ghu"]'
        y2 = s * g["ghx"]' .+ (ff * g["ghxx"]' .+ uu * g["ghuu"]' .+ g["ghs2"]') ./ 2 .+ two(f, u) * g["ghxu"]'
        y3 = c * g["ghx"]' .+ two(f, s) * g["ghxx"]' .+ two(s, u) * g["ghxu"]' .+ (two(f, ff) * g["ghxxx"]' .+ two(u, uu) * g["ghuuu"]') ./ 6 .+
             (two(ff, u) * g["ghxxu"]' .+ two(f, uu) * g["ghxuu"]' .+ f * g["ghxss"]' .+ u * g["ghuss"]') ./ 2
        f, s, c = y1[:, 1:nx], y2[:, 1:nx], y3[:, 1:nx]
        Y[t] = y1 .+ y2 .+ y3
    end
    mean_(z) = vec(W' * z)
    E = mean_(Y[end])
    E, [(Y[end] .* W)' * Y[end-k] .- E * mean_(Y[end-k])' for k in 0:lags]
end

@testset "pruned-order3-autocovariances: exact covariances" begin
    R, g = prules(2, 1, 3; hx=[0.0 0.8; 0.0 0.0], size_=0.15)
    Q = fill(0.5, 1, 1)
    E, V = finite_memory(g, sqrt(0.5), 2, 9)
    o = merge(POPT, Dict{String,Any}("ar" => 2))
    reached(rep) = (l = Test.TestLogger(min_level=Logging.Warn); PC.reset_dynare_bug_warnings!(); with_logger(() -> PC._pruned_order3(R, g, Q, 1:5, o; replicate=rep), l);
                    [r.kwargs[:dynare_bug] for r in l.logs if r.group == :dynare_bug])
    for big in (false, true)
        full, dynare = (pmoments(R, g, Q, 1:5, 3; o=o, big=big, replicate=x) for x in (false, true))
        @test full[1] .- R.ys ≈ E rtol = 1e-12
        @test full[2] ≈ V[1] rtol = 1e-12
        sd = sqrt.(diag(V[1])); sy = sd * sd'
        for k in 1:2
            @test full[4][k] .* sy ≈ V[k+1] rtol = 1e-11
            @test maximum(abs, dynare[4][k] .* sy .- V[k+1]) > 1e-3 * maximum(abs, V[k+1])
        end
    end
    @test reached(false) == reached(true) == ["pruned-order3-autocovariances"]
end

@testset "increments are the autocovariances (order $order)" for order in (2, 3)
    R, g = prules(4, 2, 5)
    obs = 4:7
    m = order == 3 ? PC._PMPruned3(R, g, PQ, obs, ["a", "b", "c", "d"]) : PC._PMPruned2(R, PQ, obs, ["a", "b", "c", "d"])
    _, V, _, C = pmoments(R, g, PQ, obs, order; big=true, o=merge(POPT, Dict{String,Any}("ar" => 37)))
    D = PC._increments(m, 37)
    for k in 1:37
        @test D[k, :] ≈ 2 .* diag(V) .* (1 .- diag(C[k])) rtol = 1e-9
    end
end

@testset "a random walk in the pruned solution (order $order)" for order in (2, 3)
    build(w) = (r = prules(3, 2, 4; rho=0.7, walk=w); order == 3 ? PC._PMPruned3(r[1], r[2], PQ, 4:6, ["a", "b", "c"]) : PC._PMPruned2(r[1], PQ, 4:6, ["a", "b", "c"]))
    a, b = build(1.0), build(1 - 1.1e-6)                      # against a root just below one, for which nothing special is done
    @test all(PC._unit_root(a)) && !any(PC._unit_root(b))
    @test PC._increments(a, 30) ≈ PC._increments(b, 30) rtol = 1e-4
    _, g = prules(3, 2, 4; rho=0.7, walk=1.0)
    g["ghs2"][1] = 0.1
    again() = (R = prule(g, 3, 2); order == 3 ? PC._PMPruned3(R, g, PQ, 4:6, ["a", "b", "c"]) : PC._PMPruned2(R, PQ, 4:6, ["a", "b", "c"]))
    @test_throws "a trend is left in the data" again()
    g["ghs2"][1] = 0.0; g["ghxx"][5, 1] = 0.1
    @test_throws "enters the second-order terms" again()
end

@testset "unit roots at order 1" begin
    r = Xoshiro(3)
    A = [1.0 0 0; 0 0.8 0.3; 0 0 0.5]
    M = randn(r, 3, 3) + 2I
    A, B, C = M * A / M, randn(r, 3, 2), randn(r, 3, 3)
    m = PC._PMLinear(A, B, Matrix(1.0I, 2, 2), C, ["a", "b", "c"])
    @test all(PC._unit_root(m))
    N, D = 400, PC._increments(m, 5)
    psi = [A^k * B for k in 0:N-1]
    for k in 1:5                                              # y_t - y_{t-k} with N shocks before
        @test D[k, :] ≈ sum(vec(sum(abs2, C * (psi[j] .- (j > k ? psi[j-k] : zeros(3, 2))); dims=2)) for j in 1:N) rtol = 1e-9
    end
    id = Matrix(1.0I, 2, 2)
    for bad in ([1.0 1; 0 1], [-1.0 0; 0 0.5], [0.0 -1; 1 0])
        @test_throws "the changes of a" PC._PMLinear(bad, id, id, id, ["a", "b"])
    end
    @test PC._increments(PC._PMLinear([1.0 1; 0 1], id, id, [0.0 1], ["a"]), 2)[2, 1] ≈ 2
    one_ = fill(1.0, 1, 1)
    counts = PC.pair_counts(trues(120, 1))
    ev(m, noise) = PC.expected_sample_variance(m, counts, [120], [noise])[1]
    @test ev(PC._PMLinear(fill(0.99, 1, 1), one_, one_, one_, ["y"]), 0.0) * (1 - 0.99^2) ≈ 0.305 atol = 5e-4
    walk = PC._PMLinear(one_, one_, one_, one_, ["y"])
    @test ev(walk, 0.0) ≈ (120^2 - 1) / (6 * 120) rtol = 1e-12
    @test ev(walk, 2.0) ≈ (120^2 - 1) / (6 * 120) + 2 * 119 / 120 rtol = 1e-12
end
