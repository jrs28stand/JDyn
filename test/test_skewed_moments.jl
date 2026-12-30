# The skewed Kalman filter and smoother from joint moments (src/skewed_moments.jl; skew-filter-singular-inverse) against the same recursion in 60 digits, written densely and in
# generic arithmetic here, against Dynare's formulas where these are well conditioned, and against the ordinary filter and smoother without skewness.
include("common.jl")
using Random, SpecialFunctions
isdefined(@__MODULE__, :JC) || (const JC = JDyn.JDynCore)
sm_exactly(f, on::Bool) = (was = JDyn.set_octave_exact!(on); try f() finally JDyn.set_octave_exact!(was) end)
sm_quiet(f) = with_logger(f, NullLogger())
sm_warned(f) = (JC.reset_dynare_bug_warnings!(); r = sm_quiet(f); (r, JC.dynare_bugs_warned()))

"More variables than states and shocks (a singular variance), persistent: skewness dimensions stay for a long time."
function sm_many(seed; n=14, ne=4, smpl=60, skewed=4, gaps=false)
    rng = MersenneTwister(seed)
    A = Diagonal([0.97, 0.9, 0.6]) + 0.02 * randn(rng, 3, 3)
    G, D = randn(rng, n - 3, 3), randn(rng, n, ne)
    T = zeros(n, n)
    T[:, 1:3] = [A; G * A]
    R = [D[1:3, :]; G * D[1:3, :] + D[4:end, :]]
    sd = 0.3 .+ 1.2 .* rand(rng, ne)
    s = (0.4 .+ 0.55 .* rand(rng, skewed)) .* rand(rng, (-1, 1), skewed)
    csn = JC.csn_update_specification(Matrix(Diagonal(sd .^ 2)), hcat(1.0:skewed, 1.0:skewed, 1.0:skewed, s))
    P = zeros(n, n)
    for _ in 1:600; P = T * P * T' + R * Diagonal(sd .^ 2) * R'; end
    Y = 2 .* randn(rng, 3, smpl)
    if gaps
        Y[rand(rng, 3, smpl) .< 0.3] .= NaN
        Y[:, [1, 21]] .= NaN
    end
    Y, zeros(n), (P + P') / 2, T, R, [10, 5, 13], csn, 0.05 * Matrix(1.0I, 3, 3)
end
"A regular variance: as many shocks and states as variables."
function sm_regular(seed; smpl=25, gaps=false)
    rng = MersenneTwister(seed)
    T = randn(rng, 6, 6) * 0.3
    T[:, 1] .= 0
    T .*= min(1.0, 0.9 / maximum(abs, eigvals(T)))
    R, s = randn(rng, 6, 3), 1.9 .* rand(rng, 3) .- 0.95
    v = 0.2 .+ 1.8 .* rand(rng, 3)
    csn = JC.csn_update_specification(Matrix(Diagonal(v)), hcat(1.0:3, 1.0:3, 1.0:3, s))
    P = Matrix(1.0I, 6, 6)
    for _ in 1:300; P = T * P * T' + R * Diagonal(v) * R'; end
    Y = randn(rng, 2, smpl)
    gaps && (Y[rand(rng, 2, smpl) .< 0.3] .= NaN)
    Y, zeros(6), (P + P') / 2, T, R, [5, 2], csn, 0.1 * Matrix(1.0I, 2, 2)
end

"gaussian_log_mvncdf_mendell_elston.m in the arithmetic of its arguments."
function sm_lcdf(S, z)
    n = length(z)
    n == 0 && return zero(eltype(z))
    s, p2 = sqrt.(diag(S)), big(pi)
    R, Z, L = S ./ (s .* s'), clamp.(z ./ s, -6, 6), zero(eltype(z))
    for k in 1:n
        x = Z[k]
        c = erfc(-x / sqrt(big(2))) / 2
        L += log(c)
        k == n && break
        a, o = exp(-x^2 / 2) / sqrt(2p2) / c, k+1:n
        w = R[o, k]
        sd = sqrt.([R[i, i] for i in o] .- w .^ 2 .* (a + x) .* a)
        Z[o] = clamp.((Z[o] + a .* w) ./ sd, -38, 38)
        R[o, o] = (R[o, o] - (w .* w') .* ((a + x) * a)) ./ (sd .* sd')
    end
    L
end
"Minus the log densities: dense joint moments, no groups of variables, no states."
function sm_filter(Y, a, P, T, R, z, c, H; prune_tol=0.01, predicted=false)
    B(x) = BigFloat.(x)
    T, R, H, S, m = B(T), B(R), B(H), B(P), B(a)
    n, ne = size(R)
    G = B(c.Gamma) * inv(R' * R) * R'
    Se = R * B(c.Sigma) * R'
    W = G * Se
    Ce, mu = B(c.Delta) + W * G', R * B(c.mu)
    M, C, nu, lik = zeros(BigFloat, 0, n), zeros(BigFloat, 0, 0), BigFloat[], BigFloat[]
    for t in axes(Y, 2)
        if t > 1 || !predicted
            q = length(nu)
            m, S = T * m + mu, T * S * T' + Se
            S = (S + S') / 2
            C, M, nu = [C zeros(BigFloat, q, ne); zeros(BigFloat, ne, q) Ce], [M * T'; W], [nu; B(c.nu)]
            d = diag(S)
            ok = findall(d .> 1e-20 * maximum(d))
            k = [!(maximum(abs(M[i, j]) / sqrt(d[j]) for j in ok) < prune_tol * sqrt(C[i, i])) for i in eachindex(nu)]
            M, C, nu = M[k, :], C[k, k], nu[k]
        end
        o = findall(!isnan, Y[:, t])
        isempty(o) && (push!(lik, 0); continue)
        zo = z[o]
        e, Om, PZ = B(Y[o, t]) - m[zo], S[zo, zo] + H[o, o], S[:, zo]
        iO = inv(Om)
        K = M[:, zo] * iO
        Cy, nuy = C - K * M[:, zo]', nu - K * e
        Cy = (Cy + Cy') / 2
        push!(lik, sm_lcdf(Cy, -nuy) - sm_lcdf(C, -nu) - length(o) * log(2big(pi)) / 2 - logdet(Om) / 2 - e' * iO * e / 2)
        m, M, C, nu, S = m + PZ * (iO * e), M - K * PZ', Cy, nuy, S - PZ * iO * PZ'
        S = (S + S') / 2
    end
    -lik
end
sm_far(a, b) = maximum(abs, Float64.(a .- b))

@testset "the filter against 60 digits: $(kw)" for kw in ((;), (; prune_tol=0.0, smpl=20), (; prune_tol=0.1, rescale=true), (; predicted=true), (; skewed=2), (; gaps=true), (; gaps=true, predicted=true))
    setprecision(BigFloat, 200) do
        sys = NamedTuple(k => v for (k, v) in pairs(kw) if k in (:skewed, :gaps, :smpl))
        opt = NamedTuple(k => v for (k, v) in pairs(kw) if !(k in (:skewed, :gaps, :smpl)))
        for seed in 0:1
            args = sm_many(seed; smpl=40, sys...)
            want = sm_filter(args...; (k => v for (k, v) in pairs(opt) if k != :rescale)...)
            for exact in (false, true)                          # the matrix is singular: corrected in both modes
                LIK, lik = sm_exactly(() -> sm_quiet(() -> JC.skewed_kalman_filter(args...; opt...)), exact)
                @test sm_far(lik, want) < 1e-10 && isapprox(LIK, sum(lik); rtol=1e-14)
            end
            r = sm_regular(seed; gaps=get(kw, :gaps, false))
            @test sm_far(sm_quiet(() -> JC.skewed_kalman_filter(r...; opt...))[2], sm_filter(r...; (k => v for (k, v) in pairs(opt) if k != :rescale)...)) < 1e-10
        end
    end
end

@testset "no state variable at all" begin
    Y, a, P, T, R, z, csn, H = sm_many(3; smpl=12)
    Q = R * Diagonal([JC.csn_variance(csn.Sigma[k:k, k:k], csn.Gamma[k:k, k:k], [0.0], ones(1, 1))[1] for k in 1:4]) * R'
    args = (Y, a, Matrix(Q), zero(T), R, z, csn, H)
    setprecision(BigFloat, 200) do
        @test sm_far(sm_quiet(() -> JC.skewed_kalman_filter(args...))[2], sm_filter(args...)) < 1e-11
    end
    @test all(x -> all(isfinite, x), sm_quiet(() -> JC.skewed_kalman_smoother(args...)))
end

@testset "a change of one unit in the last place does not grow over the sample" begin
    Y, a, P, T, R, z, csn, H = sm_many(1; smpl=150)
    base = sm_quiet(() -> JC.skewed_kalman_filter(Y, a, P, T, R, z, csn, H))[2]
    rng = MersenneTwister(0)
    for _ in 1:3
        U = T .* (1 .+ 1.1e-16 .* rand(rng, (-1, 0, 1), size(T)))
        @test sm_far(sm_quiet(() -> JC.skewed_kalman_filter(Y, a, P, U, R, z, csn, H))[2], base) < 1e-10
    end
end

@testset "the smoother against Dynare's formulas on regular models: prune_tol $tol, missing data $gaps" for tol in (0.0, 0.01, 0.2), gaps in (false, true)
    for seed in 0:2
        args = sm_regular(seed; gaps=gaps)
        for kw in ((;), (; Q=Matrix(Diagonal(diag(args[7].Sigma)))))
            a = sm_quiet(() -> JC.skewed_kalman_smoother(args...; prune_tol=tol, kw...))
            b = sm_exactly(() -> sm_quiet(() -> JC.skewed_kalman_smoother(args...; prune_tol=tol, kw...)), true)       # Octave mode keeps Dynare's steps for a regular matrix
            for (x, y) in zip(a, b)
                @test isnan.(x) == isnan.(y) && maximum(i -> isnan(x[i]) ? 0.0 : abs(x[i] - y[i]), eachindex(x)) < 1e-8
            end
        end
    end
end

@testset "the gradient through the states against the dense one" begin
    count_ = Ref(0)
    for seed in 0:2, args in (sm_regular(seed; smpl=30), sm_many(seed; smpl=30))
        Y, a, P, T, R, z, csn, H = args
        eta = JC._shock_parameters(R, csn, false)
        W = eta.Gamma * eta.Sigma
        Ce = eta.Delta + W * eta.Gamma'
        ns, ne, smpl = count(j -> any(!iszero, T[:, j]), axes(T, 2)), length(eta.nu), size(Y, 2)
        # any groups whose covariances go through the states: C[late, early] = u'q with u the covariance of the early one with the state before the period
        rng = MersenneTwister(seed)
        g = JC._CsnGroups(ns, ne, smpl)
        B = [randn(rng, ns, ne) for _ in 1:smpl]; A = [0.8 / opnorm(X) * X for X in (randn(rng, ns, ns) for _ in 1:smpl)]
        J = [0.5 * randn(rng, ne, ns) for _ in 1:smpl]           # x(t) = A x(t-1) + B e(t), w(t) = J x(t-1) + e(t) + noise
        V, C, q = zeros(ns, ns), zeros(ne * smpl, ne * smpl), ne * smpl
        X = zeros(ns, q)
        for t in 1:smpl
            i = ne*(t-1)+1:ne*t
            C[i, :] = J[t] * X
            C[:, i] = C[i, :]'
            C[i, i] = J[t] * V * J[t]' + 1.5I
            g.L[t][1:ns, 1:ns] = A[t]
            g.Mp[1:ns, :, t] = A[t] * V * J[t]' + B[t]
            g.q[1:ns, :, t] = -J[t]'
            g.E[:, :, t] = C[i, i]
            X = A[t] * X
            X[:, i] = g.Mp[1:ns, :, t]
            V = A[t] * V * A[t]' + B[t] * B[t]'
        end
        nu = 0.5 .* randn(rng, q)
        g.zz .= -reshape(nu, ne, smpl)
        keep = rand(rng, q) .< 0.8
        copyto!(g.live, keep)
        for t in 1:smpl; g.nlive[t] = count(g.live[:, t]); end
        psi = JC._csn_gradient_groups(g, C, ns, ne)
        k = findall(keep)
        want = zeros(q); want[k] = JC._csn_gradient_ratio(C[k, k], nu[k])
        @test sm_far(psi, want) < 1e-11 * maximum(abs, want)
        few = k[1:6]                                             # ... and that one against csn_mean.m's steps
        I6 = Matrix(1.0I, 6, 6)
        @test JC._csn_gradient_ratio(C[few, few], nu[few]) ≈ JC.csn_mean(zeros(6), I6, I6, nu[few], C[few, few] - I6) rtol = 1e-11
        count_[] += 1
    end
    @test count_[] == 6
end

@testset "1200 skewness dimensions: the distribution function is below the smallest double, its logarithm is not" begin
    @test all(x -> all(isfinite, x), sm_quiet(() -> JC.skewed_kalman_smoother(sm_many(2; smpl=300)...; prune_tol=1e-6)))
end

@testset "skew-filter-singular-inverse, $(exact ? "Octave" : "default") mode" for exact in (false, true)
    sm_exactly(exact) do
        for f in (JC.skewed_kalman_filter, JC.skewed_kalman_smoother)
            args = sm_many(1; smpl=40)
            new, ids = sm_warned(() -> f(args...))
            @test "skew-filter-singular-inverse" in ids
            old, ids = sm_warned(() -> f(args...; replicate=true))
            @test "skew-filter-singular-inverse" in ids
            @test new[1] != old[1] && isapprox(new[1], old[1]; rtol=1e-2, atol=1e-2)
            @test !("skew-filter-singular-inverse" in sm_warned(() -> f(sm_regular(0)...))[2])
        end
    end
end
