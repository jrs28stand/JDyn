# identification: the multiple cosines of checks.m and bruteforce.m from two QR decompositions (default mode) against one least-squares problem for each, as Dynare has it. After pydyn's
# tests/test_perf_toolkits.py: random Jacobians, some with columns that are dependent, close to dependent or in very different units.
using Test, JDyn, LinearAlgebra, Random
const IC = JDyn.JDynCore
function ic_jacobian(g, t)
    p, q = rand(g, 1:11), rand(g, 0:19) * (t % 2)
    m = rand(g, max(p + q - 2, 1):3 * (p + q) + 2)
    X = randn(g, m, p + q) .* 10.0 .^ rand(g, -3:3, p + q)'
    t % 5 == 0 && p > 2 && (X[:, 1] = 2 .* X[:, 2])
    t % 7 == 0 && p > 3 && (X[:, 3] = X[:, 4] .+ 1e-9 .* maximum(abs, X[:, 4]) .* randn(g, m))
    t % 11 == 0 && q > 2 && p > 1 && (X[:, 2] = X[:, p+1:end] * randn(g, q))
    t % 13 == 0 && q > 2 && (X[:, end] = X[:, end-1])
    X, p, q
end
ic_old(f) = (IC._ID_QUICK[] = false; try f() finally IC._ID_QUICK[] = true end)
@testset "checks" begin
    g = MersenneTwister(0)
    for t in 0:249
        X, p, q = ic_jacobian(g, t)
        f() = IC._id_checks(X, q > 0 ? 2 : 1, nothing, nothing, p)
        a, b = f(), ic_old(f)
        @test keys(a) == keys(b)
        for (k, v) in b
            if k in (:Mco, :Pco)
                @test size(a[k]) == size(v) && isequal(isnan.(a[k]), isnan.(v)) && all(x -> isnan(x) || abs(x) < 1e-12, a[k] .- v)
            elseif k == :cond
                @test a[k] == v || isapprox(a[k], v; rtol=1e-6 + 1e-14 * v) || min(a[k], v) > 1e13
            else
                @test a[k] == v
            end
        end
    end
end
@testset "the quick way answers for a well-conditioned Jacobian" begin
    X = randn(MersenneTwister(3), 200, 40)
    one_, pair = IC._id_cosines(X[:, 1:10], X[:, 11:40])
    @test !any(isnan, one_) && !any(isnan, pair)
    @test one_[3] ≈ IC._id_cosn(hcat(X[:, 3], X[:, [1, 2, 4:40...]])) rtol = 1e-13
    @test pair[2, 5] ≈ IC._id_cosn(hcat(X[:, 2], X[:, 5], X[:, 11:40])) rtol = 1e-13
end
@testset "bruteforce picks the same groups" begin
    g = MersenneTwister(1)
    for t in 0:249
        X, p, _ = ic_jacobian(g, t)
        X = X[:, 1:min(p, 6)]
        size(X, 2) < 3 && continue
        f() = IC._id_bruteforce(X, 2, 1e-6)
        a, b = f(), ic_old(f)
        @test a[2] == b[2] && all(isequal.(a[1], b[1]))
    end
end
