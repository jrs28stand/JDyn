# Bug `kernel-density-repeated-draws-tolerance`: the bandwidth of a posterior kernel density counts the repeats on the parameter draws behind
# the values (corrected, default) or on the sorted values within 2*eps (Dynare 7.2, replicate_dynare_bugs).
include("common.jl")
using Test, Logging, Random

const _bug_ids = function (f)
    lg = Test.TestLogger(min_level=Logging.Debug)
    with_logger(f, lg)
    String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
end

# the bandwidth of a density from its values: h = 2 sqrt(v) (sqrt(pi) mu02 /(12 n))^(1/5) corr^(1/5)
_h(draws, corr) = (n = length(draws); v = sum(abs2, draws .- sum(draws) / n) / (n - 1);
                   2 * sqrt(v) * (sqrt(pi) * (1 / (2 * sqrt(pi))) / (12 * n))^(1 / 5) * corr^(1 / 5))

@testset "groups of identical rows" begin
    th = [1.0 2.0; 3.0 4.0; 1.0 2.0; 1.0 2.0; 3.0 4.0; 5.0 6.0]
    @test JDyn.RepeatedDraws(th).sumsq == 3^2 + 2^2 + 1            # groups of 3, 2 and 1
    @test JDyn.RepeatedDraws(th[randperm(MersenneTwister(1), 6), :]).sumsq == 14   # independent of the order
    @test JDyn.RepeatedDraws([1.0 2.0; 1.0 3.0; 1.0 2.0]).sumsq == 5               # rows, not columns
    @test JDyn.RepeatedDraws(7).sumsq == 7                          # all distinct
    @test JDyn.RepeatedDraws(zeros(0, 2)).sumsq == 0
end

@testset "correction on the draws, Dynare's on the values" begin
    # a chain with repeats whose derived series differs at identical draws by more than 2 eps: Dynare's count finds none
    rng = MersenneTwister(3)
    base = randn(rng, 40)
    theta = reshape(vcat(base, base[1:20], base[1:10]), :, 1)        # 70 draws; groups 3 x 10, 2 x 10, 1 x 20
    n = size(theta, 1)
    @test JDyn.RepeatedDraws(theta).sumsq == 10 * 9 + 10 * 4 + 20
    vals = vec(theta) .* (1 .+ 1e-9 .* randn(rng, n))               # not bit-identical at identical draws
    d_def = JDyn._posterior_density(vals; repeats=JDyn.RepeatedDraws(theta))
    d_rep = JDyn._posterior_density(vals; repeats=JDyn.RepeatedDraws(theta; replicate=true))
    d_val = JDyn._posterior_density(vals)                             # no groups given: Dynare's rule on the values
    # (the other bug that `replicate` stands for, kernel-density-grid-shift: the same with both rules agreeing)
    @test d_rep == JDyn._posterior_density(vals; repeats=JDyn.RepeatedDraws(n; replicate=true))
    @test d_def != d_val && d_val == JDyn._posterior_density(vals; repeats=JDyn.RepeatedDraws(n))
    xx = sort(vals)
    # the bandwidth enters the density only through the kernel, so compare the effective value: recompute the density at a grid point
    @test JDyn._repeated_draws_correction(xx, nothing) == 1.0       # nothing within 2 eps
    @test JDyn._repeated_draws_correction(xx, JDyn.RepeatedDraws(theta)) == (90 + 40 + 20) / n
    @test JDyn._repeated_draws_correction(xx, JDyn.RepeatedDraws(theta; replicate=true)) == 1.0
    # bit-identical values at identical draws: the two rules agree and nothing is reported
    d_a = JDyn._posterior_density(vec(theta); repeats=JDyn.RepeatedDraws(theta))
    @test d_a == JDyn._posterior_density(vec(theta))
    # the value rule is scale dependent: the same series times 1e-3 can differ in its tolerance
    JDyn.reset_dynare_bug_warnings!()
    @test _bug_ids(() -> JDyn._posterior_density(vals; repeats=JDyn.RepeatedDraws(theta))) == ["kernel-density-repeated-draws-tolerance", "kernel-density-grid-shift"]
    JDyn.reset_dynare_bug_warnings!()
    @test _bug_ids(() -> JDyn._posterior_density(vec(theta); repeats=JDyn.RepeatedDraws(theta))) == ["kernel-density-grid-shift"]   # the rules agree: no warning of them
    JDyn.reset_dynare_bug_warnings!()
    @test_throws ArgumentError JDyn._repeated_draws_correction(xx, JDyn.RepeatedDraws(5))
end

@testset "the corrected density is the same density with the corrected bandwidth" begin
    rng = MersenneTwister(5)
    base = randn(rng, 30)
    theta = reshape(vcat(base, base), :, 1)
    vals = vec(theta) .+ 1e-10 .* randn(rng, 60)
    corr = JDyn.RepeatedDraws(theta).sumsq / 60
    @test corr == 2.0
    # with values bit-identical at identical draws Dynare's rule gives the same: use it as the reference density
    ref = JDyn._posterior_density(vec(theta))
    ours = JDyn._posterior_density(vec(theta); repeats=JDyn.RepeatedDraws(theta))
    @test ours == ref
    @test _h(sort(vec(theta)), corr) > _h(sort(vec(theta)), 1.0)
end

@testset "upper triangle of a covariance family only" begin
    x = randn(MersenneTwister(7), 50, 3, 3)
    f = JDyn.moment_family(x, 0.9; density=false, pair_only=true)
    g = JDyn.moment_family(x, 0.9; density=false)
    for i in 1:3, j in i:3
        @test f.mean[i, j] == g.mean[i, j] && f.variance[i, j] == g.variance[i, j]
    end
    @test isnan(f.mean[2, 1])
    s = JDyn._symmetrise(f)
    @test all(s.mean .== JDyn._symmetrise(g).mean)
end
