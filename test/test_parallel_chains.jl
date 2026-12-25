# Chains side by side in Julia threads (src/mcmc_driver.jl, `_chain_threads`): the draws must be those of the chains run one after the other, bit for
# bit, for every sampler. The number of threads is fixed when Julia starts, so this file runs itself in a second process when it has one thread.
using Test
include("common.jl")
using Random
if Base.Threads.nthreads() < 2 && get(ENV, "JDYN_PARALLEL_CHILD", "") != "1"
    @testset "chains in threads (in a process with two)" begin
        cmd = `$(Base.julia_cmd()) -t 2 --project=$(Base.active_project()) $(@__FILE__)`
        @test success(pipeline(addenv(cmd, "JDYN_PARALLEL_CHILD" => "1"); stdout=stdout, stderr=stderr))
    end
else
    PCJ = JDyn.JDynCore
    PCD = joinpath(@__DIR__, "ref_samplers")
    @testset "chains in threads" begin
        d = mktempdir()
        for f in readdir(PCD); (any(e -> endswith(f, e), (".mod", ".mat")) || f == "est_nk_data.m") && cp(joinpath(PCD, f), joinpath(d, f)); end
        est = with_logger(() -> JDyn.Estimation(JDyn.load(joinpath(d, "smp_nk.mod"); extra_args=["-DCASE=8"]); allow_unsupported=true), NullLogger())
        est.options["prior_trunc"] = 1e-10                       # the slice sampler needs finite bounds
        @test Threads.nthreads() == 2
        @test PCJ._chain_threads(est, 3, 10) == 2 && PCJ._chain_threads(est, 1, 10) == 1
        cov = Matrix(1e-4I, est.n, est.n)
        for (method, replic, kw) in (("random_walk_metropolis_hastings", 400, (;)), ("random_walk_metropolis_hastings", 200, (rng=:octave,)),
                                     ("independent_metropolis_hastings", 100, (;)), ("slice", 4, (;)), ("tailored_random_block_metropolis_hastings", 2, (;)))
            run() = with_logger(() -> JDyn.sample_mcmc(est; method=method, replic=replic, nblocks=3, cov=method == "slice" ? nothing : cov, seed=3, kw...), NullLogger())
            a = withenv(run, "JDYN_PARALLEL" => "0")
            b = run()
            @test a.draws == b.draws
            @test a.log_posterior == b.log_posterior
            @test a.accepted == b.accepted && repr(a.info[:last_seeds]) == repr(b.info[:last_seeds])
        end
        # statistics over posterior draws
        params = est.x0' .+ 1e-3 .* randn(Xoshiro(4), 120, est.n) .* est.x0'
        for f in (() -> JDyn.posterior_theoretical_moments(est; params=params), () -> JDyn.posterior_irf(est; params=params),
                  () -> PCJ.posterior_smoother_statistics(est; params=params, smoother=true, filtered_vars=true))
            quiet() = with_logger(f, NullLogger())
            a = withenv(quiet, "JDYN_PARALLEL" => "0")
            b = quiet()
            @test all(k -> repr(getfield(a, k)) == repr(getfield(b, k)), fieldnames(typeof(a)))
        end
    end
end
