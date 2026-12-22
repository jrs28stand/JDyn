# Round r3: particle filters. Dynare's tests/particle fixtures that were refused (first_spec, the two
# local_state_space_iteration tests, dsge_base_gmf), the Gaussian mixture filter (gmf), order-3 nonlinear filters,
# nonlinear_filter_initialization=2, the MATLAB-callable MEX functions, and mode_compute=0 with a nonlinear filter.
# The fixtures run from temporary copies under Octave mode (their references are Octave's); the mode is restored in finally.
# first_spec_MCMC stays refused (posterior IRFs and moments_varendo at order 2 are not ported).
include("common.jl")
const J3 = JDyn.JDynCore
const PARTICLE_SRC = joinpath(DYNARE_SRC, "tests", "particle")
const have_particle = isdir(PARTICLE_SRC)
quiet3(f) = with_logger(f, NullLogger())

function run_particle(names; d=mktempdir())
    for f in readdir(PARTICLE_SRC)
        (endswith(f, ".inc") || endswith(f, ".m")) && cp(joinpath(PARTICLE_SRC, f), joinpath(d, f); force=true)
    end
    out = Any[]
    prev = JDyn.set_octave_exact!(true)
    try
        cd(d) do
            for n in names
                cp(joinpath(PARTICLE_SRC, n), joinpath(d, n); force=true)
                push!(out, quiet3(() -> JDyn.dynare(joinpath(d, n); random=:octave)))
            end
        end
    finally
        JDyn.set_octave_exact!(prev)
    end
    out
end

@testset "r3: particle filters" begin
    @testset "oinv of a lower triangular matrix is dtrtri (Octave's tinverse)" begin
        L = [2.0 0 0; 0.3 1.5 0; -0.7 0.2 0.9]
        @test JDyn.JDynCore.oinv(L) ≈ inv(L) rtol = 1e-14
        @test JDyn.JDynCore.oinv(L) isa Matrix{Float64}
    end

    if have_particle
        @testset "first_spec, local_state_space_iteration_k_test and _3_test (one folder, as the acceptance entry)" begin
            res = run_particle(["first_spec.mod", "local_state_space_iteration_k_test.mod", "local_state_space_iteration_3_test.mod"])
            @test length(res) == 3          # the .mod files check their own MEX results and raise on a mismatch
        end

        @testset "dsge_base_gmf runs (3 statements) and mode_compute=0 keeps going" begin
            res = run_particle(["dsge_base_gmf.mod"])
            @test length(res) == 1
        end
    end

    NLREF3 = joinpath(@__DIR__, "ref_nonlinear")
    d3 = mktempdir()
    for f in ("nl_rbc.mod", "nl_rbc_data.m")
        cp(joinpath(NLREF3, f), joinpath(d3, f))
    end
    m = quiet3(() -> JDyn.Model(JDyn.run_preprocessor(joinpath(d3, "nl_rbc.mod"))))

    m3 = quiet3(() -> JDyn.load(joinpath(d3, "nl_rbc.mod"); output="third"))
    @testset "gmf and sis on the nl_rbc model: finite; reproducible (gmf, init 1); order 3; init 2 draws from the global stream" begin
        mk(mm, alg; kw...) = quiet3(() -> Estimation(mm; filter_algorithm=alg, number_of_particles=200, particle_rng=:octave, kw...))
        est = mk(m, "gmf", order=2)
        L1 = -log_posterior(est, est.x0)
        @test isfinite(L1)
        @test -log_posterior(est, est.x0) == L1           # gmf continues the run's global stream, restored after each evaluation
        for alg in ("gmf", "sis")
            e3 = mk(m3, alg, order=3)
            @test isfinite(-log_posterior(e3, e3.x0))
        end
        e2 = mk(m, "gmf", order=2, nonlinear_filter_initialization=2)
        # Dynare simulates the initial state variance before saving the generator state, so the evaluations differ
        @test isfinite(-log_posterior(e2, e2.x0))
    end

    @testset "refusals that remain" begin
        @test_throws Exception quiet3(() -> Estimation(m; order=4, filter_algorithm="sis", number_of_particles=100))
        # gmf with draws: Dynare 7.2 stops (not ported); JDyn's corrected filter, the default, accepts it
        mk_mc() = quiet3(() -> Estimation(m; order=2, filter_algorithm="gmf", distribution_approximation="montecarlo",
                                          number_of_particles=100, particle_rng=:octave))
        est = mk_mc()
        @test isfinite(quiet3(() -> log_posterior(est, est.x0)))
        had = get(m.matlab_options, "replicate_dynare_bugs", nothing)
        m.matlab_options["replicate_dynare_bugs"] = true
        est = mk_mc()
        @test_throws J3.Unsupported log_posterior(est, est.x0)
        had === nothing ? delete!(m.matlab_options, "replicate_dynare_bugs") : (m.matlab_options["replicate_dynare_bugs"] = had)
    end
end
