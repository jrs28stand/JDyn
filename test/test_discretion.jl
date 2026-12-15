# Estimation under discretionary_policy (docs/DISCRETION_PROGRESS.md): call by call against Dynare 7.2 under Octave.
# data/discretion/octave_calls.txt: every call of discretionary_policy_1.m (a shadow copy logging `info | M_.params | H(:) | G(:)`) of
# data/discretion/dennis_1_estim.mod run under Octave (mh_replic = 200, smoother, bayesian_irf, moments_varendo). JDyn must make the
# same calls (the persistent Hold of discretionary_policy_1.m moves with each of them), in the same order, with the same results.
using Test, JDyn, Logging

const DISC_DATA = joinpath(@__DIR__, "data", "discretion")

function _read_calls(path)
    out = NamedTuple[]
    for l in eachline(path)
        f = strip.(split(l, "|"))
        push!(out, (info=parse(Int, f[1]), params=parse.(Float64, split(f[2])), H=parse.(Float64, split(f[3])),
                    G=length(f) > 3 && !isempty(f[4]) ? parse.(Float64, split(f[4])) : Float64[]))
    end
    out
end

@testset "dennis_1_estim: every discretionary_policy_1 call as Octave makes it" begin
    d = mktempdir()
    cp(DISC_DATA, d; force=true)
    log = joinpath(d, "jdyn_calls.log")
    old = JDyn.JDynCore._OCTAVE_EXACT[]
    try                                                   # restore Octave mode even if the run errors (it leaked into later tests)
        JDyn.set_octave_exact!(true)
        withenv("JDYN_DP_LOG" => log) do
            Logging.with_logger(Logging.NullLogger()) do
                cd(d) do
                    JDyn.dynare(joinpath(d, "dennis_1_estim.mod"); random=:octave, particle_rng=:octave, mcmc_rng=:octave, replicate_dynare_bugs=true)
                end
            end
        end
    finally
        JDyn.set_octave_exact!(old)
    end
    ref, got = _read_calls(joinpath(d, "octave_calls.txt")), _read_calls(log)
    @test length(got) == length(ref)
    n = min(length(ref), length(got))
    first_bad = findfirst(i -> ref[i].info != got[i].info || ref[i].params != got[i].params, 1:n)
    @test first_bad === nothing                                   # the same evaluations in the same order (no solve Dynare does not make)
    @test all(i -> ref[i].H == got[i].H && ref[i].G == got[i].G, 1:n)         # bit for bit
end

@testset "solves Dynare does not make leave discretionary_policy_1's Hold alone" begin
    d = mktempdir(); f = joinpath(d, "dp.mod")
    write(f, replace(read(joinpath(DISC_DATA, "dennis_1_estim.mod"), String), r"options_\.plot_priors.*"s => ""))
    cp(joinpath(DISC_DATA, "dennis_simul.m"), joinpath(d, "dennis_simul.m"))
    ws = Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(f)
        end
    end
    m = ws.model
    hold = copy(m.cache[:dp_Hold])
    p2 = copy(m.params); p2[1] *= 1.1                     # omega (the preprocessor appends optimal_policy_discount_factor)
    sol = JDyn.JDynCore.first_order(m; params=p2, store_hold=false)    # only a steady state wanted: Hold stays
    @test m.cache[:dp_Hold] == hold
    @test size(sol.G) == (5, 5) && all(isfinite, sol.G)
    JDyn.JDynCore.evaluate_planner_objective(m; order=1, print_results=false)                     # Dynare's reads oo_.dr and solves nothing
    @test m.cache[:dp_Hold] == hold
    JDyn.JDynCore.first_order(m; params=p2)                            # a solve Dynare makes moves it
    @test m.cache[:dp_Hold] != hold
end
