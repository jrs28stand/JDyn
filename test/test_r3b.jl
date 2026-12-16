# Round r3b: slice-init-state-missing-ys0 (shared id with pydyn), the numgrad5 / gmhmaxlik / lik_init=5 ids, PosteriorIRF and posterior
# moments at order 2. Tests whose references are Octave's run under Octave mode, restored in finally; they run in temp copies.
include("common.jl")
using JDyn.JDynCore: DYNARE_BUGS

const DTESTS = joinpath(DYNARE_SRC, "tests")
octave(f) = (JDyn.set_octave_exact!(true); try f() finally JDyn.set_octave_exact!(false) end)

@testset "r3b: slice-init-state-missing-ys0 is registered and in the README" begin
    @test any(b -> b.id == "slice-init-state-missing-ys0", DYNARE_BUGS)
    @test occursin("dynare-bug-slice-init-state-missing-ys0", read(joinpath(@__DIR__, "..", "README.md"), String))
end

@testset "r3b: slice sampler past 30 evaluations with estimated initial states" begin
    src = joinpath(DTESTS, "estimation", "slice", "fs2000_estimate_initial_states.mod")
    if !isfile(src)
        @info "Dynare tests folder not found: skipped"
    else
        d = mktempdir()
        cp(joinpath(DTESTS, "estimation", "slice", "fs2000.inc"), joinpath(d, "fs2000.inc"))
        cp(joinpath(DTESTS, "estimation", "fsdat_simul.m"), joinpath(d, "fsdat_simul.m"))
        txt = replace(read(src, String), "mh_replic=50" => "mh_replic=4",
                      "posterior_sampling_method='slice'," => "posterior_sampling_method='slice', posterior_sampler_options=('initial_step_size',1e-8),")
        write(joinpath(d, "s.mod"), txt)
        # default: the corrected call (ys0 passed), the run completes and the bug warning is logged
        logger = Test.TestLogger(min_level=Logging.Warn)
        ws = with_logger(logger) do
            octave() do
                JDyn.dynare(joinpath(d, "s.mod"); output="second", random=:octave, mcmc_rng=:octave, particle_rng=:octave)
            end
        end
        @test ws.oo_.posterior_mode.init_state isa JDyn.JDynCore.MStruct
        @test any(r -> get(r.kwargs, :dynare_bug, "") == "slice-init-state-missing-ys0", logger.logs)
        # replicate_dynare_bugs: Octave 8.4's message from set_all_parameters.m
        e = try
            with_logger(NullLogger()) do
                octave() do
                    JDyn.dynare(joinpath(d, "s.mod"); output="second", random=:octave, mcmc_rng=:octave, particle_rng=:octave, replicate_dynare_bugs=true)
                end
            end
            nothing
        catch e
            e
        end
        @test e !== nothing && occursin("structure has no member 'nvx'", sprint(showerror, e))
    end
end
