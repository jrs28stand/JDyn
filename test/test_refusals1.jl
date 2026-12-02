# Refusals pass 1 (docs/REFUSALS.md items 4, 6, 1, 8, 13). The .mod files are Dynare 7.2's tests (test/ref_refusals1); several check
# themselves against a hand-made solution inside the file (strict equality), so running them without error is the test.
include("common.jl")

const RF1 = joinpath(@__DIR__, "ref_refusals1")

function rf1_run(files...; main=first(files))
    d = mktempdir()
    for f in files
        cp(joinpath(RF1, f), joinpath(d, f))
    end
    with_logger(NullLogger()) do
        JDyn.dynare(joinpath(d, main))
    end
end

@testset "refusals1" begin
    @testset "#4 pfwee learnt_in as a date (first/last_simulation_period of the setup)" begin
        for f in ("pfwee_learnt_in_dseries.mod", "pfwee_learnt_in_dseries_bare_1st_period.mod")
            ws = rf1_run(f, "pfwee_learnt_in.inc")
            @test size(ws.oo_.endo_simul, 2) == 9
        end
    end
end
