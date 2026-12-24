# lin-solve-zero-step beyond sim1.m with stack_solve_algo = 0 (test_rulings4.jl): stack_solve_algo = 2, robust_lin_solve, model(block) and
# sim1_linear.m. test/review/zero_step: the files and Dynare 7.2's status, error and path (Octave 8.4).
using JDyn, Test, Logging
import MAT as MATLIB

const ZS_DIR = joinpath(@__DIR__, "review", "zero_step")

function zs_run(name; rep)
    work = mktempdir()
    cp(joinpath(ZS_DIR, name * ".mod"), joinpath(work, name * ".mod"))
    lg = Test.TestLogger(min_level=Logging.Warn)
    old = JDyn.octave_exact()
    ws = try
        JDyn.set_octave_exact!(true)
        with_logger(lg) do; redirect_stdout(devnull) do
            JDyn.dynare(joinpath(work, name * ".mod"); replicate_dynare_bugs=rep, plots=false)
        end; end
    finally
        JDyn.set_octave_exact!(old)
    end
    ws, Set(String(r.kwargs[:dynare_bug]) for r in lg.logs if haskey(r.kwargs, :dynare_bug))
end

@testset "lin-solve-zero-step: $name" for name in ("zs_algo2", "zs_robust", "zs_block2", "zs_linear")
    ref = MATLIB.matread(joinpath(ZS_DIR, name * ".mat"))
    (wr, ids), (ws, _) = zs_run(name; rep=true), zs_run(name; rep=false)
    @test "lin-solve-zero-step" in ids
    d = wr.oo_.deterministic_simulation
    @test d.status == (ref["status"] != 0)
    @test d.error ≈ ref["error_"] rtol = 1e-3
    @test maximum(abs, wr.oo_.endo_simul .- ref["endo"]) < 1e-8
    c = ws.oo_.deterministic_simulation
    @test c.status
    if name == "zs_linear"
        @test maximum(abs, ws.oo_.endo_simul) > 1e-10      # Dynare's path is zero throughout
        @test c.error < 1e-20
    else
        @test c.error < 1e-12
    end
end
