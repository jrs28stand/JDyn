# oo_.deterministic_simulation.block, the per-block success / error / iter of a model(block) (pydyn's comparer checks success and iter since
# 24 December 2026). test/review/block_status: the files and Dynare 7.2's struct array (Octave 8.4): block functions, bytecode with
# stack_solve_algo = 1, and a simulation that fails in its second block.
using JDyn, Test, Logging
import MAT as MATLIB

const BS_DIR = joinpath(@__DIR__, "review", "block_status")

@testset "deterministic_simulation.block: $name" for name in ("bs_mfile", "bs_lbj", "bs_fail")
    work = mktempdir()
    cp(joinpath(BS_DIR, name * ".mod"), joinpath(work, name * ".mod"))
    old = JDyn.octave_exact()
    ws = try
        JDyn.set_octave_exact!(true)
        with_logger(NullLogger()) do; redirect_stdout(devnull) do
            JDyn.dynare(joinpath(work, name * ".mod"); replicate_dynare_bugs=true, plots=false)
        end; end
    finally
        JDyn.set_octave_exact!(old)
    end
    ref = vec(MATLIB.matread(joinpath(BS_DIR, name * ".mat"))["block"]["success"])
    R = MATLIB.matread(joinpath(BS_DIR, name * ".mat"))["block"]
    B = ws.oo_.deterministic_simulation.block
    @test length(B) == length(ref)
    for k in eachindex(ref)
        @test B[k].success == ref[k]
        err, iter = vec(R["error"])[k], vec(R["iter"])[k]
        @test B[k].error ≈ err atol = 1e-12
        iter isa Number ? (@test B[k].iter == iter) : (@test isempty(B[k].iter))
        @test isempty(B[k].iterations)
    end
end
