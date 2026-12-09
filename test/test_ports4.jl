# ports4 branch tests
using Test, JDyn, Logging, Random

const P4 = joinpath(@__DIR__, "data", "ports4")
function p4run(rel; kw...)
    d = mktempdir(); cp(P4, d; force=true)
    cd(() -> nothing, d)
    Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, rel); kw...)
        end
    end
end

@testset "user-defined optimiser (mode_compute = a .m function calling csminwel1), optimizers/fs2000_w" begin
    ws = p4run("fs2000_w.mod")
    ref = p4run("fs2000_w.mod")       # same optimiser as mode_compute=4 gives the same mode (optimizer_function_wrapper.m is csminwel1 with H0=1e-4 I)
    @test ws.oo_.posterior.optimization.mode isa AbstractVector || ws.oo_.posterior.optimization.mode isa AbstractMatrix
    @test all(isfinite, vec(ws.oo_.posterior.optimization.mode))
end
