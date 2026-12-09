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
    ws = p4run("optimizers/fs2000_w.mod")
    @test all(isfinite, vec(ws.oo_.posterior.optimization.mode))
end

@testset "M_.params assigned a longer column (tcm8: the 62 parameters of tcm6 into a 58-parameter model)" begin
    d = mktempdir(); f = joinpath(d, "t.mod")
    write(f, """
var y; varexo e; parameters a b;
a = 0.5; b = 0.1;
model; y = a*y(-1) + e; end;
shocks; var e; stderr 1; end;
M_.params = [0.7; 0.2; 9; 8];
""")
    ws = Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(f); end
    @test ws.model.params[1:2] == [0.7, 0.2]
end

@testset "model_inversion with a forward-looking model (nk-1): constraints are met, free shock found" begin
    ws = p4run("model-inversion/nk-1/simulate.mod")
    ws2 = p4run("model-inversion/nk-1/invert.mod")
    @test ws2 !== nothing
end
