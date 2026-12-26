# Dynare toolboxes JDyn does not port are refused where a file reaches them (excluded by decision, Jacob 16 Dec 2026, as pydyn): an error
# naming the statement and the toolbox, not a warning that lets the file run on without their results.
using Test, Logging
import JDyn

const _TB_MODEL = """
var y; varexo e; parameters rho;
rho = 0.5;
model; y = rho*y(-1) + e; end;
"""

function _tb_run(body; shocks = "shocks; var e; stderr 1; end;")
    d = mktempdir()
    f = joinpath(d, "tb.mod")
    write(f, _TB_MODEL * shocks * "\n" * body * "\n")
    with_logger(NullLogger()) do
        try
            JDyn.dynare(f; random=:octave)
            nothing
        catch e
            e
        end
    end
end

@testset "toolbox refusals" begin
    for (body, pat) in [
        ("r = report();", r"report is not supported: Dynare's reporting package"),
        ("bgp.write(M_);", r"bgp\.write is not supported: Dynare's balanced growth path package")]
        err = _tb_run(body)
        @test err !== nothing && occursin(pat, sprint(showerror, err))
    end
    # structural BVARs: a file without a model block, whose only command is sbvar, ran with a warning and did nothing
    d = mktempdir()
    f = joinpath(d, "sv.mod")
    write(f, "var R Pie Y;\nvarobs Y Pie R;\nsvar_identification;\nlower_cholesky;\nend;\nsbvar(datafile=msdata,freq=4,initial_year=1959,final_year=2005,nlags=4);\n")
    @test_throws r"svar_identification is not supported: Dynare's Markov-switching" with_logger(() -> JDyn.dynare(f), NullLogger())
    # a file without them runs
    @test _tb_run("steady;") === nothing
end
