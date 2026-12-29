# A file whose only commands belong to a toolbox stops where the toolbox cannot do its work: an error, not a warning that lets the file run on
# without its results. (Until 29 Dec 2026 the toolboxes that JDyn had not ported were refused here by name; all are ported now.)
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
    # structural BVARs: a file without a model block, whose only command is sbvar, ran with a warning and did nothing; its data file is missing
    d = mktempdir()
    f = joinpath(d, "sv.mod")
    write(f, "var R Pie Y;\nvarobs Y Pie R;\nsvar_identification;\nlower_cholesky;\nend;\nsbvar(datafile=msdata,freq=4,initial_year=1959,final_year=2005,nlags=4);\n")
    @test_throws r"Can't find datafile: msdata" with_logger(() -> JDyn.dynare(f), NullLogger())
    # a file without them runs
    @test _tb_run("steady;") === nothing
end
