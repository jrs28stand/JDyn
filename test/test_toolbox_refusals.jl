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
        ("sensitivity(redform=1);", r"sensitivity \(dynare_sensitivity\) is not supported: Dynare's global sensitivity analysis"),
        ("r = report();", r"report is not supported: Dynare's reporting package"),
        ("bgp.write(M_);", r"bgp\.write is not supported: Dynare's balanced growth path package"),
        ("cherrypick('a', 'b', {'eq:x'}, true);", r"cherrypick / aggregate is not supported"),
        ("aggregate('toto.mod', {}, '', 'a', 'b');", r"cherrypick / aggregate is not supported"),
        ("x = equation.evaluate(1, 'eq:x', 2004);", r"equation\.\* is not supported"),
        ("dyn_ols('eq:x');", r"dyn_ols and the other equation estimators is not supported"),
        ("plot_contributions y ds1 ds0;", r"plot_contributions is not supported: Dynare's contribution plots")]
        err = _tb_run(body)
        @test err !== nothing && occursin(pat, sprint(showerror, err))
    end
    err = _tb_run("steady;"; shocks="shocks; var e; stderr 1; skew e = 1; end;")
    @test err !== nothing && occursin("skewness in the shocks block", sprint(showerror, err))
    # a file without them runs
    @test _tb_run("steady;") === nothing
end
