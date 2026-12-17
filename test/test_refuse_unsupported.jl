# Run by dynare(), a MATLAB statement of the .mod file JDyn cannot run stops the file with an error naming the statement and why
# (Jacob's rule: honoured or refused, never ignored); it was skipped with a warning before. `JDyn.load` (the model only, nothing
# run) still skips such statements, taints what they assign and lists them in `model.matlab_skipped`.
using Test, Logging
import JDyn

const _RU_MODEL = """
var y; varexo e; parameters rho;
rho = 0.5;
model; y = rho*y(-1) + e; end;
shocks; var e; stderr 1; end;
"""

# a statement valid in MATLAB and Octave that JDyn's interpreter does not run (their results differ in orientation)
const _RU_STMT = "r = union([1 2], [3; 4]);"
const _RU_WHY = "union of a row and a column (MATLAB and Octave return different orientations)"

function _ru_run(body; load=false)
    d = mktempdir()
    f = joinpath(d, "ru.mod")
    write(f, _RU_MODEL * "\n" * body * "\n")
    with_logger(NullLogger()) do
        try
            (load ? JDyn.load(f) : JDyn.dynare(f; random=:octave), nothing)
        catch e
            (nothing, e)
        end
    end
end

@testset "dynare(): an unsupported MATLAB statement is refused, not skipped" begin
    # a plain statement
    _, err = _ru_run("x = 1;\n" * _RU_STMT * "\nz = 2;")
    @test err isa JDyn.ModelError
    msg = sprint(showerror, err)
    @test occursin("MATLAB statement \"r = union([1 2], [3; 4]);\" is not supported: " * _RU_WHY, msg)
    # a block whose condition cannot be evaluated
    _, err = _ru_run("if isempty(union([1 2], [3; 4]))\n  x = 1;\nend")
    @test err isa JDyn.ModelError
    @test occursin("MATLAB block \"if isempty(union([1 2], [3; 4]))\" is not supported: JDyn cannot evaluate its condition or range: " * _RU_WHY, sprint(showerror, err))
    # inside try: refused too (JDyn does not know whether Octave's statement fails), the catch branch does not run instead
    _, err = _ru_run("try\n  " * _RU_STMT * "\ncatch\n  r = 0;\nend")
    @test err isa JDyn.ModelError && occursin("is not supported: " * _RU_WHY, sprint(showerror, err))
    # a statement after a Dynare command (the file is running): refused where it stands
    _, err = _ru_run("stoch_simul(order=1, irf=0, noprint);\n" * _RU_STMT)
    @test err isa JDyn.ModelError && occursin("is not supported: " * _RU_WHY, sprint(showerror, err))
    # the acceptance worker classes it as a refusal ("not supported")
    @test occursin(r"not (yet )?(supported|implemented)|unsupported|cannot yet|does not support"i, sprint(showerror, err))
    # a file without such a statement runs as before
    ws, err = _ru_run("x = 1;\nstoch_simul(order=1, irf=0, noprint);\ny2 = oo_.dr.ghx;")
    @test err === nothing && ws.vars["y2"] == fill(0.5, 1, 1)
end

@testset "JDyn.load: unsupported MATLAB statements are still skipped and listed" begin
    m, err = _ru_run("x = 1;\n" * _RU_STMT * "\nz = 2;"; load=true)
    @test err === nothing
    @test length(m.matlab_skipped) == 1 && occursin("union of a row and a column", m.matlab_skipped[1][3])
end
