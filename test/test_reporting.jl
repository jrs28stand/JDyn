# The report builder (src/reporting.jl): the .tex files are those of Dynare 7.2 under Octave (test/ref_report, from pydyn's
# tests/data/reporting, written by Octave from cases.mod and examples/reporting/collard_2001_reporting.mod; dates and times are
# masked), byte for byte, and the errors have Dynare's messages.
using JDyn, Test

const _REP = joinpath(@__DIR__, "ref_report")
_rep_mask(t) = replace(t, r"\d\d-[A-Z][a-z]{2}-\d{4} \d\d:\d\d:\d\d" => "DATE")
_rep_tex(dir) = sort!([relpath(joinpath(r, f), dir) for (r, _, fs) in walkdir(dir) for f in fs if endswith(f, ".tex")])
function _rep_same(made, ref)
    want = _rep_tex(ref)
    @test !isempty(want)
    @test _rep_tex(made) == want
    for p in want
        isfile(joinpath(made, p)) && @test _rep_mask(read(joinpath(made, p), String)) == read(joinpath(ref, p), String)
    end
end
function _rep_run(dir, name, text=read(joinpath(_REP, "$name.mod"), String))
    write(joinpath(dir, "$name.mod"), text)
    out = joinpath(dir, "stdout.txt")
    open(out, "w") do io
        redirect_stdout(() -> dynare(joinpath(dir, "$name.mod"); random=:octave, replicate_dynare_bugs=true), io)
    end
    read(out, String)
end

@testset "reporting" begin
    @testset "every element and option, and the errors" begin
        mktempdir() do dir
            out = _rep_run(dir, "cases")
            for c in ("c1", "c1b", "c2", "c3", "c4")
                _rep_same(joinpath(dir, c), joinpath(_REP, "cases_ref", c))
            end
            for f in ("first.csv", "named.csv")
                @test read(joinpath(dir, f)) == read(joinpath(_REP, "cases_ref", f))
            end
            @test filter(startswith("CASE"), split(out, '\n')) == readlines(joinpath(_REP, "cases_ref", "errors.txt"))
        end
    end
    @testset "Dynare's example collard_2001_reporting" begin
        mktempdir() do dir
            latex = Sys.which("pdflatex") !== nothing
            text = read(joinpath(_REP, "collard.mod"), String)
            latex || (text = replace(text, "r.compile();" => ""))
            _rep_run(dir, "collard", text)
            made = mkpath(joinpath(dir, "tex"))
            cp(joinpath(dir, "report.tex"), joinpath(made, "report.tex"))
            cp(joinpath(dir, "tmpRepDir"), joinpath(made, "tmpRepDir"))
            _rep_same(made, joinpath(_REP, "collard_ref"))
            latex && @test filesize(joinpath(dir, "report.pdf")) > 10000
        end
    end
    @testset "from Julia" begin
        mktempdir() do dir
            r = JDyn.report(directory=dir, showOutput=false, replicate_dynare_bugs=true)
            r.addPage(title="Data").addSection()
            r.addTable(title="Title of a data table")
            r.addData(data=Any["x_y" 1.25 NaN; "b" -0.00000001 2.675], column_names=["Name", "", "Var_2"])
            r.addVspace().addSection()
            r.addTable(showVlines=true, precision=3)
            r.addData(data=[1.0005 -2.5; 1e-7 Inf], tableAlignRight=true, tableRowIndent=2, tableRowColor="gray",
                      tableNaNSymb="n.a.", zeroTol=1e-3)
            r.addTable()
            r.addData(data=Any[NaN "z"], tablePrecision=0, tableNaNSymb="n.a.")
            r.write()
            _rep_same(dir, joinpath(_REP, "cases_ref", "c4"))
            @test r.numPages() == 1
            y = JDyn.dseries([1.0, 2.0, 3.0], "2001Q1", ["a"])
            g = JDyn.report(directory=joinpath(dir, "g"), showOutput=false)
            g.addPage().addSection().addGraph(data=y, showGrid=true)
            g.addTable(data=y, range=JDyn.dates("2001Q1", "2001Q3"))
            g.write()
            @test occursin("2001q1", read(joinpath(dir, "g", "tmpRepDir", "graph_pg1_sec1_row1_col1.tex"), String))
        end
    end
    @testset "errors and the compiler" begin
        @test_throws JDyn.MatlabError JDyn.report(showDate=1)
        @test_throws JDyn.MatlabError JDyn.report(colour="red")
        mktempdir() do dir
            text = "var y; varexo e;\nmodel; y = 0.5*y(-1) + e; end;\nshocks; var e; stderr 1; end;\nr = report(); r.compile('compiler', '/bin/sh');\n"
            _rep_run(dir, "bad", text)          # the statement is refused (skipped with a warning): the program is not run
            @test !isfile(joinpath(dir, "report.log")) && !isfile(joinpath(dir, "report.tex.log"))
            m = dynare(joinpath(dir, "bad.mod")).model
            @test any(s -> occursin("the compiler must be", string(s[3])), m.matlab_skipped)
        end
        mktempdir() do dir                      # create_sur_report stops as Dynare 7.2's does
            text = """var y; varexo res_y; parameters c_y; c_y = 0.5;
                model(linear);
                [name='eq_y']
                y = c_y*y(-1) + res_y;
                end;
                x = dseries([0.3; 0.5; 0.1; 0.7; 0.2; 0.9; 0.4; 0.8], dates('\$2000Q1'), 'y');
                sur(x);
                create_sur_report();
                """
            err = try _rep_run(dir, "sur", text); "" catch e; sprint(showerror, e) end
            @test occursin("column_names is not a recognized option to the Report_Table constructor", err)
        end
    end
end
