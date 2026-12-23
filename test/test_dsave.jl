# dseries / dates objects in MAT-files (`save` / `load`), as Dynare 7.2 under Octave 8.4 writes and reads them, and the
# Dynare 7.2 form of the model's generated Jacobian functions (M_.dynamic_g1_sparse_rowval/colval/colptr, the nine-argument
# <fname>.dynamic_g1) that Dynare's tests pac/var-5..9 and pac/trend-component-14 save next to a dseries.
# Octave fixture: test/ref_dsave/dsave_octave.mat (test/ref_dsave/r_dsave.m).
using Test, MAT, Logging
import JDyn

const DSDIR = joinpath(@__DIR__, "ref_dsave")
const DYNARE_TESTS = joinpath(get(ENV, "DYNARE_SRC", "/root/ref/dynare-7.2"), "tests")

# the script of r_dsave.m (the same series built by JDyn's dseries class)
const DS_SCRIPT = """
ts = dseries([1 2 3; 4 5 6; 7 8 9.5; NaN 11 12], dates('2000M11'), {'b','a_x','c'}, {'\\beta','a_x','c'});
ts = ts.log();
ts = ts.tag('type');
ts = ts.tag('type', 'b', 'Flow');
ts = ts.tag('type', 'c', 'Stock');
ts = ts.tag('unit');
ts = ts.tag('unit', 'a_x', 'EUR');
q = dseries([1; 2], dates('1999Q4'), 'y');
e = dseries();
d = dates('2001Q1'):dates('2001Q4');
"""

same_data(a, b) = size(a) == size(b) && all(isnan.(a) .== isnan.(b)) && a[.!isnan.(a)] == b[.!isnan.(b)]
function same_ds(a::JDyn.MDseries, b::JDyn.MDseries)
    same_data(a.data, b.data) && a.name == b.name && a.tex == b.tex && a.ops == b.ops && a.dates.freq == b.dates.freq &&
        a.dates.time == b.dates.time && length(a.tags) == length(b.tags) &&
        all(p.first == q.first && isequal(p.second, q.second) for (p, q) in zip(a.tags, b.tags))
end

@testset "dseries and dates in MAT-files" begin
    w = JDyn.mrun(DS_SCRIPT)
    @testset "Octave's file reads back as the dseries / dates JDyn builds" begin
        f = JDyn.mat_read(joinpath(DSDIR, "dsave_octave.mat"))
        for k in ("ts", "q", "e")
            o = JDyn._mat_value(f[k])
            @test o isa JDyn.MDseries
            @test same_ds(o, w[k])
        end
        o = JDyn._mat_value(f["ts"])
        @test o.tex == ["\\beta", "a_x", "c"] && o.ops == ["log(b)", "log(a_x)", "log(c)"] && o.dates.freq == 12
        @test o.tags == ["type" => Any["Flow", nothing, "Stock"], "unit" => Any[nothing, "EUR", nothing]]
        d = JDyn._mat_value(f["d"])
        @test d isa JDyn.MDates && d.freq == 4 && d.time == w["d"].time
    end

    @testset "save / load round trip (run by dynare(): file access allowed)" begin
        dir = mktempdir()
        JDyn.ALLOW_RANDOM[] = true
        try
            r = JDyn.mrun(DS_SCRIPT * "save('rt.mat', 'ts', 'q', 'e', 'd');\nr = load('rt.mat');\nsave rt2.mat ts\nr2 = load('rt2.mat');\n";
                          directory=dir)
            for k in ("ts", "q", "e")
                @test r["r"][k] isa JDyn.MDseries
                @test same_ds(r["r"][k], w[k])
            end
            @test same_ds(r["r2"]["ts"], w["ts"])                # command form of save
            @test r["r"]["d"] isa JDyn.MDates && r["r"]["d"].freq == 4 && r["r"]["d"].time == w["d"].time
            # the file holds objects of Dynare's classes (fields as Octave writes them), not structs
            f = MAT.matread(joinpath(dir, "rt.mat"))
            @test f["ts"] isa MAT.MatlabClassObject && f["ts"].class == "dseries"
            @test Set(k for k in keys(f["ts"]) if k != "jdyn_field_order") == Set(["data", "dates", "name", "ops", "tags", "tex"])
            @test f["ts"]["dates"] isa MAT.MatlabClassObject && f["ts"]["dates"].class == "dates"
            @test f["d"] isa MAT.MatlabClassObject && f["d"].class == "dates"
            # the loaded series is a dseries: its methods work
            r2 = JDyn.mrun("s = load('rt.mat'); l = s.q.lag(1); x = l.data; n = s.ts.nobs; f = s.ts.dates.freq;"; directory=dir)
            @test isnan(r2["x"][1]) && r2["x"][2] == 1.0 && r2["n"] == 4.0 && r2["f"] == 12.0
        finally
            JDyn.ALLOW_RANDOM[] = false
        end
    end

    @testset "command forms in a .mod file run by dynare()" begin
        dir = mktempdir()
        write(joinpath(dir, "cf.mod"), """
var y; varexo e; parameters rho; rho = 0.5;
model; y = rho*y(-1) + e; end;
ts = dseries([1; 2; 3], '2000Q1', 'y');
save cf_ts.mat ts
clear ts
load cf_ts.mat
x = ts.data;
save cf_x.mat x
delete cf_x.mat
""")
        ws = cd(dir) do
            with_logger(NullLogger()) do; JDyn.dynare(joinpath(dir, "cf.mod")); end
        end
        @test ws.vars["ts"] isa JDyn.MDseries && ws.vars["ts"].name == ["y"] && ws.vars["ts"].dates.freq == 4
        @test vec(ws.vars["x"]) == [1.0, 2.0, 3.0]
        @test isfile(joinpath(dir, "cf_ts.mat")) && !isfile(joinpath(dir, "cf_x.mat"))      # `delete file` (command form) as delete('file')
    end

    @testset "an object of another class is refused on load" begin
        @test_throws JDyn.Unsupported JDyn._mat_value(JDyn.MatObject(Dict{String,Any}("a" => 1.0), "myclass"))
    end
end

# Dynare's tests/pac/var-5: example1.mod saves residual, g1 (M_.dynamic_g1_sparse_* and the nine-argument dynamic_g1) and the
# dseries TrueData; substitution.mod loads them and checks its own against them (an error if the simulations differ)
@testset "predecessor / successor pair: pac/var-5 example1 -> substitution" begin
    src = joinpath(DYNARE_TESTS, "pac", "var-5")
    if !isdir(src)
        @warn "Dynare's tests/pac/var-5 not found: pair test skipped"
    else
        dir = mktempdir()
        cp(src, joinpath(dir, "var-5"))
        d = joinpath(dir, "var-5")
        ws1 = cd(d) do
            with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "example1.mod"); random=:octave); end
        end
        @test isfile(joinpath(d, "example1.mat"))
        f = MAT.matread(joinpath(d, "example1.mat"))
        @test f["TrueData"] isa MAT.MatlabClassObject && f["TrueData"].class == "dseries"
        n, nx = ws1.model.n_endo, ws1.model.n_exo
        @test size(f["g1"]) == (n, 3n + nx)                       # Dynare 7.2's layout: every column of y and x
        @test size(f["residual"]) == (n, 1)
        ws2 = cd(d) do
            with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "substitution.mod"); random=:octave); end
        end
        ex = ws2.vars["example1"]
        @test ex["TrueData"] isa JDyn.MDseries
        @test maximum(abs.(ex["TrueData"].data .- ws2.vars["TrueData"].data)) <= 1e-9
        # what example1 saved comes back unchanged (substitution's own residual / g1 have other sizes: the file only warns, as in Octave)
        @test ex["residual"] == ws1.vars["residual"] && ex["g1"] == ws1.vars["g1"]
        @test ex["TrueData"].name == ws1.vars["TrueData"].name && ex["TrueData"].dates.time == ws1.vars["TrueData"].dates.time
        @test !isfile(joinpath(d, "example1.mat"))               # substitution.mod deletes it
    end
end

@testset "save over a file JDyn did not write: replaced, the original kept once" begin
    mktempdir() do d
        f = joinpath(d, "x.mat"); write(f, "someone else's")
        @test_logs (:warn, r"was not written by JDyn") JDyn._keep_original(f)
        JDyn.mat5_write(f, "a" => 1.0)
        @test_logs JDyn._keep_original(f)                                    # JDyn's own: replaced without a word
        @test read(f * ".orig", String) == "someone else's"
        write(f, "another"); @test_logs (:warn, r"kept as x.mat.orig2") JDyn._keep_original(f)
        write(f, "another"); @test_logs (:warn, r"kept as x.mat.orig2") JDyn._keep_original(f)
        @test sort(readdir(d)) == ["x.mat", "x.mat.orig", "x.mat.orig2"]
        @test_throws JDyn.Unsupported JDyn._keep_original(joinpath(d, "x.txt"))
        symlink(f, joinpath(d, "l.mat")); @test_throws JDyn.Unsupported JDyn._keep_original(joinpath(d, "l.mat"))
    end
end

@testset "a MAT-file of level 7.3 goes through MAT.jl, loaded by the first one" begin
    mktempdir() do d
        f = joinpath(d, "a.mat"); MAT.matwrite(f, Dict("x" => [1.0 2.0], "s" => Dict("q" => "t")))
        code = "using JDyn; r = JDyn.mat_read(ARGS[1]); print(r[\"x\"][2], r[\"s\"][\"q\"], any(k -> k.name == \"MAT\", keys(Base.loaded_modules)))"
        @test readchomp(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) -e $code $f`) == "2.0ttrue"
    end
end
