# Dynare's faults that Jacob ruled on in the evening of 29 December 2026, second half (balanced growth, shock decomposition figures, dseries, report builder):
# the corrected behaviour against an independent answer, Dynare's with replicate_dynare_bugs. Models and cases follow pydyn's tests.
using Test, Logging, LinearAlgebra
import JDyn
const NB = JDyn.JDynCore
const NREF = joinpath(@__DIR__, "ref_optrest", "shockdec")

"`f()`, the ids of the bugs it warns about and the other warnings; output is dropped."
function warned(f)
    NB.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Info)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    bug(r) = r.group == :dynare_bug
    v, unique(String[r.kwargs[:dynare_bug] for r in l.logs if bug(r)]), String[string(r.message) for r in l.logs if !bug(r)]
end
function stopped(f)
    try
        warned(f)
        ""
    catch e
        e isa InterruptException && rethrow()
        sprint(showerror, e)
    end
end
function nrun(text; files=(), dir=mktempdir(), name="m", rep=false, kw...)
    foreach(f -> cp(f, joinpath(dir, basename(f)); force=true), files)
    write(joinpath(dir, name * ".mod"), text)
    warned(() -> JDyn.dynare(joinpath(dir, name * ".mod"); display=false, replicate_dynare_bugs=rep, kw...))
end

@testset "bgp-params-12-decimals" begin
    text = read(joinpath(@__DIR__, "ref_bgp", "bp", "bp.mod"), String)              # y = theta*x/1e-13 with theta = 1e-13, at y = x = 1.02
    for rep in (false, true)
        ws, ids, _ = nrun(text; name="bp", rep=rep)
        F = vec(ws.oo_.bgp.F)
        @test ids == ["bgp-params-12-decimals"]
        @test rep ? F[2] ≈ 1.02 : maximum(abs, F) < 1e-12
    end
    ws, ids, _ = nrun("var x; parameters g; g = 1.02; model; x = g*x(-1); end;\nbgp.write(M_);"; name="back")
    @test isempty(ids) && isfile(joinpath(ws.model.mod_dir, "+back", "bgpfun.m"))
end

# ====================================================================== shock decompositions
function forecast_mod(fp=nothing; forward=true, line="")
    y, x, Y, X = 0.0, 0.0, Float64[], Float64[]
    for t in 1:30                                        # any data will do
        y = 0.8y + 0.5 * sin(3.1t + 0.7t^2)
        x = 0.5x + 0.3y + 0.5 * cos(1.7t + 0.3t^2)
        push!(Y, round(y; digits=6)); push!(X, round(x; digits=6))
    end
    d = mktempdir()
    write(joinpath(d, "d.m"), "y=[$(join(Y, " "))];\nx=[$(join(X, " "))];\n")
    """
    var y x$(forward ? " z" : ""); varexo e u; parameters a b c;
    a=0.8; b=0.5; c=0.3;
    model(linear);
    y = a*y(-1) + e;
    x = b*x(-1) + c*y(-1) + u;
    $(forward ? "z = 0.5*z(+1) + y;" : "")
    end;
    shocks; var e; stderr 0.5; var u; stderr 0.5; end;
    varobs y x;
    options_.parameter_set = 'calibration';
    $(fp === nothing ? "" : "options_.shock_decomp.forecast_params = [$(join(fp, ";"))];")
    $line
    calib_smoother(datafile=d);
    realtime_shock_decomposition(forecast=3, nobs=30, save_realtime=[20], presample=4);
    """, (joinpath(d, "d.m"),)
end
frun(fp=nothing; rep=false, kw...) = ((text, files) = forecast_mod(fp; kw...); nrun(text; files=files, rep=rep))
@testset "realtime decomposition with forecast_params ($(forward ? "forward" : "backward")-looking model)" for forward in (true, false)
    pool(ws, f) = ws.oo_[f]["pool"]
    base, ids, _ = frun(; forward=forward)
    @test isempty(ids)
    f = "realtime_forecast_shock_decomposition"
    same, _, _ = frun([0.8, 0.5, 0.3]; forward=forward)
    @test pool(same, f) ≈ pool(base, f) atol = 1e-12
    other, ids, _ = frun([0.5, 0.5, 0.3]; forward=forward)
    @test ids == (forward ? ["realtime-decomp-forecast-params"] : ["realtime-decomp-backward-model", "realtime-decomp-forecast-params"])
    r = "realtime_shock_decomposition"
    last_, was = pool(other, r)[1, end, :], pool(base, r)[1, end, :]
    @test last_[31:33] ≈ 0.5 .* last_[30:32] rtol = 1e-12                       # y after the data: the a of forecast_params
    @test was[31:33] ≈ 0.8 .* was[30:32] rtol = 1e-12
    @test last_[1:30] ≈ was[1:30]
    @test dropdims(sum(pool(other, r)[:, 1:end-1, :]; dims=2); dims=2) ≈ pool(other, r)[:, end, :] atol = 1e-12
    fp = [0.5, 0.5, 0.3]
    if forward
        @test occursin("matrix cannot be indexed with", stopped(() -> frun(fp; rep=true)))
    else
        @test occursin("nonconformant arguments", stopped(() -> frun(fp; rep=true, forward=false, line="check;")))
        @test occursin("matrix cannot be indexed with", stopped(() -> frun(fp; rep=true, forward=false, line="options_.qz_criterium = 0.999999;")))
    end
    forward && @test occursin("one value for each of the 3 parameters", stopped(() -> frun([0.5, 0.5])))
end

const QDATA = (joinpath(NREF, "q.mat"),)
qhead(case) = replace(first(split(read(joinpath(NREF, "$case.mod"), String), "options_.initial_date")), "\nshock_decomposition(" => "\nshock_decomposition(nograph, ")
const QD = "options_.initial_date=dates('2000Q1');\noptions_.plot_shock_decomp.q2a.qname='y';\n"
const QN = "options_.plot_shock_decomp.q2a.name='yy';\n"
"What the last `plot_shock_decomposition` of `ws` draws, before the plot dates."
drawn(ws, vars; kw...) = warned(() -> NB.shock_decomposition_plot_data(ws, vars; crop=false, kw...))[1]
@testset "q2a: what Dynare stops on" begin
    # without name: the numbers of the same call with one
    cmd = "plot_shock_decomposition(type=aoa, realtime=1) y;\n"
    ws, ids, _ = nrun(qhead("r1") * QD * cmd; files=QDATA)
    named, none, _ = nrun(qhead("r1") * QD * QN * cmd; files=QDATA)
    @test ids == ["q2a-without-name-stops"] && isempty(none)
    a, b = drawn(ws, ["y"]), drawn(named, ["y"])
    @test isequal(a.z, b.z) && a.names == ["Gy_A"] && b.names == ["Gyy"]
    @test occursin("gtxt", stopped(() -> nrun(qhead("r1") * QD * cmd; files=QDATA, rep=true)))
    # an auxiliary variable without a realtime decomposition: type 7, the annual sum of the product of y and p (levels)
    aux = "options_.plot_shock_decomp.q2a.aux.y='p';\noptions_.plot_shock_decomp.q2a.aux.type=1;\noptions_.plot_shock_decomp.q2a.aux.islog=0;\n" *
          "options_.plot_shock_decomp.q2a.aux.GYTREND0=0;\noptions_.plot_shock_decomp.q2a.type=7;\noptions_.plot_shock_decomp.q2a.plot=2;\n"
    text = qhead("r0") * QD * QN * aux * "plot_shock_decomposition(type=aoa) y;\n"
    ws, ids, _ = nrun(text; files=QDATA)
    @test ids == ["q2a-aux-without-realtime-stops", "aoa-decomposition-first-year-dropped"]
    D = drawn(ws, ["y"])
    z, ss = ws.oo_.shock_decomposition, vec(ws.oo_.steady_state)
    iy, ip = ws.model.ie["y"], ws.model.ie["p"]
    product = (z[iy, end, :] .+ ss[iy]) .* (z[ip, end, :] .+ ss[ip])
    @test D.z[1, end, :] ≈ [sum(product[4k-3:4k]) - 4 * ss[iy] * ss[ip] for k in axes(D.z, 3)] rtol = 1e-9
    @test vec(sum(D.z[1, 1:end-1, :]; dims=1)) ≈ D.z[1, end, :] atol = 1e-10
    @test occursin("without realtime", stopped(() -> nrun(text; files=QDATA, rep=true)))
    # an entry without aux
    text = qhead("r0") * QD * QN * "squeeze_shock_decomposition y;\n"
    ws, ids, _ = nrun(text; files=QDATA)
    @test ids == ["q2a-entry-without-aux-stops"] && size(ws.oo_.shock_decomposition, 1) == 1
    @test occursin("no field aux", stopped(() -> nrun(text; files=QDATA, rep=true)))
end
@testset "q2a-type-4-complex" begin
    y, ss = [0.5, -2.0, 0.3, 0.2, 1.0, 1.0, 1.0, 1.0], 1.0                      # levels 1.5, -1, 1.3, 1.2 in the first year, 2 in the second
    @test occursin("needs a series that keeps its sign", stopped(() -> NB.quarterly2annual(y, ss; type=4)))
    (ya, yass, gya, gyass), ids, _ = warned(() -> NB.quarterly2annual(y, ss; type=4, replicate=true))
    @test ids == ["q2a-type-4-complex"]
    @test ya ≈ [(1.5 * 1.3 * 1.2)^0.25 * cispi(1 / 4) - 1, 1.0] rtol = 1e-12
    @test isempty(warned(() -> NB.quarterly2annual(abs.(y), ss; type=4))[2])
    # Octave's complex numbers (r_type4.m): alone, and in the numerator of a ratio
    r = NB.mat_read(joinpath(NREF, "type4.mat"))
    cols(k) = (vec(r[k * "_re"]) .+ im .* vec(r[k * "_im"]))
    close(a, b) = all(isnan(x) && isnan(y) || abs(x - y) < 1e-13 for (x, y) in zip(a, b))
    (ya, yass, gya, gyass), _, _ = warned(() -> NB.quarterly2annual(vec(r["y"]), 1.0, 0.01; type=4, replicate=true))
    @test close(ya, cols("ya")) && close(gya, cols("gya")) && yass ≈ r["yass"] && gyass ≈ r["gyass"]
    aux = (y=vec(r["p"]), yss=2.0, type=[4, 1], islog=0, GYTREND0=0.002)
    (ya, yass, gya, gyass), _, _ = warned(() -> NB.quarterly2annual(vec(r["y"]), 1.0, 0.01; type=8, aux=aux, replicate=true))
    @test close(ya, cols("ya8")) && close(gya, cols("gya8")) && yass ≈ r["yass8"] && gyass ≈ r["gyass8"]
end
@testset "plot-dates-outside-sample-stop: $dates" for (dates, stop, note, some) in (("plot_init_date=1990Q1", "not in the sample", "start at the first period", true),
        ("plot_init_date=2050Q1", "not in the sample", "nothing to plot", false), ("plot_end_date=2050Q1", "after the last observation", "end at the last period", true),
        ("plot_end_date=1990Q1", "before the first plotted period", "nothing to plot", false))
    text = qhead("r0") * "options_.initial_date=dates('2000Q1');\nplot_shock_decomposition($dates) y;\n"
    ws, ids, other = nrun(text; files=QDATA, plots=true)
    @test ids == ["plot-dates-outside-sample-stop"] && any(m -> occursin(note, m), other)
    @test any(startswith("m_shock_decomposition_y"), basename.(get(ws.state, :figure_files, String[]))) == some
    @test occursin(stop, stopped(() -> nrun(text; files=QDATA, plots=true, rep=true)))
end
@testset "initial_condition_decomposition: label and file (replicate $rep)" for rep in (false, true)
    text = qhead("r0") * "options_.parameter_set='calibration';\ninitial_condition_decomposition(write_xls) y;\ninitial_condition_decomposition(detail_plot) y;\n"
    figs = Any[]
    NB._DISPLAY_HOOK[] = f -> push!(figs, f)
    ws, ids, _ = try
        nrun(replace(text, "display=false" => ""); files=QDATA, rep=rep, plots=true)
    finally
        NB._DISPLAY_HOOK[] = nothing
    end
    @test ids == ["initval-decomposition-label", "initval-decomposition-file-names"]
    @test basename.(ws.state[:spreadsheets]) == [rep ? "m_shock_decomposition.xlsx" : "m_initval_decomposition.xlsx"]
    names, _, _ = NB.read_xlsx(ws.state[:spreadsheets][1], "y", nothing)
    want = rep ? "Initial values" : "All shocks"
    @test want in vec(string.(names)) && !((rep ? "All shocks" : "Initial values") in vec(string.(names)))
    svg = [read(f, String) for f in ws.state[:figure_files] if occursin("initval_decomposition_y", f)]
    @test length(svg) == 2 && all(s -> occursin(">$want<", s), svg)
end

# ====================================================================== dseries
const DHEAD = "a = dseries([1 2;3 4;5 6;7 8], dates('2000Q1'), {'a';'b'}); b = dseries([1;2;3], dates('2005Q1'), 'c');\n"
drun(s, rep=false) = warned(() -> JDyn.mrun(DHEAD * s; replicate_dynare_bugs=rep))[1:2]
tagvals(c) = [v === nothing || (v isa AbstractArray && isempty(v)) ? nothing : Float64(v isa Real ? v : v[1]) for v in c.items]
@testset "dseries" begin
    script = "a = dseries([1 10; 2 20], dates('2000Q3'), {'a';'b'});\np = dseries([1 1; 2 4; 4 8], dates('2000Q1'), {'c';'d'}); r = backcast(a, p); d = r.data;"
    for (rep, want) in ((false, [0.25 1.25; 0.5 5.0]), (true, [0.25 0.125; 0.5 0.5]))
        w, ids = drun(script, rep)
        @test w["d"] == vcat(want, [1.0 10; 2 20]) && ids == ["dseries-backcast-first-variable"]
    end
    @test isempty(drun(replace(script, "[1 10; 2 20]" => "[1 1; 2 20]"))[2])

    script = "a.tag('u'); a.tag('u','a',1); c = dseries([1;2], dates('2000Q1'), 'c'); c.tag('u'); c.tag('u','c',3);\nr = [c, a]; g = r.tags.u;"
    for (rep, want) in ((false, [3, 1, nothing]), (true, [3, 3]))                         # c's values twice: as Octave
        w, ids = drun(script, rep)
        @test tagvals(w["g"]) == want && ids == ["dseries-horzcat-tags"]
    end
    @test isempty(drun("c = dseries([1;2], dates('2000Q1'), 'c'); c.tag('u'); r = [a, c]; g = r.tags.u;")[2])

    script = "a.tag('v'); a.tag('u'); a.tag('v','a',1); a.tag('u','a',2);\nc = dseries([1;2], dates('2000Q1'), 'c'); c.tag('v'); c.tag('u'); c.tag('v','c',3); c.tag('u','c',4);\n" *
             "a.c = c; g = a.tags.v; h = a.tags.u;"
    for (rep, g, h) in ((false, [1, nothing, 3], [2, nothing, 4]), (true, [2, nothing, 4], [1, nothing, 3]))
        w, ids = drun(script, rep)
        @test tagvals(w["g"]) == g && tagvals(w["h"]) == h && ids == ["dseries-merge-tags"]
    end
    script = "x = dseries([1;2], dates('2000Q1'), 'x'); x.tag('z'); y = dseries([1;2], dates('2000Q1'), 'y');\ny.tag('a'); y.tag('z'); y.tag('z','y',2); x.y = y; g = x.tags.z;"
    @test tagvals(drun(script)[1]["g"]) == [nothing, 2]
    @test occursin("out of bound", stopped(() -> JDyn.mrun(DHEAD * script; replicate_dynare_bugs=true)))

    for rep in (false, true)                                                             # insert after the last variable: in both modes, without a word
        w, ids = drun("r = insert(a, dseries([1;2;3], dates('2000Q1'), 'c'), 3); d = r.data; n = r.name;", rep)
        @test w["n"].items == ["a", "b", "c"] && isequal(w["d"], [1 2 1; 3 4 2; 5 6 3; 7 8 NaN]) && isempty(ids)
    end

    # 2000Q1-2000Q4 and 2005Q1-2005Q3: align_.m stops, except in [a, b] and merge (ruling of 30 December 2026)
    far = "b = dseries([1;2;3], dates('2005Q1'), 'c'); "
    for stmt in ("insert(a, b, 1)", "insert(a, b, 3)", "a + b", "a - b", "a*b", "b/a"), rep in (false, true)
        said = stopped(() -> JDyn.mrun(DHEAD * far * "r = $stmt;"; replicate_dynare_bugs=rep))
        @test occursin(r"at least one common date! The first covers 200.Q1 to 200.Q[34], the second 200.Q1 to 200.Q[34]", said) && occursin("Use [a, b]", said) == occursin("insert", stmt)
    end
    for rep in (false, true), script in ("r = [a, b]; d = r.data;", "a.c = b; d = a.data;")
        @test size(drun(far * script, rep)[1]["d"]) == (23, 3)
    end
    for start in ("2000Q4", "1999Q3")                                                    # one date in common is enough, on either side
        @test size(drun("b = dseries([1;2;3], dates('$start'), 'c'); r = insert(a, b, 1); d = r.data;", true)[1]["d"]) == (6, 3)
    end

    script = "t = onesidedhptrend(a, 100, 'hpfilter'); c = onesidedhpcycle(a, 100, 'hpfilter'); d = t.data + c.data;"
    w, ids = drun(script)
    @test w["d"] ≈ [1 2; 3 4; 5 6; 7 8] rtol = 1e-12
    @test ids == ["dseries-onesided-hp-parameter-stops", "dseries-onesided-hp-start"]
    @test occursin("Invalid call", stopped(() -> JDyn.mrun(DHEAD * script; replicate_dynare_bugs=true)))
    @test isempty(drun("t = onesidedhptrend(a, 100);", true)[2])
    for rep in (false, true)
        @test occursin("Unknown option", stopped(() -> JDyn.mrun(DHEAD * "t = onesidedhptrend(a, 100, 'x');"; replicate_dynare_bugs=rep)))
    end
    # the filter written out: state (trend(t|t-1), trend(t-1)), covariance 1e5 I, trend(t) = 2 trend(t-1) - trend(t-2) + shock
    y = [1.0, 3, 4, 8, 9, 14]
    n, lam = length(y), 100.0
    K = zeros(n - 2, n)
    for i in 1:n-2; K[i, i:i+2] = [1, -2, 1]; end
    h = (I + lam * K'K) \ y                                                              # the two-sided HP trend
    function cycle(x)
        P, A, out = [1e5 0; 0 1e5], [2.0 -1; 1 0], Float64[]
        for v in y
            g = P[:, 1] / (P[1, 1] + 1)
            x = x .+ g .* (v - x[1])                                                     # updated: x[1] is trend(t|t)
            push!(out, v - x[1])
            P = P - g * P[1:1, :]
            x, P = A * x, A * P * A' + [1/lam 0; 0 0]
        end
        out
    end
    script = "y = dseries([1;3;4;8;9;14], dates('2000Q1'), 'y'); c = onesidedhpcycle(y, 100, 'hpfilter'); d = c.data;"
    (good, i1), (theirs, i2) = drun(script), drun(script, true)
    @test i1 == i2 == ["dseries-onesided-hp-start"]
    @test vec(good["d"]) ≈ cycle([h[1], 2h[1] - h[2]]) rtol = 1e-8
    @test vec(theirs["d"]) ≈ cycle([h[1], h[2]]) rtol = 1e-8
    @test 0 < maximum(abs, good["d"] - theirs["d"]) < 1e-2
end

# ====================================================================== reports
series(n, v=[1.0, 2, 3]) = JDyn.dseries(v, "2001Q1", [n])
function onepage(dir, rep; cols=1, kw...)
    r = JDyn.report(; directory=dir, showOutput=false, replicate_dynare_bugs=rep, kw...)
    r.addPage(title="p").addSection(cols=cols)
end
rtext(dir, f="report_pg1.tex") = read(joinpath(dir, "tmpRepDir", f), String)
@testset "report builder (replicate $rep)" for rep in (false, true)
    latex = Sys.which("pdflatex") !== nothing
    mktempdir() do dir
        function spaced(d; last=false)
            r = onepage(d, rep; cols=2)
            r.addGraph(data=series("a")).addGraph(data=series("b")).addVspace()
            last || r.addGraph(data=series("c"))
            r.write()
            rtext(d)
        end
        tex, ids, _ = warned(() -> spaced(joinpath(dir, "v")))
        @test ids == ["report-vspace-ends-section"] && occursin("graph_pg1_sec1_row2_col1", tex) == !rep
        r = onepage(joinpath(dir, "v2"), rep; cols=3)                                      # a space in the second of three columns: a new row
        _, ids, _ = warned(() -> r.addGraph(data=series("a")).addVspace().addGraph(data=series("b")).write())
        @test ids == ["report-vspace-ends-section"] && occursin("graph_pg1_sec1_row2_col1", rtext(joinpath(dir, "v2"))) == !rep
        @test isempty(warned(() -> spaced(joinpath(dir, "v3"); last=true))[2])

        d = joinpath(dir, "t")
        r = onepage(d, rep).addTable(title="Title of a data table").addData(data=[1.0 2.0])
        @test warned(r.write)[2] == ["report-data-table-title-dropped"]
        @test occursin("Title of a data table", rtext(d, "table_pg1_sec1_row1_col1.tex")) == !rep

        r = onepage(joinpath(dir, "g"), rep).addGraph().addSeries(data=series("a"))
        rep ? (@test occursin("without any option", stopped(r.write))) : (@test warned(r.write)[2] == ["report-graph-without-options"])

        a, b = series("a"), series("b", [1.0, 3, 5])
        r = onepage(joinpath(dir, "f"), rep).addGraph(data=a).addSeries(data=b, graphFanShadeColor="red")
        @test warned(r.write)[2] == ["report-fan-chart-renames-series"] && b.name == [rep ? "2" : "b"]

        cd(dir) do
            r = onepage("c", rep).addGraph(data=series("a"), writeCSV=true).addTable(data=series("a"), writeCSV=true, tableName="tab.tex")
            @test warned(r.write)[2] == ["report-writecsv-file-name"]
            made = [f for f in ("dynare_series.csv", "tab.csv", "c/tmpRepDir/graph_pg1_sec1_row1_col1.csv", "c/tmpRepDir/tab.csv") if isfile(f)]
            @test made == (rep ? ["dynare_series.csv", "tab.csv"] : ["c/tmpRepDir/graph_pg1_sec1_row1_col1.csv", "c/tmpRepDir/tab.csv"])
            @test split(read(made[1], String), "\n")[2] == "2001Q1,               1"
            if latex
                r = JDyn.report(directory="sub", showOutput=false, replicate_dynare_bugs=rep)
                r.addPage(latex="Raw \\LaTeX{} page", pageDirName="raw")
                rep ? (@test occursin("error in compiling", stopped(r.compile))) :
                      (@test warned(r.compile)[2] == ["report-latex-page-path"] && isfile("sub/report.pdf"))
                r = JDyn.report(showOutput=false, replicate_dynare_bugs=rep, fileName="here")
                r.addPage(latex="x", pageDirName="raw")
                @test isempty(warned(r.compile)[2])                                       # directory '.': nothing differs
            end
        end
        if latex
            r = JDyn.report(directory=joinpath(dir, "bad"), header="\\nosuchcommand", replicate_dynare_bugs=rep)
            warned(() -> r.addPage().addSection().addVspace())
            rep ? (@test warned(r.compile)[2] == ["report-compile-errors-ignored"]) : (@test occursin("There was an error in compiling report.pdf", stopped(r.compile)))
            @test !isfile(joinpath(dir, "bad", "report.pdf"))
        end
    end
    # create_sur_report from a .mod file
    text = """var y; varexo res_y; parameters c_y; c_y = 0.5;
        model(linear);
        [name='eq_y']
        y = c_y*y(-1) + res_y;
        end;
        x = dseries([0.3; 0.5; 0.1; 0.7; 0.2; 0.9; 0.4; 0.8], dates('\$2000Q1'), 'y');
        sur(x);
        create_sur_report();
        """
    if rep
        @test occursin("column_names is not a recognized option to the Report_Table constructor", stopped(() -> nrun(text; rep=true)))
    elseif latex
        dir = mktempdir()
        ws, ids, _ = nrun(text; dir=dir)
        @test "report-sur-column-names" in ids && isfile(joinpath(dir, "report.pdf"))
        s = ws.oo_.sur[first(keys(ws.oo_.sur))]
        table = rtext(dir, "table_pg1_sec2_row1_col1.tex")
        val(x) = NB._rfmt("%.5f", Float64(first(x)))
        @test occursin("Estimates & t-statistic & Std. Error", table) && occursin("c\\_y & $(val(s.beta)) & $(val(s.tstat)) & $(val(s.stderr))", table)
        @test occursin("Durbin-Watson: ", rtext(dir))
    end
end

@testset "conditional_likelihood.order: the ordinary likelihood, with a warning" begin
    text = """var y; varexo e; parameters r; r = 0.5;
        model(linear); y = r*y(-1) + e; end;
        shocks; var e; stderr 0.4; end;
        estimated_params; r, 0.5, 0, 0.99; end;
        varobs y;
        ORDER
        estimation(datafile=d, mode_compute=0, cova_compute=0, nograph STATUS);
        """
    d = joinpath(mktempdir(), "d.m")
    write(d, "y=[$(join(round.(sin.(1:20) .* 0.4; digits=4), " "))]';\n")
    lik(order, status) = nrun(replace(text, "ORDER" => order, "STATUS" => status); files=(d,))
    (a, ia, wa), (b, _, _), (c, _, _) = lik("options_.conditional_likelihood.order = 2;", ", conditional_likelihood"), lik("", ""), lik("", ", conditional_likelihood")
    value(ws) = NB.log_likelihood(ws.state[:est_last].est, [0.5])
    @test value(a) == value(b) && value(a) != value(c) && isempty(ia) && any(m -> occursin("ordinary (unconditional) likelihood", m), wa)
end
