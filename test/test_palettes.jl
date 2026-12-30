# The colours of the figures (src/palettes.jl, docs/PALETTES.md) against pydyn's (ref_palettes, made by its make.py), and the figures that use them.
using Test, Logging
import JDyn
const PJ = JDyn.JDynCore
const PP = PJ.Palettes
const PREF = joinpath(@__DIR__, "ref_palettes")
const EIGHT = PP.DEFAULT                                      # the colours of JDyn's figures before there was a choice

"`f()` and what the colour lists said."
function said(f)
    l = Test.TestLogger(min_level=Logging.Info)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, String[string(r.message) for r in l.logs if r.group == :palette && r.level == Logging.Warn]
end
hexes(d, ks) = [PP.hex(d[string(k)][1]) for k in ks]
hatches(d, ks) = [d[string(k)][2] for k in ks]

@testset "every name has pydyn's colours" begin
    lines = [split(l, '|') for l in eachline(joinpath(PREF, "colours.txt")) if !startswith(l, "#")]
    @test Set(first.(lines)) == Set(PP.names()) && length(lines) == 190
    for (name, five, twelve) in lines, (n, want) in ((5, five), (12, isempty(twelve) ? five : twelve))
        @test [PP.hex(c)[2:end] for c in PP.colours(name, n)] == split(want)
    end
    r = PJ.JSON.parsefile(joinpath(PREF, "assign.json"))
    @test PP.hex.(PP.calm_colours(40, PP.PYDYN)) == r["calm"]
    for c in r["cases"]
        pal = c["palette"] isa AbstractVector ? Float64.(reduce(vcat, permutedims.(c["palette"]))) : c["palette"]
        e = ["e$i" for i in 1:c["n"]]
        got, _ = said(() -> PP.assign(PP.Scheme(pal; pins=c["pins"]), e; neutral=c["neutral"], base=PP.PYDYN))
        @test [PP.hex(got[x][1]) * got[x][2] for x in e] == c["looks"]
    end
end
@testset "colours and names" begin
    @test PP.hex("red") == PP.hex([1, 0, 0]) == PP.hex([255, 0, 0]) == PP.hex("#f00") == PP.hex("R") == "#ff0000"
    @test PP.hex("Crimson") == "#dc143c" && PP.hex("tab:blue") == PP.hex("C0") == "#1f77b4" && PP.hex("xkcd:teal") == "#029386"
    @test_throws ArgumentError PP.to_rgb("no such colour")
    @test_throws ArgumentError PP.to_rgb([1, 2])
    @test_throws KeyError PP.colours("no such list", 3)
    jet = Float64[c[j] for c in PP.colours("jet", 64), j in 1:3]                          # a gradient given as a matrix: evenly spaced colours of it
    got = PP.colours(jet, 3)
    @test collect(got[1]) == jet[1, :] && collect(got[2]) ≈ (jet[32, :] + jet[33, :]) / 2 && collect(got[3]) == jet[end, :]
    PP.register!("mine", ["red", "blue"])
    @test PP.hex.(PP.colours("mine", 2)) == ["#ff0000", "#0000ff"] && "mine" in PP.names()
    delete!(PP._REGISTERED, "mine")
end
@testset "too few colours" begin
    for n in (5, 8, 12, 25, 60)                                                           # no list chosen: it goes on, without a word
        got, w = said(() -> PP.assign(PP.Scheme(), 1:n))
        c = hexes(got, 1:n)
        @test isempty(w) && c[1:min(n, 8)] == EIGHT[1:min(n, 8)] && allunique(c) && .!isempty.(hatches(got, 1:n)) == [i > 12 for i in 1:n]
    end
    run = (warned=Set{String}(),)
    for pal in ("okabe_ito", "OKABE_ITO", Any[(1, 0, 0), "#00ff00"], [1 0 0; 0 1 0; 0 0 1], [255 0 0; 0 255 0; 0 0 255])
        empty!(run.warned)
        s = PP.Scheme(pal; run=run)
        got, w = said(() -> (a = PP.assign(s, 1:12); PP.assign(PP.Scheme(pal; run=run), 1:13); a))          # two figures of a run: one warning
        m = length(PP.colours(pal, 12))
        @test length(w) == 1 && occursin("12 are needed", w[1]) && got["1"][1] == got[string(m + 1)][1] && got["1"][2] == "" && got[string(m + 1)][2] != ""
        @test isempty(said(() -> PP.assign(PP.Scheme(pal), 1:m))[2]) && isempty(said(() -> PP.assign(PP.Scheme(pal), 1:12; shown=1:m))[2])
    end
    got, w = said(() -> PP.assign(PP.Scheme("no such list"), 1:3))
    @test length(w) == 1 && occursin("unknown", w[1]) && hexes(got, 1:3) == EIGHT[1:3]
    got, w = said(() -> PP.assign(PP.Scheme([1.0 2.0]), 1:3))
    @test length(w) == 1 && occursin("three columns", w[1]) && hexes(got, 1:3) == EIGHT[1:3]
end
@testset "a pinned colour is taken out of the list" begin
    got = PP.assign(PP.Scheme(; pins=Dict("b" => EIGHT[1])), ["a", "b", "c"])
    @test hexes(got, ["a", "b", "c"]) == [EIGHT[2], EIGHT[1], EIGHT[4]]          # the i-th entity takes the i-th of the colours that are left
    PP.pin!("c", "black")
    try
        @test hexes(PP.assign(PP.Scheme(), ["a", "b", "c"]), ["c"]) == ["#000000"]
    finally
        PP.unpin!()
    end
    @test isempty(PP.Scheme().pins)
end

# ------------------------------------------------------------------ the figures
"A model with `n` shocks whose .mod file decomposes y; `pre`: lines before, `opt`: options of plot_shock_decomposition."
function decomposed(n; pre="", opt="", after="", groups="", kw...)
    e, z, d = ["e$i" for i in 1:n], ["z$i" for i in 1:n], mktempdir()
    write(joinpath(d, "d.m"), "y=[$(join(round.(0.3 .* sin.((1:16) .^ 2 .+ 0.4); digits=5), " "))]';\n")
    write(joinpath(d, "m.mod"), """
        var y $(join(z, " ")); varexo $(join(e, " "));
        model(linear); y = $(join(z, "+")); $(join(("$(z[i]) = $(0.9 - 0.8i / n)*$(z[i])(-1) + $(1 + i / 10)*$(e[i]);" for i in 1:n), " ")) end;
        shocks; $(join(("var $x; stderr 0.1;" for x in e), " ")) end;
        varobs y; $groups
        cm = [1 0 0; 0 0 1];
        $pre
        options_.parameter_set = 'calibration';
        calib_smoother(datafile=d);
        shock_decomposition(datafile=d, nograph) y;
        plot_shock_decomposition$opt y;
        $after
        """)
    figs = Any[]
    PJ._DISPLAY_HOOK[] = f -> push!(figs, f)
    ws, w = try
        said(() -> JDyn.dynare(joinpath(d, "m.mod"); display=true, plots=true, graphics=:off, kw...))
    finally
        PJ._DISPLAY_HOOK[] = nothing
    end
    ws, filter(f -> occursin("decomposition", f.name), figs), w
end
"`label => \"#rrggbb\" and hatch` of the bars of a figure."
faces(f) = [c.label => c.color * c.hatch for c in f.panels[1].curves if c.kind == :bar]
const GREY = PP.NEUTRAL.initial

const STATEMENT = PJ.JSON.parsefile(joinpath(PREF, "decomposition.json"))             # pydyn's main, made by make_decomposition.py
"pydyn's colours of a figure with `n` components."
statement_colours(n; screen=false, pins=Dict{String,Any}(), palette=nothing) =
    only(c for c in STATEMENT if c["n"] == n && c["screen"] == screen && c["pins"] == pins && c["palette"] == palette)["looks"]
@testset "the colours of a statement's decomposition figure are pydyn's" begin
    for c in STATEMENT
        n, scheme = c["n"], PP.Scheme(c["palette"]; pins=c["pins"], run=(warned=Set{String}(["palette hint"]),))
        l = [string.("e", 1:n-1); "Initial values"]
        d = PJ.DecompositionPlotData(var_list=["y"], z=zeros(1, n + 1, 1), labels=l, periods=[1], steady_state=[0.0], panels=Any[], universe=l[1:end-1])
        got, _ = said(() -> PJ.decomposition_looks(d, c["screen"] ? [l[1:16]; "Others"; l[end]] : l, scheme; dynare=true))
        want = c["screen"] ? [c["looks"][1:16]; c["others"]; c["looks"][end]] : c["looks"]
        @test first.(got) .* last.(got) == want
    end
end

@testset "decomposition figures of a .mod file" begin
    # no colours chosen: Dynare's twenty, as pydyn has them in its figures of a .mod file (n shocks and the initial values)
    for n in (2, 6, 7, 11, 19, 20, 24)
        ws, figs, w = decomposed(n)
        f = faces(figs[1])
        @test f == ([string.("e", 1:n); "Initial values"] .=> statement_colours(n + 1)) && isempty(w)
        svg = PJ.svg_figure(figs[1])
        @test count("<pattern", svg) == (n > 20)
        n == 7 && @test occursin("width=\"320\"", svg)
        n == 7 || continue
        # drawn from Julia: JDyn's own eight, in pydyn too its own
        res = JDyn.smooth(ws.model, [NaN; ws.oo_.SmoothedVariables.y[2:end]][:, :])
        figs, _ = JDyn.plot_shock_decomposition(ws.model, JDyn.shock_decomposition(ws.model, res), ["y"]; nograph=true)
        @test last.(faces(figs[1])) == EIGHT
    end
    # a list for the run, a pinned colour
    ok = lowercase.(PP._OKABE_ITO)
    _, figs, w = decomposed(3; pre="options_.palette = 'okabe_ito';\noptions_.palette_pins.e2 = 'black';")
    @test last.(faces(figs[1])) == [ok[1], "#000000", ok[3], GREY] && isempty(w)
    # the option of the statement: a variable of the workspace (too short), a list of the user's, the name of a list
    _, figs, w = decomposed(3; opt="(colormap = cm)")
    @test last.(faces(figs[1])) == ["#ff0000", "#0000ff", "#ff0000////", GREY] && length(w) == 1 && occursin("2 colours and 3 are needed", w[1])
    @test occursin("url(#hatch1)", PJ.svg_figure(figs[1]))
    _, figs, _ = decomposed(3; pre="options_.palettes.mine = {'#00ff00','#ff0000','#0000ff'};", opt="(colormap = mine)")
    @test last.(faces(figs[1])) == ["#00ff00", "#ff0000", "#0000ff", GREY]
    _, figs, _ = decomposed(3; opt="(colormap = Dark2)")
    @test last.(faces(figs[1])) == [PP.hex.(PP.colours("Dark2", 3))[1:3]; GREY]
    # numbers written by MATLAB lines
    _, figs, _ = decomposed(3; pre="options_.palette = [1 0 0; 0 1 0; 0 0 1];\noptions_.palette_pins.e1 = [0.2 0.4 0.6];")
    @test last.(faces(figs[1])) == ["#336699", "#00ff00", "#0000ff", GREY]
    # the keywords of dynare(), which the figures drawn from Julia afterwards follow too
    ws, figs, _ = decomposed(3; palette=["#111111", "#222222", "#333333"], palette_pins=Dict("e1" => "white"))
    @test last.(faces(figs[1])) == ["#ffffff", "#222222", "#333333", GREY]
    m = ws.model
    res = JDyn.smooth(m, [NaN; ws.oo_.SmoothedVariables.y[2:end]][:, :])
    dec = JDyn.shock_decomposition(m, res)
    figs, _ = JDyn.plot_shock_decomposition(m, dec, ["y"]; nograph=true)
    @test last.(faces(figs[1])) == ["#ffffff", "#222222", "#333333", GREY]
    figs, _ = JDyn.plot_shock_decomposition(m, dec, ["y"]; nograph=true, palette="Set2", pins=Dict("e3" => "red"))
    @test last(faces(figs[1])[3]) == "#ff0000"
    # a group shown shock by shock keeps the colours of its shocks
    g = ["A" => ["e1"], "B" => ["e2", "e3"]]
    full = Dict(faces(JDyn.plot_shock_decomposition(m, dec, ["y"]; nograph=true, palette="Dark2")[1][1]))
    part = Dict(faces(JDyn.plot_shock_decomposition(m, dec, ["y"]; nograph=true, palette="Dark2", groups=g, expand="B")[1][1]))
    @test part["e2"] == full["e2"] && part["e3"] == full["e3"]
end
@testset "screened figures, detail figures, groups" begin
    _, figs, _ = decomposed(20; opt="(screen_shocks)", after="initial_condition_decomposition y;\nplot_shock_decomposition(detail_plot, colormap = Dark2) y;")
    screened, icd, detail = figs
    f, g = faces(screened), faces(icd)
    @test length(f) == length(g) == 18 && f[17:18] == ["Others" => PP.NEUTRAL.others, "Initial values" => GREY] && first.(g[17:18]) == ["Others", "All shocks"]
    all_ = Dict(string.("e", 1:20) .=> statement_colours(21)[1:20])
    @test all(p -> last(p) == all_[first(p)], f[1:16])                                       # each shock as in the figure with all of them
    dark = PP.hex.(PP.colours("Dark2", 8))
    @test [p.curves[1].color for p in detail.panels][1:3] == dark[1:3]
    grp = "shock_groups(name=g); demand = e1, e2; supply = e3; end;"
    _, figs, _ = decomposed(3; groups=grp, opt="(use_shock_groups = g)", pre="options_.palette_pins.supply = 'black';")
    @test faces(figs[1]) == ["demand" => PP.TAB20[1], "supply" => "#000000", "Initial values" => PP.TAB20[3]]
    # groups without a choice: the k-th group has the k-th colour; 7, 20 and 24 groups and the initial values
    for n in (7, 20, 24)
        grp = "shock_groups(name=g); $(join(("'group $i' = e$i;" for i in 1:n), " ")) end;"
        _, figs, _ = decomposed(n; groups=grp, opt="(use_shock_groups = g)")
        @test faces(figs[1]) == ([string.("group ", 1:n); "Initial values"] .=> statement_colours(n + 1))
    end
    # the detail figure of Dynare has two greys, whatever the number of components
    _, figs, _ = decomposed(3; opt="(detail_plot)")
    @test all(p -> [c.color for c in p.curves if c.kind == :bar] == ["#262626", "#d9d9d9"], figs[1].panels)
end
@testset "Markov-switching variance decomposition, contributions, chains: palette_looks" begin
    ws, _, _ = decomposed(3)
    base = ["#1a1abf", "#cc0000", "#ffb340", "#ffff00", "#80ff80", "#b3b31a", "#809933", "#1a801a"]
    v = ["v$i" for i in 1:11]
    l = JDyn.palette_looks(ws, v; base=base)
    @test first.(l)[1:8] == base && allunique(first.(l)) && all(isempty, last.(l))
    JDyn.JDynCore._setpath!(ws.options_, "palette", "okabe_ito")
    l, w = said(() -> JDyn.palette_looks(ws, v; base=base))
    @test l[9] == (l[1][1], "////") && length(w) == 1
end
@testset "OccBin's regimes" begin
    regimes = [(([0, 1], [1, 3]),), (([1, 0], [1, 2]),)]                                  # per period and constraint: binding or not, first period of each regime
    dots(m) = [c.label => c.color for c in PJ.occbin_regime_figure(regimes, m).panels[1].curves if c.kind == :scatter]
    @test dots(decomposed(3)[1].model) == ["Slack" => "#2a78d6", "Binding" => "#d62a2a"]
    ws, _, _ = decomposed(3; pre="options_.palette = 'Dark2';\noptions_.palette_pins.binding = 'red';")
    @test dots(ws.model) == ["Slack" => PP.hex(PP.colours("Dark2", 2)[1]), "Binding" => "#ff0000"]
end
@testset "report series" begin
    function lines(; kw...)
        d = mktempdir()
        r = JDyn.report(; directory=d, showOutput=false, kw...)
        r.addPage().addSection().addGraph(showGrid=true)
        for (i, extra) in enumerate(((;), (;), (graphLineColor="green",)))
            r.addSeries(; data=JDyn.dseries([0.0, 1, 2], "2000Q1", ["s$i"]), extra...)
        end
        r.write()
        [first(split(s, "]")) for s in split(read(joinpath(d, "tmpRepDir", "graph_pg1_sec1_row1_col1.tex"), String), "\\addplot")[2:end]]
    end
    @test first.(split.(lines(), ",")) == ["[color=black", "[color=black", "[color=green"]
    got, w = said(() -> lines(palette=["red"]))
    @test occursin("rgb,255:red,255;green,0;blue,0", got[1]) && occursin("solid", got[1]) && occursin("dashed", got[2]) && occursin("color=green", got[3]) && length(w) == 1
end
