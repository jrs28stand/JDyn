# occbin.plot_irfs, occbin.plot_regimes and occbin.make_chart in MATLAB lines (plot_irfs.m, plot_regimes.m, make_chart.m of Dynare 7.2), and the spreadsheet of
# occbin_write_regimes: the numbers drawn, the files and the LaTeX loaders.
using Test; include("common.jl")
const JC = JDyn.JDynCore
const OREF = joinpath(@__DIR__, "ref_occbin_opts")
function run_pl(edit=identity; name="pl", kw...)
    d = mktempdir(); cp(joinpath(OREF, "simdata.mat"), joinpath(d, "simdata.mat"))
    write(joinpath(d, name * ".mod"), edit(read(joinpath(OREF, "pl.mod"), String)))
    with_logger(() -> JDyn.dynare(joinpath(d, name * ".mod"); kw...), NullLogger()), d
end
@testset "OccBin charts" begin
    ws, d = run_pl(s -> s * "options_.TeX=true; options_.graph_format={'eps'}; occbin.plot_regimes(oo_.occbin.smoother.regime_history, M_, options_);\n" *
                        "options_.occbin.plot_irf.add_steadystate=true; options_.occbin.plot_irf.endo_scaling_factor={100;1;1}; options_.occbin.plot_irf.simulname='big';\n" *
                        "options_.graph_format={'svg'};\nocbin_irfs=irfs; occbin.plot_irfs(M_,irfs,options_,{'y';'pi';'r'});\n"; plots=true, plots_backend=:svg, display=false)
    g = readdir(joinpath(d, "pl", "graphs"))
    @test issubset(["pl_occbin_regimes.svg"; ["pl_irf_occbin_$(e)_$(s)_1.svg" for e in ("e_r", "e_u") for s in ("neg", "pos")]; "pl_irf_occbin_big_e_u_pos_1.svg"], g)
    figs = ws.state[:occbin_figures]                              # of the last command: scaled, with the steady state (zero here)
    irfs = ws.vars["irfs"]
    f = only(filter(x -> x.name == "pl_irf_occbin_big_e_u_pos_1", figs))
    @test (f.nrows, f.ncols, [p.title for p in f.panels]) == (2, 2, ["y", "pi", "r"])
    y = vec(irfs.piecewise.y_e_u_pos)[1:20]; y[abs.(y) .< 1e-10] .= 0
    @test f.panels[1].curves[2].y ≈ 100 .* y && f.panels[1].curves[1].y ≈ 100 .* vec(irfs.linear.y_e_u_pos)[1:20]
    @test f.panels[1].curves[1].x == 1:20
    # plot_regimes: the starts of the regimes of every period
    h = ws.oo_.occbin.smoother.regime_history
    r = JC.occbin_regime_figure(h, ws.model)
    c = r.panels[1].curves
    @test length(r.panels) == 1 && c[end].label == "Binding"
    @test [c[end-1].y; c[end].y] |> sort == sort(vcat([vec(s.regimestart) for s in h.items]...))
    @test sort(unique(c[end].x)) == [t for (t, s) in enumerate(h.items) if any(!=(0), s.regime)]
    # nograph: nothing is written
    _, d2 = run_pl(s -> "options_.nograph=true;\n" * s; plots=true, plots_backend=:svg, display=false)
    @test !isdir(joinpath(d2, "pl", "graphs")) || isempty(readdir(joinpath(d2, "pl", "graphs")))
    # LaTeX loaders with eps
    _, d3 = run_pl(s -> "options_.TeX=true;\n" * replace(s, "occbin.plot_regimes" => "options_.graph_format={'eps'}; occbin.plot_regimes"); plots=true, plots_backend=:svg, display=false)
    t = read(joinpath(d3, "pl", "latex", "pl_occbin_irfs.tex"), String)
    @test occursin("\\includegraphics[width=0.80\\textwidth]{pl/graphs/pl_irf_occbin_e_u_pos_1}", t) && occursin("\\caption{OccBin IRFs to  positive shock to e_u}", t) && endswith(t, "% End Of TeX file.")
    @test occursin("\\label{Fig:occbin_regimes}", read(joinpath(d3, "pl", "latex", "pl_occbin_regimes.tex"), String))
end
@testset "occbin.make_chart" begin
    ws, _ = run_pl(s -> s * "s = [1 2; 3 4; 5 6];\noccbin.make_chart(char('a_b', 'c'), char('x', 'y'), 'lab', char('p', 'q'), cat(3, s, 2*s));\n")
    ax = JC.matlab_figures()[end].axes
    @test [strip(a.title.str) for a in ax] == ["a.b", "c"] && [strip(a.ylabel.str) for a in ax] == ["p", "q"]
    @test [length(a.lines) for a in ax] == [2, 2] && ax[1].lines[2].y == [2, 6, 10]
end
@testset "occbin_write_regimes_xls and occbin.write_regimes lines" begin
    ws, d = run_pl(s -> split(s, "occbin.plot_regimes")[1] * "options_.occbin.write_regimes.type='smoother';\noptions_.occbin.write_regimes.periods=[3 5 40];\n" *
                        "occbin_write_regimes(filename='reg');\n")
    A = JC._occ_sheet(joinpath(d, "pl", "Output", "reg.xlsx"))
    h = ws.oo_.occbin.smoother.regime_history.items
    @test A[1, :] == ["time", "regime_sequence", "starting_period_of_regime"] && A[2:end, 1] == [3, 5, 40]
    @test A[4, 3] == join(string.(Int.(vec(h[40].regimestart))), "  ") && A[4, 2] == join(string.(Int.(vec(h[40].regime))), "  ")
end
