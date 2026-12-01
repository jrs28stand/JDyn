# MATLAB graphics in the interpreter: handles, the figure model built by plotting code, a driver whose helper plots IRFs from oo_,
# and (with Plots.jl from test/plotsenv) print / saveas / exportgraphics writing image files.
include("common.jl")
using JDyn: GFigure, GAxes, GLine

quiet(f) = with_logger(f, NullLogger())
# run a driver script text; returns (result, warnings)
function gfx_run(text; files=Dict{String,String}(), kw...)
    d = mktempdir()
    for (k, v) in files
        write(joinpath(d, k), v)
    end
    write(joinpath(d, "drv.m"), text)
    logger = Test.TestLogger()
    r = with_logger(logger) do
        run_matlab(joinpath(d, "drv.m"); kw...)
    end
    (r, [string(l.message) for l in logger.logs if l.level >= Logging.Warn], d)
end

@testset "handles without Plots" begin
    r, w, _ = gfx_run("""
    a0 = ishandle(1);
    h = figure;
    a1 = ishandle(h);  n = gcf;  isf = isfigure(h);
    h2 = figure(5);  n2 = gcf;
    figure(h);  n3 = gcf;
    ax = gca;  isax = isaxes(ax);  ax_ok = ishandle(ax);  tp = get(ax, 'Type');  tf = get(h, 'Type');
    hl = plot(1:3);  tl = get(hl, 'Type');  isline = ishandle(hl);
    set(hl, 'LineWidth', 3, 'Color', 'r', 'LineStyle', '--', 'Marker', 'o');
    lw = get(hl, 'LineWidth'); col = get(hl, 'Color'); ls = get(hl, 'LineStyle'); mk = get(hl, 'Marker');
    xd = get(hl, 'XData'); yd = get(hl, 'YData');
    set(hl, 'YData', [3 2 1]); yd2 = get(hl, 'YData');
    ht = title('hello'); ts = get(ht, 'String'); set(ht, 'String', 'bye'); ts2 = get(ht, 'String');
    ch = get(ax, 'Children');
    close(h);  gone = ishandle(h);  n4 = gcf;
    close all;  none = ishandle(h2);
    root = ishandle(0);  hv = ishandle([0 1 7.5]);
    """; graphics=:off)
    v = r.vars
    @test v["a0"] == false && v["a1"] == true && v["n"] == 1 && v["isf"] == true
    @test v["h2"] == 5 && v["n2"] == 5 && v["n3"] == 1
    @test v["isax"] == true && v["ax_ok"] == true && v["tp"] == "axes" && v["tf"] == "figure" && v["tl"] == "line"
    @test v["ax"] < 0 && v["ax"] > -1 && v["hl"] < 0 && v["h"] == 1
    @test v["lw"] == 3 && v["col"] == [1.0 0.0 0.0] && v["ls"] == "--" && v["mk"] == "o"
    @test v["xd"] == [1.0 2.0 3.0] && v["yd"] == [1.0 2.0 3.0] && v["yd2"] == [3.0 2.0 1.0]
    @test v["ts"] == "hello" && v["ts2"] == "bye" && v["ch"] == v["hl"]
    @test v["gone"] == false && v["n4"] == 5 && v["none"] == false      # gcf after closing figure 1 is the remaining figure 5
    @test v["root"] == true && v["hv"] == [true false false]
    @test isempty(r.figures) && isempty(w)
    # handle errors
    d = mktempdir(); write(joinpath(d, "e.m"), "set(42, 'LineWidth', 2);")
    @test_throws JDyn.MatlabError run_matlab(joinpath(d, "e.m"))
    write(joinpath(d, "e2.m"), "get(gca, 'Position');")
    @test_throws JDyn.Unsupported run_matlab(joinpath(d, "e2.m"))
end

@testset "figure model of a plotting script" begin
    r, w, _ = gfx_run("""
    x = (1:6)'; y = [x, x.^2];
    figure('Name', 'my fig');
    plot(x, 'LineWidth', 2); hold on; plot(x, x.^2, '--r'); plot(x, y, 'o-');
    plot(x, 2*x, 'Color', [0 0.5 0], 'LineStyle', ':', 'DisplayName', 'twice', 'Marker', 's', 'MarkerSize', 9);
    title('Title'); xlabel('t'); ylabel('level'); legend('first', 'second', 'Location', 'southwest'); grid on
    axis tight; set(gca, 'XTick', 1:2:5);
    hold off
    yline(10, ':k', 'ten'); xline(3);
    text(2, 5, 'note');
    figure(2);
    subplot(2,2,1); bar([3 1 2]); title('bars');
    subplot(2,2,4); area(1:4, [1 2 3 4]); ylim([0 20]); xlim([1 4]);
    subplot(222); plot(1:3, [4 5 6; 7 8 9]'); legend({'u', 'v'});
    sgtitle('Overall');
    nfig = gcf;
    """; graphics=:off)
    @test isempty(w) && r.vars["nfig"] == 2
    f1, f2 = r.figures
    @test (f1.n, f2.n) == (1, 2) && f1.name == "my fig" && length(f1.axes) == 1
    ax = f1.axes[1]
    @test ax.title.str == "Title" && ax.xlabel.str == "t" && ax.ylabel.str == "level" && ax.grid && !ax.hold
    @test ax.xlim === :tight && ax.ylim === :tight && ax.xticks == [1.0, 3.0, 5.0]
    @test ax.legend_on && ax.legend_strings == ["first", "second"] && ax.legend_loc == "southwest"
    L = ax.lines
    @test length(L) == 7 && [l.kind for l in L] == [:line, :line, :line, :line, :line, :hline, :vline]
    @test L[1].x == 1.0:6.0 && L[1].y == 1.0:6.0 && L[1].width == 2 && L[1].color == JDyn._CORDER[1]
    @test L[2].y == (1.0:6.0) .^ 2 && L[2].style == "--" && L[2].color == (1.0, 0.0, 0.0)
    @test L[3].y == 1.0:6.0 && L[4].y == (1.0:6.0) .^ 2 && L[3].marker == "o" && L[3].style == "-"
    @test L[3].color == JDyn._CORDER[2] && L[4].color == JDyn._CORDER[3]           # the red line did not use up a colour
    @test L[5].color == (0.0, 0.5, 0.0) && L[5].style == ":" && L[5].marker == "s" && L[5].msize == 9 && L[5].name == "twice"
    @test L[6].y == [10.0] && L[6].label == "ten" && L[6].style == ":" && L[6].color == (0.0, 0.0, 0.0) && L[7].x == [3.0]
    @test [t.str for t in ax.texts] == ["note"] && (ax.texts[1].x, ax.texts[1].y) == (2.0, 5.0)
    @test JDyn.legend_labels(ax)[1:2] == ["first", "second"] && all(isempty, JDyn.legend_labels(ax)[3:end])
    @test f2.grid == (2, 2) && f2.sgtitle.str == "Overall" && [a.pos for a in f2.axes] == [(2, 2, 1), (2, 2, 4), (2, 2, 2)]
    b, a, p = f2.axes
    @test b.title.str == "bars" && b.lines[1].kind == :bar && b.lines[1].y == [3.0, 1.0, 2.0] && b.lines[1].x == [1.0, 2.0, 3.0]
    @test a.lines[1].kind == :area && a.lines[1].y == [1.0, 2.0, 3.0, 4.0] && a.xlim == (1.0, 4.0) && a.ylim == (0.0, 20.0)
    @test length(p.lines) == 2 && p.lines[2].y == [7.0, 8.0, 9.0] && JDyn.legend_labels(p) == ["u", "v"]
    # plot without hold replaces the lines and resets title / labels; grouped and stacked bars; scatter, stairs, log scales
    r, w, _ = gfx_run("""
    plot(1:3); title('a'); plot(4:6);
    t1 = get(gca, 'Title'); s1 = get(t1, 'String');
    figure; bar([1 2; 3 4; 5 6]); figure; bar([1 2; 3 4], 'stacked');
    figure; scatter(1:3, [2 4 6], 36, 'r', 'filled'); hold on; stairs([1 2 3]); semilogy(1:3, [1 10 100]);
    figure; plot(1, 2, 'x'); line([0 1], [0 1], 'Color', 'b');
    """; graphics=:off)
    @test isempty(w) && r.vars["s1"] == ""
    f = r.figures
    @test length(f[1].axes[1].lines) == 1 && f[1].axes[1].lines[1].y == [4.0, 5.0, 6.0]
    gb = f[2].axes[1].lines
    @test length(gb) == 2 && gb[1].group == (1, 2) && gb[2].group == (2, 2) && gb[2].y == [2.0, 4.0, 6.0]
    sb = f[3].axes[1].lines
    @test sb[1].base == Float64[] || all(==(0), sb[1].base)
    @test sb[2].base == [1.0, 3.0] && sb[2].group == (1, 1)
    sc = f[4].axes[1]
    @test [l.kind for l in sc.lines] == [:scatter, :stairs, :line] && sc.lines[1].color == (1.0, 0.0, 0.0) && sc.lines[1].mface === :auto &&
          sc.lines[1].msize == 6 && sc.yscale == :log10
    @test f[5].axes[1].lines[1].marker == "x" && f[5].axes[1].lines[1].style == "none" && f[5].axes[1].lines[2].color == (0.0, 0.0, 1.0)
end

@testset "command syntax, tiledlayout, skipped calls" begin
    r, w, _ = gfx_run("""
    figure
    plot(1:3)
    hold on
    plot(3:-1:1)
    grid on
    axis tight
    box on
    drawnow
    pause(0)
    tiledlayout(1, 2); nexttile; plot(1:2); nexttile; plot(2:3);
    colormap('jet'); colormap('hot'); surf(ones(3)); hh = surf(ones(3));
    close all
    figure(3)
    legend off
    """; graphics=:off)
    @test length(r.figures) == 2 || length(r.figures) == 1
    @test count(x -> occursin("'colormap'", x), w) == 1 && count(x -> occursin("'surf'", x), w) == 1       # one warning per call name
    @test r.figures[end].n == 3
    # a skipped call whose result matters is refused
    @test_throws JDyn.Unsupported gfx_run("[n, c] = hist([1 2 3]);")
    @test_throws JDyn.Unsupported gfx_run("plot(1:3); xl = xlim;")
    @test_throws JDyn.Unsupported gfx_run("plot(1:3); v = axis;")
    # unsupported properties warn once; results are untouched
    r, w, _ = gfx_run("""
    h = plot(1:3, 'Foo', 1); set(h, 'Foo', 2); title('x', 'Foo', 3); y = 2 + 2;
    """; graphics=:off)
    @test r.vars["y"] == 4 && count(x -> occursin("'Foo'", x), w) >= 1 && length(w) == length(unique(w))
    # variables named like graphics functions are not shadowed
    r, _, _ = gfx_run("grid = 3; text = 'a'; area = grid * 2; title = area + 1;"; graphics=:off)
    @test r.vars["title"] == 7
end

@testset "driver: a helper function plots IRFs from oo_" begin
    mod = """
    var y; varexo e; parameters rho;
    rho = 0.5;
    model; y = rho*y(-1) + e; end;
    shocks; var e; stderr 1; end;
    stoch_simul(order=1, irf=12, nograph);
    """
    myplot = """
    function myplot(irf, ttl, file)
        figure; plot(irf, 'LineWidth', 2); hold on; plot(zeros(size(irf)), '--k');
        title(ttl); xlabel('periods'); ylabel('percent'); legend('IRF', 'zero'); grid on
        if nargin > 2
            print('-dpng', file);
        end
    end
    """
    drv = """
    dynare ar1 nostrict
    myplot(oo_.irfs.y_e, 'IRF of y');
    n = length(oo_.irfs.y_e);
    h = gcf;
    """
    r, w, d = gfx_run(drv; files=Dict("ar1.mod" => mod, "myplot.m" => myplot), graphics=:off)
    @test r.vars["h"] == 1 && r.vars["n"] == 12 && length(r.figures) == 1
    ax = r.figures[1].axes[1]
    @test ax.title.str == "IRF of y" && ax.xlabel.str == "periods" && length(ax.lines) == 2 && ax.legend_strings == ["IRF", "zero"]
    @test ax.lines[1].y == vec(r.vars["oo_"].irfs.y_e) && ax.lines[1].x == 1.0:12.0 && ax.lines[1].y[1] ≈ 1 && ax.lines[1].y[2] ≈ 0.5
    @test ax.lines[2].style == "--" && all(==(0), ax.lines[2].y)
    # without Plots, print refuses in a driver script (and graphics=:off skips the file)
    drv2 = replace(drv, "myplot(oo_.irfs.y_e, 'IRF of y');" => "myplot(oo_.irfs.y_e, 'IRF of y', 'irf.png');")
    if !hasmethod(JDyn._render_mfigure_plots, Tuple{GFigure,String,String})
        err = try gfx_run(drv2; files=Dict("ar1.mod" => mod, "myplot.m" => myplot), graphics=:files); nothing catch e e end
        @test err isa JDyn.Unsupported && occursin("using Plots", err.msg)
        r2, w2, d2 = gfx_run(drv2; files=Dict("ar1.mod" => mod, "myplot.m" => myplot), graphics=:off)
        @test !isfile(joinpath(d2, "irf.png")) && isempty(w2)
    end
    # graphics in the MATLAB lines of a .mod file run by dynare() (no file written without Plots: a warning, not an error)
    d3 = mktempdir()
    write(joinpath(d3, "g.mod"), mod * "\nfigure; plot(oo_.irfs.y_e); title('from mod'); print('-dpng', 'modfig.png');\nz = 3;\n")
    JDyn._GFX_INTERP[] === nothing || error("graphics interpreter leaked")
    ws = quiet(() -> dynare(joinpath(d3, "g.mod"); graphics=:files))
    @test JDyn.matlab_figures()[end].axes[1].title.str == "from mod"
    # model loading without results still refuses plotting as before
    @test_throws Exception JDyn.mrun("figure; plot(1:3)")
end

# ------------------------------------------------------------------ files through Plots.jl
const _PLOTS_ENV = get(ENV, "JDYN_PLOTS_ENV", joinpath(@__DIR__, "plotsenv"))
@testset "print / saveas / exportgraphics write images through Plots" begin
    if !isfile(joinpath(_PLOTS_ENV, "Project.toml"))
        @test_skip false
    else
        ENV["GKSwstype"] = "100"
        _PLOTS_ENV in LOAD_PATH || push!(LOAD_PATH, _PLOTS_ENV)
        @eval Main using Plots
        script = """
        x = (0:0.5:5)';
        figure; plot(x, sin(x), '--r', 'LineWidth', 2); hold on; plot(x, cos(x), 'o-b'); plot(x, [x/5, x/10]);
        title('Waves \\rho'); xlabel('x'); ylabel('f'); legend('sin', 'cos', 'a', 'b', 'Location', 'best'); grid on
        yline(0, 'k'); xline(2.5); text(1, 0.5, 'peak'); axis tight
        print('-dpng', 'a.png');
        print -dpdf b
        saveas(gcf, 'c.svg');
        saveas(gcf, 'd', 'png');
        print('-depsc', 'e.eps');
        print(gcf, '-dpng', '-r150', 'f.png');
        figure; subplot(2,2,1); bar([1 2 3; 2 3 4]); title('bar'); subplot(2,2,2); area([1 2 3; 1 1 1]'); subplot(2,2,3); scatter(1:5, (1:5).^2, 25, 'k', 'filled');
        subplot(2,2,4); stairs(1:4, [1 3 2 4]); set(gca, 'XTick', [1 2 3 4], 'XTickLabel', {'a','b','c','d'}); sgtitle('Grid');
        exportgraphics(gcf, 'g.png', 'Resolution', 100);
        saveas(2, 'h.pdf');
        ax = gca; exportgraphics(ax, 'i.png');
        n = 0;
        """
        r, w, d = gfx_run(script; graphics=:files)
        @test isempty(w)
        for (f, magic) in (("a.png", UInt8[0x89, 0x50, 0x4e, 0x47]), ("b.pdf", codeunits("%PDF")), ("d.png", UInt8[0x89, 0x50, 0x4e, 0x47]),
                           ("f.png", UInt8[0x89, 0x50, 0x4e, 0x47]), ("g.png", UInt8[0x89, 0x50, 0x4e, 0x47]), ("h.pdf", codeunits("%PDF")),
                           ("i.png", UInt8[0x89, 0x50, 0x4e, 0x47]))
            p = joinpath(d, f)
            @test isfile(p) && filesize(p) > 1000 && read(p, 4) == magic
        end
        @test occursin("<svg", read(joinpath(d, "c.svg"), String)) && startswith(read(joinpath(d, "e.eps"), String), "%!PS")
        @test r.vars["n"] == 0 && length(r.figures) == 2
        # :off writes nothing; unsupported formats and .fig are refused
        r, w, d = gfx_run("plot(1:3); print('-dpng', 'x.png'); saveas(gcf, 'y.pdf');"; graphics=:off)
        @test !isfile(joinpath(d, "x.png")) && !isfile(joinpath(d, "y.pdf"))
        @test_throws JDyn.Unsupported gfx_run("plot(1:3); print('-djpeg', 'x.jpg');"; graphics=:files)
        @test_throws JDyn.Unsupported gfx_run("plot(1:3); saveas(gcf, 'x.fig');"; graphics=:files)
        @test_throws JDyn.Unsupported gfx_run("plot(1:3); savefig('x.fig');"; graphics=:files)
        @test_throws JDyn.MatlabError gfx_run("plot(1:3); print('-dpng', 'drv.m/x.png');"; graphics=:files)
        # a helper function that prints, driven from a model's oo_
        mod = "var y; varexo e; parameters rho; rho = 0.5; model; y = rho*y(-1) + e; end; shocks; var e; stderr 1; end; stoch_simul(order=1, irf=8, nograph);"
        helper = "function myplot(v, t)\n figure; plot(v, 'LineWidth', 2); title(t); print('-dpng', 'helper.png');\nend\n"
        r, w, d = gfx_run("dynare ar1\nmyplot(oo_.irfs.y_e, 'IRF of y');\n"; files=Dict("ar1.mod" => mod, "myplot.m" => helper), graphics=:files)
        @test isfile(joinpath(d, "helper.png")) && filesize(joinpath(d, "helper.png")) > 1000
    end
end
