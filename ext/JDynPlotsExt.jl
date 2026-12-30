# Plots.jl (GR backend) rendering of IRF figures: PNG, PDF and SVG. Loaded only when the user loads Plots.
module JDynPlotsExt

using JDyn, Plots

function JDyn._render_plots(fig::JDyn.IRFFigure, path::String, format::String)
    format in ("png", "pdf", "svg") || throw(ArgumentError("format must be png, pdf or svg"))
    T = size(fig.series, 1)
    panels = map(enumerate(fig.variables)) do (k, v)
        y = fig.series[:, k]
        p = plot(1:T, y; title=v, titlefontsize=10, color="#2a78d6", linewidth=2, legend=false, framestyle=:axes,
                 grid=true, gridalpha=0.25, tickfontsize=7, xlims=(1, max(T, 2)))
        hline!(p, [0.0]; color="#9a9994", linestyle=:dash, linewidth=1)
        p
    end
    n = fig.nrows * fig.ncols
    append!(panels, [plot(framestyle=:none) for _ in length(panels)+1:n])
    out = plot(panels...; layout=(fig.nrows, fig.ncols), size=(320 * fig.ncols, 210 * fig.nrows + 30),
               plot_title=fig.title, plot_titlefontsize=12, plot_titlevspan=max(0.05, 26 / (210 * fig.nrows + 30)))
    savefig(out, path)
end

const _HATCH = Dict("////" => :/, "...." => :|, "xxxx" => :x, "\\\\\\\\" => :\, "++" => :+, "oo" => :-)          # what GR has
# GR's legend shows the colour alone: the name says which hatch goes with it
const _HATCH_MARK = Dict("////" => "//", "...." => "||", "xxxx" => "xx", "\\\\\\\\" => "∖∖", "++" => "++", "oo" => "--")
"One more box in a list of boxes (their corners, a NaN after each): GR draws the list as it would the single boxes, but Plots keeps one series and not one per box."
_box!(xs, ys, x0, x1, y0, y1) = (append!(xs, (x0, x1, x1, x0, NaN)); append!(ys, (y0, y0, y1, y1, NaN)); nothing)

"Half the width of the bars of a panel: half the smallest step between them (Dynare's bars are one period wide: a quarter when the axis counts years)."
function _half(p)
    d = Float64[]
    for c in p.curves
        c.kind == :bar && append!(d, filter(>(1e-6), diff(sort(unique(c.x)))))
    end
    isempty(d) ? 0.5 : minimum(d) / 2
end
function _figure_plot(fig::JDyn.Figure)
    panels = map(fig.panels) do p
        haslabel = any(c -> !isempty(c.label), p.curves)
        pl = plot(; title=p.title, titlefontsize=10, legend=haslabel ? :outerright : false, legendfontsize=6, framestyle=:axes, grid=true, gridalpha=0.25,
                  tickfontsize=7)
        isempty(p.xnames) || plot!(pl; xticks=(1:length(p.xnames), p.xnames), xrotation=90, xlims=(0.5, length(p.xnames) + 0.5))
        isempty(p.ynames) || plot!(pl; yticks=(1:length(p.ynames), p.ynames), ylims=(0.5, length(p.ynames) + 0.5))
        half = isempty(p.xnames) ? _half(p) : 0.4 / max(1, count(c -> c.kind == :bar, p.curves))
        pos = Dict{Float64,Float64}(); neg = Dict{Float64,Float64}()
        for (j, c) in enumerate(p.curves)
            col = isempty(c.color) ? JDyn.Palettes.series_colour(j) : c.color
            lab = isempty(c.label) ? "" : c.label
            if c.kind in (:line, :dashed, :dotted)
                plot!(pl, c.x, c.y; color=col, linewidth=2, label=lab, linestyle=c.kind == :line ? :solid : c.kind == :dashed ? :dash : :dot)
            elseif c.kind == :band
                plot!(pl, c.x, c.y; fillrange=c.y2, fillalpha=0.25, color=col, linealpha=0, label=lab)
            elseif c.kind == :bar
                xb, yb = Float64[], Float64[]
                for (x, y) in zip(c.x, c.y)
                    (isfinite(y) && y != 0) || continue
                    base = y >= 0 ? get(pos, x, 0.0) : get(neg, x, 0.0)
                    (y >= 0 ? (pos[x] = base + y) : (neg[x] = base + y))
                    _box!(xb, yb, x - half, x + half, base, base + y)
                end
                if !isempty(xb)
                    plot!(pl, xb, yb; seriestype=:shape, color=col, linealpha=0, label=isempty(c.hatch) || isempty(lab) ? lab : lab * "  " * _HATCH_MARK[c.hatch])
                    isempty(c.hatch) || plot!(pl, xb, yb; seriestype=:shape, color="#ffffff", fillstyle=_HATCH[c.hatch], linealpha=0, label="")
                end
            elseif c.kind == :vline
                vline!(pl, c.x; color=col, linestyle=:dash, label=lab)
            elseif c.kind == :cells
                xb, yb, alpha = Float64[], Float64[], Float64[]
                for (x, y, v) in zip(c.x, c.y, c.y2)
                    isfinite(v) || continue
                    _box!(xb, yb, x - 0.5, x + 0.5, y - 0.5, y + 0.5)
                    push!(alpha, clamp(v, 0, 1))
                end
                isempty(xb) || plot!(pl, xb, yb; seriestype=:shape, color=col, fillalpha=alpha, linealpha=0, label="")
            elseif c.kind == :scatter
                scatter!(pl, c.x, c.y; color=col, markersize=3, label=lab)
            end
        end
        p.zeroline && hline!(pl, [0.0]; color="#9a9994", linestyle=:dash, linewidth=1, label="")
        pl
    end
    append!(panels, [plot(framestyle=:none) for _ in length(panels)+1:fig.nrows*fig.ncols])
    anylegend = any(p -> any(c -> !isempty(c.label), p.curves), fig.panels)
    entries = maximum(p -> count(c -> !isempty(c.label), p.curves), fig.panels; init=0)
    w, h = entries > 9 ? (640, max(320, 13 * entries + 60)) : (320, 210)                   # room for a long legend
    out = plot(panels...; layout=(fig.nrows, fig.ncols), size=(max((w + (anylegend ? 90 : 0)) * fig.ncols, 8 * length(fig.title) + 40), h * fig.nrows + 30),
               plot_title=fig.title, plot_titlefontsize=11, plot_titlevspan=max(0.05, 24 / (h * fig.nrows + 30)))   # room for one line; Plots' own share, 5%, is too small for one row
    out
end

JDyn._display_figure_plots(fig::JDyn.Figure) = display(_figure_plot(fig))

function JDyn._render_figure_plots(fig::JDyn.Figure, path::String, format::String)
    format in ("png", "pdf", "svg", "eps") || throw(ArgumentError("format must be png, pdf, eps or svg"))
    out = _figure_plot(fig)
    if format == "eps"                         # GR writes PostScript for ps
        tmp = string(path, ".ps")
        savefig(out, tmp)
        mv(tmp, path; force=true)
    else
        savefig(out, path)
    end
end

# ---------------------------------------------------------------------------------------------- MATLAB figures (src/matlab/graphics.jl)
const _MLEG = Dict("northeast" => :topright, "northwest" => :topleft, "southeast" => :bottomright, "southwest" => :bottomleft,
                   "north" => :top, "south" => :bottom, "east" => :right, "west" => :left, "best" => :best,
                   "northeastoutside" => :outertopright, "northwestoutside" => :outertopleft, "southeastoutside" => :outerbottomright,
                   "southwestoutside" => :outerbottomleft, "eastoutside" => :outerright, "westoutside" => :outerleft,
                   "northoutside" => :outertop, "southoutside" => :outerbottom, "bestoutside" => :outerright)
const _MSTYLE = Dict("-" => :solid, "--" => :dash, ":" => :dot, "-." => :dashdot)
const _MMARK = Dict("o" => :circle, "+" => :cross, "*" => :star5, "." => :circle, "x" => :xcross, "s" => :rect, "d" => :diamond,
                    "^" => :utriangle, "v" => :dtriangle, ">" => :rtriangle, "<" => :ltriangle, "p" => :star5, "h" => :hexagon)

_hex(c) = string("#", join(string(clamp(round(Int, 255 * x), 0, 255); base=16, pad=2) for x in c))

function _mdata_range(lines, f)
    v = Float64[]
    for L in lines
        L.visible || continue
        for x in f(L)
            isfinite(x) && push!(v, x)
        end
    end
    isempty(v) ? nothing : (minimum(v), maximum(v))
end

function _mfig_axes(ax::JDyn.GAxes)
    labels = JDyn.legend_labels(ax)
    tex = JDyn.tex_to_unicode
    fs(x, d) = x > 0 ? x : d
    kw = Dict{Symbol,Any}(:framestyle => ax.axis_off ? :none : :box, :grid => ax.grid, :gridalpha => 0.25, :title => tex(ax.title.str),
                          :titlefontsize => fs(ax.title.fontsize, 11), :xlabel => tex(ax.xlabel.str), :ylabel => tex(ax.ylabel.str),
                          :xguidefontsize => fs(ax.xlabel.fontsize, 10), :yguidefontsize => fs(ax.ylabel.fontsize, 10),
                          :tickfontsize => fs(ax.fontsize, 9), :legendfontsize => fs(ax.legend_fontsize, 9),
                          :legend => ax.legend_on && any(!isempty, labels) ? get(_MLEG, ax.legend_loc, :topright) : false)
    ax.xscale == :log10 && (kw[:xscale] = :log10)
    ax.yscale == :log10 && (kw[:yscale] = :log10)
    ax.yreverse && (kw[:yflip] = true)
    ax.equal && (kw[:aspect_ratio] = :equal)
    xr = _mdata_range(ax.lines, L -> L.kind == :bar ? vcat(L.x .- L.barwidth / 2, L.x .+ L.barwidth / 2) : L.kind == :hline ? Float64[] : L.x)
    yr = _mdata_range(ax.lines, L -> L.kind == :vline ? Float64[] : vcat(L.y, L.base))
    for (lim, key, rng) in ((ax.xlim, :xlims, xr), (ax.ylim, :ylims, yr))
        lim isa Tuple ? (kw[key] = lim) : (lim === :tight && rng !== nothing && rng[1] < rng[2]) ? (kw[key] = rng) : nothing
    end
    if ax.xticks !== nothing
        kw[:xticks] = ax.xticklabels === nothing ? ax.xticks : (ax.xticks, [tex(get(ax.xticklabels, i, "")) for i in eachindex(ax.xticks)])
    end
    if ax.yticks !== nothing
        kw[:yticks] = ax.yticklabels === nothing ? ax.yticks : (ax.yticks, [tex(get(ax.yticklabels, i, "")) for i in eachindex(ax.yticks)])
    end
    pl = plot(; kw...)
    for (j, L) in enumerate(ax.lines)
        L.visible || continue
        col = L.color === nothing ? _hex(JDyn._CORDER[mod1(j, length(JDyn._CORDER))]) : _hex(L.color)
        lab = tex(labels[j])
        lw = max(1.0, 1.4 * L.width)
        ms = max(2.0, 0.7 * L.msize)
        mface = L.mface === nothing ? :auto : L.mface === :auto ? col : _hex(L.mface)
        medge = L.medge === nothing ? col : L.medge === :auto ? col : _hex(L.medge)
        mk = get(_MMARK, L.marker, :none)
        if L.kind in (:line, :stairs)
            ls = get(_MSTYLE, L.style, :none)
            if L.kind == :stairs
                plot!(pl, L.x, L.y; seriestype=:steppost, color=col, linewidth=lw, linestyle=ls === :none ? :solid : ls, label=lab)
            elseif ls === :none
                mk === :none || scatter!(pl, L.x, L.y; color=col, markershape=mk, markersize=ms, markercolor=L.mface === nothing ? col : mface,
                                         markerstrokecolor=medge, label=lab)
            else
                plot!(pl, L.x, L.y; color=col, linewidth=lw, linestyle=ls, label=lab, markershape=mk, markersize=ms,
                      markercolor=L.mface === nothing ? :white : mface, markerstrokecolor=medge)
            end
        elseif L.kind == :scatter
            scatter!(pl, L.x, L.y; color=col, markershape=mk === :none ? :circle : mk, markersize=ms, markerstrokecolor=medge,
                     markercolor=L.mface === nothing ? :white : (L.mface === :auto ? col : mface), label=lab)
        elseif L.kind == :bar
            base = isempty(L.base) ? zeros(length(L.y)) : L.base
            K = L.group[2]
            w = L.barwidth / K
            off = (L.group[1] - (K + 1) / 2) * w
            xb, yb = Float64[], Float64[]
            for (i, (x, y)) in enumerate(zip(L.x, L.y))
                isfinite(y) && _box!(xb, yb, x + off - w / 2, x + off + w / 2, base[i], base[i] + y)
            end
            isempty(xb) || plot!(pl, xb, yb; seriestype=:shape, color=col, linecolor=:black, linewidth=0.5, label=lab)
        elseif L.kind == :area
            plot!(pl, L.x, L.y; fillrange=isempty(L.base) ? 0.0 : L.base, fillalpha=0.9, color=col, linecolor=:black, linewidth=0.5, label=lab)
        elseif L.kind == :hline
            hline!(pl, L.y; color=col, linestyle=get(_MSTYLE, L.style, :solid), linewidth=lw, label=lab)
        elseif L.kind == :vline
            vline!(pl, L.x; color=col, linestyle=get(_MSTYLE, L.style, :solid), linewidth=lw, label=lab)
        end
    end
    for L in ax.lines
        (L.visible && !isempty(L.label)) || continue
        if L.kind == :hline && xr !== nothing
            annotate!(pl, xr[2], L.y[1], Plots.text(tex(L.label), 8, :right, :bottom))
        elseif L.kind == :vline && yr !== nothing
            annotate!(pl, L.x[1], yr[2], Plots.text(tex(L.label), 8, :left, :top))
        end
    end
    for T in ax.texts
        isfinite(T.x) && isfinite(T.y) && annotate!(pl, T.x, T.y, Plots.text(tex(T.str), fs(T.fontsize, 9), :left))
    end
    pl
end

function _mfig_plot(fig::JDyn.GFigure)
    M, N = fig.grid
    cells = Vector{Any}(nothing, M * N)
    for ax in fig.axes
        ax.pos[1:2] == (M, N) && ax.pos[3] <= M * N && (cells[ax.pos[3]] = ax)
    end
    panels = [c === nothing ? plot(framestyle=:none) : _mfig_axes(c) for c in cells]
    sz = fig.size === nothing ? (560, 420) : fig.size
    kw = Dict{Symbol,Any}(:layout => (M, N), :size => sz)
    if !isempty(fig.sgtitle.str)
        kw[:plot_title] = JDyn.tex_to_unicode(fig.sgtitle.str)
        kw[:plot_titlefontsize] = fig.sgtitle.fontsize > 0 ? fig.sgtitle.fontsize : 13
    end
    length(panels) == 1 ? plot(panels[1]; size=sz, (isempty(fig.sgtitle.str) ? () : (:plot_title => kw[:plot_title],))...) :
        plot(panels...; kw...)
end

function JDyn._render_mfigure_plots(fig::JDyn.GFigure, path::String, format::String; dpi=nothing)
    format in ("png", "pdf", "svg", "eps") || throw(ArgumentError("format must be png, pdf, eps or svg"))
    out = _mfig_plot(fig)
    dpi === nothing || format != "png" || (out = plot(out; dpi=dpi))
    if format == "eps"
        tmp = string(path, ".ps")
        savefig(out, tmp)
        mv(tmp, path; force=true)
    else
        savefig(out, path)
    end
    path
end

JDyn._display_mfigure_plots(fig::JDyn.GFigure) = display(_mfig_plot(fig))

# ---------------------------------------------------------------------------------------------- compiled at installation
# Julia compiles an extension once, at the first `using Plots` after an installation. Two things are compiled then, for JDYN_PRECOMPILE_WORKLOAD other than "none":
#
# 1. The figures of `_workload` are drawn and thrown away (about 30 s). Without them the first figure of every session waits 4 s for Plots' code for JDyn's types.
# 2. With "full" also ext/precompile_statements.txt (about 5 minutes, 3.4 GB of memory, 80 MB on disk). Loading Plots makes Julia discard much of the code that
#    was compiled when JDyn was installed: the packages that Plots brings add methods to functions of Base, and all code compiled on the assumption that those
#    methods did not exist is compiled again in every session, 15 to 40 s for the first dynare() with or without figures. The statements are the largest of
#    what is compiled again over twelve model files; compiled here, with Plots loaded, their code stays valid. docs/RUNTIME_PERF.md, "Figures".
module _PC end
const _STATEMENTS = joinpath(@__DIR__, "precompile_statements.txt")
include_dependency(_STATEMENTS)
function _workload()
    C, P = JDyn.Curve, JDyn.Panel
    x = collect(1.0:12)
    y = sin.(x)
    kinds = [C(x, y; label="a", color="#2a78d6"), C(x, 2 .* y; kind=:dashed), C(x, y; kind=:dotted), C(x, y; kind=:band, y2=y .+ 1, label="b"), C([3.0]; label="v"),
             C(x, y; kind=:scatter)]
    bars = [C(x, y; kind=:bar, label="u", color="#2a78d6"), C(x, y; kind=:bar, label="w", hatch="////"), C(x, y; label="s")]
    named = P("c", [C([1.0, 2, 1], [1.0, 1, 2]; kind=:cells, y2=[0.1, 0.5, 1.0])]; xnames=["p", "q"], ynames=["r", "s"])
    figs = [JDyn.Figure("w1", "w", 2, 2, [P("a", kinds), P("b", bars; zeroline=true), named]), JDyn.Figure("w2", "w", 1, 1, [P("b", bars; zeroline=true)])]
    script = """
        x = (1:9)'; figure; subplot(2,1,1); plot(x, [sin(x) cos(x)], '--', 'LineWidth', 2); hold on; plot(x, x, 'o'); title('t'); xlabel('x'); ylabel('y');
        legend('a', 'b', 'c'); grid on; xlim([1 9]); ylim([-1 9]); yline(0); text(1, 1, 'p'); subplot(2,1,2); bar(x, [x x]); print('-dpng', 'w3.png');
        figure; plot(x, x); print('-dpng', 'w4.png');
        """
    mktempdir() do dir
        for fig in figs, fmt in ("png", "pdf", "eps", "svg")
            JDyn._render_figure_plots(fig, joinpath(dir, "$(fig.name).$fmt"), fmt)
        end
        write(joinpath(dir, "w.m"), script)
        cd(() -> JDyn.run_matlab(joinpath(dir, "w.m"); graphics=:files), dir)
    end
    nothing
end
if ccall(:jl_generating_output, Cint, ()) == 1 && !JDyn.JDynCore._precompile_off(JDyn.JDynCore._precompile_level())
    ccall(:jl_tag_newly_inferred_enable, Cvoid, ())                 # keep what is compiled of Plots' methods too
    try
        withenv(() -> Base.invokelatest(_workload), "GKSwstype" => "nul")
        JDyn.JDynCore._precompile_level() in ("estimation", "full") && Base.invokelatest(JDyn.JDynCore.Statements.run, _PC, _STATEMENTS, "JDynPlotsExt")
    catch e
        @warn "JDyn: compiling ahead for the Plots extension failed; the first figure of a session takes longer" exception=e
    finally
        Plots.closeall()
        Plots.CURRENT_PLOT.nullableplot = nothing
        ccall(:jl_tag_newly_inferred_disable, Cvoid, ())
    end
end

end
