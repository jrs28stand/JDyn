# A small figure model shared by every plot of JDyn: a `Figure` is a titled grid of `Panel`s, a panel holds `Curve`s (lines, dashed lines, bands,
# stacked bars, vertical lines). Producers (impulse responses, shock decompositions, priors, densities, forecasts, ...) build `Figure`s that carry
# the data Dynare draws; `save_figures` writes them under `<fname>/graphs/` in Dynare's `graph_format` terms. The built-in writer produces SVG without any
# dependency; PNG / PDF / EPS go through the optional Plots.jl extension (ext/JDynPlotsExt.jl). Only the content matches Dynare's figures, not the look.

"""
    Curve(x, y; label="", kind=:line, color="", y2=Float64[], hatch="")

One drawn object. `kind`: `:line`, `:dashed`, `:dotted`, `:band` (filled between `y` and `y2`), `:bar` (bars at `x`, stacked with the other `:bar`
curves of the panel, positive and negative parts separately, as Dynare's shock decompositions), `:vline` (a vertical line at each `x`), `:scatter`,
`:cells` (a shaded unit square at each `(x, y)`, the darker the closer `y2` is to 1). `hatch`: white lines over a `:bar`, one of `Palettes.HATCHES`.
"""
struct Curve
    x::Vector{Float64}
    y::Vector{Float64}
    y2::Vector{Float64}
    label::String
    kind::Symbol
    color::String
    hatch::String
end
Curve(x, y; label::AbstractString="", kind::Symbol=:line, color::AbstractString="", y2=Float64[], hatch::AbstractString="") =
    Curve(Float64.(collect(x)), Float64.(collect(y)), Float64.(collect(y2)), String(label), kind, String(color), String(hatch))

Curve(x; label::AbstractString="", kind::Symbol=:vline, color::AbstractString="") = Curve(x, Float64[]; label=label, kind=kind, color=color)

struct Panel
    title::String
    curves::Vector{Curve}
    zeroline::Bool
    xnames::Vector{String}           # names at x = 1, 2, ... instead of numbers
    ynames::Vector{String}           # the same for y
end
Panel(title, curves; zeroline::Bool=false, xnames=String[], ynames=String[]) =
    Panel(String(title), collect(Curve, curves), zeroline, collect(String, xnames), collect(String, ynames))

"One figure: `name` is the file stem (Dynare's), `title` the window name, panels in row-major order on `nrows` x `ncols`; `legend` is `(label, color)`."
struct Figure
    name::String
    title::String
    nrows::Int
    ncols::Int
    panels::Vector{Panel}
    legend::Vector{Tuple{String,String}}
end
Figure(name, title, nrows, ncols, panels; legend=Tuple{String,String}[]) =
    Figure(String(name), String(title), Int(nrows), Int(ncols), collect(Panel, panels), collect(Tuple{String,String}, legend))

"""
    arrange_figures(stem, title, panels; figure_titles=nothing, number_first=false) -> Vector{Figure}

Split `panels` into figures of at most 9 as Dynare's `pltorg` does; with more than one figure the names get the figure number appended to `stem`
and the titles ` figure <k>`.
"""
function arrange_figures(stem::AbstractString, title::AbstractString, panels::Vector{Panel}; legend=Tuple{String,String}[], number_first::Bool=false)
    nbplt, nr, nc, lr, lc, nstar = pltorg(length(panels))
    figs = Figure[]
    for f in 1:nbplt
        chunk = panels[(f-1)*nstar+1:min(f * nstar, length(panels))]
        r, c = nbplt == 1 ? (nr, nc) : (f == nbplt ? (lr, lc) : (nr, nc))
        push!(figs, Figure(string(stem, (nbplt == 1 && !number_first) ? "" : string(f)), string(title, nbplt == 1 ? "" : " figure $f"), r, c, chunk, legend))
    end
    figs
end

# ---------------------------------------------------------------------------------------------- data
const _palette = Palettes.DEFAULT                 # then on, with colours of their own (src/palettes.jl)
_curve_color(c::Curve, k) = isempty(c.color) ? Palettes.series_colour(k) : c.color

"""
    palette_scheme(ws; colormap=nothing) -> Palettes.Scheme
    palette_scheme(m; palette=nothing, pins=()) -> Palettes.Scheme

The colour choice of a figure (docs/PALETTES.md): `options_.palette`, `options_.palette_pins` and the lists `options_.palettes.<name>` of the run. `colormap`: the option of
the figure's statement (the name of a list or of a variable of the workspace, or an n x 3 matrix). From Julia `palette` and `pins` come before the run's.
"""
palette_scheme(ws; colormap=nothing) = _palette_scheme(ws.options_, ws.model, colormap, ())
palette_scheme(m::Model; palette=nothing, pins=()) = _palette_scheme(m.matlab_options, m, palette, pins)
function _palette_scheme(O, m, colormap, pins)
    table(k) = (t = get(O, k, nothing); t isa MStruct ? Pair{String,Any}[String(x) => t[x] for x in keys(t)] : Pair{String,Any}[])
    palette = get(O, "palette", nothing)
    if !(colormap === nothing || _empty_field(colormap))
        palette = colormap
        if colormap isa AbstractString && m.session !== nothing
            v = get(m.session.sc.vars, String(colormap), nothing)
            v isa Union{Cell,AbstractMatrix{<:Real}} && !_empty_field(v) && (palette = v)
        end
    end
    palette === nothing || _empty_field(palette) && (palette = nothing)
    Palettes.Scheme(palette; pins=vcat(table("palette_pins"), Pair{String,Any}[String(k) => v for (k, v) in pairs(pins)]), own=table("palettes"), run=m)
end
_rgb_matrix(l) = Float64[c[j] for c in l, j in 1:3]
"""
    palette_looks(ws, names; base=Palettes.DEFAULT, colormap=nothing) -> Vector of ("#rrggbb", hatch)

The colour and the hatch of each of the categories `names` of a figure (all of them, also those that it leaves out). Without a chosen list: the colours `base`, and
further ones once they are used up.
"""
palette_looks(ws_or_model, names; base=Palettes.DEFAULT, kw...) = Palettes.looks(palette_scheme(ws_or_model; kw...), names; base=base, hatch_from=0)

"The hatches of Palettes.HATCHES as the white lines (or dots) of a 6 x 6 tile."
const _SVG_HATCH = Dict("////" => "<path d=\"M-1,1 l2,-2 M0,6 l6,-6 M5,7 l2,-2\"/>", "\\\\\\\\" => "<path d=\"M-1,5 l2,2 M0,0 l6,6 M5,-1 l2,2\"/>",
    "...." => "<circle cx=\"3\" cy=\"3\" r=\"0.9\"/>", "xxxx" => "<path d=\"M0,6 l6,-6 M0,0 l6,6\"/>", "++" => "<path d=\"M3,0 v6 M0,3 h6\"/>",
    "oo" => "<circle cx=\"3\" cy=\"3\" r=\"1.8\" fill=\"none\"/>")
_svg_hatch_id(h) = string("hatch", findfirst(==(h), Palettes.HATCHES))
"The hatch of a legend entry: that of the bars of the same name."
_legend_hatch(fig, lab) = (for p in fig.panels, c in p.curves; c.kind == :bar && c.label == lab && !isempty(c.hatch) && return c.hatch; end; "")

"The data behind a figure as long-format rows `figure, panel, series, kind, x, y, y2` (named tuples), for `write_csv` (ggplot2 etc.)."
function figure_table(figs::AbstractVector{Figure})
    rows = NamedTuple{(:figure, :panel, :series, :kind, :x, :y, :y2),Tuple{String,String,String,String,Float64,Float64,Float64}}[]
    for f in figs, p in f.panels, (k, c) in enumerate(p.curves), i in eachindex(c.x)
        push!(rows, (figure=f.name, panel=p.title, series=isempty(c.label) ? string("series", k) : c.label, kind=String(c.kind), x=c.x[i],
                     y=i <= length(c.y) ? c.y[i] : NaN, y2=i <= length(c.y2) ? c.y2[i] : NaN))
    end
    rows
end
figure_table(f::Figure) = figure_table([f])

# ---------------------------------------------------------------------------------------------- SVG
function _panel_range(p::Panel)
    lo, hi, xlo, xhi = Inf, -Inf, Inf, -Inf
    stack_pos = Dict{Float64,Float64}(); stack_neg = Dict{Float64,Float64}()
    for c in p.curves
        if c.kind == :bar
            for (x, y) in zip(c.x, c.y)
                isfinite(y) || continue
                y >= 0 ? (stack_pos[x] = get(stack_pos, x, 0.0) + y) : (stack_neg[x] = get(stack_neg, x, 0.0) + y)
            end
        end
        for v in c.x; isfinite(v) && (xlo = min(xlo, v); xhi = max(xhi, v)); end
        c.kind == :vline && continue
        for v in c.y; isfinite(v) && c.kind != :bar && (lo = min(lo, v); hi = max(hi, v)); end
        for v in c.y2; isfinite(v) && (lo = min(lo, v); hi = max(hi, v)); end
    end
    for v in values(stack_pos); hi = max(hi, v); lo = min(lo, 0.0); end
    for v in values(stack_neg); lo = min(lo, v); hi = max(hi, 0.0); end
    p.zeroline && (lo = min(lo, 0.0); hi = max(hi, 0.0))
    isfinite(lo) || (lo = 0.0; hi = 1.0)
    isfinite(xlo) || (xlo = 0.0; xhi = 1.0)
    lo == hi && (hi = lo + 1)
    xlo == xhi && (xhi = xlo + 1)
    isempty(p.xnames) || ((xlo, xhi) = (0.5, length(p.xnames) + 0.5))
    isempty(p.ynames) || return (xlo, xhi, 0.5, length(p.ynames) + 0.5)
    (xlo, xhi, lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
end

"Render a `Figure` as a self-contained SVG string."
function svg_figure(fig::Figure; panel_w=320, panel_h=210)
    below = maximum(p -> maximum(length, p.xnames; init=0), fig.panels; init=0)                  # room for names under the axis
    below = below == 0 ? 0 : min(max(5 * below - 14, 0), 90)
    any(p -> !isempty(p.xnames), fig.panels) && (panel_w = max(panel_w, 24 * maximum(p -> length(p.xnames), fig.panels) + 90))
    any(p -> !isempty(p.ynames), fig.panels) && (panel_h = max(panel_h, 14 * maximum(p -> length(p.ynames), fig.panels) + 70))
    panel_h += below
    # the legend: in columns under the panels, as many as the figure has room for
    long = length(fig.legend) > 8
    long && (panel_w = max(panel_w, cld(720, fig.ncols)); panel_h = max(panel_h, 300 ÷ fig.nrows))
    W = fig.ncols * panel_w
    colw = max(140, 6 * maximum(length ∘ first, fig.legend; init=0) + 30)
    percol = 20 + 140 * length(fig.legend) <= W ? length(fig.legend) : max(1, (W - 20) ÷ colw)
    rows = isempty(fig.legend) ? 0 : cld(length(fig.legend), percol)
    legend_h = rows > 1 ? 14 * rows + 8 : 22 * rows
    H = fig.nrows * panel_h + 34 + legend_h
    ink, muted, grid = "#2b2b29", "#6b6b67", "#e6e5e1"
    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="Helvetica, Arial, sans-serif">""")
    println(io, """<rect width="$W" height="$H" fill="#ffffff"/>""")
    hatches = unique(String[c.hatch for p in fig.panels for c in p.curves if !isempty(c.hatch)])
    for h in hatches
        println(io, """<defs><pattern id="$(_svg_hatch_id(h))" patternUnits="userSpaceOnUse" width="6" height="6"><g stroke="#ffffff" stroke-width="1" fill="#ffffff">$(_SVG_HATCH[h])</g></pattern></defs>""")
    end
    size_ = min(14.0, floor(10 * 0.97 * W / (0.53 * max(length(fig.title), 1))) / 10)        # a long title in smaller letters, not cut off
    println(io, """<text x="$(W / 2)" y="22" text-anchor="middle" font-size="$(size_ == 14 ? "14" : size_)" fill="$ink">$(_xml(fig.title))</text>""")
    for (k, p) in enumerate(fig.panels)
        r, c = fld(k - 1, fig.ncols), mod(k - 1, fig.ncols)
        left = isempty(p.ynames) ? 46 : max(46, 5 * maximum(length, p.ynames) + 10)
        x0, y0 = c * panel_w + left, 34 + r * panel_h + 30
        pw, ph = panel_w - 20 - left, panel_h - 66 - below
        xlo, xhi, lo, hi = _panel_range(p)
        sx(t) = x0 + (t - xlo) / (xhi - xlo) * pw
        sy(v) = y0 + ph - (v - lo) / (hi - lo) * ph
        println(io, """<text x="$(x0 + pw / 2)" y="$(y0 - 10)" text-anchor="middle" font-size="12" fill="$ink">$(_xml(p.title))</text>""")
        for (i, nm) in enumerate(p.ynames)
            println(io, """<text x="$(x0 - 5)" y="$(sy(i) + 3.5)" text-anchor="end" font-size="8" fill="$muted">$(_xml(nm))</text>""")
        end
        for tv in (isempty(p.ynames) ? _nice_ticks(lo, hi) : Float64[])
            println(io, """<line x1="$x0" x2="$(x0 + pw)" y1="$(sy(tv))" y2="$(sy(tv))" stroke="$grid" stroke-width="1"/>""")
            println(io, """<text x="$(x0 - 5)" y="$(sy(tv) + 3.5)" text-anchor="end" font-size="9" fill="$muted">$(_fmt_tick(tv))</text>""")
        end
        for (i, nm) in enumerate(p.xnames)
            X, Y = sx(i) + 3, y0 + ph + 6
            println(io, """<text x="$X" y="$Y" text-anchor="end" font-size="9" fill="$muted" transform="rotate(-90 $X $Y)">$(_xml(nm))</text>""")
        end
        for tv in (isempty(p.xnames) ? _nice_ticks(xlo, xhi; n=5) : Float64[])
            println(io, """<text x="$(sx(tv))" y="$(y0 + ph + 14)" text-anchor="middle" font-size="9" fill="$muted">$(_fmt_tick(tv))</text>""")
        end
        println(io, """<line x1="$x0" x2="$x0" y1="$y0" y2="$(y0 + ph)" stroke="$muted" stroke-width="1"/>""")
        (p.zeroline || (lo < 0 < hi)) && println(io, """<line x1="$x0" x2="$(x0 + pw)" y1="$(sy(0.0))" y2="$(sy(0.0))" stroke="#9a9994" stroke-width="1" stroke-dasharray="4 3"/>""")
        pos = Dict{Float64,Float64}(); neg = Dict{Float64,Float64}()
        nx = maximum(c -> length(c.x), p.curves; init=1)
        bw = max(1.0, 0.8 * pw / max(nx, 1))
        isempty(p.xnames) || (bw = max(1.0, 0.8 * pw / (length(p.xnames) * max(1, count(c -> c.kind == :bar, p.curves)))))      # bars side by side
        for (j, cv) in enumerate(p.curves)
            col = _curve_color(cv, j)
            if cv.kind in (:line, :dashed, :dotted)
                pts = join((@sprintf("%.2f,%.2f", sx(cv.x[i]), sy(cv.y[i])) for i in eachindex(cv.x) if isfinite(cv.y[i])), " ")
                dash = cv.kind == :dashed ? " stroke-dasharray=\"6 3\"" : cv.kind == :dotted ? " stroke-dasharray=\"2 3\"" : ""
                println(io, """<polyline points="$pts" fill="none" stroke="$col" stroke-width="2" stroke-linejoin="round"$dash/>""")
            elseif cv.kind == :band
                idx = [i for i in eachindex(cv.x) if isfinite(cv.y[i]) && isfinite(cv.y2[i])]
                pts = join([@sprintf("%.2f,%.2f", sx(cv.x[i]), sy(cv.y2[i])) for i in idx], " ") * " " * join([@sprintf("%.2f,%.2f", sx(cv.x[i]), sy(cv.y[i])) for i in reverse(idx)], " ")
                println(io, """<polygon points="$pts" fill="$col" fill-opacity="0.25" stroke="none"/>""")
            elseif cv.kind == :bar
                for (x, y) in zip(cv.x, cv.y)
                    isfinite(y) && y != 0 || continue
                    base = y >= 0 ? get(pos, x, 0.0) : get(neg, x, 0.0)
                    top = base + y
                    (y >= 0 ? (pos[x] = top) : (neg[x] = top))
                    ya, yb = sy(max(base, top)), sy(min(base, top))
                    println(io, """<rect x="$(@sprintf("%.2f", sx(x) - bw / 2))" y="$(@sprintf("%.2f", ya))" width="$(@sprintf("%.2f", bw))" height="$(@sprintf("%.2f", max(yb - ya, 0.0)))" fill="$col"/>""")
                    isempty(cv.hatch) || println(io, """<rect x="$(@sprintf("%.2f", sx(x) - bw / 2))" y="$(@sprintf("%.2f", ya))" width="$(@sprintf("%.2f", bw))" height="$(@sprintf("%.2f", max(yb - ya, 0.0)))" fill="url(#$(_svg_hatch_id(cv.hatch)))"/>""")
                end
            elseif cv.kind == :vline
                for x in cv.x
                    println(io, """<line x1="$(sx(x))" x2="$(sx(x))" y1="$y0" y2="$(y0 + ph)" stroke="$col" stroke-width="1.5" stroke-dasharray="3 3"/>""")
                end
            elseif cv.kind == :cells
                w, h = pw / (xhi - xlo), ph / (hi - lo)
                for (x, y, v) in zip(cv.x, cv.y, cv.y2)
                    isfinite(v) && println(io, """<rect x="$(@sprintf("%.2f", sx(x) - w / 2))" y="$(@sprintf("%.2f", sy(y) - h / 2))" width="$(@sprintf("%.2f", w))" height="$(@sprintf("%.2f", h))" fill="$col" fill-opacity="$(@sprintf("%.3f", clamp(v, 0, 1)))"/>""")
                end
            elseif cv.kind == :scatter
                for (x, y) in zip(cv.x, cv.y)
                    isfinite(y) && println(io, """<circle cx="$(sx(x))" cy="$(sy(y))" r="2.5" fill="$col"/>""")
                end
            end
        end
    end
    for (i, (lab, col)) in enumerate(fig.legend)
        x, y = 20 + mod(i - 1, percol) * (rows > 1 ? (W - 20) ÷ percol : 140), H - 16
        rows > 1 && (y = H - legend_h + 14 * fld(i - 1, percol) + 4)
        println(io, """<rect x="$x" y="$y" width="12" height="8" fill="$col"/><text x="$(x + 16)" y="$(y + 8)" font-size="10" fill="$ink">$(_xml(lab))</text>""")
        h = isempty(hatches) ? "" : _legend_hatch(fig, lab)
        isempty(h) || println(io, """<rect x="$x" y="$y" width="12" height="8" fill="url(#$(_svg_hatch_id(h)))"/>""")
    end
    println(io, "</svg>")
    String(take!(io))
end

# ---------------------------------------------------------------------------------------------- saving
function _render_figure_plots end        # added by ext/JDynPlotsExt.jl: (fig::Figure, path, format)

"Dynare's `graph_format` (a name or a list) as a vector of lower-case names."
_graph_formats(v) = v === nothing ? ["svg"] : v isa AbstractString ? [lowercase(String(v))] : [lowercase(String(x)) for x in v]

"""
    save_figures(figs, dir; format="svg", backend=:svg, nograph=false) -> Vector{String}

Write the figures as `<dir>/<name>.<format>` (Dynare's `dyn_saveas`): `format` may be a list; `"none"` writes nothing. SVG is built in; `"png"`, `"pdf"`, `"eps"`
need Plots.jl (`using Plots`) and `backend=:plots`. `nograph=true` returns no files. Returns the paths written.
"""
function save_figures(figs::AbstractVector{Figure}, dir::AbstractString; format="svg", backend::Symbol=:svg, nograph::Bool=false)
    files = String[]
    (nograph || isempty(figs)) && return files
    fmts = filter(!=("none"), _graph_formats(format))
    isempty(fmts) && return files
    mkpath(dir)
    for fmt in fmts
        if backend == :svg
            fmt == "svg" || throw(ArgumentError("the built-in backend writes SVG only; for $fmt load Plots and use backend = :plots"))
        elseif backend == :plots
            hasmethod(_render_figure_plots, Tuple{Figure,String,String}) || throw(ArgumentError("backend = :plots needs the Plots package: run `using Plots` first"))
        else
            throw(ArgumentError("backend must be :svg or :plots"))
        end
        for f in figs
            path = joinpath(dir, string(f.name, ".", fmt))
            backend == :svg ? write(path, svg_figure(f)) : _render_figure_plots(f, path, fmt)
            push!(files, path)
        end
    end
    files
end
save_figures(f::Figure, dir; kw...) = save_figures([f], dir; kw...)

"Dynare's graph folder `<model folder>/<name>/graphs`."
graphs_dir(m) = output_folder(m, "graphs")

# ---------------------------------------------------------------------------------------------- showing figures
# Dynare shows each figure in a window unless `nodisplay` (and makes none with `nograph`); JDyn does the same when `display` resolves to true (see `dynare`).
# With Plots.jl loaded a figure is `display`ed (GR window, the VS Code plot pane, ...); without it the built-in SVG is written to a temporary folder and opened
# in the system viewer. A missing viewer is a warning (once), never an error.

"Overrides `isinteractive()` for `display=:auto` (`nothing`: no override). Used by the test suite."
const _INTERACTIVE = Ref{Union{Nothing,Bool}}(nothing)
"`f(fig::Figure)` called instead of showing a figure (`nothing`: show for real). Used by the test suite."
const _DISPLAY_HOOK = Ref{Any}(nothing)
const _VIEWER_WARNED = Ref(false)

_is_interactive() = (o = _INTERACTIVE[]; o === nothing ? isinteractive() : o)

"`display=:auto` -> whether the session is interactive; `true` / `false` as given."
function _resolve_display(d)
    d === true && return true
    d === false && return false
    d === :auto && return _is_interactive()
    throw(ArgumentError("display must be :auto, true or false"))
end

function _display_figure_plots end        # added by ext/JDynPlotsExt.jl: display(fig::Figure)

"The command that opens `path` in the system viewer, or `nothing` (no viewer on this system)."
function _viewer_command(path::AbstractString)
    if Sys.iswindows()
        return `cmd /c start "" $path`
    elseif Sys.isapple()
        return `open $path`
    end
    exe = Sys.which("xdg-open")
    exe === nothing ? nothing : `$exe $path`
end

function _open_viewer(path::AbstractString)
    cmd = _viewer_command(path)
    if cmd === nothing
        _VIEWER_WARNED[] || (_VIEWER_WARNED[] = true; @warn "JDyn: no viewer found to show figures (xdg-open is not installed); the figure is at $path. Load Plots.jl (`using Plots`) to display figures in a window, or pass display=false.")
        return nothing
    end
    try
        run(pipeline(cmd; stdout=devnull, stderr=devnull); wait=false)
    catch e
        _VIEWER_WARNED[] || (_VIEWER_WARNED[] = true; @warn "JDyn: could not open $path in a viewer: $(sprint(showerror, e))")
    end
    nothing
end

"""
    show_figures(figs; backend=:auto)

Show each figure: through the test hook if set; with Plots.jl loaded (and `backend` not `:svg`) with `display`; otherwise the SVG is written to a temporary
folder and opened in the system viewer. Never throws for a missing viewer or a failing renderer (a warning).
"""
function show_figures(figs::AbstractVector{Figure}; backend::Symbol=:auto)
    hook = _DISPLAY_HOOK[]
    for f in figs
        try
            if hook !== nothing
                hook(f)
            elseif backend != :svg && hasmethod(_display_figure_plots, Tuple{Figure})
                Base.invokelatest(_display_figure_plots, f)
            else
                dir = joinpath(tempdir(), string("jdyn-figures-", getpid()))
                mkpath(dir)
                path = joinpath(dir, string(f.name, ".svg"))
                write(path, svg_figure(f))
                _open_viewer(path)
            end
        catch e
            e isa InterruptException && rethrow()
            @warn "JDyn: could not show figure $(f.name): $(sprint(showerror, e))"
        end
    end
    nothing
end
show_figures(f::Figure; kw...) = show_figures([f]; kw...)
