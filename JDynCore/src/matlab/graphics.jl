# MATLAB graphics for the interpreter: figure, subplot, plot, hold, title, legend, print, saveas, ... (modelled on pydyn/mlgfx.py).
#
# The interpreter keeps a figure model (GState: figures, axes, lines, texts) so that handles, `gcf`/`gca`, `get`/`set`,
# `close` behave as in Octave: figures are the integers 1, 2, ...; every other object has a negative fractional handle.
# The model is drawn by Plots.jl when the user has loaded it (ext/JDynPlotsExt.jl: `_render_mfigure_plots`,
# `_display_mfigure_plots`); without Plots nothing is drawn but the state is kept, and `print`/`saveas` refuse (in a driver
# script) or warn (in the MATLAB lines of a .mod file) because no image can be written.
#
# Graphics are available where the code runs for its results: in a driver script (`run_matlab`) and in the MATLAB lines of
# a .mod file that `dynare()` runs. While a model is only being loaded (no results yet) plotting calls are refused as before.
# Graphics never change results: calls only touch the figure model and return handles.

"What the graphics calls do: `:auto` (display figures when the session is interactive and Plots is loaded; write files
when asked), `:display` (display even when not interactive), `:files` (write files, never display), `:off` (draw and write nothing)."
const GFX_MODE = Ref(:auto)
"The interpreter of the driver script that is running (graphics are enabled for it and `print` refuses without Plots)."
const _GFX_INTERP = Ref{Any}(nothing)

const RGB3 = NTuple{3,Float64}

Base.@kwdef mutable struct GText
    handle::Float64 = 0.0
    str::String = ""
    x::Float64 = NaN
    y::Float64 = NaN
    fontsize::Float64 = 0.0
    color::Union{Nothing,RGB3} = nothing
    parent::Float64 = 0.0
end

"One line-like object: kind `:line`, `:scatter`, `:stairs`, `:bar`, `:area`, `:hline`, `:vline`."
Base.@kwdef mutable struct GLine
    handle::Float64 = 0.0
    kind::Symbol = :line
    x::Vector{Float64} = Float64[]
    y::Vector{Float64} = Float64[]
    base::Vector{Float64} = Float64[]          # bars and areas: the value each one starts from (empty: 0)
    color::Union{Nothing,RGB3} = nothing
    style::String = "-"                        # "-", "--", ":", "-.", "none"
    marker::String = "none"                    # MATLAB's marker characters, "none"
    width::Float64 = 0.5
    msize::Float64 = 6.0
    mface::Union{Nothing,Symbol,RGB3} = nothing   # nothing: none; :auto: the line colour
    medge::Union{Nothing,Symbol,RGB3} = nothing
    name::String = ""
    label::String = ""                         # yline/xline label
    visible::Bool = true
    group::Tuple{Int,Int} = (1, 1)             # bars: (index of the series, number of series)
    barwidth::Float64 = 0.8
    parent::Float64 = 0.0
end

Base.@kwdef mutable struct GAxes
    handle::Float64 = 0.0
    fig::Int = 0
    pos::Tuple{Int,Int,Int} = (1, 1, 1)
    lines::Vector{GLine} = GLine[]
    texts::Vector{GText} = GText[]
    title::GText = GText()
    xlabel::GText = GText()
    ylabel::GText = GText()
    legend_on::Bool = false
    legend_strings::Union{Nothing,Vector{String}} = nothing
    legend_loc::String = "northeast"
    legend_fontsize::Float64 = 0.0
    grid::Bool = false
    hold::Bool = false
    xlim::Union{Nothing,Symbol,Tuple{Float64,Float64}} = nothing     # nothing: automatic; :tight; (lo, hi)
    ylim::Union{Nothing,Symbol,Tuple{Float64,Float64}} = nothing
    xscale::Symbol = :linear
    yscale::Symbol = :linear
    xticks::Union{Nothing,Vector{Float64}} = nothing
    yticks::Union{Nothing,Vector{Float64}} = nothing
    xticklabels::Union{Nothing,Vector{String}} = nothing
    yticklabels::Union{Nothing,Vector{String}} = nothing
    yreverse::Bool = false
    equal::Bool = false
    axis_off::Bool = false
    fontsize::Float64 = 0.0
    nextcolor::Int = 1
end

Base.@kwdef mutable struct GFigure
    n::Int = 0
    axes::Vector{GAxes} = GAxes[]
    cur::Union{Nothing,GAxes} = nothing
    name::String = ""
    sgtitle::GText = GText()
    size::Union{Nothing,Tuple{Int,Int}} = nothing
    grid::Tuple{Int,Int} = (1, 1)               # rows and columns of the subplot grid
    tile::Tuple{Int,Int,Int} = (0, 0, 0)        # tiledlayout(m, n): rows, columns, tiles used so far
    dirty::Bool = true
    visible::Bool = true
end

"An object that is accepted and returned as a handle but not drawn (legend, colorbar, surface, ...)."
struct GDummy
    kind::String
    parent::Float64
end

mutable struct GState
    figs::Dict{Int,GFigure}
    objs::Dict{Float64,Any}
    cur::Int                       # current figure number, 0 if none
    k::Int
    warned::Set{String}
end
GState() = GState(Dict{Int,GFigure}(), Dict{Float64,Any}(), 0, 0, Set{String}())

const GFX = Ref(GState())
_gs() = GFX[]

"The figures of a graphics state, by number (what a driver script has drawn)."
matlab_figures(gs::GState=_gs()) = GFigure[gs.figs[n] for n in sort!(collect(keys(gs.figs)))]

_enabled(I) = ALLOW_RANDOM[] || I === _GFX_INTERP[]
_strict(I) = I === _GFX_INTERP[]

function _warn_once(key::AbstractString, msg::AbstractString)
    gs = _gs()
    key in gs.warned && return nothing
    push!(gs.warned, String(key))
    @warn "MATLAB graphics: $msg"
    nothing
end
_skipped(what) = _warn_once("skip:$what", "$what is not supported by JDyn and was skipped (the figure may differ from MATLAB's)")

function _new_handle!(gs::GState, obj)
    while true
        gs.k += 1
        h = -((gs.k * 0.6180339887498949) % 1.0)
        if h != 0.0 && !haskey(gs.objs, h)
            gs.objs[h] = obj
            return h
        end
    end
end

# ------------------------------------------------------------------------------------------------ figures and axes
function _new_text!(gs, parent, str="")
    t = GText(; str=String(str), parent=parent)
    t.handle = _new_handle!(gs, t)
    t
end

function _new_axes!(gs::GState, fig::GFigure, pos)
    ax = GAxes(; fig=fig.n, pos=pos)
    ax.handle = _new_handle!(gs, ax)
    ax.title = _new_text!(gs, ax.handle)
    ax.xlabel = _new_text!(gs, ax.handle)
    ax.ylabel = _new_text!(gs, ax.handle)
    push!(fig.axes, ax)
    fig.cur = ax
    fig.dirty = true
    ax
end

function _new_fig!(gs::GState, n=nothing)
    if n === nothing
        n = 1
        while haskey(gs.figs, n)
            n += 1
        end
    end
    f = GFigure(; n=n)
    f.sgtitle = _new_text!(gs, Float64(n))
    gs.figs[n] = f
    gs.cur = n
    f
end

function _cur_fig!(gs::GState)
    (gs.cur != 0 && haskey(gs.figs, gs.cur)) || return _new_fig!(gs)
    gs.figs[gs.cur]
end

function _cur_axes!(gs::GState)
    f = _cur_fig!(gs)
    f.cur === nothing && _new_axes!(gs, f, (f.grid..., 1))
    f.dirty = true
    f.cur
end

_fig_of(gs, ax::GAxes) = get(gs.figs, ax.fig, nothing)

function _drop_fig!(gs::GState, n::Int)
    f = pop!(gs.figs, n, nothing)
    f === nothing && return
    delete!(gs.objs, f.sgtitle.handle)
    for ax in f.axes
        _forget_axes!(gs, ax, true)
    end
    if gs.cur == n
        gs.cur = isempty(gs.figs) ? 0 : maximum(keys(gs.figs))
    end
end

function _forget_axes!(gs, ax::GAxes, with_axes::Bool)
    for L in ax.lines
        delete!(gs.objs, L.handle)
    end
    for t in ax.texts
        delete!(gs.objs, t.handle)
    end
    if with_axes
        for t in (ax.title, ax.xlabel, ax.ylabel)
            delete!(gs.objs, t.handle)
        end
        delete!(gs.objs, ax.handle)
    end
end

"What `plot` (hold off) does to the axes: delete its children and reset its properties."
function _reset_axes!(gs, ax::GAxes)
    _forget_axes!(gs, ax, false)
    empty!(ax.lines); empty!(ax.texts)
    for t in (ax.title, ax.xlabel, ax.ylabel)
        t.str = ""; t.fontsize = 0.0
    end
    ax.legend_on = false; ax.legend_strings = nothing; ax.legend_loc = "northeast"; ax.legend_fontsize = 0.0
    ax.grid = false; ax.xlim = nothing; ax.ylim = nothing; ax.xscale = :linear; ax.yscale = :linear
    ax.xticks = nothing; ax.yticks = nothing; ax.xticklabels = nothing; ax.yticklabels = nothing
    ax.yreverse = false; ax.equal = false; ax.axis_off = false; ax.nextcolor = 1
    nothing
end

# ------------------------------------------------------------------------------------------------ values
_isnum(x) = x isa Real || x isa AbstractMatrix{<:Real}
_hnd(x) = x isa Real ? Float64(x) : (x isa AbstractMatrix{<:Real} && length(x) == 1 ? Float64(x[1]) : nothing)
_gstr(x, who) = x isa AbstractString ? String(x) : merr("$who: argument must be a string")
function _strs(x, who)
    x isa AbstractString && return String[String(x)]
    if x isa Cell
        all(y -> y isa AbstractString, x.items) || merr("$who: cell array arguments must contain only strings")
        return String[String(y) for y in x.items]
    end
    merr("$who: argument must be a string or a cell array of strings")
end
_gvec(x) = (a = farr(x); Float64[a[i] for i in eachindex(a)])
_lc(s) = lowercase(String(s))

const _CORDER = RGB3[(0.0, 0.447, 0.741), (0.85, 0.325, 0.098), (0.929, 0.694, 0.125), (0.494, 0.184, 0.556),
                     (0.466, 0.674, 0.188), (0.301, 0.745, 0.933), (0.635, 0.078, 0.184)]
const _CNAMES = Dict{String,RGB3}("r" => (1, 0, 0), "g" => (0, 1, 0), "b" => (0, 0, 1), "c" => (0, 1, 1), "m" => (1, 0, 1),
                                  "y" => (1, 1, 0), "k" => (0, 0, 0), "w" => (1, 1, 1), "red" => (1, 0, 0), "green" => (0, 1, 0),
                                  "blue" => (0, 0, 1), "cyan" => (0, 1, 1), "magenta" => (1, 0, 1), "yellow" => (1, 1, 0),
                                  "black" => (0, 0, 0), "white" => (1, 1, 1))

"A MATLAB colour: a name, `#RRGGBB`, an RGB triple; `:none` / `:auto` for 'none' / 'auto'."
function parse_color(v)
    if v isa AbstractString
        s = _lc(strip(v))
        s == "none" && return :none
        s == "auto" && return :auto
        haskey(_CNAMES, s) && return _CNAMES[s]
        m = match(r"^#([0-9a-f]{6})$", s)
        m !== nothing && return Tuple(parse(Int, m.captures[1][i:i+1]; base=16) / 255 for i in (1, 3, 5))::RGB3
        merr("invalid color specifier '$v'")
    end
    if _isnum(v)
        a = farr(v)
        length(a) == 3 || merr("a color must be a name or an RGB triple")
        all(x -> 0 <= x <= 1, a) || merr("RGB color values must be in the range [0, 1]")
        return (a[1], a[2], a[3])
    end
    merr("invalid color specifier")
end
function _rgbcolor(v)
    c = parse_color(v)
    c isa Symbol && merr("a color was expected, not '$c'")
    c
end

const _MARKERS = Dict("o" => "o", "+" => "+", "*" => "*", "." => ".", "x" => "x", "s" => "s", "square" => "s", "d" => "d",
                      "diamond" => "d", "^" => "^", "v" => "v", ">" => ">", "<" => "<", "p" => "p", "pentagram" => "p",
                      "h" => "h", "hexagram" => "h", "none" => "none")
function _marker(v)
    m = get(_MARKERS, _lc(_gstr(v, "Marker")), nothing)
    m === nothing && merr("invalid marker '$v'")
    m
end
function _style(v)
    s = _lc(_gstr(v, "LineStyle"))
    s in ("-", "--", ":", "-.", "none") || merr("invalid line style '$v'")
    s
end

"The (colour, line style, marker) of a LineSpec such as `--r`, `o-`, `k:`, or `nothing` if the string is not one."
function parse_linespec(s::AbstractString)
    color = style = marker = nothing
    i = 1
    n = lastindex(s)
    isempty(s) && return nothing
    while i <= n
        c = s[i]
        two = i < n ? s[i:i+1] : ""
        if two == "--" || two == "-."
            style === nothing || return nothing
            style = two; i += 2; continue
        end
        if c == '-' || c == ':'
            style === nothing || return nothing
            style = string(c)
        elseif c in "bgrcmykw"
            color === nothing || return nothing
            color = _CNAMES[string(c)]
        elseif c in "+o*.xsd^v><ph"
            marker === nothing || return nothing
            marker = string(c)
        else
            return nothing
        end
        i = nextind(s, i)
    end
    (color=color, style=style, marker=marker)
end

const _GREEK = Dict("alpha" => "α", "beta" => "β", "gamma" => "γ", "delta" => "δ", "epsilon" => "ε", "varepsilon" => "ε", "zeta" => "ζ",
                    "eta" => "η", "theta" => "θ", "iota" => "ι", "kappa" => "κ", "lambda" => "λ", "mu" => "μ", "nu" => "ν", "xi" => "ξ",
                    "pi" => "π", "rho" => "ρ", "sigma" => "σ", "tau" => "τ", "upsilon" => "υ", "phi" => "φ", "chi" => "χ", "psi" => "ψ",
                    "omega" => "ω", "Gamma" => "Γ", "Delta" => "Δ", "Theta" => "Θ", "Lambda" => "Λ", "Xi" => "Ξ", "Pi" => "Π",
                    "Sigma" => "Σ", "Phi" => "Φ", "Psi" => "Ψ", "Omega" => "Ω", "pm" => "±", "infty" => "∞", "leq" => "≤", "geq" => "≥",
                    "approx" => "≈", "neq" => "≠", "cdot" => "·", "times" => "×", "rightarrow" => "→", "leftarrow" => "←")
"Greek letters and a few symbols of MATLAB's TeX interpreter (`\\rho`) as Unicode; the rest of the text is left alone."
tex_to_unicode(s::AbstractString) = replace(String(s), r"\\([A-Za-z]+)" => m -> get(_GREEK, m[2:end], m))

# ------------------------------------------------------------------------------------------------ properties
const _QUIET = Set(["visible", "numbertitle", "windowstyle", "menubar", "toolbar", "units", "renderer", "renderermode",
                    "paperpositionmode", "paperunits", "papersize", "paperposition", "paperorientation", "papertype",
                    "inverthardcopy", "tag", "userdata", "handlevisibility", "fontname", "box", "layer", "tickdir",
                    "clipping", "interpreter", "tickdirmode", "selected", "buttondownfcn", "createfcn", "deletefcn",
                    "color_figure", "nextplot", "xminortick", "yminortick", "minorgridlinestyle", "gridlinestyle"])

function _set_text!(gs, T::GText, key, val)
    k = _lc(key)
    if k == "string"
        T.str = val isa Cell ? join(_strs(val, "set"), "\n") : _gstr(val, "set")
    elseif k == "fontsize"
        T.fontsize = Float64(farr(val)[1])
    elseif k == "color"
        c = _rgbcolor(val); T.color = c
    elseif k in _QUIET
    elseif k == "parent"
    else
        _warn_once("prop:text:$k", "text property '$key' is not supported and was skipped")
    end
end

function _set_line!(gs, L::GLine, key, val)
    k = _lc(key)
    if k == "color" || k == "facecolor"
        c = parse_color(val)
        c isa Symbol ? (c === :none || merr("invalid color '$val'")) : (L.color = c)
    elseif k == "linestyle"
        L.style = _style(val)
    elseif k == "linewidth"
        L.width = Float64(farr(val)[1])
    elseif k == "marker"
        L.marker = _marker(val)
    elseif k == "markersize"
        L.msize = Float64(farr(val)[1])
    elseif k == "markerfacecolor"
        c = parse_color(val); L.mface = c === :none ? nothing : c
    elseif k == "markeredgecolor"
        c = parse_color(val); L.medge = c === :none ? nothing : c
    elseif k == "displayname"
        L.name = val isa Cell ? join(_strs(val, "set"), " ") : _gstr(val, "set")
    elseif k == "xdata"
        L.x = _gvec(val)
    elseif k == "ydata"
        L.y = _gvec(val)
    elseif k == "visible"
        L.visible = _lc(_gstr(val, "set")) != "off"
    elseif k == "barwidth"
        L.barwidth = Float64(farr(val)[1])
    elseif k in _QUIET || k == "parent"
    else
        _warn_once("prop:line:$k", "line property '$key' is not supported and was skipped")
    end
end

function _set_axes!(gs, ax::GAxes, key, val)
    k = _lc(key)
    lim(v) = (a = farr(v); length(a) == 2 && a[1] < a[2] ? (Float64(a[1]), Float64(a[2])) : merr("limits must be a two-element increasing vector"))
    if k == "xlim"
        ax.xlim = val isa AbstractString ? (_lc(val) == "auto" ? nothing : merr("invalid limits")) : lim(val)
    elseif k == "ylim"
        ax.ylim = val isa AbstractString ? (_lc(val) == "auto" ? nothing : merr("invalid limits")) : lim(val)
    elseif k == "xtick"
        ax.xticks = isempty(farr(val)) ? nothing : _gvec(val)
    elseif k == "ytick"
        ax.yticks = isempty(farr(val)) ? nothing : _gvec(val)
    elseif k == "xticklabel"
        ax.xticklabels = isempty(_ticklabels(val)) ? nothing : _ticklabels(val)
    elseif k == "yticklabel"
        ax.yticklabels = isempty(_ticklabels(val)) ? nothing : _ticklabels(val)
    elseif k == "xscale"
        ax.xscale = _lc(_gstr(val, "set")) == "log" ? :log10 : :linear
    elseif k == "yscale"
        ax.yscale = _lc(_gstr(val, "set")) == "log" ? :log10 : :linear
    elseif k == "ydir"
        ax.yreverse = _lc(_gstr(val, "set")) == "reverse"
    elseif k == "xgrid" || k == "ygrid"
        ax.grid = _lc(_gstr(val, "set")) == "on"
    elseif k == "fontsize"
        ax.fontsize = Float64(farr(val)[1])
    elseif k == "title" || k == "xlabel" || k == "ylabel"
        _skipped("set(ax, '$key', ...)")
    elseif k in _QUIET || k == "parent"
    else
        _warn_once("prop:axes:$k", "axes property '$key' is not supported and was skipped")
    end
end

function _ticklabels(v)
    v isa Cell && return _strs(v, "set")
    v isa AbstractString && return String[String(x) for x in split(v, '|')]
    _isnum(v) && return String[_fmtnum(x) for x in farr(v)]
    merr("invalid tick labels")
end
_fmtnum(x) = x == round(x) && abs(x) < 1e15 ? string(Int(x)) : string(x)

function _set_figure!(gs, f::GFigure, key, val)
    k = _lc(key)
    if k == "name"
        f.name = _gstr(val, "set")
    elseif k == "position"
        a = farr(val)
        length(a) == 4 || merr("Position must be a four-element vector")
        f.size = (max(1, round(Int, a[3])), max(1, round(Int, a[4])))
    elseif k == "visible"
        f.visible = _lc(_gstr(val, "set")) != "off"
    elseif k == "color" || k == "colormap"
        _skipped("figure property '$key'")
    elseif k in _QUIET
    else
        _warn_once("prop:figure:$k", "figure property '$key' is not supported and was skipped")
    end
end

function _set_prop!(gs, obj, key, val)
    obj isa GLine && return _set_line!(gs, obj, key, val)
    obj isa GAxes && return _set_axes!(gs, obj, key, val)
    obj isa GText && return _set_text!(gs, obj, key, val)
    obj isa GFigure && return _set_figure!(gs, obj, key, val)
    _warn_once("prop:other:$(_lc(key))", "property '$key' of this object is not supported and was skipped")
end

# ------------------------------------------------------------------------------------------------ handle lookup
function _obj(gs::GState, h::Float64)
    h == 0.0 && return :root
    (h >= 1 && h == trunc(h) && h < 1e9) && return get(gs.figs, Int(h), nothing)
    get(gs.objs, h, nothing)
end
_is_handle(gs, h::Float64) = _obj(gs, h) !== nothing
function _touch!(gs, obj)
    if obj isa GFigure
        obj.dirty = true
    elseif obj isa GAxes
        f = _fig_of(gs, obj); f === nothing || (f.dirty = true)
    elseif obj isa GLine || obj isa GText
        p = _obj(gs, obj.parent)
        p === nothing || _touch!(gs, p)
    end
end

function _fig_for(gs, h::Float64)
    o = _obj(gs, h)
    o isa GFigure && return o
    (o isa GAxes) && return _fig_of(gs, o)
    (o isa GLine || o isa GText) && return _fig_for(gs, o.parent)
    o isa GDummy && return _fig_for(gs, o.parent)
    nothing
end

"A leading axes handle: (axes or nothing, remaining arguments)."
function _split_axes(gs, a)
    if !isempty(a) && !(a[1] isa AbstractString)
        h = _hnd(a[1])
        if h !== nothing && _obj(gs, h) isa GAxes
            return _obj(gs, h), a[2:end]
        end
    end
    nothing, a
end

function _target_axes!(gs, a, props=nothing)
    ax, rest = _split_axes(gs, a)
    ax === nothing && (ax = _cur_axes!(gs))
    f = _fig_of(gs, ax)
    f === nothing || (f.dirty = true; f.cur = ax; gs.cur = f.n)
    ax, rest
end

"Pick a `'Parent', ax` pair out of trailing name/value arguments."
function _parent_prop(gs, props)
    for i in 1:2:length(props)-1
        if props[i] isa AbstractString && _lc(props[i]) == "parent"
            h = _hnd(props[i+1])
            o = h === nothing ? nothing : _obj(gs, h)
            o isa GAxes || merr("invalid Parent property: it must be an axes handle")
            return o, vcat(props[1:i-1], props[i+2:end])
        end
    end
    nothing, props
end

# ------------------------------------------------------------------------------------------------ builtins
const _GFX_NAMES = String[]
"Register a graphics builtin: where graphics are not enabled it refuses as plotting always did (or does nothing if `noop`)."
function gfx!(f, names...; noop::Bool=false)
    for n in names
        push!(_GFX_NAMES, n)
        delete!(LAZY, n)
        BUILTINS[n] = function (I, a, nout)
            if !_enabled(I)
                noop && return Any[]
                throw(Unsupported("plotting", "plot"))
            end
            f(I, a, nout)       # with graphics=:off the figure model is still kept; only files and display are skipped
        end
    end
end

# ---- figure, gcf, gca, clf, cla, close
gfx!("figure") do I, a, nout
    gs = _gs()
    n = nothing
    props = a
    if !isempty(a) && !(a[1] isa AbstractString)
        h = _hnd(a[1])
        h === nothing && merr("figure: N must be a scalar figure handle or integer")
        if haskey(gs.figs, Int(trunc(h))) && h == trunc(h)
            n = Int(h)
        elseif h >= 1 && h == trunc(h) && !haskey(gs.objs, h)
            n = Int(h)
        else
            merr("figure: N must be figure handle or integer >= 1")
        end
        props = a[2:end]
    end
    iseven(length(props)) || merr("figure: invalid parameter/value pair arguments")
    all(i -> props[i] isa AbstractString, 1:2:length(props)) || merr("figure: invalid parameter/value pair arguments")
    f = (n !== nothing && haskey(gs.figs, n)) ? (gs.cur = n; gs.figs[n]) : _new_fig!(gs, n)
    for i in 1:2:length(props)
        _set_figure!(gs, f, props[i], props[i+1])
    end
    f.dirty = true
    nout > 0 ? Any[Float64(f.n)] : Any[]
end

gfx!("gcf") do I, a, nout
    Any[Float64(_cur_fig!(_gs()).n)]
end
gfx!("gca") do I, a, nout
    Any[_cur_axes!(_gs()).handle]
end

gfx!("clf") do I, a, nout
    gs = _gs()
    f = if !isempty(a) && _isnum(a[1])
        h = _hnd(a[1]); o = h === nothing ? nothing : _fig_for(gs, h)
        o === nothing && merr("clf: invalid handle")
        o
    else
        _cur_fig!(gs)
    end
    for ax in f.axes
        _forget_axes!(gs, ax, true)
    end
    empty!(f.axes); f.cur = nothing; f.grid = (1, 1); f.tile = (0, 0, 0); f.sgtitle.str = ""; f.dirty = true
    nout > 0 ? Any[Float64(f.n)] : Any[]
end
gfx!("cla") do I, a, nout
    gs = _gs()
    ax, _ = _target_axes!(gs, a)
    _reset_axes!(gs, ax)
    Any[]
end

gfx!("close") do I, a, nout
    gs = _gs()
    ok = nout > 0 ? Any[1.0] : Any[]
    if isempty(a)
        gs.cur != 0 && _drop_fig!(gs, gs.cur)
        return ok
    end
    words = [x for x in a if x isa AbstractString]
    if any(w -> _lc(w) in ("all", "hidden"), words)
        for n in collect(keys(gs.figs))
            _drop_fig!(gs, n)
        end
        return ok
    end
    for x in a
        if x isa AbstractString
            _lc(x) == "force" && continue
            merr("close: unrecognized string argument '$x'")
        end
        _isnum(x) || merr("close: invalid argument")
        for h in farr(x)
            o = _obj(gs, Float64(h))
            o isa GFigure || merr("close: invalid figure handle")
            _drop_fig!(gs, o.n)
        end
    end
    ok
end

# ---- subplot, tiledlayout, nexttile
gfx!("subplot") do I, a, nout
    gs = _gs()
    if length(a) == 1
        h = _hnd(a[1])
        if h !== nothing && _obj(gs, h) isa GAxes
            ax = _obj(gs, h); f = _fig_of(gs, ax); f.cur = ax; gs.cur = f.n; f.dirty = true
            return nout > 0 ? Any[ax.handle] : Any[]
        end
        (h !== nothing && h == trunc(h) && 111 <= h <= 999) || merr("subplot: INDEX must be a three-digit integer")
        m, n, p = Int(h) ÷ 100, (Int(h) ÷ 10) % 10, Int(h) % 10
    elseif length(a) == 3
        vals = [farr(x) for x in a]
        all(v -> length(v) >= 1, vals) || merr("subplot: invalid arguments")
        m, n = Int(vals[1][1]), Int(vals[2][1])
        p = Int(minimum(vals[3]))
        length(vals[3]) > 1 && _warn_once("subplot-span", "subplot with a vector index (a tile spanning several cells) is drawn in its first cell only")
        (m >= 1 && n >= 1 && 1 <= p <= m * n) || merr("subplot: INDEX must be in the range [1, ROWS*COLS]")
    else
        _skipped("subplot with property arguments")
        return nout > 0 ? Any[_cur_axes!(gs).handle] : Any[]
    end
    f = _cur_fig!(gs)
    return _subplot_at!(gs, f, m, n, p, nout)
end

function _subplot_at!(gs, f::GFigure, m, n, p, nout)
    key = (m, n, p)
    # a figure that only holds the automatic (1,1,1) axes of an earlier plot takes the new grid (MATLAB replaces the overlapped axes)
    if f.grid != (m, n)
        if all(ax -> ax.pos == (1, 1, 1), f.axes)
            for ax in f.axes
                _forget_axes!(gs, ax, true)
            end
            empty!(f.axes); f.cur = nothing
            f.grid = (m, n)
        elseif !isempty(f.axes)
            _warn_once("subplot-mixed", "subplot with different grids in one figure: only the axes of the first grid ($(f.grid[1])x$(f.grid[2])) are drawn")
        end
    end
    ax = findfirst(x -> x.pos == key, f.axes)
    ax === nothing ? (ax = _new_axes!(gs, f, key)) : (ax = f.axes[ax]; f.cur = ax)
    f.dirty = true
    nout > 0 ? Any[ax.handle] : Any[]
end

gfx!("tiledlayout") do I, a, nout
    gs = _gs()
    nums = [x for x in a if _isnum(x)]
    length(nums) == 2 || (_skipped("tiledlayout with these arguments"); return nout > 0 ? Any[_new_handle!(gs, GDummy("tiledlayout", Float64(_cur_fig!(gs).n)))] : Any[])
    f = _cur_fig!(gs)
    for ax in f.axes
        _forget_axes!(gs, ax, true)
    end
    empty!(f.axes); f.cur = nothing
    m, n = Int(farr(nums[1])[1]), Int(farr(nums[2])[1])
    f.grid = (m, n); f.tile = (m, n, 0)
    length(a) > 2 && _warn_once("tiledlayout-props", "tiledlayout properties (TileSpacing, Padding, ...) are not supported and were skipped")
    nout > 0 ? Any[_new_handle!(gs, GDummy("tiledlayout", Float64(f.n)))] : Any[]
end
gfx!("nexttile") do I, a, nout
    gs = _gs()
    f = _cur_fig!(gs)
    f.tile[1] == 0 && (f.tile = (f.grid..., 0))
    m, n, used = f.tile
    p = (!isempty(a) && _isnum(a[end]) && !(a[end] isa AbstractString)) ? Int(farr(a[end])[1]) : used + 1
    (1 <= p <= m * n) || merr("nexttile: tile index out of range")
    f.tile = (m, n, p)
    f.grid = (m, n)
    _subplot_at!(gs, f, m, n, p, nout)
end

# ---- plot family
function _xy_pairs(who, x, y)
    X = farr(x)
    isvec(M) = size(M, 1) == 1 || size(M, 2) == 1
    out = Tuple{Vector{Float64},Vector{Float64}}[]
    if y === nothing
        if isvec(X) || isempty(X)
            push!(out, (collect(1.0:length(X)), copy(vec(X))))
        else
            for j in 1:size(X, 2)
                push!(out, (collect(1.0:size(X, 1)), X[:, j]))
            end
        end
        return out
    end
    Y = farr(y)
    if isvec(X) && isvec(Y)
        length(X) == length(Y) || merr("$who: vectors must be the same length")
        push!(out, (copy(vec(X)), copy(vec(Y))))
    elseif isvec(X)
        if length(X) == size(Y, 1)
            for j in 1:size(Y, 2); push!(out, (copy(vec(X)), Y[:, j])); end
        elseif length(X) == size(Y, 2)
            for i in 1:size(Y, 1); push!(out, (copy(vec(X)), vec(Y[i, :]))); end
        else
            merr("$who: vectors must be the same length")
        end
    elseif isvec(Y)
        if size(X, 1) == length(Y)
            for j in 1:size(X, 2); push!(out, (X[:, j], copy(vec(Y)))); end
        elseif size(X, 2) == length(Y)
            for i in 1:size(X, 1); push!(out, (vec(X[i, :]), vec(Y))); end
        else
            merr("$who: vectors must be the same length")
        end
    else
        size(X) == size(Y) || merr("$who: X and Y must have the same dimensions")
        for j in 1:size(X, 2); push!(out, (X[:, j], Y[:, j])); end
    end
    out
end

function _parse_series(who, a)
    series = Tuple{Vector{Float64},Vector{Float64},Any}[]
    i, n = 1, length(a)
    while i <= n && !(a[i] isa AbstractString)
        _isnum(a[i]) || merr("$who: invalid data argument of class $(mclass(a[i]))")
        x = a[i]; i += 1
        y = nothing
        if i <= n && !(a[i] isa AbstractString)
            _isnum(a[i]) || merr("$who: invalid data argument of class $(mclass(a[i]))")
            y = a[i]; i += 1
        end
        spec = nothing
        if i <= n && a[i] isa AbstractString
            spec = parse_linespec(a[i])
            spec === nothing || (i += 1)
        end
        for (xv, yv) in _xy_pairs(who, x, y)
            push!(series, (xv, yv, spec))
        end
    end
    props = a[i:end]
    iseven(length(props)) || merr("$who: properties must appear followed by a value")
    all(k -> props[k] isa AbstractString, 1:2:length(props)) || merr("$who: invalid property name")
    series, props
end

function _auto_color!(ax::GAxes)
    c = _CORDER[mod1(ax.nextcolor, length(_CORDER))]
    ax.nextcolor += 1
    c
end

function _add_line!(gs, ax::GAxes, kind::Symbol, x, y; spec=nothing, props=(), kw...)
    L = GLine(; kind=kind, x=x, y=y, parent=ax.handle, kw...)
    L.handle = _new_handle!(gs, L)
    if spec !== nothing
        spec.style === nothing || (L.style = spec.style)
        spec.marker === nothing || (L.marker = spec.marker; spec.style === nothing && (L.style = "none"))
        spec.color === nothing || (L.color = spec.color)
    end
    for i in 1:2:length(props)-1
        _set_line!(gs, L, props[i], props[i+1])
    end
    L.color === nothing && (L.color = _auto_color!(ax))
    push!(ax.lines, L)
    L
end

function _plotlike(who, kind; clear=true, xscale=:linear, yscale=:linear)
    function (I, a, nout)
        gs = _gs()
        ax0, rest = _split_axes(gs, a)
        series, props = _parse_series(who, rest)
        pax, props = _parent_prop(gs, props)
        ax = pax !== nothing ? pax : ax0 !== nothing ? ax0 : _cur_axes!(gs)
        f = _fig_of(gs, ax); f === nothing || (f.dirty = true; f.cur = ax; gs.cur = f.n)
        clear && !ax.hold && _reset_axes!(gs, ax)
        xscale === :linear || (ax.xscale = xscale)
        yscale === :linear || (ax.yscale = yscale)
        hs = Float64[]
        for (x, y, spec) in series
            L = _add_line!(gs, ax, kind, x, y; spec=spec, props=props)
            push!(hs, L.handle)
        end
        nout > 0 ? Any[ret(reshape(hs, :, 1))] : Any[]
    end
end
gfx!(_plotlike("plot", :line), "plot")
gfx!(_plotlike("stairs", :stairs), "stairs")
gfx!(_plotlike("semilogx", :line; xscale=:log10), "semilogx")
gfx!(_plotlike("semilogy", :line; yscale=:log10), "semilogy")
gfx!(_plotlike("loglog", :line; xscale=:log10, yscale=:log10), "loglog")
gfx!(_plotlike("line", :line; clear=false), "line")

# bar
gfx!("bar") do I, a, nout
    gs = _gs()
    ax0, rest = _split_axes(gs, a)
    nums = Any[]
    i = 1
    while i <= length(rest) && !(rest[i] isa AbstractString)
        _isnum(rest[i]) || merr("bar: invalid data argument")
        push!(nums, rest[i]); i += 1
    end
    isempty(nums) && merr("Invalid call to bar")
    props = rest[i:end]
    stacked = false
    color = nothing
    while !isempty(props) && props[1] isa AbstractString && (_lc(props[1]) in ("grouped", "stacked", "hist", "histc") ||
            (parse_linespec(props[1]) !== nothing && length(props) % 2 == 1))
        w = _lc(props[1])
        if w == "stacked"
            stacked = true
        elseif w in ("hist", "histc")
            _skipped("bar style '$w'")
        elseif w != "grouped"
            spec = parse_linespec(props[1]); spec.color === nothing || (color = spec.color)
        end
        props = props[2:end]
    end
    iseven(length(props)) || merr("bar: properties must appear followed by a value")
    width = 0.8
    X = Y = nothing
    if length(nums) == 1
        Y = farr(nums[1])
    elseif length(nums) == 2
        if length(farr(nums[2])) == 1 && length(farr(nums[1])) > 1
            Y = farr(nums[1]); width = Float64(farr(nums[2])[1])
        else
            X = vec(farr(nums[1])); Y = farr(nums[2])
        end
    else
        X = vec(farr(nums[1])); Y = farr(nums[2]); width = Float64(farr(nums[3])[1])
    end
    (size(Y, 1) == 1 && size(Y, 2) > 1) && (Y = reshape(Y, :, 1))
    X === nothing && (X = collect(1.0:size(Y, 1)))
    length(X) == size(Y, 1) || merr("bar: length of X must match the number of rows of Y")
    pax, props = _parent_prop(gs, props)
    ax = pax !== nothing ? pax : ax0 !== nothing ? ax0 : _cur_axes!(gs)
    f = _fig_of(gs, ax); f === nothing || (f.dirty = true; f.cur = ax; gs.cur = f.n)
    ax.hold || _reset_axes!(gs, ax)
    K = size(Y, 2)
    hs = Float64[]
    cum = zeros(size(Y, 1))
    for j in 1:K
        y = Y[:, j]
        L = _add_line!(gs, ax, :bar, copy(X), y; props=props, base=stacked ? copy(cum) : Float64[],
                       group=stacked ? (1, 1) : (j, K), barwidth=width, style="none")
        color === nothing || (L.color = color)
        stacked && (cum .+= y)
        push!(hs, L.handle)
    end
    nout > 0 ? Any[ret(reshape(hs, :, 1))] : Any[]
end

# area
gfx!("area") do I, a, nout
    gs = _gs()
    ax0, rest = _split_axes(gs, a)
    nums = Any[]
    i = 1
    while i <= length(rest) && !(rest[i] isa AbstractString)
        push!(nums, rest[i]); i += 1
    end
    props = rest[i:end]
    isempty(nums) && merr("Invalid call to area")
    iseven(length(props)) || merr("area: properties must appear followed by a value")
    basev = 0.0
    if length(nums) == 3
        basev = Float64(farr(nums[3])[1]); nums = nums[1:2]
    end
    local X, Y
    if length(nums) == 1
        Y = farr(nums[1]); (size(Y, 1) == 1 && size(Y, 2) > 1) && (Y = reshape(Y, :, 1)); X = collect(1.0:size(Y, 1))
    else
        X = vec(farr(nums[1])); Y = farr(nums[2]); (size(Y, 1) == 1 && size(Y, 2) > 1) && (Y = reshape(Y, :, 1))
    end
    length(X) == size(Y, 1) || merr("area: length of X must match the number of rows of Y")
    pax, props = _parent_prop(gs, props)
    ax = pax !== nothing ? pax : ax0 !== nothing ? ax0 : _cur_axes!(gs)
    f = _fig_of(gs, ax); f === nothing || (f.dirty = true; f.cur = ax; gs.cur = f.n)
    ax.hold || _reset_axes!(gs, ax)
    cum = fill(basev, size(Y, 1))
    hs = Float64[]
    for j in 1:size(Y, 2)
        top = cum .+ Y[:, j]
        L = _add_line!(gs, ax, :area, copy(X), top; props=props, base=copy(cum), style="-")
        cum = top
        push!(hs, L.handle)
    end
    nout > 0 ? Any[ret(reshape(hs, :, 1))] : Any[]
end

# scatter
gfx!("scatter") do I, a, nout
    gs = _gs()
    ax0, rest = _split_axes(gs, a)
    nums = Any[]
    i = 1
    while i <= length(rest) && (_isnum(rest[i]) || (rest[i] isa AbstractString && parse_linespec(rest[i]) !== nothing && i >= 3))
        push!(nums, rest[i]); i += 1
    end
    props = rest[i:end]
    filled = false
    if !isempty(props) && props[1] isa AbstractString && _lc(props[1]) == "filled"
        filled = true; props = props[2:end]
    end
    length(nums) >= 2 || merr("Invalid call to scatter")
    iseven(length(props)) || merr("scatter: properties must appear followed by a value")
    x, y = vec(farr(nums[1])), vec(farr(nums[2]))
    length(x) == length(y) || merr("scatter: X and Y must be the same size")
    msize = 6.0
    color = nothing
    if length(nums) >= 3 && _isnum(nums[3]) && !isempty(farr(nums[3]))
        s = farr(nums[3]); msize = sqrt(max(s[1], 0.0))
        length(s) > 1 && _warn_once("scatter-size", "scatter with one size per point uses the first size for all points")
    end
    if length(nums) >= 4
        c = nums[4]
        if c isa AbstractString
            spec = parse_linespec(c); spec === nothing || (color = spec.color)
        elseif _isnum(c) && length(farr(c)) == 3
            color = _rgbcolor(c)
        else
            _warn_once("scatter-color", "scatter with a colour per point is drawn in a single colour")
        end
    end
    pax, props = _parent_prop(gs, props)
    ax = pax !== nothing ? pax : ax0 !== nothing ? ax0 : _cur_axes!(gs)
    f = _fig_of(gs, ax); f === nothing || (f.dirty = true; f.cur = ax; gs.cur = f.n)
    ax.hold || _reset_axes!(gs, ax)
    L = _add_line!(gs, ax, :scatter, x, y; props=props, style="none", marker="o", msize=msize)
    color === nothing || (L.color = color)
    filled && (L.mface = :auto)
    nout > 0 ? Any[L.handle] : Any[]
end

# yline / xline
function _constline(kind, who)
    function (I, a, nout)
        gs = _gs()
        ax0, rest = _split_axes(gs, a)
        (!isempty(rest) && _isnum(rest[1])) || merr("$who: value must be numeric")
        vals = vec(farr(rest[1]))
        i = 2
        spec = nothing
        if i <= length(rest) && rest[i] isa AbstractString
            spec = parse_linespec(rest[i]); spec === nothing || (i += 1)
        end
        label = ""
        known = ("color", "linewidth", "linestyle", "alpha", "displayname", "labelhorizontalalignment", "labelverticalalignment", "parent", "visible", "tag", "fontsize")
        if i <= length(rest) && rest[i] isa AbstractString && !(_lc(rest[i]) in known) && (length(rest) - i) % 2 == 0
            label = rest[i]; i += 1
        end
        props = rest[i:end]
        iseven(length(props)) || merr("$who: properties must appear followed by a value")
        pax, props = _parent_prop(gs, props)
        ax = pax !== nothing ? pax : ax0 !== nothing ? ax0 : _cur_axes!(gs)
        f = _fig_of(gs, ax); f === nothing || (f.dirty = true; f.cur = ax; gs.cur = f.n)
        hs = Float64[]
        for v in vals
            L = GLine(; kind=kind, x=kind == :vline ? [v] : Float64[], y=kind == :hline ? [v] : Float64[], parent=ax.handle,
                      color=(0.15, 0.15, 0.15), style="-", width=0.5, label=label)
            L.handle = _new_handle!(gs, L)
            if spec !== nothing
                spec.style === nothing || (L.style = spec.style)
                spec.color === nothing || (L.color = spec.color)
            end
            for k in 1:2:length(props)-1
                _lc(props[k]) in ("labelhorizontalalignment", "labelverticalalignment", "alpha", "fontsize") ?
                    _warn_once("prop:constline:$(_lc(props[k]))", "$who property '$(props[k])' is not supported and was skipped") :
                    _set_line!(gs, L, props[k], props[k+1])
            end
            push!(ax.lines, L)
            push!(hs, L.handle)
        end
        nout > 0 ? Any[ret(reshape(hs, :, 1))] : Any[]
    end
end
gfx!(_constline(:hline, "yline"), "yline")
gfx!(_constline(:vline, "xline"), "xline")

# text
gfx!("text") do I, a, nout
    gs = _gs()
    ax0, rest = _split_axes(gs, a)
    (length(rest) >= 3 && _isnum(rest[1]) && _isnum(rest[2])) || (_skipped("text with these arguments"); return nout > 0 ? Any[_new_handle!(gs, GDummy("text", 0.0))] : Any[])
    length(farr(rest[1])) == 1 && length(farr(rest[2])) == 1 || (_skipped("text with several positions"); return nout > 0 ? Any[_new_handle!(gs, GDummy("text", 0.0))] : Any[])
    str = rest[3] isa Cell ? join(_strs(rest[3], "text"), "\n") : _gstr(rest[3], "text")
    props = rest[4:end]
    iseven(length(props)) || merr("text: properties must appear followed by a value")
    pax, props = _parent_prop(gs, props)
    ax = pax !== nothing ? pax : ax0 !== nothing ? ax0 : _cur_axes!(gs)
    f = _fig_of(gs, ax); f === nothing || (f.dirty = true)
    T = _new_text!(gs, ax.handle, str)
    T.x = Float64(farr(rest[1])[1]); T.y = Float64(farr(rest[2])[1])
    for i in 1:2:length(props)-1
        _set_text!(gs, T, props[i], props[i+1])
    end
    push!(ax.texts, T)
    nout > 0 ? Any[T.handle] : Any[]
end

# title, xlabel, ylabel, sgtitle
function _labelfn(who, getter)
    function (I, a, nout)
        gs = _gs()
        ax, rest = _target_axes!(gs, a)
        isempty(rest) && merr("Invalid call to $who")
        T = getter(gs, ax)
        T.str = rest[1] isa Cell ? join(_strs(rest[1], who), "\n") : rest[1] isa AbstractString ? String(rest[1]) : merr("$who: argument must be a string")
        props = rest[2:end]
        iseven(length(props)) || merr("$who: properties must appear followed by a value")
        for i in 1:2:length(props)-1
            props[i] isa AbstractString || merr("$who: invalid property name")
            _set_text!(gs, T, props[i], props[i+1])
        end
        nout > 0 ? Any[T.handle] : Any[]
    end
end
gfx!(_labelfn("title", (gs, ax) -> ax.title), "title")
gfx!(_labelfn("xlabel", (gs, ax) -> ax.xlabel), "xlabel")
gfx!(_labelfn("ylabel", (gs, ax) -> ax.ylabel), "ylabel")
gfx!("sgtitle", "suptitle") do I, a, nout
    gs = _gs()
    isempty(a) && merr("Invalid call to sgtitle")
    f = _cur_fig!(gs)
    f.sgtitle.str = a[1] isa Cell ? join(_strs(a[1], "sgtitle"), "\n") : _gstr(a[1], "sgtitle")
    props = a[2:end]
    iseven(length(props)) || merr("sgtitle: properties must appear followed by a value")
    for i in 1:2:length(props)-1
        _set_text!(gs, f.sgtitle, props[i], props[i+1])
    end
    f.dirty = true
    nout > 0 ? Any[f.sgtitle.handle] : Any[]
end

# hold, grid, box
function _onoff(who, a)
    for x in a
        x isa AbstractString || continue
        w = _lc(x)
        w in ("on", "off") && return w == "on"
    end
    nothing
end
gfx!("hold") do I, a, nout
    nout > 0 && throw(Unsupported("hold with an output", "plot"))
    gs = _gs()
    ax, rest = _target_axes!(gs, a)
    st = nothing
    for x in rest
        x isa AbstractString || merr("hold: invalid hold state")
        w = _lc(x)
        w in ("on", "all") ? (st = true) : w in ("off", "reset") ? (st = false) : merr("hold: invalid hold state '$x'")
    end
    ax.hold = st === nothing ? !ax.hold : st
    Any[]
end
gfx!("grid") do I, a, nout
    gs = _gs()
    ax, rest = _target_axes!(gs, a)
    isempty(rest) && (ax.grid = !ax.grid; return Any[])
    w = _lc(_gstr(rest[1], "grid"))
    w in ("on", "minor") ? (ax.grid = true) : w == "off" ? (ax.grid = false) : merr("grid: invalid argument '$(rest[1])'")
    Any[]
end
gfx!("box") do I, a, nout
    gs = _gs()
    _target_axes!(gs, a)
    Any[]
end

# axis, xlim, ylim, xticks, yticks, ...
function _limits(who, v)
    a = farr(v)
    length(a) == 2 || merr("$who: argument must be a 2-element vector")
    lo, hi = Float64(a[1]), Float64(a[2])
    lo < hi || merr("$who: axis limits must be increasing")
    (lo, hi)
end
for (who, field) in (("xlim", :xlim), ("ylim", :ylim))
    gfx!(who) do I, a, nout
        nout > 0 && throw(Unsupported("$who with an output returns the limits Plots chooses automatically", "plot"))
        gs = _gs()
        ax, rest = _target_axes!(gs, a)
        isempty(rest) && merr("Invalid call to $who")
        v = rest[1]
        if v isa AbstractString
            w = _lc(v)
            w in ("auto", "manual", "tight") || merr("$who: invalid mode '$v'")
            setfield!(ax, field, w == "auto" ? nothing : w == "tight" ? :tight : getfield(ax, field))
        else
            setfield!(ax, field, _limits(who, v))
        end
        Any[]
    end
end
for (who, tf, lf) in (("xticks", :xticks, :xticklabels), ("yticks", :yticks, :yticklabels))
    gfx!(who) do I, a, nout
        nout > 0 && throw(Unsupported("$who with an output", "plot"))
        gs = _gs()
        ax, rest = _target_axes!(gs, a)
        isempty(rest) && merr("Invalid call to $who")
        if rest[1] isa AbstractString
            w = _lc(rest[1]); w == "auto" ? (setfield!(ax, tf, nothing); setfield!(ax, lf, nothing)) : _skipped("$who('$(rest[1])')")
        else
            setfield!(ax, tf, isempty(farr(rest[1])) ? nothing : _gvec(rest[1]))
        end
        Any[]
    end
end
for (who, lf) in (("xticklabels", :xticklabels), ("yticklabels", :yticklabels))
    gfx!(who) do I, a, nout
        nout > 0 && throw(Unsupported("$who with an output", "plot"))
        gs = _gs()
        ax, rest = _target_axes!(gs, a)
        isempty(rest) && merr("Invalid call to $who")
        if rest[1] isa AbstractString && _lc(rest[1]) == "auto"
            setfield!(ax, lf, nothing)
        else
            setfield!(ax, lf, _ticklabels(rest[1]))
        end
        Any[]
    end
end

gfx!("axis") do I, a, nout
    nout > 0 && throw(Unsupported("axis with an output returns the limits Plots chooses automatically", "plot"))
    gs = _gs()
    ax, rest = _target_axes!(gs, a)
    isempty(rest) && merr("Invalid call to axis")
    for v in rest
        if v isa AbstractString
            w = _lc(v)
            if w == "tight"
                ax.xlim = :tight; ax.ylim = :tight
            elseif w == "auto"
                ax.xlim = nothing; ax.ylim = nothing; ax.equal = false
            elseif w == "equal"
                ax.equal = true
            elseif w == "off"
                ax.axis_off = true
            elseif w == "on"
                ax.axis_off = false
            elseif w == "ij"
                ax.yreverse = true
            elseif w == "xy"
                ax.yreverse = false
            elseif w == "manual"
            else
                _skipped("axis '$w'")
            end
        else
            a4 = farr(v)
            length(a4) in (4, 6, 2) || merr("axis: argument must be a 2-, 4- or 6-element vector")
            lo(x, y) = (isfinite(x) && isfinite(y) && x < y) ? (Float64(x), Float64(y)) : nothing
            ax.xlim = lo(a4[1], a4[2])
            length(a4) >= 4 && (ax.ylim = lo(a4[3], a4[4]))
        end
    end
    Any[]
end

# legend
gfx!("legend") do I, a, nout
    gs = _gs()
    nout > 1 && throw(Unsupported("legend with several outputs", "plot"))
    ax, rest = _split_axes(gs, a)
    handles = nothing
    if ax === nothing && !isempty(rest) && _isnum(rest[1]) && !(rest[1] isa AbstractString)
        hh = [Float64(h) for h in farr(rest[1])]
        objs = [_obj(gs, h) for h in hh]
        all(o -> o isa GLine, objs) || merr("legend: invalid handle")
        ax = _obj(gs, objs[1].parent); handles = objs
        rest = rest[2:end]
    end
    ax === nothing && (ax = _cur_axes!(gs))
    f = _fig_of(gs, ax); f === nothing || (f.dirty = true; f.cur = ax; gs.cur = f.n)
    strings = String[]
    i = 1
    # leading label arguments: strings (not 'Location' & co) or a cell
    props_start = length(rest) + 1
    knownprops = ("location", "orientation", "fontsize", "box", "numcolumns", "interpreter", "textcolor", "color", "edgecolor", "fontweight", "fontname", "title", "autoupdate", "position", "units")
    while i <= length(rest)
        x = rest[i]
        if x isa Cell
            append!(strings, _strs(x, "legend")); i += 1
        elseif x isa CharMat                                   # one label a row
            append!(strings, String.(rstrip.(_cm_rows(x)))); i += 1
        elseif x isa AbstractString && !(_lc(x) in knownprops && i < length(rest))
            push!(strings, String(x)); i += 1
        else
            break
        end
    end
    props = rest[i:end]
    ctl = length(strings) == 1 ? _lc(strings[1]) : ""
    iseven(length(props)) || merr("legend: properties must appear followed by a value")
    for k in 1:2:length(props)-1
        key = _lc(_gstr(props[k], "legend"))
        if key == "location"
            ax.legend_loc = _lc(_gstr(props[k+1], "legend"))
        elseif key == "fontsize"
            ax.legend_fontsize = Float64(farr(props[k+1])[1])
        elseif key in _QUIET
        else
            _warn_once("prop:legend:$key", "legend property '$(props[k])' is not supported and was skipped")
        end
    end
    h = _new_handle!(gs, GDummy("legend", ax.handle))
    if ctl in ("off", "hide")
        ax.legend_on = false
    elseif ctl in ("show", "toggle") && !(ctl == "toggle" && ax.legend_on)
        ax.legend_on = true
    elseif ctl == "toggle"
        ax.legend_on = false
    elseif ctl in ("boxoff", "boxon")
        _skipped("legend '$ctl'")
    elseif handles !== nothing
        for (k, L) in enumerate(handles)
            k <= length(strings) && (L.name = strings[k])
        end
        ax.legend_on = true
        ax.legend_strings = String[any(L -> L === Ln, handles) ? Ln.name : "" for Ln in ax.lines]
    elseif isempty(strings)
        ax.legend_on = true; ax.legend_strings = nothing
    else
        ax.legend_on = true; ax.legend_strings = strings
    end
    nout > 0 ? Any[h] : Any[]
end

"The legend entry of each line of the axes (empty: none), as `legend` set them."
function legend_labels(ax::GAxes)
    n = length(ax.lines)
    ax.legend_on || return fill("", n)
    s = ax.legend_strings
    out = String[]
    for (i, L) in enumerate(ax.lines)
        if s === nothing
            push!(out, !isempty(L.name) ? L.name : (L.kind in (:hline, :vline) ? "" : "data$i"))
        else
            push!(out, i <= length(s) ? s[i] : "")
        end
    end
    out
end

# no-ops and skipped calls
gfx!("drawnow", "refresh", "shg") do I, a, nout
    _present!()
    Any[]
end
gfx!("pause") do I, a, nout
    _present!()
    Any[]
end
for n in ("plot3", "surf", "surfc", "mesh", "contour", "contourf", "quiver", "fill", "patch", "errorbar", "fplot", "ezplot", "polarplot",
          "pie", "plotyy", "yyaxis", "colorbar", "colormap", "caxis", "clim", "view", "daspect", "pbaspect", "shading", "orient",
          "movegui", "uistack", "linkaxes", "annotation", "axes", "zlabel", "zlim", "xtickangle", "ytickangle", "datetick",
          "lighting", "camlight", "rotate3d", "zoom", "pan", "plotmatrix", "waterfall", "ribbon", "histogram2", "pcolor", "image", "imagesc", "imshow",
          "heatmap", "spy", "boxplot", "histfit", "semilogy2", "comet", "fimplicit", "sgline", "uicontrol", "uimenu")
    gfx!(n) do I, a, nout
        _skipped("'$n'")
        nout > 0 ? Any[_new_handle!(_gs(), GDummy(n, 0.0))] : Any[]
    end
end
gfx!("hist", "histogram", "histc") do I, a, nout
    nout > 0 && throw(Unsupported("hist/histogram with an output returns computed bin counts", "plot"))
    _skipped("histogram drawing")
    Any[]
end
gfx!("hgsave", "savefig", "hgload", "openfig") do I, a, nout
    throw(Unsupported("savefig/hgsave/openfig: .fig files are not supported; use print or saveas with png, pdf, eps or svg", "plot"))
end

# ---- handles: ishandle, get, set
function _handle_array(gs, v, who)
    _isnum(v) || merr("$who: invalid handle")
    A = farr(v)
    (isempty(A) || !all(x -> _is_handle(gs, Float64(x)), A)) && merr("$who: invalid handle (= $(isempty(A) ? "[]" : _fmtnum(A[1])))")
    Float64[Float64(x) for x in A]
end

bi!("ishandle", "ishghandle") do I, a, nout
    length(a) == 1 || merr("Invalid call to ishandle")
    gs = _gs()
    v = a[1]
    _isnum(v) && !(v isa Bool) || return false
    A = farr(v)
    out = Bool[_is_handle(gs, Float64(x)) for x in A]
    ret(reshape(out, size(A)))
end
bi!("isfigure") do I, a, nout
    gs = _gs(); v = a[1]
    _isnum(v) || return false
    A = farr(v)
    ret(reshape(Bool[_obj(gs, Float64(x)) isa GFigure for x in A], size(A)))
end
bi!("isaxes") do I, a, nout
    gs = _gs(); v = a[1]
    _isnum(v) || return false
    A = farr(v)
    ret(reshape(Bool[_obj(gs, Float64(x)) isa GAxes for x in A], size(A)))
end

gfx!("set") do I, a, nout
    nout > 0 && throw(Unsupported("set with an output", "plot"))
    gs = _gs()
    isempty(a) && merr("Invalid call to set")
    hs = _handle_array(gs, a[1], "set")
    rest = a[2:end]
    (length(rest) == 1 && !(rest[1] isa AbstractString)) && throw(Unsupported("set with a struct or cell of properties", "plot"))
    iseven(length(rest)) || merr("set: invalid parameter/value pair arguments")
    for h in hs
        o = _obj(gs, h)
        if o === :root
            _warn_once("set-root", "set(0, ...) (default properties of the root object) is not supported and was skipped")
            continue
        end
        for i in 1:2:length(rest)
            rest[i] isa AbstractString || merr("set: invalid property name")
            _set_prop!(gs, o, rest[i], rest[i+1])
        end
        _touch!(gs, o)
    end
    Any[]
end

_ltype(L::GLine) = L.kind == :bar ? "bar" : L.kind == :area ? "area" : L.kind == :scatter ? "scatter" : L.kind == :stairs ? "stair" :
                   L.kind in (:hline, :vline) ? "constantline" : "line"
_rowv(v) = ret(reshape(Float64.(v), 1, :))
function _get_prop(gs, h::Float64, key)
    o = _obj(gs, h)
    k = _lc(key)
    if o === :root
        k == "type" && return "root"
        throw(Unsupported("get(0, '$key')", "plot"))
    end
    if o isa GFigure
        k == "type" && return "figure"
        k == "number" && return Float64(o.n)
        k == "name" && return o.name
        k == "children" && return isempty(o.axes) ? zeros(0, 1) : ret(reshape([a.handle for a in reverse(o.axes)], :, 1))
        k == "currentaxes" && return o.cur === nothing ? zeros(0, 0) : o.cur.handle
        k == "visible" && return o.visible ? "on" : "off"
        k == "position" && return _rowv([100.0, 100.0, (o.size === nothing ? (560, 420) : o.size)...])
    elseif o isa GAxes
        k == "type" && return "axes"
        k == "parent" && return Float64(o.fig)
        k == "children" && return isempty(o.lines) && isempty(o.texts) ? zeros(0, 1) :
                                  ret(reshape(vcat([t.handle for t in reverse(o.texts)], [L.handle for L in reverse(o.lines)]), :, 1))
        k == "title" && return o.title.handle
        k == "xlabel" && return o.xlabel.handle
        k == "ylabel" && return o.ylabel.handle
        k == "nextplot" && return o.hold ? "add" : "replace"
        k in ("xgrid", "ygrid") && return o.grid ? "on" : "off"
        k == "xscale" && return o.xscale == :log10 ? "log" : "linear"
        k == "yscale" && return o.yscale == :log10 ? "log" : "linear"
        k == "ydir" && return o.yreverse ? "reverse" : "normal"
        if k in ("xlim", "ylim")
            v = getfield(o, Symbol(k))
            v isa Tuple && return _rowv(collect(v))
            throw(Unsupported("get(ax, '$key') while the limits are automatic: JDyn leaves the limits to Plots", "plot"))
        end
        k == "fontsize" && o.fontsize > 0 && return o.fontsize
        if k in ("xtick", "ytick")
            v = getfield(o, Symbol(k, "s")); v === nothing && throw(Unsupported("get(ax, '$key') while the ticks are automatic", "plot"))
            return _rowv(v)
        end
    elseif o isa GLine
        k == "type" && return _ltype(o)
        k == "parent" && return o.parent
        k == "color" && return _rowv(collect(o.color === nothing ? (0.0, 0.0, 0.0) : o.color))
        k == "linestyle" && return o.style
        k == "linewidth" && return o.width
        k == "marker" && return o.marker
        k == "markersize" && return o.msize
        k == "displayname" && return o.name
        k == "xdata" && return _rowv(o.x)
        k == "ydata" && return _rowv(o.y)
        k == "visible" && return o.visible ? "on" : "off"
    elseif o isa GText
        k == "type" && return "text"
        k == "string" && return o.str
        k == "parent" && return o.parent
        k == "fontsize" && o.fontsize > 0 && return o.fontsize
    elseif o isa GDummy
        k == "type" && return o.kind
    end
    throw(Unsupported("get(h, '$key'): JDyn keeps only the properties it draws", "plot"))
end

gfx!("get") do I, a, nout
    gs = _gs()
    (length(a) == 2 && a[2] isa AbstractString) || throw(Unsupported("get with other than (handle, 'property')", "plot"))
    hs = _handle_array(gs, a[1], "get")
    length(hs) == 1 || throw(Unsupported("get of an array of handles", "plot"))
    Any[_get_prop(gs, hs[1], a[2])]
end

# ------------------------------------------------------------------------------------------------ files and display
"Rendering hooks added by ext/JDynPlotsExt.jl (when Plots is loaded)."
function _render_mfigure_plots end
function _display_mfigure_plots end
_plots_ready() = hasmethod(_render_mfigure_plots, Tuple{GFigure,String,String})

function _display_allowed()
    GFX_MODE[] === :display || (GFX_MODE[] === :auto && _is_interactive())
end

"Display the figures that changed since they were last shown (interactive session with Plots loaded)."
function _present!()
    gs = _gs()
    _display_allowed() || return nothing
    _plots_ready() || return nothing
    for f in matlab_figures(gs)
        (f.dirty && f.visible) || continue
        f.dirty = false
        isempty(f.axes) && continue
        try
            Base.invokelatest(_display_mfigure_plots, f)
        catch e
            @warn "MATLAB graphics: could not display figure $(f.n): $(sprint(showerror, e))"
        end
    end
    nothing
end

const _FILE_FORMATS = ("png", "pdf", "eps", "svg")
function _device_format(s)
    d = _lc(s)
    d in ("png", "pdf", "svg") && return d
    d in ("eps", "epsc", "eps2", "epsc2", "ps", "psc", "ps2", "psc2") && return "eps"
    nothing
end

"Write `fig` to `path` in `fmt` through Plots; refuses without Plots in a driver script, warns in a .mod file."
function _write_figure(I, fig, path::String, fmt::String; dpi=nothing, who="print")
    GFX_MODE[] === :off && return nothing
    if !_plots_ready()
        msg = "$who: cannot write $path: JDyn draws figures through Plots.jl and it is not loaded. Run `using Plots` first (graphics=:off skips image files)."
        _strict(I) && throw(Unsupported(msg, "plot"))
        _warn_once("nofile:$who", msg * " The file was not written.")
        return nothing
    end
    isempty(fig.axes) && merr("$who: the figure is empty")
    try
        Base.invokelatest(_render_mfigure_plots, fig, path, fmt; dpi=dpi)
    catch e
        e isa Union{MatlabError,Unsupported} && rethrow()
        merr("$who: could not write $path: $(first(split(sprint(showerror, e), '\n')))")
    end
    nothing
end

function _file_with_ext(file::String, fmt::String)
    isempty(splitext(file)[2]) ? string(file, ".", fmt) : file
end

gfx!("print") do I, a, nout
    gs = _gs()
    fig = nothing
    fmt = nothing
    file = nothing
    dpi = nothing
    for x in a
        if x isa AbstractString
            if startswith(x, "-d")
                f = _device_format(x[3:end])
                f === nothing && throw(Unsupported("print: device '$x' is not supported (png, pdf, eps/epsc, svg are)", "plot"))
                fmt = f
            elseif occursin(r"^-r\d+$", x)
                dpi = parse(Int, x[3:end])
            elseif occursin(r"^-f\d+$", x)
                fig = get(gs.figs, parse(Int, x[3:end]), nothing)
                fig === nothing && merr("print: figure $(x[3:end]) does not exist")
            elseif startswith(x, "-")
                x in ("-painters", "-opengl", "-zbuffer", "-noui", "-bestfit", "-fillpage", "-loose", "-tiff", "-cmyk", "-append") ||
                    _warn_once("print-opt:$x", "print option '$x' is not supported and was skipped")
            else
                file = String(x)
            end
        elseif _isnum(x)
            h = _hnd(x)
            fig = h === nothing ? nothing : _fig_for(gs, h)
            fig === nothing && merr("print: invalid figure handle")
        else
            merr("print: invalid argument")
        end
    end
    GFX_MODE[] === :off && return Any[]
    file === nothing && throw(Unsupported("print without a file name would send the figure to a printer", "plot"))
    if fmt === nothing
        e = lstrip(splitext(file)[2], '.')
        fmt = _device_format(e)
        fmt === nothing && throw(Unsupported("print: give a device such as '-dpng', '-dpdf', '-depsc' or '-dsvg'", "plot"))
    end
    fig === nothing && (fig = _cur_fig!(gs))
    _write_figure(I, fig, _file_with_ext(file, fmt), fmt; dpi=dpi, who="print")
    Any[]
end

gfx!("saveas") do I, a, nout
    gs = _gs()
    length(a) in (2, 3) || merr("Invalid call to saveas")
    h = _hnd(a[1])
    fig = h === nothing ? nothing : _fig_for(gs, h)
    fig === nothing && merr("saveas: invalid figure handle")
    file = _gstr(a[2], "saveas")
    fmt = nothing
    if length(a) == 3
        fmt = _device_format(_gstr(a[3], "saveas"))
        fmt === nothing && throw(Unsupported("saveas: format '$(a[3])' is not supported (png, pdf, eps, svg are)", "plot"))
    else
        e = lstrip(splitext(file)[2], '.')
        isempty(e) && throw(Unsupported("saveas without an extension or format would write a .fig file, which JDyn does not support", "plot"))
        fmt = _device_format(e)
        fmt === nothing && throw(Unsupported("saveas: files of type .$e are not supported (png, pdf, eps, svg are)", "plot"))
    end
    GFX_MODE[] === :off && return Any[]
    _write_figure(I, fig, _file_with_ext(file, fmt), fmt; who="saveas")
    Any[]
end

gfx!("exportgraphics") do I, a, nout
    gs = _gs()
    length(a) >= 2 || merr("Invalid call to exportgraphics")
    h = _hnd(a[1])
    o = h === nothing ? nothing : _obj(gs, h)
    (o isa GFigure || o isa GAxes) || merr("exportgraphics: invalid object")
    file = _gstr(a[2], "exportgraphics")
    e = lstrip(splitext(file)[2], '.')
    fmt = _device_format(e)
    fmt === nothing && throw(Unsupported("exportgraphics: files of type .$e are not supported (png, pdf, eps, svg are)", "plot"))
    props = a[3:end]
    iseven(length(props)) || merr("exportgraphics: properties must appear followed by a value")
    dpi = nothing
    for i in 1:2:length(props)-1
        k = _lc(_gstr(props[i], "exportgraphics"))
        k == "resolution" ? (dpi = Int(round(farr(props[i+1])[1]))) :
            _warn_once("prop:exportgraphics:$k", "exportgraphics option '$(props[i])' is not supported and was skipped")
    end
    GFX_MODE[] === :off && return Any[]
    fig = o
    if o isa GAxes                      # one axes: a figure of its own
        ax1 = deepcopy(o); ax1.pos = (1, 1, 1)
        fig = GFigure(; n=o.fig, axes=[ax1], cur=ax1)
    end
    _write_figure(I, fig, file, fmt; dpi=dpi, who="exportgraphics")
    Any[]
end

# ------------------------------------------------------------------------------------------------ drivers
"Graphics handling around a script run: a fresh state, the interpreter that may draw, the display mode."
function _with_graphics(f, I, mode::Symbol)
    mode in (:auto, :display, :files, :off) || throw(ArgumentError("graphics must be :auto, :display, :files or :off"))
    old = (GFX[], _GFX_INTERP[], GFX_MODE[])
    gs = GState()
    GFX[] = gs; _GFX_INTERP[] = I; GFX_MODE[] = mode
    try
        r = f()
        _present!()
        (r, matlab_figures(gs))
    finally
        GFX[], _GFX_INTERP[], GFX_MODE[] = old
    end
end

"The commands that are written in command syntax (`hold on`, `close all`, `print -dpng f.png`)."
const _GFX_COMMANDS = Set(["figure", "close", "hold", "grid", "box", "axis", "clf", "cla", "drawnow", "pause", "legend", "colormap",
                           "shading", "print", "orient"])

# the dseries `plot` method used to do nothing silently
dm!("dseries", "plot") do I, a, nout
    _enabled(I) && _skipped("plot of a dseries")
    Any[]
end

Base.show(io::IO, f::GFigure) = print(io, "GFigure(", f.n, ", ", length(f.axes), " axes, grid ", f.grid[1], "x", f.grid[2], ")")
Base.show(io::IO, a::GAxes) = print(io, "GAxes(pos=", a.pos, ", ", length(a.lines), " lines, title=", repr(a.title.str), ")")
Base.show(io::IO, l::GLine) = print(io, "GLine(", l.kind, ", n=", length(l.y), ")")
Base.show(io::IO, t::GText) = print(io, "GText(", repr(t.str), ")")
