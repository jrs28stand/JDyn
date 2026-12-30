# This file is part of JDyn.
#
# `distinguishable_colors` follows matlab/utilities/graphics/distinguishable_colors.m of Dynare 7.2 (Copyright (C) 2010-2011 Timothy E. Holy;
# GPL-3.0-or-later), modified in 2026. The colour values in data/palettes.txt are those of matplotlib: see NOTICE.md.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
# published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is
# distributed WITHOUT ANY WARRANTY; see the GNU General Public License (file LICENSE) for details.
"""
Colours of every figure that colours categories (shocks, groups, variables, regimes): docs/PALETTES.md. Port of pydyn/palettes.py.

One rule throughout: a colour belongs to an entity (the i-th shock of the model, the i-th group of the block), not to its place in a figure, and too few colours
never stop a run. Without a chosen list the default list simply goes on (more colours, hatched from the 13th); a list the user chose that is too short is used
again from the start, hatched, with one warning.

For users: `register!`, `pin!`, `unpin!`, `names`, `colours`, `swatches` (`JDyn.Palettes.colours("Dark2", 8)`).
"""
module Palettes

const RGB = NTuple{3,Float64}

"pydyn's eight colours, the list `pydyn`."
const PYDYN = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
"The first colours of JDyn's figures when no list is chosen; more: `calm_colours`."
const DEFAULT = ["#2a78d6", "#eb6834", "#3a9d5d", "#8a5cc2", "#c9a227", "#2b2b29", "#d6477c", "#5fb3b3"]
"The twenty colours that Dynare's fill(x, y, k) has in the shock decomposition figures of a .mod file (matplotlib's `tab20`, as in pydyn); more: `calm_colours`."
const TAB20 = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
               "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"]
"Neutral fills of the decomposition figures: the last component (initial values, or all shocks in their decomposition), \"Others\" and the rest in a detail figure."
const NEUTRAL = (initial="#a3a29d", others="#d5d4cf", residual="#c4c3be")
const HATCHES = ["////", "....", "xxxx", "\\\\\\\\", "++", "oo"]
"Without a chosen list, categories from this one on are hatched as well."
const HATCH_FROM = 12
const _CHROMA_CAP = 0.125                                # the chroma (OKLab) no further default colour exceeds
const _OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
const _LINES = ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f"]          # MATLAB's "lines"
const _PARULA = ["#352a87", "#0363e1", "#1485d4", "#06a7c6", "#38b99e", "#92bf73", "#d9ba56", "#fcce2e", "#f9fb0e"]
const _LETTERS = Dict("b" => "#0000ff", "g" => "#008000", "r" => "#ff0000", "c" => "#00bfbf", "m" => "#bf00bf", "y" => "#bfbf00", "k" => "#000000", "w" => "#ffffff")

const _REGISTERED = Dict{String,Vector{RGB}}()
const _PINS = Dict{String,RGB}()

# ------------------------------------------------------------------------------------------------ matplotlib's tables, read when first asked for
struct _Tables
    lists::Dict{String,Vector{RGB}}                      # matplotlib.color_sequences
    maps::Dict{String,Tuple{Bool,Vector{RGB}}}           # matplotlib.colormaps: (a list of colours?, its colours or table)
    order::Vector{String}                                # the names as matplotlib lists them, the lists first
    colours::Dict{String,RGB}
end
const _TABLES = Ref{Union{Nothing,_Tables}}(nothing)
const _FILE = joinpath(@__DIR__, "data", "palettes.txt")
_hex(s::AbstractString) = (n = parse(UInt32, s; base=16); (Float64(n >> 16) / 255, Float64((n >> 8) & 0xff) / 255, Float64(n & 0xff) / 255))
"The bytes of a base64 text (no padding: whole colours are three bytes)."
function _base64(s::AbstractString)
    out, word, n = UInt8[], UInt32(0), 0
    for c in codeunits(s)
        v = c >= UInt8('a') ? c - UInt8('a') + 26 : c >= UInt8('A') ? c - UInt8('A') : c == UInt8('+') ? 62 : c == UInt8('/') ? 63 : c - UInt8('0') + 52
        word = word << 6 | UInt32(v)
        n += 1
        n % 4 == 0 && (push!(out, (word >> 16) % UInt8, (word >> 8) % UInt8, word % UInt8); word = UInt32(0))
    end
    out
end
function _tables()
    t = _TABLES[]
    t === nothing || return t
    lists, maps, order, cols = Dict{String,Vector{RGB}}(), Dict{String,Tuple{Bool,Vector{RGB}}}(), String[], Dict{String,RGB}()
    for line in eachline(_FILE)
        startswith(line, "#") && continue
        kind, a, rest = split(line, ' '; limit=3)
        if kind == "name"
            cols[String(rest)] = _hex(a)
            continue
        end
        name = String(a)
        if kind == "list"
            lists[name] = RGB[_hex(s) for s in split(rest)]
        elseif kind == "listmap"
            maps[name] = (true, RGB[_hex(s) for s in split(rest)])
        elseif kind == "map"
            b = _base64(rest)
            maps[name] = (false, RGB[(b[i] / 255, b[i+1] / 255, b[i+2] / 255) for i in 1:3:length(b)])
        else                                             # reversed NAME ORIGINAL
            l, c = maps[String(rest)]
            maps[name] = (l, reverse(c))
        end
        push!(order, name)
    end
    _TABLES[] = _Tables(lists, maps, unique!(order), cols)
end

# ------------------------------------------------------------------------------------------------ colours
"""
    to_rgb(colour) -> (r, g, b)

A colour as three numbers in [0, 1]: `"#rrggbb"`, a name that matplotlib knows (`"red"`, `"tab:blue"`, `"xkcd:teal"`, `"C0"`), three numbers in 0..1 or 0..255, or an
RGB colour of another package.
"""
function to_rgb(colour::AbstractString)::RGB
    s = String(strip(colour))
    low = lowercase(s)
    haskey(_LETTERS, low) && return _hex(_LETTERS[low][2:end])
    m = match(r"^#?([0-9a-fA-F]{6})([0-9a-fA-F]{2})?$", s)
    m === nothing || return _hex(m.captures[1])
    m = match(r"^#([0-9a-fA-F]{3})[0-9a-fA-F]?$", s)
    m === nothing || return Tuple(parse(Int, c; base=16) / 15 for c in m.captures[1])
    t = _tables()
    haskey(t.colours, s) && return t.colours[s]
    haskey(t.colours, low) && return t.colours[low]
    m = match(r"^C(\d+)$", s)                            # matplotlib's colour cycle
    m === nothing || return (c = t.lists["tab10"]; c[mod1(parse(Int, m.captures[1]) + 1, length(c))])
    v = tryparse(Float64, s)
    v !== nothing && 0 <= v <= 1 && return (v, v, v)
    throw(ArgumentError("unknown colour '$colour'"))
end
function to_rgb(colour)::RGB
    if hasproperty(colour, :r) && hasproperty(colour, :g) && hasproperty(colour, :b)
        return (Float64(colour.r), Float64(colour.g), Float64(colour.b))
    end
    a = colour isa Union{Tuple,AbstractArray} && all(x -> x isa Real, colour) ? Float64[x for x in colour] : Float64[]
    length(a) in (3, 4) && all(x -> 0 <= x <= 255, a) || throw(ArgumentError("a colour is a name, a hex code or three numbers, not $(repr(colour))"))
    maximum(a[1:3]) > 1 && (a ./= 255)
    (a[1], a[2], a[3])
end
"`\"#rrggbb\"`"
hex(c::RGB) = string("#", join(string(clamp(round(Int, 255 * x), 0, 255); base=16, pad=2) for x in c))
hex(c) = hex(to_rgb(c))

"sRGB in [0, 1] to CIE L*a*b* (D65)."
function _lab(c::RGB)::RGB
    r, g, b = map(x -> x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055)^2.4, c)
    f(x) = x > (6 / 29)^3 ? cbrt(x) : x / (3 * (6 / 29)^2) + 4 / 29
    x = f((r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047)
    y = f(r * 0.2126 + g * 0.7152 + b * 0.0722)
    z = f((r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883)
    (116 * y - 16, 500 * (x - y), 200 * (y - z))
end
"sRGB in [0, 1] to OKLab."
function _oklab(c::RGB)::RGB
    r, g, b = map(x -> x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055)^2.4, c)
    l = cbrt(r * 0.4122214708 + g * 0.5363325363 + b * 0.0514459929)
    m = cbrt(r * 0.2119034982 + g * 0.6806995451 + b * 0.1073969566)
    s = cbrt(r * 0.0883024619 + g * 0.2817188376 + b * 0.6299787005)
    (l * 0.2104542553 + m * 0.7936177850 - s * 0.0040720468, l * 1.9779984951 - m * 2.4285922050 + s * 0.4505937099,
     l * 0.0259040371 + m * 0.7827717662 - s * 0.8086757660)
end
_dist2(a::RGB, b::RGB) = (a[1] - b[1])^2 + (a[2] - b[2])^2 + (a[3] - b[3])^2

"`n` of the colours `rgb`, each as far as possible (in the coordinates `lab`) from `taken` and from those before it."
function _farthest(rgb::Vector{RGB}, lab::Vector{RGB}, taken::Vector{RGB}, n::Int)
    nearest = fill(Inf, length(rgb))
    away!(c) = for i in eachindex(nearest); nearest[i] = min(nearest[i], _dist2(lab[i], c)); end
    foreach(away!, taken)
    out = RGB[]
    for _ in 1:n
        i = argmax(nearest)
        push!(out, rgb[i])
        away!(lab[i])
    end
    out
end

"`n` colours, each as far (in L*a*b*) as possible from white, from the colours `taken` and from those before it: Dynare's distinguishable_colors.m."
function distinguishable_colors(n::Integer, taken=())
    n <= 0 && return RGB[]
    x = range(0, 1; length=30)
    rgb = RGB[(r, g, b) for b in x for g in x for r in x]
    _farthest(rgb, _lab.(rgb), RGB[_lab(to_rgb(c)) for c in Any["#ffffff"; collect(Any, taken)]], Int(n))
end

const _CALM = Ref{Union{Nothing,Tuple{Vector{RGB},Vector{RGB}}}}(nothing)
"(rgb, OKLab) of the colours of moderate chroma and lightness that sRGB can show."
function _calm_candidates()
    c = _CALM[]
    c === nothing || return c
    rgb, lab = RGB[], RGB[]
    for L in range(0.40, 0.84; length=23), C in range(0.055, _CHROMA_CAP; length=8), h in 0:4:356
        a, b = C * cos(deg2rad(h)), C * sin(deg2rad(h))
        l, m, s = (L + 0.3963377774a + 0.2158037573b)^3, (L - 0.1055613458a - 0.0638541728b)^3, (L - 0.0894841775a - 1.2914855480b)^3
        lin = (4.0767416621l - 3.3077115913m + 0.2309699292s, -1.2684380046l + 2.6097574011m - 0.3413193965s, -0.0041960863l - 0.7034186147m + 1.7076147010s)
        all(x -> 0 <= x <= 1, lin) || continue
        push!(rgb, map(x -> clamp(x <= 0.0031308 ? 12.92x : 1.055 * x^(1 / 2.4) - 0.055, 0.0, 1.0), lin))
        push!(lab, (L, a, b))
    end
    _CALM[] = (rgb, lab)
end
"""
    calm_colours(n, taken=()) -> Vector

`n` colours of moderate chroma, each as far (in OKLab) as possible from the neutral greys, from the colours `taken` and from those before it.
"""
function calm_colours(n::Integer, taken=())
    n <= 0 && return RGB[]
    rgb, lab = _calm_candidates()
    _farthest(rgb, lab, RGB[_oklab(to_rgb(c)) for c in Any[NEUTRAL...; collect(Any, taken)]], Int(n))
end
"`n` distinct colours that start with the list `first`."
series_colours(n::Integer, first) = (f = RGB[to_rgb(c) for c in first]; vcat(f[1:min(n, end)], calm_colours(n - length(f), f)))
"`TAB20` with two other colours in place of its greys, for the figures in which grey stands for the initial values and \"Others\"."
tab20_without_greys() = (c = RGB[to_rgb(x) for x in TAB20]; grey = _greyish.(c); c[grey] = calm_colours(count(grey), c); c)
"The k-th colour of a figure whose lines have none of their own, as `#rrggbb`: the default list, which goes on."
function series_colour(k::Integer)
    k <= length(DEFAULT) && return DEFAULT[k]
    hex(series_colours(k, DEFAULT)[k])
end

"Whether a colour can be taken for one of the neutral greys."
_greyish(c::RGB) = ((L, a, b) = _oklab(c); hypot(a, b) < 0.03 && 0.45 < L < 0.92)

# ------------------------------------------------------------------------------------------------ lists by name
"""
    register!(name, colours)

Make `colours` (a list of colours, an n x 3 matrix, a scheme of ColorSchemes.jl) known as `name`.
"""
register!(name, colours) = (_REGISTERED[String(name)] = _as_list(colours); nothing)
"""
    pin!(name, colour)

Draw the shock, group or variable `name` in `colour` in every figure of this Julia session; `unpin!(name)` or `unpin!()` takes that back.
"""
pin!(name, colour) = (_PINS[String(name)] = to_rgb(colour); nothing)
unpin!(name) = (delete!(_PINS, String(name)); nothing)
unpin!() = (empty!(_PINS); nothing)

"A list of colours from what a user gives: colours, an n x 3 matrix, a MATLAB cell array, a scheme of ColorSchemes.jl."
function _as_list(x)::Vector{RGB}
    out = if x isa AbstractString
        RGB[to_rgb(x)]
    elseif x isa AbstractMatrix && eltype(x) <: Real
        isempty(x) && throw(ArgumentError("a colour list needs at least one colour"))
        size(x, 2) == 3 || throw(ArgumentError("a matrix of colours has three columns, not $(size(x, 2))"))
        scale = maximum(x) > 1 ? 255.0 : 1.0
        RGB[to_rgb(Float64.(x[i, :]) ./ scale) for i in axes(x, 1)]
    elseif x isa Union{AbstractArray,Tuple}
        RGB[to_rgb(c) for c in x]
    elseif hasproperty(x, :colors)
        RGB[to_rgb(c) for c in x.colors]
    elseif hasproperty(x, :items)                        # a cell array
        RGB[to_rgb(c) for c in x.items]
    else
        throw(ArgumentError("a colour list is a name, a list of colours or an n x 3 matrix, not $(repr(x))"))
    end
    isempty(out) && throw(ArgumentError("a colour list needs at least one colour"))
    out
end
"`n` colours evenly spaced along the continuous map through `anchors`."
function _sample(anchors::Vector{RGB}, n::Int)
    k = length(anchors)
    map(1:n) do i
        t = n > 1 ? (i - 1) / (n - 1) * (k - 1) : 0.0
        j = clamp(floor(Int, t), 0, max(k - 2, 0))
        a, b = anchors[j+1], anchors[min(j + 2, k)]
        ntuple(c -> a[c] + (b[c] - a[c]) * (t - j), 3)
    end
end
"A gradient (`jet` given as a matrix), of which a figure takes evenly spaced colours."
_smooth(l::Vector{RGB}) = length(l) > 12 && all(i -> maximum(abs, l[i+1] .- l[i]) < 0.1, 1:length(l)-1)

"The names that `colours`, `options_.palette` and the `colormap` option accept: matplotlib's, a few of our own and those registered."
function names()
    t = _tables()
    unique!(vcat(["pydyn", "distinguishable", "greyscale", "okabe_ito", "lines", "parula"], sort!(collect(keys(_REGISTERED))), t.order))
end

"""
    colours(palette, n; own=Dict()) -> Vector of (r, g, b)

The list `palette` (a name, a list of colours, an n x 3 matrix) for `n` categories: a list of colours as it is (it may be shorter or longer than `n`), a continuous map
at `n` evenly spaced points. `own`: further lists by name. An unknown name is a `KeyError`.
"""
function colours(palette, n::Integer; own=Dict{String,Any}())::Vector{RGB}
    if !(palette isa AbstractString)
        l = _as_list(palette)
        return _smooth(l) ? _sample(l, Int(n)) : l
    end
    key = String(strip(palette))
    haskey(own, key) && return colours(own[key], n)
    haskey(_REGISTERED, key) && return colours(_REGISTERED[key], n)
    low = lowercase(key)
    low == "pydyn" && return to_rgb.(PYDYN)
    low in ("distinguishable", "dynare") && return distinguishable_colors(n)
    low in ("greyscale", "grayscale", "grey", "gray") && return RGB[(v, v, v) for v in (n > 1 ? range(0.12, 0.8; length=n) : [0.12])]
    low == "okabe_ito" && return to_rgb.(_OKABE_ITO)
    low == "lines" && return to_rgb.(_LINES)
    low == "parula" && return _sample(to_rgb.(_PARULA), Int(n))
    t = _tables()
    haskey(t.lists, key) && return copy(t.lists[key])
    if !haskey(t.maps, key)
        i = findfirst(k -> haskey(t.maps, k) && lowercase(k) == low, t.order)
        i === nothing && throw(KeyError(palette))
        key = t.order[i]
    end
    listed, c = t.maps[key]
    listed && return copy(c)
    at(x) = c[min(floor(Int, x * length(c)), length(c) - 1)+1]
    n > 1 ? RGB[at(i == n ? 1.0 : (i - 1) * (1 / (n - 1))) for i in 1:n] : RGB[at(0.5)]
end

# ------------------------------------------------------------------------------------------------ one figure's choice
"""
    Scheme(palette=nothing; pins=Dict(), own=Dict(), run=nothing)

The colour choice of one figure: the list (`nothing`: none chosen), the pinned colours and the user's own lists. `run`: the model, which remembers what has been said.
"""
struct Scheme
    palette::Any
    pins::Dict{String,RGB}
    own::Dict{String,Any}
    run::Any
    function Scheme(palette=nothing; pins=(), own=(), run=nothing)
        if (palette isa AbstractString && isempty(strip(palette))) || (palette isa AbstractArray && isempty(palette))
            palette = nothing
        end
        s = new(palette, copy(_PINS), Dict{String,Any}(String(k) => v for (k, v) in own), run)
        for (k, v) in pins
            try
                s.pins[String(k)] = to_rgb(v)
            catch e
                e isa ArgumentError || rethrow()
                _say(s, "the pinned colour of $k is ignored: $(e.msg)")
            end
        end
        s
    end
end
"Whether anything but the default was asked for."
changed(s::Scheme) = s.palette !== nothing || !isempty(s.pins)
"A warning, once per run."
function _say(s::Scheme, msg::String, key::String=msg)
    if s.run !== nothing
        key in s.run.warned && return nothing
        push!(s.run.warned, key)
    end
    @warn msg _group = :palette
    nothing
end

const Look = Tuple{RGB,String}                           # a colour and a hatch ("" for none)
"""
    assign(scheme, universe; shown=universe, base=DEFAULT, hatch_from=12, neutral=false) -> Dict(entity => (rgb, hatch))

The colour of every entity of `universe` (all shocks, all groups ...): the i-th has the i-th colour of the list.

`shown`: those that the figure draws (for the warning). `base`: the first colours of this kind of figure when no list is chosen; then entities after the
`hatch_from`-th are hatched too (0: never). `neutral`: the figure has a grey band of its own, so the greys of a named list are left out (colours given by the user, as a
matrix or a list of their own, are taken as they are).
"""
function assign(s::Scheme, universe; shown=universe, base=DEFAULT, hatch_from::Int=HATCH_FROM, neutral::Bool=false)
    entities = String[string(u) for u in universe]
    n = length(entities)
    list, note = nothing, ""
    if s.palette !== nothing
        try
            list = colours(s.palette, n; own=s.own)
        catch e
            e isa KeyError ? _say(s, "unknown colour palette '$(s.palette)': the default colours are used") :
            e isa ArgumentError ? _say(s, "the colour list is ignored ($(e.msg)): the default colours are used") : rethrow()
        end
    end
    pinned = _lab.(collect(values(s.pins)))
    function free(l::Vector{RGB})                        # without the colours close to a pinned one
        isempty(pinned) && return l
        keep = filter(c -> (x = _lab(c); all(p -> _dist2(p, x) > 144, pinned)), l)
        isempty(keep) ? l : keep
    end
    if list !== nothing
        name = s.palette isa AbstractString ? String(strip(s.palette)) : nothing
        # a named list of colours (a sampled map has as many colours as are asked for)
        if neutral && name !== nothing && !haskey(s.own, name) && !haskey(_REGISTERED, name) && length(colours(name, 997)) != 997
            kept = filter(!_greyish, list)
            0 < length(kept) < length(list) && ((list, note) = (kept, " besides its greys"))
        end
        list = free(list)
    else
        seq = free(series_colours(n + length(s.pins), base))
        length(seq) < n && append!(seq, calm_colours(n - length(seq), seq))
    end
    out, again = Dict{String,Look}(), false
    seen = Set{String}(string(x) for x in shown)
    for (i, key) in enumerate(entities)
        if haskey(s.pins, key)
            out[key] = (s.pins[key], "")
        elseif list !== nothing
            round_ = (i - 1) ÷ length(list)
            out[key] = (list[mod1(i, length(list))], round_ == 0 ? "" : HATCHES[mod1(round_, length(HATCHES))])
            again |= round_ > 0 && key in seen
        else
            out[key] = (seq[i], hatch_from > 0 && i > hatch_from ? HATCHES[mod1((i - 1) ÷ hatch_from, length(HATCHES))] : "")
        end
    end
    if again
        what = s.palette isa AbstractString ? "'$(s.palette)'" : "given"
        _say(s, "the colour list $what has $(length(list)) colour$(length(list) == 1 ? "" : "s")$note and $n are needed: colours repeat, hatched", "palette short $what $(length(list))")
    end
    out
end
"The looks of `entities` in their order, as `(\"#rrggbb\", hatch)`: `assign` for a figure whose categories are the universe."
function looks(s::Scheme, entities; kw...)
    got = assign(s, entities; kw...)
    Tuple{String,String}[(hex(got[string(e)][1]), got[string(e)][2]) for e in entities]
end

"Said once per run when a figure has more than 12 shocks."
function shock_group_hint(run, n::Int)
    n <= HATCH_FROM && return nothing
    if run !== nothing
        "palette hint" in run.warned && return nothing
        push!(run.warned, "palette hint")
    end
    @info "$n shocks in one decomposition figure; a shock_groups block and use_shock_groups make it easier to read (docs/PALETTES.md)" _group = :palette
    nothing
end

_escape(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
"""
    swatches(file=nothing; names=..., n=20) -> String

A picture (SVG text, also written to `file`) of the lists `names` (default: the main ones) at `n` categories.
"""
function swatches(file=nothing; names=vcat(["default", "pydyn", "okabe_ito", "petroff10", "tab10", "tab20", "Set1", "Set2", "Set3", "Dark2", "Paired", "distinguishable",
                                            "viridis", "greyscale"], sort!(collect(keys(_REGISTERED)))), n::Integer=20)
    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$(130 + 24n)" height="$(26 * length(names) + 10)" font-family="Helvetica, Arial, sans-serif">""")
    println(io, """<rect width="100%" height="100%" fill="#ffffff"/>""")
    for (j, name) in enumerate(names)
        y = 26 * (j - 1) + 8
        println(io, """<text x="112" y="$(y + 14)" text-anchor="end" font-size="12" fill="#2b2b29">$(_escape(name))</text>""")
        list = name == "default" ? series_colours(n, DEFAULT) : colours(name, n)
        for (i, c) in enumerate(list[1:min(n, end)])
            println(io, """<rect x="$(96 + 24i)" y="$y" width="22" height="20" fill="$(hex(c))"/>""")
        end
    end
    println(io, "</svg>")
    s = String(take!(io))
    file === nothing || write(file, s)
    s
end

# compiled at install: otherwise the first figure with a chosen list waits two to three seconds for the compiler
if ccall(:jl_generating_output, Cint, ()) == 1
    let names = ["e1", "e2", "e3"], run = (warned=Set(["palette hint"]),)
        for s in (Scheme(; run=run), Scheme("viridis"; run=run), Scheme("Dark2"; pins=Pair{String,Any}["e1" => "red"], own=Pair{String,Any}["mine" => [1.0 0 0]], run=run))
            looks(s, names; neutral=true)
            looks(s, names; shown=names[1:2], neutral=true)
            looks(s, names; base=DEFAULT, hatch_from=0)
        end
        series_colour(9)
    end
    _TABLES[] = nothing
    _CALM[] = nothing
end

end # module Palettes
