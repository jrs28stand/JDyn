# This file is part of JDyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
# published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is
# distributed WITHOUT ANY WARRANTY; see the GNU General Public License (file LICENSE) for details.
#
# Dynare 7.2's reporting toolbox (`report` with its pages, sections, graphs, tables, series, paragraphs and vertical space):
# port of pydyn/reporting, itself a port of matlab/reporting/@*/*.m (Copyright (C) 2013-2025 Dynare Team, GPL-3.0-or-later).
# docs/REPORTING.md. The .tex files are Dynare's under Octave, byte for byte apart from dates and times; its bugs are corrected, and
# reproduced with replicate_dynare_bugs. The option values are the interpreter's: Float64, Bool, String, Cell, arrays, MDates,
# MDseries. The calls from a .mod file are in reporting_matlab.jl.

# ---------------------------------------------------------------- values
"A Julia value as the interpreter holds it."
_rv(v::Bool) = v
_rv(v::Real) = Float64(v)
_rv(v::AbstractString) = String(v)
_rv(v::Symbol) = String(v)
_rv(v::AbstractVector{<:Bool}) = length(v) == 1 ? v[1] : reshape(Matrix{Bool}(reshape(v, 1, :)), 1, :)
_rv(v::AbstractVector{<:Real}) = isempty(v) ? zeros(0, 0) : Matrix{Float64}(reshape(v, 1, :))
_rv(v::AbstractMatrix{<:Real}) = v isa AbstractMatrix{Bool} ? Matrix{Bool}(v) : Matrix{Float64}(v)
_rv(v::AbstractMatrix) = Cell(Any[_rv(x) for x in vec(v)], size(v))
_rv(v::AbstractVector) = isempty(v) ? Cell(Any[], (0, 0)) : Cell(Any[_rv(x) for x in v], (1, length(v)))
_rv(v) = v

_rempty(v::AbstractString) = isempty(v)
_rempty(v::Cell) = isempty(v.items)
_rempty(v::MDates) = isempty(v.time)
_rempty(v::MDseries) = nobs(v) == 0 || vobs(v) == 0
_rempty(v::AbstractArray) = isempty(v)
_rempty(::Nothing) = true
_rempty(v) = false
_rlogical(v) = v isa Bool || (v isa AbstractMatrix{Bool} && length(v) == 1)
_rnumber(v) = (v isa Real && !(v isa Bool)) || (v isa AbstractMatrix{<:Real} && !(v isa AbstractMatrix{Bool}))
_rint(v) = _rnumber(v) && !_rempty(v) && all(x -> x == round(x), v)
_rfirst(v) = v isa Real ? Float64(v) : Float64(first(v))
_rtoint(v) = Int(_rfirst(v))
_rvector(v) = _rempty(v) ? Float64[] : Float64[x for x in vec(v isa Real ? [v] : v)]
_rtruth(v) = v isa Bool ? v : !_rempty(v) && all(!iszero, v)
"A list of strings from a string or a cell of strings; nothing when it is not one."
function _rcellstr(v)
    v isa AbstractString && return String[v]
    v isa Cell && all(x -> x isa AbstractString, v.items) && return String[String(x) for x in v.items]
    v isa AbstractArray && isempty(v) && return String[]
    nothing
end
_rcheck(cond, msg) = cond ? nothing : merr(msg)
# sprintf of one number as Octave prints it: a non-integer under %d is printed as %g (the interpreter's sprintf does MATLAB's %e there)
_rfmt(spec, a) = spec == "%d" && !_rint(a) && all(isfinite, a) ? _sprintf("%g", Any[a]) : _sprintf(spec, Any[a])
_rstr(v) = v isa AbstractString
"A dates object from a dates object, a date string or a list of those; nothing when `v` is none of them."
function _rdates(v)
    v isa MDates && return v
    isstringdate(v) && return dates_ctor(Any[String(v)])
    items = v isa Cell ? v.items : nothing
    items === nothing && return nothing
    (!isempty(items) && all(x -> x isa MDates || isstringdate(x), items)) || return nothing
    parts = MDates[_rdates(x) for x in items]
    all(p -> p.freq == parts[1].freq, parts) || return nothing
    MDates(parts[1].freq, reduce(vcat, [p.time for p in parts]))
end
_rsamefreq(a, b) = _rcheck(a == b, "dates:eq:ArgCheck: Input arguments must have common frequency!")
function _rsame_dates(a::MDates, b::MDates)
    _rsamefreq(a.freq, b.freq)
    (length(a.time) == length(b.time) && a.time == b.time) || (length(a.time) == 1 && all(==(a.time[1]), b.time))
end
_rseries_dates(ds::MDseries) = MDates(ds.dates.freq, ds.dates.time[1] .+ (0:nobs(ds)-1))
_ron_dates(ds::MDseries, d::MDates) = ds_index(nothing, ds, Any[d])
_ryear(t, freq) = freq == 1 ? t : freq in (2, 4, 12) ? floor((t - 1) / freq) : freq == 52 ? isoyearweek(t)[1] : Float64(datevec_(t)[1])
_rsubperiod(t, freq) = freq in (2, 4, 12) ? t - freq * floor((t - 1) / freq) : freq == 52 ? isoyearweek(t)[2] : 1.0
"Octave's round(x*p)/p."
_rround(x, p) = round(x * p, RoundNearestTiesAway) / p

# ---------------------------------------------------------------- options
"The options of a reporting object: the defaults, then the name/value pairs (names without regard to case)."
function _ropts(defaults, pairs, kw, unknown, pairsmsg)
    o = Dict{Symbol,Any}(k => v for (k, v) in defaults)
    iseven(length(pairs)) || merr(pairsmsg)
    items = Any[(pairs[i], pairs[i+1]) for i in 1:2:length(pairs)]
    for (k, v) in kw
        push!(items, (String(k), _rv(v)))
    end
    for (name, value) in items
        hit = nothing
        name isa AbstractString && for (k, _) in defaults
            lowercase(String(k)) == lowercase(name) && (hit = k)
        end
        hit === nothing && merr(unknown(name isa AbstractString ? name : string(name)))
        o[hit] = value
    end
    o
end
_rneed(o, names, test, what, prefix) = for n in names
    _rcheck(test(o[n]), "$prefix: $n $what")
end

# ---------------------------------------------------------------- where the files go
"""
Where a report writes and what it runs: `base` for relative paths ("" = the current folder; a .mod file's folder), and whether
the report comes from a .mod file (then the compiler must be a TeX compiler, and shell escape is off).
"""
struct RFiles
    base::String
    frommod::Bool
end
_rpath(f::RFiles, name) = isempty(f.base) || isabspath(name) ? String(name) : joinpath(f.base, name)
function _rwrite(f::RFiles, name, text)
    p = _rpath(f, name)
    isempty(dirname(p)) || mkpath(dirname(p))
    write(p, text)
end

struct RContext
    directory::String
    files::RFiles
    replicate::Bool              # replicate_dynare_bugs
end

# ---------------------------------------------------------------- series
const _RSERIES = (:data => "", :graphFanShadeColor => "", :graphFanShadeOpacity => 50.0, :graphLegendName => "",
    :graphLineColor => "black", :graphLineStyle => "solid", :graphLineWidth => 0.5, :graphShowInLegend => true, :graphMarker => "",
    :graphMarkerEdgeColor => "", :graphMarkerFaceColor => "", :graphMarkerSize => 1.0, :graphMiscTikzAddPlotOptions => "",
    :graphHline => zeros(0, 0), :graphVline => zeros(0, 0), :graphBar => false, :graphBarColor => "black",
    :graphBarFillColor => "black", :graphBarWidth => 2.0, :tableShowMarkers => false, :tableNegColor => "red",
    :tablePosColor => "blue", :tableMarkerLimit => 1e-4, :tableSubSectionHeader => "", :tableAlignRight => false,
    :tableRowColor => "white", :tableRowIndent => 0.0, :tableDataRhs => "", :tableNaNSymb => "NaN", :tablePrecision => "",
    :zeroTol => 1e-6)

struct RSeries
    o::Dict{Symbol,Any}
end
function RSeries(pairs, kw)
    o = _ropts(_RSERIES, pairs, kw, n -> "@report_series.report_series: $n is not a recognized option.",
               "@report_series.report_series: options must be supplied in name/value pairs.")
    if !_rempty(o[:graphLegendName])
        _rcheck(o[:data] isa MDseries, "@report_series.report_series: graphLegendName needs data")
        _rcheck(vobs(o[:data]) == 1, "dseries::tex_rename: with one argument, the dseries contain only one variable.")
        d = copy_ds(o[:data])
        d.tex = String[o[:graphLegendName]]
        o[:data] = d
    end
    # JDyn's own: the options given (lower case) and the colour of a chosen list, (r, g, b) and how often the list has been through (_rcolour_series!)
    o[:given] = Set{String}(lowercase(String(k)) for k in Any[pairs[1:2:end]; Any[k for (k, _) in kw]])
    o[:chosen] = nothing
    RSeries(o)
end
_rhasdata(s::RSeries) = s.o[:data] isa MDseries && !_rempty(s.o[:data])
_rlegend(s::RSeries) = _rhasdata(s) && _rtruth(s.o[:graphShowInLegend]) ? join(s.o[:data].tex) : ""
function _riszero(s::RSeries)
    _rcheck(s.o[:data] isa MDseries, "@report_series.isZero: the series has no data (give yrange, or add a series with data first)")
    all(==(0), s.o[:data].data)
end
"setDataToZeroFromZeroTol.m"
function _rvalues(s::RSeries, ds::MDseries)
    d = copy(ds.data)
    tol = _rfirst(s.o[:zeroTol])
    d[(d .< tol) .& (d .> -tol)] .= 0
    d
end

function _rline_options(out, s::RSeries, num)
    o = s.o
    line, bar, fill_, style = o[:graphLineColor], o[:graphBarColor], o[:graphBarFillColor], o[:graphLineStyle]
    if o[:chosen] !== nothing                    # colours that the series did not set itself
        (r, g, b), repeated = o[:chosen]
        c(x) = round(Int, 255 * x)
        colour = "{rgb,255:red,$(c(r));green,$(c(g));blue,$(c(b))}"
        if !("graphlinecolor" in o[:given])
            line = colour
            repeated > 0 && !("graphlinestyle" in o[:given]) && (style = repeated == 1 ? "dashed" : "dotted")          # too short a list
        end
        "graphbarcolor" in o[:given] || (bar = colour)
        "graphbarfillcolor" in o[:given] || (fill_ = colour * (repeated > 0 ? ",fill opacity=0.5" : ""))
    end
    if _rtruth(o[:graphBar])
        print(out, "[ybar,ybar legend,color=", bar, ",fill=", fill_, ",line width=", _rfmt("%f", o[:graphBarWidth]), "pt")
    else
        print(out, "[color=", line, ",", style, ",line width=", _rfmt("%f", o[:graphLineWidth]), "pt,line join=round")
        if !_rempty(o[:graphMarker])
            edge = _rempty(o[:graphMarkerEdgeColor]) ? line : o[:graphMarkerEdgeColor]
            face = _rempty(o[:graphMarkerFaceColor]) ? line : o[:graphMarkerFaceColor]
            print(out, ",mark=", o[:graphMarker], ",mark size=", _rfmt("%f", o[:graphMarkerSize]),
                  ",every mark/.append style={draw=", edge, ",fill=", face, "}")
        end
    end
    _rempty(o[:graphMiscTikzAddPlotOptions]) || print(out, ",", o[:graphMiscTikzAddPlotOptions])
    print(out, Sys.isapple() || Sys.iswindows() ? ",name path=$num]" : "]")
end

const _RMARKERS = ["x", "+", "-", "|", "o", "asterisk", "star", "10-pointed star", "oplus", "oplus*", "otimes", "otimes*", "square",
    "square*", "triangle", "triangle*", "diamond", "diamond*", "halfdiamond*", "halfsquare*", "halfsquare right*",
    "halfsquare left*", "Mercedes star", "Mercedes star flipped", "halfcircle", "halfcircle*", "pentagon", "pentagon star"]

"writeSeriesForGraph.m"
function _rwrite_graph(out, s::RSeries, xrange::MDates, num)
    p = "@report_series.writeSeriesForGraph"
    o = s.o
    _rempty(o[:graphVline]) && _rempty(o[:graphHline]) && _rcheck(o[:data] isa MDseries, "$p: must provide data as a dseries")
    for n in (:graphLineColor, :graphLineStyle, :graphMiscTikzAddPlotOptions)
        _rcheck(_rstr(o[n]), "$p: $n file must be a string")
    end
    _rcheck(_rlogical(o[:graphShowInLegend]), "$p: graphShowInLegend must be either true or false")
    _rcheck(_rnumber(o[:graphLineWidth]) && all(>(0), o[:graphLineWidth]), "$p: graphLineWidth must be a positive number")
    _rcheck(_rnumber(o[:graphBarWidth]) && all(>(0), o[:graphBarWidth]), "$p: graphbarWidth must be a positive number")
    for n in (:graphMarker, :graphMarkerEdgeColor, :graphMarkerFaceColor, :graphBarColor, :graphBarFillColor, :graphFanShadeColor)
        _rcheck(_rstr(o[n]) || _rempty(o[n]), "$p: $n must be a string")
    end
    _rcheck(_rnumber(o[:graphFanShadeOpacity]) && all(x -> 0 <= x <= 100, o[:graphFanShadeOpacity]),
            "$p: graphFanShadeOpacity must be a real in [0 100]")
    _rcheck(_rempty(o[:graphMarker]) || o[:graphMarker] in _RMARKERS, "$p: graphMarker must be one of $(join(_RMARKERS, ", "))")
    _rcheck(_rnumber(o[:graphMarkerSize]) && all(>(0), o[:graphMarkerSize]), "$p: graphMarkerSize must be a positive number")
    _rcheck(!_rempty(o[:graphLineStyle]) || !_rempty(o[:graphMarker]), "$p: you must provide at least one of graphLineStyle and graphMarker")
    _rcheck(_rlogical(o[:graphBar]), "$p: graphBar must be either true or false")
    vline = nothing
    if !_rempty(o[:graphVline])
        vline = _rdates(o[:graphVline])
        _rcheck(vline !== nothing && length(vline.time) == 1, "$p: graphVline must be a dates of size one")
    end
    hline = o[:graphHline]
    _rcheck(_rempty(hline) || (_rnumber(hline) && length(hline) == 1), "$p: graphHline must a single numeric value")
    if vline !== nothing
        print(out, "%Vertical Line\n\\begin{pgfonlayer}{axis lines}\n\\draw")
        _rline_options(out, s, num)
        v = lowercase(date2string(vline))
        x = findfirst(t -> lowercase(date2string(t, xrange.freq)) == v, xrange.time)
        xs = x === nothing ? "" : _rfmt("%d", Float64(x))
        print(out, "(axis cs:", xs, ",\\pgfkeysvalueof{/pgfplots/ymin}) -- (axis cs:", xs, ",\\pgfkeysvalueof{/pgfplots/ymax});\n",
              "\\end{pgfonlayer}\n")
    end
    if !_rempty(hline)
        print(out, "%Horizontal Line\n\\begin{pgfonlayer}{axis lines}\n\\addplot")
        _rline_options(out, s, num)
        h = _rfmt("%f", _rfirst(hline))
        print(out, "coordinates {(\\pgfkeysvalueof{/pgfplots/xmin},", h, ")(\\pgfkeysvalueof{/pgfplots/xmax},", h, ")};\n",
              "\\end{pgfonlayer}\n")
    end
    (vline !== nothing || !_rempty(hline)) && return
    data = o[:data]
    ds = _rsame_dates(xrange, _rseries_dates(data)) ? data : _ron_dates(data, xrange)
    y = vec(_rvalues(s, ds))
    print(out, "%series ", join(data.name), "\n\\addplot")
    _rline_options(out, s, num)
    print(out, "\ntable[row sep=crcr]{\nx y\\\\\n")
    for i in 1:nobs(ds)
        isnan(y[i]) || print(out, i, " ", _rfmt("%f", y[i]), "\\\\\n")
    end
    print(out, "};\n")
    if (Sys.isapple() || Sys.iswindows()) && !_rempty(o[:graphFanShadeColor])
        _rcheck(num > 1, "$p: you can only add graphFanShadeColor and graphFanShadeOpacity starting from the second series in the graph")
        print(out, "\\addplot[", o[:graphFanShadeColor], "!", _rfmt("%d", o[:graphFanShadeOpacity]), ", forget plot] fill between",
              "[of=", num, " and ", num - 1, "];\n")
    end
end

"printSeries.m"
function _rprint_row(out, s::RSeries, ds::MDseries, dd::MDates, precision)
    o = s.o
    p = 10.0^precision
    spec = "%.$(precision)f"
    for x in vec(_rvalues(s, _ron_dates(ds, dd)))
        print(out, "&")
        if _rtruth(o[:tableShowMarkers])
            if x < -_rfirst(o[:tableMarkerLimit])
                print(out, "\\color{", o[:tableNegColor], "}")
            elseif x > _rfirst(o[:tableMarkerLimit])
                print(out, "\\color{", o[:tablePosColor], "}")
            end
            print(out, "[")
        end
        v = _rround(x, p)
        print(out, isnan(v) ? o[:tableNaNSymb] : _rfmt(spec, v))
        _rtruth(o[:tableShowMarkers]) && print(out, "]")
    end
end

"writeSeriesForTable.m"
function _rwrite_table(out, s::RSeries, ranges, precision, ncols, rowcolor)
    p = "@report_series.writeSeriesForTable"
    o = s.o
    if _rempty(o[:tableSubSectionHeader])
        _rcheck(o[:data] isa MDseries, "$p: must provide data as a dseries")
        if !_rempty(o[:tableDataRhs])
            _rcheck(o[:tableDataRhs] isa MDseries, "$p: must provide tableDataRhs as a dseries")
            _rcheck(length(ranges) == 2, "$p: must provide second range with tableDataRhs")
        end
    end
    for n in (:tableShowMarkers, :tableAlignRight)
        _rcheck(_rlogical(o[n]), "$p: $n must be true or false")
    end
    for n in (:tableNegColor, :tablePosColor, :tableRowColor, :tableSubSectionHeader, :tableNaNSymb)
        _rcheck(_rstr(o[n]), "$p: $n must be a string")
    end
    _rcheck(_rnumber(o[:tableMarkerLimit]) && all(>=(0), o[:tableMarkerLimit]), "$p: tableMarkerLimit must be a positive number")
    _rcheck(_rint(o[:tableRowIndent]) && all(>=(0), o[:tableRowIndent]), "$p: tableRowIndent must be an integer >= 0")
    _rcheck(_rnumber(o[:zeroTol]), "$p: zeroTol must be a number")
    if !_rempty(o[:tablePrecision])
        _rcheck(_rint(o[:tablePrecision]) && all(>=(0), o[:tablePrecision]), "$p: tablePrecision must be a non-negative integer")
        precision = _rtoint(o[:tablePrecision])
    end
    print(out, "% Table Row (report_series)\n")
    color = o[:tableRowColor]
    if !isempty(color) && lowercase(color) != "white"
        print(out, "\\rowcolor{", color, "}")
    elseif !isempty(rowcolor)
        print(out, "\\rowcolor{", rowcolor, "}")
    else
        print(out, "\\rowcolor{", color, "}")
    end
    if !isempty(o[:tableSubSectionHeader])
        print(out, "\\textbf{", o[:tableSubSectionHeader], "}", " &"^(ncols - 1), "\\\\%\n")
        return
    end
    right = _rtruth(o[:tableAlignRight])
    right && print(out, "\\multicolumn{1}{r}{")
    indent = _rtoint(o[:tableRowIndent])
    print(out, indent == 0 ? "\\noindent" : "\\indent"^indent)
    for t in o[:data].tex
        print(out, " ", t)
    end
    right && print(out, "}")
    _rprint_row(out, s, o[:data], ranges[1], precision)
    _rempty(o[:tableDataRhs]) || _rprint_row(out, s, o[:tableDataRhs], ranges[2], precision)
    print(out, "\\\\%\n")
end

"The series of the `data` / `seriesToUse` options of a graph or a table."
function _rseries_from(data, use, who)
    _rempty(data) && return RSeries[]
    _rcheck(data isa MDseries, "$who: data must be a dseries")
    names = data.name
    if !_rempty(use)
        names = _rcellstr(use)
        _rcheck(names !== nothing, "$who: seriesToUse must be a cell array of string(s)")
    end
    RSeries[RSeries(Any["data", ds_extract(data, String[n])], ()) for n in names]
end

"getMaxRange.m: from the first date of any series to the last."
function _rmax_range(series)
    lo = hi = 0.0
    freq = -1
    for s in series
        d = s.o[:data]
        (d isa MDseries && nobs(d) > 0) || continue
        f, a = d.dates.freq, d.dates.time[1]
        b = a + nobs(d) - 1
        if freq < 0
            lo, hi, freq = a, b, f
        else
            _rcheck(f == freq, "dates:min:ArgCheck: All dates must have the same frequency!")
            lo, hi = min(lo, a), max(hi, b)
        end
    end
    _rcheck(freq >= 0, "dates:colon:ArgCheck: In an expression like A:B, A and B must be one element dates objects.")
    MDates(freq, collect(lo:hi))
end

"dseries/save.m in the csv format (an existing file is first copied to .old.csv)."
function _rwrite_csv(parts::Vector{MDseries}, base, ctx::RContext)
    ds = length(parts) == 1 ? parts[1] : ds_horzcat(parts)
    name = base * ".csv"
    isfile(_rpath(ctx.files, name)) && _rwrite(ctx.files, base * ".old.csv", read(_rpath(ctx.files, name)))
    out = IOBuffer()
    println(out, join("," * n for n in ds.name))
    for i in 1:nobs(ds)
        print(out, date2string(ds.dates.time[i], ds.dates.freq))
        for j in 1:vobs(ds)
            print(out, ", ", _rfmt("%15.8g", ds.data[i, j]))
        end
        println(out)
    end
    _rwrite(ctx.files, name, take!(out))
end
# The file of writeCSV: <directory>/<folder>/<name>.csv, as the manual says; Dynare saves strrep(<name option>, '.tex', '') in the current folder,
# dynare_series when no name was given
function _rcsv_base(ctx::RContext, folder, chosen, default)
    theirs = isempty(chosen) ? "dynare_series" : replace(chosen, ".tex" => "")
    fixed = "$(ctx.directory)/$folder/$(replace(isempty(chosen) ? default : chosen, ".tex" => ""))"
    normpath(theirs) == normpath(fixed) || !dynare_bug("report-writecsv-file-name", ctx.replicate) ? fixed : theirs
end

# ---------------------------------------------------------------- graphs
const _RFONTS = ["tiny", "scriptsize", "footnotesize", "small", "normalsize", "large", "Large", "LARGE", "huge", "Huge"]
const _RLEGEND = ["south west", "south east", "north west", "north east", "outer north east"]
const _RGRAPH = (:title => "", :titleFormat => "", :titleFontSize => "normalsize", :ylabel => "", :xlabel => "", :axisShape => "box",
    :graphDirName => "tmpRepDir", :graphName => "", :data => "", :seriesToUse => "", :xrange => "", :xAxisTight => true,
    :yrange => "", :yAxisTight => false, :shade => "", :shadeColor => "green", :shadeOpacity => 20.0, :showGrid => true,
    :showLegend => false, :legendAt => zeros(0, 0), :showLegendBox => false, :legendLocation => "south east",
    :legendOrientation => "horizontal", :legendFontSize => "tiny", :showZeroline => false, :zeroLineColor => "black",
    :xTicks => zeros(0, 0), :xTickLabels => zeros(0, 0), :xTickLabelRotation => 0.0, :xTickLabelAnchor => "east",
    :yTickLabelScaled => true, :yTickLabelPrecision => 0.0, :yTickLabelFixed => true, :yTickLabelZeroFill => true,
    :tickFontSize => "normalsize", :width => 6.0, :height => 4.5, :miscTikzPictureOptions => "", :miscTikzAxisOptions => "",
    :writeCSV => false)

struct RGraph
    o::Dict{Symbol,Any}
    title::Vector{String}
    series::Vector{RSeries}
    no_options::Bool
end
function RGraph(pairs, kw)
    o = _ropts(_RGRAPH, pairs, kw, n -> "@report_graph.report_graph: $n is not a recognized option.",
               "@report_graph.report_graph: options must be supplied in name/value pairs.")
    p = "@report_graph.report_graph"
    title = _rcellstr(o[:title])
    _rcheck(title !== nothing, "$p: title must be a cell array of string(s)")
    for (n, what) in ((:titleFormat, "titleFormat file"), (:xlabel, "xlabel file"), (:ylabel, "ylabel file"),
                      (:miscTikzPictureOptions, "miscTikzPictureOptions file"), (:miscTikzAxisOptions, "miscTikzAxisOptions file"),
                      (:graphName, "graphName"), (:graphDirName, "graphDirName"), (:xTickLabelAnchor, "xTickLabelAnchor"),
                      (:shadeColor, "shadeColor"), (:zeroLineColor, "zeroLineColor"))
        _rcheck(_rstr(o[n]), "$p: $what must be a string")
    end
    for n in (:showGrid, :xAxisTight, :yAxisTight, :showLegend, :showLegendBox, :showZeroline, :yTickLabelFixed,
              :yTickLabelZeroFill, :yTickLabelScaled, :writeCSV)
        _rcheck(_rlogical(o[n]), "$p: $n must be either true or false")
    end
    _rcheck(_rempty(o[:legendAt]) || (_rnumber(o[:legendAt]) && length(o[:legendAt]) == 2), "$p: legendAt must be a double array of size two")
    _rcheck(_rnumber(o[:shadeOpacity]) && length(o[:shadeOpacity]) == 1 && 0 <= _rfirst(o[:shadeOpacity]) <= 100,
            "$p: o.shadeOpacity must be a real in [0 100]")
    for n in (:width, :height, :xTickLabelRotation)
        _rcheck(_rnumber(o[n]), "$p: o.$n must be a real number")
    end
    _rcheck(_rint(o[:yTickLabelPrecision]), "$p: o.yTickLabelPrecision must be an integer")
    _rcheck(o[:axisShape] in ("box", "L"), "$p: axisShape must be one of 'box' or 'L'")
    _rcheck(o[:legendLocation] in _RLEGEND, "$p: legendLocation must be one of $(join(_RLEGEND, ", "))")
    for n in (:legendFontSize, :titleFontSize, :tickFontSize)
        _rcheck(o[n] in _RFONTS, "$p: $n must be one of $(join(_RFONTS, ", "))")
    end
    _rcheck(o[:legendOrientation] in ("vertical", "horizontal"), "$p: legendOrientation must be one of vertical, horizontal")
    for n in (:shade, :xrange)
        if !_rempty(o[n])
            d = _rdates(o[n])
            _rcheck(d !== nothing && length(d.time) >= 2, "$p: $n is specified as a dates range, e.g. 'dates('1999q1'):dates('1999q3')'.")
            o[n] = d
        end
    end
    yr = o[:yrange]
    _rcheck(_rempty(yr) || (_rnumber(yr) && length(yr) == 2 && _rvector(yr)[1] < _rvector(yr)[2]),
            "$p: yrange is specified an array with two float entries, the lower bound and upper bound.")
    _rcheck(_rempty(o[:xTicks]) || _rnumber(o[:xTicks]), "$p: xTicks must be a numerical array")
    labels = o[:xTickLabels]
    if labels isa AbstractString && !isempty(labels)
        _rcheck(uppercase(labels) == "ALL", "$p: xTickLabels must be a cell array of strings or equivalent to the string 'ALL'")
        o[:xTickLabels] = "ALL"
    elseif !_rempty(labels)
        l = _rcellstr(labels)
        _rcheck(l !== nothing, "$p: xTickLabels must be a cell array of strings or equivalent to the string 'ALL'")
        o[:xTickLabels] = l
        _rcheck(!_rempty(o[:xTicks]), "$p: if you set xTickLabels and it's not equal to 'ALL', you must set xTicks")
    else
        o[:xTickLabels] = String[]
    end
    _rempty(o[:xTicks]) || _rcheck(!_rempty(o[:xTickLabels]), "$p: if you set xTicks, you must set xTickLabels")
    series = _rseries_from(o[:data], o[:seriesToUse], p)
    o[:data] = o[:seriesToUse] = ""
    # report_graph.m returns early without arguments, leaving title a char array that writeGraphFile.m indexes with {}
    RGraph(o, title, series, isempty(pairs) && isempty(kw))
end

"writeGraphFile.m: the name of the file written, or nothing."
function _rwrite_file(g::RGraph, pg, sec, row, col, ctx::RContext)
    if isempty(g.series)
        @warn "@report_graph.writeGraphFile: no series to plot, returning"
        return nothing
    end
    dir = g.o[:graphDirName]
    mkpath(_rpath(ctx.files, "$(ctx.directory)/$dir"))
    default = "graph_pg$(pg)_sec$(sec)_row$(row)_col$(col).tex"
    name = "$dir/$(isempty(g.o[:graphName]) ? default : g.o[:graphName])"
    out = IOBuffer()
    try
        _rgraph_body(out, g, ctx, default)
    finally
        _rwrite(ctx.files, "$(ctx.directory)/$name", take!(out))
    end
    name
end

function _rgraph_body(out, g::RGraph, ctx::RContext, default)
    o = g.o
    mac_or_win = Sys.isapple() || Sys.iswindows()
    w(s...) = print(out, s...)
    w("% Graph Object written ", _tex_datestr(), "\n", "\\begin{tikzpicture}[baseline")
    isempty(o[:miscTikzPictureOptions]) || w(",", o[:miscTikzPictureOptions])
    w("]")
    dd = (_rempty(o[:xrange]) ? _rmax_range(g.series) : o[:xrange])::MDates
    w(mac_or_win ? "\\begin{axis}[%\nset layers,\n" : "\\begin{axis}[%\n")
    sd = String[date2string(t, dd.freq) for t in dd.time]
    ndat = length(dd.time)
    where_(d) = findfirst(x -> lowercase(x) == lowercase(d), sd)
    shade = _rempty(o[:shade]) ? nothing :
            (date2string(o[:shade].time[1], o[:shade].freq), date2string(o[:shade].time[end], o[:shade].freq))
    local x, labels
    if _rempty(o[:xTickLabels])
        if shade !== nothing
            x1, x2 = where_(shade[1]), where_(shade[2])
            xx = x1 == 1 ? [1, x2, ndat] : x2 == ndat ? [1, x1, ndat] : [1, x1, x2, ndat]
            x = Float64[i for i in xx if i !== nothing]
        else
            x = Float64[1, ndat]
        end
        labels = String[sd[Int(i)] for i in x]
        w("xminorticks=true,\nyminorticks=true,\n")
    elseif o[:xTickLabels] isa Vector
        w("minor xtick,\n")
        x, labels = _rvector(o[:xTicks]), o[:xTickLabels]
    else
        x, labels = collect(Float64, 1:ndat), sd
    end
    _rcheck(length(labels) >= length(x), "@report_graph.writeGraphFile: xTickLabels has fewer entries than xTicks")
    w("xticklabels={")
    for i in eachindex(x)
        w(lowercase(labels[i]), ",")
    end
    w("},\nxtick={", join((_rfmt("%d", v) for v in x), ","), "},\ny tick label style={\n/pgf/number format/.cd,\n")
    _rtruth(o[:yTickLabelFixed]) && w("fixed,\n")
    _rtruth(o[:yTickLabelZeroFill]) && w("zerofill,\n")
    w("precision=", _rfmt("%d", o[:yTickLabelPrecision]), ",\n/tikz/.cd\n},\n")
    rot = _rfirst(o[:xTickLabelRotation])
    w("x tick label style={rotate=", _rfmt("%f", rot))
    rot != 0 && w(",anchor=", o[:xTickLabelAnchor])
    w("},\nwidth=", _rfmt("%f", o[:width]), "in,\nheight=", _rfmt("%f", o[:height]), "in,\nscale only axis,\nunbounded coords=jump,\n")
    g.no_options && dynare_bug("report-graph-without-options", ctx.replicate) && merr("'{' undefined for arguments of type 'char' (Dynare 7.2 cannot write a graph that was added without any " *
                         "option; give one, e.g. addGraph('showGrid', true))")
    w(lowercase(o[:axisShape]) == "box" ? "axis lines=box,\n" : "axis x line=bottom,\naxis y line=left,\n")
    title = isempty(g.title) ? "" : g.title[1]
    if !isempty(title)
        w("title style={align=center")
        isempty(o[:titleFormat]) || w(",font=", o[:titleFormat])
        w("},\ntitle=", join(g.title, "\\\\"), ",\n")
    end
    w("enlarge x limits=", _rtruth(o[:xAxisTight]) ? "false" : "true", ",\n")
    if _rempty(o[:yrange])
        any(s -> !_riszero(s), g.series) || w("ymin=-1,\nymax=1,\n")
        w("enlarge y limits=", _rtruth(o[:yAxisTight]) ? "false" : "true", ",\n")
    else
        lo, hi = _rvector(o[:yrange])
        w("ymin=", _rfmt("%f", lo), ",\nymax=", _rfmt("%f", hi), ",\n")
    end
    w("xmin = 1,\nxmax = ", ndat, ",\n")
    if _rtruth(o[:showLegend])
        w("legend style={")
        _rtruth(o[:showLegendBox]) || w("draw=none,")
        w("font=\\", o[:legendFontSize], ",")
        o[:legendOrientation] == "horizontal" && w("legend columns=-1,")
        if _rempty(o[:legendAt])
            w("},\nlegend pos=", o[:legendLocation], ",\n")
        else
            a, b = _rvector(o[:legendAt])
            w("at={(", _rfmt("%f", a), ",", _rfmt("%f", b), ")}},\n")
        end
    end
    w("tick label style={font=\\", o[:tickFontSize], "},\n")
    _rtruth(o[:showGrid]) && w("xmajorgrids=true,\nymajorgrids=true,\n")
    isempty(o[:xlabel]) || w("xlabel=", o[:xlabel], ",\n")
    isempty(o[:ylabel]) || w("ylabel=", o[:ylabel], ",\n")
    _rtruth(o[:yTickLabelScaled]) || w("scaled y ticks = false,\n")
    w(o[:miscTikzAxisOptions], "]\n")
    isempty(title) || w("\\pgfplotsset{every axis title/.append style={}}=[font=\\", o[:titleFontSize], "]\n")
    if shade !== nothing
        w("%shading\n")
        x1, x2 = where_(shade[1]), where_(shade[2])
        _rcheck(x1 !== nothing && x2 !== nothing,
                "@report_graph.writeGraphFile: either $(shade[1]) or $(shade[2]) is not in the date range of data selected.")
        a, b = "cs:" * _rfmt("%f", Float64(x1)), "cs:" * _rfmt("%f", Float64(x2))
        if x1 == 1
            a = "cs:\\pgfkeysvalueof{/pgfplots/xmin}"
        elseif x2 == ndat
            b = "cs:\\pgfkeysvalueof{/pgfplots/xmax}"
        end
        w("\\begin{pgfonlayer}{axis background}\n\\fill[", o[:shadeColor], "!", _rfmt("%f", o[:shadeOpacity]), "]\n(axis ", a,
          ",\\pgfkeysvalueof{/pgfplots/ymin})\nrectangle (axis ", b, ",\\pgfkeysvalueof{/pgfplots/ymax});\n\\end{pgfonlayer}\n")
    end
    _rtruth(o[:showZeroline]) && w("%zeroline\n\\addplot[", o[:zeroLineColor], ",line width=.5,forget plot] coordinates {(1,0)(", ndat,
                                   ",0)};\n")
    mac_or_win || _rfan(out, g, dd, ctx.replicate)
    csv = MDseries[]
    for (i, s) in enumerate(g.series)
        _rwrite_graph(out, s, dd, i)
        if _rtruth(o[:writeCSV])
            _rcheck(_rhasdata(s), "@report_graph.writeGraphFile: writeCSV needs data in every series")
            d = copy_ds(_ron_dates(s.o[:data], dd))
            so = s.o
            d.name = [join((join(so[:data].name), so[:graphLegendName], so[:graphLineColor], so[:graphLineStyle],
                            _num2str(so[:graphLineWidth]), so[:graphMarker], so[:graphMarkerEdgeColor], so[:graphMarkerFaceColor],
                            _num2str(so[:graphMarkerSize])), "_")]
            push!(csv, d)
        end
        if _rtruth(o[:showLegend])
            le = _rlegend(s)
            isempty(le) || w("\\addlegendentry{", le, "}\n")
        end
    end
    _rtruth(o[:writeCSV]) && _rwrite_csv(csv, _rcsv_base(ctx, o[:graphDirName], o[:graphName], default), ctx)
    w("\\end{axis}\n\\end{tikzpicture}%")
end

"The fan chart areas (the branch of writeGraphFile.m for Linux, where pgfplots' fillbetween is not used)."
function _rfan(out, g::RGraph, dd::MDates, replicate::Bool)
    all(s -> _rempty(s.o[:graphFanShadeColor]), g.series) && return
    ne = length(g.series)
    parts = MDseries[]
    for (i, s) in enumerate(g.series)
        _rcheck(_rhasdata(s) && vobs(s.o[:data]) == 1, "@report_graph.writeGraphFile: a fan chart needs data in every series")
        # tmp = o.series{i}.data; tmp = tmp.set_names(int2str(i)): dseries are handles and set_names renames in place, so the
        # series keeps that name, in the graph file's comment and in the caller's variable; here a copy is renamed
        d = s.o[:data]
        d.name == [string(i)] || dynare_bug("report-fan-chart-renames-series", replicate) || (d = copy_ds(d))
        d.name = [string(i)]
        push!(parts, d)
    end
    data = length(parts) == 1 ? parts[1] : ds_horzcat(parts)
    ds = _rempty(dd) || _rsame_dates(dd, _rseries_dates(data)) ? data : _ron_dates(data, dd)
    split = nothing
    for i in 2:ne
        k = findfirst(t -> ds.data[t, i] - ds.data[t, i-1] != 0, 1:nobs(ds))
        _rcheck(k !== nothing, "Problem creating fan area for data provided. Please check your data.")
        split = k
    end
    _rcheck(split !== nothing, "Problem creating fan area for data provided. Please check your data.")
    _rcheck(split > 1, "index (0): out of bound; value 0 out of bound (a fan chart needs a common history: the series must not " *
                       "differ in the first period)")
    for i in 2:ne
        s = g.series[i]
        print(out, "\\addplot[fill=", s.o[:graphFanShadeColor], "!", _rfmt("%d", s.o[:graphFanShadeOpacity]),
              ", draw=none, forget plot] coordinates {")
        for j in split-1:nobs(ds)
            j >= 1 && print(out, "(", j, ", ", _rfmt("%f", ds.data[j, i-1]), ") ")
        end
        for j in nobs(ds):-1:split-1
            j >= 1 && print(out, "(", j, ", ", _rfmt("%f", ds.data[j, i]), ") ")
        end
        print(out, "} \\closedcycle;\n")
    end
end

# ---------------------------------------------------------------- tables
"The data of addData as a matrix: a numeric matrix, a cell array, or (from Julia) a vector of rows."
_rrows(d::Cell) = reshape(d.items, d.shape)
_rrows(d::AbstractMatrix) = d
_rrows(d::AbstractString) = reshape(Any[d], 1, 1)
_rrows(d) = fill(d, 1, 1)

const _RDATA = (:data => "", :column_names => "", :tableAlignRight => false, :tableRowColor => "white", :tableRowIndent => 0.0,
    :tableNaNSymb => "NaN", :tablePrecision => "", :zeroTol => 1e-6)

struct RData
    o::Dict{Symbol,Any}
end
function RData(pairs, kw)
    o = _ropts(_RDATA, pairs, kw, n -> "@report_data.report_data: $n is not a recognized option.",
               "@report_data.report_data: options must be supplied in name/value pairs.")
    _rcheck(!_rempty(o[:data]), "@report_data.writeDataForTable: must provide data")
    RData(o)
end

function _rwrite_data(out, d::RData, precision)
    p = "@report_data.writeDataForTable"
    o = d.o
    _rcheck(_rlogical(o[:tableAlignRight]), "$p: tableAlignRight must be true or false")
    _rcheck(_rstr(o[:tableRowColor]), "$p: tableRowColor must be a string")
    _rcheck(_rstr(o[:tableNaNSymb]), "$p: tableNaNSymb must be a string")
    _rcheck(_rint(o[:tableRowIndent]) && all(>=(0), o[:tableRowIndent]), "$p: tableRowIndent must be an integer >= 0")
    if !_rempty(o[:tablePrecision])
        _rcheck(_rint(o[:tablePrecision]) && all(>=(0), o[:tablePrecision]), "$p: tablePrecision must be a non-negative integer")
        precision = _rtoint(o[:tablePrecision])
    end
    rounding = 10.0^precision
    spec = "%.$(precision)f"
    print(out, "% Table Data (report_data)\n")
    rows = _rrows(o[:data])
    ncols = size(rows, 2)
    indent = _rtoint(o[:tableRowIndent])
    right = _rtruth(o[:tableAlignRight])
    tol = _rfirst(o[:zeroTol])
    for i in axes(rows, 1)
        print(out, "\\rowcolor{", o[:tableRowColor], "}")
        right && print(out, "\\multicolumn{1}{r}{")
        print(out, indent == 0 ? "\\noindent " : "\\indent "^indent)
        right && print(out, "}")
        for j in 1:ncols
            val = rows[i, j]
            if val isa AbstractString
                print(out, replace(val, "_" => "\\_"))
            else
                _rcheck((val isa Real || val isa AbstractMatrix{<:Real}) && length(val) == 1,
                        "$p: each entry of data must be one number or one string")
                x = _rfirst(val)
                if isnan(x)
                    print(out, o[:tableNaNSymb])
                else
                    -tol < x < tol && (x = 0.0)
                    print(out, _rfmt(spec, _rround(x, rounding)))
                end
            end
            print(out, j != ncols ? " & " : "\\\\%\n")
        end
    end
end

const _RTABLE = (:tableDirName => "tmpRepDir", :tableName => "", :title => "", :titleFormat => "\\large", :showHlines => false,
    :showVlines => false, :vlineAfter => "", :vlineAfterEndOfPeriod => false, :data => "", :seriesToUse => "", :range => zeros(0, 0),
    :precision => 1.0, :writeCSV => false, :highlightRows => Cell(Any[""], (1, 1)))

mutable struct RTable
    o::Dict{Symbol,Any}
    title::Vector{String}
    titleFormat::Vector{String}
    range::Vector{MDates}
    vlineAfter::Vector{MDates}
    highlight::Vector{String}
    series::Vector{RSeries}
    data::Union{Nothing,RData}
end
function RTable(pairs, kw)
    o = _ropts(_RTABLE, pairs, kw, n -> "$n is not a recognized option to the Report_Table constructor.",
               "Options to Report_Table constructor must be supplied in name/value pairs.")
    p = "@report_table.report_table"
    range = MDates[]
    r = o[:range]
    if !_rempty(r)
        parts = Any[_rdates(x) for x in (r isa Cell ? r.items : Any[r])]
        _rcheck(all(x -> x !== nothing && length(x.time) >= 2, parts),
                "$p: range is specified as a dates range, e.g. 'dates('1999q1'):dates('1999q3')'.")
        range = MDates[x for x in parts]
    end
    vl = MDates[]
    v = o[:vlineAfter]
    if !_rempty(v)
        parts = Any[_rdates(x) for x in (v isa Cell ? v.items : Any[v])]
        _rcheck(all(x -> x !== nothing && length(x.time) == 1, parts), "$p: vlineAfter must be a dates")
        vl = MDates[x for x in parts]
    end
    title, tf = _rcellstr(o[:title]), _rcellstr(o[:titleFormat])
    _rcheck(title !== nothing, "$p: title must be a cell array of string(s)")
    _rcheck(tf !== nothing, "$p: titleFormat must be a cell array of string(s)")
    length(title) != length(tf) && (tf = fill("\\large", length(title)))
    for n in (:tableDirName, :tableName)
        _rcheck(_rstr(o[n]), "$p: $n must be a string")
    end
    for n in (:showHlines, :showVlines, :vlineAfterEndOfPeriod, :writeCSV)
        _rcheck(_rlogical(o[n]), "$p: $n must be true or false")
    end
    _rcheck(_rint(o[:precision]), "$p: precision must be an integer")
    rows = _rcellstr(o[:highlightRows])
    _rcheck(rows !== nothing && !_rstr(o[:highlightRows]), "$p: highlightRows must be a cell array of strings")
    isempty(rows) && (rows = [""])
    _rtruth(o[:showVlines]) && (vl = MDates[])
    series = _rseries_from(o[:data], o[:seriesToUse], p)
    o[:data] = o[:seriesToUse] = ""
    RTable(o, title, tf, range, vl, rows, series, nothing)
end

"writeTableFile.m: the name of the file written, or nothing."
function _rwrite_file(t::RTable, pg, sec, row, col, ctx::RContext)
    if isempty(t.series) && t.data === nothing
        @warn "@report_table.write: no series to plot, returning"
        return nothing
    end
    dir = t.o[:tableDirName]
    mkpath(_rpath(ctx.files, "$(ctx.directory)/$dir"))
    default = "table_pg$(pg)_sec$(sec)_row$(row)_col$(col).tex"
    name = "$dir/$(isempty(t.o[:tableName]) ? default : t.o[:tableName])"
    out = IOBuffer()
    print(out, "% Report_Table Object written ", _tex_datestr(), "\n", "\\begin{tabular}[t]{l}\n",
          "\\setlength{\\parindent}{6pt}\n", "\\setlength{\\tabcolsep}{4pt}\n")
    try
        t.data === nothing ? _rseries_table(out, t, ctx, default) : _rdata_table(out, t, t.data, ctx)
        print(out, "\\bottomrule\n", "\\end{tabular}\n", "\\end{tabular}\n", "\\setlength{\\parindent}{0pt}\n \\par \\medskip\n\n",
              "% End Report_Table Object\n")
    finally
        _rwrite(ctx.files, "$(ctx.directory)/$name", take!(out))
    end
    name
end

function _rtitles(out, t::RTable, ncols)
    for (i, s) in enumerate(t.title)
        isempty(s) || print(out, "\\multicolumn{", ncols, "}{c}{", t.titleFormat[i], " ", s, "}\\\\\n")
    end
end

function _rdata_table(out, t::RTable, d::RData, ctx::RContext)
    ne = size(_rrows(d.o[:data]), 2)
    vlines = _rtruth(t.o[:showVlines])
    print(out, "\\begin{tabular}{")
    vlines && print(out, "|")
    names = String[]
    if !_rempty(d.o[:column_names])
        nm = _rcellstr(d.o[:column_names])
        _rcheck(nm !== nothing, "@report_data: column_names must be a cell array of strings")
        _rcheck(ne == length(nm), "@report_table.writeTableFile: when writing a data table and passing the `column_names` option, " *
                                  "it must have the same number of elements as the number of columns in the data")
        names = nm
    end
    for i in 1:ne
        print(out, !isempty(names) && !isempty(names[i]) ? "r" : "l")
        vlines && print(out, "|")
    end
    print(out, "}")
    if any(!isempty, t.title) && !dynare_bug("report-data-table-title-dropped", ctx.replicate)            # writeTableFile.m prints that of a table of series only
        print(out, "%\n")
        _rtitles(out, t, ne)
        print(out, "\\toprule%\n")
    end
    isempty(names) || print(out, "%\n", "\\hline%\n", "%\n")
    for i in 1:ne
        isempty(names) || print(out, names[i])
        i != ne && print(out, " & ")
    end
    print(out, "\\\\[-2pt]%\n", "\\hline%\n")
    _rwrite_data(out, d, _rtoint(t.o[:precision]))
end

function _rseries_table(out, t::RTable, ctx::RContext, default)
    o = t.o
    vlines, endper = _rtruth(o[:showVlines]), _rtruth(o[:vlineAfterEndOfPeriod])
    print(out, "\\begin{tabular}{@{}l")
    isempty(t.range) && (t.range = [_rmax_range(t.series)])
    dates = t.range[1]
    freq, times = dates.freq, dates.time
    ndates = length(times)
    function after(d)
        for v in t.vlineAfter
            _rsamefreq(v.freq, freq)
        end
        count(v -> v.time[1] == d, t.vlineAfter)
    end
    year = Float64[_ryear(d, freq) for d in times]
    sub = Float64[freq != 1 ? _rsubperiod(d, freq) : 1.0 for d in times]
    for i in 1:ndates
        print(out, "r")
        if vlines
            print(out, "|")
        elseif endper && sub[i] == freq
            print(out, "|")
        elseif !isempty(t.vlineAfter)
            print(out, "|"^after(times[i]))
        end
    end
    years = sort!(unique(year))
    rhs = String[]
    if length(t.range) > 1
        r2 = t.range[2]
        rhs = String[date2string(d, r2.freq) for d in r2.time]
        r2.freq == 1 && (rhs = String[replace(s, "Y" => "") for s in rhs])
    end
    for _ in rhs
        print(out, "r")
        vlines && print(out, "|")
    end
    ncols = ndates + 1 + length(rhs)
    print(out, "@{}}%\n")
    _rtitles(out, t, ncols)
    print(out, "\\toprule%\n")
    if freq == 1
        for y in years
            print(out, " & ", Int(y))
        end
        for s in rhs
            print(out, " & ", s)
        end
    else
        groups = [copy(sub)]
        for i in 2:length(years)
            prev = groups[i-1]
            cut = findfirst(==(freq), prev)
            _rcheck(cut !== nothing, "@report_table.writeTableFile: a year of the range does not end with its last period")
            push!(groups, prev[cut+1:end])
            groups[i-1] = prev[1:cut]
        end
        for (y, g) in zip(years, groups)
            print(out, " & \\multicolumn{", length(g), "}{c}{", Int(y), "}")
        end
        for s in rhs
            print(out, " & ", s)
        end
        print(out, "\\\\\n")
        sep = freq == 4 ? "Q" : freq == 12 ? "M" : freq == 52 ? "W" : merr("@report_table.writeTableFile: Invalid frequency.")
        for (y, g) in zip(years, groups), (j, per) in enumerate(g)
            print(out, " & \\multicolumn{1}{c")
            if vlines
                print(out, "|")
            elseif endper && j == length(g)
                print(out, "|")
            elseif !isempty(t.vlineAfter)
                for v in t.vlineAfter
                    _ryear(v.time[1], v.freq) == y && _rsubperiod(v.time[1], v.freq) == per && print(out, "|")
                end
            end
            print(out, "}{", sep, Int(per), "}")
        end
    end
    print(out, "\\\\[-2pt]%\n", "\\hline%\n", "%\n")
    csv = MDseries[]
    nh = length(t.highlight)
    for (i, s) in enumerate(t.series)
        _rwrite_table(out, s, t.range, _rtoint(o[:precision]), ncols, t.highlight[(i % nh)+1])
        if _rtruth(o[:writeCSV]) && isempty(s.o[:tableSubSectionHeader])
            d = copy_ds(_ron_dates(s.o[:data], dates))
            d.name = ["$(i)_$(join(s.o[:data].name))"]
            push!(csv, d)
        end
        _rtruth(o[:showHlines]) && print(out, "\\hline\n")
    end
    if _rtruth(o[:writeCSV])
        _rcheck(!isempty(csv), "@report_table.writeTableFile: writeCSV needs at least one series with data")
        _rwrite_csv(csv, _rcsv_base(ctx, o[:tableDirName], o[:tableName], default), ctx)
    end
end

# ---------------------------------------------------------------- paragraphs, vertical space, sections, pages
const _RPARAGRAPH = (:balancedCols => true, :cols => 1.0, :heading => "", :indent => true, :text => "")
struct RParagraph
    o::Dict{Symbol,Any}
end
function RParagraph(pairs, kw)
    o = _ropts(_RPARAGRAPH, pairs, kw, n -> "@paragraph.paragraph: $n is not a recognized option.",
               "@paragraph.paragraph: options must be supplied in name/value pairs.")
    p = "@paragraph.paragraph"
    _rcheck(_rlogical(o[:indent]), "$p: indent must be either true or false")
    _rcheck(_rlogical(o[:balancedCols]), "$p: balancedCols must be either true or false")
    _rcheck(_rint(o[:cols]), "$p: cols must be an integer")
    _rcheck(_rstr(o[:text]), "$p: text must be a string")
    _rcheck(_rstr(o[:heading]), "$p: heading must be a string")
    RParagraph(o)
end
function _rwrite_paragraph(out, e::RParagraph)
    o = e.o
    cols = _rtoint(o[:cols])
    print(out, "% Paragraph Object written ", _tex_datestr(), "\n", "\\multicolumn{1}{p{\\linewidth}}{%\n")
    bc = _rtruth(o[:balancedCols]) ? "*" : ""
    cols != 1 && print(out, "\\begin{multicols", bc, "}{", cols, "}%\n")
    isempty(o[:heading]) || print(out, cols != 1 ? "[$(o[:heading])\n]\n" : "$(o[:heading])\\newline \\newline\n")
    _rtruth(o[:indent]) && print(out, "\\hspace{4ex}")
    print(out, o[:text])
    cols != 1 && print(out, "\\end{multicols", bc, "}\n")
    print(out, "}\n% End Paragraph Object\n\n")
end

const _RVSPACE = (:hline => 0.0, :number => 1.0)
struct RVspace
    o::Dict{Symbol,Any}
end
function RVspace(pairs, kw)
    o = _ropts(_RVSPACE, pairs, kw, n -> "@vspace.vspace: $n is not a recognized option.",
               "@vspace.vspace: options must be supplied in name/value pairs.")
    _rcheck(_rint(o[:number]), "@vspace.vspace: number must be an integer")
    _rcheck(_rint(o[:hline]), "@vspace.vspace: hline must be an integer")
    RVspace(o)
end
function _rwrite_vspace(out, e::RVspace)
    print(out, " \\par \\medskip "^max(_rtoint(e.o[:number]), 0))
    h = _rtoint(e.o[:hline])
    h > 0 && print(out, "\\\\\n", "\\noindent\\makebox[\\linewidth]{\\rule{\\linewidth}{0.4pt}}\\\\"^h)
end

const _RSECTION = (:cols => 1.0, :height => "")
struct RSection
    o::Dict{Symbol,Any}
    elements::Vector{Any}
    # an inner constructor: an outer one of two arguments would overwrite the default constructor
    function RSection(pairs::Vector{Any}, kw)
        o = _ropts(_RSECTION, pairs, kw, n -> "@section.section: $n is not a recognized option.",
                   "@section.section: options must be supplied in name/value pairs.")
        _rcheck(_rint(o[:cols]), "@section.section: cols must be an integer")
        _rcheck(_rempty(o[:height]) || _rstr(o[:height]), "@section.section: cols must be a string")
        new(o, Any[])
    end
end
_rno_paragraph(s::RSection) = isempty(s.elements) ||
    _rcheck(!(s.elements[1] isa RParagraph), "@section.addSeries: A section that contains a paragraph cannot contain a graph or a table")
_radd!(s::RSection, ::Val{:addGraph}, a, kw) = (_rno_paragraph(s); push!(s.elements, RGraph(a, kw)))
_radd!(s::RSection, ::Val{:addTable}, a, kw) = (_rno_paragraph(s); push!(s.elements, RTable(a, kw)))
_radd!(s::RSection, ::Val{:addVspace}, a, kw) = (_rno_paragraph(s); push!(s.elements, RVspace(a, kw)))
function _radd!(s::RSection, ::Val{:addParagraph}, a, kw)
    _rcheck(_rfirst(s.o[:cols]) == 1, "@addParagraph: you can only add a paragraph to a Section that contains one column")
    _rcheck(all(e -> e isa RParagraph, s.elements), "@addParagraph: you can only add a paragraph to a Section that contains only paragraphs")
    push!(s.elements, RParagraph(a, kw))
end
function _radd!(s::RSection, ::Val{:addSeries}, a, kw)
    _rcheck(!isempty(s.elements), "@section.addSeries: Before adding a series, you must add either a graph or a table")
    _rcheck(!(s.elements[1] isa RParagraph), "@section.addSeries: A section that contains a paragraph cannot contain a graph or a table")
    e = s.elements[end]
    _rcheck(e isa RGraph || e isa RTable, "@report.addSeries: you can only add a series to a report_table or report_graph object")
    push!(e.series, RSeries(a, kw))
end
function _radd!(s::RSection, ::Val{:addData}, a, kw)
    t = isempty(s.elements) ? nothing : s.elements[end]
    _rcheck(t isa RTable, "@section.addData: you can only add data to a report_table object")
    _rcheck(t.data === nothing, "@report_table.addData: You can only use addData once per table")
    t.data = RData(a, kw)
end

function _rwrite_section(out, s::RSection, pg, sec, ctx::RContext)
    print(out, "% Section Object written ", _tex_datestr(), "\n")
    if isempty(s.elements)
        @warn "reporting:section.write(): trying to print a section with no elements. Perhaps you forgot to overwrite the report object."
        return
    end
    height = s.o[:height]
    _rempty(height) || print(out, "\\setlength\\sectionheight{", height, "}%\n")
    print(out, "\\maxsizebox{\\linewidth}{", _rempty(height) ? "!" : "\\sectionheight", "}{%\n")
    cols = _rtoint(s.o[:cols])
    print(out, "\\begin{tabular}[t]{", (s.elements[1] isa RParagraph ? "c" : "l")^max(cols, 0), "}\n")
    row = col = 1
    for (k, e) in enumerate(s.elements)
        if e isa RVspace
            _rwrite_vspace(out, e)
            print(out, "\\\\\n")
            if col != cols
                # @section/write.m closes the table and leaves the elements after this one out (the last element ends the section in any case)
                if k < length(s.elements) && dynare_bug("report-vspace-ends-section", ctx.replicate)
                    print(out, "\\end{tabular}}\\\\\n", "% End Section Object\n\n")
                    return
                end
                col > 1 && (row += 1; col = 1)
            end
            continue
        end
        if e isa RParagraph
            _rwrite_paragraph(out, e)
        else
            name = _rwrite_file(e, pg, sec, row, col, ctx)
            name === nothing || print(out, "\\input{", name, "}")
        end
        if col != cols
            print(out, " & ")
            col += 1
        else
            print(out, "\\\\\n")
            row += 1
            col = 1
        end
    end
    print(out, "\\end{tabular}}\\\\\n", "% End Section Object\n\n")
end

const _RPAGE = (:paper => "", :title => "", :titleFormat => "\\large\\bfseries", :titleTruncate => "", :orientation => "",
    :footnote => zeros(0, 0), :pageDirName => "tmpRepDir", :latex => "", :setPageNumber => "", :removeHeaderAndFooter => false)
struct RPage
    o::Dict{Symbol,Any}
    title::Vector{String}
    titleFormat::Vector{String}
    footnote::Vector{String}
    sections::Vector{RSection}
end
function RPage(pairs, kw)
    o = _ropts(_RPAGE, pairs, kw, n -> "@page.page: $n is not a recognized option.",
               "@page.page: options must be supplied in name/value pairs.")
    p = "@page.page"
    title, tf = _rcellstr(o[:title]), _rcellstr(o[:titleFormat])
    _rcheck(title !== nothing, "$p: title must be a cell array of strings")
    _rcheck(tf !== nothing, "$p: titleFormat must be a cell array of strings")
    length(title) != length(tf) && (tf = fill("\\large\\bfseries", length(title)))
    _rcheck((_rstr(o[:titleTruncate]) && isempty(o[:titleTruncate])) || _rint(o[:titleTruncate]), "$p: titleTruncate must be empty or an integer.")
    _rcheck(_rstr(o[:pageDirName]), "$p: pageDirName must be a string")
    _rcheck(_rstr(o[:latex]), "$p: latex must be a string")
    _rcheck(o[:paper] in ("a4", "letter"), "$p: paper must be one of a4, letter")
    _rcheck(o[:orientation] in ("portrait", "landscape"), "$p: orientation must be one of portrait, landscape")
    note = _rcellstr(o[:footnote])
    _rcheck(note !== nothing, "$p: footnote must be a cell array of string(s)")
    _rcheck(_rempty(o[:setPageNumber]) || _rint(o[:setPageNumber]), "$p: setPageNumber must be an integer")
    _rcheck(_rlogical(o[:removeHeaderAndFooter]), "$p: removeHeaderAndFooter must be boolean")
    RPage(o, title, tf, note, RSection[])
end
_radd!(p::RPage, ::Val{:addSection}, a, kw) = push!(p.sections, RSection(a, kw))
const _RPAGE_NEEDS = Dict(:addGraph => "graph", :addTable => "table", :addVspace => "vspace", :addParagraph => "paragraph",
                          :addSeries => "series", :addData => "data")
function _radd!(p::RPage, v::Val{M}, a, kw) where {M}
    what = M === :addData ? "data" : "a " * _RPAGE_NEEDS[M]
    _rcheck(!isempty(p.sections), "@page.$M: Before adding $what, you must add a section.")
    _radd!(p.sections[end], v, a, kw)
end

function _rwrite_page(out, p::RPage, pg, ctx::RContext)
    o = p.o
    print(out, "\n% Page Number ", pg, " written ", _tex_datestr(), "\n")
    _rempty(o[:setPageNumber]) || print(out, "\\setcounter{page}{", _rfmt("%d", o[:setPageNumber]), "}\n")
    _rtruth(o[:removeHeaderAndFooter]) && print(out, "\\thispagestyle{empty}\n")
    landscape = lowercase(o[:orientation]) == "landscape"
    landscape && print(out, "\\begin{landscape}\n")
    for (i, note) in enumerate(p.footnote)
        print(out, "\\blfootnote{\\tiny ", i, ". ", note, "}")
    end
    print(out, "\n")
    if !isempty(o[:latex])
        sub = "$(o[:pageDirName])/page_$(pg).tex"
        full = "$(ctx.directory)/$sub"
        _rwrite(ctx.files, full, o[:latex])
        # LaTeX runs inside the directory: Dynare's path with the directory in front does no harm only when that is "."
        normpath(ctx.directory) == "." || dynare_bug("report-latex-page-path", ctx.replicate) || (full = sub)
        print(out, "\\input{", full, "}")
    else
        isempty(p.title) || print(out, "\\addcontentsline{toc}{subsection}{", p.title[1], "}\n")
        print(out, "\\begin{tabular}[t]{c}\n")
        for (i, t) in enumerate(p.title)
            if _rint(o[:titleTruncate]) && length(t) > _rtoint(o[:titleTruncate])
                t = p.title[i] = String(first(t, max(_rtoint(o[:titleTruncate]), 0)))
            end
            print(out, "\\multicolumn{1}{c}{", p.titleFormat[i], " ", t, "}\\\\\n")
        end
        for (i, s) in enumerate(p.sections)
            _rwrite_section(out, s, pg, i, ctx)
        end
        print(out, "\\end{tabular}\n")
    end
    landscape && print(out, "\\end{landscape}\n")
    print(out, "\\clearpage\n", "% End Page Object\n\n")
end

# ---------------------------------------------------------------- the report
const _RREPORT = (:directory => ".", :title => "", :orientation => "portrait", :paper => "a4", :margin => 2.5, :marginUnit => "cm",
    :fileName => "report", :showDate => true, :compiler => "", :showOutput => true, :header => "", :reportDirName => "tmpRepDir",
    :maketoc => false)
const _RMETHODS = (:addPage, :addSection, :addGraph, :addTable, :addVspace, :addParagraph, :addSeries, :addData, :numPages,
    :write, :compile)

"""
Dynare's `report` object (`report(...)`): `addPage`, `addSection`, `addGraph`, `addTable`, `addSeries`, `addData`,
`addParagraph`, `addVspace`, `numPages`, `write` and `compile` are called as `r.addPage(...)`; each but `numPages` returns `r`.
"""
struct DynareReport
    o::Dict{Symbol,Any}
    pages::Vector{RPage}
    files::RFiles
    replicate::Bool
    scheme::Palettes.Scheme
end
Base.show(io::IO, r::DynareReport) = print(io, "report(", length(getfield(r, :pages)), " pages, ", repr(getfield(r, :o)[:fileName]), ")")
Base.propertynames(::DynareReport) = _RMETHODS
function Base.getproperty(r::DynareReport, s::Symbol)
    s in _RMETHODS || return getfield(r, s)
    # the options as one plain list: with their own types Julia would compile every method again for each combination of options
    (args...; kw...) -> _rcall(r, s, Any[_rv(a) for a in args], Pair{Symbol,Any}[Pair{Symbol,Any}(k, v) for (k, v) in kw])
end

function _rnew(pairs, kw, files::RFiles; replicate::Bool=false, scheme::Palettes.Scheme=Palettes.Scheme())
    o = _ropts(_RREPORT, pairs, kw, n -> "@report.report: $n is not a recognized option.",
               "@report.report: options must be supplied in name/value pairs")
    p = "@report.report"
    for (n, what) in ((:directory, "directory"), (:title, "title"), (:fileName, "fileName"), (:compiler, "compiler file"),
                      (:header, "header"), (:reportDirName, "reportDirName"))
        _rcheck(_rstr(o[n]), "$p: $what must be a string")
    end
    _rcheck(_rlogical(o[:showDate]), "$p: showDate must be either true or false")
    _rcheck(_rlogical(o[:showOutput]), "$p: showOutput must be either true or false")
    _rcheck(_rnumber(o[:margin]) && all(>(0), o[:margin]), "$p: margin must be a float > 0.")
    _rcheck(o[:marginUnit] in ("cm", "in"), "$p: marginUnit must be one of cm, in")
    _rcheck(o[:paper] in ("a4", "letter"), "$p: paper must be one of a4, letter")
    _rcheck(o[:orientation] in ("portrait", "landscape"), "$p: orientation must be one of portrait, landscape")
    _rcheck(_rlogical(o[:maketoc]), "$p: maketock must be logical")
    DynareReport(o, RPage[], files, replicate, scheme)
end
"""
    report(; directory=".", title="", fileName="report", ...) -> DynareReport

Dynare's report builder, with its options as keywords:

    r = JDyn.report(title="Forecast")
    r.addPage(title="Output").addSection(cols=2)
    r.addGraph(data=y, title="y").addTable(data=y, precision=2)
    r.compile()                     # writes the LaTeX source and runs pdflatex, where installed

JDyn's own: `replicate_dynare_bugs=true` gives Dynare's text where it is wrong; `palette` (the name of a list, colours or an n x 3 matrix) and `palette_pins`
(`Dict("series name" => colour)`) colour the series that set no colour of their own (docs/PALETTES.md).
"""
report(; replicate_dynare_bugs::Bool=false, palette=nothing, palette_pins=(), kw...) =
    _rnew(Any[], kw, RFiles("", false); replicate=replicate_dynare_bugs, scheme=Palettes.Scheme(palette; pins=palette_pins))

const _RNEEDS = Dict(:addSection => "a section, you must add a page", :addGraph => "a graph, you must add a page and a section",
    :addTable => "a table, you must add a page and a section", :addVspace => "a vspace, you must add a page and a section",
    :addParagraph => "a paragraph, you must add a page and a section",
    :addSeries => "a series, you must add a page, section, and either a graph or a table",
    :addData => "data, you must add a page, section, and a table")

Base.@constprop :none function _rcall(r::DynareReport, name::Symbol, args::Vector{Any}, kw::Vector{Pair{Symbol,Any}})
    o, pages = getfield(r, :o), getfield(r, :pages)
    if name === :addPage
        _rtruth(o[:showOutput]) && _console("Adding Page: $(length(pages) + 1)\n")
        push!(pages, RPage(Any["orientation", o[:orientation], "paper", o[:paper], args...], kw))
    elseif name === :numPages
        return length(pages)
    elseif name === :write
        (isempty(args) && isempty(kw)) || merr("Invalid call to write")
        _rwrite_report(r)
    elseif name === :compile
        _rcompile(r, args, kw)
    else
        _rcheck(!isempty(pages), "@report.$name: Before adding $(_RNEEDS[name]).")
        _radd!(pages[end], Val(name), args, kw)
    end
    r
end

"With a chosen list or pinned colours, the series that set no colour of their own get one by name, the same in every graph."
function _rcolour_series!(r::DynareReport)
    series = RSeries[s for page in getfield(r, :pages) for sec in page.sections for e in sec.elements if e isa RGraph for s in e.series if _rhasdata(s)]
    foreach(s -> s.o[:chosen] = nothing, series)
    scheme = getfield(r, :scheme)
    Palettes.changed(scheme) || return nothing
    names = String[join(s.o[:data].name) for s in series]
    got = Palettes.assign(scheme, unique(names); hatch_from=0)
    for (s, n) in zip(series, names)
        scheme.palette === nothing && !haskey(scheme.pins, n) && continue
        c, h = got[n]
        s.o[:chosen] = (c, isempty(h) ? 0 : h == Palettes.HATCHES[1] ? 1 : 2)
    end
    nothing
end

function _rwrite_report(r::DynareReport)
    o, files = getfield(r, :o), getfield(r, :files)
    d, sub = o[:directory], o[:reportDirName]
    mkpath(_rpath(files, d))
    mkpath(_rpath(files, "$d/$sub"))
    fname = o[:fileName]
    k = endswith(fname, ".tex") ? findfirst(".tex", fname) : nothing
    stem = k === nothing ? fname : fname[1:prevind(fname, first(k))]
    endswith(fname, ".tex") || (o[:fileName] = fname * ".tex")
    preamble, document = "$sub/$(stem)_preamble.tex", "$sub/$(stem)_document.tex"
    ctx = RContext(d, files, getfield(r, :replicate))
    _rcolour_series!(r)
    mac, win = Sys.isapple(), Sys.iswindows()
    showdate, maketoc = _rtruth(o[:showDate]), _rtruth(o[:maketoc])
    P, D = IOBuffer(), IOBuffer()
    print(P, "% Report Object written ", _tex_datestr(), "\n", "\\documentclass[11pt,notitlepage]{article}\n",
          "\\usepackage[", o[:paper], "paper,margin=", _rfmt("%f", o[:margin]), o[:marginUnit])
    lowercase(o[:orientation]) == "landscape" && print(P, ",landscape")
    print(P, "]{geometry}\n", "\\usepackage{pdflscape, booktabs, pgfplots, colortbl, adjustbox, multicol}\n",
          "\\pgfplotsset{compat=1.5.1}", "\\makeatletter\n\\def\\blfootnote{\\gdef\\@thefnmark{}\\@footnotetext}\n\\makeatother\n")
    mac || print(P, "\\usepackage[T1]{fontenc}\n", "\\usepackage[utf8x]{inputenc}\n")
    (win || mac) && print(P, "\\usepgfplotslibrary{fillbetween}\n")
    print(P, "\\definecolor{LightCyan}{rgb}{0.88,1,1}\n", "\\definecolor{Gray}{gray}{0.9}\n")
    showdate && print(P, "\\usepackage{fancyhdr, datetime}\n",
                      "\\newdateformat{reportdate}{\\THEDAY\\ \\shortmonthname\\ \\THEYEAR}\n", "\\pagestyle{fancy}\n",
                      "\\renewcommand{\\headrulewidth}{0pt}\n", "\\renewcommand{\\footrulewidth}{0.5pt}\n",
                      "\\rfoot{\\scriptsize\\reportdate\\today\\ -- \\currenttime}\n")
    print(P, "\\renewcommand{\\textfraction}{0.05}\n", "\\renewcommand{\\topfraction}{0.8}\n",
          "\\renewcommand{\\bottomfraction}{0.8}\n", "\\setlength{\\parindent}{0in}\n", "\\setlength{\\tabcolsep}{1em}\n",
          "\\newlength\\sectionheight\n")
    isempty(o[:header]) || print(P, o[:header], "\n")
    if !isempty(o[:title])
        showdate && print(P, "\\newdateformat{reportdatelong}{\\THEDAY\\ \\monthname\\ \\THEYEAR}\n")
        print(D, "\\title{\\huge\\bfseries ", o[:title], "\\vspace{-1em}}\n\\author{}\n",
              showdate ? "\\date{\\reportdatelong\\today}\n" : "\\date{}\n", "\\maketitle\n")
    end
    if maketoc
        showdate && print(P, "\\rhead{}\n\\lhead{}\n")
        print(D, "\\tableofcontents\n")
    end
    (!isempty(o[:title]) || maketoc) && print(D, "\\clearpage\n")
    (mac || win) || print(D, "\\pgfdeclarelayer{axis background}\n", "\\pgfdeclarelayer{axis lines}\n",
                          "\\pgfsetlayers{axis background,axis lines,main}\n")
    print(D, "\\pgfplotsset{tick scale binop={\\times},\ntrim axis left}\n", "\\centering\n")
    for (i, page) in enumerate(getfield(r, :pages))
        _rtruth(o[:showOutput]) && _console("Writing Page: $i\n")
        name = "$sub/$(stem)_pg$i.tex"
        F = IOBuffer()
        try
            _rwrite_page(F, page, i, ctx)
        finally
            _rwrite(files, "$d/$name", take!(F))
        end
        print(D, "\\input{", name, "}\n")
    end
    print(P, "\\begin{document}\n")
    _rwrite(files, "$d/$preamble", take!(P))
    _rwrite(files, "$d/$document", take!(D))
    _rwrite(files, "$d/$(o[:fileName])", "\\input{$preamble}\n\\input{$document}\n\\end{document}\n")
    _rtruth(o[:showOutput]) && _console("Finished Writing Report!\n")
    r
end

const _RCOMPILERS = ("pdflatex", "lualatex", "xelatex")     # what a .mod file may name as `compiler`
const _RCOMPILE = (:compiler => "", :showReport => true, :showOutput => true)

"Exit status and output of the compiler run in `folder`."
function _rrun(program, args, folder)
    buf = IOBuffer()
    status = try
        p = run(pipeline(ignorestatus(Cmd(Cmd(String[program; args]); dir=isempty(folder) ? "." : folder)); stdin=devnull, stdout=buf, stderr=buf))
        p.exitcode
    catch e
        e isa Base.IOError || rethrow()
        print(buf, program, ": ", sprint(showerror, e), "\n")
        127
    end
    status, String(take!(buf))
end

function _rcompile(r::DynareReport, args, kw)
    o, files = getfield(r, :o), getfield(r, :files)
    defaults = (:compiler => o[:compiler], :showReport => true, :showOutput => o[:showOutput])
    iseven(length(args)) || merr("@report.compile: options must be supplied in name/value pairs")
    c = _ropts(defaults, args, kw, n -> "@report.compile: $n is not a recognized option.",
               "@report.compile: options must be supplied in name/value pairs")
    _rcheck(_rstr(c[:compiler]), "@report.compile: compiler file must be a string")
    _rcheck(_rlogical(c[:showReport]), "@report.compile: showReport must be either true or false")
    _rcheck(_rlogical(c[:showOutput]), "@report.compile: showOutput must be either true or false")
    d = o[:directory]
    isfile(_rpath(files, "$d/$(o[:fileName])")) || _rwrite_report(r)
    compiler = c[:compiler]
    output = _rtruth(c[:showOutput])
    if isempty(compiler)
        found = Sys.which("pdflatex")
        if found === nothing
            tex = endswith(o[:fileName], ".tex") ? o[:fileName] : o[:fileName] * ".tex"
            merr("@report.compile: Could not find a tex compiler on your system (no 'pdflatex' on the PATH). The LaTeX source is in " *
                 "$(abspath(_rpath(files, "$d/$tex"))): compile it where LaTeX is installed, or give its path with the 'compiler' option.")
        end
        compiler = o[:compiler] = found
        output && _console("Using compiler: $compiler\n")
    end
    safety = String[]
    if files.frommod
        base = replace(basename(compiler), r"\.exe$" => "")
        base in _RCOMPILERS && (compiler == basename(compiler) || isabspath(compiler)) && Sys.which(compiler) !== nothing ||
            throw(Unsupported("report.compile: from a .mod file the compiler must be $(join(_RCOMPILERS, ", ")) (a name on the PATH " *
                              "or a full path), not $(repr(compiler))", "function"))
        safety = ["-no-shell-escape", "-interaction=nonstopmode"]
    end
    name = o[:fileName]
    stem = splitext(basename(name))[1]
    for extra in (["-draftmode"], String[])
        a = String[safety; output ? String[] : ["-interaction=batchmode"]; "-synctex=1"; "-halt-on-error"; extra; "./" * name]
        status, out = _rrun(compiler, a, _rpath(files, d))
        if output
            _console(out)
            # under Octave with showOutput Dynare does not see the status and reports a failed LaTeX run as a success
            status != 0 && dynare_bug("report-compile-errors-ignored", getfield(r, :replicate)) && (status = 0)
        end
        status == 0 || merr("@report.compile: There was an error in compiling $stem.pdf.  $compiler returned the error code: $status")
    end
    (_rtruth(o[:showOutput]) || output) &&
        _console("Done.\n\nYour compiled report is located here:\n  $(abspath(_rpath(files, "$d/$stem"))).pdf\n\n\n")
    r
end

# ---------------------------------------------------------------- create_sur_report
"""
`create_sur_report` (matlab/ols/create_sur_report.m): the report of the SUR estimations in `oo_.sur`, written and compiled. Dynare 7.2's function
stops at its `addTable` call (`column_names` is not an option of a table); here the names go to `addData`.
"""
function _rsur_report(results, rep::DynareReport)
    replicate = getfield(rep, :replicate)
    columns = ["", "Estimates", "t-statistic", "Std. Error"]
    for name in keys(results)
        res = results[name]
        field(n) = _rfirst(res[n])
        rep.addPage(title="SUR model " * replace(String(name), "_" => "\\_"), titleFormat="\\large\\bfseries")
        rep.addSection(cols=1)
        rep.addParagraph(indent=false, text="No. Equations: $(Int(field("neqs")))\\newline Observations: $(Int(field("dof")))\\newline")
        rep.addSection(cols=1)
        dynare_bug("report-sur-column-names", replicate) && rep.addTable(precision=5, column_names=columns)
        rep.addTable(precision=5)
        names = _rcellstr(res["pname"])
        names === nothing && merr("create_sur_report: the names of the parameters are missing")
        num(k) = _rvector(res[k])
        rows = Matrix{Any}(undef, length(names), 4)
        for (i, n) in enumerate(names)
            rows[i, :] = Any[String(strip(n)), num("beta")[i], num("tstat")[i], num("stderr")[i]]
        end
        rep.addData(data=rows, column_names=columns)
        rep.addSection(cols=1)
        rep.addParagraph(indent=false, text=string("\$R^2\$: ", _rfmt("%f", field("R2")), "\\newline \$R^2\$ Adjusted: ", _rfmt("%f", field("adjR2")),
                                                   "\\newline \$s^2\$: ", _rfmt("%f", field("s2")), "\\newline Durbin-Watson: ", _rfmt("%f", field("dw")), "\\newline "))
    end
    rep.write()
    rep.compile()
    rep
end
