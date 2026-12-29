# OccBin figures: `occbin.plot_irfs` (IRFs to positive / negative shocks, linear against piecewise) and `occbin.graph` (simulated paths).

"""
    occbin_irf_figures(res::OccbinIRF, m; variables=nothing, threshold=1e-10, ncols=3, nrows=3, simulname="", length_irf=nothing,
                       endo_scaling_factor=nothing) -> Vector{Figure}

The figures of Dynare's `occbin.plot_irfs`: for each sign (`pos`, `neg`) and shock, figures of `nrows` x `ncols` panels (default 3 x 3) with the
linear (blue) and piecewise-linear (red dashed) responses; responses below `threshold` are set to zero; x is 1:`length_irf` (default the
response length). File stems `<fname>_irf_occbin_<simulname_><shock>_<sign>_<k>`, titles `OccBin IRFs to positive e shock <simulname>`.
`add_steadystate` is not supported (refused).
"""
function occbin_irf_figures(res::OccbinIRF, m; variables=nothing, threshold::Real=1e-10, ncols::Int=3, nrows::Int=3, simulname::AbstractString="",
                            length_irf=nothing, endo_scaling_factor=nothing, add_steadystate::Bool=false)
    add_steadystate && throw(ArgumentError("occbin plot_irf add_steadystate is not supported"))
    vars = variables === nothing ? orig_endo_names(m) : unique(String.(variables))
    cols = [findfirst(==(v), res.variables) for v in vars]
    any(isnothing, cols) && throw(ArgumentError("unknown variable(s): $(join(vars[isnothing.(cols)], ", "))"))
    scale = endo_scaling_factor === nothing ? ones(length(vars)) : Float64.(endo_scaling_factor)
    save = isempty(simulname) ? "" : simulname * "_"
    npan = ncols * nrows
    figs = Figure[]
    for sign in res.signs, shock in res.shocks
        haskey(res, (shock, sign)) || continue
        r = res[(shock, sign)]
        word = sign == "pos" ? "positive" : sign == "neg" ? "negative" : throw(ArgumentError("Unknown shock sign $sign"))
        panels = Panel[]
        for (k, (v, c)) in enumerate(zip(vars, cols))
            cv = Curve[]
            for (arr, kind, color, lab) in ((r.linear, :line, "#2a78d6", "Linear"), (r.piecewise, :dashed, "#d62a2a", "Piecewise"))
                y = copy(arr[:, c]); y[abs.(y) .< threshold] .= 0
                n = min(length_irf === nothing ? length(y) : Int(length_irf), length(y))
                push!(cv, Curve(1:n, y[1:n] .* scale[k]; kind=kind, color=color, label=lab))
            end
            push!(cv, Curve(cv[1].x, zeros(length(cv[1].x)); kind=:line, color="#000000"))
            push!(panels, Panel(v, cv))
        end
        for (f, i0) in enumerate(1:npan:length(panels))
            push!(figs, Figure(string(m.name, "_irf_occbin_", save, shock, "_", sign, "_", f), "OccBin IRFs to $word $shock shock $simulname",
                               nrows, ncols, panels[i0:min(i0 + npan - 1, end)]; legend=[("Linear", "#2a78d6"), ("Piecewise", "#d62a2a")]))
        end
    end
    figs
end

"""
    occbin_graph_figures(res::OccbinResult, m; variables=nothing, noconstant=false) -> Vector{Figure}

`occbin.graph`: simulated paths, piecewise (blue) and linear (red dashed), as deviations from the steady state; `steady_state=true` (Dynare's
`graph.steady_state`) draws levels. Shock sequences of exogenous variables in `variables` follow the endogenous
panels. At most 9 panels per figure (`pltorg`); stems `<fname>_occbin_<k>`, titles `OccBin simulated paths, figure k`.
"""
function occbin_graph_figures(res::OccbinResult, m; variables=nothing, steady_state::Bool=false)
    vars = variables === nothing ? orig_endo_names(m) : unique(String.(variables))
    T = size(res.piecewise, 1)
    panels = Panel[]
    for v in vars
        c = findfirst(==(v), res.endo_names)
        c === nothing && continue
        off = steady_state ? 0.0 : res.ys[c]
        push!(panels, Panel(v, [Curve(1:T, res.piecewise[:, c] .- off; color="#2a78d6", label="Piecewise Linear"),
                                Curve(1:T, res.linear[:, c] .- off; kind=:dashed, color="#d62a2a", label="Linear")]; zeroline=true))
    end
    for v in vars
        e = findfirst(==(v), res.exo_names)
        e === nothing && continue
        col = findfirst(==(e), res.exo_pos)
        col === nothing && throw(ArgumentError("$v was not part of the shocks for OccBin"))
        seq = [t <= size(res.shocks, 1) ? res.shocks[t, col] : 0.0 for t in 1:T]
        push!(panels, Panel(v, [Curve(1:T, seq; color="#2a78d6", label="Piecewise Linear")]; zeroline=true))
    end
    figs = arrange_figures(string(m.name, "_occbin_"), "", panels; number_first=true)
    [Figure(f.name, string("OccBin simulated paths, figure ", k), f.nrows, f.ncols, f.panels, [("Piecewise Linear", "#2a78d6"), ("Linear", "#d62a2a")])
     for (k, f) in enumerate(figs)]
end

# ---------------------------------------------------------------------------------------- occbin.plot_irfs, occbin.plot_regimes and occbin.make_chart in MATLAB lines
_occ_names(v) = v isa AbstractString ? (isempty(v) ? String[] : [String(v)]) : v isa Cell ? String[String(x) for x in v.items] : v isa AbstractArray && isempty(v) ? String[] : String[String(x) for x in v]
_occ_number(v) = Float64(v isa AbstractArray ? first(v) : v)

"Whether Dynare writes its LaTeX loaders of eps figures: options_.TeX with eps among the graph formats (`O`: options_)."
function _tex_eps(O::MStruct)
    _asbool(_getpath(O, "TeX", false)) || return false
    g = get(O, "graph_format", nothing)
    g isa MStruct && (g = get(g, "symbol_list", nothing))
    "eps" in (g isa Cell ? String.(g.items) : g isa AbstractString ? [String(g)] : String[])
end

"""
    occbin_irf_figures(irfs::MStruct, O::MStruct, m, vars; ys) -> (figures, loader entries)

`+occbin/plot_irfs.m`: the figures of the responses that `occbin.irf` returned (`irfs.linear` and `irfs.piecewise`, fields `<variable>_<shock>_<sign>`), with the settings
`O.occbin.plot_irf` (nrows, ncols, simulname, shocksigns, endo_scaling_factor, add_steadystate; `ys`: the steady state), `O.irf`, `O.irf_shocks` and
`O.impulse_responses.plot_threshold`. The second value has `(width, stem, sign, shock)` for each figure (plot_irfs.m's LaTeX file).
"""
function occbin_irf_figures(irfs::MStruct, O::MStruct, m, vars::Vector{String}; ys::AbstractVector)
    po(k, d) = (v = _getpath(O, "occbin.plot_irf." * k, d); v isa AbstractArray && isempty(v) ? d : v)
    shocks = haskey(O, "irf_shocks") && !isempty(_occ_names(O["irf_shocks"])) ? _occ_names(O["irf_shocks"]) : copy(m.exo_names)
    for s in shocks; s in m.exo_names || merr("Shock $s is not defined!"); end
    vars = isempty(vars) ? orig_endo_names(m) : unique(filter(v -> haskey(m.ie, v), vars))
    isempty(vars) && merr("occbin.plot_irfs: no endogenous variable is given")
    nrows, ncols = Int(_occ_number(po("nrows", 3.0))), Int(_occ_number(po("ncols", 3.0)))
    npan = nrows * ncols
    name = String(po("simulname", ""))
    save = isempty(name) ? "" : name * "_"
    sc = po("endo_scaling_factor", nothing)
    scale = sc === nothing ? ones(length(vars)) : Float64[_occ_number(x) for x in (sc isa Cell ? sc.items : sc)]
    length(scale) >= length(vars) || merr("options_.occbin.plot_irf.endo_scaling_factor needs one factor for each variable")
    level, n0 = _asbool(po("add_steadystate", false)), Int(_occ_number(_getpath(O, "irf", 40.0)))
    threshold = _occ_number(_getpath(O, "impulse_responses.plot_threshold", 1e-10))
    figs, entries = Figure[], NTuple{4,Any}[]
    for sign in _occ_names(po("shocksigns", Cell(Any["pos", "neg"], (1, 2)))), shock in shocks
        word = sign == "pos" ? "positive" : sign == "neg" ? "negative" : merr("Unknown shock sign $sign")
        panels = Panel[]
        for (j, v) in enumerate(vars)
            cv, field, longest = Curve[], string(v, "_", shock, "_", sign), 0
            for (part, kind, color, lab, word2) in (("linear", :line, "#2a78d6", "Linear", "linear"), ("piecewise", :dashed, "#d62a2a", "Piecewise", "piecewise linear"))
                paths = get(irfs, part, nothing)
                if !(paths isa MStruct && haskey(paths, field))
                    warn_once(m, "occbin.plot_irfs: no $word2 IRF for $v to $shock detected")
                    continue
                end
                y = Float64.(vec(collect(paths[field])))
                y[abs.(y) .< threshold] .= 0
                level && (y .+= ys[m.ie[v]])
                k = min(n0, length(y)); longest = max(longest, k)
                push!(cv, Curve(1:k, y[1:k] .* scale[j]; kind=kind, color=color, label=lab))
            end
            longest > 0 && push!(cv, Curve(1:longest, zeros(longest); color="#000000"))
            push!(panels, Panel(v, cv))
        end
        for (f, i0) in enumerate(1:npan:length(panels))
            last_ = min(i0 + npan - 1, length(panels))
            stem = string(save, shock, "_", sign, "_", f)
            push!(figs, Figure(string(m.name, "_irf_occbin_", stem), "OccBin IRFs to $word $shock shock $name", nrows, ncols, panels[i0:last_];
                               legend=[("Linear", "#2a78d6"), ("Piecewise", "#d62a2a")]))
            push!(entries, (min((last_ - 1) / ncols, 1), stem, word, shock))
        end
    end
    figs, entries
end

"""
    occbin_regime_figure(regimes, m) -> Figure

`+occbin/plot_regimes.m`: for every period the start of each regime that is expected, one panel for each constraint; red: binding, blue: slack. `regimes`: a regime
history (`oo_.occbin.smoother.regime_history` as Dynare's struct array, or `OccbinResult.regime_history`). With a chosen list or pinned colours (docs/PALETTES.md) the
categories are `slack` and `binding`.
"""
occbin_regime_figure(regimes::Union{Cell,MStruct}, m) = occbin_regime_figure(_regimes_from_cell(regimes isa Cell ? regimes : Cell(Any[regimes], (1, 1))), m)
function occbin_regime_figure(regimes::AbstractVector, m)
    k = length(regimes[1])
    slack, bind = "#2a78d6", "#d62a2a"
    scheme = palette_scheme(m)
    Palettes.changed(scheme) && ((slack, bind) = first.(Palettes.looks(scheme, ["slack", "binding"]; hatch_from=0)))
    panels = map(1:k) do j
        pts = Dict(false => (Float64[], Float64[]), true => (Float64[], Float64[]))
        cv = Curve[]
        for (t, reg) in enumerate(regimes)
            r, s = reg[j]
            for (i, on) in enumerate(r)
                col = on != 0 ? bind : slack
                push!(pts[on != 0][1], t); push!(pts[on != 0][2], s[i])
                push!(cv, Curve([t, t], [s[i], i < length(s) ? s[i+1] : maximum(s)]; color=col))
            end
        end
        append!(cv, [Curve(pts[b]...; kind=:scatter, color=c, label=l) for (b, c, l) in ((false, slack, "Slack"), (true, bind, "Binding"))])
        Panel("Regime $j", cv)
    end
    Figure(string(m.name, "_occbin_regimes"), string(m.name, ": OccBin regimes"), k, 1, panels; legend=[("Slack", slack), ("Binding", bind)])
end

"The LaTeX loader of plot_irfs.m or plot_regimes.m: `<dname>/latex/<fname>_occbin_<what>.tex`, one `(width factor, stem, caption, label)` for each figure."
function _tex_occbin_loader(ws, what::AbstractString, O::MStruct, entries; ending::AbstractString="")
    m = ws.model
    width = _occ_number(_getpath(O, "figures.textwidth", 0.8))
    dir = output_folder(m, "latex"); mkpath(dir)
    open(joinpath(dir, string(m.name, "_occbin_", what, ".tex")), "w") do io
        print(io, "% TeX eps-loader file generated by occbin.plot_$what.m (Dynare).\n% ", _tex_datestr(), "\n \n")
        for (f, stem, caption, label) in entries
            print(io, "\\begin{figure}[H]\n\\centering \n\\includegraphics[width=", Printf.format(Printf.Format("%2.2f"), width * f), "\\textwidth]{", dname(m), "/graphs/", m.name, stem,
                  "}\n\\caption{", caption, "}\n\\label{", label, "}\n\\end{figure}\n\n")
        end
        print(io, ending)
    end
    nothing
end

"`occbin.plot_irfs(M_, irfs, options_, var_list)`"
function _p2_occbin_plot_irfs(I, a, nout)
    length(a) == 4 && nout == 0 && a[2] isa MStruct && a[3] isa MStruct || merr("Invalid call to occbin.plot_irfs")
    ws, O = _cmd_ws(I, "occbin.plot_irfs"), a[3]
    figs, entries = occbin_irf_figures(a[2], O, ws.model, _occ_names(a[4]); ys=vec(Float64.(collect(ws.oo_.steady_state))))
    ws.state[:occbin_figures] = figs
    _tex_eps(O) && _figs_on(ws) && _tex_occbin_loader(ws, "irfs", O, [(w, "_irf_occbin_" * stem, "OccBin IRFs to  $sign shock to $shock", "Fig:occbin_irfs:" * stem)
                                                                     for (w, stem, sign, shock) in entries]; ending="% End Of TeX file.")
    _figs_on(ws) && _emit_figures!(ws, figs)
    Any[]
end

"`occbin.plot_regimes(regime_history, M_, options_)`"
function _p2_occbin_plot_regimes(I, a, nout)
    length(a) == 3 && nout == 0 && a[3] isa MStruct || merr("Invalid call to occbin.plot_regimes")
    first_ = a[1] isa Cell && !isempty(a[1].items) ? a[1].items[1] : a[1]
    first_ isa MStruct && any(k -> startswith(k, "regimestart"), keys(first_)) || merr("occbin.plot_regimes: the argument is not a regime history")
    ws, O = _cmd_ws(I, "occbin.plot_regimes"), a[3]
    fig = occbin_regime_figure(a[1], ws.model)
    ws.state[:occbin_figures] = [fig]
    _tex_eps(O) && _figs_on(ws) && _tex_occbin_loader(ws, "regimes", O, [(1.0, "_occbin_regimes", "OccBin: regime evolution over time.", "Fig:occbin_regimes")])
    _figs_on(ws) && _emit_figures!(ws, [fig])
    Any[]
end

"`occbin.make_chart(titlelist, legendlist, figlabel, ylabels, data_series)`: Dynare's own file (JDynCore/matlab/make_chart.m), drawn as the file's other MATLAB figures."
function _p2_occbin_make_chart(I, a, nout)
    u = unit(I, "make_chart")
    u isa ParseError && throw(Unsupported("Dynare's make_chart.m cannot be parsed: $(u.msg)", "syntax"))
    call_user(I, u.main, u.funcs, a, nout)
end
PKG_FUNCS["occbin.plot_irfs"] = _p2_occbin_plot_irfs
PKG_FUNCS["occbin.plot_regimes"] = _p2_occbin_plot_regimes
PKG_FUNCS["occbin.make_chart"] = _p2_occbin_make_chart
