# The figures of the MS-SBVAR toolbox on JDyn's figure layer.
#
# Ported from pydyn (pydyn/ms_sbvar/figures.py), which follows matlab/ms-sbvar/{plot_ms_probabilities,plot_ms_irf,plot_ms_forecast,
# plot_ms_variance_decomposition,plot_ms_variance_decomposition_error_bands,dyn_save_graph}.m and the figures of msstart2.m of Dynare 7.2
# (Copyright (C) 2011-2026 Dynare Team), and contrib/ms-sbvar/TZcode/MatlabFiles/{fn_imcgraph,fn_foregraph}.m (Copyright (C) 1997-2012
# Tao Zha), GPL-3.0-or-later, modified in 2026. Dynare draws them in spite of nograph; JDyn obeys the option.

const _MS_COLOURS = ["#1a1abf", "#cc0000", "#ffb340", "#ffff00", "#80ff80", "#b3b31a", "#809933", "#1a801a"]
# Dynare has the eight above; more of them for models with more variables
const _MS_MORE_COLOURS = ["#911eb4", "#42d4f4", "#f032e6", "#fabed4", "#469990", "#9a6324", "#f58231", "#000075", "#dcbeff", "#800000", "#4363d8", "#808080",
                          "#ffd8b1", "#000000"]
"The colour of variable `j` in the areas of `ms_variance_decomposition(no_error_bands)`."
function _ms_area_colour(j)
    j <= length(_MS_COLOURS) && return _MS_COLOURS[j]
    j -= length(_MS_COLOURS)
    j <= length(_MS_MORE_COLOURS) && return _MS_MORE_COLOURS[j]
    j -= length(_MS_MORE_COLOURS)                                  # beyond: around the colour circle, in three shades
    h, v = 6 * mod(0.05 + 0.381966 * j, 1), (0.95, 0.7, 0.45)[mod1(j, 3)]
    f(k) = (a = mod(k + h, 6); v - 0.75v * clamp(min(a, 4 - a), 0, 1))
    "#" * join(string(round(Int, 255 * f(k)); base=16, pad=2) for k in (5, 3, 1))
end
const _MS_LINES = ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f"]
_ms_colour(i) = _MS_LINES[mod1(i, length(_MS_LINES))]

"Deliver the figures: saved under `<tag>/Output/<folder>` as Dynare names them (with their .tex files under `TeX`), shown when figures are."
function _ms_emit(ws, tag, folder, pairs)
    (isempty(pairs) || _optb(ws, "nograph", false)) && return nothing
    figs = Figure[first(p) for p in pairs]
    if _plots_on(ws)
        fmt = _graph_format_option(ws)
        dir = _ms_path(ws, tag, "Output", folder)
        files = save_figures(figs, dir; format=fmt, backend=_hook_backend(ws, fmt))
        append!(get!(ws.state, :figure_files, String[]), files)
        if _optb(ws, "TeX", false)
            for (fig, caption) in pairs
                stem = "$tag/Output/$folder/$(fig.name)"
                head = dynare_bug("ms-tex-begin-figure", _ms_rep(ws)) ? "" : "\\begin{figure}\n"
                write(_ms_path(ws, stem * ".tex"), head * "\\centering \n\\includegraphics[width=0.8\\textwidth]{$stem}\n\\caption{$caption}" *
                                                   "\\label{Fig:$stem}\n\\end{figure}\n\n% End of TeX file.\n")
            end
        end
    end
    _bv_show(ws, figs)
    nothing
end

"A file stem: Dynare's title with its spaces replaced."
_ms_stem(s) = replace(s, ' ' => '_')

"`iterate_chain`: from the probabilities of the combinations of regimes (the last chain runs fastest) those of each chain."
function _ms_marginals(p::Matrix{Float64}, sizes::Vector{Int})
    N = length(sizes)
    a = reshape(p, size(p, 1), reverse(sizes)...)
    [begin
         keep = 1 + (N - i + 1)
         d = Tuple(j for j in 2:N+1 if j != keep)
         reshape(sum(a; dims=d), size(p, 1), sizes[i])
     end for i in 1:N]
end

function _ms_probability_figures(ws, p, sizes, tag)
    _figs_on(ws) || return nothing
    x = collect(1.0:size(p, 1))
    pairs = map(enumerate(_ms_marginals(p, sizes))) do (i, chain)
        panel = Panel("Chain $i", [Curve(x, chain[:, j]; label="Regime $j", color=_ms_colour(j)) for j in axes(chain, 2)])
        Figure("MS-Probabilities-Chain-$i", "MS-Probabilities, Chain $i", 1, 1, [panel];
               legend=[("Regime $j", _ms_colour(j)) for j in axes(chain, 2)]) => "MS-Probabilities, Chain $i"
    end
    _ms_emit(ws, tag, "Probabilities", pairs)
end

"The part of a figure's file name that tells the regimes apart (`regime`: the program's number, from 0, or nothing); Dynare's have one name."
_ms_regime_suffix(ws, regime) =
    regime === nothing || !_plots_on(ws) || dynare_bug("ms-regime-figures-overwritten", _ms_rep(ws)) ? "" : "-regime-$(parse(Int, regime) + 1)"

"One figure per block of `nvar` columns, one panel per column (`only`: those of these variables), one line per percentile."
function _ms_panel_figures(ws, data, title, tag, folder, word, only=String[])
    !_figs_on(ws) && _optb(ws, "noprint", false) && return nothing
    names = _ms_labels(ws)
    n = length(names)
    show_ = [k for k in 1:n if isempty(only) || names[k] in only]
    for shock in names, k in show_
        _ms_say(ws, "$(names[k]) $word $shock")
    end
    _figs_on(ws) || return nothing
    bands = ndims(data) == 3 ? data : reshape(data, 1, size(data)...)
    side = ceil(Int, sqrt(length(show_)))
    x = collect(1.0:size(bands, 2))
    pairs = map(enumerate(names)) do (j, shock)
        panels = [Panel("$(names[k]) $word $shock", [Curve(x, bands[b, :, (j-1)*n+k]; color=_ms_colour(b)) for b in axes(bands, 1)]) for k in show_]
        Figure(_ms_stem("$title $shock"), title, side, side, panels) => "$title $shock"
    end
    _ms_emit(ws, tag, folder, pairs)
end

function _ms_forecast_figures(ws, data, title, tag, regime=nothing)
    _figs_on(ws) || return nothing
    names = _ms_labels(ws)
    bands = ndims(data) == 3 ? data : reshape(data, 1, size(data)...)
    x = collect(1.0:size(bands, 2))
    pairs = Pair{Figure,String}[]
    pages = cld(length(names), 4)
    suffix = _ms_regime_suffix(ws, regime)
    for page in 1:pages
        which = 4 * (page - 1) + 1:min(4 * page, length(names))
        label = length(names) > 4 ? "MS ($page) $title" : title
        panels = [Panel(names[j], [Curve(x, bands[b, :, j]; color=_ms_colour(b)) for b in axes(bands, 1)]) for j in which]
        push!(pairs, Figure("MS-forecast-$page$suffix", label, 2, 2, panels) => label)
    end
    _ms_emit(ws, tag, "Forecast", pairs)
end

"The stacked shares of `ms_variance_decomposition(no_error_bands)`."
function _ms_area_figures(ws, data, title, tag, regime=nothing)
    n = length(_ms_names(ws))
    n > length(_MS_COLOURS) && dynare_bug("ms-variance-colours", _ms_rep(ws)) && _ms_err("colors(9,_): out of bound 8 (dimensions are 8x3) (plot_ms_variance_decomposition.m has colours for " *
        "eight variables, the model has $n; the results are in $tag/Variance_Decomposition)")
    _figs_on(ws) || return nothing
    names = _ms_labels(ws)
    T = size(data, 1)
    x = collect(1.5:T+0.5)
    panels = [Panel(v, [Curve(x, data[:, (i-1)*n+j]; kind=:bar, color=_ms_area_colour(j), label=names[j]) for j in 1:n])
              for (i, v) in enumerate(names)]
    fig = Figure("MS-Variance-Decomposition" * _ms_regime_suffix(ws, regime), title, n, 1, panels; legend=[(names[j], _ms_area_colour(j)) for j in 1:n])
    _ms_emit(ws, tag, "Variance_Decomposition", [fig => "Variance decomposition"])
end

# ------------------------------------------------------------------------------------------------ the sbvar command: drawn, never saved
function _ms_sbvar_data_figures(ws, by_period, names, freq)
    _figs_on(ws) || return nothing
    x = by_period[1, 1] .+ (by_period[1, 2] .+ (0:size(by_period, 1)-1) .- 1) ./ freq
    _bv_show(ws, [Figure("sbvar_data_$v", "", 1, 1, [Panel(v, [Curve(x, by_period[:, 2+i] ./ 100)])]) for (i, v) in enumerate(names)])
end

"`fn_imcgraph.m`: rows: responses, columns: shocks."
function _ms_sbvar_irf_figure(ws, imf, names)
    _figs_on(ws) || return nothing
    n = length(names)
    x = collect(1.0:size(imf, 1))
    panels = [Panel(i == 1 ? names[j] : "", [Curve(x, imf[:, (j-1)*n+i]), Curve(x, zero(x); kind=:dotted, color="#ff0000")])
              for i in 1:n for j in 1:n]
    _bv_show(ws, [Figure("sbvar_irf", "", n, n, panels)])
end

"`fn_foregraph.m`: annual growth rates, the forecast dashed."
function _ms_sbvar_forecast_figure(ws, both, actual, names, freq, label)
    _figs_on(ws) || return nothing
    t(a) = a[:, 1] .+ a[:, 2] ./ freq
    panels = [Panel(i == 1 ? "$label: $v" : v, [Curve(t(actual), actual[:, 2+i] ./ 100), Curve(t(both), both[:, 2+i] ./ 100; kind=:dashed)])
              for (i, v) in enumerate(names)]
    _bv_show(ws, [Figure("sbvar_forecast", "", length(names), 1, panels)])
end
