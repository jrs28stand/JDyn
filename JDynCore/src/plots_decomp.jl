# Shock-decomposition figures (Dynare's graph_decomp.m): one figure per variable, stacked bars of the components (positive parts up from zero,
# negative parts down, in component order) with the smoothed line on top and the components named in a legend.

const _PARAMETER_SET_NAMES = Dict("calibration" => "Calibration", "prior_mode" => "Prior Mode", "prior_mean" => "Prior Mean",
    "posterior_mode" => "Posterior Mode", "posterior_mean" => "Posterior Mean", "posterior_median" => "Posterior Median", "mle_mode" => "MLE Mode")
"""
    decomposition_looks(d, labels, scheme; dynare=false) -> Vector of ("#rrggbb", hatch)

The components of a decomposition figure (src/palettes.jl): the colour of a shock, group or variable is that of its place among all of them (`d.universe`). The last
component (the initial values, or all shocks in their decomposition) and the "Others" of a screened figure are grey when a list is chosen or there are more components
than the eight colours that JDyn starts with.

`dynare`: a figure of a statement of the .mod file. Where no list is chosen it has Dynare's colours, as in pydyn: the k-th component the k-th of `Palettes.TAB20`, the
initial values included; with more than 20 components or in a screened figure further colours, hatched from the 21st on, the last component and "Others" grey, and two
colours in place of the greys of the list.
"""
function decomposition_looks(d::DecompositionPlotData, labels::Vector{String}, scheme::Palettes.Scheme; dynare::Bool=false)
    n = length(labels)
    keys_ = String[get(d.entities, l, l) for l in labels]
    keys_[n] = labels[n]
    own = String[keys_[i] for i in 1:n-1 if labels[i] != "Others"]
    universe = unique(vcat(d.universe, own))
    grey = scheme.palette !== nothing || "Others" in labels || length(universe) >= (dynare ? length(Palettes.TAB20) : length(_palette))
    look = dynare ? (base=grey ? Palettes.tab20_without_greys() : Palettes.TAB20, hatch_from=length(Palettes.TAB20)) : (;)
    got = Palettes.assign(scheme, grey ? universe : vcat(universe, labels[n]); shown=own, neutral=grey, look...)
    map(1:n) do i
        l = labels[i]
        haskey(scheme.pins, l) && return (Palettes.hex(scheme.pins[l]), "")
        grey && i == n && return (Palettes.NEUTRAL.initial, "")
        l == "Others" && return (Palettes.NEUTRAL.others, "")
        c, h = got[keys_[i]]
        (Palettes.hex(c), h)
    end
end

"""
    decomposition_figures(d::DecompositionPlotData, m; fig_name="", forecast_length=nothing, scheme=palette_scheme(m), dynare=false) -> Vector{Figure}

One `Figure` per plotted variable of `d` (those skipped by Dynare's 1e-6 rule are absent). Panel curves: one `:bar` curve per component (x = the period, bars centred on it), the smoothed series as a `:line` named "smoothed", a `:vline` at the forecast start when `forecast_length`
is given, or where the periods added by `forecast_periods` start (`d.forecast_start`). Names follow Dynare: `<fname>_shock_decomposition_<var>[_<type>]<fig_name>_<parameter set>` (`_initval_decomposition_` for initial
conditions), window title `Historical shock decomposition<fig_name>[ type]: <var> (<Parameter set>).` The steady-state line / axis labels
(`steadystate`) are not drawn; the value is in `d.steady_state`. `scheme`, `dynare`: the colours (docs/PALETTES.md, `decomposition_looks`).
"""
function decomposition_figures(d::DecompositionPlotData, m; fig_name::AbstractString="", forecast_length=nothing, scheme::Palettes.Scheme=palette_scheme(m),
                               dynare::Bool=false)
    is_icd = d.kind == "initial_conditions" || startswith(d.title, "Initial condition")
    pre = is_icd ? "Initial condition decomposition" : (startswith(d.title, "Shock decomposition") ? "Shock decomposition" : "Historical shock decomposition")
    rest = replace(d.title, r"^(Historical shock decomposition|Initial condition decomposition|Shock decomposition)" => "")
    long = string(isempty(fig_name) ? "" : " " * fig_name, rest)
    stem = replace(replace(replace(replace(replace(replace(long, "(given " => "", "(vintage " => ""), " " => "_"), "." => ""), "-" => ""), ")" => ""), "(" => "")
    mode1 = isempty(d.type) ? "" : "_" * d.type
    pset = get(_PARAMETER_SET_NAMES, d.parameter_set, "")
    figs = Figure[]
    is_icd || isempty(d.panels) || Palettes.shock_group_hint(m, length(d.universe))
    for p in d.panels
        T = length(p.periods)
        x = Float64.(p.periods)                       # bars centred on the period, as Dynare's fill() spans [x(i), x(i+1)] + 1/2
        cols = decomposition_looks(d, p.labels, scheme; dynare=dynare)
        curves = Curve[Curve(x, p.contributions[i, :]; kind=:bar, color=cols[i][1], hatch=cols[i][2], label=p.labels[i]) for i in eachindex(p.labels)]
        push!(curves, Curve(x, p.total; kind=:line, color="#000000", label="smoothed"))
        forecast_length === nothing || push!(curves, Curve([x[1] + (T - forecast_length + 0.5) * (T > 1 ? x[2] - x[1] : 1.0)]; kind=:vline, color="#d62a2a"))
        _forecast_line!(curves, d.forecast_start, x)
        panel = Panel(p.name, curves; zeroline=true)
        name = string(m.name, is_icd ? "_initval_decomposition_" : "_shock_decomposition_", p.name, mode1, stem, "_", d.parameter_set)
        title = string(pre, long, replace(mode1, "_" => " "), ": ", p.name, " (", pset, ").")
        push!(figs, Figure(name, title, 1, 1, [panel]; legend=[(p.labels[i], cols[i][1]) for i in eachindex(p.labels)]))
    end
    figs
end

"The red line where the forecast starts, when that is inside the figure."
function _forecast_line!(curves, at, x)
    at === nothing && return curves
    half = length(x) > 1 ? (x[2] - x[1]) / 2 : 0.5
    x[1] - half < at < x[end] + half && push!(curves, Curve([at]; kind=:vline, color="#d62a2a"))
    curves
end

"""
    plot_shock_decomposition(m, dec, var_list=nothing; outdir=nothing, format="svg", backend=:svg, nograph=false, fig_name="", kw...) -> (figures, files)

Draw `decomposition_plot_data(dec, var_list; model=m, kw...)` (all its keywords: `use_shock_groups`, `type`, `diff`, `flip`, `init2shocks`, `screen_shocks`,
`plot_init_date`, ...) as `decomposition_figures`, written to `<fname>/graphs`. `palette` (a list name, colours or an n x 3 matrix) and `pins`
(`Dict("shock or group" => colour)`): docs/PALETTES.md. Returns the figures and the files.
"""
function plot_shock_decomposition(m, dec, var_list=nothing; outdir=nothing, format="svg", backend::Symbol=:svg, nograph::Bool=false,
                                  fig_name::AbstractString="", forecast_length=nothing, palette=nothing, pins=(), kw...)
    d = decomposition_plot_data(dec, var_list; model=m, kw...)
    figs = decomposition_figures(d, m; fig_name=fig_name, forecast_length=forecast_length, scheme=palette_scheme(m; palette=palette, pins=pins))
    files = save_figures(figs, outdir === nothing ? graphs_dir(m) : outdir; format=format, backend=backend, nograph=nograph)
    figs, files
end
