# The figures of the identification command (matlab/+identification/plot.m of Dynare 7.2, Copyright (C) 2008-2026 Dynare Team, GPL-3.0-or-later),
# after pydyn's identification_plots.py, as `Figure`s (figures.jl). They go to `<fname>/identification/<fname>_<stem>.<format>`:
#
#   ident_strength_<title>            identification strength and sensitivity component of every parameter
#   sensitivity_<title>               sensitivity of the moments, the solution and the model (`advanced`)
#   ident_collinearity_<title>_<j>    collinearity patterns with groups of j parameters (`advanced`)
#   ident_pattern_<title>_1, _2       the singular vectors of the information matrix (`advanced`)
#   MC_sensitivity                    mean sensitivity over the Monte Carlo sample
#   ident_COND                        condition numbers over the sample (`advanced`)
#   MC_ident_pattern_1, _2            singular vectors over the sample (`advanced`)

const _ID_TITLES = Dict("ML_Starting_value" => "ML starting value", "calibration" => "Calibration", "posterior_mode" => "Posterior mode",
    "posterior_mean" => "Posterior mean", "posterior_median" => "Posterior median", "prior_mode" => "Prior mode", "prior_mean" => "Prior mean",
    "Current_params" => "Current parameter values", "Random_prior_params" => "Random prior parameter draw")
_idp_log(v) = [x > 0 ? log(x) : x == 0 ? -Inf : NaN for x in vec(Float64.(v))]
_idp_share(v) = (x = vec(Float64.(v)); f = filter(!isnan, x); x ./ (isempty(f) ? NaN : maximum(f)))
"Bars side by side at x = 1, 2, ...; infinite values are not drawn (Dynare marks them with a point on the axis)."
function _idp_bars(cols, labels)
    k = length(cols)
    colors = ("#2a78d6", "#eb6834", "#3a9d5d")
    Curve[Curve(eachindex(c) .+ (i - (k + 1) / 2) * 0.8 / k, [isfinite(v) ? v : NaN for v in c]; kind=:bar, color=colors[i], label=labels[i]) for (i, c) in enumerate(cols)]
end
"Points on the axis for the parameters in `at` (positions)."
_idp_marks(at, shift, color) = isempty(at) ? Curve[] : [Curve(at .+ shift, zeros(length(at)); kind=:scatter, color=color)]

"`[freq, x] = hist(y)`: ten bins between the smallest and the largest finite value (Octave's hist.m)."
function _idp_hist10(y)
    y = vec(Float64.(y)); fin = filter(isfinite, y)
    isempty(fin) && return zeros(10), collect(1.0:10)
    n, lo, hi = 10, minimum(fin), maximum(fin)
    x = lo != hi ? ((hi - lo) .* (1.0:2:2n-1) .+ 2n * lo) ./ 2n : collect(-4.0:5.0) .+ lo
    cut = (x[1:end-1] .+ x[2:end]) ./ 2
    Float64.(diff([0; [count(v -> v <= c, y) for c in cut]; count(!isnan, y)])), collect(x)
end

"The figures of one parameter vector (plot.m, SampleSize == 1)."
function _id_point_figures(names, mom, hess, rf, dyn, advanced::Bool, title::AbstractString, base::AbstractString, captions, tex_title)
    figs = Figure[]
    say(stem, what, label) = captions[stem] = ("$tex_title  - $what.", "$label:$(rstrip(title))")
    file = replace(title, " " => "_", "." => "")
    strength, prior = vec(Float64.(hess["ide_strength_dMOMENTS"])), vec(Float64.(hess["ide_strength_dMOMENTS_prior"]))
    ord = sortperm(strength; alg=MergeSort)
    n = length(strength)
    known = Set(Int.(vec(Float64.(hess["identified_parameter_indices"]))))
    zero_ = Set(Int.(vec(Float64.(hess["sensitivity_zero_pos"]))))
    score = first(hess["flag_score"]) != 0
    function panel(a, b, marks, head)
        both = !all(isnan, b)
        labels = ("relative to param value", "relative to prior std")
        cv = _idp_bars(both ? (_idp_log(a)[ord], _idp_log(b)[ord]) : (_idp_log(a)[ord],), labels)
        for (shift, which, color) in marks
            append!(cv, _idp_marks([i for (i, k) in enumerate(ord) if k in which], shift, color))
        end
        Panel("$head with $(score ? "asymptotic" : "moments") Information matrix (log-scale)", cv; xnames=names[ord])
    end
    marks = Any[]
    for (shift, v) in ((-0.2, strength), (0.2, prior))
        lv = _idp_log(v)
        push!(marks, (shift, Set(k for k in known if lv[k] == -Inf), "#d62a2a"), (shift, Set(k for k in known if lv[k] == Inf), "#9a9994"))
    end
    p1 = panel(strength, prior, marks, "Identification strength")
    d, dp = vec(Float64.(hess["deltaM"])), vec(Float64.(hess["deltaM_prior"]))
    marks = [(shift, Set(k for (k, x) in enumerate(_idp_log(v)) if isinf(x) && !(k in zero_)), "#9a9994") for (shift, v) in ((-0.2, d), (0.2, dp))]
    p2 = panel(d, dp, marks, "Sensitivity component")
    push!(figs, Figure("$(base)_ident_strength_$file", "$title - Identification using info from observables", 2, 1, [p1, p2]))
    say(figs[end].name, "Identification using info from observables", "ident")
    advanced || return figs
    sm, sr, sd = vec(Float64.(mom["si_dMOMENTSnorm"])), vec(Float64.(rf["si_dREDUCEDFORMnorm"])), vec(Float64.(dyn["si_dDYNAMICnorm"]))
    if all(isnan, [sm; sr; sd])
        println("\nIDENTIFICATION: Skipping sensitivity plot, because standard deviation of parameters is NaN, possibly due to the use of ML.")
    else
        cols = [_idp_share(sm), _idp_share(sr), [fill(NaN, length(sr) - length(sd)); _idp_share(sd)]]
        cv = _idp_bars([_idp_log(c[ord] .* 100) for c in cols], ("Moments", "Model", "LRE model"))
        push!(figs, Figure("$(base)_sensitivity_$file", "$title - Sensitivity plot", 1, 1, [Panel("Sensitivity bars using derivatives (log-scale)", cv; xnames=names[ord])]))
        say(figs[end].name, "Sensitivity plot", "sensitivity")
    end
    cosn, pars = mom["cosndMOMENTS"], mom["pars"]
    for j in axes(cosn, 2)
        X, Y, V = Float64[], Float64[], Float64[]
        for i in 1:n, k in vec(pars[i, j])
            isnan(k) && continue
            push!(X, k); push!(Y, i); push!(V, cosn[i, j])
        end
        push!(figs, Figure("$(base)_ident_collinearity_$(file)_$j", "$title - Collinearity patterns with $j parameter(s)", 1, 1,
                           [Panel("", [Curve(X, Y; y2=V, kind=:cells, color="#d62a2a")]; xnames=names, ynames=names)]))
        captions[figs[end].name] = ("$tex_title  - Collinearity patterns with $j parameter(s).", "collinearity:$(rstrip(title)):$(j)_pars")
    end
    F = _id_svd(Matrix{Float64}(hess["AHess"]))
    what = score ? "Information matrix" : "moments Information matrix"
    vec_panel(k) = Panel("Singular value $(_num2str(F.S[k]))", [Curve(1:n, abs.(F.V[:, k]); kind=:bar, color="#2a78d6")]; xnames=names)
    low = [vec_panel(n - j + 1) for j in 1:min(n, 4)]
    push!(figs, Figure("$(base)_ident_pattern_$(file)_1", "$title - Identification patterns ($what)" * (n < 5 ? "" : ": SMALLEST SV"), 4, 1, low))
    n >= 5 && push!(figs, Figure("$(base)_ident_pattern_$(file)_2", "$title - Identification patterns ($what): HIGHEST SV", 4, 1, [vec_panel(j - 4) for j in 5:min(n, 8)]))
    for (k, f) in enumerate(figs[end-(n >= 5):end]); captions[f.name] = ("$(f.title).", "ident_pattern:$file:$k"); end
    figs
end

"The figures of a Monte Carlo sample (plot.m, SampleSize > 1)."
function _id_sample_figures(names, params, mom, hess, rf, dyn, advanced::Bool, title::AbstractString, base::AbstractString, captions)
    N, n = size(params)
    ord = sortperm(vec(Float64.(hess["ide_strength_dMOMENTS"])); alg=MergeSort)
    mean_(a) = vec(sum(reshape(Float64.(a), N, :); dims=1)) ./ N
    cols = [_idp_share(mean_(mom["si_dMOMENTSnorm"]))]
    if advanced
        lre = _idp_share(mean_(dyn["si_dDYNAMICnorm"]))
        push!(cols, _idp_share(mean_(rf["si_dREDUCEDFORMnorm"])), [fill(NaN, n - length(lre)); lre])
    end
    figs = [Figure("$(base)_MC_sensitivity", "MC sensitivities", 1, 1,
                   [Panel("MC mean of sensitivity measures", _idp_bars([c[ord] for c in cols], ("Moments", "Model", "LRE model")); xnames=names[ord])])]
    captions[figs[1].name] = ("MC mean of sensitivity measures", "_MC_sensitivity")
    advanced || return figs
    panels = Panel[]
    for (word, ide) in (("model", rf), ("moments", mom), ("LRE model", dyn))
        c = vec(Float64.(ide["cond"]))
        f, x = _idp_hist10([v > 0 ? log10(v) : v == 0 ? -Inf : NaN for v in c])
        push!(panels, Panel("log10 of Condition number in the $word", [Curve(x, f; kind=:bar, color="#2a78d6")]))
    end
    push!(figs, Figure("$(base)_ident_COND", "MC Condition Number", 2, 2, panels))
    V, S = mom["V"], mom["S"]
    count_ = min(n, 8)
    half = (count_ + 1) ÷ 2
    function vec_panel(k)
        ms = [posterior_moments(abs.(Float64.(V[:, i, k])), 0.9) for i in 1:n]
        cv = [Curve(1:n, [q[2] for q in ms]; kind=:bar, color="#2a78d6")]
        for s in 1:2; push!(cv, Curve(1:n, [q[4][s] for q in ms]; kind=:dashed, color="#d62a2a")); end
        Panel("MEAN Singular value $(_num2str(sum(Float64.(S[:, k])) / size(S, 1)))", cv; xnames=names)
    end
    nv = size(V, 3)
    lead = "$title - MC Identification patterns (moments): "
    if n < 5
        push!(figs, Figure("$(base)_MC_ident_pattern_1", lead * "HIGHEST SV", count_, 1, [vec_panel(nv - j + 1) for j in 1:count_]))
    else
        push!(figs, Figure("$(base)_MC_ident_pattern_1", lead * "SMALLEST SV", half, 1, [vec_panel(nv - j + 1) for j in 1:half]))
        push!(figs, Figure("$(base)_MC_ident_pattern_2", lead * "HIGHEST SV", half, 1, [vec_panel(j - half) for j in half+1:count_]))
    end
    for (k, f) in enumerate(figs[3:end]); captions[f.name] = ("$(f.title).", "MC_ident_pattern:$k"); end
    figs
end

"The calls of `identification.plot` in run.m for the result `out` of `_id_run`."
function identification_figures(c::_IdCtx, out; captions=Dict{String,Tuple{String,String}}())
    figs = Figure[]
    point, extra, o = out[:point], out[:extra], c.opts
    names = String[c.prior_exist ? String(first(split(dynare_parameter_name(c.est, k), "; "))) : c.names[k] for k in eachindex(c.names)]
    base = c.m.name
    function ready(d, tag)
        mom, hess = get(d, "ide_moments_$tag", nothing), get(d, "ide_hess_$tag", nothing)
        (mom isa AbstractDict && !isempty(mom) && hess isa AbstractDict && haskey(hess, "ide_strength_dMOMENTS")) ? (mom, hess, d["ide_reducedform_$tag"], d["ide_dynamic_$tag"]) : nothing
    end
    found = ready(point, "point")
    if o["no_identification_strength"] == 0 && found !== nothing
        append!(figs, _id_point_figures(names, found..., o["advanced"] == 1, out[:label], base, captions, get(_ID_TITLES, out[:label], out[:label])))
    end
    hess = get(point, "ide_hess_point", nothing)
    if haskey(extra, "IDE_MOMENTS") && hess isa AbstractDict && haskey(hess, "ide_strength_dMOMENTS")
        append!(figs, _id_sample_figures(names, extra["pdraws"], extra["IDE_MOMENTS"], hess, extra["IDE_REDUCEDFORM"], extra["IDE_DYNAMIC"], o["advanced"] == 1, "MC sample ", base, captions))
    end
    for (tag, title) in (("max", "Draw with HIGHEST condition number"), ("min", "Draw with SMALLEST condition number"))
        found = ready(extra, tag)
        found === nothing || append!(figs, _id_point_figures(names, found..., true, title, base, captions, title))
    end
    figs
end

"Make and deliver the figures of one identification command, with the TeX loaders that plot.m writes for eps files under options_.TeX."
function _id_emit_figures!(ws, c::_IdCtx, out)
    captions = Dict{String,Tuple{String,String}}()
    old = get(ws.options_, "graph_format", nothing)
    haskey(c.raw, "graph_format") && (ws.options_["graph_format"] = _mval(c.raw["graph_format"]))         # options_ident.graph_format: this command only
    try
        figs = identification_figures(c, out; captions=captions)
        _emit_figures!(ws, figs; sub="identification")
        gf = _graph_format_option(ws)
        (c.tex && _plots_on(ws) && !_optb(ws, "nograph", false) && "eps" in lowercase.(gf isa AbstractString ? [gf] : gf)) || return
        dir = output_folder(c.m, "identification")
        for f in figs
            haskey(captions, f.name) || continue
            cap, lab = captions[f.name]
            write(joinpath(dir, f.name * ".tex"), "% TeX eps-loader file generated by identification.plot.m (Dynare).\n% " * _tex_datestr() * "\n\n\\begin{figure}[H]\n\\centering \n" *
                "\\includegraphics[width=0.8\\textwidth]{$(c.m.name)/identification/$(f.name)}\n\\caption{$cap}\\label{Fig:$lab}\n\\end{figure}\n\n% End Of TeX file. \n")
        end
    finally
        haskey(c.raw, "graph_format") && (old === nothing ? delete!(ws.options_, "graph_format") : (ws.options_["graph_format"] = old))
    end
    nothing
end
