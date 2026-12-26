# Bayesian comparison of estimated models: the `model_comparison` statement and the same from Julia.
# Ported from Dynare 7.2's matlab/estimation/model_comparison.m (Copyright (C) 2007-2023 Dynare Team, GPL-3+) and pydyn/results_post.py.

"""
    model_comparison(log_marginal_densities; priors=nothing, names=nothing) -> NamedTuple

Posterior probabilities of models from their log marginal data densities (`model_comparison.m`), one entry per model: `prior` (rescaled to sum to
one), `log_marginal_density`, `bayes_ratio` (against the first model; with `priors` Dynare reports the prior-weighted ratio under this name),
`posterior_odds_ratio` and `posterior_model_probability`, with `names`.
"""
function model_comparison(log_marginal_densities::AbstractVector{<:Real}; priors=nothing, names=nothing)
    mld = Float64.(log_marginal_densities)
    n = length(mld)
    n == 0 && throw(ArgumentError("model_comparison: no model is given"))
    prior = priors === nothing ? fill(1.0 / n, n) : Float64.(collect(priors))
    length(prior) == n || throw(ArgumentError("model_comparison: one prior probability per model is needed"))
    abs(sum(prior) - 1) > 1e-6 && (prior = prior ./ sum(prior))
    lmpd = _glog.(prior) .+ mld
    elmpd = _gexp.(lmpd .- maximum(lmpd))
    odds = _gexp.(lmpd .- lmpd[1])
    (names=names === nothing ? ["model $i" for i in 1:n] : String.(collect(names)), prior=prior, log_marginal_density=mld,
     bayes_ratio=priors === nothing ? _gexp.(mld .- mld[1]) : odds, posterior_odds_ratio=odds, posterior_model_probability=elmpd ./ sum(elmpd))
end

"The name of a model without its folder and `.mod`/`.dyn` (get_short_names in model_comparison.m)."
_mc_short(name) = String(last(split(replace(replace(name, r"\.(mod|dyn)$" => ""), '\\' => '/'), '/')))

"""
    model_comparison!([ws,] models; priors=nothing, marginal_density=nothing)

The `model_comparison` command: the posterior probabilities of `models` (names of .mod files without extension) from the log marginal densities in
`ws.oo_` for the model of `ws`, and in `<model>/Output/<model>_results.mat` next to the .mod file for the others. `marginal_density` is `"laplace"`
(default) or `"modifiedharmonicmean"` and stays in `options_.mc_marginal_density`, as in Dynare. Results: `oo_.Model_Comparison.<model>`.
"""
function model_comparison!(ws::DynareWorkspace, models; priors=nothing, marginal_density=nothing)
    names = String.(collect(models))
    isempty(names) && throw(ModelError("model_comparison: no model is listed"))
    marginal_density === nothing || (ws.options_["mc_marginal_density"] = String(marginal_density))
    given = _optf(ws, "mc_marginal_density", "laplace")
    kind, title, what = lowercase(string(given)) == "laplace" ? ("LaplaceApproximation", "Model Comparison (based on Laplace approximation)", "Laplace approximation") :
        lowercase(string(given)) == "modifiedharmonicmean" ? ("ModifiedHarmonicMean", "Model Comparison (based on Modified Harmonic Mean Estimator)", "modified harmonic mean estimate") :
        throw(ModelError("model_comparison: marginal_density=$given is neither laplace nor modifiedharmonicmean"))
    m = ws.model
    shorts = _mc_short.(names)
    pr = priors === nothing ? nothing : Float64.(collect(priors))
    pr !== nothing && abs(sum(pr) - 1) > 1e-6 && !all(==(1), pr) &&
        warn_once(m, "model_comparison:: The user supplied prior distribution over models is improper; it is rescaled")
    mld = zeros(length(names))
    for (i, name) in enumerate(names)
        oo = if shorts[i] == m.name
            ws.oo_
        else
            # Dynare builds '<m>/Output<m>_results.mat', without a separator, when the name carries its extension
            stem = replace(name, r"\.(mod|dyn)$" => "")
            rel = stem == name ? joinpath(name, "Output", name * "_results.mat") : joinpath(stem, "Output" * stem * "_results.mat")
            path = joinpath(m.mod_dir, rel)
            isfile(path) || throw(ModelError("model_comparison: Unable to find file '$rel': run the estimation of $name first" *
                                             (stem == name ? "" : " (Dynare looks there when the name has an extension: write $stem)")))
            mat_read(path)["oo_"]
        end
        md = haskey(oo, "MarginalDensity") ? oo["MarginalDensity"] : nothing
        v = md !== nothing && !(md isa AbstractArray) && haskey(md, kind) ? md[kind] : nothing
        if v === nothing                          # Dynare says why and returns: no oo_.Model_Comparison, the run goes on
            @warn haskey(oo, "mle_mode") ? "model_comparison: model comparison is a Bayesian approach and does not support models estimated with ML" :
                                           "model_comparison: the $what of model $name was not found"
            return ws
        end
        mld[i] = Float64(v isa AbstractArray ? v[1] : v)
    end
    r = model_comparison(mld; priors=pr, names=shorts)
    rows = Pair{String,Vector{Float64}}["Prior" => r.prior, "Log_Marginal_Density" => r.log_marginal_density, "Bayes_Ratio" => r.bayes_ratio]
    pr === nothing && push!(rows, "Posterior_Odds_Ratio" => r.posterior_odds_ratio)
    push!(rows, "Posterior_Model_Probability" => r.posterior_model_probability)
    M = get(ws.oo_, "Model_Comparison", nothing)
    M isa MStruct || (M = MStruct(); ws.oo_.Model_Comparison = M)
    for (i, s) in enumerate(shorts)
        haskey(M, s) || (M[s] = MStruct())
        for (field, x) in rows
            M[s][field] = x[i]
        end
    end
    labels = [k == "Prior" ? "Priors" : replace(k, "_" => " ") for (k, _) in rows]
    values = permutedims(reduce(hcat, [x for (_, x) in rows]))
    heads = vcat("Model", shorts)
    _df_dyntable(ws.options_, title, Cell(Any[heads...]), Cell(Any[labels...]), values, 0, 15, 6)
    if _df_flag(ws.options_, "TeX") && !_df_flag(ws.options_, "noprint")
        dyn_latex_table(m, title, "model_comparison" * kind, replace.(heads, "_" => "\\_"), replace.(labels, " " => "\\ "), values, 0, 16, 6;
                        caller="model_comparison")
    end
    ws
end
model_comparison!(models; kw...) = model_comparison!(_current(), models; kw...)

"The `model_comparison` statement: every model has a prior (1 unless the file gives one)."
function _model_comparison_statement!(ws, st)
    entries = get_or(st, "filename_list", Any[])
    entries isa AbstractDict && (entries = Any[entries])
    model_comparison!(ws, String[String(e["name"]) for e in entries]; priors=Float64[_num_of(e["prior"]) for e in entries])
end
