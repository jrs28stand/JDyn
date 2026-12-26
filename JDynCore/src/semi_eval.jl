# This file is part of JDyn.
#
# It follows matlab/+equation/evaluate.m and matlab/plot_contributions.m of Dynare 7.2 (Copyright (C) 2016-2026 Dynare Team, GPL-3.0-or-later) and
# pydyn/semistructural/{equation, contributions, host}.py, their translation in pydyn (GPL-3.0-or-later); modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.
#
# `equation.evaluate`, `plot_contributions`, and the tools of semi_*.jl as MATLAB lines and Julia code call them.
#
# Dynare makes a MATLAB expression of the right-hand side and evaluates it; so does JDyn, in its interpreter, with the variables as dseries.

"The value of the expression `text` with these variables: a dseries on the periods of `like`."
function _ss_expression(c::SemiRun, text, vars::Dict{String,Any}, like::SemiSeries, what)
    I = Interp(c.m.mod_dir, c.h)
    v = try
        body, funcs = mparse(String(text))
        isempty(funcs) && length(body) == 1 && body[1] isa ExprStmt || merr("parse error in '$text'")
        sc = Scope(vars)
        push!(I.scope_stack, sc)
        ev(I, body[1].e, sc)
    catch e
        e isa ParseError && merr("parse error in '$text'")
        mt = e isa Unsupported ? match(r"^unknown function or variable '(\w+)'", e.msg) : nothing
        mt === nothing ? rethrow() : merr("'$(mt[1])' undefined")
    end
    v isa MDseries || merr("$what is not a time series")
    s = _ss_series(v)
    s.init == like.init && _ss_nobs(s) == _ss_nobs(like) || merr("$what does not cover the periods of the data")
    s.data[:, 1]
end
_ss_vars(s::SemiSeries, names) = Dict{String,Any}(n => _ss_object(_ss_column(s, n)) for n in names)

# ---------------------------------------------------------------------------------------------- equation.evaluate
const _SS_LEFT = [r"^log\((\w+)\)$" => ["exp"], r"^diff\((\w+)\)$" => ["cumsum"], r"^diff\(log\((\w+)\)\)$" => ["cumsum", "exp"],
                  r"^diff\(diff\((\w+)\)\)$" => ["cumsum", "cumsum"], r"^diff\(diff\(log\((\w+)\)\)\)$" => ["cumsum", "cumsum", "exp"]]

"The right-hand side as evaluate.m prepares it: unknown variables are 0, a residual that is only there for the estimation is gone."
function _ss_prepare(c::SemiRun, rhs, enames, xnames, known)
    known_as(n) = "ds(range).$n"
    simulation = _ss_simulation_exo(c.m)
    for n in enames
        rhs = n in known ? _ss_word_replace(rhs, n, known_as(n)) : replace(rhs, Regex("\\b(?:$n\\(-*\\d\\)|$n(?!\\w))") => "0")
    end
    for n in xnames
        rhs = if simulation === nothing || n in simulation
            _ss_word_replace(rhs, n, n in known ? known_as(n) : "0")
        else
            _ss_without_residual(c, rhs, n, replace(rhs, Regex(" *\\+ *$n") => ""))
        end
    end
    rhs
end

function _equation_evaluate(c::SemiRun, ds::MDseries, eqtags::Vector{String}, first, last, json)
    json === nothing && (json = _ss_json(c))
    eqs = _ss_aslist(json["model"])
    P = _semi_params(c.h)
    for tag in eqtags
        data = _ss_series(ds)
        a, b = something(first, data.init), something(last, _ss_last(data))
        entry = _ss_by_tags(eqs, [tag])[1]
        lhs, rhs = String(entry["lhs"]), String(entry["rhs"])
        pnames, enames, xnames = _ss_symbols(c.m, lhs, rhs)
        transf = String[]
        if !(lhs in enames)
            length(_ss_words(lhs)) == 1 || merr("It is not possible to have an expression with more than one variable on the LHS ($lhs).")
            k = findfirst(p -> occursin(p[1], lhs), _SS_LEFT)
            k === nothing && merr("Cannot proceed with provided LHS ($lhs in $tag)")
            transf, lhs = _SS_LEFT[k][2], String(match(_SS_LEFT[k][1], lhs)[1])
        end
        occursin(Regex("\\b$lhs\\b"), rhs) && merr("RHS cannot contain LHS variable ($lhs in $tag)")
        rhs = _ss_prepare(c, rhs, enames, xnames, data.names)
        # Dynare evaluates on the range alone; corrected: on enough of the data around it, then cut
        number(rx) = sum((parse(Int, x[1]) for x in eachmatch(rx, rhs)); init=0)
        from = max(data.init, a - number(r"\(\s*-\s*(\d+)\s*\)") - length(collect(eachmatch(r"\bdiff\(", rhs))))
        to = min(_ss_last(data), b + number(r"\)\.?\w*\(\s*\+?\s*(\d+)\s*\)"))
        if (from < a || to > b) && dynare_bug("evaluate-lags-cut", c.rep)
            from, to = a, b
        end
        _ss_period(data, a, b)                                                # the range has to be in the data
        used = _ss_period(data, from, to)
        rhs = replace(rhs, "ds(range)." => "")
        vars = _ss_vars(used, filter(in(data.names), _ss_union(enames, xnames)))
        for n in pnames
            vars[n] = parse(Float64, _ss_num16(P[c.m.ip[n]]))                  # evaluate.m writes the values with 16 digits
        end
        r = _ss_expression(c, rhs, vars, used, "dseries::subsasgn: the right-hand side of $tag")
        r = r[Int(a - from)+1:Int(b - from)+1]
        y = _ss_level(data, lhs, transf, r, a)
        ds = ds_merge(ds, _pe_new_ds(reshape(y, :, 1), [lhs], a, data.freq), true)
    end
    ds, json
end

"The left-hand variable from the value `r` of its transformation from period `a` on."
function _ss_level(data::SemiSeries, name, transf, r::Vector{Float64}, a::Float64)
    isempty(transf) && return r
    transf == ["exp"] && return _ss_exp.(r)
    j = findfirst(==(name), data.names)
    j === nothing && merr("dseries::subsref: variable $name is not in the dseries")
    function at(t)
        t < data.init && merr("dseries::subsref: Indices are out of bounds! Subsample cannot start before $(_ss_date(data.init, data.freq)).")
        t > _ss_last(data) && merr("dseries::subsref: Indices are out of bounds! Subsample cannot end after $(_ss_date(_ss_last(data), data.freq)).")
        data.data[Int(t - data.init)+1, j]
    end
    n = length(r)
    if transf == ["cumsum"]                                                    # added up over the range; the others start each period from the data
        y, s = copy(r), 0.0
        for t in something(findfirst(!isnan, r), 1):n
            s += r[t]
            y[t] = s
        end
        return y .+ at(a - 1)
    end
    transf == ["cumsum", "cumsum"] && return Float64[2 * at(a + t - 2) - at(a + t - 3) + r[t] for t in 1:n]
    length(transf) == 2 && return Float64[_ss_exp(_ss_log(at(a + t - 2)) + r[t]) for t in 1:n]
    lg(t) = (x = at(t); x < 0 ? _cplx() : _ss_log(x))
    Float64[_ss_exp(2 * lg(a + t - 2) - lg(a + t - 3) + r[t]) for t in 1:n]
end

# ---------------------------------------------------------------------------------------------- plot_contributions
"`(contribution, names, figure)`: the total difference and the contribution of each variable in columns."
function _plot_contributions(c::SemiRun, name::String, ds1::MDseries, ds0::MDseries)
    eqs = _ss_aslist(_ss_json(c)["model"])
    any(e -> _ss_tag(e, "name") == name, eqs) || merr("There is no equation named as $(name)!")
    entry = _ss_by_tags(eqs, [name])[1]
    lhs, rhs = String(entry["lhs"]), String(entry["rhs"])
    words = unique!(String[w for w in split(rhs, r"log\(|diff\(|adl\(|exp\(|[-+*/^()]"; keepempty=false) if !_ss_allpunct(w)])
    pnames, vnames = sort!(filter(w -> haskey(c.m.ip, w), words)), sort!(filter(w -> !haskey(c.m.ip, w), words))
    if any(v -> occursin(Regex("$(_ss_rx(v))\\(\\d+\\)"), rhs), vnames)
        dynare = dynare_bug("contributions-lead-message", c.rep) ? " (Dynare stops here with ''lineno' undefined')" : ""
        merr("plot_contributions: you cannot have leads in equation $lhs = $rhs$dynare")
    end
    d1, d0 = _ss_series(ds1), _ss_series(ds0)
    params = Dict{String,Float64}(p => _semi_params(c.h)[c.m.ip[p]] for p in pnames)
    places = (Int[], Int[])                                                    # [b, e] = regexp(...) for the last variable
    text = rhs
    for v in vnames
        v in d1.names || merr("Variable $v is not available in the first dseries (actual paths)!")
        v in d0.names || merr("Variable $v is not available in the second dseries (baseline paths)!")
        m = collect(eachmatch(Regex("(?<!\\w)$(_ss_rx(v))(?!\\w)"), text))
        places = [x.offset for x in m], [x.offset + length(x.match) - 1 for x in m]
        text = _ss_word_replace(text, v, "ds.$v")
    end
    d1.init == d0.init && _ss_nobs(d1) == _ss_nobs(d0) ||
        merr("plot_contributions: the two dseries must cover the same periods (Dynare stops on nonconformant arguments)")
    # plot_contributions.m gives the parameters the names of its own workspace and then uses b, e, i and j itself
    clobbered = filter(in(pnames), ["b", "e", "i", "j"])
    isempty(clobbered) || dynare_bug("contributions-parameter-names", c.rep) || empty!(clobbered)
    isempty(clobbered) || @warn "plot_contributions: as in Dynare the parameter(s) $(join(clobbered, ", ")) of equation $name are overwritten by variables of plot_contributions.m, so the contributions are wrong; rename them (docs/SEMI_STRUCTURAL.md)"
    first_, base = _ss_vars(d1, vnames), _ss_vars(d0, vnames)
    function value(vars, i)
        vars = merge(vars, Dict{String,Any}(params))
        for n in clobbered
            v = n == "i" ? [i] : n == "j" ? [1] : n == "b" ? places[1] : places[2]
            length(v) == 1 || merr("plot_contributions: nonconformant arguments (Dynare's parameter $n holds $(length(v)) character positions)")
            vars[n] = Float64(v[1])
        end
        _ss_expression(c, rhs, vars, d1, "the right-hand side of the equation")
    end
    C = zeros(_ss_nobs(d1), length(d1.names) + 1)
    rhs0 = value(base, length(vnames))
    C[:, 1] = value(first_, length(vnames)) .- rhs0
    for (i, v) in enumerate(vnames)
        C[:, i+1] = value(merge(base, Dict{String,Any}(v => first_[v])), i) .- rhs0
    end
    fig = _ss_contribution_figure(c.m, name, lhs, vnames, C)
    c.ws === nothing || _emit_figures!(c.ws, [fig])
    (contribution=C, names=vnames, figure=fig)
end

"The figure of plot_contributions.m: the contributions as stacked bars, positive and negative ones apart, the total difference as a line."
function _ss_contribution_figure(m::Model, name, lhs, vnames, C)
    x, cols = 1.0:size(C, 1), _decomp_colors(length(vnames))
    curves = Curve[Curve(x, C[:, i+1]; kind=:bar, color=cols[i], label=v) for (i, v) in enumerate(vnames)]
    push!(curves, Curve(x, C[:, 1]; kind=:line, color="#ff0000", label=lhs))
    Figure("$(m.name)_contributions_$(replace(name, r"\W" => "_"))", String(lhs), 1, 1, [Panel("Decomposition of $lhs", curves; zeroline=true)];
           legend=vcat([(v, cols[i]) for (i, v) in enumerate(vnames)], (String(lhs), "#ff0000")))
end

# ---------------------------------------------------------------------------------------------- from Julia
"""
    dseries(data, first_period, names)      dseries(data, first_period)      dseries(file)

A dseries for the semi-structural tools (`JDyn.dseries([1.0 2.0; 3.0 4.0], "2000Q1", ["y", "x"])`, or of a .csv, .mat, .m or .xlsx file).
"""
dseries(file::AbstractString) = _as_run(() -> ds_ctor(Interp(pwd()), Any[String(file)]))
dseries(data::AbstractVecOrMat{<:Real}, init, names=nothing) =
    ds_ctor(nothing, Any[Matrix{Float64}(reshape(data, size(data, 1), :)), init, (names === nothing ? () : (_namecell(names),))...])
"The dates from `first` to `last` (`JDyn.dates(\"2000Q1\", \"2004Q4\")`), or one date."
dates(first::AbstractString, last::AbstractString=first) = dates_colon(as_dates(first), as_dates(last))
_as_run(f) = (old = ALLOW_RANDOM[]; ALLOW_RANDOM[] = true; try f() finally ALLOW_RANDOM[] = old end)
_ss_dates(::Nothing) = nothing
_ss_dates(d::MDates) = isempty(d.time) ? nothing : d
_ss_dates(d::AbstractString) = as_dates(d)
_ss_day(d) = (d = _ss_dates(d); d === nothing ? nothing : d.time[1])
_ss_wanted(::Nothing) = nothing
_ss_wanted(x) = isempty(x) ? nothing : all(v -> v isa AbstractString, x) ? String[String(v) for v in x] :
    Vector{String}[v isa AbstractString ? merr("every entry of param_names must be a cellstr") : String[String(w) for w in v] for v in x]
_ss_nested(x) = (w = _ss_wanted(x); w isa Vector{String} ? merr("every entry of param_names must be a cellstr") : w)

"""
    dyn_ols(ws, ds; fitted_names=nothing, eqtags=[], model_name=nothing, param_names=nothing, ds_range=nothing, update_params=true) -> ds

Ordinary least squares, one equation at a time (Dynare's `dyn_ols`; docs/SEMI_STRUCTURAL.md), on the workspace `ws` of a finished run. Returns the data
with the fitted values; fills `ws.oo_.ols.<equation>`, updates `ws.M_.params` and writes `<fname>/model/ols/<equation>-{declare,initialize}.inc`.
"""
dyn_ols(ws, ds::MDseries; fitted_names=nothing, eqtags=String[], model_name=nothing, param_names=nothing, ds_range=nothing, update_params::Bool=true) =
    _ss_with(c -> _dyn_ols(c, ds, fitted_names, _ss_taglist(eqtags), model_name, _ss_nested(param_names), _ss_dates(ds_range), update_params), ws)
"""
    sur(ws, ds; param_names=nothing, eqtags=[], model_name=nothing, noniterative=false, ds_range=nothing) -> ds

Seemingly unrelated regressions, feasible GLS (Dynare's `sur`): `ws.oo_.sur.<model_name>`, `ws.M_.params`, `ws.M_.Sigma_e`.
"""
sur(ws, ds::MDseries; param_names=nothing, eqtags=String[], model_name=nothing, noniterative::Bool=false, ds_range=nothing) =
    _ss_with(c -> _sur(c, ds, _ss_wanted(param_names), _ss_taglist(eqtags), model_name, noniterative, _ss_dates(ds_range), false), ws)
"    pooled_ols(ws, ds, param_common, param_regex; overlapping_dates=false, eqtags=[], model_name=nothing, param_names=[], ds_range=nothing)\n\nPooled OLS over the equations of several countries: `ws.oo_.pooled_ols.<model_name>`."
pooled_ols(ws, ds::MDseries, param_common=String[], param_regex=String[]; overlapping_dates::Bool=false, eqtags=String[], model_name=nothing, param_names=String[], ds_range=nothing) =
    _ss_with(c -> _pooled_ols(c, ds, _ss_taglist(param_common), _ss_taglist(param_regex), overlapping_dates, _ss_taglist(eqtags), model_name, _ss_taglist(param_names), _ss_dates(ds_range)), ws)
"    pooled_fgls(ws, ds, param_common, param_regex; eqtags=[], model_name=nothing, param_names=[], ds_range=nothing)\n\nPooled feasible GLS: `ws.oo_.pooled_fgls.<model_name>`."
pooled_fgls(ws, ds::MDseries, param_common, param_regex; eqtags=String[], model_name=nothing, param_names=String[], ds_range=nothing) =
    _ss_with(c -> _pooled_fgls(c, ds, _ss_taglist(param_common), _ss_taglist(param_regex), _ss_taglist(eqtags), model_name, _ss_taglist(param_names), _ss_dates(ds_range)), ws)
_ss_square(x) = x isa Real ? fill(Float64(x), 1, 1) : Matrix{Float64}(x)
"""
    olsgibbs(ws, ds, eqtag, beta0, V0, s2, nu, ndraws; discarddraws=0, thin=1, fitted_names=nothing, model_name=eqtag, param_names=nothing, ds_range=nothing) -> ds

Bayesian linear regression of one equation by Gibbs sampling (Dynare's `olsgibbs`): `ws.oo_.olsgibbs.<model_name>`; `ws.M_.params` get the posterior means.
"""
olsgibbs(ws, ds::MDseries, eqtag::AbstractString, beta0, V0, s2::Real, nu::Real, ndraws::Real; discarddraws=nothing, thin=nothing, fitted_names=nothing, model_name=nothing,
         param_names=nothing, ds_range=nothing) =
    _ss_with(c -> _olsgibbs(c, ds, String(eqtag), Float64.(vec(collect(beta0))), _ss_square(V0), s2, nu, ndraws, discarddraws, thin, fitted_names, model_name,
                            _ss_wanted(param_names), _ss_dates(ds_range)), ws)
"""
    surgibbs(ws, ds, param_names, beta0, A, ndraws; discarddraws=0, thin=1, eqtags=[], model_name=nothing) -> ds

Gibbs sampling of a seemingly unrelated regression (Dynare's `surgibbs`): `ws.oo_.surgibbs.<model_name>`; `ws.M_.params` get the posterior means.
"""
surgibbs(ws, ds::MDseries, param_names, beta0, A, ndraws::Real; discarddraws=nothing, thin=nothing, eqtags=String[], model_name=nothing) =
    _ss_with(c -> _surgibbs(c, ds, _ss_taglist(param_names), Float64.(vec(collect(beta0))), _ss_square(A), ndraws, discarddraws, thin, _ss_taglist(eqtags), model_name), ws)
"""
    cherrypick(ws, infile, outfold, eqtags; noresids=true, json=nothing, substitutetarget=false, donotpicktarget=false)

Write the equations `eqtags` to the folder `outfold` (Dynare's `cherrypick`): model.inc, parameters.inc, endogenous.inc, exogenous.inc, parameter-values.inc.
"""
cherrypick(ws, infile, outfold, eqtags; noresids::Bool=true, json=nothing, substitutetarget::Bool=false, donotpicktarget::Bool=false) =
    _ss_with(c -> _cherrypick(c, String(infile), String(outfold), _ss_taglist(eqtags), noresids, json, substitutetarget, donotpicktarget), ws)
"    aggregate(ws, file, folders; options=[], rootfolder=\"\")\n\nPut folders written by `cherrypick` together into a new .mod file (Dynare's `aggregate`)."
aggregate(ws, file, folders; options=String[], rootfolder="") =
    _ss_with(c -> _aggregate(c, String(file), _ss_taglist(options), String(rootfolder), _ss_taglist(folders)), ws)
"    equation_evaluate(ws, ds, eqtags; first=nothing, last=nothing) -> ds\n\nThe right-hand sides of equations on the data `ds` (Dynare's `equation.evaluate`), stored as the left-hand variables."
equation_evaluate(ws, ds::MDseries, eqtags; first=nothing, last=nothing) =
    _ss_with(c -> _equation_evaluate(c, ds, _ss_taglist(eqtags), _ss_day(first), _ss_day(last), nothing)[1], ws)
"""
    plot_contributions(ws, equation, ds1, ds0) -> (contribution, names, figure)

The difference between the right-hand side of an equation on the paths `ds1` and on the baseline `ds0`, split between its variables (Dynare's
`plot_contributions`): the total in the first column of `contribution`, then one column for each of `names`.
"""
plot_contributions(ws, equation::AbstractString, ds1::MDseries, ds0::MDseries) = _ss_with(c -> _plot_contributions(c, String(equation), ds1, ds0), ws)

# ---------------------------------------------------------------------------------------------- from MATLAB lines
_ss_none(a, i) = length(a) < i || _is00(a[i]) || (a[i] isa Cell && isempty(a[i].items)) || (a[i] isa AbstractString && isempty(a[i]))
"Argument `i` through `f`, `default` where it is not given or empty."
_ss_arg(f, a, i, default=nothing) = _ss_none(a, i) ? default : f(a[i])
_ss_ds(a, msg) = !isempty(a) && a[1] isa MDseries ? a[1] : merr(msg)
_ss_strings(msg) = x -> x isa Cell && all(v -> v isa AbstractString, x.items) ? String[String(v) for v in x.items] : merr(msg)
_ss_string(msg) = x -> x isa AbstractString ? String(x) : merr(msg)
const _SS_EQTAGS = "eqtags not passed correctly"
_ss_matlab_tags(x) = x isa AbstractString ? [String(x)] : _ss_strings(_SS_EQTAGS)(x)
_ss_number(x) = is_num(x) ? scalar(x, "argument") : merr("the argument must be a number")
_ss_matlab_dates(x) = x isa MDates ? x : merr("the range of dates must be a dates object")
_ss_logical(msg) = x -> x isa Bool ? x : merr(msg)
"The Nx2 or Nx3 cell array of fitted names."
_ss_matlab_fitted(msg) = function (x)
    x isa Cell && x.shape[2] in (2, 3) || merr(msg)
    map(1:x.shape[1]) do i
        r = Any[x[i, j] for j in 1:x.shape[2]]
        length(r) == 3 && r[3] isa Handle && r[3].name !== nothing && (r[3] = r[3].name)
        length(r) == 3 && r[3] isa Handle && throw(Unsupported("the transformation of a fitted value given as an anonymous function", "function"))
        length(r) == 3 && _is00(r[3]) && (r[3] = nothing)
        r
    end
end
"param_names of dyn_ols: one cell of names per equation."
function _ss_matlab_nested(x)
    x isa Cell || merr("The 5th argument, if provided, must be a cell of the same length as the eqtags argument")
    Vector{String}[_is00(v) ? String[] : _ss_strings("every entry of param_names must be a cellstr")(v) for v in x.items]
end
_ss_count_args(a, lo, hi, msg) = lo <= length(a) <= hi || merr(msg)
_ss_out(v, nout) = nout == 0 ? Any[] : Any[v]
_ss_vecarg(x, msg) = is_num(x) && (isscal(x) || min(size(x)...) == 1) ? Float64.(vec(farr(x))) : merr(msg)

"The JSON of the model as MATLAB holds it after loadjson_, and back."
_ss_to_matlab(v::AbstractDict) = MStruct(Pair{String,Any}[String(k) => _ss_to_matlab(x) for (k, x) in v])
_ss_to_matlab(v::AbstractVector) = Cell(Any[_ss_to_matlab(x) for x in v], (length(v), 1))
_ss_to_matlab(v::Real) = v isa Bool ? v : Float64(v)
_ss_to_matlab(v) = v === nothing ? zeros(0, 0) : String(v)
_ss_from_matlab(v::MStruct) = JSON.Object{String,Any}(k => _ss_from_matlab(v[k]) for k in keys(v))
_ss_from_matlab(v::Cell) = Any[_ss_from_matlab(x) for x in v.items]
_ss_from_matlab(v) = v
_ss_json_arg(x) = x isa MStruct ? _ss_from_matlab(x) : merr("the JSON argument must be the structure that cherrypick or equation.evaluate returned")

"A dseries given as such, or by the name of a variable of the caller (`plot_contributions eq ds1 ds0`)."
function _ss_named_series(I, x, which)
    x isa MDseries && return x
    x isa AbstractString || merr("plot_contributions:: $which input argument must be a dseries object!")
    v = getvar(I, I.scope_stack[end], String(x))
    v === MISSING_ && merr("plot_contributions:: $x is unknown!")
    v isa MDseries ? v : merr("plot_contributions:: $x is not a dseries object!")
end

function _register_semi_tools!()
    bi!("dyn_ols") do I, a, nout
        _ss_count_args(a, 1, 7, "dyn_ols() takes between 1 and 7 arguments")
        ds = _ss_ds(a, "dyn_ols: the first argument must be a dseries")
        fitted = _ss_arg(_ss_matlab_fitted("dyn_ols: the second argument must be an Nx2 or Nx3 cell array"), a, 2)
        tags = _ss_arg(_ss_matlab_tags, a, 3, String[])
        names = _ss_arg(_ss_strings("The length of the 4th argument must be a cellstr with length equal to the number of equations estimated"), a, 4)
        wanted, range = _ss_arg(_ss_matlab_nested, a, 5), _ss_arg(_ss_matlab_dates, a, 6)
        update = _ss_arg(truth, a, 7, true)
        _ss_out(_ss_with(c -> _dyn_ols(c, ds, fitted, tags, names, wanted, range, update), I), nout)
    end
    bi!("sur") do I, a, nout
        _ss_count_args(a, 1, 6, "function takes between 1 and 6 arguments")
        ds = _ss_ds(a, "The first argument must be a dseries")
        wanted = _ss_arg(_ss_strings("the 2nd argument must be a cellstr"), a, 2)
        tags = _ss_arg(_ss_matlab_tags, a, 3, String[])
        name = length(a) < 4 ? nothing : _ss_string("the fourth argument, if passed, must be a string")(a[4])
        once = length(a) < 5 ? false : _ss_logical("the fifth argument, if passed, must be a boolean")(a[5])
        range = _ss_arg(_ss_matlab_dates, a, 6)
        _ss_out(_ss_with(c -> _sur(c, ds, wanted, tags, name, once, range, length(a) == 1), I), nout)
    end
    bi!("pooled_ols") do I, a, nout
        _ss_count_args(a, 1, 8, "Incorrect number of arguments")
        ds = _ss_ds(a, "The first argument must be a dseries")
        common, regex = _ss_arg(_ss_strings("The second argument must be a cellstr"), a, 2, String[]), _ss_arg(_ss_strings("The third argument must be a cellstr"), a, 3, String[])
        overlapping = length(a) < 4 ? false : _ss_logical("The fourth argument must be a bool")(a[4])
        tags, name = _ss_arg(_ss_matlab_tags, a, 5, String[]), _ss_arg(_ss_string("The 7th argument must be a valid string"), a, 6)
        wanted, range = _ss_arg(_ss_strings("The 7th argument, if provided, must be a cellstr"), a, 7, String[]), _ss_arg(_ss_matlab_dates, a, 8)
        _ss_with(c -> _pooled_ols(c, ds, common, regex, overlapping, tags, name, wanted, range), I)
        Any[]
    end
    bi!("pooled_fgls") do I, a, nout
        _ss_count_args(a, 1, 7, "Incorrect number of arguments")
        ds = _ss_ds(a, "The first argument must be a dseries")
        common, regex = _ss_arg(_ss_strings("The second argument must be a cellstr"), a, 2, String[]), _ss_arg(_ss_strings("The third argument must be a cellstr"), a, 3, String[])
        tags, name = _ss_arg(_ss_matlab_tags, a, 4, String[]), _ss_arg(_ss_string("The 7th argument must be a valid string"), a, 5)
        wanted, range = _ss_arg(_ss_strings("The 7th argument, if provided, must be a cellstr"), a, 6, String[]), _ss_arg(_ss_matlab_dates, a, 7)
        _ss_with(c -> _pooled_fgls(c, ds, common, regex, tags, name, wanted, range), I)
        Any[]
    end
    bi!("olsgibbs") do I, a, nout
        _ss_count_args(a, 7, 13, "Incorrect number of arguments")
        ds = _ss_ds(a, "The 1st argument must be a dseries")
        tag, prior = _ss_string("The 2nd argument must be a string")(a[2]), _ss_vecarg(a[3], "The 3rd argument must be a vector")
        V0, s2, nu, ndraws = Matrix{Float64}(farr(a[4])), _ss_number(a[5]), _ss_number(a[6]), _ss_number(a[7])
        discard, thin = _ss_arg(_ss_number, a, 8), _ss_arg(_ss_number, a, 9)
        fitted = _ss_arg(_ss_matlab_fitted("The 10th argument must be an Nx2 or Nx3 cell array"), a, 10)
        name = length(a) < 11 ? nothing : _ss_string("The 11th argument must be a valid string")(a[11])
        wanted, range = _ss_arg(_ss_strings("The 12th argument, if provided, must be a cellstr"), a, 12), _ss_arg(_ss_matlab_dates, a, 13)
        _ss_out(_ss_with(c -> _olsgibbs(c, ds, tag, prior, V0, s2, nu, ndraws, discard, thin, fitted, name, wanted, range), I), nout)
    end
    bi!("surgibbs") do I, a, nout
        _ss_count_args(a, 5, 9, "Incorrect number of arguments passed to surgibbs")
        ds = _ss_ds(a, "The 1st argument must be a dseries")
        names = _ss_strings("The 2nd argument must be a cellstr")(a[2])
        beta0 = _ss_vecarg(a[3], "The 3rd argument must be a vector with the same length as param_names and the same ")
        A, ndraws = Matrix{Float64}(farr(a[4])), _ss_number(a[5])
        discard, thin, tags = _ss_arg(_ss_number, a, 6), _ss_arg(_ss_number, a, 7), _ss_arg(_ss_matlab_tags, a, 8, String[])
        name = length(a) < 9 ? nothing : _ss_string("The 9th argument must be a valid string")(a[9])
        _ss_out(_ss_with(c -> _surgibbs(c, ds, names, beta0, A, ndraws, discard, thin, tags, name; pnames=a[2]), I), nout)
    end
    bi!("create_sur_report") do I, a, nout
        throw(Unsupported("create_sur_report: it writes its LaTeX table with Dynare's reporting toolbox, which JDyn does not have; the estimates are in oo_.sur and M_.params", "function"))
    end
    bi!("cherrypick") do I, a, nout
        length(a) < 3 && merr("Invalid call to cherrypick")
        length(a) > 7 && merr("Invalid call to cherrypick: called with too many inputs")
        s = _ss_string("cherrypick: the first two arguments must be character arrays")
        file, folder = s(a[1]), s(a[2])
        tags = _ss_strings("cherrypick: the third argument must be a cell array of equation tags")(a[3])
        json = _ss_with(c -> _cherrypick(c, file, folder, tags, _ss_arg(truth, a, 4, true), _ss_arg(_ss_json_arg, a, 5), _ss_arg(truth, a, 6, false), _ss_arg(truth, a, 7, false)), I)
        nout == 0 ? Any[] : Any[_ss_to_matlab(json)]
    end
    bi!("aggregate") do I, a, nout
        length(a) < 3 && merr("Invalid call to aggregate")
        options = _ss_arg(_ss_strings("Second argument has to be a cell array (list of options for Dynare preprocessor)."), a, 2, String[])
        s = _ss_string("aggregate: the file and folder names must be character arrays")
        _ss_with(c -> _aggregate(c, s(a[1]), options, _ss_arg(s, a, 3, ""), String[s(x) for x in a[4:end]]), I)
        Any[]
    end
    PKG_FUNCS["equation.evaluate"] = function (I, a, nout)
        2 <= length(a) <= 5 || merr("This routine admits 2, 3, 4, or 5 input arguments.")
        ds = _ss_ds(a, "equation.evaluate: the first argument must be a dseries")
        tags = a[2] isa AbstractString ? [String(a[2])] : _ss_strings("equation.evaluate: the second argument must be a cell array of equation tags")(a[2])
        day(i) = _ss_arg(d -> _ss_matlab_dates(d).time[1], a, i)
        out, json = _ss_with(c -> _equation_evaluate(c, ds, tags, day(3), day(4), _ss_arg(_ss_json_arg, a, 5)), I)
        nout > 1 ? Any[out, _ss_to_matlab(json)] : Any[out]
    end
    bi!("plot_contributions") do I, a, nout
        length(a) == 3 || merr("plot_contributions:: Exactly three arguments are required!")
        name = _ss_string("First argument must be a string.")(a[1])
        ds1, ds0 = _ss_named_series(I, a[2], "Second"), _ss_named_series(I, a[3], "Third")
        _ss_with(c -> _plot_contributions(c, name, ds1, ds0), I)
        Any[]
    end
    nothing
end
_register_semi_tools!()
