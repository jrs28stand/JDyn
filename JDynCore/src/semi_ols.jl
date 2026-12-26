# This file is part of JDyn.
#
# It follows matlab/ols/{dyn_ols, sur, pooled_ols, pooled_fgls}.m of Dynare 7.2 (Copyright (C) 2017-2026 Dynare Team, GPL-3.0-or-later) and
# pydyn/semistructural/ols.py, their translation in pydyn (GPL-3.0-or-later); modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.
#
# `dyn_ols`, `sur`, `pooled_ols` and `pooled_fgls` (docs/SEMI_STRUCTURAL.md).

"`(name of the fitted series, transformation or nothing)` of the equation `tag`; `fitted`: rows `(equation, name[, transformation])`."
function _ss_fitted(fitted, tag, default)
    for r in fitted
        r[1] == tag && return String(r[2]), length(r) == 3 && !(r[3] === nothing || r[3] == "") ? r[3] : nothing
    end
    default, nothing
end
_ss_check_fitted(::Nothing, msg) = Any[]
function _ss_check_fitted(rows, msg)
    all(r -> r isa Union{Tuple,AbstractVector} && length(r) in (2, 3) && r[1] isa AbstractString && r[2] isa AbstractString, rows) &&
        allequal(length(r) for r in rows) || merr(msg)
    collect(Any, rows)
end
function _ss_transform(f, s::SemiSeries)
    f === nothing && return s
    f == "exp" && return _ss_map(_ss_exp, s)
    f == "log" && return _ss_map(_ss_log, s)
    f isa Function && return _ss_series(f(_ss_object(s))::MDseries)
    throw(Unsupported("the transformation $(repr(f)) of a fitted value (exp, log or a Julia function of the dseries)", "function"))
end

"`[q, r] = qr(X, 0); beta = r\\(q'*y)`: `(beta, r)`"
function _ss_fit(X::Matrix{Float64}, y::Vector{Float64})
    q, r = _ss_qr(X)
    vec(_ss_solve(r, _ss_mul(q, reshape(y, :, 1); ta=true))), r
end
_ss_xpxi(r) = _ss_solve(_ss_mul(r, r; ta=true, same=true), Matrix{Float64}(I, size(r)...))
_ss_xb(X, beta) = vec(_ss_mul(X, reshape(beta, :, 1)))
_ss_taglist(::Nothing) = String[]
_ss_taglist(x::AbstractString) = isempty(x) ? String[] : [String(x)]
_ss_taglist(x) = String[String(v) for v in x]
_ss_noname(x) = x === nothing || isempty(x)

# ---------------------------------------------------------------------------------------------- dyn_ols
function _dyn_ols(c::SemiRun, ds::MDseries, fitted, eqtags::Vector{String}, model_name, param_names::SemiNames, ds_range, update_params::Bool)
    data = _ss_data(ds, ds_range, "6th")
    update = update_params || dynare_bug("dyn-ols-update-params", c.rep)
    param_names === nothing || isempty(eqtags) || length(param_names) == length(eqtags) ||
        merr("The 5th argument, if provided, must be a cell of the same length as the eqtags argument")
    fitted = _ss_check_fitted(fitted, "dyn_ols: the second argument must be an Nx2 or Nx3 cell array")
    ast = _ss_ast(c, eqtags)
    if _ss_noname(model_name)
        model_name = fill("", length(ast))
    else
        model_name isa AbstractVector && length(model_name) == length(ast) ||
            merr("The length of the 4th argument must be a cellstr with length equal to the number of equations estimated")
        all(_ss_isname, model_name) || merr("Every entry in the 4th argument must be a valid string")
    end
    for (e, node, name) in zip(_ss_equations(c, data, ast, true, param_names), ast, model_name)
        ds = _dyn_ols_equation(c, ds, e, node, String(name), fitted, update)
    end
    ds
end

function _dyn_ols_equation(c::SemiRun, ds::MDseries, e::SemiEquation, node, name::String, fitted, update::Bool)
    k, nobs, y = length(e.X.names), _ss_nobs(e.Y), e.Y.data[:, 1]
    k == 0 && merr("dyn_ols: there is no parameter to estimate in the equation")
    tag = !isempty(name) ? name : something(_ss_tag(node, "name"), "eq_line_no_$(get(node, "line", 0))")
    _ss_isname(tag) || merr("dyn_ols: '$tag' is not a valid field name; give the equation another name or pass model_name")
    o = _ss_slot(c, "ols", String(tag))
    dof = nobs - k
    o["dof"] = Float64(dof)
    beta, r = _ss_fit(e.X.data, y)
    xpxi = _ss_xpxi(r)
    o["beta"] = _ss_colm(beta)
    pos = Int[n == "intercept" ? 0 : _ss_param(c, n) for n in e.X.names]
    o["param_idxs"] = _ss_colm(pos)
    update && (on = findall(!=(0), pos); _setp!(c.h, pos[on], beta[on]))
    _ss_write_inc(c, "ols", tag, pos, beta)

    fitname, f = _ss_fitted(fitted, tag, tag * "_FIT")
    xb = SemiSeries(reshape(_ss_xb(e.X.data, beta), :, 1), [fitname], e.first, e.Y.freq)
    resid = _ss_sub(e.Y, xb)
    yobs = _ss_add(e.Y, e.lhssub)
    orig = _ss_add(xb, e.lhssub)
    yhat = _ss_transform(f, orig)
    o["Yhat"], o["resid"], o["Yobs"], o["YhatOrig"] = _ss_object(yhat), _ss_object(resid), _ss_object(yobs), _ss_object(orig)
    ds = ds_merge(ds, _ss_object(yhat), true)

    res = resid.data[:, 1]
    ssr = _ss_dot(res, res)
    s2 = dof == 0 ? Inf : ssr / dof
    ym = yobs.data[:, 1] .- _ss_mean(yobs.data[:, 1])
    R2 = 1 - ssr / _ss_dot(ym, ym)
    adjR2 = R2 - (1 - R2) * (k - 1) / dof
    de = res[2:end] .- res[1:end-1]
    dw = _ss_dot(de, de) / ssr
    stderr_ = sqrt.(s2 .* diag(xpxi))
    tstat = beta ./ stderr_
    o["s2"], o["R2"], o["adjR2"], o["dw"], o["stderr"], o["tstat"] = s2, R2, adjR2, dw, _ss_colm(stderr_), _ss_colm(tstat)
    _ss_noprint(c) || _ss_table("OLS Estimation of equation '$tag'",
        ["Dependent Variable: $(join(yobs.names, ", "))", "No. Independent Variables: $k",
         "Observations: $nobs from $(_ss_date(e.first, e.Y.freq)) to $(_ss_date(e.last, e.Y.freq))\n"],
        ["R^2: $(_ss_f(R2))", "R^2 Adjusted: $(_ss_f(adjR2))", "s^2: $(_ss_f(s2))", "Durbin-Watson: $(_ss_f(dw))"], e.X.names,
        ["Estimates", "t-statistic", "Std. Error"], hcat(beta, tstat, stderr_))
    ds
end

# ---------------------------------------------------------------------------------------------- sur
"The first part of sur.m, which surgibbs shares: the stacked system, its first and last period."
function _ss_system(c::SemiRun, ds, param_names::SemiNames, eqtags::Vector{String}, ds_range)
    data = _ss_data(ds, ds_range, "6th")
    ast = _ss_without_constants(_ss_ast(c, eqtags))
    isempty(ast) && merr("index (0): out of bound; value 0 out of bound 0")
    _ss_stack(_ss_equations(c, data, ast, true, param_names))
end

const _SS_MAXIT, _SS_TOL = 100, 1e-6
"`inv(chol(vcv))'`: the weights of the equations"
_ss_whiten(vcv) = Matrix{Float64}(permutedims(_ss_inv(_ss_chol(vcv))))

"The iterations of sur.m and pooled_fgls.m: feasible GLS from `beta0`; `(beta, covariance of the residuals)`."
function _ss_fgls(X::Matrix{Float64}, y::Vector{Float64}, beta0::Vector{Float64}, neqs::Int, once::Bool, message)
    nobs = length(y) ÷ neqs
    for i in 1:_SS_MAXIT
        E = reshape(y .- _ss_xb(X, beta0), nobs, neqs)
        vcv = _ss_mul(E, E; ta=true, same=true) ./ nobs
        L = _ss_whiten(vcv)
        q, r = _ss_qr(_ss_kronleft(L, X))
        qL = Matrix{Float64}(permutedims(_ss_kronleft(permutedims(L), q)))                 # q'*kLeye
        beta = vec(_ss_solve(r, _ss_mul(qL, reshape(y, :, 1))))
        (once || maximum(abs, beta0 .- beta) < _SS_TOL || i == _SS_MAXIT) || (beta0 = beta; continue)
        once || maximum(abs, beta0 .- beta) < _SS_TOL || @warn message
        return beta, vcv
    end
end

"McElroy's R2 of the system, as sur.m writes it."
function _ss_system_r2(resid::Vector{Float64}, y::Vector{Float64}, invS::Matrix{Float64}, neqs::Int)
    nobs = length(y) ÷ neqs
    top = _ss_dot(vec(_ss_kronleft(permutedims(invS), reshape(resid, :, 1))), resid)
    if !octave_exact()
        D = reshape(y, nobs, neqs)
        D = D .- sum(D; dims=1) ./ nobs
        return 1 - top / dot(invS, D' * D)
    end
    # y' * kron(invS, eye(nobs) - ones(nobs, nobs)/nobs), column by column
    row = zeros(length(y)); on, off = 1.0 - 1.0 / nobs, 0.0 - 1.0 / nobs
    @inbounds for j in 1:neqs, t in 1:nobs
        s = 0.0
        for b in 1:neqs
            a, z = invS[b, j] * on, invS[b, j] * off
            for u in 1:nobs
                s += (u == t ? a : z) * y[(b-1)*nobs+u]
            end
        end
        row[(j-1)*nobs+t] = s
    end
    1 - top / _ss_dot(row, y)
end

function _sur(c::SemiRun, ds::MDseries, param_names::SemiNames, eqtags::Vector{String}, model_name, once::Bool, ds_range, warn_unused::Bool)
    model_name === nothing && (model_name = "sur_model_number_$(_ss_count(c, "sur") + 1)")
    _ss_isname(model_name) || merr("the fourth argument, if passed, must be a string")
    S = _ss_system(c, ds, param_names, eqtags, ds_range)
    isempty(S.names) && merr("sur: there is no parameter to estimate")
    warn_unused && length(S.names) != length(c.m.param_names) &&
        @warn "Not all parameters were used in model: $(join(sort(setdiff(c.m.param_names, S.names)), ", "))"
    neqs, nobs, y, k = length(S.nobs), S.nobs[1], S.Y, length(S.names)
    beta0, r = _ss_fit(S.X, y)
    xpxi = _ss_xpxi(r)
    beta, vcv = _ss_fgls(S.X, y, beta0, neqs, once, "maximum number of iterations reached")
    o = _ss_slot(c, "sur", String(model_name))
    o["dof"], o["beta"] = Float64(nobs), _ss_colm(beta)
    idx = _ss_residuals(c, S.residuals)
    _ss_set_sigma!(c, idx, vcv)
    pos = Int[_ss_param(c, n) for n in S.names]
    _setp!(c.h, pos, beta)
    _ss_write_inc(c, "sur", model_name, pos, beta)

    yhat = _ss_xb(S.X, beta)
    resid = y .- yhat
    full = yhat .+ S.lhssub
    o["Yhat"], o["YhatOrig"], o["Yobs"], o["resid"] = _ss_object(full, ["Variable_1"], S.first), _ss_colm(yhat), _ss_object(y, ["Variable_1"], S.first), _ss_colm(resid)
    ds = ds_merge(ds, _ss_object(full, [model_name * "_FIT"], S.first), true)

    ssr = _ss_dot(resid, resid)
    s2 = ssr / nobs
    R2 = _ss_system_r2(resid, y, _ss_inv(c.h.sigma[idx, idx]), neqs)
    adjR2 = 1 - (1 - R2) * ((neqs * nobs - neqs) / (neqs * nobs - k))
    dw = if neqs == 1 || dynare_bug("sur-durbin-watson", c.rep)
        de = resid[2:nobs] .- resid[1:nobs-1]
        _ss_dot(de, de) / ssr
    else
        sum(abs2, diff(reshape(resid, nobs, neqs); dims=1)) / ssr
    end
    stderr_ = if neqs == 1 || dynare_bug("sur-standard-errors", c.rep)
        sqrt.(s2 .* diag(xpxi))
    else                                                   # (X' (vcv^-1 (x) I) X)^-1 at the covariance matrix of the last iteration
        kX = _ss_kronleft(_ss_whiten(vcv), S.X)
        sqrt.(diag(inv(kX' * kX)))
    end
    tstat = beta ./ stderr_
    o["s2"], o["R2"], o["adjR2"], o["dw"], o["stderr"], o["tstat"] = s2, R2, adjR2, dw, _ss_colm(stderr_), _ss_colm(tstat)
    o["neqs"], o["pname"] = Float64(neqs), _namecell(S.names)
    if !_ss_noprint(c)
        after = ["R^2: $(_ss_f(R2))", "R^2 Adjusted: $(_ss_f(adjR2))", "s^2: $(_ss_f(s2))", "Durbin-Watson: $(_ss_f(dw))"]
        con = filter(in(S.names), S.constrained)
        isempty(con) || push!(after, "Constrained parameters: " * join(con, ", "))
        _ss_table("SUR Estimation", ["Model name: $model_name", "No. Equations: $neqs", "No. Independent Variables: $k", "Observations: $nobs"], after,
                  S.names, ["Estimates", "t-statistic", "Std. Error"], hcat(beta, tstat, stderr_))
    end
    ds
end

# ---------------------------------------------------------------------------------------------- pooled OLS and FGLS
"The parameters of the other countries get the name of the first one's, in a copy of the syntax tree."
function _ss_replace(n, rules::Vector{Pair{Regex,String}})
    t = n["node_type"]
    if t == "VariableNode" && n["type"] == "parameter"
        for (rx, to) in rules
            new = replace(String(n["name"]), rx => _ -> to)
            new == n["name"] || return merge(Dict{String,Any}(n), Dict{String,Any}("name" => new))
        end
    elseif t == "UnaryOpNode"
        return merge(Dict{String,Any}(n), Dict{String,Any}("arg" => _ss_replace(n["arg"], rules)))
    elseif t == "BinaryOpNode"
        return merge(Dict{String,Any}(n), Dict{String,Any}("arg1" => _ss_replace(n["arg1"], rules), "arg2" => _ss_replace(n["arg2"], rules)))
    end
    n
end

"What pooled_ols.m and pooled_fgls.m share: the stacked system with the parameters of the first country in the place of all."
function _ss_pooled_system(c::SemiRun, ds, common::Vector{String}, regex::Vector{String}, overlapping::Bool, eqtags::Vector{String}, param_names::Vector{String}, ds_range)
    isempty(common) && merr("The second argument must be a cellstr")
    isempty(regex) && merr("The third argument must be a cellstr")
    all(contains('*'), regex) || merr("assert (length(splitp) >= 2) failed")
    country = common[1]
    others = "(" * join(common[2:end], "|") * ")"
    rules = Pair{Regex,String}[Regex(replace(r, "*" => others)) => replace(r, "*" => country) for r in regex]
    ast = Any[merge(Dict{String,Any}(e), Dict{String,Any}("AST" => _ss_replace(e["AST"], rules))) for e in _ss_ast(c, eqtags)]
    wanted = String[replace(p, "*" => country) for p in param_names]
    S = _ss_stack(_ss_equations(c, _ss_data(ds, ds_range, "8th"), ast, overlapping, isempty(wanted) ? nothing : wanted))
    isempty(S.names) && merr("pooled_ols: there is no parameter to estimate")
    S, country
end

"Give the estimates to the parameters of every country; the positions written."
function _ss_assign_pooled!(c::SemiRun, beta, names, common, regex, country, all_wanted::Bool)
    anyc = "(" * join(common, "|") * ")"
    done, positions = falses(length(names)), Int[]
    for r in regex
        hit = findall(==(replace(r, "*" => country)), names)
        done[hit] .= true
        isempty(hit) && (all_wanted ? merr("assert (~isempty (value)) failed") : continue)
        idx = findall(contains(Regex(replace(r, "*" => anyc))), c.m.param_names)
        append!(positions, idx)
        isempty(idx) || _setp!(c.h, idx, fill(beta[hit[1]], length(idx)))
    end
    for j in findall(!, done)
        k = _ss_param(c, names[j])
        push!(positions, k)
        _setp!(c.h, [k], [beta[j]])
    end
    positions
end

function _ss_pooled_name(c::SemiRun, kind, model_name)
    _ss_noname(model_name) && return "$(kind)_model_number_$(_ss_count(c, kind) + 1)"
    _ss_isname(model_name) || merr("The 7th argument must be a valid string")
    String(model_name)
end

function _pooled_ols(c::SemiRun, ds::MDseries, common::Vector{String}, regex::Vector{String}, overlapping::Bool, eqtags::Vector{String}, model_name,
                     param_names::Vector{String}, ds_range)
    model_name = _ss_pooled_name(c, "pooled_ols", model_name)
    if isempty(common) && isempty(regex)
        println("Performing OLS instead of Pooled OLS...")
        if dynare_bug("pooled-ols-no-common", c.rep)               # dyn_ols gets a char where it wants a cellstr
            isempty(param_names) || merr(isempty(eqtags) || length(param_names) == length(eqtags) ? "every entry of param_names must be a cellstr" :
                                         "The 5th argument, if provided, must be a cell of the same length as the eqtags argument")
            merr("The length of the 4th argument must be a cellstr with length equal to the number of equations estimated")
        end
        n = length(_ss_ast(c, eqtags))
        _dyn_ols(c, ds, nothing, eqtags, nothing, isempty(param_names) ? nothing : [param_names for _ in 1:n], ds_range, true)
        return nothing
    end
    S, country = _ss_pooled_system(c, ds, common, regex, overlapping, eqtags, param_names, ds_range)
    all(_ss_isname, S.residuals) || merr("pooled_ols: every equation needs a residual (an exogenous variable that is not in the data)")
    o = _ss_slot(c, "pooled_ols", model_name)
    beta, _ = _ss_fit(S.X, S.Y)
    o["beta"] = _ss_colm(beta)
    pos = _ss_assign_pooled!(c, beta, S.names, common, regex, country, isempty(eqtags) && isempty(param_names))
    _ss_write_inc(c, "pooled_ols", model_name, pos, c.h.params[pos])
    residuals = S.Y .- _ss_xb(S.X, beta)
    start = 0
    for (i, (n, name)) in enumerate(zip(S.nobs, S.residuals))
        e = residuals[start+1:start+n]
        start += n
        for f in ("resid", "varcovar")
            haskey(o, f) || (o[f] = MStruct())
        end
        o["resid"][name] = _ss_colm(e)
        o["varcovar"]["eq$i"] = ret(Matrix{Float64}(_ss_mul(reshape(e, :, 1), reshape(e, :, 1); tb=true, same=true)))
        k = _ss_residuals(c, [name])
        _ss_set_sigma!(c, k, _ss_var(e))
    end
    nothing
end

function _pooled_fgls(c::SemiRun, ds::MDseries, common::Vector{String}, regex::Vector{String}, eqtags::Vector{String}, model_name, param_names::Vector{String}, ds_range)
    model_name = _ss_pooled_name(c, "pooled_fgls", model_name)
    if isempty(common) && isempty(regex)
        _pooled_ols(c, ds, common, regex, true, eqtags, model_name, param_names, ds_range)
        merr("value on the right hand side of the assignment not defined (pooled_fgls needs param_common and param_regex)")
    end
    S, country = _ss_pooled_system(c, ds, common, regex, true, eqtags, param_names, ds_range)
    neqs = length(S.nobs)
    o = _ss_slot(c, "pooled_fgls", model_name)
    beta0, _ = _ss_fit(S.X, S.Y)
    o["beta"] = _ss_colm(beta0)
    o["dof"] = Float64(length(S.Y) ÷ neqs)
    beta, vcv = _ss_fgls(S.X, S.Y, beta0, neqs, false, "maximum nuber of iterations reached")
    o["beta"] = _ss_colm(beta)
    _ss_set_sigma!(c, _ss_residuals(c, S.residuals), vcv)
    pos = _ss_assign_pooled!(c, beta, S.names, common, regex, country, isempty(eqtags) && isempty(param_names))
    _ss_write_inc(c, "pooled_fgls", model_name, pos, c.h.params[pos])
    nothing
end
