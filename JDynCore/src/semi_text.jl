# This file is part of JDyn.
#
# It follows matlab/{cherrypick, aggregate, get_variables_and_parameters_in_equation, get_variables_and_parameters_in_expression,
# remove_aux_variables_from_expression, set_exogenous_variables_for_simulation, write_expectations, write_pac_mce_expectations}.m of Dynare 7.2
# (Copyright (C) 2019-2026 Dynare Team, GPL-3.0-or-later) and pydyn/semistructural/cherry.py, their translation in pydyn (GPL-3.0-or-later);
# modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.
#
# `cherrypick` writes selected equations of a model, with the expectation terms unrolled, into .inc files; `aggregate` puts such folders together into a
# new .mod file. Relative folders are those of the .mod file's folder, Dynare's current folder.

const _SS_FUNCTIONS = Set(["log", "log10", "ln", "exp", "sqrt", "abs", "sign", "sin", "cos", "tan", "asin", "acos", "atan", "min", "max", "normcdf", "normpdf",
                           "erf", "diff", "adl"])
_ss_allpunct(w) = all(ch -> isdigit(ch) || ispunct(ch) || ch in raw"$+<=>^`|~", w)
"get_variables_and_parameters_in_expression.m: the words that are neither numbers nor functions."
_ss_words(expr::AbstractString) = String[w for w in split(expr, r"[-+*/^(),\n\t ]"; keepempty=false) if !(w in _SS_FUNCTIONS) && !_ss_allpunct(w)]
_ss_words(exprs) = reduce(vcat, [_ss_words(e) for e in exprs]; init=String[])
_ss_union(lists...) = sort!(unique!(String[x for l in lists for x in l]))
"get_variables_and_parameters_in_equation.m: parameters, endogenous and exogenous variables, each in alphabetical order."
function _ss_symbols(m::Model, exprs...)
    w = _ss_union((_ss_words(e) for e in exprs)...)
    filter(x -> haskey(m.ip, x), w), filter(x -> haskey(m.ie, x), w), filter(x -> haskey(m.ix, x), w)
end

_ss_rx(s) = replace(s, r"([\\.^$|?*+()\[\]{}])" => s"\\\1")
_ss_word_replace(text, old, new) = replace(text, Regex("\\b$(_ss_rx(old))\\b") => _ -> new)

"""
The expression without the residual `name` (the corrected removal): the whole word only, with its sign where it is a term of a sum, and 0 where it is a factor
or an argument.
"""
function _ss_drop_residual(rhs, name)
    word = "\\b$(_ss_rx(name))\\b"
    rhs = replace(rhs, Regex("(?<=[\\w)])\\s*[-+]\\s*$word(?=\\s*(?:[-+)]|\$))") => "")         # ... + res
    rhs = replace(rhs, Regex("^\\s*\\+?\\s*$word\\s*(?:\\+\\s*|(?=-))") => "")                  # res + ...
    replace(rhs, Regex(word) => "0")
end
"The removal of a residual: `text` is what Dynare's text replacement gives."
function _ss_without_residual(c::SemiRun, rhs, name, text)
    right = _ss_drop_residual(rhs, name)
    replace(right, " " => "") != replace(text, " " => "") && dynare_bug("residual-removed-as-text", c.rep) ? text : right
end

# ---------------------------------------------------------------------------------------------- attributes of the declarations
"""
`M_.<kind>_partitions` for `kind` "exo" or "endo": the attributes of the declarations (`varexo e (used='estimationonly');`) as `field => values`, or nothing. They
are only in the preprocessor's MATLAB output, which is made for the first call that asks.
"""
function _ss_partitions(m::Model, kind::String)
    all_ = get!(m.cache, :semi_partitions) do
        out = Dict{String,Vector{Pair{String,Vector{String}}}}()
        f = joinpath(dirname(m.json_dir), "semi", "driver.m")
        if isempty(keys(semi_M(m)))                        # no pac_model or the like: the file is not there, or an old one
            a = get(_PP_ARGS, m.json_dir, nothing)
            a === nothing && return out
            _semi_prepare(a[1], a[2], a[3], m.json_dir; always=true)
        end
        for mt in eachmatch(r"^M_\.(exo|endo)_partitions\.(\w+) = \{ (.*)\};$"m, read(f, String))
            push!(get!(() -> Pair{String,Vector{String}}[], out, mt[1]), String(mt[2]) => String[v[1] for v in eachmatch(r"'([^']*)' ", mt[3])])
        end
        out
    end
    get(all_, kind, nothing)
end
"M_.simulation_exo_names: the exogenous variables that are not declared `used='estimationonly'`; nothing without this attribute."
function _ss_simulation_exo(m::Model)
    parts = _ss_partitions(m, "exo")
    parts === nothing && return nothing
    for (f, v) in parts
        f == "used" && return Set{String}(n for (n, u) in zip(m.exo_names, v) if lowercase(u) != "estimationonly")
    end
    nothing
end

# ---------------------------------------------------------------------------------------------- expectation terms
_ss_growth(m::Model, s::MStruct) = (g = "$(m.param_names[_pe_int1(s.growth_neutrality_param_index)])";
    length(_pe_glc(_f(s, "growth_linear_comb"))) == 1 ? "$g*$(s.growth_str)" : "$g*($(s.growth_str))")
_ss_has_growth(s::MStruct) = _has(s, "growth_neutrality_param_index") && !_pe_isempty(s.growth_neutrality_param_index)
_ss_wrap(v, transf) = foldl((a, t) -> "$t($a)", reverse(transf); init=v)

"write_expectations.m with aggregate = false: an expression and a growth neutrality correction for each component of the target."
function _ss_component_expectations(h::Host, name)
    m = h.model
    S = semi_M(m)
    em = S.pac[name]
    comps = collect(_pe_comps(em))
    typ = String(_f(em, "auxiliary_model_type"))
    aux = _f(_f(S, typ), String(_f(em, "auxiliary_model_name")))
    maxlag = Int(maximum(_vec(_f(aux, "max_lag")))) + (typ == "trend_component")
    params = [m.param_names[_ivec(c.h_param_indices)] for c in comps]
    id = typ == "var" ? 1 : 0
    out = typ == "var" ? [p[1] for p in params] : fill("", length(comps))
    for i in 1:maxlag, v in _names(_f(aux, "list_of_variables_in_companion_var"))
        id += 1
        x, transf = _pe_peel(m, v)
        x = _ss_wrap("$x(-$i)", transf)
        for k in eachindex(comps)
            term = "$(params[k][id])*$x"
            out[k] = id == 1 ? term : "$(out[k]) + $term"
        end
    end
    growth(c) = get(c, "kind", "") != "ll" && _ss_has_growth(c) && !_pe_isempty(get(c, "growth_str", "")) ? _ss_growth(m, c) : ""
    out, _ss_has_growth(em) ? fill(_ss_growth(m, em), length(comps)) : String[growth(c) for c in comps]
end

"write_pac_mce_expectations.m: the expectation term under model-consistent expectations and the growth neutrality correction."
function _ss_mce_expectation(h::Host, name, auxname, k=nothing)
    m = h.model
    em = semi_M(m).pac[name]
    comp = k === nothing ? nothing : _pe_comps(em)[k]
    id = comp === nothing ? _ivec(em.ec.vars)[findfirst(_bvec(em.ec.istarget))] : _pe_int1(comp.endo_var)
    alpha, beta = m.param_names[_ivec(em.mce.alpha)], m.param_names[_pe_int1(em.discount_index)]
    target, transf = _pe_peel(m, m.endo_names[id])
    ex = prod("-$a*($beta^$i)*$auxname($i)" for (i, a) in enumerate(alpha); init="") * "+(1$(prod("+$a" for a in alpha; init="")))"
    if comp !== nothing && get(comp, "kind", "") == "ll"
        return "$ex*(1$(prod("+$a*$beta^$i" for (i, a) in enumerate(alpha); init="")))*$(_ss_wrap(target, transf))", ""
    end
    ex *= "*(diff($(_ss_wrap(target, transf)))"
    for i in 1:length(alpha)-1
        ex *= "-($(join(("$(alpha[j+1])*$beta^$(j+1)" for j in i:length(alpha)-1), "+")))*diff($(_ss_wrap("$target($i)", transf)))"
    end
    info = comp === nothing ? em : comp
    ex * ")", _ss_has_growth(info) ? _ss_growth(m, info) : ""
end

# ---------------------------------------------------------------------------------------------- cherrypick
_ss_term(name, growth, coeff) = isempty(growth) ? (coeff == "1" ? name : "$coeff*$name") : coeff == "1" ? "$name+$growth" : "$coeff*($name+$growth)"

mutable struct CherryPick
    c::SemiRun
    eqs::Vector{Any}
    noresids::Bool
    substitute::Bool
    donotpick::Bool
    simulation::Union{Nothing,Set{String}}
    params::Vector{String}
    endo::Vector{String}
    exo::Vector{String}
    out::IOBuffer
end

"The model of the only term `word(model_name = ...)` of the expression, or nothing."
function _ss_onlyname(rhs, word)
    r = String[x[1] for x in eachmatch(Regex("$word\\(model_name = (\\w+)\\)"), rhs)]
    length(r) > 1 && merr("more than one $word term in an equation")
    isempty(r) ? nothing : r[1]
end

function _ss_pick!(p::CherryPick, tag::String)
    c, h, m = p.c, p.c.h, p.c.m
    entry = _ss_by_tags(p.eqs, [tag])[1]
    lhs, rhs = String(entry["lhs"]), String(entry["rhs"])
    pnames, enames, xnames = _ss_symbols(m, lhs, rhs)
    left = _ss_words(lhs)
    length(left) > 1 && merr("Expressions with more than one variable on the LHS are not allowed.")
    enames = _ss_union(enames, left)
    for pair in split(something(_ss_tag(entry, "rename"), ""), ","; keepempty=false)
        old, new = (q = String.(split(pair, "->")); length(q) < 2 ? merr("index (2): out of bound 1") : q)
        lhs, rhs = _ss_word_replace(lhs, old, new), _ss_word_replace(rhs, old, new)
        enames, xnames = replace(enames, old => new), replace(xnames, old => new)
    end
    if p.noresids && p.simulation !== nothing
        drop = filter(!in(p.simulation), xnames)
        length(drop) > 1 && merr("Cannot remove more than one exogenous variable in an equation ($tag).")
        if !isempty(drop)                                  # Dynare: the text, also inside longer names
            rhs = _ss_without_residual(c, rhs, drop[1], replace(replace(rhs, Regex(" *\\+ *$(drop[1])") => ""), drop[1] => ""))
            xnames = setdiff(xnames, drop)
        end
    end
    isvar, ispac, istar = (_ss_onlyname(rhs, w) for w in ("var_expectation", "pac_expectation", "pac_target_nonstationary"))
    aux = Pair{String,String}[]                            # the equations of the unrolled terms
    growth, comps = String[], MStruct[]
    if isvar !== nothing
        ex, g = _write_expectations(h, isvar, "var", false)
        push!(aux, "$(tag)_VE" => (isempty(g) ? ex : "$ex + $g"))
        rhs = replace(rhs, "var_expectation(model_name = $isvar)" => "$(tag)_VE")
    end
    if ispac !== nothing
        empty!(aux)                                        # cherrypick.m keeps one list
        S = semi_M(m)
        _has(S, "pac") && _has(S.pac, ispac) || merr("invalid use of a N_-D array in indexed assignment")
        em = S.pac[ispac]
        comps = collect(MStruct, _pe_comps(em))
        coeffs = String[String(q.coeff_str) for q in comps]
        ex, growth, names = if get(em, "model_consistent_expectations", false) === true
            z = m.endo_names[_ivec(em.mce.z)]
            r = isempty(comps) ? [_ss_mce_expectation(h, ispac, z[1])] : [_ss_mce_expectation(h, ispac, z[k], k) for k in eachindex(comps)]
            first.(r), last.(r), z[1:length(r)]
        elseif isempty(comps) || _has(em, "h_param_indices")
            e, g = _write_expectations(h, ispac, "pac", false)
            [e], [g], [String(m.raw["model"][_pe_int1(em.aux_id)]["lhs"])]
        else
            _ss_component_expectations(h, ispac)..., String[String(m.raw["model"][_pe_int1(q.aux_id)]["lhs"]) for q in comps]
        end
        append!(aux, names .=> ex)
        term = join((_ss_term(n, g, length(names) == length(coeffs) ? coeffs[k] : "1") for (k, (n, g)) in enumerate(zip(names, growth))), "+")
        rhs = replace(rhs, "pac_expectation(model_name = $ispac)" => term)
    end
    if istar !== nothing
        ispac === nothing && merr("'ispac' undefined")
        em = semi_M(m).pac[ispac]
        target = m.endo_names[_ivec(em.ec.vars)[findfirst(_bvec(em.ec.istarget))]]
        text = "$target(-1)"
        if p.substitute
            bare(v) = ((x, transf) = _pe_peel(m, v); _ss_wrap("$x(-1)", transf))
            text = isempty(comps) ? bare(target) :
                   join((_ss_term(bare(m.endo_names[_pe_int1(q.endo_var)]), "", String(q.coeff_str)) for q in comps if get(q, "kind", "") != "ll"), "+")
        elseif !p.donotpick
            isempty(comps) && merr("matrix cannot be indexed with {")
            a = _aux_info(m, m.ie[target])
            a === nothing && merr("index (_,0): out of bound; value 0 out of bound")
            push!(aux, target => _ss_without_aux(m, String(a["orig_expr"])))
        end
        rhs = replace(rhs, "pac_target_nonstationary(model_name = $ispac)" => text)
    end
    if !isempty(aux)
        ep, _, _ = _ss_symbols(m, last.(aux)...)
        pnames = _ss_union(pnames, ep)
        xnames = _ss_union(xnames, setdiff(_ss_words(last.(aux)), ep))
        enames = _ss_union(enames, _ss_words(first.(aux)))
        foreach(((n, ex),) -> print(p.out, "[name='$n']\n$n = $ex;\n\n"), aux)
        for q in comps
            q.coeff_str == "1" || (pnames = _ss_union(pnames, _ss_words(String(q.coeff_str))))
        end
    else
        rp, _, _ = _ss_symbols(m, rhs)
        xnames = _ss_union(xnames, setdiff(_ss_words(rhs), rp))
        pnames = _ss_union(pnames, rp)
    end
    for g in growth
        isempty(g) && continue
        gp, ge, gx = _ss_symbols(m, g)
        pnames, xnames = _ss_union(pnames, gp), _ss_union(xnames, ge, gx)     # Dynare puts the endogenous ones with the exogenous
    end
    tags = [k => v for (i, (k, v)) in enumerate(entry["tags"]) if i == 1 || !isempty(v)]
    print(p.out, "[", join(("$k='$v'" for (k, v) in tags), ", "), "]\n$lhs = $rhs;\n\n")
    p.params, p.endo, p.exo = _ss_union(p.params, pnames), _ss_union(p.endo, enames), _ss_union(p.exo, xnames)
    nothing
end

"remove_aux_variables_from_expression.m"
function _ss_without_aux(m::Model, ex::String)
    for w in sort!(unique!(String[x.match for x in eachmatch(r"\b\w+\b", ex)]))
        (haskey(m.ip, w) || haskey(m.ix, w) || w in ("diff", "log", "exp")) && continue
        a = haskey(m.ie, w) ? _aux_info(m, m.ie[w]) : nothing
        a === nothing || (ex = _ss_word_replace(ex, w, String(a["orig_expr"])))
    end
    ex
end

"The list of declarations with their attributes (printlistofvariables of cherrypick.m)."
function _ss_declarations(m::Model, kind, names)
    parts = _ss_partitions(m, kind)
    known = kind == "exo" ? m.exo_names : m.endo_names[1:orig_endo_nbr(m)]
    (kind == "exo" ? "varexo" : "var") * prod(names; init="") do n
        i = parts === nothing ? nothing : findfirst(==(n), known)
        t = i === nothing ? "" : join(("$f='$(v[i])'" for (f, v) in parts if !isempty(v[i])), ", ")
        isempty(t) ? "\n\t$n" : "\n\t$n ($t)"
    end * ";"
end

_ss_num16(v) = isnan(v) ? "NaN" : isinf(v) ? (v > 0 ? "Inf" : "-Inf") : _num2str(Float64(v), 16)

function _cherrypick(c::SemiRun, infile::String, outfold::String, eqtags::Vector{String}, noresids::Bool, json, substitute::Bool, donotpick::Bool)
    c.ws === nothing && _need_exec("cherrypick")
    m = c.m
    dir = _ss_path(c, outfold)
    # Dynare deletes the folder first, whatever it is
    isempty(outfold) || startswith(realpath(m.mod_dir) * "/", rstrip(ispath(dir) ? realpath(dir) : normpath(abspath(dir)), '/') * "/") ?
        merr("cherrypick: the output folder '$outfold' is the model's folder or contains it; it would be deleted") : nothing
    rm(dir; recursive=true, force=true)
    mkpath(dir)
    isfile(_ss_path(c, infile * ".mod")) || merr("Cannot find $infile.mod.")
    isdir(_ss_path(c, infile * "/model/json")) || merr("Cannot find $infile/model/json folder. Did you run $infile.mod with the json option?")
    json === nothing && (json = _ss_json(c))
    p = CherryPick(c, _ss_aslist(json["model"]), noresids, substitute, donotpick, _ss_simulation_exo(m), String[], String[], String[], IOBuffer())
    try
        foreach(t -> _ss_pick!(p, t), eqtags)
    catch e                                                # as in Dynare the error is printed and the function returns
        e isa MatlabError || rethrow()
        @warn "cherrypick: $(e.msg); no file '$outfold/model.inc' is written"
        return json
    end
    put(name, text) = write(joinpath(dir, name), text)
    put("model.inc", take!(p.out))
    isempty(p.params) || put("parameters.inc", "parameters " * prod(p.params .* " ") * ";")
    put("endogenous.inc", _ss_declarations(m, "endo", p.endo))
    isempty(p.exo) || put("exogenous.inc", _ss_declarations(m, "exo", p.exo))
    if !isempty(p.params)
        values = _semi_params(c.h)
        known = [n => values[m.ip[n]] for n in p.params if haskey(m.ip, n)]
        for (n, v) in known
            isnan(v) && @warn "Parameter $n has no value."
        end
        put("parameter-values.inc", join("$n = $(_ss_num16(v));\n" for (n, v) in known if !isnan(v)))
    end
    json
end

# ---------------------------------------------------------------------------------------------- aggregate
"""
The number that `textscan(.., '%f')` of Octave 8.4 reads (textscan.cc, read_double): `r = 10 r + d` for the digits before the point, each digit after it times a
0.1 multiplied up, then the exponent. That is not the nearest double: 0.7 reads as 0.7000000000000001.
"""
function _ss_textscan(text)
    mt = match(r"^([-+]?)(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?$", strip(text))
    (mt === nothing || isempty(mt[2]) && isempty(something(mt[3], ""))) && return parse(Float64, text)            # Inf, NaN
    r, step = 0.0, 1.0
    for d in mt[2]
        r = r * 10 + (d - '0')
    end
    for d in something(mt[3], "")
        step *= 0.1
        r += (d - '0') * step
    end
    if mt[4] !== nothing
        e = parse(Int, mt[4])
        r = e < 0 ? r / _gpow(10.0, Float64(-e)) : r * _gpow(10.0, Float64(e))
    end
    mt[1] == "-" ? -r : r
end

_ss_lines(f) = isfile(f) ? readlines(f) : nothing
"The left-hand side and the right-hand side of a line of model.inc."
function _ss_equation(line)
    terms = split(line, r"[=;]"; keepempty=false)
    mt = isempty(terms) ? nothing : match(r"^(diff\([-]*(log|diff)\([-+*/\w]*\)\)|(log|diff)\([(\-+*/)\w]*\)|\w*)", replace(terms[1], " " => ""))
    (mt === nothing || isempty(mt.match)) && merr("Malformed equation.")
    mt.match == "log" && merr("Malformed equation: log of log or diff are not allowed.")
    length(terms) < 2 && merr("index (2): out of bound; value 2 out of bound 1")
    String(mt.match), String(terms[2])
end
function _ss_lhsvar(lhs)
    v = split(lhs, r"diff|log|[()+*/-]"; keepempty=false)
    length(v) == 1 || merr("Malformed equation: no more than one endogenous variable can be used on the LHS.")
    String(v[1])
end
"The tag line of an equation with the name of its variable; `keep`: with its other tags, else by the rule of aggregate.m."
function _ss_retag(line, name, keep::Bool)
    wanted = "name='$name'"
    mt = match(keep ? r"name='([^']*)'" : r"name='(\w*)'", line)
    mt === nothing && return keep ? "[$wanted, $(line[findfirst('[', line)+1:end])" : "[$wanted]"
    replace(line, mt.match => wanted)
end

"The variables of the files `name` in the folders, each with its attributes, the first declaration of each."
function _ss_declared(folders, name, head, required::Bool)
    out = Pair{String,String}[]
    for (dir, shown) in folders
        lines = _ss_lines(joinpath(dir, name))
        lines === nothing && (required ? merr("aggregate: cannot open $shown/$name") : continue)
        for line in lines
            line == head && continue
            line = replace(line, "\t" => "", ";" => "")
            mt = match(r"(\w+)\s*(\(.*\))", line)
            mt === nothing || (push!(out, mt[1] => mt[2]); continue)
            mt = match(r"\w+", line)
            mt === nothing && merr("aggregate: no variable name in $shown/$name")
            push!(out, mt.match => "")
        end
    end
    unique(first, out)
end

"The values of the parameters, each once; two different values are an error."
function _ss_calibration(folders)
    rows = Tuple{String,Float64,String}[]
    for (dir, shown) in folders, line in something(_ss_lines(joinpath(dir, "parameter-values.inc")), String[])
        w = split(line, r"[;= ]+"; keepempty=false)
        length(w) == 2 && push!(rows, (w[1], octave_exact() ? _ss_textscan(w[2]) : parse(Float64, w[2]), shown))
    end
    i = 2
    while i <= length(rows)
        j = findfirst(r -> lowercase(r[1]) == lowercase(rows[i][1]), view(rows, 1:i-1))
        if j === nothing
            i += 1
            continue
        end
        old, new = rows[j][2], rows[i][2]
        abs(old - new) > 1e-10 &&
            merr("More than one assigment for parameter $(rows[i][1]) with different values (see cherrypicked files in $(rows[i][3]) and $(rows[j][3])).")
        deleteat!(rows, isnan(old) && !isnan(new) ? j : i)
    end
    bad = filter(r -> isnan(r[2]), rows)
    isempty(bad) || merr(prod("Parameter $(r[1]) has no value.\n" for r in bad))
    join("$n = $(_ss_num16(v));\n" for (n, v, _) in rows)
end

function _aggregate(c::SemiRun, ofile::String, dynopt::Vector{String}, rootfolder::String, folders::Vector{String})
    c.ws === nothing && _need_exec("aggregate")
    at = [(_ss_path(c, f), f) for f in folders]
    plist = nothing
    for (dir, _) in at
        lines = _ss_lines(joinpath(dir, "parameters.inc"))
        lines === nothing && continue
        words = String.(split(isempty(lines) ? "" : lines[1], r"parameters| |;"; keepempty=false))
        plist = plist === nothing ? words : _ss_union(plist, words)
    end
    equations = Tuple{String,String,String,String}[]                          # variable, left-hand side, right-hand side, tags
    for (dir, shown) in at
        lines = _ss_lines(joinpath(dir, "model.inc"))
        lines === nothing && merr("aggregate: cannot open $shown/model.inc")
        lines = filter(!isempty, lines)
        tag = ""
        for (j, line) in enumerate(lines)
            if !occursin(r"\[.*\]", line)
                lhs, rhs = _ss_equation(line)
                push!(equations, (_ss_lhsvar(lhs), lhs, rhs, tag))
                tag = ""
                continue
            end
            isempty(tag) || merr("An equation tag must be followed by an equation.")
            j < length(lines) || merr("index (_,$(j + 1)): out of bound $j; an equation tag without equation")
            name = _ss_lhsvar(_ss_equation(lines[j+1])[1])
            tag, dynare = _ss_retag(line, name, true), _ss_retag(line, name, false)
            tag != dynare && dynare_bug("aggregate-loses-tags", c.rep) && (tag = dynare)
            if !isempty(rootfolder)
                block = replace(shown, "$rootfolder/blocks/" => "")
                occursin('/', block) || merr("index (1): out of bound; value 1 out of bound 0")
                tag = rstrip("[blockname='$(split(block, '/')[1])',$(tag[2:end])")
            end
        end
    end
    unique!(first, equations)                              # the first equation of each variable
    endo, exo = _ss_declared(at, "endogenous.inc", "var", true), _ss_declared(at, "exogenous.inc", "varexo", false)
    calibration = _ss_calibration(at)
    own = Set(first.(equations))
    own ⊆ Set(first.(endo)) || merr("Something is wrong with the endogenous variables.")
    # an endogenous variable without an equation becomes exogenous
    exo = sort!(filter(p -> !(p[1] in own), unique(first, vcat(exo, filter(p -> !(p[1] in own), endo)))); by=first)
    endo = sort!(filter(p -> p[1] in own, endo); by=first)
    listed(v) = prod((isempty(t) ? "\t$n\n" : "\t$n $t\n" for (n, t) in v); init="")
    io = IOBuffer()
    isempty(dynopt) || print(io, "// --+ options: ", join(dynopt, " "), " +--\n\n")
    print(io, "var\n", listed(endo), ";\n\n")
    plist === nothing || isempty(plist) || print(io, "parameters\n", prod("\t$p\n" for p in plist), ";\n\n", calibration)
    isempty(exo) || print(io, "\n\nvarexo\n", listed(exo), ";\n")
    # to flip endogenous and exogenous variables: the macro variable InvertModel and the file model-inversion-setup.inc
    print(io, "\n@#ifdef InvertModel\n    @#if InvertModel\n        @#include \"model-inversion-setup.inc\"\n    @#endif\n@#endif\n\nmodel;\n\n")
    for (_, lhs, rhs, tag) in equations
        isempty(tag) || print(io, "\t", tag, "\n")
        print(io, "\t", lhs, " = ", rhs, ";\n\n")
    end
    print(io, "end;")
    target = _ss_path(c, ofile)
    mkpath(dirname(target))
    write(target, take!(io))
    nothing
end
