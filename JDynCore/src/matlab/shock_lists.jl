# M_.det_shocks, M_.surprise_shocks, M_.learnt_shocks and M_.learnt_endval as the MATLAB lines of a .mod file read and write them: the struct
# arrays Dynare's driver builds from the shocks / mshocks / endval(learnt_in) blocks. A write by a MATLAB line ("the list is now this") is put
# into the executed statements (the surprise shocks: into m.options["shock_paths"]); the blocks that follow add to it, as in Dynare.

const _M_SHOCK_LISTS = ("det_shocks", "surprise_shocks", "learnt_shocks", "learnt_endval")

_entry(ps::Pair...) = MStruct(String[first(p) for p in ps], Dict{String,Any}(ps...), nothing)
_period_range(p1, p2) = p1 == p2 ? Float64(p1) : reshape(Float64.(p1:p2), 1, :)
_shock_value(m, expr) = (r = _value(m, expr; vector=true); r isa Real ? Float64(r) : reshape(Float64.(vec(r)), 1, :))

"The entries of one shocks(surprise) block, with the parameters as they are now."
_surprise_entries(m, st) =
    MStruct[_entry("exo_id" => Float64(m.ix[s["var"]]), "periods" => _period_range(Int(_numval(v["period1"])), Int(_numval(v["period2"]))),
                   "value" => _shock_value(m, v["value"])) for s in st["surprise_shocks"] for v in s["values"]]
"The entries of `M_.<field>` at this point of the file."
function _shock_entries(m, field::AbstractString)
    out = MStruct[]
    if field == "surprise_shocks"
        for st in get(m.options, "shock_paths", Any[])
            get(st, "surprise", false) == true || continue
            append!(out, haskey(st, "_entries") ? st["_entries"] : _surprise_entries(m, st))
        end
        return out
    end
    dctx = _pf_date_context(m)
    period(x, what="period") = _pf_period(x, what, dctx)
    exo_det = exo_det_names(m)
    for st in executed(m)
        kind = st["statementName"]
        if kind == "_matlab_M_"
            st["field"] == field && (out = copy(st["entries"]))
        elseif kind == "endval" && haskey(st, "learnt_in") && field == "learnt_endval"
            lin = Float64(period(st["learnt_in"], "learnt_in"))
            for d in get_or(st, "vals", [])
                push!(out, _entry("learnt_in" => lin, "exo_id" => Float64(m.ix[d["name"]]), "type" => String(get(d, "type", "level")),
                                  "value" => _shock_value(m, d["value"])))
            end
        elseif kind in ("shocks", "mshocks") && haskey(st, "learnt_in")
            field == "learnt_shocks" || continue
            lin = Float64(period(st["learnt_in"], "learnt_in"))
            get(st, "overwrite", false) == true && filter!(e -> !(haskey(e, "learnt_in") && e["learnt_in"] == lin), out)
            for d in get_or(st, "learnt_shocks", []), v in d["values"]
                push!(out, _entry("learnt_in" => lin, "exo_id" => Float64(m.ix[d["var"]]), "periods" => _period_range(period(v["period1"]), period(v["period2"])),
                                  "type" => String(get(v, "type", "level")), "value" => _shock_value(m, v["value"])))
            end
        elseif kind in ("shocks", "mshocks") && get(st, "surprise", false) != true && field == "det_shocks"
            get(st, "overwrite", false) == true && empty!(out)
            typ = kind == "shocks" ? "level" : (get(st, "relative_to_initval", false) == true ? "multiply_initial_steady_state" : "multiply_steady_state")
            for d in get_or(st, "deterministic_shocks", [])
                det = !haskey(m.ix, d["var"])
                det && !(d["var"] in exo_det) && continue
                id = det ? findfirst(==(d["var"]), exo_det) : m.ix[d["var"]]
                for v in d["values"]
                    push!(out, _entry("exo_det" => det, "exo_id" => Float64(id), "type" => typ,
                                      "periods" => _period_range(period(v["period1"]), period(v["period2"])), "value" => _shock_value(m, v["value"])))
                end
            end
        end
    end
    out
end

_shock_list(entries) = isempty(entries) ? SArray(String[], MStruct[], (0, 0)) : _sarray(entries[1]._keys, entries, (length(entries), 1))

const _SHOCK_TYPES = Dict("det_shocks" => ("level", "multiply_steady_state", "multiply_initial_steady_state"),
    "learnt_shocks" => ("level", "add", "multiply", "multiply_steady_state", "multiply_initial_steady_state"),
    "learnt_endval" => ("level", "add", "multiply"))

"""
One entry of a shock list as JDyn's solvers take it: `(exo, exo_det, type, learnt_in, runs)`, `runs` the (first period, last period, value)
pieces. An entry that Dynare's solvers could not use is an error.
"""
function _shock_use(m, e::MStruct, field)
    function need(f)
        haskey(e, f) && !(e[f] isa AbstractMatrix && isempty(e[f])) || throw(ModelError("M_.$field: an entry has no '$f'"))
        e[f]
    end
    whole(x, f) = x isa Real && isinteger(x) && x >= 1 ? Int(x) : throw(ModelError("M_.$field: '$f' must be a positive integer"))
    det = haskey(e, "exo_det") && truth(e["exo_det"])
    exo = whole(need("exo_id"), "exo_id")
    exo <= (det ? length(exo_det_names(m)) : m.n_exo) || throw(ModelError("M_.$field: exo_id = $exo is out of range"))
    typ = "level"
    if field != "surprise_shocks"
        typ = need("type")
        typ isa AbstractString && typ in _SHOCK_TYPES[field] || throw(ModelError("M_.$field: type '$typ' is not one JDyn can apply"))
    end
    lin = field in ("learnt_shocks", "learnt_endval") ? whole(need("learnt_in"), "learnt_in") : 1
    val = need("value")
    is_num(val) || throw(ModelError("M_.$field: 'value' must be numeric"))
    val = vec(farr(val))
    field == "learnt_endval" && (length(val) == 1 || throw(ModelError("M_.$field: 'value' must be a scalar")))
    field == "learnt_endval" && return (; exo, det, type=String(typ), learnt_in=lin, runs=[(0, 0, val[1])])
    per = need("periods")
    is_num(per) || throw(ModelError("M_.$field: 'periods' must be numeric"))
    ps = [whole(x, "periods") for x in vec(farr(per))]
    (length(val) == 1 || length(val) == length(ps)) || throw(ModelError("M_.$field: $(length(val)) values for $(length(ps)) periods"))
    contiguous = all(k -> ps[k+1] == ps[k] + 1, 1:length(ps)-1)
    runs = contiguous && length(val) == 1 ? [(ps[1], ps[end], val[1])] : [(p, p, val[length(val) == 1 ? 1 : i]) for (i, p) in enumerate(ps)]
    (; exo, det, type=String(typ), learnt_in=lin, runs)
end

"A MATLAB line assigns `M_.<field> = value`."
function _set_shock_list!(m, field::AbstractString, value)
    entries = value isa SArray ? copy(value.items) : value isa MStruct ? MStruct[value] :
              value isa AbstractMatrix && isempty(value) ? MStruct[] : merr("M_.$field must be a struct array")
    entries = MStruct[deepcopy(e) for e in entries]
    if field == "surprise_shocks"
        paths = get!(m.options, "shock_paths", Any[])
        filter!(p -> get(p, "surprise", false) != true, paths)
        isempty(entries) || push!(paths, Dict{String,Any}("statementName" => "shocks", "surprise" => true, "_entries" => entries))       # []: occbin.setup leaves SHOCKS as it is
        return
    end
    push!(executed(m), Dict{String,Any}("statementName" => "_matlab_M_", "field" => String(field), "entries" => entries))
    field == "det_shocks" || return
    # the model's own copy of M_.det_shocks (level shocks, as _shocks! fills it); an entry that is still incomplete is refused by the solvers
    empty!(m.det_shocks)
    haskey(m.cache, :det_shocks_exo_det) && empty!(m.cache[:det_shocks_exo_det])
    for e in entries
        u = try
            _shock_use(m, e, field)
        catch x
            x isa ModelError || rethrow()
            continue
        end
        u.type == "level" || continue
        for (p1, p2, v) in u.runs
            u.det ? push!(get!(m.cache, :det_shocks_exo_det, Tuple{Int,Any,Any,Float64}[]), (u.exo, p1, p2, v)) : push!(m.det_shocks, (u.exo, p1, p2, v))
        end
    end
end

"`M_.<field> = ...` seen by the replay of the perfect-foresight statements."
function _pf_apply_list!(ws, m, st)
    field = st["field"]
    field == "det_shocks" && empty!(ws.det_shocks)
    field == "learnt_shocks" && empty!(ws.learnt_shocks)
    field == "learnt_endval" && empty!(ws.learnt_endval)
    for e in st["entries"]
        u = _shock_use(m, e, field)
        u.det && continue
        for (p1, p2, v) in u.runs
            if field == "det_shocks"
                push!(ws.det_shocks, (u.exo, p1, p2, v, u.type))
            elseif field == "learnt_shocks"
                push!(ws.learnt_shocks, Dict{String,Any}("learnt_in" => u.learnt_in, "exo" => u.exo, "p1" => p1, "p2" => p2, "type" => u.type, "value" => v))
            else
                push!(ws.learnt_endval, Dict{String,Any}("learnt_in" => u.learnt_in, "exo" => u.exo, "type" => u.type, "value" => v))
            end
        end
    end
end
