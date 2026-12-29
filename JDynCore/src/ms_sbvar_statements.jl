# The statements of the MS-SBVAR toolbox under `dynare()`, its functions for MATLAB lines in a .mod file, and the Julia functions.
#
# Ported from pydyn (pydyn/results_ms.py, pydyn/preprocessor.py `svar_identification_lines`); the MATLAB lines of the declarations follow
# MarkovSwitchingStatement, SvarStatement and SvarIdentificationStatement::writeOutput in preprocessor/src/ComputingTasks.cc of Dynare 7.2
# (Copyright (C) 2003-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.

"Statement in the preprocessor's JSON -> m-file."
const _MS_COMMANDS = Dict("ms_sbvar_estimation" => "ms_estimation", "ms_sbvar_simulation" => "ms_simulation",
    "ms_sbvar_compute_mdd" => "ms_compute_mdd", "ms_sbvar_compute_probabilities" => "ms_compute_probabilities", "ms_sbvar_irf" => "ms_irf",
    "ms_sbvar_forecast" => "ms_forecast", "ms_sbvar_variance_decomposition" => "ms_variance_decomposition")
const _MS_STATEMENTS = Set([collect(keys(_MS_COMMANDS)); "markov_switching"; "svar"; "svar_identification"; "svar_global_identification"; "sbvar"])

_ms_lit(v) = v isa Bool ? (v ? "1" : "0") : v isa AbstractString ? String(v) : isinteger(v) ? string(Int(v)) : repr(Float64(v))

"`markov_switching(...)`."
function _ms_markov_lines(o)
    c, d = Int(o["ms.chain"]), o["ms.duration"]
    many = d isa AbstractVector
    out = ["options_.ms.duration = " * (many ? "[" * join(_ms_lit.(d), ", ") * "]" : _ms_lit(d)) * ";"]
    for i in 1:Int(o["ms.number_of_regimes"])
        push!(out, "options_.ms.ms_chain($c).regime($i).duration = options_.ms.duration" * (many ? "($i)" : "") * ";")
    end
    rows = Dict((Int(r[1]), Int(r[2])) => r[3] for r in get(o, "ms.restrictions", Any[]))
    for (k, at) in enumerate(sort!(collect(keys(rows))))
        push!(out, "options_.ms.ms_chain($c).restrictions($k) = {[$(at[1]), $(at[2]), $(_ms_lit(rows[at]))]};")
    end
    out
end

"`svar(...)`."
function _ms_svar_lines(o)
    what = first(o[k] for k in ("ms.coefficients", "ms.variances", "ms.constants") if haskey(o, k))
    eq = get(o, "ms.equations", nothing)
    value = eq === nothing || isempty(eq) ? "'ALL'" : length(eq) == 1 ? string(Int(first(eq))) : "[" * join("$(Int(e));" for e in eq) * "]"
    ["options_.ms.ms_chain($(Int(o["ms.chain"]))).$what.equations = $value;"]
end

"""
`svar_identification; ... end;`: the driver's own lines; without them (the preprocessor's MATLAB output failed) from the JSON, which has
the restrictions without their lags.
"""
function _ms_identification_lines(st, names)
    given = get(st, "driver_lines", nothing)
    given === nothing || return String.(given)
    flags = ("upper_cholesky", "lower_cholesky", "constants_exclusion")
    on(k) = (v = get(st, k, 0); v != 0)
    out = ["options_.ms.$k=1;" for k in flags if on(k)]
    if !on("upper_cholesky") && !on("lower_cholesky")
        Int(get(st, "nlags", 0)) != 0 &&
            throw(ModelError("svar_identification: the lags of the restrictions could not be read (Dynare's preprocessor leaves them out of its " *
                             "JSON output, and its MATLAB output failed)"))
        append!(out, ("options_.ms.$k = cell($(length(names)),1);" for k in ("Qi", "Ri")))
        append!(out, ("options_.ms.Qi{$(r["equation_number"])}($(r["restriction_number"]), $(findfirst(==(r["variable"]), names))) = $(r["expression"]);"
                      for r in get(st, "restrictions", Any[])))
        push!(out, "options_.ms.nlags = 0;")
    end
    out
end

"Run MATLAB lines in the file's workspace, as the driver does."
function _ms_run_lines(ws, lines)
    I = ws.model.session.I
    body, _ = mparse(join(lines, "\n") * "\n")
    exec_block(I, body, ws.model.session.sc)
    _apply_matlab_options!(ws)
end

"One statement of the toolbox where it stands."
function _ms_statement!(ws, kind, st, rng)
    opts = get_or(st, "options", Dict{String,Any}())
    _ms_globals!(ws)
    kind == "markov_switching" && return _ms_run_lines(ws, _ms_markov_lines(opts))
    kind == "svar" && return _ms_run_lines(ws, _ms_svar_lines(opts))
    kind == "svar_identification" && return _ms_run_lines(ws, _ms_identification_lines(st, String.(ws.model.endo_names)))
    r = rng === nothing ? dynare_rng(ws) : rng
    if haskey(_MS_COMMANDS, kind) && get(st, "initialize", true) !== false
        _ms_initialize!(ws)
        kind == "ms_sbvar_estimation" && (ws.options_.datafile = "")
    end
    for (k, v) in opts
        if v isa AbstractDict && haskey(v, "symbol_list")                  # sbvar(vlistlog = (...))
            _setpath!(ws.options_, String(k), _cellrow(String.(v["symbol_list"])))
        else
            _setpath!(ws.options_, String(k), _option_value(String(k), v))
        end
    end
    if kind == "ms_sbvar_simulation" && (haskey(opts, "ms.mh_replic") || haskey(opts, "ms.thinning_factor")) && !haskey(opts, "ms.drop")
        _ms_put!(ws, "drop", 0.1 * _ms_number(ws, "mh_replic") * _ms_number(ws, "thinning_factor"))
    end
    if kind == "sbvar"
        _ms_sbvar!(ws, r)
    elseif kind == "svar_global_identification"
        _ms_global_identification!(ws, r)
    else
        _ms_call!(ws, _MS_COMMANDS[kind], String.(get_or(st, "symbol_list", String[])), r)
    end
    nothing
end

function _ms_call!(ws, name, varlist, rng)
    name == "ms_estimation" ? _ms_estimation!(ws, rng) :
    name == "ms_simulation" ? _ms_simulation!(ws) :
    name == "ms_compute_mdd" ? _ms_compute_mdd!(ws) :
    name == "ms_compute_probabilities" ? _ms_compute_probabilities!(ws) :
    name == "ms_irf" ? _ms_irf!(ws, varlist) :
    name == "ms_forecast" ? _ms_forecast!(ws) : _ms_variance_decomposition!(ws)
    nothing
end

# ------------------------------------------------------------------------------------------------- MATLAB lines
"The workspace of a call from MATLAB lines, with the `options_` the call is given."
function _ms_ws(I, optarg)
    ws = _bv_ws(I)
    _ms_globals!(ws)
    if optarg isa MStruct
        for k in keys(optarg)
            (k == "ms" || k == "datafile") || continue
            v = optarg[k]
            v isa MStruct && get(ws.options_, k, nothing) isa MStruct ? _merge_struct!(ws.options_[k], deepcopy(v)) : (ws.options_[k] = deepcopy(v))
        end
    end
    ws
end

_ms_varlist(v) = v isa AbstractString ? (isempty(v) ? String[] : [String(v)]) : v isa Cell ? String.(vec(v.items)) : String[]

function _register_ms_functions!()
    for name in values(_MS_COMMANDS)
        bi!(name) do I, a, nout
            k = name == "ms_irf" ? 1 : 0
            (length(a) == 3 + k && nout <= 2 && all(x -> x isa MStruct, a[k+1:end])) || merr("Invalid call to $name")
            ws = _ms_ws(I, a[k+2])
            _ms_call!(ws, name, k == 1 ? _ms_varlist(a[1]) : String[], dynare_rng(ws))
            Any[deepcopy(ws.options_), deepcopy(ws.oo_)][1:max(nout, 1)]
        end
    end
    bi!("initialize_ms_sbvar_options") do I, a, nout
        (length(a) == 2 && all(x -> x isa MStruct, a)) || merr("Invalid call to initialize_ms_sbvar_options")
        ws = _ms_ws(I, a[2])
        _ms_initialize!(ws)
        Any[deepcopy(ws.options_)]
    end
    bi!("svar_global_identification_check") do I, a, nout
        (length(a) == 1 && a[1] isa MStruct && nout <= 0) || merr("Invalid call to svar_global_identification_check")
        ws = _ms_ws(I, a[1])
        _ms_global_identification!(ws, dynare_rng(ws))
        Any[]
    end
    bi!("sbvar") do I, a, nout
        (length(a) == 2 && all(x -> x isa MStruct, a) && nout <= 0) || merr("Invalid call to sbvar")
        ws = _ms_ws(I, a[2])
        _ms_sbvar!(ws, dynare_rng(ws))
        Any[]
    end
    bi!("load_flat_file") do I, a, nout
        (length(a) == 1 && a[1] isa AbstractString && nout <= 4) || merr("Invalid call to load_flat_file")
        collect(Any, load_flat_file(a[1], _bv_ws(I).model.mod_dir))[1:max(nout, 1)]
    end
    nothing
end
_register_ms_functions!()

# ------------------------------------------------------------------------------------------------- Julia
"Names of the manual -> fields of options_.ms, where they differ."
const _MS_NAMES = Dict("error_band_percentiles" => "percentiles", "data_obs_nbr" => "forecast_data_obs",
                       "real_time_smoothed" => "real_time_smoothed_probabilities")

function _ms_julia_options(kind, kw)
    opts = Dict{String,Any}()
    for (k, v) in kw
        s = String(k)
        key = s in ("datafile", "xls_sheet", "xls_range", "forecast") ? s : "ms." * get(_MS_NAMES, s, s)
        opts[key] = v isa AbstractVector{<:AbstractString} ? Dict{String,Any}("symbol_list" => String.(v)) : v
    end
    msg = option_policy_message(kind, opts)
    msg === nothing || throw(ModelError("$kind: $msg"))
    opts
end

"""
    ms_command!(ws, name, varlist=String[]; options...) -> ws

One of Dynare's commands `"ms_estimation"`, `"ms_simulation"`, `"ms_compute_mdd"`, `"ms_compute_probabilities"`, `"ms_irf"`,
`"ms_forecast"`, `"ms_variance_decomposition"` on the workspace `dynare()` returned, with the options of the manual as keywords; as in a
.mod file, the options not given take Dynare's defaults. `datafile`, `xls_sheet` and `xls_range` are given the same way.
"""
function ms_command!(ws, name::AbstractString, varlist=String[]; kwargs...)
    kind = findfirst(==(name), _MS_COMMANDS)
    kind === nothing && throw(ArgumentError("$name is not a command of the MS-SBVAR toolbox"))
    st = Dict{String,Any}("statementName" => kind, "options" => _ms_julia_options(kind, kwargs), "symbol_list" => collect(String, varlist))
    _ms_statement!(ws, kind, st, nothing)
    ws
end

"""
    sbvar!(ws; options...) -> struct

Dynare's `sbvar` on the workspace `dynare()` returned: the constant-parameter SBVAR, with what it computes (`vlogY`, `A0hat`, `imfhat` ...).
"""
function sbvar!(ws; kwargs...)
    _ms_statement!(ws, "sbvar", Dict{String,Any}("statementName" => "sbvar", "options" => _ms_julia_options("sbvar", kwargs)), nothing)
    ws.state[:sbvar]
end
