# The model seen from MATLAB (M_, options_, oo_), the .mod-file session that runs MATLAB lines in
# order with the Dynare statements, and MATLAB steady-state files (port of pydyn/matlab.py).

# ====================================================================== hosts
mutable struct HostM <: HostStruct
    h::Any
    cells::Dict{String,Cell}
    results::Any                   # dynare(): the workspace's M_ (an MStruct); the fields below are read from it
end
HostM(h, cells) = HostM(h, cells, nothing)
mutable struct HostOptions <: HostStruct
    store::MStruct                 # model.matlab_options: what the .mod file assigned
    unknown::Set{String}           # fields a Dynare command has overwritten since
    defaults_valid::Bool
    assigned::Set{String}          # fields the MATLAB lines assigned since the workspace last took them over (dynare())
    results::Any                   # dynare(): the workspace's options_ (an MStruct), which the commands of the file write to; reads see it
    pending::Vector{Pair{Vector{String},Any}}     # dynare(): the assignments (path => value, or `_GONE`) that the workspace has not taken over yet, in their order
    gone::Set{Vector{String}}      # fields of `base` that the file has removed
    left::Dict{String,Any}         # what a command left in a field of options_ (`leave_option!`): name => (the workspace's value then, the value left)
    base::Any                      # what options_ holds before any command (`dynare_default_options` with the fields that depend on the model)
end
HostOptions(store, unknown, valid) = HostOptions(store, unknown, valid, Set{String}(), nothing, Pair{Vector{String},Any}[], Set{Vector{String}}(), Dict{String,Any}(), nothing)
mutable struct HostOO <: HostStruct
    session::Any
    results::Any                   # dynare(): the workspace's oo_ (an MStruct), which MATLAB lines read and write
end
HostOO(session) = HostOO(session, nothing)

"What MATLAB code can see of a model. A live host writes through to the model."
mutable struct Host
    model::Any
    params::Vector{Float64}
    sigma::Matrix{Float64}
    sigma_tainted::Bool
    params_row::Bool
    readonly::Bool                  # true for the M_ a steady-state file or helper sees through "global"
    tainted::Set{Int}               # parameters whose value in Dynare is unknown to JDyn
    taint_why::String
    nwrites::Int
    params_extra::Vector{Float64}   # elements of an M_.params assigned longer than the model's parameter vector (Octave keeps them; Dynare reads by index)
    M::HostM
    options::HostOptions
    oo::HostOO
end
function Host(model; params=nothing, live=false)
    p = live ? model.params : Vector{Float64}(params === nothing ? model.params : params)
    s = live ? model.Sigma_e : copy(model.Sigma_e)
    h = Host(model, p, s, false, false, false, Set{Int}(), "", 0, Float64[], HostM(nothing, Dict{String,Cell}()),
             HostOptions(model.matlab_options, Set{String}(), true), HostOO(nothing))
    h.M.h = h
    h
end

host_M(h::Host) = h.M
host_options(h::Host) = h.options
host_oo(h::Host) = h.oo
host_is_param(h::Host, name) = haskey(h.model.ip, name)

function _pidx(h::Host, name, what)
    i = get(h.model.ip, name, nothing)
    i === nothing && merr("$what: parameter name $name doesn't exist")
    i
end
function host_set_param(h::Host, name, value)
    i = _pidx(h, name, "set_param_value")
    h.readonly && _unsup("a steady-state file or helper function calls set_param_value")
    h.params[i] = scalar(value, "parameter value")
    delete!(h.tainted, i)
    h.nwrites += 1
end
function host_get_param(h::Host, name)
    i = _pidx(h, name, "get_param_by_name")
    i in h.tainted && throw(Unsupported("the value of parameter $name is unknown ($(h.taint_why))", "tainted"))
    h.params[i]
end
function host_set_shock_stderr(h::Host, name, value)
    i = get(h.model.ix, name, nothing)
    i === nothing && merr("Shock name $name doesn't exist")
    h.readonly && _unsup("a steady-state file or helper function calls set_shock_stderr_value")
    h.sigma[i, i] = scalar(value)^2
    h.nwrites += 1
end

# ---- M_
const _M_SCALARS = ["param_nbr", "endo_nbr", "exo_nbr", "orig_endo_nbr", "exo_det_nbr", "maximum_lag", "maximum_lead",
                    "maximum_endo_lag", "maximum_endo_lead"]
const _M_NAMES = ["param_names", "endo_names", "exo_names"]
"M_ fields of the declaration-order counts (dr_ordering): nstatic, npred, nboth, nfwrd, nspred = npred + nboth, nsfwrd = nfwrd + nboth."
const _M_COUNTS = ("nstatic", "npred", "nboth", "nfwrd", "nspred", "nsfwrd")
const _M_HISTVAL = ("endo_histval", "exo_histval")
"Fields of M_ that only the workspace holds (dynare()): in a copy of M_ too."
const _M_RESULTS = ("endo_histval", "exo_histval", "H", "Correlation_matrix", "Correlation_matrix_ME", "sigma_e_is_diagonal", "osr", "csn", "lead_lag_incidence",
                    "matched_moments", "matched_irfs", "matched_irfs_weights")
"The blocks of method_of_moments (src/mom_run.jl): plain fields that MATLAB lines read and write."
_m_mom(name) = startswith(name, "matched_")                       # and copies of them (M_.matched_moments_orig = M_.matched_moments)
"The sparsity patterns of the model's Jacobians (the preprocessor's JSON; Dynare's driver writes them as int32 rows, here doubles):
the arguments the generated `<fname>.dynamic_g1` / `<fname>.static_g1` take (src/model_functions.jl)."
const _M_SPARSE = ("dynamic_g1_sparse_rowval", "dynamic_g1_sparse_colval", "dynamic_g1_sparse_colptr",
                   "static_g1_sparse_rowval", "static_g1_sparse_colval", "static_g1_sparse_colptr")
field_names(M::HostM) = vcat(["params", "Sigma_e", "Skew_e", "fname", "dname", "eq_nbr"], _M_SCALARS, collect(_M_COUNTS), _M_NAMES,
                             _het_is_model(M.h.model) ? _het_M_fields(M.h.model) : String[])
function snapshot(M::HostM)
    s = MStruct()
    s._kind = "M_"
    for f in field_names(M)
        s[f] = get_field(M, f)
    end
    if M.results !== nothing
        for f in Iterators.flatten((_M_RESULTS, filter(k -> _m_mom(k) && !(k in _M_RESULTS), keys(M.results))))
            haskey(M.results, f) && !haskey(s, f) && (s[f] = ret_(deepcopy(M.results[f])))
        end
    end
    for f in _M_SHOCK_LISTS
        s[f] = get_field(M, f)
    end
    s["hessian_eq_zero"] = peek_field(M, "hessian_eq_zero")
    s
end
ret_(v) = v isa AbstractMatrix{Float64} ? ret(v) : v
_is_correlation(C, n) = size(C) == (n, n) && all(i -> C[i, i] == 1, 1:n) && all(C[i, j] == C[j, i] && abs(C[i, j]) <= 1 for i in 1:n for j in 1:i)
function restore!(M::HostM, value)
    (value isa MStruct && value._kind == "M_") || _unsup("replacing M_ by something that is not a copy of M_")
    cur = Dict(f => peek_field(M, f; raw=true) for f in field_names(M) if !(f in ("params", "Sigma_e")))
    for f in keys(value)
        (f in ("params", "Sigma_e") || f in _HET_M_FIELDS) && continue
        f == "Skew_e" && (_same_value(value[f], peek_field(M, f)) || set_field!(M, f, value[f]); continue)
        v = value[f]
        f == "hessian_eq_zero" && v == peek_field(M, f) && continue
        if f in _M_SHOCK_LISTS
            _same_value(v, get_field(M, f)) || set_field!(M, f, v)
            continue
        end
        if f in ("H", "Correlation_matrix", "Correlation_matrix_ME")
            # fields set_all_parameters / set_parameters_locally write: JDyn keeps the declared covariance structure, so the value must be that one
            cv = peek_field(M, f)
            if f == "Correlation_matrix" && is_num(v) && _is_correlation(arr(v), M.h.model.n_exo)         # estimated correlations: the new matrix counts from now on
                M.h.model.options["Correlation_matrix"] = Matrix{Float64}(arr(v))
                M.results !== nothing && haskey(M.results, f) && (M.results[f] = Matrix{Float64}(arr(v)))
                continue
            end
            (is_num(v) && is_num(cv) && size(arr(v)) == size(arr(cv)) && arr(v) == arr(cv)) ||
                _unsup("M_ is replaced by a struct whose field '$f' was changed (estimated correlations or measurement errors)")
            continue
        end
        if f in ("endo_histval", "exo_histval") && M.results !== nothing
            M.results[f] = deepcopy(v isa Real ? fill(Float64(v), 1, 1) : v)
            continue
        end
        if (f in _M_RESULTS || _m_mom(f)) && M.results !== nothing
            haskey(M.results, f) && _same_value(v, ret_(M.results[f])) && continue
            (f in ("osr", "csn", "sigma_e_is_diagonal") || _m_mom(f)) && (M.results[f] = deepcopy(v); continue)
        end
        ok = haskey(cur, f) && (v === cur[f] || (is_num(v) && is_num(cur[f]) && arr(v) == arr(cur[f])) ||
                                (v isa AbstractString && v == cur[f]) || (v isa Cell && cur[f] isa Cell && v.items == cur[f].items))
        ok || _unsup("M_ is replaced by a struct whose field '$f' was changed")
    end
    isempty(setdiff(Set(keys(cur)), Set(keys(value)))) || _unsup("M_ is replaced by a struct with fewer fields")
    set_field!(M, "params", value["params"])
    set_field!(M, "Sigma_e", value["Sigma_e"])
end
_m_result(M::HostM, name) = M.results !== nothing && (name in ("osr", "csn", "lead_lag_incidence", "sigma_e_is_diagonal") || _m_mom(name)) && haskey(M.results, name)
has_field(M::HostM, name) = name in _M_SHOCK_LISTS || name == "hessian_eq_zero" || _m_result(M, name) || name in field_names(M) || name in _M_COUNTS || (name in _M_SPARSE && haskey(M.h.model.raw, name)) || name in ("H", "Correlation_matrix_ME", "Correlation_matrix") ? true : (name in _M_HISTVAL && M.results !== nothing) ? true : _semi_has(M.h.model, name) ? true : throw(Unsupported("JDyn does not know whether M_ has a field '$name'", "results"))
get_field(M::HostM, name) = peek_field(M, name)
function peek_field(M::HostM, name; raw=false)
    h = M.h; m = h.model
    name in _M_SHOCK_LISTS && return _shock_list(_shock_entries(m, name))
    name in _HET_M_FIELDS && _het_is_model(m) && name in _het_M_fields(m) && return deepcopy(_het_M(m)[name])
    if name == "params"
        if !isempty(h.tainted) && !raw
            bad = [m.param_names[i] for i in sort(collect(h.tainted))][1:min(end, 5)]
            throw(Unsupported("M_.params: the value of $bad is unknown ($(h.taint_why))", "tainted"))
        end
        isempty(h.params_extra) || return reshape(vcat(h.params, h.params_extra), :, 1)
        length(h.params) == 1 && return h.params[1]
        return h.params_row ? reshape(copy(h.params), 1, :) : reshape(copy(h.params), :, 1)
    end
    name == "Skew_e" && return copy(skew_table(m))
    if name == "Sigma_e"
        (h.sigma_tainted && !raw) && throw(Unsupported("M_.Sigma_e is unknown ($(h.taint_why))", "tainted"))
        return ret(copy(h.sigma))
    end
    name == "hessian_eq_zero" && return _hessian_eq_zero_dynare(m)         # a logical in Dynare's M_ (disp_th_moments reads it)
    name == "param_nbr" && return Float64(length(m.param_names))
    name == "eq_nbr" && return Float64(isempty(get_or(m.raw, "model", Any[])) ? m.n_endo : length(m.raw["model"]))
    name == "endo_nbr" && return Float64(m.n_endo)
    name == "exo_nbr" && return Float64(m.n_exo)
    name == "orig_endo_nbr" && return Float64(orig_endo_nbr(m))
    name == "exo_det_nbr" && return Float64(n_exo_det(m))
    if name in _M_COUNTS
        cnt = dr_ordering(m.lead_lag_incidence)[3]
        return Float64(name == "nspred" ? cnt.npred + cnt.nboth : name == "nsfwrd" ? cnt.nfwrd + cnt.nboth : getproperty(cnt, Symbol(name)))
    end
    name in ("maximum_lag", "maximum_lead", "maximum_endo_lag", "maximum_endo_lead") && return Float64(m.info[name])
    if name in ("endo_names_tex", "exo_names_tex", "param_names_tex", "endo_names_long", "exo_names_long", "param_names_long")
        return get!(M.cells, name) do
            sec = startswith(name, "endo") ? "endogenous" : startswith(name, "exo") ? "exogenous" : "parameters"
            key = endswith(name, "tex") ? "texName" : "longName"
            Cell(Any[String(get(d, key, d["name"])) for d in m.raw[sec]], (length(m.raw[sec]), 1))
        end
    end
    if name in _M_NAMES
        return get!(M.cells, name) do
            names = name == "param_names" ? m.param_names : name == "endo_names" ? m.endo_names : m.exo_names
            Cell(Any[names...], (length(names), 1))
        end
    end
    name == "fname" && return m.name
    name == "dname" && return dname(m)
    _m_result(M, name) && return ret_(deepcopy(M.results[name]))
    name in _M_SPARSE && haskey(m.raw, name) && return reshape(Float64[x for x in m.raw[name]], 1, :)
    if name in _M_HISTVAL && M.results !== nothing         # dynare(): M_.endo_histval / exo_histval live in the workspace's M_
        return haskey(M.results, name) ? deepcopy(M.results[name]) : zeros(0, 0)
    end
    _semi_has(m, name) && return semi_M(m)[name]          # M_.var, M_.pac, ... (src/pac.jl)
    if name in ("H", "Correlation_matrix_ME", "Correlation_matrix")      # read-only views of the covariance structure
        if M.results !== nothing && haskey(M.results, name)
            return deepcopy(M.results[name])
        end
        name == "H" && return me_H(m, m.varobs)
        name == "Correlation_matrix_ME" && return me_corr_matrix(m, m.varobs)
        return copy(declared_correlation_matrix(m))
    end
    throw(Unsupported("M_.$name is not available in JDyn", "results"))
end
function set_field!(M::HostM, name, value)
    h = M.h
    h.readonly && _unsup("a steady-state file or helper function writes to the global M_")
    name in _M_SHOCK_LISTS && return _set_shock_list!(h.model, name, value)
    if name == "params"
        v = farr(value)
        n = length(h.params)
        if size(v) == (1, n) && n > 1
            h.params_row = true
        elseif size(v) == (n, 1) || (length(v) == 1 && n == 1)
            h.params_row = false
        elseif size(v, 2) == 1 && size(v, 1) > n
            # Octave's M_.params is a plain field: a longer column is stored whole, and Dynare's code reads the first param_nbr entries
            # (tests/trend-component-and-var-models/tcm8.mod assigns the 62 parameters of tcm6.mod to a 58-parameter model)
            h.params .= v[1:n, 1]
            h.params_extra = Float64.(v[n+1:end, 1])
            empty!(h.tainted)
            h.nwrites += 1
            return
        else
            merr("M_.params must remain a vector of $n elements (assigned $(size(v,1))x$(size(v,2)))")
        end
        h.params_extra = Float64[]
        h.params .= vec(v)
        empty!(h.tainted)
        h.nwrites += 1
    elseif name == "Sigma_e"
        v = farr(value)
        n = size(h.sigma, 1)
        size(v) == (n, n) || merr("M_.Sigma_e must remain a $(n)x$(n) matrix")
        h.sigma .= v
        h.sigma_tainted = false
        h.nwrites += 1
    elseif name == "Skew_e"
        A = Matrix{Float64}(farr(value))
        isempty(A) || size(A, 2) == 4 || merr("M_.Skew_e must have four columns (three indices of shocks and a value)")
        set_skew_table!(h.model, isempty(A) ? zeros(0, 4) : A)
        M.results === nothing || (M.results["Skew_e"] = copy(skew_table(h.model)))
        h.nwrites += 1
    elseif (name in _M_HISTVAL || name == "csn" || _m_mom(name)) && M.results !== nothing
        M.results[name] = deepcopy(value)
    elseif name == "H" && M.results !== nothing
        v = farr(value)
        size(v) == (length(h.model.varobs), length(h.model.varobs)) || merr("M_.H must be a square matrix of the size of the observed variables")
        set_me_H!(h.model, v)
        M.results["H"] = Matrix{Float64}(v)
    elseif name == "sigma_e_is_diagonal" && M.results !== nothing
        v = farr(value)
        set_sigma_e_flag!(h.model, !isempty(v) && all(!=(0), v))
    else
        _unsup("assignment to M_.$name is not supported")
    end
end
can_assign_sub(::HostM) = true
function assign_sub!(M::HostM, name, args, value)
    h = M.h
    h.readonly && _unsup("a steady-state file or helper function writes to the global M_")
    if name == "params"
        n = length(h.params)
        isempty(h.params_extra) || _unsup("an indexed assignment into an M_.params longer than the model's parameter vector")
        col = h.params_row ? reshape(copy(h.params), 1, :) : reshape(copy(h.params), :, 1)
        new = arr(assign_index(col, args, value))
        size(new) != size(col) && merr("M_.params must not change size")
        length(args) in (1, 2) || merr("bad index into M_.params")
        k = _lin_index(args[1], n)
        h.params .= vec(new)
        setdiff!(h.tainted, k)
        h.nwrites += 1
    elseif name == "Sigma_e"
        new = farr(assign_index(h.sigma, args, value))
        size(new) != size(h.sigma) && merr("M_.Sigma_e must not change size")
        h.sigma .= new
        h.nwrites += 1
    elseif (name in _M_HISTVAL || _m_mom(name)) && M.results !== nothing
        cur = haskey(M.results, name) ? M.results[name] : _m_mom(name) ? Cell(Any[], (0, 0)) : zeros(0, 0)
        M.results[name] = assign_index(cur, args, value)
    elseif name == "H" && M.results !== nothing
        set_field!(M, "H", assign_index(me_H(h.model, h.model.varobs), args, value))
    elseif name == "Skew_e"
        set_field!(M, name, assign_index(copy(skew_table(h.model)), args, value))
    elseif name in _M_SHOCK_LISTS                        # M_.det_shocks(2) = []
        set_field!(M, name, _sa_assign(peek_field(M, name), args, value))
    else
        _unsup("assignment to M_.$name is not supported")
    end
end

# ---- options_
"Dynare 7.2 defaults (matlab/default_option_values.m) valid until a Dynare command runs."
const OPTION_DEFAULTS = Dict{String,Any}("order" => 2.0, "irf" => 40.0, "periods" => 0.0, "drop" => 100.0, "replic" => 50.0,
    "ar" => 5.0, "solve_algo" => 4.0, "solve_tolf" => eps(Float64)^(1 / 3), "solve_tolx" => eps(Float64)^(2 / 3),
    "hp_filter" => 0.0, "pruning" => false, "loglinear" => false, "linear" => false, "nocorr" => false,
    "nomoments" => false, "k_order_solver" => false, "logged_steady_state" => 0.0)
"Options no Dynare command changes unless it is given them (forget! records that): their default stays valid after a command ran (options_.ar: only stoch_simul(ar=) writes it)."
const STABLE_DEFAULTS = Set(["ar"])

# Under dynare() the commands of the file have run where they stand, so options_ is what Dynare's would be at this line: Dynare 7.2's defaults
# (default_options.json: options_ as its driver leaves it for a model without commands, from an Octave run; the same file as pydyn's), then
# the workspace's options_ (what the commands were given or set), then what the MATLAB lines assigned since the last command. A field that
# none of them has is one that Dynare may set inside a command: reading it is "not known", never an empty value.
# An assignment is noted as (path, value) in the order of the lines (`pending`), a removed field as (path, _GONE); the next command writes the list into the
# workspace's options_ (`_apply_matlab_options!`) and a line that reads options_ before that sees it on top. So the last writer of a field wins, whoever it is: a
# line that writes the value it wrote before counts when a command has changed the field since, and a saved copy put back removes what was added. Commands that
# work on a copy in Dynare (stoch_simul, the decompositions) get options_ back as the driver handed it to them (`_LOCAL_OPTION_KINDS`), so that the next command
# does not see what they set inside. `left` is only for values that Dynare's options_ holds and JDyn's commands must not read.
const _DYNARE_DEFAULTS = Ref{Union{Nothing,MStruct}}(nothing)
const _DEFAULTS_FILE = joinpath(@__DIR__, "..", "default_options.json")
include_dependency(_DEFAULTS_FILE)
const _DEFAULTS_TEXT = read(_DEFAULTS_FILE, String)
_default_value(v::Bool) = v
_default_value(v::Real) = Float64(v)
_default_value(v::AbstractString) = String(v)
function _default_value(v::AbstractDict)
    if !haskey(v, "\$")
        s = MStruct()
        for (k, x) in v
            y = _default_value(x)
            y === missing || (s[String(k)] = y)
        end
        return s
    end
    k = v["\$"]
    k == "s0" && return ""
    k == "x" && return missing                                   # a struct array: not represented
    shape = Tuple(Int.(v["shape"]))
    k == "c" && return Cell(Any[_default_value(x) for x in v["data"]], shape)
    d = Float64[x isa AbstractString ? parse(Float64, x) : Float64(x) for x in v["data"]]
    k == "b" ? (length(d) == 1 ? d[1] != 0 : reshape(d .!= 0, shape)) : ret(reshape(d, shape))
end
"Dynare 7.2's options_ after the driver of a model without commands (shared: copy before changing)."
function dynare_default_options()
    _DYNARE_DEFAULTS[] === nothing && (_DYNARE_DEFAULTS[] = _default_value(JSON.parse(_DEFAULTS_TEXT; dicttype=Dict{String,Any})))
    _DYNARE_DEFAULTS[]::MStruct
end
"The defaults for model `m`: the fields that hold its name, and options_.steadystate_flag (1: a steady-state file, 2: a steady_state_model block)."
function model_default_options(m)
    s = deepcopy(dynare_default_options())
    s["dirname"] = m.name
    s["ms"]["file_tag"] = m.name
    s["steadystate_flag"] = m.steady_state_model !== nothing ? 2.0 : m.steady_state_file !== nothing ? 1.0 : 0.0
    for k in ("block", "bytecode", "use_dll"); s[k] = () -> k in model_block_options(m); end          # read when asked for: the model's own option list
    occ = s["occbin"]
    s["occbin"] = () -> isempty(m.occbin_constraints) ? occ : _occbin_default_options(m)
    s
end
"options_.occbin after the occbin_constraints block (occbin.set_default_options, from an Octave run); dates are not represented."
const _OCCBIN_DEFAULTS_FILE = joinpath(@__DIR__, "..", "occbin_default_options.json")
include_dependency(_OCCBIN_DEFAULTS_FILE)
const _OCCBIN_DEFAULTS_TEXT = read(_OCCBIN_DEFAULTS_FILE, String)
const _OCCBIN_DEFAULTS = Ref{Union{Nothing,MStruct}}(nothing)
function _occbin_default_options(m)
    _OCCBIN_DEFAULTS[] === nothing && (_OCCBIN_DEFAULTS[] = _default_value(JSON.parse(_OCCBIN_DEFAULTS_TEXT; dicttype=Dict{String,Any})))
    s = deepcopy(_OCCBIN_DEFAULTS[]::MStruct)
    s["write_regimes"]["filename"] = m.name * "_occbin_regimes"
    s["irf"]["exo_names"] = Cell(Any[String(v) for v in m.exo_names], (length(m.exo_names), 1))
    s["posterior_importance_sampling"]["orig_dname"] = s["posterior_importance_sampling"]["orig_fname"] = m.name
    s["simul"]["endo_init"] = ret(zeros(m.n_endo, 1))
    s["simul"]["exo_pos"] = ret(reshape(Float64.(1:m.n_exo), 1, :))
    s["simul"]["SHOCKS"] = ret(zeros(1, m.n_exo))
    s
end
_base_options(O) = O.base === nothing ? dynare_default_options() : O.base::MStruct
_overlay(a, b) = deepcopy(b)
function _overlay(a::MStruct, b::MStruct)
    s = MStruct(); s._kind = b._kind
    for k in keys(a); haskey(b, k) || (s[k] = deepcopy(a[k])); end
    for k in keys(b); s[k] = haskey(a, k) ? _overlay(a[k], b[k]) : deepcopy(b[k]); end
    s
end
"Options that hold MATLAB source: the JSON output gives them with the quotes doubled, as they stand in the driver's string."
const _QUOTED_OPTIONS = ("optim_opt", "fsolve_options")
"""
A command of Dynare changed options_.<name> inside (the estimation sets options_.nobs, first_obs, qz_criterium, ...), or did not keep a change that
JDyn's command keeps in the workspace: MATLAB lines read `value` until a later command or line of the file writes the field.
"""
leave_option!(O::HostOptions, name, value) = (O.left[name] = (deepcopy(get(O.results, name, nothing)), value); nothing)
struct _Gone end
"In `pending`: the field was removed."
const _GONE = _Gone()
"Write `v` at `path` of the struct `s`; what is no struct on the way becomes one, as in an assignment to a field of []."
function _put_path!(s::MStruct, path, v)
    for p in path[1:end-1]
        haskey(s, p) && s[p] isa MStruct || (s[p] = MStruct())
        s = s[p]
    end
    s[path[end]] = v
    nothing
end
"Remove the field at `path`, if it is there."
function _drop_path!(s::MStruct, path)
    for p in path[1:end-1]
        haskey(s, p) && s[p] isa MStruct || return nothing
        s = s[p]
    end
    haskey(s, path[end]) && delete!(s, path[end])
    nothing
end
_set_path!(s::MStruct, path, v) = v === _GONE ? _drop_path!(s, path) : _put_path!(s, path, deepcopy(v))
"""
What turns the struct `old` into `new`: `f(path, value)` for every field that differs, `f(path, _GONE)` for one that `new` lacks. Every place that takes over a struct of
options (a saved copy put back, a struct handed to a command) goes through here, so that added, changed and removed fields all count.
"""
function _each_change(f, new::MStruct, old::MStruct, path::Vector{String}=String[])
    for k in collect(String, keys(new))
        v = new[k]
        if haskey(old, k)
            w = old[k]
            _same_value(v, w) && continue
            v isa MStruct && w isa MStruct && (_each_change(f, v, w, [path; k]); continue)
        end
        f([path; k], v)
    end
    for k in collect(String, keys(old)); haskey(new, k) || f([path; k], _GONE); end
    nothing
end
"A MATLAB line assigns options_.<path> (dynare()): noted in the order of the lines, for the next command and for the lines that read it."
function _write_option!(O::HostOptions, path::Vector{String}, v)
    if v isa MStruct
        old = _live_option(O, path[1])
        for p in path[2:end]; old = old isa MStruct && haskey(old, p) ? old[p] : missing; end
        old isa MStruct && return _each_change((q, w) -> _note_option!(O, q, w), v, old, path)
    end
    _note_option!(O, path, v)
end
function _note_option!(O::HostOptions, path::Vector{String}, v)
    n = length(path)
    filter!(e -> !(length(first(e)) >= n && view(first(e), 1:n) == path), O.pending)          # an earlier value of the field, or of one inside it
    push!(O.pending, path => (v === _GONE ? v : deepcopy(v)))
    v === _GONE && push!(O.gone, path)
    n > 1 && haskey(O.store, path[1]) && (O.store[path[1]] = deepcopy(O.store[path[1]]))          # (the workspace may hold the same object)
    _set_path!(O.store, path, v)
    delete!(O.unknown, path[1])
    nothing
end
"The value that a command left in options_.<name> is in force: the workspace's own has not changed since."
_left_holds(O::HostOptions, name) = haskey(O.left, name) && _same_value(O.left[name][1], get(O.results, name, nothing))
"options_.<path> has been given the value `v` (by a line or by a statement's option), which replaces what a command had left there; `held`: `_left_holds` before that."
function _after_write!(O::HostOptions, path, v, held::Bool)
    haskey(O.left, path[1]) || return nothing
    w = O.left[path[1]][2]
    held && length(path) > 1 && w isa MStruct || (delete!(O.left, path[1]); return nothing)
    w = deepcopy(w)
    _set_path!(w, path[2:end], v)
    leave_option!(O, path[1], w)
end

"The value of options_.<name> at this point of the file (dynare() only), or `missing` when nobody has set it."
function _live_option(O::HostOptions, name)
    here = [e for e in O.pending if first(e)[1] == name]
    if any(e -> length(first(e)) == 1, here)                        # a line has assigned the whole field since the last command
        v = missing
    else
        v = _command_option(O, name)
    end
    for (path, w) in here
        if length(path) == 1
            v = w === _GONE ? missing : deepcopy(w)
        else
            v isa MStruct || (v = MStruct())
            _set_path!(v, path[2:end], w)
        end
    end
    v
end
"What the commands have made of options_.<name>, without the lines after the last one."
function _command_option(O::HostOptions, name)
    D = _base_options(O)
    v = haskey(D, name) ? D[name] : missing
    v isa Function && (v = v())
    for g in O.gone
        g[1] == name || continue
        length(g) == 1 ? (v = missing) : v isa MStruct && (v = deepcopy(v); _drop_path!(v, g[2:end]))
    end
    haskey(O.results, name) && (v = v === missing ? O.results[name] : _overlay(v, O.results[name]))
    if _left_holds(O, name)
        w = O.left[name][2]
        w === missing && throw(Unsupported("options_.$name was changed by a Dynare command; its value is not known to JDyn", "results"))
        v = v === missing ? w : _overlay(v, w)
    end
    v isa AbstractString && name in _QUOTED_OPTIONS && (v = replace(v, "\'\'" => "\'"))
    v === missing ? missing : deepcopy(v)
end
function _live_names(O::HostOptions)
    names = unique(vcat(collect(String, keys(_base_options(O))), collect(String, keys(O.results)), collect(String, keys(O.left)), String[first(e)[1] for e in O.pending]))
    any(g -> length(g) == 1, O.gone) || return names
    filter(k -> !([k] in O.gone) || _live_option(O, k) !== missing, names)
end
"Whether two MATLAB values are the same (NaN equals NaN)."
function _same_value(x, y)
    x isa MStruct && y isa MStruct && return Set(keys(x)) == Set(keys(y)) && all(_same_value(x[k], y[k]) for k in keys(x))
    x isa SArray && y isa SArray && return x.shape == y.shape && issetequal(x.names, y.names) && all(_same_value(p, q) for (p, q) in zip(x.items, y.items))
    x isa Cell && y isa Cell && return x.shape == y.shape && all(_same_value(p, q) for (p, q) in zip(x.items, y.items))
    (x isa AbstractArray) == (y isa AbstractArray) ? isequal(x, y) : false
end
field_names(O::HostOptions) = O.results === nothing ? copy(O.store._keys) : _live_names(O)
"A command has changed options_.<name>, its value is not known, and no line has assigned it since."
_not_known(O::HostOptions, name) = haskey(O.left, name) && O.left[name][2] === missing && _left_holds(O, name) && !any(e -> first(e) == [name], O.pending)
function snapshot(O::HostOptions; model_block::Bool=true)
    s = MStruct()
    if O.results !== nothing
        for k in _live_names(O)
            !model_block && k in ("block", "bytecode", "use_dll") && continue       # these need the macro-expanded file
            _not_known(O, k) && continue                                           # left out of the copy
            s[k] = _live_option(O, k)
        end
        s._kind = "options_"
        return s
    end
    for k in O.store._keys
        k in O.unknown || (s[k] = O.store[k])
    end
    s._kind = "options_"
    s
end
function restore!(O::HostOptions, value)
    (value isa MStruct && value._kind == "options_") || _unsup("replacing options_ by something that is not a copy of options_")
    if O.results !== nothing                     # only the fields that differ are assignments of the file; one that the copy does not have goes
        return _each_change((q, w) -> _note_option!(O, q, w), value, snapshot(O))
    end
    empty!(O.store._keys); empty!(O.store._vals)
    for k in keys(value); O.store[k] = value[k]; end
    empty!(O.unknown)
end
function has_field(O::HostOptions, name)
    O.results === nothing || return _live_option(O, name) !== missing
    (haskey(O.store, name) || ((O.defaults_valid || name in STABLE_DEFAULTS) && haskey(OPTION_DEFAULTS, name))) && return true
    throw(Unsupported("JDyn does not know Dynare's default for options_.$name", "results"))
end
"A Dynare command was given these options: the fields of options_ it sets are no longer known."
forget!(O::HostOptions, options) = (for k in keys(options); push!(O.unknown, split(string(k), ".")[1]); end)
function get_field(O::HostOptions, name)
    if O.results !== nothing
        v = _live_option(O, name)
        v === missing && throw(Unsupported("options_.$name is not known to JDyn (not a default of Dynare 7.2 and not set by the file or its commands)", "results"))
        return v
    end
    name in O.unknown && throw(Unsupported("options_.$name was changed by a Dynare command; its value is not known to JDyn", "results"))
    haskey(O.store, name) && return O.store[name]
    if (O.defaults_valid || name in STABLE_DEFAULTS) && haskey(OPTION_DEFAULTS, name)
        v = OPTION_DEFAULTS[name]
        return v isa Bool ? v : Float64(v)
    end
    throw(Unsupported("options_.$name has not been set in the .mod file (Dynare's defaults are not known to JDyn)", "results"))
end
function peek_field(O::HostOptions, name; raw=false)
    if O.results !== nothing                     # the target of an assignment: a struct keeps only what the file assigned, an array starts from its value
        v = _live_option(O, name)
        return v === missing ? nothing : v
    end
    name in O.unknown && throw(Unsupported("options_.$name was changed by a Dynare command; its value is not known to JDyn", "results"))
    get(O.store, name, nothing)
end
set_field!(O::HostOptions, name, value) =
    O.results === nothing ? (O.store[name] = value; delete!(O.unknown, name); push!(O.assigned, name)) : _write_option!(O, String[name], value)
"`options_.a.b(i).c = value` under dynare(): the fields named before the first index or the first value that is no struct are the path that is written."
function _assign_option!(I::Interp, O::HostOptions, name, chain, i, value, sc)
    path, v = String[name], missing
    if i < length(chain)
        v = _live_option(O, name)
        while i < length(chain) && chain[i+1] isa FieldE && (v === missing || v isa MStruct || v isa AbstractMatrix && isempty(v))
            acc = chain[i+1]
            f = acc.name !== nothing ? acc.name : ev(I, acc.dyn, sc)
            f isa AbstractString || merr("dynamic field name must be a char array")
            v = v isa MStruct && haskey(v, f) ? v[f] : missing
            push!(path, String(f)); i += 1
        end
    end
    _write_option!(O, path, i == length(chain) ? value : _assign_chain(I, v === missing ? nothing : v, chain, i + 1, value, sc))
    O
end

# ---- oo_
# While loading (JDyn.load) results do not exist; under dynare() commands run in place and oo_ is the
# workspace's struct, read and written by MATLAB lines with value semantics.
_oo_results(O::HostOO) = O.results
_no_oo(what) = throw(Unsupported(what, "results"))
"Fields of oo_ that global_initialization.m sets to [] before the first statement (they stay out of JDyn's oo_ until something fills them)."
const _OO_EMPTY = ("exo_simul", "endo_simul", "dr", "exo_det_simul", "initial_steady_state", "initial_exo_steady_state")
snapshot(O::HostOO) = O.results === nothing ? _no_oo("oo_ (results) is not available while the model is loaded") : deepcopy(O.results)
function restore!(O::HostOO, value)
    O.results === nothing && _no_oo("assignment to oo_")
    value isa MStruct || merr("oo_ must be a struct")
    r = O.results
    empty!(r._keys); empty!(r._vals)
    for k in keys(value)
        r[k] = deepcopy(value[k])
    end
end
has_field(O::HostOO, name) = O.results === nothing ? _no_oo("oo_ (results) is not available while the model is loaded") : haskey(O.results, name) || name in _OO_EMPTY
field_names(O::HostOO) = O.results === nothing ? _no_oo("oo_ (results) is not available while the model is loaded") : copy(keys(O.results))
function get_field(O::HostOO, name)
    if O.results !== nothing && haskey(O.results, name)
        return deepcopy(O.results[name])
    end
    (O.session !== nothing && name in ("steady_state", "exo_steady_state")) && return oo_vector(O.session, name)
    (O.results === nothing && O.session !== nothing && _semi_oo_has(O.session.model, name)) && return O.session.model.cache[:semi_oo][name]
    O.results !== nothing && (name in _OO_EMPTY ? (return zeros(0, 0)) : merr("Reference to non-existent field '$name'."))
    throw(Unsupported("oo_.$name: results are not available while the model is loaded", "results"))
end
function peek_field(O::HostOO, name; raw=false)
    O.results === nothing && _no_oo("oo_.$name: results are not available while the model is loaded")
    haskey(O.results, name) ? O.results[name] : nothing
end
set_field!(O::HostOO, name, value) = O.results === nothing ? _no_oo("assignment to oo_.$name") : (O.results[name] = value)

# ====================================================================== .mod-file session
struct EscapeSig <: Exception
    u::Unsupported
end
struct TryUnknown <: Exception
    u::Unsupported
end

mutable struct Info
    writes::Set{String}
    calib::Union{Nothing,String}
    dyn::Vector{Any}
    all::Bool
    paths::Bool
    has_return::Bool
    has_break::Bool
    solves::Bool
    count::Int
end
Info() = Info(Set{String}(), nothing, Any[], false, false, false, false, false, 0)

"Dynare statements that only declare or store something (they never call the steady-state file)."
const DECL_KINDS = Set(["param_init", "initval", "endval", "histval", "shocks", "mshocks", "heteroskedastic_shocks", "varobs",
    "estimated_params", "estimated_params_init", "estimated_params_bounds", "estimated_params_remove",
    "occbin_constraints", "observation_trends", "native", "verbatim", "write_latex_dynamic_model",
    "write_latex_static_model", "write_latex_original_model", "write_latex_steady_state_model",
    "collect_latex_files", "write_latex_definitions", "set_time", "estimation_data", "planner_objective",
    "osr_params", "optim_weights", "matched_moments", "matched_irfs", "matched_irfs_weights", "var_model",
    "pac_model", "trend_component_model", "var_expectation_model", "perfect_foresight_setup",
    "perfect_foresight_solver", "initval_file", "histval_file", "homotopy", "occbin_setup",
    "load_params_and_steady_state", "save_params_and_steady_state", "options", "model_info", "conditional_forecast_paths"])
"Dynare statements that compute or display: inside a block whose condition is unknown they are skipped."
const COMPUTE_KINDS = Set(["model_comparison", "bvar_density", "bvar_forecast", "bvar_irf", "steady", "check", "stoch_simul", "estimation", "osr", "forecast", "calib_smoother", "identification",
    "model_diagnostics", "model_info", "resid", "rplot", "perfect_foresight_setup",
    "perfect_foresight_solver", "shock_decomposition", "realtime_shock_decomposition",
    "plot_shock_decomposition", "initial_condition_decomposition", "conditional_forecast",
    "plot_conditional_forecast", "sensitivity", "dynare_sensitivity", "irf_calibration", "moment_calibration", "extended_path", "simul",
    "write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model",
    "write_latex_steady_state_model", "collect_latex_files", "write_latex_definitions", "occbin_solver",
    "occbin_graph", "occbin_write_regimes_xls", "method_of_moments", "ramsey_policy", "discretionary_policy",
    "evaluate_planner_objective", "save_params_and_steady_state", "smoother2histval", "smoother_2_histval", "dynasave",
    "dynatype", "bvar_density", "bvar_forecast", "bvar_irf", "ms_sbvar_estimation", "ms_sbvar_simulation",
    "ms_sbvar_compute_mdd", "ms_sbvar_compute_probabilities", "ms_sbvar_irf", "ms_sbvar_forecast",
    "ms_sbvar_variance_decomposition", "sbvar", "svar_global_identification", "prior_posterior_function", "generate_irfs",
    "perfect_foresight_with_expectation_errors_setup", "perfect_foresight_with_expectation_errors_solver",
    "heterogeneity_solve", "heterogeneity_simulate", "heterogeneity_compute_steady_state",
    "heterogeneity_load_steady_state"])
const _OPTION_FREE_KINDS = Set(["param_init", "initval", "endval", "histval", "shocks", "mshocks", "native", "verbatim",
    "estimated_params", "estimated_params_init", "estimated_params_bounds", "varobs"])
const _EVALUATED_KINDS = Set(["param_init", "initval", "endval", "shocks", "load_params_and_steady_state"])
const _ESTIMATING = Set(["estimation", "method_of_moments", "osr", "dynare_sensitivity", "sensitivity", "ms_sbvar_estimation"])
const _OO_INPUTS = ("steady_state", "exo_steady_state", "exo_det_steady_state")

"Runs the statements of a .mod file: Dynare statements through the model, native MATLAB lines through
the interpreter, in source order and under the same control flow."
mutable struct ModSession
    model::Any
    host::Host
    I::Interp
    sc::Scope
    skipped::Vector{Tuple{String,String,String,Int}}
    skipped_keys::Set{Tuple{String,String}}
    path_edits::Bool
    est_params::Set{String}
    current::Any
    in_try::Int
    ss_params_::Union{Nothing,Set{Int}}
    any_taint::Bool
    ss_warned::Bool
    oo_numeric::Bool
    oo_written::Set{String}
    pending::Any                    # (params, oo) of a 'steady' whose result has not been needed yet
    oo_failed::Union{Nothing,String}
    statements::Vector{Any}
    on_command::Any                 # dynare(): called after every Dynare statement, to run commands in place
end

function ModSession(model)
    host = Host(model; live=true)
    I = Interp(model.mod_dir, host)
    I.jlfuncs = Dict{String,Any}(k => v for (k, v) in model.functions if !haskey(model.matlab_functions, k))
    s = ModSession(model, host, I, I.base, Tuple{String,String,String,Int}[], Set{Tuple{String,String}}(), false,
                   Set{String}(), nothing, 0, nothing, false, false, false, Set{String}(), nothing, nothing, Any[], nothing)
    I.session = s
    I.load_hook = _mod_load
    host.oo.session = s
    pre = _PRESET_VARS[]                             # variables of a driver script that ran `dynare ... noclearall`
    pre === nothing || merge!(I.base.vars, pre)
    s
end

session_error(s::ModSession, msg, cause=nothing) = ModelError(String(msg), cause)

function record!(s::ModSession, text, kind, why, n=1)
    key = (first(join(split(string(text)), " "), 120), string(kind))
    if !(key in s.skipped_keys)              # a statement skipped in every pass of a loop is reported once
        push!(s.skipped_keys, key)
        push!(s.skipped, (key[1], key[2], first(_whymsg(why), 160), n))
    end
    nothing
end
_whymsg(w) = w isa Exception ? (hasfield(typeof(w), :msg) ? w.msg : sprint(showerror, w)) : string(w)

function warn_skipped(s::ModSession)
    s.path_edits && ALLOW_RANDOM[] && @warn "MATLAB code in the .mod file writes simulation paths or results (oo_.*); JDyn ignores these assignments, so a perfect-foresight simulation may differ from Dynare's"
    isempty(s.skipped) && return
    kinds = Dict{String,Int}()
    for (_, k, _, n) in s.skipped
        kinds[k] = get(kinds, k, 0) + n
    end
    label = Dict("plot" => "plotting", "results" => "use of results (oo_, options_ defaults, ...)", "function" => "unknown functions",
                 "file" => "file input/output", "random" => "random numbers", "syntax" => "unsupported syntax",
                 "tainted" => "dependent on skipped statements", "eval" => "dynamic code", "environment" => "MATLAB environment",
                 "display" => "display", "block" => "blocks with an unknown condition", "feature" => "unsupported features")
    parts(ks) = join(["$n $(get(label, k, k))" for (k, n) in sort(collect(ks); by=kv -> -kv[2])], ", ")
    firsts(l) = join(["$(repr(t)) ($w)" for (t, _, w, _) in l[1:min(end, 3)]], "; ")
    later = ALLOW_RANDOM[] ? () : ("plot", "results", "random", "file", "display")
    # JDyn.load reads the model without running the file: what needs results, random numbers, plots or files is dynare()'s to run, and so is what depends on it
    if !isempty(later) && any(k -> haskey(kinds, k), later)
        (any(x -> x[2] == "function" || x[2] == "syntax" || x[2] == "eval" || x[2] == "feature", s.skipped)) || (later = (later..., "tainted", "block"))
    end
    wait, never = filter(p -> p[1] in later, kinds), filter(p -> !(p[1] in later), kinds)
    isempty(wait) || @info "JDyn.load reads the model without running the file. $(sum(values(wait))) statement(s) of its MATLAB code need a run ($(parts(wait))): dynare() executes them. First: $(firsts([x for x in s.skipped if x[2] in later])). Full list: model.matlab_skipped"
    isempty(never) || @warn "MATLAB code in the .mod file: $(sum(values(never))) statement(s) not executed ($(parts(never))). In them JDyn found no write to M_ or to a parameter; variables they assign are treated as unknown. First: $(firsts([x for x in s.skipped if !(x[2] in later)])). Full list: model.matlab_skipped"
end

# ---- static analysis
function _scan_expr!(s::ModSession, e, info::Info, seen::Set{String})
    nodes = walk(e)
    literal_eval = Set(objectid(n.base) for n in nodes if n isa IndexE && n.base isa Id && n.base.name == "eval" &&
                       length(n.args) == 1 && n.args[1] isa Str)
    for n in nodes
        objectid(n) in literal_eval && continue
        name = nothing
        if n isa IndexE && n.base isa Id
            name = n.base.name
        elseif n isa Id
            name = n.name
        elseif n isa FieldE
            path = _dotted(n)
            if path !== nothing && path in MUTATOR_DOTTED && !has_var(s.I, s.sc, split(path, ".")[1])
                info.calib === nothing && (info.calib = "it calls the Dynare function $path, which writes to M_")
            end
        end
        (name === nothing || has_var(s.I, s.sc, name)) && continue
        if name == "eval" && n isa IndexE && length(n.args) == 1 && n.args[1] isa Str
            try
                body, funcs = mparse(n.args[1].v)
                isempty(funcs) || throw(ParseError("function"))
                _scan!(s, body, info, seen)
            catch e
                e isa ParseError || rethrow()
                info.calib === nothing && (info.calib = "eval of text that cannot be parsed")
            end
            continue
        end
        name == "load" && (info.all = true)
        name in SOLVE_FUNCS && (info.solves = true)
        if name in ("clear", "clearvars")
            info.calib === nothing && (info.calib = "it clears variables in a way JDyn cannot follow")
        end
        if name in MUTATORS
            info.calib === nothing && (info.calib = "it calls $name")
        elseif has_mfile(s.I, name) && !(name in seen)
            push!(seen, name)
            u = unit(s.I, name)
            if u isa ParseError
                info.calib === nothing && (info.calib = "$name.m cannot be parsed")
            elseif is_script(u)
                _scan!(s, u.body, info, seen)
            else
                sub = Info()
                for f in values(u.funcs)
                    _scan!(s, f.body, sub, seen)
                    if any(x -> x isa GlobalS, walk(f.body))
                        sub.calib === nothing && (sub.calib = "$name.m declares global variables")
                    end
                end
                info.calib === nothing && (info.calib = sub.calib)
            end
        end
    end
end

function _target!(s::ModSession, t, info::Info)
    e, firstf = t, nothing
    while !(e isa Id)
        (e isa FieldE && e.base isa Id) && (firstf = e.name)
        e = e.base
    end
    if e.name == "M_"
        info.calib === nothing && (info.calib = "it assigns to M_")
    elseif e.name == "oo_"
        if firstf in _OO_INPUTS
            info.calib === nothing && (info.calib = "it assigns to oo_.$firstf")
        end
        info.paths = true
    elseif e.name != "options_"
        push!(info.writes, e.name)
    end
end

function _scan!(s::ModSession, stmts, info::Info, seen::Set{String})
    for st in stmts
        if st isa DynS
            push!(info.dyn, st)
            continue
        end
        info.count += 1
        if st isa Assign
            for x in st.targets
                x === nothing && continue
                _target!(s, x, info)
                _scan_expr!(s, Any[a for n in walk(x) if n isa IndexE for a in n.args], info, seen)
            end
            _scan_expr!(s, st.rhs, info, seen)
        elseif st isa ExprStmt
            _scan_expr!(s, st.e, info, seen)
            if st.e isa Id && !has_var(s.I, s.sc, st.e.name) && !haskey(BUILTINS, st.e.name) &&
               !haskey(LAZY, st.e.name) && !has_mfile(s.I, st.e.name)
                info.all = true          # could be a script that is not next to the .mod file
            end
        elseif st isa CommandS
            st.name in ("load", "clear", "clearvars") && (info.all = true)
            if st.name in ("dynare", "run", "cd", "chdir") || (st.name in ("clear", "clearvars") && !isempty(strip(st.args)))
                info.calib === nothing && (info.calib = "it runs '$(first(join(split(something(st.text, st.name)), " "), 60))'")
            end
        elseif st isa Unparsed
            txt = replace(st.text, r"'[^']*'" => "''")
            ids = Set(m.captures[1] for m in eachmatch(r"(?<![\w.])([A-Za-z]\w*)", txt))
            am = match(r"(?<![=<>~!])=(?!=)", txt)
            plain = am !== nothing && !occursin(r"\+\+|--|[-+*/^|&\\]=", txt) && !occursin("unterminated", st.why)
            target = plain ? txt[1:am.offset-1] : txt
            if occursin(r"\b(M_|oo_|global|persistent)\b", target) || !isempty(intersect(ids, MUTATORS)) ||
               any(d -> occursin(d, txt), MUTATOR_DOTTED)
                info.calib === nothing && (info.calib = "it cannot be parsed and may write to the model")
            end
            written = setdiff(Set(m.captures[1] for m in eachmatch(r"(?<![\w.])([A-Za-z]\w*)", target)), Set(HOST_GLOBALS))
            union!(info.writes, written)
            (!plain && am === nothing && occursin(r"^\s*[A-Za-z]\w*\s*$", txt)) && (info.all = true)
        elseif st isa IfS
            for (c, b) in st.clauses
                _scan_expr!(s, c, info, seen)
                _scan!(s, b, info, seen)
            end
            _scan!(s, st.orelse, info, seen)
        elseif st isa ForS
            st.var === nothing || push!(info.writes, st.var)
            _scan_expr!(s, st.e, info, seen)
            sub = Info()
            _scan!(s, st.body, sub, seen)
            _merge!(info, sub; loop=true)
        elseif st isa WhileS
            _scan_expr!(s, st.cond, info, seen)
            sub = Info()
            _scan!(s, st.body, sub, seen)
            _merge!(info, sub; loop=true)
        elseif st isa SwitchS
            _scan_expr!(s, st.e, info, seen)
            for (c, b) in st.cases
                _scan_expr!(s, c, info, seen)
                _scan!(s, b, info, seen)
            end
            _scan!(s, something(st.default, Any[]), info, seen)
        elseif st isa TryS
            _scan!(s, st.body, info, seen)
            _scan!(s, st.handler, info, seen)
            st.ident === nothing || push!(info.writes, st.ident)
        elseif st isa ReturnS
            info.has_return = true
        elseif st isa BreakS || st isa ContinueS
            info.has_break = true
        end
    end
end

function _merge!(info::Info, sub::Info; loop=false)
    union!(info.writes, sub.writes)
    info.calib === nothing && (info.calib = sub.calib)
    append!(info.dyn, sub.dyn)
    info.all |= sub.all
    info.paths |= sub.paths
    info.count += sub.count
    info.has_return |= sub.has_return
    info.solves |= sub.solves
    loop || (info.has_break |= sub.has_break)
end

analyze(s::ModSession, stmts) = (info = Info(); _scan!(s, stmts, info, Set{String}()); info)

# ---- taints
function taint!(s::ModSession, info::Info, why)
    ws = s.sc.vars
    s.any_taint = true
    if info.solves && !isempty(ss_params(s))
        union!(s.host.tainted, ss_params(s))
        s.host.taint_why = "a Dynare solution function was called in code that was not executed"
    end
    if info.all
        s.I.open_world = true
        for k in collect(keys(ws))
            ws[k] = Tainted(why)
        end
    end
    for k in info.writes
        ws[k] = Tainted(why)
    end
    info.paths && (s.path_edits = true)
end

_root_name(t) = (while !(t isa Id); t = t.base; end; t.name)

"Indices of the parameters a steady-state computation may change."
function ss_params(s::ModSession)
    if s.ss_params_ === nothing
        m = s.model
        idx = Set{Int}()
        if m.steady_state_fn !== nothing
            idx = Set(1:length(m.param_names))
        elseif m.steady_state_model !== nothing
            names = Set{String}()
            for (lhs, _) in m.steady_state_model
                lhs isa String ? push!(names, lhs) : union!(names, lhs)
            end
            idx = Set(m.ip[n] for n in names if haskey(m.ip, n))
        elseif m.steady_state_file !== nothing
            idx = Set(1:length(m.param_names))
            endswith(m.steady_state_file, ".jl") || try
                body, funcs = mparse(read(m.steady_state_file, String))
                main = _first_func(funcs)
                main === nothing && throw(ParseError("no function"))
                out = length(main.outs) >= 3 ? main.outs[2] : nothing
                direct = any(n -> n isa Assign && any(x -> x !== nothing && !(x isa Id) && _root_name(x) in (out, "M_"), n.targets), walk(main.body))
                if !direct
                    assigned = Set(_root_name(x) for n in walk(main.body) if n isa Assign for x in n.targets if x !== nothing)
                    idx = Set(m.ip[n] for n in assigned if haskey(m.ip, n))
                end
            catch e
                (e isa ParseError || e isa SystemError) || rethrow()
            end
        end
        s.ss_params_ = idx
    end
    s.ss_params_
end

function after_compute!(s::ModSession, kind, why)
    h, m = s.host, s.model
    new = copy(ss_params(s))
    if kind in _ESTIMATING
        union!(new, Set(m.ip[n] for n in s.est_params if haskey(m.ip, n)))
        h.sigma_tainted = true
        h.taint_why = why
    end
    if !isempty(new)
        union!(h.tainted, new)
        h.taint_why = why
    end
    shadow_results!(s, kind)
end

# the preprocessor removes the `$` of an escaped date (`dates('$2000Q1')`) from the lines it writes into the driver, strings included;
# its JSON keeps it
_strip_date_dollars(s) = occursin('$', s) ? replace(s, r"\$(-?\d+(?:[AaYy]|[HhSs][12]|[Qq][1-4]|[Mm](?:1[0-2]|[1-9])|[Ww]\d{1,2}))(?!\w)" => s"\1") : s

# ---- execution
function run!(s::ModSession, statements)
    s.statements = collect(Any, statements)
    m = s.model
    local body, funcs
    if any(st -> st["statementName"] in ("native", "verbatim"), statements)
        lines = Any[st["statementName"] == "native" ? _strip_date_dollars(st["string"]) :
                   st["statementName"] == "verbatim" ? st["string"] : (:dyn, k) for (k, st) in enumerate(statements)]
        try
            body, funcs = mparse(lines)
        catch e
            e isa ParseError || rethrow()
            throw(session_error(s, "MATLAB code in the .mod file cannot be parsed: $(e.msg)"))
        end
    else
        body, funcs = Any[DynS(k, nothing) for k in 1:length(statements)], Dict{String,Any}()
    end
    s.sc.funcs = funcs
    for (i, st) in enumerate(body)
        try
            run_stmt!(s, st)
        catch e
            if e isa ReturnSig
                break
            elseif e isa BreakSig || e isa ContinueSig
                throw(session_error(s, "MATLAB break/continue outside a loop in the .mod file"))
            elseif e isa EscapeSig
                rest = body[i+1:end]
                info = analyze(s, rest)
                _refuse_if_calibrating(s, info, "the rest of the file after a 'return' whose condition is unknown", e.u)
                taint!(s, info, "not executed")
                record!(s, "(rest of the file after a conditional return)", "block", e.u, info.count)
                break
            elseif e isa Unsupported
                throw(session_error(s, "MATLAB code in the .mod file cannot be interpreted at $(_where(s)): $(e.msg)", e))
            elseif e isa MatlabError
                throw(session_error(s, "MATLAB error in the .mod file at $(_where(s)): $(e.msg)", e))
            else
                rethrow()
            end
        end
    end
    m.matlab_skipped = Any[(t, k, w) for (t, k, w, _) in s.skipped]
    warn_skipped(s)
end

_where(s::ModSession) = s.current === nothing ? "?" : repr(first(join(split(string(something(s.current.text, ""))), " "), 100))

function _refuse_if_calibrating(s::ModSession, info::Info, what, u)
    bad = [s.statements[d.k]["statementName"] for d in info.dyn if !(s.statements[d.k]["statementName"] in COMPUTE_KINDS)]
    if info.calib !== nothing || !isempty(bad)
        why = info.calib !== nothing ? info.calib : "it contains the Dynare statement(s) $(sort(unique(bad)))"
        throw(session_error(s, "MATLAB code changes the model and cannot be interpreted: $what: $why. Reason: $(_whymsg(u))"))
    end
end

function undecidable!(s::ModSession, st, u)
    info = analyze(s, Any[st])
    _refuse_if_calibrating(s, info, "block $(repr(first(join(split(st.text), " "), 100)))", u)
    taint!(s, info, "block $(repr(first(st.text, 50))) was not executed")
    for d in info.dyn
        kind = s.statements[d.k]["statementName"]
        after_compute!(s, kind, "'$kind' inside a block that was not executed")
        forget!(s.host.options, get_or(s.statements[d.k], "options", Dict()))
        if kind == "steady"
            s.pending, s.oo_failed = nothing, "a 'steady' statement is inside a block that was not executed"
        end
    end
    record!(s, st.text, "block", u, info.count)
    if info.has_return || (info.has_break && !(st isa ForS || st isa WhileS))
        throw(EscapeSig(u))
    end
end

run_block!(s::ModSession, stmts) = (for st in stmts; run_stmt!(s, st); end)

function run_stmt!(s::ModSession, st)
    I, sc = s.I, s.sc
    tick(I)
    if st isa DynS
        s.current = st
        return exec_dyn!(s, st)
    end
    if st isa Assign || st isa ExprStmt || st isa CommandS || st isa GlobalS || st isa Unparsed
        s.current = st
        n0 = s.host.nwrites
        try
            if st isa Assign && st.rhs isa IndexE && st.rhs.base isa Id && st.rhs.base.name in SOLVE_FUNCS &&
               !has_var(I, sc, st.rhs.base.name) &&
               (!(haskey(BUILTINS, st.rhs.base.name) || is_shipped(st.rhs.base.name)) || s.host.oo.results === nothing)   # under dynare() they run
                s.in_try > 0 && throw(TryUnknown(Unsupported("$(st.rhs.base.name) is not run while loading", "function")))
                info = analyze(s, Any[st])
                info.calib = nothing
                taint!(s, info, "output of $(st.rhs.base.name)")
                on_solve!(s, false)
                info.paths && (s.pending = nothing; s.oo_failed = "oo_ was assigned from $(st.rhs.base.name)")
                return record!(s, st.text, "function", "$(st.rhs.base.name) is not run while loading")
            end
            return exec_simple(I, st, sc)
        catch e0
            e = matlab_error(e0)                    # a Julia exception of an operator: a MATLAB error or something the interpreter cannot do
            e isa Unsupported || (e === e0 ? rethrow() : throw(e))
            s.host.nwrites != n0 && throw(session_error(s, "MATLAB statement changed the model before failing: $(_where(s)): $(e.msg)"))
            info = analyze(s, Any[st])
            info.calib !== nothing && throw(session_error(s, "MATLAB statement changes the model and cannot be interpreted: $(_where(s)): $(info.calib). Reason: $(e.msg)"))
            s.in_try > 0 && throw(TryUnknown(e))
            taint!(s, info, "$(repr(first(join(split(something(st.text, "")), " "), 60))) was not executed")
            return record!(s, something(st.text, ""), e.kind, e)
        end
    end
    if st isa IfS || st isa SwitchS
        try
            if st isa IfS
                for (cond, body) in st.clauses
                    s.current = st
                    truth(ev(I, cond, sc)) && return run_block!(s, body)
                end
                return run_block!(s, st.orelse)
            else
                s.current = st
                body = switch_body(I, st, sc)
                return (body === nothing || isempty(body)) ? nothing : run_block!(s, body)
            end
        catch e
            (e isa Unsupported && s.current === st) || rethrow()
            return undecidable!(s, st, e)
        end
    end
    if st isa ForS
        s.current = st
        values = try
            for_values(I, st, sc)
        catch e
            e isa Unsupported || rethrow()
            return undecidable!(s, st, e)
        end
        isempty(values) && (sc.vars[st.var] = I.empty_loop_value)
        for v in values
            tick(I)
            sc.vars[st.var] = v
            try
                run_block!(s, st.body)
            catch e
                e isa BreakSig && break
                e isa ContinueSig && continue
                e isa EscapeSig && return undecidable!(s, st, e.u)
                rethrow()
            end
        end
        return nothing
    end
    if st isa WhileS
        while true
            tick(I)
            s.current = st
            c = try
                truth(ev(I, st.cond, sc))
            catch e
                e isa Unsupported || rethrow()
                return undecidable!(s, st, e)
            end
            c || break
            try
                run_block!(s, st.body)
            catch e
                e isa BreakSig && break
                e isa ContinueSig && continue
                e isa EscapeSig && return undecidable!(s, st, e.u)
                rethrow()
            end
        end
        return nothing
    end
    if st isa TryS
        n0 = s.host.nwrites
        s.in_try += 1
        try
            return run_block!(s, st.body)
        catch e
            if e isa TryUnknown
                s.in_try -= 1
                try
                    s.host.nwrites != n0 && throw(session_error(s, "MATLAB try block changed the model before a statement that cannot be interpreted: $(e.u.msg)"))
                    return undecidable!(s, st, e.u)
                finally
                    s.in_try += 1
                end
            elseif e isa MatlabError
                s.in_try -= 1
                try
                    st.ident === nothing || (sc.vars[st.ident] = MStruct(["message" => e.msg, "identifier" => e.id, "stack" => MStruct()]))
                    return run_block!(s, st.handler)
                finally
                    s.in_try += 1
                end
            else
                rethrow()
            end
        finally
            s.in_try -= 1
        end
    end
    st isa BreakS && throw(BreakSig())
    st isa ContinueS && throw(ContinueSig())
    st isa ReturnS && throw(ReturnSig())
    throw(session_error(s, "unsupported MATLAB statement in the .mod file: $(repr(something(st.text, "")))"))
end

function _json_text(obj)
    out = String[]
    stack = Any[obj]
    while !isempty(stack)
        o = pop!(stack)
        if o isa AbstractString
            push!(out, o)
        elseif o isa AbstractDict
            append!(stack, collect(values(o)))
        elseif o isa AbstractVector
            append!(stack, o)
        end
    end
    join(out, " ")
end

function exec_dyn!(s::ModSession, st)
    stj = s.statements[st.k]
    kind = stj["statementName"]
    m, ws, h = s.model, s.sc.vars, s.host
    st.text = "<$(kind)$(kind == "param_init" ? " " * stj["name"] : "")>"
    if kind in _EVALUATED_KINDS
        payload = kind == "param_init" ? get(stj, "value", "") : stj
        txt = payload isa AbstractString ? payload : _json_text(payload)
        ids = setdiff(Set(mt.match for mt in eachmatch(r"[A-Za-z_]\w*", txt)), union(Set(keys(m.ie)), Set(keys(m.ix))))
        bad = sort([n for n in ids if get(ws, n, nothing) isa Tainted && !haskey(m.ip, n)])
        isempty(bad) || throw(session_error(s, "the Dynare statement $(st.text) uses the MATLAB variable(s) $bad, whose value JDyn could not compute: $(ws[bad[1]].why)"))
        badp = sort([n for n in ids if haskey(m.ip, n) && m.ip[n] in h.tainted])
        isempty(badp) || throw(session_error(s, "the Dynare statement $(st.text) uses parameter(s) $badp, whose value at this point JDyn does not know: $(h.taint_why)"))
    end
    if kind in ("initval", "endval")
        _exec_statement!(m, stj)
        stj = _as_executed(m, stj)
    else
        kind == "param_init" || (stj = _as_executed(m, stj))
        _exec_statement!(m, stj)
    end
    push!(executed(m), stj)
    if kind == "param_init"
        i = get(m.ip, stj["name"], 0)
        i > 0 && delete!(h.tainted, i)
        h.nwrites += 1
        ws[stj["name"]] = i > 0 ? m.params[i] : _value(m, stj["value"])          # Dynare's driver also creates this workspace variable
    elseif kind in ("estimated_params", "osr_params")
        get(stj, "overwrite", false) == true && empty!(s.est_params)
        union!(s.est_params, Set(mt.match for mt in eachmatch(r"[A-Za-z_]\w*", _json_text(stj)) if haskey(m.ip, mt.match)))
    end
    if !(kind in _OPTION_FREE_KINDS)
        h.options.defaults_valid = false
        forget!(h.options, get_or(stj, "options", Dict()))
    end
    # Dynare's steady and stoch_simul write oo_ and M_ only; the workspace variables named after the model's variables
    # (and <endo>_<shock> irfs) appear when the .mod file calls send_endogenous_variables_to_workspace or
    # send_irfs_to_workspace, which the interpreter runs itself. Their results were tainted before (shadow_results!), which
    # made `n0 = n0_fss` in an endval block after 'steady' refuse when the model has an endogenous variable n0.
    if kind in ("steady", "stoch_simul")
        # under dynare() the command itself runs below and leaves M_.params and oo_.steady_state; the plain Model API works them out here
        s.on_command === nothing ? on_solve!(s, kind == "steady") : (s.pending = nothing)
    elseif kind in ("check", "resid")
    elseif !(kind in DECL_KINDS) && s.on_command === nothing
        # under dynare() the command runs below, in place: M_.params, M_.Sigma_e and oo_ then hold what it left, and every later line may read them
        after_compute!(s, kind, "it may have been changed by '$kind'")
    end
    s.on_command === nothing && return
    if s.in_try == 0
        s.on_command(stj)
    else
        # inside the file's `try`: an error() of the command is caught there (a refusal of JDyn's is not), and M_ and oo_ are then as before the
        # command, because Dynare's commands are functions that return them (steady works on the global ones)
        oo = h.oo.results
        before = kind == "steady" || oo === nothing ? nothing : (_content(deepcopy(oo)), copy(m.params), copy(m.Sigma_e))
        try
            s.on_command(stj)
        catch e
            e2 = _as_matlab_error(e)
            e2 === e && rethrow()
            before === nothing || (_set_content!(oo, before[1]); m.params .= before[2]; m.Sigma_e .= before[3])
            throw(e2)
        end
    end
    if kind in ("steady", "stoch_simul")
        setdiff!(h.tainted, ss_params(s))
        h.nwrites += 1
        s.pending, s.oo_failed, s.oo_written, s.oo_numeric = nothing, nothing, Set{String}(), false
    end
    nothing
end

# ---- what 'steady' and 'stoch_simul' leave in M_ and oo_
"Steady state for the calibration and starting values Dynare had at a 'steady' statement."
function _steady_at(s::ModSession, params, oo)
    m = s.model
    saved = m.initval
    m.initval = copy(oo)
    try
        return with_logger(NullLogger()) do
            steady_state(m; params=copy(params), exo=Float64[get(oo, v, 0.0) for v in m.exo_names])
        end
    finally
        m.initval = saved
    end
end

"""Dynare's steady and stoch_simul store in M_.params the parameters the steady state sets; steady
also stores the steady state in oo_.steady_state (computed only if a later statement needs it)."""
function on_solve!(s::ModSession, is_steady)
    m, h = s.model, s.host
    idx = ss_params(s)
    if is_steady && s.pending !== nothing && !issubset(Set(m.endo_names), s.oo_written)
        resolve!(s)                    # the new computation starts from the previous steady state
    end
    if !isempty(idx)
        local ys, p
        try
            ys, p = _steady_at(s, m.params, m.oo)
        catch e
            e isa InterruptException && rethrow()
            why = "$(nameof(typeof(e))): $(first(_whymsg(e), 150))"
            union!(h.tainted, idx)
            h.taint_why = "the steady state could not be computed while loading ($why)"
            if is_steady
                s.pending, s.oo_failed = nothing, h.taint_why
                s.oo_written = Set{String}()
            end
            names = [m.param_names[i] for i in sort(collect(idx))]
            if !s.ss_warned
                s.ss_warned = true
                @warn "the steady state could not be computed while loading ($why): the parameters it sets ($(names[1:min(end, 8)])$(length(names) > 8 ? "..." : "")) keep the values of the .mod file, where Dynare's M_.params holds the computed ones"
            end
            return
        end
        for i in idx
            m.params[i] = p[i]
        end
        setdiff!(h.tainted, idx)
        h.nwrites += 1
        if is_steady
            for (name, v) in zip(m.endo_names, ys)
                m.oo[name] = v
            end
            s.pending, s.oo_failed, s.oo_written, s.oo_numeric = nothing, nothing, Set{String}(), false
        end
    elseif is_steady
        s.pending = (copy(m.params), copy(m.oo))
        s.oo_failed, s.oo_written, s.oo_numeric = nothing, Set{String}(), false
    end
end

_analytical(m) = m.steady_state_fn !== nothing || m.steady_state_model !== nothing || m.steady_state_file !== nothing

"Compute the steady state of the pending 'steady' statement."
function resolve!(s::ModSession)
    m = s.model
    params, oo = s.pending
    s.pending = nothing
    _analytical(m) || (s.oo_numeric = true)
    ys = try
        _steady_at(s, params, oo)[1]
    catch e
        e isa InterruptException && rethrow()
        s.oo_failed = "$(nameof(typeof(e))): $(first(_whymsg(e), 150))"
        return
    end
    for (name, v) in zip(m.endo_names, ys)
        name in s.oo_written || (m.oo[name] = v)
    end
end

"oo_.steady_state / oo_.exo_steady_state for MATLAB code, when JDyn knows them exactly."
function oo_vector(s::ModSession, name)
    m = s.model
    name == "exo_steady_state" && return ret(reshape(Float64[get(m.oo, v, 0.0) for v in m.exo_names], :, 1))
    if s.pending !== nothing && !issubset(Set(m.endo_names), s.oo_written)
        _analytical(m) || throw(Unsupported("oo_.steady_state after 'steady': a numerically computed steady state is not reproduced to the last digit", "results"))
        resolve!(s)
    end
    (s.oo_failed !== nothing || s.oo_numeric) && throw(Unsupported("oo_.steady_state is not known exactly ($(something(s.oo_failed, "computed numerically")))", "results"))
    ret(reshape(Float64[get(m.oo, v, 0.0) for v in m.endo_names], :, 1))
end

"oo_.steady_state(name) as a Dynare statement would read it now."
function oo_value(s::ModSession, name)
    if !(name in s.oo_written)
        s.pending !== nothing && resolve!(s)
        s.oo_failed !== nothing && throw(session_error(s, "an initval/endval block refers to '$name' after 'steady': in Dynare that is the computed steady state, which JDyn could not compute ($(s.oo_failed))"))
    end
    get(s.model.oo, name, 0.0)
end

"Dynare commands create workspace variables named after the model's variables."
function shadow_results!(s::ModSession, kind)
    ws, m = s.sc.vars, s.model
    for k in collect(keys(ws))
        hit = haskey(m.ie, k) || haskey(m.ix, k) || (occursin('_', k) && haskey(m.ie, rsplit(k, "_"; limit=2)[1]))
        if hit && !(ws[k] isa Tainted) && !haskey(m.ip, k)
            ws[k] = Tainted("Dynare's '$kind' may overwrite this workspace variable")
            s.any_taint = true
        end
    end
end

function _expression_names(text::String, e)
    names = unique!(String[n.name for n in walk(e) if n isa Id])
    length(_EVAL_NAMES) < 5000 && (_EVAL_NAMES[text] = names)
    names
end

"Value of an expression in a Dynare statement. Parameter names mean M_.params, as in Dynare's driver."
function eval_value(s::ModSession, text::AbstractString, locals=nothing; vector::Bool=false, raw::Bool=false)
    m, h = s.model, s.host
    try
        parsed = get(_EVAL_CACHE, text, nothing)
        if parsed === nothing
            parsed = mparse(String(text))
            length(_EVAL_CACHE) < 5000 && (_EVAL_CACHE[String(text)] = parsed)
        end
        body, funcs = parsed
        (!isempty(funcs) || length(body) != 1 || !(body[1] isa ExprStmt)) && throw(ParseError("not an expression"))
        sc = Scope(copy(s.sc.vars); funcs=s.sc.funcs)
        sc.global_names = Set(HOST_GLOBALS)
        for name in (names = get(_EVAL_NAMES, text, nothing); names === nothing ? _expression_names(String(text), body[1].e) : names)
            if haskey(m.ip, name) && !(locals !== nothing && haskey(locals, name))
                m.ip[name] in h.tainted && throw(Unsupported("the value of parameter $name is unknown ($(h.taint_why))", "tainted"))
                sc.vars[name] = m.params[m.ip[name]]
            end
        end
        if locals !== nothing
            for (k, v) in locals
                sc.vars[k] = Float64(v)
            end
        end
        push!(s.I.scope_stack, sc)
        try
            val = ev(s.I, body[1].e, sc)
            raw && return val                                          # the MATLAB value as it is
            return vector && val isa AbstractArray && length(val) > 1 ? Float64.(vec(val)) : scalar(val, "value")
        finally
            pop!(s.I.scope_stack)
        end
    catch e
        (e isa ParseError || e isa Unsupported) && throw(session_error(s, "cannot evaluate $(repr(first(text, 80))): $(_whymsg(e))"))
        e isa MatlabError && throw(session_error(s, "MATLAB error while evaluating $(repr(first(text, 80))): $(e.msg)"))
        rethrow()
    end
end

"""
A text file of numbers as `load` reads it: columns separated by blanks, commas or semicolons, the same number in every row, `%` and `#`
comments. `nothing` for any other file.
"""
function _ascii_matrix(path)
    rows = Vector{Float64}[]
    for line in eachline(path)
        isvalid(line) || return nothing
        line = strip(first(split(line, ('%', '#'); limit=2)))
        isempty(line) && continue
        row = Float64[]
        for w in split(line, (' ', '\t', ',', ';', '\r'); keepempty=false)
            x = tryparse(Float64, replace(w, r"[dD]" => "e"))
            x === nothing && return nothing
            push!(row, x)
        end
        isempty(rows) || length(row) == length(rows[1]) || return nothing
        push!(rows, row)
    end
    isempty(rows) ? nothing : permutedims(reduce(hcat, rows))
end
"The variable that `load file.txt` creates."
_ascii_name(path) = (n = replace(splitext(basename(path))[1], r"[^A-Za-z0-9_]" => "_"); occursin(r"^[0-9]", n) ? "X" * n : n)

"`load file` in a .mod file: numeric and char variables of a MAT-file next to it, or a text file of numbers."
function _mod_load(I::Interp, args, sc)
    s = I.session
    name = strip(args[1], ['\'', '"'])
    names = [strip(a, ['\'', '"']) for a in args[2:end]]
    if any(n -> startswith(n, "-"), names) || !occursin(r"^[\w.\-/]+$", name) || startswith(name, "/") || occursin("..", name) || I.dir === nothing
        throw(Unsupported("load with options or a path", "file"))
    end
    path = nothing
    for p in (joinpath(I.dir, name), joinpath(I.dir, name * ".mat"))
        isfile(p) && (path = p; break)
    end
    path === nothing && ALLOW_RANDOM[] && merr("load: unable to find file $name")       # run by dynare(): Octave's error (see _load_to_struct)
    path === nothing && throw(Unsupported("load: $name does not exist next to the .mod file (yet)", "file"))
    data = try
        mat_read(path)
    catch
        A = _ascii_matrix(path)
        A === nothing && throw(Unsupported("load: $(basename(path)) is neither a MAT-file nor a text file of numbers that can be read", "file"))
        Dict{String,Any}(_ascii_name(path) => A)
    end
    wanted = [n for n in keys(data) if isempty(names) || n in names]
    hit = intersect(Set(wanted), Set(HOST_GLOBALS))
    isempty(hit) || throw(session_error(s, "'load $name' would replace $(sort(collect(hit))): JDyn cannot follow this"))
    for n in wanted
        v = data[n]
        if v isa AbstractMatrix{<:Real} || v isa Real
            sc.vars[n] = v isa AbstractMatrix{Bool} || v isa Bool ? ret(v isa Bool ? v : Matrix{Bool}(v)) : ret(Float64.(v isa Real ? fill(v, 1, 1) : v))
        elseif v isa AbstractString
            sc.vars[n] = String(v)
        else
            sc.vars[n] = try
                _mat_value(v)               # structs, cells and N-d arrays (src/matlab/builtins_extra.jl)
            catch e
                e isa Unsupported || rethrow()
                Tainted("loaded from $(basename(path)) with a class JDyn does not read")
            end
        end
    end
    nothing
end


# ====================================================================== steady-state files
"`<model>_steadystate.m` as a steady-state function: `f(model, params, exo) -> (ys, params)` (interpreted)."
mutable struct SteadyStateFile
    path::String
    unit::Any
end
SteadyStateFile(path::AbstractString) = SteadyStateFile(String(path), nothing)
const _SS_JL_HINT = "JDyn reads a subset of MATLAB; the steady state can also be written in Julia, in a file <model>_steadystate.jl next to the .mod file (see the README)"

function (f::SteadyStateFile)(model, params, exo)
    if f.unit === nothing
        body, funcs = try
            mparse(read(f.path, String))
        catch e
            e isa ParseError || rethrow()
            throw(Unsupported("$(basename(f.path)) cannot be parsed: $(e.msg). $_SS_JL_HINT", "syntax"))
        end
        f.unit = Unit(f.path, body, funcs)
        f.unit.main === nothing && throw(Unsupported("$(basename(f.path)) is not a function file", "function"))
    end
    main = f.unit.main
    host = Host(model; params=params)
    host.readonly = true
    I = Interp(dirname(f.path), host)
    M_ = snapshot(host.M)
    ys0 = reshape(Float64[get(model.initval, v, 0.0) for v in model.endo_names], :, 1)
    # Dynare 7 calls [ys, params, info] = f(ys, exo, M_, options_)
    args = Any[ret(ys0), ret(reshape(Float64.(exo), :, 1)), M_, snapshot(host.options)]
    outs = try
        call_user(I, main, f.unit.funcs, args, 3)
    catch e
        e isa MatlabError && throw(SteadyStateError("$(basename(f.path)): MATLAB error: $(e.msg)"))
        e isa Unsupported && throw(Unsupported("$(basename(f.path)): $(e.msg). $_SS_JL_HINT", e.kind))
        rethrow()
    end
    ys, new, check = outs
    truth(check) && throw(_ss_fail(model, SteadyStateError("$(basename(f.path)) signalled failure (check = $(scalar(check)))", 19),       # evaluate_steady_state_file.m: info = [19 NaN]
                                   is_num(ys) && length(farr(ys)) == model.n_endo ? vec(farr(ys)) : fill(NaN, model.n_endo), params))
    newv = vec(farr(new))
    length(newv) != length(model.param_names) && throw(SteadyStateError("$(basename(f.path)) returned $(length(newv)) parameters, the model has $(length(model.param_names))"))
    vec(farr(ys)), newv
end

"Names of MATLAB function files next to the .mod file that the steady_state_model block uses."
function helper_functions(mod_dir, names_used, taken)
    out = Dict{String,Any}()
    isdir(mod_dir) || return out
    for f in sort(readdir(mod_dir))
        endswith(f, ".m") || continue
        n = f[1:end-2]
        (n in names_used && !(n in taken) && occursin(r"^[A-Za-z_]\w*$", n) && !endswith(n, "_steadystate")) || continue
        head = try
            read(joinpath(mod_dir, f), String)
        catch
            continue
        end
        stripped = lstrip(replace(head, r"(?m)^\s*%.*$" => ""))
        occursin(r"^\s*function\b", first(stripped, 200)) && (out[n] = joinpath(mod_dir, f))
    end
    out
end

"""
    workspace(m) -> Dict{String,Float64}

Scalar numeric MATLAB variables of the .mod file's base workspace at the end of loading (variables
whose value JDyn could not compute are left out).
"""
function workspace(m)
    s = m.session
    s === nothing && return Dict{String,Float64}()
    Dict{String,Float64}(k => Float64(v) for (k, v) in s.sc.vars if v isa Real)
end
