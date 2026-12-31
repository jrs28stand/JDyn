# Dynare-style results: M_, options_ and oo_ as MATLAB structs (MStruct), filled the way Dynare's
# commands fill them, so results arrive as in MATLAB: oo_.endo_simul, oo_.dr.ghx, oo_.irfs.y_e, ...
#
# The commands of the .mod file run after the file has been loaded (with the final calibration), in file
# order; MATLAB lines placed between commands do not see their results yet (docs/RESULTS.md). Afterwards the
# same commands (stoch_simul!, perfect_foresight_solver!, ...) re-run on the workspace without preprocessing.

"What Dynare leaves in MATLAB's workspace after `dynare model`."
struct DynareWorkspace
    model::Model
    M_::MStruct
    options_::MStruct
    oo_::MStruct
    vars::Dict{String,Any}          # other variables of the base workspace (parameters, MATLAB variables of the .mod file)
    state::Dict{Symbol,Any}         # last synchronised params / Sigma_e, MATLAB options already applied
end
DynareWorkspace(m, M, O, oo, vars) = DynareWorkspace(m, M, O, oo, vars, Dict{Symbol,Any}())
Base.show(io::IO, w::DynareWorkspace) = print(io, "DynareWorkspace(", w.model.name, ": M_, options_, oo_, ", length(w.vars), " variables)")

_col(v) = reshape(Float64.(collect(v)), :, 1)
_row(v) = reshape(Float64.(collect(v)), 1, :)
_cellcol(v) = Cell(Any[String(x) for x in v], (length(v), 1))
_cellrow(v) = Cell(Any[x for x in v], (1, length(v)))

"s.a.b.c = v, creating the intermediate structs."
function _setpath!(s::MStruct, path::AbstractString, v)
    parts = split(path, ".")
    for p in parts[1:end-1]
        sub = get(s, p, nothing)
        if !(sub isa MStruct)
            sub = MStruct()
            s[p] = sub
        end
        s = sub
    end
    s[parts[end]] = v
end

"A JSON option value as MATLAB would hold it."
function _mval(v)
    v isa Bool && return v
    v isa Real && return Float64(v)
    v isa AbstractString && return String(v)
    v === nothing && return zeros(0, 0)
    if v isa AbstractVector
        isempty(v) && return zeros(0, 0)
        all(x -> x isa Real && !(x isa Bool), v) && return _row(v)
        all(x -> x isa AbstractString, v) && return _cellrow(String.(v))
        all(x -> x isa AbstractVector && all(y -> y isa Real, x), v) && return Matrix{Float64}(reduce(vcat, [_row(x) for x in v]))
        return _cellrow(map(_mval, v))
    end
    if v isa AbstractDict
        s = MStruct()
        for (k, x) in v
            _setpath!(s, String(k), _mval(x))
        end
        return s
    end
    v
end

# ---------------------------------------------------------------------- M_
"Dynare's M_ for a loaded model (the fields JDyn knows; see docs/RESULTS.md for the full list)."
function build_M(m::Model)
    M = MStruct()
    info = m.raw["model_info"]
    M.fname = m.name
    M.dname = dname(m)
    M.endo_names = _cellcol(m.endo_names)
    M.exo_names = _cellcol(m.exo_names)
    M.param_names = _cellcol(m.param_names)
    M.endo_names_long = _cellcol([get(d, "longName", d["name"]) for d in m.raw["endogenous"]])
    M.exo_names_long = _cellcol([get(d, "longName", d["name"]) for d in m.raw["exogenous"]])
    M.param_names_long = _cellcol([get(d, "longName", d["name"]) for d in m.raw["parameters"]])
    M.endo_names_tex = _cellcol([get(d, "texName", d["name"]) for d in m.raw["endogenous"]])
    M.exo_names_tex = _cellcol([get(d, "texName", d["name"]) for d in m.raw["exogenous"]])
    M.param_names_tex = _cellcol([get(d, "texName", d["name"]) for d in m.raw["parameters"]])
    M.endo_nbr = Float64(m.n_endo)
    M.exo_nbr = Float64(m.n_exo)
    M.exo_det_nbr = Float64(n_exo_det(m))
    n_exo_det(m) > 0 && (M.exo_det_names = _cellcol(exo_det_names(m)))
    M.param_nbr = Float64(length(m.param_names))
    M.orig_endo_nbr = Float64(orig_endo_nbr(m))
    M.eq_nbr = Float64(length(get_or(m.raw, "model", Any[])) == 0 ? m.n_endo : length(m.raw["model"]))
    ri = is_ramsey(m) ? ramsey_info(m) : nothing
    M.ramsey_orig_eq_nbr = ri === nothing ? 0.0 : Float64(ri.orig_eq_nbr)
    M.ramsey_orig_endo_nbr = ri === nothing ? 0.0 : Float64(ri.orig_endo_nbr)
    for k in ("maximum_lag", "maximum_lead", "maximum_endo_lag", "maximum_endo_lead", "maximum_exo_lag", "maximum_exo_lead",
              "orig_maximum_endo_lag", "orig_maximum_endo_lead", "orig_maximum_exo_lag", "orig_maximum_exo_lead",
              "orig_maximum_lag", "orig_maximum_lead")
        haskey(info, k) && (M[k] = Float64(info[k]))
    end
    # lead_lag_incidence: (lags + 1 + leads) x endo_nbr, as in the MATLAB driver
    lli = isempty(info["lead_lag_incidence"]) ? zeros(Int, 0, 1) : reduce(vcat, [reshape(Int.(r), 1, :) for r in info["lead_lag_incidence"]])
    M.lead_lag_incidence = Matrix{Float64}(permutedims(lli))
    _, _, cnt = dr_ordering(m.lead_lag_incidence)
    M.nstatic = Float64(cnt.nstatic); M.npred = Float64(cnt.npred); M.nboth = Float64(cnt.nboth); M.nfwrd = Float64(cnt.nfwrd)
    M.nspred = Float64(cnt.npred + cnt.nboth); M.nsfwrd = Float64(cnt.nboth + cnt.nfwrd)
    M.ndynamic = Float64(cnt.npred + cnt.nboth + cnt.nfwrd)
    M.params = _col(m.params)
    M.Sigma_e = copy(m.Sigma_e)
    M.Correlation_matrix = copy(declared_correlation_matrix(m))
    M.sigma_e_is_diagonal = sigma_e_flag(m)
    M.Skew_e = copy(skew_table(m))
    M.H, M.Correlation_matrix_ME = _me_export(m)
    aux = Any[]
    for a in get_or(m.raw, "aux_vars", [])
        s = MStruct()
        for (k, v) in a
            s[k] = _mval(v)
        end
        push!(aux, s)
    end
    M.aux_vars = Cell(aux, (1, length(aux)))
    M.endo_histval = zeros(0, 0)
    M.dynare_version = "7.2"
    _het_is_model(m) && _het_into_M!(M, m)  # M_.heterogeneity, ... (src/heterogeneity_host.jl)
    _semi_into_M!(M, m)                     # M_.var, M_.pac, ... (src/pac.jl)
    M
end
"M_.H and M_.Correlation_matrix_ME as Dynare stores them: 1x1 `0` and `1` unless a shocks block of the file calibrates measurement errors (ModFile.cc) or they are estimated."
_me_export(m) = _me_export(m, me_H(m, m.varobs), me_corr_matrix(m, m.varobs))
"Whether M_.H is a matrix even when it is zero: measurement errors in a shocks block of the file, or estimated ones (set_prior.m)."
_me_declared(m) = get!(m.cache, :calibrated_me) do
    any(st -> st isa AbstractDict && get(st, "statementName", "") == "shocks" &&
                  any(d -> !haskey(m.ix, get(d, "name", "")), Iterators.flatten((get_or(st, k, []) for k in ("variance", "stderr", "covariance", "correlation")))), m.statements)
end::Bool
function _me_export(m, H, C; estimated=false)
    declared = estimated || any(!iszero, H) || _me_declared(m)
    declared && !isempty(H) ? (Matrix{Float64}(H), Matrix{Float64}(C)) : (zeros(1, 1), ones(1, 1))
end
"The measurement-error covariance matrix in M_.H, or `nothing` for the scalar `0` of a model without measurement errors."
_me_of(ws) = (H = get(ws.M_, "H", nothing); H isa Real && (H = fill(Float64(H), 1, 1)); H isa AbstractMatrix && size(H, 1) == size(H, 2) == length(ws.model.varobs) ? Matrix{Float64}(H) : nothing)
_corr(S) = (d = sqrt.(diag(S)); [d[i] > 0 && d[j] > 0 ? S[i, j] / (d[i] * d[j]) : (i == j ? 1.0 : 0.0) for i in axes(S, 1), j in axes(S, 2)])

# ---------------------------------------------------------------------- options_
# where the preprocessor's MATLAB driver writes each statement's options (ComputingTasks.cc); every other
# statement writes into options_ itself. Statements writing to a separate struct (options_ident, options_mom_,
# options_occbin_ for occbin_setup, ...) do not change options_ and are skipped here.
const _OPTION_PREFIX = Dict("occbin_solver" => "occbin.", "occbin_write_regimes" => "occbin.", "occbin_write_regimes_xls" => "occbin.",
                           "data" => "dataset.", "heterogeneity_load_steady_state" => "heterogeneity.",
                           "heterogeneity_compute_steady_state" => "heterogeneity.", "heterogeneity_solve" => "heterogeneity.solve.")
const _OPTION_ELSEWHERE = Set(["occbin_setup", "occbin_graph", "identification", "method_of_moments", "model_info", "sensitivity", "moment_calibration",
                               "conditional_forecast", "dynare_sensitivity", "model_diagnostics"])

"""options_ before the first statement: Dynare's defaults known to JDyn and the MATLAB assignments of the
.mod file. Each statement then writes its options when it runs (`_apply_options!`), as in Dynare's driver."""
function build_options(m::Model)
    O = MStruct()
    for (k, v) in OPTION_DEFAULTS
        _setpath!(O, k, v isa Bool ? v : Float64(v))
    end
    O.impulse_responses = MStruct(["plot_threshold" => 1e-10])
    O.qz_criterium = zeros(0, 0)                      # Dynare: empty until a command selects it
    O.logged_steady_state = 0.0                       # set by stoch_simul(loglinear), see `_undo_logged_ss!`
    if !isempty(m.varobs)                             # VarobsStatement::writeOutput
        O.varobs = _cellcol(m.varobs)
        O.varobs_id = ret(reshape(Float64[m.ie[v] for v in m.varobs], 1, :))
    end
    _pf_model_is_linear(m) && (O.linear = 1.0)        # model(linear): the model block sets options_.linear = true
    _het_is_model(m) && (O.heterogeneity = _het_default_options())
    for k in keys(m.matlab_options)
        O[k] = m.matlab_options[k]
    end
    O.dynare_version = "7.2"
    O
end

# Statement.cc (OptionsList::writeOutputCommon): lists of integers are written as column vectors, lists of values as row vectors, lists of names as
# column cells. The JSON output does not say which kind a list is, so the options declared `vec_int` in DynareBison.yy are named here.
const _VEC_INT_OPTIONS = Set(["bandpass.passband", "nobs", "first_obs", "conditional_variance_decomposition", "shock_decomp.save_realtime", "shock_decomp.fast_realtime",
                              "filter_step_ahead", "convergence.geweke.taper_steps", "ms.equations", "occbin.write_regimes.periods", "additional_optimizer_steps",
                              "filter.particle.diagnostics.graph_periods", "write_regimes.periods"])
function _option_value(name, v)
    v isa AbstractVector && length(v) == 1 && v[1] isa Real && return _option_value(name, v[1])          # nobs=40: a number, as MATLAB has it
    v isa AbstractVector && length(v) > 1 || return _mval(v)
    all(x -> x isa AbstractString, v) && return _cellcol(v)
    name in _VEC_INT_OPTIONS ? _col(v) : _mval(v)
end
"Write a statement's options into options_, at the path Dynare's driver uses (the preprocessor names them by it)."
function _apply_options!(O::MStruct, st)
    kind = st["statementName"]
    opts = get_or(st, "options", nothing)
    (opts isa AbstractDict && !(kind in _OPTION_ELSEWHERE)) || return O
    pre = get(_OPTION_PREFIX, kind, "")
    for (k, v) in opts
        kind == "extended_path" && k == "periods" && continue          # the sample size of the call, not options_.periods
        if kind == "heterogeneity_simulate" && k == "irf_shocks"        # a column cell of names, also for one shock
            names = v isa AbstractDict ? v["symbol_list"] : v
            _setpath!(O, "irf_shocks", _cellcol(names isa AbstractString ? [names] : String.(names)))
            continue
        end
        _setpath!(O, pre * String(k), _option_value(pre * String(k), v))
    end
    O
end

"""
estimation(resampling=...): the driver switches the flag of the option on and `systematic` off, never one of the others, and writes nothing at all for resampling=systematic
(`resampling-systematic-ignored`). By default the option of the statement is the one that is in force.
"""
function _resampling_option!(ws, st)
    st["statementName"] == "estimation" || return nothing
    o = get_or(st, "options", nothing)
    p = "particle.resampling.status."
    flag(k) = (v = o isa AbstractDict ? get(o, p * k, false) : false; v === true || v == "true" || (v isa Real && v != 0))
    given = get(st, "resampling_systematic", false) == true ? "systematic" : flag("generic") ? "generic" : flag("none") ? "none" : return nothing
    others = [k for k in ("systematic", "none", "generic") if k != given && _optb(ws, p * k, k == "systematic")]
    isempty(others) || dynare_bug("resampling-systematic-ignored", _optb(ws, "replicate_dynare_bugs", false)) && return nothing
    for k in ("systematic", "none", "generic"); _setpath!(ws.options_, p * k, k == given); end
    nothing
end
"The options of a statement of the running file: they replace what an earlier command had left in these fields."
function _apply_statement_options!(ws, st)
    H = ws.model.session.host.options
    opts = get_or(st, "options", nothing)
    if !(opts isa AbstractDict) || isempty(H.left) || st["statementName"] in _OPTION_ELSEWHERE
        _apply_options!(ws.options_, st)
        return _resampling_option!(ws, st)
    end
    pre = get(_OPTION_PREFIX, st["statementName"], "")
    paths = [String.(split(pre * String(k), ".")) for k in keys(opts)]
    held = Dict(k => _left_holds(H, k) for k in unique(first.(paths)))
    _apply_options!(ws.options_, st)
    if get(st, "resampling_systematic", false) == true || any(p -> p[1:min(end, 3)] == ["particle", "resampling", "status"], paths)
        append!(paths, [["particle", "resampling", "status", k] for k in ("systematic", "none", "generic")])
        get!(() -> _left_holds(H, "particle"), held, "particle")
    end
    _resampling_option!(ws, st)
    for p in paths
        v = _getpath(ws.options_, join(p, "."), nothing)
        v === nothing || _after_write!(H, p, v, held[p[1]])
    end
    nothing
end

"Keyword options of a command call, written into options_ as Dynare's driver would (they persist); an unknown name is an error."
function _take_options!(ws, kw, what::AbstractString="JDyn")
    isempty(kw) || check_command_names(ws, keys(kw), what)
    for (k, v) in kw
        _setpath!(ws.options_, String(k), v isa AbstractVector{<:AbstractString} ? _cellrow(String.(v)) : _mval(v))
    end
end

function _getpath(s::MStruct, path::AbstractString, default)
    for p in split(path, ".")
        (s isa MStruct && haskey(s, p)) || return default
        s = s[p]
    end
    s
end
_optf(ws, k, d) = (v = _getpath(ws.options_, k, d); v isa AbstractMatrix && isempty(v) ? d : v)
_opti(ws, k, d) = Int(_optf(ws, k, d))
_optb(ws, k, d) = (v = _optf(ws, k, d); v isa Bool ? v : v != 0)

"""
Bring the model and M_ in line before a command. M_ is the handle Dynare users edit (`M_.params(i) = x`);
the Model API (`set_param!(ws.model, ...)`) works too: whichever side changed since the last command wins
(M_ if both did, with a warning).
"""
function _sync_model!(ws)
    m = ws.model
    pM = ws.M_.params isa Real ? [Float64(ws.M_.params)] : vec(Float64.(ws.M_.params))      # a one-parameter model: MATLAB hands back a scalar
    length(pM) == length(m.params) || throw(ModelError("M_.params has $(length(pM)) elements, the model has $(length(m.params)) parameters"))
    last = get(ws.state, :params, nothing)
    if last === nothing || !isequal(pM, last)
        last !== nothing && !isequal(m.params, last) && !isequal(m.params, pM) &&
            warn_once(m, "both M_.params and the model's parameters were changed since the last command: M_.params is used")
        m.params .= pM
    elseif !isequal(m.params, last)
        ws.M_.params = _col(m.params)
    end
    # the steady state in oo_ (MATLAB lines may have edited it): the starting point and the exogenous values of the next solve
    for (f, names) in (("steady_state", m.endo_names), ("exo_steady_state", m.exo_names), ("exo_det_steady_state", exo_det_names(m)))
        v = haskey(ws.oo_, f) ? ws.oo_[f] : nothing
        v isa Union{Real,AbstractArray} && length(v) == length(names) || continue
        # after stoch_simul(loglinear) oo_.steady_state holds logs (`_log_ss!`): the solves of JDyn's commands start from the levels
        lg = f == "steady_state" && get(ws.state, :logged_ss, false) === true ? log_mask(m) : nothing
        for (i, (n, x)) in enumerate(zip(names, v))
            x isa Real && (m.oo[n] = lg !== nothing && lg[i] ? exp(Float64(x)) : Float64(x))
        end
    end
    S = ws.M_.Sigma_e
    S isa Real && (S = fill(Float64(S), 1, 1); ws.M_.Sigma_e = S)      # one shock: MATLAB lines hand back a scalar
    K = _skew_matrix(get(ws.M_, "Skew_e", zeros(0, 4)))
    lastK = get(ws.state, :Skew_e, nothing)
    if lastK === nothing || !isequal(K, lastK)
        set_skew_table!(m, K)
    end
    ws.M_.Skew_e = copy(skew_table(m))
    m.options["csn"] = _csn_of(ws.M_)
    f = get(ws.M_, "sigma_e_is_diagonal", nothing)                      # a field that MATLAB lines may set
    f isa Real && (m.cache[:sigma_e_is_diagonal] = f != 0)
    size(S) == size(m.Sigma_e) || throw(ModelError("M_.Sigma_e has size $(size(S)), expected $(size(m.Sigma_e))"))
    lastS = get(ws.state, :Sigma_e, nothing)
    if lastS === nothing || !isequal(S, lastS)
        m.Sigma_e .= S
    elseif !isequal(m.Sigma_e, lastS)
        ws.M_.Sigma_e = copy(m.Sigma_e)
    end
    ws.M_.Correlation_matrix = copy(declared_correlation_matrix(m))
    # M_.H edited in the workspace since the last command: into the model
    H = _me_of(ws)
    H === nothing || !haskey(ws.state, :H) || isequal(H, ws.state[:H]) || isequal(H, me_H(m, m.varobs)) || set_me_H!(m, H)
    ws.M_.H, ws.M_.Correlation_matrix_ME = _me_export(m)
    _mark_synced!(ws)
    m
end
_mark_synced!(ws) = (ws.state[:params] = copy(ws.model.params); ws.state[:Sigma_e] = copy(ws.model.Sigma_e); ws.state[:H] = me_H(ws.model, ws.model.varobs);
    ws.state[:Skew_e] = copy(skew_table(ws.model)); ws)
"While a .mod file runs, the model is the source of truth (MATLAB lines write it): copy it into M_."
function _model_to_M!(ws)
    ws.M_.params = _col(ws.model.params)
    ws.M_.Sigma_e = copy(ws.model.Sigma_e)
    ws.M_.Skew_e = copy(skew_table(ws.model))
    ws.M_.H, ws.M_.Correlation_matrix_ME = _me_export(ws.model)
    _mark_synced!(ws)
end

# ---- options_ as the source of truth for the solvers (R26)
"options_ flattened to the dotted keys the solvers read (as the preprocessor writes them in modfile.json)."
function _flat_options(s::MStruct, pre="", out=Dict{String,Any}())
    for k in keys(s)
        v = s[k]
        key = pre * k
        key in ("dynare_version", "occbin", "dataset", "logged_steady_state") && continue
        if v isa MStruct
            _flat_options(v, key * ".", out)
            continue
        end
        jv = _jval(v)
        jv === nothing && continue
        haskey(OPTION_DEFAULTS, key) && isequal(jv, _jval(OPTION_DEFAULTS[key])) && continue   # a default: as if unset
        out[key] = jv
    end
    out
end
function _jval(v)
    v isa Bool && return v
    v isa AbstractFloat && return isinteger(v) && abs(v) < 2^53 ? Int(v) : v
    v isa Real && return v
    v isa AbstractString && return v
    v isa Cell && return Any[_jval(x) for x in v]
    if v isa AbstractMatrix
        isempty(v) && return nothing
        length(v) == 1 && return _jval(v[1])
        size(v, 1) == 1 && return Any[_jval(x) for x in vec(v)]
        return v
    end
    v
end

"M_.H (with the covariances of correlated measurement errors) when it is a matrix of the observed variables' size, else nothing."
_me_matrix(ws) = (H = get(ws.M_, "H", nothing); (H isa AbstractMatrix && size(H, 1) == length(ws.model.varobs) && size(H, 1) > 0) ? Matrix{Float64}(H) : nothing)

"Run `f` with the solvers reading `ws.options_` (in place of the .mod file's statement options)."
function _with_options(f, ws, kinds)
    m = ws.model
    flat = _flat_options(ws.options_)
    saved = Dict(k => get(m.options, k, nothing) for k in kinds)
    saved_initval = m.initval
    isempty(m.oo) || (m.initval = merge(m.initval, m.oo))          # Dynare starts from oo_.steady_state
    for k in kinds
        # steady reads only its own options (the rest of options_ would show up as "not acted on")
        m.options[k] = k == "steady" ? filter(kv -> kv.first in _STEADY_KEYS, flat) : copy(flat)
    end
    try
        return f()
    finally
        for (k, v) in saved
            v === nothing ? delete!(m.options, k) : (m.options[k] = v)
        end
        m.initval = saved_initval
    end
end
"""
The partial oo_.dr a failed Blanchard-Kahn order condition leaves under noprint (stochastic_solvers.m returns after dyn_first_order_solver has
built the ordering and the QZ counts): inv_order_var, order_var, state_var, eigval, sdim, edim and empty ghx and ghu. dr.ys is not written: the
reference's is rounding noise of a steady-state solve JDyn does not reproduce.
"""
function _store_partial_dr!(ws, oo::MStruct, eigenvalues; ys=nothing)
    m = ws.model
    order_var, _, cnt = dr_ordering(m.lead_lag_incidence)
    D = MStruct()
    D.inv_order_var = _row(invperm(order_var))        # a row, as Dynare stores it (order_var is a column)
    D.order_var = _col(order_var)
    D.ghx = zeros(0, 0); D.ghu = zeros(0, 0)
    D.state_var = _row(order_var[cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth])
    D.eigval = _eigcol(eigenvalues)
    crit = _optf(ws, "qz_criterium", QZ_CRITERIUM)
    crit isa Real || (crit = QZ_CRITERIUM)
    sdim = count(x -> abs(x) < crit, eigenvalues)
    D.sdim = Float64(sdim); D.edim = Float64(length(eigenvalues) - sdim)
    # resol.m stores the steady state in dr.ys before the solver fails (the reference's is rounding noise of a steady-state solve, ~1e-9)
    ss = ys !== nothing ? ys : try first(steady_state(m)) catch; nothing end
    ss isa AbstractArray && length(ss) == m.n_endo && (D.ys = _col(Float64.(vec(ss))))
    oo.dr = D
end

"k_order_pert.m catches the solver's error: info is 9 alone, and dr holds what set_state_space and resol.m wrote before."
function _korder_partial_dr!(ws, oo::MStruct, e; ys=nothing)
    _store_partial_dr!(ws, oo, e.eigenvalues; ys=ys)
    for k in ("ghx", "ghu", "state_var", "eigval", "sdim", "edim"); delete!(oo.dr, k); end
    [9.0]
end

"`oo_.dr = set_state_space(oo_.dr, M_)`: the ordering of the decision rules."
function _set_state_space!(ws)
    order_var, _, _ = dr_ordering(ws.model.lead_lag_incidence)
    D = get(ws.oo_, "dr", nothing); D isa MStruct || (ws.oo_.dr = D = MStruct())
    D.order_var = _col(Float64.(order_var)); D.inv_order_var = _row(Float64.(invperm(order_var)))
    D
end

"Eigenvalues as a column; real when they all are (MATLAB shows those as real too)."
_eigcol(e) = all(x -> imag(x) == 0, e) ? reshape(Float64.(real.(e)), :, 1) : reshape(ComplexF64.(e), :, 1)
const _SOLVE_KINDS = ("options_", "check", "stoch_simul", "estimation", "calib_smoother", "steady")   # "options_": the accumulated table stoch_options reads
const _STEADY_KEYS = Set(["solve_tolf", "steadystate.nocheck", "homotopy_mode", "homotopy_steps", "solve_algo", "solve_tolx", "steady.maxit"])

"Parameters the steady state (file or steady_state_model block) has set go back to M_.params, as in Dynare."
function _store_params!(ws, p)
    ws.model.params .= p
    ws.M_.params = _col(p)
    _mark_synced!(ws)
end

# ---------------------------------------------------------------------- oo_
function _store_dr!(oo::MStruct, dr::AbstractDict, n::Int; sol=nothing, kos::Bool=false)
    D = MStruct()
    old = get(oo, "dr", nothing)
    old isa MStruct && haskey(old, "eigval") && (D.eigval = old.eigval)
    D.ys = _col(dr["ys"])
    D.order_var = _col(dr["order_var"])
    inv = zeros(Int, n); inv[Int.(dr["order_var"])] .= 1:n
    D.inv_order_var = _row(inv)
    ex0 = sol === nothing ? (;) : sol.extra
    haskey(ex0, :aim) || (D.state_var = _row(dr["state_var"]))       # AIM_first_order_solver.m does not set dr.state_var
    for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")
        haskey(dr, k) && (D[k] = Matrix{Float64}(dr[k]))
    end
    haskey(dr, "ghs2") && (D.ghs2 = _col(dr["ghs2"]))
    ex = sol === nothing ? (;) : sol.extra
    if haskey(ex, :gx) && !kos
        # dyn_first_order_solver.m / stochastic_solvers.m: gx, Gy (= hx, the transition matrix of the states, in levels also under
        # loglinear, where Dynare converts only ghx and ghu), sdim and edim; the simplified purely backward branch sets no gx or Gy
        # but full_rank = 1
        if ex.backward
            D.full_rank = 1.0
        else
            D.gx = ex.gx
            D.Gy = ex.hx
        end
        D.sdim = Float64(ex.sdim); D.edim = Float64(ex.edim)
    elseif !haskey(ex, :aim) && haskey(dr, "ghx") && haskey(dr, "state_var")      # dr.Gy (the AIM solver sets neither gx nor Gy, sdim, edim): the transition matrix of the predetermined variables
        rows = findall(v -> Int(v) in Int.(dr["state_var"]), Int.(dr["order_var"]))
        length(rows) == size(dr["ghx"], 2) && (D.Gy = Matrix{Float64}(dr["ghx"])[rows, :])
    end
    if kos       # k_order_pert.m copies Dynare++'s folded tensors, and with pruning the pruned ones
        for i in 0:Int(get(dr, "order", 1))
            g = get(dr, "g_$i", nothing)
            g === nothing || (D["g_$i"] = Matrix{Float64}(g))
        end
        if get(dr, "pruning", false) === true
            P = MStruct()
            for i in 0:Int(get(dr, "order", 1))
                g = get(dr, "pruning_g_$i", nothing)
                g === nothing || (P["g_$i"] = Matrix{Float64}(g))
            end
            D.pruning = P
        end
    end
    # resol works on the dr it is given: what dynare_estimation_init left in it (restrict_var_list, restrict_columns) stays
    if old isa MStruct
        for k in ("restrict_var_list", "restrict_columns")
            haskey(old, k) && (D[k] = old[k])
        end
    end
    oo.dr = D
end

"""
`dr.fuu` of dyn_second_order_solver.m: the (equation-ordered) vector `g1(:,lead)*ghuu(lead,:)*vec(Sigma_e) + g2(:,lead,lead)*kron(ghu(lead,:),ghu(lead,:))*vec(Sigma_e)`,
the second-order terms of the forward-looking variables that enter the `ghs2` equation.
"""
function _dr_fuu(m::Model, dr::AbstractDict, J::AbstractMatrix)
    n = m.n_endo
    ys = Vector{Float64}(dr["ys"])
    params = haskey(dr, "params") ? Vector{Float64}(dr["params"]) : copy(m.params)
    ov = Int.(dr["order_var"]); inv = invperm(ov)
    ghu = Matrix{Float64}(dr["ghu"])[inv, :]                   # declaration order
    ghuu = Matrix{Float64}(dr["ghuu"])[inv, :]
    Sig = Matrix{Float64}(m.Sigma_e)
    vecS = vec(Sig)
    lead = findall(>(0), m.lead_lag_incidence[:, 3])
    fuu = zeros(n)
    for j in lead
        fuu .+= J[:, 2n+j] .* dot(ghuu[j, :], vecS)
    end
    r, c, v = dynamic_sparse_derivs(m, 2, vcat(ys, ys, ys), exo_steady(m), params, ys)
    for k in eachindex(r)
        c1, c2 = c[k, 1], c[k, 2]
        (2n < c1 <= 3n && 2n < c2 <= 3n) || continue
        a, b = c1 - 2n, c2 - 2n
        w = dot(ghu[a, :], Sig * ghu[b, :])
        fuu[r[k]] += v[k] * w * (a == b ? 1.0 : 2.0)
    end
    fuu
end

"The `varexo_det` terms of stochastic_solvers.m (dr.exo_det_length, ghud, and at order 2 ghxud, ghudud, ghuud) as Dynare stores them."
function _store_exo_det_dr!(D::MStruct, m::Model, dr::AbstractDict)
    ed = try
        exo_det_decision_rules(m, dr)
    catch e
        e isa ModelError || rethrow()
        warn_once(m, "varexo_det: the deterministic-exogenous decision rules are not stored in oo_.dr ($(e.msg))")
        return D
    end
    L = Int(ed["exo_det_length"])
    D.exo_det_length = Float64(L)
    Lc = max(L, 1)                      # the cells hold their first term also when exo_det_length = 0 (a cell grown by `dr.ghud{1} = ...`)
    D.ghud = Cell(Any[Matrix{Float64}(x) for x in ed["ghud"]], (Lc, 1))
    if haskey(ed, "ghxud")
        D.ghxud = Cell(Any[Matrix{Float64}(x) for x in ed["ghxud"]], (Lc, 1))
        D.ghuud = Cell(Any[Matrix{Float64}(x) for x in ed["ghuud"]], (Lc, 1))
        items = Any[haskey(ed["ghudud"], (j, k)) ? Matrix{Float64}(ed["ghudud"][(j, k)]) : zeros(0, 0) for k in 1:Lc for j in 1:Lc]
        D.ghudud = Cell(items, (Lc, Lc))
    end
    D
end

_shock_list(v, m) = v isa AbstractVector{<:AbstractString} ? String.(v) : v isa Cell ? String.(collect(v)) :
                    v isa MStruct && haskey(v, "symbol_list") ? _shock_list(v["symbol_list"], m) : m.exo_names

"The BlanchardKahnError `e` with Dynare's get_error_message text (print_info) in place of JDyn's own wording; penalty and eigenvalues are kept."
function _dynare_bk_error(ws, e::BlanchardKahnError)
    qzt = get(ws.options_, "qz_zero_threshold", nothing)
    lin = get(ws.options_, "linear", false)
    BlanchardKahnError(dynare_error_message(bk_info_vector(e); linear=(lin === true || (lin isa Real && lin != 0)),
                                            qz_zero_threshold=qzt isa Real ? Float64(qzt) : 1e-6), e.penalty, e.eigenvalues)
end

"""
    stoch_simul!(ws=current workspace, var_list=[]; shocks=nothing, rng=nothing, options...)

Dynare's `stoch_simul` on a workspace: solves at the current `M_.params` and `M_.Sigma_e` with the current
`options_` (keyword options are written into options_ first, as `stoch_simul(order=1, irf=20)` does) and
fills `oo_.dr`, `oo_.irfs`, `oo_.endo_simul`/`oo_.exo_simul` (periods > 0) and the moments. No preprocessing:
change a parameter (`M_.params[i] = x` or `set_param_value!`) and call it again.
"""
function stoch_simul!(ws::DynareWorkspace, var_list=String[]; shocks=nothing, rng=nothing, plots=nothing, display=nothing, options...)
    m, oo = _sync_model!(ws), ws.oo_
    _take_options!(ws, options, "stoch_simul!")
    flag0 = _getpath(ws.options_, "logged_steady_state", 0.0)
    # before `_with_options` takes the starting values (stoch_simul.m skips it with partial_information, `pinfo-loglinear`)
    _optb(ws, "partial_information", false) && _optb(ws, "replicate_dynare_bugs", false) || _undo_logged_ss!(ws)
    _with_options(ws, _SOLVE_KINDS) do
        try
            _stoch_simul(ws, m, oo, var_list, shocks, rng)
        catch e
            # stoch_simul.m: `if info(1); print_info(info, options_.noprint, options_); return; end` -- print_info raises the error only
            # without noprint; with it a failed steady state or Blanchard-Kahn check ends the command silently (example1_noprint)
            # (413 is JDyn's own stop, `logarithmic-reduction-unchecked`: an error under noprint as well)
            if e isa BlanchardKahnError && (!_optb(ws, "noprint", false) || e.code == 413)
                # print_info(info, noprint, options_) raises get_error_message's text (dynare_errors.jl), not JDyn's own wording
                throw(_dynare_bk_error(ws, e))
            end
            (e isa Union{SteadyStateError,BlanchardKahnError} && _optb(ws, "noprint", false)) || rethrow()
            # info(1) for the function form ([info, ...] = stoch_simul(...)): Dynare's codes as in the estimation objective
            ws.state[:stoch_simul_info] = e isa SteadyStateError ? [Float64(e.code == 0 ? 20 : e.code), e.penalty] : (iv = bk_info_vector(e); isnan(iv[2]) ? iv[1:1] : iv[1:2])
            if e isa BlanchardKahnError && _optb(ws, "k_order_solver", false)
                ws.state[:stoch_simul_info] = _korder_partial_dr!(ws, oo, e)
            else
                e isa BlanchardKahnError && !isempty(e.eigenvalues) && _store_partial_dr!(ws, oo, e.eigenvalues)
            end
            # stoch_simul.m has set oo_.var_list (check_list_of_variables) before the solver ran
            haskey(oo, "var_list") || (oo.var_list = _cellcol(isempty(var_list) ? orig_endo_names(m) : String.(collect(var_list))))
        end
    end
    # stoch_simul.m ends with `options_ = options_old`: the flag it found is back, although oo_.steady_state is in levels again (loglinear-flag-not-cleared)
    flag0 isa Real && flag0 != 0 && _set_logged_flag!(ws, 1.0)
    _figures_for_command!(ws, "stoch_simul", Dict{String,Any}("symbol_list" => String.(collect(var_list))), plots, display)     # src/plots_hooks.jl
    ws
end

"""
The logged steady state of Dynare's loglinear runs. `stoch_simul` (loglinear) replaces `oo_.steady_state` (and `oo_.dr.ys`, which the
solver already holds in logs) by the logs of the variables that are log-linearised (`log_variable`) and sets
`options_.logged_steady_state = 1`; `stoch_simul`, `dynare_estimation` (so `estimation`) and `model_diagnostics` undo it first
(`exp`, flag 0). One mechanism: `ws.state[:logged_ss]` mirrors the flag, which is also written to `options_.logged_steady_state`.
A command that writes `oo_.steady_state` in levels (`steady`, `calib_smoother`, the perfect-foresight solvers) ends the logged state
but leaves the option as Dynare does (Dynare then reads the levels as logs at the next `stoch_simul`; JDyn does not).
"""
function _undo_logged_ss!(ws)
    m, oo = ws.model, ws.oo_
    mask = log_mask(m)
    rep = _optb(ws, "replicate_dynare_bugs", false)
    if get(ws.state, :logged_ss, false) !== true
        # levels, but options_.logged_steady_state is still 1 (after a level run or `steady`): Dynare takes exp() of the levels
        flag = _getpath(ws.options_, "logged_steady_state", 0.0)
        (flag isa Real && flag != 0) || return ws
        dynare_bug("loglinear-flag-not-cleared", rep) || (_set_logged_flag!(ws, 0.0); return ws)
        mask = trues(m.n_endo)
    elseif !all(mask) && dynare_bug("loglinear-flag-not-cleared", rep)
        mask = trues(m.n_endo)                                             # exp() of the variables that were never logged as well
    end
    unlog(v) = (x = vec(Float64.(v)); length(x) == m.n_endo ? _col([mask[i] ? exp(x[i]) : x[i] for i in 1:m.n_endo]) : v)
    haskey(oo, "steady_state") && (oo.steady_state = unlog(oo.steady_state))
    g = get(oo, "steady_state", nothing)                                  # the starting point of the next solve (`_sync_model!` copied the logs)
    g isa AbstractArray && length(g) == m.n_endo && (for (i, v) in enumerate(m.endo_names); m.oo[v] = Float64(g[i]); end)
    D = get(oo, "dr", nothing)
    D isa MStruct && haskey(D, "ys") && (D.ys = unlog(D.ys))
    ws.state[:logged_ss] = false
    _set_logged_flag!(ws, 0.0)
    ws
end

"""
The commands that run `dynare_estimation_init` without `dynare_estimation.m` (`calib_smoother`, `prior`, a direct call of `dynare_estimation_init`)
meet a logged steady state (`stoch_simul(loglinear)` before them) as `estimation-init-logged-steady-state`: only dynare_estimation.m undoes it,
dynare_estimation_init.m (line 512) solves the steady state from `oo_.steady_state`, which still holds the logs, and `options_.logged_steady_state`
stays 1. Corrected (default): undo it first, so the solve starts from the levels. `replicate_dynare_bugs`: keep the logged guess (the model's solves
start from log(ys); a model with a = 1 gets the guess 0 and stops with "The steady state has NaNs or Inf.", a far guess with "Impossible to find the
steady state") and the flag. Returns whether the logged guess is in force; `_logged_guess_error` turns the solver's failure into Dynare's message.
"""
function _estimation_init_logged_ss!(ws)
    get(ws.state, :logged_ss, false) === true || return false
    rep = _optb(ws, "replicate_dynare_bugs", false)
    dynare_bug("estimation-init-logged-steady-state", rep)
    if !rep
        _undo_logged_ss!(ws)
        return false
    end
    m = ws.model
    g = vec(Float64.(get(ws.oo_, "steady_state", zeros(m.n_endo))))
    length(g) == m.n_endo && (for (i, v) in enumerate(m.endo_names); m.oo[v] = g[i]; end)    # `_with_options` starts the solves from m.oo
    true
end

"""
The steady-state solve of dynare_estimation_init.m (line 512) from the logged guess: `oo_.steady_state` becomes the steady state in levels (the
guess of the later solves, `m.oo`), a failure stops with Dynare's message (`_logged_guess_error`). The flag `options_.logged_steady_state` stays 1.
"""
function _logged_guess_init_solve!(ws)
    m = ws.model
    g = Float64[get(m.oo, v, 0.0) for v in m.endo_names]
    ys = try
        first(_with_options(ws, _SOLVE_KINDS) do
            steady_state(m; guess=g)
        end)
    catch e
        (err = _logged_guess_error(e)) === nothing ? rethrow() : throw(err)
    end
    for (i, v) in enumerate(m.endo_names); m.oo[v] = ys[i]; end
    ws.oo_.steady_state = _col(ys)
    ws.state[:logged_ss] = false                     # levels again; options_.logged_steady_state stays 1
    ys
end

"`print_info` of the failed steady-state solve of dynare_estimation_init.m (info 20 with resid'*resid, or 22 for NaN residuals)."
function _logged_guess_error(e)
    e isa SteadyStateError || return nothing
    code = e.code in (20, 22) ? e.code : 22
    EstimationError(dynare_error_message(Float64[code, code == 20 ? e.penalty : NaN]))
end

"`options_.logged_steady_state` in options_ and where the file's MATLAB lines read it."
function _set_logged_flag!(ws, v::Float64)
    ws.options_.logged_steady_state = v
    ws.model.matlab_options["logged_steady_state"] = v
    haskey(ws.state, :matlab_options) && (ws.state[:matlab_options]["logged_steady_state"] = v)
    sess = ws.model.session
    sess === nothing || delete!(sess.host.options.unknown, "logged_steady_state")
    ws
end

function _log_ss!(ws)
    get(ws.state, :logged_ss, false) === true && return ws
    m, oo = ws.model, ws.oo_
    ss = vec(Float64.(get(oo, "steady_state", zeros(m.n_endo))))
    mask = log_mask(m)
    length(ss) == m.n_endo && (oo.steady_state = _col([mask[i] ? log(ss[i]) : ss[i] for i in 1:m.n_endo]))
    ws.state[:logged_ss] = true
    _set_logged_flag!(ws, 1.0)
    ws
end

# Dynare 7.2's k_order_perturbation (order 3 and above, or the k_order_solver option) evaluates the dynamic model with the exo_nbr stochastic
# exogenous values only, so a model with varexo_det stops (x(exo_nbr+1) out of bound; k_order_pert.m turns it into info 9). Corrected by
# default (the deterministic exogenous variables sit at their steady state); `replicate_dynare_bugs=true` stops as Dynare does.
function _check_korder_varexo_det(ws, m, kos::Bool)
    kos && n_exo_det(m) > 0 && dynare_bug("korder-varexo-det", _optb(ws, "replicate_dynare_bugs", false)) &&
        throw(ModelError("x($(m.n_exo + 1)): out of bound $(m.n_exo) (dimensions are 1x$(m.n_exo)): k_order_pert was unable to compute the solution " *
                         "(Dynare 7.2: varexo_det with the k-order solver)"))
    nothing
end

"""
`dr=cycle_reduction` / `dr=logarithmic_reduction` (options_.dr_cycle_reduction, options_.dr_logarithmic_reduction and their `_tol` and
`_maxiter`) as a `ReductionSpec` for `first_order`, or `nothing` for QZ. As in dyn_first_order_solver.m the cycle reduction wins if both
flags are set (the flags persist from one stoch_simul to the next); aim_solver is tried first at order 1 (stochastic_solvers.m).
With k_order_solver (or order 3) Dynare stops (k_order_pert.m). Dynare 7.2's mex cycle_reduction checks the residual whenever it is
given max_it, which dyn_first_order_solver.m always does (bug `cycle-reduction-check`): reproduced only under replicate_dynare_bugs.
"""
function _reduction_spec(ws, order::Int)
    cr, lr = _optb(ws, "dr_cycle_reduction", false), _optb(ws, "dr_logarithmic_reduction", false)
    (cr || lr) || return nothing
    (order == 1 && _optb(ws, "aim_solver", false)) && return nothing
    kind = cr ? :cycle : :logarithmic
    if _optb(ws, "k_order_solver", false) || order >= 3
        throw(ModelError("stoch_simul: Option dr=$(kind)_reduction is not compatible with k_order_solver"))
    end
    base = "dr_$(kind)_reduction"
    tol = _optf(ws, base * "_tol", kind === :cycle ? 1e-7 : 1e-12)
    maxit = _optf(ws, base * "_maxiter", 100.0)
    rep = _optb(ws, "replicate_dynare_bugs", false)
    ReductionSpec(kind, Float64(tol), Int(maxit), kind === :cycle && rep, kind === :cycle, rep)
end

"""
check_model.m (stoch_simul.m, prior.m): negative variances and covariances that imply a correlation beyond +-1, in M_.Sigma_e and M_.H, stop.
"""
function _check_model(ws)
    function consistent(S)                       # check_consistency_covariances.m
        s = sqrt.(diag(S)); n = length(s)
        all(abs(S[i, j]) <= s[i] * s[j] || isnan(S[i, j]) || isnan(s[i] * s[j]) for j in 1:n for i in j+1:n)
    end
    S = Matrix{Float64}(ws.model.Sigma_e)
    any(<(0), diag(S)) && throw(ModelError("You have specified negative shock variances. That is not allowed.", :dynare))
    consistent(S) || throw(ModelError("The specified covariances for the structural errors are not consistent with the variances as they imply a correlation larger than +-1", :dynare))
    H = get(ws.M_, "H", zeros(0, 0)); H = H isa Real ? fill(Float64(H), 1, 1) : Matrix{Float64}(H)
    any(<(0), diag(H)) && throw(ModelError("You have specified negative measurement error variances. That is not allowed.", :dynare))
    consistent(H) || throw(ModelError("The specified covariances for the measurement errors are not consistent with the variances as they imply a correlation larger than +-1", :dynare))
    any(>(SKEW_BOUND), abs.(skew_table(ws.model)[:, 4])) &&
        throw(ModelError(@sprintf("Skewness parameters are larger than theoretical bound of skew normal distribution of ±%f.", SKEW_BOUND), :dynare))
    nothing
end

function _stoch_simul(ws, m, oo, var_list, shocks, rng)
    order = _opti(ws, "order", 2)
    order == 0 && throw(ModelError("stoch_simul:: The order of the Taylor approximation cannot be 0!", :dynare))
    m.n_exo == 0 && throw(ModelError("stoch_simul:: does not support having no varexo in the model. As a workaround you could define a dummy exogenous variable.", :dynare))
    _opti(ws, "solve_algo", 4) in (10, 11) && throw(ModelError("stoch_simul:: perturbation solutions are not compatible with mixed complementarity problems and their solvers", :dynare))
    order >= 3 && _setpath!(ws.options_, "k_order_solver", true)   # the preprocessor: k_order_solver is implicit for order >= 3, and stays set in options_ for the rest of the file
    # stoch_simul.m works on its own options_: options_.order keeps what the statement gave (evaluate_planner_objective and later lines read it)
    _optb(ws, "linear", false) && (order = 1)
    if order != 1 && _hessian_eq_zero_dynare(m)           # stoch_simul.m: M_.hessian_eq_zero (a linear model) forces order 1
        warn_once(m, "stoch_simul: using order = 1 because Hessian is equal to zero")
        order = 1
    end
    pruning = _optb(ws, "pruning", false)
    partial = _optb(ws, "partial_information", false)
    if partial && order != 1
        warn_once(m, "stoch_simul:: forcing order=1 since you are using partial_information")
        order = 1
    end
    order > 1 && m.max_deriv_order < order && throw(ModelError("stoch_simul(order=$order) needs derivatives of order $order: run dynare(...; output=\"$(order == 2 ? "second" : order == 3 ? "third" : "third")\") (orders above 3 come from the .mod file's own order option)"))
    solved = pop!(ws.state, :solved_dr, nothing)        # discretionary_policy: the rules are not the perturbation solution
    # stoch_simul.m: oo_.exo_simul is filled with the exogenous steady state over max(periods,1) + lags + leads before anything is solved
    if m.n_exo > 0
        nper = max(_opti(ws, "periods", 0), 1) + Int(m.raw["model_info"]["maximum_lag"]) + Int(m.raw["model_info"]["maximum_lead"])
        oo.exo_simul = repeat(permutedims(Float64.(exo_steady(m))), nper, 1)
    end
    _check_model(ws)
    _tex_tables_on(ws) && !_optb(ws, "nomodelsummary", false) && tex_model_summary(ws)
    if partial
        solved === nothing || _pinfo_stop("discretionary_policy has no solution under partial information (Dynare 7.2 stops: it gives the solver the model without an equation for the policy instrument)")
        vl = isempty(var_list) ? orig_endo_names(m) : unique(String.(collect(var_list)))
        for v in vl; haskey(m.ie, v) || throw(ModelError("stoch_simul: $v isn't an endogenous variable")); end
        oo.var_list = _cellcol(vl)
        return _stoch_simul_partial!(ws, vl)                  # src/results_pinfo.jl
    end
    delete!(ws.state, :pinfo_irf)
    _undo_logged_ss!(ws)                       # "if options_.logged_steady_state: undo this"
    kos = _optb(ws, "k_order_solver", false)       # Dynare solves with the k-order library (g_0 ... g_k, no gx or Gy)
    if solved === nothing && _optb(ws, "aim_solver", false)
        # stochastic_solvers.m l.60 (order >= 2) and k_order_pert.m l.33 (k_order_solver): Dynare stops
        order > 1 && throw(ModelError("Option \"aim_solver\" is incompatible with order >= 2", :dynare))
        kos && throw(ModelError("Option aim_solver is not compatible with k_order_solver", :dynare))
    end
    solved === nothing && _check_korder_varexo_det(ws, m, kos)
    sol = nothing
    if solved !== nothing
        dr, p, eigv = solved
    else
        red = _reduction_spec(ws, order)
        sol = first_order(m; reduction=red, aim=_optb(ws, "aim_solver", false) && order == 1 && !kos)       # also gives dr.eigval, which Dynare's resol stores at every order
        dr, p = (order == 1 && !kos) ? (as_dr(sol), sol.params) :
                (order == 2 && !kos) ? (d = second_order_dynare(m, sol); d["pruning"] = pruning; (d, d["params"])) :      # dyn_second_order_solver.m: Dynare's default order-2 path
                (d = k_order(m; order=order, pruning=pruning); (d, d["params"]))
        eigv = sol.eigenvalues
    end
    _store_params!(ws, p)
    _store_dr!(oo, dr, m.n_endo; sol=sol, kos=kos && solved === nothing)
    if solved === nothing && !kos
        order == 2 && (oo.dr.fuu = _col(haskey(dr, "fuu") ? dr["fuu"] : _dr_fuu(m, dr, sol.jacobian)))
        n_exo_det(m) > 0 && _store_exo_det_dr!(oo.dr, m, dr)
    end
    if sol !== nothing && kos
        # k_order_pert.m sets g_0, g_1, ..., ghx, ghu, ...: no state_var, gx, Gy, eigenvalues, sdim or edim
        for k in ("eigval", "sdim", "edim", "state_var", "Gy"); haskey(oo.dr, k) && delete!(oo.dr, k); end
    elseif sol !== nothing && get(sol.extra, :reduced, false) === true
        # dyn_first_order_solver.m's reduction branch computes no eigenvalues, sdim or edim
        for k in ("eigval", "sdim", "edim"); haskey(oo.dr, k) && delete!(oo.dr, k); end
    else
        oo.dr.eigval = _eigcol(eigv)
    end
    # stoch_simul.m leaves oo_.steady_state alone (the initval values, or the last `steady`): resol only fills oo_.dr.ys. Under
    # loglinear it logs oo_.steady_state (log_variable) once and flags options_.logged_steady_state, undone at the next solve.
    _optb(ws, "loglinear", false) && _log_ss!(ws)
    var_list = isempty(var_list) ? orig_endo_names(m) : String.(collect(var_list))
    oo.var_list = _cellcol(var_list)
    ivar = [m.ie[v] for v in var_list]
    periods = _opti(ws, "periods", 0)
    if order > 1 && size(skew_table(m), 1) > 0
        order > 2 && _warn_skewness_ignored(m, "stoch_simul: the constant of the decision rules at order 3 and above")
        periods == 0 && !_optb(ws, "nomoments", false) && _warn_skewness_ignored(m, "stoch_simul: theoretical moments at order $order")
        _opti(ws, "irf", 40) > 0 && _warn_skewness_ignored(m, "stoch_simul: the draws of the impulse responses at order > 1")
    end
    if periods > 0 && periods <= _opti(ws, "drop", 100)
        # stoch_simul.m prints this and returns: no simulation, moments or IRFs
        @warn "STOCH_SIMUL error: The horizon of simulation is shorter than the number of observations to be dropped. Either increase options_.periods or decrease options_.drop."
        return oo
    end
    if periods > 0
        # simult.m: options_.simul_replic replications drawn one after the other from one stream; oo_.endo_simul is the first
        # replication, oo_.exo_simul the last, and with more than one the raw data (float64, endo_nbr x periods each) go to
        # <fname>/Output/<fname>_simul
        nrep = max(_opti(ws, "simul_replic", 1), 1)
        shocks !== nothing && nrep > 1 && throw(ArgumentError("shocks cannot be given together with simul_replic > 1"))
        r = rng === nothing ? dynare_rng(ws) : rng
        iv = findall(!=(0), diag(m.Sigma_e))
        U = isempty(iv) ? zeros(0, 0) : _octave_chol_u(m.Sigma_e[iv, iv])
        # stoch_simul.m: the simulation starts from M_.endo_histval (histval), else from the steady state
        h = ws.M_.endo_histval
        y0 = isempty(h) ? nothing : (_optb(ws, "loglinear", false) ? _log_histval(m, vec(h[:, end])) : vec(h[:, end]))
        io = nothing
        if nrep > 1 && haskey(ws.state, :modfile)
            fn = splitext(basename(ws.state[:modfile]))[1]
            od = joinpath(dirname(ws.state[:modfile]), dname(m), "Output"); mkpath(od)
            io = open(joinpath(od, fn * "_simul"), "w")
        end
        yfirst = nothing; ex = nothing
        csn = _update_csn!(ws)                                        # stoch_simul.m: M_.csn = csn_update_specification(M_.Sigma_e, M_.Skew_e)
        for rep in 1:nrep
            ex = if shocks !== nothing
                size(shocks) == (periods, m.n_exo) || throw(ArgumentError("shocks must be periods x exo_nbr = ($periods, $(m.n_exo))"))
                Matrix{Float64}(shocks)
            else
                e = zeros(periods, m.n_exo)
                # simult.m: skewed shocks are drawn from the skew normal distribution, others are transpose(randn(nxs, periods)) * chol(Sigma_e(iv, iv)): the draws fill period by period
                if size(skew_table(m), 1) > 0 && !isempty(iv)
                    e[:, iv] = permutedims(rand_multivariate_csn(periods, csn.mu[iv], csn.Sigma[iv, iv], csn.Gamma[iv, iv], csn.nu[iv], csn.Delta[iv, iv], r))
                else
                    draws = permutedims(randn(r, length(iv), periods))
                    e[:, iv] .= octave_exact() && !isempty(iv) ? omtimes(draws, U) : draws * U
                end
                e
            end
            y = simulate(dr, ex; order=order, pruning=pruning, y0=y0)
            if Int(m.info["maximum_lag"]) == 0 && size(y, 1) > 1 && order <= 3      # (k_order_simul, order > 3, returns iter+1 columns whatever the lags)
                # simult_.m preallocates iter+maximum_lag columns and simult.m drops the first: without lags (purely forward and static models)
                # that leaves periods-1 columns. At order 1 column i is ghu*ex(i) (columns 2..iter); at order >= 2 the loop's epsilon is ex(i-1)
                # (columns 2..iter hold the responses to ex(1..iter-1))
                y = order == 1 ? y[2:end, :] : y[1:end-1, :]
            end
            ym = Matrix{Float64}(permutedims(y))         # n_endo x periods, as Dynare's simult
            rep == 1 && (yfirst = ym)
            io === nothing || write(io, ym)
        end
        io === nothing || close(io)
        oo.endo_simul = yfirst
        oo.exo_simul = ex
    end
    if !_optb(ws, "nomoments", false) && (order <= 2 || periods > 0 || (order == 3 && pruning))       # stoch_simul.m: disp_moments whenever periods > 0, theoretical moments only at orders 1 to 3 (pruned at 3)
        # an error() of disp_th_moments.m, disp_moments.m, ... (incompatible filters, ...) stops the run, as in Dynare
        mom = periods > 0 ? simulated_moments(permutedims(oo.endo_simul); ivar=ivar, shocks=oo.exo_simul, dr=dr, model=m, order=order, rng=(rng === nothing ? dynare_rng(ws) : rng), y0=(periods > 0 ? y0 : nothing),
                                             H=_me_matrix(ws)) :
                          theoretical_moments(m, dr; var_list=var_list, order=order, pruning=pruning)
        if mom !== nothing
            _tex_tables_on(ws) && tex_moments(m, mom; order=order, loglinear=_optb(ws, "loglinear", false), nocorr=_optb(ws, "nocorr", false), nodecomposition=_optb(ws, "nodecomposition", false))
            oo.mean = _col(mom.mean)
            oo.var = Matrix{Float64}(mom.var)
            if _optb(ws, "contemporaneous_correlation", false) && !_optb(ws, "nocorr", false)
                # disp_th_moments.m / disp_moments.m: NaN where the variance is (numerically) zero
                V = Matrix{Float64}(mom.var); sd = sqrt.(max.(diag(V), 0.0))
                ok = periods == 0 ? diag(V) .> 1e-12 : sd .>= 1e-10
                C = fill(NaN, size(V))
                for i in eachindex(sd), j in eachindex(sd)
                    ok[i] && ok[j] && (C[i, j] = V[i, j] / (sd[i] * sd[j]))
                end
                oo.contemporaneous_correlation = C
            end
            # the whole field is this run's: Dynare writes oo_.autocorr{i} cell by cell and keeps the cells of an earlier run with a larger ar
            isempty(mom.autocorr) ? (haskey(oo, "autocorr") && delete!(oo, "autocorr")) : (oo.autocorr = _cellrow(mom.autocorr))
            mom.variance_decomposition === nothing || (oo.variance_decomposition = Matrix{Float64}(mom.variance_decomposition))
            mom.variance_decomposition_me === nothing || (oo.variance_decomposition_ME = Matrix{Float64}(mom.variance_decomposition_me))
            if mom.conditional_variance_decomposition !== nothing
                oo.conditional_variance_decomposition = Array{Float64}(mom.conditional_variance_decomposition)
                # disp_th_moments.m: (nobs, nsteps, nexo + 1), or [] when there is no measurement error
                oo.conditional_variance_decomposition_ME = mom.conditional_variance_decomposition_me === nothing ? zeros(0, 0) :
                    Array{Float64}(mom.conditional_variance_decomposition_me)
            end
            if periods == 0
                if !isempty(mom.gamma_y)
                    items = Any[g === nothing ? zeros(0, 0) : g for g in mom.gamma_y]
                    # disp_th_moments_pruned_state_space.m only assigns gamma_y{1:ar+1} at order 3 (and {1:ar+2} at order 2): the variance
                    # decomposition cell {ar+2} left by an earlier order-2 stoch_simul stays in oo_
                    # (cell elements are assigned one by one, so every later cell of an earlier run stays: the variance decomposition of an
                    # order-2 run and, after a non-pruned order-2 run, the mean correction {ar+3})
                    if mom.pruning && haskey(oo, "gamma_y") && oo["gamma_y"] isa Cell
                        old = oo["gamma_y"].items
                        length(old) > length(items) && all(c -> size(c, 1) == size(items[1], 1), old[length(items)+1:end]) && append!(items, old[length(items)+1:end])
                    end
                    oo.gamma_y = Cell(items, (length(items), 1))   # column, as Dynare
                end
            else
                mom.skewness === nothing || (oo.skewness = _col(mom.skewness))
                mom.kurtosis === nothing || (oo.kurtosis = _col(mom.kurtosis))
            end
        end
    end
    # stoch_simul.m draws the simulation first, then the (generalised) IRFs: one random stream, in that order
    nirf = _opti(ws, "irf", 40)
    if nirf > 0
        irfs = get(oo, "irfs", MStruct())
        cs = get_lower_cholesky_covariance(m.Sigma_e)
        relative = _optb(ws, "relative_irf", false)
        # getIrfShocksIndx.m: the indices of irf_shocks, unique and so in declaration order (the order the GIRF draws are taken in)
        for i in sort(unique(Int[m.ix[sn] for sn in _shock_list(_getpath(ws.options_, "irf_shocks", nothing), m)]))
            sname = m.exo_names[i]
            cs[i, i] > 5e-7 || continue                           # stoch_simul.m: no IRF for (near) zero variance
            impulse = order > 1 && relative ? cs[:, i] ./ cs[i, i] ./ 100 : cs[:, i]   # GIRFs: shock normalised to 0.01
            y = order == 1 ? irf(dr, impulse; periods=nirf) :
                irf(dr, impulse; Sigma_e=m.Sigma_e, periods=nirf, order=order, pruning=pruning,
                    drop=_opti(ws, "drop", 100), replic=_opti(ws, "replic", 50),
                    rng=rng === nothing ? dynare_rng(ws) : rng)
            relative && order == 1 && (y = 100 .* y ./ cs[i, i])
            for j in ivar
                irfs[string(m.endo_names[j], "_", sname)] = _row(y[:, j])
            end
        end
        oo.irfs = irfs
    end
    _optb(ws, "SpectralDensity.trigger", false) && _spectral_density!(ws, m, oo, ivar, order)
    oo
end

"""
UnivariateSpectralDensity.m: oo_.SpectralDensity.freqs (ngrid x 1) and .density (nvar x ngrid) for the variables of the list (HP or
band-pass filtered when hp_filter / bandpass_filter is set), on the grid 0:pi/(ngrid-1):pi, ngrid = filtered_theoretical_moments_grid.
At order >= 2 Dynare prints a message and returns (nothing is stored). A model with unit roots (Dynare keeps the variables whose
loadings on the unstable subspace of lyapunov_symm vanish) is refused.
"""
function _spectral_density!(ws, m, oo, ivar, order)
    order > 1 && return oo
    _optf(ws, "one_sided_hp_filter", 0) != 0 && throw(ModelError("stoch_simul: UnivariateSpectralDensity:: spectral density estimate not available with one-sided HP filter"))
    D = oo.dr
    ghx, ghu = Matrix{Float64}(D.ghx), Matrix{Float64}(D.ghu)
    ov = Int.(vec(D.order_var)); iv = invperm(ov)
    _, _, cnt = dr_ordering(m.lead_lag_incidence)
    nsp = cnt.npred + cnt.nboth
    ikx = cnt.nstatic .+ (1:nsp)
    A, ghu1 = ghx[ikx, :], ghu[ikx, :]
    nsp > 0 && maximum(abs, LinearAlgebra.eigvals(A)) >= 1 - 1e-12 &&
        throw(ModelError("stoch_simul: SpectralDensity.trigger for a model with unit roots is not supported"))
    iky = iv[ivar]
    aa, bb = ghx[iky, :], ghu[iky, :]
    ng = _opti(ws, "filtered_theoretical_moments_grid", 512)
    freqs = ng > 1 ? collect(range(0, pi; length=ng)) : zeros(1)
    gain = if _optb(ws, "bandpass.indicator", false)
        pb = Float64.(vec(_optf(ws, "bandpass.passband", [6.0 32.0])))
        lo, hi = pb[2], max(2.0, pb[1])
        Float64.((freqs .>= 2pi / lo) .& (freqs .<= 2pi / hi))
    elseif _optf(ws, "hp_filter", 0) != 0
        lam = Float64(_optf(ws, "hp_filter", 0))
        4lam .* (1 .- cos.(freqs)) .^ 2 ./ (1 .+ 4lam .* (1 .- cos.(freqs)) .^ 2)
    else
        ones(ng)
    end
    Sig = Matrix{Float64}(m.Sigma_e)
    IA = Matrix{Float64}(LinearAlgebra.I, nsp, nsp); IE = Matrix{Float64}(LinearAlgebra.I, m.n_exo, m.n_exo)
    nv = length(iky)
    f = zeros(nv, ng)
    for (ig, w) in enumerate(freqs)
        tp, tn = cis(w), cis(-w)
        left = nsp > 0 ? vcat((IA - A * tn) \ ghu1, IE) : IE
        right = nsp > 0 ? hcat(ghu1' / (IA - A' * tp), IE) : IE
        fo = (1 / (2pi)) * (left * Sig * right)
        L = nsp > 0 ? hcat(aa * tn, bb) : bb
        Rr = nsp > 0 ? vcat(aa' * tp, bb') : bb'
        g = L * fo * Rr
        f[:, ig] = real.(diag(g)) .* gain[ig]^2
    end
    S = MStruct(); S.freqs = _col(freqs); S.density = f
    oo.SpectralDensity = S
    oo
end

"""
    steady!(ws=current workspace; options...)

Dynare's `steady`: the steady state at the current `M_.params` into `oo_.steady_state`; parameters a
steady-state file or `steady_state_model` block sets go to `M_.params`.
"""
steady!(ws::DynareWorkspace; options...) = _steady!(ws, any(k -> k === :homotopy_mode, keys(options)); options...)
"`homotopy`: walk along the homotopy_setup block first (the statement has the homotopy_mode option)."
function _steady!(ws::DynareWorkspace, homotopy::Bool; options...)
    m = _sync_model!(ws)
    _take_options!(ws, options, "steady!")
    from_logs = nothing
    if !homotopy && get(ws.state, :logged_ss, false) === true && _optb(ws, "replicate_dynare_bugs", false)
        # after stoch_simul(loglinear) oo_.steady_state holds logs, and Dynare's steady starts its solver from them. Reproduced on request; where
        # the search then fails (and Dynare stops) JDyn starts again from the levels (DYNARE_STOPS, `steady-after-loglinear`)
        levels = Dict(v => m.oo[v] for v in m.endo_names if haskey(m.oo, v))
        for (v, x) in zip(m.endo_names, ws.oo_.steady_state); m.oo[v] = Float64(x); end
        from_logs = try; _with_options(() -> steady_state(m), ws, _SOLVE_KINDS); catch e; e isa SteadyStateError || rethrow(); nothing; end
        from_logs === nothing && merge!(m.oo, levels)
    end
    x0 = get(ws.oo_, "initial_exo_steady_state", nothing)
    initial_exo = x0 isa Union{Real,AbstractArray} && length(x0) == m.n_exo ? Float64.(vec(collect(x0))) : nothing
    if !homotopy && m.homotopy !== nothing && get(_flat_options(ws.options_), "homotopy_mode", 0) != 0 && _homotopy_would_move(m, initial_exo)
        # steady.m reads options_.homotopy_mode, which an earlier steady(homotopy_mode=...) left set: Dynare walks again
        homotopy = dynare_bug("homotopy-mode-persists", _optb(ws, "replicate_dynare_bugs", false))
    end
    if homotopy
        o = _flat_options(ws.options_)
        haskey(o, "homotopy_mode") || (o["homotopy_mode"] = 0)
        _with_options(ws, _SOLVE_KINDS) do
            _steady_homotopy!(m, o; initial_exo=initial_exo)
        end
    end
    ys, p = from_logs !== nothing ? from_logs : try
        _with_options(() -> steady_state(m), ws, _SOLVE_KINDS)
    catch e
        # steady.m: print_info(info, options_.noprint) raises no error under noprint: the file goes on with what the routine returned
        rec = get(m.cache, :steady_failed, nothing)
        (e isa SteadyStateError && _optb(ws, "noprint", false) && rec !== nothing && rec[1] === e) || rethrow()
        @warn "steady: $(e.msg) (noprint: oo_.steady_state holds the values the solver stopped at, as in Dynare)"
        (rec[2], rec[3])
    finally
        delete!(m.cache, :steady_failed)
    end
    _store_params!(ws, p)
    for (v, y) in zip(m.endo_names, ys)
        m.oo[v] = y
    end
    ws.oo_.steady_state = _col(ys)
    ws.state[:logged_ss] = false                       # levels again (steady.m leaves options_.logged_steady_state as it was)
    ws.oo_.exo_steady_state = _col(exo_steady(m))      # a homotopy moves the exogenous variables too
    n_exo_det(m) > 0 && (ws.oo_.exo_det_steady_state = _col(exo_det_steady(m)))
    ws
end

"""
Dynare's `check`: the generalised eigenvalues (complex) into `oo_.dr.eigval`, and nothing else (the driver's line is
`oo_.dr.eigval = check(M_, options_, oo_);`: the rules check.m solves for and the parameters its steady state sets stay inside). As in Dynare, a failed
Blanchard-Kahn order condition is reported (a warning) and the file goes on; other errors are thrown.
"""
function check!(ws::DynareWorkspace; on_failure=nothing, options...)
    m = _sync_model!(ws)
    _take_options!(ws, options, "check!")
    eig = try
        sol = _with_options(() -> first_order(m; reduction=nothing), ws, _SOLVE_KINDS)      # resol(1,...): task 1 keeps the QZ
        sol.eigenvalues
    catch e
        e isa BlanchardKahnError || rethrow()
        # check.m: `if ~ismember(info(1),[0,2,3,4]) print_info(info, 0, options_)` stops with Dynare's message (rank failure 5, a Jacobian that
        # is not finite 6, an eigenvalue close to 0/0 7, ...); the Blanchard-Kahn failures 3 and 4 and the rank failure 5 (dyn_first_order_solver returns right after the BK test, printing
        # "The rank condition is NOT verified.") are reported and the file goes on, with oo_.dr.eigval stored; a
        # failed QZ decomposition (2) is reported after the eigenvalues, which do not exist then
        iv = bk_info_vector(e)
        code = Int(iv[1])
        if !(code in (3, 4, 5)) || isempty(e.eigenvalues)
            qzt = get(ws.options_, "qz_zero_threshold", nothing)
            throw(BlanchardKahnError(dynare_error_message(iv; qz_zero_threshold=qzt isa Real ? Float64(qzt) : 1e-6), e.penalty, e.eigenvalues))
        end
        on_failure === nothing || on_failure(isnan(iv[2]) ? iv[1:1] : iv[1:2])
        @warn (code == 5 ? "check: The rank condition is NOT verified." : "check: $(dynare_error_message(iv)) (the order condition is NOT verified)")
        e.eigenvalues
    end
    D = get(ws.oo_, "dr", nothing)              # the driver: `oo_.dr.eigval = check(M_,options_,oo_)`; check.m's own oo_.dr is not returned
    D isa MStruct || (ws.oo_.dr = D = MStruct())
    D.eigval = _eigcol(eig)
    ws
end

"`set_param_value('name', v)`: sets M_.params (and the model's parameter)."
function set_param_value!(ws::DynareWorkspace, name::AbstractString, v::Real)
    i = get(ws.model.ip, name, nothing)
    i === nothing && throw(ArgumentError("unknown parameter '$name'"))
    ws.M_.params[i] = Float64(v)
    ws.model.params[i] = Float64(v)
    ws
end

"options_.periods, or the length of first_simulation_period:last_simulation_period when only dates were given."
function _pf_T(ws)
    T = _opti(ws, "periods", 0)
    if T <= 0
        dc = _pf_date_context(ws.model)
        dc.first !== nothing && dc.last !== nothing && (T = Int(dc.last[2] - dc.first[2] + 1))
    end
    T
end

"""
What `perfect_foresight_setup` finds: the shocks, controlled paths and news of the blocks executed so far, and the steady states and initial
conditions that `oo_` and `M_` hold now. Dynare solves nothing here: a parameter changed since the last `steady` does not move the steady state,
and values written by MATLAB lines count.
"""
function _pf_live(ws::DynareWorkspace, m::Model)
    pws = _pfo_workspace(m, ws.oo_, nothing)
    h = get(ws.M_, "endo_histval", nothing)                      # as the histval block left it, or as edited since
    if h isa AbstractArray && length(h) == m.n_endo && (pws.endo_histval !== nothing || get(ws.state, :ss_histval, false) === true || any(!iszero, h))
        pws.endo_histval = Float64.(vec(h))
    elseif h isa AbstractArray && isempty(h) && Int(m.info["maximum_lag"]) > 0
        pws.endo_histval = nothing                               # M_.endo_histval = []; in a MATLAB line
    end
    x = get(ws.M_, "exo_histval", nothing)
    if x isa AbstractArray && length(x) == m.n_exo && pws.exo_histval !== nothing
        pws.exo_histval = Float64.(vec(x))
    elseif x isa AbstractArray && isempty(x) && Int(m.info["maximum_lag"]) > 0
        pws.exo_histval = nothing
    end
    pws
end

"""
    perfect_foresight_setup!(ws=current workspace; periods=options_.periods)

Dynare's `perfect_foresight_setup`: builds `oo_.endo_simul` (initial/terminal conditions and the starting
guess) and `oo_.exo_simul` (the shocks of the `shocks` block) for the current `M_.params`. Edit
`oo_.exo_simul` afterwards to try other shock paths.
"""
function perfect_foresight_setup!(ws::DynareWorkspace; options...)
    m = _sync_model!(ws)
    _take_options!(ws, options, "perfect_foresight_setup!")
    T = _pf_T(ws)
    T > 0 || throw(ArgumentError("perfect_foresight_setup: options_.periods must be positive"))
    pws = _pf_live(ws, m)
    # shock_paths blocks with expressions (src/shock_paths.jl): a permanent shock recreates the initial steady state of the legacy endval
    # block before make_y_ / make_ex_, which then run the blocks
    isempty(pws.sblocks) || any(e -> e.contains_endval, pws.sblocks) && pws.ss0 === nothing && ((pws.ss0, pws.xss0) = (copy(pws.ss), copy(pws.xss)))
    endo, x = _pf_make_paths(m, pws, T)
    isempty(pws.sblocks) || (x = _pf_sp_make_ex(m, pws, x, T))
    ws.oo_.endo_simul = Matrix{Float64}(endo)
    ws.oo_.exo_simul = Matrix{Float64}(permutedims(x))
    ws.oo_.steady_state = _col(pws.ss)
    ws.oo_.exo_steady_state = _col(pws.xss)
    pws.ss0 === nothing || (ws.oo_.initial_steady_state = _col(pws.ss0))
    pws.xss0 === nothing || (ws.oo_.initial_exo_steady_state = _col(pws.xss0))
    ws
end

"""
    perfect_foresight_solver!(ws=current workspace; options...)

Dynare's `perfect_foresight_solver`: solves from the current `oo_.endo_simul` (initial and terminal
conditions, and the starting guess) and `oo_.exo_simul`, as Dynare does, and stores the path in
`oo_.endo_simul`. Loop over shock paths by editing `oo_.exo_simul` and calling it again.
"""
function perfect_foresight_solver!(ws::DynareWorkspace; raise_on_failure::Bool=true, options...)
    m = _sync_model!(ws)
    _take_options!(ws, _pf_option_paths(options), "perfect_foresight_solver!")
    T = _pf_T(ws)
    lag, lead = Int(m.raw["model_info"]["maximum_lag"]), Int(m.raw["model_info"]["maximum_lead"])
    rows = lag + T + lead
    oo = ws.oo_
    (haskey(oo, "endo_simul") && haskey(oo, "exo_simul") && size(oo.endo_simul) == (m.n_endo, rows) &&
     size(oo.exo_simul) == (rows, m.n_exo)) || perfect_foresight_setup!(ws)
    E = oo.endo_simul
    # every perfect-foresight option options_ holds (set by statements, the user or earlier calls)
    flat = _flat_options(ws.options_)
    kw = Dict{Symbol,Any}()
    for (name, key) in PF_SOLVER_KEYS
        haskey(flat, key) && (kw[Symbol(name)] = flat[key])
    end
    for name in ("endval_steady", "endval_steady_nocheck")       # options_.simul.*, set by the setup statement or a MATLAB line
        haskey(flat, "simul." * name) && (kw[Symbol(name)] = flat["simul." * name])
    end
    r = perfect_foresight(m; periods=T, exo=Matrix{Float64}(oo.exo_simul),
                          y_init=lag > 0 ? E[:, 1:lag] : nothing, y_term=lead > 0 ? E[:, lag+T+1:end] : nothing,
                          guess=E[:, lag+1:lag+T], raise_on_failure=raise_on_failure, _state=_pf_live(ws, m), kw...)
    _store_pf!(ws, r)
end
"Keyword names of perfect_foresight() (tolf, maxit, ...) as the options_ paths Dynare uses (dynatol.f, simul.maxit, ...)."
_pf_option_paths(options) = Dict(Symbol(get(PF_SOLVER_KEYS, String(k), get(PF_SETUP_KEYS, String(k), String(k)))) => v for (k, v) in options)

function _store_pf!(ws, r)
    oo = ws.oo_
    ws.state[:ran_pf] = true
    oo.endo_simul = Matrix{Float64}(r.endo_simul)
    oo.exo_simul = Matrix{Float64}(r.exo_simul)
    ds = MStruct()
    ds.status = r.status
    r.solver in ("stacked Newton", "LBJ") && (ds.iterations = Float64(r.iterations))        # sim1.m and sim1_lbj.m only; Dynare leaves the field out otherwise
    ds.error = r.max_residual
    ds.homotopy_completion_share = Float64(r.homotopy_completion_share)
    ds.homotopy_iterations = Float64(r.homotopy_iterations)
    _pf_store_sims!(ds, merge(Dict{String,Any}(k => v for (k, v) in r.info if k in ("sim1", "sim2")),
                             Dict{String,Any}("linearization" => r.homotopy_linearization, "marginal" => r.homotopy_marginal_linearization)))
    (bs = get(r.info, "block_status", nothing)) === nothing || (ds.block = bs)            # model(block): per_block_status
    oo.deterministic_simulation = ds
    # perfect_foresight_solver.m: the terminal steady state recomputed by the homotopy (endval_steady, ...) replaces
    # oo_.steady_state; with the linearization fallback it is the last column of the extrapolated paths
    r.status && get(r.info, "recompute", false) === true && (oo.steady_state = _col(r.steady_state))
    ws
end

"""
perfect_foresight_with_expectation_errors_setup: builds oo_.pfwee (information sets) and the initial guess
in oo_.endo_simul / oo_.exo_simul (src/pf_functions.jl); a failure is left to the solver command, which then
replays the declarations of the file.
"""
function _perfect_foresight_wee_setup!(ws::DynareWorkspace)
    m = _sync_model!(ws)
    delete!(ws.oo_, "pfwee")
    try
        _pfo_pfwee_setup!(m, ws.options_, ws.oo_, copy(m.params))
    catch e
        e isa Union{ModelError,PerfectForesightError,SteadyStateError,ArgumentError,Unsupported} || rethrow()
        delete!(ws.oo_, "pfwee")
    end
    ws
end

"perfect_foresight_with_expectation_errors_solver (from oo_.pfwee when the setup command stored it, else from the .mod file's declarations)."
function _perfect_foresight_wee!(ws::DynareWorkspace)
    if haskey(ws.oo_, "pfwee")
        m = _sync_model!(ws)
        _pfo_pfwee_solve!(m, ws.options_, ws.oo_, copy(m.params))
        return ws
    end
    r = let m = _sync_model!(ws); perfect_foresight(m; expectation_errors=true, _state=_pf_live(ws, m)); end
    _store_pf!(ws, r)
    ws.oo_.steady_state = _col(r.steady_state)
    r.initial_steady_state === nothing || (ws.oo_.initial_steady_state = _col(r.initial_steady_state))
    ws
end

"""
Dynare's `occbin_solver` at the current `M_.params` (shocks from the `shocks(surprise)` block), with the
options in `options_.occbin` (keywords use the .mod file's names: `occbin_solver!(simul_periods=50)`).
"""
function occbin_solver!(ws::DynareWorkspace; options...)
    _sync_model!(ws)
    _take_options!(ws, Dict(Symbol("occbin." * _occbin_path(String(k))) => v for (k, v) in options), "occbin_solver!")
    ob, r, sim, dobc = _occbin_simulation(ws.model, ws.options_)
    # occbin.solver: [oo_.dr, oo_.occbin.simul] = ...; oo_.dr is resol's first-order rule of the reference regime
    _store_dr!(ws.oo_, as_dr(ob.ref), ws.model.n_endo; sol=ob.ref)
    ws.oo_.dr.eigval = _eigcol(ob.ref.eigenvalues)
    occ = get(ws.oo_, "occbin", MStruct())
    occ.simul = sim
    if r === nothing                                         # it failed, under noprint
        delete!(ws.state, :occbin_result)
        ws.oo_.occbin = occ
        return ws
    end
    ws.state[:occbin_result] = r
    r.news === nothing ? (haskey(occ, "news") && delete!(occ, "news")) : (occ.news = _news_struct(r.news))         # not that of an earlier command
    # oo_.occbin.endo_piecewise, ... are not set here: Dynare sets them only when the file calls occbin.unpack_simulations
    isempty(dobc) || _obc_occbin_solver_extras!(occ, ob, r, dobc)
    ws.oo_.occbin = occ
    ws
end

"""
occbin.solver.m keeps the decision rules of its last call in a persistent variable and solves the model again only when `M_.params` changed
(`occbin-persistent-steady-state`): with another exogenous steady state, or another starting point that leads to another steady state, Dynare goes on
with the old steady state and rules.
"""
function _occbin_simulation_model(m::Model)
    ob = Occbin(m)
    x = exo_steady(m)
    old = get(m.cache, :occbin_solver_last, nothing)
    if old !== nothing && isequal(old.params, m.params) && (old.ob.ys != ob.ys || old.exo != x) &&
       dynare_bug("occbin-persistent-steady-state", _model_replicate_bugs(m))
        return old.ob
    end
    m.cache[:occbin_solver_last] = (params=copy(m.params), exo=x, ob=ob)
    ob
end

"""
occbin.solver.m at the parameters of `m` with the options and shocks of `options_.occbin.simul` in `O`: the model's
OccBin object, the result, Dynare's output struct (`oo_.occbin.simul`) and the options of DynareOBC's moments and IRFs.
"""
function _occbin_simulation(m::Model, O::MStruct)
    ob = _occbin_simulation_model(m)
    # Dynare 7.2 runs OccBin under options_.loglinear by combining the level model's derivatives at the logged steady
    # state with log-linearised rules: neither levels nor logs. JDyn's piecewise-linear solution is in levels, so the
    # combination is refused rather than silently answered in levels.
    _asbool(_getpath(O, "loglinear", false)) && throw(ModelError("occbin_solver with loglinear is not supported: Dynare 7.2 mixes the " *
        "level model with log-linearised rules here, and JDyn's piecewise-linear solution is in levels; drop the loglinear option"))
    occ_opts = _getpath(O, "occbin", MStruct())
    flat = occ_opts isa MStruct ? _flat_options(occ_opts) : Dict{String,Any}()
    kw = Dict{Symbol,Any}()
    for (key, (sym, T)) in _OCCBIN_MOD_OPTIONS
        haskey(flat, key) || continue
        v = flat[key]
        kw[sym] = T === Bool ? _asbool(v) : T === Int ? Int(round(_asnum(v))) : _asnum(v)
    end
    simopt = _getpath(O, "occbin.simul", MStruct())
    given(k) = (v = simopt isa MStruct && haskey(simopt, k) ? simopt[k] : nothing; v === nothing || (v isa Union{AbstractArray,Cell} && isempty(v)) ? nothing : v)
    # options_.occbin.simul.SHOCKS and exo_pos as occbin.setup or a MATLAB line left them; Dynare's defaults are zero shocks on every variable
    pos = given("exo_pos")
    kw[:exo_pos] = pos === nothing ? collect(1:m.n_exo) : Int[Int(x) for x in (pos isa Real ? [pos] : vec(pos))]
    SH = given("SHOCKS")
    shocks = SH === nothing ? zeros(1, length(kw[:exo_pos])) : SH isa Real ? fill(Float64(SH), 1, 1) : Matrix{Float64}(SH isa AbstractVector ? reshape(SH, :, 1) : SH)
    size(shocks, 2) == length(kw[:exo_pos]) ||
        throw(ModelError("occbin_solver: options_.occbin.simul.SHOCKS has $(size(shocks, 2)) columns for the $(length(kw[:exo_pos])) shock(s) of options_.occbin.simul.exo_pos"))
    v = given("endo_init"); v === nothing || (kw[:init] = Float64[Float64(x) for x in (v isa Real ? [v] : vec(v))])
    v = given("init_regime"); _is_regime_history(v) && (kw[:init_regime] = _regimes_from_struct(v))
    v = given("init_binding_indicator"); v === nothing || (kw[:init_binding_indicator] = (v isa Real ? fill(v, 1, 1) : reshape(collect(v), size(v, 1), :)) .!= 0)
    merge!(kw, _obc_flat_options(flat))              # obc_method, obc_horizon, obc_order, obc_cubature, ... (src/obc_filter.jl)
    dobc = _obc_dobc_options(flat)                   # DynareOBC's moments and IRFs (src/obc_irf.jl)
    if get(dobc, :obc_moments, false) && get(dobc, :obc_moments_periods, 0) == 0
        kw[:obc_moments] = true
        haskey(dobc, :obc_moments_drop) && (kw[:obc_moments_drop] = dobc[:obc_moments_drop])
    end
    for (k, v) in pairs(mod_options(ob))             # the options of JDyn's other methods from MATLAB lines (obc_*)
        any(p -> first(last(p)) == k, _OCCBIN_MOD_OPTIONS) || haskey(kw, k) || (kw[k] = v)
    end
    sim = MStruct()
    r = try
        simulate(ob, shocks; kw...)
    catch e
        # occbin.solver: print_info raises the error, or with options_.noprint the solver returns what it has and the code
        e isa OccbinError && !(e isa OccbinExplosionError) && _asbool(_getpath(O, "noprint", false)) || rethrow()
        @warn "occbin_solver: $(e.msg); with noprint the run goes on, as in Dynare (oo_.occbin.simul.error_flag = $(error_flag(e)))"
        sim.shocks_sequence, sim.exo_pos, sim.ys, sim.error_flag = shocks, _row(kw[:exo_pos]), _col(ob.ys), Float64(error_flag(e))
        return ob, nothing, sim, dobc
    end
    sim.piecewise = Matrix{Float64}(r.piecewise)
    _asbool(_getpath(O, "occbin.simul.piecewise_only", false)) || (sim.linear = Matrix{Float64}(r.linear))      # as solver.m
    sim.shocks_sequence = Matrix{Float64}(r.shocks)
    sim.exo_pos = _row(r.exo_pos)
    sim.regime_history = _regime_history_array(r.regime_history)
    sim.ys = _col(r.ys)
    sim.error_flag = 0.0
    ob, r, sim, dobc
end

"""
occbin.setup.m: the options it copies into `options_.occbin` (the simulation's, the filters' and the smoother's, and those of the particle filter and the importance sampling,
which Dynare forgets, `ppf-setup-not-copied`), and the
shocks of the `shocks(surprise)` blocks executed so far. Without such a block SHOCKS stays as it was; a block after the last occbin_setup has no effect.
"""
function _occbin_setup_statement!(ws, st)
    m = ws.model
    for (k, v) in get_or(st, "options", Dict{String,Any}())
        k = String(k)
        p = split(k, '.')
        lines = _field_at(m.matlab_options, ["occbin"; p[1:end-1]])
        line = lines isa MStruct && haskey(lines, p[end])         # a line `options_.occbin.<k> = ...;` before the statement, which replaces it
        if _occ_setup_copies(m, k)
            line && delete!(lines, String(p[end]))
            _setpath!(ws.options_, "occbin." * k, _option_value("occbin." * k, v))
        elseif startswith(k, "simul.") || _occ_setup_forgotten(k)
            warn_once(m, "occbin_setup: Dynare 7.2's occbin.setup does not copy the option $(replace(k, "." => "_"; count=1)): without effect (" *
                         (startswith(k, "simul.") ? "give it to occbin_solver)" : "write options_.occbin.$k = value;)"))
        end
    end
    if any(b -> get(b, "surprise", false) == true, get(m.options, "shock_paths", Any[]))
        sh, pos = surprise_shocks(m)
        _setpath!(ws.options_, "occbin.simul.SHOCKS", sh)
        _setpath!(ws.options_, "occbin.simul.exo_pos", _row(pos))
    end
    ws
end

"""
dynare_estimation_init.m with an OccBin filter or smoother: the content of the shocks(surprise) blocks so far is deleted, from M_ and from options_.occbin.simul, so that a later
occbin_solver runs without shocks until new ones are given.
"""
function _delete_surprise_shocks!(ws)
    m = ws.model
    isempty(m.occbin_constraints) && return nothing
    any(k -> _asbool(_getpath(ws.options_, "occbin.$k.status", true)), ("smoother", "likelihood")) || return nothing
    paths = get(m.options, "shock_paths", Any[])
    any(st -> get(st, "surprise", false) == true, paths) && !isempty(_shock_entries(m, "surprise_shocks")) || return nothing
    @info "OccBin smoother/filter: the shocks(surprise) blocks before this command are deleted, as in Dynare (a later occbin_solver needs new ones)"
    filter!(st -> get(st, "surprise", false) != true, paths)
    _setpath!(ws.options_, "occbin.simul.SHOCKS", zeros(1, m.n_exo))
    _setpath!(ws.options_, "occbin.simul.exo_pos", _row(1:m.n_exo))
    nothing
end

"`irfs = occbin.irf(M_, oo_, options_)`: the responses (options_.irf + 1 periods) as `<variable>_<shock>_<sign>` in `irfs.piecewise` and `irfs.linear`."
function _occbin_irf_struct(m::Model, O::MStruct, oo::MStruct)
    g(k, d) = (v = _getpath(O, "occbin.irf." * k, nothing); v === nothing || (v isa Union{AbstractArray,Cell} && isempty(v)) ? d : v)
    t0 = Int(Float64(only(g("t0", 0.0))))
    names(v) = v isa AbstractString ? [String(v)] : String[String(x) for x in (v isa Cell ? v.items : v)]
    flat = _flat_options(_getpath(O, "occbin", MStruct()))
    kw = Dict{Symbol,Any}()
    for (key, (sym, T)) in _OCCBIN_MOD_OPTIONS
        (haskey(flat, key) && !(sym in (:periods, :maxit, :check_ahead_periods))) || continue
        kw[sym] = T === Bool ? _asbool(flat[key]) : T === Int ? Int(round(_asnum(flat[key]))) : _asnum(flat[key])
    end
    if t0 != 0                                          # irf.m: in the smoothed state of period t0 with the smoothed shocks of t0 + 1
        occ = get(oo, "occbin", nothing)
        S = occ isa MStruct ? get(occ, "smoother", nothing) : nothing
        S isa MStruct && haskey(S, "alphahat") && haskey(S, "etahat") || throw(ModelError("occbin.irfs: smoother must be run before requesting GIRFs based on smoothed results"))
        alpha, eta = Matrix{Float64}(farr(S.alphahat)), Matrix{Float64}(farr(S.etahat))
        1 <= t0 < size(eta, 2) || throw(ModelError("options_.occbin.irf.t0 = $t0: the smoothed sample has $(size(eta, 2)) periods, t0 must be between 1 and $(size(eta, 2) - 1)"))
        kw[:init], kw[:first_shocks] = alpha[Int.(vec(farr(oo.dr.inv_order_var))), t0], eta[:, t0+1]
    end
    sz = g("shocksize", nothing); ir = g("init_regime", nothing)
    r = irf_occbin(Occbin(m); periods=Int(only(_getpath(O, "irf", 40.0))), shocksize=sz === nothing ? nothing : sz isa Real ? Float64(sz) : Float64.(vec(sz)),
                   exo_names=names(g("exo_names", m.exo_names)), shocksigns=names(g("shocksigns", ["pos", "neg"])),
                   check_ahead_periods=Int(only(g("check_ahead_periods", 30.0))), maxit=Int(only(g("maxit", 30.0))),
                   init_regime=_is_regime_history(ir) ? _regimes_from_struct(ir) : nothing, replicate_dynare_bugs=_asbool(_getpath(O, "replicate_dynare_bugs", false)), kw...)
    out = MStruct(); lin, pw = MStruct(), MStruct()
    out.linear = lin; out.piecewise = pw
    # irf.m stores a response only `if ismember('pos', shocksigns)`: without 'pos' in the list it returns nothing
    if !("pos" in r.signs)
        warn_once(m, "occbin.irf returns nothing when options_.occbin.irf.shocksigns lacks 'pos', as in Dynare 7.2 (+occbin/irf.m): " *
                     "the responses are computed but not stored; list both signs, {'pos','neg'}, to get the negative ones")
        return out
    end
    for sign in r.signs, shock in r.shocks, (j, v) in enumerate(m.endo_names)
        x = r.responses[(shock, sign)]
        pw[string(v, "_", shock, "_", sign)] = _col(x.piecewise[:, j]); lin[string(v, "_", shock, "_", sign)] = _col(x.linear[:, j])
    end
    out
end

"simul_periods -> simul.periods (the .mod file's option names to options_.occbin's paths)."
_occbin_path(k) = (mt = match(r"^(simul|smoother|likelihood|filter)_(.+)$", k); mt === nothing ? k : mt[1] * "." * mt[2])

# Dynare's commands act on the current workspace (the last one `@dynare` defined M_/oo_ for), as MATLAB's act on globals
const CURRENT = Ref{Union{Nothing,DynareWorkspace}}(nothing)
_current() = CURRENT[] === nothing ? throw(ArgumentError("no Dynare workspace yet: run dynare(\"model.mod\") or @dynare first")) : CURRENT[]
for f in (:stoch_simul!, :steady!, :check!, :perfect_foresight_setup!, :perfect_foresight_solver!, :occbin_solver!)
    @eval $f(; kw...) = $f(_current(); kw...)
end
stoch_simul!(var_list::AbstractVector; kw...) = stoch_simul!(_current(), var_list; kw...)
set_param_value!(name::AbstractString, v::Real) = set_param_value!(_current(), name, v)

"""
    dynare(modfile; output=nothing, shocks=Dict(), rng=nothing, seed=nothing, random=:julia, kw...) -> DynareWorkspace

Run a .mod file as `dynare modfile` does and return M_, options_ and oo_ as MATLAB-style structs:
`ws.oo_.endo_simul`, `ws.oo_.dr.ghx`, `ws.oo_.irfs.y_e`, `ws.M_.params`, ... (Julia reads them with
MATLAB's syntax). `@dynare "model.mod"` also defines `M_`, `options_` and `oo_` in the caller's module.

`random=:octave` gives Octave's random numbers bit for bit (the Mersenne twister and ziggurat of Octave 8.4): the workspace's
stream becomes an `OctaveRNG`, so the file's own `rand`/`randn`/`randi`/`randperm`/`rng`/`set_dynare_seed` calls and Dynare's
commands (simulated shocks, forecast draws, particle filters, MCMC) consume one stream in file order, as Dynare under Octave
does. The default `random=:julia` keeps the seeded Xoshiro stream (reproducible, not Octave's numbers).

Commands run where they stand in the file, with the calibration of that point, and MATLAB lines read and
write their results (`irf1 = oo_.irfs.y_e;`, `oo_.exo_simul(2, 1) = 0.1;`). Afterwards, re-run them on the
workspace without preprocessing: `M_.params[i] = x` or `set_param_value!(ws, "rho", x)`, then
`stoch_simul!(ws)`; edit `oo_.exo_simul`, then `perfect_foresight_solver!(ws)`.

`shocks` maps the position of a `stoch_simul` statement among the file's stoch_simul statements (1, 2, ...)
to a (periods x n_exo) shock matrix, to reproduce a given simulation (e.g. Dynare's `oo_.exo_simul`);
otherwise shocks are drawn from the workspace's random stream (`seed=n` seeds it as `set_dynare_seed(n)`, default
seed 0 like Dynare's 'default'; `set_dynare_seed(...)` lines of the file act as in Dynare; an explicit `rng` replaces
the stream). The draws are Julia's, reproducible run to run but not MATLAB's: see docs/RESULTS.md, "Random draws".

`palette` (the name of a list, colours or an n x 3 matrix) and `palette_pins` (`Dict("shock" => colour)`): the colours of the figures that tell shocks,
groups or variables apart, as `options_.palette` and `options_.palette_pins` in the file (docs/PALETTES.md).
"""
function dynare(modfile::AbstractString; output=nothing, shocks=Dict{Int,Any}(), rng=nothing, seed=nothing, particle_rng=nothing, mcmc_rng=nothing, _json_dir=nothing, plots::Bool=false, display::Union{Symbol,Bool}=:auto, plots_backend::Symbol=:auto, random::Symbol=:julia, graphics::Union{Nothing,Symbol}=nothing, kw...)
    ws = _dynare(modfile, output, shocks, rng, seed, particle_rng, mcmc_rng, _json_dir, plots, display, plots_backend, random, graphics, kw)
    _json_dir === nothing && _after_dynare!()
    ws
end

# The body of dynare() is not specialised on the types of the keyword values (`_json_dir::String` in the precompile workload,
# `Nothing` in a user's call, ...): the image then holds the one compiled method both calls use.
function _dynare(modfile::AbstractString, @nospecialize(output), @nospecialize(shocks), @nospecialize(rng), @nospecialize(seed),
                 @nospecialize(particle_rng), @nospecialize(mcmc_rng), @nospecialize(_json_dir), plots::Bool, display::Union{Symbol,Bool}, plots_backend::Symbol,
                 random::Symbol, graphics::Union{Nothing,Symbol}, @nospecialize(kw))
    random in (:julia, :octave) || throw(ArgumentError("random must be :julia (default) or :octave"))
    reset_dynare_bug_warnings!()                           # one warning per believed Dynare bug and run (src/dynare_bugs.jl)
    # dynare(file; replicate_dynare_bugs=true) = options_.replicate_dynare_bugs = true before the file runs (Dynare's defects reproduced)
    rdb = get(kw, :replicate_dynare_bugs, nothing)
    # the colours of the run's figures (docs/PALETTES.md): palette = options_.palette, palette_pins = options_.palette_pins
    palette, pins = get(kw, :palette, nothing), get(kw, :palette_pins, nothing)
    palette === nothing || palette isa AbstractString || (palette = _rgb_matrix(Palettes._as_list(palette)))
    own = (:replicate_dynare_bugs, :palette, :palette_pins)
    any(k -> haskey(kw, k), own) && (kw = [p for p in pairs(kw) if !(first(p) in own)])
    dispres = _resolve_display(display)                    # :auto -> shown only in an interactive session
    if output === nothing
        # derivatives up to order 2, or up to the highest order a statement of the file asks for: the preprocessor sees to that itself. A MATLAB line that
        # sets the order is not a statement. (Asking for more than Dynare's own run has changes the temporary terms, and with them the last digits.)
        output = occursin(r"options_(mom_|ident)?\.order\s*=\s*3", read(modfile, String)) ? "third" : "second"
    end
    wsref = Ref{Any}(nothing)
    nss = Ref(0)
    factory = function (m)
        m.cache[:dynare_driver] = true                               # steady states: Dynare's dynare_solve as it is (src/steady.jl)
        random === :octave && use_octave_random!(m)                  # one Octave stream for simulations and the file's rand/randn (src/matlab/rng.jl)
        set_dynare_seed!(m, seed === nothing ? "default" : seed)     # Dynare seeds its stream with 'default' at start-up
        particle_rng === nothing || set_rng_kind!(m, particle_rng)   # :octave = Octave's numbers in the particle filters (src/octave_rng.jl)
        mcmc_rng === nothing || set_mcmc_rng!(m, mcmc_rng)           # :octave = Dynare's random numbers in the MCMC samplers (src/mcmc_driver.jl)
        ws = DynareWorkspace(m, build_M(m), build_options(m), MStruct(), Dict{String,Any}())
        ws.oo_.exo_det_steady_state = n_exo_det(m) > 0 ? _col(exo_det_steady(m)) : zeros(0, 0)
        ws.oo_.dynare_version = "7.2"
        ws.oo_.steady_state = zeros(m.n_endo, 1)           # the driver's `oo_.steady_state = zeros(endo_nbr, 1)`; initval and steady fill it
        ws.oo_.exo_steady_state = zeros(m.n_exo, 1)
        rdb === true && _setpath!(ws.options_, "replicate_dynare_bugs", true)
        rdb === true && (m.matlab_options["replicate_dynare_bugs"] = true)      # the steady-state and Ramsey solvers read it from the model
        for o in (ws.options_, m.matlab_options)
            palette === nothing || _setpath!(o, "palette", palette isa AbstractString ? String(palette) : copy(palette))
            pins === nothing || foreach(((k, v),) -> _setpath!(o, "palette_pins.$k", _rgb_matrix([Palettes.to_rgb(v)])), pairs(pins))
        end
        ws.state[:matlab_options] = Dict{String,Any}()
        ws.state[:modfile] = abspath(modfile)
        _install_estimation_globals!(ws)
        m.session.host.M.results = ws.M_
        m.session.host.options.results = ws.options_
        m.session.host.options.base = model_default_options(m)
        m.session.host.oo.results = ws.oo_          # MATLAB lines of the file see (and write) this oo_
        _pf_register_host!(ws)                      # perfect_foresight_solver(M_, options_, oo_) & co. (src/pf_functions.jl)
        ws.state[:plots] = plots; ws.state[:plots_backend] = plots_backend
        ws.state[:display] = dispres
        wsref[] = ws
        st -> begin
            _check_estim_params_global!(ws)
            delete!(ws.state, :options_at_call)
            r = _run_in_place!(ws, st, nss, shocks, rng)
            _leave_options!(ws, st)
            r
        end
    end
    allow0 = ALLOW_RANDOM[]; ALLOW_RANDOM[] = true         # as in MATLAB, the file's rand/randn calls draw numbers
    gmode0 = GFX_MODE[]
    graphics === nothing && (graphics = display === :auto ? nothing : dispres ? :display : :files)    # display=true/false drives the MATLAB-code figures too
    graphics === nothing || (graphics in (:auto, :display, :files, :off) ? (GFX_MODE[] = graphics) : throw(ArgumentError("graphics must be :auto, :display, :files or :off")))
    m = try
        mm = _json_dir === nothing ? load(modfile; output=output, on_command=factory, kw...) : Model(_json_dir; on_command=factory, kw...)
        _GFX_INTERP[] === nothing && _present!()           # figures the file's MATLAB lines drew (a driver script does this at its end)
        mm
    finally
        ALLOW_RANDOM[] = allow0
        GFX_MODE[] = gmode0
    end
    ws = wsref[]
    m.session.host.M.results = nothing
    m.session.host.oo.results = nothing             # the struct now belongs to the workspace alone
    _apply_matlab_options!(ws)                      # (the lines after the last command: they need the options as the command left them)
    m.session.host.options.results = nothing
    # M_ as the driver leaves it at the end of the file (declarations, final calibration); histval kept
    h = ws.M_.endo_histval
    h_x = get(ws.M_, "exo_histval", nothing)
    osr_s = get(ws.M_, "osr", nothing)                         # M_.osr (param_names, param_indices) as the osr statement left it: a driver script reads it
    kept = [k => ws.M_[k] for k in keys(ws.M_) if startswith(k, "matched_") || k == "csn"]
    fresh = build_M(m)
    empty!(ws.M_._keys); empty!(ws.M_._vals)
    for k in keys(fresh)
        ws.M_[k] = fresh[k]
    end
    ws.M_.endo_histval = h
    h_x === nothing || (ws.M_.exo_histval = h_x)
    foreach(((k, v),) -> ws.M_[k] = v, kept)
    osr_s === nothing || haskey(ws.M_, "osr") || (ws.M_.osr = osr_s)
    _mark_synced!(ws)
    # Dynare writes <fname>/Output/<fname>_results.mat; not while precompiling (the fixture lives in the package source)
    _json_dir === nothing && (try; save_results_mat(dirname(abspath(modfile)), splitext(basename(modfile))[1], ws.M_, ws.oo_, ws.options_); catch e; @debug "results.mat not written" e; end)
    haskey(ws.oo_, "steady_state") || (ws.oo_.steady_state = _col(Float64[get(m.oo, v, 0.0) for v in m.endo_names]))
    haskey(ws.oo_, "exo_steady_state") || (ws.oo_.exo_steady_state = _col(exo_steady(m)))
    for (k, v) in m.session.sc.vars
        v isa Tainted || v isa HostStruct || (ws.vars[k] = v)
    end
    ws
end

"Statements before which Dynare 7.2's driver sets `var_list_` (ComputingTasks.cc: symbol_list.writeOutput(\"var_list_\"))."
const _VAR_LIST_STATEMENTS = Set(["stoch_simul", "forecast", "ramsey_policy", "discretionary_policy", "occbin_graph", "estimation", "rplot", "osr",
    "dynasave", "dynatype", "ms_irf", "shock_decomposition", "realtime_shock_decomposition", "plot_shock_decomposition",
    "initial_condition_decomposition", "squeeze_shock_decomposition", "plot_conditional_forecast", "calib_smoother",
    "heterogeneity_simulate"])

const _QUIET_KINDS = Set(["occbin_setup", "occbin_graph", "rplot",
    "write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model",
    "write_latex_steady_state_model", "collect_latex_files", "write_latex_definitions", "resid"])

"""
endval (also endval(learnt_in=1), which the preprocessor turns into a plain block) as the driver runs it: the initial steady state is stored if there is none, then
oo_.exo_steady_state and oo_.steady_state (auxiliary variables included) take the values of the block.
"""
function _endval_learnt_in!(ws, st)
    m = ws.model
    oo = ws.oo_
    haskey(oo, "steady_state") || (oo.steady_state = _col(Float64[get(m.oo, v, 0.0) for v in m.endo_names]))
    haskey(oo, "exo_steady_state") || (oo.exo_steady_state = _col(exo_steady(m)))
    if !_pfo_has(oo, "initial_steady_state")
        oo.initial_steady_state = copy(oo.steady_state)
        oo.initial_exo_steady_state = copy(oo.exo_steady_state)
    end
    ss, xss = _pfo_vec(oo, "steady_state"), something(_pfo_vec(oo, "exo_steady_state"), Float64[])
    for d in get_or(st, "vals", [])
        name = d["name"]
        get(d, "type", "level") == "level" || throw(ModelError("endval(learnt_in=1) with add or multiply is not supported"))
        v = haskey(m.endval, name) ? Float64(m.endval[name]) : Float64(_eval_with_vars(m, d["value"]))    # as _pf_replay reads the block
        haskey(m.ie, name) ? (ss[m.ie[name]] = v) : haskey(m.ix, name) ? (xss[m.ix[name]] = v) : nothing
    end
    oo.steady_state = _col(fill_auxiliary(m, ss, xss, m.params))
    oo.exo_steady_state = _col(xss)
    nothing
end

"A Dynare statement of the file, where it stands: options into options_, then the command."
const _LINEAR_AFTER_OCCBIN = ("shock_decomposition", "realtime_shock_decomposition", "initial_condition_decomposition", "forecast", "conditional_forecast")
"After an OccBin smoother or estimation these commands use the model without its constraints, as in Dynare: said once for each command."
function _say_linear(ws, kind)
    kind in _LINEAR_AFTER_OCCBIN && !isempty(ws.model.occbin_constraints) || return
    _getpath(ws.oo_, "occbin.smoother", nothing) !== nothing || get(ws.state, :est_last, nothing) !== nothing || return
    _first_time("linear-after-occbin $kind") && @info "$kind works with the linear model, without the occasionally binding constraints, as in Dynare" *
        (kind == "shock_decomposition" ? "; `oo_ = occbin.shock_decomposition(oo_, M_, options_)` takes them into account." : kind == "forecast" ? "; `occbin.forecast` takes them into account." : ".")
    nothing
end
function _run_in_place!(ws, st, nss, shocks, rng)
    # options_.aim_solver persists from an earlier statement: the statements that solve through resol/dynare_resolve (stochastic_solvers.m,
    # task 0) solve with the AIM port, as Dynare does (identification and stoch_simul read it themselves)
    kind0 = st["statementName"]
    on(k) = (v = _getpath(ws.options_, k, nothing); v === true || (v isa Real && v != 0))
    if kind0 in _REDUCTION_STATEMENTS && (on("dr_cycle_reduction") || on("dr_logarithmic_reduction")) && !on("aim_solver")
        return with_reduction(() -> _run_in_place_!(ws, st, nss, shocks, rng), Dict{String,Any}(_flat_options(ws.options_)))
    end
    if kind0 in (_QZ_ONLY_STATEMENTS..., _REDUCTION_STATEMENTS...) && kind0 != "identification"
        v = _getpath(ws.options_, "aim_solver", nothing)
        (v === true || (v isa Real && v != 0)) && return with_aim_solver(() -> _run_in_place_!(ws, st, nss, shocks, rng), true)
    end
    _run_in_place_!(ws, st, nss, shocks, rng)
end
function _run_in_place_!(ws, st, nss, shocks, rng)
    m = ws.model
    kind = st["statementName"]
    msg = option_policy_message(kind, get_or(st, "options", nothing))          # src/option_policy.jl: honoured or refused, never ignored
    msg === nothing || throw(ModelError("$kind: $msg"))
    warn_no_effect(m, kind, get_or(st, "options", nothing))
    msg = persisted_reduction_refusal(kind, k -> (v = _getpath(ws.options_, k, nothing); v isa AbstractMatrix && isempty(v) ? nothing : v))
    msg === nothing || throw(ModelError("$kind: $msg"))
    _say_linear(ws, kind)
    if kind == "homotopy"                                # the block has just written its values: they win over a line that stands above it
        kept = (m.homotopy, get(m.options, "homotopy_from_initval_to_endval", false))
        _apply_matlab_options!(ws)
        m.homotopy, m.options["homotopy_from_initval_to_endval"] = kept
    else
        _apply_matlab_options!(ws)
    end
    # the restrictions of irf_calibration and moment_calibration, or those a line wrote into options_.endogenous_prior_restrictions
    kind == "estimation" && Base.invokelatest(_sync_restrictions!, ws)
    if kind == "set_time"
        d = _date_of(string(get(st, "period", "")))
        d === nothing || (ws.options_.initial_period = MDates(d[1], Float64[d[2]]))
        return
    elseif kind == "dsample"                             # dsample.m writes options_.smpl (read by rplot)
        T = _optf(ws, "periods", 0)
        v = [Float64(_num(st[k])) for k in ("value1", "value2") if get(st, k, nothing) !== nothing]
        any(>(T), v) && throw(ModelError(length(v) == 1 ? "DSAMPLE: argument greater than number of periods" : "DSAMPLE: one of the arguments is greater than number of periods"))
        ws.options_.smpl = reshape(length(v) == 2 ? v : [1.0, isempty(v) ? T : v[1]], 2, 1)
        return
    elseif kind == "estimation_data"                     # the `data` command: read by the next estimation (results_estimation.jl)
        o = get_or(st, "options", nothing)
        # the driver writes options_.dataset.<option> for the options given: those of an earlier `data` command stay
        old = get(ws.state, :dataset, nothing)
        ws.state[:dataset] = merge(old === nothing ? Dict{String,Any}() : old, o isa AbstractDict ? Dict{String,Any}(String(k) => v for (k, v) in o) : Dict{String,Any}())
        return
    end
    if kind in ("initval_file", "histval_file")
        _model_to_M!(ws)
        Base.invokelatest(_hv_file_statement!, ws, kind, st)
        return
    end
    if kind == "prior_posterior_function"               # prior_function(...) / posterior_function(...): src/estimation_internals.jl
        Base.invokelatest(_prior_posterior_function!, ws, st)
        return
    end
    if kind in _MS_STATEMENTS                            # Markov-switching SBVARs (src/ms_sbvar_statements.jl)
        _model_to_M!(ws)
        Base.invokelatest(_ms_statement!, ws, kind, st, rng)
        return
    end
    kind in ("plot_shock_decomposition", "initial_condition_decomposition") && _reset_decomposition_options!(ws, kind)
    _apply_statement_options!(ws, st)
    kind in _LOCAL_OPTION_KINDS && (ws.state[:options_at_call] = _content(deepcopy(ws.options_)))
    if kind == "occbin_constraints"                   # the driver: oo_.dr = set_state_space(oo_.dr, M_)
        _set_state_space!(ws)
    end
    kind == "occbin_setup" && _occbin_setup_statement!(ws, st)
    kind in ("perfect_foresight_setup", "perfect_foresight_with_expectation_errors_setup") && _publish_simul_options!(ws)
    if kind in _VAR_LIST_STATEMENTS            # the driver's `var_list_ = {'a';'y'};` (a cell column; {} without a list) before the call
        vl = String.(get_or(st, "symbol_list", String[]))
        m.session.sc.vars["var_list_"] = isempty(vl) ? Cell(Any[], (0, 0)) : Cell(Any[v for v in vl], (length(vl), 1))
    end
    if kind == "endval"                                # (learnt_in=p > 1 is news for the expectation-errors commands, M_.learnt_endval: oo_ is not touched)
        # a date for learnt_in, even the first period's, is news (M_.learnt_endval): the preprocessor only turns the integer 1 into a plain block
        haskey(st, "learnt_in") && (_pf_date_literal(st["learnt_in"]) !== nothing || _pf_period(st["learnt_in"], "learnt_in") != 1) || _endval_learnt_in!(ws, st)
        return
    end
    if kind in ("initval", "endval")                   # these blocks also write oo_.steady_state
        ss0 = Float64[get(m.oo, v, 0.0) for v in m.endo_names]
        # the preprocessor's writeAuxVarInitval: initval/endval also set the auxiliary variables (leads, lags, log) from the originals
        ssf = try fill_auxiliary(m, ss0, exo_steady(m), m.params) catch; ss0 end
        ws.oo_.steady_state = _col(all(isfinite, ssf) ? ssf : ss0)
        ws.oo_.exo_steady_state = _col(exo_steady(m))
        n_exo_det(m) > 0 && (ws.oo_.exo_det_steady_state = _col(exo_det_steady(m)))
        return
    elseif kind == "histval"
        _histval!(ws)
        return
    end
    kind == "conditional_forecast_paths" && return Base.invokelatest(_cf_paths_statement!, ws, st)
    if kind == "ramsey_model"
        Base.invokelatest(_ramsey_model_statement!, ws, st)           # src/results_policy.jl
        return
    end
    kind in ("matched_moments", "matched_irfs", "matched_irfs_weights") && return Base.invokelatest(_mom_block!, ws, kind, st)       # src/mom_run.jl
    if kind == "optim_weights"                      # in force from here to the next block (read by osr!)
        ws.state[:osr_weights] = st
        return
    end
    if kind in _PLOT_STATEMENT_KINDS && _figs_on(ws)       # decompositions and occbin_graph: only run for their figures (src/plots_hooks.jl)
        Base.invokelatest(_plot_statement!, ws, kind, st)
        kind in _P2_KINDS && Base.invokelatest(_p2_statement!, ws, kind, st)       # what the command leaves in oo_, as without figures
        return
    end
    if kind in ("shock_decomposition", "initial_condition_decomposition", "plot_shock_decomposition", "realtime_shock_decomposition", "squeeze_shock_decomposition")
        _model_to_M!(ws)
        Base.invokelatest(_p2_statement!, ws, kind, st)
        kind in ("realtime_shock_decomposition", "squeeze_shock_decomposition") || Base.invokelatest(_decomposition_output!, ws, kind, st)        # src/shockdec_plot.jl
        return
    end
    kind in COMPUTE_KINDS || return
    _model_to_M!(ws)
    if kind == "steady"
        p0, x0 = copy(m.params), exo_steady(m)
        _steady!(ws, haskey(get_or(st, "options", Dict{String,Any}()), "homotopy_mode"))
        # what this statement computed, for the replays of the file's declarations (src/perfect_foresight.jl `_pf_replay`): Dynare
        # runs `steady` once; solving it again would draw dynare_solve's random initial guesses again from the run's stream
        get!(() -> IdDict{Any,Any}(), m.cache, :steady_memo)[st] = (p0, x0, Float64.(vec(ws.oo_.steady_state)), copy(m.params), exo_steady(m))
    elseif kind == "check"
        check!(ws)
    elseif kind == "model_diagnostics"
        Base.invokelatest(model_diagnostics!, ws)                          # src/model_diagnostics.jl
    elseif kind == "stoch_simul"
        nss[] += 1
        stoch_simul!(ws, String.(get_or(st, "symbol_list", String[])); shocks=get(shocks, nss[], nothing), rng=rng)
    elseif kind == "perfect_foresight_setup"
        Base.invokelatest(perfect_foresight_setup!, ws)
    elseif kind == "perfect_foresight_solver"
        Base.invokelatest(perfect_foresight_solver!, ws; raise_on_failure=false)      # Dynare stores the status and goes on
        ws.oo_.deterministic_simulation.status == true ||
            @warn "perfect_foresight_solver: the simulation failed (oo_.deterministic_simulation.status = false)"
        _simulated_series!(ws)
    elseif kind == "perfect_foresight_with_expectation_errors_setup"
        Base.invokelatest(_perfect_foresight_wee_setup!, ws)
    elseif kind == "perfect_foresight_with_expectation_errors_solver"
        Base.invokelatest(_perfect_foresight_wee!, ws)
        _simulated_series!(ws)                    # [oo_, Simulated_time_series] = perfect_foresight_with_expectation_errors_solver(...)
    elseif kind == "ramsey_policy"
        Base.invokelatest(ramsey_policy!, ws, String.(get_or(st, "symbol_list", String[])); rng=rng)
    elseif kind == "discretionary_policy"
        Base.invokelatest(discretionary_policy!, ws, String.(get_or(st, "symbol_list", String[])); rng=rng)
    elseif kind == "evaluate_planner_objective"
        Base.invokelatest(evaluate_planner_objective!, ws)
    elseif kind == "osr"
        Base.invokelatest(osr!, ws, String.(get_or(st, "symbol_list", String[])); rng=rng)
    elseif kind == "extended_path"
        Base.invokelatest(_extended_path_statement!, ws, st)               # src/extended_path.jl
    elseif kind == "occbin_solver"
        Base.invokelatest(occbin_solver!, ws)
    elseif kind == "occbin_write_regimes_xls"
        Base.invokelatest(occbin_write_regimes!, ws)                       # src/occbin_estimation.jl
    elseif kind == "estimation"
        Base.invokelatest(_estimation!, ws, st, String.(get_or(st, "symbol_list", String[])), nothing, 0, (;))
        _known_estimates!(m)
    elseif kind == "calib_smoother"
        _delete_surprise_shocks!(ws)                                       # (the decompositions, which run the smoother too, keep them: they hand back oo_ only)
        Base.invokelatest(_calib_smoother!, ws, st, String.(get_or(st, "symbol_list", String[])), (;))
    elseif kind in ("forecast", "conditional_forecast", "plot_conditional_forecast")
        Base.invokelatest(_forecast_statement!, ws, kind, st, rng)          # src/forecast.jl
    elseif kind in ("bvar_density", "bvar_forecast", "bvar_irf")
        Base.invokelatest(_bvar_statement!, ws, kind, st, rng)          # src/bvar.jl
    elseif kind in ("heterogeneity_load_steady_state", "heterogeneity_compute_steady_state", "heterogeneity_solve", "heterogeneity_simulate")
        Base.invokelatest(_het_statement!, ws, kind, String.(get_or(st, "symbol_list", String[])))      # src/heterogeneity_host.jl
    elseif kind == "identification"
        Base.invokelatest(_identification_statement!, ws, st, rng)          # src/identification.jl
    elseif kind in ("irf_calibration", "moment_calibration")
        Base.invokelatest(_declare_calibration!, ws, st)                    # src/gsa_restrictions.jl
    elseif kind in ("sensitivity", "dynare_sensitivity")
        Base.invokelatest(_sensitivity_statement!, ws, st, rng)             # src/gsa_run.jl
    elseif kind == "model_comparison"
        Base.invokelatest(_model_comparison_statement!, ws, st)             # src/model_comparison.jl
    elseif kind == "method_of_moments"
        Base.invokelatest(_mom_statement!, ws, st, rng)                    # src/mom_run.jl
        _known_estimates!(m)
    elseif kind in _P2_KINDS
        Base.invokelatest(_p2_statement!, ws, kind, st)                    # src/results_parity2.jl
    elseif !(kind in _QUIET_KINDS)
        warn_once(m, "dynare(): '$kind' does not fill oo_ yet")
    end
    _figs_on(ws) && Base.invokelatest(_statement_figures!, ws, kind, st)      # src/plots_hooks.jl
    nothing
end

"The run has put the estimates into M_.params and M_.Sigma_e (the live host shares the model's arrays): the MATLAB lines may read them."
function _known_estimates!(m::Model)
    sess = m.session
    sess === nothing && return nothing
    for n in sess.est_params
        haskey(m.ip, n) && delete!(sess.host.tainted, m.ip[n])
    end
    sess.host.sigma_tainted = false
    nothing
end

"""
After a perfect-foresight setup statement: options_.simul as the .mod file's MATLAB lines see it, with the first/last simulation period
as dates objects (`options_.simul.first_simulation_period = dates();` in a verbatim block needs a struct to write into; the other fields
of options_.simul that JDyn knows keep Dynare's defaults).
"""
function _publish_simul_options!(ws)
    sess = ws.model.session
    sess === nothing && return ws
    sim = get(ws.options_, "simul", nothing)
    sim isa MStruct || return ws
    for k in ("first_simulation_period", "last_simulation_period")
        v = get(sim, k, nothing)
        lit = v isa AbstractString ? _pf_date_literal(v) : nothing
        lit === nothing || (sim[k] = MDates(lit[1], Float64[lit[2]]))
    end
    for (k, d) in (("first_simulation_period", MDates()), ("last_simulation_period", MDates()), ("endval_steady", false),
                   ("endval_steady_nocheck", false), ("maxit", 50.0), ("robust_lin_solve", false), ("allow_nonfinite_values", false),
                   ("homotopy_max_completion_share", 1.0), ("homotopy_min_step_size", 1e-3), ("homotopy_step_size_increase_success_count", 3.0),
                   ("homotopy_initial_step_size", 1.0), ("homotopy_linearization_fallback", false), ("homotopy_marginal_linearization_fallback", 0.0),
                   ("check_jacobian_singularity", false))
        haskey(sim, k) || (sim[k] = d)
    end
    host = sess.host.options
    host.store["simul"] = deepcopy(sim)
    delete!(host.unknown, "simul")
    ws
end

"""
initval_file: `[oo_.initval_series, options_.periods] = histvalf_initvalf('INITVALF', M_, options_initvalf)`; histval_file:
`[M_.endo_histval, M_.exo_histval, M_.exo_det_histval] = histvalf(M_, options_histvalf)`.
"""
function _hv_file_statement!(ws, kind, st)
    m = ws.model
    if kind == "initval_file"
        r = _pf_initval_series(m, "INITVALF", get_or(st, "options", Dict{String,Any}()), st)
        ws.oo_.initval_series = r.ds
        ws.options_.periods = Float64(r.p)
        ws.options_.initval_file = true
    else
        r = _pf_histval_file(m, st)
        ws.M_.endo_histval = copy(r.endo)
        ws.M_.exo_histval = copy(r.exo)
        ws.options_.histval_file = true
    end
    nothing
end

"""
What Dynare's commands leave in options_ besides the options they are given, for the MATLAB lines that read it afterwards (`leave_option!`):
dynare_estimation_init.m and dynare_estimation_1.m set several fields for good, while stoch_simul.m and shock_decomposition.m work on a copy
whose changes JDyn keeps in the workspace.
"""
function _leave_options!(ws, st)
    kind = get(st, "statementName", "")
    H = ws.model.session.host.options
    given = get_or(st, "options", Dict{String,Any}())
    lv(k, v) = leave_option!(H, k, v)
    if haskey(ws.state, :options_at_call)                   # the command worked on a copy: options_ is what the driver handed it
        keep = [k => ws.options_[k] for k in ("logged_steady_state", "k_order_solver", "partial_information") if haskey(ws.options_, k)]      # kept, or put back to 0, by stoch_simul.m; written by the driver for order >= 3
        held = Set(k for k in keys(H.left) if _left_holds(H, k))
        _set_content!(ws.options_, pop!(ws.state, :options_at_call))
        foreach(((k, v),) -> ws.options_[k] = v, keep)
        for k in collect(keys(H.left)); k in held && leave_option!(H, k, H.left[k][2]); end
    end
    kind == "osr" && _live_option(H, "qz_criterium") isa AbstractArray && lv("qz_criterium", 1 + 1e-6)
    kind == "osr" && any(k -> occursin("optim_opt", String(k)) || occursin("maxit", String(k)), keys(given)) && lv("optim_opt", missing)
    if kind == "dsample"
        a, b = get(st, "value1", nothing), get(st, "value2", nothing)
        lv("smpl", a isa Real && b isa Real ? [Float64(a); Float64(b);;] : missing)
    end
    if kind in ("estimation", "calib_smoother")
        delete!(H.left, "order"); delete!(H.left, "smoother")
        d = _live_option(H, "diffuse_filter"); ka = _live_option(H, "kalman_algo")
        (d == 1 || ka == 3 || ka == 4) && lv("lik_init", 3.0)
        if kind == "calib_smoother"                             # evaluate_smoother takes these as arguments
            haskey(given, "parameter_set") && lv("parameter_set", zeros(0, 0))
            haskey(ws.options_, "varlist") && lv("varlist", zeros(0, 0))
        end
    end
    if kind == "estimation" && haskey(ws.state, :est_last)
        el = ws.state[:est_last]
        _leave_estimation_options!(ws, el.est)
        if haskey(el.est.options, "nl")                      # a later line reads all of options_.particle and options_.threads
            lv("particle", _particle_struct(el.est.options["nl"].po)); lv("threads", _threads_struct())
        end
        mc = ws.state[:est_last].mc
        mc === nothing || _live_option(H, "sub_draws") isa Real || lv("sub_draws", Float64(number_of_subdraws(mc, ws.state[:est_last].est)))
    end
    nothing
end
"Commands whose Dynare functions change a copy of options_ only (stoch_simul.m puts the old options_ back at its end)."
const _LOCAL_OPTION_KINDS = Set(["stoch_simul", "shock_decomposition", "realtime_shock_decomposition", "initial_condition_decomposition"])
"dynare_estimation_init.m's assignments to options_."
function _leave_estimation_options!(ws, est; init::Bool=false)
    H = ws.model.session.host.options
    lv(k, v) = leave_option!(H, k, v)
    np = length(est.x0)
    lv("number_of_observed_variables", Float64(length(est.varobs)))
    all(iszero, est.prior.shape) && lv("mh_replic", 0.0)
    if !init && sampling_method(est) in SMC_METHODS         # dynare_estimation_1.m (issmc), check_posterior_sampler_options.m
        lv("mode_compute", 0.0); lv("mh_replic", 0.0); lv("mh_recover", false); lv("load_mh_file", false); lv("load_results_after_load_mh", false)
        sampling_method(est) == DIME ? lv("prior_trunc", 0.0) : (lv("cova_compute", 0.0); lv("mh_posterior_mode_estimation", false))
    end
    if init                                                 # dynare_estimation_1.m puts NaN back at its end
        fo = _live_option(H, "first_obs"); fo isa Real && isnan(fo) && lv("first_obs", 1.0)
    end
    no = _live_option(H, "nobs"); no isa Real && lv("nobs", Float64(est.nobs))
    _live_option(H, "mh_jscale") isa AbstractArray && lv("mh_jscale", 2.38 / sqrt(np))
    fsa = _fsa(ws)
    lv("nk", isempty(fsa) ? (_optb(ws, "filtered_vars", false) ? 1.0 : zeros(0, 0)) : Float64(maximum(fsa)))
    lv("posterior_sampler_options", _overlay(_live_option(H, "posterior_sampler_options"), MStruct(["dime" => MStruct(["nchain" => 5.0 * np])])))
    nothing
end

"options_ fields the MATLAB lines of the file assigned since the last statement."
function _apply_matlab_options!(ws)
    mo = ws.model.matlab_options
    seen = ws.state[:matlab_options]
    H = ws.model.session === nothing ? nothing : ws.model.session.host.options
    if H !== nothing
        written = Set{String}()
        for (path, v) in H.pending
            _apply_line!(ws, H, path, v)
            push!(written, path[1])
        end
        empty!(H.pending)
        for k in written; haskey(mo, k) ? (seen[k] = deepcopy(mo[k])) : delete!(seen, k); end
    end
    # what else has come into the model's list (its own settings, `set_dynare_seed!`)
    for k in keys(mo)
        v, old = mo[k], get(seen, k, nothing)
        old !== nothing && _same_value(old, v) && continue
        seen[k] = deepcopy(v)
        cur = get(ws.options_, k, nothing)
        if v isa MStruct && old isa MStruct && cur isa MStruct
            _each_change((q, w) -> w === _GONE || _set_path!(cur, q, w), v, old)              # a command may have changed the other fields
        elseif v isa MStruct && cur isa MStruct
            _merge_struct!(cur, v)
        else
            ws.options_[k] = deepcopy(v)
        end
    end
    H === nothing || empty!(H.assigned)
    nothing
end
"One assignment of a MATLAB line (`_write_option!`), in the order of the file: honoured or refused, never ignored (src/option_fields.jl), then written into options_."
function _apply_line!(ws, H, path::Vector{String}, v)
    m, k = ws.model, path[1]
    whole = v                                                            # options_.<k> with this assignment alone
    for p in reverse(path[2:end]); whole = v === _GONE ? _GONE : MStruct([p => whole]); end
    if v !== _GONE
        driver = get(m.cache, :dynare_driver, false) === true
        k == "DynareRandomStreams" && driver && _note_written_seed!(m, whole)
        k in ("homotopy_values", "homotopy_from_initval_to_endval") && _line_homotopy!(m, k, whole)
        driver && check_option_fields(m, k, whole, ws.options_, H.base)
        k == "dataset" && _dataset_line!(ws, whole)
    elseif k == "dataset" && length(path) == 2 && get(ws.state, :dataset, nothing) !== nothing
        delete!(ws.state[:dataset], path[2])
    end
    held = _left_holds(H, k)
    _set_path!(ws.options_, path, v)
    _after_write!(H, path, v, held)
    nothing
end
function _merge_struct!(dst::MStruct, src::MStruct)
    for k in keys(src)
        v = src[k]
        v isa MStruct && get(dst, k, nothing) isa MStruct ? _merge_struct!(dst[k], v) : (dst[k] = deepcopy(v))
    end
end

"""
Dynare's `Simulated_time_series` (construct_simulation_dseries.m): a dseries of the original endogenous variables and the
exogenous ones over the simulation, which starts `maximum_lag` periods before first_simulation_period (default 1Y).
"""
function _simulated_dseries(ws, oo=ws.oo_)
    m = ws.model
    dc = _pf_date_context(m)
    iv = get(oo, "initval_series", nothing)
    iv = (iv isa MDseries && size(iv.data, 1) > 0) ? iv : nothing
    ol = Int(get(m.info, "orig_maximum_lag", m.info["maximum_lag"]))
    # construct_simulation_dseries.m: without a first simulation period, the one oo_.initval_series gives (its first date + orig_maximum_lag - 1)
    f = dc.first !== nothing ? dc.first : iv !== nothing ? (iv.dates.freq, iv.dates.time[1] + (ol - 1)) : (1, 1.0)
    first = MDates(f[1], [f[2]])
    lag = Int(m.raw["model_info"]["maximum_lag"])
    no = orig_endo_nbr(m)
    E, X = oo.endo_simul, oo.exo_simul
    data = hcat(permutedims(E[1:no, :]), X)
    names = vcat(m.endo_names[1:no], m.exo_names)
    init = MDates(first.freq, [first.time[1] - lag])
    ts = MDseries(Matrix{Float64}(data), String.(names), [name2tex(n) for n in names], mkdates(first.freq, init.time[1] .+ (0:size(data, 1)-1)),
                  fill("", length(names)), Pair{String,Vector{Any}}[])
    if iv !== nothing
        sub = copy_ds(iv)
        idx = [findfirst(==(n), iv.name) for n in ts.name]
        any(isnothing, idx) || (sub.data = iv.data[:, idx]; sub.name = iv.name[idx]; sub.tex = iv.tex[idx]; sub.ops = iv.ops[idx]; sub.tags = Pair{String,Vector{Any}}[];
                                 ts = ds_merge(sub, ts))
    end
    ts
end
function _simulated_series!(ws)
    ws.model.session.sc.vars["Simulated_time_series"] = _simulated_dseries(ws)
    nothing
end

"M_.endo_histval from the histval block (Dynare: unset values are 0), as stoch_simul starts from it."
function _histval!(ws)
    h = _histval_state(ws.model)
    h === nothing && return
    ws.M_.endo_histval = _col(h.endo)
    ws.M_.exo_histval = _col(h.exo)
    nothing
end

"""
    @dynare "model.mod" [kw...]

Run the file like MATLAB's `dynare model`: afterwards `M_`, `options_` and `oo_`, and the other variables Dynare
leaves in MATLAB's base workspace (variables set by MATLAB lines in the `.mod` file, `send_*_to_workspace` series,
...), are plain variables in your session, as after `dynare` in MATLAB. Returns the DynareWorkspace. Keywords as
for [`dynare`](@ref), e.g. `@dynare "model.mod" plots=true extra_args=["-Dx=1"]`. To do the same for a workspace
made with `dynare(...)`, call [`to_workspace`](@ref).
"""
macro dynare(file, kws...)
    kwargs = [Expr(:kw, k.args[1], k.args[2]) for k in kws if k isa Expr && k.head == :(=)]
    esc(quote
        local ws = $JDynCore.dynare($file; $(kwargs...))
        $JDynCore.to_workspace(ws; mod=$__module__)
        ws
    end)
end

"""
    to_workspace(ws=current workspace; mod=Main, vars=true) -> Vector{Symbol}

Define `M_`, `options_` and `oo_` as global variables in module `mod` (your session by default), as MATLAB's
`dynare` leaves them in the base workspace, and make `ws` the workspace that Dynare-named commands act on. With
`vars=true` the workspace's other MATLAB variables are defined too (names that are not valid Julia identifiers, or
that would replace a function or constant, are skipped). Returns the names defined. `@dynare` calls this for you.
"""
function to_workspace(ws::DynareWorkspace=_current(); mod::Module=Main, vars::Bool=true)
    CURRENT[] = ws
    done = Symbol[]
    function def!(name::Symbol, v)
        if isdefined(mod, name) && !(name in (:M_, :options_, :oo_))
            old = getfield(mod, name)
            (old isa Function || old isa Type || old isa Module || isconst(mod, name)) && return
        end
        try
            Core.eval(mod, Expr(:global, Expr(:(=), name, QuoteNode(v))))
            push!(done, name)
        catch
        end
    end
    def!(:M_, ws.M_); def!(:options_, ws.options_); def!(:oo_, ws.oo_)
    if vars
        for (k, v) in ws.vars
            (Base.isidentifier(k) && !(k in ("M_", "options_", "oo_", "ans"))) || continue
            def!(Symbol(k), v)
        end
    end
    done
end
