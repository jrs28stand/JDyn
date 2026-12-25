# Dynare's commands as functions of their arguments, called from MATLAB code: the MATLAB lines of a .mod file, functions they call, and
# run_matlab scripts:
#
#     [info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list)          stochastic_solver/stoch_simul.m
#     [eigenvalues_, result, info] = check(M_, options_, oo_)                       check.m
#     [dr, info, params] = resol(check_flag, M_, options_, dr_in, endo_steady_state, exo_steady_state, exo_det_steady_state)
#     [ys, params, info] = evaluate_steady_state(ys_init, exo_ss, M_, options_, steadystate_check_flag)
#     [info, oo_, options_, M_] = discretionary_policy(M_, options_, oo_, var_list)
#     [info, oo_, options_, M_] = osr.run(M_, options_, oo_, var_list, params [, i_var, W])
#     steady                                                                        steady.m (works on the global M_, options_, oo_)
#
# As in Dynare the function works on the structures it is given and changes nothing else: `_on_structs` puts them in the place of the
# workspace's own ones while the command runs, and puts the workspace back.

"The workspace a command called from MATLAB code runs in: the one of the .mod file's session, or of the last `dynare` of a run_matlab script."
function _cmd_ws(I, name)
    _in_driver(I) && return _pfo_ws(I)
    ws = I.host === nothing ? nothing : _pf_host_ws(I.host)
    ws === nothing && throw(Unsupported("unknown function or variable '$name'", "function"))
    ws
end

"The argument, copied when it is the workspace's own struct (a run_matlab script holds that one)."
_own(ws, x) = x === ws.M_ || x === ws.options_ || x === ws.oo_ ? deepcopy(x) : x

const _M_CHANGEABLE = Set(["params", "Sigma_e", "H", "Correlation_matrix", "Correlation_matrix_ME", "endo_histval", "exo_histval", "sigma_e_is_diagonal", "Skew_e", "csn", "osr", "dname"])
"JDyn solves the workspace's model: an M_ of another model, or with another structure than the live one, is refused."
function _check_model_struct(ws, M, name)
    M isa MStruct || merr("$name: M_ must be a struct")
    haskey(M, "params") || merr("$name: M_.params is missing")
    for k in keys(M)
        (k in _M_CHANGEABLE || !haskey(ws.M_, k)) && continue
        _same_value(M[k], ws.M_[k]) || throw(Unsupported("$name with an M_ whose field '$k' is not the one of the model of this run", "function"))
    end
end

_content(s::MStruct) = (copy(s._keys), copy(s._vals))
function _set_content!(s::MStruct, c)
    empty!(s._keys); empty!(s._vals)
    append!(s._keys, c[1]); merge!(s._vals, c[2])
    s
end
_set_dict!(d, c) = (empty!(d); merge!(d, c); d)

"""
    _on_structs(f, I, ws, M, O, oo, name)

`f()` with the workspace's M_, options_ and oo_ replaced by copies of the arguments; afterwards everything the workspace and its model hold is as
before (the random stream moves on, as Dynare's global one does).
"""
function _on_structs(f, I, ws, M, O, oo, name)
    m = ws.model
    _in_driver(I) || _apply_matlab_options!(ws)
    _check_model_struct(ws, M, name)
    O isa MStruct || merr("$name: options_ must be a struct")
    oo isa MStruct || merr("$name: oo_ must be a struct")
    live = _in_driver(I) ? nothing : live_options(ws)
    kept = (M=_content(deepcopy(ws.M_)), O=_content(deepcopy(ws.options_)), oo=_content(ws.oo_), state=copy(ws.state),
            seen=haskey(ws.state, :matlab_options) ? deepcopy(ws.state[:matlab_options]) : nothing,
            params=copy(m.params), Sigma=copy(m.Sigma_e), moo=copy(m.oo), initval=copy(m.initval), mo=_content(deepcopy(m.matlab_options)),
            opts=copy(m.options), offd=deepcopy(me_offdiag(m)), corr=deepcopy(me_corr_entries(m)), C=copy(declared_correlation_matrix(m)), me=copy(m.measurement_errors),
            weights=get(m.cache, :osr_weights_stmt, nothing), flag=sigma_e_flag(m))
    try
        # options_: the fields that differ from what the file's lines would read now (the workspace holds the others in its own form)
        if live === nothing
            _set_content!(ws.options_, _content(deepcopy(O)))
        else
            for k in keys(O)
                v = O[k]; old = get(live, k, nothing)
                old !== nothing && _same_value(old, v) && continue
                v isa MStruct && old isa MStruct && (v = _struct_changes(v, old))
                v isa MStruct && get(ws.options_, k, nothing) isa MStruct ? _merge_struct!(ws.options_[k], v) : (ws.options_[k] = deepcopy(v))
            end
        end
        fl = get(O, "logged_steady_state", 0.0)
        ws.state[:logged_ss] = fl isa Real && fl != 0
        _set_content!(ws.oo_, _content(deepcopy(oo)))
        p = vec(farr(M["params"]))
        length(p) == length(m.params) || merr("$name: M_.params has $(length(p)) elements, the model has $(length(m.params)) parameters")
        ws.M_.params = _col(p); m.params .= p
        if haskey(M, "Sigma_e")
            S = Matrix{Float64}(farr(M["Sigma_e"]))
            size(S) == size(m.Sigma_e) || merr("$name: M_.Sigma_e has size $(size(S)), expected $(size(m.Sigma_e))")
            ws.M_.Sigma_e = S; m.Sigma_e .= S
        end
        if haskey(M, "Skew_e")
            set_skew_table!(m, _skew_matrix(M["Skew_e"]))
            ws.M_["Skew_e"] = copy(skew_table(m))
        end
        m.options["csn"] = _csn_of(M)
        haskey(M, "csn") ? (ws.M_["csn"] = deepcopy(M["csn"])) : delete!(ws.M_, "csn")
        diagonal = get(M, "sigma_e_is_diagonal", nothing)
        diagonal isa Real && (ws.M_.sigma_e_is_diagonal = diagonal; m.cache[:sigma_e_is_diagonal] = diagonal != 0)
        for k in ("endo_histval", "exo_histval")
            haskey(M, k) && (ws.M_[k] = deepcopy(M[k] isa Real ? fill(Float64(M[k]), 1, 1) : M[k]))
        end
        if haskey(M, "H") && !_same_value(ret(farr(M["H"])), ret(farr(ws.M_.H)))
            H = Matrix{Float64}(farr(M["H"])); n = length(m.varobs)
            all(iszero, H) && (H = zeros(n, n))
            size(H) == (n, n) || throw(Unsupported("$name with an M_.H that is not of the size of varobs", "function"))
            ws.M_.H = isempty(H) ? zeros(1, 1) : H; ws.state[:H] = ws.M_.H
            empty!(m.measurement_errors); empty!(me_offdiag(m))
            for i in 1:n, j in 1:n
                H[i, j] == 0 || (i == j ? (m.measurement_errors[m.varobs[i]] = H[i, i]) : (me_offdiag(m)[(m.varobs[i], m.varobs[j])] = H[i, j]))
            end
        end
        _mark_synced!(ws)
        return f()
    catch e
        rethrow(_as_matlab_error(e))
    finally
        _set_content!(ws.M_, kept.M); _set_content!(ws.options_, kept.O); _set_content!(ws.oo_, kept.oo)
        _set_dict!(ws.state, kept.state)
        kept.seen === nothing || (ws.state[:matlab_options] = kept.seen; m.session === nothing || (m.session.host.options.applied = kept.seen))
        m.params .= kept.params; m.Sigma_e .= kept.Sigma
        _set_dict!(m.oo, kept.moo); _set_dict!(m.initval, kept.initval); _set_content!(m.matlab_options, kept.mo)
        _set_dict!(m.options, kept.opts)
        _set_dict!(me_offdiag(m), kept.offd); _set_dict!(me_corr_entries(m), kept.corr); declared_correlation_matrix(m) .= kept.C
        _set_dict!(m.measurement_errors, kept.me)
        m.cache[:sigma_e_is_diagonal] = kept.flag
        kept.weights === nothing ? delete!(m.cache, :osr_weights_stmt) : (m.cache[:osr_weights_stmt] = kept.weights)
    end
end

"An error() of Dynare's own functions is a MATLAB error, which `try` in the calling code catches; what JDyn refuses is not."
_as_matlab_error(e) = e
_as_matlab_error(e::Union{BlanchardKahnError,LoglinearError,DynareSolveError}) = MatlabError(e.msg)
_as_matlab_error(e::SteadyStateError) = e.code == 0 && occursin("cannot be interpreted", e.msg) ? Unsupported(e.msg, "function") : MatlabError(e.msg)
_as_matlab_error(e::ModelError) = e.cause === :dynare ? MatlabError(e.msg) : e
_as_matlab_error(e::ArgumentError) = startswith(e.msg, "disp_") || startswith(e.msg, "Theoretical ") ? MatlabError(e.msg) : e

"`M` as the command returns it: the argument with the parameters (and what else the command changed) of the workspace now."
function _M_out(ws, M::MStruct)
    s = clone(M)
    s["params"] = _like(M["params"], copy(ws.M_.params))
    haskey(ws.M_, "osr") && (s["osr"] = deepcopy(ws.M_.osr))
    haskey(ws.M_, "csn") && (s["csn"] = deepcopy(ws.M_["csn"]))
    s
end
_like(x, v) = x isa Real ? Float64(only(v)) : (x isa AbstractMatrix && size(x, 1) == 1 && size(x, 2) > 1) ? permutedims(vec(v))[1:1, :] : v
_oo_out(ws) = (s = MStruct(); _set_content!(s, _content(ws.oo_)); s)
"options_ as given, with the flag stoch_simul.m keeps outside itself."
function _O_out(ws, O::MStruct)
    s = clone(O)
    haskey(ws.options_, "logged_steady_state") && (haskey(O, "logged_steady_state") || ws.options_["logged_steady_state"] != 0) && (s["logged_steady_state"] = ws.options_["logged_steady_state"])
    s
end
_info_ret(v) = length(v) == 1 ? Float64(v[1]) : permutedims(Float64.(vec(collect(v))))[1:1, :]

function _cmd_plots(I)
    _in_driver(I) ? (plots=_plots_kw(), display=_display_kw()) : (plots=false, display=false)
end

bi!("stoch_simul") do I, a, nout
    ws = _cmd_ws(I, "stoch_simul")
    if length(a) <= 1
        # Dynare 7.2's stoch_simul.m has the signature (M_, options_, oo_, var_list): called with one argument from a .mod file's MATLAB
        # lines it fails at its first use of options_; the one-argument form is run_matlab's convenience: it works on the last workspace
        _in_driver(I) || merr("'options_' undefined")
        stoch_simul!(ws, isempty(a) ? String[] : _driver_varlist(a[1]); _cmd_plots(I)...)
        _driver_sync_out!(I, ws)
        return _firstn(Any[0.0, ws.oo_, ws.options_, ws.M_], nout)
    end
    length(a) == 4 || merr("stoch_simul: expected stoch_simul(M_, options_, oo_, var_list)")
    M, O, oo = _own(ws, a[1]), _own(ws, a[2]), _own(ws, a[3])
    _on_structs(I, ws, M, O, oo, "stoch_simul") do
        delete!(ws.state, :stoch_simul_info)
        stoch_simul!(ws, _driver_varlist(a[4]); _cmd_plots(I)...)
        _firstn(Any[_info_ret(get(ws.state, :stoch_simul_info, 0.0)), _oo_out(ws), _O_out(ws, O), _M_out(ws, M)], nout)
    end
end

# steady.m works on the global M_, options_ and oo_
bi!("steady", "steady_") do I, a, nout
    ws = _cmd_ws(I, "steady")
    isempty(a) || length(a) == 3 || merr("steady: called with too many inputs")
    _in_driver(I) || _apply_matlab_options!(ws)
    try
        steady!(ws)
    catch e
        rethrow(_as_matlab_error(e))
    end
    if _in_driver(I)
        _driver_sync_out!(I, ws)
    else
        I.host.nwrites += 1
        sess = ws.model.session
        sess === nothing || (setdiff!(I.host.tainted, ss_params(sess)); sess.pending = sess.oo_failed = nothing; sess.oo_written = Set{String}(); sess.oo_numeric = false)
    end
    nout == 0 ? Any[] : Any[ws.oo_.steady_state, ws.M_.params, 0.0][1:min(nout, 3)]
end

bi!("check") do I, a, nout
    ws = _cmd_ws(I, "check")
    length(a) == 3 || (isempty(a) ? merr("'options_' undefined") : merr("Invalid call to check"))
    _on_structs(I, ws, _own(ws, a[1]), _own(ws, a[2]), _own(ws, a[3]), "check") do
        info = 0.0; ok = true
        try
            check!(ws; on_failure=iv -> (info = iv[1] == 5 ? 0.0 : iv; ok = false))      # a rank failure is in `result` only
        catch e
            rethrow(_as_matlab_error(e))
        end
        _firstn(Any[(ev = ws.oo_.dr.eigval; eltype(ev) <: Real ? ret(ev) : ev), ok, _info_ret(info)], nout)
    end
end

"evaluate_steady_state.m at the options of the workspace: (ys, params, info)."
function _evaluate_steady_state(ws, ys0::Vector{Float64}, x::Vector{Float64}, params::Vector{Float64}, check::Bool)
    m = ws.model
    delete!(m.cache, :steady_failed)
    try
        ys, p = _with_options(ws, _SOLVE_KINDS) do
            _pf_steady(m, params, ys0, x; tol=Float64(_optf(ws, "solve_tolf", DYNARE_TOLF)), check=check)
        end
        return ys, p, [0.0]
    catch e
        if e isa OptimalPolicyError && e.info !== nothing
            # a Ramsey model: the error number alone, or with the squared residuals (NaN) where evaluate_steady_state.m computes them
            pen = pop!(m.cache, :ramsey_penalty, nothing)
            return ys0, params, e.info in (82, 83, 84) ? [Float64(e.info), NaN] : pen === nothing ? [Float64(e.info)] : [Float64(e.info), pen]
        end
        rec = get(m.cache, :steady_failed, nothing)
        (e isa SteadyStateError && rec !== nothing && rec[1] === e) || rethrow()
        info = occursin("static residuals", e.msg) ? [Float64(e.code)] : [Float64(e.code), e.penalty]
        return rec[2], rec[3], info
    finally
        delete!(m.cache, :steady_failed)
    end
end

bi!("evaluate_steady_state") do I, a, nout
    _nargs(a, 4, 5, "evaluate_steady_state")
    ws = _cmd_ws(I, "evaluate_steady_state"); m = ws.model
    size(farr(a[1]), 2) > 1 && merr("ys_init must be a column-vector")
    size(farr(a[2]), 2) > 1 && merr("exo_ss must be a column-vector")
    y0, x = Float64.(vec(farr(a[1]))), Float64.(vec(farr(a[2])))
    length(y0) == m.n_endo || merr("evaluate_steady_state: ys_init has $(length(y0)) elements, the model has $(m.n_endo) endogenous variables")
    length(x) in (m.n_exo, m.n_exo + n_exo_det(m)) || merr("evaluate_steady_state: exo_ss has $(length(x)) elements, the model has $(m.n_exo) exogenous variables")
    M = _own(ws, a[3])
    _on_structs(I, ws, M, _own(ws, a[4]), clone(ws.oo_), "evaluate_steady_state") do
        ys, p, info = _evaluate_steady_state(ws, y0, x, copy(m.params), length(a) < 5 || truth(a[5]))
        _firstn(Any[ret(_col(ys)), _like(M["params"], _col(p)), _info_ret(info)], nout)
    end
end

bi!("set_state_space") do I, a, nout
    _nargs(a, 2, 2, "set_state_space")
    order_var, _, cnt = dr_ordering(_cmd_ws(I, "set_state_space").model.lead_lag_incidence)
    dr = a[1] isa MStruct ? clone(a[1]) : MStruct()                                    # [] gives a new struct
    dr["order_var"] = _col(Float64.(order_var)); dr["inv_order_var"] = _row(Float64.(invperm(order_var)))
    states = _row(Float64.(order_var[cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth]))
    _firstn(Any[dr, states, MStruct(["declaration_order" => states, "dr_order" => _row(Float64.(cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth))])], nout)
end

bi!("resol") do I, a, nout
    _nargs(a, 6, 7, "resol")
    ws = _cmd_ws(I, "resol"); m = ws.model
    M, O, old = _own(ws, a[2]), _own(ws, a[3]), a[4]
    oo = clone(ws.oo_)
    x = Float64.(vec(farr(a[6]))); xd = length(a) == 7 ? Float64.(vec(farr(a[7]))) : Float64[]
    length(x) == m.n_exo || (isempty(x) ? (x = zeros(m.n_exo)) : merr("resol: exo_steady_state has $(length(x)) elements, the model has $(m.n_exo) exogenous variables"))
    length(xd) == n_exo_det(m) || (xd = exo_det_steady(m))
    y0 = Float64.(vec(farr(a[5])))
    length(y0) == m.n_endo || merr("resol: endo_steady_state has $(length(y0)) elements, the model has $(m.n_endo) endogenous variables")
    oo["steady_state"] = _col(y0); oo["exo_steady_state"] = _col(x); isempty(xd) || (oo["exo_det_steady_state"] = _col(xd))
    delete!(oo, "dr")
    task = truth(a[1])
    _on_structs(I, ws, M, O, oo, "resol") do
        _sync_model!(ws)
        tmp = MStruct()
        ys, p, info = _evaluate_steady_state(ws, y0, vcat(x, xd), copy(m.params), !_optb(ws, "steadystate.nocheck", false))
        order_var, _, _ = dr_ordering(m.lead_lag_incidence)
        if info[1] != 0
            tmp.dr = MStruct()
            for k in ("inv_order_var", "order_var", "restrict_var_list", "restrict_columns", "obs_var")
                old isa MStruct && haskey(old, k) && (tmp.dr[k] = old[k])
            end
            tmp.dr.ys = _col(ys)
        else
            m.params .= p; ws.M_.params = _col(p); _mark_synced!(ws)
            for (i, v) in enumerate(m.endo_names); m.oo[v] = ys[i]; end
            info = _with_options(() -> _resol_rules!(tmp, ws, m, ys, p, task), ws, _SOLVE_KINDS)
            if old isa MStruct
                for k in ("restrict_var_list", "restrict_columns", "obs_var")
                    haskey(old, k) && (tmp.dr[k] = old[k])
                end
            end
        end
        _firstn(Any[tmp.dr, _info_ret(info), _like(M["params"], _col(p))], nout)
    end
end

"stochastic_solvers.m after the steady state `ys` (resol.m): fills `tmp.dr`, returns info."
function _resol_rules!(tmp::MStruct, ws, m, ys, p, task::Bool)
    order = _optb(ws, "linear", false) ? 1 : _opti(ws, "order", 2)
    order == 1 || !_hessian_eq_zero_dynare(m) || (order = 1)
    kos = _optb(ws, "k_order_solver", false)
    _opti(ws, "order", 2) > 2 && !kos && throw(MatlabError("You need to set k_order_solver for order>2"))
    pruning, loglin = _optb(ws, "pruning", false), _optb(ws, "loglinear", false)
    _check_order_against_leads_lags(m, order)
    _check_korder_varexo_det(ws, m, kos)
    try
        if kos
            dr = k_order(m; order=order, ys=ys, params=p, pruning=pruning, loglinear=loglin)
            loglin && (dr["ys"] = copy(ys))
            _store_dr!(tmp, dr, m.n_endo; kos=true)
            for k in ("state_var", "Gy"); delete!(tmp.dr, k); end
            return [0.0]
        end
        sol = first_order(m; ys=ys, params=p, loglinear=loglin, reduction=task ? nothing : _reduction_spec(ws, order),
                          aim=!task && _optb(ws, "aim_solver", false) && order == 1)
        dr = order == 1 || task ? as_dr(sol) : (d = second_order_dynare(m, sol); d["pruning"] = pruning; d)
        loglin && (dr["ys"] = copy(ys))                               # resol.m: dr.ys stays in levels, ghx and ghu are converted
        _store_dr!(tmp, dr, m.n_endo; sol=sol)
        order == 2 && !task && (tmp.dr.fuu = _col(haskey(dr, "fuu") ? dr["fuu"] : _dr_fuu(m, dr, sol.jacobian)))
        n_exo_det(m) > 0 && !task && _store_exo_det_dr!(tmp.dr, m, dr)
        if get(sol.extra, :reduced, false) === true
            for k in ("eigval", "sdim", "edim"); delete!(tmp.dr, k); end
        else
            tmp.dr.eigval = _eigcol(sol.eigenvalues)
        end
        task && (tmp.dr.full_rank = 1.0)
        if task && any(>(0), m.lead_lag_incidence[:, 3])              # dyn_first_order_solver.m returns before the rules
            for k in ("ghx", "ghu", "gx", "Gy"); delete!(tmp.dr, k); end
        end
        return [0.0]
    catch e
        if e isa BlanchardKahnError && kos
            return _korder_partial_dr!(ws, tmp, e; ys=ys)
        elseif e isa BlanchardKahnError
            _store_partial_dr!(ws, tmp, e.eigenvalues; ys=ys)
            iv = bk_info_vector(e)
            task && iv[1] == 5 && (tmp.dr.full_rank = 0.0; return [0.0])          # task 1 reports the rank in dr.full_rank only
            return isnan(iv[2]) ? iv[1:1] : iv[1:2]
        elseif e isa LoglinearError
            tmp.dr = MStruct(["ys" => _col(ys)])
            return [26.0, e.penalty]
        end
        rethrow()
    end
end

bi!("kalman_transition_matrix") do I, a, nout
    _nargs(a, 3, 3, "kalman_transition_matrix")
    a[1] isa MStruct && haskey(a[1], "ghx") || merr("kalman_transition_matrix: dr.ghx is missing")
    iv, ic = Int.(vec(farr(a[2]))), Int.(vec(farr(a[3])))
    ghx = farr(a[1]["ghx"])
    A = zeros(length(iv), max(length(iv), maximum(ic; init=0)))
    A[:, ic] = ghx[iv, :]
    nout > 1 || return ret(A)
    haskey(a[1], "ghu") || merr("kalman_transition_matrix: dr.ghu is missing")
    Any[ret(A), ret(farr(a[1]["ghu"])[iv, :])][1:min(nout, 2)]
end

bi!("discretionary_policy") do I, a, nout
    ws = _cmd_ws(I, "discretionary_policy")
    length(a) == 4 || merr("Invalid call to discretionary_policy")
    M, O = _own(ws, a[1]), _own(ws, a[2])
    _on_structs(I, ws, M, O, _own(ws, a[3]), "discretionary_policy") do
        discretionary_policy!(ws, _driver_varlist(a[4]))
        _firstn(Any[0.0, _oo_out(ws), _O_out(ws, O), _M_out(ws, M)], nout)
    end
end

PKG_FUNCS["osr.run"] = function (I, a, nout)
    ws = _cmd_ws(I, "osr.run")
    length(a) in (5, 7) || merr("OSR: wrong number of input arguments.")
    M, O = _own(ws, a[1]), _own(ws, a[2])
    _on_structs(I, ws, M, O, _own(ws, a[3]), "osr.run") do
        if length(a) == 7                                 # the weights are the arguments i_var and W
            m = ws.model; W = Matrix{Float64}(farr(a[7])); iv = Int.(vec(farr(a[6])))
            size(W) == (m.n_endo, m.n_endo) || merr("osr.run: W has size $(size(W))")
            w = Any[i == j ? Dict{String,Any}("name" => m.endo_names[i], "value" => W[i, i]) : Dict{String,Any}("name1" => m.endo_names[i], "name2" => m.endo_names[j], "value" => W[i, j])
                    for i in iv for j in iv if i == j || W[i, j] != 0]
            ws.state[:osr_weights] = Dict{String,Any}("statementName" => "optim_weights", "weights" => w)
        end
        osr!(ws, _driver_varlist(a[4]); param_names=_driver_varlist(a[5]))
        _firstn(Any[0.0, _oo_out(ws), _O_out(ws, O), _M_out(ws, M)], nout)
    end
end
