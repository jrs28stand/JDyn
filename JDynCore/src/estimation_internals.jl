# Dynare's estimation internals that .mod files call from MATLAB lines (kalman/lik_init/*.mod):
#   [dataset_, dataset_info, xparam1, hh, M_, options_, oo_, estim_params_, bayestopt_, bounds] =
#       dynare_estimation_init(var_list, fname, [], M_, options_, oo_, estim_params_, bayestopt_);
#   oo_ = initial_estimation_checks(str2func('dsge_likelihood'), xparam1, dataset_, dataset_info, M_, estim_params_, options_,
#                                   bayestopt_, bounds, oo_);
# JDyn does not build Dynare's layout of estim_params_, bayestopt_, dataset_, dataset_info and bounds: they are opaque values that can
# only be passed on to these two routines; bayestopt_ has the index fields of the restricted state space (mf0, mf1, mf2, mfys,
# smoother_var_list, smoother_mf, smoother_restrict_columns, smoother_saved_var_list), every other use is refused.

"A Dynare global JDyn does not build in Dynare's layout; `fields` are computed on access."
struct DynareOpaque <: HostStruct
    name::String
    why::String
    fields::Dict{String,Function}
    write::Any                                # (field, value) -> nothing for a global whose fields MATLAB lines may assign, else nothing
end
DynareOpaque(name, why, fields=Dict{String,Function}()) = DynareOpaque(name, why, fields, nothing)
set_field!(o::DynareOpaque, name, value) = o.write === nothing ? _unsup("assignment to $(o.name).$name") : (o.write(name, value); nothing)
peek_field(o::DynareOpaque, name; raw=false) = get_field(o, name)
can_assign_sub(o::DynareOpaque) = o.write !== nothing
assign_sub!(o::DynareOpaque, name, args, value) = set_field!(o, name, assign_index(get_field(o, name), args, value))
has_field(o::DynareOpaque, name) = haskey(o.fields, name)
field_names(o::DynareOpaque) = sort!(collect(keys(o.fields)))
snapshot(o::DynareOpaque) = o
function get_field(o::DynareOpaque, name)
    haskey(o.fields, name) && return o.fields[name]()
    throw(Unsupported("$(o.name).$name: JDyn does not build Dynare's $(o.name) ($(o.why))", "results"))
end

const _EST_WHY = "it can only be passed to dynare_estimation_init and initial_estimation_checks"
const _BT_FIELDS = ("mf0", "mf1", "mf2", "mfys", "smoother_var_list", "smoother_mf", "smoother_restrict_columns", "smoother_saved_var_list")

"The restricted state space of dynare_estimation_init.m (decision-rule order, 1-based): observed and predetermined variables."
function _est_layout(est::Estimation)
    m = est.model
    isempty(m.varobs) && throw(Unsupported("bayestopt_: the model has no varobs", "results"))
    _est_flag(get(est.options, "selected_variables_only", false)) && throw(Unsupported("bayestopt_ with selected_variables_only", "results"))
    order_var, _, cnt = dr_ordering(m.lead_lag_incidence)
    inv = invperm(order_var)
    obs_decl = Int[m.ie[v] for v in m.varobs]
    obs_dr = inv[obs_decl]
    state_dr = collect(cnt.nstatic .+ (1:(cnt.npred + cnt.nboth)))
    k2 = sort(union(obs_dr, state_dr))
    (; k2, obs_decl, obs_dr, state_dr, n=m.n_endo)
end

function _bayestopt(est::Estimation)
    L = Ref{Any}(nothing)
    layout() = (L[] === nothing && (L[] = _est_layout(est)); L[])
    col(v) = ret(reshape(Float64.(v), :, 1))
    pos(k2, v) = [findfirst(==(x), k2) for x in v]
    f = Dict{String,Function}(
        "mf0" => () -> (l = layout(); col(pos(l.k2, l.state_dr))),
        "mf1" => () -> (l = layout(); col(pos(l.k2, l.obs_dr))),
        "mf2" => () -> col(layout().obs_dr),
        "mfys" => () -> col(layout().obs_decl),
        "smoother_var_list" => () -> col(1:layout().n),
        "smoother_mf" => () -> col(layout().obs_dr),
        "smoother_restrict_columns" => () -> col(layout().state_dr),
        "smoother_saved_var_list" => () -> col(1:layout().n))
    DynareOpaque("bayestopt_", "JDyn builds only the fields " * join(_BT_FIELDS, ", "), f)
end

"""
`estim_params_ = [];` in a MATLAB line, seen at the next Dynare statement (the last one of `executed(m)`): the estimated parameters start again
from nothing. Another value than a struct of Dynare's own making is refused.
"""
function _check_estim_params_global!(ws)
    m = ws.model
    vars = m.session.sc.vars
    v = get(vars, "estim_params_", nothing)
    (v === nothing || v isa DynareOpaque || v isa Tainted) && return              # Tainted: a statement was skipped (with a warning)
    (v isa AbstractArray || v isa Cell) && isempty(v isa Cell ? v.items : v) || throw(Unsupported("replacing the global estim_params_ by something else than []", "results"))
    ex = executed(m)
    insert!(ex, max(length(ex), 1), Dict{String,Any}("statementName" => "estim_params_ cleared"))
    vars["estim_params_"] = DynareOpaque("estim_params_", _EST_WHY, _estim_params_fields(ws), (k, x) -> _write_estim_params!(ws, k, x))
end

"Puts the opaque globals `estim_params_` and `bayestopt_` into the .mod file's workspace (Dynare declares them as globals)."
function _install_estimation_globals!(ws)
    sess = ws.model.session
    sess === nothing && return
    sess.sc.vars["estim_params_"] = DynareOpaque("estim_params_", _EST_WHY, _estim_params_fields(ws), (k, v) -> _write_estim_params!(ws, k, v))
    # bayestopt_.name (a column cell of the estimated parameters' names) is known once an estimation has run: `hh = eye(size(bayestopt_.name, 1))`
    nm() = (e = get(ws.state, :est_last, nothing); e === nothing ?
            throw(Unsupported("bayestopt_.name: no estimation has run yet", "results")) :
            Cell(Any[String(x) for x in dynare_parameter_names(e.est)], (e.est.n, 1)))
    sess.sc.vars["bayestopt_"] = DynareOpaque("bayestopt_", "JDyn builds only the fields " * join(_BT_FIELDS, ", ") * " and name (after an estimation)",
                                              Dict{String,Function}("name" => nm))
    sess.sc.vars["dataset_"] = DynareOpaque("dataset_", _EST_WHY)
    sess.sc.vars["dataset_info"] = DynareOpaque("dataset_info", _EST_WHY)
end


"The Estimation the prior / posterior function statements use: the last estimation's, else dynare_estimation_init's."
function _pp_est(ws)
    e = get(ws.state, :est_last, nothing)
    e !== nothing && return e.est
    e = get(ws.state, :est_init, nothing)
    e === nothing || return e
    # no estimation yet (prior_function after estimated_params, as dynare_estimation_init.m / set_prior.m set it up)
    haskey(ws.model.options, "estimated_params") ||
        throw(ModelError("prior_function / posterior_function: no estimated_params block, so there are no prior distributions"))
    _apply_matlab_options!(ws)
    _model_to_M!(ws)
    est = _with_options(ws, _SOLVE_KINDS) do
        kw = Dict{Symbol,Any}(pairs(_estimation_kwargs(ws, ())))
        # the priors do not depend on data: a placeholder sample when the file's datafile is only named by a later estimation
        # (options_ passed back from a MATLAB line holds an empty datafile)
        df = get(ws.options_, "datafile", nothing)
        haskey(kw, :data) || !(df === nothing || isempty(df)) || (kw[:data] = ones(2, length(ws.model.varobs)))
        Estimation(ws.model; statement=0, kw...)
    end
    ws.state[:est_init] = est
    est
end

"""
`prior_function(function=..., sampling_draws=...)` / `posterior_function(...)` (execute_prior_posterior_function.m): the user's .m
function is called on every draw of the prior, or of the posterior sub-sample of the last estimation's chains, with M_ at that
draw (set_all_parameters); the rows of its output cell make `oo_.prior_function_results` / `oo_.posterior_function_results`.
"""
function _prior_posterior_function!(ws, st)
    type = String(st["type"])
    o = get_or(st, "options", Dict{String,Any}())
    fname = String(get(o, "function", ""))
    isempty(fname) && throw(ModelError("$(type)_function: the option 'function' is required"))
    sess = ws.model.session
    sess === nothing && throw(ModelError("$(type)_function needs the MATLAB interpreter session"))
    I = sess.I
    base = splitext(basename(fname))
    (isempty(base[2]) || base[2] == ".m") || throw(ModelError("The Posterior Function is not an m-file."))
    isfile(joinpath(I.dir, base[1] * ".m")) || throw(ModelError("The Posterior Function $(base[1]).m was not found. Check the spelling."))
    n = Int(_num_of(get(o, "sampling_draws", get(ws.options_, "sampling_draws", 500.0))))
    est = _pp_est(ws)
    local X
    if type == "posterior"
        # CutSample.m with options_.mh_drop as it is now, then get_posterior_subsample.m: the draws of the MH files in M_.dname (also those of an
        # earlier estimation, when the last one only looked for the mode)
        e = get(ws.state, :est_last, nothing)
        drop = Float64(_optf(ws, "mh_drop", est.options["mh_drop"]))
        mc = if sampling_method(est) in SMC_METHODS
            # execute_prior_posterior_function.m runs CutSample.m for every sampler but dime_mcmc, and there are no Metropolis-Hastings files: Dynare stops
            # (DYNARE_STOPS, `hssmc-posterior-function-stops`; hssmc and dsmh run here)
            meth = sampling_method(est)
            meth == DIME || (meth in (HSSMC, DSMH) && !_optb(ws, "replicate_dynare_bugs", false)) || throw(ModelError("posterior_function: Dynare 7.2 stops here: Estimation::load_mh_file: I cannot find any mh-history file in " *
                "$(ws.model.name)/metropolis! (CutSample.m reads the Metropolis-Hastings files, which posterior_sampling_method=$(sampling_method(est)) does not write)"))
            (e === nothing || e.mc === nothing) && throw(ModelError("posterior_function needs the draws of an estimation in the same file"))
            drop = 0.0
            e.mc
        else
            r = mh_cut_sample!(est, drop)
            r === nothing && throw(ModelError("posterior_function needs the MCMC draws of an estimation with mh_replic > 0"))
            mh_chains_from_files(est, r)
        end
        n = number_of_subdraws(mc, est; sub_draws=n, drop=drop)
        X, _ = posterior_subsample(mc, n; drop=drop, rng=dynare_rng(ws), file_draws=_max_nruns(est.options, est.n))
    else
        isfile(joinpath(I.dir, ws.model.name * "_prior_restrictions.m")) &&
            @warn "prior_function currently does not support endogenous prior restrictions. They will be ignored. Consider using a posterior_function with nobs=1."
        mlb, mub = prior_bounds(est.prior, est.options["prior_trunc"])
        rng = dynare_rng(ws)
        X = Matrix{Float64}(undef, n, est.n)
        for i in 1:n
            X[i, :] = prior_draw(est.prior, mlb, mub, rng)
        end
    end
    _model_to_M!(ws)
    O = ws.options_
    if !haskey(O, "steadystate")                   # Dynare's default options_.steadystate.nocheck = 0 (read by evaluate_steady_state calls)
        O = clone(O)
        O.steadystate = MStruct(["nocheck" => get(get(ws.model.options, "steady", Dict{String,Any}()), "steadystate.nocheck", false) == true])
    end
    sc = sess.sc
    g(k) = get(sc.vars, k, nothing)
    call(i) = begin
        th = X[i, :]
        M = set_all_parameters_value(ws, est, th)
        mcall(I, base[1], Any[_col(th), M, O, ws.oo_, g("estim_params_"), g("bayestopt_"), g("dataset_"), g("dataset_info")], 1, sc)
    end
    first = try
        call(1)
    catch err
        @info "EXECUTE_POSTERIOR_FUNCTION: Execution of prior/posterior function led to an error. Execution cancelled."
        rethrow()
    end
    r1 = first isa AbstractVector ? first[1] : first
    r1 isa Cell || merr("$(base[1]): the function must return a cell array")
    nc = r1.shape[2]
    res = Cell(Vector{Any}(undef, n * nc), (n, nc))
    for i in 1:n
        r = i == 1 ? r1 : (rr = call(i); rr isa AbstractVector ? rr[1] : rr)
        r isa Cell && r.shape == (1, nc) || merr("$(base[1]): the output cell must be 1 x $nc")
        for j in 1:nc
            res.items[(j - 1) * n + i] = r.items[j]
        end
    end
    ws.oo_[type * "_function_results"] = res
    nothing
end

function set_all_parameters_value(ws, est, th; M=ws.M_)
    # set_all_parameters.m: M_ as it is now (a shocks block after the estimation counts), with the estimated elements replaced
    m, g = ws.model, est.groups
    M = clone(M)
    pp = length(est.varobs)
    mat(k, n, other) = (x = haskey(M, k) ? farr(M[k]) : zeros(0, 0); size(x) == (n, n) ? Matrix{Float64}(x) : other())      # M_.H is the scalar 0 without measurement errors
    C = mat("Correlation_matrix", m.n_exo, () -> copy(declared_correlation_matrix(m)))
    Q, H, CME = _covariances(est, th; Sigma_e=mat("Sigma_e", m.n_exo, () -> copy(m.Sigma_e)), Corr=C, H0=mat("H", pp, () -> zeros(pp, pp)),
                             CorrME=mat("Correlation_matrix_ME", pp, () -> Matrix{Float64}(I, pp, pp)))
    p = Float64.(vec(farr(M["params"])))
    for (i, (_, k, _)) in enumerate(g.p)
        p[k] = th[est.n-length(g.p)+i]
    end
    M.params = _col(p)
    isempty(g.sx) || (M.Skew_e = skewness_table(est, Float64.(vec(th)), _skew_matrix(get(M, "Skew_e", zeros(0, 4)))))
    if !isempty(g.vx) || !isempty(g.cx)
        for (i, (_, (k1, k2), _)) in enumerate(g.cx)
            C[k1, k2] = C[k2, k1] = th[length(g.vx)+length(g.vn)+i]
        end
        M.Sigma_e = Matrix{Float64}(Q); M.Correlation_matrix = C
    end
    if !isempty(g.vn) || !isempty(g.cn)
        M.H = Matrix{Float64}(H); M.Correlation_matrix_ME = Matrix{Float64}(CME)
    end
    _with_csn!(M)
end

function _register_estimation_internals!()
    bi!("dynare_estimation_init") do I, a, nout
        length(a) == 8 && a[7] isa DynareOpaque && a[8] isa DynareOpaque && a[7].name == "estim_params_" && a[8].name == "bayestopt_" &&
            a[4] isa MStruct && a[5] isa MStruct && a[6] isa MStruct ||
            _unsup("dynare_estimation_init(var_list, fname, [], M_, options_, oo_, estim_params_, bayestopt_) with the Dynare globals as arguments is the only form implemented", "function")
        ws = _pfo_ws(I)
        _apply_matlab_options!(ws)
        _model_to_M!(ws)
        m = ws.model
        logged_guess = _estimation_init_logged_ss!(ws)          # estimation-init-logged-steady-state (src/results.jl)
        logged_guess || (a[5] isa MStruct && haskey(a[5], "logged_steady_state") && (a[5].logged_steady_state = ws.options_.logged_steady_state))    # undone: the options_ the call returns say so
        est = _with_options(ws, _SOLVE_KINDS) do
            Estimation(m; statement=0, _estimation_kwargs(ws, ())...)
        end
        ws.state[:est_init] = est
        # dynare_estimation_init.m: the parameters at their initial values, the steady state and decision rules there, oo_.prior
        oo = a[6]               # the copy of oo_ the call received: the assignment of the outputs puts it back into oo_
        # (the steady state stored is the one at the calibrated parameters of M_: Dynare's reference for fs2000 agrees with that)
        ys = try
            # dynare_estimation_init.m: steadystate_check_flag = 0 with options_.diffuse_filter or options_.steadystate.nocheck (a
            # non-stationary model, e.g. the fs2000 level model with observation_trends, does not solve its static equations)
            nochk = _optb(ws, "diffuse_filter", false) || _optb(ws, "steadystate.nocheck", false) ||
                    get(get(m.options, "steady", Dict{String,Any}()), "steadystate.nocheck", false) == true
            # a logged guess (estimation-init-logged-steady-state): the solve starts from oo_.steady_state as dynare_estimation_init.m does
            first(steady_state(m; check=nochk ? false : nothing, guess=logged_guess ? Float64[get(m.oo, v, 0.0) for v in m.endo_names] : nothing))
        catch e
            logged_guess && (err = _logged_guess_error(e)) !== nothing && throw(err)
            e isa SteadyStateError || rethrow()
            throw(ModelError("dynare_estimation_init: the steady state of the model at its calibrated parameters could not be computed ($(e.msg)); JDyn refuses rather than leave oo_.steady_state unset"))
        end
        oo.steady_state = _col(ys)
        if logged_guess      # the solved levels replace the logs (oo_.steady_state); options_.logged_steady_state stays 1
            for (i, v) in enumerate(m.endo_names); m.oo[v] = ys[i]; end
            ws.state[:logged_ss] = false
        end
        ws.options_.noconstant = 0.0; a[5].noconstant = 0.0
        H = m.session.host.options
        if H.results !== nothing                              # the options_ returned holds what dynare_estimation_init.m set in it
            _leave_estimation_options!(ws, est; init=true)
            qz = get(est.options, "qz_criterium", nothing)
            qz isa Real && _live_option(H, "qz_criterium") isa AbstractArray && leave_option!(H, "qz_criterium", Float64(qz))
            for k in keys(H.left); haskey(a[5], k) && H.left[k][2] !== missing && (a[5][k] = _live_option(H, k)); end
        end
        _store_prior!(oo, est)
        _store_dr_estimation!(oo, m)
        Any[DynareOpaque("dataset_", _EST_WHY), DynareOpaque("dataset_info", _EST_WHY), ret(reshape(Float64.(est.x0), :, 1)), zeros(0, 0),
            a[4], a[5], a[6], a[7], _bayestopt(est), DynareOpaque("bounds", _EST_WHY)][1:max(nout, 1)]
    end
    bi!("prior_posterior_statistics") do I, a, nout
        # prior_posterior_statistics.m: the type, then the opaque dataset_ and dataset_info, M_, oo_, options_, the opaque estim_params_ and bayestopt_.
        # With none of smoother, forecast, filter_step_ahead, filtered_vars, smoothed_state_uncertainty, filter_covariance the draws store nothing in oo_
        length(a) >= 8 && a[1] isa AbstractString && lowercase(String(a[1])) in ("prior", "posterior") && a[2] isa DynareOpaque && a[3] isa DynareOpaque &&
            a[5] isa MStruct && a[6] isa MStruct || _unsup("prior_posterior_statistics(type, dataset_, dataset_info, M_, oo_, options_, estim_params_, bayestopt_) with the Dynare globals as arguments is the only form implemented", "function")
        # options_: the run's (the MATLAB lines' copy holds only the fields they assigned), with those assignments applied
        ws = _pfo_ws(I)
        _apply_matlab_options!(ws)
        O = ws.options_
        on(k) = (v = get(O, k, 0.0); v isa Real ? v != 0 : v isa AbstractArray ? !isempty(v) && any(!=(0), v) : false)
        others = ("forecast", "filter_step_ahead", "filtered_vars", "smoothed_state_uncertainty", "filter_covariance")
        if lowercase(String(a[1])) == "prior" && on("smoother") && !any(on, others)
            return _prior_statistics_smoother!(ws, a[5], O)
        end
        any(on, ("smoother", others...)) &&
            _unsup("prior_posterior_statistics with smoother, filtered_vars, filter_step_ahead, forecast, filter_covariance or smoothed_state_uncertainty set (only the 'prior' type with the smoother alone is implemented here; the posterior distributions are computed by estimation(...))", "function")
        a[5]
    end
    bi!("set_all_parameters") do I, a, nout
        # set_all_parameters(xparam1, estim_params_, M_): M_ with the estimated parameters, standard deviations, correlations and
        # measurement errors set to xparam1 (the copy of M_ the call received is returned)
        length(a) == 3 && a[2] isa DynareOpaque && a[2].name == "estim_params_" && a[3] isa MStruct ||
            _unsup("set_all_parameters(xparam1, estim_params_, M_) with the Dynare global estim_params_ is the only form implemented", "function")
        ws = _pfo_ws(I)
        est = _pp_est(ws)
        th = Float64.(vec(farr(a[1])))
        length(th) == est.n || merr("set_all_parameters: xparam1 has $(length(th)) elements, the estimated parameters are $(est.n)")
        set_all_parameters_value(ws, est, th; M=a[3])
    end
    # accessors/get_smooth.m, get_update.m: columns of oo_.SmoothedVariables (or oo_.SmoothedShocks) and oo_.UpdatedVariables
    for (fn, fields) in (("get_smooth", ("SmoothedShocks", "SmoothedVariables")), ("get_update", ("UpdatedVariables",)))
        bi!(fn) do I, a, nout
            oo = _pfo_ws(I).oo_
            isempty(a) && merr("$fn: not enough input arguments")
            cols = map(a) do v
                v isa AbstractString || merr("$fn: the arguments must be variable names")
                k = findfirst(f -> haskey(oo, f) && haskey(oo[f], v) && !(oo[f][v] isa MStruct), fields)
                k === nothing && merr("$fn: $v is not among the stored results")
                vec(farr(oo[fields[k]][v]))
            end
            reduce(hcat, cols)
        end
    end
    bi!("evaluate_prior") do I, a, nout
        # [ldens, parameters] = evaluate_prior(parameters, M_, estim_params_, oo_, options_, bayestopt_)
        ws = _pfo_ws(I)
        est = _pp_est(ws)
        x = isempty(a) ? "posterior mode" : a[1]
        th = if x isa AbstractString
            x in ("posterior mode", "posterior mean", "posterior median") ? _theta_from_oo(est, ws.oo_, replace(x, " " => "_")) :
            x == "prior mode" ? prior_mode(est.prior) : x == "prior mean" ? copy(est.prior.p1) : merr("evaluate_prior: wrong argument")
        else
            Float64.(vec(farr(x)))
        end
        length(th) == est.n || merr("evaluate_prior: the vector has $(length(th)) elements, the estimated parameters are $(est.n)")
        nout > 1 ? Any[logpdf(est.prior, th), _col(th)] : logpdf(est.prior, th)
    end
    bi!("set_parameters_locally") do I, a, nout
        # M_ = set_parameters_locally(M_, xparam1): uses the Dynare global estim_params_ (src/posterior_draws.jl)
        length(a) == 2 && a[1] isa MStruct || _unsup("set_parameters_locally(M_, xparam1) is the only form implemented", "function")
        est = _pp_est(_pfo_ws(I))
        _set_parameters_locally!(clone(a[1]), est, Float64.(vec(farr(a[2]))))
    end
    bi!("initial_estimation_checks") do I, a, nout
        length(a) == 10 && a[3] isa DynareOpaque && a[4] isa DynareOpaque && a[6] isa DynareOpaque && a[8] isa DynareOpaque && a[9] isa DynareOpaque ||
            _unsup("initial_estimation_checks(fun, xparam1, dataset_, dataset_info, M_, estim_params_, options_, bayestopt_, bounds, oo_) with the values dynare_estimation_init returned is the only form implemented", "function")
        ws = _pfo_ws(I)
        est = get(ws.state, :est_init, nothing)
        est === nothing && merr("initial_estimation_checks: dynare_estimation_init has not been called")
        # options_.lik_init set after dynare_estimation_init (as the kalman/lik_init tests do) is what the likelihood uses
        li = get(ws.options_, "lik_init", nothing)
        li isa Number && isfinite(li) && Int(li) != est.options["lik_init"] && (est.options["lik_init"] = Int(li))
        _with_options(ws, _SOLVE_KINDS) do          # the solvers read options_ (steadystate.nocheck, solve_tolf, ...) as dynare_estimation_init's do
            initial_estimation_checks(est)
        end
        a[10]
    end
    nothing
end
_register_estimation_internals!()

"""
dynare_estimation_init.m: when `<M_.fname>_prior_restrictions.m` is a file of the .mod file's folder, `options_.prior_restrictions.status = 1`
and dsge_likelihood.m (dsge_conditional_likelihood_1.m, OccBin's likelihood) subtract
`feval(routine, M_, dr, endo_steady_state, exo_steady_state, exo_det_steady_state, options_, dataset_, dataset_info)` from fval, with
M_.params those dynare_resolve returned. non_linear_dsge_likelihood.m and dsge_var_likelihood.m do not call it (JDyn's paths for them
return before the subtraction). The routine runs in the MATLAB interpreter; the fields of `dr` (the decision rules at the parameters evaluated)
are computed when it reads one; `dataset_` and `dataset_info` are opaque (a routine that reads them is refused, not given other values).
"""
function _attach_prior_restrictions!(ws, est::Estimation)
    sess = ws.model.session
    sess === nothing && return est
    I = sess.I
    name = ws.model.name * "_prior_restrictions"
    isfile(joinpath(I.dir, name * ".m")) || return est
    sc = sess.sc
    O = ws.options_
    pr = get(O, "prior_restrictions", nothing)
    pr isa MStruct || (pr = MStruct(); O.prior_restrictions = pr)
    pr.status = 1.0
    g(k, why) = get(sc.vars, k, DynareOpaque(k, why))
    est.prior_restrictions = (e, th) -> begin
        M = set_all_parameters_value(ws, e, th)
        M.params = _col(Float64.(solve(e, th)[4]))      # dynare_resolve's M_.params (a steady-state file may update them)
        oo = ws.oo_
        full = Ref{Any}(nothing)
        function rules()
            if full[] === nothing
                tmp = MStruct(["dr" => deepcopy(get(ws.oo_, "dr", MStruct()))])
                _store_dr_estimation!(tmp, e.model, first_order(e.model; params=model_params(e, th), qz_criterium=e.options["qz_criterium"], loglinear=e.options["loglinear"]))
                full[] = tmp.dr
            end
            full[]
        end
        dr = DynareOpaque("dr", "a field that is not built", Dict{String,Function}(f => (() -> rules()[f]) for f in
             ("ys", "ghx", "ghu", "state_var", "order_var", "inv_order_var", "restrict_var_list", "restrict_columns", "eigval", "sdim", "edim", "gx", "Gy")))
        out = mcall(I, name, Any[M, dr, oo.steady_state, get(oo, "exo_steady_state", zeros(0, 0)), get(oo, "exo_det_steady_state", zeros(0, 0)),
                                 O, g("dataset_", _EST_WHY), g("dataset_info", _EST_WHY)], 1, sc)
        v = out isa AbstractVector ? (isempty(out) ? merr("$name: the routine returned no value") : out[1]) : out
        Float64(v isa AbstractArray ? only(v) : v)
    end
    est
end

"""
prior_posterior_statistics('prior', ...) with options_.smoother (prior_posterior_statistics.m, _core.m, pm3.m): `options_.prior_draws` draws
of dprior's draw() (`prior_draw_dynare` on the run's stream, bounds prior_bounds(prior_trunc)), each redrawn (up to 1000 tries) until
evaluate_posterior_kernel is finite (dsge_likelihood with the prior bounds), then the smoother at every draw and pm3's statistics of the
variables of options_.varlist (all original endogenous variables, sorted, when empty) written to oo_ as the posterior ones are.
"""
function _prior_statistics_smoother!(ws, oo::MStruct, O::MStruct)
    e = get(ws.state, :est_last, nothing)
    e === nothing && _unsup("prior_posterior_statistics('prior', ...) before an estimation", "function")
    est = e.est
    B = Int(_num_of(get(O, "prior_draws", 10000.0)))
    lb, ub = prior_bounds(est.prior, est.options["prior_trunc"])
    rng = dynare_rng(ws)
    P = Matrix{Float64}(undef, B, est.n)
    for b in 1:B
        iter = 1
        x = Float64[]
        logpo = NaN; first = true
        while (first || isinf(logpo)) && iter < 1000
            first = false
            x = prior_draw_dynare(est.prior, lb, ub, rng)
            logpo = -_dsge_likelihood(est, x; bounds=(lb, ub))[1]
            iter += 1
        end
        iter == 1000 && print("\nprior_posterior_statistics: unable to get a valid draw in 1000 tries. Giving up.")
        P[b, :] = x
    end
    ws.state[:prior_statistics_draws] = P
    vl = get(O, "varlist", nothing)
    names = vl isa Cell ? String[String(v) for v in vl.items] : vl isa AbstractVector ? String.(vl) : String[]
    isempty(names) && (names = sort(orig_endo_names(est.model)))
    sk = _smoother_kwargs(ws; full=false)
    for k in (:filtered_vars, :filter_covariance, :smoothed_state_uncertainty, :filter_step_ahead, :occbin)
        delete!(sk, k)
    end
    pss = posterior_smoother_statistics(est; params=P, var_list=names, smoother=true, filtered_vars=false, filter_step_ahead=Int[], sk...)
    store_smoother_statistics!(oo, pss)
    oo
end
