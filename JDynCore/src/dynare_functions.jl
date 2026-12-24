# Dynare functions that .mod files call from their MATLAB lines (ports of the calling conventions; the computations are JDyn's own):
#
#     y_ = simult_(M_, options_, y0, dr, ex_, iorder)                                  matlab/simult_.m
#     y = irf(M_, options_, dr, e1, long, drop, replic, iorder)                        matlab/stochastic_solver/irf.m
#     forecast = forecasts.run(var_list, M_, options_, oo_, task [, dataset_info])     matlab/+forecasts/run.m
#     [CheckCO, minns, minSYS] = identification.get_minimal_state_representation(SYS [, derivs_flag])
#     [hptrend, hpcycle] = sample_hp_filter(y [, s])
#     oo_ = occbin.unpack_simulations(M_, oo_, options_)
#     ds = <fname>.epilogue_dynamic(params, ds)      ds = <fname>.epilogue_static(params, ds)
#     [x, u] = lyapunov_symm(a, b, fixed_point_tol, qz_criterium, complex_threshold [, method, debug])
#     [autocov, autocor] = sample_autocovariance(data, q)      y = k_order_simul(order, nstatic, ..., dr, pruning)     (MEX)
#     dyntable(options_, title, headers, labels, values, label_width, val_width, val_precis [, optional_header])
#     dr = mult_elimination(varlist, M_, options_, oo_)     residuals = perfect_foresight_problem(y, y0, yT, exo_simul, params, steady_state, periods, M_, options_)
#     value = evaluate_planner_objective(M_, options_, oo_)
#     search(variablename [, 'withparamvalues'])                                       cli/search.m
#
# As in Dynare the inputs are the arguments (a modified copy of M_, options_ or oo_.dr counts), not the workspace.

_df_opt(O, k, d) = (O isa MStruct && haskey(O, k) && !(O[k] isa AbstractArray && isempty(O[k]))) ? O[k] : d
_df_flag(O, k) = (v = _df_opt(O, k, false); v isa AbstractArray ? all(!=(0), v) : v == true || v == 1)
_df_int(O, k, d) = Int(scalar(_df_opt(O, k, d), "options_.$k"))
function _df_struct(a, i, what, name)
    a[i] isa MStruct || merr("$what: $name must be a struct")
    a[i]
end
"The endogenous variables of an M_ argument: M_ may be another model's (loaded from its _results.mat file)."
_df_names(Marg, k) = haskey(Marg, k) && Marg[k] isa Cell ? String[String(x) for x in Marg[k].items] : nothing
_df_same_model(m, Marg) = (v = _df_names(Marg, "endo_names"); v === nothing || v == m.endo_names)
"dr.ys as simult_ uses it: in logs under options_.loglinear unless options_.logged_steady_state says that it is already."
function _df_logged_ys!(dr, m, O)
    (_df_flag(O, "loglinear") && !_df_flag(O, "logged_steady_state")) || return dr
    mask = log_mask(m)
    dr["ys"] = copy(dr["ys"])
    dr["ys"][mask] = _merge_log.(dr["ys"][mask])
    dr
end
_merge_log(x) = x < 0 ? merr("simult_: the steady state of a logged variable is negative") : _glog_scalar(x)
_glog_scalar(x) = log(x)

# ---------------------------------------------------------------------------------------------------- simult_
"""
simult_.m: the path of the endogenous variables (declaration order, one column per period, the first being `y0`) under the shocks `ex_`
(one row per period) and the decision rules `dr`, at approximation order `iorder`, with options_.pruning.
"""
function _df_simult(m::Model, Marg::MStruct, O::MStruct, y0, drs::MStruct, ex, iorder::Int)
    same = _df_same_model(m, Marg)
    n = same ? m.n_endo : length(Marg["endo_names"].items)
    nx = same ? m.n_exo : Int(scalar(Marg["exo_nbr"], "M_.exo_nbr"))
    T = size(ex, 1)
    ml = Int(scalar(_df_opt(Marg, "maximum_lag", Float64(m.info["maximum_lag"])), "M_.maximum_lag"))
    size(ex, 2) == nx || T == 0 || merr("simult_: ex_ has $(size(ex, 2)) columns, the model has $nx exogenous variables")
    y0 = Float64.(vec(farr(y0)))
    length(y0) == n || merr("simult_: y0 has $(length(y0)) elements, the model has $n endogenous variables")
    same || !_df_flag(O, "loglinear") || throw(Unsupported("simult_ with options_.loglinear and the M_ of another model", "function"))
    dr = _df_logged_ys!(_dr_dict(drs, same ? m : nothing), m, O)
    same || (dr["_counts"] = NamedTuple(Symbol(k) => Int(scalar(Marg[k], k)) for k in ("nstatic", "npred", "nboth", "nfwrd")))
    pruning = _df_flag(O, "pruning")
    if iorder > 3 || (iorder == 3 && !pruning)
        _df_int(O, "order", 2.0) == iorder ||
            merr("The k_order_simul routine requires the specified approximation order to be consistent with the one used for computing the decision rules")
        return hcat(y0, permutedims(simulate(dr, ex; order=iorder, pruning=pruning, y0=y0)))
    end
    1 <= iorder <= 3 || merr("simult_: order $iorder")
    need = iorder == 1 ? ("ghx", "ghu") : iorder == 2 ? ("ghxx", "ghxu", "ghuu", "ghs2") : ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")
    for k in need
        haskey(dr, k) || merr("Reference to non-existent field '$k'.")
    end
    cols = T + ml                                             # y_ = zeros(size(y0,1), iter+M_.maximum_lag); y_(:,1) = y0
    if iorder == 1 && isempty(dr["ghx"]) && !isempty(dr["ghu"])        # purely forward: every column is ghu*ex_(i,:)'
        cols == T || merr("simult_: nonconformant assignment (a purely forward-looking model with maximum_lag = $ml)")
        return permutedims(simulate(dr, ex; order=1, pruning=false, y0=copy(dr["ys"])))
    end
    cols >= 1 || return zeros(n, 0)
    u = cols - 1 <= T ? ex[1:cols-1, :] : merr("simult_: Index exceeds matrix dimensions (ex_)")
    hcat(y0, permutedims(simulate(dr, u; order=iorder, pruning=pruning, y0=y0)))
end

# ---------------------------------------------------------------------------------------------------- irf
"""
irf.m: the response of every endogenous variable (declaration order, `n x long`) to the shock `e1` in the first period, at order 1 around the steady state, above it as
the mean over `replic` pairs of simulations with and without `e1` after `drop` periods. `randn(r, c)` draws as the MATLAB line itself would.
"""
function _df_irf(m::Model, Marg::MStruct, O::MStruct, drs::MStruct, e1, long::Int, drop::Int, replic::Int, iorder::Int, randn_)
    n, nx = m.n_endo, m.n_exo
    _df_same_model(m, Marg) || throw(Unsupported("irf with the M_ of another model", "function"))
    e1 = Float64.(vec(farr(e1)))
    length(e1) == nx || merr("irf: e1 has $(length(e1)) elements, the model has $nx exogenous variables")
    if _df_flag(O, "loglinear") && !_df_flag(O, "logged_steady_state")
        ys = Float64.(vec(farr(drs["ys"]))); mask = log_mask(m)
        ys[mask] = _merge_log.(ys[mask])
        drs, O = copy(drs), copy(O)
        drs["ys"] = reshape(ys, :, 1); O["logged_steady_state"] = 1.0
    end
    ys = Float64.(vec(farr(drs["ys"])))
    ml = Int(scalar(_df_opt(Marg, "maximum_lag", Float64(m.info["maximum_lag"])), "M_.maximum_lag"))
    y0 = reshape(ml >= 1 ? ys : zeros(n), :, 1)               # zeros: unused values for purely forward models
    iorder != 1 && _df_flag(Marg, "hessian_eq_zero") && (iorder = 1)
    if iorder == 1
        ex = zeros(long, nx)
        ex[1, :] = e1
        return _df_simult(m, Marg, O, y0, drs, ex, 1)[:, ml+1:end] .- ys
    end
    S = Matrix{Float64}(farr(Marg["Sigma_e"]))
    iv = findall(!=(0), diag(S))
    F = cholesky(Symmetric(S[iv, iv]); check=false)
    issuccess(F) || merr("chol: input matrix must be positive definite")
    C = Matrix(F.U)
    y = zeros(n, long)
    ex1 = zeros(long + drop, nx)
    for _ in 1:replic
        ex1[:, iv] = randn_(long + drop, length(iv)) * C
        ex2 = copy(ex1)
        ex2[drop+1, :] .+= e1
        y1 = _df_simult(m, Marg, O, y0, drs, ex1, iorder)
        y2 = _df_simult(m, Marg, O, y0, drs, ex2, iorder)
        y .+= y2[:, ml+drop+1:end] .- y1[:, ml+drop+1:end]
    end
    y ./ replic
end

# ---------------------------------------------------------------------------------------------------- forecasts.run
function _df_series_end(S, v)
    haskey(S, v) || merr("Reference to non-existent field '$v'.")
    x = farr(S[v])
    isempty(x) ? merr("Index exceeds matrix dimensions.") : Float64(x[end])
end
"""
forecasts/run.m on the arguments given. `task` 'simul' starts from M_.endo_histval (or the steady state), 'smoother' from the last smoothed values,
less the smoother's constant and trend; the trend of the observed variables is added back to the mean.
"""
function _df_forecast(ws, vl, Marg::MStruct, O::MStruct, oo::MStruct, task::AbstractString, info)
    m = ws.model
    (haskey(oo, "dr") && oo["dr"] isa MStruct && haskey(oo["dr"], "ghx")) ||
        merr("forecasts.run: the decision rules have not been computed. Did you forget a stoch_simul-command?")
    prefilter = _df_flag(O, "prefilter")
    prefilter && info === nothing && merr("forecasts.run: The prefiltering option is not allowed without providing a dataset")
    prefilter && throw(Unsupported("forecasts.run with prefilter called from a MATLAB line (the forecast option of estimation does it)", "function"))
    order, pruning, loglinear = _df_int(O, "order", 2.0), _df_flag(O, "pruning"), _df_flag(O, "loglinear")
    n_exo_det(m) > 0 && throw(Unsupported("forecasts.run called from a MATLAB line in a model with varexo_det (the forecast command does it)", "function"))
    _df_int(Marg, "maximum_lag", 1.0) <= 1 || throw(Unsupported("forecasts.run with maximum_lag > 1", "function"))
    vl = isempty(vl) ? m.endo_names[1:orig_endo_nbr(m)] : vl
    for v in vl
        haskey(m.ie, v) || merr("$v isn't an endogenous variable")
    end
    dr = _dr_dict(oo["dr"], m)
    ys = dr["ys"]
    mask = log_mask(m)
    trend = zeros(length(vl), 0)
    if task == "simul"
        horizon = _df_int(O, "periods", 0.0); horizon == 0 && (horizon = 5)
        hv = _df_opt(Marg, "endo_histval", nothing)
        y0 = if hv === nothing
            y = copy(ys); loglinear && !_df_flag(O, "logged_steady_state") && (y[mask] = log.(y[mask])); y
        else
            h = Float64.(farr(hv)[:, end]); loglinear ? _log_histval(m, h) : h
        end
    elseif task == "smoother"
        horizon = _df_int(O, "forecast", 0.0)
        fo = _df_opt(O, "first_obs", 1.0); fo isa AbstractArray && (fo = first(fo))
        first_obs = fo isa Real && isnan(fo) ? 1 : Int(scalar(fo, "options_.first_obs"))
        sv = _df_opt(oo, "SmoothedVariables", nothing); sv isa MStruct || merr("Reference to non-existent field 'SmoothedVariables'.")
        haskey(sv, "Mean") && (sv = sv["Mean"])
        sm = _df_opt(oo, "Smoother", MStruct())
        cst, trd = _df_opt(sm, "Constant", MStruct()), _df_opt(sm, "Trend", MStruct())
        y0 = zeros(m.n_endo)
        for (i, v) in enumerate(m.endo_names)
            y0[i] = _df_series_end(sv, v)
            haskey(cst, v) && (y0[i] = y0[i] - _df_series_end(cst, v) + (loglinear && mask[i] ? log(ys[i]) : ys[i]))
            haskey(trd, v) && (y0[i] -= _df_series_end(trd, v))
        end
        if haskey(sm, "TrendCoeffs")
            tc = Float64.(vec(farr(sm["TrendCoeffs"])))
            obs = [v for v in m.varobs if v in vl]
            if !isempty(obs)
                gend = _df_opt(O, "nobs", NaN); gend = Float64(gend isa AbstractArray ? last(gend) : gend)
                isnan(gend) && (gend = Float64(length(farr(sv[m.endo_names[1]]))))
                trend = zeros(length(vl), horizon + 1)
                for v in obs
                    c = tc[length(tc) == m.n_endo ? m.ie[v] : findfirst(==(v), m.varobs)]
                    k = findfirst(==(v), vl)
                    trend[k, :] = c .* (first_obs + gend - 1 .+ (0:horizon))
                end
            end
        end
    else
        merr("Wrong flag value")
    end
    H = haskey(Marg, "H") ? Matrix{Float64}(farr(Marg["H"])) : zeros(0, 0)
    np = length(m.varobs); size(H) == (np, np) || (H = me_H(m, m.varobs))
    _df_logged_ys!(dr, m, O)
    res = _forecast_simul(dr, y0, vl, m; periods=horizon, conf_sig=Float64(scalar(_df_opt(_df_opt(O, "forecasts", MStruct()), "conf_sig", 0.9), "conf_sig")),
                          order=order, pruning=pruning, Sigma_e=Matrix{Float64}(farr(Marg["Sigma_e"])), H=H, varobs=m.varobs,
                          replic=_df_int(O, "forecast_replic", 1000.0), draws=nothing, me_draws=nothing, rng=dynare_rng(ws), max_lag=1, xd=nothing)
    if any(!iszero, trend)
        bands = !dynare_bug("forecast-hpd-bands-trend", _model_replicate_bugs(m))          # Dynare adds the trend to the mean only
        for (k, v) in enumerate(vl), D in (res.Mean, (bands ? (res.HPDinf, res.HPDsup, res.HPDinf_ME, res.HPDsup_ME) : ())...)
            D !== nothing && haskey(D, v) && (D[v] .+= trend[k, 2:end])
        end
    end
    _figs_on(ws) && !_df_flag(O, "nograph") && _emit_figures!(ws, collect(Figure, forecast_figures(m, res)))
    forecast_struct(res)
end

# ---------------------------------------------------------------------------------------------------- dyntable, mult_elimination
_df_strings(c) = c isa Cell ? String[String(x) for x in vec(c.items)] : c isa AbstractString ? [String(c)] : throw(Unsupported("a cell array of names is expected", "function"))
"""
dyntable.m: a table of `values` with row and column names, printed unless options_.noprint.
"""
function _df_dyntable(O::MStruct, title, headers, labels, values, label_width, val_width, val_precis::Int, optional_header=nothing)
    _df_flag(O, "noprint") && return
    H, L = _df_strings(headers), _df_strings(labels)
    V = Matrix{Float64}(values)
    lw = maximum(length, vcat(H[1:1], L); init=0) + 2
    label_width === nothing || (lw = max(lw, label_width))
    fin = filter(isfinite, V)
    vl = isempty(fin) ? 4 : max(ceil(Int, max(log10(maximum(abs, fin)), -400.0)), 1) + val_precis + 1
    any(<(0), V) && (vl += 1)
    vw = max(maximum(length, H[2:end]; init=0), vl) + 2
    val_width === nothing || (vw = max(vw, val_width))
    cell(x) = lpad(isfinite(x) ? Printf.format(Printf.Format("%.$(val_precis)f"), x) : isnan(x) ? "NaN" : x > 0 ? "Inf" : "-Inf", vw)
    isempty(title) || print("\n\n", title, "\n")
    optional_header === nothing || println(optional_header)
    isempty(H) || println(rpad(H[1], lw), join(lpad(h, vw) for h in H[2:end]))
    for i in axes(V, 1)
        println(rpad(L[i], lw), join(cell(x) for x in view(V, i, :)))
    end
end
"""
optimal_policy/mult_elimination.m: the decision rules of a Ramsey model without the lagged multipliers (M1 to M4 on the other states of t-1 and t-2
and on the shocks of t and t-1), added to a copy of oo_.dr.
"""
function _df_mult_elimination(varlist, Marg::MStruct, O::MStruct, oo::MStruct)
    dr = deepcopy(oo["dr"])
    ns, np = _df_int(Marg, "nstatic", 0.0), _df_int(Marg, "nspred", 0.0)
    ov = Int.(vec(farr(dr["order_var"])))
    names = String[String(x) for x in Marg["endo_names"].items]; exo = String[String(x) for x in Marg["exo_names"].items]
    states = names[ov[ns .+ (1:np)]]
    il = findall(startswith("MULT_"), states); nil = setdiff(1:np, il)
    m, nm = length(il), length(nil)
    ghx, ghu = Matrix{Float64}(farr(dr["ghx"])), Matrix{Float64}(farr(dr["ghu"]))
    AA1, AA2 = ghx[:, nil], ghx[:, il]
    S, B = ghx[ns .+ (1:np), :], ghu[ns .+ (1:np), :]
    F1 = qr(vcat(S[nil, il], S[il, il]))
    Q1 = Matrix(F1.Q * Matrix{Float64}(I, np, np))
    n1 = count(>(1e-8), abs.(diag(F1.R)))
    Q12, Q22 = Q1[1:nm, n1+1:end], Q1[nm .+ (1:m), n1+1:end]
    F2 = qr(permutedims(Q22), ColumnNorm())
    k = size(Q22, 2)
    Q2 = Matrix(F2.Q * Matrix{Float64}(I, k, k))
    n2 = count(>(1e-8), abs.(diag(F2.R)))
    E2 = Matrix{Float64}(I, m, m)[:, F2.p]
    W = inv(F2.R[1:n2, 1:n2]) * Q2[:, 1:n2]'
    part(X) = AA2 * E2 * vcat(W * X, zeros(m - n2, size(X, 2)))
    QA = [Q12' Q22']
    M1 = AA1 - part(Matrix(Q12'))
    M2 = part(QA * vcat(S[nil, nil], S[il, nil]))
    M4 = part(QA * vcat(B[nil, :], B[il, :]))
    dr["M1"] = ret(M1); dr["M2"] = ret(M2); dr["M3"] = ret(ghu); dr["M4"] = ret(M4)
    vl = _df_strings(varlist)
    if !isempty(vl) && !_df_flag(O, "noprint")
        rows = Int[something(findfirst(==(v), names[ov]), 0) for v in vl]
        any(iszero, rows) && merr("mult_elimination: unknown variable in varlist")
        labels = vcat(states[nil] .* "(-1)", states[nil] .* "(-2)", exo, exo .* "(-1)")
        _df_dyntable(O, "ELIMINATION OF THE MULTIPLIERS", Cell(Any[vcat("Variables", vl)...]), Cell(Any[labels...]),
                     permutedims([M1[rows, :] M2[rows, :] ghu[rows, :] M4[rows, :]]), 3, 10, 6)
        println()
    end
    dr
end

# ---------------------------------------------------------------------------------------------------- perfect_foresight_problem
"`residuals = perfect_foresight_problem(y, y0, yT, exo_simul, params, steady_state, periods, M_, options_)`: the stacked residuals (a MEX file in Dynare)."
function _df_pf_problem(m::Model, y, y0, yT, exo::Matrix{Float64}, params, ss, periods::Int)
    n = m.n_endo
    length(y) == n * periods || merr("The Y vector should be of length M_.endo_nbr*periods")
    (length(y0) == n && length(yT) == n) || merr("The y0 and yT vectors should be of length M_.endo_nbr")
    ml = Int(m.info["maximum_lag"])
    size(exo, 1) >= periods + ml || merr("exo_path should be a double precision matrix with at least periods+M_.maximum_lag rows")
    Y = hcat(y0, reshape(y, n, periods), yT)
    out = zeros(n, periods)
    for t in 1:periods
        out[:, t] = dynamic_resid(m, vec(Y[:, t:t+2]), exo[t+ml, :], params, ss)
    end
    reshape(out, :, 1)
end

# ---------------------------------------------------------------------------------------------------- registration
"The sums of sample_autocovariance.m: g[l+1] = sum over t of d[t+q] d[t+q-l]."
function _acov_sums(d::Vector{Float64}, q::Int)
    g = zeros(q + 1)
    @inbounds for t in 1:length(d)-q, l in 0:q
        g[l+1] += d[t+q] * d[t+q-l]
    end
    g
end
const _LYAPUNOV_A = Ref{Matrix{Float64}}(zeros(0, 0))
function _register_dynare_functions!()
    bi!("simult_") do I, a, nout
        length(a) == 6 || merr("Invalid call to simult_")
        ws = _pfo_ws(I)
        M, O, dr = _df_struct(a, 1, "simult_", "M_"), _df_struct(a, 2, "simult_", "options_"), _df_struct(a, 4, "simult_", "dr")
        ret(_df_simult(ws.model, M, O, a[3], dr, Matrix{Float64}(farr(a[5])), Int(scalar(a[6], "iorder"))))
    end
    bi!("irf") do I, a, nout
        length(a) == 8 || merr("Invalid call to irf")
        M, O, dr = _df_struct(a, 1, "irf", "M_"), _df_struct(a, 2, "irf", "options_"), _df_struct(a, 3, "irf", "dr")
        k = [Int(scalar(a[i], s)) for (i, s) in ((5, "long"), (6, "drop"), (7, "replic"), (8, "iorder"))]
        draw(r, c) = (x = BUILTINS["randn"](I, Any[Float64(r), Float64(c)], 1); Matrix{Float64}(farr(x isa Vector{Any} ? x[1] : x)))
        ret(_df_irf(_pfo_ws(I).model, M, O, dr, a[4], k..., draw))
    end
    bi!("sample_hp_filter") do I, a, nout
        _nargs(a, 1, 2, "sample_hp_filter")
        y = Matrix{Float64}(farr(a[1]))
        s = length(a) < 2 || isempty(farr(a[2])) ? 1600.0 : Float64(scalar(a[2], "s"))
        t, c = hp_filter(y, s)
        Any[ret(t), ret(c)][1:max(nout, 1)]
    end
    bi!("sample_autocovariance") do I, a, nout
        _nargs(a, 2, 2, "sample_autocovariance")
        d, q = Float64.(vec(farr(a[1]))), Int(scalar(a[2], "q"))
        n = length(d) - q
        mu = BUILTINS["mean"](I, Any[reshape(d, :, 1)], 1)
        d .-= Float64(scalar(mu isa Vector{Any} ? mu[1] : mu, "mean"))
        g = _acov_sums(d, q)
        g ./= n
        Any[ret(reshape(g, :, 1)), ret(reshape(g ./ g[1], :, 1))][1:max(nout, 1)]
    end
    bi!("k_order_simul") do I, a, nout                      # the MEX file simult_.m calls (Dynare's Fortran, in libjdyn_mex)
        length(a) == 11 && nout <= 1 || merr("k_order_simul: Must have exactly 11 inputs and 1 output")
        for i in 1:6
            (a[i] isa Real || a[i] isa AbstractArray && length(a[i]) == 1) || merr("k_order_simul: argument $i must be a scalar")
        end
        a[10] isa MStruct || merr("k_order_simul: dr must be a struct")
        order, pruning = Int(scalar(a[1], "order")), truth(a[11])
        D = pruning ? get(a[10], "pruning", nothing) : a[10]
        D isa MStruct || merr("k_order_simul: dr.pruning is not allocated")
        g = Dict{String,Any}()
        for i in (pruning ? 1 : 0):order
            haskey(D, "g_$i") || merr("k_order_simul: g_$i is not allocated in dr")
            g["g_$i"] = Matrix{Float64}(farr(D["g_$i"]))
        end
        ret(mex_call("k_order_simul", 1, (Float64(scalar(a[i], "argument $i")) for i in 1:6)..., Float64.(vec(farr(a[7]))), Matrix{Float64}(farr(a[8])),
                     Float64.(vec(farr(a[9]))), pruning ? Dict{String,Any}("pruning" => g) : g, pruning)[1])
    end
    bi!("lyapunov_symm") do I, a, nout
        _nargs(a, 5, 7, "lyapunov_symm")
        A, B = Matrix{Float64}(farr(a[1])), Matrix{Float64}(farr(a[2]))
        method = length(a) < 6 || isempty(farr(a[6])) ? 0 : Int(scalar(a[6], "method"))
        isempty(farr(a[4])) && merr("lyapunov_symm: qz_criterium is empty")
        kw = (qz_criterium=Float64(scalar(a[4], "qz_criterium")), complex_threshold=Float64(scalar(a[5], "lyapunov_complex_threshold")))
        method in (0, 1, 2, 3) || throw(Unsupported("lyapunov_symm with method = $method", "function"))
        # 1 keeps the Schur decomposition of `a` for the calls with 2: recomputing it from the same `a` gives the same numbers
        method == 1 && (_LYAPUNOV_A[] = copy(A))
        method == 2 && A != _LYAPUNOV_A[] && throw(Unsupported("lyapunov_symm with method = 2 and another matrix than in the call with method = 1", "function"))
        if method == 3
            nout > 1 && throw(Unsupported("the second output of lyapunov_symm with method = 3", "function"))
            return ret(_lyapunov_fixed_point(_need_host(I).model, A, B; tol=Float64(scalar(a[3], "lyapunov_fixed_point_tol")), kw...))
        end
        x, u = lyapunov_symm(A, B; kw...)
        Any[ret(x), ret(u)][1:max(nout, 1)]
    end
    driver_forecast = get(PKG_FUNCS, "forecasts.run", nothing)
    PKG_FUNCS["forecasts.run"] = function (I, a, nout)
        _in_driver(I) && driver_forecast !== nothing && return driver_forecast(I, a, nout)
        5 <= length(a) <= 6 || merr("Invalid call to forecasts.run")
        ws = _pfo_ws(I)
        v = a[1]
        vl = v isa Cell ? String[String(x) for x in v.items] : v isa AbstractString ? (isempty(v) ? String[] : [String(v)]) : String[]
        info = length(a) == 6 && a[6] isa MStruct ? a[6] : nothing
        Any[_df_forecast(ws, vl, _df_struct(a, 2, "forecasts.run", "M_"), _df_struct(a, 3, "forecasts.run", "options_"), _df_struct(a, 4, "forecasts.run", "oo_"), String(a[5]), info)]
    end
    PKG_FUNCS["identification.get_minimal_state_representation"] = function (I, a, nout)
        _nargs(a, 1, 2, "identification.get_minimal_state_representation")
        S = _df_struct(a, 1, "get_minimal_state_representation", "SYS")
        derivs = length(a) > 1 && truth(a[2])
        SYS = Dict{Symbol,Any}(k => Matrix{Float64}(farr(S[String(k)])) for k in (:A, :B, :C, :D))
        derivs && for k in (:dA, :dB, :dC, :dD); SYS[k] = Float64.(S[String(k)]); end
        ok, n, R = _id_minimal_state(SYS, derivs)
        out = MStruct()
        if ok
            for k in (derivs ? (:A, :B, :C, :D, :dA, :dB, :dC, :dD) : (:A, :B, :C, :D)); out[String(k)] = ndims(R[k]) == 3 ? R[k] : ret(R[k]); end
        end
        Any[ok ? 1.0 : 0.0, ok ? Float64(n) : zeros(0, 0), out][1:max(nout, 1)]
    end
    PKG_FUNCS["occbin.unpack_simulations"] = function (I, a, nout)
        length(a) == 3 || merr("Invalid call to occbin.unpack_simulations")
        M, oo, O = _df_struct(a, 1, "unpack_simulations", "M_"), deepcopy(_df_struct(a, 2, "unpack_simulations", "oo_")), a[3]
        occ = oo["occbin"]; sim = occ["simul"]
        L, P, ys = farr(sim["linear"]), farr(sim["piecewise"]), vec(farr(sim["ys"]))
        endo = String[String(x) for x in M["endo_names"].items]; exo = String[String(x) for x in M["exo_names"].items]
        sub(k) = (haskey(occ, k) && occ[k] isa MStruct || (occ[k] = MStruct()); occ[k])
        for (i, v) in enumerate(endo)
            sub("endo_linear")[v] = ret(L[:, i:i]); sub("endo_piecewise")[v] = ret(P[:, i:i]); sub("endo_ss")[v] = Float64(ys[i])
        end
        np = length(farr(sim["exo_pos"]))
        if np > 0
            SH = O isa MStruct ? _getpath(O, "occbin.simul.SHOCKS", nothing) : nothing
            SH === nothing && haskey(sim, "shocks_sequence") && (SH = sim["shocks_sequence"])      # occbin.solver stores options_.occbin.simul.SHOCKS there
            SH === nothing && throw(Unsupported("occbin.unpack_simulations: options_.occbin.simul.SHOCKS is not known to JDyn", "results"))
            for i in 1:np; sub("exo")[exo[i]] = ret(farr(SH)[:, i:i]); end
        end
        Any[oo]
    end
    for (nm, dyn) in (("*.epilogue_dynamic", true), ("*.epilogue_static", false))
        PKG_FUNCS[nm] = function (I, a, nout)
            length(a) == 2 && a[2] isa MDseries || merr("Invalid call to $(nm[3:end])")
            ws = _pfo_ws(I)
            m = ws.model
            e = _df_epilogue(ws)
            p, ds = Float64.(vec(farr(a[1]))), copy_ds(a[2])
            series = Dict{String,Vector{Float64}}(v => ds.data[:, j] for (j, v) in enumerate(ds.name))
            nms = copy(ds.name)
            S = dyn ? epilogue_dynamic(e, series; params=p, replicate_dynare_bugs=_optb(ws, "replicate_dynare_bugs", false), order=nms) : epilogue_static(e, series; params=p)
            for d in unique(String[d.name for d in e.defs])
                j = findfirst(==(d), ds.name)
                haskey(S, d) || continue
                if j === nothing
                    ds = ds_merge(ds, MDseries(reshape(S[d], :, 1), [d], [name2tex(d)], ds.dates, [""], Pair{String,Vector{Any}}[]))
                else
                    ds.data[:, j] = S[d]
                end
            end
            if dyn && ds.name != nms
                k = [findfirst(==(v), ds.name) for v in nms]
                ds.data = ds.data[:, k]; ds.name = ds.name[k]; ds.tex = ds.tex[k]; ds.ops = ds.ops[k]
            end
            Any[ds]
        end
    end
    bi!("dyntable") do I, a, nout
        8 <= length(a) <= 9 || merr("Invalid call to dyntable")
        wid(x) = x isa AbstractArray && isempty(x) ? nothing : Int(scalar(x, "width"))
        ttl = a[2] isa AbstractString ? String(a[2]) : ""
        _df_dyntable(_df_struct(a, 1, "dyntable", "options_"), ttl, a[3], a[4], farr(a[5]), wid(a[6]), wid(a[7]), Int(scalar(a[8], "val_precis")),
                     length(a) == 9 ? a[9] : nothing)
        Any[]
    end
    bi!("mult_elimination") do I, a, nout
        length(a) == 4 || merr("Invalid call to mult_elimination")
        _df_mult_elimination(a[1], _df_struct(a, 2, "mult_elimination", "M_"), _df_struct(a, 3, "mult_elimination", "options_"), _df_struct(a, 4, "mult_elimination", "oo_"))
    end
    bi!("perfect_foresight_problem") do I, a, nout
        length(a) == 9 || merr("Must have 9 input arguments")
        nout > 1 && throw(Unsupported("the Jacobian output of perfect_foresight_problem", "function"))
        m = _pfo_ws(I).model
        _df_same_model(m, _df_struct(a, 8, "perfect_foresight_problem", "M_")) || throw(Unsupported("perfect_foresight_problem with the M_ of another model", "function"))
        v(i) = Float64.(vec(farr(a[i])))
        ret(_df_pf_problem(m, v(1), v(2), v(3), Matrix{Float64}(farr(a[4])), v(5), v(6), Int(scalar(a[7], "periods"))))
    end
    bi!("evaluate_planner_objective") do I, a, nout
        length(a) == 3 || merr("Invalid call to evaluate_planner_objective")
        ws = _pfo_ws(I)
        M, O, oo = _df_struct(a, 1, "evaluate_planner_objective", "M_"), _df_struct(a, 2, "evaluate_planner_objective", "options_"), _df_struct(a, 3, "evaluate_planner_objective", "oo_")
        _on_structs(I, ws, _own(ws, M), _own(ws, O), _own(ws, oo), "evaluate_planner_objective") do     # the workspace is as before afterwards
            evaluate_planner_objective!(ws)
            deepcopy(ws.oo_.planner_objective_value)
        end
    end
    bi!("search") do I, a, nout
        _df_search(I, a)
        Any[]
    end
    nothing
end
"The model's epilogue block, parsed once per run."
_df_epilogue(ws) = get!(ws.state, :epilogue_block) do
    epilogue(ws.model)
end

# ---------------------------------------------------------------------------------------------------- search
_df_tokens(s) = [m.match for m in eachmatch(r"[A-Za-z_]\w*", s)]
"The equations of the file as it is written: Dynare's <fname>/model/json/modfile-original.json (lhs, rhs)."
function _df_original_equations(m::Model)
    for d in (m.json_dir, joinpath(m.mod_dir, m.name, "model", "json"))
        f = joinpath(d, "modfile-original.json")
        isfile(f) && return [(String(e["lhs"]), String(e["rhs"])) for e in JSON.parsefile(f; dicttype=Dict{String,Any})["model"]]
    end
    nothing
end
"cli/search.m: print the equations where a variable appears, PAC and VAR expectation terms expanded, optionally with the parameters' values."
function _df_search(I, a)
    isempty(a) && merr("Provide endogenous variable name as first input argument.")
    h = _need_host(I); m = h.model
    eqs = _df_original_equations(m)
    eqs === nothing && merr("Please use the json option (See the Dynare invocation section in the reference manual).")
    a[1] isa AbstractString || merr("First input argument must be a string.")
    v = String(a[1])
    (haskey(m.ie, v) || haskey(m.ix, v)) || merr("There is no variable named $(v)!")
    vals = false
    if length(a) == 2
        a[2] isa AbstractString || merr("Second input argument must be a row character array.")
        a[2] == "withparamvalues" ? (vals = true) : merr("Unknown option $(a[2]).")
    end
    length(a) > 2 && merr("Too many input arguments.")
    S = try semi_M(m) catch; MStruct() end
    full = [(String(e["lhs"]), String(e["rhs"])) for e in get_or(m.raw, "model", Any[])]
    uses(e) = v in _df_tokens(e[1]) || v in _df_tokens(e[2]) ||                  # as written, or inside a VAR expectation (which has no equation of its own)
              any(nm -> occursin("var_expectation(model_name = $nm)", e[2]) && v in _df_tokens(_write_expectations(h, nm, "var", true)[1]),
                  _has(S, "var_expectation") ? keys(S["var_expectation"]) : String[])
    ids = findall(uses, eqs)
    # M_.mapping also lists the auxiliary equations: the one that defines a PAC expectation stands for the first equation where the term appears
    for (l, r) in full[length(eqs)+1:end]
        startswith(l, "pac_expectation_") && v in _df_tokens(r) || continue
        i = findfirst(e -> l in _df_tokens(e[2]), full)
        i === nothing || i > length(eqs) || push!(ids, i)
    end
    for (lhs, rhs) in eqs[ids]
        for (field, kind) in (("pac", "pac"), ("var_expectation", "var"))
            (_has(S, field) && occursin("$(kind)_expectation(", rhs)) || continue
            for nm in keys(S[field])
                call = "$(kind)_expectation(model_name = $nm)"
                occursin(call, rhs) || continue
                expr, g = _write_expectations(h, nm, kind, true)
                L = split(expr, "\n"); L[1] = " + " * L[1]
                txt = (kind == "pac" ? "\n\t + $g" : "") * join("\n\t" .* L)
                rhs = replace(rhs, "+" * call => txt)
            end
            break
        end
        if vals
            for p in unique(_df_tokens(lhs * " " * rhs))
                (haskey(m.ip, p) && !isnan(h.params[m.ip[p]])) || continue
                s = BUILTINS["num2str"](I, Any[h.params[m.ip[p]], 6.0], 1); s isa Vector && (s = s[1])
                rx = Regex("(?<!\\w)$(p)(?!\\w)")
                lhs, rhs = replace(lhs, rx => s), replace(rhs, rx => s)
            end
        end
        print("\n", lhs, " = ", rhs, ";\n")
    end
    println()
end
_register_dynare_functions!()

_to_mat(v::HostStruct) = _to_mat(snapshot(v))          # save(file, 'oo_')

"The options_ that MATLAB lines after the last command of the file would read: Dynare's defaults, the commands' options and the file's assignments."
function live_options(ws)
    h = ws.model.session === nothing ? HostOptions(MStruct(), Set{String}(), false) : ws.model.session.host.options
    r = h.results
    h.results = ws.options_
    try
        snapshot(h)
    finally
        h.results = r
    end
end
