# Results-layer glue of the parity2 batch (port of pydyn's second parity batch): functions MATLAB lines of a .mod file call and
# that need the workspace of the running `dynare()` session. Registered with the interpreter (PKG_FUNCS / bi!) as pac.jl and
# pf_functions.jl do; the workspace is found through `_pfo_ws(I)`.

# ---------------------------------------------------------------------------------------------- occbin.forecast
"The `occbin.simul` options of `options_` as `simulate` takes them (the same reading as `occbin_solver!`)."
function _p2_occbin_sim_kw(O::MStruct)
    occ_opts = _getpath(O, "occbin", MStruct())
    flat = occ_opts isa MStruct ? _flat_options(occ_opts) : Dict{String,Any}()
    kw = Dict{Symbol,Any}()
    for (key, (sym, T)) in _OCCBIN_MOD_OPTIONS
        haskey(flat, key) || continue
        v = flat[key]
        kw[sym] = T === Bool ? _asbool(v) : T === Int ? Int(round(_asnum(v))) : _asnum(v)
    end
    kw
end

"Runs `f(m, options)` with the parameters and the covariance matrix of an `M_` argument, and puts the model's own back."
function _p2_at_M(f, ws, Marg::MStruct, optarg)
    m = ws.model
    _df_same_model(m, Marg) || throw(Unsupported("occbin functions called with the M_ of another model", "function"))
    O = _pfo_options_struct(ws, optarg)
    p0, S0 = copy(m.params), copy(m.Sigma_e)
    try
        haskey(Marg, "params") && (m.params .= vec(farr(Marg["params"])))
        haskey(Marg, "Sigma_e") && (m.Sigma_e = Matrix{Float64}(farr(Marg["Sigma_e"])))
        f(m, O)
    finally
        m.params .= p0
        m.Sigma_e = S0
    end
end

"`[dr, out] = occbin.solver(M_, options_, dr, ys, exo_ys, exo_det_ys)` in the MATLAB lines of a .mod file."
function _p2_occbin_solver(I, a, nout)
    length(a) == 6 || merr("occbin.solver needs six arguments")
    _p2_at_M(_pfo_ws(I), _df_struct(a, 1, "occbin.solver", "M_"), a[2]) do m, O
        ob, r, sim, _ = try
            _occbin_simulation(m, O)
        catch e
            rethrow(_as_matlab_error(e))
        end
        oo = MStruct(); oo.dr = a[3] isa MStruct ? deepcopy(a[3]) : MStruct()
        _store_dr!(oo, as_dr(ob.ref), m.n_endo; sol=ob.ref)
        oo.dr.eigval = _eigcol(ob.ref.eigenvalues)
        ss = MStruct()                                       # the state space of every shock period, in declaration order (as Dynare's)
        if nout > 2
            r === nothing && return Any[oo.dr, sim, zeros(0, 0)]
            isempty(r.ss) && throw(Unsupported("the third output of occbin.solver with this obc_method", "function"))
            ss.T = cat((x[1] for x in r.ss)...; dims=3); ss.R = cat((x[2] for x in r.ss)...; dims=3); ss.C = reduce(hcat, (x[3] for x in r.ss))
        end
        Any[oo.dr, sim, ss][1:max(nout, 1)]
    end
end

const _OCC_SETUP_KEYS = vcat(["simul.$k" for k in ("periods", "curb_retrench", "maxit", "check_ahead_periods", "debug", "periodic_solution")],
    ["smoother.$k" for k in ("periods", "curb_retrench", "maxit", "check_ahead_periods", "debug", "periodic_solution", "inversion_filter")],
    ["likelihood.$k" for k in ("periods", "curb_retrench", "maxit", "check_ahead_periods", "periodic_solution", "max_number_of_iterations", "inversion_filter")], ["filter.use_relaxation"])
"`[M_, options_] = occbin.setup(M_, options_, options_occbin_)`: copies the options Dynare's setup.m copies and rebuilds SHOCKS and exo_pos."
function _p2_occbin_setup(I, a, nout)
    length(a) == 3 || merr("occbin.setup needs three arguments")
    ws = _cmd_ws(I, "occbin.setup")
    M = _df_struct(a, 1, "occbin.setup", "M_"); O = deepcopy(_df_struct(a, 2, "occbin.setup", "options_")); given = a[3]
    if given isa MStruct
        for key in _OCC_SETUP_KEYS
            v = _getpath(given, key, nothing)
            v === nothing || _setpath!(O, "occbin." * key, deepcopy(v))
        end
        for (key, v) in _flat_options(given)
            _occ_setup_forgotten(key) && _occ_setup_copies(ws.model, key) && _setpath!(O, "occbin." * key, deepcopy(v))
        end
    end
    if any(b -> get(b, "surprise", false) == true, get(ws.model.options, "shock_paths", Any[]))
        sh, pos = surprise_shocks(ws.model)
        _setpath!(O, "occbin.simul.SHOCKS", sh)
        _setpath!(O, "occbin.simul.exo_pos", _row(pos))
    end
    Any[M, O][1:max(nout, 1)]
end

"`irfs = occbin.irf(M_, oo_, options_)` in the MATLAB lines of a .mod file."
function _p2_occbin_irf(I, a, nout)
    length(a) == 3 || merr("occbin.irf needs three arguments")
    _p2_at_M((m, O) -> Any[_occbin_irf_struct(m, O, _df_struct(a, 2, "occbin.irf", "oo_"))], _pfo_ws(I), _df_struct(a, 1, "occbin.irf", "M_"), a[3])
end

_p2_empty(v) = v === nothing || (v isa AbstractArray && isempty(v)) || (v isa AbstractString && isempty(v))

function _p2_stat_struct(d::Dict{String,Dict{String,Matrix{Float64}}}, names)
    out = MStruct()
    for stat in OCCBIN_FORECAST_STATISTICS
        haskey(d, stat) || continue
        s = MStruct()
        for nm in names
            s[nm] = d[stat][nm]
        end
        out[stat] = s
    end
    out
end

"`[forecast, error_flag, yf] = occbin.forecast(options_, M_, dr, ys, exo_ys, exo_det_ys, horizon)` for the workspace's model at its current parameters."
function _p2_occbin_forecast(I, a, nout)
    length(a) == 7 || merr("occbin.forecast needs seven arguments")
    ws = _pfo_ws(I)
    a[2] isa MStruct || return _p2_occbin_forecast_at(ws, a, nout)
    try                                                # at the parameters and variances of the M_ passed
        _p2_at_M((m, O) -> _p2_occbin_forecast_at(ws, a, nout), ws, a[2], a[1])
    finally
        _model_to_M!(ws)
    end
end
function _p2_occbin_forecast_at(ws, a, nout)
    horizon = Int(round(scalar(a[7])))
    _model_to_M!(ws)                                   # while the file runs the model is the source of truth for M_.params / Sigma_e
    opts = _pfo_options_struct(ws, a[1])
    Mst = ws.M_
    m = ws.model
    _optb(ws, "loglinear", false) && throw(Unsupported("occbin.forecast with loglinear: Dynare 7.2 mixes the level model with log-linearised rules here (as occbin_solver)", "feature"))
    g(path, d) = (v = _getpath(opts, "occbin.forecast." * path, d); _p2_empty(v) ? d : v)
    eh = haskey(Mst, "endo_histval") ? Float64.(vec(farr(Mst["endo_histval"]))) : Float64[]
    isempty(eh) && merr("occbin.forecast: M_.endo_histval is empty (set the initial state first)")
    ys = Float64.(vec(farr(a[4])))
    replic = Int(round(Float64(scalar(g("replic", 0.0)))))
    sh = _getpath(opts, "occbin.forecast.SHOCKS0", nothing)
    shocks = nothing
    if sh isa Cell && !isempty(sh.items)
        nested = first(sh.items) isa Cell && length(sh.items) == 1 && first(sh.items).items[1] isa Cell ? first(sh.items) : sh
        shocks = [(String(c.items[1]), Float64.(vec(farr(c.items[2])))) for c in nested.items]
        # forecast.m counts the rows of the cell: of {{'e',..},{'u',..}}, a row, it takes the first shock only
        nested.shape[1] < length(shocks) && dynare_bug("occbin-forecast-row-cell", _optb(ws, "replicate_dynare_bugs", false)) && (shocks = shocks[1:nested.shape[1]])
    elseif sh isa AbstractArray && !isempty(sh)
        shocks = Float64.(sh)
    end
    ob = Occbin(m)
    if replic == 0 && any(st -> get(st, "surprise", false) == true, get(m.options, "shock_paths", Any[]))
        # forecast.m (replic = 0) leaves options_.occbin.simul.exo_pos at what occbin.setup put there, the columns of the surprise shocks. With fewer shocks than
        # the model has, the SHOCKS (all of them) do not fit and Dynare stops (noted: occbin-forecast-partial-shocks). Here the forecast takes all shocks of the model.
        pos = last(surprise_shocks(ob))
        _p2_empty(pos) || length(pos) == m.n_exo || info_once(m, "occbin.forecast: Dynare 7.2 stops here, because shocks(surprise) names only $(length(pos)) of the model's $(m.n_exo) shocks; the forecast goes on with all of them")
    end
    fr = _getpath(opts, "occbin.forecast.frcst_regimes", nothing)
    frcst = _is_regime_history(fr) && !(fr isa Union{Cell,SArray} && isempty(fr.items)) ? _regimes_from_struct(fr) : nothing
    kw = _p2_occbin_sim_kw(opts)
    for k in (:maxit, :check_ahead_periods, :periods)
        delete!(kw, k)
    end
    simopts = merge(Dict{Symbol,Any}(pairs(mod_options(ob))), kw)
    conf = _getpath(opts, "forecasts.conf_sig", 0.9)
    conf = _p2_empty(conf) ? 0.9 : Float64(scalar(conf))
    fc = occbin_forecast(ob, horizon; endo_histval=eh, shocks=shocks, frcst_regimes=frcst, replic=replic,
                         qmc=_asbool(g("qmc", false)), maxit=Int(round(Float64(scalar(g("maxit", 30.0))))),
                         check_ahead_periods=Int(round(Float64(scalar(g("check_ahead_periods", 30.0))))),
                         conf_sig=conf, sigma_e=Float64.(farr(Mst["Sigma_e"])), rng=dynare_rng(ws), simul_options=simopts)
    out = MStruct()
    if fc.yf === nothing                                   # replic = 0 and the simulation failed: Dynare returns forecast without the fields
        fc.replic == 0 && fc.error_flag != 0 && @warn "occbin.forecast: forecast simulation failed (error flag $(fc.error_flag))."
        return Any[out, Float64(fc.error_flag), zeros(0, 0)][1:max(nout, 1)]
    end
    out.linear = _p2_stat_struct(fc.linear, m.endo_names)
    out.piecewise = _p2_stat_struct(fc.piecewise, m.endo_names)
    if fc.replic == 0
        out.regimes = _regime_history_array(fc.regimes)
    else
        T = horizon
        items = Any[zeros(0, 0) for _ in 1:(fc.replic * T)]
        for (it, rh) in enumerate(fc.regimes)
            rh === nothing && continue
            c = _regime_structs(rh)
            for t in 1:T
                items[it+(t-1)*fc.replic] = c[t]
            end
        end
        out.regimes = Cell(items, (fc.replic, T))
    end
    err = fc.replic == 0 ? 0.0 : reshape(Float64.(fc.failed), :, 1)
    Any[out, err, fc.yf][1:max(nout, 1)]
end

# ---------------------------------------------------------------------------------------------- qmc_sequence (Dynare's mex file)
function _p2_qmc_sequence(I, a, nout)
    _nargs(a, 4, 5, "qmc_sequence")
    lu = length(a) > 4 ? (a[5] isa Real ? Float64(a[5]) : Float64.(farr(a[5]))) : nothing
    seq, seed = qmc_sequence(Int(scalar(a[1])), Int(scalar(a[2])), Int(scalar(a[3])), Int(scalar(a[4])), lu)
    Any[seq, Float64(seed)][1:max(nout, 1)]
end


# ---------------------------------------------------------------------------------------------- pruned_SS.pruned_state_space_system
"""
`pruned_SS.pruned_state_space_system(M_, options_, dr, indy, nlags, useautocorr, compute_derivs)` of Dynare 7.2: the moments fields of
the pruned state space of the control variables `indy` (all, in decision-rule order, when empty) at `options_.order` (1 to 3): `indx`,
`indy`, the state-space matrices `A, B, C, D, c, d, Varinov`, and `E_y`, `Var_y`, `Var_yi` (plus `Corr_y`, `Corr_yi` with `useautocorr`).
The parameter derivatives (`compute_derivs`) are not produced (refused).
"""
function _p2_pruned_state_space_system(II, a, nout)
    _nargs(a, 7, 7, "pruned_SS.pruned_state_space_system")
    M, opt, dr = a[1], a[2], a[3]
    (M isa MStruct && opt isa MStruct && dr isa MStruct) || throw(Unsupported("pruned_SS.pruned_state_space_system with M_, options_ and dr as structures is the only form implemented", "function"))
    ws = _pfo_ws(II)
    scalar(a[7]) == 0 || throw(Unsupported("pruned_SS.pruned_state_space_system with compute_derivs = 1 (the parameter derivatives of the pruned state space)", "function"))
    m = ws.model
    order = haskey(opt, "order") ? Int(scalar(opt.order)) : _opti(ws, "order", 2)
    nlags = Int(scalar(a[5]))
    order in 1:3 || throw(Unsupported("pruned_SS.pruned_state_space_system at order $order", "function"))
    o = _mom_options(m, Dict("order" => order, "pruning" => true, "ar" => nlags))
    qzc = get(opt, "qz_criterium", nothing)
    (qzc isa Real || (qzc isa AbstractArray && length(qzc) == 1)) && (o["qz_criterium"] = Float64(first(qzc)))
    Sigma = Matrix{Float64}(M.Sigma_e)
    dr = Dict{String,Any}(k => (k in ("ys", "order_var", "state_var", "inv_order_var", "ghs2") && dr[k] isa AbstractMatrix ? vec(dr[k]) : dr[k]) for k in keys(dr))
    R = Rules(m, dr)
    ivar_dr = isempty(a[4]) ? collect(1:R.n) : Int.(vec(farr(a[4])))          # indices in DR order
    ivar = R.order_var[ivar_dr]                                               # declaration indices; rows come back in DR order
    sysout = Dict{Symbol,Any}()
    if order == 1
        x = R.nspred
        hx, hu = R.ghx[R.index_states, :], R.ghu[R.index_states, :]
        gx, gu = R.ghx[ivar_dr, :], R.ghu[ivar_dr, :]
        Var_z, Schur_u = lyapunov_symm(hx, hu * Sigma * hu'; qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])
        ny = length(ivar_dr)
        stat = collect(1:ny)
        size(Schur_u, 2) > 0 && (stat = findall(vec(all(abs.(gx * Schur_u) .< o["schur_vec_tol"]; dims=2))))
        Var_y = fill(NaN, ny, ny)
        Var_y[stat, stat] = gx[stat, :] * Var_z * gx[stat, :]' + gu[stat, :] * Sigma * gu[stat, :]'
        Var_y[abs.(Var_y) .< 1e-12] .= 0.0
        sd = _sqrt_nan(diag(Var_y))
        sy = sd * sd'
        Corr_y = fill(NaN, ny, ny)
        Corr_y[stat, stat] = Var_y[stat, stat] ./ sy[stat, stat]
        tmp = hx * Var_z * gx[stat, :]' + hu * Sigma * gu[stat, :]'
        Ai = Matrix{Float64}(I, x, x)
        Corr_yi = Matrix{Float64}[]
        Var_yi = Matrix{Float64}[]
        for _ in 1:nlags
            c = fill(NaN, ny, ny)
            v = fill(NaN, ny, ny)
            v[stat, stat] = gx[stat, :] * Ai * tmp
            c[stat, stat] = v[stat, stat] ./ sy[stat, stat]
            push!(Var_yi, v)
            push!(Corr_yi, c)
            Ai = Ai * hx
        end
        E_y = R.ys[ivar]
        E_y[setdiff(1:ny, stat)] .= NaN
        merge!(sysout, Dict{Symbol,Any}(:A => hx, :B => hu, :c => zeros(x), :C => gx, :D => gu, :d => zeros(ny), :Varinov => Matrix{Float64}(Sigma), :Var_yi => Var_yi))
    else
        E_y, Var_y, Corr_y, Corr_yi = order == 3 ? Base.invokelatest(_pruned_order3, R, dr, Sigma, ivar, o; sysout=sysout, replicate=_model_replicate_bugs(m)) : _pruned_order2(R, Sigma, ivar, o; sysout=sysout)
    end
    out = MStruct()
    ny = length(ivar)
    stack3(L) = nlags == 1 ? Matrix{Float64}(L[1]) : (C3 = zeros(ny, ny, nlags); for i in 1:nlags; C3[:, :, i] = L[i]; end; C3)
    out.indx = reshape(Float64.(R.index_states), :, 1)                 # [nstatic+(1:nspred) endo_nbr+(1:size(ghx,2)-nspred)]'
    out.indy = reshape(Float64.(ivar_dr), :, 1)
    for k in (:A, :B, :C, :D)
        out[String(k)] = Matrix{Float64}(sysout[k])
    end
    out.c = reshape(Float64.(sysout[:c]), :, 1)
    out.d = reshape(Float64.(sysout[:d]), :, 1)
    out.Varinov = Matrix{Float64}(sysout[:Varinov])
    out.Var_y = Matrix{Float64}(Var_y)
    out.Var_yi = stack3(sysout[:Var_yi])
    if scalar(a[6]) != 0
        out.Corr_y = Matrix{Float64}(Corr_y)
        out.Corr_yi = stack3(Corr_yi)
    end
    out.E_y = reshape(Float64.(E_y), :, 1)
    Any[out][1:max(nout, 1)]
end

"""
`oo_ = occbin.shock_decomposition(oo_, M_, options_[, vname])` (+occbin/shock_decomposition.m): the decompositions of the OccBin smoother and of the linear one, from the results of an
earlier estimation(smoother) or calib_smoother. `options_.occbin.shock_decomp.nfrcst` adds that many periods without shocks after the sample; Dynare stops there.
"""
function _p2_occbin_shock_decomposition(I, a, nout)
    who = "occbin.shock_decomposition"
    length(a) in (3, 4) || merr("$who needs three or four arguments")
    ws = _pfo_ws(I)
    oo, M, O = _df_struct(a, 1, who, "oo_"), _df_struct(a, 2, who, "M_"), _pfo_options_struct(ws, a[3])
    m = ws.model
    occ = get(oo, "occbin", nothing)
    S, L = occ isa MStruct ? (get(occ, "smoother", nothing), get(occ, "linear_smoother", nothing)) : (nothing, nothing)
    S isa MStruct && L isa MStruct && all(k -> haskey(S, k), ("alphahat", "etahat", "T0", "R0", "C0")) ||
        merr("$who: run calib_smoother or estimation(smoother) with OccBin's piecewise Kalman smoother first")
    opt(k, d) = (v = _getpath(O, "occbin.shock_decomp." * k, d); _p2_empty(v) ? d : v)
    _p2_empty(_getpath(O, "occbin.shock_decomp.TINIT", nothing)) ||
        throw(Unsupported("$who with options_.occbin.shock_decomp.TINIT (in Julia: occbin_shock_decomposition(m, res; tinit=k), k the number of the first period)", "option"))
    nf = Int(round(Float64(scalar(opt("nfrcst", 0.0)))))
    mat(s, k) = Matrix{Float64}(farr(s[k]))
    pages(s, k) = (A = s[k]; [Matrix{Float64}(A[:, :, t]) for t in axes(A, 3)])
    alpha, eta, la, le = mat(S, "alphahat"), mat(S, "etahat"), mat(L, "alphahat"), mat(L, "etahat")
    T0, R0, C0 = mat(L, "T0"), mat(L, "R0"), mat(S, "C0")
    TT, RR, CC = pages(S, "T0"), pages(S, "R0"), [C0[:, t] for t in axes(C0, 2)]
    ov = Int.(vec(farr(oo.dr.order_var)))
    inv = invperm(ov)
    if nf > 0
        gend = size(alpha, 2)
        dynare_bug("occbin-decomposition-forecast-stops", _optb(ws, "replicate_dynare_bugs", false)) && merr("index (_,$(gend + nf)): out of bound; value $(gend + nf) out of bound $gend")
        TT, RR, CC = TT[1:gend], RR[1:gend], CC[1:gend]                     # (the last page is the rule expected for the first period after the sample)
        _p2_at_M(ws, M, a[3]) do _, _
            ob = Occbin(m)
            kw = merge(Dict{Symbol,Any}(pairs(mod_options(ob))), _p2_occbin_sim_kw(O))
            foreach(k -> delete!(kw, k), (:obc_moments, :obc_moments_drop, :init_regime, :init, :maxit, :periods, :check_ahead_periods))
            r = simulate(ob, zeros(nf, ob.n_exo); init=alpha[inv, end], kw..., maxit=Int(round(Float64(scalar(opt("maxit", 100.0))))), periods=Int(round(Float64(scalar(opt("periods", 60.0))))),
                         check_ahead_periods=Int(round(Float64(scalar(opt("check_ahead_periods", 200.0))))))
            for (T, R, C) in r.ss
                push!(TT, T[ov, ov]); push!(RR, R[ov, :]); push!(CC, C[ov])
                alpha = hcat(alpha, TT[end] * alpha[:, end] + CC[end]); la = hcat(la, T0 * la[:, end])
            end
        end
        eta, le = hcat(eta, zeros(size(eta, 1), nf)), hcat(le, zeros(size(le, 1), nf))
    end
    D = _occbin_decompositions(alpha, eta, la, le, TT, RR, CC, T0, R0, 1, findfirst(==("EPS_REGIME"), m.exo_names); whole=_p2_empty(opt("use_shock_groups", "")))
    oo, occ, S, L = clone(oo), clone(occ), clone(S), clone(L)
    S.decomp, S.wdecomp, S.init_decomp = D.decomp[inv, :, :], D.wdecomp[inv, :, :], D.init[inv, inv, :]
    L.decomp, L.init_decomp = D.linear[inv, :, :], D.linear_init[inv, inv, :]
    occ.smoother, occ.linear_smoother, oo.occbin = S, L, occ
    Any[oo][1:max(nout, 1)]
end

"""
`[oo_, options_] = occbin.squeeze_shock_decomposition(M_, oo_, options_, names)`: every decomposition keeps the listed variables only. Dynare 7.2 stops unless
`options_.plot_shock_decomp.q2a` exists and is no struct (noted: occbin-squeeze-needs-q2a); here it runs without it too.
"""
function _p2_occbin_squeeze(I, a, nout)
    who = "occbin.squeeze_shock_decomposition"
    length(a) == 4 || merr("$who needs four arguments")
    ws = _pfo_ws(I); m = ws.model
    oo, O = clone(_df_struct(a, 2, who, "oo_")), _pfo_options_struct(ws, a[3])
    list = a[4] isa Cell ? String[string(x) for x in a[4].items] : [String(rstrip(string(a[4])))]
    old = ws.oo_, ws.options_
    try
        ws.oo_, ws.options_ = oo, O
        _squeeze_statement!(ws, Dict{String,Any}("symbol_list" => list))
    finally
        ws.oo_, ws.options_ = old
    end
    haskey(oo, "shock_decomposition_info") || return Any[oo, O][1:max(nout, 1)]
    iv = Int.(vec(farr(oo.shock_decomposition_info.i_var)))
    names = m.endo_names[iv]
    occ = get(oo, "occbin", nothing)
    if occ isa MStruct
        occ = oo.occbin = clone(occ)
        for part in ("smoother", "linear_smoother")
            S = get(occ, part, nothing); S isa MStruct || continue
            S = occ[part] = clone(S)
            for k in ("decomp", "wdecomp", "init_decomp"); haskey(S, k) && (S[k] = S[k][iv, :, :]); end
        end
        sd = get(occ, "shock_decomp", nothing)
        if sd isa MStruct
            sd = occ.shock_decomp = clone(sd)
            for f in collect(keys(sd))
                E = sd[f]; E isa MStruct && haskey(E, "vname") || continue
                E = sd[f] = clone(E)
                had = E.vname isa Cell ? String[string(x) for x in E.vname.items] : [String(E.vname)]
                at = Int[something(findfirst(==(v), had), 0) for v in names]
                all(>(0), at) || merr("$who: oo_.occbin.shock_decomp.$f does not hold $(join(names[at .== 0], ", "))")
                E.vname = Cell(Any[v for v in names], (length(names), 1))
                for k in collect(keys(E)); k != "vname" && E[k] isa AbstractArray && size(E[k], 3) == length(had) && (E[k] = E[k][:, :, at]); end
            end
        end
    end
    _setpath!(O, "occbin.shock_decomp.i_var", reshape(Float64.(iv), :, 1))
    Any[oo, O][1:max(nout, 1)]
end

function _register_parity2!()
    PKG_FUNCS["occbin.shock_decomposition"] = _p2_occbin_shock_decomposition
    PKG_FUNCS["occbin.squeeze_shock_decomposition"] = _p2_occbin_squeeze
    PKG_FUNCS["occbin.forecast"] = _p2_occbin_forecast
    PKG_FUNCS["occbin.solver"] = _p2_occbin_solver            # src/matlab_driver.jl adds the workspace's own commands for driver scripts
    PKG_FUNCS["occbin.irf"] = _p2_occbin_irf
    PKG_FUNCS["occbin.setup"] = _p2_occbin_setup
    PKG_FUNCS["pruned_SS.pruned_state_space_system"] = _p2_pruned_state_space_system
    bi!(_p2_qmc_sequence, "qmc_sequence")
    nothing
end
_register_parity2!()

# ---------------------------------------------------------------------------------------------- send_*_to_workspace
# Dynare's send_endogenous_variables_to_workspace.m & co.: assignin('base', name, series') for every variable.
function _p2_register_send!()
    bi!("send_endogenous_variables_to_workspace") do I, a, nout
        ws = _pfo_ws(I)
        sim = get(ws.oo_, "endo_simul", nothing)
        sim === nothing && merr("Reference to non-existent field 'endo_simul'.")
        sim = Matrix{Float64}(farr(sim))
        for (i, nm) in enumerate(ws.model.endo_names)
            i <= size(sim, 1) || merr("index ($i,_): out of bound $(size(sim, 1))")
            I.base.vars[nm] = reshape(sim[i, :], :, 1)
        end
        Any[]
    end
    bi!("send_exogenous_variables_to_workspace") do I, a, nout
        ws = _pfo_ws(I)
        sim = get(ws.oo_, "exo_simul", nothing)
        sim = sim === nothing ? zeros(0, 0) : Matrix{Float64}(farr(sim))
        for (i, nm) in enumerate(ws.model.exo_names)
            i <= size(sim, 2) || merr("index (_,$i): out of bound $(size(sim, 2))")
            I.base.vars[nm] = reshape(sim[:, i], 1, :)
        end
        Any[]
    end
    bi!("send_irfs_to_workspace") do I, a, nout
        ws = _pfo_ws(I)
        irfs = get(ws.oo_, "irfs", nothing)
        if irfs isa MStruct
            for nm in keys(irfs)
                v = farr(irfs[nm])
                I.base.vars[nm] = v isa AbstractMatrix ? Matrix{Float64}(permutedims(v)) : v      # transposed, as Dynare
            end
        end
        Any[]
    end
    nothing
end
_p2_register_send!()

# ---------------------------------------------------------------------------------------------- smoother2histval
_p2_namelist(x) = x isa AbstractString ? String[x] : x isa AbstractDict ? String.(x["symbol_list"]) : String[String(v) for v in x]

"`variable => trend` from oo_.Smoother.Trend (its posterior mean after a Metropolis): what the smoothed observed variables hold on top of the model's variables."
function _smoother_trends(ws, post_metropolis::Bool, n::Int)
    out = Dict{String,Vector{Float64}}()
    t = _getpath(ws.oo_, "Smoother.Trend", nothing)
    post_metropolis && t isa MStruct && get(t, "Mean", nothing) isa MStruct && (t = t["Mean"])
    t isa MStruct || return out
    for k in keys(t)
        t[k] isa MStruct && continue
        x = Float64.(vec(farr(t[k])))
        length(x) == n && all(isfinite, x) && any(!iszero, x) && (out[String(k)] = x)
    end
    out
end
"""
`variable => mean of the data - steady state` (in logs under loglinear) of the observed variables when the smoother ran on prefiltered data, as in +forecasts/run.m: smoothed value -
oo_.Smoother.Constant + steady state.
"""
function _smoother_mean_shifts(ws, post_metropolis::Bool, ssv::Vector{Float64}, loglin::Bool)
    out = Dict{String,Float64}()
    get(ws.state, :smooth_prefilter, _optb(ws, "prefilter", false)) === true || return out
    c = _getpath(ws.oo_, "Smoother.Constant", nothing)
    if post_metropolis
        p = _getpath(ws.oo_, "Constant.Mean", nothing)
        p isa MStruct && (c = p)
    end
    c isa MStruct || return out
    for v in ws.model.varobs
        haskey(c, v) || continue
        ys = ssv[ws.model.ie[v]]
        d = Float64(last(vec(farr(c[v])))) - (loglin ? log(ys) : ys)
        isfinite(d) && d != 0 && (out[v] = d)
    end
    out
end

"""
`smoother2histval(options)` (matlab/smoother2histval.m): the smoothed values of `period` (and the `maximum_lag - 1` periods before it)
become `M_.endo_histval` / `M_.exo_histval`, or, with `outfile`, a dseries saved in a MAT-file (`histval_file` reads it).
"""
function _smoother2histval!(ws, st)
    m = ws.model
    opts = get_or(st, "options", Dict{String,Any}())
    oo = ws.oo_
    sv, ss = get(oo, "SmoothedVariables", nothing), get(oo, "SmoothedShocks", nothing)
    sv isa MStruct || throw(ModelError("smoother2histval: Could not find smoothed variables, did you compute them? " *
        "(either by the \"smoother\" option of the \"estimation\" command, or the \"calib_smoother\" command"))
    names_v = collect(keys(sv))
    post_metropolis = !isempty(names_v) && sv[names_v[1]] isa MStruct
    if post_metropolis
        sv, ss = sv["Mean"], ss["Mean"]
        names_v = collect(keys(sv))
        length(names_v) != m.n_endo && @warn "You are using smoother2histval although smoothed values have not been computed for all endogenous and auxiliary variables. The value of these variables will be set to their steady state."
    end
    names_x = ss isa MStruct ? collect(keys(ss)) : String[]
    n = length(farr(sv[names_v[1]]))
    ml = Int(ws.M_.maximum_lag)
    oml = Int(get(ws.M_, "orig_maximum_lag", ml))
    n < Int(ws.M_.maximum_endo_lag) && throw(ModelError("smoother2histval: Not enough observations to create initial conditions"))
    invars = haskey(opts, "invars") ? _p2_namelist(opts["invars"]) : vcat(names_v, names_x)
    period = n
    if haskey(opts, "period")
        period = Int(_numval(opts["period"]))
        period > n && throw(ModelError("smoother2histval: The period that you indicated is beyond the data sample"))
        period < Int(ws.M_.maximum_endo_lag) && throw(ModelError("smoother2histval: The period that you indicated is too small to construct initial conditions"))
    end
    outvars = invars
    if haskey(opts, "outvars")
        outvars = _p2_namelist(opts["outvars"])
        length(invars) == length(outvars) || throw(ModelError("smoother2histval: The number of input and output variables is not the same"))
    end
    outfile = get(opts, "outfile", nothing)
    sm = get(oo, "Smoother", nothing)
    loglin = sm isa MStruct && haskey(sm, "loglinear") && sm["loglinear"] != 0
    ssv = vec(Float64.(farr(oo["steady_state"])))
    xsv = m.n_exo > 0 ? vec(Float64.(farr(oo["exo_steady_state"]))) : Float64[]
    local eh, xh, data
    if outfile === nothing
        eh = repeat(reshape(ssv, :, 1), 1, ml)
        xh = repeat(reshape(xsv, :, 1), 1, ml)
    else
        data = zeros(oml, length(invars))
        for (i, nm) in enumerate(outvars)
            j = findfirst(==(nm), m.endo_names)
            j === nothing || (data[:, i] .= ssv[j])
        end
    end
    rep = _model_replicate_bugs(m)
    rows = period-(outfile === nothing ? ml : oml)+1:period
    trends, shifts = _smoother_trends(ws, post_metropolis, n), _smoother_mean_shifts(ws, post_metropolis, ssv, loglin)
    any(nm -> nm in m.endo_names && haskey(trends, nm) && any(!iszero, trends[nm][rows]), invars) && dynare_bug("smoother2histval-observation-trends", rep) && empty!(trends)
    any(nm -> nm in m.endo_names && haskey(shifts, nm), invars) && dynare_bug("smoother2histval-prefilter", rep) && empty!(shifts)
    for (i, nm) in enumerate(invars)
        s = if nm in m.endo_names
            haskey(sv, nm) || throw(ModelError("smoother2histval: Reference to non-existent field '$nm'."))
            x = vec(Float64.(farr(sv[nm])))
            haskey(trends, nm) && (x = x - trends[nm])
            haskey(shifts, nm) && (x = x .- shifts[nm])
            loglin ? exp.(x) : x
        elseif nm in m.exo_names
            vec(Float64.(farr(ss[nm])))
        else
            throw(ModelError("smoother2histval: unknown input variable"))
        end
        if outfile === nothing
            v = s[period-ml+1:period]
            je, jx = findfirst(==(outvars[i]), m.endo_names), findfirst(==(outvars[i]), m.exo_names)
            je === nothing || (eh[je, :] = v)
            jx === nothing || (xh[jx, :] = v)
            (je === nothing && jx === nothing) && throw(ModelError("smoother2histval: output variable $(outvars[i]) does not exist."))
        else
            data[:, i] = s[period-oml+1:period]
        end
    end
    if outfile === nothing
        ws.M_.endo_histval = eh
        ws.M_.exo_histval = m.n_exo > 0 ? xh : zeros(0, 0)
        return nothing
    end
    d, f = splitdir(String(outfile))
    base, ext = splitext(f)
    (ext == ".mat" || isempty(ext)) || throw(ModelError("smoother2hisvtval: if outfile has an extension, it must be .mat"))
    I = m.session.I
    o = ds_ctor(I, Any[data, "1Y", Cell(Any[invars...], (1, length(invars)))])
    OBJM["dseries"]["save"](I, Any[o, d * base], 0)         # Dynare writes [dir fname]: the folder is glued to the name
    nothing
end

const _P2_KINDS = Set(["smoother_2_histval", "smoother2histval", "shock_decomposition", "initial_condition_decomposition",
                        "realtime_shock_decomposition", "squeeze_shock_decomposition", "plot_shock_decomposition"])
"Statements of the parity2 batch, called from `_run_in_place!` (src/results.jl)."
function _p2_statement!(ws, kind, st)
    kind in ("smoother_2_histval", "smoother2histval") && return _smoother2histval!(ws, st)
    kind == "shock_decomposition" && return _sd_statement!(ws, st)
    kind == "initial_condition_decomposition" && return _icd_statement!(ws, st)
    kind == "realtime_shock_decomposition" && return _rsd_statement!(ws, st)
    kind == "squeeze_shock_decomposition" && return _squeeze_statement!(ws, st)
    kind == "plot_shock_decomposition" && return _plot_sd_statement!(ws, st)
    nothing
end
