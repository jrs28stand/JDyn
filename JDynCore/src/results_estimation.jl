# Dynare-style results of `estimation` and `calib_smoother`: oo_.posterior_mode, oo_.MarginalDensity, oo_.Smoother, ...
# written the way Dynare 7.2's dynare_estimation_1.m, display_estimation_results_table.m,
# GetPosteriorParametersStatistics.m, store_smoother_results.m and evaluate_smoother.m write them (layout map in
# docs/RESULTS.md). The numerical work is `Estimation`, `posterior_mode`, `sample_posterior` and `smooth`; this file
# only reads options_, calls them and fills M_, options_ and oo_.
#
#     estimation!(ws, var_list; options...)        # `estimation(options) var_list;` where options_ stands
#     calib_smoother!(ws, var_list; options...)    # `calib_smoother(options) var_list;`
#
# `dynare()` calls them where the statements stand (`_run_in_place!`).

const _SMOOTHER_OPTS = ("smoother", "smoother_redux", "filtered_vars", "filter_step_ahead", "filter_covariance", "smoothed_state_uncertainty", "filter_decomposition")

"oo_.gui.ran_<command> = true (Dynare creates the six flags, all false, at the start of a run)."
function _gui!(oo::MStruct, flag::AbstractString)
    g = get(oo, "gui", nothing)
    if !(g isa MStruct)
        g = MStruct()
        for k in ("ran_estimation", "ran_stoch_simul", "ran_calib_smoother", "ran_perfect_foresight",
                  "ran_shock_decomposition", "ran_realtime_shock_decomposition")
            g[k] = false
        end
        oo.gui = g
    end
    g[flag] = true
    oo
end

# ---------------------------------------------------------------------- options_ -> keywords
_isnan_scalar(v) = v isa AbstractFloat && isnan(v)

"filter_step_ahead as options_ holds it (a column in Dynare; a row if a MATLAB line or a keyword wrote it): Int vector in the user's order, empty if unset."
function _fsa(ws)
    v = _getpath(ws.options_, "filter_step_ahead", nothing)
    (v === nothing || (v isa AbstractMatrix && isempty(v))) && return Int[]
    v isa Real && return v == 0 ? Int[] : [Int(round(v))]
    Int.(round.(vec(Float64.(v))))
end

# ---- the `data` command (Dynare's options_.dataset): file, first_obs, last_obs, nobs, dates
const _DATE_EXPR = r"^\s*(?:dates\(\s*'([^']+)'\s*\)|'?([0-9]+[A-Za-z][0-9]*|-?[0-9]+-[0-9]+-[0-9]+)'?)\s*$"

"options_.initial_period (set_time, or a MATLAB line) as (freq, time); `nothing` for Dynare's default NaN."
function _initial_period(ws)
    v = get(ws.options_, "initial_period", nothing)
    v isa MDates && return isempty(v.time) ? nothing : (v.freq, v.time[1])
    v === nothing || v isa Real && isnan(v) || throw(ModelError("options_.initial_period must be a date, for example dates('1990Q1')"))
    nothing
end
_date_of(v::MDates) = isempty(v.time) ? nothing : (v.freq, v.time[1])
function _date_of(v)
    v isa AbstractVector && length(v) == 1 && (v = v[1])
    v isa AbstractString || return nothing
    mt = match(_DATE_EXPR, v)
    mt === nothing && return nothing
    string2date(String(something(mt.captures[1], mt.captures[2])))
end

"""
First date (freq, time) of a data file: INIT__ of a .m or .mat file, the first column of a .csv file.  A file without a date
starts in year one at annual frequency, as Dynare's load_m_file_data, load_mat_file_data and load_csv_file_data
(`init = dates(1,1)`); `nothing` only for a file that cannot be read or has another extension.
"""
function _data_start_date(path::AbstractString; xls_sheet=nothing, xls_range=nothing)
    isfile(path) || return nothing
    year_one() = string2date("1Y")
    ext = lowercase(splitext(path)[2])
    if ext == ".m"
        mt = match(r"^\s*INIT__\s*=\s*['\"]([^'\"]+)['\"]"m, read(path, String))
        return mt === nothing ? year_one() : string2date(String(mt.captures[1]))
    elseif ext == ".mat"
        t = try mat_read(path) catch; return nothing end
        v = get(t, "INIT__", nothing)
        return v isa AbstractString ? string2date(v) : year_one()
    elseif ext == ".csv"
        rows = filter(!isempty, strip.(readlines(path)))
        length(rows) > 1 || return nothing
        first = String(strip(split(rows[2], ',')[1]))
        return _date_of(first) === nothing ? year_one() : string2date(first)
    elseif ext == ".xlsx"
        init = try
            read_xlsx(path, xls_sheet, xls_range)[3]
        catch e
            e isa XlsxError ? throw(EstimationError("data file $path: $(e.msg)")) : rethrow()
        end
        return init === nothing ? year_one() : init
    end
    nothing
end

"A MATLAB line wrote fields of `options_.dataset`, which the `data` command writes too: the later of the two holds; an empty value unsets the field."
function _dataset_line!(ws, v)
    v isa MStruct || return nothing
    d = get(ws.state, :dataset, nothing)
    d = d === nothing ? Dict{String,Any}() : copy(d)
    for k in keys(v)
        x = v[k]
        x isa MDates || (x = _unwrap1(_jval(x)))
        if x === nothing || (x isa MDates && isempty(x.time)) || (x isa Real && isnan(x)) || (x isa Union{AbstractArray,AbstractString} && isempty(x))
            delete!(d, k)
        else
            d[k] = x
        end
    end
    isempty(d) ? delete!(ws.state, :dataset) : (ws.state[:dataset] = d)
    nothing
end

"Rewrite the datafile, first_obs and nobs keywords as the `data` command says (observation numbers counted from 1)."
function _apply_dataset!(ws, kw)
    d = get(ws.state, :dataset, nothing)
    d === nothing && return
    xsheet, xrange = get(d, "xls_sheet", nothing), get(d, "xls_range", nothing)
    start = nothing
    if haskey(d, "series")
        # makedataset.m: the dseries object named by the series option (a variable of the workspace)
        haskey(d, "file") && throw(EstimationError("the data command needs a file or a series, not both (options_.dataset keeps the options of earlier `data` commands; Dynare would use the file and ignore the series)"))
        if haskey(kw, :datafile)
            # Dynare 7.2 silently uses the datafile option and ignores data(series=...). JDyn refuses by default (an option is
            # never silently ignored); in Octave mode (the testing standard) it reproduces Dynare, with a warning (README, "Data").
            octave_exact() || throw(EstimationError("data(series=...) together with the datafile option: Dynare would silently use the datafile and ignore the series; JDyn refuses (remove one of the two)"))
            @warn "data(series=...) is ignored because the datafile option is set (Dynare 7.2's behaviour, reproduced in Octave mode)" maxlog=1
            return
        end
        sname = _unwrap1(d["series"])
        sname isa AbstractString || throw(EstimationError("data(series=...): the name of a dseries object is expected"))
        vars = ws.model.session.sc.vars
        haskey(vars, sname) || throw(EstimationError("makedataset: $sname is unknown!"))
        ds = vars[sname]
        ds isa MDseries || throw(EstimationError("makedataset: $sname has to be a dseries object!"))
        allunique(ds.name) || throw(EstimationError("makedataset: the data set must not contain two variables with the same name and must not contain empty/non-named columns."))
        kw[:data] = Dict{String,Vector{Float64}}(String(n) => ds.data[:, j] for (j, n) in enumerate(ds.name))
        delete!(kw, :datafile)
        start = (ds.dates.freq, ds.dates.time[1])
        nobs_ds = size(ds.data, 1)
    else
        haskey(d, "file") || throw(EstimationError("the data command needs a file"))
        haskey(kw, :datafile) && String(kw[:datafile]) != String(d["file"]) &&
            throw(EstimationError("You cannot simultaneously use the data command and the datafile option"))
        file = String(d["file"])
        kw[:datafile] = file
        p = isabspath(file) ? file : joinpath(ws.model.mod_dir, file)
        if !(lowercase(splitext(p)[2]) in (".m", ".mat", ".csv", ".xlsx", ".xls"))
            found = [p * e for e in (".m", ".mat", ".csv", ".xls", ".xlsx") if isfile(p * e)]
            length(found) == 1 && (p = found[1])
        end
        # makedataset.m has dseries read the file, and load_data.m takes options_.xls_sheet / xls_range, not those of the `data` command
        if (xsheet !== nothing || xrange !== nothing) && lowercase(splitext(p)[2]) in (".xlsx", ".xls") &&
           dynare_bug("xls-options-ignored", _optb(ws, "replicate_dynare_bugs", false))
            xsheet, xrange = get(kw, :xls_sheet, nothing), get(kw, :xls_range, nothing)
        else
            xsheet === nothing || (kw[:xls_sheet] = xsheet)
            xrange === nothing || (kw[:xls_range] = xrange)
        end
        start = _data_start_date(p; xls_sheet=xsheet, xls_range=xrange)
        nobs_ds = nothing
    end
    # makedataset.m: a dataset that starts at the default dates(1,1) takes the initial period of set_time
    ip = _initial_period(ws)
    if (start === nothing || start == string2date("1Y")) && ip !== nothing
        start = ip                                            # set_time, or options_.initial_period = dates(...): the first date of the sample
    end
    function index(v, what)
        dt = _date_of(v)
        if dt === nothing
            v isa AbstractVector && length(v) == 1 && (v = v[1])
            return Int(round(Float64(v isa AbstractString ? parse(Float64, v) : v)))
        end
        start === nothing && throw(EstimationError("data($what=...): the data file has no dates (INIT__ in a .m/.mat file, a first column of dates in a .csv file) and set_time was not used"))
        dt[1] == start[1] || throw(EstimationError("data($what=...): the date is at another frequency than the data"))
        Int(round(dt[2] - start[2])) + 1
    end
    first = haskey(d, "first_obs") ? index(d["first_obs"], "first_obs") : 1
    first < 1 && throw(EstimationError("makedataset: first_obs cannot be less than the first date in the dataset"))
    nobs = haskey(d, "nobs") ? index(d["nobs"], "nobs") : nothing
    if haskey(d, "last_obs")
        last = index(d["last_obs"], "last_obs")
        nobs !== nothing && last != first + nobs - 1 && throw(EstimationError("makedataset: Options last_obs, first_obs and nobs are not consistent!"))
        nobs = last - first + 1
    end
    nobs_ds !== nothing && first - 1 + (nobs === nothing ? nobs_ds - first + 1 : nobs) > nobs_ds &&
        throw(EstimationError("makedataset: last_obs cannot be greater than the last date in the dataset"))
    kw[:first_obs] = first
    fo = _optf(ws, "first_obs", NaN)                 # options_.first_obs, which this command does not write: the origin of trends and periods
    kw[:first_period] = fo isa Real && !isnan(fo) ? Int(fo) : 1
    start === nothing || (kw[:first_date] = (start[1], start[2] + first - 1))
    nobs === nothing ? delete!(kw, :nobs) : (kw[:nobs] = nobs)
    nothing
end

# fields of options_ that estimation reads when a MATLAB line set them (the statement gives them under another name, or not at all)
const _EST_LINE_OPTIONS = ("posterior_sampler_options.posterior_sampling_method", "posterior_sampler_options.sampling_opt",
    "analytic_derivation", "MCMC_jumping_covariance", "conditional_likelihood.status", "mh_tune_jscale.status",
    "mh_tune_jscale.target", "mh_tune_jscale.guess", "endo_vars_for_moment_computations_in_estimation")
const _PARTICLE_LINE_OPTIONS = ("particle.pruning", "particle.number_of_particles", "particle.filter_algorithm", "particle.initialization",
    "particle.particle_filter_options", "particle.resampling.threshold", "particle.initial_state_prior_std", "particle.unscented.alpha",
    "particle.unscented.beta", "particle.unscented.kappa", "particle.mixture_state_variables", "particle.mixture_structural_shocks",
    ("particle.resampling.status.$k" for k in ("systematic", "none", "generic"))..., ("particle.resampling.method.$k" for k in ("kitagawa", "stratified", "smooth"))...,
    ("particle.$(g)_approximation.$k" for g in ("proposal", "distribution") for k in ("cubature", "unscented", "montecarlo"))...,
    "particle.cpf_weights_method.amisanotristani", "particle.cpf_weights_method.murrayjonesparslow",
    "particle.heteroskedastic_expectations", "particle.endogenous_prior_variances")          # JDyn's own (src/nonlinear_options.jl)

"""
Keywords of `Estimation` from options_: the options estimation reads (the ones it acts on or ignores on purpose, those of
the file's `estimation` statements, and `user`), in the form `_flat_options` gives them. The smoother options, which this
file acts on, and `frequentist_smoother` are left out.
"""
function _estimation_kwargs(ws, user)
    flat = _flat_options(ws.options_)
    stmt = Set{String}()
    ex, order = executed(ws.model), _opti(ws, "order", 1)
    for (i, st) in enumerate(ex)
        get(st, "statementName", "") == "estimation" || continue
        o = get_or(st, "options", nothing)
        o isa AbstractDict || continue
        # the particle options that an earlier estimation at order 2 has left in options_ mean nothing at order 1, as in Dynare
        union!(stmt, (k for k in String.(keys(o)) if i == lastindex(ex) || order > 1 || !startswith(k, "particle.")))
    end
    allowed = union(_HONOURED_EST, _COSMETIC_EST, stmt, Set(String.(collect(user))), _EST_LINE_OPTIONS)
    # order 2 and 3: options_.pruning and options_.particle.pruning set by MATLAB lines before the statement are read by the filters
    _raw_sampling_method(flat) == ONLINE && union!(allowed, _PARTICLE_LINE_OPTIONS)
    _opti(ws, "order", 1) in (2, 3) && union!(allowed, ("pruning", "k_order_solver"), _PARTICLE_LINE_OPTIONS)
    kw = Dict{Symbol,Any}()
    for (k, v) in flat
        (k in allowed && !(k in _SMOOTHER_OPTS) && k != "frequentist_smoother") || continue
        v isa AbstractMatrix && (v = size(v, 1) == 1 || size(v, 2) == 1 ? Any[x for x in vec(v)] : v)
        _isnan_scalar(v) && continue                          # first_obs = NaN is Dynare's "not set"
        kw[Symbol(k)] = v
    end
    # irf_shocks = (e u): a struct with the list of names in options_
    (sh = _name_list(_getpath(ws.options_, "irf_shocks", nothing))) === nothing || isempty(sh) || (kw[:irf_shocks] = sh)
    _apply_dataset!(ws, kw)
    # options_.order is always read (Dynare's estimation resets it to 1; the table of defaults would hide a 2)
    kw[:order] = _opti(ws, "order", 1)
    # the global flag stays set in options_ after a stoch_simul of order >= 3 (the preprocessor writes it), and estimation's solver (resol) reads it
    _optb(ws, "k_order_solver", false) && (kw[:k_order_solver] = true)
    (occ = _occbin_overrides(ws)) === nothing || (kw[:occbin] = occ)
    kw
end

"Keywords of `smooth` from options_: what the smoother reads that is not part of an Estimation (and everything for calib_smoother)."
function _smoother_kwargs(ws; full::Bool)
    kw = Dict{Symbol,Any}(:filtered_vars => _optb(ws, "filtered_vars", false),
                          :filter_covariance => _optb(ws, "filter_covariance", false),
                          :filter_decomposition => _optb(ws, "filter_decomposition", false),
                          :smoothed_state_uncertainty => _optb(ws, "smoothed_state_uncertainty", false),
                          :smoother_redux => _optb(ws, "smoother_redux", false),
                          :filter_step_ahead => _fsa(ws))
    for k in ("replicate_dynare_bugs", "noprint", "use_univariate_smoother_if_singularity_is_detected")
        v = _optf(ws, k, nothing)
        v === nothing || (kw[Symbol(k)] = v isa Real ? v != 0 : v)
    end
    if full
        for k in ("first_obs", "nobs", "prefilter", "presample", "lik_init", "kalman_algo", "kalman_tol", "diffuse_kalman_tol", "Harvey_scale_factor")
            v = _optf(ws, k, nothing)
            (v === nothing || _isnan_scalar(v)) && continue
            kw[Symbol(k)] = v
        end
        for k in ("loglinear", "logdata", "diffuse_filter")
            kw[Symbol(k)] = _optb(ws, k, false)
        end
        for k in ("heteroskedastic_filter", "lyapunov_db", "lyapunov_srs", "lyapunov_fp", "lyapunov_doubling_tol", "lyapunov_fixed_point_tol",
                  "skewed_kalman.prune_tol", "skewed_kalman.mvnlogcdf", "skewed_kalman.rank_deficiency_transform")
            v = _optf(ws, k, nothing)
            v === nothing || (kw[Symbol(k)] = v)
        end
        df = _optf(ws, "datafile", nothing)
        df === nothing || (kw[:datafile] = String(df))
        for k in ("xls_sheet", "xls_range")
            v = _optf(ws, k, nothing)
            v === nothing || (kw[Symbol(k)] = v)
        end
        if haskey(ws.state, :dataset)               # the `data` command (makedataset.m's new interface): file or series, first_obs, last_obs, nobs
            ds = Dict{Symbol,Any}()
            for k in (:datafile, :xls_sheet, :xls_range)
                haskey(kw, k) && (ds[k] = kw[k])
            end
            _apply_dataset!(ws, ds)
            for k in (:data, :datafile, :first_obs, :first_period, :first_date, :xls_sheet, :xls_range)
                haskey(ds, k) && (kw[k] = ds[k])
            end
            haskey(ds, :nobs) ? (kw[:nobs] = ds[:nobs]) : delete!(kw, :nobs)
            haskey(ds, :data) && delete!(kw, :datafile)
        end
    end
    (occ = _occbin_overrides(ws)) === nothing || (kw[:occbin] = occ)
    kw
end

# ---------------------------------------------------------------------- oo_ pieces
"The estimated parameters as Dynare names them in oo_: (group, field name, position in theta), group by group."
function _slots(est::Estimation)
    m, g = est.model, est.groups
    nvx, nvn, ncx, ncn, nsx, ni = length(g.vx), length(g.vn), length(g.cx), length(g.cn), length(g.sx), length(g.i)
    out = Tuple{String,String,Int}[]
    for (i, (_, k, _)) in enumerate(g.p)
        push!(out, ("parameters", m.param_names[k], nvx + nvn + ncx + ncn + nsx + ni + i))
    end
    for (i, (_, k, _)) in enumerate(g.i)                       # oo_.<field>.init_state.<variable> (estimated initial states)
        push!(out, ("init_state", m.endo_names[k], nvx + nvn + ncx + ncn + nsx + i))
    end
    for (i, (_, k, _)) in enumerate(g.vx)
        push!(out, ("shocks_std", m.exo_names[k], i))
    end
    for (i, (_, k, _)) in enumerate(g.vn)
        push!(out, ("measurement_errors_std", est.varobs[k], nvx + i))
    end
    for (i, (_, (k1, k2), _)) in enumerate(g.cx)
        push!(out, ("shocks_corr", string(m.exo_names[k1], "_", m.exo_names[k2]), nvx + nvn + i))
    end
    for (i, (_, (k1, k2), _)) in enumerate(g.cn)
        push!(out, ("measurement_errors_corr", string(est.varobs[k1], "_", est.varobs[k2]), nvx + nvn + ncx + i))
    end
    for (i, (_, k, _)) in enumerate(g.sx)
        push!(out, ("shocks_skew", m.exo_names[k], nvx + nvn + ncx + ncn + i))
    end
    out
end

"oo_.<field>.<group>.<name> = vals[i] for every estimated parameter (display_estimation_results_table.m, fill_mh_mode.m)."
function _fill_by_name!(oo::MStruct, field::AbstractString, est::Estimation, vals; f=identity)
    S = get(oo, field, nothing)
    S isa MStruct || (S = MStruct(); oo[field] = S)
    for (grp, nm, i) in _slots(est)
        G = get(S, grp, nothing)
        G isa MStruct || (G = MStruct(); S[grp] = G)
        G[nm] = f(vals[i])
    end
    S
end

"The estimated-parameter vector Dynare's get_posterior_parameters.m reads back from oo_.<prefix><type> (type: mode, mean, median)."
function _xparam_from_oo(ws, est::Estimation, prefix::AbstractString, type::AbstractString)
    S = get(ws.oo_, prefix * type, nothing)
    S isa MStruct || throw(EstimationError("oo_.$(prefix * type) does not exist: run estimation first (get_posterior_parameters)"))
    x = zeros(est.n)
    for (grp, nm, i) in _slots(est)
        G = get(S, grp, nothing)
        (G isa MStruct && haskey(G, nm)) || throw(EstimationError("oo_.$(prefix * type).$grp.$nm does not exist"))
        x[i] = Float64(G[nm])
    end
    x
end

"oo_.prior (dynare_estimation_init.m): prior mean, mode, variance and hyperparameters of the estimated parameters (empty without estimated_params)."
function _store_prior!(oo::MStruct, est::Union{Nothing,Estimation})
    P = MStruct()
    H = MStruct()
    if est === nothing
        P.mean = zeros(0, 0); P.mode = zeros(0, 0); P.variance = zeros(0, 0)
        H.first = zeros(0, 0); H.second = zeros(0, 0)
    else
        pr = est.prior
        n = est.n
        if is_bayesian(pr)
            P.mean = _col(pr.p1); P.mode = _col(prior_mode(pr)); P.variance = Matrix{Float64}(Diagonal(pr.p2 .^ 2))
            H.first = _col(pr.p6); H.second = _col(pr.p7)
        else                                # maximum likelihood: bayestopt_.p1, p2, p6, p7 are NaN, p5 is 0
            P.mean = fill(NaN, n, 1); P.mode = zeros(n, 1); P.variance = Matrix{Float64}(Diagonal(fill(NaN, n)))
            H.first = fill(NaN, n, 1); H.second = fill(NaN, n, 1)
        end
    end
    P.hyperparameters = H
    oo.prior = P
end

"""
oo_.dr after estimation / smoothing: the fields Dynare's dynare_estimation_init.m and the resolution inside DsgeSmoother leave
(order_var, inv_order_var (a row), restrict_var_list, restrict_columns; with a solution also ys, ghx, ghu, state_var, sdim, edim;
eigval, gx and Gy are not written: Dynare's come from the QZ solution in a different ordering). Fields an earlier command stored stay.
"""
function _store_dr_estimation!(oo::MStruct, m::Model, sol=nothing; kos::Bool=false)
    D = get(oo, "dr", nothing)
    D isa MStruct && sol === nothing || (D = MStruct())                 # the smoother's own solution starts oo_.dr afresh: nothing of an earlier order 2 or 3 stays
    order_var, _, cnt = dr_ordering(m.lead_lag_incidence)
    nspred = cnt.npred + cnt.nboth
    D.order_var = _col(order_var)
    D.inv_order_var = _row(invperm(order_var))
    obs_dr = invperm(order_var)[Int[m.ie[v] for v in m.varobs]]
    k2 = sort(union(obs_dr, collect(cnt.nstatic+1:cnt.nstatic+nspred)))
    D.restrict_var_list = _col(k2)
    # dynare_estimation_init.m sets npred = M_.nspred here, so the columns are those of all the state variables
    D.restrict_columns = _col(Int[findfirst(==(cnt.nstatic + j), k2) for j in 1:nspred])
    if sol !== nothing
        gh = Matrix{Float64}(ghx(sol))
        # dr.ys is the steady state at the parameters of the last resolution (the mode, the posterior mean, ... the smoother ran at), in
        # levels (sol.ys is in logs under loglinear); oo_.steady_state keeps the one at the initial values
        D.ys = _col(Float64.(vec(sol.steady_state)))
        if kos                                    # options_.k_order_solver, which stays on after a stoch_simul of order 3: k_order_pert.m at order 1
            D.g_0 = zeros(m.n_endo, 1)
            D.g_1 = hcat(gh, Matrix{Float64}(ghu(sol)))
        end
        D.ghx = gh
        D.ghu = Matrix{Float64}(ghu(sol))
        kos && (oo.dr = D; return)
        D.state_var = _row(sol.state_var)
        ex = hasproperty(sol, :extra) ? sol.extra : (;)
        if haskey(ex, :gx)                        # the resolution's own QZ results (levels, as Dynare's dr)
            isempty(sol.eigenvalues) || (D.eigval = _eigcol(sol.eigenvalues))
            # cycle and logarithmic reduction leave no sdim and edim
            get(ex, :reduced, false) || (D.sdim = Float64(ex.sdim); D.edim = Float64(ex.edim))
            if ex.backward
                D.full_rank = 1.0
            else
                D.gx = ex.gx; D.Gy = ex.hx
            end
        elseif !isempty(sol.eigenvalues)          # cycle and logarithmic reduction leave no sdim and edim
            D.sdim = Float64(nspred)
            D.edim = Float64(cnt.nboth + cnt.nfwrd)
        end
        n_exo_det(m) > 0 && _store_exo_det_dr!(D, m, as_dr(sol))
    end
    oo.dr = D
end

const _SMOOTHER_FIELDS = ("Smoother", "SmoothedVariables", "UpdatedVariables", "FilteredVariables", "FilteredVariablesKStepAhead",
                          "FilteredVariablesShockDecomposition", "FilteredVariablesKStepAheadVariances", "SmoothedShocks",
                          "SmoothedMeasurementErrors")

"""
oo_.Smoother, oo_.SmoothedVariables, oo_.UpdatedVariables, oo_.FilteredVariables, oo_.FilteredVariablesKStepAhead(Variances),
oo_.SmoothedShocks and oo_.SmoothedMeasurementErrors from a `SmootherResult` (store_smoother_results.m): every variable
a (nobs x 1) column, fields created in decision-rule order as Dynare does, the smoother's own results removed first.
"""
function _store_smoother_results!(oo::MStruct, m::Model, res::SmootherResult; only=nothing, occbin_context::Symbol=:estimation)
    if res.occbin !== nothing                   # OccBin: oo_.occbin.smoother; nothing else is written if the smoother failed
        _store_occbin_smoother!(oo, m, res; context=occbin_context)
        res.occbin.smoother.error_flag == 0 || return oo
    end
    for f in _SMOOTHER_FIELDS
        delete!(oo, f)
    end
    nm = res.endo_names
    ord = res.solution.order_var
    varobs = res.varobs
    nk = !isempty(res.filter_step_ahead)
    S = MStruct()
    S.occbin = res.occbin !== nothing
    S.loglinear = res.loglinear
    S.SteadyState = _col(res.SteadyState)
    S.TrendCoeffs = _col(res.TrendCoeffs)
    T = MStruct()
    for v in nm
        v in varobs || (T[v] = _col(res.Trend[v]))
    end
    for v in varobs
        T[v] = _col(res.Trend[v])
    end
    S.Trend = T
    res.Variance === nothing || (S.Variance = res.Variance)
    C, I = MStruct(), MStruct()
    SV, FV, UV = MStruct(), MStruct(), MStruct()
    # selected_variables_only: bayestopt_.smoother_saved_var_list holds the variables of the list after the command (k3) only;
    # the observed variables keep their Constant (set for all of them in store_smoother_results.m)
    keep(v) = only === nothing || v in only
    for i in ord
        v = nm[i]
        (keep(v) || v in varobs) && (C[v] = _col(res.Constant[v]))
        keep(v) || continue
        I[v] = res.Init_State[v]
        SV[v] = _col(res.SmoothedVariables[v])
        nk && (FV[v] = _col(res.FilteredVariables[v]))
        UV[v] = _col(res.UpdatedVariables[v])
    end
    S.Constant = C
    S.Init_State = I
    S.Init_State_Vector = _col(res.Init_State_Vector)
    if res.State_uncertainty !== nothing
        S.State_uncertainty = res.State_uncertainty
        S.Init_State_uncertainty = res.Init_State_uncertainty
    end
    oo.Smoother = S
    # under selected_variables_only the k-step arrays keep the saved variables only, in declaration order (store_smoother_results.m)
    scol = only === nothing ? Colon() : [i for i in eachindex(nm) if nm[i] in only]
    nk && res.FilteredVariablesKStepAhead !== nothing && (oo.FilteredVariablesKStepAhead = res.FilteredVariablesKStepAhead[:, scol, :])
    nk && res.FilteredVariablesKStepAheadVariances !== nothing && (oo.FilteredVariablesKStepAheadVariances = res.FilteredVariablesKStepAheadVariances[:, scol, scol, :])
    nk && res.FilteredVariablesShockDecomposition !== nothing && (oo.FilteredVariablesShockDecomposition = res.FilteredVariablesShockDecomposition[:, scol, :, :])
    oo.SmoothedVariables = SV
    nk && (oo.FilteredVariables = FV)
    oo.UpdatedVariables = UV
    sh = MStruct()
    for v in res.exo_names
        sh[v] = _col(res.SmoothedShocks[v])
    end
    oo.SmoothedShocks = sh
    if !isempty(res.SmoothedMeasurementErrors)
        me = MStruct()
        for v in varobs
            me[v] = _col(res.SmoothedMeasurementErrors[v])
        end
        oo.SmoothedMeasurementErrors = me
    end
    oo
end

"The variables the smoother results are kept for under `selected_variables_only` (the list after the command, else all original endogenous ones), or `nothing`."
function _selected_only(ws, m::Model, vl)
    _optb(ws, "selected_variables_only", false) || return nothing
    # dynare_estimation_init.m: classical forecasts need every variable, the option is then ignored
    _optb(ws, "forecast", false) && return nothing
    Set(isempty(vl) ? orig_endo_names(m) : vl)
end

"M_ as set_all_parameters.m leaves it: params, Sigma_e, Correlation_matrix, H (the model follows)."
function _apply_theta!(ws, est::Estimation, theta)
    m = ws.model
    apply_estimates!(m, est, theta)
    _model_to_M!(ws)
    ws.M_.H, ws.M_.Correlation_matrix_ME = _me_export(m)
    C = copy(declared_correlation_matrix(m))          # estimated correlations replace their entries (set_all_parameters.m)
    Cs = _corr(m.Sigma_e)
    for (_, (k1, k2), _) in est.groups.cx
        C[k1, k2] = C[k2, k1] = Cs[k1, k2]
    end
    declared_correlation_matrix(m) .= C                  # M_ keeps them afterwards (the model's synchronisation reads this matrix)
    ws.M_.Correlation_matrix = copy(C)
    _update_csn!(ws)                                     # set_all_parameters.m, with or without skewed shocks
    ws
end

"options_ fields estimation / calib_smoother set on the way (dynare_estimation_init.m): data size, observed variables, jumping scale, filter horizon."
function _set_estimation_options!(ws, m::Model, nobs, n_est, fsa, first_obs, lik_init)
    O = ws.options_
    O.nobs = Float64(nobs)
    O.first_obs = first_obs
    O.varobs_id = _row(Int[m.ie[v] for v in m.varobs])
    O.number_of_observed_variables = Float64(length(m.varobs))
    isempty(_optf(ws, "mh_jscale", zeros(0, 0))) && (O.mh_jscale = 2.38 / sqrt(n_est))
    fv = _optb(ws, "filtered_vars", false)
    (!fv && !isempty(fsa)) && (fv = true)
    if fv && isempty(fsa)
        fsa = [1]
    end
    O.filtered_vars = fv
    O.filter_step_ahead = isempty(fsa) ? zeros(0, 0) : _col(fsa)
    O.nk = isempty(fsa) ? zeros(0, 0) : Float64(maximum(fsa))
    O.lik_init = Float64(lik_init)
    O
end

# ---------------------------------------------------------------------- estimation
"Dynare's exitflag of csminwel (its return code) from the message `posterior_mode` stores."
function _csminwel_exitflag(msg)
    for (k, v) in _CSMINWEL_MESSAGES
        v == msg && return Float64(k)
    end
    0.0
end

"""
    estimation!(ws=current workspace, var_list=[]; data=nothing, seed=0, options...)

Dynare's `estimation` statement on a workspace: the options of options_ (keywords are written into it first, as
`estimation(mode_compute=4, ...)` does) drive `Estimation`, `posterior_mode`, `sample_posterior` and `smooth`, and the results
go where Dynare 7.2 puts them: `oo_.posterior_mode` / `oo_.mle_mode` and `oo_.posterior_std_at_mode`,
`oo_.posterior.optimization`, `oo_.MarginalDensity`, `oo_.prior`, with an MCMC run `oo_.posterior_mean`, `_median`, `_hpdinf`,
`_hpdsup`, `_variance`, `_std`, `_deciles` and `oo_.posterior.metropolis`, and the (frequentist) smoother's `oo_.Smoother`,
`oo_.SmoothedVariables`, `oo_.UpdatedVariables`, `oo_.FilteredVariables`, `oo_.SmoothedShocks`,
`oo_.SmoothedMeasurementErrors`, `oo_.dr`. `M_.params`, `M_.Sigma_e` and `M_.H` are set to the mode (to the posterior mean
after an MCMC run), as in Dynare. Options the code cannot act on raise an `EstimationError`, as `Estimation` does.
`data` replaces the datafile; `seed` seeds the Metropolis-Hastings chains.
"""
function estimation!(ws::DynareWorkspace, var_list=String[]; data=nothing, seed=0, plots=nothing, display=nothing, options...)
    _with_plots(ws, plots, display) do
        _estimation!(ws, nothing, var_list, data, seed, options)
    end
end

"options_.dirname, the output folder of the estimation (the model's name by default)."
_estimation_dirname(ws) = (d = _unwrap1(_optf(ws, "dirname", "")); d isa AbstractString && !isempty(d) ? String(d) : ws.model.name)
"The variable `oo_recursive_` of the driver (`oo_recursive_ = dynare_estimation(var_list_)`)."
_set_oo_recursive!(ws, c) = (ws.vars["oo_recursive_"] = c; ws.model.session === nothing || (ws.model.session.sc.vars["oo_recursive_"] = c); c)

"""
Recursive (`nobs` a vector) or rolling-window (`first_obs` a vector) estimation, as dynare_estimation.m: one estimation per value
in ascending order (the first with the optimiser, later ones starting from the first's mode file); `oo_recursive_` keeps the `oo_`
of each (here `ws.state[:oo_recursive]`, keyed by the value) and, for `nobs` with `forecast`, `oo_.RecursiveForecast` collects
the forecasts of the runs. The returned `oo_` is the last run's.
"""
function _estimation_recursive!(ws, st, var_list, data, seed, options, key, vals)
    O, oo, m = ws.options_, ws.oo_, ws.model
    other = key == "nobs" ? "first_obs" : "nobs"
    ov = _optf(ws, other, NaN)
    (ov isa AbstractMatrix && length(ov) > 1) &&
        throw(EstimationError("You cannot simultaneously do rolling window and recursive estimation"))
    opts = Dict{Symbol,Any}(k => v for (k, v) in options if Symbol(k) != Symbol(key))     # the other one (first_obs of a recursive estimation) stays
    sorted = sort(Float64.(vals))
    mode_file0 = _optf(ws, "mode_file", zeros(0, 0))
    rec = Dict{Int,Any}()
    # each sample has its own output folder <dirname>_<value>; the later ones start from the mode file of the first
    # (options_.recursive_estimation_restart: every sample is estimated so many times again, starting from it)
    folder = _estimation_dirname(ws)
    restarts = _opti(ws, "recursive_estimation_restart", 0)
    try
        for (i, v) in enumerate(sorted)
            ws.state[:recursive_dname] = string(folder, "_", Int(v))
            O[key] = v
            _estimation!(ws, st, var_list, data, seed, opts)
            if i == 1 && _optf(ws, "mode_compute", 5.0) != 0
                O.mode_file = joinpath(dname(m), "Output", m.name * "_mode")
            end
            for _ in 1:restarts
                O[key] = v
                _estimation!(ws, st, var_list, data, seed, opts)
            end
            rec[Int(v)] = deepcopy(ws.oo_)
        end
    finally
        delete!(ws.state, :recursive_dname)
    end
    ws.state[:oo_recursive] = rec
    _set_oo_recursive!(ws, Cell(Any[haskey(rec, k) ? rec[k] : zeros(0, 0) for k in 1:Int(sorted[end])]))
    horizon = _opti(ws, "forecast", 0)
    if key == "nobs" && horizon > 0
        vl = _check_list_of_variables(ws, nothing, String.(collect(var_list)))
        mh = _opti(ws, "mh_replic", 0) > 0
        src = mh ? (("Mean", "MeanForecast", "Mean"), ("HPDinf", "MeanForecast", "HPDinf"), ("HPDsup", "MeanForecast", "HPDsup"),
                    ("HPDTotalinf", "PointForecast", "HPDinf"), ("HPDTotalsup", "PointForecast", "HPDsup")) :
                   (("Mean", "forecast", "Mean"), ("HPDinf", "forecast", "HPDinf"), ("HPDsup", "forecast", "HPDsup"))
        RF = MStruct()
        for (fld, parent, sub) in src
            S = MStruct()
            for v in vl
                rows = Vector{Float64}[]
                for n in sorted
                    P = get(rec[Int(n)], parent, nothing)
                    Q = P isa MStruct ? get(P, sub, nothing) : nothing
                    x = Q isa MStruct ? get(Q, v, nothing) : nothing
                    x === nothing && throw(EstimationError("recursive estimation: the forecast of $v is missing in the run with $key = $(Int(n))"))
                    push!(rows, vec(Float64.(x)))
                end
                S[v] = permutedims(reduce(hcat, rows))
            end
            RF[fld] = S
        end
        ws.oo_.RecursiveForecast = RF
    end
    O[key] = sorted[end]
    O.mode_file = mode_file0              # dynare_estimation.m puts back the user's mode_file
    ws
end

function _estimation!(ws::DynareWorkspace, st, var_list, data, seed, options)
    m = _sync_model!(ws)
    O, oo = ws.options_, ws.oo_
    _take_options!(ws, options, "estimation!")
    _delete_surprise_shocks!(ws)
    if _opti(ws, "order", 1) == 1 && haskey(ws.state, :est_last) && ws.state[:est_last].est.options["order"] > 1 && _optb(ws, "particle.status", true)
        _optb(ws, "replicate_dynare_bugs", false) && throw(ModelError("structure has no member 'ghs2'", :dynare))
        warn_once(m, "estimation(order=1) after an estimation at order $(ws.state[:est_last].est.options["order"]): the Kalman filter is used. Dynare 7.2 keeps options_.particle.status " *
                     "on, runs the nonlinear filter with the rules of order 1 and stops (`order-1-after-order-2`)")
    end
    m.options["M_.dname"] = get(ws.state, :recursive_dname, _estimation_dirname(ws))
    ws.M_.dname = dname(m)
    if !haskey(ws.state, :recursive_dname)
        _set_oo_recursive!(ws, Cell(Any[], (0, 0)))
        for key in ("nobs", "first_obs")
            v = _optf(ws, key, NaN)
            (v isa AbstractMatrix && length(v) > 1) &&
                return _estimation_recursive!(ws, st, var_list, data, seed, options, key, vec(Float64.(v)))
        end
    end
    stopts = st === nothing ? Dict{String,Any}() : (o = get_or(st, "options", nothing); o isa AbstractDict ? o : Dict{String,Any}())
    # EstimationStatement::writeOutput: estimation(diffuse_filter) emits options_.steadystate.nocheck = true (it persists in options_)
    if _optb(ws, "diffuse_filter", false)
        get!(m.options, "steady", Dict{String,Any}())["steadystate.nocheck"] = true
        (ss = get(O, "steadystate", nothing)) isa MStruct ? (ss.nocheck = true) : (ss = MStruct(); ss.nocheck = true; O.steadystate = ss)   # what the solvers read (_with_options)
    end
    # EstimationStatement::writeOutput: options_.order = 1 unless the statement gives an order
    (haskey(stopts, "order") || haskey(options, :order)) || (O.order = 1.0)
    _undo_logged_ss!(ws)                       # dynare_estimation.m: a steady state logged by stoch_simul(loglinear) is undone (before everything else)
    # no estimated_params block and no optimisation (mode_compute=0): Dynare runs the smoother at the calibrated values, as calib_smoother
    if !has_estimated_params(m) && _optf(ws, "mode_compute", 5.0) == 0 &&
       _optb(ws, "smoother", false)
        _check_skewed_command(ws)
        _update_csn!(ws)                       # dynare_estimation_1.m: set_all_parameters
        r_ = _calib_smoother!(ws, st, var_list, (;))
        # dynare_estimation.m (mode_compute=0 with the smoother): options_.varlist = check_list_of_variables(options_, M_, var_list)
        ws.options_.varlist = _cellcol(_check_list_of_variables(ws, nothing, String.(collect(var_list))))
        return r_
    end
    vl = String.(collect(var_list))
    for v in vl
        haskey(m.ie, v) || throw(EstimationError("estimation: $v is not an endogenous variable"))
    end
    _undo_logged_ss!(ws)                       # dynare_estimation.m: a steady state logged by stoch_simul(loglinear) is undone
    fsa = _fsa(ws)
    smoother_flag = _optb(ws, "smoother", false)
    wants_filter = _optb(ws, "filtered_vars", false) || !isempty(fsa)
    first_obs0 = let v = _optf(ws, "first_obs", NaN); v isa Real ? Float64(v) : (v isa AbstractArray && length(v) == 1 && v[1] isa Real) ? Float64(v[1]) : NaN end
    # dynare_estimation_1.m returns before it resets first_obs to NaN when only the smoother runs (mode_compute=0, order 1)
    early_return = (_optf(ws, "mode_compute", 4.0) == 0 && isempty(string(_optf(ws, "mode_file", ""))) && _opti(ws, "order", 1) == 1) ||
                   _opti(ws, "order", 1) > 1        # with a particle filter dynare_estimation_1.m returns before the reset too
    psm = _raw_sampling_method(_flat_options(O))
    if psm in SMC_METHODS && has_estimated_params(m)
        # dynare_estimation_1.m (issmc) and check_posterior_sampler_options.m: options_ keeps these values after the command
        O.mode_compute = 0.0; O.mh_replic = 0.0
        O.mh_recover = false; O.load_mh_file = false; O.load_results_after_load_mh = false
        psm == DIME ? (O.prior_trunc = 0.0) : (O.cova_compute = 0.0; O.mh_posterior_mode_estimation = false)
        early_return = _opti(ws, "order", 1) > 1 || _optb(ws, "smc_posterior_mode_estimation", false)
    end
    result = _with_options(ws, _SOLVE_KINDS) do
        if _optb(ws, "partial_information", false)
            warn_once(m, "estimation(partial_information): Dynare 7.2 computes the likelihood of the model under full information; the option only turns the classical smoother off. JDyn does the same")
            _opti(ws, "forecast", 0) > 0 && _opti(ws, "mh_replic", 20000) == 0 && throw(EstimationError("estimation: forecast without the classical smoother (partial_information)"))
        end
        kw = _estimation_kwargs(ws, keys(options))
        delete!(kw, :partial_information)
        _check_skewed_command(ws)                      # src/results_skew.jl
        est = Estimation(m; data=data, statement=0, kw...)
        _attach_prior_restrictions!(ws, est)          # <fname>_prior_restrictions.m (dynare_estimation_init.m)
        o = est.options
        haskey(o, "nl") && _check_nonlinear_options!(est; smoother=smoother_flag, filtered=wants_filter,
                                                     forecast=_opti(ws, "forecast", 0), mh=o["mh_replic"] > 0)
        bayes = is_bayesian(est.prior)
        _check_occbin_posterior(est; bayesian_irf=_optb(ws, "bayesian_irf", false), moments_varendo=_optb(ws, "moments_varendo", false),
                                forecast=bayes && _opti(ws, "forecast", 0) > 0 && (o["mh_replic"] > 0 || _est_flag(get(o, "load_mh_file", false))))        # src/occbin_posterior.jl
        psm in SMC_METHODS && _check_sampler_analyses(ws, est)
        if _opti(ws, "forecast", 0) > 0 && !haskey(ws.state, :het_forecast_note)
            ws.state[:het_forecast_note] = true
            heteroskedastic_forecast_note(est)
        end
        # mode file, samplers without a mode search, load_mh_file (src/mcmc_stage.jl)
        mfile = String(get(o, "mode_file", ""))
        load_mh = _est_flag(get(o, "load_mh_file", false))
        skip_mode = bayes && samples_without_mode(est)
        mc0 = skip_mode || (o["mode_compute"] == 0 && isempty(mfile))
        # a nonlinear filter (order > 1): dynare_estimation_1.m does not return after mode_compute=0 (that early return is for order 1 without
        # a particle filter), so the sampler runs from the initial values (with cova_compute=0: no Hessian, MCMC_jumping_covariance decides)
        nl_mc0 = haskey(o, "nl") && mc0 && !skip_mode
        nl_mc0 && o["cova_compute"] != 0 && !_est_flag(get(o, "mh_posterior_mode_estimation", false)) &&
            throw(Unsupported("estimation with a nonlinear filter and mode_compute=0 computes the Hessian at the initial values (cova_compute=1: Dynare's numerical Hessian of the particle-filter likelihood) and is not implemented; use cova_compute=0"))
        mcmc_wanted = bayes && (skip_mode ? (sampling_method(est) in SMC_METHODS || o["mh_replic"] > 0 || load_mh) :
                                            (nl_mc0 ? (o["mh_replic"] > 0 || load_mh) : (!mc0 && (o["mh_replic"] > 0 || load_mh))))
        if mc0 && !skip_mode && !nl_mc0 && (o["mh_replic"] > 0 || load_mh) && bayes
            @warn "estimation: mode_compute=0 without a mode_file: Dynare returns before the Metropolis-Hastings run, so mh_replic=$(o["mh_replic"]) is not used"
        end
        # Dynare sets M_ to the initial values first; the steady state it stores is the one at those values
        # (with a mode_file, dynare_estimation_init.m has replaced xparam1 by the file's values before it: check_mode_file.m).
        # dynare_estimation_init.m (line 512) evaluates it from oo_.steady_state and stores it in oo_.steady_state, and every
        # likelihood evaluation (dynare_resolve -> evaluate_steady_state) starts its numerical search there: it becomes the guess
        # (initial_estimation_checks.m evaluates it once more from that point, which returns it unchanged)
        x_init = isempty(mfile) ? est.x0 : match_mode_file(est, read_mode_file(m, mfile); mode_compute=o["mode_compute"])[1]
        sol0 = try
            first_order(m; params=model_params(est, x_init), qz_criterium=o["qz_criterium"], loglinear=o["loglinear"], store_hold=false)
        catch e
            e isa Union{SteadyStateError,BlanchardKahnError,LoglinearError} || rethrow()
            nothing
        end
        if sol0 !== nothing
            oo.steady_state = _col(sol0.steady_state)
            ys_lvl = Float64.(vec(sol0.steady_state))
            if length(ys_lvl) == m.n_endo && all(isfinite, ys_lvl)
                for (v, y) in zip(m.endo_names, ys_lvl)
                    m.initval[v] = y                     # restored by _with_options after the statement
                end
                est.solve_cache = nothing
            end
        end
        # dynare_estimation_1.m: M_.sigma_e_is_diagonal from the estimated and the declared correlations (not from a calibrated covariance)
        ws.M_.sigma_e_is_diagonal = set_sigma_e_flag!(m, isempty(est.groups.cx) && isdiag(est.Corr_decl))
        # no optimiser and no chain: the evaluation at the given vector is the result (a periodic solution of OccBin's filter says so)
        o["mode_compute"] == 0 && !mcmc_wanted && (est.periodic_final = Vector{Float64}(x_init))
        initial_estimation_checks(est, x_init)          # at xparam1, which a mode file has replaced (dynare_estimation_init.m)
        if _optb(ws, "debug", false)         # initial_estimation_checks.m: with options_.debug the objective at the initial (or mode-file) values
            theta_init = isempty(mfile) ? est.x0 : match_mode_file(est, read_mode_file(m, mfile); mode_compute=o["mode_compute"])[1]
            checked = haskey(o, "nl") ? _NL_INITIAL[] : nothing
            fv, finfo = checked !== nothing && checked[1] == theta_init && isfinite(checked[2]) ? (checked[2], 0) : _dsge_likelihood(est, theta_init; bounds=(est.lb, est.ub))[1:2]
            finfo == 0 || throw(EstimationError("the likelihood at the initial parameters cannot be computed: $(est.last_info)"))
            oo.likelihood_at_initial_parameters = Float64(fv)
        end
        O.noconstant = 0.0
        _store_prior!(oo, est)
        # set_prior.m (dynare_estimation_init.m): <fname>/prior/definition.mat, read by a later mh_initialize_from_previous_mcmc
        try
            write_prior_definition!(est)
        catch e
            @warn "estimation: <fname>/prior/definition.mat could not be written" exception = e
        end
        _store_dr_estimation!(oo, m)
        # dynare_estimation_1.m: oo_.posterior.optimization.{mode, Variance, log_density} = [] before anything fills them; an SMC sampler and
        # mh_posterior_mode_estimation (the prior mode is used, no optimisation) and the slice sampler started from the prior (no mode,
        # mode_compute = 0) leave them empty
        if skip_mode || _est_flag(get(o, "mh_posterior_mode_estimation", false))
            P0 = get(oo, "posterior", nothing)
            P0 isa MStruct || (P0 = MStruct(); oo.posterior = P0)
            old = get(P0, "optimization", nothing)
            O0 = MStruct()
            old isa MStruct && haskey(old, "optimization_info") && (O0.optimization_info = old.optimization_info)
            O0.mode = zeros(0, 0); O0.Variance = zeros(0, 0); O0.log_density = zeros(0, 0)
            P0.optimization = O0
        end
        _fig_est!(ws, :prior, est)                  # src/plots_hooks.jl (figures only with plots=true)
        theta = copy(est.x0)
        mode = nothing
        mc = nothing
        post = nothing
        mhm = NaN
        smooth_at = nothing                       # parameter vector of the final smoother, if it runs
        if mc0
            if mcmc_wanted && !nl_mc0       # a sampler that needs no mode (slice from the prior mode, SMC)
                mc, post, theta = _mcmc_block!(ws, m, est, nothing, vl, seed)
                # dynare_estimation_1.m: the frequentist smoother runs at the posterior mean (get_posterior_parameters('mean'), also
                # after an SMC sampler) unless the Bayesian smoother ran over the draws (smoother with mh_replic > 0 or load_mh_file; none with a particle
                # filter). An SMC sampler sets mh_replic to 0: in Dynare the smoother then runs after hssmc and dsmh too and overwrites the results of
                # the smoother over the draws (`smc-smoother-overwritten`)
                if post !== nothing && _optb(ws, "frequentist_smoother", true) && !_optb(ws, "partial_information", false) && !haskey(o, "nl") && !(smoother_flag && (o["mh_replic"] > 0 || load_mh)) &&
                   !(smoother_flag && sampling_method(est) in (HSSMC, DSMH) && !dynare_bug("smc-smoother-overwritten", _optb(ws, "replicate_dynare_bugs", false)))
                    smooth_at = theta
                end
            elseif nl_mc0
                # dynare_estimation_1.m: oo_.posterior.optimization.mode = xparam1 (no fval, no Hessian: log_density and Variance stay empty),
                # display_estimation_results_table.m: oo_.posterior_mode / posterior_std_at_mode (NaN: no Hessian) or the mle_ fields
                P = get(oo, "posterior", nothing)
                P isa MStruct || (P = MStruct(); oo.posterior = P)
                O1 = MStruct(); O1.mode = _col(theta); O1.Variance = zeros(0, 0); O1.log_density = zeros(0, 0)
                P.optimization = O1
                tag = bayes ? "posterior" : "mle"
                _fill_by_name!(oo, tag * "_mode", est, theta)
                _fill_by_name!(oo, tag * "_std_at_mode", est, fill(NaN, est.n))
                if mcmc_wanted
                    mc, post, theta = _mcmc_block!(ws, m, est, nothing, vl, seed)
                end
            else
                smoother_flag && (smooth_at = theta)
            end
        else
            t0 = time()
            from_file = o["mode_compute"] == 0
            x0m = est.x0
            if !from_file && !isempty(mfile)       # mode_compute > 0: the starting values, and the Hessian mode_compute=6 starts from (check_mode_file.m)
                x0m, o["initial_hessian"] = match_mode_file(est, read_mode_file(m, mfile); mode_compute=o["mode_compute"])
            end
            mode = from_file ? mode_from_file(est, mfile) : posterior_mode(est; x0=x0m, rng=dynare_rng(ws), replicate_dynare_bugs=_optb(ws, "replicate_dynare_bugs", false))
            runtime = time() - t0
            theta = copy(mode.x)
            _fig_est!(ws, :mode, est; mode=mode)
            if !from_file                      # dynare_estimation_1.m: <fname>/Output/<fname>_mode.mat (xparam1, hh, parameter_names, fval)
                try
                    out = output_folder(m, "Output"); mkpath(out)
                    md = Dict{String,Any}("xparam1" => reshape(copy(mode.x), :, 1), "parameter_names" => reshape(copy(est.names), :, 1),
                                          "fval" => -mode.log_posterior)
                    o["cova_compute"] != 0 && mode.hessian !== nothing && (md["hh"] = Matrix{Float64}(mode.hessian))
                    mat_write(joinpath(out, m.name * "_mode.mat"), md)
                catch e
                    @debug "mode file not written" e
                end
            end
            P = get(oo, "posterior", nothing)
            P isa MStruct || (P = MStruct(); oo.posterior = P)
            old = get(P, "optimization", nothing)
            haskey(P, "optimization") && delete!(P, "optimization")
            opt = MStruct()
            # no optimisation: Dynare leaves the optimization_info of an earlier estimation of the file
            from_file && old isa MStruct && haskey(old, "optimization_info") && (opt.optimization_info = old.optimization_info)
            if !from_file          # no optimisation, no optimization_info with a mode file (mode_compute=0)
                # NB: the helper's struct must be its own local: a closure that assigns a name also used in the enclosing scope
                # (it was `inf` in both) captures and overwrites the outer variable, which made optimization_info contain itself
                # with additional_optimizer_steps (a cyclic oo_ and a stack overflow in whatever walked it next)
                function mkinfo(rt, it, nf, msg, ef=NaN)
                    let s = MStruct()
                        s.runtime = rt; s.iterations = Float64(it); s.funcCount = Float64(nf)
                        s.exitflag = isnan(ef) ? _csminwel_exitflag(msg) : ef; s.message = msg
                        s
                    end
                end
                if length(mode.stages) > 1          # additional_optimizer_steps: oo_.posterior.optimization.optimization_info.stage_<k>
                    oinfo = MStruct()
                    for (k, sg) in enumerate(mode.stages)
                        oinfo["stage_$k"] = mkinfo(sg.runtime, sg.iterations, sg.nfev, sg.message, sg.exitflag)
                    end
                else
                    oinfo = mkinfo(runtime, mode.iterations, mode.nfev, mode.message, isempty(mode.stages) ? NaN : mode.stages[end].exitflag)
                end
                opt.optimization_info = oinfo
            end
            cova = o["cova_compute"] != 0
            opt.mode = _col(mode.x)
            # a Hessian that is not positive definite: Dynare still stores invhess (complex for a negative diagonal element of the Hessian)
            opt.Variance = !cova ? zeros(0, 0) : mode.inv_hessian !== nothing ? Matrix{Float64}(mode.inv_hessian) :
                           mode.inv_hessian_dyn !== nothing ? mode.inv_hessian_dyn : zeros(0, 0)
            opt.log_density = from_file ? zeros(0, 0) : mode.log_posterior     # Dynare has no fval with a mode file
            P.optimization = opt
            cova && mode.inv_hessian === nothing && @warn "estimation: the Hessian at the mode is not positive definite (check_hessian_at_the_mode.m): no standard errors, no Laplace approximation"
            stdh = !cova ? fill(NaN, est.n) : mode.inv_hessian !== nothing ? mode_std(mode) :
                   mode.inv_hessian_dyn !== nothing ? dynare_std(mode.inv_hessian_dyn) : fill(NaN, est.n)
            tag = bayes ? "posterior" : "mle"
            _fill_by_name!(oo, tag * "_mode", est, mode.x)
            _fill_by_name!(oo, tag * "_std_at_mode", est, stdh)
            if bayes && cova
                MD = get(oo, "MarginalDensity", nothing)
                MD isa MStruct || (MD = MStruct(); oo.MarginalDensity = MD)
                MD.LaplaceApproximation = mode.inv_hessian === nothing ? NaN : mode.laplace
            end
            bayes && dsge_var_active(est) && _store_dsge_var!(oo, est, mode.x)        # oo_.dsge_var.posterior_mode (dynare_estimation_1.m)
            if mcmc_wanted
                (mode.inv_hessian !== nothing || String(get(o, "mcmc_jumping_covariance", "hessian")) != "hessian") ||
                    throw(EstimationError("mh_replic > 0 needs a posterior mode and its Hessian (mode_compute != 0 and cova_compute != 0)"))
                mc, post, theta = _mcmc_block!(ws, m, est, mode, vl, seed)      # Dynare then sets M_ to the posterior mean
            end
            # the frequentist smoother runs at the mode / posterior mean unless a Bayesian smoother was asked for
            # (Dynare skips it when the Bayesian smoother ran over the posterior draws)
            _optb(ws, "frequentist_smoother", true) && !_optb(ws, "partial_information", false) && !haskey(o, "nl") && !(smoother_flag && mcmc_wanted) && (smooth_at = theta)     # no smoother with a particle filter
        end
        res = nothing
        if smooth_at !== nothing
            sk = _smoother_kwargs(ws; full=false)
            res = smooth(m; estimation=est, theta=smooth_at, sk...)
        end
        ws.state[:est_last] = (est=est, mode=mode, mc=mc)
        mc0 && !mcmc_wanted && !nl_mc0 || _fig_est!(ws, :smoother, est; res=res)      # no figures when only the smoother was asked for (mode_compute=0)
        (est, theta, res, est.nobs, o["lik_init"])
    end
    est, theta, res, nobs, lik_init = result
    _apply_theta!(ws, est, theta)
    if res !== nothing
        _store_smoother_results!(oo, m, res; only=_selected_only(ws, m, vl))
        _store_dr_estimation!(oo, m, res.solution; kos=_optb(ws, "k_order_solver", false))
    end
    _estimation_forecast!(ws, m, est, theta, res, vl)
    _set_estimation_options!(ws, m, nobs, est.n, _fsa(ws), early_return && isnan(first_obs0) ? 1.0 : first_obs0, lik_init)
    O.varlist = _cellcol(_check_list_of_variables(ws, est, vl))
    # set_number_of_subdraws.m: the number found becomes options_.sub_draws, which a later estimation reads
    est_mc = ws.state[:est_last].mc
    if est_mc !== nothing && isempty(_optf(ws, "sub_draws", zeros(0, 0))) && !_est_flag(get(est.options, "mh_posterior_mode_estimation", false)) &&
       !(psm in SMC_METHODS && _est_flag(get(est.options, "smc_posterior_mode_estimation", false)))
        O.sub_draws = Float64(number_of_subdraws(est_mc, est))
    end
    _fig_occbin_ppf!(ws)                                # the QQ plots of Dynare's OccBin particle filter, if it was asked for them
    _gui!(oo, "ran_estimation")
    ws
end

# DensityOptions, _ngrid: src/repeated_draws.jl
"""
    _posterior_density(draws; ngrid=512, repeats=nothing) -> (ngrid x 2) [abscissa density]

The Gaussian-kernel density estimate of `posterior_moments.m` (kernel_density_estimate.m with the rule-of-thumb bandwidth of
mh_optimal_bandwidth.m, bandwidth option 0, corrected for repeated draws), on a grid of `ngrid` points; NaN for a variance
below 1e-12. The convolution is Dynare's, by FFT (`_ss_kde`). The correction for repeated draws is Dynare's count of sorted values
within `2*eps` of one another when `repeats` is `nothing` (what the MATLAB-callable `mh_optimal_bandwidth` receives: values only);
with `repeats` (a [`RepeatedDraws`](@ref) of the parameter draws behind the values) it is the corrected one unless
`replicate_dynare_bugs` (bug `kernel-density-repeated-draws-tolerance`).
"""
function _posterior_density(draws::AbstractVector; ngrid::Union{Int,DensityOptions}=512, repeats::Union{Nothing,RepeatedDraws}=nothing)
    ngrid isa DensityOptions && return _posterior_density(draws, ngrid, repeats)
    xx = sort(Float64.(draws))
    n = length(xx)
    mu = sum(xx) / n
    v = sum(abs2, xx .- mu) / (n - 1)
    v > 1e-12 || return fill(NaN, ngrid, 2)
    corr = _repeated_draws_correction(xx, repeats)
    p(a, b) = octave_exact() ? _gpow(a, b) : a^b
    h = 2 * sqrt(_ss_var(xx)) * p(sqrt(pi) * (1 / (2 * sqrt(pi))) / (12 * n), 1 / 5) * p(Float64(corr), 1 / 5)
    _ss_kde(xx, h, ngrid; replicate=repeats !== nothing && repeats.replicate)      # src/semi_gibbs.jl
end

# options_.estimation.moments_posterior_density other than the defaults: roughness of the kernel, its second moment, the kernel and its 4th and
# 6th derivatives (mh_optimal_bandwidth.m, kernel_density_estimate.m; Dynare's constants as they are)
const _KERNELS = Dict{String,NamedTuple}(
    "gaussian" => (mu02=1 / (2 * sqrt(pi)), mu21=1.0, k=x -> exp(-0.5 * x^2) / sqrt(2pi), k4=x -> (3 - 6x^2 + x^4) * exp(-0.5 * x^2) / sqrt(2pi),
                   k6=x -> (-15 + 45x^2 - 15x^4 + x^6) * exp(-0.5 * x^2) / sqrt(2pi)),
    "uniform" => (mu02=0.5, mu21=1 / 3, k=x -> 0.5 * (abs(x) <= 1), k4=nothing, k6=nothing),
    "triangle" => (mu02=2 / 3, mu21=1 / 6, k=x -> (1 - abs(x)) * (abs(x) <= 1), k4=nothing, k6=nothing),
    "epanechnikov" => (mu02=3 / 5, mu21=1 / 5, k=x -> 0.75 * (1 - x^2) * (abs(x) <= 1), k4=nothing, k6=nothing),
    "quartic" => (mu02=15 / 21, mu21=1 / 7, k=x -> 0.9375 * (1 - x^2)^2 * (abs(x) <= 1), k4=nothing, k6=nothing),
    "triweight" => (mu02=350 / 429, mu21=1 / 9, k=x -> 1.09375 * (1 - x^2)^3 * (abs(x) <= 1), k4=x -> (-1575 / 4 * x^2 + 315 / 4) * (abs(x) <= 1),
                    k6=x -> -1575 / 2 * (abs(x) <= 1)),
    "cosinus" => (mu02=pi^2 / 16, mu21=(pi^2 - 8) / pi^2, k=x -> pi / 4 * cos(pi / 2 * x) * (abs(x) <= 1), k4=x -> 1 / 64 * cos(pi * x / 2) * pi^5 * (abs(x) <= 1),
                  k6=x -> -1 / 256 * cos(pi * x / 2) * pi^7 * (abs(x) <= 1)))
function _check_density_options(d::DensityOptions)
    haskey(_KERNELS, d.kernel) || throw(EstimationError("mh_optimal_bandwidth:: This kernel function is not yet implemented in Dynare!"))
    ispow2(d.gridpoints) || throw(EstimationError("kernel_density_estimate:: The number of grid points must be a power of 2."))
    d.bandwidth == -2 && throw(EstimationError("options_.estimation.moments_posterior_density.bandwidth = -2: Dynare's mh_optimal_bandwidth.m stops on an undefined variable, JDyn has no such bandwidth"))
    d.bandwidth in (0, -1) || throw(EstimationError("mh_optimal_bandwidth:: Parameter bandwidth must be equal to 0, -1 or -2."))
    d.bandwidth == -1 && _KERNELS[d.kernel].k6 === nothing &&
        throw(EstimationError("I can't compute the optimal bandwidth with this kernel... Try the gaussian, triweight or cosinus kernels."))
    d
end
function _posterior_density(draws::AbstractVector, d::DensityOptions, repeats)
    d.kernel == "gaussian" && d.bandwidth == 0 && return _posterior_density(draws; ngrid=d.gridpoints, repeats)
    K = _KERNELS[d.kernel]
    xx = sort(Float64.(draws))
    n, ng = length(xx), d.gridpoints
    mu = sum(xx) / n
    v = sum(abs2, xx .- mu) / (n - 1)
    v > 1e-12 || return fill(NaN, ng, 2)
    corr, sigma = _repeated_draws_correction(xx, repeats), sqrt(v)
    h = if d.bandwidth == 0
        2 * sigma * (sqrt(pi) * K.mu02 / (12 * K.mu21^2 * n))^(1 / 5) * corr^(1 / 5)
    else                                                      # Sheather and Jones' plug-in
        I4 = 8 * 7 * 6 * 5 / ((2 * sigma)^9 * sqrt(pi))
        g3 = abs(2 * corr * K.k6(0.0) / (K.mu21 * I4 * n))^(1 / 9)
        I3 = -sum(K.k6((a - b) / g3) for a in xx, b in xx) / (n^2 * g3^7)
        g2 = abs(2 * corr * K.k4(0.0) / (K.mu21 * I3 * n))^(1 / 7)
        I2 = sum(K.k4((a - b) / g2) for a in xx, b in xx) / (n^2 * g2^5)
        I2 > 0 || throw(EstimationError("mh_optimal_bandwidth: the plug-in bandwidth (bandwidth = -1) is not defined for the $(d.kernel) kernel and this series (Dynare's is a complex number)"))
        (corr * K.mu02 / (n * I2 * K.mu21^2))^(1 / 5)
    end
    lo = xx[1] - (xx[end] - xx[1]) / 3; hi = xx[end] + (xx[end] - xx[1]) / 3
    absc = collect(range(lo, hi; length=ng)); inc = absc[2] - absc[1]
    xi = zeros(ng)
    steps = dynare_bug("kernel-density-grid-shift", repeats !== nothing && repeats.replicate) ? ng : ng - 1
    for x in xx
        xa = (x - lo) / (hi - lo) * steps; idx = floor(Int, xa); t = xa - idx
        xi[idx+1] += 1 - t; xi[idx+2] += t
    end
    kv = Float64[K.k(l * inc / h) for l in -ng:ng-1]           # kern(t - s) = kv[t - s + ng + 1]
    kv ./= sum(kv) * inc * n
    f = zeros(ng)
    @inbounds for s in 1:ng, t in 1:ng
        f[t] += xi[s] * kv[t-s+ng+1]
    end
    hcat(absc, f)
end

"""
GetPosteriorMeanVariance.m, the Metropolis branch: mean and variance updated file by file (chain by chain, files of `ceil(1e8/(npar+2)/8)` draws).
Dynare demeans each file's draws with the mean so far and leaves out the term for the change of the mean, so that with more than one chain
or file `oo_.posterior.metropolis.Variance` is too small (`mh-posterior-variance-parts`): by default the variance around the mean of all kept draws,
divided by their number as in Dynare.
"""
function _mh_mean_variance(mc::MCMCResult; maxbytes::Real=1e8, bugs::Bool=false)
    nb, T, npar = size(mc.draws)
    maxn = Int(ceil(maxbytes / (npar + 2) / 8))
    drop = mc.drop * T
    # Dynare starts from the scalar mean 0. With replicate_dynare_bugs a file whose kept part is one draw adds `sum(x2)'` (a scalar,
    # the sum over the parameters) to every element of the mean; corrected by default
    mu = bugs ? 0.0 : zeros(npar); V = zeros(npar, npar); nk = 0
    for b in 1:nb
        nblock = 0
        for lo in 1:maxn:T
            hi = min(lo + maxn - 1, T)
            nfile = hi - lo + 1
            if nblock + nfile <= drop
                nblock += nfile
                continue
            end
            first = nblock < drop ? Int(ceil(drop - nblock + 1)) : 1
            x2 = mc.draws[b, lo+first-1:hi, :]
            nf = size(x2, 1)
            bg = (nf == 1 && npar > 1) ? dynare_bug("mh-posterior-mean-variance", bugs) : bugs
            sx = (bg && nf == 1) ? sum(x2) : vec(_seqsum_cols(x2))
            old = mu
            mu = (nk .* mu .+ sx) ./ (nk + nf)
            xd = x2 .- (mu isa Number ? mu : mu')
            V = (nk .* V .+ (octave_exact() ? omtimes(xd, xd; ta=true, same=true) : xd' * xd)) ./ (nk + nf)
            if nk > 0 && old != mu && !dynare_bug("mh-posterior-variance-parts", bugs)
                V .+= (nk / (nk + nf)) .* ((mu .- old) * (mu .- old)')      # the draws before this file, around the new mean
            end
            nblock += nfile; nk += nf
        end
    end
    mu, V
end
_seqsum_cols(x) = [(s = 0.0; for i in axes(x, 1); s += x[i, j]; end; s) for j in axes(x, 2)]

"oo_.posterior_mean ... and oo_.posterior.metropolis after an MCMC run (GetPosteriorParametersStatistics.m, GetPosteriorMeanVariance.m)."
function _store_posterior_statistics!(oo::MStruct, est::Estimation, mc::MCMCResult, post, mhm; maxbytes::Real=1e8, bugs::Bool=false)
    names = est.names
    nm(f) = Float64[f(post[n]) for n in names]
    _fill_by_name!(oo, "posterior_mean", est, nm(p -> p.mean))
    _fill_by_name!(oo, "posterior_hpdinf", est, nm(p -> p.hpd[1]))
    _fill_by_name!(oo, "posterior_hpdsup", est, nm(p -> p.hpd[2]))
    _fill_by_name!(oo, "posterior_median", est, nm(p -> p.median))
    _fill_by_name!(oo, "posterior_variance", est, nm(p -> p.var))
    _fill_by_name!(oo, "posterior_std", est, nm(p -> p.std))
    _fill_by_name!(oo, "posterior_deciles", est, [post[n].deciles for n in names]; f=_col)
    X = kept_draws(mc)
    rd = RepeatedDraws(X; replicate=bugs)                 # the pooled kept draws behind every parameter density
    _fill_by_name!(oo, "posterior_density", est, [_posterior_density(X[:, j]; repeats=rd) for j in 1:est.n])
    MD = get(oo, "MarginalDensity", nothing)
    MD isa MStruct || (MD = MStruct(); oo.MarginalDensity = MD)
    MD.ModifiedHarmonicMean = mhm
    mu, V = _mh_mean_variance(mc; maxbytes, bugs)
    M = MStruct()
    M.mean = mu isa Number ? mu : _col(mu)      # a scalar only under replicate_dynare_bugs (Dynare's mean stays the scalar 0 + sum(x2)')
    M.Variance = V
    P = get(oo, "posterior", nothing)
    P isa MStruct || (P = MStruct(); oo.posterior = P)
    P.metropolis = M
    oo
end

# ---------------------------------------------------------------------- calib_smoother
"""
    calib_smoother!(ws=current workspace, var_list=[]; options...)

Dynare's `calib_smoother` (evaluate_smoother.m) on a workspace: the Kalman smoother at the calibration, or at the parameter set
`options_.parameter_set` (`posterior_mode`, `posterior_mean`, `posterior_median`, `mle_mode`, `prior_mode`, `prior_mean`; the
first four are read back from oo_ as Dynare's get_posterior_parameters.m does). Fills `oo_.Smoother`, `oo_.SmoothedVariables`,
`oo_.UpdatedVariables`, `oo_.FilteredVariables`, `oo_.SmoothedShocks`, `oo_.SmoothedMeasurementErrors`, `oo_.dr` and `oo_.prior`;
`M_.params` and the other M_ fields stay as they are, as in Dynare.
"""
function calib_smoother!(ws::DynareWorkspace, var_list=String[]; plots=nothing, display=nothing, options...)
    _with_plots(ws, plots, display) do
        _delete_surprise_shocks!(ws)
        _calib_smoother!(ws, nothing, var_list, options)
    end
end

function _calib_smoother!(ws::DynareWorkspace, st, var_list, options)
    m = _sync_model!(ws)
    delete!(m.options, "M_.dname")             # evaluate_smoother.m: dynare_estimation_init(var_list, M_.fname, ...) resets M_.dname
    ws.M_.dname = dname(m)
    O, oo = ws.options_, ws.oo_
    _take_options!(ws, options, "calib_smoother!")
    logged_guess = _estimation_init_logged_ss!(ws)          # estimation-init-logged-steady-state (src/results.jl)
    if logged_guess
        try
            return _calib_smoother_body!(ws, m, O, oo, st, var_list, options)
        catch e
            (err = _logged_guess_error(e)) === nothing ? rethrow() : throw(err)
        end
    end
    _calib_smoother_body!(ws, m, O, oo, st, var_list, options)
end

function _calib_smoother_body!(ws::DynareWorkspace, m, O, oo, st, var_list, options)
    stopts = st === nothing ? Dict{String,Any}() : (o = get_or(st, "options", nothing); o isa AbstractDict ? o : Dict{String,Any}())
    # CalibSmootherStatement::writeOutput
    (haskey(stopts, "parameter_set") || haskey(options, :parameter_set)) || (O.parameter_set = "calibration")
    O.smoother = true
    O.order = 1.0
    for v in String.(collect(var_list))
        haskey(m.ie, v) || throw(SmootherError("calib_smoother: $v is not an endogenous variable"))
    end
    pset = String(_optf(ws, "parameter_set", "calibration"))
    first_obs0 = let v = _optf(ws, "first_obs", NaN); v isa Real ? Float64(v) : (v isa AbstractArray && length(v) == 1 && v[1] isa Real) ? Float64(v[1]) : NaN end
    has_est = has_estimated_params(m)
    res, est = _with_options(ws, _SOLVE_KINDS) do
        sk = _smoother_kwargs(ws; full=true)
        est = nothing
        if has_est
            kw = _estimation_kwargs(ws, ())
            for k in (:parameter_set,)
                delete!(kw, k)
            end
            est = try
                Estimation(m; statement=0, kw...)
            catch e
                e isa Union{EstimationError,PriorError} || rethrow()
                pset == "calibration" || rethrow()
                warn_once(m, "calib_smoother: oo_.prior is not filled ($(sprint(showerror, e)))")
                nothing
            end
        end
        # set_prior.m: with estimated measurement errors M_.H becomes a matrix (of zeros where nothing is calibrated)
        est === nothing || (isempty(est.groups.vn) && isempty(est.groups.cn)) || (m.cache[:calibrated_me] = true)
        if pset == "calibration"
            res = smooth(m; sk...)
        else
            est === nothing && throw(SmootherError("parameter_set=$(repr(pset)) needs an estimated_params block"))
            theta = if pset == "posterior_mode"
                _xparam_from_oo(ws, est, "posterior_", "mode")
            elseif pset == "mle_mode"
                _xparam_from_oo(ws, est, "mle_", "mode")
            elseif pset == "posterior_mean"
                _xparam_from_oo(ws, est, "posterior_", "mean")
            elseif pset == "posterior_median"
                _xparam_from_oo(ws, est, "posterior_", "median")
            else
                parameter_vector(est, pset)
            end
            res = smooth(m; estimation=est, theta=theta, parameter_set=pset, sk...)
        end
        res, est
    end
    _store_prior!(oo, est)
    # dynare_estimation_init.m stores the steady state at the initial values of the estimated parameters
    ys0 = res.solution.steady_state
    if est !== nothing
        sol0 = try
            first_order(m; params=model_params(est, est.x0), qz_criterium=est.options["qz_criterium"], loglinear=est.options["loglinear"], store_hold=false)
        catch e
            e isa Union{SteadyStateError,BlanchardKahnError,LoglinearError} || rethrow()
            nothing
        end
        sol0 === nothing || (ys0 = sol0.steady_state)
    end
    oo.steady_state = _col(ys0)
    ws.state[:logged_ss] = false               # levels (evaluate_smoother does not touch options_.logged_steady_state)
    O.noconstant = 0.0
    _store_smoother_results!(oo, m, res; only=_selected_only(ws, m, String.(collect(var_list))), occbin_context=:evaluate)
    _store_dr_estimation!(oo, m, res.solution; kos=_optb(ws, "k_order_solver", false))
    nobs = size(res.smoothed, 1)
    # evaluate_smoother.m does not reset first_obs to NaN as dynare_estimation_1.m does
    _set_estimation_options!(ws, m, nobs, est === nothing ? 0 : est.n, _fsa(ws), isnan(first_obs0) ? 1.0 : first_obs0, res.options["lik_init"])
    _gui!(oo, "ran_calib_smoother")
    est === nothing || _fig_est!(ws, :smoother, est; res=res)       # src/plots_hooks.jl
    ws.state[:last_smoother] = res                                  # read by shock_decomposition (src/results_shockdec.jl)
    ws.state[:smooth_prefilter] = get(res.options, "prefilter", 0) == 1      # ... and by smoother2histval
    ws
end

# the commands act on the current workspace as MATLAB's act on the globals
estimation!(; kw...) = estimation!(_current(); kw...)
estimation!(var_list::AbstractVector; kw...) = estimation!(_current(), var_list; kw...)
calib_smoother!(; kw...) = calib_smoother!(_current(); kw...)
calib_smoother!(var_list::AbstractVector; kw...) = calib_smoother!(_current(), var_list; kw...)

"""
The `forecast=` option of `estimation` (dynare_estimation_1.m): the classical forecast from the smoother at the mode
(with `mode_compute=0` only when the smoother ran) into `oo_.forecast`; with `mh_replic > 0` the forecasts over the posterior draws
(`oo_.MeanForecast` ...) come from `_posterior_stage!`.
"""
function _estimation_forecast!(ws, m, est, theta, res, vl)
    nf = _opti(ws, "forecast", 0)
    nf > 0 || return
    mcmc = _opti(ws, "mh_replic", 0) > 0 && _opti(ws, "mode_compute", 5) != 0
    _check_histval_endval(ws)
    haskey(est.options, "nl") && return     # dynare_estimation_1.m returns before the forecast with a particle filter (_check_nonlinear_options!)
    mcmc && return                          # forecasts over the posterior draws: _posterior_stage!
    sm = res
    if sm === nothing
        _opti(ws, "mode_compute", 5) == 0 && return         # Dynare forecasts at the initial values only with `smoother`
        sm = smooth(m; estimation=est, theta=theta)
    end
    fc = forecast(sm, m; periods=nf, conf_sig=Float64(_optf(ws, "forecasts.conf_sig", 0.9)), var_list=String.(collect(vl)), replicate_dynare_bugs=_optb(ws, "replicate_dynare_bugs", false),
                  simul_periods=_opti(ws, "periods", 0))
    ws.oo_.forecast = forecast_struct(fc)
    _sd_note_path!(ws, "forecast"; smoothed=sm, horizon=nf, simul_periods=_opti(ws, "periods", 0))
    nothing
end


"""
`options_.varlist = check_list_of_variables(options_, M_, var_list)` (dynare_estimation.m), run non-interactively: the list after the
command (unique); with dsge_var and bayesian_irf the observed variables; without a list the consider_* option; otherwise all original
endogenous variables when posterior IRFs, moments, smoothed or filtered variables or forecasts are asked for, else empty.
"""
function _check_list_of_variables(ws, est, vl::Vector{String})
    m = ws.model
    vl = unique(vl)
    varobs = est === nothing ? String.(collect(_optf(ws, "varobs", String[]))) : copy(est.varobs)
    (_optb(ws, "dsge_var", false) || (est !== nothing && dsge_var_active(est))) && _optb(ws, "bayesian_irf", false) && return varobs
    isempty(vl) || return vl
    flag = nothing
    if est !== nothing
        for (k, v) in (("consider_all_endogenous", :all), ("consider_all_endogenous_and_auxiliary", :aux), ("consider_only_observed", :obs))
            _est_flag(get(est.options, k, false)) && (flag = v)
        end
    end
    flag == :all && return orig_endo_names(m)
    flag == :aux && return String.(m.endo_names)
    flag == :obs && return varobs
    wanted = _optb(ws, "bayesian_irf", false) || _optb(ws, "moments_varendo", false) || _optb(ws, "smoother", false) ||
             !isempty(_fsa(ws)) || _opti(ws, "forecast", 0) != 0
    wanted ? orig_endo_names(m) : String[]
end
