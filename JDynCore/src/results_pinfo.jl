# `stoch_simul(partial_information)`: the solution when agents observe only the variables in `varobs`. The numbers are in src/partial_info.jl; this file evaluates
# the steady state and the Jacobian, fills oo_.dr, oo_.irfs, oo_.autocorr and oo_.contemporaneous_correlation and writes Dynare's files. See
# docs/PARTIAL_INFORMATION.md.
#
# Ported from pydyn (pydyn/results_pinfo.py), which follows matlab/partial_information/{PCL_resol,dr1_PI,PCL_Part_info_irf,PCL_Part_info_moments}.m and the
# partial_information branches of matlab/stochastic_solver/stoch_simul.m of Dynare 7.2 (Copyright (C) 2001-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.

"JDyn's (and pydyn's) own option: the variance of the measurement error to add (Dynare 7.2 always adds 1e-6 when there is none)."
const PINFO_MEASUREMENT_ERROR = "partial_information_measurement_error"
"Options of stoch_simul that stoch_simul.m does not use with partial_information, with their defaults."
const _PINFO_UNUSED = ("periods" => 0, "simul_replic" => 1, "hp_filter" => 0, "one_sided_hp_filter" => 0, "bandpass.indicator" => false,
                       "conditional_variance_decomposition" => nothing, "pruning" => false, "k_order_solver" => false, "dr_cycle_reduction" => false,
                       "dr_logarithmic_reduction" => false, "drop" => 100, "replic" => 50)
_pinfo_stop(msg) = throw(ModelError(msg, :dynare))

"PCL_resol.m and dr1_PI.m: `(dr, solution, info)`; `info` is Dynare's vector, `[0.0]` for a solution. A steady state that cannot be computed throws."
function _pcl_resol(ws)
    m, oo = ws.model, ws.oo_
    rep = _model_replicate_bugs(m)
    D = MStruct()
    is_discretionary(m) && _pinfo_stop("discretionary_policy has no solution under partial information (Dynare 7.2 stops: it gives the solver the model without an equation for the policy instrument)")
    ys, params = try
        steady_state(m)
    catch e
        e isa SteadyStateError && (oo.dr = D)
        rethrow()
    end
    ys, params = Vector{Float64}(ys), Vector{Float64}(params)
    D.ys = _col(ys)
    _optb(ws, "aim_solver", false) && _pinfo_stop("Anderson and Moore AIM solver is not compatible with Partial Information models")
    n, nx = m.n_endo, m.n_exo
    any(v -> startswith(v, "AUX_EXPECT_LEAD_0_"), m.endo_names[orig_endo_nbr(m)+1:end]) && _pinfo_stop("Partial Information does not support EXPECTATION(0) operators")
    n_exo_det(m) == 0 || _pinfo_stop("the model has deterministic exogenous variables (varexo_det), which the partial information solver does not know (Dynare stops here too: vertical dimensions mismatch)")
    J = Matrix{Float64}(dynamic_jac(m, vcat(ys, ys, ys), exo_steady(m), params, ys))
    if _optb(ws, "loglinear", false) && !dynare_bug("pinfo-loglinear", rep)
        k = log_mask(m)
        if any(i -> k[i] && !(ys[i] > 0), 1:n)
            oo.dr = D
            throw(LoglinearError("The loglinearization of the model cannot be performed, because the steady state is not strictly positive", sum(v -> v < 1e-16 ? v * v : 0.0, ys)))
        end
        for b in 0:2, i in 1:n
            k[i] && (J[:, b*n+i] .*= ys[i])
        end
    end
    if !isequal(params, m.params) && !dynare_bug("pinfo-steady-state-parameters", rep)
        _store_params!(ws, params)
    end
    sol = try
        pi_gensys(J[:, 2n+1:3n], J[:, n+1:2n], -J[:, 1:n], -J[:, 3n+1:end], nx; invert=() -> !dynare_bug("pinfo-near-singular", rep))
    catch e
        e isa PartialInfoError ? _pinfo_stop(e.msg) : rethrow()
    end
    gev = any(x -> imag(x) != 0, sol.gev) ? sol.gev : real.(sol.gev)
    D.PI_ghx = copy(sol.G1pi); D.PI_ghu = copy(sol.impact); D.PI_TT1 = copy(sol.TT1); D.PI_TT2 = copy(sol.TT2)
    D.PI_nmat = sol.nmat === nothing ? zeros(0, 0) : copy(sol.nmat)
    D.PI_CC = 0.0; D.PI_gev = gev; D.PI_eu = _col(sol.eu); D.PI_FL_RANK = Float64(sol.FL_RANK)
    D.ghx = copy(sol.G1pi); D.ghu = copy(sol.impact)
    D.eigval = _eigcol(_aim_eig(sol.G1pi; vectors=false)[1])
    D.rank = Float64(sol.FL_RANK)
    if sol.nmat === nothing
        println("Number of unstable variables $(sol.nunstab)\ndoes not match number of expectational equations $(sol.FL_RANK)")
        many = sol.nunstab > sol.FL_RANK && !dynare_bug("pinfo-explosive-info", rep)
        return D, sol, [many ? 3.0 : 4.0, 1.0e8]
    end
    D, sol, [0.0]
end

"stoch_simul.m with options_.partial_information, after its checks."
function _stoch_simul_partial!(ws, var_list::Vector{String})
    m, oo = ws.model, ws.oo_
    delete!(ws.state, :pinfo_irf)
    _pinfo_unused_options(ws)
    D, sol, info = _pcl_resol(ws)
    oo.dr = D
    if _optb(ws, "loglinear", false) && get(ws.state, :logged_ss, false) !== true
        mask = log_mask(m)
        D.ys = _col([mask[i] ? _mlog(D.ys[i]) : D.ys[i] for i in 1:m.n_endo])
        _log_ss!(ws)
    end
    ws.state[:stoch_simul_info] = info
    if info[1] != 0
        _optb(ws, "noprint", false) && return oo
        _pinfo_stop(dynare_error_message(info; linear=_optb(ws, "linear", false), qz_zero_threshold=Float64(_optf(ws, "qz_zero_threshold", 1e-6))))
    end
    rep = _model_replicate_bugs(m)
    nirf = _opti(ws, "irf", 40)
    nomoments = _optb(ws, "nomoments", false)
    _optb(ws, "noprint", false) && (!nomoments || nirf > 0) && dynare_bug("pinfo-noprint", rep) &&
        _pinfo_stop("'PCL_varobs' undefined (Dynare 7.2 stops with the option noprint; take it out)")
    cell = get(ws.options_, "varobs", nothing)
    observed = cell isa Cell ? String[String(x) for x in cell.items] : cell isa AbstractString && !isempty(cell) ? [String(cell)] : cell === nothing ? copy(m.varobs) : String[]
    isempty(observed) && (observed = copy(m.endo_names))
    for v in observed; haskey(m.ie, v) || _pinfo_stop("stoch_simul(partial_information): $v in options_.varobs is not an endogenous variable"); end
    added = _pinfo_added_error(ws, length(observed))
    rows = cell isa Cell && !isempty(cell.items) ? cell.shape[1] : length(observed)       # for i=1:rows(varobs)
    rows < length(observed) && dynare_bug("pinfo-varobs-row", rep) && (observed = observed[1:rows])
    obs = Int[m.ie[v] for v in observed]
    added === nothing || (added = added[1:length(obs)])
    ivar = Int[m.ie[v] for v in var_list]
    try
        nomoments || _pinfo_moments!(ws, sol, obs, added, ivar)
        nirf > 0 && _pinfo_irfs!(ws, sol, obs, added, var_list, ivar, nirf)
    catch e
        e isa PartialInfoError ? _pinfo_stop(e.msg) : rethrow()
    end
    _optb(ws, "SpectralDensity.trigger", false) &&
        _pinfo_stop("structure has no member 'order_var' (spectral_density needs decision rules that the partial information solver does not give; Dynare 7.2 stops here too)")
    _setpath!(ws.options_, "partial_information", 0.0)
    oo
end

"Dynare accepts these options and does nothing with them here: say so."
function _pinfo_unused_options(ws)
    used = String[]
    for (k, d) in _PINFO_UNUSED
        v = _optf(ws, k, d)
        (v === nothing || v == d || (v isa Union{AbstractArray,AbstractString,Cell} && isempty(v)) || (v isa Real && v == (d === nothing ? 0 : d))) && continue
        push!(used, k)
    end
    isempty(used) || warn_once(ws.model, "stoch_simul(partial_information): Dynare 7.2 does not use the options $(join(used, ", ")) with partial_information, nor does JDyn: moments are " *
                                         "theoretical and unfiltered, there is no simulation and no variance decomposition")
    nothing
end

"`options_.partial_information_measurement_error`: the variance of a measurement error added to the observed variables that have none, a scalar or one number for each name of varobs; nothing if unset."
function _pinfo_added_error(ws, nobs::Int)
    v = _getpath(ws.options_, PINFO_MEASUREMENT_ERROR, nothing)
    (v === nothing || (v isa AbstractArray && isempty(v))) && return nothing
    ok = v isa Union{Real,AbstractArray{<:Real}} && !(v isa Bool)
    a = ok ? Float64.(vec(collect(v isa Real ? [v] : v))) : Float64[]
    (ok && length(a) in (1, nobs) && all(x -> isfinite(x) && x >= 0, a)) ||
        _pinfo_stop("options_.$PINFO_MEASUREMENT_ERROR is the variance of a measurement error: a finite number >= 0, or a vector of $nobs of them in the order of varobs (got $v)")
    length(a) == 1 ? fill(a[1], nobs) : a
end

function _pinfo_filter(ws, sol::PISolution, obs::Vector{Int}, added, for_irf::Bool)
    m = ws.model
    rep = _model_replicate_bugs(m)
    H = Matrix{Float64}(farr(ws.M_.H))
    ny, nobs = m.n_endo, length(obs)
    all_observed, declared = length(unique(obs)) == ny, any(!iszero, H)
    # Dynare's algorithm goes with the flag; an added error of zero for some variables is beyond it
    dynare = rep && (added === nothing || all(>(0), added))
    added === nothing && !declared && (rep || !all_observed) && (dynare = dynare_bug("pinfo-added-measurement-error", rep))
    as_is = false
    ((length(H) > 1 && size(H) != (ny, ny)) || (nobs == 1 && ny > 1 && declared)) && (as_is = dynare_bug("pinfo-measurement-error-rows", rep))
    for_irf && declared && dynare_bug("pinfo-responses-no-measurement-error", rep) && ((H, as_is) = (zeros(1, 1), false))
    if _pi_a22_size(sol) < PI_A22_SMALL
        ordinary = all_observed && !declared && (added === nothing || all(iszero, added))
        !dynare_bug("pinfo-singular-block", rep) && !ordinary && throw(PartialInfoError(PI_A22_MESSAGE))
    end
    flt = pi_agents_filter(sol, obs, Matrix{Float64}(m.Sigma_e), H, for_irf; dynare=dynare, added=added, as_is=as_is)
    for (i, j, v) in flt.zeroed                                 # nothing given is ignored silently
        a, b = m.endo_names[obs[i]], m.endo_names[obs[j]]
        what = i == j ? "variance of the measurement error of $a" : "covariance of the measurement errors of $a and $b"
        warn_once(m, "stoch_simul(partial_information): the $what ($v) is treated as zero. It is below $PI_NEGLIGIBLE_ERROR of the largest variance of a shock ($(flt.scale)), which the filter " *
                     "cannot resolve unless every observed variable has a larger measurement error (docs/PARTIAL_INFORMATION.md)")
    end
    flt
end

"PCL_Part_info_moments.m"
function _pinfo_moments!(ws, sol::PISolution, obs, added, ivar)
    m, oo = ws.model, ws.oo_
    rep, oct = _model_replicate_bugs(m), octave_exact()
    qz = Float64(_optf(ws, "qz_criterium", QZ_CRITERIUM))
    isnan(qz) && (qz = QZ_CRITERIUM)
    nocorr, ar = _optb(ws, "nocorr", false), _opti(ws, "ar", 5)
    nocorr && ar > 0 && dynare_bug("pinfo-nocorr", rep) && _pinfo_stop("'DELTA' undefined (Dynare 7.2 stops with the option nocorr unless ar = 0)")
    flt = _pinfo_filter(ws, sol, obs, added, false)
    bad = _pi_unit_root_rows(flt, 2 - qz)
    any(bad) && dynare_bug("pinfo-unit-root-moments", rep) && (bad = nothing)
    fp = _optb(ws, "lyapunov_fp", false)
    lyap(T, B, Q) = lyapunov_solver(T, B, Q, _pi_mult(_pi_mul(B, Q), copy(B)); db=_optb(ws, "lyapunov_db", false), srs=_optb(ws, "lyapunov_srs", false),
                                    doubling_tol=Float64(_optf(ws, "lyapunov_doubling_tol", 1e-16)), qz_criterium=qz,
                                    lyapunov_complex_threshold=Float64(_optf(ws, "lyapunov_complex_threshold", 1e-15)), oct=oct, fp=fp,
                                    fp_tol=Float64(_optf(ws, "lyapunov_fixed_point_tol", 1e-10)), fp_state=fp ? lyapunov_fp_state(m) : nothing)
    C0, d, Ck = pi_moments(sol, flt, ar, lyap, bad)
    corr, auto = zeros(0, 0), zeros(0, 0)
    sd = sqrt.(d)
    scale = Float64[sd[i] <= 1e-10 ? 0.0 : 1.0 / sd[i] for i in eachindex(sd)]
    scaled(C) = (scale .* C) .* scale'
    if !nocorr
        corr = scaled(C0)
        _optb(ws, "contemporaneous_correlation", false) && (oo.contemporaneous_correlation = corr[ivar, ivar])
    end
    if ar > 0
        auto = Matrix{Float64}(reduce(hcat, [diag(C) ./ d for C in Ck]))
        cells = Any[scaled(C)[ivar, ivar] for C in Ck]
        old = rep ? get(oo, "autocorr", nothing) : nothing           # oo_.autocorr{i} is written cell by cell: the later cells of an earlier run stay
        old isa Cell && length(old.items) > length(cells) && append!(cells, old.items[length(cells)+1:end])
        oo.autocorr = _cellrow(cells)
    end
    _mat5_write(joinpath(output_folder(m, "Output"), m.name * "_PCL_moments"), Pair{String,Any}["COV_YR0" => C0, "AutoCOR_YRk" => auto, "COR_Y" => corr])
    nothing
end

"The responses (stoch_simul.m, PCL_Part_info_irf.m)."
function _pinfo_irfs!(ws, sol::PISolution, obs, added, names, ivar, nirf::Int)
    m, oo = ws.model, ws.oo_
    rep = _model_replicate_bugs(m)
    cs = get_lower_cholesky_covariance(m.Sigma_e; add_tiny=Float64(_optf(ws, "add_tiny_number_to_cholesky", 1e-14)))
    relative = _optb(ws, "relative_irf", false)
    irfs = get(oo, "irfs", nothing)
    irfs isa MStruct || (irfs = MStruct())
    correlated = !isdiag(m.Sigma_e)
    flt = nothing
    responses = Dict{Int,Matrix{Float64}}()
    for i in sort(unique(Int[m.ix[s] for s in _shock_list(_getpath(ws.options_, "irf_shocks", nothing), m)]))
        cs[i, i] > 5e-7 || continue
        flt === nothing && (flt = _pinfo_filter(ws, sol, obs, added, true))
        # Dynare's impulse: the diagonal element of Sigma_e^0.5
        impulse = correlated && !dynare_bug("pinfo-responses-correlated-shocks", rep) ? cs[:, i] : nothing
        irfmat, irfst = pi_irf(sol, flt, i, nirf, impulse)
        _mat5_write(joinpath(m.mod_dir, string(m.name, "_PCL_PtInfoIRFs_", i, "_", m.exo_names[i])), Pair{String,Any}["irfmat" => irfmat, "irfst" => irfst])
        y = irfmat[:, 1:nirf]
        relative && (y = 100 .* y ./ cs[i, i])
        for (j, name) in zip(ivar, names)
            irfs[string(name, "_", m.exo_names[i])] = y[j:j, :]
        end
        responses[i] = permutedims(y)
    end
    isempty(keys(irfs)) || (oo.irfs = irfs)
    ws.state[:pinfo_irf] = (responses=responses, names=names, periods=nirf, relative=relative)
    nothing
end

"The figures of the last stoch_simul(partial_information), arranged as stoch_simul does."
function _pinfo_figures(ws)
    r = ws.state[:pinfo_irf]
    to_figure(irf_figures(ws.model, nothing; var_list=r.names, periods=r.periods, relative=r.relative, order=1, threshold=Float64(_optf(ws, "impulse_responses.plot_threshold", 1e-10)),
                          shocks=ws.model.exo_names[sort(collect(keys(r.responses)))], responses=r.responses))
end

# `[dr, info] = PCL_resol(M_, options_, oo_)` in MATLAB lines
bi!("PCL_resol") do I, a, nout
    (length(a) == 3 && nout <= 2 && all(x -> x isa MStruct, a)) || merr("Invalid call to PCL_resol")
    ws = _cmd_ws(I, "PCL_resol")
    M, O, oo = _own(ws, a[1]), _own(ws, a[2]), _own(ws, a[3])
    _on_structs(I, ws, M, O, oo, "PCL_resol") do
        _with_options(ws, _SOLVE_KINDS) do
            D, _, info = _pcl_resol(ws)
            Any[D, length(info) == 1 ? 0.0 : reshape(info, 1, :)][1:max(nout, 1)]
        end
    end
end

"The solution under partial information has no `oo_.dr.order_var`: the commands that need the rules of the full-information solver stop, as in Dynare."
_check_order_var(D, who="decision rules") = haskey(D, "order_var") ? nothing :
    throw(ModelError("$who: oo_.dr has no order_var" * (haskey(D, "PI_ghx") ? ": it holds the solution of stoch_simul(partial_information), which this command cannot use (Dynare 7.2 stops here too)" : "")))
