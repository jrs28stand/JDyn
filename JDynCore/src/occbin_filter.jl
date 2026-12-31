# Likelihood filters and smoother of OccBin models (port of pydyn/occbin_filter.py, which follows Dynare 7.2's
# matlab/+occbin/{IVF_core, match_function} (public domain: Cuba-Borda, Guerrieri, Iacoviello and Zhong, adapted by
# the Dynare Team), matlab/+occbin/map_regime.m (public domain: Guerrieri and Iacoviello), and the Dynare Team files
# (GPL-3.0-or-later) matlab/+occbin/{IVF_posterior, kalman_update_engine, kalman_update_algo_1, kalman_update_algo_3,
# DSGE_smoother, check_regimes, backward_map_regime, shock_decomposition, squeeze_shock_decomposition,
# write_regimes_to_xls, set_default_options, setup}.m, matlab/kalman/likelihood/missing_observations_kalman_filter.m
# (OccBin branch), matlab/kalman/missing_DiffuseKalmanSmootherH3_Z.m and DsgeSmoother.m (OccBin branches) and
# matlab/optimization/csolve.m (Christopher Sims, Dynare Team). See NOTICE.md.
#
# Two filters, both on the piecewise-linear solution of `Occbin`:
#   * the inversion filter (IVF): as many shocks as observed variables, no measurement error; in each period the
#     shocks that reproduce the observations are found through the piecewise-linear solution (csolve Newton steps)
#     and the likelihood is the shock density times the Jacobian of the shock-to-observable map;
#   * the piecewise Kalman filter (PKF): the Kalman update of each period is iterated with the regime-dependent
#     transition implied by the smoothed shocks of the two-period problem until the regime is consistent.
# Plus the OccBin smoother (DSGE_smoother), the OccBin shock decomposition and the regime table of occbin_write_regimes.
#
# A regime is Dynare's regime_history entry: one (regime, regimestart) pair of Int vectors per constraint, e.g.
# [([0, 1, 0], [1, 3, 5])] for one constraint binding in periods 3 and 4 (the type of OccbinResult.regime_history[t]).

const OccRegime = Vector{Tuple{Vector{Int},Vector{Int}}}
const _TRC = Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}

# ====================================================================== options
"set_default_options.m (flags likelihood, filter, smoother, solver; the fields the filters read)."
const OCCBIN_FILTER_DEFAULTS = Dict{String,Any}(
    "likelihood.brute_force_regime_guess" => true,
    "likelihood.brute_force_extra_regime_guess" => true,
    "likelihood.curb_retrench" => false,
    "likelihood.first_period_binding_regime_allowed" => 1,
    "likelihood.first_period_occbin_update" => 1,
    "likelihood.IF_likelihood" => false,
    "likelihood.inversion_filter" => false,
    "likelihood.IVF_shock_observable_mapping" => nothing,
    "likelihood.loss_function_regime_guess" => false,
    "likelihood.maxit" => 30,
    "likelihood.max_number_of_iterations" => 10,
    "likelihood.max_check_ahead_periods" => Inf,
    "likelihood.max_rule_size" => MAX_RULE_SIZE,      # JDyn's and pydyn's own (`_rule_limit`)
    "likelihood.number_of_initial_periods_with_extra_regime_guess" => 0,
    "likelihood.periods" => 3,
    "likelihood.check_ahead_periods" => 200,
    "likelihood.periodic_solution" => false,
    "likelihood.restrict_state_space" => true,
    "likelihood.status" => true,                      # set by the occbin_constraints block; false: the linear likelihood
    "likelihood.use_updated_regime" => true,
    "likelihood.init_regime_history" => nothing,
    "likelihood.init_binding_indicator" => nothing,
    "filter.guess_regime" => false,
    "filter.periodic_solution" => true,
    "filter.periodic_solution_state" => "dynare",     # JDyn's and pydyn's own: see `_PERIODIC_STATES`
    "filter.use_relaxation" => false,
    "filter.use_relaxation_tol_period" => 1,
    "filter.init_periods_using_particles" => false,
    "filter.particle.status" => false,                # Dynare's particle filter (occbin_ppf.jl)
    "filter.particle.number_of_particles" => 127,
    "filter.particle.draw_states_from_empirical_density" => true,
    "filter.particle.use_pkf_updated_state_threshold" => 1.0,
    "filter.particle.state_importance_sampling.pkf_init" => true,
    "filter.particle.state_importance_sampling.logpost_crit_threshold" => 5.0,
    "filter.particle.state_importance_sampling.slice_override_iteration" => 100.0,
    "filter.particle.state_importance_sampling.slice_burnin" => 10,
    "filter.particle.diagnostics.status" => false,
    "filter.particle.diagnostics.graph_periods" => nothing,
    "filter.particle.diagnostics.nograph" => true,
    "filter.particle.empirical_data_density.status" => false,
    "filter.particle.ensemble_kalman_filter" => false,
    "filter.particle.tobit" => false,
    "smoother.curb_retrench" => false,
    "smoother.debug" => false,
    "smoother.status" => true,                        # set by the occbin_constraints block
    "smoother.fast" => false,
    "smoother.first_period_occbin_update" => 1,
    "smoother.inversion_filter" => false,
    "smoother.linear_smoother" => true,
    "smoother.maxit" => 30,
    "smoother.max_check_ahead_periods" => Inf,
    "smoother.max_rule_size" => MAX_RULE_SIZE,
    "smoother.max_number_of_iterations" => 10,
    "smoother.periods" => 3,
    "smoother.check_ahead_periods" => 200,
    "smoother.periodic_solution" => false,
    "smoother.piecewise_only" => true,
    "smoother.store_results" => true,
    "smoother.plot" => true,
    "smoother.init_regime_history" => nothing,
    "smoother.init_binding_indicator" => nothing,
    "simul.periodic_solution_threshold" => 1,
    "simul.periodic_solution_strict" => true,
    "simul.reset_check_ahead_periods_in_new_period" => false,
    "simul.reset_regime_in_new_period" => false,
    "solver.maxit" => 10,
    "solver.solve_tolf" => 1e-5,
    "solver.solve_tolx" => 1e-10,
    "solver.solve_algo" => 3,
)

"The occbin_setup options that Dynare 7.2's occbin.setup copies into options_.occbin; the others are parsed and dropped."
const _OCC_SETUP_COPIED = Set(["simul.periods", "simul.curb_retrench", "simul.maxit", "simul.check_ahead_periods", "simul.debug",
    "simul.periodic_solution", "smoother.periods", "smoother.curb_retrench", "smoother.maxit", "smoother.check_ahead_periods",
    "smoother.debug", "smoother.periodic_solution", "smoother.inversion_filter", "likelihood.periods", "likelihood.curb_retrench",
    "likelihood.maxit", "likelihood.check_ahead_periods", "likelihood.periodic_solution", "likelihood.max_number_of_iterations",
    "filter.use_relaxation", "likelihood.inversion_filter"])
"The options of Dynare's OccBin particle filter and of the importance sampling, which occbin.setup.m should copy too (`ppf-setup-not-copied`)."
_occ_setup_forgotten(k::AbstractString) = startswith(k, "filter.particle.") || k == "filter.init_periods_using_particles" || startswith(k, "posterior_importance_sampling.")
"Whether `occbin_setup` puts the option `k` into `options_.occbin`: those that Dynare copies and, corrected, those it forgets."
_occ_setup_copies(m::Model, k::AbstractString) = k in _OCC_SETUP_COPIED || (_occ_setup_forgotten(k) && !dynare_bug("ppf-setup-not-copied", _model_replicate_bugs(m)))

"""
`filter.periodic_solution_state` (JDyn's and pydyn's own option), the filtered state and the next prediction of a period whose regime search cycled: "dynare"
as Dynare 7.2 (kalman_update_algo_1.m / _3.m leave those of the solver run made before the last update), "last_update" those of the last update
(`pkf-cycle-two-states`, docs/OCCBIN_ESTIMATION.md).
"""
const _PERIODIC_STATES = ("dynare", "last_update")
const _LAST_UPDATE_REPLICATE = "filter.periodic_solution_state = 'last_update' is not Dynare's: it cannot be combined with replicate_dynare_bugs = true"
const _NO_PERIODS = Int[]                    # `periodic_periods` of a run without a cycle: never written to

"'2009Q1, 2009Q3' (or the periods' numbers), at most `most` of them and then \"and n more\". `first_date`: (frequency, time) of period 1, or nothing."
function period_names(periods, first_date=nothing; most::Int=10)
    name(t) = first_date === nothing ? string(t) : date2string(first_date[2] + t - 1, Int(first_date[1]))
    join((name(t) for t in Iterators.take(periods, most)), ", ") * (length(periods) > most ? " and $(length(periods) - most) more" : "")
end
"`first_date`, or nothing where the data have no dates (dseries then counts from 1Y)."
_data_date(d) = d === nothing || (d[1] == 1 && d[2] < 1000) ? nothing : d

"""
Say, once per model, that the filter or smoother accepted periods whose regime search cycled. Nothing under `replicate_dynare_bugs`. `ppf`: Dynare's OccBin
particle filter. `final`: the parameter vector is the given one, so this is the result (else it may be one of the many an estimation tries).
"""
function periodic_solution_warning(m::Model, periods::Vector{Int}, first_date, o::Dict{String,Any}; ppf::Bool=false, final::Bool=false, replicate::Bool=false)
    (isempty(periods) || replicate || _model_replicate_bugs(m)) && return nothing
    key = "pkf-cycle-two-states " * (ppf ? "ppf" : "pkf") * (final ? " final" : "")
    key in m.warned && return nothing
    push!(m.warned, key)
    date = _data_date(first_date)
    last = o["filter.periodic_solution_state"] == "last_update"
    state = last ? "You chose filter.periodic_solution_state = 'last_update': the filtered state there is JDyn's, not Dynare's; this is not supported by theory and can still be far off." :
                   "Dynare's result, which is what you have, can be off by many log points in and after these periods, above all with little data."
    who = ppf ? "Dynare's OccBin particle filter (ppf): the search for the regime cycled (a periodic solution), in its piecewise Kalman filter pass or in the updates of particles," :
                "piecewise Kalman filter: the search for the regime cycled (a periodic solution)"
    which = final ? "This is the result at the given parameter vector: it has such periods. " :
            "(This is the first case: in an estimation it need not be the result, since many parameter vectors are tried" *
            (ppf ? "" : "; JDyn counts them and reports at the end of the mode search and of the chains") * ".) "
    numbered = date === nothing ? " (counted from the first observation)" : ""
    msg = "$who in period(s) $(period_names(periods, date))$numbered. No regime there agrees with the data. $state $(which)" *
          "Best avoid it: look at the parameters, the data in those periods and the sample. filter.periodic_solution = false (options_.occbin.filter.periodic_solution = false; " *
          "in the .mod file) rejects such parameter vectors, as in the paper behind the filter (Giovannini, Pfeiffer and Ratto 2021); compare with obc_filter='particle'" *
          (last ? "" : "; or try filter.periodic_solution_state = 'last_update'") * ". See docs/OCCBIN_ESTIMATION.md (pkf-cycle-two-states)."
    @warn msg _id = :pkf_periodic_solution _group = :periodic_solution
    nothing
end

# options the filters accept only at their default value (Dynare acts on them; JDyn does not implement them)
const _OCC_REFUSED = Dict{String,Any}("solver.solve_algo" => 3)

"""
The regimes that Dynare's filter starts its search from (check_regimes.m with `options_.occbin.<prefix>.init_regime_history` and `.init_binding_indicator`), or
nothing. Each period's search replaces those of the next ones, so only the first period searched feels them. Dynare's smoother replaces an indicator that comes without a
regime history by zeros (`occbin-smoother-binding-indicator`).
"""
function _init_regimes(o::Dict{String,Any}, prefix::AbstractString, k::Int, replicate::Bool=false)
    given(v) = !(v === nothing || (v isa AbstractArray && isempty(v)) || (v isa Union{Cell,SArray} && isempty(v.items)))
    h, bi = get(o, "$prefix.init_regime_history", nothing), get(o, "$prefix.init_binding_indicator", nothing)
    given(h) || given(bi) || return nothing
    prefix == "smoother" && !given(h) && any(!iszero, bi) && dynare_bug("occbin-smoother-binding-indicator", replicate) && return nothing
    regs = !given(h) ? nothing : _is_regime_history(h) ? _regimes_from_struct(h) :
           first(h) isa MStruct ? _regimes_from_struct(Cell(Any[x for x in h], (1, length(h)))) : OccRegime[r for r in h]
    prefix == "smoother" && regs !== nothing && (regs = vcat(regs[1:1], regs))           # missing_DiffuseKalmanSmootherH3_Z.m, before check_regimes
    if given(bi)
        B = reshape(Float64.(vec(collect(bi))), :, k)
        regs === nothing && (regs = OccRegime[base_regime(k) for _ in 1:size(B, 1)-1])
        size(B, 1) - 1 <= length(regs) || throw(EstimationError("options_.occbin.$prefix.init_binding_indicator has more rows than init_regime_history has periods, plus $(prefix == "smoother" ? "two" : "one")"))
        for t in 1:size(B, 1)-1
            regs[t] = OccRegime([r[1] == B[t+1, j] ? (r, s) : (vcat(Int(B[t+1, j]), r), vcat(1, s .+ 1)) for (j, (r, s)) in enumerate(regs[t])])
        end
    end
    length(regs) >= 2 || throw(EstimationError("options_.occbin.$prefix.init_regime_history (or init_binding_indicator) needs the regimes of two periods at least (Dynare 7.2 stops)"))
    all(r -> length(r) == k, regs) || throw(EstimationError("options_.occbin.$prefix.init_regime_history needs one regime for each constraint"))
    regs
end

"Option name of the manual (`likelihood_maxit`) or of options_.occbin (`likelihood.maxit`) -> key."
function _occ_key(name::AbstractString)
    occursin('.', name) && return String(name)
    name == "likelihood_max_kalman_iterations" && return "likelihood.max_number_of_iterations"
    for pre in ("likelihood_", "smoother_", "filter_", "simul_", "solver_")
        startswith(name, pre) && return pre[1:end-1] * "." * name[length(pre)+1:end]
    end
    throw(ArgumentError("unknown OccBin option $name"))
end

function _occ_convert(key, v)
    endswith(key, ".max_rule_size") && return _check_rule_size(v, "options_.occbin." * key)
    d = get(OCCBIN_FILTER_DEFAULTS, key, missing)
    (d === missing || d === nothing || v === nothing) && return v
    d isa Bool && return _asbool(v)
    x = d isa Integer ? _asnum(v) : 0.0
    d isa Integer && return isinf(x) ? Int(typemax(Int32)) : Int(round(x))          # (first_period_occbin_update = inf: no period has the update)
    d isa AbstractFloat && return _asnum(v)
    v
end

function _occ_set!(o::Dict{String,Any}, k::AbstractString, v)
    if k in ("likelihood_piecewise_kalman_filter", "smoother_piecewise_kalman_filter")
        o[split(k, "_")[1] * ".inversion_filter"] = !_asbool(v)
        return o
    end
    key = _occ_key(String(k))
    o[key] = _occ_convert(key, v)
    o
end

"""
    occbin_filter_options(m::Model, overrides=nothing; what="OccBin filtering") -> Dict{String,Any}

OccBin likelihood, filter and smoother options as Dynare 7.2 has them in `options_.occbin` after the .mod file's
statements: `set_default_options.m`, then for each `occbin_setup` in order the options `occbin.setup` copies (and those of the
particle filter, `ppf-setup-not-copied`; the others have no effect in Dynare 7.2 and are reported once with a warning), the `simul_*` options of
`occbin_solver` and the `options_.occbin.x = ...` lines. `overrides` (keys `"likelihood_maxit"` or `"likelihood.maxit"`) are applied last; options Dynare acts
on but JDyn does not implement (`solver.solve_algo`) raise.
"""
function occbin_filter_options(m::Model, overrides=nothing; what="OccBin filtering")
    o = copy(OCCBIN_FILTER_DEFAULTS)
    dropped = String[]
    for st in executed(m)
        kind = get(st, "statementName", "")
        kind in ("occbin_setup", "occbin_solver") || continue
        for (k, v) in get_or(st, "options", Dict{String,Any}())
            if kind == "occbin_solver"
                startswith(k, "simul.") && (o[k] = _occ_convert(k, v))
            elseif _occ_setup_copies(m, k)
                haskey(OCCBIN_FILTER_DEFAULTS, k) && (o[k] = _occ_convert(k, v))
            elseif k in ("likelihood.piecewise_kalman_filter", "smoother.piecewise_kalman_filter")
                push!(dropped, k)                 # not copied by occbin.setup either
            elseif !startswith(k, "simul.")
                push!(dropped, k)
            end
        end
    end
    # `options_.occbin.likelihood.x = ...` in the file (a later occbin_setup has taken its own options out, `_exec_statement!`)
    for (k, v) in line_fields(m, "occbin")
        haskey(OCCBIN_FILTER_DEFAULTS, k) || continue
        v isa AbstractArray && length(v) == 1 && (v = first(v))
        o[k] = v isa AbstractArray && isempty(v) ? nothing : _occ_convert(k, v)
    end
    isempty(dropped) || warn_once(m, "$what: these occbin_setup options have no effect (Dynare 7.2's occbin.setup does not copy them " *
                                     "into options_.occbin, so they are ignored here too; write options_.occbin.<name> = value; in the .mod file, or pass them as overrides, to use them): " *
                                     join(sort(unique(dropped)), ", "))
    if overrides !== nothing
        for (k, v) in overrides
            _occ_set!(o, string(k), v)
        end
    end
    _occ_check_options(o)
    o["filter.periodic_solution_state"] == "last_update" && _model_replicate_bugs(m) && throw(EstimationError(_LAST_UPDATE_REPLICATE))
    o
end

function _occ_check_options(o::Dict{String,Any})
    for (k, dflt) in _OCC_REFUSED
        v = get(o, k, dflt)
        same = dflt === nothing ? (v === nothing || (v isa AbstractArray && isempty(v))) : isequal(v, dflt)
        same || throw(EstimationError("OccBin option $k = $v is not implemented in JDyn (only $(dflt === nothing ? "empty" : dflt))"))
    end
    for k in ("likelihood.max_check_ahead_periods", "smoother.max_check_ahead_periods")
        o[k] === nothing && (o[k] = Inf)
    end
    v = o["filter.periodic_solution_state"]
    (v isa AbstractString && v in _PERIODIC_STATES) ||
        throw(EstimationError("filter.periodic_solution_state must be 'dynare' or 'last_update', not $(repr(v))"))
    o
end

"occbin.solver options of the likelihood or the smoother (set_occbin_options of dsge_likelihood.m, DSGE_smoother.m)."
function _occ_sim(o::Dict{String,Any}, prefix::AbstractString)
    Dict{Symbol,Any}(:periods => Int(o["$prefix.periods"]), :maxit => Int(o["$prefix.maxit"]),
        :check_ahead_periods => Int(o["$prefix.check_ahead_periods"]),
        :max_check_ahead_periods => Float64(o["$prefix.max_check_ahead_periods"]), :max_rule_size => _check_rule_size(o["$prefix.max_rule_size"], "options_.occbin.$prefix.max_rule_size"),
        :curb_retrench => Bool(o["$prefix.curb_retrench"]), :periodic_solution => Bool(o["$prefix.periodic_solution"]),
        :periodic_solution_threshold => Int(o["simul.periodic_solution_threshold"]),
        :periodic_solution_strict => Bool(o["simul.periodic_solution_strict"]),
        :reset_check_ahead_periods_in_new_period => Bool(o["simul.reset_check_ahead_periods_in_new_period"]),
        :reset_regime_in_new_period => Bool(o["simul.reset_regime_in_new_period"]))
end

# ====================================================================== regimes
base_regime(k::Integer) = OccRegime([([0], [1]) for _ in 1:k])
_copy_regime(r) = OccRegime([(copy(a), copy(b)) for (a, b) in r])

"map_regime.m: 0/1 vector -> (regime, regimestart)."
map_regime(ind::AbstractVector) = isempty(ind) ? ([0], [1]) : _map_regime(ind)

"backward_map_regime.m: binding indicator of length `start[end]` (the last regime's own period is left at 0, as in Dynare)."
function backward_map_regime(regime::AbstractVector, start::AbstractVector)
    ind = falses(Int(start[end]))
    for i in 1:length(regime)-1
        ind[Int(start[i]):Int(start[i+1])-1] .= regime[i] != 0
    end
    ind
end

"Regime one period later (kalman_update_algo_1.m: regimes0(2:3) from regimes0(1))."
_shift_regime(reg) = OccRegime([map_regime(backward_map_regime(r, s)[2:end]) for (r, s) in reg])

_max_start(regs) = maximum(maximum(s) for reg in regs for (_, s) in reg)

"Binding indicator (periods x constraints): whether each constraint binds in the period a regime-history entry refers to."
regime_indicator(rh) = isempty(rh) ? zeros(Int, 0, 0) : [rh[t][j][1][1] for t in eachindex(rh), j in eachindex(rh[1])]

# ====================================================================== solver
"occbin.solver for the filters: `(error_flag, result)`, Dynare's error flag instead of an exception."
function _occ_solve(ob::Occbin, shocks::AbstractMatrix, init, sim::Dict{Symbol,Any}; init_regime=nothing, exo_pos=nothing, whole_guess::Bool=true)
    try
        return 0, simulate(ob, shocks; init=init, init_regime=init_regime, exo_pos=exo_pos, whole_guess=whole_guess, sim...)
    catch e
        e isa OccbinError && return error_flag(e), nothing
        e isa Union{LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,DomainError} && return 311, nothing
        rethrow()
    end
end

"(T, R, C) of the first period of regime `reg` (check_regimes.m: occbin.solver with `init_regime` and `maxit = 1`)."
function _regime_rule(ob::Occbin, reg, sim::Dict{Symbol,Any})
    reg == base_regime(ob.k) && return (ob.P, ob.Q, zeros(ob.n))
    nper = _max_start([reg])
    kw = copy(sim); kw[:maxit] = 1; kw[:periods] = nper
    flag, res = _occ_solve(ob, zeros(1, ob.n_exo), nothing, kw; init_regime=[reg])
    flag == 0 && return res.ss[1]
    # Dynare keeps the matrices computed before the error (312: binding at the horizon)
    ind = falses(nper + 1, ob.k)
    for (j, (r, s)) in enumerate(reg)
        b = backward_map_regime(r, s)
        ind[1:length(b), j] = b
    end
    rules = _rules(ob, ind, _tmax(ind))
    isempty(rules) ? (ob.P, ob.Q, zeros(ob.n)) : rules[1]
end

# ====================================================================== csolve
"The Newton step `-(grad \\ f0)` where the reciprocal condition number (as `_rcond`) is at least 1e-12; else `nothing`."
function _csolve_step(grad::Matrix{Float64}, f0::Vector{Float64})
    all(isfinite, grad) || return nothing
    F = lu(grad; check=false)
    issuccess(F) || return nothing
    # LAPACK's estimate of the condition number is a lower bound, seldom off by more than a factor of ten: the inverse only where that could matter
    size_ = opnorm(grad, 1)
    rc = LAPACK.gecon!('1', F.factors, size_)
    rc >= 1e-8 || 1 / (size_ * opnorm(inv(F), 1)) >= 1e-12 || return nothing
    ldiv!(F, -f0)
end

"""
csolve.m (Sims): Newton steps with backtracking on sum(|f|). `gradfun(x)` returns (f, grad). Returns (x, rc), rc = 0 on
success. The random search (when no progress is made) draws from `rng`.
"""
function csolve(fun, x0::AbstractVector, gradfun, crit, itmax; rng=Random.default_rng(), randfun=nothing)
    fun isa _Fn && (gradfun === nothing || gradfun isa _Fn) ||
        return csolve(_ResFn(fun), x0, gradfun === nothing ? nothing : _Fn{Any}(gradfun), crit, itmax; rng=rng, randfun=randfun)
    delta, alpha = 1e-6, 1e-3
    x = Vector{Float64}(x0)
    nv = length(x)
    tvec = delta * Matrix{Float64}(I, nv, nv)
    f0 = fun(x)
    af0 = sum(abs, f0)
    af00 = af0
    itct = 0
    rc = 0
    while true
        if itct > 3 && af00 - af0 < crit * max(1.0, af0) && isodd(itct)
            randomize = true
            dx0 = zeros(nv)
        else
            if gradfun === nothing            # `gradfun = []`: forward differences, f0 kept
                grad = zeros(nv, nv)
                for i in 1:nv
                    grad[:, i] = (fun(x + tvec[:, i]) - f0) / delta
                end
            else
                f0, grad = gradfun(x)
                grad isa SparseMatrixCSC || (grad = Matrix{Float64}(grad))       # a sparse Jacobian (stacked problem) keeps Octave's sparse backslash below
            end
            randomize = false
            if grad isa Matrix{Float64} && !octave_exact()                    # one factorisation for the condition number and the step
                dx0 = _csolve_step(grad, f0)
                dx0 === nothing || @goto step
            end
            rc_ = all(isfinite, grad) ? _rcond(grad isa SparseMatrixCSC ? Matrix(grad) : grad) : 0.0
            (!isfinite(rc_) || rc_ < 1e-12) && (grad = grad + tvec)
            dx0 = if all(isfinite, grad)
                try
                    grad isa SparseMatrixCSC ? -_ns_backslash(grad, Vector{Float64}(f0)) : -(grad \ f0)
                catch e
                    e isa LinearAlgebra.SingularException || rethrow()
                    -(pinv(grad) * f0)
                end
            else
                fill(NaN, nv)
            end
        end
        @label step
        randomize && (dx0 = _vnorm(x) ./ (randfun === nothing ? randn(rng, nv) : randfun(nv)))
        lam = 1.0
        fmin, xmin, afmin = f0, x, af0
        dxsize = _vnorm(dx0)
        factor, shrink, subdone = 0.6, true, false
        while !subdone
            dx = lam * dx0
            f = fun(x + dx)
            af = sum(abs, f)
            if af < afmin
                afmin, fmin, xmin = af, f, x + dx
            end
            if (lam > 0 && af0 - af < alpha * lam * af0) || (lam < 0 && af0 - af < 0)
                if !shrink
                    factor = factor^0.6
                    shrink = true
                end
                if abs(lam * (1 - factor)) * dxsize > 0.1 * delta
                    lam = factor * lam
                elseif lam > 0 && factor == 0.6
                    lam = -0.3
                else
                    subdone = true
                    rc = lam > 0 ? (factor == 0.6 ? 2 : 1) : 3
                end
            elseif lam > 0 && af - af0 > (1 - alpha) * lam * af0
                if shrink
                    factor = factor^0.6
                    shrink = false
                end
                lam = lam / factor
            else
                subdone, rc = true, 0
            end
            (!isfinite(lam) || !isfinite(dxsize)) && (subdone = true; rc = 3)
        end
        itct += 1
        x, f0 = xmin, fmin
        af00, af0 = af0, afmin
        itct >= itmax && return x, 4
        af0 < crit && return x, 0
    end
end

# ====================================================================== inversion filter
"""
    InversionFilterResult

Output of `inversion_filter` (Dynare's IVF_core): `filtered_errs` (T, n_obs) shocks (columns as `err_index`), `resids`
(T, n_obs) observation residuals at the solution, `Emat[t]` (n_endo, n_obs) response of the variables to the shocks,
`stateval` (T, n_endo) deviations from the steady state (declaration order), `regime_history`, `error_code` (Dynare's
303/304/306, 0 if fine) and `error_period`. After `inversion_filter_loglik`: `LIK` (minus the log likelihood) and `lik`.
"""
mutable struct InversionFilterResult
    filtered_errs::Matrix{Float64}
    resids::Matrix{Float64}
    Emat::Vector{Matrix{Float64}}
    stateval::Matrix{Float64}
    regime_history::Vector{OccRegime}
    error_code::Int
    error_period::Int
    penalty::Float64
    LIK::Float64
    lik::Vector{Float64}
    occbin::Union{Nothing,Occbin}
    failure::Any                  # news solver: `ObcFailure` (why period `error_period` failed with code 304), else `nothing`
end
InversionFilterResult(f, r, E, s, rh, code, t, pen, LIK, lik, ob) = InversionFilterResult(f, r, E, s, rh, code, t, pen, LIK, lik, ob, nothing)

"Hooks of the news solvers (src/obc_filter.jl); none for OccBin's own solver."
begin_period!(::Any, t) = nothing
_ivf_lean(::Any) = nothing                       # src/obc_ivf.jl
_first_regime(res) = res.regime_history[1]
failure_info(::Any) = nothing

"One period with occbin_fast.jl's solver: `(code, solution)`, or nothing where `simulate` has to do it."
function _occ_step_fast(f::_OccFast, shock::Vector{Float64}, y0::Vector{Float64}, sim::Dict{Symbol,Any})
    try
        return _fast_solve(f, shock, y0, 1, sim[:periods]::Int, sim[:check_ahead_periods]::Int, sim[:maxit]::Int, nothing,
                           sim[:max_check_ahead_periods]::Float64, sim[:periodic_solution]::Bool)
    catch e
        e isa _FastGiveUp || rethrow()
        return nothing
    end
end

"One evaluation of the inversion filter's residuals with occbin_fast.jl's solver (nothing: `simulate` has to do it)."
function _ivf_match_fast(f::_OccFast, err::Vector{Float64}, shock::Vector{Float64}, y0::Vector{Float64}, ep, oi, cur, ys::Vector{Float64}, sim::Dict{Symbol,Any})
    fill!(shock, 0.0)
    for (i, e) in enumerate(ep); shock[e] = err[i]; end
    r = _occ_step_fast(f, shock, y0, sim)
    r === nothing && return nothing
    flag, out = r
    flag != 0 && return (fill(100.0, length(oi)), fill(NaN, length(oi), length(ep)), nothing, nothing, nothing)
    x = _fast_first(f, out, shock)
    R = _fast_rule(f, out.node[1])
    c = f.ns .+ ep
    ((x[oi] .+ ys[oi]) .- cur, R[oi, c], x, R[:, c], out)
end

"""
    inversion_filter(ob, data, obs_idx, err_index, options; rng) -> InversionFilterResult

IVF_core.m: shocks that reproduce `data` (T x n_obs, levels, NaN = missing) period by period through the piecewise-linear
solution. `obs_idx`: declaration indices of the observed variables; `err_index`: exogenous indices of the shocks mapped to
them (Dynare's `IVF_shock_observable_mapping`). Each period is solved with `csolve` (`solver.maxit` iterations, tolerance
`solver.solve_tolf` on sum(|residual|)) from zero shocks, as Dynare's `dynare_solve` with `solve_algo = 3`.
"""
function inversion_filter(ob::Occbin, data::AbstractMatrix, obs_idx::AbstractVector{<:Integer}, err_index::AbstractVector{<:Integer},
                          o::Dict{String,Any}=copy(OCCBIN_FILTER_DEFAULTS); rng=Random.default_rng(), solver=nothing, init=nothing)
    T, nobs = size(data)
    n = ob.n
    sim = _occ_sim(o, "likelihood")
    _set_max_rule_size!(ob, sim[:max_rule_size])
    tolf, maxit_solve = Float64(o["solver.solve_tolf"]), Int(o["solver.maxit"])
    resids = zeros(T, nobs)
    stateval = zeros(T, n)
    Emat = [zeros(n, nobs) for _ in 1:T]
    errs = zeros(T, nobs)
    regimes = OccRegime[]
    init = init === nothing ? zeros(n) : Vector{Float64}(init)            # the state of period 0 (deviations, declaration order)
    fast = solver !== nothing || !_OCC_FAST[] || octave_exact() || !_fast_sim_ok(sim) ? nothing : _occ_fast(ob)
    lean = _ivf_lean(solver)
    shock = zeros(ob.n_exo)
    out(code, t, pen) = InversionFilterResult(errs, resids, Emat, stateval, regimes, code, t, pen, Inf, Float64[], ob,
                                              code == 304 ? failure_info(solver) : nothing)
    for t in 1:T
        begin_period!(solver, t)
        inan = .!isnan.(view(data, t, :))
        cur = data[t, inan]
        oi, ep = obs_idx[inan], err_index[inan]
        y0 = copy(init)
        cache = Dict{Vector{Float64},Any}()
        function match(err)
            key = Vector{Float64}(err)
            haskey(cache, key) && return cache[key]
            if fast !== nothing
                r = _ivf_match_fast(fast, key, shock, y0, ep, oi, cur, ob.ys, sim)
                r === nothing || return cache[key] = r
            end
            if lean !== nothing
                r = _ivf_match_lean(lean, key, y0, ep, oi, cur, ob.ys)
                r === nothing || return cache[key] = r
            end
            flag, res = solver === nothing ? _occ_solve(ob, reshape(key, 1, :), y0, sim; exo_pos=ep) :
                        filter_solve(solver, reshape(key, 1, :), y0, ep)       # src/obc_filter.jl: obc_method = news
            r = if flag != 0
                (fill(100.0, length(oi)), fill(NaN, length(oi), length(ep)), nothing, nothing, nothing)
            else
                _, Rr, _ = res.ss[1]
                (res.piecewise[1, oi] .- cur, Rr[oi, ep], res.piecewise[1, :] .- ob.ys, Rr[:, ep], res)
            end
            cache[key] = r
            r
        end
        x0 = zeros(count(inan))
        f0 = match(x0)[1]
        x, rc = if all(isfinite, f0) && maximum(abs, f0; init=0.0) < tolf
            x0, 0                                     # dynare_solve: the initial guess solves the problem
        else
            csolve(e -> match(e)[1], x0, e -> match(e)[1:2], tolf, maxit_solve; rng=rng)
        end
        rc != 0 && return out(304, t, 1000.0)
        errs[t, inan] = x
        r_, _, state, E, res = match(x)
        res === nothing && return out(304, t, 1000.0)
        resids[t, inan] = r_
        stateval[t, :] = state
        Emat[t][:, inan] = E
        init = state
        push!(regimes, _first_regime(res))
        maximum(abs, x; init=0.0) > 1e8 && return out(306, t, maximum(abs, x) / 1000)
        maximum(abs, view(resids, t, :); init=0.0) > 1e-3 && return out(303, t, maximum(abs, view(resids, t, :)) * 100)
    end
    out(0, 0, 0.0)
end

"""
    inversion_filter_loglik!(ivf, data, obs_idx, Sigma_e, err_index; presample=0) -> (code, penalty)

IVF_posterior.m: sets `ivf.LIK` (minus the log likelihood after `presample`) and `ivf.lik` (per-period contributions);
returns Dynare's code (0, or 301 Inf, 302 NaN, 303 residuals above 1e-3) and its penalty.
"""
function inversion_filter_loglik!(ivf::InversionFilterResult, data::AbstractMatrix, obs_idx, Sigma_e::AbstractMatrix, err_index;
                                  presample::Integer=0, Qvec=nothing)
    COV = Sigma_e[err_index, err_index]
    e = ivf.filtered_errs
    T = size(e, 1)
    likei = fill(NaN, T)
    logdet_(A) = (d = det(A); d > 0 ? log(d) : d == 0 ? -Inf : NaN)
    if Qvec === nothing && !any(isnan, data)
        ldc = logdet_(COV)
        F = octave_exact() || !(all(isfinite, COV)) ? nothing : lu(COV; check=false)
        for t in 1:T
            G = ivf.Emat[t][obs_idx, :]
            likei[t] = ldc + 2 * log(abs(det(G))) + dot(e[t, :], F !== nothing && issuccess(F) ? F \ e[t, :] : COV \ e[t, :])
        end
        likei .+= length(obs_idx) * LOG2PI
    else
        for t in 1:T
            inan = .!isnan.(view(data, t, :))
            Qvec === nothing || (COV = Qvec[err_index, err_index, t])       # heteroskedastic_filter; the shocks themselves do not depend on the variances
            C = COV[inan, inan]
            G = ivf.Emat[t][obs_idx[inan], findall(inan)]
            likei[t] = logdet_(C) + 2 * log(abs(det(G))) + dot(e[t, inan], C \ e[t, inan]) + count(inan) * LOG2PI
        end
    end
    like = 0.5 * sum(likei[presample+1:end])
    ivf.LIK, ivf.lik = like, 0.5 .* likei
    isinf(like) && return 301, 1000.0
    isnan(like) && return 302, 1000.0
    maximum(abs, ivf.resids; init=0.0) > 1e-3 && return 303, sum(abs2, ivf.resids)
    0, 0.0
end

# ====================================================================== piecewise Kalman filter
"A decision rule on the filter's states: T (all columns, and those of the predetermined variables, padded for tiles.jl), R, C, R Q and R Q R'."
struct _FRule
    T::Matrix{Float64}
    Ts::Matrix{Float64}
    R::Matrix{Float64}
    C::Vector{Float64}
    RQ::Matrix{Float64}
    QQ::Matrix{Float64}
end
"Work arrays of an update (`_update_fast!`: To, Xo, Pss, F, v, u, eta, ts, alpha1, init) and of its completion (`_finish_update!`: a1, a2, Pq, P1, X, W, Y, Pt)."
struct _PKFWork
    To::Matrix{Float64}; Xo::Matrix{Float64}; Pss::Matrix{Float64}; F::Matrix{Float64}
    v::Vector{Float64}; u::Vector{Float64}; eta::Vector{Float64}; ts::Vector{Float64}; alpha1::Vector{Float64}; init::Vector{Float64}
    a1::Vector{Float64}; a2::Vector{Float64}; Pq::Matrix{Float64}; P1::Matrix{Float64}; X::Matrix{Float64}; W::Matrix{Float64}; Y::Matrix{Float64}; Pt::Matrix{Float64}
end
_PKFWork(mm, q, p, nx, n) = _PKFWork(zeros(q, p), zeros(q, p), zeros(q, q), zeros(p, p), zeros(p), zeros(p), zeros(nx), zeros(q), zeros(q), zeros(n),
                                     zeros(mm), zeros(mm), _padded(q, q), _padded(mm, mm), _padded(mm, q), _padded(mm, p), _padded(mm, q), _padded(mm, mm))

"What the PKF needs besides the filter quantities: solver, state space (`r`: declaration indices of the filter states in
Dynare's decision-rule order), selection matrix `Z`, covariances and options; `prefix` selects `likelihood.*` or `smoother.*`."
mutable struct _PKFContext
    ob::Occbin
    r::Vector{Int}
    Z::Matrix{Float64}
    H::Matrix{Float64}
    Q::Matrix{Float64}
    o::Dict{String,Any}
    k::Int
    base::OccRegime
    sim::Dict{Symbol,Any}
    T0::Matrix{Float64}
    R0::Matrix{Float64}
    mm::Int
    nexo::Int
    n::Int
    kalman_tol::Float64
    rescale::Bool
    fast::Union{Nothing,_OccFast}                # default mode: the solver of occbin_fast.jl and the update `_algo_fast`
    frules::Vector{Vector{Union{Nothing,_FRule}}}        # covariance matrix in `Qs`, node + 1: the rules on the filter's states
    generation::Int                              # of `fast`'s tree when `frules` was filled
    sr::Vector{Int}                              # the filter states with a non-zero column in some rule, and
    sj::Vector{Int}                              # their places in `fast.sc`
    obs::Vector{Int}                             # the filter state that each observation reads (Z has one 1 a row)
    work::_PKFWork
    Qs::Vector{Matrix{Float64}}                  # heteroskedastic_filter: the different covariance matrices of the shocks (the first: `Q`),
    qi::Vector{Int}                              # which of them holds in each period (empty: `Q` in all of them), and
    q2::Int; q3::Int                             # those of the period of the update and of the next one (`_set_period!`)
    nk::Int                                      # smoother: forecast steps of each update (options_.nk)
    last_update::Bool                            # filter.periodic_solution_state = 'last_update'
end
function _PKFContext(ob::Occbin, r, Z, H, Q, o::Dict{String,Any}; prefix="likelihood", kalman_tol=1e-10, rescale=false)
    r = Vector{Int}(r)
    sim = _occ_sim(o, prefix)
    _set_max_rule_size!(ob, sim[:max_rule_size])
    fast = !_OCC_FAST[] || octave_exact() || !_fast_sim_ok(sim) ? nothing : _occ_fast(ob)
    pos = Dict(v => i for (i, v) in enumerate(r))
    sj = fast === nothing ? Int[] : [j for (j, v) in enumerate(fast.sc) if haskey(pos, v)]
    sr = fast === nothing ? Int[] : [pos[fast.sc[j]] for j in sj]
    _PKFContext(ob, r, Matrix{Float64}(Z), Matrix{Float64}(H), Matrix{Float64}(Q), o, ob.k, base_regime(ob.k), sim,
                ob.P[r, r], ob.Q[r, :], length(r), ob.n_exo, ob.n, Float64(kalman_tol), rescale, fast, [Union{Nothing,_FRule}[]], fast === nothing ? 0 : fast.generation, sr, sj,
                [something(findfirst(!iszero, view(Z, i, :)), 0) for i in 1:size(Z, 1)],
                _PKFWork(length(r), length(sr), size(Z, 1), ob.n_exo, ob.n), [Matrix{Float64}(Q)], Int[], 1, 1, 1,
                o["filter.periodic_solution_state"] == "last_update")
end
"heteroskedastic_filter: the covariance matrices of the shocks by period (n_exo x n_exo x T + 1, get_Qvec_heteroskedastic_filter.m)."
function _set_Qvec!(ctx::_PKFContext, Qv::AbstractArray{<:Real,3})
    empty!(ctx.qi)
    for t in axes(Qv, 3)
        Qt = Matrix{Float64}(Qv[:, :, t])
        k = findfirst(==(Qt), ctx.Qs)
        k === nothing && (push!(ctx.Qs, Qt); push!(ctx.frules, Union{Nothing,_FRule}[]); k = length(ctx.Qs))
        push!(ctx.qi, k)
    end
    ctx
end
_set_Qvec!(ctx::_PKFContext, ::Nothing) = ctx
"The covariance matrix of the shocks of period `t`."
_Qt(ctx::_PKFContext, t::Integer) = isempty(ctx.qi) ? ctx.Q : ctx.Qs[ctx.qi[t]]
"That of the first period, as `heteroskedastic_first_period` takes it."
_Q1(ctx::_PKFContext) = reshape(_Qt(ctx, 1), ctx.nexo, ctx.nexo, 1)
"The update of period `t` comes next."
_set_period!(ctx::_PKFContext, t::Integer) = (isempty(ctx.qi) || (ctx.q2 = ctx.qi[t]; ctx.q3 = ctx.qi[t+1]); nothing)
"The rule of a node of `ctx.fast` on the filter's states, with the products of the covariance matrix `q` of `ctx.Qs`."
function _frule(ctx::_PKFContext, node::Int, q::Int=ctx.q2)
    f = ctx.fast::_OccFast
    ctx.generation == f.generation || (foreach(empty!, ctx.frules); ctx.generation = f.generation)
    A = ctx.frules[q]
    while length(A) <= node; push!(A, nothing); end
    x = A[node+1]
    x === nothing || return x
    G, r, mm = _fast_rule(f, node), ctx.r, ctx.mm
    Ts = G[r, ctx.sj]
    T = zeros(mm, mm); T[:, ctx.sr] = Ts
    R = G[r, f.ns+1:f.ns+f.nx]
    RQ = R * ctx.Qs[q]
    QQ = RQ * R'
    A[node+1] = _FRule(T, _padded(Ts), R, G[r, end], RQ, (QQ .+ QQ') ./ 2)
end
_rule(ctx::_PKFContext, trc) = (trc[1][ctx.r, ctx.r], trc[2][ctx.r, :], trc[3][ctx.r])

_rank_deficient(F) = !isempty(F) && rank(F) < size(F, 1)
"Octave's `inv`: a matrix of Inf (and a warning) where a pivot is zero."
_inv_or_inf(A) = (L = lu(A; check=false); issuccess(L) ? inv(L) : fill(Inf, size(A)))
_logdet_(A) = (d = det(A); d > 0 ? log(d) : d == 0 ? -Inf : NaN)

"The two-period problem of one PKF update (t-1 filtered, t new): kalman_update_algo_1 (multivariate) or _3 (univariate)."
mutable struct _Step
    ctx::_PKFContext
    a_prev::Vector{Float64}
    a1_1::Vector{Float64}
    P_prev::Matrix{Float64}
    P1_1::Matrix{Float64}
    di1::Vector{Int}
    di2::Vector{Int}
    y2::Vector{Float64}
    TT2::Matrix{Float64}
    RR2::Matrix{Float64}
    CC2::Vector{Float64}
    v1::Vector{Float64}
    Fi1::Vector{Float64}
    Ki1::Matrix{Float64}
    univariate::Bool
    pre_error::Int
    iF1::Matrix{Float64}
    L1::Matrix{Float64}
    P1_t::Matrix{Float64}            # the prediction covariance of period t (P1(:,:,2) of kalman_update_engine.m), for findmin's weights
    a_upd::Vector{Float64}           # the updated state of period t-1: `a_prev` unless the regime search of that period was periodic (see `_algo_fast`)
end
function _Step(ctx, a_prev, a1_1, P_prev, P1_1, di1, di2, y2, TT2, RR2, CC2, v1, Fi1, Ki1, univariate::Bool)
    s = _Step(ctx, a_prev, a1_1, P_prev, P1_1, di1, di2, y2, TT2, RR2, CC2, v1, Fi1, Ki1,       # (no copies: only `a_upd` is written to)
              univariate, 0, zeros(0, 0), zeros(0, 0), zeros(0, 0), Vector{Float64}(a_prev))
    univariate || ctx.fast !== nothing || _step_previous!(s)
    s
end
"The update of the previous period's prediction (multivariate form); its errors go to `pre_error`."
function _step_previous!(s::_Step)
    ctx = s.ctx
    begin
        Z, H, mm = ctx.Z, ctx.H, ctx.mm
        ZZ1 = Z[s.di1, :]
        F = ZZ1 * s.P1_1 * ZZ1' + H[s.di1, s.di1]
        if any(isnan, F)
            s.pre_error = 325
        elseif _rank_deficient(F)
            s.pre_error = 326
        elseif !isempty(s.di1)
            sig = sqrt.(diag(F))
            ss = sig * sig'
            s.iF1 = inv(F ./ ss) ./ ss
            s.L1 = Matrix{Float64}(I, mm, mm) - s.P1_1 * ZZ1' * s.iF1 * ZZ1
        else
            s.iF1, s.L1 = zeros(0, 0), Matrix{Float64}(I, mm, mm)
        end
    end
    s
end

_update(s::_Step, T2, R2, C2) = s.univariate ? _update_uni(s, T2, R2, C2) : _update_multi(s, T2, R2, C2)

"occbin_kalman_update0 of kalman_update_algo_1.m."
function _update_multi(s::_Step, T2, R2, C2)
    ctx = s.ctx
    Z, H, Q, mm = ctx.Z, ctx.H, ctx.Qs[ctx.q2], ctx.mm
    IFl = Bool(ctx.o["likelihood.IF_likelihood"])
    di2 = s.di2
    QQ = R2 * Q * R2'
    a1_2 = T2 * s.a_prev + C2
    a_2 = copy(a1_2)
    P1_2 = T2 * s.P_prev * T2' + QQ
    P_2 = copy(P1_2)
    v2 = zeros(size(Z, 1))
    iF2 = zeros(0, 0)
    lik = 0.0
    if !isempty(di2)
        ZZ = Z[di2, :]
        v2[di2] = s.y2[di2] - ZZ * a_2
        F = ZZ * P_2 * ZZ' + H[di2, di2]
        any(isnan, F) && return (error_flag=325, lik=Inf)
        _rank_deficient(F) && return (error_flag=326, lik=Inf)
        if ctx.rescale
            sig = sqrt.(diag(F))
            ss = sig * sig'
            log_dF = _logdet_(F ./ ss) + 2 * sum(log.(sig))
            iF2 = inv(F ./ ss) ./ ss
        else
            log_dF = _logdet_(F)
            iF2 = inv(F)
        end
        lik = IFl ? Inf : log_dF + dot(v2[di2], iF2 * v2[di2]) + length(di2) * LOG2PI
        PZI = P_2 * ZZ' * iF2
        a_2 = a_2 + PZI * v2[di2]
        P_2 = P_2 - PZI * ZZ * P_2
    end
    r2 = isempty(di2) ? zeros(mm) : Z[di2, :]' * (iF2 * v2[di2])
    alpha2 = a1_2 + P1_2 * r2
    eta2 = Q * R2' * r2
    if IFl && !isempty(di2)
        ZZ = Z[di2, :]
        ish = vec(any(ZZ * R2 .!= 0; dims=1)) .& (eta2 .!= 0)
        G = ZZ * R2[:, ish]
        lik = if size(G, 1) == size(G, 2)
            Qs = Q[ish, ish]
            _logdet_(Qs) + 2 * log(abs(det(G))) + dot(eta2[ish], Qs \ eta2[ish]) + length(di2) * LOG2PI
        else
            Inf
        end
    end
    r1 = s.L1' * (T2' * r2)
    isempty(s.di1) || (r1 = r1 + Z[s.di1, :]' * (s.iF1 * s.v1[s.di1]))
    alpha1 = s.a1_1 + s.P1_1 * r1
    (error_flag=0, a=hcat(s.a_prev, a_2), a1=hcat(s.a1_1, a1_2), P_upd=P_2, P1_2=P1_2, v2=v2, Fi2=nothing, Ki2=nothing,
     alphahat=hcat(alpha1, alpha2), etahat2=eta2, lik=lik)
end

"occbin_kalman_update of kalman_update_algo_3.m (observations processed one by one)."
function _update_uni(s::_Step, T2, R2, C2)
    ctx = s.ctx
    Z, H, Q, mm = ctx.Z, ctx.H, ctx.Qs[ctx.q2], ctx.mm
    tol = ctx.kalman_tol
    Hd = diag(H)
    di2 = s.di2
    pp = size(Z, 1)
    QQ = R2 * Q * R2'
    a1_2 = T2 * s.a_prev + C2
    a_2 = copy(a1_2)
    P1_2 = T2 * s.P_prev * T2' + QQ
    P_2 = copy(P1_2)
    v2, Fi2, Ki2 = zeros(pp), zeros(pp), zeros(mm, pp)
    lik = 0.0
    vv, F, sig = Float64[], zeros(0, 0), Float64[]
    if !isempty(di2)
        vv = s.y2[di2] - Z[di2, :] * a_2
        F = Z[di2, :] * P_2 * Z[di2, :]' + Diagonal(Hd[di2])
        sig = sqrt.(diag(F))
    end
    for i in di2
        Zi = Z[i, :]
        v2[i] = s.y2[i] - dot(Zi, a_2)
        Fi2[i] = dot(Zi, P_2 * Zi) + Hd[i]
        Ki2[:, i] = P_2 * Zi
        if Fi2[i] > tol
            a_2 = a_2 + Ki2[:, i] * v2[i] / Fi2[i]
            P_2 = P_2 - Ki2[:, i] * Ki2[:, i]' / Fi2[i]
        end
    end
    if !isempty(di2)
        ss = sig * sig'
        log_dF = _logdet_(F ./ ss) + 2 * sum(log.(sig))
        iF = _inv_or_inf(F ./ ss) ./ ss
        lik = log_dF + dot(vv, iF * vv) + length(di2) * LOG2PI
    end
    ri = zeros(mm)
    for i in reverse(di2)
        if Fi2[i] > tol
            Zi = Z[i, :]
            ri = Zi * v2[i] / Fi2[i] + ri - Zi * dot(Ki2[:, i], ri) / Fi2[i]
        end
    end
    alpha2 = a1_2 + P1_2 * ri
    eta2 = Q * R2' * ri
    ri = T2' * ri
    for i in reverse(s.di1)
        if s.Fi1[i] > tol
            Zi = Z[i, :]
            ri = Zi * s.v1[i] / s.Fi1[i] + ri - Zi * dot(s.Ki1[:, i], ri) / s.Fi1[i]
        end
    end
    alpha1 = s.a1_1 + s.P1_1 * ri
    (error_flag=0, a=hcat(s.a_prev, a_2), a1=hcat(s.a1_1, a1_2), P_upd=P_2, P1_2=P1_2, v2=v2, Fi2=Fi2, Ki2=Ki2,
     alphahat=hcat(alpha1, alpha2), etahat2=eta2, lik=lik)
end

"Output of kalman_update_algo_1/3 and kalman_update_engine for one period."
Base.@kwdef mutable struct _PKFUpdate
    error_flag::Int = 0
    lik::Float64 = Inf
    regimes::Vector{OccRegime} = OccRegime[]       # periods t, t+1, t+2
    a::Union{Nothing,Matrix{Float64}} = nothing      # (mm, 1 + nk): updated state at t, predicted states at t+1, ... (piecewise)
    a1::Union{Nothing,Matrix{Float64}} = nothing     # (mm, 2): a1[:, 2] = prediction for t under the final regime
    P::Union{Nothing,Tuple{Matrix{Float64},Matrix{Float64}}} = nothing
    P1_2::Union{Nothing,Matrix{Float64}} = nothing
    v2::Union{Nothing,Vector{Float64}} = nothing
    Fi2::Union{Nothing,Vector{Float64}} = nothing
    Ki2::Union{Nothing,Matrix{Float64}} = nothing
    T::Union{Nothing,Tuple{Matrix{Float64},Matrix{Float64}}} = nothing            # (T_t, T_t+1), filter state space
    R::Union{Nothing,Tuple{Matrix{Float64},Matrix{Float64}}} = nothing
    C::Union{Nothing,Tuple{Vector{Float64},Vector{Float64}}} = nothing
    etahat::Union{Nothing,Vector{Float64}} = nothing
    alphahat::Union{Nothing,Matrix{Float64}} = nothing
    Pk::Union{Nothing,Vector{Matrix{Float64}}} = nothing     # smoother with nk > 1: the covariances of the predictions 1 to nk periods ahead, and
    Pk_dynare::Union{Nothing,Vector{Matrix{Float64}}} = nothing      # Dynare's where they differ (`occbin-k-step-variance-regimes`)
    cycled::Bool = false                           # the regime search cycled (and filter.periodic_solution went on)
end

"kalman_update_algo_1.m / kalman_update_algo_3.m. `regimes0`: nothing (start from the linear model) or regimes (period t first).
`below`: the likelihood that a candidate has to beat; one that does not may come back without states and covariances (the caller drops it)."
function _algo(ctx::_PKFContext, step::_Step; regimes0=nothing, guess_regime::Bool=false, below::Float64=NaN)
    o, base = ctx.o, ctx.base
    uni = step.univariate
    if ctx.fast !== nothing && !uni && !Bool(o["likelihood.IF_likelihood"])
        try
            return _algo_fast(ctx, step, regimes0, guess_regime, below)
        catch e
            e isa _FastGiveUp || rethrow()
        end
    end
    ctx.fast !== nothing && !uni && isempty(step.L1) && _step_previous!(step)
    fail(code) = _PKFUpdate(error_flag=code, lik=Inf, regimes=[base, base, base])
    step.pre_error != 0 && return fail(step.pre_error)
    if regimes0 !== nothing
        regimes0 = OccRegime[_copy_regime(r) for r in regimes0]
        if guess_regime
            guessed = try
                _regime_rule(ctx.ob, regimes0[1], ctx.sim)
            catch e
                e isa OccbinExplosionError || rethrow()
                return fail(314)
            end
            T2, R2, C2 = _rule(ctx, guessed)
            r1 = _shift_regime(regimes0[1])
            regimes0 = [regimes0[1], r1, _shift_regime(r1)]
        else
            T2, R2, C2 = step.TT2, step.RR2, step.CC2
        end
    else
        T2, R2, C2 = ctx.T0, ctx.R0, zeros(ctx.mm)
        regimes0 = [base, base, base]
    end
    up = _update(step, T2, R2, C2)
    up.error_flag != 0 && return fail(up.error_flag)
    r = ctx.r
    sim = copy(ctx.sim)
    nk = uni ? ctx.nk : 1                                    # kalman_update_algo_3.m simulates max(3, 1 + nk) periods; kalman_update_algo_1.m knows no nk
    shocks = zeros(max(3, 1 + nk), ctx.nexo)
    shocks[1, :] = up.etahat2
    init_of(alpha1) = (y0 = zeros(ctx.n); y0[r] = alpha1; y0)
    init = init_of(up.alphahat[:, 1])
    if guess_regime
        flag, out = _occ_solve(ctx.ob, shocks, init, sim; init_regime=regimes0, whole_guess=false)
        flag != 0 && ((flag, out) = _occ_solve(ctx.ob, shocks, init, sim))
    else
        flag, out = _occ_solve(ctx.ob, shocks, init, sim)
        flag != 0 && ((flag, out) = _occ_solve(ctx.ob, shocks, init, sim; init_regime=regimes0, whole_guess=false))
    end
    flag != 0 && return fail(flag)
    regs = out.regime_history
    regime_hist = OccRegime[regimes0[1]]
    lik_hist = Float64[up.lik]
    niter = 1
    is_periodic = false
    maxiter = Int(o["likelihood.max_number_of_iterations"])
    any_binding = any(any(!=(0), rg) for reg in regs for (rg, _) in reg)
    if any_binding || regs[1] != regimes0[1]
        while regs[1] != regimes0[1] && !is_periodic && niter <= maxiter
            niter += 1
            T2, R2, C2 = _rule(ctx, out.ss[1])
            push!(regime_hist, regs[1])
            up = _update(step, T2, R2, C2)
            up.error_flag != 0 && return _PKFUpdate(error_flag=up.error_flag, lik=up.lik, regimes=regs)
            push!(lik_hist, up.lik)
            shocks[1, :] = up.etahat2
            init = init_of(up.alphahat[:, 1])
            sim[:periods] = max(sim[:periods], _max_start(regs))
            flag, out2 = _occ_solve(ctx.ob, shocks, init, sim; init_regime=[regs[1]], whole_guess=false)
            (flag != 0 && !uni) && ((flag, out2) = _occ_solve(ctx.ob, shocks, init, sim))     # algo_3 does not retry
            flag != 0 && return _PKFUpdate(error_flag=flag, lik=Inf, regimes=regs)
            out = out2
            regimes0 = regs
            regs = out.regime_history
            hits = [kk for kk in 1:niter-1 if regime_hist[kk] == regs[1]]
            if !isempty(hits)
                is_periodic = true
                if Bool(o["filter.periodic_solution"])
                    i0 = hits[1]
                    im = _lik_argmin(lik_hist[i0:end]) - 1
                    sim[:periods] = max(sim[:periods], _max_start(regimes0))
                    sim[:maxit] = 1
                    flag, out2 = _occ_solve(ctx.ob, shocks, init, sim; init_regime=[regime_hist[i0+im]], whole_guess=false)
                    flag != 0 && return _PKFUpdate(error_flag=flag, lik=Inf, regimes=regs)
                    out = out2
                    regs = out.regime_history
                    T2, R2, C2 = _rule(ctx, out.ss[1])
                    up = _update(step, T2, R2, C2)
                    up.error_flag != 0 && return _PKFUpdate(error_flag=up.error_flag, lik=up.lik, regimes=regs)
                else
                    return _PKFUpdate(error_flag=330, lik=Inf, regimes=regs)
                end
            end
        end
    end
    error_flag = (niter > maxiter && regs[1] != regimes0[1]) ? 331 : 0
    lik = error_flag != 0 ? Inf : up.lik
    a = Matrix((out.piecewise[1:nk+1, r] .- ctx.ob.ys[r]')')
    T1, R1, C1 = _rule(ctx, out.ss[1])
    T2n, R2n, C2n = _rule(ctx, out.ss[2])
    if is_periodic && ctx.last_update          # the filtered state of the last update, and its path under the accepted regimes
        a[:, 1] = T1 * up.alphahat[:, 1] + R1 * up.etahat2 + C1
        for j in 1:nk
            Tj, _, Cj = j == 1 ? (T2n, R2n, C2n) : _rule(ctx, out.ss[j+1])
            a[:, j+1] = Tj * a[:, j] + Cj
        end
    end
    P_t = up.P_upd
    QQn = R2n * ctx.Qs[ctx.q3] * R2n'
    P_next = T2n * P_t * T2n' + QQn
    # k steps ahead: each period's own regime, with the variances of period t + 1's shocks (as Dynare). Dynare takes R of period t + 1 for all of them
    Pk = nk > 1 ? [P_next] : nothing
    Pd = nk > 1 ? [P_next] : nothing
    differ = false
    for j in 2:nk
        Tj, Rj, _ = _rule(ctx, out.ss[j+1])
        QQj = Rj * ctx.Qs[ctx.q3] * Rj'
        push!(Pd, Tj * Pd[end] * Tj' + QQn)
        push!(Pk, Tj * Pk[end] * Tj' + QQj)
        differ = differ || maximum(abs, QQj - QQn; init=0.0) > 1e-12 * maximum(abs, QQn; init=0.0)
    end
    _PKFUpdate(error_flag=error_flag, lik=lik, regimes=regs[1:3], a=a, a1=up.a1, P=(P_t, P_next), P1_2=up.P1_2, v2=up.v2,
               Fi2=up.Fi2, Ki2=up.Ki2, T=(T1, T2n), R=(R1, R2n), C=(C1, C2n), etahat=up.etahat2, alphahat=up.alphahat, Pk=differ ? Pk : Pd, Pk_dynare=differ ? Pd : nothing,
               cycled=is_periodic)
end

"""
The two-period update for a rule (`_update_multi` in fewer products), as far as the search for the regime needs it: the innovations of the observed
variables and their Cholesky factor, the shocks `eta` and the smoothed state of period t-1 (`alpha1`, the predetermined variables only). Only the observed
rows of the prediction are formed; `_finish_update!` gives the rest for the rule that is accepted. Returns (error flag, minus twice the log density).
`work.Pss`: the block of the predetermined variables of the covariance matrix filtered at t-1.
"""
function _update_fast!(ctx::_PKFContext, s::_Step, fr::_FRule)
    w, q, sr = ctx.work, length(ctx.sr), ctx.sr
    Ts, To, Xo, P = fr.Ts, w.To, w.Xo, w.Pss
    di, p, H = s.di2, length(s.di2), ctx.H
    lik = 0.0
    @inbounds begin
        nx = ctx.nexo
        for e in 1:nx; w.eta[e] = 0.0; end
        for j in 1:q; w.ts[j] = 0.0; end
        if p > 0
            F, v, u, obs = w.F, w.v, w.u, ctx.obs
            for i in 1:p
                o = obs[di[i]]
                t = fr.C[o]
                for j in 1:q
                    To[j, i] = x = Ts[o, j]
                    t += x * s.a_prev[sr[j]]
                    Xo[j, i] = 0.0
                end
                v[i] = s.y2[di[i]] - t
                for l in 1:q
                    x = To[l, i]
                    x == 0 && continue
                    @simd for j in 1:q; Xo[j, i] += P[j, l] * x; end
                end
            end
            for j in 1:p, i in j:p
                t = fr.QQ[obs[di[i]], obs[di[j]]] + H[di[i], di[j]]
                @simd for l in 1:q; t += Xo[l, i] * To[l, j]; end
                F[i, j] = t
            end
            tr = 0.0
            for i in 1:p
                isnan(F[i, i]) && return 325, Inf
                tr = max(tr, F[i, i])
            end
            for j in 1:p                                   # Cholesky factor in the lower triangle
                d = F[j, j]
                for l in 1:j-1; d -= F[j, l]^2; end
                d > 1e-13 * tr || throw(_FastGiveUp())   # close to singular: Dynare's test of the rank
                d = sqrt(d); F[j, j] = d
                for i in j+1:p
                    t = F[i, j]
                    for l in 1:j-1; t -= F[i, l] * F[j, l]; end
                    F[i, j] = t / d
                end
            end
            for i in 1:p                                   # u = L^-1 v
                t = v[i]
                for l in 1:i-1; t -= F[i, l] * u[l]; end
                u[i] = t / F[i, i]
                lik += 2 * log(F[i, i]) + u[i]^2
            end
            isnan(lik) && return 325, Inf
            lik += p * LOG2PI
            for i in p:-1:1                                # v = F^-1 v
                t = u[i]
                for l in i+1:p; t -= F[l, i] * v[l]; end
                v[i] = t / F[i, i]
            end
            for i in 1:p
                o, t = obs[di[i]], v[i]
                for e in 1:nx; w.eta[e] += fr.RQ[o, e] * t; end
                @simd for j in 1:q; w.ts[j] += To[j, i] * t; end
            end
        end
        for i in 1:q
            t = s.a_upd[sr[i]]
            @simd for j in 1:q; t += P[j, i] * w.ts[j]; end
            w.alpha1[i] = t
        end
    end
    0, lik
end

"""
The rest of the last `_update_fast!`, for its rule `fr`: the prediction of period t from the state filtered at t-1 (`work.a1`, `P1`), the filtered state (`a2`,
which is also the smoothed one) and its covariance matrix `Pt`.
"""
function _finish_update!(ctx::_PKFContext, s::_Step, fr::_FRule)
    w, mm, q, sr = ctx.work, ctx.mm, length(ctx.sr), ctx.sr
    Ts, X, P1, Pt, a1, W, F, u = fr.Ts, w.X, w.P1, w.Pt, w.a1, w.W, w.F, w.u
    di, p, obs = s.di2, length(s.di2), ctx.obs
    @inbounds begin
        copyto!(a1, fr.C)
        for j in 1:q
            t = s.a_prev[sr[j]]
            @simd for i in 1:mm; a1[i] += Ts[i, j] * t; end
        end
        for j in 1:q, i in 1:q; w.Pq[i, j] = w.Pss[i, j]; end
        fill!(X, 0.0)
        _tmul!(X, Ts, w.Pq, mm, q, q, 1.0, false, false)
        for j in 1:mm; @simd for i in 1:mm; P1[i, j] = fr.QQ[i, j]; end; end
        _tmul!(P1, X, Ts, mm, q, mm, 1.0, true, true)
        _mirror!(P1, mm)
        copyto!(w.a2, a1)
        for i in 1:p                                       # W' = L^-1 Z P1
            c = obs[di[i]]
            @simd for j in 1:mm; W[j, i] = P1[j, c]; end
            for l in 1:i-1
                t = F[i, l]
                @simd for j in 1:mm; W[j, i] -= t * W[j, l]; end
            end
            t, x = 1 / F[i, i], u[i]
            @simd for j in 1:mm; W[j, i] *= t; end
            @simd for j in 1:mm; w.a2[j] += W[j, i] * x; end
        end
        copyto!(Pt, P1)
        p > 0 && _tmul!(Pt, W, W, mm, p, mm, -1.0, true, true)
        _mirror!(Pt, mm)
    end
    nothing
end

"""
`_algo` with the solver of occbin_fast.jl and `_update_fast!` (default mode; the same steps, tests and error codes).

Two states of a period have to be told apart. The accepted path (`a`, from which the next period is predicted) is that of the last simulation, with the shocks and the initial
state it was given; the updated state (`alphahat[:, 2]`, from which the next period smooths this one) is that of the last update. They are equal when the search ends
because the regimes agree. When it cycles, Dynare simulates once more, updates once more and stops, and they differ.
"""
function _algo_fast(ctx::_PKFContext, step::_Step, regimes0, guess_regime::Bool, below::Float64=NaN)
    hit = _search_fast!(ctx, step, regimes0, guess_regime)
    (hit.done && (isnan(below) || hit.lik < below)) || return _PKFUpdate(error_flag=hit.code, lik=hit.lik, regimes=hit.regs)
    w, sr = ctx.work, ctx.sr
    error_flag, lik, regs, out, fr, eta = hit.code, hit.lik, hit.regs, hit.out::_OccFastOut, hit.fr, hit.eta
    mm, sj, q = ctx.mm, ctx.sj, length(sr)
    f1, f2 = _frule(ctx, out.node[1]), _frule(ctx, out.node[2], ctx.q3)
    a, a1 = Matrix{Float64}(undef, mm, 2), Matrix{Float64}(undef, mm, 2)
    _finish_update!(ctx, step, fr)
    P_t, P_next, P1_2 = w.Pt[1:mm, 1:mm], Matrix{Float64}(undef, mm, mm), w.P1[1:mm, 1:mm]
    v2 = zeros(size(ctx.Z, 1))
    alphahat = Matrix{Float64}(undef, mm, 2)
    @inbounds begin
        for i in 1:mm
            x = f1.C[i]
            for j in 1:q; x += f1.Ts[i, j] * out.s0[sj[j]]; end
            for e in 1:ctx.nexo; x += f1.R[i, e] * eta[e]; end
            z = f2.C[i]
            for j in 1:q; z += f2.Ts[i, j] * out.s1[sj[j]]; end
            a[i, 1] = x; a[i, 2] = z
            a1[i, 1] = step.a1_1[i]; a1[i, 2] = w.a1[i]
            y = step.a_upd[i]
            for j in 1:q; y += step.P_prev[i, sr[j]] * w.ts[j]; end
            alphahat[i, 1] = y; alphahat[i, 2] = w.a2[i]
        end
        if hit.cycled && ctx.last_update                   # the filtered state of the last update and its prediction
            for i in 1:mm; a[i, 1] = w.a2[i]; end
            for i in 1:mm
                z = f2.C[i]
                for j in 1:q; z += f2.Ts[i, j] * w.a2[sr[j]]; end
                a[i, 2] = z
            end
        end
        for (i, d) in enumerate(step.di2); v2[d] = step.y2[d] - w.a1[ctx.obs[d]]; end
        Y = w.Y
        for j in 1:q, i in 1:q; w.Pq[i, j] = P_t[sr[i], sr[j]]; end
        fill!(Y, 0.0)
        _tmul!(Y, f2.Ts, w.Pq, mm, q, q, 1.0, false, false)
        for j in 1:mm; @simd for i in 1:mm; w.P1[i, j] = f2.QQ[i, j]; end; end
        _tmul!(w.P1, Y, f2.Ts, mm, q, mm, 1.0, true, true)
        for j in 1:mm, i in 1:j; P_next[i, j] = P_next[j, i] = w.P1[i, j]; end
    end
    _PKFUpdate(error_flag=error_flag, lik=lik, regimes=regs, a=a, a1=a1, P=(P_t, P_next), P1_2=P1_2, v2=v2, T=(f1.T, f2.T), R=(f1.R, f2.R),
               C=(f1.C, f2.C), etahat=copy(w.eta), alphahat=alphahat, cycled=hit.cycled)
end

"What `_search_fast!` found: `done = false` is a failure (`code`, Dynare's); else the regimes, the last simulation `out` with its shocks `eta`, and the rule `fr` of the last update."
struct _FastHit
    done::Bool; code::Int; lik::Float64; regs::Vector{OccRegime}; out::Union{Nothing,_OccFastOut}; fr::_FRule; eta::Vector{Float64}
    cycled::Bool                   # the search cycled, and the last update is not that of `out`'s state and shocks
end
_FastHit(done, code, lik, regs, out, fr, eta) = _FastHit(done, code, lik, regs, out, fr, eta, false)

"The search for the regimes of one period (the first part of `_algo_fast`; the particle filter needs no more than this)."
function _search_fast!(ctx::_PKFContext, step::_Step, regimes0, guess_regime::Bool)::_FastHit
    o, base, f, w, sim = ctx.o, ctx.base, ctx.fast::_OccFast, ctx.work, ctx.sim
    if regimes0 !== nothing
        regimes0 = OccRegime[_copy_regime(r) for r in regimes0]
        if guess_regime
            node = _fast_regime_node(f, regimes0[1])
            node < 0 && return _FastHit(false, 314, Inf, OccRegime[base, base, base], nothing, _frule(ctx, 0), w.eta)
            fr = _frule(ctx, node)
            r1 = _shift_regime(regimes0[1])
            regimes0 = [regimes0[1], r1, _shift_regime(r1)]
        else
            fr = _FRule(step.TT2, _padded(step.TT2[:, ctx.sr]), step.RR2, step.CC2, step.RR2 * ctx.Qs[ctx.q2], step.RR2 * ctx.Qs[ctx.q2] * step.RR2')
        end
    else
        fr = _frule(ctx, 0)
        regimes0 = [base, base, base]
    end
    @inbounds for (j, b) in enumerate(ctx.sr), (i, a) in enumerate(ctx.sr); w.Pss[i, j] = step.P_prev[a, b]; end
    code, lik = _update_fast!(ctx, step, fr)
    code != 0 && return _FastHit(false, code, Inf, OccRegime[base, base, base], nothing, fr, w.eta)
    ca, maxit0, periods = sim[:check_ahead_periods]::Int, sim[:maxit]::Int, sim[:periods]::Int
    top, pick = sim[:max_check_ahead_periods]::Float64, sim[:periodic_solution]::Bool
    sr = ctx.sr
    eta = similar(w.eta)                                     # the shocks of the last simulation
    function solve(maxit, init_regime)
        for i in eachindex(sr); w.init[ctx.r[sr[i]]] = w.alpha1[i]; end
        copyto!(eta, w.eta)
        _fast_solve(f, w.eta, w.init, 3, periods, ca, maxit, init_regime, top, pick)
    end
    flag, out = solve(maxit0, guess_regime ? regimes0 : nothing)
    flag != 0 && ((flag, out) = solve(maxit0, guess_regime ? nothing : regimes0))
    flag != 0 && return _FastHit(false, flag, Inf, OccRegime[base, base, base], nothing, fr, w.eta)
    out = out::_OccFastOut
    regs = out.regime_history
    regime_hist, lik_hist, niter, is_periodic = OccRegime[regimes0[1]], Float64[lik], 1, false
    maxiter = Int(o["likelihood.max_number_of_iterations"])
    while regs[1] != regimes0[1] && !is_periodic && niter <= maxiter
        niter += 1
        push!(regime_hist, regs[1])
        fr = _frule(ctx, out.node[1])
        code, lik = _update_fast!(ctx, step, fr)
        code != 0 && return _FastHit(false, code, lik, regs, nothing, fr, eta)
        push!(lik_hist, lik)
        periods = max(periods, _max_start(regs))
        flag, out2 = solve(maxit0, [regs[1]])
        flag != 0 && ((flag, out2) = solve(maxit0, nothing))
        flag != 0 && return _FastHit(false, flag, Inf, regs, nothing, fr, eta)
        out = out2::_OccFastOut
        regimes0 = regs
        regs = out.regime_history
        i0 = findfirst(==(regs[1]), view(regime_hist, 1:niter-1))
        if i0 !== nothing
            is_periodic = true
            Bool(o["filter.periodic_solution"]) || return _FastHit(false, 330, Inf, regs, nothing, fr, eta)
            im = _lik_argmin(lik_hist[i0:end]) - 1
            periods = max(periods, _max_start(regimes0))
            flag, out2 = solve(1, [regime_hist[i0+im]])
            flag != 0 && return _FastHit(false, flag, Inf, regs, nothing, fr, eta)
            out = out2::_OccFastOut
            regs = out.regime_history
            fr = _frule(ctx, out.node[1])
            code, lik = _update_fast!(ctx, step, fr)
            code != 0 && return _FastHit(false, code, lik, regs, nothing, fr, eta)
        end
    end
    error_flag = (niter > maxiter && regs[1] != regimes0[1]) ? 331 : 0
    error_flag != 0 && (lik = Inf)
    _FastHit(true, error_flag, lik, regs, out, fr, eta, is_periodic)
end

"Debugging hook: `f(t, best, alt)` at kalman_update_engine.m's comparison of the two candidate updates; nothing by default."
const _PKF_TRACE = Ref{Any}(nothing)

"""
Whether a candidate update with likelihood `x` (minus twice the log) beats one with `y`. Where the data of a period do not depend on how long the bound will bind (only the
policy rate is observed, and it is at the bound), regimes of different lengths have the same likelihood, and Dynare's `x < y` lets the 15th digit choose between them: the state
is another one, and so is the likelihood of later periods (2 log points in a user's model). Equal up to rounding is a tie here, and the first candidate stays, as
with exact arithmetic. Octave mode: Dynare's comparison.
"""
_lik_beats(x::Float64, y::Float64) = octave_exact() || !isfinite(y) ? x < y : x < y - LIK_TIE * max(1.0, abs(y))
const LIK_TIE = 1e-9
"The place of the smallest likelihood, the first of those that tie."
_lik_argmin(v) = (m = argmin(v); octave_exact() || !isfinite(v[m]) ? m : findfirst(x -> !_lik_beats(v[m], x), v)::Int)

"kalman_update_engine.m: `regimes_pair` are the regimes predicted for t and t+1 by the previous period."
function _engine(ctx::_PKFContext, t::Int, step::_Step, regimes_pair)
    o, base = ctx.o, ctx.base
    brute = Bool(o["likelihood.brute_force_regime_guess"])
    brute_extra = Bool(o["likelihood.brute_force_extra_regime_guess"])
    loss_fn = Bool(o["likelihood.loss_function_regime_guess"])
    guess = Bool(o["filter.guess_regime"])                   # options_.occbin.filter.guess_regime: for the first two attempts (Dynare sets it itself for the others)
    best = _algo(ctx, step; guess_regime=guess)
    likvec, regvec = Float64[], OccRegime[]
    if best.error_flag == 0
        likvec, regvec = [best.lik], [best.regimes[1]]
    else
        best.lik = Inf
    end
    info0 = best.error_flag
    info1 = 0
    is_base_pair = regimes_pair[1] == base && regimes_pair[2] == base
    if best.error_flag != 0
        is_base_pair || (best = _algo(ctx, step; regimes0=[regimes_pair[1], regimes_pair[2]], guess_regime=guess))
        if best.error_flag == 0
            likvec, regvec = [best.lik], [best.regimes[1]]
        else
            best.lik = Inf
        end
        info1 = best.error_flag
    else
        if !is_base_pair
            alt = _algo(ctx, step; regimes0=[regimes_pair[1], regimes_pair[2]], guess_regime=guess, below=best.lik)
            info1 = alt.error_flag
            if alt.error_flag == 0 && alt.regimes != best.regimes
                push!(likvec, alt.lik); push!(regvec, alt.regimes[1])
            end
            _PKF_TRACE[] === nothing || _PKF_TRACE[](t, best, alt)
            (alt.error_flag == 0 && _lik_beats(alt.lik, best.lik)) && (best = alt)
        else
            if t > Int(o["likelihood.number_of_initial_periods_with_extra_regime_guess"])
                info1 = 0
            else
                info1 = 1
                brute, loss_fn = true, true
            end
        end
    end
    t < Int(o["likelihood.first_period_binding_regime_allowed"]) && return best
    diffstart, which = 0, 1
    if best.error_flag == 0 && length(regvec) == 1
        diffs = let reg = best.regimes[1]          # (a captured `best` would be boxed)
            [reg[j][2][end] - regimes_pair[1][j][2][end] for j in 1:ctx.k]
        end
        which = argmax(diffs)
        diffstart = diffs[which]
    end
    if Bool(o["filter.use_relaxation"]) && diffstart > o["filter.use_relaxation_tol_period"]
        cand = _copy_regime(best.regimes[1])
        regR = best.regimes
        while cand == regR[1]
            regR[1][which][2][end] <= 1 && break
            st = cand[which][2]
            st[end] = regR[1][which][2][end] - 1
            if st[end] == 1
                cand[which] = ([0], [st[end]])
            elseif length(st) > 1 && st[end-1] == st[end]
                st[end-1] -= 1
            end
            resR = _algo(ctx, step; regimes0=[_copy_regime(cand), base], guess_regime=true)
            regR = resR.regimes
            if !(regR[1] in regvec)
                push!(likvec, resR.lik); push!(regvec, regR[1])
            end
            (resR.error_flag == 0 && _lik_beats(resR.lik, best.lik)) && (best = resR)
        end
        brute = loss_fn = false
    end
    if (brute && (info0 != 0 && info1 != 0)) || (brute_extra && (info0 != 0 || info1 != 0))
        use, info2 = nothing, 1
        if ctx.k == 1
            for kk in 1:5
                c1 = _algo(ctx, step; regimes0=[OccRegime([([0, 1, 0], [1, 5, 5 + 4kk])]), base], guess_regime=true, below=best.lik)
                info2 = c1.error_flag
                if info2 == 0
                    use = c1
                    (best.error_flag == 0 && c1.regimes == best.regimes) || break
                end
                c2 = _algo(ctx, step; regimes0=[OccRegime([([1, 0], [1, 1 + 4kk])]), base], guess_regime=true, below=best.lik)
                info2 = c2.error_flag
                info2 == 0 && (use = c2)
                if use !== nothing
                    info2 = 0
                    break
                end
            end
        else
            use, info2 = _brute_force_two(ctx, step, best)
        end
        if info2 == 0 && use !== nothing
            info0 = info1 = 0
            if !(use.regimes[1] in regvec)
                push!(regvec, use.regimes[1]); push!(likvec, use.lik)
            end
            _lik_beats(use.lik, best.lik) && (best = use)
        end
    end
    if loss_fn && (info0 != 0 || info1 != 0)
        res_f = _findmin(ctx, step)
        if res_f !== nothing
            c = _algo(ctx, step; regimes0=[res_f.regime_history[1], base], guess_regime=true, below=best.lik)
            if c.error_flag == 0 && !(c.regimes[1] in regvec)
                push!(regvec, c.regimes[1]); push!(likvec, c.lik)
            end
            (c.error_flag == 0 && _lik_beats(c.lik, best.lik)) && (best = c)
        end
    end
    if length(likvec) > 1
        mn = minimum(likvec)
        best.lik = -2 * log(sum(exp.(-(likvec .- mn) ./ 2))) + mn
    end
    if best.error_flag == 0
        if isnan(best.lik)
            best.error_flag = 323
        elseif any(isnan, best.a)
            best.error_flag = 324
        end
    end
    best
end

const FINDMIN_CALLS = Ref(0)      # number of occbin.findmin calls (tests)

"""
`occbin.findmin` + `occbin.cost_function`: the regime guess from the shocks that minimise the distance between the model's
first-period OccBin solution and the observables (scaled by the forecast variance of the observables), found with Octave's
`fminsearch` (src/fminsearch_octave.jl). Returns the OccBin solution at the minimum, or `nothing` if it fails.
"""
function _findmin(ctx::_PKFContext, step::_Step)
    FINDMIN_CALLS[] += 1
    di = step.di2
    Z = ctx.Z
    err_index = findall(!iszero, diag(ctx.Qs[ctx.q2]))
    obs = [findfirst(!iszero, view(Z, i, :)) for i in di]
    obs_decl = ctx.r[obs]
    current_obs = step.y2[di] .+ ctx.ob.ys[obs_decl]
    ZZ = Z[di, :]
    weights = diag(ZZ * step.P1_t * ZZ')
    init = zeros(ctx.n)
    init[ctx.r] = step.a_prev
    sim = copy(ctx.sim)
    run(x) = _occ_solve(ctx.ob, reshape(Float64.(x), 1, :), init, sim; exo_pos=err_index)
    function cost(x)
        flag, out = run(x)
        flag != 0 && return 1.0e10
        sum((out.piecewise[1, obs_decl] .- current_obs) .^ 2 ./ weights) / length(di)
    end
    y = fminsearch_octave(cost, zeros(length(err_index)))[1]
    flag, out = run(y)
    flag != 0 ? nothing : out
end

"The two-constraint brute-force regime guesses of kalman_update_engine.m."
function _brute_force_two(ctx::_PKFContext, step::_Step, best::_PKFUpdate)
    base1 = ([0], [1])
    use, info2, c = nothing, 1, nothing
    new_solution(c) = info2 == 0 && !(best.error_flag == 0 && c.regimes == best.regimes)
    for jk in 0:1
        for kk in 1:5
            for jr in 0:1
                for kind in 1:2
                    cur = kind == 1 ? ([0, 1, 0], [1, 5, 5 + 4kk]) : ([1, 0], [1, 1 + 4kk])
                    for kj in 1:(1 + (jk > 0 ? 1 : 0))
                        other = jk == 0 ? base1 : kj == 1 ? ([1, 0], [1, 1 + 4jk]) : ([0, 1, 0], [1, 5, 5 + 4jk])
                        g = jr == 0 ? OccRegime([cur, other]) : OccRegime([other, cur])
                        c = _algo(ctx, step; regimes0=[g, ctx.base], guess_regime=true)
                        info2 = c.error_flag
                        if info2 == 0
                            use = c
                            new_solution(c) && break
                        end
                    end
                    new_solution(c) && break
                end
                new_solution(c) && break
            end
            use !== nothing && return use, 0
        end
        use !== nothing && return use, 0
    end
    use, info2
end

"""
    PKFResult

Output of the piecewise Kalman filter: `LIK` (minus the log likelihood after the presample), `lik` per-period contributions,
`a0` (mm, T) updated states a_t|t, `a1` (mm, T + 1) predictions a_t|t-1, `P0`/`P1` (T vectors) their covariances, `regimes`
the regime of each period, `error_code`/`error_period` (Dynare's 320-331 OccBin codes), and the regime-dependent matrices
`TT[p]`, `RR[p]`, `CC[p]` of period p (filter state space), innovations `v`, `Fi`, `Ki` (univariate pass).
"""
Base.@kwdef mutable struct PKFResult
    LIK::Float64
    lik::Vector{Float64}
    a0::Matrix{Float64}
    a1::Matrix{Float64}
    P0::Vector{Matrix{Float64}}
    P1::Vector{Matrix{Float64}}
    regimes::Vector{OccRegime}
    error_code::Int = 0
    error_period::Int = 0
    TT::Vector{Matrix{Float64}} = Matrix{Float64}[]
    RR::Vector{Matrix{Float64}} = Matrix{Float64}[]
    CC::Vector{Vector{Float64}} = Vector{Float64}[]
    v::Matrix{Float64} = zeros(0, 0)
    Fi::Matrix{Float64} = zeros(0, 0)
    Ki::Vector{Matrix{Float64}} = Matrix{Float64}[]
    ainit::Vector{Float64} = Float64[]
    Pinit::Matrix{Float64} = zeros(0, 0)
    aK::Matrix{Float64} = zeros(0, 0)
    occbin::Union{Nothing,Occbin} = nothing
    aKk::Array{Float64,3} = zeros(0, 0, 0)          # smoother: Dynare's aK (nk, mm, T + nk), the predictions 1 to nk periods ahead,
    PKk::Union{Nothing,Array{Float64,4}} = nothing  # and their covariances PK (nk, mm, mm, T + nk), with filter_covariance
    Pnext::Matrix{Float64} = zeros(0, 0)            # the covariance of the prediction for period T + 1
    particles::Any = nothing        # Dynare's particle filter: `OccbinParticles` (src/occbin_ppf.jl)
    rejected_at::Int = 0            # likelihood_base_value: the period after which the upper bound fell below the base value (0: not stopped)
    periodic_periods::Vector{Int} = _NO_PERIODS     # the periods (from 1) whose accepted regime search cycled; not in Dynare's oo_
end

_all_index(Y) = [findall(!isnan, view(Y, :, t)) for t in 1:size(Y, 2)]

"""
Forward pass of the piecewise Kalman filter: missing_observations_kalman_filter.m with `occbin_.status` (multivariate,
likelihood) or the forward loop of missing_DiffuseKalmanSmootherH3_Z.m with OccBin (univariate, smoother).
`Y` (pp x T) observations minus their steady state (and trends); `a`, `P` the initial prediction and covariance; `start`: mean and covariance of the state of period 0, from
which an update of OccBin in period 1 starts, where they are not `a` and `P` (likelihood only; the smoother's pass always takes `a`, `P` for them).
"""
function _pkf_forward(ctx::_PKFContext, Y::AbstractMatrix, a::AbstractVector, P::AbstractMatrix; data_index=nothing, presample::Int=0,
                      univariate::Bool=false, regimes_init=nothing, first_period_occbin_update=nothing, check_inf::Bool=true,
                      base_value=nothing, lik_init::Integer=1, Harvey_scale_factor::Real=10.0, riccati_tol::Real=1e-6, no_more_missing::Integer=1,
                      want_PK::Bool=false, diffuse=nothing, after_update=nothing, replicate::Bool=_model_replicate_bugs(ctx.ob.model),
                      start=nothing)
    o = ctx.o
    Z, H = ctx.Z, ctx.H
    pp, last = size(Y)
    mm = ctx.mm
    tol = ctx.kalman_tol
    data_index === nothing && (data_index = _all_index(Y))
    fpou = first_period_occbin_update === nothing ? Int(o["likelihood.first_period_occbin_update"]) : first_period_occbin_update
    use_updated = univariate ? true : Bool(o["likelihood.use_updated_regime"])
    fbra = Int(o["likelihood.first_period_binding_regime_allowed"])
    TT = fill(copy(ctx.T0), last + 2)                     # one matrix for all periods: a period's entry is replaced, not written to
    RR = fill(copy(ctx.R0), last + 2)
    CC = fill(zeros(mm), last + 2)
    base = ctx.base
    regimes_ = OccRegime[base for _ in 1:last+3]
    if regimes_init !== nothing
        length(regimes_init) > fpou || throw(EstimationError("the initial regime history has $(length(regimes_init)) periods; the search starts in period $fpou and " *
                                                             "reads the regimes of that period and the next (Dynare 7.2 stops)"))
        for (i, r) in enumerate(regimes_init)
            i <= length(regimes_) && (regimes_[i] = r)
        end
    end
    a0 = zeros(mm, last)
    a1 = zeros(mm, last + 1)
    aK = zeros(mm, last + 1)          # Dynare's aK(1,:,:): piecewise one-step-ahead predictions
    P0 = fill(zeros(mm, mm), last)
    P1 = fill(zeros(mm, mm), last)
    vv = zeros(pp, last)
    Fi = zeros(pp, last)
    Ki = univariate ? [zeros(mm, pp) for _ in 1:last] : fill(zeros(mm, pp), last)
    lik = zeros(last)
    P = Matrix{Float64}(tril(P) + tril(P, -1)')
    a = Vector{Float64}(a)
    fail(code, t) = PKFResult(LIK=Inf, lik=lik, a0=a0, a1=a1, P0=P0, P1=P1, regimes=regimes_[1:last], error_code=code,
                              error_period=t, TT=TT, RR=RR, CC=CC, v=vv, Fi=Fi, Ki=Ki)
    ainit, Pinit = zeros(mm), zeros(mm, mm)
    nk = ctx.nk
    aKk = univariate ? zeros(nk, mm, last + nk) : zeros(0, 0, 0)
    PKk = univariate && want_PK ? zeros(nk, mm, mm, last + nk) : nothing
    d = 0
    if diffuse !== nothing            # smoother, diffuse filter: the first d periods are done, and the Kalman update of OccBin is not used before period d + 2
        d = diffuse.d
        fpou = max(d + 2, fpou)
        a1[:, 1:d] = diffuse.a1[:, 1:d]
        a0[:, 1:d] = diffuse.a[:, 1:d]
        aK[:, 2:d+1] = diffuse.a1[:, 2:d+1]
        ainit, Pinit = diffuse.ainit, diffuse.Pstar0
        a, P = diffuse.a1[:, d+1], copy(diffuse.Pnext)
        for t in 1:d
            aKk[1, :, t+1] = aK[:, t+1]
            for j in 2:nk; aKk[j, :, t+j] = ctx.T0 * aKk[j-1, :, t+j-1]; end
        end
    end
    a_upd = Float64[]                                        # the updated state of the period before (empty: a0)
    cycles = _NO_PERIODS                                     # periodic_periods: a vector of its own only when there is one
    # options_.likelihood_base_value (rejection_objective_function.m): an upper bound of the likelihood, updated with each period's term, stops the
    # filter once it falls below the base value
    likUB = base_value === nothing ? nothing :
            _max_data_density(ctx, start === nothing || lik_init == 4 ? P : start[2], data_index, fpou, lik_init, Harvey_scale_factor, riccati_tol, no_more_missing; replicate)
    for t in d+1:last
        _set_period!(ctx, t)
        if likUB !== nothing && t > 1
            likUB[t-1] = lik[t-1]
            if -_seqsum_half(likUB, presample) < base_value
                return PKFResult(LIK=_seqsum_half(likUB, presample), lik=0.5 .* likUB, a0=a0, a1=a1, P0=P0, P1=P1, regimes=regimes_[1:last+1], TT=TT, RR=RR, CC=CC, v=vv,
                                 Fi=Fi, Ki=Ki, ainit=ainit, Pinit=Pinit, aK=aK, rejected_at=t - 1)
            end
        end
        a1[:, t] = a
        t == 1 && ((ainit, Pinit) = start === nothing ? (a1[:, 1], copy(P)) : (copy(start[1]), Matrix{Float64}(start[2])))
        # the likelihood's filter takes the initial covariance for that of the first prediction, unless the update of OccBin makes that prediction itself
        # (a known state without `start`: the covariance is that of period 0, zero)
        if t == 1 && !univariate && !isempty(ctx.qi) && (t < fpou || (!use_updated && (start !== nothing || lik_init != 2 || Harvey_scale_factor != 0)))
            D1 = heteroskedastic_first_period(ctx.R0, ctx.Q, _Q1(ctx), replicate)
            D1 === nothing || (P = add_first_period(P, D1, ctx.R0, ctx.Q, lik_init in (2, 5) && Harvey_scale_factor != 0, _pkf_block(ctx)))
        end
        P1[t] = P
        C, R, T = CC[t+1], RR[t+1], TT[t+1]
        # (used in the linear branches only) the likelihood's filter predicts the next period with it, the smoother's its first one
        QQ = (univariate ? t == 1 : (t < fpou || !use_updated)) ? R * _Qt(ctx, univariate ? t : t + 1) * R' : R
        di = data_index[t]
        if univariate && t < fpou
            # missing_DiffuseKalmanSmootherH3_Z.m before first_period_occbin_update: the linear univariate filter with the base-regime matrices
            if t == 1
                a = T * a + C
                P = T * P * T' + QQ
                a1[:, 1] = a; P1[1] = P
            end
            at, Pt = copy(a), copy(P)
            Hd = diag(H)
            for ii in di
                Zi = Z[ii, :]
                vv[ii, t] = Y[ii, t] - dot(Zi, at)
                Fi[ii, t] = dot(Zi, Pt * Zi) + Hd[ii]
                Ki[t][:, ii] = Pt * Zi
                if Fi[ii, t] > tol
                    at = at + Ki[t][:, ii] * vv[ii, t] / Fi[ii, t]
                    Pt = Pt - Ki[t][:, ii] * Ki[t][:, ii]' / Fi[ii, t]
                    Pt = (Pt + Pt') / 2
                end
            end
            a0[:, t] = at; P0[t] = Pt
            Tn, Cn = TT[t+1], CC[t+1]
            a = Tn * at + Cn
            QQn = RR[t+1] * _Qt(ctx, t + 1) * RR[t+1]'
            P = Tn * Pt * Tn' + QQn
            P = (P + P') / 2
            aK[:, t+1] = a
            aKk[1, :, t+1] = a                                  # before first_period_occbin_update: the linear recursion
            for j in 2:nk; aKk[j, :, t+j] = Tn * aKk[j-1, :, t+j-1]; end
            if PKk !== nothing
                Pf = P
                for j in 1:nk
                    j > 1 && (Pf = Tn * Pf * Tn' + QQn)
                    PKk[j, :, :, t+j] = Pf
                end
            end
            continue
        end
        if t < fpou || !use_updated
            # the linear branch (Dynare uses it before first_period_occbin_update)
            if isempty(di)
                a = T * a + C
                P = T * P * T' + QQ
            else
                z = Z[di, :]
                v = Y[di, t] - z * a
                F = z * P * z' + H[di, di]
                if t < fpou && _rcond(F) < tol
                    sig = sqrt.(diag(F))
                    (any(diag(F) .< tol) || _rcond(F ./ (sig * sig')) < tol) && return fail(320, t)
                end
                iF = inv(F)
                lik[t] = _logdet_(F) + dot(v, iF * v) + length(di) * LOG2PI
                if t < fpou
                    K = P * z' * iF
                    P0[t] = P - K * z * P
                    a0[:, t] = a + K * v
                    vv[di, t] = v
                    P = T * (P - K * z * P) * T' + QQ
                    a = T * (a + K * v) + C
                    aK[:, t+1] = a
                end
            end
        end
        if t >= fpou
            step = if t == 1
                _Step(ctx, ainit, ainit, Pinit, Pinit, Int[], data_index[1], Y[:, 1], TT[1], RR[1], CC[1], zeros(pp), zeros(pp),
                      zeros(mm, pp), univariate)
            else
                _Step(ctx, a0[:, t-1], a1[:, t-1], P0[t-1], P1[t-1], data_index[t-1], di, Y[:, t], TT[t], RR[t], CC[t], vv[:, t-1],
                      Fi[:, t-1], Ki[t-1], univariate)
            end
            step.P1_t = P
            t == 1 || isempty(a_upd) || copyto!(step.a_upd, a_upd)
            res = _engine(ctx, t, step, (regimes_[t], regimes_[t+1]))
            likx = res.lik
            (!univariate && t < fbra && res.regimes[1] != base) && (likx = Inf)
            res.error_flag != 0 && return fail(res.error_flag, t)
            (check_inf && isinf(likx)) && return fail(320, t)
            use_updated && (lik[t] = likx)
            regimes_[t:t+2] = res.regimes
            res.cycled && (cycles === _NO_PERIODS ? (cycles = [t]) : push!(cycles, t))
            a0[:, t] = res.a[:, 1]
            a_upd = univariate ? Float64[] : res.alphahat[:, 2]
            a1[:, t] = res.a1[:, 2]
            a = res.a[:, 2]
            aK[:, t+1] = a
            if univariate
                for j in 1:nk; aKk[j, :, t+j] = res.a[:, 1+j]; end
                if PKk !== nothing
                    PKk[1, :, :, t+1] = res.P[2]
                    Pk = nk > 1 && res.Pk_dynare !== nothing && dynare_bug("occbin-k-step-variance-regimes", replicate) ? res.Pk_dynare : res.Pk
                    for j in 2:nk; PKk[j, :, :, t+j] = Pk[j]; end
                end
            end
            vv[di, t] = res.v2[di]
            if univariate
                Fi[di, t] = res.Fi2[di]
                Ki[t][:, di] = res.Ki2[:, di]
            end
            TT[t], TT[t+1] = res.T
            RR[t], RR[t+1] = res.R
            CC[t], CC[t+1] = res.C
            P0[t] = res.P[1]
            P1[t] = res.P1_2
            P = res.P[2]
            after_update === nothing || after_update(t, step, res)          # particle filter (src/occbin_ppf.jl)
        end
    end
    if likUB !== nothing
        likUB[last] = lik[last]
        if -_seqsum_half(likUB, presample) < base_value
            return PKFResult(LIK=_seqsum_half(likUB, presample), lik=0.5 .* likUB, a0=a0, a1=a1, P0=P0, P1=P1, regimes=regimes_[1:last+1],
                             TT=TT, RR=RR, CC=CC, v=vv, Fi=Fi, Ki=Ki, ainit=ainit, Pinit=Pinit, aK=aK, rejected_at=last)
        end
    end
    a1[:, last+1] = a
    lik .*= 0.5
    LIK = sum(lik[presample+1:end])
    PKFResult(LIK=LIK, lik=lik, a0=a0, a1=a1, P0=P0, P1=P1, regimes=regimes_[1:last+1], TT=TT, RR=RR, CC=CC, v=vv, Fi=Fi, Ki=Ki,
              ainit=ainit, Pinit=Pinit, aK=aK, aKk=aKk, PKk=PKk, Pnext=P, periodic_periods=cycles)
end

"""
    piecewise_kalman_filter(ctx, Y, a, P; data_index=nothing, presample=0) -> PKFResult

missing_observations_kalman_filter.m with `occbin_.status` (the likelihood of dsge_likelihood.m): `Y` (pp x T)
observations minus their steady state (and trends), `a`/`P` the initial prediction and covariance (period 1). `LIK` is
minus the log likelihood; `regimes` has one entry per period.
"""
function piecewise_kalman_filter(ctx::_PKFContext, Y::AbstractMatrix, a, P; data_index=nothing, presample::Integer=0, kw...)
    res = _pkf_forward(ctx, Y, a, P; data_index=data_index, presample=Int(presample), kw...)
    res.error_code == 0 && (res.regimes = res.regimes[1:size(Y, 2)])
    res.occbin = ctx.ob
    res
end

# sum(0.5*x(presample+1:end)) in Octave's order (left to right)
_seqsum_half(x, presample) = (acc = 0.0; for i in presample+1:length(x); acc += 0.5 * x[i]; end; acc)

"The states and observed variables among the filter's variables (`add_first_period`)."
_pkf_block(ctx::_PKFContext) = ctx.mm < ctx.n ? Colon() : sort(union(ctx.obs, [j for j in 1:ctx.mm if any(!iszero, view(ctx.T0, :, j))]))

"""
`max_data_density` (subfunction of missing_observations_kalman_filter.m): for each period, the log determinant term of the likelihood with the
base-regime filter covariances (the density at its maximum), from the initial covariance `P` (pp x T observations, `data_index` the observed
rows of each period). With lik_init = 2, Harvey_scale_factor = 0 and first_period_occbin_update = 1, the first covariance is T P T' + R Q R'.
"""
function _max_data_density(ctx::_PKFContext, P0::AbstractMatrix, data_index, fpou::Integer, lik_init::Integer, harvey::Real, riccati_tol::Real,
                           no_more_missing::Integer; replicate::Bool=_model_replicate_bugs(ctx.ob.model))
    T, R, Z, H = ctx.T0, ctx.R0, ctx.Z, ctx.H
    oct = octave_exact()          # Octave mode: Octave's products, det and inv (the log determinants of a nearly singular F carry the rounding)
    mt(A, B; tb=false) = oct ? omtimes(Matrix{Float64}(A), Matrix{Float64}(B); tb=tb) : (tb ? A * B' : A * B)
    last = length(data_index)
    lik = zeros(last)
    P = Matrix{Float64}(tril(P0) + tril(P0, -1)')              # missing_observations_kalman_filter.m: P = tril(P) + tril(P,-1)'
    QQ = mt(mt(R, _Qt(ctx, 1)), R; tb=true)                    # heteroskedastic_filter: Qvec(:,:,1) here, Qvec(:,:,t+1) in period t
    het = !isempty(ctx.qi)
    if lik_init == 2 && harvey == 0 && fpou == 1
        P = mt(mt(T, P), T; tb=true) .+ QQ
    elseif het
        D1 = heteroskedastic_first_period(R, ctx.Q, _Q1(ctx), replicate)
        D1 === nothing || (P = add_first_period(P, D1, R, ctx.Q, lik_init in (2, 5) && harvey != 0, _pkf_block(ctx)))
    end
    oldK = fill(Inf, 0)
    notsteady = true
    log_dF = 0.0
    for t in 1:last
        di = data_index[t]
        het && (QQ = mt(mt(R, _Qt(ctx, t + 1)), R; tb=true))
        if !notsteady
            lik[t] = log_dF + length(di) * LOG2PI
        elseif isempty(di)
            P = mt(mt(T, P), T; tb=true) .+ QQ
        else
            z = Z[di, :]
            F = mt(mt(z, P), z; tb=true) .+ H[di, di]
            if ctx.rescale
                sig = sqrt.(diag(F))
                ss = sig * sig'
                lsig = 0.0
                for v in sig
                    lsig += _mlog(v)
                end
                if oct && size(F, 1) <= _OLA_KMAX && all(isfinite, F)
                    _, dFs, _ = octave_inv_det_rcond(F ./ ss, false, false)
                    _, _, iFs = octave_inv_det_rcond(F ./ ss, true, false)
                    log_dF = _mlog(dFs) + 2 * lsig
                    iF = (iFs === nothing ? fill(Inf, size(F)) : iFs) ./ ss
                else
                    log_dF = log(det(F ./ ss)) + 2 * lsig
                    iF = inv(F ./ ss) ./ ss
                end
            else
                if oct && size(F, 1) <= _OLA_KMAX && all(isfinite, F)
                    _, dF, iF0 = octave_inv_det_rcond(F, true, true)        # rcond(F), det(F), inv(F) of one variable
                    log_dF = _mlog(dF)
                    iF = iF0 === nothing ? fill(Inf, size(F)) : iF0
                else
                    log_dF = log(det(F))
                    iF = inv(F)
                end
            end
            lik[t] = log_dF + length(di) * LOG2PI
            K = mt(mt(P, z; tb=true), iF)
            P = mt(mt(T, P .- mt(mt(K, z), P)), T; tb=true) .+ QQ
            if t >= no_more_missing
                notsteady = isempty(oldK) || maximum(abs.(vec(K) .- oldK)) > riccati_tol
                oldK = vec(K)
            end
        end
    end
    lik
end

# ====================================================================== OccBin smoother
"Backward pass of missing_DiffuseKalmanSmootherH3_Z.m (non-diffuse part) with time-varying TT/RR (TT[t]: rule of period t)."
function _univariate_backward(ctx::_PKFContext, a1, P1, v, Fi, Ki, TT, RR, data_index, ainit, Pinit; want_V::Bool=false, diffuse=nothing)
    Z, tol = ctx.Z, ctx.kalman_tol
    d = diffuse === nothing ? 0 : diffuse.d
    mm, T = size(a1, 1), length(data_index)
    alphahat = zeros(mm, T)
    etahat = zeros(ctx.nexo, T)
    ri = zeros(mm)
    if want_V                                   # state_uncertainty_flag: V_t = P1_t - P1_t N_{t-1} P1_t (decision-rule order)
        Ni = zeros(mm, mm)
        V = [zeros(mm, mm) for _ in 1:T]
        Id = Matrix{Float64}(I, mm, mm)
    end
    for t in T:-1:d+1
        for i in reverse(data_index[t])
            if Fi[i, t] > tol
                Zi = Z[i, :]
                if want_V
                    Li = Id - Ki[t][:, i] * Zi' / Fi[i, t]
                    Ni = Zi * Zi' / Fi[i, t] + Li' * Ni * Li
                end
                ri = Zi * v[i, t] / Fi[i, t] + ri - Zi * dot(Ki[t][:, i], ri) / Fi[i, t]
            end
        end
        alphahat[:, t] = a1[:, t] + P1[t] * ri
        etahat[:, t] = _Qt(ctx, t) * RR[t]' * ri
        ri = TT[t]' * ri
        if want_V
            V[t] = P1[t] - P1[t] * Ni * P1[t]
            Ni = TT[t]' * Ni * TT[t]
        end
    end
    if d > 0
        alphahat0, V0 = _diffuse_backward!(alphahat, etahat, want_V ? V : nothing, ctx, diffuse, ri, want_V ? Ni : zeros(0, 0), TT, RR, data_index)
        return want_V ? (alphahat, etahat, alphahat0, V, V0) : (alphahat, etahat, alphahat0)
    end
    alphahat0 = ainit + Pinit * ri
    want_V && return alphahat, etahat, alphahat0, V, Pinit - Pinit * Ni * Pinit
    alphahat, etahat, alphahat0
end

"The rank of `A` with an absolute tolerance on its singular values (Octave's `rank (A, tol)`)."
_rank_abs(A, tol) = count(>(tol), svdvals(A))

"""
The exact diffuse periods of missing_DiffuseKalmanSmootherH3_Z.m (univariate) with the matrices `TT`, `RR`, `CC` of the periods; `Pstar`, `Pinf`:
compute_Pinf_Pstar.m's. Returns the number `d` of these periods, their filter quantities, and the prediction for period d + 1 (`a1[:, d+1]`, `Pnext`);
nothing if the observed variables carry no diffuse variance.
"""
function _diffuse_forward(ctx::_PKFContext, Y, a_init, Pstar, Pinf, data_index, TT, RR, CC, dtol::Real)
    Z, tol, Hd = ctx.Z, ctx.kalman_tol, diag(ctx.H)
    pp, T = size(Y)
    mm = ctx.mm
    newrank = _rank_abs(Z * Pinf * Z', dtol)
    newrank == 0 && return nothing
    a, a1 = zeros(mm, T), zeros(mm, T + 1)
    Ps1, Pi1, Kstar, Kinf = Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[]
    v, Fstar, Finf = zeros(pp, T), zeros(pp, T), zeros(pp, T)
    a1[:, 1] = TT[1] * a_init + CC[1]
    Ps = TT[1] * Pstar * TT[1]' + RR[1] * _Qt(ctx, 1) * RR[1]'
    Pi = Matrix{Float64}(Pinf)
    t = 0
    while newrank > 0 && t < T
        t += 1
        at = a1[:, t]
        push!(Ps1, copy(Ps)); push!(Pi1, copy(Pi))
        Ks, Ki = zeros(mm, pp), zeros(mm, pp)
        for i in data_index[t]
            Zi = Z[i, :]
            v[i, t] = Y[i, t] - dot(Zi, at)
            Fstar[i, t] = dot(Zi, Ps * Zi) + Hd[i]
            Finf[i, t] = dot(Zi, Pi * Zi)
            Ks[:, i] = Ps * Zi
            if Finf[i, t] > dtol
                Ki[:, i] = Pi * Zi
                KF = Ki[:, i] / Finf[i, t]
                at = at + KF * v[i, t]
                Ps = Ps + Ki[:, i] * KF' * (Fstar[i, t] / Finf[i, t]) - Ks[:, i] * KF' - KF * Ks[:, i]'
                Pi = Pi - Ki[:, i] * Ki[:, i]' / Finf[i, t]
            elseif Fstar[i, t] > tol
                at = at + Ks[:, i] * v[i, t] / Fstar[i, t]
                Ps = Ps - Ks[:, i] * Ks[:, i]' / Fstar[i, t]
            end
        end
        a[:, t] = at
        push!(Kstar, Ks); push!(Kinf, Ki)
        Tn = TT[t+1]
        a1[:, t+1] = Tn * at + CC[t+1]
        Ps = Tn * Ps * Tn' + RR[t+1] * _Qt(ctx, t + 1) * RR[t+1]'
        Pi = Tn * Pi * Tn'
        newrank = _rank_abs(Z * Pi * Z', dtol)
    end
    (d=t, a=a, a1=a1, Ps1=Ps1, Pi1=Pi1, v=v, Fstar=Fstar, Finf=Finf, Kstar=Kstar, Kinf=Kinf, Pnext=Ps, ainit=Vector{Float64}(a_init),
     Pstar0=Matrix{Float64}(Pstar), Pinf0=Matrix{Float64}(Pinf), dtol=Float64(dtol))
end

"The backward recursions of the diffuse periods (Koopman and Durbin, 2000, as in missing_DiffuseKalmanSmootherH3_Z.m): fills the first d periods and returns the state of period 0 and its uncertainty (nothing without `V`)."
function _diffuse_backward!(alphahat, etahat, V, ctx::_PKFContext, df, r0::Vector{Float64}, N0::Matrix{Float64}, TT, RR, data_index)
    Z, tol, dtol, mm = ctx.Z, ctx.kalman_tol, df.dtol, ctx.mm
    want_V = V !== nothing
    Id = Matrix{Float64}(I, mm, mm)
    r1 = zeros(mm)
    N1, N2 = zeros(mm, mm), zeros(mm, mm)
    smoothed(a, Ps, Pi) = a + Ps * r0 + Pi * r1
    uncertainty(Ps, Pi) = (X = Pi * N1 * Ps; Ps - Ps * N0 * Ps - X' - X - Pi * N2 * Pi)
    for t in df.d:-1:1
        for i in reverse(data_index[t])
            Zi, Fs, Fi, v = Z[i, :], df.Fstar[i, t], df.Finf[i, t], df.v[i, t]
            if Fi > dtol
                Kinf, Kstar = df.Kinf[t][:, i], df.Kstar[t][:, i]
                Linf = Id - Kinf * Zi' / Fi
                L0 = (Kinf * (Fs / Fi) - Kstar) * Zi' / Fi
                r1 = Zi * v / Fi + L0' * r0 + Linf' * r1
                r0 = Linf' * r0
                if want_V
                    N2 = -Zi * Zi' / Fi^2 * Fs + Linf' * N2 * Linf + Linf' * N1 * L0 + L0' * N1' * Linf + L0' * N0 * L0
                    N1 = Zi * Zi' / Fi + Linf' * N1 * Linf + L0' * N0 * Linf
                    N0 = Linf' * N0 * Linf
                end
            elseif Fs > tol
                Li = Id - df.Kstar[t][:, i] * Zi' / Fs
                r0 = Zi * v / Fs + Li' * r0
                want_V && (N0 = Zi * Zi' / Fs + Li' * N0 * Li)
            end
        end
        alphahat[:, t] = smoothed(df.a1[:, t], df.Ps1[t], df.Pi1[t])
        etahat[:, t] = _Qt(ctx, t) * RR[t]' * r0
        Tt = TT[t]
        if want_V
            V[t] = uncertainty(df.Ps1[t], df.Pi1[t])
            N0, N1, N2 = Tt' * N0 * Tt, Tt' * N1 * Tt, Tt' * N2 * Tt
        end
        r0, r1 = Tt' * r0, Tt' * r1
    end
    smoothed(df.ainit, df.Pstar0, df.Pinf0), want_V ? uncertainty(df.Pstar0, df.Pinf0) : nothing
end

"""
`filter_decomposition` of missing_DiffuseKalmanSmootherH3_Z.m with the regime matrices of each period: what the innovation of period t that each shock explains adds to the predictions
1 to `nk` periods ahead (nk, n, n_exo, T + nk). As in Dynare the weights of all periods use the covariance matrix of the shocks' effects of the last period.
"""
function _occbin_filter_decomposition(ctx::_PKFContext, nk::Int, P1, v, Fi, Ki, TT, RR, data_index)
    Z, mm, T = ctx.Z, ctx.mm, size(v, 2)
    out = zeros(nk, mm, ctx.nexo, T + nk)
    S = inv(Z * RR[end] * _Qt(ctx, length(RR)) * RR[end]' * Z')
    for t in 1:T
        r = zeros(mm)
        for i in reverse(data_index[t])
            Fi[i, t] > ctx.kalman_tol || continue
            z = Z[i, :]
            r = z / Fi[i, t] * v[i, t] + r - z * (dot(Ki[t][:, i], r) / Fi[i, t])
        end
        eta = _Qt(ctx, t) * (RR[t]' * r)
        B = P1[t] * Z' * S * Z * RR[t]
        for h in 1:nk
            out[h, :, :, t+h] = B .* eta'
            B = TT[t] * B
        end
    end
    out
end

"""
Forward univariate filter of missing_DiffuseKalmanSmootherH3_Z.m with given time-varying matrices (TT[t]: rule of period t). `prediction`: `P_init` is the
covariance of the prediction for period 1, not of the state of period 0 (DsgeSmoother.m without OccBin). `diffuse`: the diffuse periods (`_diffuse_forward`).
"""
function _tv_forward(ctx::_PKFContext, Y, a_init, P_init, data_index, TT, RR, CC; prediction::Bool=false, diffuse=nothing)
    Z, tol = ctx.Z, ctx.kalman_tol
    Hd = diag(ctx.H)
    pp, T = size(Y)
    mm = ctx.mm
    a = zeros(mm, T)
    a1 = zeros(mm, T + 1)
    P1 = [zeros(mm, mm) for _ in 1:T]
    v, Fi, Ki = zeros(pp, T), zeros(pp, T), [zeros(mm, pp) for _ in 1:T]
    d = diffuse === nothing ? 0 : diffuse.d
    if d > 0                                      # (P1, v, Fi and Ki of these periods are in `diffuse`)
        a[:, 1:d], a1[:, 1:d] = diffuse.a[:, 1:d], diffuse.a1[:, 1:d]
        an, Pn = diffuse.a1[:, d+1], diffuse.Pnext
    else
        an = TT[1] * a_init + CC[1]
        Pn = prediction ? Matrix{Float64}(P_init) : TT[1] * P_init * TT[1]' + RR[1] * _Qt(ctx, 1) * RR[1]'
    end
    for t in d+1:T
        a1[:, t] = an
        P1[t] = Pn
        at, Pt = copy(an), copy(Pn)
        for i in data_index[t]
            Zi = Z[i, :]
            v[i, t] = Y[i, t] - dot(Zi, at)
            Fi[i, t] = dot(Zi, Pt * Zi) + Hd[i]
            Ki[t][:, i] = Pt * Zi
            if Fi[i, t] > tol
                at = at + Ki[t][:, i] * v[i, t] / Fi[i, t]
                Pt = Pt - Ki[t][:, i] * Ki[t][:, i]' / Fi[i, t]
                Pt = (Pt + Pt') / 2
            end
        end
        a[:, t] = at
        Tn, Cn = TT[t+1], CC[t+1]
        an = Tn * at + Cn
        Pn = Tn * Pt * Tn' + RR[t+1] * _Qt(ctx, t + 1) * RR[t+1]'
        Pn = (Pn + Pn') / 2
    end
    a1[:, T+1] = an
    a, a1, P1, v, Fi, Ki, Pn
end

"""
    OccbinSmootherResult

Output of `occbin_smoother` (Dynare's occbin.DSGE_smoother). States are deviations from the steady state in declaration
order, (T, n_endo); shocks (T, n_exo): `smoothed` (oo_.SmoothedVariables - ys), `shocks` (oo_.SmoothedShocks), `updated` and
`filtered` (the real-time PKF's a_t|t and a_t|t-1), `smoothed0` (period 0), `regime_history` (oo_.occbin.smoother.regime_history),
`realtime_regime_history`, `linear_smoothed`/`linear_shocks` (oo_.occbin.linear_smoother), `error_flag`/`warning_flag`
(oo_.occbin.smoother), `iterations`, `piecewise`/`linear` (simulation with the smoothed shocks, levels;
oo_.occbin.smoother.simul), `TT`/`RR`/`CC` (regime matrices of each period in declaration order, `TT[t]` the rule of period t).
"""
Base.@kwdef mutable struct OccbinSmootherResult
    smoothed::Matrix{Float64}
    shocks::Matrix{Float64}
    updated::Matrix{Float64}
    filtered::Matrix{Float64}
    smoothed0::Vector{Float64}
    regime_history::Vector{OccRegime}
    realtime_regime_history::Vector{OccRegime}
    linear_smoothed::Union{Nothing,Matrix{Float64}} = nothing
    linear_shocks::Union{Nothing,Matrix{Float64}} = nothing
    error_flag::Int = 0
    warning_flag::Int = 0
    iterations::Int = 1
    regime_history_iter::Vector{Vector{OccRegime}} = Vector{OccRegime}[]
    piecewise_only::Bool = true                      # the linear path is not stored in oo_.occbin.smoother.simul
    piecewise::Union{Nothing,Matrix{Float64}} = nothing
    linear::Union{Nothing,Matrix{Float64}} = nothing
    ys::Vector{Float64} = Float64[]
    TT::Union{Nothing,Vector{Matrix{Float64}}} = nothing
    RR::Union{Nothing,Vector{Matrix{Float64}}} = nothing
    CC::Union{Nothing,Vector{Vector{Float64}}} = nothing
    converged::Bool = true
    inversion_filter::Bool = false
    endo_names::Vector{String} = String[]
    exo_names::Vector{String} = String[]
    V::Union{Nothing,Vector{Matrix{Float64}}} = nothing      # smoothed state uncertainty (decision-rule order), with `want_V`
    V0::Union{Nothing,Matrix{Float64}} = nothing
    lin_V::Union{Nothing,Vector{Matrix{Float64}}} = nothing
    lin_V0::Union{Nothing,Matrix{Float64}} = nothing
    T0dr::Union{Nothing,Matrix{Float64}} = nothing           # the reference regime's transition (decision-rule order)
    order_var::Vector{Int} = Int[]
    aK::Union{Nothing,Array{Float64,3}} = nothing            # Dynare's aK (nk, n, T + nk): the real-time predictions 1 to nk periods ahead (decision-rule order),
    PK::Union{Nothing,Array{Float64,4}} = nothing            # their covariances (nk, n, n, T + nk), and
    P::Union{Nothing,Array{Float64,3}} = nothing             # the covariances of the last smoother's one-step predictions (n, n, T + 1), with `want_PK`
    decomp::Union{Nothing,Array{Float64,4}} = nothing        # `filter_decomposition` of the last smoother (nk, n, n_exo, T + nk), decision-rule order
    periodic_periods::Vector{Int} = _NO_PERIODS              # the periods (from 1) whose regime search cycled in the real-time or conditional pass
end
Base.show(io::IO, r::OccbinSmootherResult) = print(io, "OccbinSmootherResult(", size(r.smoothed, 1), " periods, ",
    r.inversion_filter ? "inversion filter" : "piecewise Kalman smoother", ", error_flag ", r.error_flag, ", warning_flag ", r.warning_flag, ")")

"""
    occbin_smoother(ob, Y, Q, H, obs_idx, options; data_index=nothing, lik_init=1, qz_criterium=1-1e-6,
                    Harvey_scale_factor=10, kalman_tol=1e-10, Qvec=nothing, nk=1, want_PK=false, redux=false,
                    diffuse_kalman_tol=1e-6) -> OccbinSmootherResult

Dynare's occbin.DSGE_smoother (with `smoother_redux = false`: all endogenous variables are filter states). `Y` (pp x T) is
the data minus the steady state of the observed variables, `Q` the shock covariance, `H` the measurement-error covariance,
`obs_idx` the declaration indices of the observed variables.

1. linear smoother (`oo_.occbin.linear_smoother`);
2. real-time smoother: univariate piecewise Kalman filter (kalman_update_algo_3), then the backward pass with the
   regime-dependent matrices;
3. simulation with the smoothed shocks from the smoothed initial state and, while its regimes differ from those the
   smoother used, a smoother with the matrices of the new regimes (at most `smoother.max_number_of_iterations` passes),
   with Dynare's "conditional smoother" attempt.

`lik_init = 3`: the exact diffuse periods are linear and the piecewise Kalman filter starts in period d + 2 (DsgeSmoother.m). `Qvec` (n_exo x n_exo x T + 1):
heteroskedastic_filter. `nk` (the largest filter_step_ahead) and `want_PK` (filter_covariance): `aK` and `PK` are those of the real-time pass, `P` is that of
the last one. As Dynare, the covariances beyond one step use the shock impact matrix and the shock covariance of the next period at every step
(kalman_update_algo_3.m). `redux` (smoother_redux): the predictions are simulated again from each updated state, as DsgeSmoother.m reconstructs them.
"""
function occbin_smoother(ob::Occbin, Y::AbstractMatrix, Q::AbstractMatrix, H::AbstractMatrix, obs_idx::AbstractVector{<:Integer},
                         options::Dict{String,Any}=copy(OCCBIN_FILTER_DEFAULTS); data_index=nothing, lik_init::Integer=1,
                         qz_criterium::Real=1 - 1e-6, Harvey_scale_factor::Real=10.0, kalman_tol::Real=1e-10, want_V::Bool=false,
                         initial_state=nothing, Qvec=nothing, nk::Integer=1, want_PK::Bool=false, want_decomp::Bool=false, redux::Bool=false, diffuse_kalman_tol::Real=1e-6,
                         first_date=nothing, final::Bool=false, replicate::Bool=false)
    o = options
    m = ob.model
    replicate |= _model_replicate_bugs(m)
    o["filter.periodic_solution_state"] == "last_update" && replicate && throw(EstimationError(_LAST_UPDATE_REPLICATE))
    order_var, _, counts = dr_ordering(m.lead_lag_incidence)
    inv = invperm(order_var)
    pp, T = size(Y)
    n = ob.n
    Z = zeros(pp, n)
    for (i, d) in enumerate(obs_idx)
        Z[i, inv[d]] = 1.0
    end
    ctx = _PKFContext(ob, order_var, Z, H, Q, o; prefix="smoother", kalman_tol=kalman_tol)
    _set_Qvec!(ctx, Qvec)
    ctx.nk = nk = max(Int(nk), 1)
    data_index === nothing && (data_index = _all_index(Y))
    state_dr = collect(counts.nstatic+1:counts.nstatic+counts.npred+counts.nboth)
    fpou_s = Int(o["smoother.first_period_occbin_update"])
    fpou_s >= 1 || throw(EstimationError("smoother_first_period_occbin_update must be a positive integer"))
    T0, R0 = ctx.T0, ctx.R0
    Pinf = zeros(0, 0)
    P_init = if lik_init == 1
        lyapunov_symm(T0, R0 * ctx.Q * R0'; qz_criterium=qz_criterium)[1]
    elseif lik_init == 2
        Harvey_scale_factor * Matrix{Float64}(I, n, n)
    elseif lik_init == 3
        Ps_, Pinf = compute_Pinf_Pstar(inv[collect(Int, obs_idx)], T0, R0, ctx.Q, qz_criterium)
        Ps_
    elseif lik_init == 4                                        # DsgeSmoother.m: the steady state of the Riccati equation (no fall-back to lik_init = 1 here)
        try
            _kalman_steady_state(T0, R0, ctx.Q, ctx.obs, ctx.H)
        catch e
            e isa InterruptException && rethrow()
            throw(EstimationError("lik_init=4: " * (e isa ErrorException ? e.msg : sprint(showerror, e))))
        end
    else
        _lik_init5_pstar(T0, R0, ctx.Q, Harvey_scale_factor, (Tt, Rt, Qt) -> lyapunov_symm(Tt, Rt * Qt * Rt'; qz_criterium=qz_criterium)[1]; smoother=true)
    end
    # initial_state (estimate_initial_states_endogenous_prior, lik_init = 2 with Harvey_scale_factor = 0): the period-0 state, deviations from the
    # steady state in declaration order (set_Kalman_starting_values.m with M_.endo_initial_state.status)
    a_init = initial_state === nothing ? zeros(n) : Vector{Float64}(initial_state)[order_var]
    base = ctx.base
    to_decl(x::AbstractMatrix) = x[inv, :]
    to_decl(x::AbstractVector) = x[inv]
    # 1. linear smoother
    TTl = [T0 for _ in 1:T+2]
    RRl = [R0 for _ in 1:T+2]
    CCl = [zeros(n) for _ in 1:T+2]
    # DsgeSmoother.m without OccBin starts from the prediction for period 1 with the covariance Pstar itself (from the known state with
    # Harvey_scale_factor = 0), and recovers the state of period 0 from them
    known0 = lik_init == 2 && Harvey_scale_factor == 0
    five(x) = length(x) == 3 ? (x..., nothing, nothing) : x
    diffuse_(TT_, RR_, CC_) = lik_init == 3 ? _diffuse_forward(ctx, Y, a_init, P_init, Pinf, data_index, TT_, RR_, CC_, diffuse_kalman_tol) : nothing
    ldf = diffuse_(TTl, RRl, CCl)
    P_first = P_init                                              # (the piecewise smoother, and the linear one from a known state or diffuse, predict period 1 themselves)
    if Qvec !== nothing && !known0 && ldf === nothing
        D1 = heteroskedastic_first_period(R0, ctx.Q, Qvec, replicate)
        D1 === nothing || (P_first = add_first_period(P_init, D1, R0, ctx.Q, lik_init in (2, 5), _pkf_block(ctx)))
    end
    la, la1, lP1, lv, lFi, lKi, lPnext = _tv_forward(ctx, Y, a_init, P_first, data_index, TTl, RRl, CCl; prediction=!known0, diffuse=ldf)
    # (Dynare's linear smoother centres the state of period 0 on the prediction for period 1: `filter-initial-state`)
    lin_a0 = !known0 && any(!iszero, a_init) && dynare_bug("filter-initial-state", replicate) ? T0 * a_init : a_init
    lin_alpha, lin_eta, lin_alpha0, lin_V, lin_V0 = five(_univariate_backward(ctx, la1, lP1, lv, lFi, lKi, TTl, RRl, data_index, lin_a0, P_init;
                                                                              want_V=want_V, diffuse=ldf === nothing ? ldf : merge(ldf, (ainit=lin_a0,))))
    V = V0 = nothing
    # Dynare's P of a smoother with given matrices: the covariances of its predictions for the periods 1 to T + 1
    variance(P1_, Pnext_) = cat(P1_..., Pnext_; dims=3)
    # missing_DiffuseKalmanSmootherH3_Z.m with nk > 1 also simulates from every updated state of a smoother with given matrices: the results are not kept, but
    # the run stops if the solver does not converge
    function check_forecasts(a_)
        nk == 1 && return
        for t in 1:T
            flag_, _ = _occ_solve(ob, zeros(nk, ctx.nexo), to_decl(a_[:, t]), sim)
            flag_ == 0 || throw(EstimationError("missing_DiffuseKalmanSmootherH3_Z:: OccBin solver did not solve the model in period $t."))
        end
    end
    sim = _occ_sim(o, "smoother")
    P_out = PK = dec = nothing
    # From here on every pass starts from period 0 and predicts period 1 itself. lik_init = 4 gives the covariance matrix of that prediction; DsgeSmoother.m hands it over as the one of
    # period 0 (`occbin-lik-init-4-predicted-twice`). The updated matrix of the fixed point is the one that leads to it.
    P_start = lik_init == 4 && !dynare_bug("occbin-lik-init-4-predicted-twice", replicate) ? _fixed_point_updated(ctx, P_init) : P_init
    # 2. real-time smoother
    rt = _pkf_forward(ctx, Y, a_init, P_start; data_index=data_index, univariate=true, check_inf=false, first_period_occbin_update=fpou_s, want_PK=want_PK, replicate=replicate,
                      regimes_init=_init_regimes(o, "smoother", ctx.k, replicate),
                      diffuse=ldf)                                                 # (the diffuse periods ignore the constraints)
    rt_ok = rt.error_code == 0
    periodic = rt_ok ? rt.periodic_periods : _NO_PERIODS
    if rt_ok
        alphahat, etahat, alphahat0, V, V0 = five(_univariate_backward(ctx, rt.a1, rt.P1, rt.v, rt.Fi, rt.Ki, rt.TT, rt.RR, data_index,
                                                                       rt.ainit, rt.Pinit; want_V=want_V, diffuse=ldf))
        regime_history = rt.regimes[1:T+1]
        ahat, aK, PK = rt.a0, rt.aKk, rt.PKk
        want_PK && (P_out = variance(rt.P1, rt.Pnext))
        want_decomp && (dec = _occbin_filter_decomposition(ctx, nk, rt.P1, rt.v, rt.Fi, rt.Ki, rt.TT, rt.RR, data_index))
        if redux
            # DsgeSmoother.m, smoother_redux: simulated anew from each updated state, with the regimes of its period moved one period ahead and one iteration
            aK = zeros(nk, n, T + nk)
            kw1 = copy(sim); kw1[:maxit] = 1
            for t in 1:T
                flag_, r_ = _occ_solve(ob, zeros(nk, ctx.nexo), to_decl(rt.a0[:, t]), kw1; init_regime=[_shift_regime(rt.regimes[t])])
                flag_ == 0 || throw(EstimationError("DsgeSmoother (smoother_redux): the simulation from the updated state of period $t failed"))
                for j in 1:nk; aK[j, :, t+j] = r_.piecewise[j, order_var] .- ob.ys[order_var]; end
            end
        end
    else
        alphahat, etahat, alphahat0 = lin_alpha, lin_eta, lin_alpha0
        V, V0 = lin_V, lin_V0
        regime_history = OccRegime[base for _ in 1:T+1]
        ahat, aK = la, zeros(nk, n, T + nk)
        for t in 1:T
            aK[1, :, t+1] = la1[:, t+1]
            for j in 2:nk; aK[j, :, t+j] = T0 * aK[j-1, :, t+j-1]; end
        end
        want_PK && (P_out = variance(lP1, lPnext))
    end
    P_rt, dec_rt = P_out, dec
    realtime_regimes = copy(regime_history)
    regime_history0 = [copy(regime_history)]
    init_regime = copy(regime_history)
    function simulate_(eta, alpha0; maxit=nothing)
        shocks = vcat(Matrix(eta'), zeros(1, ctx.nexo))
        kw = copy(sim); kw[:periods] = size(shocks, 1)
        maxit === nothing || (kw[:maxit] = maxit)
        _occ_solve(ob, shocks, to_decl(alpha0), kw; init_regime=init_regime)
    end
    matrices(res) = ([t_[1][order_var, order_var] for t_ in res.ss], [t_[2][order_var, :] for t_ in res.ss], [t_[3][order_var] for t_ in res.ss])
    error_flag, warning_flag = 0, 0
    flag, out = simulate_(etahat, alphahat0)
    last_sim_ok = true
    fbr = Int(o["likelihood.first_period_binding_regime_allowed"])
    TT = RR = CC = nothing
    if flag != 0
        last_sim_ok, error_flag = false, 321
        new_regimes = regime_history
    else
        new_regimes = out.regime_history
        if new_regimes[1:fbr-1] != regime_history[1:fbr-1]
            error_flag, new_regimes = 322, regime_history
        end
        TT, RR, CC = matrices(out)
    end
    regime_history = new_regimes
    is_changed = regime_history0[1] != regime_history
    rt_converged = !(is_changed || error_flag != 0)
    sto = (alphahat=alphahat, etahat=etahat, alphahat0=alphahat0, V=V, V0=V0, regime_history=copy(regime_history))
    sto_TT = (TT, RR, CC)
    cond_converged = false
    if !rt_converged && !(lik_init == 2 && Harvey_scale_factor == 0) && TT !== nothing
        # conditional smoother: initial state known (the smoothed one), Harvey_scale_factor = 0
        a_c = zeros(n)
        a_c[state_dr] = alphahat0[state_dr]
        rc = _pkf_forward(ctx, Y, a_c, zeros(n, n); data_index=data_index, univariate=true, check_inf=false,
                          first_period_occbin_update=1, regimes_init=vcat([regime_history[1]], regime_history))
        if rc.error_code != 0
            error_flag = 322
        else
            c_alpha, c_eta, c_alpha0 = _univariate_backward(ctx, rc.a1, rc.P1, rc.v, rc.Fi, rc.Ki, rc.TT, rc.RR, data_index,
                                                            rc.ainit, rc.Pinit)
            isempty(rc.periodic_periods) || (periodic = sort!(union(periodic, rc.periodic_periods)))
            c_regimes = rc.regimes[1:T+1]
            regime_history = c_regimes
            flag, outc = simulate_(c_eta, alphahat0)
            error_flag = 0
            if flag != 0
                error_flag = 321
                c_new = regime_history
            else
                out = outc
                c_new = outc.regime_history
                if c_new[1:fbr-1] != regime_history[1:fbr-1]
                    error_flag, c_new = 322, regime_history
                end
            end
            is_changed = c_regimes != c_new
            if !(is_changed || error_flag != 0)
                cond_converged = true
                TT, RR, CC = matrices(outc)
                alphahat, etahat, alphahat0 = c_alpha, c_eta, c_alpha0
                if want_V || want_PK || want_decomp || nk > 1           # DsgeSmoother again with the conditional smoother's regime matrices and the original initial state
                    pdf = diffuse_(TT, RR, CC)
                    pa = _tv_forward(ctx, Y, a_init, P_start, data_index, TT, RR, CC; diffuse=pdf)
                    check_forecasts(pa[1])
                    want_PK && (P_out = variance(pa[3], pa[7]))
                    want_decomp && (dec = _occbin_filter_decomposition(ctx, nk, pa[3], pa[4], pa[5], pa[6], TT, RR, data_index))
                    want_V && ((V, V0) = _univariate_backward(ctx, pa[2], pa[3], pa[4], pa[5], pa[6], TT, RR, data_index, a_init, P_start; want_V=true, diffuse=pdf)[4:5])
                end
                regime_history = c_regimes
            end
        end
    end
    maxiter = Int(o["smoother.max_number_of_iterations"])
    it, is_periodic = 1, false
    fast = Bool(o["smoother.fast"])
    is_changed_start = false
    cur_TT = sto_TT
    while is_changed && maxiter > it && !is_periodic && last_sim_ok
        if it == 1
            rt_ok && (regime_history = copy(sto.regime_history))
            error_flag = 0
            TT, RR, CC = cur_TT
        end
        it += 1
        idf = diffuse_(TT, RR, CC)
        af_, a1_, P1_, v_, Fi_, Ki_, Pn_ = _tv_forward(ctx, Y, a_init, P_start, data_index, TT, RR, CC; diffuse=idf)
        check_forecasts(af_)
        want_PK && (P_out = variance(P1_, Pn_))
        want_decomp && (dec = _occbin_filter_decomposition(ctx, nk, P1_, v_, Fi_, Ki_, TT, RR, data_index))
        alphahat, etahat, alphahat0, V, V0 = five(_univariate_backward(ctx, a1_, P1_, v_, Fi_, Ki_, TT, RR, data_index, a_init, P_start; want_V=want_V, diffuse=idf))
        push!(regime_history0, copy(regime_history))
        sto_TT = (TT, RR, CC)
        flag, out2 = simulate_(etahat, alphahat0)
        if flag != 0
            error_flag = 321
            break
        end
        new = out2.regime_history
        if new[1:fbr-1] != regime_history[1:fbr-1]
            error_flag = 322
            break
        end
        out = out2
        regime_history = new
        TT, RR, CC = matrices(out2)
        prev = regime_history0[end]
        is_changed = prev != regime_history
        d_reg = any(prev[kk][j][1] != regime_history[kk][j][1] for kk in eachindex(prev) for j in 1:ctx.k)
        is_changed_start = any(prev[kk][j][2] != regime_history[kk][j][2] for kk in eachindex(prev) for j in 1:ctx.k)
        fast && (is_changed = d_reg)
        is_tmp = any(regime_history0[kk] == regime_history for kk in 1:it-1)
        is_periodic = is_changed && is_tmp
    end
    push!(regime_history0, copy(regime_history))
    final_regimes = regime_history0[end]
    converged = false
    if (((maxiter == it) || !last_sim_ok) && is_changed) || is_periodic || error_flag != 0
        if is_periodic
            converged, error_flag, warning_flag = true, 0, 321
        elseif !rt_ok
            error_flag = 322
        end
    else
        converged, error_flag = true, 0
        if !cond_converged && !rt_converged
            warning_flag = 320
        elseif fast && is_changed_start
            warning_flag = 323
        end
    end
    if rt_ok && !cond_converged && !rt_converged && !converged
        warning_flag, error_flag = 322, 0
        alphahat, etahat, alphahat0 = sto.alphahat, sto.etahat, sto.alphahat0
        V, V0 = sto.V, sto.V0
        P_out, dec = P_rt, dec_rt
        final_regimes = realtime_regimes
        _, out = simulate_(etahat, alphahat0; maxit=1)            # the simulation of the realtime regimes (sto_realtime.opts_simul, one iteration)
        is_changed = false
    end
    if is_changed && is_periodic
        TT, RR, CC = sto_TT
        final_regimes = regime_history0[end-1]
    end
    res = OccbinSmootherResult(smoothed=Matrix(to_decl(alphahat)'), shocks=Matrix(etahat'), updated=Matrix(to_decl(ahat)'),
        filtered=Matrix(to_decl(aK[1, :, 2:T+1])'), smoothed0=to_decl(alphahat0), regime_history=final_regimes,
        realtime_regime_history=realtime_regimes, linear_smoothed=Matrix(to_decl(lin_alpha)'), linear_shocks=Matrix(lin_eta'),
        error_flag=error_flag, warning_flag=warning_flag, iterations=it, regime_history_iter=regime_history0, ys=copy(ob.ys),
        piecewise_only=Bool(o["smoother.piecewise_only"]),
        converged=converged, endo_names=copy(m.endo_names), exo_names=copy(m.exo_names), order_var=order_var, aK=aK, PK=PK, P=P_out, decomp=dec,
        periodic_periods=periodic)
    periodic_solution_warning(m, periodic, first_date, o; final=final, replicate=replicate)
    if want_V
        res.V, res.V0, res.lin_V, res.lin_V0, res.T0dr = V, V0, lin_V, lin_V0, T0
    end
    if out !== nothing
        res.piecewise = out.piecewise[1:end-1, :]
        res.linear = out.linear[1:end-1, :]
    end
    if TT !== nothing
        res.TT = [zeros(n, n) for _ in TT]
        res.RR = [zeros(n, ctx.nexo) for _ in TT]
        res.CC = [zeros(n) for _ in TT]
        for kk in eachindex(TT)
            res.TT[kk][order_var, order_var] = TT[kk]
            res.RR[kk][order_var, :] = RR[kk]
            res.CC[kk][order_var] = CC[kk]
        end
    end
    res
end

"""
Smoother output of the inversion filter (`smoother_inversion_filter`; Dynare's IVF_posterior `atT`/`innov`): the filtered
states and shocks are the smoothed ones, the system starts at the steady state. `updated`/`filtered` are NaN (Dynare does
not provide them with the inversion filter).
"""
function inversion_filter_smoother(ivf::InversionFilterResult, ys, err_index, n_exo; endo_names=String[], exo_names=String[], init=nothing)
    T, n = size(ivf.stateval)
    shocks = zeros(T, n_exo)
    shocks[:, err_index] = ivf.filtered_errs
    nan = fill(NaN, T, n)
    OccbinSmootherResult(smoothed=copy(ivf.stateval), shocks=shocks, updated=nan, filtered=copy(nan), smoothed0=init === nothing ? zeros(n) : Vector{Float64}(init),
                         regime_history=copy(ivf.regime_history), realtime_regime_history=copy(ivf.regime_history),
                         error_flag=ivf.error_code, ys=Vector{Float64}(ys), inversion_filter=true,
                         endo_names=String.(endo_names), exo_names=String.(exo_names))
end

# ====================================================================== shock decomposition
"""
The arithmetic of occbin/shock_decomposition.m, for the smoothed variables `alpha` and shocks `eta` (n x T, n_exo x T) with the rules `TT[t]`, `RR[t]`, `CC[t]` of each period, and
the linear smoother's `la`, `le` with `T0`, `R0`: the arrays `decomp`, `wdecomp`, `init`, `linear` and `linear_init` from period `tinit` on. `i_reg`: the shock that gets the regime effect.
"""
function _occbin_decompositions(alpha, eta, la, le, TT, RR, CC, T0, R0, tinit::Int, i_reg; whole::Bool=true)
    n, gend = size(alpha)
    nexo = size(eta, 1)
    t0 = tinit
    L = gend - t0 + 1
    # linear
    as_lin, att, deco = zeros(n, L), zeros(n, L), zeros(n, nexo + 2, L)
    deco_init = zeros(n, n + 2, L)
    deco_init[:, end, :] = la[:, t0:end]
    for i in 1:n
        deco_init[i, i, 1] = la[i, t0]
    end
    att[:, 1] = as_lin[:, 1] = la[:, t0]
    for j in 2:L
        e = le[:, j+t0-1]
        as_lin[:, j] = T0 * as_lin[:, j-1] + R0 * e
        att[:, j] = T0 * att[:, j-1]
        deco[:, 1:nexo, j] = R0 .* e' + T0 * deco[:, 1:nexo, j-1]
        deco_init[:, 1:n, j] = T0 * deco_init[:, 1:n, j-1]
        deco_init[:, n+1, j] = deco_init[:, n+2, j] - vec(sum(deco_init[:, 1:n, j]; dims=2))
    end
    deco[:, nexo+1, :] = att
    deco[:, nexo+2, :] = as_lin
    # piecewise
    as_p, att_p, reg_p = zeros(n, L), zeros(n, L), zeros(n, L)
    deco_p = zeros(n, nexo + 2, L)
    deco_p_init = zeros(n, n + 2, L)
    deco_p_init[:, end, :] = alpha[:, t0:end]
    for i in 1:n
        deco_p_init[i, i, 1] = alpha[i, t0]
    end
    att_p[:, 1] = as_p[:, 1] = alpha[:, t0]
    for j in 2:L
        TM, RM, CONST = TT[j+t0-1], RR[j+t0-1], CC[j+t0-1]
        e = eta[:, j+t0-1]
        as_p[:, j] = TM * as_p[:, j-1] + RM * e + CONST
        att_p[:, j] = TM * att_p[:, j-1]
        reg_p[:, j] = TM * reg_p[:, j-1] + CONST
        deco_p[:, 1:nexo, j] = RM .* e' + TM * deco_p[:, 1:nexo, j-1]
        deco_p_init[:, 1:n, j] = TM * deco_p_init[:, 1:n, j-1]
        deco_p_init[:, n+1, j] = deco_p_init[:, n+2, j] - vec(sum(deco_p_init[:, 1:n, j]; dims=2))
    end
    if i_reg !== nothing
        deco_p[:, i_reg, :] = reg_p
    else
        att_p = att_p + reg_p
    end
    deco_p[:, nexo+1, :] = att_p
    deco_p[:, nexo+2, :] = as_p
    decomp = copy(deco_p)
    i_reg === nothing && (deco_p[:, nexo+1, :] = att_p - reg_p)
    rr = abs.(deco_p[:, 1:end-1, :])
    i_reg === nothing || !whole || (rr[:, i_reg, :] .= 0)
    tot = sum(rr; dims=2)
    tot[tot .< 1e-10] .= 1
    ww = rr ./ tot
    wdeco = copy(deco_p)
    i_reg === nothing || (wdeco[:, i_reg, :] .= 0)
    for kk in 1:L
        if any(!=(0), reg_p[:, kk])
            wdeco[:, 1:end-1, kk] = wdeco[:, 1:end-1, kk] + reg_p[:, kk] .* ww[:, :, kk]
        end
    end
    (decomp=decomp, wdecomp=wdeco, init=deco_p_init, linear=deco, linear_init=deco_init)
end

"""
    occbin_shock_decomposition(sm, T0, R0; tinit=1, regime_shock=nothing) -> Dict{String,ShockDecomposition}

occbin/shock_decomposition.m on an OccBin smoother result (with `TT`/`RR`/`CC`); `T0`, `R0` the linear rules (declaration
order). Layout `(n_endo, n_exo + 2, T)` (shocks, initial conditions, smoothed variable; deviations from the steady state):

* `"decomp"` (oo_.occbin.smoother.decomp): piecewise decomposition; the effect of the regime constants goes to the
  initial-condition column, unless the model has a shock named `EPS_REGIME` (or `regime_shock`) that receives it;
* `"wdecomp"` (oo_.occbin.smoother.wdecomp): the regime effect spread over the columns in proportion to their absolute
  contributions;
* `"init_decomp"` (oo_.occbin.smoother.init_decomp): initial conditions by variable, then the shocks and the smoothed
  variable (Dynare's field keeps only the n variable columns);
* `"linear"`, `"linear_init"` (oo_.occbin.linear_smoother.decomp / init_decomp).

`tinit` (1-based) is the first period decomposed (Dynare's TINIT).
"""
function occbin_shock_decomposition(sm::OccbinSmootherResult, T0::AbstractMatrix, R0::AbstractMatrix; tinit::Integer=1,
                                    regime_shock=nothing)
    (sm.TT === nothing || sm.linear_smoothed === nothing) &&
        throw(SmootherError("the smoother result has no regime matrices / linear smoother (inversion filter?)"))
    exo = sm.exo_names
    i_reg = regime_shock !== nothing && regime_shock in exo ? findfirst(==(regime_shock), exo) : findfirst(==("EPS_REGIME"), exo)
    t0 = Int(tinit)
    D = _occbin_decompositions(sm.smoothed', sm.shocks', sm.linear_smoothed', sm.linear_shocks', sm.TT, sm.RR, sm.CC, T0, R0, t0, i_reg)
    cols = vcat(exo, ["initial_conditions", "smoothed"])
    icols = vcat(sm.endo_names, ["shocks", "smoothed"])
    mk(z, c, kind) = ShockDecomposition(z=z, endo_names=copy(sm.endo_names), columns=c, kind=kind, steady_state=sm.ys, first_period=t0)
    Dict("decomp" => mk(D.decomp, cols, "shocks"), "wdecomp" => mk(D.wdecomp, cols, "shocks"),
         "init_decomp" => mk(D.init, icols, "initial_conditions"), "linear" => mk(D.linear, cols, "shocks"),
         "linear_init" => mk(D.linear_init, icols, "initial_conditions"))
end

"occbin/squeeze_shock_decomposition.m: keep the listed variables in every decomposition."
squeeze_occbin_shock_decomposition(decomps::AbstractDict, var_list) =
    Dict(k => squeeze_shock_decomposition(v, var_list) for (k, v) in decomps)

# ====================================================================== regime output
"""
    regime_table(regime_history; periods=nothing, dynare_indexing=false) -> rows

The table written by `occbin_write_regimes` (write_regimes_to_xls.m) as named tuples per row: `time`, `regime_sequence`,
`starting_period_of_regime` (suffixes `_1`, `_2` with two constraints), the sequences written as MATLAB's `int2str` does
("0  1  0"). `periods` (1-based, default all) selects rows. Dynare 7.2 labels the rows with `periods` but fills them with
the first `length(periods)` regimes (it indexes `regime_history(tp)` with the row number): `dynare_indexing=true`
reproduces that; by default row `t` holds the regime of period `t`.
"""
function regime_table(rh::AbstractVector; periods=nothing, dynare_indexing::Bool=false)
    Ts = periods === nothing ? collect(1:length(rh)) : Int.(vec(collect(periods)))
    k = isempty(rh) ? 1 : length(rh[1])
    rows = Dict{String,Any}[]
    for (tp, t) in enumerate(Ts)
        reg = dynare_indexing ? rh[tp] : rh[t]
        row = Dict{String,Any}("time" => t)
        for (j, (r, s)) in enumerate(reg)
            suf = k == 1 ? "" : "_$j"
            row["regime_sequence$suf"] = join(string.(Int.(r)), "  ")
            row["starting_period_of_regime$suf"] = join(string.(Int.(s)), "  ")
        end
        push!(rows, row)
    end
    rows
end

"Write `regime_table` as a CSV file (instead of Dynare's .xls)."
function write_regime_table(path::AbstractString, rh::AbstractVector; periods=nothing, dynare_indexing::Bool=false)
    rows = regime_table(rh; periods=periods, dynare_indexing=dynare_indexing)
    k = isempty(rh) ? 1 : length(rh[1])
    cols = ["time"]
    for j in 1:k
        suf = k == 1 ? "" : "_$j"
        push!(cols, "regime_sequence$suf", "starting_period_of_regime$suf")
    end
    open(path, "w") do io
        println(io, join(cols, ","))
        for r in rows
            println(io, join([string(r[c]) for c in cols], ","))
        end
    end
    rows
end
