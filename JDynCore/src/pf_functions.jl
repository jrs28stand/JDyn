# Dynare's perfect-foresight functions as MATLAB code in a .mod file calls them:
#
#     oo_ = perfect_foresight_setup(M_, options_, oo_);
#     oo_ = make_ex_(M_, options_, oo_);   oo_ = make_y_(M_, options_, oo_);
#     oo_ = perfect_foresight_solver(M_, options_, oo_);
#     oo_ = perfect_foresight_with_expectation_errors_setup(M_, options_, oo_);
#     oo_ = perfect_foresight_with_expectation_errors_solver(M_, options_, oo_);
#     ys  = evaluate_steady_state(ys_init, exo_ss, M_, options_ [, check_flag]);
#
# (ports of matlab/perfect-foresight-models/*.m of Dynare 7.2, built on the Julia solver of perfect_foresight.jl).
# Unlike the commands run in place (results.jl), these read their inputs from the `oo_` they are given, as
# Dynare does: oo_.endo_simul (initial and terminal conditions and the guess), oo_.exo_simul, oo_.steady_state,
# oo_.exo_steady_state, oo_.initial_steady_state, and, for expectation errors, oo_.pfwee.{terminal_info, shocks_info}.
# The functions are registered as MATLAB builtins (BUILTINS, as pac.jl does); this file is self-contained.
#
# oo_.pfwee.shocks_info is a three-dimensional Julia array (exo x real time x information time): MATLAB lines of the
# file do not index it, only the solver reads it.

# ---------------------------------------------------------------------------------------------- the workspace behind a host
# The value is a WeakRef to a box that the workspace itself keeps (ws.state): the workspace reaches its key (ws.model.session.host), and
# a strong value in a WeakKeyDict keeps its own key alive, so every workspace (model, generated module, results) would stay reachable for
# the life of the process. (DynareWorkspace is immutable: a WeakRef to it directly is not reliable, hence the mutable box.)
mutable struct _WsBox; ws::Any; end
const _PF_HOST_WS = WeakKeyDict{Any,Any}()
"Remember which workspace a .mod-file session (its Host) runs for: dynare() calls this when it builds the workspace."
function _pf_register_host!(ws)
    ws.model.session === nothing && return nothing
    box = _WsBox(ws)
    ws.state[:pf_host_box] = box
    _PF_HOST_WS[ws.model.session.host] = WeakRef(box)
    nothing
end
"The workspace registered for host `h` (`nothing` when none, or when it has been garbage collected)."
function _pf_host_ws(h)
    w = get(_PF_HOST_WS, h, nothing)
    w === nothing && return nothing
    box = (w::WeakRef).value
    box === nothing ? nothing : (box::_WsBox).ws
end

function _pfo_ws(I)
    if I.host === nothing && _DRIVER_KW[] !== nothing && CURRENT[] !== nothing      # a run_matlab driver script (src/matlab_driver.jl)
        ws = CURRENT[]
        _driver_sync_in!(I, ws)
        _driver_sync_out!(I, ws)
        return ws
    end
    h = _need_host(I)
    ws = _pf_host_ws(h)
    ws === nothing && throw(Unsupported("perfect-foresight functions need the workspace of a running dynare() session", "function"))
    ws
end

_pfo_has(oo::MStruct, k) = haskey(oo, k) && !(oo[k] isa AbstractArray && isempty(oo[k]))
function _pfo_vec(oo::MStruct, k)
    _pfo_has(oo, k) || return nothing
    Float64.(vec(farr(oo[k])))
end
_pfo_need(oo::MStruct, k, what) = (v = _pfo_vec(oo, k); v === nothing ? merr("$what: oo_.$k is empty") : v)

"The options the perfect foresight functions read: options_ of the workspace (MATLAB lines applied), then the fields the caller's copy changed."
function _pfo_options_struct(ws, optarg)
    _apply_matlab_options!(ws)
    O = deepcopy(ws.options_)
    if optarg isa MStruct
        cur = try
            snapshot(ws.model.session.host.options)
        catch
            nothing
        end
        for k in keys(optarg)
            v = optarg[k]
            if cur isa MStruct && haskey(cur, k)
                _same_value(cur[k], v) && continue
                cur[k] isa MStruct && v isa MStruct && (v = _struct_changes(v, cur[k]))
            end
            v isa MStruct && get(O, k, nothing) isa MStruct ? _merge_struct!(O[k], v) : (O[k] = deepcopy(v))
        end
    end
    O
end

"Normalised options (as `perfect_foresight` builds them) from the flattened options_ struct."
function _pfo_options(m::Model, O::MStruct, pfwee::Bool)
    flat = _flat_options(O)
    o = copy(PF_DEFAULTS)
    given = Set{String}()
    for k in keys(PF_DEFAULTS)
        haskey(flat, k) && (o[k] = flat[k]; push!(given, k))
    end
    _pf_normalize_options!(m, o, given)
    o["linear"] = _pf_model_is_linear(m)
    try
        o["lmmcp.tolfun"] = Float64(scalar(m.matlab_options["lmmcp"]["TolFun"], "options_.lmmcp.TolFun"))
    catch
    end
    haskey(flat, "lmmcp.maxiter") && (o["lmmcp.maxiter"] = Int(flat["lmmcp.maxiter"]))
    has_complementarity(m) && !o["lmmcp.status"] &&
        warn_once(m, "the model has complementarity conditions but perfect_foresight_solver is used without the lmmcp option: " *
                     "as in Dynare the conditions are ignored and the unconstrained path is computed (pass lmmcp=true to impose them)")
    o
end

"(frequency, time) of options_.simul.<k>: a dates object, or the literal `dates('2018Y')` the preprocessor writes; nothing when empty."
function _pfo_sim_date(O::MStruct, k)
    sim = haskey(O, "simul") ? O["simul"] : nothing
    (sim isa MStruct && haskey(sim, k)) || return nothing
    v = sim[k]
    v isa MDates && return isempty(v.time) ? nothing : (v.freq, v.time[1])
    v isa AbstractString && return _pf_date_literal(v)
    nothing
end

"get_simulation_periods.m: options_.periods, or the length of first_simulation_period:last_simulation_period."
function _pfo_periods(O::MStruct)
    first, last = _pfo_sim_date(O, "first_simulation_period"), _pfo_sim_date(O, "last_simulation_period")
    p = haskey(O, "periods") ? scalar(O["periods"], "options_.periods") : 0.0
    if first !== nothing && last !== nothing
        first[1] == last[1] || merr("Input arguments must have common frequency!")
        n = last[2] - first[2] + 1
        p > 0 && p != n && merr("Options first_simulation_period, last_simulation_period and periods are inconsistent")
        return Int(n)
    end
    p > 0 && return Int(p)
    merr("Options first_simulation_period and last_simulation_period must be set when periods is not provided")
end

"A PFWorkspace (as `perfect_foresight_setup` finds Dynare's state) whose steady states are those of `oo`."
function _pfo_workspace(m::Model, oo::MStruct, params)
    pws = _pf_replay(m, params, nothing, (), ())
    ss, xss = _pfo_vec(oo, "steady_state"), _pfo_vec(oo, "exo_steady_state")
    ss === nothing || (length(ss) == m.n_endo || merr("oo_.steady_state has $(length(ss)) elements, the model has $(m.n_endo) endogenous variables"); pws.ss = ss)
    xss === nothing || (length(xss) == m.n_exo || merr("oo_.exo_steady_state has $(length(xss)) elements, the model has $(m.n_exo) exogenous variables"); pws.xss = xss)
    pws.ss0, pws.xss0 = _pfo_vec(oo, "initial_steady_state"), _pfo_vec(oo, "initial_exo_steady_state")
    (pws.ss0 === nothing) == (pws.xss0 === nothing) || (pws.ss0 === nothing ? (pws.xss0 = nothing) : (pws.xss0 = copy(pws.xss)))
    pws
end

_pfo_params(m::Model, Marg) = (Marg isa MStruct && haskey(Marg, "params")) ? Float64.(vec(farr(Marg["params"]))) : copy(m.params)

# ---------------------------------------------------------------------------------------------- make_ex_, make_y_, setup
function _pfo_make_paths!(m::Model, O::MStruct, oo::MStruct, params; ex::Bool=true, y::Bool=true)
    T = _pfo_periods(O)
    pws = _pfo_workspace(m, oo, params)
    saved = pws.det_shocks
    y && !ex && (pws.det_shocks = [])
    sp = ex && !isempty(pws.sblocks)
    if sp && y && any(e -> e.contains_endval, pws.sblocks)
        # perfect_foresight_setup.m: a shock_paths block with a permanent shock recreates the variables of the legacy endval block
        pws.ss0 === nothing && ((pws.ss0, pws.xss0) = (copy(pws.ss), copy(pws.xss)))
        oo["initial_steady_state"] = _col(pws.ss0); oo["initial_exo_steady_state"] = _col(pws.xss0)
    end
    ys, xs = _pf_make_paths(m, pws, T)
    if sp                                # make_ex_.m: the shock_paths blocks (src/shock_paths.jl); a permanent shock sets oo_.exo_steady_state
        xs = _pf_sp_make_ex(m, pws, xs, T)
        any(e -> e.contains_endval, pws.sblocks) && (oo["exo_steady_state"] = _col(pws.xss))
    end
    pws.det_shocks = saved
    ex && (oo["exo_simul"] = Matrix{Float64}(permutedims(xs)))
    y && (oo["endo_simul"] = Matrix{Float64}(ys))
    oo
end

function _pfo_setup!(m::Model, O::MStruct, oo::MStruct, params)
    T = _pfo_periods(O)
    o = _pfo_options(m, O, false)
    o["simul.endval_steady"] && m.info["maximum_lead"] == 0 &&
        merr("PERFECT_FORESIGHT_SETUP: Option endval_steady cannot be used on a purely backward or static model.")
    ds = get(oo, "deterministic_simulation", MStruct())
    oo["deterministic_simulation"] = ds
    haskey(ds, "controlled_paths_by_period") || (ds["controlled_paths_by_period"] = zeros(0, 0))
    _pfo_make_paths!(m, O, oo, params)
end

# ---------------------------------------------------------------------------------------------- perfect_foresight_solver
"perfect_foresight_solver.m: the raw (partial) homotopy simulations behind a linearization fallback (oo_.deterministic_simulation.sim1 / sim2)."
function _pf_store_sims!(ds::MStruct, out)
    for k in ("sim1", "sim2")
        haskey(out, k) || continue
        r = out[k]
        sim = MStruct()
        sim["endo_simul"] = Matrix{Float64}(r.endo)
        sim["exo_simul"] = Matrix{Float64}(permutedims(r.exo))
        sim["steady_state"] = _col(r.ss)
        sim["exo_steady_state"] = _col(r.xss)
        sim["homotopy_completion_share"] = Float64(r.share)
        ds[k] = sim
    end
    get(out, "linearization", false) === true && (ds["homotopy_linearization"] = true)
    get(out, "marginal", false) === true && (ds["homotopy_marginal_linearization"] = true)
    ds
end

"Stores a solver outcome in oo_ as perfect_foresight_solver.m does."
function _pfo_store!(oo::MStruct, out, m::Model, exo_t::Bool=true)
    ds = get(oo, "deterministic_simulation", MStruct())
    ds["status"] = out["status"] === true
    ds["error"] = Float64(out["maxerror"])
    ds["homotopy_completion_share"] = Float64(out["share"])
    ds["homotopy_iterations"] = Float64(out["homotopy_iterations"])
    out["iterations"] === nothing || (ds["iterations"] = Float64(out["iterations"]))
    _pf_store_sims!(ds, out)
    oo["deterministic_simulation"] = ds
    oo["endo_simul"] = Matrix{Float64}(out["endo"])
    if out["status"] === true
        out["recompute"] === true && (oo["steady_state"] = _col(out["ss"]))
        get(out, "cp", false) === true && (oo["exo_simul"] = Matrix{Float64}(permutedims(out["exo"])))
    else
        oo["exo_simul"] = Matrix{Float64}(permutedims(out["exo"]))
        oo["steady_state"] = _col(out["ss"])
        oo["exo_steady_state"] = _col(out["xss"])
    end
    nothing
end

function _pfo_solve!(m::Model, O::MStruct, oo::MStruct, params)
    T = _pfo_periods(O)
    o = _pfo_options(m, O, false)
    lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
    rows = lag + T + lead
    (haskey(oo, "endo_simul") && haskey(oo, "exo_simul")) || merr("perfect_foresight_solver: oo_.endo_simul and oo_.exo_simul are not set (run perfect_foresight_setup first)")
    endo, exo = Matrix{Float64}(farr(oo["endo_simul"])), Matrix{Float64}(permutedims(farr(oo["exo_simul"])))
    size(endo) == (m.n_endo, rows) ||
        merr("perfect_foresight_solver: oo_.endo_simul has size $(size(endo)), expected ($(m.n_endo), $rows) for options_.periods = $T")
    size(exo) == (m.n_exo, rows) ||
        merr("perfect_foresight_solver: oo_.exo_simul has size $(reverse(size(exo))), expected ($rows, $(m.n_exo)) for options_.periods = $T")
    ss, xss = _pfo_need(oo, "steady_state", "perfect_foresight_solver"), _pfo_vec(oo, "exo_steady_state")
    xss === nothing && (xss = zeros(m.n_exo))
    ss0, xss0 = _pfo_vec(oo, "initial_steady_state"), _pfo_vec(oo, "initial_exo_steady_state")
    (ss0 === nothing) == (xss0 === nothing) || (ss0 === nothing ? (xss0 = nothing) : (xss0 = copy(xss)))
    rws = _pf_replay(m, params, nothing, (), ())
    # perfect_foresight_solver.m: the final steady state is recomputed whenever M_.shock_paths is not empty
    !isempty(rws.sblocks) && m.info["maximum_lead"] > 0 && (o["simul.endval_steady"] = true)
    sim = PFSim(m, params, o, endo, exo, ss, xss, ss0, xss0, false)
    sim.cp = _pf_cp_by_period(m, rws, T)
    out = _pf_solve(sim, T)
    _pfo_store!(oo, out, m)
    out["solver"] = sim.solver
    out
end

# ---------------------------------------------------------------------------------------------- expectation errors
"""
oo_.pfwee.controlled_paths_by_period: a `periods x periods` struct array (real time x informational time) of exogenize_id,
endogenize_id, values and learnt_in; every element is stored, an empty one with 0x0 fields (setup.m's `struct(..., cell(periods, periods))`).
"""
function _pf_cp_grid(cps::Vector, T::Int)
    g = Matrix{MStruct}(undef, T, T)
    fld(v) = isempty(v) ? zeros(0, 0) : reshape(Float64.(v), 1, :)
    for q in 1:T, p in 1:T
        c = cps[q] === nothing ? PFCP() : cps[q][p]
        e = MStruct()
        e["exogenize_id"] = fld(c.exo_ids); e["endogenize_id"] = fld(c.endo_ids); e["values"] = fld(c.values); e["learnt_in"] = fld(c.learnt_in)
        g[p, q] = e
    end
    g
end

"The solver's view of the grid (`cps[info_period][real_period]`), `nothing` when no element endogenizes anything."
function _pf_cp_from_grid(g)
    (g === nothing || !(g isa AbstractMatrix)) && return nothing
    all(e -> isempty(e["endogenize_id"]), g) && return nothing
    T = size(g, 1)
    [[PFCP(Int.(vec(g[p, q]["exogenize_id"])), Int.(vec(g[p, q]["endogenize_id"])), Float64.(vec(g[p, q]["values"])), Int.(vec(g[p, q]["learnt_in"]))) for p in 1:T] for q in 1:T]
end

"perfect_foresight_with_expectation_errors_setup.m: oo_.pfwee and the initial guess."
function _pfo_pfwee_setup!(m::Model, O::MStruct, oo::MStruct, params)
    T = _pfo_periods(O)
    o = _pfo_options(m, O, true)
    pws = _pfo_workspace(m, oo, params)
    datafile = o["datafile"]
    datafile isa AbstractString && isempty(datafile) && (datafile = nothing)
    shocks, terminal = _pf_pfwee_information(m, pws, T, datafile)
    info = MStruct()
    info["terminal_info"] = terminal
    info["shocks_info"] = shocks
    info["controlled_paths_by_period"] = _pf_cp_grid([_pf_cp_by_period(m, pws, T, ip) for ip in 1:T], T)
    oo["pfwee"] = info
    pws.det_shocks = []                       # the setup command builds the paths without the shocks
    endo, x = _pf_make_paths(m, pws, T)
    oo["endo_simul"] = Matrix{Float64}(endo)
    oo["exo_simul"] = Matrix{Float64}(permutedims(x))
    ds = get(oo, "deterministic_simulation", MStruct())
    haskey(ds, "controlled_paths_by_period") || (ds["controlled_paths_by_period"] = zeros(0, 0))
    oo["deterministic_simulation"] = ds
    oo
end

"perfect_foresight_with_expectation_errors_solver.m on `oo`."
function _pfo_pfwee_solve!(m::Model, O::MStruct, oo::MStruct, params; verbose::Bool=false)
    T = _pfo_periods(O)
    o = _pfo_options(m, O, true)
    lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
    (haskey(oo, "pfwee") && oo["pfwee"] isa MStruct && haskey(oo["pfwee"], "shocks_info")) ||
        merr("perfect_foresight_with_expectation_errors_solver: oo_.pfwee is not set (run perfect_foresight_with_expectation_errors_setup first)")
    shocks, terminal = oo["pfwee"]["shocks_info"], oo["pfwee"]["terminal_info"]
    size(terminal) == (m.n_exo, T) ||
        merr("perfect_foresight_with_expectation_errors_solver: oo_.pfwee was built for another number of periods than options_.periods = $T")
    const_len = o["pfwee.constant_simulation_length"]
    endo_simul, exo_simul = Matrix{Float64}(farr(oo["endo_simul"])), Matrix{Float64}(permutedims(farr(oo["exo_simul"])))
    size(endo_simul, 2) == lag + T + lead && size(exo_simul, 2) == lag + T + lead ||
        merr("perfect_foresight_with_expectation_errors_solver: oo_.endo_simul or oo_.exo_simul does not have maximum_lag + periods + maximum_lead rows")
    lead > 0 && (o["simul.endval_steady"] = true)
    ss = _pfo_need(oo, "steady_state", "perfect_foresight_with_expectation_errors_solver")
    xss = _pfo_vec(oo, "exo_steady_state")
    xss === nothing && (xss = zeros(m.n_exo))
    ss0, xss0 = _pfo_vec(oo, "initial_steady_state"), _pfo_vec(oo, "initial_exo_steady_state")
    if ss0 === nothing || xss0 === nothing
        ss0, xss0 = copy(ss), copy(xss)
        oo["initial_steady_state"] = _col(ss0)
        oo["initial_exo_steady_state"] = _col(xss0)
    end
    cps = _pf_cp_from_grid(oo["pfwee"]["controlled_paths_by_period"])
    cps === nothing || (const_len && merr("Options constant_simulation_length is incompatible with perfect_foresight_controlled_paths or shock_paths+exogenize block"))
    info_period, increment, share0 = 1, 0, nothing
    out = nothing
    prevraw = nothing
    while info_period <= T
        p = info_period - 1
        xss = terminal[:, info_period]
        if const_len && increment > 0
            endo_simul = hcat(endo_simul, repeat(ss, 1, increment))
            exo_simul = hcat(exo_simul, fill(NaN, m.n_exo, increment))
        end
        endo = endo_simul[:, p+1:end]
        exo = exo_simul[:, p+1:end]
        sim_length = const_len ? T : T - p
        known = T - p
        exo[:, lag+1:lag+known] = shocks[:, info_period:T, info_period]
        exo[:, lag+known+1:end] .= xss
        sim = PFSim(m, params, o, endo, exo, ss, xss, ss0, xss0, verbose)
        cps === nothing || (sim.cp = cps[info_period][info_period:end])
        if info_period > 1 && share0 !== nothing && share0 < 1 && o["simul.homotopy_marginal_linearization_fallback"] > 0 && prevraw !== nothing
            sim.prev = (sim1=(endo=prevraw["sim1"].endo[:, increment+1:end], exo=prevraw["sim1"].exo[:, increment+1:end], share=prevraw["sim1"].share),
                        sim2=(endo=prevraw["sim2"].endo[:, increment+1:end], exo=prevraw["sim2"].exo[:, increment+1:end], share=prevraw["sim2"].share))
        end
        out = _pf_solve(sim, sim_length)
        out["solver"] = sim.solver
        if !out["status"]
            throw(PerfectForesightError("perfect_foresight_with_expectation_errors_solver: failed to compute the solution " *
                                        "for information available at period $info_period", out))
        end
        prevraw = haskey(out, "sim1") && haskey(out, "sim2") ? out : nothing
        if share0 === nothing
            share0 = out["share"]
            o["simul.homotopy_max_completion_share"] = share0
        elseif out["share"] != share0
            throw(PerfectForesightError("could not find a solution for information available at period $info_period " *
                                        "with the same homotopy completion share as period 1"))
        end
        ss = out["ss"]
        endo_simul[:, p+1:end] = out["endo"]
        exo_simul[:, p+1:end] = out["exo"]
        increment = 1
        while info_period + increment <= T && terminal[:, info_period] == terminal[:, info_period+increment] &&
              isequal(shocks[:, info_period+increment:T, info_period], shocks[:, info_period+increment:T, info_period+increment]) &&
              (cps === nothing || cps[info_period][info_period+increment:end] == cps[info_period+increment][info_period+increment:end])
            increment += 1
        end
        info_period += increment
    end
    out["endo"], out["exo"] = endo_simul, exo_simul
    _pfo_store!(oo, out, m)
    oo["endo_simul"] = Matrix{Float64}(endo_simul)
    oo["exo_simul"] = Matrix{Float64}(permutedims(exo_simul))
    oo["steady_state"] = _col(ss)
    oo["exo_steady_state"] = _col(xss)
    out
end

# ---------------------------------------------------------------------------------------------- MATLAB entry points
function _pfo_args(I, a, name)
    _nargs(a, 3, 4, name)
    ws = _pfo_ws(I)
    oo = a[3]
    oo isa MStruct || merr("$name: the third argument must be oo_")
    ws, deepcopy(oo), _pfo_options_struct(ws, a[2]), _pfo_params(ws.model, a[1])
end

function _register_pf_functions!()
    bi!("make_ex_") do I, a, nout
        ws, oo, O, params = _pfo_args(I, a, "make_ex_")
        Any[_pfo_make_paths!(ws.model, O, oo, params; ex=true, y=false)]
    end
    bi!("make_y_") do I, a, nout
        ws, oo, O, params = _pfo_args(I, a, "make_y_")
        Any[_pfo_make_paths!(ws.model, O, oo, params; ex=false, y=true)]
    end
    bi!("perfect_foresight_setup") do I, a, nout
        ws, oo, O, params = _pfo_args(I, a, "perfect_foresight_setup")
        Any[_pfo_setup!(ws.model, O, oo, params)]
    end
    bi!("perfect_foresight_solver") do I, a, nout
        length(a) > 3 && throw(Unsupported("perfect_foresight_solver with the marginal_linearization_previous_raw_sims argument", "feature"))
        ws, oo, O, params = _pfo_args(I, a, "perfect_foresight_solver")
        _pfo_solve!(ws.model, O, oo, params)
        nout > 1 ? Any[oo, _simulated_dseries(ws, oo)] : Any[oo]       # ts = construct_simulation_dseries(oo_, M_, first_simulation_period)
    end
    bi!("perfect_foresight_with_expectation_errors_setup") do I, a, nout
        ws, oo, O, params = _pfo_args(I, a, "perfect_foresight_with_expectation_errors_setup")
        Any[_pfo_pfwee_setup!(ws.model, O, oo, params)]
    end
    bi!("perfect_foresight_with_expectation_errors_solver") do I, a, nout
        nout > 1 && throw(Unsupported("perfect_foresight_with_expectation_errors_solver with a second output (the dseries of the simulation)", "feature"))
        ws, oo, O, params = _pfo_args(I, a, "perfect_foresight_with_expectation_errors_solver")
        try
            _pfo_pfwee_solve!(ws.model, O, oo, params)
        catch e
            e isa PerfectForesightError && merr(e.msg)
            rethrow()
        end
        Any[oo]
    end
    bi!("evaluate_steady_state") do I, a, nout
        _nargs(a, 4, 5, "evaluate_steady_state")
        ws = _pfo_ws(I)
        m = ws.model
        size(farr(a[1]), 2) > 1 && merr("ys_init must be a column-vector")
        size(farr(a[2]), 2) > 1 && merr("exo_ss must be a column-vector")
        guess = Float64.(vec(farr(a[1])))
        length(guess) == m.n_endo || merr("evaluate_steady_state: ys_init has $(length(guess)) elements, the model has $(m.n_endo) endogenous variables")
        x = Float64.(vec(farr(a[2])))
        params = _pfo_params(m, a[3])
        ys, p, info = try
            ys, p = _pf_steady(m, params, guess, x; tol=DYNARE_TOLF, check=true)
            ys, p, 0.0
        catch e
            e isa Union{SteadyStateError,ModelError} || rethrow()
            guess, params, 20.0
        end
        Any[ret(_col(ys)), ret(_col(p)), info][1:max(nout, 1)]
    end
    bi!("k_order_welfare") do I, a, nout
        # W = k_order_welfare(dr, M_, options_): Dynare 7.2's MEX file (the derivatives W_0 ... W_order of the conditional welfare of a
        # Ramsey model) at the steady state dr.ys, the parameters of the M_ passed and its options_ (order, pruning)
        _nargs(a, 3, 3, "k_order_welfare")
        ws = _pfo_ws(I)
        m = ws.model
        (a[1] isa MStruct && haskey(a[1], "ys")) || merr("k_order_welfare: the first argument must be the decision rule structure (dr.ys is missing)")
        a[2] isa MStruct || merr("k_order_welfare: M_ must be a struct")
        Ost = a[3]
        optv(k, d) = (Ost isa MStruct && haskey(Ost, k) && !(Ost[k] isa AbstractArray && isempty(Ost[k]))) ? Ost[k] : d
        ord = optv("order", 2); ord = Int(ord isa AbstractArray ? first(ord) : ord)
        prn = optv("pruning", false); prn = prn isa AbstractArray ? first(prn) != 0 : (prn == true || prn == 1)
        W = try
            k_order_welfare(m; order=ord, ys=Float64.(vec(farr(a[1]["ys"]))), params=_pfo_params(m, a[2]), pruning=prn,
                            Sigma_e=Matrix{Float64}(farr(a[2]["Sigma_e"])), replicate_dynare_bugs=_optb(ws, "replicate_dynare_bugs", false))
        catch e
            e isa KOrderError ? merr(e.msg) : rethrow()
        end
        S = MStruct()
        for i in 0:ord
            S["W_$i"] = W["W_$i"]
        end
        Any[S]
    end
    for kind in ("static", "dynamic")
        bi!("print_bytecode_$(kind)_model") do I, a, nout
            isempty(a) || merr("Invalid call to print_bytecode_$(kind)_model")
            ws = _pfo_ws(I)
            m = ws.model
            if !uses_bytecode(m)
                println("You have to use bytecode option in model command to use print_bytecode_$(kind)_model")
                return Any[]
            end
            ss = Float64.(vec(farr(ws.oo_.steady_state)))
            exo = Float64.(vec(farr(ws.oo_.exo_steady_state)))
            try
                bytecode_print_model(m, kind, ss, exo, copy(m.params))
            catch e
                e isa BytecodeError && throw(Unsupported(e.msg, "feature"))
                rethrow()
            end
            Any[]
        end
    end
    bi!("resol") do I, a, nout
        # [dr, info, params] = resol(check_flag, M_, options_, dr, ys, exo_steady_state, exo_det_steady_state): the first-order rules
        # at the parameters of the M_ passed, with the steady state evaluated there (resol.m line 75); dr.ys is that steady state
        _nargs(a, 6, 7, "resol")
        ws = _pfo_ws(I)
        m = ws.model
        a[2] isa MStruct || throw(Unsupported("resol: M_ must be a struct", "function"))
        Ost = a[3]
        optv(k, d) = (Ost isa MStruct && haskey(Ost, k) && !(Ost[k] isa AbstractArray && isempty(Ost[k]))) ? Ost[k] : d
        ord = optv("order", 1)
        ord = ord isa AbstractArray ? first(ord) : ord
        Int(ord) == 1 || throw(Unsupported("resol at order $(Int(ord)) is not supported (only order 1)", "function"))
        loglin = optv("loglinear", _optb(ws, "loglinear", false))      # options_.loglinear (resol.m / stochastic_solvers.m)
        loglin = loglin isa AbstractArray ? first(loglin) != 0 : (loglin == true || loglin == 1)
        params = _pfo_params(m, a[2])
        guess = Float64.(vec(farr(a[5])))
        length(guess) == m.n_endo || (guess = Float64.(vec(farr(ws.oo_.steady_state))))
        x = Float64.(vec(farr(a[6])))
        length(x) == m.n_exo || (x = zeros(m.n_exo))
        local ys, p, sol
        try
            ys, p = _pf_steady(m, params, guess, x; tol=DYNARE_TOLF, check=true)
            sol = first_order(m; ys=ys, params=p, loglinear=loglin, reduction=nothing)
        catch e
            e isa BlanchardKahnError && return Any[a[4], 3.0, ret(_col(params))][1:max(nout, 1)]
            e isa Union{SteadyStateError,LoglinearError} && merr("resol: $(e.msg)")
            rethrow()
        end
        tmp = MStruct()
        drd = as_dr(sol)
        loglin && (drd["ys"] = sol.steady_state)          # resol.m: dr.ys stays in levels, ghx/ghu are converted
        _store_dr!(tmp, drd, m.n_endo; sol=sol)
        isempty(sol.eigenvalues) || (tmp.dr.eigval = _eigcol(sol.eigenvalues))
        old = a[4]
        if old isa MStruct
            for k in ("restrict_var_list", "restrict_columns")
                haskey(old, k) && (tmp.dr[k] = old[k])
            end
        end
        Any[tmp.dr, 0.0, ret(_col(p))][1:max(nout, 1)]
    end
    nothing
end
_register_pf_functions!()
