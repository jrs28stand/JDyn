# Deterministic (perfect foresight) simulation: port of pydyn/perfect_foresight.py, which ports parts of
# Dynare 7.2 (matlab/perfect-foresight-models/*.m, matlab/lmmcp/lmmcp.m and the preprocessor's handling of
# initval, endval, histval, shocks and mshocks). See NOTICE.md for provenance.
#
# `perfect_foresight(m)` does what `perfect_foresight_setup` followed by `perfect_foresight_solver` do in
# Dynare (or the `perfect_foresight_with_expectation_errors` pair when the .mod file uses it), reading
# initial and terminal conditions, shocks and options from the .mod file:
#
# * initval, endval, steady, histval, shocks, mshocks, shocks(learnt_in=...), endval(learnt_in=...) are
#   replayed in the order of the file, so that oo_.steady_state, oo_.exo_steady_state and
#   oo_.initial_steady_state at perfect_foresight_setup are reproduced. Without `steady` after `initval`
#   the path starts from (and, without `endval`, ends at) the values written in `initval`.
# * Solvers: Newton on the stacked system with a sparse LU factorisation (Dynare's `sim1`), one linear
#   solve for model(linear) / linear_approximation, period-by-period solvers for purely backward, purely
#   forward and static models, Dynare 7's homotopy on the size of the shocks with its two linearization
#   fallbacks, and the LMMCP algorithm of Kanzow and Petra for models with complementarity conditions.
#
# Layout of the result: `endo_simul` is Dynare's oo_.endo_simul, n_endo x (maximum_lag + periods +
# maximum_lead): with lags and leads column 1 is the initial condition (period 0), columns 2 .. periods+1
# the simulation, the last the terminal condition; a model without lags has no initial column, a model
# without leads no terminal column. `exo_simul` is Dynare's oo_.exo_simul (same number of rows, one column
# per exogenous variable). Leads and lags beyond one period are carried by the auxiliary variables the
# preprocessor adds (extra rows of endo_simul), as in Dynare.


"Raised when no solution is found; `result` holds the last iterate (status false)."
struct PerfectForesightError <: Exception
    msg::String
    result::Any
end
PerfectForesightError(msg::AbstractString) = PerfectForesightError(String(msg), nothing)
Base.showerror(io::IO, e::PerfectForesightError) = print(io, "PerfectForesightError: ", e.msg)

"""
Outcome of a deterministic simulation. `endo_simul` (n_endo x rows) and `exo_simul` (rows x n_exo) are
Dynare's oo_.endo_simul and oo_.exo_simul; `iterations`, `max_residual` and `status` are
oo_.deterministic_simulation.iterations, .error and .status. `res["k"]` is the path of a variable over
all columns of `endo_simul` (or of an exogenous variable).
"""
mutable struct PerfectForesightResult
    endo_simul::Matrix{Float64}
    exo_simul::Matrix{Float64}
    iterations::Int
    max_residual::Float64
    status::Bool
    endo_names::Vector{String}
    exo_names::Vector{String}
    periods::Int
    maximum_lag::Int
    maximum_lead::Int
    steady_state::Vector{Float64}                          # oo_.steady_state (terminal)
    initial_steady_state::Union{Nothing,Vector{Float64}}   # oo_.initial_steady_state (nothing without endval)
    exo_steady_state::Vector{Float64}
    initial_exo_steady_state::Union{Nothing,Vector{Float64}}
    params::Vector{Float64}
    homotopy_completion_share::Float64
    homotopy_iterations::Int
    homotopy_linearization::Bool
    homotopy_marginal_linearization::Bool
    solver::String
    info::Dict{String,Any}
end

function Base.getindex(r::PerfectForesightResult, name::AbstractString)
    i = findfirst(==(name), r.endo_names)
    i !== nothing && return r.endo_simul[i, :]
    j = findfirst(==(name), r.exo_names)
    j !== nothing && return r.exo_simul[:, j]
    throw(KeyError(name))
end

function Base.show(io::IO, r::PerfectForesightResult)
    print(io, "PerfectForesightResult(", r.status ? "solved" : "FAILED", ", ", r.periods, " periods, solver ", r.solver,
          ", ", r.iterations, " iterations, max residual ", @sprintf("%.3g", r.max_residual), ")")
end

"""
    paths(res; deviation=nothing, exo=false, simulation_only=false) -> Dict(name => vector)

Paths of the variables: levels, or deviations from the `:initial` or `:terminal` steady state
(Dynare's oo_.initial_steady_state / oo_.steady_state; without `endval` both are the same).
`simulation_only` drops the initial and terminal columns.
"""
function paths(r::PerfectForesightResult; deviation=nothing, exo::Bool=false, simulation_only::Bool=false)
    deviation in (nothing, :initial, :terminal) || throw(ArgumentError("deviation must be nothing, :initial or :terminal"))
    cols = simulation_only ? (r.maximum_lag+1:r.maximum_lag+r.periods) : (1:size(r.endo_simul, 2))
    base = zeros(length(r.endo_names)); bx = zeros(length(r.exo_names))
    if deviation !== nothing
        initial = deviation === :initial && r.initial_steady_state !== nothing
        base = initial ? r.initial_steady_state : r.steady_state
        bx = initial ? r.initial_exo_steady_state : r.exo_steady_state
    end
    out = Dict{String,Vector{Float64}}()
    for (i, v) in enumerate(r.endo_names)
        out[v] = r.endo_simul[i, cols] .- base[i]
    end
    if exo
        for (j, v) in enumerate(r.exo_names)
            out[v] = r.exo_simul[cols, j] .- bx[j]
        end
    end
    out
end

# ------------------------------------------------------------------------------------------ options
const PF_SOLVER_KEYS = Dict("solve_algo" => "solve_algo", "tolf" => "dynatol.f", "tolx" => "dynatol.x", "maxit" => "simul.maxit",
    "stack_solve_algo" => "stack_solve_algo", "no_homotopy" => "no_homotopy",
    "linear_approximation" => "linear_approximation", "endogenous_terminal_period" => "endogenous_terminal_period",
    "lmmcp" => "lmmcp.status", "homotopy_initial_step_size" => "simul.homotopy_initial_step_size",
    "homotopy_min_step_size" => "simul.homotopy_min_step_size",
    "homotopy_step_size_increase_success_count" => "simul.homotopy_step_size_increase_success_count",
    "homotopy_max_completion_share" => "simul.homotopy_max_completion_share",
    "homotopy_linearization_fallback" => "simul.homotopy_linearization_fallback",
    "homotopy_marginal_linearization_fallback" => "simul.homotopy_marginal_linearization_fallback",
    "homotopy_exclude_varexo" => "simul.homotopy_exclude_varexo", "steady_tolf" => "simul.steady_tolf",
    "steady_solve_algo" => "simul.steady_solve_algo", "steady_tolx" => "simul.steady_tolx", "steady_maxit" => "simul.steady_maxit",
    "constant_simulation_length" => "pfwee.constant_simulation_length", "noprint" => "noprint",
    "robust_lin_solve" => "simul.robust_lin_solve", "allow_nonfinite_values" => "simul.allow_nonfinite_values",
    "check_jacobian_singularity" => "simul.check_jacobian_singularity",
    "markowitz" => "markowitz", "minimal_solving_periods" => "minimal_solving_periods", "steady_markowitz" => "simul.steady_markowitz",
    "preconditioner" => "simul.preconditioner", "iter_tol" => "simul.iter_tol", "iter_maxit" => "simul.iter_maxit",
    "gmres_restart" => "simul.gmres_restart", "block_diagonal_lu_maxlu" => "simul.block_diagonal_lu_maxlu",
    "block_diagonal_lu_nperiods" => "simul.block_diagonal_lu_nperiods", "block_diagonal_lu_nlu" => "simul.block_diagonal_lu_nlu",
    "block_diagonal_lu_relu" => "simul.block_diagonal_lu_relu")
const PF_SETUP_KEYS = Dict("periods" => "periods", "endval_steady" => "simul.endval_steady",
    "endval_steady_nocheck" => "simul.endval_steady_nocheck", "datafile" => "datafile")
const PF_DEFAULTS = Dict{String,Any}("dynatol.f" => nothing, "dynatol.x" => 1e-5, "simul.maxit" => 50,
    "stack_solve_algo" => 0, "no_homotopy" => false, "linear_approximation" => false,
    "endogenous_terminal_period" => false, "lmmcp.status" => false, "simul.homotopy_initial_step_size" => 1.0,
    "simul.homotopy_min_step_size" => 1e-3, "simul.homotopy_step_size_increase_success_count" => 3,
    "simul.homotopy_max_completion_share" => 1.0, "simul.homotopy_linearization_fallback" => false,
    "simul.homotopy_marginal_linearization_fallback" => 0.0, "simul.homotopy_exclude_varexo" => String[],
    "simul.steady_tolf" => nothing, "simul.steady_solve_algo" => 4, "simul.steady_tolx" => nothing, "simul.steady_maxit" => 50,
    "pfwee.constant_simulation_length" => false, "noprint" => false,
    "simul.robust_lin_solve" => false, "simul.allow_nonfinite_values" => false,
    "markowitz" => nothing, "minimal_solving_periods" => nothing, "simul.steady_markowitz" => nothing,
    "simul.preconditioner" => "first_iter_lu", "simul.iter_tol" => nothing, "simul.iter_maxit" => 500, "simul.gmres_restart" => 100,
    "simul.block_diagonal_lu_maxlu" => 20000, "simul.block_diagonal_lu_nperiods" => 0, "simul.block_diagonal_lu_nlu" => 0,
    "simul.block_diagonal_lu_relu" => 0.5, "simul.incomplete_lu" => SIMUL_ILU, "simul.check_jacobian_singularity" => false,
    "periods" => nothing, "simul.first_simulation_period" => nothing, "simul.last_simulation_period" => nothing, "simul.endval_steady" => false, "simul.endval_steady_nocheck" => false, "datafile" => nothing)
"Dynare's default tolerance on the residuals of a perfect foresight simulation (options_.dynatol.f)."
const PF_DEFAULT_TOLF = 1e-5
const PF_NOTES = Dict("markowitz" => "markowitz only matters for Dynare's bytecode solvers",
    "minimal_solving_periods" => "minimal_solving_periods only matters for Dynare's bytecode solvers",
    "simul.steady_markowitz" => "steady_markowitz only matters for Dynare's bytecode solvers")

_pf_statement_options(m::Model, name) = (out = Dict{String,Any}(); for st in executed(m)
    st["statementName"] == name && (out = Dict{String,Any}(String(k) => _in_force(m, String(k), v) for (k, v) in get_or(st, "options", Dict{String,Any}()))); end;
    filter(kv -> last(kv) !== nothing, out))

_pf_bool(v) = v === true || (v isa Number && v != 0) || (v isa AbstractString && lowercase(v) in ("true", "1"))
_pf_float(v) = v isa Real ? Float64(v) : v isa AbstractString ? parse(Float64, v) : throw(ArgumentError("expected a number, got $(repr(v))"))

function _pf_resolve_options(m::Model, pfwee::Bool, kw)
    names = pfwee ? ("perfect_foresight_with_expectation_errors_setup", "perfect_foresight_with_expectation_errors_solver") :
                    ("perfect_foresight_setup", "perfect_foresight_solver")
    setup, solver = (_pf_statement_options(m, n) for n in names)
    o = copy(PF_DEFAULTS)
    for (k, v) in setup; haskey(PF_DEFAULTS, k) && (o[k] = v); end
    for (k, v) in solver; haskey(PF_DEFAULTS, k) && (o[k] = v); end
    given = Set{String}(union(keys(setup), keys(solver)))
    for (k, v) in kw
        key = get(PF_SOLVER_KEYS, String(k), get(PF_SETUP_KEYS, String(k), nothing))
        key === nothing && throw(ArgumentError("perfect_foresight() got an unexpected keyword argument '$k'"))
        if v !== nothing
            o[key] = v
            push!(given, key)
        end
    end
    # options_.solve_algo as perfect_foresight_solver(solve_algo=...) or the file's options_.solve_algo sets it: read by the MEX file and by
    # dynare_solve in sim1_purely_backward/forward/static.m
    let sa0 = get(m.matlab_options, "solve_algo", nothing)
        sa0 isa Real && sa0 != 10 && (o["solve_algo"] = Int(sa0))
    end
    for src in (setup, solver)
        haskey(src, "solve_algo") && (o["solve_algo"] = Int(_pf_float(src["solve_algo"])))
    end
    # the driver passes options_.solve_algo as it stands at this statement (a keyword): it wins over the model-level merge of the file's statements
    # (last statement wins there), which would otherwise give the first of several solver statements the options of the last
    for (k, v) in kw
        String(k) == "solve_algo" && v !== nothing && (o["solve_algo"] = Int(_pf_float(v)))
    end
    sa = get(m.matlab_options, "solve_algo", nothing)          # options_.solve_algo = 10 in the file: lmmcp on the stacked problem
    if sa isa Real && sa == 10
        o["lmmcp.status"] = true
    end                  # solve_algo = 11 (PATH) stays in o["solve_algo"]: dynare_solve.m's error is raised where Dynare reaches it (src/steady.jl)
    # stack_solve_algo=7 with solve_algo=10 is the mixed-complementarity path of solve_stacked_problem.m (lmmcp on the stacked system with the model's
    # complementarity bounds, infinite when it has none)
    _pf_normalize_options!(m, o, given)
    o["replicate_dynare_bugs"], o["bytecode"] = _model_replicate_bugs(m), uses_bytecode(m)          # read by _pf_zero_step
    get(o, "stack_solve_algo", 0) == 7 && get(o, "solve_algo", 4) == 10 && (o["lmmcp.status"] = true)
    for (st, src) in zip(names, (setup, solver))
        notes = ["$k ($(PF_NOTES[k]))" for k in keys(src) if haskey(PF_NOTES, k) && !(uses_bytecode(m) && k in ("solve_algo", "markowitz", "minimal_solving_periods", "simul.steady_markowitz"))]
        # solve_algo is dynare_solve's: it counts with stack_solve_algo=7, solve_algo=10 (lmmcp), block and bytecode models and models without leads or without lags
        haskey(src, "solve_algo") && get(o, "stack_solve_algo", 0) != 7 && get(o, "solve_algo", 4) != 10 && !uses_bytecode(m) && !uses_block(m) &&
            m.info["maximum_endo_lead"] > 0 && m.info["maximum_endo_lag"] > 0 &&
            push!(notes, "solve_algo (the stacked system is not solved with dynare_solve, in Dynare either; stack_solve_algo=7 does)")
        other = sort([k for k in keys(src) if !haskey(PF_DEFAULTS, k) && !haskey(PF_NOTES, k) && !(k in COSMETIC) && !(k in ("stack_solve_algo", "solve_algo"))])
        isempty(notes) && isempty(other) ||
            warn_once(m, "perfect_foresight does not act on these $st options from the .mod file: " * join(vcat(sort(notes), other), "; "))
    end
    o
end

"Types and checks of the options of the perfect foresight commands (`given`: the keys the user set)."
function _pf_normalize_options!(m::Model, o, given)
    excl = o["simul.homotopy_exclude_varexo"]
    excl isa AbstractDict && (excl = get(excl, "symbol_list", String[]))
    o["simul.homotopy_exclude_varexo"] = excl isa AbstractString ? [String(excl)] : String[String(x) for x in something(excl, String[])]
    o["dynatol.f"] = o["dynatol.f"] === nothing ? PF_DEFAULT_TOLF : _pf_float(o["dynatol.f"])
    o["dynatol.x"] = _pf_float(o["dynatol.x"])
    o["simul.maxit"] = Int(_pf_float(o["simul.maxit"]))
    for k in ("simul.homotopy_initial_step_size", "simul.homotopy_min_step_size", "simul.homotopy_max_completion_share")
        o[k] = _pf_float(o[k])
    end
    marg = o["simul.homotopy_marginal_linearization_fallback"]
    o["simul.homotopy_marginal_linearization_fallback"] = marg === true ? 0.01 : marg === false || marg === nothing ? 0.0 : _pf_float(marg)
    for k in ("no_homotopy", "linear_approximation", "endogenous_terminal_period", "lmmcp.status", "simul.homotopy_linearization_fallback",
              "pfwee.constant_simulation_length", "simul.endval_steady", "simul.endval_steady_nocheck",
              "simul.robust_lin_solve", "simul.allow_nonfinite_values", "simul.check_jacobian_singularity")
        o[k] = _pf_bool(o[k])
    end
    o["simul.homotopy_step_size_increase_success_count"] = Int(_pf_float(o["simul.homotopy_step_size_increase_success_count"]))
    # options_.markowitz, options_.minimal_solving_periods and options_.simul.steady_markowitz: Dynare's bytecode MEX file reads them
    for (k, d) in (("markowitz", BYTECODE_DEFAULT_MARKOWITZ), ("minimal_solving_periods", BYTECODE_DEFAULT_MINIMAL_SOLVING_PERIODS))
        if o[k] === nothing
            v = get(m.matlab_options, k, nothing)
            o[k] = v === nothing ? d : try; Float64(scalar(v, "options_.$k")); catch; d; end
        end
        o[k] = _pf_float(o[k])
    end
    o["simul.steady_markowitz"] = o["simul.steady_markowitz"] === nothing ? BYTECODE_DEFAULT_MARKOWITZ : _pf_float(o["simul.steady_markowitz"])
    for k in ("simul.iter_maxit", "simul.gmres_restart", "simul.block_diagonal_lu_maxlu", "simul.block_diagonal_lu_nperiods",
              "simul.block_diagonal_lu_nlu", "simul.block_diagonal_lu_relu")
        o[k] = _pf_float(o[k])
    end
    o["simul.iter_tol"] === nothing || (o["simul.iter_tol"] = _pf_float(o["simul.iter_tol"]))
    o["simul.preconditioner"] = strip(String(o["simul.preconditioner"]), ['\'', '"'])
    o["simul.incomplete_lu"] = o["simul.preconditioner"] == "incomplete_lu" ? _line_ilu(m, "simul.incomplete_lu", SIMUL_ILU) : SIMUL_ILU
    algo = Int(_pf_float(o["stack_solve_algo"]))
    o["stack_solve_algo"] = algo
    if "stack_solve_algo" in given
        0 <= algo <= 10 || throw(ArgumentError("stack_solve_algo must be between 0 and 10"))
        uses_bytecode(m) || !(algo in (2, 3)) || warn_once(m, "stack_solve_algo=$algo: JDyn solves the linear systems of Newton's method with its own preconditioned " *
            (algo == 2 ? "GMRES" : "BiCGStab") * " (preconditioner $(o["simul.preconditioner"])), not Octave's gmres.m/bicgstab.m and ilu; the iterates differ slightly from Dynare's, the solution agrees within dynatol.f" *
            (o["simul.preconditioner"] == "incomplete_lu" ?
                (o["simul.incomplete_lu"].type == "nofill" ? "; incomplete_lu with type nofill is Octave's ILU(0)" :
                 "; incomplete_lu with type ilutp is a UMFPACK LU factorisation with the entries of L and U below droptol=$(o["simul.incomplete_lu"].droptol) dropped, not Octave's ilu, which has no Julia counterpart") : ""))
    end
    o
end

"Argument checks of perfect_foresight_solver.m."
function _pf_check_homotopy_options(o)
    init, mn, mx = o["simul.homotopy_initial_step_size"], o["simul.homotopy_min_step_size"], o["simul.homotopy_max_completion_share"]
    lin, marg = o["simul.homotopy_linearization_fallback"], o["simul.homotopy_marginal_linearization_fallback"]
    if o["no_homotopy"] && (init != 1 || mx != 1 || lin || marg != 0)
        throw(ArgumentError("the no_homotopy option is incompatible with homotopy_initial_step_size, homotopy_max_completion_share, " *
                            "homotopy_linearization_fallback and homotopy_marginal_linearization_fallback"))
    end
    for (nm, v) in (("homotopy_initial_step_size", init), ("homotopy_min_step_size", mn), ("homotopy_max_completion_share", mx),
                    ("homotopy_marginal_linearization_fallback", marg))
        0 <= v <= 1 || throw(ArgumentError("$nm must be in the [0,1] interval"))
    end
    init >= mn || throw(ArgumentError("homotopy_initial_step_size must be greater than or equal to homotopy_min_step_size"))
    (lin && marg > 0) && throw(ArgumentError("homotopy_linearization_fallback and homotopy_marginal_linearization_fallback cannot be used together"))
    (mx < 1 && !lin && marg == 0) && throw(ArgumentError("homotopy_max_completion_share is less than 1, so " *
        "homotopy_linearization_fallback or homotopy_marginal_linearization_fallback must also be given"))
end

# ------------------------------------------------------------------------------------------ setup
"What Dynare holds when perfect_foresight_setup runs (the oo_ and M_ fields it uses)."
mutable struct PFWorkspace
    params::Vector{Float64}
    ss::Vector{Float64}                       # oo_.steady_state
    xss::Vector{Float64}                      # oo_.exo_steady_state
    ss0::Union{Nothing,Vector{Float64}}       # oo_.initial_steady_state
    xss0::Union{Nothing,Vector{Float64}}
    det_shocks::Vector{Tuple{Int,Int,Int,Float64,String}}     # (exo, first period, last period, value, type)
    learnt_shocks::Vector{Dict{String,Any}}                   # learnt_in, exo, p1, p2, type, value
    learnt_endval::Vector{Dict{String,Any}}                   # learnt_in, exo, type, value
    endo_histval::Union{Nothing,Vector{Float64}}
    exo_histval::Union{Nothing,Vector{Float64}}
    dirty::Bool                               # values set by initval/endval since the last steady
    pfwee::Bool
    has_setup::Bool
    cpaths::Vector{Any}                       # M_.perfect_foresight_controlled_paths / shock_paths+exogenize: Dicts exogenize_id, endogenize_id, periods, value, learnt_in
    iseries::Any                              # oo_.initval_series: nothing or (data = rows x variables, names, p = periods the selection gives)
    hv::Any                                   # histval_file: nothing or (endo = n_endo x maximum_lag, exo = n_exo x maximum_lag): M_.endo_histval and M_.exo_histval
    sblocks::Vector{Any}                      # M_.shock_paths: the SPEntry of every shock_paths block with expressions (src/shock_paths.jl)
end
PFWorkspace(a, b, c, d, e, f, g, h, i, j, k, l, mm) = PFWorkspace(a, b, c, d, e, f, g, h, i, j, k, l, mm, Any[], nothing, nothing, Any[])

"""
Controlled path of one period (controlled_paths_by_period.m): the endogenous variables held at `values`
(`exo_ids`) and the exogenous variables solved for in their place (`endo_ids`); `learnt_in` per entry.
"""
mutable struct PFCP
    exo_ids::Vector{Int}
    endo_ids::Vector{Int}
    values::Vector{Float64}
    learnt_in::Vector{Int}
end
PFCP() = PFCP(Int[], Int[], Float64[], Int[])
Base.:(==)(a::PFCP, b::PFCP) = a.exo_ids == b.exo_ids && a.endo_ids == b.endo_ids && a.values == b.values && a.learnt_in == b.learnt_in
Base.copy(c::PFCP) = PFCP(copy(c.exo_ids), copy(c.endo_ids), copy(c.values), copy(c.learnt_in))

_pf_is_setup(st) = st["statementName"] in ("perfect_foresight_setup", "perfect_foresight_with_expectation_errors_setup")

"Time (frequency, count) of a date literal the preprocessor writes, `dates('2000Q1')`, or nothing."
function _pf_date_literal(v)
    v isa AbstractString || return nothing
    mt = match(r"^\s*dates\('([^']+)'\)\s*$", v)
    mt === nothing && return nothing
    d = string2date(String(mt.captures[1]))
    d === nothing ? nothing : (Int(d[1]), Float64(d[2]))
end

"First simulation period (frequency, time) from the setup statement's options, or nothing; with the number of periods when known."
function _pf_date_context(m::Model)
    first = last = nothing; periods = nothing
    for st in executed(m)
        _pf_is_setup(st) || continue
        o = get_or(st, "options", Dict{String,Any}())
        haskey(o, "simul.first_simulation_period") && (first = _pf_date_literal(o["simul.first_simulation_period"]))
        haskey(o, "simul.last_simulation_period") && (last = _pf_date_literal(o["simul.last_simulation_period"]))
        haskey(o, "periods") && (periods = try Int(_pf_float(o["periods"])) catch; nothing end)
    end
    if first === nothing && last !== nothing && periods !== nothing
        first = (last[1], last[2] - periods + 1)
    end
    (first=first, last=last, periods=periods)
end

function _pf_period(v, what, ctx=nothing)
    lit = _pf_date_literal(v)
    if lit !== nothing
        (ctx === nothing || ctx.first === nothing) &&
            throw(ModelError("$what is given as a date but neither first_simulation_period nor last_simulation_period was passed to perfect_foresight_setup"))
        lit[1] == ctx.first[1] || throw(ModelError("$what $(repr(v)) and first_simulation_period have different frequencies"))
        return Int(lit[2] - ctx.first[2] + 1)
    end
    v isa Integer && return Int(v)
    v isa Real && isinteger(v) && return Int(v)
    v isa AbstractString && occursin(r"^\s*-?\d+\s*$", v) && return parse(Int, v)
    throw(ModelError("$what given as a date or an expression ($(repr(v))): dates are not supported"))
end

"""
Steady state of the model at `x`, from the guess `guess` (variables a `steady_state_model` block does not set start there).
`algo`, `tolx`, `maxit` (create_scenario of perfect_foresight_solver.m: options_.simul.steady_solve_algo, steady_tolx, steady_maxit)
select Dynare's dynare_solve as it is (`asis`).
"""
function _pf_steady(m::Model, params, guess, x; tol=nothing, check=nothing, algo=nothing, tolx=nothing, maxit=nothing, asis=nothing)
    saved = m.initval
    d = Dict{String,Float64}()
    for (i, v) in enumerate(m.endo_names)
        isfinite(guess[i]) && (d[v] = guess[i])
    end
    for (j, v) in enumerate(m.exo_names)
        haskey(saved, v) && (d[v] = saved[v])
    end
    m.initval = d
    try
        return with_logger(NullLogger()) do
            steady_state(m; params=copy(params), guess=copy(guess), exo=Vector{Float64}(x), tol=tol, check=check, algo=algo, tolx=tolx,
                         maxit=maxit, asis=asis)
        end
    finally
        m.initval = saved
    end
end

"An option of initval_file / histval_file that is a number (an observation index) or a date: (:num, n) or (:date, (frequency, time))."
function _hv_opt(v, what, caller)
    v isa AbstractVector && length(v) == 1 && (v = v[1])
    v isa Real && return (:num, v)
    lit = v isa AbstractString ? _pf_date_literal(v) : nothing
    lit === nothing || return (:date, lit)
    v isa AbstractString && occursin(r"^\s*-?\d+\s*$", v) && return (:num, parse(Int, v))
    throw(ModelError("$caller" * "_FILE: Incorrect class for the value of $what option"))
end

"""
dynamic_set_auxiliary_series.m of the preprocessor: the auxiliary variables of leads and lags (types 0 to 3: endogenous and exogenous
lead/lag chains, AUX = x(+1)) and those defined by an equation of the model (differences, expectations, logs, ...) appended to the dseries; Lagrange
multipliers are not rebuilt.
"""
function _hv_set_auxiliary(m::Model, ds::MDseries, caller)
    todo = [a for a in get_or(m.raw, "aux_vars", []) if !(m.endo_names[Int(a["endo_index"])] in ds.name)]
    isempty(todo) && return ds
    defs = Dict{Any,Any}(get(eq, "lhs", nothing) => get(eq, "rhs", nothing) for eq in get_or(m.raw, "model", []) if eq isa AbstractDict)
    auxnames = Set(m.endo_names[Int(a["endo_index"])] for a in todo)
    ds = copy_ds(ds)
    n = size(ds.data, 1)
    while !isempty(todo)
        left = similar(todo, 0)
        for a in todo
            nm = m.endo_names[Int(a["endo_index"])]
            typ = get(a, "type", -1)
            mt = typ in (0, 1, 2, 3) ? match(_PF_SIMPLE_AUX, string(get(a, "orig_expr", ""))) : nothing
            if mt === nothing                                     # diff(y), an expression with a lead or lag, ...: from its equation
                expr = typ == 6 ? nothing : get(defs, nm, nothing)     # all but the Lagrange multipliers
                expr isa AbstractString || throw(ModelError("$(caller)_FILE with the auxiliary variable $nm (type $(typ)) is not implemented (dynamic_set_auxiliary_series)"))
                series = Dict{String,Vector{Float64}}(v => ds.data[:, k] for (k, v) in enumerate(ds.name))
                if any(x -> x.match in auxnames && !haskey(series, x.match), eachmatch(r"[A-Za-z_]\w*", expr))
                    push!(left, a)
                    continue
                end
                ds.data = hcat(ds.data, Float64[_aux_definition_value(m, expr, series, t, n) for t in 1:n])
                push!(ds.name, nm); push!(ds.tex, name2tex(nm)); push!(ds.ops, "")
                continue
            end
            j = findfirst(==(mt.captures[1]), ds.name)
            if j === nothing
                push!(left, a)
                continue
            end
            sh = mt.captures[2] === nothing ? 0 : parse(Int, mt.captures[2])
            col = fill(NaN, n)
            for t in 1:n
                1 <= t + sh <= n && (col[t] = ds.data[t+sh, j])
            end
            ds.data = hcat(ds.data, col)
            push!(ds.name, nm); push!(ds.tex, name2tex(nm)); push!(ds.ops, "")
        end
        length(left) == length(todo) && throw(ModelError("$(caller)_FILE: the auxiliary variable $(m.endo_names[Int(left[1]["endo_index"])]) cannot be built from the data"))
        todo = left
    end
    ds
end

"""
histvalf_initvalf.m (initval_file and histval_file): the dseries selected by the options (a data file, or `series` = a dseries of the MATLAB
workspace; first_obs, last_obs, nobs, first_simulation_period, last_simulation_period as observation numbers or dates) and the number of
simulation periods it gives. Returns `(ds, p, data, names)`.
"""
function _pf_histvalf_initvalf(m::Model, caller, opts)
    cname = caller == "HISTVAL" ? "HISTVAL" : "INITVALF"
    series = nothing
    if get(opts, "series", nothing) !== nothing
        nm = String(opts["series"])
        v = m.session === nothing ? nothing : get(m.session.sc.vars, nm, nothing)
        v isa MDseries || throw(ModelError("$(cname)_FILE: the variable $nm is not a dseries of the MATLAB workspace"))
        series = copy_ds(v)
    end
    (haskey(opts, "filename") && series !== nothing) && throw(ModelError("$(cname)_FILE: you can't use option FILENAME and option SERIES at the same time"))
    (haskey(opts, "filename") && haskey(opts, "datafile")) && throw(ModelError("$(cname)_FILE: you can't use option DATAFILE and option FILENAME at the same time"))
    (haskey(opts, "datafile") && series !== nothing) && throw(ModelError("$(cname)_FILE: you can't use option DATAFILE and option SERIES at the same time"))
    if series === nothing
        file = get(opts, "datafile", get(opts, "filename", nothing))
        file === nothing && throw(ModelError("$(cname)_FILE: no data file given"))
        file = String(file)
        base, ext = splitext(file)
        if isempty(ext)
            cand = [e for e in (".m", ".mat", ".xls", ".xlsx") if isfile(joinpath(m.mod_dir, base * e))]
            isempty(cand) && throw(ModelError("$(cname)_FILE: Can't find datafile: $base.{m,mat,xls,xlsx}"))
            file = base * first(cand)
        end
        allow0 = ALLOW_RANDOM[]; ALLOW_RANDOM[] = true         # reading a file is allowed: the .mod file asks for it
        series = try
            ds_ctor(Interp(m.mod_dir, nothing), Any[file])
        catch e
            e isa Unsupported && throw(ModelError("$(cname)_FILE: " * e.msg))
            e isa MatlabError && throw(ModelError("$(cname)_FILE: " * e.msg))
            rethrow()
        finally
            ALLOW_RANDOM[] = allow0
        end
    end
    miss = String[v for v in vcat(orig_endo_names(m), m.exo_names, exo_det_names(m)) if !(v in series.name)]
    isempty(miss) || throw(ModelError("$(cname)_FILE: some variables are missing: $(join(miss, ", "))"))
    series = _hv_set_auxiliary(m, series, cname)
    ol, oe = Int(get(m.info, "orig_maximum_lag", m.info["maximum_lag"])), Int(get(m.info, "orig_maximum_lead", m.info["maximum_lead"]))
    nobs = 0
    if haskey(opts, "nobs")
        cname == "HISTVAL" && throw(ModelError("HISTVAL_FILE: the nobs option does not make sense with histval_file"))
        nobs = Int(_hv_opt(opts["nobs"], "nobs", cname)[2])
    end
    per = series.dates.time
    freq = series.dates.freq
    nobs0 = length(per)
    # the value of a date option as a time of the series' frequency
    tdate(kind_val, what) = (kind_val[1] == :date ? ((kind_val[2][1] == freq) ? kind_val[2][2] :
                             throw(ModelError("$(cname)_FILE: $what and the dates of the data have different frequencies"))) : error("not a date"))
    first_obs = per[1]
    first_ispresent = false
    fo = get(opts, "first_obs", nothing)
    fsp = haskey(opts, "first_simulation_period") ? _hv_opt(opts["first_simulation_period"], "first_simulation_period", cname) : nothing
    if fo !== nothing && !(fo isa AbstractVector && isempty(fo))
        fo = _hv_opt(fo, "first_obs", cname)
        if fo[1] == :num
            fo[2] < 1 && throw(ModelError("$(cname)_FILE: first_obs must be a positive number"))
            fo[2] > nobs0 && throw(ModelError("$(cname)_FILE: first_obs = $(Int(fo[2])) is larger than the number of observations in the data file ($nobs0)"))
            first_obs = per[Int(fo[2])]
        else
            first_obs = tdate(fo, "first_obs")
        end
        if fsp !== nothing
            fsp_t = fsp[1] == :num ? (1 <= fsp[2] <= nobs0 ? per[Int(fsp[2])] : throw(ModelError("$(cname)_FILE: first_simulation_period = $(fsp[2]) is outside the data"))) : tdate(fsp, "first_simulation_period")
            first_obs != fsp_t - ol &&
                throw(ModelError("$(cname)_FILE: first_obs = $first_obs and first_simulation_period = $(fsp[1] == :num ? fsp[2] : fsp_t) have values inconsistent with a maximum lag of $ol periods"))
        end
        first_ispresent = true
    end
    if !first_ispresent && fsp !== nothing
        if fsp[1] == :num
            fsp[2] < ol && throw(ModelError("$(cname)_FILE: first_simulation_period = $(fsp[2]) must be larger than the maximum lag ($ol)"))
            fsp[2] > nobs0 && throw(ModelError("$(cname)_FILE: first_simulations_period = $(fsp[2]) is larger than the number of observations in the data file ($nobs0)"))
            first_obs = per[Int(fsp[2])] - ol
        else
            first_obs = tdate(fsp, "first_simulation_period") - ol
        end
        first_ispresent = true
    end
    last_obs = nothing
    if get(opts, "last_obs", nothing) !== nothing
        lo = _hv_opt(opts["last_obs"], "last_obs", cname)
        if lo[1] == :num
            lo[2] > nobs0 && throw(ModelError("$(cname)_FILE: last_obs = $(Int(lo[2])) is larger than the number of observations in the dataset ($nobs0)"))
            last_obs = per[Int(lo[2])]
        else
            last_obs = tdate(lo, "last_obs")
            last_obs > per[end] && throw(ModelError("$(cname)_FILE: last_obs = $last_obs is larger than the number of observations in the dataset ($(per[end]))"))
        end
        if first_ispresent
            if nobs > 0 && last_obs != first_obs + nobs - 1
                throw(ModelError("$(cname)_FILE: FIRST_OBS, LAST_OBS and NOBS contain inconsistent information. Use only two of these options."))
            elseif cname == "HISTVAL" && last_obs != first_obs + ol - 1
                throw(ModelError("HISTVAL_FILE: the number of observations given by FIRST_OBS and LAST_OBS differs from the maximum number of lags in the model ($ol)."))
            end
        elseif nobs > 0
            first_obs = last_obs - nobs + 1
        elseif cname == "HISTVAL"
            first_obs = last_obs - ol + 1
            first_obs < per[1] && throw(ModelError("HISTVAL_FILE: the number of observations in the file before LAST_OBS is less than the maximum number of lags in the model ($ol)."))
        end
    elseif nobs > 0
        last_obs = first_obs + nobs - 1
    elseif cname == "HISTVAL"
        last_obs = first_obs + ol - 1
        last_obs > per[end] && throw(ModelError("HISTVAL_FILE: the number of observations in the file after FIRST_OBS is less than the maximum number of lags in the model ($ol)."))
    else
        last_obs = per[end]
    end
    if haskey(opts, "last_simulation_period")
        cname == "HISTVAL" && throw(ModelError("HISTVAL_FILE: last_simulation_period does not make sense with histval_file"))
        lsp = _hv_opt(opts["last_simulation_period"], "last_simulation_period", cname)
        lsp_t = lsp[1] == :num ? (1 <= lsp[2] <= nobs0 ? per[Int(lsp[2])] : throw(ModelError("$(cname)_FILE: last_simulation_period = $(lsp[2]) is outside the data"))) : tdate(lsp, "last_simulation_period")
        lsp_t <= last_obs - oe || throw(ModelError("$(cname)_FILE: LAST_SIMULATION_PERIOD is too large compared to the available data."))
        last_obs = lsp_t + oe
        p = Int(lsp_t - (first_obs + ol) + 1)
    else
        p = Int((last_obs - oe) - (first_obs + ol) + 1)
    end
    i1, i2 = findfirst(==(first_obs), per), findfirst(==(last_obs), per)
    (i1 !== nothing && i2 !== nothing && i1 <= i2) || throw(ModelError("$(cname)_FILE: the selected observations are outside the data"))
    sel = copy_ds(series)
    sel.data = Matrix{Float64}(series.data[i1:i2, :])
    sel.dates = mkdates(freq, per[i1:i2])
    (ds = sel, p = p, data = sel.data, names = copy(sel.name))
end

"""
histvalf.m: M_.endo_histval and M_.exo_histval (n x maximum_lag, orig_maximum_lag - maximum_lag + 1 onwards) of a histval_file statement.
Computed once per statement, where the .mod file runs it.
"""
function _pf_histval_file(m::Model, st)
    cache = get!(m.cache, :histval_file, Dict{UInt,Any}())
    haskey(cache, objectid(st)) && return cache[objectid(st)]
    r = _pf_histvalf_initvalf(m, "HISTVAL", get_or(st, "options", Dict{String,Any}()))
    ol = Int(get(m.info, "orig_maximum_lag", m.info["maximum_lag"]))
    size(r.data, 1) == ol || throw(ModelError("histval_file: number of observations does not correspond to the number of lags in the model"))
    k = ol - Int(m.info["maximum_lag"]) + 1
    col = Dict(n => i for (i, n) in enumerate(r.names))
    pick(names) = Matrix{Float64}(permutedims(r.data[k:end, [col[v] for v in names]]))
    out = (endo = pick(m.endo_names), exo = pick(m.exo_names))
    cache[objectid(st)] = out
    out
end

"The selection of an initval_file statement (computed once, where the .mod file runs it, from the workspace variables of that moment)."
function _pf_initval_series(m::Model, caller, opts, st=nothing)
    cache = get!(m.cache, :iseries, Dict{UInt,Any}())
    st !== nothing && haskey(cache, objectid(st)) && return cache[objectid(st)]
    r = _pf_histvalf_initvalf(m, "INITVALF", opts)
    st !== nothing && (cache[objectid(st)] = r)
    r
end

"Replay the statements of the .mod file up to the last perfect_foresight_setup."
function _pf_replay(m::Model, params=nothing, steady=nothing, extra_learnt_shocks=(), extra_learnt_endval=())
    sts = executed(m)
    idx = [i for (i, st) in enumerate(sts) if _pf_is_setup(st)]
    last = isempty(idx) ? length(sts) : idx[end]
    ws = PFWorkspace(params === nothing ? copy(m.params) : Vector{Float64}(params), zeros(m.n_endo), zeros(m.n_exo), nothing, nothing,
                     Tuple{Int,Int,Int,Float64,String}[], Dict{String,Any}[], Dict{String,Any}[], nothing, nothing, true, false, !isempty(idx))
    force = steady === nothing ? isempty(idx) : steady === true
    never = steady === false
    ie, ix = m.ie, m.ix
    dctx = _pf_date_context(m)
    sblin = Tuple{Any,Any}[]                  # ws.sblocks with their learnt_in
    nsp = 0                                   # shock_paths statements met so far (the k-th is the k-th entry of the driver's M_.shock_paths)
    counts = Dict{Tuple{String,String},Int}()
    for st in sts[1:last]
        if st["statementName"] in ("initval", "endval")
            for d in get_or(st, "vals", [])
                k = (st["statementName"], d["name"])
                counts[k] = get(counts, k, 0) + 1
            end
        end
    end
    # the calibration is the one the file ended with: each `steady` counts with the parameters it had when it ran
    as_run = params === nothing && get(m.cache, :params_after_file, nothing) == m.params
    function run_steady!(nocheck=nothing)
        guess = fill_auxiliary(m, ws.ss, ws.xss, ws.params)
        ys, p = _pf_steady(m, ws.params, guess, ws.xss; check=nocheck === nothing ? nothing : !nocheck)
        ws.ss, ws.params = ys, p
        ws.dirty = false
    end
    function set_values!(st, stored)
        kind = st["statementName"]
        for d in get_or(st, "vals", [])
            name = d["name"]
            # the values Dynare holds after the block, as computed by the model loader; a variable set in
            # several blocks is evaluated again here (possible when the expression has no variable)
            val = d["value"] isa Real ? Float64(d["value"]) :
                  (haskey(stored, name) && get(counts, (kind, name), 0) <= 1) ? Float64(stored[name]) : Float64(_eval_with_vars(m, d["value"]))
            haskey(ie, name) ? (ws.ss[ie[name]] = val) : haskey(ix, name) ? (ws.xss[ix[name]] = val) : nothing
        end
        ws.ss = fill_auxiliary(m, ws.ss, ws.xss, ws.params)     # the driver the preprocessor writes sets the auxiliary variables
        ws.dirty = true
    end
    for st in sts[1:last]
        kind = st["statementName"]
        if kind == "initval"
            set_values!(st, m.initval)
        elseif kind == "endval" && haskey(st, "learnt_in")
            for d in get_or(st, "vals", [])
                push!(ws.learnt_endval, Dict{String,Any}("learnt_in" => _pf_period(st["learnt_in"], "learnt_in", dctx), "exo" => ix[d["name"]],
                      "type" => get(d, "type", "level"), "value" => Float64(_value(m, d["value"]))))
            end
        elseif kind == "endval"
            force && ws.dirty && ws.ss0 === nothing && run_steady!()
            if ws.ss0 === nothing
                ws.ss0, ws.xss0 = copy(ws.ss), copy(ws.xss)
            end
            set_values!(st, m.endval)
        elseif kind == "load_params_and_steady_state"
            for d in get_or(st, "values", [])
                if haskey(ie, d["name"]) && haskey(m.initval, d["name"])
                    ws.ss[ie[d["name"]]] = m.initval[d["name"]]
                elseif haskey(ix, d["name"]) && haskey(m.initval, d["name"])
                    ws.xss[ix[d["name"]]] = m.initval[d["name"]]
                end
            end
            ws.dirty = true
        elseif kind == "steady" && !never
            # the driver ran this statement already (dynare()): its result at the same parameters and exogenous values is Dynare's
            memo = get(m.cache, :steady_memo, nothing)
            rec = memo === nothing ? nothing : get(memo, st, nothing)
            if rec !== nothing && (as_run || rec[1] == ws.params) && rec[2] == ws.xss
                ws.ss, ws.dirty = copy(rec[3]), false
                ws.xss = copy(rec[5])                              # a homotopy moves the exogenous variables
                as_run || (ws.params = copy(rec[4]))
            elseif as_run && haskey(st, "_params") && st["_params"] != ws.params
                p1 = ws.params; ws.params = copy(st["_params"])
                run_steady!()
                ws.params = p1
            else
                run_steady!()
            end
        elseif kind == "histval"
            _pf_histval!(m, ws, st)
        elseif kind in ("shocks", "mshocks") && haskey(st, "learnt_in")
            lin = _pf_period(st["learnt_in"], "learnt_in", dctx)
            get(st, "overwrite", false) == true && filter!(d -> d["learnt_in"] != lin, ws.learnt_shocks)
            for d in get_or(st, "learnt_shocks", [])
                for v in d["values"]
                    p1, p2 = _pf_period(v["period1"], "period", dctx), _pf_period(v["period2"], "period", dctx)
                    for (q1, q2, val) in _period_values(m, v["value"], p1, p2, "shocks(learnt_in=$lin): $(d["var"])")       # `values (a)` with a vector a
                        push!(ws.learnt_shocks, Dict{String,Any}("learnt_in" => lin, "exo" => ix[d["var"]], "p1" => q1, "p2" => q2, "type" => get(v, "type", "level"), "value" => val))
                    end
                end
            end
        elseif kind in ("shocks", "mshocks") && get(st, "surprise", false) != true
            get(st, "overwrite", false) == true && empty!(ws.det_shocks)
            typ = kind == "shocks" ? "level" : (get(st, "relative_to_initval", false) == true ? "multiply_initial_steady_state" : "multiply_steady_state")
            for d in get_or(st, "deterministic_shocks", [])
                haskey(ix, d["var"]) || throw(ModelError("shock on $(d["var"]): deterministic exogenous variables are not supported"))
                for v in d["values"]
                    p1, p2 = _pf_period(v["period1"], "period", dctx), _pf_period(v["period2"], "period", dctx)
                    for (q1, q2, val) in _period_values(m, v["value"], p1, p2, "shocks: $(d["var"])")       # `values (a)` with a vector a
                        push!(ws.det_shocks, (ix[d["var"]], q1, q2, val, typ))
                    end
                end
            end
        elseif kind == "_matlab_M_"
            _pf_apply_list!(ws, m, st)
        elseif kind == "perfect_foresight_controlled_paths"
            lin = haskey(st, "learnt_in") ? _pf_period(st["learnt_in"], "learnt_in", dctx) : 1
            for d in get_or(st, "paths", [])
                haskey(ie, d["exogenize"]) || throw(ModelError("perfect_foresight_controlled_paths: $(d["exogenize"]) is not an endogenous variable"))
                haskey(ix, d["endogenize"]) || throw(ModelError("perfect_foresight_controlled_paths: $(d["endogenize"]) is not an exogenous variable"))
                for v in d["values"]
                    p1, p2 = _pf_period(v["period1"], "period", dctx), _pf_period(v["period2"], "period", dctx)
                    push!(ws.cpaths, Dict{String,Any}("exogenize_id" => ie[d["exogenize"]], "endogenize_id" => ix[d["endogenize"]],
                          "periods" => collect(p1:p2), "value" => Float64(_value(m, v["value"])), "learnt_in" => lin))
                end
            end
        elseif kind == "initval_file"
            # an initval_file(series=...) that the .mod file has not reached yet (its dseries does not exist) is not in force at this setup
            try
                ws.iseries = _pf_initval_series(m, "INITVALF", get_or(st, "options", Dict{String,Any}()), st)
            catch e
                (e isa ModelError && occursin("of the MATLAB workspace", e.msg)) || rethrow()
            end
        elseif kind == "histval_file"
            try
                ws.hv = _pf_histval_file(m, st)
            catch e
                (e isa ModelError && occursin("of the MATLAB workspace", e.msg)) || rethrow()
            end
        elseif kind == "shock_paths"
            # a shock_paths block: its exogenize / endogenize paths are M_.perfect_foresight_controlled_paths entries with the block's learnt_in;
            # the expressions (var ...; periods ...; values ...) are the preprocessor's generated function shock_paths_<n> (src/shock_paths.jl)
            nsp += 1
            lin = haskey(st, "learnt_in") ? _pf_period(st["learnt_in"], "learnt_in", dctx) : 1
            if get(st, "overwrite", false) == true                 # the driver drops the earlier entries with this learnt_in from both lists
                filter!(c -> c["learnt_in"] != lin, ws.cpaths)
                filter!(((e, l),) -> l != lin, sblin)
                empty!(ws.sblocks); append!(ws.sblocks, first.(sblin))
            end
            for d in get_or(st, "controlled_paths", [])
                haskey(ie, d["exogenize"]) || throw(ModelError("shock_paths: $(d["exogenize"]) is not an endogenous variable"))
                haskey(ix, d["endogenize"]) || throw(ModelError("shock_paths: $(d["endogenize"]) is not an exogenous variable"))
                for v in d["values"]
                    p1, p2 = _pf_period(v["period1"], "period", dctx), _pf_period(v["period2"], "period", dctx)
                    push!(ws.cpaths, Dict{String,Any}("exogenize_id" => ie[d["exogenize"]], "endogenize_id" => ix[d["endogenize"]],
                          "periods" => collect(p1:p2), "value" => Float64(_value(m, v["value"])), "learnt_in" => lin))
                end
            end
            if !isempty(get_or(st, "exo_paths", []))
                ents = _sp_entries(m)
                nsp <= length(ents) || throw(ModelError("shock_paths: the second run of the preprocessor does not give this block"))
                push!(ws.sblocks, ents[nsp]); push!(sblin, (ents[nsp], lin))
            end
        elseif kind == "smoother2histval"
            throw(ModelError("$kind is not implemented in JDyn's perfect foresight"))
        elseif _pf_is_setup(st)
            ws.pfwee = kind != "perfect_foresight_setup"
            # perfect_foresight_setup(datafile=...) is initval_file(datafile=...) (the preprocessor's driver calls histvalf_initvalf)
            if kind == "perfect_foresight_setup" && haskey(get_or(st, "options", Dict{String,Any}()), "datafile")
                ws.iseries = _pf_initval_series(m, "INITVALF", Dict{String,Any}("datafile" => st["options"]["datafile"]))
            end
        end
    end
    # the solver with expectation errors reads M_.learnt_shocks and M_.learnt_endval when it runs
    ws.pfwee && foreach(st -> st["statementName"] == "_matlab_M_" && st["field"] != "det_shocks" && _pf_apply_list!(ws, m, st), sts[last+1:end])
    force && ws.dirty && run_steady!()
    for d in extra_learnt_shocks
        d = Dict{String,Any}(String(k) => v for (k, v) in pairs(d))
        p = pop!(d, "periods", nothing)
        if p !== nothing
            d["p1"], d["p2"] = p isa Real ? (Int(p), Int(p)) : (Int(first(p)), Int(last(p)))
        end
        d["exo"] = haskey(d, "var") ? ix[pop!(d, "var")] : d["exo"]
        get!(d, "type", "level")
        push!(ws.learnt_shocks, d)
    end
    for d in extra_learnt_endval
        d = Dict{String,Any}(String(k) => v for (k, v) in pairs(d))
        d["exo"] = haskey(d, "var") ? ix[pop!(d, "var")] : d["exo"]
        get!(d, "type", "level")
        push!(ws.learnt_endval, d)
    end
    ws
end

"""
controlled_paths_by_period.m: for each of the `periods` simulation periods the controlled variables known at
`info_period` (all of them when `nothing`), or `nothing` when the file has no controlled path.
"""
function _pf_cp_by_period(m::Model, ws::PFWorkspace, periods::Int, info_period=nothing)
    isempty(ws.cpaths) && return nothing
    cp = [PFCP() for _ in 1:periods]
    for c in ws.cpaths
        lin = c["learnt_in"]
        info_period !== nothing && lin > info_period && continue
        prange = c["periods"]
        info_period !== nothing && any(<(lin), prange) &&
            throw(ModelError("perfect_foresight_controlled_paths(learnt_in=$lin): the periods are inconsistent with the learnt_in value"))
        for p in prange
            (1 <= p <= periods) || throw(PerfectForesightError("perfect_foresight_controlled_paths: period $p is outside the simulation"))
            q = cp[p]
            idx = findfirst(k -> q.exo_ids[k] == c["exogenize_id"] && q.endo_ids[k] == c["endogenize_id"] && q.learnt_in[k] < lin, eachindex(q.exo_ids))
            if idx === nothing
                push!(q.exo_ids, c["exogenize_id"]); push!(q.endo_ids, c["endogenize_id"]); push!(q.values, c["value"]); push!(q.learnt_in, lin)
            else
                q.values[idx] = c["value"]; q.learnt_in[idx] = lin
            end
        end
    end
    for (p, q) in enumerate(cp)
        length(unique(q.exo_ids)) == length(q.exo_ids) ||
            throw(PerfectForesightError("perfect_foresight_controlled_paths: variable $(m.endo_names[q.exo_ids[findfirst(i -> q.exo_ids[i] in q.exo_ids[1:i-1], eachindex(q.exo_ids))]]) is exogenized two times in period $p"))
        length(unique(q.endo_ids)) == length(q.endo_ids) ||
            throw(PerfectForesightError("perfect_foresight_controlled_paths: variable $(m.exo_names[q.endo_ids[findfirst(i -> q.endo_ids[i] in q.endo_ids[1:i-1], eachindex(q.endo_ids))]]) is endogenized two times in period $p"))
    end
    for (j, p1, p2, _, _) in ws.det_shocks
        for p in p1:p2
            (1 <= p <= periods) && j in cp[p].endo_ids &&
                throw(PerfectForesightError("Exogenous variable $(m.exo_names[j]) is present in both the shocks and the perfect_foresight_controlled_paths in period $p"))
        end
    end
    cp
end
_pf_cp_active(cp) = cp !== nothing && any(q -> !isempty(q.exo_ids), cp)

const _PF_SIMPLE_AUX = r"^\s*([A-Za-z_]\w*)\s*(?:\(\s*(-?\d+)\s*\))?\s*$"

"""
One period-`t` value of the definition of an auxiliary variable (`y-y(-1)`, `log(y)`, `y(1)*AUX_ENDO_LEAD_60(1)`): the names are read from
`series` at their lead or lag, NaN outside the periods, as Dynare's dynamic_set_auxiliary_series.m does on a dseries.
"""
function _aux_definition_value(m::Model, expr::AbstractString, series, t::Int, L::Int)
    text = replace(expr, r"([A-Za-z_]\w*)(\s*\(\s*([+-]?\d+)\s*\))?" => function (hit)
        mo = match(r"^([A-Za-z_]\w*)(?:\s*\(\s*([+-]?\d+)\s*\))?$", hit)
        haskey(series, mo[1]) || return hit                       # a function, a parameter
        k = t + (mo[2] === nothing ? 0 : parse(Int, mo[2]))
        v = 1 <= k <= L ? series[mo[1]][k] : NaN
        string("(", v, ")")
    end)
    Float64(_value(m, text))
end

"""
M_.endo_histval and M_.exo_histval as the histval block and dynamic_set_auxiliary_series build them.
Variables the block does not mention are 0 in period 0 (not their steady state).
"""
function _pf_histval!(m::Model, ws::PFWorkspace, st)
    info = m.info
    L = Int(get(info, "orig_maximum_lag_with_diffs_expanded", get(info, "orig_maximum_lag", 1)))
    info["maximum_lag"] == 0 && return                   # M_.endo_histval has no column: ignored by Dynare
    L < 1 && return
    series = Dict{String,Vector{Float64}}(v => zeros(L) for v in vcat(orig_endo_names(m), m.exo_names, exo_det_names(m)))     # dates -L+1 .. 0
    for d in get_or(st, "vals", [])
        lag = Int(_numval(d["lag"]))
        lag <= 0 || throw(ModelError("histval: $(d["name"])($lag): the period must be 0 or negative"))
        lag > -L || continue                                      # before the lags of the model: without effect in Dynare
        haskey(series, d["name"]) && (series[d["name"]][L+lag] = Float64(_value(m, d["value"])))
    end
    defs = Dict{Any,Any}(get(eq, "lhs", nothing) => get(eq, "rhs", nothing) for eq in get_or(m.raw, "model", []) if eq isa AbstractDict)
    for eq in get_or(m.raw, "model", [])                    # a Ramsey model: the preprocessor writes `AUX-(definition) = 0`
        eq isa AbstractDict && get(eq, "rhs", nothing) == "0" && get(eq, "lhs", nothing) isa AbstractString || continue
        mt = match(r"^([A-Za-z_]\w*)-(.+)$"s, eq["lhs"])
        mt === nothing || haskey(defs, mt[1]) || (defs[String(mt[1])] = String(mt[2]))
    end
    todo = Any[]
    for a in get_or(m.raw, "aux_vars", [])
        name = m.endo_names[Int(a["endo_index"])]
        typ = get(a, "type", -1)
        if typ == 6
            series[name] = zeros(L)      # a Lagrange multiplier has no history (0 in M_.endo_histval; evaluate_planner_objective ignores it)
            continue
        end
        # var(log): the equation defines the original variable; the auxiliary one is its log
        expr = typ == 7 ? get(a, "orig_expr", nothing) : get(defs, name, get(a, "orig_expr", nothing))
        expr isa AbstractString || throw(ModelError("histval: the preprocessor gives no definition of the auxiliary variable $name"))
        push!(todo, (name, String(expr)))
    end
    auxnames = Set(first.(todo))
    while !isempty(todo)
        left = empty(todo)
        for (name, expr) in todo
            if any(mt -> mt.match in auxnames && !haskey(series, mt.match), eachmatch(r"[A-Za-z_]\w*", expr))
                push!(left, (name, expr))                         # defined from an auxiliary variable that comes later in the list
                continue
            end
            series[name] = Float64[_aux_definition_value(m, expr, series, t, L) for t in 1:L]
        end
        length(left) == length(todo) && throw(ModelError("histval: the auxiliary variable $(first(left)[1]) cannot be built from its definition"))
        todo = left
    end
    h = Float64[series[v][end] for v in m.endo_names]
    ws.endo_histval = replace(h, NaN => 0.0)
    ws.exo_histval = Float64[series[v][end] for v in m.exo_names]
    nothing
end

"M_.endo_histval and M_.exo_histval of the last histval block executed (each block starts afresh), or nothing without one."
function _histval_state(m::Model)
    sts = executed(m)
    k = findlast(st -> get(st, "statementName", "") == "histval", sts)
    k === nothing && return nothing
    ws = PFWorkspace(copy(m.params), zeros(m.n_endo), zeros(m.n_exo), nothing, nothing, Tuple{Int,Int,Int,Float64,String}[],
                     Dict{String,Any}[], Dict{String,Any}[], nothing, nothing, false, false, false)
    _pf_histval!(m, ws, sts[k])
    ws.endo_histval === nothing ? nothing : (endo=ws.endo_histval, exo=ws.exo_histval)
end

"make_ex_.m and make_y_.m: oo_.endo_simul (n x rows) and oo_.exo_simul transposed (n_exo x rows)."
function _pf_make_paths(m::Model, ws::PFWorkspace, periods::Int)
    lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
    rows = lag + periods + lead
    (ws.endo_histval !== nothing && ws.ss0 !== nothing) && throw(PerfectForesightError("histval and endval cannot be used simultaneously"))
    x = repeat(ws.xss, 1, rows)
    y = repeat(ws.ss, 1, rows)
    if ws.iseries !== nothing
        # make_y_.m / make_ex_.m with oo_.initval_series
        S = ws.iseries
        ol = Int(get(m.info, "orig_maximum_lag", lag))
        rr = ol-lag+1:ol+periods+lead
        (first(rr) >= 1 && last(rr) <= size(S.data, 1)) ||
            throw(PerfectForesightError("initval_file: the data has $(size(S.data, 1)) observations, the simulation needs $(last(rr)) (periods = $periods)"))
        col = Dict(n => i for (i, n) in enumerate(S.names))
        for v in vcat(m.endo_names, m.exo_names)
            haskey(col, v) || throw(PerfectForesightError("initval_file: variable $v is missing from the data " *
                                    "(auxiliary variables are not rebuilt from the data by JDyn)"))
        end
        y = Matrix{Float64}(permutedims(S.data[rr, [col[v] for v in m.endo_names]]))
        x = Matrix{Float64}(permutedims(S.data[rr, [col[v] for v in m.exo_names]]))
        if ws.hv !== nothing && lag > 0
            ws.ss0 !== nothing && throw(PerfectForesightError("histval and endval cannot be used simultaneously"))
            x[:, 1:lag] .= ws.hv.exo[:, 1:lag]
            y[:, 1:lag] .= ws.hv.endo[:, 1:lag]
        elseif ws.endo_histval !== nothing && lag > 0
            ws.ss0 !== nothing && throw(PerfectForesightError("histval and endval cannot be used simultaneously"))
            x[:, 1:lag] .= ws.exo_histval
            y[:, 1:lag] .= ws.endo_histval
        end
    else
    if ws.ss0 !== nothing
        x[:, 1:lag] .= ws.xss0
        y[:, 1:lag] .= ws.ss0
    end
    if ws.hv !== nothing && lag > 0
        ws.ss0 !== nothing && throw(PerfectForesightError("histval and endval cannot be used simultaneously"))
        x[:, 1:lag] .= ws.hv.exo[:, 1:lag]
        y[:, 1:lag] .= ws.hv.endo[:, 1:lag]
    elseif ws.endo_histval !== nothing && lag > 0
        x[:, 1:lag] .= ws.exo_histval
        y[:, 1:lag] .= ws.endo_histval
    end
    end
    late = sort(unique([m.exo_names[j] for (j, p1, p2, _, _) in ws.det_shocks if p2 > periods || p1 > periods]))
    isempty(late) || throw(PerfectForesightError("a shock is dated after the end of the simulation: at least one expected value for " *
                                                  "$(join(late, ", ")) has been declared after the terminal period"))
    for (j, p1, p2, val, typ) in ws.det_shocks
        k1, k2 = p1 + lag, p2 + lag                      # 1-based columns
        k1 < 1 && throw(PerfectForesightError("the model does not have lags, so you cannot set values for period 0"))
        if typ == "multiply_steady_state"
            val = ws.xss[j] * val
        elseif typ == "multiply_initial_steady_state"
            ws.xss0 === nothing && throw(PerfectForesightError("option relative_to_initval of mshocks cannot be used without an endval block"))
            val = ws.xss0[j] * val
        end
        x[j, k1:k2] .= val
    end
    y, x
end

"Exogenous path (rows x n_exo) from initval/endval/histval and the deterministic shocks/mshocks blocks, as perfect_foresight_setup builds oo_.exo_simul."
pf_exo_path(m::Model, periods::Integer) = permutedims(_pf_make_paths(m, _pf_replay(m, nothing, false), Int(periods))[2])

# ------------------------------------------------------------------------------------------ stacked problem
_pf_norm_inf(v) = (isempty(v) ? 0.0 : (any(isnan, v) ? NaN : maximum(abs, v)))

"""
Residuals and Jacobian of the stacked system F(y[t-1], y[t], y[t+1], x[t]) = 0, t = 1..T. The sparse
pattern is built once per T and the Jacobian is filled in place. `eq_pos[r]` is the row (within a
period) of equation r (complementarity problems reorder the equations).
"""
mutable struct PFStacked
    m::Model
    params::Vector{Float64}
    ss::Vector{Float64}
    n::Int
    nx::Int
    eq_pos::Vector{Int}
    er::Vector{Int}                 # structural non-zeros of one period's Jacobian that are endogenous (row, column in 1:3n)
    ec::Vector{Int}
    sel::Vector{Int}                # their indices in the full non-zero list of g1
    patterns::Dict{Int,Any}
    tbuf::Vector{Float64}
    rbuf::Vector{Float64}
    gbuf::Vector{Float64}
    yy::Vector{Float64}
    xx::Vector{Float64}
    evaluations::Int
end

function PFStacked(m::Model, params, ss; eq_index=nothing)
    n = m.n_endo
    f = m.fns
    sel = findall(c -> c <= 3n, f.g1_cols)
    pos = collect(1:n)
    if eq_index !== nothing
        for (j, e) in enumerate(eq_index)
            pos[e] = j
        end
    end
    PFStacked(m, Vector{Float64}(params), Vector{Float64}(ss), n, m.n_exo, pos, pos[f.g1_rows[sel]], f.g1_cols[sel], sel,
              Dict{Int,Any}(), zeros(max(f.dyn_tmp[1] + f.dyn_tmp[2], 1)), zeros(n), zeros(length(f.g1_rows)), zeros(3n),
              zeros(m.n_exo), 0)
end

"Sparse pattern of the stacked Jacobian for T periods, with the buffers filled in place and the LU factorisation (symbolic analysis reused)."
mutable struct PFPattern
    A::SparseMatrixCSC{Float64,Int}
    perm::Vector{Int}                # position in V (K x T) of each stored entry of A
    res::Vector{Float64}
    V::Matrix{Float64}
    F::Any
    slu::StackedLU
end

function _pf_pattern(P::PFStacked, T::Int)::PFPattern
    get!(P.patterns, T) do
        n, K = P.n, length(P.er)
        rows = Int[]; cols = Int[]; lin = Int[]
        sizehint!(rows, T * K)
        for t in 1:T, k in 1:K
            gc = (t - 2) * n + P.ec[k]
            (1 <= gc <= T * n) || continue
            push!(rows, (t - 1) * n + P.er[k]); push!(cols, gc); push!(lin, (t - 1) * K + k)
        end
        A = sparse(rows, cols, Float64.(1:length(rows)), T * n, T * n)
        nnz(A) == length(rows) || throw(ModelError("stacked Jacobian has duplicate entries"))
        perm = Int[lin[Int(v)] for v in A.nzval]                 # position in V (K x T) of each stored entry
        PFPattern(A, perm, zeros(T * n), zeros(K, T), nothing, StackedLU(n))
    end
end

# function barrier: the buffers have concrete types; the generated functions are not specialised on (@nospecialize: each model load
# brings new function types, and a specialisation would compile this loop again for every model; the dynamic call per period costs
# far less than the generated function's own evaluation)
function _pf_eval_periods!(res, V, @nospecialize(f_rtt), @nospecialize(f_r), @nospecialize(f_gtt), @nospecialize(f_g), full, X, params, ss, T, n, nx,
                           tbuf, rbuf, gbuf, yy, xx, sel, pos, jac)
    K = length(sel)
    for t in 1:T
        copyto!(yy, 1, full, (t - 1) * n + 1, 3n)
        nx > 0 && copyto!(xx, 1, X, (t - 1) * nx + 1, nx)
        ok = true
        try
            if jac
                f_gtt(tbuf, yy, xx, params, ss)
                f_r(tbuf, rbuf, yy, xx, params, ss)
                f_g(tbuf, gbuf, yy, xx, params, ss)
            else
                f_rtt(tbuf, yy, xx, params, ss)
                f_r(tbuf, rbuf, yy, xx, params, ss)
            end
        catch e
            e isa DomainError || rethrow()
            ok = false
        end
        base = (t - 1) * n
        if ok
            @inbounds for r in 1:n
                res[base+pos[r]] = rbuf[r]
            end
            if jac
                @inbounds for k in 1:K
                    V[k, t] = gbuf[sel[k]]
                end
            end
        else
            @inbounds for r in 1:n
                res[base+pos[r]] = NaN
            end
            jac && (V[:, t] .= NaN)
        end
    end
    nothing
end

"""
    evaluate!(P, Y, y0, yT, X, jac) -> (res, A)

`Y` is n x T (the simulated periods), `y0` and `yT` the boundary columns, `X` n_exo x T. `res` is the
residual vector of length T n; `A` the stacked Jacobian (or `nothing`). Both are buffers reused by the
next call with the same T.
"""
function evaluate!(P::PFStacked, Y::AbstractMatrix, y0, yT, X::AbstractMatrix, jac::Bool=true)
    n, T = P.n, size(Y, 2)
    P.evaluations += 1
    pat = _pf_pattern(P, T)
    A, perm, res, V = pat.A, pat.perm, pat.res, pat.V
    full = Matrix{Float64}(undef, n, T + 2)
    full[:, 1] .= y0; full[:, T+2] .= yT; full[:, 2:T+1] .= Y
    f = P.m.fns
    Base.invokelatest(_pf_eval_periods!, res, V, _direct(f.dyn_resid_tt), _direct(f.dyn_resid), _direct(f.dyn_g1_tt), _direct(f.dyn_g1), full, X, P.params, P.ss, T, n, P.nx,
                      P.tbuf, P.rbuf, P.gbuf, P.yy, P.xx, P.sel, P.eq_pos, jac)
    if jac
        nz = A.nzval
        @inbounds for i in eachindex(nz)
            nz[i] = V[perm[i]]
        end
        return res, A
    end
    res, nothing
end

# The last sparse factorisation of a matrix of 100 or more rows. The Jacobians of successive Newton steps mostly have the same pattern, and then
# UMFPACK's symbolic analysis is reused; the same matrix again (its determinant after a failed step) needs no factorisation at all.
const _LU_KEPT = Ref{Union{Nothing,SparseArrays.UMFPACK.UmfpackLU{Float64,Int}}}(nothing)

"`lu(A; check=false)`, with the analysis (or all) of the last factorisation where it applies. The result is valid until the next call."
function _lu_kept(A::SparseMatrixCSC{Float64,Int})
    size(A, 1) < 100 && return lu(A; check=false)
    F = _LU_KEPT[]
    if F !== nothing && _ep_same_pattern(F, A)
        issuccess(F) && F.nzval == nonzeros(A) && return F
        copyto!(F.nzval, nonzeros(A))
        _LU_KEPT[] = nothing                    # not kept if the factorisation throws
        lu!(F; check=false)
    else
        _LU_KEPT[] = nothing
        F = lu(A; check=false)
    end
    _LU_KEPT[] = F
end
_lu_kept(A::SparseMatrixCSC) = lu(A; check=false)

"""
A \\ b with a sparse LU factorisation; a singular matrix gives NaN. With `pat` (the pattern `A` was built
from) the symbolic analysis of the first factorisation is reused by the next ones.
"""
function _pf_lu_solve(A::SparseMatrixCSC, b::AbstractVector, pat=nothing)
    try
        if pat !== nothing && pat.A === A
            x = Vector{Float64}(undef, length(b))
            slu_solve!(x, pat.slu, A, b) && return x
            if pat.F === nothing
                pat.F = lu(A; check=false)
            else
                lu!(pat.F, A; check=false)
            end
            F = pat.F
        elseif size(A) == (1, 1) && nnz(A) == 1 && isfinite(b[1] / A.nzval[1])
            return [b[1] / A.nzval[1]]
        else
            F = _lu_kept(A)
        end
        x = issuccess(F) ? F \ b : fill(NaN, length(b))
        all(isfinite, x) && return x
        # singular: Octave's backslash returns a least-squares solution after its warning, which solves a consistent system (a redundant equation)
        (osparse_available() && size(A, 1) == size(A, 2) && all(isfinite, A.nzval) && all(isfinite, b)) || return x
        return osparse_mldivide(A, b)
    catch e
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || e isa ArgumentError || rethrow()
        return fill(NaN, length(b))
    end
end

# lin_solve.m returns x = 0 when norm(b) < sqrt(eps), converged or not: with `dynatol.f` below that the Newton iterations then stand still and
# the simulation "fails" (bug `lin-solve-zero-step`). Corrected: a zero step only for a converged residual. The bytecode MEX file has no such test.
function _pf_zero_step(nb, b, o)
    nb < sqrt(eps()) || return false
    maximum(abs, b; init=0.0) < o["dynatol.f"] && return true
    get(o, "bytecode", false) && return false
    dynare_bug("lin-solve-zero-step", get(o, "replicate_dynare_bugs", false))
end

"""
lin_solve.m with stack_solve_algo = 0: x = 0 when norm(b) < sqrt(eps); else `A \\ b` (Octave's sparse backslash in Octave mode,
src/octave_sparse.jl: UMFPACK with Octave's settings, its singular fallback included; Julia's sparse LU otherwise); non-finite
entries set to 0 unless allow_nonfinite_values (Dynare #1975).
"""
function _pf_lin_solve(A::SparseMatrixCSC, b::AbstractVector, o, pat=nothing)
    ox = octave_exact() && osparse_available()
    _pf_zero_step(ox ? _onorm(b) : norm(b), b, o) && return zeros(length(b))
    x = ox ? osparse_mldivide(A, b) : _pf_lu_solve(A, b, pat)
    o["simul.allow_nonfinite_values"] || (x[.!isfinite.(x)] .= 0.0)
    x
end

# ---- robust_lin_solve: lin_solve_robust of sim1.m
"""
Octave's `A\\b` for a square sparse matrix. LU first; a singular matrix then gets a regularised factorisation
(A + 1e-10 max|A| I) with iterative refinement against A, and finally a dense rank-revealing least-squares
solve (up to 6000 unknowns). pydyn's `_backslash` is the specification (it matches Octave on the singular
stacked Jacobian of Dynare's Irreversible_investment test).
"""
function _pf_backslash(A::SparseMatrixCSC, b::AbstractVector)
    n = length(b)
    # lin_solve_robust's `A\b` is Octave's sparse dispatch: UMFPACK, and for a matrix it marks singular dmsolve's least-squares solution
    # (octave_sparse.jl, a port of sparse-dmsolve.cc); only where the SuiteSparse libraries cannot be loaded is the substitute below used
    if osparse_available()
        x = osparse_mldivide(A, b)
        return x isa AbstractVector ? x : vec(x)
    end
    _pf_robust_notice(:nosparse)
    try
        F = lu(A; check=false)
        if issuccess(F)
            x = F \ b
            all(isfinite, x) && return x
        end
    catch e
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || e isa ArgumentError || rethrow()
    end
    nb = norm(b)
    try
        delta = 1e-10 * maximum(abs, A)
        F = lu(A + delta * sparse(1.0I, n, n); check=false)
        if issuccess(F)
            x = F \ b
            best, rbest = x, norm(b - A * x)
            for _ in 1:30
                x = x + F \ (b - A * x)
                r = norm(b - A * x)
                r < rbest || break
                best, rbest = x, r
                rbest <= 1e-15 * nb && break
            end
            all(isfinite, best) && rbest <= 1e-10 * nb && return best
        end
    catch e
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || e isa ArgumentError || rethrow()
    end
    n <= 6000 || return fill(NaN, n)
    M = Matrix(A)
    (all(isfinite, M) && all(isfinite, b)) || return fill(NaN, n)
    qr(M, ColumnNorm()) \ b
end

"BiCGSTAB (van der Vorst) from x0; returns the iterate after at most maxit iterations or when the relative residual is below tol."
function _pf_bicgstab(A, b, x0, tol, maxit)
    x = copy(x0); r = b - A * x; nb = norm(b)
    norm(r) <= tol * nb && return x
    rt = copy(r); rho = alpha = omega = 1.0; v = zeros(length(b)); p = zeros(length(b))
    for _ in 1:maxit
        rho1 = dot(rt, r)
        (rho1 == 0 || !isfinite(rho1)) && break
        beta = (rho1 / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = A * p
        alpha = rho1 / dot(rt, v)
        s = r - alpha * v
        if norm(s) <= tol * nb
            return x + alpha * p
        end
        t = A * s
        omega = dot(t, s) / dot(t, t)
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho = rho1
        (norm(r) <= tol * nb || !isfinite(omega) || omega == 0) && break
    end
    x
end

"GMRES with restart `restart` (one outer cycle) from x0."
function _pf_gmres(A, b, x0, tol, restart)
    n = length(b); x = copy(x0); r = b - A * x; nb = norm(b); beta = norm(r)
    (beta <= tol * nb || !isfinite(beta)) && return x
    m = min(restart, n)
    V = zeros(n, m + 1); H = zeros(m + 1, m)
    V[:, 1] = r / beta
    k = 0
    for j in 1:m
        w = A * V[:, j]
        for i in 1:j
            H[i, j] = dot(V[:, i], w)
            w -= H[i, j] * V[:, i]
        end
        H[j+1, j] = norm(w)
        k = j
        H[j+1, j] < 1e-14 * beta && break
        V[:, j+1] = w / H[j+1, j]
    end
    e1 = zeros(k + 1); e1[1] = beta
    y = H[1:k+1, 1:k] \ e1
    x + V[:, 1:k] * y
end

const _PF_ROBUST_WARNED = Ref(false)
const _PF_ROBUST_SPARSE_WARNED = Ref(false)
function _pf_robust_notice(kind::Symbol)
    if kind === :krylov
        _PF_ROBUST_WARNED[] && return
        _PF_ROBUST_WARNED[] = true
        @warn "simul.robust_lin_solve: the BiCGStab and GMRES steps use JDyn's own loops (unpreconditioned, tolerance 1e-6, Octave's iteration caps min(n,20) and min(n,10)) in place of Octave's bicgstab.m and gmres.m: the same algorithms, so the solutions agree within the tolerance, but the iterates are not Octave's bit for bit"
    else
        _PF_ROBUST_SPARSE_WARNED[] && return
        _PF_ROBUST_SPARSE_WARNED[] = true
        @warn "simul.robust_lin_solve: the SuiteSparse libraries Octave's sparse A\\b uses could not be loaded; a singular system is solved by a regularised LU and a dense pivoted QR instead of Octave's dmsolve, so its solution can differ from Dynare's"
    end
    nothing
end

"lin_solve_robust of sim1.m: A\\b, BiCGSTAB from it, from zero, GMRES from the better of the two, from zero, then the pseudo-inverse."
function _pf_lin_solve_robust(A::SparseMatrixCSC, b::AbstractVector, o)
    n = length(b)
    nb = norm(b)
    allow_nonfinite = o["simul.allow_nonfinite_values"]
    _pf_zero_step(nb, b, o) && return zeros(n)
    clean(x) = allow_nonfinite ? x : map(v -> isfinite(v) ? v : 0.0, x)
    relres(x) = (r = norm(b - A * x) / nb; isfinite(r) ? r : Inf)
    tol = 1e-6
    x = clean(_pf_backslash(A, b))
    relres(x) <= tol && return x
    _pf_robust_notice(:krylov)
    x = _pf_bicgstab(A, b, x, tol, min(n, 20))
    relres(x) <= tol && return x
    old_x, old_r = x, relres(x)
    x = _pf_bicgstab(A, b, zeros(n), tol, min(n, 20))
    relres(x) <= tol && return x
    x = clean(x)
    old_r < relres(x) && (x = old_x)
    x = _pf_gmres(A, b, x, tol, min(n, 10))
    relres(x) <= tol && return x
    x = clean(x)
    old_x, old_r = x, relres(x)
    x = _pf_gmres(A, b, zeros(n), tol, min(n, 10))
    relres(x) <= tol && return x
    x = clean(x)
    old_r < relres(x) && (x = old_x)
    old_x, old_r = x, relres(x)
    D = Matrix(A)
    all(isfinite, D) && all(isfinite, b) || return x           # a Newton step went to NaN or Inf: the step fails, the homotopy goes on
    x = clean(pinv(D) * b)
    old_r < relres(x) && (x = old_x)
    x
end

function _pf_boundaries(m::Model, endo::AbstractMatrix, periods::Int)
    lag, lead, n = m.info["maximum_lag"], m.info["maximum_lead"], m.n_endo
    y0 = lag > 0 ? Vector{Float64}(endo[:, lag]) : fill(NaN, n)
    yT = lead > 0 ? Vector{Float64}(endo[:, lag+periods+1]) : fill(NaN, n)
    y0, yT
end

"compute_maxerror.m (the infinity norm keeps NaN, unlike max(abs()))."
function _pf_maxerror(m::Model, P::PFStacked, endo, exo, periods)
    lag = m.info["maximum_lag"]
    uses_bytecode(m) && return _pf_norm_inf(bytecode_residuals(m, endo, Matrix{Float64}(transpose(exo)), P.params, P.ss, periods))
    y0, yT = _pf_boundaries(m, endo, periods)
    res, _ = evaluate!(P, endo[:, lag+1:lag+periods], y0, yT, exo[:, lag+1:lag+periods], false)
    _pf_norm_inf(res)
end

# ------------------------------------------------------------------------------------------ solvers
"""
controlled_paths_substitute_stacked_jacobian.m: in each controlled period the columns of the exogenized
variables are replaced by the derivatives of the equations with respect to the endogenized exogenous variables.
`Jconst` (n x (3n + nx)) is the constant Jacobian of a linear model, else it is evaluated at each period.
"""
function _pf_cp_substitute(m::Model, P::PFStacked, A::SparseMatrixCSC, Y, y0, yT, X, cp, Jconst=nothing)
    n, T, f = m.n_endo, size(Y, 2), m.fns
    full = hcat(y0, Y, yT)
    I, J, V = findnz(A)
    drop = Set{Int}()
    nI, nJ, nV = Int[], Int[], Float64[]
    for p in 1:T
        c = cp[p]
        isempty(c.exo_ids) && continue
        Jf = Jconst
        if Jf === nothing
            vals = dynamic_jac_values(m, vec(full[:, p:p+2]), X[:, p], P.params, P.ss)
            Jf = sparse(f.g1_rows, f.g1_cols, vals, n, 3n + m.n_exo)
        end
        for (k, id) in enumerate(c.exo_ids)
            col = (p - 1) * n + id
            push!(drop, col)
            g = Jf[:, 3n + c.endo_ids[k]]
            for (r, v) in zip(findnz(g)...)
                push!(nI, (p - 1) * n + r); push!(nJ, col); push!(nV, v)
            end
        end
    end
    keep = [!(j in drop) for j in J]
    sparse(vcat(I[keep], nI), vcat(J[keep], nJ), vcat(V[keep], nV), size(A, 1), size(A, 2))
end

"sim1.m: Newton's method on the stacked system. Returns (endo, success, err, iter); with controlled paths `cp` the solved exogenous variables are written into `exo`."
function _pf_sim1(m::Model, P::PFStacked, endo, exo, periods, o, log, cp=nothing)
    lag, n = m.info["maximum_lag"], m.n_endo
    endo = copy(endo)
    cp = _pf_cp_active(cp) ? cp : nothing
    if cp !== nothing
        o["endogenous_terminal_period"] && throw(PerfectForesightError("The endogenous_terminal_period option not available with perfect_foresight_controlled_paths or shock_paths+exogenize"))
        for p in 1:periods
            isempty(cp[p].exo_ids) || (endo[cp[p].exo_ids, lag+p] = cp[p].values)
        end
    end
    y0, yT = _pf_boundaries(m, endo, periods)
    Y = endo[:, lag+1:lag+periods]
    X = exo[:, lag+1:lag+periods]
    T, tolf, maxit = periods, o["dynatol.f"], o["simul.maxit"]
    it, converged, err = 1, false, NaN
    first_iter = Ref{Any}(nothing)
    slu_restart!(_pf_pattern(P, periods).slu)
    while !converged && it <= maxit
        res, A = evaluate!(P, Y, y0, yT, X[:, 1:T])
        it == 1 && o["simul.check_jacobian_singularity"] &&
            check_jacobian_for_singularity(Matrix{Float64}(cp === nothing ? A : _pf_cp_substitute(m, P, A, Y, y0, yT, X, cp)), m.endo_names, _jacobian_tolerance(m))
        if o["endogenous_terminal_period"] && it > 1
            for k in 1:T
                if _pf_norm_inf(view(res, (k-1)*n+1:k*n)) < tolf / 1e7
                    if k < T
                        keep = k * n
                        res, A = res[1:keep], A[1:keep, 1:keep]
                        yT = Y[:, k+1]
                        endo[:, lag+k+1:lag+T] .= Y[:, k+1:end]
                        Y, T = Y[:, 1:k], k
                    end
                    break
                end
            end
        end
        err = _pf_norm_inf(res)
        _pftrace(() -> "N it=$it err=$(_pfhex(err)) y1=$(_pfhex(Y[1])) yend=$(_pfhex(Y[end]))")
        log("Iter: $it,\t err. = $(@sprintf("%g", err))")
        if err < tolf
            converged = true
        else
            cp === nothing || (A = _pf_cp_substitute(m, P, A, Y, y0, yT, X, cp))
            dy = o["simul.robust_lin_solve"] ? _pf_lin_solve_robust(A, res, o) :
                 o["stack_solve_algo"] in (2, 3) && !o["lmmcp.status"] ? _pf_lin_solve_iter(A, res, o, first_iter, periods, tolf) :
                                               _pf_lin_solve(A, res, o, cp === nothing ? _pf_pattern(P, periods) : nothing)
            _pftrace(() -> "L sing=? dy1=$(_pfhex(dy[1])) dyn=$(_pfhex(_ssum(abs.(dy)))) nnz=$(nnz(A))")
            mdy = reshape(dy, n, T)
            Y = Y .- mdy
            if cp !== nothing
                for p in 1:T
                    c = cp[p]
                    isempty(c.exo_ids) && continue
                    X[c.endo_ids, p] .-= mdy[c.exo_ids, p]
                    Y[c.exo_ids, p] = c.values
                end
            end
        end
        it += 1
    end
    cp === nothing || (exo[:, lag+1:lag+periods] .= X)
    endo[:, lag+1:lag+T] .= Y
    o["endogenous_terminal_period"] && (err = _pf_maxerror(m, P, endo, exo, periods))
    success = converged && all(isfinite, Y)
    endo, success, err, it                    # Dynare's count: residual evaluations + 1
end

"Residuals of the linear stacked system `J * [y(t-1); y(t); y(t+1); x(t)]` as a function of the unknowns, for `dynare_solve`'s blocks."
struct PFLinEval
    J::SparseMatrixCSC{Float64,Int}
    y0::Vector{Float64}
    yT::Vector{Float64}
    dx::Matrix{Float64}                       # n_exo x T
    n::Int
    T::Int
end
function _pf_lin_period(f::PFLinEval, z, t)
    n = f.n
    f.J * vcat(t == 1 ? f.y0 : view(z, (t-2)*n+1:(t-1)*n), view(z, (t-1)*n+1:t*n), t == f.T ? f.yT : view(z, t*n+1:(t+1)*n), view(f.dx, :, t))
end
(f::PFLinEval)(z) = reduce(vcat, [_pf_lin_period(f, z, t) for t in 1:f.T])
function _eval_rows(f::PFLinEval, z, rows)
    n = f.n; out = Vector{Float64}(undef, length(rows)); last = 0; r = Float64[]
    for (i, k) in enumerate(rows)
        t = (k - 1) ÷ n + 1
        t == last || (r = _pf_lin_period(f, z, t); last = t)
        out[i] = r[(k - 1) % n + 1]
    end
    out
end
"The constant Jacobian of a linear stacked system."
struct PFConstJac
    A::SparseMatrixCSC{Float64,Int}
end
(j::PFConstJac)(z) = j.A
_eval_block(j::PFConstJac, z, rows, cols) = _sparse_block(j.A, rows, cols)
"`A[rows, cols]` without `getindex`'s work arrays of the size of `A`."
function _sparse_block(A::SparseMatrixCSC, rows, cols)
    8 * length(rows) > size(A, 1) && return A[rows, cols]
    rpos = Dict{Int,Int}(r => i for (i, r) in enumerate(rows))
    I, J, W = Int[], Int[], Float64[]
    rv, nz = rowvals(A), nonzeros(A)
    for (j, c) in enumerate(cols), k in nzrange(A, c)
        i = get(rpos, rv[k], 0); i == 0 && continue
        push!(I, i); push!(J, j); push!(W, nz[k])
    end
    sparse(I, J, W, length(rows), length(cols))
end

"sim1_linear.m: one linear solve around the (terminal) steady state."
function _pf_sim1_linear(m::Model, P::PFStacked, endo, exo, periods, ss, xss, params, o, nocheck, cp=nothing)
    lag, n, nx = m.info["maximum_lag"], m.n_endo, m.n_exo
    cp = _pf_cp_active(cp) ? cp : nothing
    if cp !== nothing
        endo = copy(endo)
        for p in 1:periods
            isempty(cp[p].exo_ids) || (endo[cp[p].exo_ids, lag+p] = cp[p].values)
        end
    end
    y3 = repeat(ss, 3)
    d1 = dynamic_resid(m, y3, xss, params, ss)
    if !nocheck && !(maximum(abs, d1) <= DYNARE_TOLF)
        throw(PerfectForesightError("linear_approximation: the Jacobian is not evaluated at the steady state " *
                                    "(max |residual| at oo_.steady_state = $(@sprintf("%.3e", maximum(abs, d1))))"))
    end
    vals = dynamic_jac_values(m, y3, xss, params, ss)
    f = m.fns
    J = sparse(f.g1_rows, f.g1_cols, vals, n, 3n + nx)
    dy, dx = endo .- ss, exo .- xss
    y0, yT = _pf_boundaries(m, dy, periods)
    replace!(y0, NaN => 0.0); replace!(yT, NaN => 0.0)
    function residuals(Y)
        full = hcat(y0, Y, yT)
        out = zeros(n, periods)
        for t in 1:periods
            z = vcat(vec(view(full, :, t:t+2)), dx[:, lag+t])
            out[:, t] = J * z
        end
        vec(out)
    end
    Y = dy[:, lag+1:lag+periods]
    res = residuals(Y)
    K = length(P.sel)
    pat = _pf_pattern(P, periods)
    A, perm, V = pat.A, pat.perm, pat.V
    for t in 1:periods
        V[:, t] .= vals[P.sel]
    end
    nz = A.nzval
    for i in eachindex(nz)
        nz[i] = V[perm[i]]
    end
    if cp !== nothing
        A = _pf_cp_substitute(m, P, A, repeat(ss, 1, periods), ss, ss, repeat(xss, 1, periods), cp, J)
    end
    if Int(get(o, "stack_solve_algo", 0)) == 7
        # solve_stacked_linear_problem.m: dynare_solve with solve_algo, dynatol.f, dynatol.x and simul.maxit on the linear stacked system
        (!nocheck && maximum(abs, d1) > 1e-12) && throw(PerfectForesightError("Jacobian is not evaluated at the steady state!"))
        z, ok = _dynare_solve(PFLinEval(J, y0, yT, Matrix{Float64}(dx[:, lag+1:lag+periods]), n, periods), PFConstJac(A), vec(copy(Y)); tolf=o["dynatol.f"], tolx=o["dynatol.x"], maxit=o["simul.maxit"],
                              algo=Int(get(o, "solve_algo", 4)), rng=dynare_rng(m), bugs=_model_replicate_bugs(m), warn=msg -> warn_once(m, msg), ilu=_steady_ilu(m), flags=solve_flags(m))
        Y = reshape(z, n, periods)
        out = copy(endo)
        out[:, lag+1:lag+periods] .= Y .+ ss
        return out, ok && all(isfinite, Y), _pf_norm_inf(residuals(Y)), 0
    end
    # sim1_linear.m solves with lin_solve.m: a residual with norm below sqrt(eps) (tiny shocks) gives x = 0, and the simulation "succeeds"
    # with the initial guess unchanged (bug `lin-solve-zero-step`). Corrected: the system is solved.
    zero_step = norm(res) < sqrt(eps()) && !all(iszero, res) && dynare_bug("lin-solve-zero-step", get(o, "replicate_dynare_bugs", false))
    mdy = reshape(zero_step ? zeros(length(res)) : octave_exact() && osparse_available() ? osparse_mldivide(A, res) : _pf_lu_solve(A, res), n, periods)
    Y = Y .- mdy
    if cp !== nothing
        for p in 1:periods
            c = cp[p]
            isempty(c.exo_ids) && continue
            Y[c.exo_ids, p] = c.values .- ss[c.exo_ids]
            dx[c.endo_ids, lag+p] .-= mdy[c.exo_ids, p]
            exo[c.endo_ids, lag+p] = dx[c.endo_ids, lag+p] .+ xss[c.endo_ids]
        end
    end
    err = _pf_norm_inf(residuals(Y))
    success = all(isfinite, Y) && isfinite(err)
    out = copy(endo)
    out[:, lag+1:lag+periods] .= Y .+ ss
    out, success, err, 1
end

"""
One period of a purely backward, purely forward or static model: dynare_solve's convention that a guess
whose residuals are already below tolf is returned unchanged, then Newton's method, then a trust-region
method.
"""
function _pf_solve_period(m::Model, guess, fixed_lag, fixed_lead, x, params, ss, o)
    n = m.n_endo
    tolf, maxit = o["dynatol.f"], o["simul.maxit"]
    stack(z) = vcat(fixed_lag, z, fixed_lead)
    f(z) = dynamic_resid(m, stack(z), x, params, ss)
    jac(z) = dynamic_jac_current(m, stack(z), x, params, ss)
    # sim1_purely_backward/forward/static.m: dynare_solve(..., options_.simul.maxit, options_.dynatol.f, options_.dynatol.x, options_, ...)
    algo = Int(get(o, "solve_algo", 4))
    tolx = Float64(get(o, "dynatol.x", 1e-5))
    z0 = Vector{Float64}(guess)
    r = try
        _dynare_solve(f, jac, z0; tolf=tolf, tolx=tolx, maxit=maxit, algo=algo, warn=msg -> warn_once(m, msg), ilu=_steady_ilu(m), flags=solve_flags(m))
    catch e
        e isa Union{LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,DomainError} || rethrow()
        (z0, false)
    end
    r[2] ? (r[1], true) : (z0, false)
end

"sim1_purely_backward.m, sim1_purely_forward.m, sim1_purely_static.m."
function _pf_sim1_recursive(m::Model, endo, exo, periods, params, ss, o)
    n, lag = m.n_endo, m.info["maximum_lag"]
    endo = copy(endo)
    nan = fill(NaN, n)
    backward = m.info["maximum_endo_lag"] > 0
    forward = m.info["maximum_endo_lead"] > 0
    success = true
    if Int(get(o, "solve_algo", 4)) in (12, 14)
        # sim1_purely_*.m with solve_algo 12 or 14: the time-recursive blocks (src/time_recursive.jl); a failed block does not stop the loop
        B = time_recursive_blocks(m)
        algo = Int(o["solve_algo"])
        if backward
            for it in lag+1:lag+periods
                y = endo[:, it-1]
                yd, failed = _trb_period(m, B, vcat(y, y, nan), exo[:, it], params, ss, 1, o, algo)
                endo[:, it] = yd[n+1:2n]
                isempty(failed) || (success = false)
            end
        elseif forward
            for it in lag+periods:-1:lag+1
                yf = endo[:, it+1]
                yd, failed = _trb_period(m, B, vcat(nan, yf, yf), exo[:, it], params, ss, 2, o, algo)
                endo[:, it] = yd[n+1:2n]
                isempty(failed) || (success = false)
            end
        else
            y = endo[:, 1]
            for it in 1:periods
                yd, failed = _trb_period(m, B, vcat(nan, y, nan), exo[:, it], params, ss, 1, o, algo)
                endo[:, it] = yd[n+1:2n]
                isempty(failed) || (success = false)
                y = endo[:, it]
            end
        end
        return endo, success
    end
    if backward
        for it in lag+1:lag+periods
            y = endo[:, it-1]
            z, ok = _pf_solve_period(m, y, y, nan, exo[:, it], params, ss, o)
            endo[:, it] = z
            ok || (success = false; break)
        end
    elseif forward
        for it in lag+periods:-1:lag+1
            yf = endo[:, it+1]
            z, ok = _pf_solve_period(m, yf, nan, yf, exo[:, it], params, ss, o)
            endo[:, it] = z
            ok || (success = false; break)
        end
    else
        y = endo[:, 1]
        for it in 1:periods
            y, ok = _pf_solve_period(m, y, nan, nan, exo[:, it], params, ss, o)
            success = success && ok
            endo[:, it] = y
        end
    end
    endo, success
end

# ------------------------------------------------------------------------------------------ LMMCP
"""
(lower bounds, upper bounds, equation order) from the complementarity conditions of the model
(`[mcp = 'r > 0']` tags or the `⟂` syntax), as Dynare's dynamic_complementarity_conditions and
M_.dynamic_mcp_equations_reordering. Equation `order[i]` is paired with variable `i`.
"""
function complementarity_conditions(m::Model)
    n = m.n_endo
    lb, ub = fill(-Inf, n), fill(Inf, n)
    order = collect(1:n)
    eqs = Any[eq for eq in get_or(m.raw, "model", []) if eq isa AbstractDict]
    for (i, eq) in enumerate(eqs)
        tags = get(eq, "tags", nothing)
        cc = get(eq, "complementarity_condition", nothing)
        if tags isa AbstractDict && haskey(tags, "mcp") && (cc === nothing || isempty(cc))
            throw(ModelError("an [mcp=...] tag the preprocessor did not turn into a complementarity condition"))
        end
        (cc === nothing || isempty(cc)) && continue
        (length(eqs) != n || !haskey(m.ie, cc["variable"])) &&
            throw(ModelError("complementarity condition on something else than an endogenous variable"))
        v = m.ie[cc["variable"]]
        get(cc, "lower_bound", nothing) in (nothing, "") || (lb[v] = Float64(_value(m, cc["lower_bound"])))
        get(cc, "upper_bound", nothing) in (nothing, "") || (ub[v] = Float64(_value(m, cc["upper_bound"])))
        j = findfirst(==(i), order)
        order[v], order[j] = order[j], order[v]
    end
    lb, ub, order
end

has_complementarity(m::Model) = any(eq -> eq isa AbstractDict && ((get(eq, "complementarity_condition", nothing) !== nothing &&
        !isempty(eq["complementarity_condition"])) || (get(eq, "tags", nothing) isa AbstractDict && haskey(eq["tags"], "mcp"))),
        get_or(m.raw, "model", []))

function _lmmcp_phi(x, F, lb, ub, l1, l2, idx)
    n = length(x)
    y = zeros(2n)
    for i in 1:n
        xi, Fi, li, ui = x[i], F[i], lb[i], ub[i]
        phi_u = sqrt((ui - xi)^2 + Fi^2) - ui + xi + Fi
        if idx[i] == 0
            y[i] = -l1 * Fi
            y[n+i] = -l2 * Fi
        elseif idx[i] == 1
            y[i] = l1 * (-xi + li - Fi + sqrt((xi - li)^2 + Fi^2))
            y[n+i] = l2 * max(0, xi - li) * max(0, Fi)
        elseif idx[i] == 2
            y[i] = -l1 * phi_u
            y[n+i] = l2 * max(0, ui - xi) * max(0, -Fi)
        else
            y[i] = l1 * (sqrt((xi - li)^2 + phi_u^2) - xi + li - phi_u)
            y[n+i] = l2 * (max(0, xi - li) * max(0, Fi) + max(0, ui - xi) * max(0, -Fi))
        end
    end
    y
end

"An element of the C-subdifferential of Phi (subfunction DPhi of lmmcp.m)."
function _lmmcp_dphi(x, F, DF, lb, ub, l1, l2, idx)
    n, null = length(x), 1e-8
    beta_l = [abs(x[i] - lb[i]) <= null && abs(F[i]) <= null for i in 1:n]
    beta_u = [abs(ub[i] - x[i]) <= null && abs(F[i]) <= null for i in 1:n]
    z = Float64.(beta_l .| beta_u)
    DFz = DF * z
    Da, Db, s, e = zeros(n), zeros(n), zeros(n), zeros(n)
    for i in 1:n
        xi, Fi, li, ui, zi, Di = x[i], F[i], lb[i], ub[i], z[i], DFz[i]
        alpha_l = xi - li >= -null && Fi >= -null
        alpha_u = ui - xi >= -null && Fi <= null
        denz = max(null, sqrt(zi^2 + Di^2))
        k = idx[i]
        if k == 0
            Db[i] = -1; s[i] = -1
        elseif k == 1
            den1 = max(null, sqrt((xi - li)^2 + Fi^2))
            if !beta_l[i]
                Da[i], Db[i] = (xi - li) / den1 - 1, Fi / den1 - 1
            else
                Da[i], Db[i] = zi / denz - 1, Di / denz - 1
            end
            if alpha_l; s[i] = xi - li; e[i] = Fi; end
        elseif k == 2
            den1 = max(null, sqrt((ui - xi)^2 + Fi^2))
            if !beta_u[i]
                Da[i], Db[i] = (ui - xi) / den1 - 1, -Fi / den1 - 1
            else
                Da[i], Db[i] = -zi / denz - 1, -Di / denz - 1
            end
            if alpha_u; s[i] = xi - ui; e[i] = Fi; end
        else
            phi = -ui + xi + Fi + sqrt((ui - xi)^2 + Fi^2)
            den1 = max(null, sqrt((xi - li)^2 + phi^2))
            den3 = max(null, sqrt((ui - xi)^2 + Fi^2))
            den4 = max(null, sqrt(zi^2))
            if !beta_u[i]
                ci, di = (xi - ui) / den3 + 1, Fi / den3 + 1
            else
                ci, di = 1 + zi / denz, 1 + Di / denz
            end
            if !beta_l[i]
                ai, bi = (xi - li) / den1 - 1, phi / den1 - 1
            else
                ai, bi = zi / den4 - 1, (ci * zi + di * Di) / den4 - 1
            end
            Da[i], Db[i] = ai + bi * ci, bi * di
            if alpha_l && alpha_u
                s[i], e[i] = 2xi - li - ui, 2Fi
            elseif alpha_l
                s[i], e[i] = xi - li, Fi
            elseif alpha_u
                s[i], e[i] = xi - ui, Fi
            end
        end
    end
    H1 = spdiagm(Db) * DF + spdiagm(Da)
    H2 = spdiagm(s) * DF + spdiagm(e)
    vcat(l1 * H1, l2 * H2)
end

"""
min |H d - rhs| (H is 2n x n). Small problems (n < 100, as in lmmcp.m) use the regularised least-squares
problem `[H; sqrt(mu) I] d = [rhs; 0]`; large ones the sparse least-squares solution (sparse QR, as MATLAB's
backslash does).
"""
function _lmmcp_least_squares(H::SparseMatrixCSC, rhs, mu)
    n = size(H, 2)
    if mu !== nothing
        M = vcat(Matrix(H), sqrt(mu) * Matrix(1.0I, n, n))
        all(isfinite, M) || return fill(NaN, n)
        return M \ vcat(rhs, zeros(n))
    end
    all(isfinite, nonzeros(H)) || return fill(NaN, n)
    try
        d = qr(H) \ rhs
        all(isfinite, d) && return d
    catch e
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || e isa ErrorException || e isa ArgumentError || rethrow()
    end
    N = H' * H
    F = lu(N; check=false)
    if issuccess(F)
        d = F \ (H' * rhs)
        d = d + F \ (H' * (rhs - H * d))
        all(isfinite, d) && return d
    end
    fill(NaN, n)
end

"""
    lmmcp(fun, x, lb, ub; tolfun=nothing, maxiter=500, log=nothing) -> (x, F, exitflag, iterations)

Port of Dynare's `lmmcp.m` (Kanzow and Petra's semismooth least-squares method for mixed complementarity
problems, with the projected Levenberg-Marquardt preprocessor). `fun(x, jac)` returns `(F, DF)` (`DF`
sparse, or `nothing` when `jac` is false). Solves lb = x => F >= 0, lb < x < ub => F = 0, x = ub => F <= 0.
`exitflag` is 1 when the merit function 0.5 |Phi|^2 is below 0.5 tolfun^2.
"""
function lmmcp(fun, x0, lb, ub; tolfun=nothing, maxiter=500, log=nothing)
    beta, Big, delta0, deltamin, eta, kwatch, lambda1, m = 0.55, 1e10, 5.0, 1.0, 0.95, 20, 0.1, 10
    null, presteps, sigma, sigma1, sigma2, tmin = 1e-10, 20, 1e-4, 0.5, 2.0, 1e-12
    tolfun = tolfun === nothing ? sqrt(eps(Float64)) : Float64(tolfun)
    eps2, lambda2 = 0.5 * tolfun^2, 1 - lambda1
    log === nothing && (log = s -> nothing)
    x = max.(lb, min.(Vector{Float64}(x0), ub))
    n = length(x)
    idx = zeros(Int, n)
    for i in 1:n
        (lb[i] > -Big && ub[i] > Big) && (idx[i] = 1)
        (lb[i] < -Big && ub[i] < Big) && (idx[i] = 2)
        (lb[i] > -Big && ub[i] < Big) && (idx[i] = 3)
    end
    small = n < 100
    phi(x, F) = _lmmcp_phi(x, F, lb, ub, lambda1, lambda2, idx)
    dphi(x, F, DF) = _lmmcp_dphi(x, F, DF, lb, ub, lambda1, lambda2, idx)
    function psi(P)
        v = 0.5 * dot(P, P)
        isfinite(v) ? v : Inf
    end
    function direction(DPhi, Phi, k, scale)
        mu = nothing
        if small
            mu = 1e-16
            N = Matrix(DPhi' * DPhi)
            if !all(isfinite, N) || cond(N, 1) > 1e25
                mu = scale / (k + 1)
            end
        end
        _lmmcp_least_squares(DPhi, -Phi, mu)
    end
    Fx, DFx = fun(x, true)
    Phix = phi(x, Fx)
    normPhix, Psix = _vnorm(Phix), psi(Phix)
    DPhix = dphi(x, Fx, DFx)
    DPsix = DPhix' * Phix
    start = (copy(x), Fx, DFx, Phix, Psix, DPhix, DPsix)
    k = k_main = 0
    aux = zeros(m)
    aux[1] = Psix
    MaxPsi = Psix
    best = (k, copy(x), Fx, Phix, Psix, DPhix, DPsix)
    delta = delta0
    # ---- preprocessor: projected Levenberg-Marquardt steps
    normp = 1.0
    while k < presteps && Psix > eps2 && normp > null
        k += 1
        p = direction(DPhix, Phix, k, 1e-6)
        normp = _vnorm(p)
        isfinite(normp) || break
        lbnew = max.(min.(lb .- x, 0), -delta)
        ubnew = min.(max.(ub .- x, 0), delta)
        d = max.(lbnew, min.(p, ubnew))
        x = x .+ d
        Fx, DFx = fun(x, true)
        Phinew = phi(x, Fx)
        normnew = _vnorm(Phinew)
        if normnew <= eta * normPhix
            delta = max(deltamin, sigma2 * delta)
        elseif normnew > 5 * eta * normPhix
            delta = max(deltamin, sigma1 * delta)
        end
        Phix, Psix, normPhix = Phinew, psi(Phinew), normnew
        DPhix = dphi(x, Fx, DFx)
        DPsix = DPhix' * Phix
        log(@sprintf("%4d %24.5e (preprocessor)", k, Psix))
    end
    if Psix < eps2
        return x, Fx, 1, k
    end
    x, Fx, DFx, Phix, Psix, DPhix, DPsix = start
    x = copy(x)
    # ---- main algorithm: Levenberg-Marquardt direction with a nonmonotone Armijo rule
    while k < maxiter && Psix > eps2
        d = direction(DPhix, Phix, k, 1e-1)
        all(isfinite, d) || break
        t = 1.0
        xnew = x .+ d
        Fnew, _ = fun(xnew, false)
        Phinew = phi(xnew, Fnew)
        Psinew = psi(Phinew)
        const_ = sigma * dot(DPsix, d)
        while !(Psinew <= MaxPsi + const_ * t) && t > tmin
            t *= beta
            xnew = x .+ t .* d
            Fnew, _ = fun(xnew, false)
            Phinew = phi(xnew, Fnew)
            Psinew = psi(Phinew)
        end
        x, Phix, Psix = xnew, Phinew, Psinew
        Fx, DFx = fun(x, true)
        DPhix = dphi(x, Fx, DFx)
        DPsix = DPhix' * Phix
        k += 1
        k_main += 1
        aux[mod(k_main, m)+1] = Psix
        MaxPsi = k_main <= 5 ? Psix : maximum(aux)
        if Psix < best[5]
            best = (k, copy(x), Fx, Phix, Psix, DPhix, DPsix)
        elseif k - best[1] > kwatch
            _, x, Fx, Phix, Psix, DPhix, DPsix = best
            x = copy(x)
            MaxPsi = Psix
        end
        log(@sprintf("%4d %24.5e %11.7g", k, Psix, t))
    end
    flag = Psix <= eps2 ? 1 : (k >= maxiter ? 0 : -1)
    x, Fx, flag, k
end

"solve_stacked_problem.m with solve_algo=10 (LMMCP), then its own treatment of the residuals of equations whose variable sits on a bound."
function _pf_solve_mcp(m::Model, P::PFStacked, endo, exo, periods, lb, ub, o, log)
    lag, n = m.info["maximum_lag"], m.n_endo
    y0, yT = _pf_boundaries(m, endo, periods)
    X = exo[:, lag+1:lag+periods]
    LB, UB = repeat(lb, periods), repeat(ub, periods)
    function fun(z, jac)
        res, A = evaluate!(P, reshape(z, n, periods), y0, yT, X, jac)
        copy(res), A === nothing ? nothing : copy(A)
    end
    z, F, flag, it = lmmcp(fun, vec(endo[:, lag+1:lag+periods]), LB, UB; tolfun=get(o, "lmmcp.tolfun", nothing),
                           maxiter=get(o, "lmmcp.maxiter", 500), log=log)
    e = eps(Float64)
    bounded = isfinite.(LB) .| isfinite.(UB)
    F = [(bounded[i] && (z[i] <= LB[i] + e || z[i] >= UB[i] - e)) ? 0.0 : F[i] for i in eachindex(F)]
    out = copy(endo)
    out[:, lag+1:lag+periods] .= reshape(z, n, periods)
    out, flag == 1 && all(isfinite, z), _pf_norm_inf(F), it
end

# ------------------------------------------------------------------------------------------ driver
"State of one perfect_foresight_solver call (the fields of oo_ and M_ it reads)."
mutable struct PFSim
    m::Model
    params::Vector{Float64}
    o::Dict{String,Any}
    endo::Matrix{Float64}
    exo::Matrix{Float64}
    ss::Vector{Float64}
    xss::Vector{Float64}
    ss0::Union{Nothing,Vector{Float64}}
    xss0::Union{Nothing,Vector{Float64}}
    verbose::Bool
    lag::Int
    lead::Int
    mcp::Any
    problems::Dict{Vector{Float64},PFStacked}
    solver::String
    cp::Any                    # controlled paths by period (Vector{PFCP}) or nothing
    prev::Any                  # marginal linearization with expectation errors: (sim1, sim2) of the previous information period, or nothing
end

function PFSim(m::Model, params, o, endo, exo, ss, xss, ss0, xss0, verbose)
    mcp = nothing
    if o["lmmcp.status"]
        (o["linear_approximation"] || get(o, "linear", false)) &&
            throw(ModelError("lmmcp together with model(linear) or linear_approximation is not implemented"))
        mcp = complementarity_conditions(m)
    end
    PFSim(m, Vector{Float64}(params), o, endo, exo, ss, xss, ss0, xss0, verbose, m.info["maximum_lag"], m.info["maximum_lead"], mcp,
          Dict{Vector{Float64},PFStacked}(), "", nothing, nothing)
end

_pf_log(s::PFSim) = msg -> (s.verbose && println(msg); nothing)

function _pf_problem(s::PFSim, ss)
    get!(s.problems, Vector{Float64}(ss)) do
        length(s.problems) > 4 && empty!(s.problems)
        PFStacked(s.m, s.params, ss; eq_index=s.mcp === nothing ? nothing : s.mcp[3])
    end
end

"""
`options_.solve_algo` as the statements left it (`steady(solve_algo=...)` stays in `options_`; so does `options_.solve_algo = ...`), Dynare's
default 4 otherwise: the value the bytecode MEX file reads.
"""
function _bc_solve_algo(m::Model)
    so = get(m.options, "steady", Dict{String,Any}())
    haskey(so, "solve_algo") && return Int(so["solve_algo"])
    Int(solver_option(m, "solve_algo", 4))
end

"""
perfect_foresight_solver_core.m with the bytecode option: the checks Dynare makes, then `bytecode('dynamic'[, 'block_decomposed'], ...)`
of the MEX file for every `stack_solve_algo` but 1 and 6 (`sim1_lbj.m`, `solve_block_decomposed_problem.m`: ported in src/lbj.jl).
Returns (endo, success, maxerror, iterations).
"""
function _pf_core_bytecode(s::PFSim, endo, exo, ss, xss, periods, cp)
    m, o, info = s.m, s.o, s.m.info
    block = uses_block(m)
    has_lag, has_lead = info["maximum_endo_lag"] > 0, info["maximum_endo_lead"] > 0
    algo = o["lmmcp.status"] ? 7 : o["stack_solve_algo"]
    if o["linear_approximation"]
        algo in (0, 7) || throw(ArgumentError("perfect_foresight_solver: option linear_approximation is only available with stack_solve_algo option equal to 0 or 7"))
        throw(ArgumentError("perfect_foresight_solver: option linear_approximation is not available with the bytecode option"))
    end
    if o["endogenous_terminal_period"]
        algo == 0 || throw(ArgumentError("perfect_foresight_solver: option endogenous_terminal_period is only available with stack_solve_algo option equal to 0"))
        throw(ArgumentError("perfect_foresight_solver: option endogenous_terminal_period is not available with the bytecode option"))
    end
    if _pf_cp_active(cp)
        algo in vcat(0:3, 6:10) || throw(PerfectForesightError("perfect_foresight_controlled_paths or shock_paths+exogenize is only available with stack_solve_algo option equal to 0, 1, 2, 3, 6, 7, 8, 9, 10"))
        throw(PerfectForesightError("perfect_foresight_controlled_paths or shock_paths+exogenize is not available with the bytecode option"))
    end
    algo in (8, 9, 10) && throw(ArgumentError("perfect_foresight_solver: bytecode is not compatible with stack_solve_algo=$algo"))
    n_exo_det(m) > 0 && throw(BytecodeError("the model has varexo_det variables, which JDyn's bytecode interface does not pass to Dynare's MEX file"))
    if block && Bool(bytecode_block_structure(m)["dynamic"]["time_recursive"])
        throw(PerfectForesightError("Internal error: can't perform stacked perfect foresight simulation with time-recursive block decomposition"))
    end
    exo_t = Matrix{Float64}(transpose(exo))
    if algo in (1, 6)
        s.solver = block ? "bytecode block LBJ" : "bytecode LBJ"
        return _pf_lbj_bytecode(s, endo, exo, ss, periods, block)
    end
    s.solver = block ? "bytecode block (Dynare's MEX file)" : "bytecode (Dynare's MEX file)"
    y, success = bytecode_simulate(m, endo, exo_t, s.params, ss, periods; stack_solve_algo=algo, tolf=o["dynatol.f"], maxit=o["simul.maxit"],
                                   markowitz=o["markowitz"], minimal_solving_periods=o["minimal_solving_periods"],
                                   solve_algo=get(o, "solve_algo", nothing) === nothing ? _bc_solve_algo(m) : Int(o["solve_algo"]), block=block, verbose=s.verbose)
    res = bytecode_residuals(m, y, exo_t, s.params, ss, periods)
    y, success, _pf_norm_inf(res), 0
end

"""
perfect_foresight_solver_core.m for `model(block)` without the bytecode option: the checks Dynare makes, then
`solve_block_decomposed_problem.m` (src/block_mfile.jl). Returns (endo, success, maxerror, iterations).
"""
function _pf_core_block(s::PFSim, endo, exo, ss, xss, periods, cp)
    m, o = s.m, s.o
    algo = o["lmmcp.status"] ? 7 : o["stack_solve_algo"]
    if o["linear_approximation"]
        algo in (0, 7) || throw(ArgumentError("perfect_foresight_solver: option linear_approximation is only available with stack_solve_algo option equal to 0 or 7"))
        throw(ArgumentError("perfect_foresight_solver: option linear_approximation is not available with the block option"))
    end
    if o["endogenous_terminal_period"]
        algo == 0 || throw(ArgumentError("perfect_foresight_solver: option endogenous_terminal_period is only available with stack_solve_algo option equal to 0"))
        throw(ArgumentError("perfect_foresight_solver: option endogenous_terminal_period is not available with the block option"))
    end
    if _pf_cp_active(cp)
        algo in vcat(0:3, 6:10) || throw(PerfectForesightError("perfect_foresight_controlled_paths or shock_paths+exogenize is only available with stack_solve_algo option equal to 0, 1, 2, 3, 6, 7, 8, 9, 10"))
        throw(PerfectForesightError("perfect_foresight_controlled_paths or shock_paths+exogenize is not available with the block option"))
    end
    algo == 5 && throw(ArgumentError("PERFECT_FORESIGHT_SOLVER: you can't use stack_solve_algo = 5 without bytecode option"))
    s.mcp === nothing || throw(Unsupported("lmmcp with a model(block): Dynare's solve_block_decomposed_problem.m does not handle complementarity conditions", "option"))
    n_exo_det(m) > 0 && throw(Unsupported("the model has varexo_det variables: JDyn's block functions interface does not pass them", "option"))
    s.solver = "block decomposed (stack_solve_algo=$algo)"
    solve_block_decomposed_problem_mfile(s, endo, exo, ss, periods)
end

"perfect_foresight_solver_core.m: returns (endo, success, maxerror, iterations)."
function _pf_core(s::PFSim, endo, exo, ss, xss, periods, cp=s.cp)
    m, o, info = s.m, s.o, s.m.info
    _pf_check_singularity_warnings(m, o, info["maximum_endo_lag"] > 0, info["maximum_endo_lead"] > 0)
    uses_bytecode(m) && return _pf_core_bytecode(s, endo, exo, ss, xss, periods, cp)
    has_lag, has_lead = info["maximum_endo_lag"] > 0, info["maximum_endo_lead"] > 0
    uses_block(m) && return _pf_core_block(s, endo, exo, ss, xss, periods, cp)
    linear = o["linear_approximation"]
    if (linear || o["endogenous_terminal_period"]) && !(has_lag && has_lead)
        name = linear ? "linear_approximation" : "endogenous_terminal_period"
        throw(ArgumentError("option $name is not available with purely backward, purely forward or static models"))
    end
    algo = o["lmmcp.status"] ? 7 : o["stack_solve_algo"]
    linear && !(algo in (0, 7)) && throw(ArgumentError("perfect_foresight_solver: option linear_approximation is only available with stack_solve_algo option equal to 0 or 7"))
    o["endogenous_terminal_period"] && algo != 0 && throw(ArgumentError("perfect_foresight_solver: option endogenous_terminal_period is only available with stack_solve_algo option equal to 0"))
    get(o, "linear", false) && has_lag && has_lead && algo in (0, 2, 3, 7, 8, 9, 10) && (linear = true)
    if _pf_cp_active(cp)
        o["lmmcp.status"] && throw(PerfectForesightError("perfect_foresight_controlled_paths or shock_paths+exogenize is not available for mixed-complementarity problems (LMMCP or PATH solvers)"))
        has_lag && has_lead || throw(PerfectForesightError("perfect_foresight_controlled_paths or shock_paths+exogenize is not available with purely backward, purely forward or static models"))
    end
    P = _pf_problem(s, ss)
    if s.mcp === nothing && has_lag && has_lead && algo in (1, 6)
        s.solver = "LBJ"
        y, ok, err, iter, _ = _pf_lbj_native(s, endo, exo, ss, periods, cp)
        return y, ok, err, iter
    end
    if s.mcp !== nothing
        s.solver = "lmmcp"
        return _pf_solve_mcp(m, P, endo, exo, periods, s.mcp[1], s.mcp[2], o, _pf_log(s))
    end
    if !(has_lag && has_lead)
        s.solver = "period by period"
        y, success = _pf_sim1_recursive(m, endo, exo, periods, s.params, ss, o)
        return y, success, _pf_maxerror(m, P, y, exo, periods), 0
    end
    # perfect_foresight_solver_core.m, `switch options_.stack_solve_algo` of the general case without bytecode and without block
    algo in (4, 5) && throw(PerfectForesightError("Invalid value of stack_solve_algo option!", nothing))
    algo in (8, 9, 10) && throw(Unsupported("stack_solve_algo=$algo (Dynare: " * (algo == 8 ? "ParU" : algo == 9 ? "PARDISO" : "PARDISO with CGS") *
        " for the linear systems of Newton's method) is not ported; use stack_solve_algo=0 (the same Newton method with a sparse LU)", "option"))
    if linear
        # perfect_foresight_solver_core.m, case 7 with linear_approximation
        algo == 7 && _pf_cp_active(cp) && throw(PerfectForesightError("The combination of the linear or linear_approximation option, stack_solve_algo=7 and perfect_foresight_controlled_paths or shock_paths+exogenize is not supported"))
        s.solver = "linear"
        nocheck = get(get(m.options, "steady", Dict{String,Any}()), "steadystate.nocheck", false) == true
        return _pf_sim1_linear(m, P, endo, exo, periods, ss, xss, s.params, o, nocheck, cp)
    end
    if algo == 7
        s.solver = "dynare_solve on the stacked system"
        return _pf_solve_stacked_problem(s, P, endo, exo, periods, cp)
    end
    s.solver = "stacked Newton"
    _pf_sim1(m, P, endo, exo, periods, o, _pf_log(s), cp)
end

"The stacked residuals (`jac=false`) or Jacobian as a function of the unknowns, for `dynare_solve`: its blocks are often a single equation of one period."
struct PFStackEval
    P::PFStacked
    y0::Vector{Float64}
    yT::Vector{Float64}
    X::Matrix{Float64}
    T::Int
    jac::Bool
end
function (f::PFStackEval)(z)
    r, A = evaluate!(f.P, reshape(z, f.P.n, f.T), f.y0, f.yT, f.X, f.jac)
    f.jac ? SparseMatrixCSC(A.m, A.n, copy(A.colptr), copy(A.rowval), copy(A.nzval)) : copy(r)
end

"Residuals and (with `jac`) the Jacobian's entries of the periods `ts`, computed as `evaluate!` does: `(res, V)` with one column per period."
function _pf_eval_some(f::PFStackEval, z, ts::Vector{Int})
    P = f.P; n, T = P.n, f.T
    res = Matrix{Float64}(undef, n, length(ts)); V = Matrix{Float64}(undef, length(P.er), f.jac ? length(ts) : 0)
    full = Vector{Float64}(undef, 3n)
    fn = P.m.fns
    for (c, t) in enumerate(ts)
        copyto!(full, 1, t == 1 ? f.y0 : z, t == 1 ? 1 : (t - 2) * n + 1, n)
        copyto!(full, n + 1, z, (t - 1) * n + 1, n)
        copyto!(full, 2n + 1, t == T ? f.yT : z, t == T ? 1 : t * n + 1, n)
        Base.invokelatest(_pf_eval_periods!, view(res, :, c), f.jac ? view(V, :, c:c) : V, _direct(fn.dyn_resid_tt), _direct(fn.dyn_resid), _direct(fn.dyn_g1_tt), _direct(fn.dyn_g1), full,
                          view(f.X, :, t:t), P.params, P.ss, 1, n, P.nx, P.tbuf, P.rbuf, P.gbuf, P.yy, P.xx, P.sel, P.eq_pos, f.jac)
    end
    res, V
end
_pf_block_periods(f::PFStackEval, rows) = unique!(sort!(Int[(r - 1) ÷ f.P.n + 1 for r in rows]))

function _eval_rows(f::PFStackEval, x, rows)
    ts = _pf_block_periods(f, rows)
    3 * length(ts) > f.T && return f(x)[rows]
    res, _ = _pf_eval_some(f, x, ts)
    n = f.P.n
    Float64[res[(r - 1) % n + 1, searchsortedfirst(ts, (r - 1) ÷ n + 1)] for r in rows]
end
function _eval_block(f::PFStackEval, x, rows, cols)
    ts = _pf_block_periods(f, rows)
    3 * length(ts) > f.T && return f(x)[rows, cols]
    P = f.P; n = P.n
    _, V = _pf_eval_some(f, x, ts)
    rpos = Dict{Int,Int}(r => i for (i, r) in enumerate(rows)); cpos = Dict{Int,Int}(c => i for (i, c) in enumerate(cols))
    I, J, W = Int[], Int[], Float64[]
    for (c, t) in enumerate(ts), k in eachindex(P.er)
        i = get(rpos, (t - 1) * n + P.er[k], 0); i == 0 && continue
        j = get(cpos, (t - 2) * n + P.ec[k], 0); j == 0 && continue
        push!(I, i); push!(J, j); push!(W, V[k, c])
    end
    sparse(I, J, W, length(rows), length(cols))
end

"""
solve_stacked_problem.m (`stack_solve_algo = 7`, the non-complementarity case): `dynare_solve` on the stacked system `perfect_foresight_problem`
with `options_.solve_algo`, `options_.simul.maxit`, `options_.dynatol.f` and `options_.dynatol.x`, the Jacobian being the sparse stacked
one. Returns `(endo, success, maxerror, iter)`; `iter` is 0 (the solver reports none).

With controlled paths (perfect_foresight_controlled_paths or shock_paths+exogenize) it is solve_stacked_problem.m's third branch: the
unknowns `z` hold, in each controlled period, the endogenized exogenous variables in the places of the exogenized endogenous ones (their
starting values are the exogenous paths); `controlled_paths_wrapper` puts them into the exogenous paths and the controlled values into the
endogenous ones before `perfect_foresight_problem`, and `controlled_paths_substitute_stacked_jacobian` replaces the Jacobian's columns.
After the solve the exogenous paths are written back into `exo` (in place) and the controlled values into the endogenous paths. The
maximum error is that of the wrapper's residuals at the solver's `z`, as Dynare's `res`.
"""
function _pf_solve_stacked_problem(s::PFSim, P::PFStacked, endo, exo, periods, cp)
    m, o = s.m, s.o
    cp = _pf_cp_active(cp) ? cp : nothing
    lag, n = m.info["maximum_lag"], m.n_endo
    y0, yT = _pf_boundaries(m, endo, periods)
    X = Matrix{Float64}(exo[:, lag+1:lag+periods])
    z0 = Vector{Float64}(vec(endo[:, lag+1:lag+periods]))
    if cp !== nothing
        for p in 1:periods
            c = cp[p]
            isempty(c.exo_ids) && continue
            z0[(p-1)*n .+ c.exo_ids] = X[c.endo_ids, p]
        end
    end
    # controlled_paths_wrapper: (y, exogenous paths) of the unknowns z
    function unwrap(z)
        cp === nothing && return z, X
        y, Xw = copy(z), copy(X)
        for p in 1:periods
            c = cp[p]
            isempty(c.exo_ids) && continue
            Xw[c.endo_ids, p] = z[(p-1)*n .+ c.exo_ids]
            y[(p-1)*n .+ c.exo_ids] = c.values
        end
        y, Xw
    end
    fun = z -> (yx = unwrap(z); copy(evaluate!(P, reshape(yx[1], n, periods), y0, yT, yx[2], false)[1]))
    function funjac(z, jac=true)
        jac || return fun(z), nothing
        y, Xw = unwrap(z)
        r = evaluate!(P, reshape(y, n, periods), y0, yT, Xw, true)
        A = SparseMatrixCSC(r[2].m, r[2].n, copy(r[2].colptr), copy(r[2].rowval), copy(r[2].nzval))
        cp === nothing || (A = _pf_cp_substitute(m, P, A, reshape(y, n, periods), y0, yT, Xw, cp))
        copy(r[1]), A
    end
    jac = z -> funjac(z)[2]
    algo = Int(get(o, "solve_algo", 4))
    tolf, tolx, maxit = o["dynatol.f"], o["dynatol.x"], o["simul.maxit"]
    z, ok = if algo == 9 && !octave_exact() && solve_flags(m).jacobian
        # trust_region.m on the whole sparse system (src/extended_path.jl: the same iterates without the dense detour; in Octave mode the
        # generic dynare_solve path below runs it with Octave's operations)
        f0 = fun(z0)
        if all(isfinite, f0) && maximum(abs, f0) < tolf
            z0, true
        else
            zz, err = _ep_trust_region(funjac, copy(z0), tolf, tolx, maxit, Float64(get(o, "trust_region_initial_step_bound_factor", 1.0)))
            zz, !err
        end
    else
        r = try
            f1, j1 = cp === nothing ? (PFStackEval(P, Vector{Float64}(y0), Vector{Float64}(yT), X, periods, false), PFStackEval(P, Vector{Float64}(y0), Vector{Float64}(yT), X, periods, true)) : (fun, jac)
            _dynare_solve(f1, j1, z0; tolf=tolf, tolx=tolx, maxit=maxit, algo=algo, rng=dynare_rng(m), bugs=_model_replicate_bugs(m),
                          warn=msg -> warn_once(m, msg), ilu=_steady_ilu(m), flags=solve_flags(m))
        catch e
            e isa Union{LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,DomainError} || rethrow()
            (z0, false)
        end
        r[1], r[2]
    end
    res = try fun(z) catch; fill(NaN, length(z)) end
    y, Xw = unwrap(z)
    cp === nothing || (exo[:, lag+1:lag+periods] .= Xw)
    out = copy(endo)
    out[:, lag+1:lag+periods] .= reshape(y, n, periods)
    out, ok && all(isfinite, z), _pf_norm_inf(res), 0
end

function _pf_steady_at(s::PFSim, guess, x)
    o = s.o
    # perfect_foresight_solver.m computes the terminal steady state with options_.markowitz = options_.simul.steady_markowitz
    if uses_bytecode(s.m)
        s.m.cache[:bytecode_steady_markowitz] = o["simul.steady_markowitz"]
        o["simul.steady_solve_algo"] === nothing || (s.m.cache[:bytecode_steady_algo] = Int(_pf_float(o["simul.steady_solve_algo"])))
    end
    try
        tol = o["simul.steady_tolf"] === nothing ? DYNARE_TOLF : _pf_float(o["simul.steady_tolf"])
        tolx = o["simul.steady_tolx"] === nothing ? eps(Float64)^(2 / 3) : _pf_float(o["simul.steady_tolx"])
        # evaluate_steady_state.m with options_.solve_algo = simul.steady_solve_algo (and its tolerances and maxit): Dynare's solver as it
        # is; its errorflag decides (a numerically solved steady state is not checked against tolf again; steady-state files and blocks
        # are, with endval_steady_nocheck)
        ys, _ = _pf_steady(s.m, s.params, guess, x; tol=tol, check=!o["simul.endval_steady_nocheck"],
                           algo=Int(_pf_float(o["simul.steady_solve_algo"])), tolx=tolx, maxit=Int(_pf_float(o["simul.steady_maxit"])), asis=true)
        all(isfinite, ys) || return nothing
        # Dynare accepts the terminal steady state at the residual tolerance (docs registry: homotopy-terminal-steady-state)
        r_acc = try _pf_norm_inf(static_resid(s.m, ys, Vector{Float64}(x), s.params)) catch; 0.0 end
        r_acc > 1e-8 && dynare_bug("homotopy-terminal-steady-state", true)
        return ys
    catch e
        (e isa InterruptException || e isa DynareSolveError) && rethrow()
        return nothing
    finally
        delete!(s.m.cache, :bytecode_steady_markowitz); delete!(s.m.cache, :bytecode_steady_algo)
    end
end

"create_scenario of perfect_foresight_solver.m: (ok, endo, exo, ss, xss)."
function _pf_scenario(s::PFSim, share, shareorig, endoorig, exoorig, endobase, exobase, recompute, endo, ss, xss, periods; exo_cur=nothing)
    lag, lead = s.lag, s.lead
    w = share / shareorig
    exo = (exoorig .* share) ./ shareorig .+ exobase .* (1 - w)       # exoorig*share/shareorig + exobase*(1-share/shareorig), left to right
    for name in s.o["simul.homotopy_exclude_varexo"]
        haskey(s.m.ix, name) || throw(ArgumentError("homotopy_exclude_varexo must only contain exogenous variable names"))
        j = s.m.ix[name]
        exo[j, :] .= exoorig[j, :]
    end
    endo = copy(endo)
    endo[:, 1:lag] .= w .* endoorig[:, 1:lag] .+ (1 - w) .* endobase[:, 1:lag]
    ok = true
    term = lag+periods+1:lag+periods+lead
    if recompute
        saved = endo[:, lag+periods+1:end]
        for j in term
            ys = _pf_steady_at(s, endo[:, j], exo[:, j])
            _pftrace(() -> "SS1 x=$(_pfhex(exo[:, j])) guess=$(_pfhex(endo[:, j])) out=$(_pfhex(something(ys, endo[:, j]))) info=$(ys === nothing ? 20 : 0)")
            if ys === nothing
                ys = _pf_steady_at(s, s.ss0 === nothing ? s.ss : s.ss0, exo[:, j])
                _pftrace(() -> "SS2 out=$(_pfhex(something(ys, endo[:, j]))) info=$(ys === nothing ? 20 : 0)")
            end
            if ys === nothing
                endo[:, lag+periods+1:end] .= saved
                ok = false
                break
            end
            endo[:, j] = ys
        end
        ss, xss = endo[:, end], exo[:, end]
    else
        endo[:, lag+periods+1:end] .= w .* endoorig[:, lag+periods+1:end] .+ (1 - w) .* endobase[:, lag+periods+1:end]
    end
    cps = s.cp
    if _pf_cp_active(s.cp)             # the controlled values follow the share too; the guess of the solved exogenous variables is kept
        cps = [copy(q) for q in s.cp]
        for p in 1:periods
            q = cps[p]
            isempty(q.exo_ids) && continue
            q.values = s.cp[p].values .* share .+ endobase[q.exo_ids, p] .* (1 - share)
            exo[q.endo_ids, lag+p] = exo_cur[q.endo_ids, lag+p]
        end
    end
    ok, endo, exo, ss, xss, cps
end

"perfect_foresight_solver.m with marginal_linearization_previous_raw_sims: (shareorig, endoorig, exoorig) from `sim1`/`sim2` of the previous information period."
function _pf_prev_start(s::PFSim, which::Symbol, exocur, exobase, lag, periods)
    s.prev === nothing && return 1.0, nothing, nothing
    r = getfield(s.prev, which)
    sh = r.share
    exoo = sh .* exocur .+ (1 - sh) .* exobase
    if _pf_cp_active(s.cp)
        for p in 1:periods
            q = s.cp[p]
            isempty(q.exo_ids) && continue
            exoo[q.endo_ids, lag+p] = r.exo[q.endo_ids, lag+p]
        end
    end
    sh, r.endo, exoo
end

"homotopy_loop of perfect_foresight_solver.m."
function _pf_homotopy(s::PFSim, max_share, shareorig, endoorig, exoorig, endobase, exobase, recompute, periods)
    o, lag, lead = s.o, s.lag, s.lead
    log = _pf_log(s)
    completed, step, counter, iteration = 0.0, min(o["simul.homotopy_initial_step_size"], max_share), 0, 0
    endo, exo, ss, xss = copy(endoorig), copy(exoorig), s.ss, s.xss
    maxerror, solver_iter = NaN, 0
    sim = lag+1:lag+periods
    while step > o["simul.homotopy_min_step_size"]
        iteration += 1
        saved_endo, saved_exo = endo, exo
        new_share = completed + step
        if new_share > max_share
            new_share = max_share
            step = new_share - completed
        end
        ok, endo, exo, ss, xss, cps = _pf_scenario(s, new_share, shareorig, endoorig, exoorig, endobase, exobase, recompute, endo, ss, xss, periods; exo_cur=exo)
        success = false
        delete!(s.o, "_block_status")           # per_block_status = [] unless this step's solve gives one
        if ok
            if completed == 0 && !(iteration == 1 && new_share == shareorig)
                # guess: the terminal steady state (the base scenario for models without leads)
                endo[:, sim] .= lead > 0 ? endo[:, lag+periods+1] : endobase[:, sim]
                _pf_cp_active(cps) && (exo[:, sim] .= exobase[:, sim])      # perfect_foresight_solver.m: guess of the exogenous variables with controlled paths
            end
            endo, success, maxerror, solver_iter = _pf_core(s, endo, exo, ss, xss, periods, cps)
        else
            maxerror = NaN
        end
        _pftrace(() -> "HOM it=$iteration share=$(_pfhex(new_share)) ss_ok=$(Int(ok)) ok=$(Int(success)) maxerr=$(_pfhex(maxerror)) ss=$(_pfhex(ss))")
        if o["no_homotopy"] || (iteration == 1 && success && new_share == 1)
            success && (completed = new_share)
            break
        end
        iteration == 1 && log("Entering the homotopy method iterations...")
        log("$iteration\t | $(@sprintf("%1.5f", new_share))\t | $(success ? "succeeded" : "failed")\t | $(@sprintf("%e", maxerror))")
        if success
            completed = new_share
            completed >= max_share && break
            counter += 1
            n_inc = o["simul.homotopy_step_size_increase_success_count"]
            if n_inc > 0 && counter >= n_inc
                counter = 0
                step *= 2
            end
        else
            endo, exo = saved_endo, saved_exo
            counter = 0
            step /= 2
        end
    end
    completed, endo, exo, ss, xss, iteration, maxerror, solver_iter
end

"perfect_foresight_solver.m: returns a Dict with the outcome."
function _pf_solve(s::PFSim, periods::Int)
    m, o, lag, lead = s.m, s.o, s.lag, s.lead
    _pf_check_homotopy_options(o)
    if _pf_cp_active(s.cp)
        for c in s.cp, j in c.endo_ids
            m.exo_names[j] in o["simul.homotopy_exclude_varexo"] && throw(PerfectForesightError("Exogenous $(m.exo_names[j]) cannot be in the homotopy_exclude_varexo option and a " *
                "perfect_foresight_controlled_paths or shock_paths+exogenize block at the same time"))
        end
    end
    rows = lag + periods + lead
    (size(s.endo) == (m.n_endo, rows) && size(s.exo) == (m.n_exo, rows)) ||
        throw(ArgumentError("endo and exo must have $rows columns (maximum_lag + periods + maximum_lead)"))
    base_ss, base_x = s.ss0 === nothing ? (s.ss, s.xss) : (s.ss0, s.xss0)
    endobase, exobase = repeat(base_ss, 1, rows), repeat(base_x, 1, rows)
    if o["simul.endval_steady"]
        lead == 0 && throw(ArgumentError("option endval_steady cannot be used on a purely backward or static model"))
        recompute = true
    elseif s.ss0 !== nothing
        recompute = true
        tol = o["simul.steady_tolf"] === nothing ? DYNARE_TOLF : _pf_float(o["simul.steady_tolf"])
        for j in lag+periods+1:rows
            r = _pf_norm_inf(static_resid(m, s.endo[:, j], s.exo[:, j], s.params))
            if !(r <= tol)
                recompute = false
                break
            end
        end
    else
        recompute = false
    end
    endoorig, exoorig = s.endo, s.exo
    max_share = o["simul.homotopy_max_completion_share"]
    # starting point of the homotopy: the current paths, or (pfwee with marginal linearization after information period 1) the
    # first raw simulation of the previous information period
    shareorig0, endoorig0, exoorig0 = _pf_prev_start(s, :sim1, exoorig, exobase, lag, periods)
    completed, endo, exo, ss, xss, iteration, maxerror, solver_iter = _pf_homotopy(s, max_share, shareorig0, endoorig0 === nothing ? endoorig : endoorig0, exoorig0 === nothing ? exoorig : exoorig0, endobase, exobase, recompute, periods)
    # oo_.deterministic_simulation.block is that of the homotopy loop's last solve (the extra simulation of the marginal linearization has none)
    block_status = pop!(o, "_block_status", nothing)
    # oo_.exo_simul is left as perfect_foresight_setup built it unless the simulation fails
    cpa = _pf_cp_active(s.cp)
    out = Dict{String,Any}("endo" => endo, "exo" => cpa ? exo : exoorig, "cp" => cpa, "ss" => s.ss, "xss" => s.xss, "status" => false, "linearization" => false,
                           "marginal" => false, "share" => completed, "homotopy_iterations" => iteration, "iterations" => solver_iter,
                           "recompute" => recompute, "block_status" => block_status)
    marg = o["simul.homotopy_marginal_linearization_fallback"]
    if completed == 1
        out["status"] = true
        recompute && (out["ss"] = ss)
    elseif o["simul.homotopy_linearization_fallback"] && completed > 0
        out["sim1"] = (endo=endo, exo=exo, share=completed, ss=ss, xss=xss)        # oo_.deterministic_simulation.sim1
        out["endo"] = endobase .+ (endo .- endobase) ./ completed
        cpa && (out["exo"] = exobase .+ (exo .- exobase) ./ completed)
        recompute && (out["ss"] = out["endo"][:, end])
        maxerror = _pf_maxerror(m, _pf_problem(s, out["ss"]), out["endo"], out["exo"], periods)
        out["status"] = true; out["linearization"] = true
    elseif marg > 0 && completed > marg
        extra_share = completed - marg
        out["sim1"] = (endo=endo, exo=exo, share=completed, ss=ss, xss=xss)
        shareorig, endoorig2, exoorig2 = _pf_prev_start(s, :sim2, exoorig, exobase, lag, periods)
        endoorig2 === nothing && (endoorig2 = endoorig; exoorig2 = exoorig)
        ok, e_endo, e_exo, e_ss, e_xss, e_cps = _pf_scenario(s, extra_share, shareorig, endoorig2, exoorig2, endobase, exobase, recompute, endo, ss, xss, periods; exo_cur=exo)
        if ok
            e_endo, ok, _, _ = _pf_core(s, e_endo, e_exo, e_ss, e_xss, periods, e_cps)
        end
        if !ok
            share2, e_endo, e_exo, e_ss, e_xss, _, _, _ = _pf_homotopy(s, extra_share, shareorig, endoorig2, exoorig2, endobase, exobase, recompute, periods)
            ok = share2 == extra_share
        end
        if ok
            out["sim2"] = (endo=e_endo, exo=e_exo, share=extra_share, ss=e_ss, xss=e_xss)
            out["endo"] = endo .+ ((endo .- e_endo) .* (1 - completed)) ./ marg          # left to right, as perfect_foresight_solver.m
            cpa && (out["exo"] = exo .+ ((exo .- e_exo) .* (1 - completed)) ./ marg)
            recompute && (out["ss"] = out["endo"][:, end])
            maxerror = _pf_maxerror(m, _pf_problem(s, out["ss"]), out["endo"], out["exo"], periods)
            out["marginal"] = true
        else
            out["ss"], out["xss"], out["exo"] = ss, xss, exo
        end
        out["status"] = ok
    else
        out["ss"], out["xss"], out["exo"] = ss, xss, exo
    end
    out["maxerror"] = maxerror
    out
end

# ------------------------------------------------------------------------------------------ expectation errors
"""
perfect_foresight_with_expectation_errors_setup.m: `shocks_info[exo, real time, information time]` and
`terminal_info[exo, information time]`; `datafile` is the CSV file of the datafile option.
"""
function _pf_pfwee_information(m::Model, ws::PFWorkspace, periods, datafile)
    nx = m.n_exo
    terminal = fill(NaN, nx, periods)
    shocks = fill(NaN, nx, periods, periods)
    if datafile !== nothing
        path = isabspath(datafile) ? datafile : joinpath(m.mod_dir, datafile)
        lines = [strip(l) for l in readlines(path) if !isempty(strip(l))]
        names = [strip(s) for s in split(lines[1], ",")][2:end]
        raw = Matrix{Float64}(undef, length(lines) - 1, length(names))
        for (r, ln) in enumerate(lines[2:end])
            for (c, f) in enumerate(split(ln, ",")[2:end])
                raw[r, c] = isempty(strip(f)) ? NaN : parse(Float64, f)
            end
        end
        size(raw, 1) - 2 == periods || throw(ArgumentError("the number of rows in $datafile does not match the periods setting"))
        for (i, name) in enumerate(names)
            haskey(m.ix, name) || throw(ArgumentError("$datafile: $name is not an exogenous variable"))
            j, p = m.ix[name], Int(raw[1, i])
            shocks[j, p:periods, p] = raw[p+1:end-1, i]
            terminal[j, p] = raw[end, i]
        end
        return shocks, terminal
    end
    if !isempty(ws.sblocks)
        first = _pf_date_context(m).first
        lit = nothing
        if first !== nothing
            lit = "dates('" * date2string(first[2], first[1]) * "')"
        end
        return _pf_pfwee_sp_information(m, ws, periods, first, lit)
    end
    terminal[:, 1] = ws.xss
    for p in 1:periods
        shocks[:, p, 1] = ws.xss
    end
    for (j, p1, p2, val, typ) in ws.det_shocks
        if typ == "multiply_steady_state"
            val = ws.xss[j] * val
        elseif typ == "multiply_initial_steady_state"
            ws.xss0 === nothing && throw(PerfectForesightError("option relative_to_initval of mshocks cannot be used without an endval block"))
            val = ws.xss0[j] * val
        end
        (p1 < 1 || p2 > periods) && throw(PerfectForesightError("a shock is dated outside the simulation"))
        shocks[j, p1:p2, 1] .= val
    end
    for p in 1:periods
        if p > 1
            terminal[:, p] = terminal[:, p-1]
            shocks[:, :, p] = shocks[:, :, p-1]
        end
        for d in ws.learnt_endval
            d["learnt_in"] == p || continue
            j, v, typ = d["exo"], d["value"], d["type"]
            # a date equal to the first simulation period is not turned into a plain block by the preprocessor: it sets the information set of period 1
            (p == 1 && typ != "level") && throw(PerfectForesightError("endval(learnt_in=1) with add or multiply needs a previous information set"))
            if typ == "level"
                terminal[j, p] = v
            elseif typ == "add"
                terminal[j, p] = terminal[j, p-1] + v
            elseif typ == "multiply"
                terminal[j, p] = terminal[j, p-1] * v
            else
                throw(ArgumentError("unknown type $typ in endval(learnt_in=...)"))
            end
            shocks[j, p:periods, p] .= terminal[j, p]
        end
        for d in ws.learnt_shocks
            d["learnt_in"] == p || continue
            j, v = d["exo"], d["value"]
            (d["p1"] < 1 || d["p2"] > periods) && throw(PerfectForesightError("a learnt shock is dated outside the simulation"))
            sl = d["p1"]:d["p2"]
            typ = d["type"]
            if typ == "level"
                shocks[j, sl, p] .= v
            elseif typ == "add"
                p > 1 || throw(PerfectForesightError("shocks(learnt_in=1) with add must be a plain shocks block"))
                shocks[j, sl, p] = shocks[j, sl, p-1] .+ v
            elseif typ == "multiply"
                p > 1 || throw(PerfectForesightError("shocks(learnt_in=1) with multiply must be a plain shocks block"))
                shocks[j, sl, p] = shocks[j, sl, p-1] .* v
            elseif typ == "multiply_steady_state"
                shocks[j, sl, p] .= terminal[j, p] * v
            else
                throw(ArgumentError("unknown type $typ in shocks(learnt_in=...)"))
            end
        end
    end
    shocks, terminal
end

"perfect_foresight_with_expectation_errors_solver.m."
function _pf_solve_pfwee(m::Model, ws::PFWorkspace, periods, o, verbose, datafile)
    lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
    shocks, terminal = _pf_pfwee_information(m, ws, periods, datafile)
    saved = ws.det_shocks
    ws.det_shocks = []                       # the setup command builds the paths without the shocks
    endo_simul, exo_simul = _pf_make_paths(m, ws, periods)
    ws.det_shocks = saved
    o = copy(o)
    lead > 0 && (o["simul.endval_steady"] = true)
    ss, xss = copy(ws.ss), copy(ws.xss)
    ss0, xss0 = ws.ss0 === nothing ? (copy(ss), copy(xss)) : (ws.ss0, ws.xss0)
    const_len = o["pfwee.constant_simulation_length"]
    cps = isempty(ws.cpaths) ? nothing : [_pf_cp_by_period(m, ws, periods, ip) for ip in 1:periods]
    cps !== nothing && const_len && throw(PerfectForesightError("Options constant_simulation_length is incompatible with perfect_foresight_controlled_paths or shock_paths+exogenize block"))
    info_period, increment, share0 = 1, 0, nothing
    out = nothing
    prevraw = nothing
    solves = Tuple{Int,Int,Float64}[]
    while info_period <= periods
        p = info_period - 1
        xss = terminal[:, info_period]
        if const_len && increment > 0
            endo_simul = hcat(endo_simul, repeat(ss, 1, increment))
            exo_simul = hcat(exo_simul, fill(NaN, m.n_exo, increment))
        end
        endo = endo_simul[:, p+1:end]
        exo = exo_simul[:, p+1:end]
        sim_length = const_len ? periods : periods - p
        known = periods - p
        exo[:, lag+1:lag+known] = shocks[:, info_period:periods, info_period]
        exo[:, lag+known+1:end] .= xss
        sim = PFSim(m, ws.params, o, endo, exo, ss, xss, ss0, xss0, verbose)
        cps === nothing || (sim.cp = cps[info_period][info_period:end])
        # marginal linearization: the two raw simulations of the previous information period start this one
        if info_period > 1 && share0 !== nothing && share0 < 1 && o["simul.homotopy_marginal_linearization_fallback"] > 0 && prevraw !== nothing
            sim.prev = (sim1=(endo=prevraw["sim1"].endo[:, increment+1:end], exo=prevraw["sim1"].exo[:, increment+1:end], share=prevraw["sim1"].share),
                        sim2=(endo=prevraw["sim2"].endo[:, increment+1:end], exo=prevraw["sim2"].exo[:, increment+1:end], share=prevraw["sim2"].share))
        end
        _pftrace(() -> "INFO period=$info_period")
        out = _pf_solve(sim, sim_length)
        out["solver"] = sim.solver
        push!(solves, (info_period, Int(out["iterations"]), Float64(out["maxerror"])))
        if !out["status"]
            out["endo_full"], out["exo_full"] = endo_simul, exo_simul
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
        while info_period + increment <= periods && terminal[:, info_period] == terminal[:, info_period+increment] &&
              isequal(shocks[:, info_period+increment:periods, info_period], shocks[:, info_period+increment:periods, info_period+increment]) &&
              (cps === nothing || cps[info_period][info_period+increment:end] == cps[info_period+increment][info_period+increment:end])
            increment += 1
        end
        info_period += increment
    end
    out = copy(out)
    merge!(out, Dict{String,Any}("endo" => endo_simul, "exo" => exo_simul, "ss" => ss, "xss" => xss, "ss0" => ss0, "xss0" => xss0,
                                 "solves" => solves, "shocks_info" => shocks, "terminal_info" => terminal))
    out
end

# ------------------------------------------------------------------------------------------ entry points
"`model(linear)` is not in the preprocessor's JSON: read it from the .mod file."
function _pf_model_is_linear(m::Model)
    get!(m.cache, :pf_linear) do
        file = joinpath(m.mod_dir, m.name * ".mod")
        isfile(file) || return false
        text = replace(read(file, String), r"/\*.*?\*/"s => " ")
        text = replace(text, r"(//|%)[^\n]*" => " ")
        any(mo -> occursin(r"(?<![\w=])linear(?![\w=])", mo.captures[1]), eachmatch(r"(?<![\w.])model(?:_options)?\s*\(([^)]*)\)", text))
    end::Bool
end

"""
    perfect_foresight(m; periods, params, exo, y_init, y_term, guess, steady, expectation_errors, learnt_shocks,
                      learnt_endval, raise_on_failure=true, verbose=false, lmmcp_tolfun, lmmcp_maxiter, options...)

Deterministic simulation: Dynare's `perfect_foresight_setup` + `perfect_foresight_solver` (or the
`perfect_foresight_with_expectation_errors` pair). Everything is read from the .mod file and can be
overridden:

* `periods`, `params`; `exo` (full path, `rows x n_exo` like oo_.exo_simul, `rows = maximum_lag + periods +
  maximum_lead`), `y_init` / `y_term` (initial and terminal conditions, n_endo x lag / n_endo x lead),
  `guess` (n_endo x periods);
* `tolf` (or `tol`; default: the file's `tolf`, else Dynare's 1e-5), `maxit`, `tolx`, `no_homotopy`,
  `homotopy_initial_step_size`, `homotopy_min_step_size`, `homotopy_step_size_increase_success_count`,
  `homotopy_max_completion_share`, `homotopy_linearization_fallback`, `homotopy_marginal_linearization_fallback`,
  `homotopy_exclude_varexo`, `linear_approximation`, `endogenous_terminal_period`, `lmmcp`, `endval_steady`,
  `endval_steady_nocheck`, `steady_tolf`, `constant_simulation_length`, `stack_solve_algo`.

`steady`: `nothing` follows the .mod file when it has a `perfect_foresight_setup` command (a `steady` command
after `initval`/`endval` makes the path start from/end at a steady state, otherwise the values of the block
are used as they are) and computes the steady states when the file has no such command; `true` always
computes them; `false` never does.

`learnt_shocks` (dicts with `learnt_in`, `var`, `periods`, `value` and optionally `type`: level, add, multiply,
multiply_steady_state) and `learnt_endval` (`learnt_in`, `var`, `value`, `type`) add news from Julia, like
`shocks(learnt_in=...)` / `endval(learnt_in=...)`; they turn on expectation errors.

With complementarity conditions in the model and the `lmmcp` option the stacked problem is solved with the
LMMCP algorithm (`lmmcp_tolfun`: tolerance on the 2-norm of its merit vector, default sqrt(eps) as in Dynare).

Throws `PerfectForesightError` when no solution is found (`raise_on_failure=false` returns the result with
`status` false instead, as Dynare does).
"""
function perfect_foresight(m::Model; periods=nothing, params=nothing, exo=nothing, y_init=nothing, y_term=nothing, guess=nothing,
                           steady=nothing, expectation_errors=nothing, learnt_shocks=(), learnt_endval=(), raise_on_failure::Bool=true,
                           verbose::Bool=false, lmmcp_tolfun=nothing, lmmcp_maxiter=nothing, tol=nothing, _state=nothing, kw...)
    n_exo_det(m) > 0 && throw(PerfectForesightError("perfect foresight with varexo_det variables is not supported", nothing))
    options = Dict{Symbol,Any}(kw)
    tol !== nothing && !haskey(options, :tolf) && (options[:tolf] = tol)
    periods !== nothing && (options[:periods] = periods)
    ws = _state === nothing ? _pf_replay(m, params, steady, learnt_shocks, learnt_endval) : _state      # _state: the live oo_ and M_ (dynare())
    pfwee = expectation_errors === nothing ? ws.pfwee : expectation_errors === true
    expectation_errors === nothing && (!isempty(learnt_shocks) || !isempty(learnt_endval)) && (pfwee = true)
    if !pfwee && (!isempty(ws.learnt_shocks) || !isempty(ws.learnt_endval)) && ws.has_setup
        warn_once(m, "shocks(learnt_in=...) / endval(learnt_in=...) blocks are only used by the perfect_foresight_with_expectation_errors " *
                     "commands; they are ignored here, as in Dynare")
    end
    o = _pf_resolve_options(m, pfwee, options)
    if o["periods"] === nothing
        o["periods"] = get(_pf_statement_options(m, "perfect_foresight_setup"), "periods", nothing)
        o["periods"] === nothing && (o["periods"] = get(_pf_statement_options(m, "perfect_foresight_with_expectation_errors_setup"), "periods", nothing))
    end
    o["periods"] === nothing && ws.iseries !== nothing && (o["periods"] = ws.iseries.p)
    if o["periods"] === nothing
        dc = _pf_date_context(m)
        dc.first !== nothing && dc.last !== nothing && (o["periods"] = dc.last[2] - dc.first[2] + 1)
    end
    o["periods"] === nothing && throw(ArgumentError("periods not given and not set in the .mod file"))
    T = Int(_pf_float(o["periods"]))
    o["linear"] = _pf_model_is_linear(m)
    if lmmcp_tolfun !== nothing
        o["lmmcp.tolfun"] = Float64(lmmcp_tolfun)
    else
        try                                       # options_.lmmcp.TolFun = ... written in the .mod file
            o["lmmcp.tolfun"] = Float64(scalar(m.matlab_options["lmmcp"]["TolFun"], "options_.lmmcp.TolFun"))
        catch
        end
    end
    lmmcp_maxiter !== nothing && (o["lmmcp.maxiter"] = Int(lmmcp_maxiter))
    if has_complementarity(m) && !o["lmmcp.status"]
        warn_once(m, "the model has complementarity conditions but perfect_foresight_solver is used without the lmmcp option: " *
                     "as in Dynare the conditions are ignored and the unconstrained path is computed (pass lmmcp=true to impose them)")
    end
    lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
    local out, ss0, xss0
    if pfwee
        (exo !== nothing || y_init !== nothing || y_term !== nothing || guess !== nothing) &&
            throw(ArgumentError("exo, y_init, y_term and guess cannot be combined with expectation errors"))
        out = _pf_solve_pfwee(m, ws, T, o, verbose, o["datafile"])
        ss0, xss0 = out["ss0"], out["xss0"]
    else
        # shock_paths blocks with expressions: perfect_foresight_setup recreates the initial steady state of a permanent shock (the legacy endval)
        # before make_y_ / make_ex_, which then run the blocks (src/shock_paths.jl); the final steady state is always recomputed
        isempty(ws.sblocks) || any(e -> e.contains_endval, ws.sblocks) && ws.ss0 === nothing && ((ws.ss0, ws.xss0) = (copy(ws.ss), copy(ws.xss)))
        endo, x = _pf_make_paths(m, ws, T)
        if !isempty(ws.sblocks)
            x = _pf_sp_make_ex(m, ws, x, T)
            lead > 0 && (o["simul.endval_steady"] = true)
        end
        rows = lag + T + lead
        if exo !== nothing
            size(exo) == (rows, m.n_exo) || throw(ArgumentError("exo must have size ($rows, $(m.n_exo))"))
            x = Matrix{Float64}(permutedims(exo))
        end
        if y_init !== nothing
            lag > 0 || throw(ArgumentError("the model has no lag: there is no initial condition"))
            endo[:, 1:lag] .= y_init
        end
        if y_term !== nothing
            lead > 0 || throw(ArgumentError("the model has no lead: there is no terminal condition"))
            endo[:, lag+T+1:end] .= y_term
        end
        if guess !== nothing
            size(guess) == (m.n_endo, T) || throw(ArgumentError("guess must have size ($(m.n_endo), $T)"))
            endo[:, lag+1:lag+T] .= guess
        end
        sim = PFSim(m, ws.params, o, endo, x, ws.ss, ws.xss, ws.ss0, ws.xss0, verbose)
        sim.cp = _pf_cp_by_period(m, ws, T)
        out = _pf_solve(sim, T)
        out["solver"] = sim.solver
        ss0, xss0 = ws.ss0, ws.xss0
    end
    info = Dict{String,Any}(k => out[k] for k in ("solves", "shocks_info", "terminal_info", "recompute", "sim1", "sim2", "block_status") if haskey(out, k))
    info["tolf"] = o["dynatol.f"]
    res = PerfectForesightResult(out["endo"], Matrix{Float64}(permutedims(out["exo"])), Int(something(out["iterations"], 0)),
                                 Float64(out["maxerror"]), out["status"] === true, copy(m.endo_names), copy(m.exo_names), T, lag, lead,
                                 out["ss"], ss0, out["xss"], xss0, ws.params, Float64(out["share"]), Int(out["homotopy_iterations"]),
                                 out["linearization"] === true, out["marginal"] === true, get(out, "solver", ""), info)
    if !res.status && raise_on_failure
        throw(PerfectForesightError("failed to solve the perfect foresight model (max residual $(@sprintf("%.2e", res.max_residual)) after " *
              "$(res.iterations) iterations of the last attempt, homotopy completed $(@sprintf("%.3g", res.homotopy_completion_share)) " *
              "of the shocks in $(res.homotopy_iterations) iterations)", res))
    end
    res
end

"""
    unanticipated_shocks(m, surprises; periods=nothing, kw...)

A sequence of unanticipated shocks: `surprises` is a list of `(period, Dict(exo => value))`; each shock hits
in `period` and is learnt in that same period (agents expect the exogenous variables to return to their
steady state afterwards). Shorthand for `perfect_foresight(m; learnt_shocks=[...])`, i.e. Dynare's
`shocks(learnt_in=p)` blocks with `perfect_foresight_with_expectation_errors_solver`.
"""
function unanticipated_shocks(m::Model, surprises; periods=nothing, kw...)
    learnt = [Dict{String,Any}("learnt_in" => Int(p), "var" => String(name), "periods" => Int(p), "value" => Float64(v), "type" => "level")
              for (p, shocks) in surprises for (name, v) in shocks]
    perfect_foresight(m; periods=periods, learnt_shocks=learnt, expectation_errors=true, kw...)
end
