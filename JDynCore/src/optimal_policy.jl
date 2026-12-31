# Optimal policy after Dynare 7.2: Ramsey (`ramsey_model`, `ramsey_policy`), welfare (`evaluate_planner_objective`),
# discretion (`discretionary_policy`) and optimal simple rules (`osr`). A port of pydyn/optimal_policy.py, after
# Dynare's matlab/optimal_policy/{dyn_ramsey_static, evaluate_planner_objective, get_optimal_policy_discount_factor}.m,
# the Ramsey branch of evaluate_steady_state.m, matlab/discretionary_policy/*.m, matlab/+osr/{run,objective,
# get_variance_of_endogenous_variables}.m and matlab/matrix_solver/lyapunov_symm.m (fixed-point method 3).
#
# Ramsey models need nothing special beyond the steady state: the preprocessor writes the planner's first-order
# conditions (with the Lagrange multipliers MULT_*) into the model, `steady_state` routes such models to
# `ramsey_steady_state` (dyn_ramsey_static.m), and `first_order`, `k_order`, moments, simulations and IRFs then
# work on the Ramsey model as on any other.
#
# Dynare 7.2 defect (corrected by default; `replicate_dynare_bugs=true` reproduces Dynare's number):
# evaluate_planner_objective at order 2 builds Wyu from Uyy*kron(gu,gy) and Wyy*kron(Gu,Gy), which multiply
# kron(u,yhat), but evaluates Wyu*kron(yhat,u) (the layout of ghxu). With one shock or one predetermined
# variable the two agree; with several of both Dynare's conditional welfare mixes up the cross terms.

"Dynare stops with an error in the optimal-policy code (its `info` code is in `.info`)."
struct OptimalPolicyError <: Exception
    msg::String
    info::Union{Nothing,Int}
end
OptimalPolicyError(msg::AbstractString) = OptimalPolicyError(String(msg), nothing)
OptimalPolicyError(msg::AbstractString, info::Integer) = OptimalPolicyError(String(msg), Int(info))
Base.showerror(io::IO, e::OptimalPolicyError) = print(io, "OptimalPolicyError: ", e.msg)

"Raised by `osr` (Dynare's own `error('OSR: ...')`)."
struct OSRError <: Exception
    msg::String
end
Base.showerror(io::IO, e::OSRError) = print(io, "OSRError: ", e.msg)

"Raised by `discretionary_policy`."
struct DiscretionaryPolicyError <: Exception
    msg::String
    info::Union{Nothing,Int}
end
DiscretionaryPolicyError(msg::AbstractString) = DiscretionaryPolicyError(String(msg), nothing)
DiscretionaryPolicyError(msg::AbstractString, info::Integer) = DiscretionaryPolicyError(String(msg), Int(info))
Base.showerror(io::IO, e::DiscretionaryPolicyError) = print(io, "DiscretionaryPolicyError: ", e.msg)

const RAMSEY_MAXIT = 500         # options_.ramsey.maxit

# ---------------------------------------------------------------------- statements
_statement(m::Model, kinds...) = (i = findfirst(st -> get(st, "statementName", "") in kinds, executed(m)); i === nothing ? nothing : executed(m)[i])
_statements(m::Model, kinds...) = [st for st in executed(m) if get(st, "statementName", "") in kinds]

"The model is the Ramsey problem written by the preprocessor (`ramsey_model` or `ramsey_policy`)."
is_ramsey(m::Model) = get!(m.cache, :is_ramsey) do
    any(a -> get(a, "type", -1) == 6, get_or(m.raw, "aux_vars", [])) && _statement(m, "ramsey_model", "ramsey_policy") !== nothing
end::Bool
is_discretionary(m::Model) = _statement(m, "discretionary_policy") !== nothing

"Number of equations of the model as written (fewer than the variables under `discretionary_policy`: the instruments' equations are missing)."
eq_nbr(m::Model) = _neq(m)

"What Dynare keeps in `M_.ramsey_orig_endo_nbr`, `M_.ramsey_orig_eq_nbr`, `options_.instruments`."
struct RamseyInfo
    orig_endo_nbr::Int          # M_.ramsey_orig_endo_nbr: variables (and FOC equations) before the multipliers
    orig_eq_nbr::Int            # M_.ramsey_orig_eq_nbr: equations of the original model = number of multipliers
    mult::Vector{Int}           # endogenous indices (1-based) of the multipliers, in equation order
    instruments::Vector{String}
    inst_idx::Vector{Int}
    recursive::Vector{Int}      # auxiliary variables created after the multipliers (chain rule in A)
    discount_index::Int         # parameter index of optimal_policy_discount_factor
    inst_nbr::Int
end

function _instrument_names(m::Model)
    out = String[]
    for st in _statements(m, "ramsey_model", "ramsey_policy", "discretionary_policy")
        ins = get(get_or(st, "options", Dict{String,Any}()), "instruments", nothing)
        ins === nothing && continue
        out = String.(ins isa AbstractDict ? ins["symbol_list"] : ins)
    end
    out
end

function ramsey_info(m::Model)::RamseyInfo
    get!(m.cache, :ramsey_info) do
        is_ramsey(m) || throw(OptimalPolicyError("the model has no ramsey_model / ramsey_policy statement"))
        aux = get_or(m.raw, "aux_vars", [])
        mults = sort([a for a in aux if get(a, "type", -1) == 6]; by=a -> Int(a["endo_index"]))
        mult = Int[Int(a["endo_index"]) for a in mults]
        n_r = minimum(mult) - 1
        mult == collect(n_r+1:n_r+length(mult)) ||
            throw(ModelError("Lagrange multipliers that are not contiguous in the list of variables are not supported"))
        eqs = [a["eq_nbr"] for a in mults]
        eqs == sort(eqs) || throw(ModelError("Lagrange multipliers are not in equation order"))
        rec = sort(Int[Int(a["endo_index"]) for a in aux if get(a, "type", -1) != 6 && Int(a["endo_index"]) > maximum(mult)])
        names = _instrument_names(m)
        for nme in names
            haskey(m.ie, nme) || throw(OptimalPolicyError("instrument $nme is not an endogenous variable"))
        end
        haskey(m.ip, "optimal_policy_discount_factor") || throw(OptimalPolicyError("optimal_policy_discount_factor is not a parameter of the model"))
        RamseyInfo(n_r, length(mult), mult, names, Int[m.ie[v] for v in names], rec, m.ip["optimal_policy_discount_factor"], n_r - length(mult))
    end
end

"`get_optimal_policy_discount_factor`: the parameter `optimal_policy_discount_factor`."
function planner_discount(m::Model, params=nothing)
    haskey(m.ip, "optimal_policy_discount_factor") ||
        throw(OptimalPolicyError("the model has no planner discount factor (optimal_policy_discount_factor): declare planner_discount in the Ramsey, discretionary or planner_objective statement"))
    Float64((params === nothing ? m.params : params)[m.ip["optimal_policy_discount_factor"]])
end

# ---------------------------------------------------------------------- Ramsey steady state
"Rows of the static model holding the defining equations of auxiliary variables `idx` (1-based variable indices)."
function _aux_rows(m::Model, idx::AbstractVector{Int})
    is_ramsey(m) || return collect(idx)
    ri = ramsey_info(m)
    # a variable created before the multipliers has its equation among the original ones (after the FOCs): in the
    # same relative position minus the instruments; those created after are last
    Int[i <= ri.orig_endo_nbr ? i + ri.orig_endo_nbr - ri.inst_nbr : i for i in idx]
end

"Run `f` with `ys_init` as the starting values the steady-state file or block sees (Dynare's `ys_init` argument)."
function _with_initval(f, m::Model, ys_init::AbstractVector)
    saved = m.initval
    m.initval = merge(saved, Dict(zip(m.endo_names, Float64.(ys_init))))
    try
        return f()
    finally
        m.initval = saved
    end
end

"`evaluate_steady_state_file.m` for a Ramsey model (auxiliary variables are not set, no check). Returns `(ys, params)`."
function _evaluate_steady_state_file(m::Model, ys_init, x, params)
    _with_initval(m, ys_init) do
        fn = m.steady_state_fn
        if fn === nothing && m.steady_state_model === nothing
            fn = steady_state_file_fn(m)
        end
        if fn !== nothing
            out = try
                fn(m, copy(params), x)
            catch e
                e isa Unsupported && throw(SteadyStateError("steady-state file cannot be interpreted ($(e.msg))"))
                rethrow()
            end
            ys, p = out isa Tuple ? (Vector{Float64}(vec(out[1])), Vector{Float64}(vec(out[2]))) : (Vector{Float64}(vec(out)), copy(params))
            # MATLAB grows ys_init(1:k) = ...: the rest is ys_init
            length(ys) < m.n_endo && (ys = vcat(ys, Float64.(ys_init)[length(ys)+1:end]))
            ys, p
        else
            _from_steady_state_model(m, copy(params), x)
        end
    end
end

_has_steady_state_file(m::Model) = m.steady_state_fn !== nothing || m.steady_state_model !== nothing || m.steady_state_file !== nothing

"""
`ramsey_multipliers_static_g1`: derivatives of the first-order conditions with respect to the multipliers, through the
auxiliary variables created after them (chain rule, as the preprocessor's computeRamseyMultipliersDerivatives).
"""
function _multiplier_jacobian(m::Model, ri::RamseyInfo, xx, x, params)
    J = static_jac(m, xx, x, params)
    F = 1:ri.orig_endo_nbr
    A = J[F, ri.mult]
    if !isempty(ri.recursive)
        rows = _aux_rows(m, ri.recursive)
        dR = -(J[rows, ri.recursive] \ J[rows, ri.mult])
        A = A + J[F, ri.recursive] * dR
    end
    A
end

"MATLAB's `A \\ y`: LU for square matrices (least squares when singular), QR least squares otherwise."
function _mldivide(A::AbstractMatrix, y::AbstractVector)
    # Octave mode: dyn_ramsey_static's A is sparse (`sparse(rowval, colval, v, n, m)`), and Octave's sparse `\` of a rectangular
    # matrix is dmsolve (CXSparse dmperm + SuiteSparseQR), not LAPACK
    if octave_exact() && osparse_available() && size(A, 1) != size(A, 2)
        return vec(_os_dmsolve(dropzeros(sparse(Matrix{Float64}(A))), reshape(Vector{Float64}(y), :, 1)))
    end
    if size(A, 1) == size(A, 2)
        F = lu(A; check=false)
        issuccess(F) && rcond_ok(F, A) && return F \ y
    end
    pinv(A) * y
end

"The residuals of `dyn_ramsey_static_1`: returns `(resids, steady_state, params)` at `z` (original variables, or the instruments with a steady-state file)."
function _ramsey_static_1(m::Model, ri::RamseyInfo, z::AbstractVector, x, ys_init, params, ssflag::Bool)
    n_orig = orig_endo_nbr(m)
    has_aux = any(a -> get(a, "type", -1) != 6, get_or(m.raw, "aux_vars", []))
    if ssflag
        ys = copy(ys_init)
        ys[ri.inst_idx] = z
        full = try
            y, params = _evaluate_steady_state_file(m, ys, x, params)
            y
        catch e
            e isa SteadyStateError || rethrow()
            rec = get(m.cache, :steady_failed, nothing)                # `if check(1)`: the penalty uses what the file returned
            rec !== nothing && rec[1] === e && (ys = rec[2])
            return ones(ri.inst_nbr) .+ sum(abs, ys[1:n_orig]), fill(NaN, m.n_endo), params
        end
        # MATLAB would see complex values here (penalty 1 + sum|imag|); JDyn's NaN gets the unit penalty
        all(isfinite, full[1:n_orig]) || return ones(ri.inst_nbr), fill(NaN, m.n_endo), params
        z = full
    end
    xx = zeros(m.n_endo)
    xx[1:n_orig] = z[1:n_orig]
    has_aux && (xx = fill_auxiliary(m, xx, x, params))
    res = static_resid(m, xx, x, params)
    A = _multiplier_jacobian(m, ri, xx, x, params)
    y = res[1:ri.orig_endo_nbr]
    mult = (all(isfinite, A) && all(isfinite, y)) ? _mldivide(-A, y) : fill(NaN, length(ri.mult))
    resids1 = y + A * mult
    if ri.inst_nbr == 1
        r1 = [sqrt(resids1' * resids1)]
    elseif ri.inst_nbr <= 0
        r1 = Float64[]
    elseif all(isfinite, A) && all(isfinite, y)
        R = qr(Matrix(transpose(hcat(A, y)))).R
        d = abs.(diag(R)[1:min(size(R)..., size(A, 2))])
        if any(<=(1e-10 * max(1.0, maximum(abs, A))), d)
            warn_once(m, "Ramsey steady state: the residual dyn_ramsey_static takes from a QR factorisation is not unique for this model (dependent first-order conditions come first); the steady-state search can differ from Dynare's. Declaring the instruments last can avoid this")
        end
        r1 = R[end, size(A, 1)-ri.inst_nbr+1:size(A, 1)]
    else
        r1 = fill(NaN, ri.inst_nbr)
    end
    resids = ssflag ? r1 : vcat(res[ri.orig_endo_nbr+1:ri.orig_endo_nbr+n_orig-ri.inst_nbr], r1)
    ss = zeros(m.n_endo)
    ss[1:ri.orig_endo_nbr] = xx[1:ri.orig_endo_nbr]
    ss[ri.mult] = mult
    has_aux && (ss = fill_auxiliary(m, ss, x, params))
    resids, ss, params
end

"""
    ramsey_steady_state(m; params=m.params, guess=nothing, exo=nothing, tolf, tolx, solve_algo, maxit) -> (ys, params)

Steady state of a Ramsey model as Dynare's `evaluate_steady_state` computes it (`dyn_ramsey_static.m`). `guess` is Dynare's
`ys_init` (default the `initval` values, 0 elsewhere).

* With a `steady_state_model` block, a `_steadystate.m` file or a `steady_state_fn`, the block gives the steady state
  conditional on the instruments (their starting values come from `initval`); the instruments are found by `csolve`
  (one instrument) or `dynare_solve` (several) so that the first-order conditions hold with least-squares multipliers.
* Otherwise the original variables are solved for by `dynare_solve` (any `solve_algo` as dynare_solve.m dispatches it; forward-difference Jacobian),
  the multipliers again by least squares; a starting point that already solves the whole static model is kept.
"""
function ramsey_steady_state(m::Model, params=nothing, guess=nothing, x=nothing; tolf=nothing, tolx=nothing, solve_algo=nothing, maxit=nothing)
    ri = ramsey_info(m)
    so = get(m.options, "steady", Dict{String,Any}())
    tolf = tolf === nothing ? Float64(get(so, "solve_tolf", DYNARE_TOLF)) : Float64(tolf)
    tolx = tolx === nothing ? Float64(get(so, "solve_tolx", eps(Float64)^(2 / 3))) : Float64(tolx)
    solve_algo = Int(solve_algo === nothing ? solver_option(m, "solve_algo", get(so, "solve_algo", 4)) : solve_algo)
    maxit = Int(maxit === nothing ? solver_option(m, "ramsey.maxit", RAMSEY_MAXIT) : maxit)
    params = Vector{Float64}(params === nothing ? m.params : params)
    x = x === nothing ? exo_steady(m) : Vector{Float64}(x)
    isfinite(params[ri.discount_index]) || @warn "evaluate_steady_state: the planner_discount is NaN/Inf. That will cause problems."
    ssflag = _has_steady_state_file(m)
    ys_init = guess === nothing ? _initval_vector(m) : Vector{Float64}(guess)
    n_orig = orig_endo_nbr(m)
    has_aux = any(a -> get(a, "type", -1) != 6, get_or(m.raw, "aux_vars", []))
    has_aux && !ssflag && (ys_init = fill_auxiliary(m, ys_init, x, params))
    lo, hi = ri.orig_endo_nbr + 1, ri.orig_endo_nbr + ri.orig_eq_nbr
    ys = nothing
    if ssflag
        ys0, p1 = try
            _evaluate_steady_state_file(m, ys_init, x, params)
        catch e
            e isa SteadyStateError || rethrow()
            # evaluate_steady_state.m does not look at the flag of this first evaluation (at the initial values of the instruments): it tests
            # the residuals at the values the file returned, and dyn_ramsey_static looks for admissible instruments
            rec = get(m.cache, :steady_failed, nothing)
            (rec !== nothing && rec[1] === e) || throw(OptimalPolicyError("steady-state file failed: $(e.msg)", 19))
            rec[2], rec[3]
        end
        resids = static_resid(m, ys0, x, p1)
        any(isnan, resids[lo:hi]) &&
            throw(OptimalPolicyError("The steady state file computation for the Ramsey problem resulted in NaNs (Dynare's error 84): if the initial values of the instruments are not admissible, change them in an initval block", 84))
        maximum(abs, resids[lo:hi]) > tolf && (m.cache[:ramsey_penalty] = sum(abs2, resids)) isa Real &&
            throw(OptimalPolicyError("The steady state file does not solve the steady state for the Ramsey problem (Dynare's error 85)", 85))
    end
    check = 0
    p_out = params
    nl_ss = z -> _ramsey_static_1(m, ri, z, x, ys_init, params, ssflag)
    nl = z -> nl_ss(z)[1]
    if !ssflag && _vnorm(static_resid(m, ys_init, x, params)) < tolf
        ys = ys_init
    elseif ssflag
        z0 = ys_init[ri.inst_idx]
        if isempty(ri.instruments)
            # options_.instruments is empty: dynare_solve has no unknown, so the values of the file must solve the problem
            f0 = nl(z0); z = z0
            (all(isfinite, f0) && maximum(abs, f0; init=0.0) < tolf) || (check = 81)
        elseif length(ri.instruments) != ri.inst_nbr
            # dyn_ramsey_static solves for the declared instruments, dyn_ramsey_static_1 returns inst_nbr residuals: a
            # non-square system that Dynare's solvers only handle when the starting point already solves it
            f0 = nl(z0)
            (all(isfinite, f0) && maximum(abs, f0) < tolf) ||
                throw(ModelError("$(length(ri.instruments)) instruments declared for $(ri.inst_nbr) missing equation(s), and the initial values of the instruments do not solve the Ramsey steady state: Dynare would run its solver on a non-square system"))
            z = z0
        elseif length(ri.instruments) == 1
            z, rc = csolve(nl, z0, nothing, tolf, maxit; rng=dynare_rng(m))
            (rc == 1 || rc == 3) && (check = 81)
            rc == 4 && (check = 87)
        else
            z, err = _ramsey_dynare_solve(m, nl, z0, tolf, tolx, maxit, solve_algo)
            err && (check = 81)
        end
        ys_tmp = copy(ys_init); ys_tmp[ri.inst_idx] = z
        _, p_out = _evaluate_steady_state_file(m, ys_tmp, x, params)     # run the file again to update the parameters
        ys = _ramsey_static_1(m, ri, z, x, ys_init, p_out, ssflag)[2]
    else
        z, err = _ramsey_dynare_solve(m, nl, ys_init[1:n_orig], tolf, tolx, maxit, solve_algo)
        err && (check = 81)
        ys = nl_ss(z)[2]
    end
    check != 0 && throw(OptimalPolicyError("The steady state for the Ramsey problem could not be computed (Dynare's error $check)", check))
    resids = static_resid(m, ys, x, p_out)
    any(isnan, resids[lo:end]) &&
        throw(OptimalPolicyError("The steady state computation for the Ramsey problem resulted in NaNs (Dynare's error 82)", 82))
    any(isnan, resids[1:lo-1]) &&
        throw(OptimalPolicyError("The steady state computation for the Ramsey problem resulted in NaNs in the auxiliary equations (Dynare's error 83)", 83))
    maximum(abs, resids) > tolf && (m.cache[:ramsey_penalty] = sum(abs2, resids)) isa Real &&
        throw(OptimalPolicyError("The steady state for the Ramsey problem could not be computed (Dynare's error 81): max |residual| = $(round(maximum(abs, resids); sigdigits=4))", 81))
    ys, p_out
end

"""
`dynare_solve.m` with `options_.jacobian_flag = false` (as dyn_ramsey_static sets it): returns `(x, errorflag)`. Every `solve_algo`
is dispatched as dynare_solve.m does, with the forward-difference Jacobian of dynare_solve/newton_solve (`dh = max(|x|, gstep(1)) * eps^(1/3)`).
Probed against Octave 8.4 (Dynare 7.2, ramsey_ex_initval.mod with `options_.solve_algo = a; steady;`): 0, 1, 3, 4, 6, 9 solve it; 10 stops with
Octave's "structure has no member 'lb'" (dynare_solve.m reads options_.lmmcp.lb, which nothing sets here); 11 with evaluate_steady_state.m's
"you can't use solve_algo = 11 under Octave"; 5 with dynare_solve's "option solve_algo must be one of [0:4,6:14]"; 7 and 8 with ilu's "A must be a
sparse square matrix" (the numerical Jacobian is dense).
"""
function _ramsey_dynare_solve(m::Model, fun, z0, tolf, tolx, maxit, solve_algo)
    flags = solve_flags(m)
    z, ok, = _dynare_solve(fun, ForwardDifference(fun, flags.gstep), Vector{Float64}(z0); tolf=tolf, tolx=tolx, maxit=maxit, rng=dynare_rng(m), jacflag=false, algo=solve_algo,
                           bugs=_model_replicate_bugs(m), warn=msg -> warn_once(m, msg), ilu=_steady_ilu(m), flags=flags,
                           fsolve_options=solve_algo == 0 ? _steady_fsolve_options(m) : nothing)
    z, !ok
end

# ---------------------------------------------------------------------- planner objective
const _JL_KEYWORDS = Set(["begin", "end", "function", "if", "else", "elseif", "for", "while", "in", "let", "do", "try", "catch",
                          "finally", "return", "break", "continue", "global", "local", "const", "module", "struct", "macro",
                          "quote", "abstract", "primitive", "mutable", "type", "true", "false", "using", "import", "export"])

"Julia code of a Dynare expression: integer literals become floats (2^-1 would otherwise fail), comparisons as MATLAB reads them."
function _objective_expr(s::AbstractString)
    ex = _matlab_comparisons(Meta.parse(replace(String(s), "~=" => "!=", "~" => "!")))
    _floatify(ex)
end
_floatify(x::Integer) = Float64(x)
_floatify(x::Expr) = x.head === :ref ? x : Expr(x.head, map(_floatify, x.args)...)
_floatify(x) = x

"""
The `planner_objective` expression as the preprocessor writes it (`static_model_simple` of the statement): value, gradient and
Hessian with respect to the endogenous variables (declaration order).
"""
struct PlannerObjective
    n::Int
    value_fn::Function
    jac_fn::Function
    hess_fn::Function
    has_hessian::Bool          # false when the preprocessor computed derivatives of order 1 only (stoch_simul order=1)
end

function _compile_objective(m::Model)
    st = _statement(m, "planner_objective")
    st === nothing && throw(OptimalPolicyError("there is no planner_objective statement in the .mod file"))
    blk = get(st, "static_model_simple", nothing)
    blk === nothing && throw(ModelError("planner_objective without the preprocessor's static_model_simple block"))
    isempty(get_or(blk, "external_functions_temporary_terms_", [])) || throw(ModelError("external functions in the planner objective are not supported"))
    for nm in vcat(m.endo_names, m.param_names, m.exo_names)
        nm in _JL_KEYWORDS && throw(ModelError("the planner objective cannot be compiled: the symbol $nm is a Julia keyword"))
    end
    pre = String[]
    for (i, nm) in enumerate(m.endo_names); push!(pre, "$nm = __y[$i]"); end
    for (i, nm) in enumerate(m.param_names); push!(pre, "$nm = __p[$i]"); end
    for nm in m.exo_names; push!(pre, "$nm = 0.0"); end
    for d in get_or(blk, "model_local_variables", [])
        push!(pre, "$(d["variable"]) = $(d["value"])")
    end
    temps(key) = String["$(d["temporary_term"]) = $(d["value"])" for d in get_or(blk, key, [])]
    t0, t1, t2 = temps("temporary_terms_"), temps("temporary_terms_jacobian"), temps("temporary_terms_hessian")
    resid = blk["residuals"][1]["residual"]
    value = "($(resid["lhs"])) - ($(resid["rhs"]))"
    jac = Tuple{Int,String}[(Int(e["indices"][2]), e["val"]) for e in get_or(get_or(blk, "jacobian", Dict()), "entries", [])]
    hes = Tuple{Int,Int,String}[(Int(e["indices"][2]), Int(e["indices"][3]), e["val"]) for e in get_or(get_or(blk, "hessian", Dict()), "entries", [])]
    mk(body_lines, ret) = begin
        src = "function (__y, __p)\n" * join(vcat(pre, body_lines), "\n") * "\n" * ret * "\nend"
        _model_cache_get!((:objective, src)) do          # compiled once per session for this text (src/model.jl, model cache)
            ex = _floatify(_matlab_comparisons(Meta.parse(src)))
            Core.eval(_objective_module(m), ex)
        end
    end
    parsed(s) = replace(s, r"\bget_power_deriv\b" => "get_power_deriv")
    vfn = mk(t0, parsed(value))
    jfn = mk(vcat(t0, t1), "Tuple{Int,Float64}[" * join(("($(c), Float64($(parsed(v))))" for (c, v) in jac), ", ") * "]")
    hfn = mk(vcat(t0, t1, t2), "Tuple{Int,Int,Float64}[" * join(("($(i), $(j), Float64($(parsed(v))))" for (i, j, v) in hes), ", ") * "]")
    PlannerObjective(m.n_endo, vfn, jfn, hfn, !isempty(hes))
end

# the module the objective's functions are evaluated in (one per model load)
_objective_module(m::Model) = get!(m.cache, :objective_module) do
    md = _generating() ? _WorkloadModel : Module(gensym(:JDynObjective))
    _generating() || Core.eval(md, MODEL_ARITH_DEFS)
    Core.eval(md, RUNTIME_DEFS)
    md
end

planner_objective(m::Model) = get!(() -> _compile_objective(m), m.cache, :planner_objective)::PlannerObjective

"Names the preprocessor gives the derivative blocks of the planner objective's `static_model_simple`, by order."
_objective_block_name(k::Int) = k == 1 ? "jacobian" : k == 2 ? "hessian" : k == 3 ? "third_derivative" : "$(k)th_derivative"

"""
    objective_sparse_derivs(m, order, y, params) -> (cols, vals)

The derivatives of order `order` of the planner objective as the preprocessor writes them (`objective_g<order>`): `cols` (nnz x
order) are 1-based declaration-order indices of the endogenous variables, one row per non-zero symmetric element, `vals` their
values. Order 1 drops explicit zeros (`objective_g1` is a sparse matrix in Dynare). Compiled from the `static_model_simple` block
on first use; orders above the one the preprocessor computed (the file's `stoch_simul(order=)`) are refused.
"""
function objective_sparse_derivs(m::Model, order::Int, y, params)
    ent = get!(m.cache, Symbol("objective_der_$order")) do
        st = _statement(m, "planner_objective")
        st === nothing && throw(OptimalPolicyError("there is no planner_objective statement in the .mod file"))
        blk = get(st, "static_model_simple", nothing)
        blk === nothing && throw(ModelError("planner_objective without the preprocessor's static_model_simple block"))
        haskey(blk, _objective_block_name(order)) ||
            throw(OptimalPolicyError("the preprocessor wrote no derivatives of order $order of the planner objective"))
        isempty(get_or(blk, "external_functions_temporary_terms_", [])) || throw(ModelError("external functions in the planner objective are not supported"))
        pre = String[]
        for (i, nm) in enumerate(m.endo_names); push!(pre, "$nm = __y[$i]"); end
        for (i, nm) in enumerate(m.param_names); push!(pre, "$nm = __p[$i]"); end
        for nm in m.exo_names; push!(pre, "$nm = 0.0"); end
        for d in get_or(blk, "model_local_variables", []); push!(pre, "$(d["variable"]) = $(d["value"])"); end
        temps(key) = String["$(d["temporary_term"]) = $(d["value"])" for d in get_or(blk, key, [])]
        body = String[]
        append!(body, temps("temporary_terms_"))
        for k in 1:order
            append!(body, temps("temporary_terms_" * _objective_block_name(k)))
        end
        entries = get_or(get_or(blk, _objective_block_name(order), Dict()), "entries", [])
        idx = Matrix{Int}(undef, length(entries), order)
        for (r, e) in enumerate(entries)
            idx[r, :] .= Int.(e["indices"][2:end])
        end
        vals = "Float64[" * join(("Float64($(e["val"]))" for e in entries), ", ") * "]"
        src = "function (__y, __p)\n" * join(vcat(pre, body), "\n") * "\n" * vals * "\nend"
        (idx, _model_cache_get!(() -> Core.eval(_objective_module(m), _floatify(_matlab_comparisons(Meta.parse(src)))), (:objective, src)))
    end
    idx, fn = ent
    v = Base.invokelatest(fn, Vector{Float64}(y), Vector{Float64}(params))
    if order == 1
        keep = v .!= 0
        return idx[keep, :], v[keep]
    end
    idx, v
end

function _po_call(@nospecialize(f), y, p)          # not specialised on the per-model function type (no compile per model load)
    try
        Base.invokelatest(f, Vector{Float64}(y), Vector{Float64}(p))
    catch e
        e isa DomainError || rethrow()
        nothing
    end
end
objective_value(po::PlannerObjective, y, p) = (v = _po_call(po.value_fn, y, p); v === nothing ? NaN : Float64(v))
function objective_gradient(po::PlannerObjective, y, p)
    g = zeros(po.n)
    ent = _po_call(po.jac_fn, y, p)
    ent === nothing && return fill(NaN, po.n)
    for (c, v) in ent
        g[c] += v
    end
    g
end
function objective_hessian(po::PlannerObjective, y, p)
    H = zeros(po.n, po.n)
    ent = _po_call(po.hess_fn, y, p)
    ent === nothing && return fill(NaN, po.n, po.n)
    for (i, j, v) in ent
        H[i, j] += v
        i != j && (H[j, i] += v)
    end
    H
end

"Second derivatives of the objective, refused when the preprocessor only computed the first (order-1 `stoch_simul` in the file)."
function _objective_hessian_checked(m::Model, po::PlannerObjective, y, p)
    if !po.has_hessian
        # an objective with a constant gradient has an empty Hessian: compare gradients at two points
        g0 = objective_gradient(po, y, p)
        g1 = objective_gradient(po, y .* 1.01 .+ 0.01, p)
        isapprox(g0, g1; rtol=1e-12, atol=1e-12) ||
            throw(ModelError("the preprocessor computed the planner objective's derivatives to order 1 only (the file asks for order 1): reload the file with stoch_simul(order=2) or an order-2 evaluate_planner_objective"))
    end
    objective_hessian(po, y, p)
end

# ---------------------------------------------------------------------- evaluate_planner_objective
"`A * kron(B, C)` (A_times_B_kronecker_C.m)."
_akc(A, B, C) = A * kron(B, C)

"`options_.lyapunov_fixed_point_tol`, `lyapunov_complex_threshold` defaults and the persistent state of lyapunov_symm.m (method 3)."
mutable struct _LyapState
    X::Union{Nothing,Matrix{Float64}}
    method::Int
end

"""
lyapunov_symm.m with method 3 (fixed-point iterations, as evaluate_planner_objective calls it). MATLAB keeps the last solution in
a persistent variable and starts the next call (of the same size) from it with at most 300 iterations (2000 for the first call);
here it is kept per model. When the iterations do not converge Dynare switches to the Schur method for the rest of the session.
"""
function _lyapunov_fixed_point(m::Model, a::AbstractMatrix, b::AbstractMatrix; tol=1e-10, qz_criterium=QZ_CRITERIUM, complex_threshold=1e-15)
    st = get!(() -> _LyapState(nothing, 3), m.cache, :lyap_fp)::_LyapState
    if st.method == 3
        if st.X === nothing || size(st.X, 1) != size(b, 1)
            X, max_it = Matrix{Float64}(b), 2000
        else
            X, max_it = st.X, 300
        end
        it, evol = 0, 100.0
        at = transpose(a)
        while evol > tol && it < max_it
            Xold = X
            X = a * X * at + b
            evol = maximum(sum(abs, X - Xold; dims=1))
            it += 1
        end
        st.X = X
        if it >= max_it
            @info "lyapunov_symm:: convergence not achieved in solution of Lyapunov equation after $it iterations, switching method from 3 to 0"
            st.method = 0
        else
            return X
        end
    end
    lyapunov_symm(a, b; qz_criterium=qz_criterium, complex_threshold=complex_threshold)[1]
end

"`oo_.planner_objective_value`. `conditional` is a number, or under Ramsey policy the two values with the multipliers initially 0 and at their steady state."
struct PlannerObjectiveValue
    unconditional::Float64
    conditional::Union{Float64,@NamedTuple{zero_initial_multiplier::Float64, steady_initial_multiplier::Float64}}
end
function Base.getproperty(v::PlannerObjectiveValue, s::Symbol)
    c = getfield(v, :conditional)
    s === :zero_initial_multiplier && return c isa Float64 ? throw(ArgumentError("no Ramsey welfare values: not a Ramsey model")) : c.zero_initial_multiplier
    s === :steady_initial_multiplier && return c isa Float64 ? throw(ArgumentError("no Ramsey welfare values: not a Ramsey model")) : c.steady_initial_multiplier
    getfield(v, s)
end
Base.propertynames(::PlannerObjectiveValue) = (:unconditional, :conditional, :zero_initial_multiplier, :steady_initial_multiplier)

function format_planner_objective(v::PlannerObjectiveValue; ramsey::Bool, discretionary::Bool=false)
    if ramsey
        return @sprintf("\nApproximated value of unconditional welfare:  %10.8f\n\nApproximated value of conditional welfare:\n    - with initial Lagrange multipliers set to 0: %10.8f\n    - with initial Lagrange multipliers set to steady state: %10.8f\n",
                        v.unconditional, v.zero_initial_multiplier, v.steady_initial_multiplier)
    end
    kind = discretionary ? " with discretionary policy" : ""
    @sprintf("\nApproximated value of unconditional welfare%s:  %10.8f\n\nApproximated value of conditional welfare%s: %10.8f\n", kind, v.unconditional, kind, v.conditional)
end

"""
M_.endo_histval as the histval block builds it (unset variables are 0), or nothing without histval. Built from the block alone: a
Ramsey model's steady state cannot be computed where the block stands (the planner is declared after it).
"""
_op_histval_vector(m::Model) = (h = _histval_state(m); h === nothing ? nothing : h.endo)

"""
`planner-objective-det-shocks-empty-exo-simul`: get_initial_state tests `all(oo_.exo_simul(1,:)==0)` before it reads M_.det_shocks, and oo_.exo_simul is 0x0 until a
simulation has run: with deterministic shocks and no earlier `stoch_simul`, Dynare stops. Corrected by default (the period-1 shocks are used, with a warning).
"""
function _check_det_shocks_exo_simul(m::Model, u, exo_simul_empty::Bool, replicate::Bool)
    (u === nothing && exo_simul_empty && !isempty(m.det_shocks)) || return nothing
    dynare_bug("planner-objective-det-shocks-empty-exo-simul", replicate) &&
        throw(OptimalPolicyError("oo_(1,_): out of bound 0 (dimensions are 0x0)"))
    nothing
end

"get_initial_state of evaluate_planner_objective.m: `(yhat_L_SS, yhat_L_0, u)`."
function _initial_state(m::Model, ys, order_var, nstatic, nspred; histval=nothing, u=nothing, exo_simul_empty::Bool=false, replicate_dynare_bugs::Bool=false)
    _check_det_shocks_exo_simul(m, u, exo_simul_empty, replicate_dynare_bugs)
    mult = Int[Int(a["endo_index"]) for a in get_or(m.raw, "aux_vars", []) if get(a, "type", -1) == 6]
    nonmult = trues(m.n_endo); nonmult[mult] .= false
    y_ss = Vector{Float64}(ys)
    y_0 = zeros(m.n_endo)
    hv = histval === nothing ? _op_histval_vector(m) : Vector{Float64}(histval)
    if hv !== nothing
        y_ss[nonmult] = hv[nonmult]
        y_0[nonmult] = hv[nonmult]
    else
        y_0[nonmult] = ys[nonmult]
    end
    sv = order_var[nstatic+1:nstatic+nspred]
    yhat_0 = y_0[sv] - ys[sv]
    yhat_ss = y_ss[sv] - ys[sv]
    if u === nothing
        u = exo_steady(m)
        if !isempty(m.det_shocks)
            # M_.det_shocks holds one entry per exogenous variable and period
            ent = Tuple{Int,Int,Float64}[(e[1], p, e[4]) for e in m.det_shocks for p in e[2]:e[3]]
            periods = [e[2] for e in ent]
            any(==(0), periods) && println("evaluate_planner_objective: M_.det_shocks contains values for the predetermined t=0 period. Dynare will ignore them. Use histval to set the value of lagged innovations.")
            any(>(1), periods) && println("evaluate_planner_objective: Shock values for periods not contained in the initial information set (t=1) have been provided. Note that they will be ignored.")
            for (ix, p, v) in ent
                p == 1 && (u[ix] = v)
            end
        end
    end
    yhat_ss, yhat_0, Vector{Float64}(u)
end

_hessian_eq_zero(m::Model) = m.fns.dyn_g2 === nothing || isempty(m.fns.g2_idx) || m.max_deriv_order < 2 && false

"""
    evaluate_planner_objective(m, dr=nothing; order=nothing, u=nothing, histval=nothing, ramsey=nothing, discretionary=nothing,
                               params=nothing, Sigma_e=nothing, replicate_dynare_bugs=false, print_results=false) -> PlannerObjectiveValue

Welfare as `evaluate_planner_objective.m` approximates it, from decision rules `dr` (the Dict of `k_order` / `as_dr(first_order(m))`
or `discretionary_policy(m).dr`; solved at `order`, default the .mod file's `stoch_simul` order, else 2, when omitted). Orders
1 and 2 in MATLAB code; above (Ramsey models only, as Dynare) through Dynare's `k_order_welfare` and `k_order_mean`, where the unconditional
welfare is the mean of a simulation of `periods` (`ramsey.periods`, 10000) periods after `drop` (`ramsey.drop`, 1000) with the shocks
`chol(Sigma_e) * randn(nxs, periods)` drawn from `rng` (default a fresh Octave stream in its initial state). `u` is the shock vector of the first period of the conditional
welfare: Dynare takes `oo_.exo_simul(1,:)`, which is the first *simulated* shock after a `stoch_simul` with `periods > 0`, else
the exogenous steady state (the default here), or the deterministic shocks of period 1. `histval` (default the .mod file's
`histval` block) sets the initial state.

Unconditional welfare is `E[U]/(1-beta)`; conditional welfare starts from the deterministic steady state (or `histval`); under
Ramsey policy it is reported with the multipliers initially at their steady state and at zero.

Dynare 7.2 defect, corrected by default (see the head of this file); `replicate_dynare_bugs=true` reproduces Dynare's value.
"""
function evaluate_planner_objective(m::Model, dr=nothing; order=nothing, u=nothing, histval=nothing, ramsey=nothing, discretionary=nothing,
                                    params=nothing, Sigma_e=nothing, replicate_dynare_bugs::Bool=false, print_results::Bool=false,
                                    rng=nothing, periods=nothing, drop=nothing, pruning=nothing, exo_simul_empty::Bool=false)
    ramsey = ramsey === nothing ? is_ramsey(m) : ramsey
    discretionary = discretionary === nothing ? is_discretionary(m) : discretionary
    so = stoch_options(m)
    dr isa FirstOrderSolution && (dr = as_dr(dr))
    if u === nothing && isempty(m.det_shocks) && Int(get(so, "periods", 0)) > 0
        warn_once(m, "evaluate_planner_objective: the .mod file simulates (periods > 0), so Dynare's conditional welfare starts from the first simulated shock (oo_.exo_simul(1,:)); JDyn uses the exogenous steady state unless u= is given (the dynare() workspace commands pass it)")
    end
    order === nothing && (order = dr !== nothing && haskey(dr, "order") ? Int(dr["order"]) : Int(get(so, "order", 2)))
    if dr === nothing
        dr = discretionary ? discretionary_policy(m; warm_start=false, store_hold=false).dr :
             order == 1 ? as_dr(first_order(m; loglinear=false)) : solve_decision_rule(m, order; loglinear=false)
    end
    params = Vector{Float64}(params === nothing ? (haskey(dr, "params") && dr["params"] !== nothing ? dr["params"] : m.params) : params)
    Sigma = Matrix{Float64}(Sigma_e === nothing ? m.Sigma_e : Sigma_e)
    beta = planner_discount(m, params)
    beta >= 1 && println("evaluate_planner_objective: the planner discount factor is not strictly smaller than 1. Unconditional welfare will not be finite.")
    po = planner_objective(m)
    ys = Vector{Float64}(dr["ys"])
    get(dr, "loglinear", false) == true && throw(ModelError("evaluate_planner_objective with loglinear rules is not supported"))
    _, _, cnt = dr_ordering(m.lead_lag_incidence)
    nstatic, nspred = cnt.nstatic, cnt.npred + cnt.nboth
    ov = Vector{Int}(dr["order_var"])
    n = m.n_endo
    ghx, ghu = Matrix{Float64}(dr["ghx"]), Matrix{Float64}(dr["ghu"])
    nx = size(ghu, 2)
    gy = zeros(n, nspred); gu = zeros(n, nx)
    gy[ov, :] = ghx; gu[ov, :] = ghu
    Gy = ghx[nstatic+1:nstatic+nspred, :]
    Gu = ghu[nstatic+1:nstatic+nspred, :]
    U = objective_value(po, ys, params)
    Uy = reshape(objective_gradient(po, ys, params), 1, :)
    I_ = Matrix{Float64}(I, nspred, nspred)
    lqhessian = _hessian_eq_zero_dynare(m)
    local EW, W_SS, W_0
    if order == 1 && !discretionary
        EW = U / (1 - beta)
        Wbar = U / (1 - beta)
        Wy = _mrdivide_minnorm(Uy * gy, I_ - beta * Gy)             # singular with a discount factor of 1 and a unit root
        Wu = Uy * gu + beta * Wy * Gu
        yss, y0, uu = _initial_state(m, ys, ov, nstatic, nspred; histval=histval, u=u, exo_simul_empty=exo_simul_empty, replicate_dynare_bugs=replicate_dynare_bugs)
        W_SS = Wbar + (Wy * yss)[1] + (Wu * uu)[1]
        W_0 = Wbar + (Wy * y0)[1] + (Wu * uu)[1]
    elseif order == 2 || discretionary
        lq = discretionary || lqhessian
        Uyy = reshape(_objective_hessian_checked(m, po, ys, params), 1, :)
        Uyygygy, Uyygugu = _akc(Uyy, gy, gy), _akc(Uyy, gu, gu)
        # Dynare 7.2: kron(gu, gy) (u-major) where the layout of Wyu*kron(yhat, u) is y-major: kron(gy, gu) is the consistent one
        # the two layouts differ only with several shocks and several predetermined variables
        wyu_bug = (nspred > 1 && nx > 1) ? dynare_bug("planner-objective-order2-wyu-kron", replicate_dynare_bugs) : replicate_dynare_bugs
        Uyygugy = wyu_bug ? _akc(Uyy, gu, gy) : _akc(Uyy, gy, gu)
        var_list = [m.endo_names[i] for i in ov[nstatic+1:nstatic+nspred]]
        mom_order = lq ? 1 : 2
        if !lq
            for k in ("ghxx", "ghxu", "ghuu", "ghs2")
                haskey(dr, k) || throw(OptimalPolicyError("evaluate_planner_objective at order 2 needs second-order rules"))
            end
            get(so, "pruning", false) == true && println("evaluate_planner_objective: pruning option is not supported and will be ignored")
        end
        # disp_th_moments with the options of the last stoch_simul: under hp_filter or bandpass_filter the welfare then uses the filtered variances
        filtered = (get(so, "hp_filter", 0) != 0 || get(so, "bandpass.indicator", false) == true) && nspred > 0
        plain = filtered && dynare_bug("planner-welfare-filtered", replicate_dynare_bugs) ? (;) : (; hp_filter=0, bandpass=false)
        if nspred > 0
            mo = Logging.with_logger(Logging.NullLogger()) do
                theoretical_moments(m, dr; var_list=var_list, Sigma_e=Sigma, order=mom_order, pruning=false, nodecomposition=true,
                                    conditional_variance_decomposition=Int[], ar=0, nocorr=true, plain...)
            end
            Ey = Vector{Float64}(mo.mean); Vy = Matrix{Float64}(mo.var)
        else
            Ey, Vy = zeros(0), zeros(0, 0)
        end
        if !lq && (any(isnan, Ey) || any(isnan, Vy))
            println("evaluate_planner_objective: encountered NaN moments in the endogenous variables; they are replaced by a large number (options_.huge_number)")
        end
        Ey = replace(Ey, NaN => 1e7); Vy = replace(Vy, NaN => 1e7)
        Euu = vec(Sigma)
        Wbar = U / (1 - beta)
        Wy = _mrdivide_minnorm(Uy * gy, I_ - beta * Gy)             # singular with a discount factor of 1 and a unit root
        Wu = Uy * gu + beta * Wy * Gu
        qz = qz_criterium(m)
        local Wyy, Wuu, Wss, Wyu
        if !lq
            gyy = zeros(n, nspred^2); gyy[ov, :] = dr["ghxx"]
            gyu = zeros(n, nspred * nx); gyu[ov, :] = dr["ghxu"]
            guu = zeros(n, nx^2); guu[ov, :] = dr["ghuu"]
            gss = zeros(n); gss[ov] = vec(dr["ghs2"])
            Gyy = Matrix{Float64}(dr["ghxx"])[nstatic+1:nstatic+nspred, :]
            Gyu = Matrix{Float64}(dr["ghxu"])[nstatic+1:nstatic+nspred, :]
            Guu = Matrix{Float64}(dr["ghuu"])[nstatic+1:nstatic+nspred, :]
            Gss = vec(dr["ghs2"])[nstatic+1:nstatic+nspred]
            Eyhat = Ey - ys[ov[nstatic+1:nstatic+nspred]]
            EU = U + (Uy*gy*Eyhat)[1] + 0.5 * (((Uyygygy + Uy * gyy) * vec(Vy))[1] + ((Uyygugu + Uy * guu) * Euu)[1] + (Uy*gss)[1])
            rhs = reshape(Uyygygy + Uy * gyy + beta * Wy * Gyy, nspred, nspred)
            Wyy = reshape(_lyapunov_fixed_point(m, sqrt(beta) * transpose(Gy), rhs; qz_criterium=qz), 1, :)
            Wuu = Uyygugu + Uy * guu + beta * (_akc(Wyy, Gu, Gu) + Wy * Guu)
            Wss = (Uy * gss + beta * (Wy * Gss + Wuu * Euu)) / (1 - beta)
            Wyu = Uyygugy + Uy * gyu + beta * ((wyu_bug ? _akc(Wyy, Gu, Gy) : _akc(Wyy, Gy, Gu)) + Wy * Gyu)
        else
            EU = U + 0.5 * (Uyygugu * Euu)[1]
            if get(m.info, "maximum_endo_lag", 0) > 0 && nspred > 0
                Eyhat = Ey - ys[ov[nstatic+1:nstatic+nspred]]
                EU = EU + (Uy*gy*Eyhat)[1] + 0.5 * (Uyygygy * vec(Vy))[1]
            end
            Wyy = nspred > 0 ? reshape(_lyapunov_fixed_point(m, sqrt(beta) * transpose(Gy), reshape(Uyygygy, nspred, nspred); qz_criterium=qz), 1, :) : zeros(1, 0)
            Wuu = Uyygugu + beta * _akc(Wyy, Gu, Gu)
            Wss = beta * Wuu * Euu / (1 - beta)
            Wyu = Uyygugy + beta * (wyu_bug ? _akc(Wyy, Gu, Gy) : _akc(Wyy, Gy, Gu))
        end
        EW = Float64(EU isa AbstractArray ? EU[1] : EU) / (1 - beta)
        yss, y0, uu = _initial_state(m, ys, ov, nstatic, nspred; histval=histval, u=u, exo_simul_empty=exo_simul_empty, replicate_dynare_bugs=replicate_dynare_bugs)
        Wq(yh) = (Wbar + (Wy * yh)[1] + (Wu * uu)[1] + (_akc(Wyu, yh, uu) + 0.5 * (Wss + _akc(Wyy, yh, yh) + _akc(Wuu, uu, uu)))[1])
        Wq(yh::Vector) = begin
            yv = reshape(yh, :, 1); uv = reshape(uu, :, 1)
            Wbar + (Wy * yv)[1] + (Wu * uv)[1] + (_akc(Wyu, yv, uv))[1] + 0.5 * ((Wss isa AbstractArray ? Wss[1] : Wss) + (_akc(Wyy, yv, yv))[1] + (_akc(Wuu, uv, uv))[1])
        end
        W_SS, W_0 = Wq(yss), Wq(y0)
    else
        W_0, W_SS, EW = _welfare_k_order(m, dr, order, params, Sigma, beta, po, nstatic, nspred, cnt, histval, u, rng, periods, drop,
                                         pruning, ramsey, replicate_dynare_bugs; exo_simul_empty=exo_simul_empty)
    end
    out = ramsey ? PlannerObjectiveValue(EW, (zero_initial_multiplier=Float64(W_0), steady_initial_multiplier=Float64(W_SS))) :
                   PlannerObjectiveValue(EW, Float64(W_SS))
    print_results && print(format_planner_objective(out; ramsey=ramsey, discretionary=discretionary))
    out
end

"""
evaluate_planner_objective.m, `options_.order > 2 && ~options_.discretionary_policy`: `(W_0, W_SS, EW)` from Dynare's `k_order_welfare`
(the welfare's own derivatives, appended to the rule's folded tensors) and `k_order_mean` (the simulated mean and the conditional welfare).
"""
function _welfare_k_order(m, dr, order, params, Sigma, beta, po, nstatic, nspred, cnt, histval, u, rng, periods, drop, pruning, ramsey,
                          replicate_dynare_bugs; exo_simul_empty::Bool=false)
    so = stoch_options(m)
    pruning === nothing && (pruning = get(so, "pruning", false) == true)
    ramsey || throw(OptimalPolicyError("The considered model must be a Ramsey-typed model !"))      # k_order_welfare.cc
    all(i -> haskey(dr, "g_$i"), 0:order) ||
        throw(OptimalPolicyError("evaluate_planner_objective at order $order needs the folded tensors g_0 ... g_$order of the k-order solver"))
    ys = Vector{Float64}(dr["ys"])
    W = try
        k_order_welfare(m; order=order, ys=ys, params=params, pruning=pruning, Sigma_e=Sigma, replicate_dynare_bugs=replicate_dynare_bugs)
    catch e
        e isa KOrderError ? throw(OptimalPolicyError("k_order_welfare: " * e.msg)) : rethrow()
    end
    g = Dict{String,Any}("g_$i" => vcat(Matrix{Float64}(dr["g_$i"]), W["W_$i"]) for i in 0:order)
    ov = Vector{Int}(dr["order_var"])
    U = objective_value(po, ys, params)
    ysteady = vcat(ys[ov], U / (1 - beta))
    periods = Int(periods === nothing ? get(get(m.options, "evaluate_planner_objective", Dict{String,Any}()), "ramsey.periods", solver_option(m, "ramsey.periods", 10000)) : periods)
    drop = Int(drop === nothing ? get(get(m.options, "evaluate_planner_objective", Dict{String,Any}()), "ramsey.drop", solver_option(m, "ramsey.drop", 1000)) : drop)
    active = findall(!=(0), diag(Sigma))
    nxs = length(active)
    exo = zeros(m.n_exo, periods)
    if !isempty(Sigma) && nxs > 0
        S = Sigma[active, active]
        chol_S = octave_exact() ? ochol(S) : Matrix(cholesky(Symmetric(S)).U)
        r = rng === nothing ? OctaveRNG(0) : rng
        z = randn(r, nxs, periods)
        exo[active, :] = octave_exact() ? omtimes(chol_S, z) : chol_S * z
    end
    yhat_start = zeros(m.n_endo + 1)
    head = (Float64(order), Float64(cnt.nstatic), Float64(cnt.npred), Float64(cnt.nboth), Float64(cnt.nfwrd + 1), Float64(m.n_exo), 1.0)
    # k_order_mean: the mean after the first `drop` periods, and the single period with the shocks `uu`, from yhat_start
    path(sh) = _polynomial_simulate(g, order, nstatic, nspred, yhat_start .+ ysteady, Matrix{Float64}(sh), ysteady)
    mean_of(sh, drop) = octave_exact() ? mex_call("k_order_mean", 1, head..., Float64(drop), yhat_start, sh, ysteady, g)[1] :
                        vec(sum(view(path(sh), :, max(drop, 1)+2:size(sh, 2)+1); dims=2)) ./ (size(sh, 2) - drop)
    one_period(uu) = octave_exact() ? mex_call("k_order_mean", 2, head..., 0.0, yhat_start, reshape(uu, :, 1), ysteady, g)[2] : path(reshape(uu, :, 1))[:, 2:2]
    local W_0, W_SS, EW
    try
        moment = mean_of(exo, drop)
        EW = Float64(moment[end])
        yhat_L_SS, yhat_L_0, uu = _initial_state(m, ys, ov, nstatic, nspred; histval=histval, u=u, exo_simul_empty=exo_simul_empty, replicate_dynare_bugs=replicate_dynare_bugs)
        yhat_start[nstatic+1:nstatic+nspred] = yhat_L_SS
        sim = one_period(uu)
        W_SS = Float64(sim[end, 1])
        W_0 = W_SS
        if ramsey
            yhat_start[nstatic+1:nstatic+nspred] = yhat_L_0
            sim = one_period(uu)
            W_0 = Float64(sim[end, 1])
        end
    catch e
        e isa MexError ? throw(OptimalPolicyError("k_order_mean: " * e.msg)) : rethrow()
    end
    W_0, W_SS, EW
end

"M_.hessian_eq_zero: the dynamic model has no second derivatives (a linear model)."
_hessian_eq_zero_dynare(m::Model) = get!(m.cache, :hessian_eq_zero) do
    m.fns.dyn_g2 === nothing ? false : isempty(m.fns.g2_idx)
end::Bool

"""
`evaluate_planner_objective` after a perfect-foresight simulation of a Ramsey model: the planner objective summed backwards along the
path (`endo` is `endo_nbr x T`, as `oo_.endo_simul`), from `U(T-lead)/(1-beta)`. `conditional` is the welfare of the path.
"""
function evaluate_planner_objective_perfect_foresight(m::Model, endo::AbstractMatrix; params=nothing)
    params = Vector{Float64}(params === nothing ? m.params : params)
    beta = planner_discount(m, params)
    beta >= 1 && println("evaluate_planner_objective: the planner discount factor is not strictly smaller than 1. Unconditional welfare will not be finite.")
    po = planner_objective(m)
    lead, lag = Int(m.raw["model_info"]["maximum_lead"]), Int(m.raw["model_info"]["maximum_lag"])
    T = size(endo, 2)
    EW = objective_value(po, endo[:, T-lead], params) / (1 - beta)
    W = EW
    for t in T-lead:-1:1+lag
        W = objective_value(po, endo[:, t], params) + beta * W
    end
    PlannerObjectiveValue(EW, W)
end

# ---------------------------------------------------------------------- discretionary policy
"""
Outcome of `discretionary_policy`: `dr` (Dynare's `oo_.dr`: `ys`, `ghx`, `ghu`, `order_var`, `state_var`, order 1), the transition `H`
and impact `G` in declaration order (y_t = H y_{t-1} + G e_t), the welfare and the number of iterations.
"""
struct DiscretionaryResult
    dr::Dict{String,Any}
    H::Matrix{Float64}
    G::Matrix{Float64}
    instruments::Vector{String}
    welfare::Union{Nothing,PlannerObjectiveValue}
    iterations::Int
end

function _sylvester_doubling(d, g, h, tol, maxit)
    v = copy(d)
    if octave_exact()                      # SylvesterDoubling of discretionary_policy_engine.m with Octave's operations
        for _ in 1:maxit
            vadd = omtimes(omtimes(g, v), h)
            v = v + vadd
            onorm1(vadd) <= tol * onorm1(v) && break
            g = omtimes(g, g)
            h = omtimes(h, h)
        end
        return v
    end
    for _ in 1:maxit
        vadd = g * v * h
        v = v + vadd
        opnorm(vadd, 1) <= tol * opnorm(v, 1) && break
        g = g * g
        h = h * h
    end
    v
end

"Fallback of discretionary_policy_engine: `v = d + g v h` solved directly."
function _sylvester_direct(d, g, h)
    n, mm = size(d)
    K = Matrix{Float64}(I, n * mm, n * mm) - kron(transpose(h), g)
    reshape(K \ vec(d), n, mm)
end

"""
discretionary_policy_engine.m (Dennis 2007): iterates on the policy rule and value function of the linear-quadratic problem until the
rule converges. `instr_id` is 1-based. Returns `(H, G, retcode, iterations)`.
"""
function discretionary_policy_engine(AAlag, AA0, AAlead, BB, bigw, instr_id, beta, maxit, tol, qz_criterium, H00=nothing)
    eq_nbr_, endo_nbr = size(AAlag)
    exo_nbr = size(BB, 2)
    y = setdiff(1:endo_nbr, instr_id)
    instr_nbr = length(instr_id)
    A0, A1, A2 = AA0[:, y], -AAlag[:, y], -AAlead[:, y]
    A3, A4, A5 = -AA0[:, instr_id], -AAlead[:, instr_id], -BB
    W, Q = bigw[y, y], bigw[instr_id, instr_id]
    A6 = -AAlag[:, instr_id]
    aux = vec(any(A6 .!= 0; dims=1))
    naux = count(aux)
    ny, mm = eq_nbr_, eq_nbr_ + naux
    A00 = zeros(mm, mm); A00[1:ny, 1:ny] = A0; A00[ny+1:end, ny+1:end] = Matrix{Float64}(I, naux, naux)
    A11 = zeros(mm, mm); A11[1:ny, 1:ny] = A1; A11[1:ny, ny+1:end] = A6[:, aux]
    A22 = zeros(mm, mm); A22[1:ny, 1:ny] = A2
    A33 = zeros(mm, instr_nbr); A33[1:ny, :] = A3; A33[ny+1:end, aux] = Matrix{Float64}(I, naux, naux)
    A44 = zeros(mm, instr_nbr); A44[1:ny, :] = A4
    A55 = zeros(mm, exo_nbr); A55[1:ny, :] = A5
    WW = zeros(mm, mm); WW[1:ny, 1:ny] = W
    endo_augm_id = setdiff(1:endo_nbr+naux, instr_id)
    H0 = zeros(endo_nbr + naux, endo_nbr + naux)
    H00 === nothing || (H0[1:endo_nbr, 1:endo_nbr] = H00)
    H10 = H0[endo_augm_id, endo_augm_id]
    F10 = H0[instr_id, endo_augm_id]
    it = 0
    H1, F1 = H10, F10
    local A3DPD, Dinv, rcode
    exact = octave_exact()
    mt = omtimes
    while true
        it += 1
        if exact                         # the loop below with Octave's operations, in the m-file's association order
            WQ = WW + mt(mt(beta * transpose(F1), Q), F1)
            P = _sylvester_doubling(WQ, beta * transpose(H1), H1, tol, maxit)
            if !all(isfinite, P)
                P = _sylvester_direct(WQ, beta * transpose(H1), H1)
                all(isfinite, P) || return nothing, nothing, 2, it
            end
            D = A00 - mt(A22, H1) - mt(A44, F1)
            Dinv = oinv(D)
            A3DPD = mt(mt(mt(A33, Dinv; ta=true, tb=true), P), Dinv)
            F1 = omldivide(-(Q + mt(A3DPD, A33)), mt(A3DPD, A11))
            H1 = mt(Dinv, A11 + mt(A33, F1))
            dQ = abs.(vcat(H1, F1) - vcat(H10, F10))
            NQ = all(isnan, dQ) ? NaN : maximum(x -> isnan(x) ? -Inf : x, dQ)       # Octave's max skips NaNs
        else
            P = _sylvester_doubling(WW + beta * transpose(F1) * Q * F1, beta * transpose(H1), H1, tol, maxit)
            if !all(isfinite, P)
                P = _sylvester_direct(WW + beta * transpose(F1) * Q * F1, beta * transpose(H1), H1)
                all(isfinite, P) || return nothing, nothing, 2, it
            end
            D = A00 - A22 * H1 - A44 * F1
            Dinv = inv(D)
            A3DPD = transpose(A33) * transpose(Dinv) * P * Dinv
            F1 = -((Q + A3DPD * A33) \ (A3DPD * A11))
            H1 = Dinv * (A11 + A33 * F1)
            NQ = maximum(abs, vcat(H1, F1) - vcat(H10, F10))
        end
        rcode = isnan(NQ) ? 3 : it > maxit ? 2 : NQ < tol ? 1 : 0
        rcode != 0 && break
        H10, F10 = H1, F1
    end
    rcode == 3 && return nothing, nothing, 63, it
    rcode == 2 && return nothing, nothing, 61, it
    maximum(abs, eigvals(H1)) > qz_criterium && return nothing, nothing, 62, it
    if exact
        F2 = omldivide(-(Q + mt(A3DPD, A33)), mt(A3DPD, A55))
        H2 = mt(Dinv, A55 + mt(A33, F2))
    else
        F2 = -((Q + A3DPD * A33) \ (A3DPD * A55))
        H2 = Dinv * (A55 + A33 * F2)
    end
    H = zeros(endo_nbr + naux, endo_nbr + naux)
    G = zeros(endo_nbr + naux, exo_nbr)
    H[endo_augm_id, endo_augm_id] = H1
    H[instr_id, endo_augm_id] = F1
    G[endo_augm_id, :] = H2
    G[instr_id, :] = F2
    if naux > 0                                  # lagged instruments: their auxiliary columns
        H[:, instr_id[aux]] = H[:, size(H, 2)-naux+1:end]
    end
    H[1:endo_nbr, 1:endo_nbr], G[1:endo_nbr, :], 0, it
end

const _DP_MESSAGES = Dict(61 => "Discretionary policy: maximum number of iterations has been reached. Procedure failed.",
    62 => "Discretionary policy: some eigenvalues greater than options_.qz_criterium. Model potentially unstable.",
    63 => "Discretionary policy: NaN elements are present in the solution. Procedure failed.",
    64 => "discretionary_policy: the derivatives of the objective function contain NaN.",
    65 => "discretionary_policy: the model must be written in deviation form and not have constant terms or an analytical steady state needs to be provided.",
    66 => "discretionary_policy: the objective function must have zero first order derivatives.",
    2 => "discretionary_policy: the Sylvester equation of the value function could not be solved.")

"""
    discretionary_policy(m; params=nothing, tol, maxit, qz_criterium, H0, welfare=true, u=nothing, warm_start=true) -> DiscretionaryResult

`discretionary_policy` (Dynare 7.2's discretionary_policy.m / discretionary_policy_1.m): the optimal policy under discretion of a
linear-quadratic problem (Dennis 2007), with the `instruments` and `planner_objective` of the .mod file. `tol`
(`discretionary_tol`, default 1e-7) and `maxit` (`dp.maxit`, 3000) default to the file's options.

As in Dynare the objective's first derivatives and Hessian are taken at zero and the model's at the steady state given by a
steady-state file or block, else at zero (the model must then be written in deviations). Like Dynare's persistent variable, the
previous solution of the same model starts the iterations (`warm_start=false`, or `H0`, changes that). `welfare` adds
`evaluate_planner_objective` (`u`: see there).
"""
function discretionary_policy(m::Model; params=nothing, tol=nothing, maxit=nothing, qz_criterium=nothing, H0=nothing, welfare::Bool=true, u=nothing,
                              warm_start::Bool=true, Sigma_e=nothing, store_hold::Bool=true)
    opts = get(m.options, "discretionary_policy", Dict{String,Any}())
    so = stoch_options(m)
    (get(opts, "loglinear", false) == true || get(so, "loglinear", false) == true) &&
        throw(DiscretionaryPolicyError("discretionary_policy is not compatible with `loglinear` option set to 1"))
    Int(get(opts, "order", 1)) == 1 || throw(DiscretionaryPolicyError("discretionary_policy: only linear-quadratic problems can be solved"))
    tol = Float64(tol === nothing ? get(opts, "discretionary_tol", get(so, "discretionary_tol", 1e-7)) : tol)
    maxit = Int(maxit === nothing ? get(opts, "dp.maxit", get(so, "dp.maxit", 3000)) : maxit)
    qz = JDynCore.qz_criterium(m, qz_criterium)
    params = Vector{Float64}(params === nothing ? m.params : params)
    n, nx = m.n_endo, m.n_exo
    neq = eq_nbr(m)
    instr_nbr = n - neq
    instr_nbr == 0 && throw(DiscretionaryPolicyError("discretionary_policy:: There are no available instruments, because the model has as many equations as variables."))
    names = _instrument_names(m)
    length(names) < instr_nbr && throw(DiscretionaryPolicyError("discretionary_policy:: There are fewer declared instruments than omitted equations."))
    length(names) > instr_nbr && throw(DiscretionaryPolicyError("discretionary_policy:: There are more declared instruments than omitted equations."))
    for v in names
        haskey(m.ie, v) || throw(DiscretionaryPolicyError("discretionary_policy:: instrument $v not found"))
    end
    instr_id = Int[m.ie[v] for v in names]
    beta = planner_discount(m, params)
    x = exo_steady(m)
    if _has_steady_state_file(m)
        ys0 = _initval_vector(m)
        ys, params = try
            _evaluate_steady_state_file(m, ys0, x, params)
        catch e
            e isa SteadyStateError || rethrow()
            throw(DiscretionaryPolicyError("steady-state file failed: $(e.msg)", 19))
        end
        any(a -> true, get_or(m.raw, "aux_vars", [])) && (ys = fill_auxiliary(m, ys, x, params))
        if !(get(get(m.options, "steady", Dict()), "steadystate.nocheck", false) == true)
            res = static_resid(m, ys, x, params)
            (maximum(abs, res) <= DYNARE_TOLF && !any(isnan, res)) ||
                throw(DiscretionaryPolicyError("the steady state given by the steady-state file does not solve the static model (Dynare's error 19)", 19))
        end
    else
        ys = zeros(n)
    end
    po = planner_objective(m)
    y0 = zeros(n)
    Uy = objective_gradient(po, y0, params)
    any(isnan, Uy) && throw(DiscretionaryPolicyError(_DP_MESSAGES[64], 64))
    any(!=(0), Uy) && throw(DiscretionaryPolicyError(_DP_MESSAGES[66], 66))
    Wm = _objective_hessian_checked(m, po, y0, params)
    tolf = Float64(get(get(m.options, "steady", Dict()), "solve_tolf", DYNARE_TOLF))
    resid = dynamic_resid(m, repeat(ys, 3), zeros(nx), params, ys)[1:neq]
    maximum(abs, resid) <= tolf || throw(DiscretionaryPolicyError(_DP_MESSAGES[65], 65))
    J = dynamic_jac(m, repeat(ys, 3), zeros(nx), params, ys)[1:neq, :]
    Hold = H0 === nothing && warm_start ? get(m.cache, :dp_Hold, nothing) : H0
    H, G, info, it = discretionary_policy_engine(J[:, 1:n], J[:, n+1:2n], J[:, 2n+1:3n], J[:, 3n+1:end], Wm, instr_id, beta, maxit, tol, qz, Hold)
    if store_hold && (lf = get(ENV, "JDYN_DP_LOG", "")) != ""          # call-by-call trace against a shadow discretionary_policy_1.m (tests, docs/DISCRETION_PROGRESS.md)
        fmt(v) = join((Printf.@sprintf("%.17g", x) for x in vec(v)), " ")
        open(lf, "a") do io
            println(io, info, " | ", fmt(params), " | ", fmt(H), " | ", fmt(G))
        end
        if get(ENV, "JDYN_DP_TRACE", "") != ""
            open(lf * ".trace", "a") do io
                println(io, "call: ", join([string(f.func) for f in stacktrace()[2:min(end, 30)]], " < "))
            end
        end
    end
    info != 0 && throw(DiscretionaryPolicyError(get(_DP_MESSAGES, info, "discretionary_policy failed (info $info)"), info))
    store_hold && (m.cache[:dp_Hold] = H)
    push!(get!(() -> Int[], m.cache, :dp_iterations), it)          # the iterations of each solve (discretionary_policy_engine.m's iter), for tests
    order_var, state_var, _ = dr_ordering(m.lead_lag_incidence)
    ghx = get(m.info, "maximum_endo_lag", 0) > 0 ? H[order_var, state_var] : zeros(n, 0)
    dr = Dict{String,Any}("ys" => ys, "order_var" => order_var, "state_var" => state_var, "ghx" => ghx, "ghu" => G[order_var, :],
                          "order" => 1, "params" => params)
    w = welfare ? evaluate_planner_objective(m, dr; order=1, u=u, ramsey=false, discretionary=true, params=params, Sigma_e=Sigma_e) : nothing
    DiscretionaryResult(dr, H, G, names, w, it)
end

# ---------------------------------------------------------------------- optimal simple rules
"""
`oo_.osr`: optimal parameters, objective value at the optimum, optimiser information; `dr` holds the rules at the optimum and
`error_indicator` is 0 when the model could be solved there.
"""
struct OSRResult
    optim_params::Vector{Pair{String,Float64}}      # in the order of osr_params
    objective_function::Float64
    x::Vector{Float64}
    initial_objective::Float64
    exitflag::Int
    message::String
    iterations::Int
    func_count::Int
    dr::Union{Nothing,Dict{String,Any}}
    error_indicator::Int
end
Base.getindex(r::OSRResult, name::AbstractString) = last(r.optim_params[findfirst(p -> first(p) == name, r.optim_params)])

# resol's error codes that osr.objective penalises with info(2) (when finite)
const _OSR_INFO2 = Set([3, 4, 5, 6, 19, 20, 21, 23, 26, 81, 84, 85])

"M_.osr.variable_weights and M_.osr.variable_indices (1-based), as the preprocessor writes them: a covariance weight is set at (name1, name2) only."
function _osr_weights(m::Model)
    W = zeros(m.n_endo, m.n_endo)
    idx = Int[]
    # each optim_weights block starts afresh (M_.osr.variable_weights is reset): the one in force at the osr statement, else the last
    sts = haskey(m.cache, :osr_weights_stmt) ? [m.cache[:osr_weights_stmt]] : last(_statements(m, "optim_weights"), 1)
    for st in sts
        for d in st["weights"]
            v = Float64(_value(m, d["value"]))
            if haskey(d, "name2")
                i, j = m.ie[d["name1"]], m.ie[d["name2"]]
                W[i, j] = v
                push!(idx, i, j)
            else
                i = m.ie[d["name"]]
                W[i, i] = v
                push!(idx, i)
            end
        end
    end
    W, idx
end

"osr.get_variance_of_endogenous_variables: the variance of the variables in rows `i_var` of the decision rules (DR order), Inf where they are not stationary."
function variance_of_endogenous_variables(m::Model, dr, i_var; Sigma_e=nothing, qz_criterium=nothing, schur_vec_tol=1e-11)
    Sigma = Matrix{Float64}(Sigma_e === nothing ? m.Sigma_e : Sigma_e)
    ghx = Matrix{Float64}(dr["ghx"])[i_var, :]
    ghu = Matrix{Float64}(dr["ghu"])[i_var, :]
    _, _, cnt = dr_ordering(m.lead_lag_incidence)
    ns, nspred = cnt.nstatic, cnt.npred + cnt.nboth
    A = Matrix{Float64}(dr["ghx"])[ns+1:ns+nspred, :]
    B = Matrix{Float64}(dr["ghu"])[ns+1:ns+nspred, :]
    # Octave mode: Octave's products ((B*Sigma_e)*B', (ghx*vx)*ghx' are xgemm with a transposed operand) and lyapunov_symm.m
    oct = octave_exact()
    mul(X, Y; tb=false) = oct ? omtimes(X, Y; tb=tb) : (tb ? X * transpose(Y) : X * Y)
    vx, u = lyapunov_symm(A, mul(mul(B, Sigma), B; tb=true); qz_criterium=JDynCore.qz_criterium(m, qz_criterium))
    n = length(i_var)
    i_stat = size(u, 2) > 0 ? findall(i -> any(abs.(mul(ghx, u)[i, :]) .< schur_vec_tol), 1:n) : collect(1:n)
    out = fill(Inf, n, n)
    gx, gu = ghx[i_stat, :], ghu[i_stat, :]
    out[i_stat, i_stat] = mul(mul(gx, vx), gx; tb=true) + mul(mul(gu, Sigma), gu; tb=true)
    out
end

"`resol.m`: steady state and decision rules at `params`. Returns `(dr, info)`; `info = [code, penalty]`."
function _resol_dr(m::Model, params, order::Int)
    try
        with_logger(NullLogger()) do
            ys, p = steady_state(m; params=params)
            dr = if order == 1
                d = as_dr(first_order(m; ys=ys, params=p, loglinear=false)); d["params"] = p; d
            else
                _ambient_aim(m)                    # aim_solver at order >= 2: Dynare's error (stochastic_solvers.m l.60)
                _ambient_reduction(m) === nothing || throw(ModelError("dr=cycle_reduction / logarithmic_reduction with order $order is only supported by stoch_simul in JDyn (no fallback to QZ or the k-order library)"))
                solve_decision_rule(m, order; ys=ys, params=p, loglinear=false)
            end
            return dr, [0.0]
        end
    catch e
        e isa BlanchardKahnError && return nothing, bk_info_vector(e)[1:2]
        e isa OptimalPolicyError && return nothing, [Float64(something(e.info, 20)), NaN]
        e isa SteadyStateError && return nothing, [Float64(e.code in (20, 22, 24) ? e.code : 20), e.code == 20 ? e.penalty : NaN]    # evaluate_steady_state.m's info
        e isa LoglinearError && return nothing, [26.0, e.penalty]
        (e isa SteadyStateError || e isa KOrderError || e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException ||
         e isa DomainError || e isa LoglinearError) && return nothing, [20.0, NaN]
        rethrow()
    end
end

"The set-up of osr.run and the objective osr.objective."
struct OSRProblem
    m::Model
    param_names::Vector{String}
    i_params::Vector{Int}
    order::Int
    use_planner::Bool
    i_var::Vector{Int}
    W::Matrix{Float64}
    params0::Vector{Float64}
    qz::Float64
    replicate_dynare_bugs::Bool
    analytic::Bool          # osr(analytic_derivation): osr/objective.m's analytic branch (src/analytic_derivation.jl)
end

function OSRProblem(m::Model, param_names, order::Int; replicate_dynare_bugs=false, analytic::Bool=false)
    isempty(param_names) && throw(OSRError("OSR: no parameters to optimise (osr_params)"))
    for p in param_names
        haskey(m.ip, p) || throw(OSRError("OSR: $p is not a parameter of the model"))
    end
    kinds = [st["statementName"] for st in executed(m)]
    iosr = findfirst(==("osr"), kinds)
    ipo = findfirst(==("planner_objective"), kinds)
    # the preprocessor's planner_discount_declared: a planner_objective statement before osr
    use_planner = ipo !== nothing && (iosr === nothing || ipo < iosr)
    i_var, W = Int[], zeros(0, 0)
    if !use_planner
        order == 1 || throw(OSRError("OSR: OSR without planner_objective only supports order=1."))
        Wf, iv = _osr_weights(m)
        any(isinf, Wf) && throw(OSRError("OSR: At least one of the optim_weights is infinite."))
        isempty(iv) && throw(OSRError("OSR: there is neither a planner_objective nor optim_weights"))
        i_var = sort(unique(iv))
        W = Wf[i_var, i_var]
    end
    get(m.info, "maximum_lead", 1) == 0 && throw(OSRError("OSR: Backward or static model: no point in using OSR"))
    p0 = copy(m.params)
    any(isnan, p0[[m.ip[p] for p in param_names]]) && throw(OSRError("OSR: At least one of the initial parameter values for osr_params is NaN"))
    analytic && (use_planner || order != 1) && throw(OSRError("OSR: analytic_derivation is only available at order=1 with optim_weights."))
    OSRProblem(m, String.(param_names), Int[m.ip[p] for p in param_names], order, use_planner, i_var, W, p0, qz_criterium(m), replicate_dynare_bugs,
               analytic)
end

"Debugging hook: called as `f(x, loss, info)` after every OSR objective evaluation; nothing by default."
const _OSR_TRACE = Ref{Any}(nothing)

"`(loss, info)` as osr.objective returns them (loss 1e8 and info[4] the penalty on failure)."
function (pr::OSRProblem)(x::AbstractVector)
    r = _osr_eval(pr, x)
    _OSR_TRACE[] === nothing || _OSR_TRACE[](copy(x), r[1], r[2])
    r
end

function _osr_eval(pr::OSRProblem, x::AbstractVector; want_grad::Bool=false)
    m = pr.m
    p = copy(pr.params0)
    p[pr.i_params] = x
    dr, info = _resol_dr(m, p, pr.order)
    if info[1] != 0
        i2 = length(info) > 1 ? info[2] : NaN
        pen = (Int(info[1]) in _OSR_INFO2 && isfinite(i2)) ? i2 : 0.1
        return want_grad ? (1e8, [info[1], i2, 0.0, pen], fill(NaN, length(x))) : (1e8, [info[1], i2, 0.0, pen])
    end
    p = dr["params"]
    df = fill(NaN, length(x))
    loss = if pr.analytic
        # osr/objective.m with options_.analytic_derivation: the loss and its gradient from get_perturbation_params_derivs and
        # pruned_SS.pruned_state_space_system (src/analytic_derivation.jl), in every evaluation
        l_, df = _osr_analytic(pr, dr, p)
        l_
    elseif !pr.use_planner
        inv = zeros(Int, m.n_endo); inv[Int.(dr["order_var"])] .= 1:m.n_endo
        vx = variance_of_endogenous_variables(m, dr, inv[pr.i_var]; qz_criterium=pr.qz)
        # weights(:)'*vx(:) with sparse weights: 0 * Inf does not occur, and Octave accumulates the products of the nonzeros
        # sequentially in column-major order (Julia's sum reassociates from 16 terms on)
        nz = pr.W .!= 0
        _ssum(pr.W[nz] .* vx[nz])
    else
        -evaluate_planner_objective(m, dr; order=pr.order, ramsey=false, discretionary=false, params=p,
                                    replicate_dynare_bugs=pr.replicate_dynare_bugs).unconditional
    end
    isinf(loss) && return want_grad ? (1e8, [174.0, 0.0, 0.0, 0.1], df) : (1e8, [174.0, 0.0, 0.0, 0.1])
    isnan(loss) && return want_grad ? (1e8, [175.0, 0.0, 0.0, 0.1], df) : (1e8, [175.0, 0.0, 0.0, 0.1])
    want_grad ? (loss, [0.0], df) : (loss, [0.0])
end

"""
M_.osr.param_bounds as the last osr_params_bounds block run so far leaves it (the driver assigns it anew at every block, with one row per name of
the osr_params statement in force there), or `nothing`.
"""
function _osr_bounds(m::Model, names)
    at = String[]; B = nothing
    for st in _statements(m, "osr_params", "osr_params_bounds")
        if st["statementName"] == "osr_params"
            at = String.(st["symbol_list"])
            continue
        end
        B = hcat(fill(-Inf, length(at)), fill(Inf, length(at)))
        for d in st["bounds"]
            i = findfirst(==(d["parameter"]), at)
            i === nothing ? (@warn "osr_params_bounds names $(d["parameter"]), which is not in osr_params: its bounds are not used, as in Dynare") :
                (B[i, :] = [Float64(_value(m, d["bounds"][1])), Float64(_value(m, d["bounds"][2]))])
        end
    end
    B === nothing && return nothing
    size(B, 1) == length(names) || throw(OSRError("OSR: M_.osr.param_bounds has $(size(B, 1)) rows for $(length(names)) parameters (the osr_params_bounds block stands before the last osr_params statement)"))
    B
end

"M_.osr.param_names: those of the last osr_params statement run so far."
_osr_param_names(m::Model) = (sts = _statements(m, "osr_params"); isempty(sts) ? String[] : String.(sts[end]["symbol_list"]))

"The loss (weighted moments, or minus welfare) at parameter `values` (osr.objective; 1e8 when the model cannot be solved there)."
function osr_objective(m::Model, values, param_names=nothing; order=nothing, replicate_dynare_bugs=false)
    names = param_names === nothing ? _osr_param_names(m) : String.(param_names)
    order = order === nothing ? Int(get(stoch_options(m), "order", 2)) : Int(order)
    OSRProblem(m, names, order; replicate_dynare_bugs=replicate_dynare_bugs)(Vector{Float64}(values))[1]
end

_osr_typicalx(v, n) = v === nothing ? nothing : (t = Float64.(vec(v isa Real ? [v] : v)); length(t) == n ? t : length(t) == 1 ? fill(t[1], n) :
    throw(OSRError("OSR: the optim option TypicalX must have one value per parameter ($n)")))
const _OSR_OPTIM_KEYS = Dict(1 => ["MaxIter", "MaxFunEvals", "TolFun", "TolX", "Display", "FiniteDifferenceType", "Algorithm", "FinDiffType", "FinDiffRelStep", "TypicalX", "GradObj", "UseParallel", "verbosity", "SaveFiles"],
                             3 => ["MaxIter", "MaxFunEvals", "TolFun", "TolX", "Display", "FinDiffType", "AutoScaling", "TypicalX", "FunValCheck"],
                             4 => ["MaxIter", "TolFun", "InitialInverseHessian", "NumgradAlgorithm", "NumgradEpsilon", "verbosity", "SaveFiles"],
                             7 => ["MaxIter", "MaxFunEvals", "TolFun", "TolX", "Display"],
                             8 => ["MaxIter", "TolFun", "TolX", "MaxFunEvals", "MaxFunEvalFactor", "InitialSimplexSize", "verbosity"],
                             9 => ["MaxIter", "TolFun", "TolX", "MaxFunEvals", "verbosity", "SaveFiles"],
                             2 => ["neps", "rt", "MaxIter", "TolFun", "verbosity", "initial_temperature", "ns", "nt", "step_length_c", "initial_step_length"],
                             101 => ["TolX", "TolFun", "MaxIter", "verbosity", "SpaceDilation", "LBGradientStep"])

"""
    osr(m; param_names=nothing, opt_algo=nothing, order=nothing, bounds=nothing, optim_opt=nothing, maxit=nothing, tolf=nothing,
        rng=nothing, replicate_dynare_bugs=false, apply=true) -> OSRResult

`osr` (Dynare 7.2's osr.run / osr.objective): the values of `osr_params` that minimise the weighted (co)variances of `optim_weights`
(order 1), or, when the .mod file has a `planner_objective` before `osr`, maximise the unconditional welfare
(`evaluate_planner_objective`; orders 1 and 2). Options default to the file's `osr_params`, `osr_params_bounds`, `optim_weights`
and `osr` statement.

Optimisers (`opt_algo`): 3 (Octave's fminunc, ported: src/fminunc_octave.jl), 4 (default, csminwel), 7 (fminsearch), 8 (Dynare's simplex),
9 (CMA-ES, random), 1 (fmincon: the optim package's active-set backend, ported: src/fmincon_octave.jl; with `analytic_derivation` its
lm_feasible backend, `fmincon_lm_feasible`). Dynare's 2 (simulated annealing) raises, as
do 5, 6, 10, 11 (refused by Dynare itself) and
`analytic_derivation`. `optim_opt` is a Dict (or the .mod file's string) of Dynare's optim options. Parameters are set to the
optimum in `m` unless `apply=false` (as Dynare does).
"""
function osr(m::Model; param_names=nothing, opt_algo=nothing, order=nothing, bounds=nothing, optim_opt=nothing, maxit=nothing, tolf=nothing,
             rng=nothing, replicate_dynare_bugs::Bool=false, apply::Bool=true, options=nothing, exo_simul_empty::Bool=false)
    opts = options === nothing ? Dict{String,Any}(string(k) => v for (k, v) in get(m.options, "osr", Dict{String,Any}())) : Dict{String,Any}(options)
    so = stoch_options(m)
    names = param_names === nothing ? _osr_param_names(m) : String.(param_names)
    opt_algo === nothing && (opt_algo = get(opts, "osr.opt_algo", 4))
    order === nothing && (order = Int(get(opts, "order", get(so, "order", 2))))        # default_option_values.m: options_.order = 2
    analytic = get(opts, "analytic_derivation", false) in (true, 1, 1.0)
    analytic && _ad_line_mode(m) != 0 && throw(OSRError("options_.analytic_derivation_mode = $(_ad_line_mode(m)) is set by a MATLAB line: osr(analytic_derivation) is only available with mode 0"))
    prob = OSRProblem(m, names, Int(order); replicate_dynare_bugs=replicate_dynare_bugs, analytic=analytic)
    prob.use_planner && _check_det_shocks_exo_simul(m, nothing, exo_simul_empty, replicate_dynare_bugs)     # osr.objective -> evaluate_planner_objective
    unknown = [k for k in keys(opts) if !(k in ("order", "osr.opt_algo", "optim_opt", "osr.maxit", "osr.tolf", "analytic_derivation") || k in COSMETIC || startswith(k, "osr."))]
    isempty(unknown) || throw(ModelError("osr does not act on these options: $(join(sort(unknown), ", "))"))
    bnds = bounds === nothing ? _osr_bounds(m, names) : Matrix{Float64}(bounds)
    oo = Dict{String,Any}()
    if optim_opt isa AbstractDict
        merge!(oo, Dict{String,Any}(string(k) => v for (k, v) in optim_opt))
    else
        s = optim_opt === nothing ? get(opts, "optim_opt", get(so, "optim_opt", "")) : optim_opt
        isempty(strip(string(s))) || merge!(oo, _parse_optim_opt(s))
    end
    maxit === nothing && haskey(opts, "osr.maxit") && (maxit = opts["osr.maxit"])
    tolf === nothing && haskey(opts, "osr.tolf") && (tolf = opts["osr.tolf"])
    if maxit !== nothing || tolf !== nothing
        @warn "OSR: The use of maxit and tolf is now deprecated. Please use the optim-option instead."
        opt_algo == 4 || throw(OSRError("OSR: The maxit and tolf options are not supported when not using the default opt_algo=4. Use the optim-option instead."))
        maxit === nothing || (oo["MaxIter"] = Float64(maxit))
        tolf === nothing || (oo["TolFun"] = Float64(tolf))
    end
    x0 = prob.params0[prob.i_params]
    loss0, info0 = prob(x0)
    # osr.run (l.136): `if info~=0 print_info(info, options_.noprint, options_) else fprintf('OSR: Initial value of the objective function: %g') end`.
    # `info` is a vector ([code, info(2), 0, info(4)] after osr.objective's `info(4) = ...`), and `if` on a vector is true only when every element is
    # non-zero, so Octave 8.4 never reaches print_info for a failed solve: the run goes on from the penalty 1e8 (it prints "OSR: Initial value of the
    # objective function: 1e+08", optimises the penalised objective, and the final stoch_simul stops with the message). `osr-initial-check-vector-info`:
    # corrected by default (print_info stops the run, unless noprint), reproduced under replicate_dynare_bugs.
    noprint = get(opts, "noprint", false) in (true, 1, 1.0)
    if info0[1] != 0
        if dynare_bug("osr-initial-check-vector-info", replicate_dynare_bugs)
            noprint || println("\nOSR: Initial value of the objective function: ", Printf.@sprintf("%g", loss0), " \n")
        else
            try
                print_info(Float64[info0[1], info0[2]]; noprint=noprint)
            catch err
                err isa DynareInfoError ? throw(OSRError("OSR: " * err.msg)) : rethrow()
            end
        end
    end
    isinf(loss0) && throw(OSRError("OSR: Initial likelihood is infinite"))
    opt_algo in (5, 6, 10, 11) && throw(OSRError("OSR: OSR does not support opt_algo=$opt_algo."))
    if bnds !== nothing && !(opt_algo in (1, 2, 5, 9))
        throw(OSRError("OSR: OSR with bounds on parameters requires a constrained optimizer, i.e. opt_algo= 1,2 or 9."))
    end
    opt_algo in (1, 2, 3, 4, 7, 8, 9, 101) ||
        throw(ModelError("osr with opt_algo=$opt_algo is not implemented (JDyn has 1 fmincon, 2 simulated annealing, 3 fminunc, 4 csminwel, 7 fminsearch, 8 simplex, 9 CMA-ES and 101 solvopt)"))
    for k in keys(oo)
        k in _OSR_OPTIM_KEYS[Int(opt_algo)] || lowercase(k) == "useparallel" || throw(ModelError("osr optim option $k is not supported with opt_algo=$opt_algo (supported: $(join(_OSR_OPTIM_KEYS[Int(opt_algo)], ", ")))"))
    end
    oo = merge(line_optim(m, opt_algo), oo)        # options_ fields set by MATLAB lines, below the optim options
    xh = x0; fval = loss0; iters = 0; nfev = 0; exitflag = 0; msg = ""
    if !(opt_algo == 1)
        try
            refuse_useparallel(oo, "osr opt_algo=$opt_algo")
        catch err
            err isa FminconError ? throw(OSRError("OSR: " * err.msg)) : rethrow()
        end
    end
    if opt_algo == 3
        # Octave's fminunc (src/fminunc_octave.jl) with Dynare's options MaxFunEvals 100000, TolFun 1e-8, TolX 1e-6
        fcn = th -> prob(th)[1]
        xh, fval, exitflag, out = fminunc_octave(fcn, x0; maxiter=get(oo, "MaxIter", 400), maxfev=get(oo, "MaxFunEvals", 100000),
            tolx=Float64(get(oo, "TolX", 1e-6)), tolf=Float64(get(oo, "TolFun", 1e-8)),
            central=lowercase(string(get(oo, "FinDiffType", "forward"))) == "central",
            autoscale=lowercase(string(get(oo, "AutoScaling", "off"))) == "on", typicalx=_osr_typicalx(get(oo, "TypicalX", nothing), length(x0)),
            # analytic_derivation: optimset(optim_options, 'GradObj', 'on') with analytic_gradient_wrapper; osr.objective's fourth output is the gradient
            gradfcn=analytic ? (th -> (r = _osr_eval(prob, th; want_grad=true); (r[1], r[3]))) : nothing)
        iters, nfev = out[1], out[3]
        msg = "fminunc"
    elseif opt_algo == 1 && analytic
        # dynare_minimize_objective.m case 1 under Octave with analytic_derivation: optimset('GradObj','on','TolX',1e-7) replaces
        # Dynare's fmincon options (and Algorithm active-set), so the optim package's default backend lm_feasible runs with the
        # gradient of analytic_gradient_wrapper (osr.objective's fourth output) and fmincon's TolFun 1e-6, lm_feasible's MaxIter 20.
        # FiniteDifferenceType (MATLAB's name, unknown to optim's fmincon), TolX and MaxFunEvals are not used by lm_feasible
        for k in keys(oo)
            k in ("MaxIter", "TolFun", "TolX", "Display", "FiniteDifferenceType", "MaxFunEvals", "UseParallel") ||
                throw(OSRError("OSR: opt_algo=1 with analytic_derivation: optim option $k is not supported by JDyn's fmincon (lm_feasible) port"))
        end
        optim_useparallel(oo) && warn_once(m, "optim UseParallel=true: the gradient is analytic (analytic_derivation), there are no finite-difference points to evaluate in parallel; nothing is run in parallel")
        fcn = th -> prob(th)[1]
        gfcn = th -> _osr_eval(prob, th; want_grad=true)[3]
        lb = bnds === nothing ? fill(-Inf, length(x0)) : bnds[:, 1]
        ub = bnds === nothing ? fill(Inf, length(x0)) : bnds[:, 2]
        xh, fval, cvg, iters, nfev = fmincon_lm_feasible(fcn, gfcn, x0, lb, ub; ftol=Float64(get(oo, "TolFun", 1e-6)),
                                                         maxiter=get(oo, "MaxIter", nothing))
        exitflag = cvg
        msg = "fmincon (lm_feasible): cvg $cvg"
    elseif opt_algo == 1
        # dynare_minimize_objective.m case 1 under Octave: the optim package's fmincon with optimset('display','iter','MaxFunEvals',100000,
        # 'TolFun',1e-8,'TolX',1e-6,'Algorithm','active-set') = the octave_sqp backend (Octave's sqp / __qp__: src/fmincon_octave.jl), then the
        # user's optim options. FiniteDifferenceType is MATLAB's name: optim's fmincon does not know it (optimset warns and it has no effect)
        fm_opts = Dict{String,Any}("Display" => "iter", "MaxFunEvals" => 100000, "TolFun" => 1e-8, "TolX" => 1e-6, "Algorithm" => "active-set")
        for (k, v) in oo
            if k == "FiniteDifferenceType"
                @warn "optimset: unrecognized option: FiniteDifferenceType (Octave's fmincon does not know MATLAB's name; Dynare passes it on and it has no effect)"
            else
                fm_opts[k] = v
            end
        end
        fcn = th -> prob(th)[1]
        lb = bnds === nothing ? fill(-Inf, length(x0)) : bnds[:, 1]
        ub = bnds === nothing ? fill(Inf, length(x0)) : bnds[:, 2]
        fm_algo = lowercase(string(fm_opts["Algorithm"]))
        fm_algo == "active-set" || throw(OSRError("OSR: opt_algo=1 with Algorithm '$(fm_opts["Algorithm"])': only 'active-set' (octave_sqp) is supported"))
        gather = nothing
        if optim_useparallel(fm_opts)
            why = model_parallel_objections(m)
            prob.use_planner && push!(why, "osr with a planner objective (evaluate_planner_objective)")
            gather = _fmincon_gather(m, why, k -> k == 1 ? fcn : (pr2 = deepcopy(prob); th -> pr2(th)[1]), Vector{Float64}(x0))
        end
        xh, fval, cvg, outp = try
            fmincon_octave(fcn, x0, lb, ub; options=fm_opts, gather=gather)
        catch err
            err isa FminconError ? throw(OSRError("OSR: " * err.msg)) : rethrow()
        end
        iters = outp.niter; nfev = outp.nobjf
        exitflag = cvg
        msg = "fmincon (octave_sqp): cvg $cvg"
    elseif opt_algo == 4
        fcn = th -> (r = prob(th); (r[1], Int(r[2][1]), length(r[2]) > 3 ? r[2][4] : 0.0, true))     # osr.objective's exit_flag is always 1
        # analytic_derivation: csminwel1 with analytic_grad = 1; osr.objective's fourth output df is the gradient, its exit_flag is
        # always 1 (a failed solve is not a bad gradient)
        gfcn = analytic ? (th -> (r = _osr_eval(prob, th; want_grad=true); _OSR_TRACE[] === nothing || _OSR_TRACE[](copy(th), r[1], r[2]);
                                  (r[1], Int(r[2][1]), length(r[2]) > 3 ? r[2][4] : 0.0, r[3], false))) : nothing
        H0 = get(oo, "InitialInverseHessian", nothing)
        fh, xh_, _, _, iters, nfev, exitflag, msg = csminwel(fcn, x0; H0=H0 === nothing ? nothing : Matrix{Float64}(H0),
            crit=Float64(get(oo, "TolFun", 1e-7)), nit=Int(get(oo, "MaxIter", 1000)), method=Int(get(oo, "NumgradAlgorithm", 2)),
            epsilon=Float64(get(oo, "NumgradEpsilon", 1e-6)), rng=rng === nothing ? dynare_rng(m) : rng, gradfcn=gfcn,
            replicate_dynare_bugs=replicate_dynare_bugs)
        xh_ === nothing && throw(OSRError("OSR: csminwel: bad initial parameter"))
        xh, fval = xh_, fh
    elseif opt_algo == 7
        fcn = th -> prob(th)[1]
        # Dynare under Octave: Octave's fminsearch (src/fminsearch_octave.jl)
        xh, fval, exitflag, finfo = fminsearch_octave(fcn, x0; max_iter=Int(get(oo, "MaxIter", 6000)),
            max_fun_evals=Int(get(oo, "MaxFunEvals", 1_000_000)), tol_x=Float64(get(oo, "TolX", 1e-6)), tol_f=Float64(get(oo, "TolFun", 1e-8)))
        iters, nfev = finfo.iterations, finfo.funcCount
        exitflag = exitflag == 1 ? 0 : exitflag
        msg = "fminsearch"
    elseif opt_algo == 2
        # dynare_minimize_objective.m case 2: simulated annealing (src/sa_dynare.jl) with the bounds made finite by options_.huge_number
        huge = 1e7
        sa = Dict{String,Any}(k => get(oo, k, v) for (k, v) in SAOPT_DYNARE_DEFAULTS)
        sa["initial_step_length"] = fill(Float64(sa["initial_step_length"]), length(x0))
        sa["step_length_c"] = fill(Float64(sa["step_length_c"]), length(x0))
        fcn = th -> prob(th)[1]
        lbf = bnds === nothing ? fill(-huge, length(x0)) : [isinf(v) ? -huge : v for v in bnds[:, 1]]
        ubf = bnds === nothing ? fill(huge, length(x0)) : [isinf(v) ? huge : v for v in bnds[:, 2]]
        xh, fval, exitflag_, n_acc, n_tot, n_oob, _, _, msg = simulated_annealing(fcn, x0, sa, lbf, ubf; rng=rng === nothing ? dynare_rng(m) : rng)
        iters = nfev = n_tot
        exitflag = exitflag_
    elseif opt_algo == 101
        # dynare_minimize_objective.m case 101: solvopt (src/solvopt_dynare.jl) with difference-approximated gradients
        fcn = th -> prob(th)[1]
        length(x0) == 1 && throw(OSRError("OSR: solvopt needs a vector of dimension > 1 (Argument X has to be a row or column vector of dimension > 1)"))
        xh, fval, exitflag_, nf_, ng_, it_, msg = solvopt(fcn, x0; minimizer_indicator=-1.0, TolX=get(oo, "TolX", 1e-6), TolFun=get(oo, "TolFun", 1e-6),
            MaxIter=get(oo, "MaxIter", 15000), SpaceDilation=get(oo, "SpaceDilation", 2.5), LBGradientStep=get(oo, "LBGradientStep", 1e-11),
            verbosity=-1, gradfcn=nothing)
        iters = it_; nfev = nf_ + ng_
        exitflag = exitflag_ > 0 ? 1 : exitflag_
    elseif opt_algo == 8
        fcn = th -> (prob(th)[1], true)                    # osr.objective returns exit_flag = 1 whatever happens
        mf = get(oo, "MaxFunEvals", nothing)
        xh, fval, exitflag, iters, nfev, msg = simplex_optimization(fcn, x0; maxiter=Int(get(oo, "MaxIter", 10000)), tolx=Float64(get(oo, "TolX", 1e-4)),
            tolf=Float64(get(oo, "TolFun", 1e-4)), maxfcall=mf === nothing ? nothing : Int(mf), maxfcallfactor=Float64(get(oo, "MaxFunEvalFactor", 500)),
            delta_factor=Float64(get(oo, "InitialSimplexSize", 0.05)))
    else
        fcn = th -> prob(th)[1]
        lb = bnds === nothing ? fill(-Inf, length(x0)) : bnds[:, 1]
        ub = bnds === nothing ? fill(Inf, length(x0)) : bnds[:, 2]
        mf = get(oo, "MaxFunEvals", nothing)
        xh, fval, iters, nfev, msg, ok = cmaes(fcn, x0, lb, ub; rng=rng === nothing ? dynare_rng(m) : rng, maxiter=get(oo, "MaxIter", nothing),
                                                tolfun=Float64(get(oo, "TolFun", 1e-7)), tolx=Float64(get(oo, "TolX", 1e-7)), maxfunevals=mf)
        # dynare_minimize_objective case 9: 1 for tolfun/tolx, 2 for warnconditioncov, else 0
        exitflag = occursin("tolfun", msg) || occursin("tolx", msg) ? 1 : occursin("warnconditioncov", msg) ? 2 : 0
    end
    xh = Vector{Float64}(xh)
    apply && (m.params[prob.i_params] = xh)
    pfinal = copy(prob.params0); pfinal[prob.i_params] = xh
    dr, info = _resol_dr(m, pfinal, prob.order)
    optim = Pair{String,Float64}[names[i] => xh[i] for i in eachindex(names)]
    OSRResult(optim, Float64(fval), xh, loss0, Int(exitflag), String(msg), Int(iters), Int(nfev), dr, info[1] == 0 ? 0 : 1)
end
