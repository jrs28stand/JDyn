# Steady-state computation (port of pydyn/steady.py).

struct SteadyStateError <: Exception
    msg::String
    code::Int                    # Dynare's info(1) where it is a particular one (24: the steady-state file made a parameter NaN; 20 or 22: the search failed), else 0
    penalty::Float64             # evaluate_steady_state.m's info(2) for code 20: resid'*resid of the static equations at the point the solver returned (NaN: not available)
end
SteadyStateError(msg::AbstractString) = SteadyStateError(String(msg), 0, NaN)
SteadyStateError(msg::AbstractString, code::Integer) = SteadyStateError(String(msg), Int(code), NaN)
Base.showerror(io::IO, e::SteadyStateError) = print(io, "SteadyStateError: ", e.msg)

"A MATLAB `error(...)` of Dynare's steady-state and solver routines (an invalid `solve_algo`, PATH not installed, ...): it stops the run; unlike a SteadyStateError it is no failed solve that a likelihood or a homotopy step may absorb."
struct DynareSolveError <: Exception
    msg::String
end
Base.showerror(io::IO, e::DynareSolveError) = print(io, "error: ", e.msg)

"""
A failure of evaluate_steady_state.m that returns (ys, params, info): remembers what it returns next to the error, for the callers that go on with
these values (`steady(noprint)`, evaluate_steady_state called from MATLAB code).
"""
_ss_fail(m, err::SteadyStateError, ys, params) = (m.cache[:steady_failed] = (err, Vector{Float64}(ys), Vector{Float64}(params)); err)

# evaluate_steady_state.m, `if check`: info = [20, resid'*resid] with the residuals of the static model at the point dynare_solve returned
# (info(1) = 22 if that is NaN); the message is get_error_message's (src/dynare_errors.jl)
function _steady_search_failed(m, ys, x, params, what::AbstractString="")
    pen = try
        r = static_resid(m, Vector{Float64}(ys), x, params)
        sum(abs2, r)
    catch
        NaN
    end
    code = isnan(pen) ? 22 : 20
    msg = dynare_error_message([Float64(code), pen]; linear=false)
    ya = try; fill_auxiliary(m, ys, x, params); catch; ys; end
    _ss_fail(m, SteadyStateError(msg, code, pen), ya, params)
end

"Dynare's default tolerance on the steady-state residuals (options_.solve_tolf = eps^(1/3))."
const DYNARE_TOLF = eps(Float64)^(1 / 3)

_initval_vector(m::Model) = Float64[get(m.initval, v, 0.0) for v in m.endo_names]

"""
Evaluate the `steady_state_model` block: interpreted, or compiled (the preprocessor's Julia `steady_state!`) after many calls
(`_ssm_switch!`) when it only uses model symbols and Julia-known functions. May update parameters
(returns copies). As in Dynare, variables the block does not set keep their initval (default 0).
"""
function _from_steady_state_model(m::Model, params::Vector{Float64}, x::Vector{Float64})
    p0 = params
    params = copy(params)
    y = _initval_vector(m)
    if m.ssm_compiled_ok && m.fns.steady_state !== nothing && !_ssm_multi_output(m) && _ssm_switch!(m, p0, x)
        try
            Base.invokelatest(m.fns.steady_state, y, copy(x), params)
            return y, params
        catch e
            if e isa UndefVarError || e isa MethodError || e isa TypeError
                # a name the bare steady-state module does not have (a MATLAB helper with several outputs, a function
                # JDyn does not know, exit(...)): interpreted, where it is resolved or refused
                m.ssm_compiled_ok = false
                y = _initval_vector(m); params = copy(p0)
            elseif e isa DomainError || e isa Unsupported || e isa MatlabError
                y = _initval_vector(m); params = copy(p0)      # complex value or unsupported case: let the interpreter decide
            else
                rethrow()
            end
        end
    end
    _from_steady_state_model_interpreted(m, params, x, y)
end

const SSM_CALLS = Ref(2_000)
"""
The block is interpreted (10 to 100 microseconds; compiling its function takes 50 ms) until it has run `SSM_CALLS[]` times, in an estimation say. Then the compiled function takes over, if it gives the interpreter's numbers bit for bit at this point.
"""
function _ssm_switch!(m::Model, params, x)
    n = get(m.cache, :ssm_calls, 0)::Int
    n < 0 && return n == -1
    n < SSM_CALLS[] && (m.cache[:ssm_calls] = n + 1; return false)
    same = _ssm_same(m, params, x)
    m.cache[:ssm_calls] = same ? -1 : -2
    same
end
"Whether the compiled steady_state_model gives the interpreter's numbers at `params` (so it calls nothing but functions JDyn knows)."
function _ssm_same(m::Model, params, x)
    m.ssm_compiled_ok && m.fns.steady_state !== nothing && !_ssm_multi_output(m) || return false
    try
        y, p = _initval_vector(m), copy(params)
        Base.invokelatest(m.fns.steady_state, y, copy(x), p)
        yi, pi_ = _from_steady_state_model_interpreted(m, copy(params), x, _initval_vector(m))
        isequal(y, yi) && isequal(p, pi_)
    catch e
        e isa InterruptException && rethrow()
        false
    end
end
_ssm_multi_output(m::Model) = get!(m.cache, :ssm_multi) do
    any(lhs -> !(lhs isa String), first.(m.steady_state_model))
end

function _ssm_interp(m::Model, params)
    host = Host(m; params=params)
    host.readonly = true                    # helpers may read "global M_", not write it
    I = Interp(m.mod_dir, host)
    I.jlfuncs = m.functions
    I
end

function _from_steady_state_model_interpreted(m::Model, params, x, y)
    I = _ssm_interp(m, params)
    sc = Scope(; funcs=Dict{String,Any}())
    sc.global_names = Set(HOST_GLOBALS)
    for (i, v) in enumerate(m.param_names); sc.vars[v] = params[i]; end
    for (i, v) in enumerate(m.exo_names); sc.vars[v] = x[i]; end
    for (i, v) in enumerate(m.endo_names); sc.vars[v] = y[i]; end
    function store(lhs, val)
        val = val isa Real ? Float64(val) : scalar(val, "steady_state_model value")
        if haskey(m.ie, lhs)
            y[m.ie[lhs]] = val
        elseif haskey(m.ip, lhs)
            params[m.ip[lhs]] = val
        end
        sc.vars[lhs] = val
    end
    push!(I.scope_stack, sc)
    try
        for (lhs, rhs) in m.steady_state_model
            body, funcs = get!(() -> mparse(rhs), _EVAL_CACHE, rhs)
            (length(body) == 1 && body[1] isa ExprStmt) || throw(SteadyStateError("steady_state_model: cannot parse $(repr(rhs))"))
            if lhs isa String
                store(lhs, ev(I, body[1].e, sc))
            else
                vals = ev_multi(I, body[1].e, sc, length(lhs))
                length(vals) < length(lhs) && throw(SteadyStateError("steady_state_model: $(first(rhs, 60)) does not return $(length(lhs)) values"))
                for (nm, v) in zip(lhs, vals)
                    store(nm, v)
                end
            end
        end
    catch e
        e isa Unsupported && throw(SteadyStateError("steady_state_model: a MATLAB function cannot be interpreted ($(e.msg)); pass a Julia function in Model(...; functions=...)"))
        e isa MatlabError && throw(SteadyStateError("steady_state_model: MATLAB error: $(e.msg)"))
        rethrow()
    finally
        pop!(I.scope_stack)
    end
    y, params
end

"""
Set auxiliary variables from their defining equations, which are linear in the variable itself: two
Gauss-Seidel sweeps of one Newton step per auxiliary variable (as pydyn). The coefficient of an auxiliary
variable in its own equation is constant, so the Jacobian is evaluated once.
"""
function fill_auxiliary(m::Model, ys, x, params)
    aux = get!(m.cache, :aux_endo_index) do
        Int[Int(d["endo_index"]) for d in get_or(m.raw, "aux_vars", []) if get(d, "type", -1) != 6]    # Lagrange multipliers have no defining equation
    end::Vector{Int}
    rowof = get!(m.cache, :aux_rows) do
        if any(d -> get(d, "type", -1) == 6, get_or(m.raw, "aux_vars", []))
            _aux_rows(m, aux)
        else
            # the equation defining an auxiliary variable is the one whose left-hand side is its name (nested expectation(): the
            # equations are not in the order of the variables)
            eqs = get_or(m.raw, "model", [])
            Int[let e = findfirst(q -> q isa AbstractDict && get(q, "lhs", nothing) == m.endo_names[i], eqs); e === nothing ? i : e end for i in aux]
        end
    end::Vector{Int}
    ys = copy(ys)
    isempty(aux) && return ys
    x = Vector{Float64}(x); params = Vector{Float64}(params)
    for i in aux
        isfinite(ys[i]) || (ys[i] = 0.0)
    end
    # var(log): the auxiliary variable is log of its original variable (the equation is not linear in it)
    logaux = Int[]
    for d in get_or(m.raw, "aux_vars", [])
        (get(d, "type", -1) == 7 && haskey(d, "orig_index")) || continue
        i, o = Int(d["endo_index"]), Int(d["orig_index"])
        if isfinite(ys[o]) && ys[o] > 0
            ys[i] = log(ys[o]); push!(logaux, i)
        end
    end
    keep = [k for k in eachindex(aux) if !(aux[k] in logaux)]
    aux, rowof = aux[keep], rowof[keep]
    isempty(aux) && return ys
    J = static_jac(m, ys, x, params)
    diagc = Float64[J[rowof[k], aux[k]] for k in eachindex(aux)]
    exact = all(isfinite, diagc) && all(!iszero, diagc)
    # The preprocessor orders the auxiliary equations by dependency (writeAuxVarInitval); a chain of auxiliaries listed against its
    # direction (nested expectation(): AUX_EXPECT_LEAD_1 <- AUX_ENDO_LEAD <- AUX_EXPECT_LEAD_3 <- lags) needs more than two sweeps.
    for sweep in 1:max(2, length(aux) + 1)
        ch = 0.0
        for (k, i) in enumerate(aux)
            isfinite(ys[i]) || (ys[i] = 0.0)
            r = static_resid(m, ys, x, params)[rowof[k]]
            d = exact ? diagc[k] : static_jac(m, ys, x, params)[rowof[k], i]
            (isfinite(d) && d != 0) || continue          # equation without its own variable (a lead-lag auxiliary of a unit-root / MCE model): keep the start value
            ys[i] -= r / d
            ch = max(ch, abs(r / d))
        end
        sweep >= 2 && ch <= 1e-14 * max(1.0, maximum(abs, ys[aux])) && break
    end
    ys
end

# Debugging hook (fidelity3): `_PF_TRACE[]` is called with one line of text at the points where the traced copy of Dynare's
# perfect-foresight and steady-state files writes its trace (homotopy iterations, terminal steady states, Newton iterations,
# dynare_solve); nothing by default.
const _PF_TRACE = Ref{Any}(nothing)
_pfhex(x::Real) = string(reinterpret(UInt64, Float64(x)); base=16, pad=16)
_pfhex(v::AbstractVector) = join(_pfhex.(v), ",")
_pftrace(f) = (_PF_TRACE[] === nothing || _PF_TRACE[](f()); nothing)

"""
    steady_state_introduced_nan(model, p_in, p_out) -> Bool

`evaluate_steady_state_file.m` (lines 61-70, info 24): the steady-state computation rejects a parameter vector only when it changed
the parameters (`max |p_out - p_in| > 1e-12` over the non-NaN differences, or a changed NaN pattern) and made NaN a parameter that was
not NaN before (`isnan(p_in(~isnan(p_in)) - p_out(~isnan(p_in)))`). Parameters that were NaN from the start and that the model does not
use (Smets-Wouters 2007's `ccs`, `cinvs`) are no error. `dsge_prior_weight` is left out: `dsge_var=Inf` makes it infinite on purpose.
"""
function steady_state_introduced_nan(m::Model, p_in::AbstractVector, p_out::AbstractVector)
    length(p_in) == length(p_out) || return true
    keep = trues(length(p_in))
    haskey(m.ip, "dsge_prior_weight") && (keep[m.ip["dsge_prior_weight"]] = false)
    p, p1 = Float64.(p_in[keep]), Float64.(p_out[keep])
    isempty(p) && return false
    d = abs.(p1 .- p)
    dm = filter(!isnan, d)
    updated = (!isempty(dm) && maximum(dm) > 1e-12) || isnan.(p1) != isnan.(p)
    updated || return false
    any(k -> !isnan(p[k]) && isnan(p[k] - p1[k]), eachindex(p))
end

"""
    steady_state(m; params=m.params, guess=nothing, tol=nothing, check=nothing, exo=nothing) -> (ys, params)

Use a Julia steady-state function, the `steady_state_model` block or a `_steadystate.m` file when the
model has one, otherwise solve the static model numerically from `initval` (or `guess`). The residuals
are then checked against `tol`: by default the `tolf` given to `steady` in the .mod file, else Dynare's
default (about 6e-6). `check=false` (or `steady(nocheck)`) skips the test.
"""
function steady_state(m::Model; params=nothing, guess=nothing, tol=nothing, check=nothing, exo=nothing, algo=nothing, tolx=nothing,
                      maxit=nothing, asis=nothing)
    so = get(m.options, "steady", Dict{String,Any}())
    tol = tol === nothing ? Float64(get(so, "solve_tolf", DYNARE_TOLF)) : tol
    check = check === nothing ? !(get(so, "steadystate.nocheck", false) == true) : check
    honoured = Set(["solve_tolf", "steadystate.nocheck", "homotopy_mode", "homotopy_steps"])
    union!(honoured, ["solve_algo", "solve_tolx", "steady.maxit"])           # every solve_algo is dispatched as dynare_solve.m does
    warn_unused(m, "steady", honoured, "steady_state")
    params = params === nothing ? copy(m.params) : Vector{Float64}(params)
    x = exo === nothing ? exo_steady(m) : Vector{Float64}(exo)
    if !is_ramsey(m) && m.steady_state_fn === nothing && m.steady_state_model !== nothing
        # evaluate_steady_state_file.m / evaluate_steady_state.m for the steady_state_model block, with Octave's complex values where the
        # block's real arithmetic is not finite (both modes)
        let a0 = algo === nothing ? Int(get(so, "solve_algo", solver_option(m, "solve_algo", 4))) : Int(algo)
            haskey(m.cache, :bytecode_steady_algo) && (a0 = Int(m.cache[:bytecode_steady_algo]))
            (a0 < 0 || a0 > 14) && throw(DynareSolveError("STEADY: solve_algo must be between 0 and 14"))
            !uses_bytecode(m) && uses_block(m) && a0 == 5 && throw(DynareSolveError("STEADY: you can't use solve_algo = 5 without bytecode option"))
            a0 == 11 && throw(DynareSolveError("STEADY: you can't use solve_algo = 11 under Octave"))
        end
        return _dynare_ssm_steady(m, params, x, check, tol)
    end
    ys, params = _steady_state(m, params, guess, x; tolf=tol, algo=algo, tolx=tolx, maxit=maxit, asis=asis)
    algo_used = algo === nothing ? Int(get(so, "solve_algo", solver_option(m, "solve_algo", 4))) : Int(algo)
    # evaluate_steady_state.m: a steady state that dynare_solve found is accepted on its own error flag (fsolve's scaled criterion, csolve's
    # sum of |f|), with no second residual check; the check below is for files and the plain Model API
    numeric = !is_ramsey(m) && m.steady_state_fn === nothing && m.steady_state_model === nothing && m.steady_state_file === nothing
    (numeric && (asis === nothing ? _dynare_asis(m) : asis)) && (check = false)
    if check
        r_chk = static_resid(m, ys, x, params)
        if algo_used == 10 && has_complementarity(m)
            # evaluate_steady_state.m: equations of variables sitting on a bound are not checked (fvec(eq_to_ignore) = 0)
            lb, ub, ord = complementarity_conditions(m)
            e = eps(Float64)
            for i in 1:m.n_endo
                (isfinite(lb[i]) || isfinite(ub[i])) && (ys[i] <= lb[i] + e || ys[i] >= ub[i] - e) && (r_chk[ord[i]] = 0.0)
            end
        end
        if numeric || is_ramsey(m)
            res = maximum(abs, r_chk; init=0.0)
            res < tol || throw(SteadyStateError("steady state not found: max |residual| = $(round(res; sigdigits=4))"))
        else
            # evaluate_steady_state_file.m (a steady-state file or function): max(abs(residuals)) ignores NaN; above solve_tolf info 19 with
            # residuals'*residuals, then any NaN info 22
            res = _nanmax_abs(r_chk)
            res > tol && throw(_ss_fail(m, SteadyStateError("steady state not found: max |residual| = $(round(res; sigdigits=4)) (info 19)", 19, _seqdot(r_chk)), ys, params))
            any(isnan, r_chk) && throw(_ss_fail(m, SteadyStateError("the static residuals at the steady state contain NaN (info 22)", 22), ys, params))
        end
        res > 1e-8 && warn_once(m, "steady state accepted with max |residual| = $(round(res; sigdigits=2)) (tolerance $(round(tol; sigdigits=2)), as in Dynare); results are only that accurate")
    end
    ys, params
end

"Octave's max(abs(v)) of a vector: NaN only if every element is NaN (-Inf for an empty vector, as max([]) is empty: no test)."
function _nanmax_abs(v)
    mx = -Inf; seen = false
    for a in v
        b = abs(a)
        isnan(b) && continue
        seen = true
        b > mx && (mx = b)
    end
    seen ? mx : (isempty(v) ? -Inf : NaN)
end
"r'*r of a real vector (ddot: sequential, NaN propagates)."
_seqdot(v) = (s = 0.0; for a in v; s += a * a; end; s)

"""
    _dynare_ssm_steady(m, params, x, check, tol) -> (ys, params)

evaluate_steady_state_file.m and the end of evaluate_steady_state.m for a `steady_state_model` block, as Dynare 7.2 runs them under Octave,
the block's arithmetic included: where the block's real values are not finite (in Octave: complex or NaN) the block and the static residuals
are evaluated with Octave's scalar semantics (src/octave_mode.jl). Returns `(ys, params)` (real; a complex steady state whose squared
imaginary parts sum to less than 1e-7 is replaced by its real part, as Dynare does) or throws a `SteadyStateError` with Dynare's code and
info(2): 24 (NaN parameters written by the block), 23 (complex parameters; info(2) = 0, the imaginary parts of the parameters before the
update), 19 (residuals above solve_tolf; info(2) = their sum of squares), 22 (NaN residuals or steady state), 21 (complex steady state;
info(2) = the sum of the squared imaginary parts).
"""
function _dynare_ssm_steady(m::Model, p_in::Vector{Float64}, x::Vector{Float64}, check::Bool, tol::Real)
    ys = nothing; p1 = nothing; err = nothing
    try
        ys, p1 = _from_steady_state_model(m, copy(p_in), x)
    catch e
        (e isa SteadyStateError || e isa DomainError) || rethrow()
        err = e
    end
    # a parameter that was never set (NaN) and that the block leaves alone changes nothing: with a finite steady state no complex evaluation is needed
    real_ok = ys !== nothing && all(isfinite, ys) && all(k -> isfinite(p1[k]) || (isnan(p1[k]) && isnan(p_in[k])), eachindex(p1))
    cv = real_ok ? nothing : _oc_steady_state(m, p_in, x, _initval_vector(m))
    n = m.n_endo
    if cv === nothing
        err isa SteadyStateError && throw(err)
        err === nothing || throw(SteadyStateError("steady_state_model: $(sprint(showerror, err))"))
        yre, yim, pre, pim = Vector{Float64}(ys), zeros(n), Vector{Float64}(p1), zeros(length(p1))
        if !real_ok && !any(isnan, yre) && !any(isnan, pre)
            bad = [v for (v, y) in zip(m.endo_names, ys) if !isfinite(y)]
            throw(SteadyStateError("steady_state_model gives non-finite values for: $bad"))
        end
    else
        yc, pc = cv
        yre, yim = Float64[_ocre(v) for v in yc], Float64[_ocim(v) for v in yc]
        pre, pim = Float64[_ocre(v) for v in pc], Float64[_ocim(v) for v in pc]
    end
    # evaluate_steady_state_file.m: parameters updated by the block (max(abs(params1 - params)) > 1e-12 or a changed NaN pattern)
    if !isempty(p_in)
        dmax = -Inf
        for k in eachindex(p_in)
            d = pim[k] == 0 ? abs(pre[k] - p_in[k]) : hypot(pre[k] - p_in[k], pim[k])
            isnan(d) || (dmax = max(dmax, d))
        end
        upd = dmax > 1e-12 || isnan.(p_in) != (isnan.(pre) .| isnan.(pim))
    else
        upd = false
    end
    if upd
        steady_state_introduced_nan(m, p_in, pre) && throw(_ss_fail(m, SteadyStateError("steady_state_model: the parameters it computes contain NaN (info 24)", 24), yre, p_in))
        # info(2) = sum(imag(params).^2, 'omitnan') of the parameters before the update, which are real: 0
        any(!=(0), pim) && throw(_ss_fail(m, SteadyStateError("steady_state_model: the parameters it computes are complex (info 23)", 23, 0.0), yre, p_in))
    end
    params = upd ? pre : copy(p_in)
    if check
        rre = rim = nothing
        if cv === nothing
            rre = static_resid(m, yre, x, params); rim = zeros(length(rre))
            if !all(isfinite, rre)                  # in Octave the residual of a log of a negative variable is complex, not NaN
                rc = _oc_static_resid(m, yre, x, params)
                rc === nothing || (rre = Float64[_ocre(v) for v in rc]; rim = Float64[_ocim(v) for v in rc])
            end
        else
            rc = _oc_static_resid(m, any(!=(0), yim) ? complex.(yre, yim) : yre, x, params)
            if rc === nothing
                rre = static_resid(m, yre, x, params); rim = zeros(length(rre))
            else
                rre = Float64[_ocre(v) for v in rc]; rim = Float64[_ocim(v) for v in rc]
            end
        end
        absr = [rim[k] == 0 ? abs(rre[k]) : abs(_OC(rre[k], rim[k])) for k in eachindex(rre)]
        mx = _nanmax_abs(absr)
        if mx > tol
            ss2 = 0.0
            for k in eachindex(rre)                  # residuals'*residuals (zdotc / ddot: sequential)
                ss2 += rre[k] * rre[k] - (-rim[k]) * rim[k]
            end
            throw(_ss_fail(m, SteadyStateError("steady state not found: max |residual| = $(round(mx; sigdigits=4)) (info 19)", 19, ss2), yre, params))
        end
        any(k -> isnan(rre[k]) || isnan(rim[k]), eachindex(rre)) && throw(_ss_fail(m, SteadyStateError("the static residuals at the steady state contain NaN (info 22)", 22), yre, params))
        mx > 1e-8 && all(==(0), rim) &&
            warn_once(m, "steady state accepted with max |residual| = $(round(mx; sigdigits=2)) (tolerance $(round(tol; sigdigits=2)), as in Dynare); results are only that accurate")
    end
    if any(!=(0), yim)
        s2 = 0.0
        for v in yim
            s2 += v * v
        end
        s2 < 1e-7 || throw(_ss_fail(m, SteadyStateError("the steady state is complex (info 21): sum of squared imaginary parts $(round(s2; sigdigits=4))", 21, s2), yre, params))
    end
    any(isnan, yre) && throw(_ss_fail(m, SteadyStateError("the steady state contains NaN (info 22)", 22), yre, params))
    yre, params
end

# dynare() (the driver) marks its model: every numerical steady state is then Dynare's dynare_solve as it is (no polishing of the
# root found at tolf, no fallback search), as evaluate_steady_state.m computes it from the live oo_.steady_state
_dynare_asis(m::Model) = get(m.cache, :dynare_driver, false) === true

function _steady_state(m::Model, params, guess, x; tolf=DYNARE_TOLF, algo=nothing, tolx=nothing, maxit=nothing, asis=nothing)
    # evaluate_steady_state.m, first statements: they run whatever computes the steady state (a steady-state file or the Ramsey routine too)
    let so = get(m.options, "steady", Dict{String,Any}()),
        a0 = algo === nothing ? Int(get(so, "solve_algo", solver_option(m, "solve_algo", 4))) : Int(algo)
        haskey(m.cache, :bytecode_steady_algo) && (a0 = Int(m.cache[:bytecode_steady_algo]))
        (a0 < 0 || a0 > 14) && throw(DynareSolveError("STEADY: solve_algo must be between 0 and 14"))
        !uses_bytecode(m) && uses_block(m) && a0 == 5 && throw(DynareSolveError("STEADY: you can't use solve_algo = 5 without bytecode option"))
        a0 == 11 && throw(DynareSolveError("STEADY: you can't use solve_algo = 11 under Octave"))
    end
    is_ramsey(m) && return ramsey_steady_state(m, params, guess, x; tolf=tolf)     # dyn_ramsey_static.m (src/optimal_policy.jl)
    fn = m.steady_state_fn
    if fn === nothing && m.steady_state_model === nothing && m.steady_state_file !== nothing
        fn = steady_state_file_fn(m)
    end
    p_in = copy(params)
    if fn !== nothing
        out = try
            fn(m, copy(params), x)
        catch e
            e isa Unsupported && throw(SteadyStateError("$(basename(something(m.steady_state_file, "steady_state_fn"))) cannot be interpreted ($(e.msg)): pass an equivalent function as Model(...; steady_state_fn=...)"))
            rethrow()
        end
        if out isa Tuple
            ys, params = Vector{Float64}(vec(out[1])), Vector{Float64}(vec(out[2]))
        else
            ys = Vector{Float64}(vec(out))
        end
        no = orig_endo_nbr(m)
        if length(ys) == no && no < m.n_endo
            ys = vcat(ys, fill(NaN, m.n_endo - no))
        end
        length(ys) == m.n_endo || throw(SteadyStateError("steady_state_fn returned $(length(ys)) values, expected $no or $(m.n_endo)"))
        steady_state_introduced_nan(m, p_in, params) && throw(_ss_fail(m, SteadyStateError("the steady-state file made a parameter NaN (info 24)", 24), ys, p_in))
        ys = fill_auxiliary(m, ys, x, params)
    elseif m.steady_state_model !== nothing
        ys, params = _from_steady_state_model(m, params, x)
        steady_state_introduced_nan(m, p_in, params) && throw(SteadyStateError("the steady-state computation made a parameter NaN (info 24)", 24))
        if !all(isfinite, ys)
            bad = [v for (v, y) in zip(m.endo_names, ys) if !isfinite(y)]
            throw(SteadyStateError("steady_state_model gives non-finite values for: $bad"))
        end
    else
        # evaluate_steady_state.m (line 69): the auxiliary variables of the guess are set from the others (and the exogenous) before solving,
        # also for a guess handed in (the terminal steady state of a perfect foresight simulation starts from the previous path's)
        y0 = fill_auxiliary(m, guess === nothing ? _initval_vector(m) : Vector{Float64}(guess), x, params)
        all(isfinite, y0) || (asis === nothing ? _dynare_asis(m) : asis) ||            # Dynare's dynare_solve redraws the initial values
            throw(SteadyStateError("initial guess for the steady state is not finite"))
        so = get(m.options, "steady", Dict{String,Any}())
        algo = algo === nothing ? Int(get(so, "solve_algo", solver_option(m, "solve_algo", 4))) : Int(algo)
        tolx = tolx === nothing ? Float64(get(so, "solve_tolx", solver_option(m, "solve_tolx", eps(Float64)^(2 / 3)))) : Float64(tolx)
        maxit = maxit === nothing ? Int(get(so, "steady.maxit", solver_option(m, "steady.maxit", 50))) : Int(maxit)
        haskey(m.cache, :bytecode_steady_algo) && (algo = Int(m.cache[:bytecode_steady_algo]))       # perfect_foresight_solver(steady_solve_algo=...)
        factor = Float64(solver_option(m, "trust_region_initial_step_bound_factor", 1.0))
        asis = asis === nothing ? _dynare_asis(m) : asis
        # evaluate_steady_state.m: under options_.linear one Newton step from the initial values, without block, bytecode or solve_algo
        lin = asis && algo != 10 && !uses_bytecode(m) && !uses_block(m) && _options_linear(m)
        if lin
            ys = _linear_steady(m, y0, x, params)
        elseif uses_bytecode(m)           # evaluate_steady_state.m, `options_.bytecode` branch: Dynare's bytecode MEX file (src/bytecode.jl)
            ys = _bytecode_steady(m, y0, x, params; tolf=tolf, tolx=tolx, maxit=maxit, algo=algo, factor=factor)
        elseif uses_block(m) && !isempty(m.raw) && algo != 10
            ys = _block_steady(m, y0, x, params; tolf=tolf, tolx=tolx, maxit=maxit, algo=algo, factor=factor)    # model(block) without bytecode
        else
            ys = _solve_static(m, y0, x, params; tolf=tolf, tolx=tolx, maxit=maxit, algo=algo, factor=factor, asis=asis)
        end
    end
    ys, params
end

"options_.linear at this moment: `model(linear)` or an assignment of the file."
function _options_linear(m::Model)
    v = solver_option(m, "linear", nothing)
    v === nothing ? _pf_model_is_linear(m) : v == true || (v isa Real && v != 0)
end
"evaluate_steady_state.m for options_.linear."
function _linear_steady(m::Model, y0::Vector{Float64}, x, params)
    f = static_resid(m, y0, x, params)
    all(isfinite, f) || throw(_steady_search_failed(m, f, x, params))
    maximum(abs, f; init=0.0) > 1e-12 || return copy(y0)
    J = Matrix{Float64}(static_jac(m, y0, x, params))
    d = if octave_exact() && osparse_available()
        osparse_mldivide(sparse(J), f)
    else
        F = all(isfinite, J) ? lu(J; check=false) : nothing
        F === nothing ? fill(NaN, length(f)) : issuccess(F) ? F \ f : pinv(J) * f
    end
    ys = y0 - vec(d)
    r = static_resid(m, ys, x, params)
    maximum(abs, r; init=0.0) > 1e-6 && throw(_steady_search_failed(m, ys, x, params))       # NaN > 1e-6 is false: evaluate_steady_state.m then reports the NaN
    any(isnan, ys) && throw(_ss_fail(m, SteadyStateError(dynare_error_message([22.0, NaN]), 22), ys, params))
    ys
end

"The value that a MATLAB line gave to `options_.<path>` (`steady.incomplete_lu.type`), or `default` when none did or it is empty."
function line_value(m::Model, path::AbstractString, default)
    v = _field_at(m.matlab_options, split(path, '.'))
    v === missing || v === nothing || _empty_field(v) ? default : v
end
"The same for a flag."
function line_flag(m::Model, path::AbstractString, default::Bool)
    v = line_value(m, path, default)
    v isa Bool ? v : v isa Real ? v != 0 : v isa AbstractArray ? all(x -> x isa Real && x != 0, v) : default
end

const GSTEP1 = 1e-2              # options_.gstep(1): floor of the step of the forward-difference Jacobians
"The fields of options_ that dynare_solve.m reads and none of its callers sets: a MATLAB line does."
struct SolveFlags
    randomize::Bool                       # solve_randomize_initial_guess: new guesses where the model cannot be evaluated
    jacobian::Bool                        # jacobian_flag: the model's own Jacobian, else forward differences
    gstep::Float64                        # gstep(1): the smallest |x| of the forward differences' steps
end
const DEFAULT_SOLVE_FLAGS = SolveFlags(true, true, GSTEP1)
function solve_flags(m::Model)
    isempty(keys(m.matlab_options)) && return DEFAULT_SOLVE_FLAGS
    g = line_value(m, "gstep", GSTEP1)
    # default_option_mom_values.m sets options_mom_.jacobian_flag = true
    SolveFlags(line_flag(m, "solve_randomize_initial_guess", true), get(m.cache, :jacobian_flag_forced, false) === true || line_flag(m, "jacobian_flag", true),
               Float64(g isa AbstractArray ? first(g) : g))
end
"A solver that has the model's Jacobian only must not run where Dynare would take forward differences."
function refuse_numerical_jacobian(m::Model, where::AbstractString)
    solve_flags(m).jacobian || throw(Unsupported("options_.jacobian_flag = false with $where: Dynare computes this Jacobian by finite differences, which JDyn has not " *
                                                 "ported there (remove the line, or set it to true)", "option"))
    nothing
end

"""
The Jacobian that solve1.m, trust_region.m, newton_solve.m and dynare_solve.m compute when `jacobian_flag` is false: forward differences
with the steps `max(|x|, gstep(1))*eps^(1/3)`.
"""
struct ForwardDifference{F}
    fun::F
    gstep::Float64
end
function (d::ForwardDifference)(x)
    z = Vector{Float64}(x)
    f0 = Vector{Float64}(d.fun(z))
    J = zeros(length(f0), length(z))
    for j in eachindex(z)
        _fd_column!(view(J, :, j), d, z, j, f0, eachindex(f0))
    end
    J
end
function _fd_column!(out, d::ForwardDifference, x::Vector{Float64}, j::Int, f0, rows)
    h = max(abs(x[j]), d.gstep) * eps(Float64)^(1 / 3)
    keep = x[j]
    x[j] = keep + h
    f = try d.fun(x) finally; x[j] = keep; end
    for (i, r) in enumerate(rows)
        out[i] = (f[r] - f0[i]) / h
    end
    out
end
function _eval_block(d::ForwardDifference, x, rows, cols)
    z = Vector{Float64}(x)
    f0 = Vector{Float64}(d.fun(z))[rows]
    J = zeros(length(rows), length(cols))
    for (k, j) in enumerate(cols)
        _fd_column!(view(J, :, k), d, z, j, f0, rows)
    end
    J
end

"options_.steady.incomplete_lu: the settings of newton_solve.m's ilu (default_option_values.m)."
const STEADY_ILU = (type="ilutp", droptol=1e-10, udiag=true)
"options_.simul.incomplete_lu: those of lin_solve.m's."
const SIMUL_ILU = (type="ilutp", droptol=1e-12, udiag=true)
_steady_ilu(m::Model) = _line_ilu(m, "steady.incomplete_lu", STEADY_ILU)
"The settings of Octave's `ilu` as the MATLAB lines left them. Octave's types are nofill, crout and ilutp; JDyn has nofill (Octave's) and ilutp (its own)."
function _line_ilu(m::Model, path::AbstractString, d)
    isempty(keys(m.matlab_options)) && return d
    type = String(string(line_value(m, "$path.type", d.type)))
    type == "crout" && throw(Unsupported("options_.$path.type = 'crout': JDyn has not ported Octave's ilu of this type; use 'ilutp' or 'nofill'", "option"))
    type in ("nofill", "ilutp") || throw(DynareSolveError("ilu: invalid TYPE specified (options_.$path.type = '$type'; Octave's are 'nofill', 'crout' and 'ilutp')"))
    milu = line_value(m, "$path.milu", "off")
    milu isa AbstractString && milu != "off" &&
        throw(Unsupported("options_.$path.milu = '$milu': JDyn has not ported Octave's modified incomplete LU; use 'off'", "option"))
    thresh = line_value(m, "$path.thresh", 1.0)
    thresh isa Real && thresh == 1 || throw(Unsupported("options_.$path.thresh: the pivoting threshold of Octave's ilu has no counterpart in JDyn's ilutp; leave it out", "option"))
    (type=type, droptol=Float64(scalar(line_value(m, "$path.droptol", d.droptol), "options_.$path.droptol")), udiag=line_flag(m, "$path.udiag", d.udiag))
end

"""
Dynare's `dogleg.m`: the Gauss-Newton step `r \\ b` (minimum-norm least squares when `r` is singular, as Octave's
backslash falls back) cut to the trust region of radius `delta`.
"""
function _dogleg(r::AbstractMatrix, b::AbstractVector, d::AbstractVector, delta::Real; sparsejac::Bool=false)
    octave_exact() && return _dogleg_octave(Matrix{Float64}(r), Vector{Float64}(b), Vector{Float64}(d), Float64(delta); sparsejac=sparsejac)
    x = try
        F = lu(r; check=false)
        if r isa SparseMatrixCSC          # the stacked Jacobian of solve_stacked_problem.m: sparse LU (UMFPACK), the dense pseudo-inverse only when it fails
            xs = issuccess(F) ? F \ b : nothing
            xs !== nothing && all(isfinite, xs) ? xs : pinv(Matrix(r)) * b
        else
            issuccess(F) && size(r, 1) == size(r, 2) && rcond_ok(F, r) ? F \ b : pinv(r) * b
        end
    catch
        pinv(r isa SparseMatrixCSC ? Matrix(r) : r) * b
    end
    qnorm = norm(d .* x)
    qnorm <= delta && return x
    s = (r' * b) ./ d
    gnorm = norm(s)
    if gnorm > 0
        s = (s ./ gnorm) ./ d
        temp0 = norm(r * s)
        sgnorm = gnorm / (temp0 * temp0)
        if sgnorm < delta
            bnorm = norm(b)
            temp1 = delta / qnorm
            temp2 = sgnorm / delta
            temp0 = bnorm * bnorm * temp2 / (gnorm * qnorm)
            temp0 = temp0 - temp1 * temp2 * temp2 + sqrt((temp0 - temp1)^2 + (1.0 - temp1 * temp1) * (1.0 - temp2 * temp2))
            alpha = temp1 * (1.0 - temp2 * temp2) / temp0
        else
            alpha = 0.0
        end
    else
        alpha = delta / qnorm
        sgnorm = 0.0
    end
    alpha > 0 ? alpha .* x .+ (1.0 - alpha) * min(sgnorm, delta) .* s : min(sgnorm, delta) .* s
end

# Octave mode: dogleg of trust_region.m in Octave's operations (`r \ b` with Octave's matrix-type dispatch, the vector norm of
# liboctave, reference dgemv for `r'*b` and `r*s`, glibc pow for the scalar `^2`). `sparsejac`: the Jacobian is a sparse matrix in
# Dynare (the static and dynamic model files return sparse Jacobians), so `r \ b` is Octave's sparse backslash (UMFPACK, ...); its
# products r'*b and r*s sum the same terms in the same order as the reference dgemv.
function _dogleg_octave(r::Matrix{Float64}, b::Vector{Float64}, d::Vector{Float64}, delta::Float64; sparsejac::Bool=false)
    x = sparsejac && osparse_available() ? osparse_mldivide(sparse(r), b) : omldivide(r, b)
    qnorm = _onorm(d .* x)
    qnorm <= delta && return x
    s = vec(omtimes(r, b; ta=true)) ./ d
    gnorm = _onorm(s)
    if gnorm > 0
        s = (s ./ gnorm) ./ d
        temp0 = _onorm(vec(omtimes(r, s)))
        sgnorm = gnorm / (temp0 * temp0)
        if sgnorm < delta
            bnorm = _onorm(b)
            temp1 = delta / qnorm
            temp2 = sgnorm / delta
            temp0 = bnorm * bnorm * temp2 / (gnorm * qnorm)
            temp0 = temp0 - temp1 * temp2 * temp2 + sqrt(_gpow(temp0 - temp1, 2.0) + (1.0 - temp1 * temp1) * (1.0 - temp2 * temp2))
            alpha = temp1 * (1.0 - temp2 * temp2) / temp0
        else
            alpha = 0.0
        end
    else
        alpha = delta / qnorm
        sgnorm = 0.0
    end
    alpha > 0 ? alpha .* x .+ ((1.0 - alpha) * min(sgnorm, delta)) .* s : min(sgnorm, delta) .* s
end
rcond_ok(F, r) = (c = try; 1 / cond(r, 1); catch; 0.0; end; c > eps())

"""
A function given to a solver, behind one type for all of them. A solver is compiled again for every type of its arguments, and every closure has
a type of its own: with the closures behind this, one compilation (at install) serves every caller. `R` is what the function returns.
"""
struct _Fn{R} <: Function
    f::Any
end
const _JacMat = Union{Matrix{Float64},SparseMatrixCSC{Float64,Int}}
const _ResFn = _Fn{Vector{Float64}}
const _JacFn = _Fn{_JacMat}
(g::_Fn{Any})(x) = g.f(x)
(g::_ResFn)(x) = convert(Vector{Float64}, g.f(x))::Vector{Float64}
(g::_JacFn)(x) = (J = g.f(x); (J isa _JacMat ? J : J isa SparseMatrixCSC ? SparseMatrixCSC{Float64,Int}(J) : Matrix{Float64}(J))::_JacMat)

"`fun(x)[rows]` and `jac(x)[rows, cols]`; a stacked system evaluates only the periods of the block (src/perfect_foresight.jl)."
_eval_rows(fun, x, rows) = fun(x)[rows]
_eval_block(jac, x, rows, cols) = jac(x)[rows, cols]

"""
Dynare's `trust_region.m` (the default `solve_algo = 4` solver) on the equations `j1` and the unknowns `j2` of
`fun(x)` (residual vector) with Jacobian `jac(x)`. Returns `(x, errorflag)`.
"""
function _dynare_trust_region(fun, jac, x::Vector{Float64}, j1, j2; tolf, tolx, maxiter, factor=1.0, sparsejac::Bool=false)
    radiusfactor = 0.5; actualreductionthreshold = 0.001; relativereductionthreshold = 0.1
    x = copy(x)
    errorflag = true
    iter = 1; info = 0; delta = 0.0; ncsucc = 0; ncslow = 0
    xinit = copy(x)
    fval = _eval_rows(fun, x, j1)
    fjac = _eval_block(jac, x, j1, j2)
    ox = octave_exact()
    nrm(v) = ox ? _onorm(v) : norm(v)
    sq(v) = ox ? _gpow(v, 2.0) : v^2
    colnorms(A) = ox ? [sqrt(_osumsq(view(A, :, j))) for j in axes(A, 2)] : vec(sqrt.(sum(abs2, A; dims=1)))
    fnorm = nrm(fval)
    _pftrace(() -> "TRcall n=$(length(j1)) fn=$(_pfhex(fnorm)) j1=[$(join(j1, ' '))]")
    (all(isfinite, fval) && all(isfinite, fjac)) || return x, true
    fnorm < tolf && return x, false
    fjacnorm_ = ones(length(j2))
    xnorm = 0.0
    while iter <= maxiter && info == 0
        fjacnorm = colnorms(fjac)
        if iter == 1
            fjacnorm_ = copy(fjacnorm)
            fjacnorm_[fjacnorm .< eps(1.0)] .= 1.0
            xnorm = nrm(fjacnorm_ .* x[j2])
            delta = xnorm > 0 ? xnorm * factor : factor
        else
            fjacnorm_ = max.(0.1 .* fjacnorm_, fjacnorm)
            xnorm = nrm(fjacnorm_ .* x[j2])
        end
        p = _dogleg(fjac, fval, fjacnorm_, delta; sparsejac=sparsejac)
        pnorm = nrm(fjacnorm_ .* p)
        xx = copy(x); x0 = copy(x)
        xx[j2] .= x[j2] .- p
        ww = fval .- (ox ? vec(omtimes(Matrix{Float64}(fjac), Vector{Float64}(p))) : fjac * p)
        fval1 = _eval_rows(fun, xx, j1)
        if !all(isfinite, fval1)
            delta *= radiusfactor
            iter += 1
            continue
        end
        fnorm1 = nrm(fval1)
        _pftrace(() -> "TR it=$iter fn1=$(_pfhex(fnorm1)) pn=$(_pfhex(pnorm)) dl=$(_pfhex(delta)) xn=$(_pfhex(xnorm)) p1=$(_pfhex(p[1]))")
        if fnorm1 < tolf
            x = xx; errorflag = false; info = 1
            continue
        end
        actualreduction = fnorm1 < fnorm ? 1.0 - sq(fnorm1 / fnorm) : -1.0
        tt = nrm(ww)
        predictedreduction = tt < fnorm ? 1.0 - sq(tt / fnorm) : 0.0
        ratio = predictedreduction > 0 ? actualreduction / predictedreduction : 0.0
        iter == 1 && (delta = min(delta, pnorm))
        if ratio < relativereductionthreshold
            ncsucc = 0
            delta *= radiusfactor
        else
            ncsucc += 1
            if abs(ratio - 1.0) < relativereductionthreshold
                delta = pnorm / radiusfactor
            elseif ratio >= radiusfactor || ncsucc > 1
                delta = max(delta, pnorm / radiusfactor)
            end
        end
        if ratio > 1e-4
            x = xx; fval = fval1
            xnorm = nrm(fjacnorm_ .* x[j2])
            fnorm = fnorm1
        end
        ncslow += 1
        actualreduction >= actualreductionthreshold && (ncslow = 0)
        iter += 1
        if iter == maxiter
            info = 2; x = copy(xinit)
            continue
        end
        if delta < tolx * xnorm
            info = 3; x = copy(xinit); errorflag = true
            continue
        end
        if tolx > 0 && max(0.1 * delta, pnorm) <= 10 * eps(xnorm) * xnorm
            info = 5; x = copy(xinit); errorflag = true
            continue
        end
        if ncslow == 15
            info = 4; x = copy(xinit); errorflag = true
            continue
        end
        fjac0 = fjac
        fjac = _eval_block(jac, x, j1, j2)
        if !all(isfinite, fjac)
            x = x0; fjac = fjac0
            delta *= radiusfactor
        end
    end
    x, errorflag
end

"""
Dynare's `dynare_solve.m` for the default `solve_algo = 4` with a Jacobian: returns `(x, ok, rows, cols, why)`: the equations and
unknowns of the blocks that were actually solved, and why it failed (`:singular` for an over-determined block). The Jacobian at the initial guess is split with the
Dulmage-Mendelsohn decomposition and the blocks are solved from the last to the first; a non-square block whose
equations already hold at the initial guess is skipped (so the variables that only appear in identically satisfied
equations stay at their initial values); Dynare indexes the columns `j2(j)` with the *row* positions of the block (`dynare-solve-block-columns`:
the block's own columns by default, Dynare's with `bugs`).
"""
function _dynare_solve(fun, jac, x0::Vector{Float64}; tolf, tolx, maxit, rng=Random.default_rng(), jacflag::Bool=true, algo::Int=4, factor::Float64=1.0, bugs::Bool=false,
                       warn=nothing, ilu=STEADY_ILU, fsolve_options=nothing, flags::SolveFlags=DEFAULT_SOLVE_FLAGS)
    fun isa Function && !(fun isa _Fn) &&
        return _dynare_solve(_ResFn(fun), _JacFn(jac), x0; tolf=Float64(tolf), tolx=Float64(tolx), maxit=maxit, rng=rng, jacflag=jacflag, algo=algo, factor=factor, bugs=bugs,
                             warn=warn === nothing ? nothing : _Fn{Any}(warn), ilu=ilu, fsolve_options=fsolve_options, flags=flags)
    if jacflag && !flags.jacobian                  # options_.jacobian_flag = false of the .mod file: forward differences in every solver
        return _dynare_solve(fun, ForwardDifference(fun, flags.gstep), x0; tolf=tolf, tolx=tolx, maxit=maxit, rng=rng, jacflag=false, algo=algo, factor=factor, bugs=bugs,
                             warn=warn, ilu=ilu, fsolve_options=fsolve_options, flags=flags)
    end
    x = copy(x0)
    nn = length(x)
    _pftrace(() -> "DS in algo=$algo maxit=$maxit tolf=$(_pfhex(tolf)) tolx=$(_pfhex(tolx)) x=$(_pfhex(x))")
    fvec = fun(x)
    # dynare_solve.m: an initial guess that solves the system is returned at once, except for the mixed complementarity solvers (10, 11)
    if algo != 11 && all(isfinite, fvec) && maximum(abs, fvec; init=0.0) < tolf
        return x, true, Int[], Int[], :none
    end
    fjac = jacflag ? jac(x) : zeros(0, 0)          # Dynare without analytic Jacobian: only fvec decides whether to randomise
    if flags.randomize && !(all(isfinite, fvec) && all(isfinite, fjac))
        # options_.solve_randomize_initial_guess (true by default): replace the default (zero) initial values by random
        # numbers, first positive (rand*10), then normal (randn*10), then negative, until the model can be evaluated
        idx = _bwd_redraw_indices(x, bugs)               # the one rule (src/backward.jl): corrected by default, Dynare's find(x) under replicate_dynare_bugs
        in0 = length(idx)
        good = false
        for gen in (() -> rand(rng, in0) .* 10, () -> randn(rng, in0) .* 10, () -> -rand(rng, in0) .* 10)
            for _ in 0:in0*10
                x[idx] .= gen()
                fvec = fun(x); fjac = jacflag ? jac(x) : zeros(0, 0)
                good = all(isfinite, fvec) && all(isfinite, fjac)
                good && break
            end
            good && break
        end
        good || return x0, false, Int[], Int[], :failed
    end
    jacflag || (fjac = jac(x))
    _pftrace(() -> "DS start x=$(_pfhex(x))")
    # its text for 14 too
    jacflag || !(algo in (13, 14)) || throw(DynareSolveError("DYNARE_SOLVE: option solve_algo=13 needs computed Jacobian"))
    if algo == 0
        # dynare_solve.m, solve_algo = 0: Octave's fsolve with options4fsolve (src/matlab/fsolve_octave.jl)
        x, errorflag = _dynare_solve_fsolve(fun, jac, x; tolf=tolf, tolx=tolx, maxit=maxit, jacflag=jacflag, fsolve_options=fsolve_options)
        return x, !errorflag, collect(1:nn), collect(1:nn), errorflag ? :failed : :none
    elseif algo == 3
        # csolve.m with the Jacobian function `f` itself (jacobian_flag) or a forward-difference gradient
        x, rc = csolve(fun, x, jacflag ? (z -> (fun(z), jac(z))) : nothing, tolf, maxit; rng=rng)
        return x, rc == 0, collect(1:nn), collect(1:nn), rc == 0 ? :none : :failed
    elseif algo == 6 || algo == 7 || algo == 8
        x, errorflag = _dynare_newton_solve(fun, jac, x; jacflag=jacflag, tolf=tolf, maxit=maxit, algo=algo, ilu=ilu, warn=warn, gstep1=flags.gstep)
        return x, !errorflag, collect(1:nn), collect(1:nn), errorflag ? :failed : :none
    elseif algo == 11
        throw(DynareSolveError("PATH can't be provided with Dynare. You need to install it yourself and add its location to MATLAB/Octave path before running Dynare"))
    elseif algo == 10
        # dynare_solve.m reads options_.lmmcp.lb, which only the steady and stacked-problem callers set: Octave stops with this message
        throw(DynareSolveError("structure has no member 'lb' (dynare_solve.m, solve_algo = 10: options_.lmmcp.lb is not set by this caller)"))
    elseif !(algo in (1, 2, 4, 9, 12, 13, 14))
        throw(DynareSolveError("DYNARE_SOLVE: option solve_algo must be one of [0:4,6:14]"))
    end
    if algo == 1 || algo == 12
        x, errorflag = _dynare_solve1(fun, jac, x, collect(1:nn), collect(1:nn); tolf=tolf, tolx=tolx, maxit=maxit)
        return x, !errorflag, collect(1:nn), collect(1:nn), errorflag ? :failed : :none
    elseif algo == 9
        x, errorflag = _dynare_trust_region(fun, jac, x, collect(1:nn), collect(1:nn); tolf=tolf, tolx=tolx, maxiter=maxit, factor=factor, sparsejac=jacflag)
        return x, !errorflag, collect(1:nn), collect(1:nn), errorflag ? :failed : :none
    elseif algo == 13 || algo == 14
        x, errorflag, _ = _block_trust_region(fun, z -> Matrix{Float64}(jac(z)), x, fvec, Matrix{Float64}(fjac); tolf=tolf, tolx=tolx, maxit=maxit, factor=factor, decompose=algo == 13)
        return x, !errorflag, collect(1:nn), collect(1:nn), errorflag ? :failed : :none
    end
    j1, j2, r, s = dmperm(fjac)
    srows = Int[]; moved = Int[]
    for i in length(r)-1:-1:1
        j = r[i]:r[i+1]-1
        blocklength = r[i+1] - r[i]
        blockcolumns = s[i+1] - s[i]
        if blockcolumns != blocklength
            fval_check = fun(x)
            if (octave_exact() ? _onorm(fval_check[j1[j]]) : norm(fval_check[j1[j]])) < tolf
                continue
            end
        end
        if blockcolumns >= blocklength
            # dynare_solve.m selects the columns j2(j) with the ROW positions j = r(i):r(i+1)-1 of the block, although the columns of block
            # i are j2(s(i):s(i+1)-1); the two agree when every block is square. With a structurally singular Jacobian (a continuum of
            # steady states) Dynare's solver runs on the wrong columns (`dynare-solve-block-columns`): corrected by default.
            cj = (blockcolumns != blocklength && !dynare_bug("dynare-solve-block-columns", bugs)) ? j2[s[i]:s[i+1]-1] : j2[j]
            x, errorflag = algo == 2 ? _dynare_solve1(fun, jac, x, j1[j], cj; tolf=tolf, tolx=tolx, maxit=maxit) :
                           _dynare_trust_region(fun, jac, x, j1[j], cj; tolf=tolf, tolx=tolx, maxiter=maxit, factor=factor, sparsejac=jacflag)
            errorflag && return x, false, srows, moved, :failed
            append!(srows, j1[j]); append!(moved, cj)
        else
            return x, false, srows, moved, :singular     # over-determined block: the Jacobian is singular
        end
    end
    fvec = fun(x)
    if !(maximum(abs, fvec; init=0.0) <= tolf)
        x, errorflag = algo == 2 ? _dynare_solve1(fun, jac, x, collect(1:nn), collect(1:nn); tolf=tolf, tolx=tolx, maxit=maxit) :
                       _dynare_trust_region(fun, jac, x, collect(1:nn), collect(1:nn); tolf=tolf, tolx=tolx, maxiter=maxit, factor=factor, sparsejac=jacflag)
        errorflag && return x, false, srows, moved, :failed
        srows = collect(1:nn); moved = collect(1:nn)
    end
    x, true, srows, moved, :none
end

# options_.replicate_dynare_bugs as the .mod file's options_ lines or dynare(...; replicate_dynare_bugs=true) leave it on the model
_model_replicate_bugs(m::Model) = (v = get(m.matlab_options, "replicate_dynare_bugs", false); v === true || (v isa Real && v != 0))

# options_.fsolve_options (`fsolve_options = ('AutoScaling','on')`: the preprocessor's text ''AutoScaling'',''on''), read by dynare_solve.m for
# solve_algo=0 only and applied last, "so that the user can override Dynare". fsolve_octave refuses what it cannot honour.
function _steady_fsolve_options(m::Model)
    v = nothing
    for name in ("steady", "check")
        v = get(get(m.options, name, Dict{String,Any}()), "fsolve_options", v)
    end
    v === nothing && (v = line_value(m, "fsolve_options", nothing))
    v === nothing && return nothing
    v isa AbstractDict && return v
    parse_fsolve_options(string(v))
end
"The pairs of `fsolve_options` as a Dict with lower-case names; the values are strings, numbers or matrices."
function parse_fsolve_options(text::AbstractString)
    items = _split_top_level(replace(strip(text), "''" => "'"))
    iseven(length(items)) || throw(DynareSolveError("fsolve_options: names and values must come in pairs: $text"))
    out = Dict{String,Any}()
    for i in 1:2:length(items)-1
        k = lowercase(strip(items[i], ['\'', '"', ' ']))
        v = strip(items[i+1])
        if startswith(v, "'") || startswith(v, "\"")
            out[k] = String(strip(v, ['\'', '"']))
        else
            x = tryparse(Float64, v)
            if x === nothing && startswith(v, "[")
                x = [something(tryparse(Float64, t), NaN) for t in split(strip(v, ['[', ']']), r"[;,\s]+"; keepempty=false)]
                any(isnan, x) && throw(DynareSolveError("fsolve_options: '$k' must be a number or a vector of numbers"))
            end
            x === nothing && throw(DynareSolveError("fsolve_options: the value $v of '$k' is not a string, a number or a vector of numbers"))
            out[k] = x
        end
    end
    isempty(out) ? nothing : out
end
"`text` cut at its commas outside quotes and brackets."
function _split_top_level(text::AbstractString)
    out, buf, depth, quoted = String[], IOBuffer(), 0, false
    for c in text
        c == '\'' && (quoted = !quoted)
        if !quoted
            c in "([{" && (depth += 1)
            c in ")]}" && (depth -= 1)
            if c == ',' && depth == 0
                push!(out, String(take!(buf)))
                continue
            end
        end
        print(buf, c)
    end
    rest = String(take!(buf))
    isempty(strip(rest)) || push!(out, rest)
    out
end

function _solve_static(m::Model, y0, x, params; tolf=DYNARE_TOLF, tolx=eps(Float64)^(2 / 3), maxit=50, algo::Int=4, factor::Float64=1.0,
                       asis::Bool=false)
    f(y) = static_resid(m, y, x, params)
    jac(y) = static_jac(m, y, x, params)
    y0 = Vector{Float64}(y0)
    if algo == 10
        # options_.solve_algo = 10: Kanzow and Petra's lmmcp on the static model with the complementarity conditions
        # (evaluate_steady_state.m, static_mcp_problem; the bounds come from static_complementarity_conditions)
        lb, ub, ord = complementarity_conditions(m)
        fun(z, jacflag) = (r = f(z); (r[ord], jacflag ? SparseArrays.sparse(jac(z)[ord, :]) : nothing))
        z, F, flag, _ = lmmcp(fun, y0, lb, ub)
        flag == 1 && all(isfinite, z) ||
            throw(SteadyStateError("steady state not found with solve_algo=10 (lmmcp reports an error: Impossible to find the steady state)"))
        return z
    end
    if !isempty(m.raw) && _pf_model_is_linear(m)
        # evaluate_steady_state.m, model(linear): one Newton step from the starting point whatever solve_algo is, the least-squares one when the
        # static Jacobian is singular (unit roots: the variables they leave free stay where they are)
        r = f(y0)
        all(isfinite, r) || throw(SteadyStateError("STEADY: numerical initial values or parameters incompatible with the equation(s) $(findall(!isfinite, r)). Check whether your model is truly linear."))
        maximum(abs, r; init=0.0) > 1e-12 || return y0
        J = jac(y0)
        all(isfinite, J) || throw(SteadyStateError("STEADY: the static Jacobian of the linear model contains Inf or NaN"))
        Jd = Matrix{Float64}(J)
        ys = y0 - (octave_exact() && osparse_available() ? vec(osparse_mldivide(SparseArrays.sparse(Jd), r)) : _rcond(Jd) > eps() ? Jd \ r : _octave_pinv(Jd) * r)
        maximum(abs, f(ys)) > 1e-6 && throw(_steady_search_failed(m, ys, x, params, "the linear model has no steady state"))
        return ys
    end
    flags = solve_flags(m)
    if algo != 4 || asis || !flags.jacobian || !flags.randomize          # (JDyn's own search would use the model's Jacobian, or move from a point where Dynare stops)
        # Dynare's solvers as they are (dynare_solve.m's dispatch on solve_algo): no polishing, no fallback (an explicit solve_algo is the user's request)
        fs(y) = try; f(y); catch e; e isa DomainError ? fill(NaN, length(y)) : rethrow(); end
        js(y) = try; jac(y); catch e; e isa DomainError ? fill(NaN, length(y), length(y)) : rethrow(); end
        ys, ok, = _dynare_solve(fs, js, y0; tolf=tolf, tolx=tolx, maxit=maxit, rng=dynare_rng(m), algo=algo, factor=factor, bugs=_model_replicate_bugs(m),
                                warn=msg -> warn_once(m, msg), ilu=_steady_ilu(m), flags=flags,
                                fsolve_options=algo == 0 ? _steady_fsolve_options(m) : nothing)
        _pftrace(() -> "DS out err=$(Int(!ok)) x=$(_pfhex(ys))")
        ok || throw(_steady_search_failed(m, ys, x, params, "dynare_solve with solve_algo=$algo"))
        return ys
    end
    # Dynare's solve_algo = 4 first; the old robust search below is only used where it fails
    ys, ok, srows, moved, why = try
        _dynare_solve(f, jac, y0; tolf=tolf, tolx=tolx, maxit=maxit, rng=dynare_rng(m), factor=factor, bugs=_model_replicate_bugs(m))
    catch e
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || e isa DomainError || rethrow()
        y0, false, Int[], Int[], :failed
    end
    _pftrace(() -> "DS out err=$(Int(!ok)) x=$(_pfhex(ys))")
    if ok
        # polish the unknowns that were solved for (Dynare stops at |f| < tolf; JDyn goes on to machine precision)
        if !isempty(moved)
            for _ in 1:3
                r = f(ys)
                (all(isfinite, r) && maximum(abs, r[srows]) > 1e-14) || break
                J = jac(ys)
                Jb = J[srows, moved]
                size(Jb, 1) == size(Jb, 2) || break          # a block with more unknowns than equations (the corrected column choice): no Newton polish
                F = lu(Jb; check=false)
                issuccess(F) || break
                cand = copy(ys)
                cand[moved] .-= F \ r[srows]
                # a step that leaves the domain of the model (a degenerate solution next to a singularity, e.g. example1_noprint
                # with alpha < 0, where Dynare's own point is ~1e-8 and positive) is not a polish: keep Dynare's point
                rc = f(cand)
                (all(isfinite, rc) && all(isfinite, cand)) || break
                ys = cand
            end
        end
        _pftrace(() -> "DS polished x=$(_pfhex(ys))")
        return ys
    end
    why == :singular && warn_once(m, "the static Jacobian is singular at the initial values (Dulmage-Mendelsohn decomposition: an over-determined block, which Dynare's solve_algo=4 refuses): falling back to a general least-squares search; variables the equations do not pin down may move away from initval")
    _solve_static_robust(m, y0, x, params)
end

function _solve_static_robust(m::Model, y0, x, params)
    f!(r, y) = (r .= static_resid(m, y, x, params))
    j!(J, y) = (J .= static_jac(m, y, x, params))
    ys = try
        sol = NLsolve.nlsolve(f!, j!, copy(y0); method=:trust_region, ftol=1e-13, xtol=0.0, iterations=1000)
        sol.zero
    catch e
        e isa NLsolve.IsFiniteException && throw(SteadyStateError("steady state not found: the static equations are not finite along the search (Dynare's solvers would also fail from this initial point)"))
        e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || rethrow()
        copy(y0)
    end
    for _ in 1:50                                 # polish with Newton steps
        r = static_resid(m, ys, x, params)
        (all(isfinite, r) && all(isfinite, ys)) || throw(SteadyStateError("steady state not found: non-finite values during the search"))
        maximum(abs, r; init=0.0) < 1e-14 && break
        J = static_jac(m, ys, x, params)
        F = lu(J; check=false)
        ys = issuccess(F) ? ys - F \ r : ys - pinv(J) * r
    end
    ys
end

"The model's `_steadystate.jl` or `_steadystate.m` as a steady-state function, or nothing."
function steady_state_file_fn(m::Model)
    m.steady_state_file === nothing && return nothing
    get!(m.cache, :ssfile) do
        endswith(m.steady_state_file, ".jl") ? SteadyStateJl(m.steady_state_file) : SteadyStateFile(m.steady_state_file)
    end
end

# ---------------------------------------------------------------------- options
const COSMETIC = Set(["nograph", "nodisplay", "graph_format", "noprint", "nocorr", "nomoments", "nofunctions", "tex",
    "nodecomposition", "contemporaneous_correlation", "TeX", "no_graph.posterior", "no_graph.shock_decomposition",
    "nodiagnostic", "console_mode", "silent_optimizer", "debug", "plot_priors", "no_graph.plot_shock_decomposition",
    "graph_save_formats", "sub_draws", "irf_plot_threshold", "impulse_responses.plot_threshold", "dirname", "verbosity", "simul.debug"])

"Options of the model's solution commands: those of every `check`, `stoch_simul`, `estimation` and `calib_smoother` statement in file order, later ones taking precedence (Dynare's `options_` persists)."
stoch_options(m::Model) = copy(get(m.options, "options_", Dict{String,Any}()))
"""
Option `name` of the model's solution commands, else a value the .mod file assigned to `options_.name` in
MATLAB code (Dynare's commands read that field too, e.g. select_qz_criterium_value.m), else `default`.
"""
function solver_option(m::Model, name::AbstractString, default)
    so = stoch_options(m)
    haskey(so, name) && return so[name]
    v = _field_at(m.matlab_options, split(name, '.'))
    if v !== missing
        try
            return scalar(v, "options_.$name")
        catch
        end
    end
    default
end
qz_criterium(m::Model, value=nothing; default=1.0 + 1e-6) = value !== nothing ? Float64(value) : Float64(solver_option(m, "qz_criterium", default))
qz_zero_threshold(m::Model) = Float64(solver_option(m, "qz_zero_threshold", QZ_ZERO_THRESHOLD))

"Warn (once per model) about options of `statement` that `what` does not act on."
function warn_unused(m::Model, statement, honoured, what; extra=Set{String}())
    opts = get(m.options, statement, Dict{String,Any}())
    unused = sort([k for k in keys(opts) if !(k in honoured) && !(k in COSMETIC) && !(k in extra)])
    isempty(unused) || warn_once(m, "$what does not act on these $statement options from the .mod file: $(join(unused, ", "))")
    unused
end
