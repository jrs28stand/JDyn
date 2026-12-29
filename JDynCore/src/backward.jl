# Purely backward models: simul_backward_model (matlab/backward/simul_backward_model.m, simul_backward_nonlinear_model.m,
# simul_backward_linear_model.m and +backward_model/{initialize,simul_nonlinear_model,simul_linear_model}.m of Dynare 7.2).
#
# In every period the dynamic equations are solved for the current endogenous variables from the previous period's values
# (Newton's method of dynare_solve, algorithm 4 as `_dynare_solve`); a linear model is inverted once. Without innovations the
# structural shocks are drawn as Dynare does: the seed is reset to its default (options_.bnlms.set_dynare_seed_to_default),
# then `randn(T, k) * chol(Sigma_e(pos, pos))`. Use `dynare(...; random=:octave)` for the very draws of Octave.
#
# Julia API:  sim = simul_backward_model(ws, periods; innovations=nothing, initialconditions=nothing)
# returns the dseries (endogenous variables of the model file, then the exogenous ones) and fills `oo_.endo_simul`,
# `oo_.exo_simul` and `oo_.bnlms.shocks`. The same function is the MATLAB-callable `simul_backward_model(init, T [, innov])`.
# Only models whose maximum lag is one are supported (auxiliary variables for longer lags are refused).

struct BackwardError <: Exception
    msg::String
end
Base.showerror(io::IO, e::BackwardError) = print(io, "BackwardError: ", e.msg)

"The innovations Dynare draws when none are given: a `T x n_exo` matrix."
function backward_innovations(ws, T::Int)
    m = ws.model
    S = m.Sigma_e
    v = diag(S)
    pos = findall(>(0), v)
    X = zeros(T, size(S, 1))
    isempty(pos) && return X
    U = try
        octave_exact() ? ochol(S[pos, pos]) : cholesky(Symmetric(S[pos, pos])).U
    catch
        throw(BackwardError("chol: the covariance matrix of the structural innovations is not positive definite"))
    end
    _apply_matlab_options!(ws)
    dist = string(_optf(ws, "bnlms.innovation_distribution", "gaussian"))
    dist == "gaussian" || throw(BackwardError("simul_backward_nonlinear_model:: $dist distribution for the structural innovations is not (yet) implemented!"))
    _optb(ws, "bnlms.set_dynare_seed_to_default", true) && set_dynare_seed!(ws, "default")
    R = dynare_rng(ws)
    Z = Matrix{Float64}(undef, T, length(pos))
    randn!(R, Z)
    X[:, pos] = octave_exact() ? _bv_mul(Z, U) : Z * U
    X
end

"""
    _aux_series(m, Y, X, params, ss) -> Y

The auxiliary variables of `Y` (`n_endo x n0`, NaN where unknown) computed from the original variables period by period from
their defining equations (what the preprocessor's `dynamic_set_auxiliary_series` does): in period `t` the equations of the
auxiliary variables, at `(y_{t-1}, y_t)`, are affine in the unknown `y_t[aux]`; the lagged auxiliary values come from the previous
columns; a value that needs an observation before the sample stays NaN. Lagrange multipliers (type 6) are not touched.
"""
function _aux_series(m, Y::AbstractMatrix, X::AbstractMatrix, params, ss)
    n = m.n_endo
    idx = Int[Int(a["endo_index"]) for a in get_or(m.raw, "aux_vars", []) if get(a, "type", 0) != 6]
    isempty(idx) && return Matrix{Float64}(Y)
    rows = _aux_rows(m, idx)
    Y = Matrix{Float64}(Y)
    nanv = fill(NaN, n)
    at = [findall(k -> m.fns.g1_rows[k] == row && m.fns.g1_cols[k] == n + i, eachindex(m.fns.g1_rows)) for (i, row) in zip(idx, rows)]      # the places of the derivative
    for t in 1:size(Y, 2)
        lag = t > 1 ? Y[:, t-1] : nanv
        cur = Y[:, t]
        cur[idx] .= NaN
        for _ in 1:2
            for (i, row, ks) in zip(idx, rows, at)
                cur[i] = isfinite(cur[i]) ? cur[i] : 0.0
                yy = vcat(lag, cur, nanv)
                r = try dynamic_resid(m, yy, X[t, :], params, ss)[row] catch; NaN end
                d = try (v = dynamic_jac_values(m, yy, X[t, :], params, ss); sum(k -> v[k], ks; init=0.0)) catch; NaN end
                cur[i] = isfinite(r) && isfinite(d) && d != 0.0 ? cur[i] - r / d : NaN
            end
        end
        Y[:, t] = cur
    end
    Y
end

_bwd_linear(ws) = _pf_model_is_linear(ws.model) || _optb(ws, "linear", false)


# dynare_solve's repair of an initial guess that cannot be evaluated (options_.solve_randomize_initial_guess, true by default):
# random numbers, first positive (rand*10), then normal (randn*10), then negative, are drawn for the entries of the guess until
# the residuals and the Jacobian are finite. Dynare redraws `find(x)`, the NON-ZERO entries (NaN included), although both its
# comments say the variables at their default value (0): that overwrites the user's starting values and keeps the zeros that
# usually cause the failure. Corrected by default, as the comments intend: the entries at the default value 0 are redrawn, together
# with any non-finite entries (a JDyn addition: a NaN or Inf entry could otherwise never be repaired); if there are none, all
# entries (as Dynare when every entry is 0). `replicate_dynare_bugs=true` redraws as Dynare does (with `random=:octave` the very
# draws of Octave).
function _bwd_redraw_indices(x::AbstractVector, bugs::Bool)
    idx_dyn = any(!iszero, x) ? findall(!iszero, x) : collect(1:length(x))      # Dynare: find(x), or all entries when x is all 0
    idx_fix = findall(v -> iszero(v) || !isfinite(v), x)                         # the default (0) entries and any non-finite ones
    isempty(idx_fix) && (idx_fix = collect(1:length(x)))
    idx_dyn == idx_fix ? idx_fix : (dynare_bug("backward-initial-guess-redraw", bugs) ? idx_dyn : idx_fix)
end

function _bwd_repair_guess(ws, fun, jac, x0::Vector{Float64})
    flags = solve_flags(ws.model)
    flags.randomize || return x0
    x = copy(x0)
    ok(x) = (f = fun(x); all(isfinite, f) && (!flags.jacobian || all(isfinite, jac(x))))      # (jacobian_flag = false: dynare_solve.m looks at the residuals only)
    try ok(x) && return x catch e; e isa Union{LinearAlgebra.SingularException,DomainError} || rethrow() end
    idx = _bwd_redraw_indices(x, _optb(ws, "replicate_dynare_bugs", false))
    in0 = length(idx); R = dynare_rng(ws)
    for gen in (() -> rand(R, in0) .* 10, () -> randn(R, in0) .* 10, () -> -rand(R, in0) .* 10)
        for _ in 0:in0*10
            x[idx] .= gen()
            good = try ok(x) catch e; e isa Union{LinearAlgebra.SingularException,DomainError} || rethrow(); false end
            good && return x
        end
    end
    x0
end


# dynare_solve's options as the backward routines read them (options_ with the .mod file's MATLAB lines applied)
function _bwd_options(ws)
    _apply_matlab_options!(ws)
    o = _pfo_options(ws.model, ws.options_, false)
    algo = _opti(ws, "solve_algo", 4)
    o, algo
end

# backward_model.initialize: the initial conditions of an empty first argument come from M_.endo_histval and M_.exo_histval, as a
# dseries (from 1Y) of orig_maximum_lag periods. Dynare 7.2 reads the history of the auxiliary variable of a lagged exogenous
# variable (type 3) at `M_.exo_histval(M_.orig_endo_nbr+i)`, an element of another variable (a defect): corrected by default
# (the exogenous variable's own value), reproduced under `replicate_dynare_bugs=true`.
function _histval_dseries(ws)
    _apply_matlab_options!(ws)
    m = ws.model
    n = m.n_endo; no = orig_endo_nbr(m)
    h = ws.M_.endo_histval
    (h isa AbstractArray && length(h) == n) || throw(BackwardError("no initial conditions: use histval or pass a dseries"))
    h = Float64.(vec(h))
    eh = get(ws.M_, "exo_histval", nothing)
    if !(eh isa AbstractMatrix && size(eh) == (m.n_exo, 1))
        eh = (hs = _histval_state(m); hs === nothing ? nothing : hs.exo)
    end
    xh = eh === nothing ? zeros(m.n_exo) : Float64.(vec(eh))
    L = Int(get(m.info, "orig_maximum_lag", get(m.info, "maximum_lag", 1)))
    oel = Int(get(m.info, "orig_maximum_endo_lag", 1)); oxl = Int(get(m.info, "orig_maximum_exo_lag", 0))
    aux = get_or(m.raw, "aux_vars", [])
    yinit = zeros(no, L); yinit[:, 1] = h[1:no]
    if oel > 1
        for (i, a) in enumerate(aux)
            get(a, "type", 0) == 1 || continue
            yinit[Int(a["orig_index"]), abs(Int(a["orig_lead_lag"]))+1] = h[no+i]
        end
        yinit = yinit[:, end:-1:1]
    end
    xinit = zeros(m.n_exo, L)
    if oxl > 0
        bugs = _optb(ws, "replicate_dynare_bugs", false)
        for (i, a) in enumerate(aux)
            get(a, "type", 0) == 3 || continue
            k = Int(a["orig_index"]); c = abs(Int(a["orig_lead_lag"])) + 1
            good = c == 1 ? xh[k] : 0.0
            if no + i > length(xh) || xh[no+i] != good
                bugs = dynare_bug("backward-lagged-exogenous-history", bugs)
            end
            if bugs
                no + i <= length(xh) || throw(BackwardError("index out of bound; value $(no + i) out of bound $(length(xh))"))
                xinit[k, c] = xh[no+i]
            else
                xinit[k, c] = good
            end
        end
        xinit = xinit[:, end:-1:1]
    end
    names = vcat(m.endo_names[1:no], m.exo_names)
    MDseries(hcat(Matrix(yinit'), Matrix(xinit')), names, copy(names), MDates(1, collect(1.0:L)), fill("", length(names)),
             Pair{String,Vector{Any}}[])
end

function _backward_initial(ws, initialconditions)
    m = ws.model
    n = m.n_endo
    if initialconditions === nothing || (initialconditions isa AbstractArray && isempty(initialconditions))
        initialconditions = _histval_dseries(ws)
    end
    d = initialconditions
    d isa MDseries || throw(BackwardError("First input argument must be a dseries object or an empty array!"))
    nobs = size(d.data, 1)
    nobs >= 1 || throw(BackwardError("The dseries object provided as first input argument should at least have 1 periods!"))
    Y = fill(NaN, n, nobs)
    for (i, nm) in enumerate(m.endo_names)
        j = findfirst(==(nm), d.name)
        j === nothing || (Y[i, :] = d.data[:, j])
    end
    X = fill(NaN, nobs, m.n_exo)
    for (i, nm) in enumerate(m.exo_names)
        j = findfirst(==(nm), d.name)
        j === nothing || (X[:, i] = d.data[:, j])
    end
    # checkdatabase: the auxiliary variables of the database (dynamic_set_auxiliary_series)
    if any(a -> get(a, "type", 0) != 6, get_or(m.raw, "aux_vars", []))
        ss = let s = get(ws.oo_, "steady_state", nothing); s isa AbstractArray && length(s) == n ? Float64.(vec(s)) : zeros(n) end
        Ya = _aux_series(m, Y, replace(X, NaN => 0.0), m.params, ss)
        for a in get_or(m.raw, "aux_vars", [])
            get(a, "type", 0) == 6 && continue
            i = Int(a["endo_index"])
            Y[i, :] = Ya[i, :]          # dynamic_set_auxiliary_series overwrites the auxiliary variables of the database (NaN where a lag lies before the sample)
        end
    end
    no = orig_endo_nbr(m)
    lagcount = Dict{Int,Int}(i => 1 for i in 1:no if m.lead_lag_incidence[i, 1] > 0)
    for a in get_or(m.raw, "aux_vars", [])
        get(a, "type", 0) == 1 && (lagcount[Int(a["orig_index"])] = abs(Int(a["orig_lead_lag"])))
    end
    for (i, L) in lagcount
        nobs >= L || throw(BackwardError("The dseries object provided as first input argument should at least have $L periods!"))
        any(isnan, Y[i, end-L+1:end]) && throw(BackwardError("Please fix the dseries object used for setting the initial conditions!"))
    end
    Y, X
end

"""
    backward_simulate(ws, T; innovations=nothing, initialconditions=nothing, linear=false) -> (endo, exo, errorflag, message)

`endo` is `n_endo x (n0 + T)`, `exo` is `(n0 + T) x n_exo` (the columns of `oo_.endo_simul` and rows of `oo_.exo_simul`).
"""
function backward_simulate(ws, T::Int; innovations=nothing, initialconditions=nothing, linear::Bool=false)
    m = ws.model
    get(m.info, "maximum_lead", 0) == 0 || throw(BackwardError("Model defined in $(m.fname).mod is not backward or static."))
    ml = Int(get(m.info, "maximum_lag", 0))
    ml >= 1 || throw(BackwardError("Model defined in $(m.fname).mod is static. Use simul_static_model instead."))
    ml == 1 || throw(BackwardError("models with a maximum lag above 1 are not supported"))
    nx = m.n_exo
    Y0, X0 = _backward_initial(ws, initialconditions)
    X = innovations === nothing ? backward_innovations(ws, T) : Matrix{Float64}(innovations)
    size(X) == (T, nx) || throw(BackwardError("innovations must be a $T x $nx matrix"))
    _bwd_core(ws, Y0, X0, X, linear)
end

# Sparse matrix times vector as Octave does it: column after column, each product rounded before it is added
# (the `*` of SparseArrays uses `muladd`, which rounds once).
function _osparse_vec(A::SparseMatrixCSC{Float64}, x::AbstractVector{Float64})
    y = zeros(size(A, 1)); r = rowvals(A); z = nonzeros(A)
    @inbounds for j in axes(A, 2), k in nzrange(A, j)
        y[r[k]] += z[k] * x[j]
    end
    return y
end

"The simulation proper: `Y0` (n x n0) and `X0` (n0 x n_exo) are the initial periods, `X` (T x n_exo) the innovations."
function _bwd_core(ws, Y0, X0, X, linear::Bool)
    m = ws.model
    n, nx = m.n_endo, m.n_exo
    n0 = size(Y0, 2); T = size(X, 1)
    Y = fill(NaN, n, n0 + T); Y[:, 1:n0] = Y0
    Xall = vcat(X0, X)
    ss = let s = get(ws.oo_, "steady_state", nothing); s isa AbstractArray && length(s) == n ? Float64.(vec(s)) : zeros(n) end
    p = m.params
    if linear
        y = zeros(3n); x = zeros(nx)
        c = dynamic_resid(m, y, x, p, ss)
        J = dynamic_jac(m, y, x, p, ss)
        # Dynare's Jacobian is sparse: structural zeros are not multiplied, so a NaN (an auxiliary variable whose lag lies before the sample) does not spread
        A0 = Matrix(J[:, n+1:2n]); A1 = sparse(J[:, 1:n]); B = sparse(J[:, 3n+1:3n+nx])
        F = try lu(A0) catch; return Y, Xall, true, "the Jacobian of the current variables is singular" end
        if octave_exact()
            # Dynare multiplies by the inverse, a sparse matrix
            Ai = sparse(oinv(A0))
            for it in n0+1:n0+T
                Y[:, it] = -_osparse_vec(Ai, c + _osparse_vec(A1, Y[:, it-1]) + _osparse_vec(B, Xall[it, :]))
            end
        else
            for it in n0+1:n0+T
                Y[:, it] = -(F \ (c + A1 * Y[:, it-1] + B * Xall[it, :]))
            end
        end
        return Y, Xall, false, ""
    end
    o, algo = _bwd_options(ws)
    tolf, tolx, maxit = o["dynatol.f"], o["dynatol.x"], o["simul.maxit"]
    z0 = zeros(n)
    if algo in (12, 14)
        # simul_nonlinear_model.m with solve_algo 12 or 14: the time-recursive blocks (src/time_recursive.jl)
        B = time_recursive_blocks(m)
        for it in n0+1:n0+T
            ylag = Y[:, it-1]; x = Xall[it, :]
            yd, failed = _trb_period(m, B, vcat(ylag, ylag, fill(NaN, n)), x, p, ss, 1, o, algo; stop=true)
            isempty(failed) || return Y[:, 1:it-1], Xall, true, "Nonlinear solver routine failed in block $(failed[1]) and period $(it - n0)."
            Y[:, it] = yd[n+1:2n]
        end
        return Y, Xall, false, ""
    end
    for it in n0+1:n0+T
        ylag = Y[:, it-1]; x = Xall[it, :]
        fun = z -> dynamic_resid(m, vcat(ylag, z, z0), x, p, ss)
        jac = z -> dynamic_jac_current(m, vcat(ylag, z, z0), x, p, ss)
        z, ok = try
            r = _dynare_solve(fun, jac, _bwd_repair_guess(ws, fun, jac, copy(ylag)); tolf=tolf, tolx=tolx, maxit=maxit, rng=dynare_rng(ws), algo=algo, bugs=_optb(ws, "replicate_dynare_bugs", false), warn=msg -> warn_once(ws.model, msg), ilu=_steady_ilu(ws.model), flags=solve_flags(ws.model))
            r[1], r[2]
        catch e
            e isa Union{LinearAlgebra.SingularException,DomainError} || rethrow()
            nothing, false
        end
        if !ok
            return Y[:, 1:it-1], Xall, true, "Nonlinear solver routine failed in period $(it - n0)."
        end
        Y[:, it] = z
    end
    Y, Xall, false, ""
end

function _backward_dseries(ws, Y, X, init=nothing)
    m = ws.model
    no = orig_endo_nbr(m)
    names = vcat(m.endo_names[1:no], m.exo_names)
    N = size(Y, 2)
    data = hcat(Matrix(Y[1:no, :]'), X[1:N, :])
    MDseries(data, names, copy(names), _bwd_dates(init isa MDseries ? init : nothing, N), fill("", length(names)), Pair{String,Vector{Any}}[])
end

"""
    simul_backward_model(ws, periods; innovations=nothing, initialconditions=nothing) -> (dseries, errorflag)

Simulate a backward model `periods` periods; the dseries holds the initial period(s) and the simulation. Fills
`ws.oo_.endo_simul`, `ws.oo_.exo_simul` and (when drawn) `ws.oo_.bnlms.shocks`.
"""
function simul_backward_model(ws::DynareWorkspace, periods::Integer; innovations=nothing, initialconditions=nothing, linear::Bool=_bwd_linear(ws))
    m = ws.model
    Y, X, err, msg = backward_simulate(ws, Int(periods); innovations=innovations, initialconditions=initialconditions, linear=linear)
    err && @warn "simul_backward_model: $msg"
    get(ENV,"BWDBG","")=="1" && println("SIM ", Y[:, 1:3], " last ", Y[:, end], " X ", X[1:3,:])
    oo = ws.oo_
    oo.endo_simul = Y
    oo.exo_simul = X
    if innovations === nothing
        b = MStruct(); b.shocks = X[end-Int(periods)+1:end, findall(>(0), diag(m.Sigma_e))]; oo.bnlms = b
    end
    _backward_dseries(ws, Y, X, initialconditions), err
end

"""
    simul_static_model(ws, periods; innovations=nothing) -> dseries

`backward_model.simul_static_model`: in each period the static model is solved from zeros (Newton, algorithm 4);
a failed period is NaN. Fills `oo_.endo_simul`, `oo_.exo_simul`.
"""
function simul_static_model(ws::DynareWorkspace, periods::Integer; innovations=nothing, start=nothing)
    m = ws.model
    get(m.info, "maximum_lag", 0) == 0 || throw(BackwardError("$(m.fname).mod has lagged variables, but it should be a static model."))
    get(m.info, "maximum_lead", 0) == 0 || throw(BackwardError("$(m.fname).mod has leaded variables, but it should be a static model."))
    T = Int(periods); n = m.n_endo
    X = innovations === nothing ? backward_innovations(ws, T) : Matrix{Float64}(innovations)
    if innovations === nothing
        b = MStruct(); b.shocks = X[:, findall(>(0), diag(m.Sigma_e))]; ws.oo_.bnlms = b
    end
    o, algo = _bwd_options(ws)
    # as Dynare: `oo_.endo_simul(:,t) = ...` assigns into the endo_simul the workspace already has (columns beyond the new
    # sample stay), else creates it
    Y0 = get(ws.oo_, "endo_simul", nothing)
    Y = Y0 isa AbstractMatrix && size(Y0, 1) == n ? Matrix{Float64}(Y0) : zeros(n, 0)
    size(Y, 2) < T && (Y = hcat(Y, zeros(n, T - size(Y, 2))))
    for t in 1:T
        x = X[t, :]
        fun = z -> static_resid(m, z, x, m.params)
        jac = z -> static_jac(m, z, x, m.params)
        r = try _dynare_solve(fun, jac, _bwd_repair_guess(ws, fun, jac, zeros(n)); tolf=o["dynatol.f"], tolx=o["dynatol.x"], maxit=o["simul.maxit"], rng=dynare_rng(ws), algo=algo, bugs=_optb(ws, "replicate_dynare_bugs", false), warn=msg -> warn_once(ws.model, msg), ilu=_steady_ilu(ws.model), flags=solve_flags(ws.model)) catch e
            e isa Union{LinearAlgebra.SingularException,DomainError} || rethrow(); (nothing, false) end
        r[2] ? (Y[:, t] = r[1]) : (@warn "simul_static_model: nonlinear solver failed in period $t"; Y[:, t] .= NaN)
    end
    ws.oo_.endo_simul = Y; ws.oo_.exo_simul = X
    no = orig_endo_nbr(m); names = vcat(m.endo_names[1:no], m.exo_names)
    N = size(Y, 2)
    dts = start isa MDates && !isempty(start.time) ? MDates(start.freq, start.time[1] .+ collect(0.0:N-1)) : MDates(1, collect(1.0:N))
    Xp = vcat(X, fill(NaN, N - T, size(X, 2)))
    MDseries(hcat(Matrix(Y[1:no, :]'), Xp), names, copy(names), dts, fill("", length(names)), Pair{String,Vector{Any}}[])
end

"""
    backward_model_irf(ws, shocks; periods=40, initialconditions=nothing, innovationbaseline=nothing, variables=nothing)
        -> (deviations::Dict, baseline::MDseries)

`backward_model.irf` for stochastic shocks given by name: the unit-standard-deviation impulse (a column of the lower
Cholesky factor of `Sigma_e`) is added to the first-period innovations. An element of `shocks` may also be a pair
`name => matrix` of added innovations (periods x exogenous variables). `deviations[name]` is the dseries of the
differences to the baseline of the chosen variables (default: all the model's endogenous variables), followed by the innovations.
With `levels=true` a third output holds the paths themselves.
"""
function backward_model_irf(ws::DynareWorkspace, shocks::AbstractVector; periods::Integer=40,
                            initialconditions=nothing, innovationbaseline=nothing, variables=nothing, levels::Bool=false)
    m = ws.model
    get(m.info, "maximum_lead", 0) == 0 || throw(BackwardError("backward_model_irf:: The specified model is not backward looking!"))
    linear = _bwd_linear(ws)
    T = Int(periods)
    Y0, X0 = _backward_initial(ws, initialconditions)
    X0 = replace(X0, NaN => 0.0)
    Inn = zeros(T, m.n_exo)
    if innovationbaseline !== nothing
        d = innovationbaseline
        size(d.data, 1) >= T || throw(BackwardError("The second input argument must at least have $T observations or lower the number of periods."))
        for (i, nm) in enumerate(m.exo_names)
            j = findfirst(==(nm), d.name); j === nothing || (Inn[:, i] = d.data[1:T, j])
        end
    end
    stochastic = any(sh -> sh isa AbstractString, shocks)
    stochastic && !any(!iszero, m.Sigma_e) && throw(BackwardError("You did not specify the size of the shocks!"))
    C = stochastic ? get_lower_cholesky_covariance(m.Sigma_e; add_tiny=1e-14) : zeros(0, 0)
    no = orig_endo_nbr(m)
    vars = variables === nothing ? m.endo_names[1:no] : String.(variables)
    idv = [something(findfirst(==(v), m.endo_names), 0) for v in vars]
    any(==(0), idv) && throw(BackwardError("backward_model_irf: unknown variable $(vars[findfirst(==(0), idv)])"))
    Yb, _, err, _ = _bwd_core(ws, Y0, X0, Inn, linear)
    err && throw(BackwardError("Simulation failed. Cannot simulate baseline."))
    N = size(Yb, 2); n0 = N - T
    mk(data, names) = MDseries(data, names, copy(names), MDates(1, collect(1.0:size(data, 1))), fill("", length(names)), Pair{String,Vector{Any}}[])
    out = Dict{String,MDseries}(); lev = Dict{String,MDseries}()
    for shock in shocks
        inn = copy(Inn)
        if shock isa Pair
            sh = String(first(shock))
            size(last(shock), 1) <= T || throw(BackwardError("backward_model_irf: the shocks of $sh go beyond the last period"))
            inn[1:size(last(shock), 1), :] .+= last(shock)
        else
            sh = String(shock)
            j = findfirst(==(sh), m.exo_names)
            j === nothing && throw(BackwardError("backward_model_irf: Exogenous variable $sh is unknown!"))
            inn[1, :] .+= C[:, j]
        end
        Y1, _, err1, _ = _bwd_core(ws, Y0, X0, inn, linear)
        err1 && (@warn "Simulation failed. Cannot compute IRF for $sh."; continue)
        dev = Matrix((Y1[idv, :] .- Yb[idv, :])')
        # as Dynare: the innovations dseries starts after the initial conditions, the union with the deviations is a merge
        innfull = vcat(fill(NaN, n0, m.n_exo), inn)
        out[sh] = mk(hcat(dev, innfull), vcat(vars, m.exo_names))
        levels && (lev[sh] = mk(hcat(Matrix(Y1[idv, :]'), innfull), vcat(vars, m.exo_names)))
    end
    base = mk(hcat(Matrix(Yb[1:no, :]'), vcat(fill(NaN, n0, m.n_exo), Inn)), vcat(m.endo_names[1:no], m.exo_names))
    levels ? (out, base, lev) : (out, base)
end

"""
    backward_model_forecast(ws, variables; periods=8, initialconditions=nothing, withuncertainty=false, B=1000) -> NamedTuple

`backward_model.forecast`: `pointforecast` (matrix periods+n0 x variables), and with `withuncertainty` the `mean`, `median`,
`std`, `lb` and `ub` (2.5% and 97.5%) over `B` simulations with innovations `(C * randn(n_exo, periods))'`.
"""
function backward_model_forecast(ws::DynareWorkspace, variables; periods::Integer=8, initialconditions=nothing,
                                 withuncertainty::Bool=false, B::Integer=1000)
    m = ws.model
    get(m.info, "maximum_lead", 0) == 0 || throw(BackwardError("backward_model_forecast:: The specified model is not backward looking!"))
    linear = _bwd_linear(ws)
    vars = String.(variables); T = Int(periods)
    idy = [something(findfirst(==(v), m.endo_names), 0) for v in vars]
    any(==(0), idy) && throw(BackwardError("backward_model_forecast:: Variable $(vars[findfirst(==(0), idy)]) is unknown!"))
    Y0, X0 = _backward_initial(ws, initialconditions)
    X0 = replace(X0, NaN => 0.0)
    Y, _, err, _ = _bwd_core(ws, Y0, X0, zeros(T, m.n_exo), linear)
    err && throw(BackwardError("Simulation failed."))
    point = Matrix(Y[idy, :]')
    withuncertainty || return (; pointforecast=point, variables=vars)
    C = get_lower_cholesky_covariance(m.Sigma_e; add_tiny=1e-14)
    R = dynare_rng(ws)
    N = size(Y, 2); A = zeros(length(idy), N, B)
    for i in 1:B
        inn = Matrix((C * randn(R, m.n_exo, T))')
        Yi, _, e1, _ = _bwd_core(ws, Y0, X0, inn, linear)
        e1 && throw(BackwardError("Simulation failed."))
        A[:, :, i] = Yi[idy, :]
    end
    sorted = sort(A; dims=3)
    avg = sum(A; dims=3) ./ B
    st = dropdims(sqrt.(sum(abs2, A .- avg; dims=3) ./ B); dims=3)
    med = isodd(B) ? sorted[:, :, (B + 1) ÷ 2] : (sorted[:, :, B ÷ 2] .+ sorted[:, :, B ÷ 2 + 1]) ./ 2
    (; pointforecast=point, variables=vars, mean=Matrix(dropdims(avg; dims=3)'), median=Matrix(med'), std=Matrix(st'),
       lb=Matrix(sorted[:, :, round(Int, 0.025B)]'), ub=Matrix(sorted[:, :, round(Int, 0.975B)]'))
end

# ---------------------------------------------------------------------------------------------- MATLAB entry point
bi!("simul_backward_model") do I, a, nout
    _nargs(a, 2, 3, "simul_backward_model")
    ws = _pfo_ws(I)
    m = ws.model
    T = Int(round(scalar(a[2], "simul_backward_model")))
    init = a[1]
    (init isa MDseries || (init isa AbstractMatrix && isempty(init))) || merr("First input argument must be a dseries object or an empty array!")
    innov = nothing
    if length(a) == 3
        d = a[3]
        d isa MDseries || merr("Third argument must be a dseries object!")
        size(d.data, 1) >= T || merr("Time span in third argument is too short (should not be less than $T, the value of the second argument)")
        innov = zeros(T, m.n_exo)
        for (i, nm) in enumerate(m.exo_names)
            j = findfirst(==(nm), d.name)
            j === nothing || (innov[:, i] = d.data[1:T, j])
        end
    end
    if Int(get(m.info, "maximum_lag", 0)) == 0 && get(m.info, "maximum_lead", 0) == 0
        return BUILTINS["simul_static_model"](I, length(a) == 3 ? Any[a[2], a[3]] : Any[a[2]], nout)
    end
    sim, err = try
        simul_backward_model(ws, T; innovations=innov, initialconditions=init isa MDseries ? init : nothing)
    catch e
        e isa BackwardError && merr(e.msg)
        rethrow()
    end
    Any[sim, err][1:max(nout, 1)]
end

# `decomposition = shock_decomposition_backward(simulations, initialconditions, shocklist[, endograph[, use_shock_groups]])`
# (matlab/backward/shock_decomposition_backward.m, +backward_model/shock_decomposition.m): the shocks (or the groups of a `shock_groups` block)
# are switched off one after the other, last of the list first, and the simulation is repeated from the same initial conditions; the
# contribution of an entry is the change of the paths. Every repetition is a `simul_backward_model` call, so oo_.endo_simul and oo_.exo_simul
# are left as the last call wrote them. Returns an array endo_nbr x length(shocklist) x periods. The figures of `endograph` (and the TeX file)
# are not drawn.
bi!("shock_decomposition_backward") do I, a, nout
    _nargs(a, 3, 5, "shock_decomposition_backward")
    ws = _pfo_ws(I)
    m = ws.model
    sims, init, shocklist = a[1], a[2], a[3]
    (sims isa MDseries && init isa MDseries) || merr("shock_decomposition_backward: the first two arguments must be dseries objects")
    shocklist isa Cell || merr("shock_decomposition_backward: the shock list must be a cell array of strings")
    length(a) >= 4 && a[4] isa Cell && !isempty(a[4].items) &&
        warn_once(m, "shock_decomposition_backward: the figures of the variables in the fourth argument are not drawn")
    ugroups = length(a) >= 5 ? String(a[5]) : "default"
    names = String.(shocklist.items)
    n0 = size(init.data, 1)
    nper = size(sims.data, 1) - n0
    nper > 0 || merr("shock_decomposition_backward: the simulations do not extend the initial conditions")
    innov = zeros(nper, m.n_exo)
    for (i, nm) in enumerate(m.exo_names)
        j = findfirst(==(nm), sims.name)
        j === nothing && merr("shock_decomposition_backward: the exogenous variable $nm is not in the simulations")
        innov[:, i] = sims.data[n0+1:end, j]
    end
    dec = fill(NaN, m.n_endo, length(names), nper)
    endo_cols(d) = [(j = findfirst(==(nm), d.name); j === nothing ? merr("shock_decomposition_backward: the variable $nm is not in the simulations") : j) for nm in m.endo_names]
    simulations = _ds_with_aux(ws, sims)
    for i in length(names):-1:1
        if names[i] in m.exo_names
            innov[:, findfirst(==(names[i]), m.exo_names)] .= 0.0
        else
            grp = try
                shock_groups(m, ugroups)
            catch e
                e isa SmootherError && merr("Unknown shock_groups block: $ugroups")
                rethrow()
            end
            k = findfirst(p -> p.first == names[i], grp)
            k === nothing && merr("Unknown shock group: $(names[i])")
            for sh in grp[k].second
                j = findfirst(==(sh), m.exo_names)
                j === nothing && merr("shock_decomposition_backward: unknown shock $sh in group $(names[i])")
                innov[:, j] .= 0.0
            end
        end
        sim_new, err = try
            simul_backward_model(ws, nper; innovations=copy(innov), initialconditions=init)
        catch e
            e isa BackwardError && merr(e.msg)
            rethrow()
        end
        sim_new = _ds_with_aux(ws, sim_new)
        dec[:, i, :] = (simulations.data[n0+1:end, endo_cols(simulations)] .- sim_new.data[n0+1:end, endo_cols(sim_new)])'
        simulations = sim_new
    end
    Any[ndret(dec)][1:max(nout, 1)]
end

# [simulations, oo_, errorflag] = simul_backward_nonlinear_model(initialconditions, samplesize, options_, M_, oo_[, innovations]): functions of
# their arguments (src/matlab_commands.jl `_on_structs`); innovations is a samplesize x exo_nbr matrix
for name in ("simul_backward_nonlinear_model", "simul_backward_linear_model")
    bi!(name) do I, a, nout
        length(a) in (5, 6) || merr("$name: expected (initialconditions, samplesize, options_, M_, oo_[, innovations])")
        ws = _pfo_ws(I); m = ws.model
        T = Int(round(scalar(a[2], name)))
        (a[1] isa MDseries || (a[1] isa AbstractMatrix && isempty(a[1]))) || merr("$name: the first input argument must be a dseries object or an empty array!")
        innov = length(a) == 6 && !(a[6] isa AbstractMatrix && isempty(a[6])) ? Matrix{Float64}(farr(a[6])) : nothing
        innov === nothing || size(innov) == (T, m.n_exo) || merr("$name: innovations has size $(size(innov)), expected ($T, $(m.n_exo))")
        _on_structs(I, ws, _own(ws, a[4]), _own(ws, a[3]), _own(ws, a[5]), name) do
            _sync_model!(ws)
            sim, err = try
                simul_backward_model(ws, T; innovations=innov, initialconditions=a[1] isa MDseries ? a[1] : nothing, linear=name == "simul_backward_linear_model")
            catch e
                e isa BackwardError && merr(e.msg)
                rethrow()
            end
            Any[sim, _oo_out(ws), err][1:max(nout, 1)]
        end
    end
end
bi!("simul_static_model") do I, a, nout
    ws = _pfo_ws(I)
    isempty(a) && merr("simul_static_model: samplesize is missing")
    T = Int(round(scalar(a[1], "simul_static_model")))
    innov = nothing; start = nothing
    if length(a) >= 2
        d = a[2]; d isa MDseries || merr("Third argument must be a dseries object!")
        start = d.dates
        innov = zeros(T, ws.model.n_exo)
        for (i, nm) in enumerate(ws.model.exo_names)
            j = findfirst(==(nm), d.name); j === nothing || (innov[:, i] = d.data[1:T, j])
        end
    end
    try
        simul_static_model(ws, T; innovations=innov, start=start)
    catch e
        e isa BackwardError && merr(e.msg)
        rethrow()
    end
end

# ---------------------------------------------------------------------------------------------- set_historical_values, model_inversion
_date_time(d::MDates, i) = d.time[i]

function _date_arg(x, freq)
    x isa MDates && return x.freq, x.time[1]
    x isa AbstractString || throw(BackwardError("the period must be a date"))
    mt = _date_of(String(x))
    mt === nothing && throw(BackwardError("the period must be a date"))
    mt
end

"""
    set_historical_values(ws, ds, initialperiod)

Set `M_.endo_histval` (and `M_.exo_histval`) from the dseries `ds` at `initialperiod` (last initial period); models with
a maximum lag of one and without auxiliary variables for lags.
"""
function set_historical_values(ws::DynareWorkspace, ds::MDseries, initialperiod)
    m = ws.model; M = ws.M_
    ml = Int(get(m.info, "maximum_lag", 0))
    no = orig_endo_nbr(m)
    (no == m.n_endo || all(a -> get(a, "type", 0) != 1, get_or(m.raw, "aux_vars", []))) ||
        throw(BackwardError("set_historical_values: auxiliary variables for lags are not supported"))
    fr, t0 = _date_arg(initialperiod, ds.dates.freq)
    fr == ds.dates.freq || throw(BackwardError("the period and the dseries have different frequencies"))
    row(t) = (k = findfirst(==(t), ds.dates.time); k === nothing ? throw(BackwardError("period outside the dseries")) : k)
    H = zeros(m.n_endo, ml)
    for i in 1:no
        m.lead_lag_incidence[i, 1] > 0 || continue
        j = findfirst(==(m.endo_names[i]), ds.name)
        j === nothing && throw(BackwardError("Can't find $(m.endo_names[i]) in dseries"))
        H[i, ml] = ds.data[row(t0), j]
    end
    M.endo_histval = H
    mex = Int(get(m.info, "maximum_exo_lag", 0))
    XH = zeros(m.n_exo, ml)
    for t in 1:mex, (i, nm) in enumerate(m.exo_names)
        j = findfirst(==(nm), ds.name)
        j === nothing || (XH[i, ml+1-t] = ds.data[row(t0 - t), j])
    end
    M.exo_histval = XH
    nothing
end

# checkdatabase: the dseries with the auxiliary variables of the model added (dynamic_set_auxiliary_series)
function _ds_with_aux(ws, d::MDseries)
    m = ws.model; n = m.n_endo
    auxs = [a for a in get_or(m.raw, "aux_vars", []) if get(a, "type", 0) != 6]
    isempty(auxs) && return d
    nobs = size(d.data, 1)
    Y = fill(NaN, n, nobs); X = zeros(nobs, m.n_exo)
    for (i, nm) in enumerate(m.endo_names)
        j = findfirst(==(nm), d.name); j === nothing || (Y[i, :] = d.data[:, j])
    end
    for (i, nm) in enumerate(m.exo_names)
        j = findfirst(==(nm), d.name); j === nothing || (X[:, i] = replace(d.data[:, j], NaN => 0.0))
    end
    ss = let s = get(ws.oo_, "steady_state", nothing); s isa AbstractArray && length(s) == n ? Float64.(vec(s)) : zeros(n) end
    Ya = _aux_series(m, Y, X, m.params, ss)
    names = copy(d.name); data = Matrix{Float64}(d.data)
    for a in auxs
        i = Int(a["endo_index"]); nm = m.endo_names[i]
        j = findfirst(==(nm), names)
        if j === nothing
            push!(names, nm); data = hcat(data, Ya[i, :])
        else
            data[:, j] = Ya[i, :]
        end
    end
    MDseries(data, names, copy(names), d.dates, fill("", length(names)), Pair{String,Vector{Any}}[])
end

"""
    model_inversion(ws, constraints, exogenousvariables, initialconditions) -> (endogenous dseries, exogenous dseries)

`model_inversion.m` for backward and static models: the free innovations (the exogenous variables that are NaN over the
constraint range) are found, period by period, so that the constrained endogenous variables take the values in `constraints`
(`backward_model.inversion`, `static_model_inversion`). Forward-looking models (the deterministic extended-path
inversion) are refused.
"""
function model_inversion(ws::DynareWorkspace, constraints::MDseries, exogenousvariables::MDseries, initialconditions)
    m = ws.model
    initialconditions isa MDseries && (initialconditions = _ds_with_aux(ws, initialconditions))
    get(ENV,"BWDBG","")=="1" && (println("CONSTR ", constraints.name, size(constraints.data), constraints.data[1:3,:], constraints.dates.time[1:3]); println("INIT ", initialconditions.name, initialconditions.data[1:4,:], initialconditions.dates.time[1:4]))
    n, nx = m.n_endo, m.n_exo
    get(m.info, "maximum_lead", 0) == 0 || return _model_inversion_forward(ws, constraints, exogenousvariables, initialconditions)
    static = Int(get(m.info, "maximum_lag", 0)) == 0
    crange = constraints.dates; T = size(constraints.data, 1)
    ex = exogenousvariables
    ex.dates.freq == crange.freq || throw(BackwardError("model_inversion: frequencies differ"))
    rows = [findfirst(==(t), ex.dates.time) for t in crange.time]
    any(isnothing, rows) && throw(BackwardError("model_inversion: the exogenous dseries does not cover the range of the constraints"))
    free = [ex.name[j] for j in 1:length(ex.name) if all(isnan, ex.data[rows, j])]
    length(free) == size(constraints.data, 2) || throw(BackwardError("The number of instruments must be equal to the number of constrained variables!"))
    xcols = [something(findfirst(==(nm), ex.name), 0) for nm in m.exo_names]
    any(==(0), xcols) && throw(BackwardError("model_inversion: exogenous variable missing in the second argument"))
    X = ex.data[:, xcols]
    xfree = length(free) < nx ? [findfirst(==(f), m.exo_names) for f in free] : collect(1:nx)
    if length(free) < n
        yctrl = [findfirst(==(c), m.endo_names) for c in constraints.name]
        any(isnothing, yctrl) && throw(BackwardError("model_inversion: unknown constrained variable"))
        yfree = setdiff(1:n, yctrl)
    else
        yctrl, yfree = collect(1:n), Int[]
    end
    nyfree, nxfree = length(yfree), length(xfree)
    Jid = vcat(n .+ yfree, 3n .+ xfree)
    o, algo = _bwd_options(ws)
    static && (algo = 4)
    ss = let s = get(ws.oo_, "steady_state", nothing); s isa AbstractArray && length(s) == n ? Float64.(vec(s)) : zeros(n) end
    off = static ? 0 : 1
    Y = fill(NaN, n, T + off)
    if !static
        (initialconditions isa MDseries) || throw(BackwardError("model_inversion: Third input argument must be a dseries object!"))
        k0 = findfirst(==(crange.time[1] - 1), initialconditions.dates.time)
        k0 === nothing && throw(BackwardError("model_inversion: the initial conditions do not cover the period before the constraints"))
        for (i, nm) in enumerate(m.endo_names)
            j = findfirst(==(nm), initialconditions.name)
            j === nothing || (Y[i, 1] = initialconditions.data[k0, j])
        end
    end
    for (i, c) in enumerate(yctrl)
        Y[c, off+1:end] = constraints.data[:, i]
    end
    for t in 1:T
        ity = t + off
        ycur = Y[yctrl, ity]
        ylag = static ? zeros(n) : Y[:, ity-1]
        xrow = X[rows[t], :]
        z0 = vcat(static ? Y[yfree, ity] : Y[yfree, ity-1], zeros(nxfree))
        build(z) = begin
            y = vcat(ylag, zeros(2n))
            y[n .+ yctrl] = ycur
            nyfree > 0 && (y[n .+ yfree] = z[1:nyfree])
            x = copy(xrow); x[xfree] = z[nyfree+1:end]
            y, x
        end
        fun = z -> (let (y, x) = build(z); dynamic_resid(m, y, x, m.params, ss) end)
        jac = z -> (let (y, x) = build(z); dynamic_jac(m, y, x, m.params, ss)[:, Jid] end)
        r = try
            _dynare_solve(fun, jac, _bwd_repair_guess(ws, fun, jac, z0); tolf=o["dynatol.f"], tolx=o["dynatol.x"], maxit=o["simul.maxit"], rng=dynare_rng(ws), algo=algo, bugs=_optb(ws, "replicate_dynare_bugs", false), warn=msg -> warn_once(ws.model, msg), ilu=_steady_ilu(ws.model), flags=solve_flags(ws.model))
        catch e
            e isa Union{LinearAlgebra.SingularException,DomainError} || rethrow()
            (nothing, false)
        end
        r[2] || (get(ENV,"BWDBG","")=="1" && (zr=_bwd_repair_guess(ws, fun, jac, z0); println("F1=",fun(ones(length(z0))), " J1nan=", any(isnan, jac(ones(length(z0)))), " y=",build(ones(length(z0)))); println("FAIL t=$t zr=$zr fr=$(fun(zr)) r=$(r[1]) z0=$z0 f0=$(fun(z0)) ylag=$ylag xrow=$xrow yctrl=$yctrl yfree=$yfree xfree=$xfree"))); r[2] || throw(BackwardError(static ? "Enable to solve the system of equations" : "Nonlinear solver failed"))
        z = r[1]
        X[rows[t], xfree] = z[nyfree+1:end]
        nyfree > 0 && (Y[yfree, ity] = z[1:nyfree])
    end
    mk(data, names) = MDseries(data, names, copy(names), MDates(crange.freq, copy(crange.time)), fill("", length(names)), Pair{String,Vector{Any}}[])
    mk(Matrix(Y[:, off+1:end]'), copy(m.endo_names)), mk(X[rows, :], copy(m.exo_names))
end

"""
    _model_inversion_forward(ws, constraints, exogenousvariables, initialconditions)

`model_inversion.m` for a model with leads: for each period `p` of the constraints, a perfect foresight problem over the remaining periods
plus 25 extra ones in which only the first period has a controlled path (the constrained endogenous variables exogenized, the free
innovations endogenized; `perfect_foresight_solver_core` with `controlled_paths_by_period`); the solution of one problem is the starting
point of the next. Returns the endogenous and exogenous dseries over the constraint range preceded by `maximum_lag` periods.
"""
function _model_inversion_forward(ws::DynareWorkspace, constraints::MDseries, ex::MDseries, init)
    m = ws.model
    _apply_matlab_options!(ws)
    nx = m.n_exo
    lag, lead = Int(m.info["maximum_lag"]), Int(m.info["maximum_lead"])
    crange = constraints.dates; ndat = size(constraints.data, 1)
    ex.dates.freq == crange.freq || throw(BackwardError("model_inversion: frequencies differ"))
    rows = [findfirst(==(t), ex.dates.time) for t in crange.time]
    any(isnothing, rows) && throw(BackwardError("model_inversion: the exogenous dseries does not cover the range of the constraints"))
    free = [ex.name[j] for j in 1:length(ex.name) if all(isnan, ex.data[rows, j])]
    length(free) == size(constraints.data, 2) || throw(BackwardError("The number of instruments must be equal to the number of constrained variables!"))
    observed_flag = length(ex.name) > size(constraints.data, 2)
    xcols = [something(findfirst(==(nm), ex.name), 0) for nm in m.exo_names]
    any(==(0), xcols) && throw(BackwardError("model_inversion: exogenous variable missing in the second argument"))
    X = ex.data[:, xcols]
    o = _pfo_options(m, ws.options_, false)
    o["stack_solve_algo"] = 0; o["linear_approximation"] = false; o["endogenous_terminal_period"] = false
    extra = 25
    total = ndat + extra
    ss = Float64.(vec(get(ws.oo_, "steady_state", nothing) isa AbstractArray ? ws.oo_["steady_state"] : zeros(m.n_endo)))
    xss = let v = get(ws.oo_, "exo_steady_state", nothing); v isa AbstractArray && length(v) == nx ? Float64.(vec(v)) : zeros(nx) end
    endo_simul = repeat(ss, 1, lag + total + lead)
    exo_simul = repeat(xss, 1, lag + total + lead)         # n_exo x time (Dynare's exo_simul transposed)
    init isa MDseries || throw(BackwardError("model_inversion: Third input argument must be a dseries object!"))
    k0 = findfirst(==(crange.time[1] - lag), init.dates.time)
    (k0 === nothing || k0 + ndat + lag - 1 > length(init.dates.time)) && throw(BackwardError("dseries::subsref: Indices are out of bounds!"))
    nob = ndat + lag
    for (j, nm) in enumerate(init.name)
        col = init.data[k0:k0+nob-1, j]
        iy = findfirst(==(nm), m.endo_names)
        if iy !== nothing
            endo_simul[iy, 1:nob] = col
        else
            ix = findfirst(==(nm), m.exo_names)
            ix !== nothing && lag > 0 && (exo_simul[ix, 1:lag] = col[1:lag])
        end
    end
    iyc = [findfirst(==(c), m.endo_names) for c in constraints.name]
    any(isnothing, iyc) && throw(BackwardError("model_inversion: unknown constrained variable"))
    ixf = [findfirst(==(f), m.exo_names) for f in free]
    observed = observed_flag ? [j for j in 1:nx if !(m.exo_names[j] in free)] : Int[]
    params = m.params
    for p in 1:ndat
        periods = total - p + 1
        for j in observed
            exo_simul[j, p+lag] = X[rows[p], j]
        end
        cp = [PFCP() for _ in 1:periods]
        for i in eachindex(iyc)
            push!(cp[1].exo_ids, iyc[i]); push!(cp[1].endo_ids, ixf[i]); push!(cp[1].values, constraints.data[p, i]); push!(cp[1].learnt_in, 1)
        end
        endo_tmp = endo_simul[:, p:end]; exo_tmp = exo_simul[:, p:end]
        sim = PFSim(m, params, o, endo_tmp, exo_tmp, ss, xss, nothing, nothing, false)
        sim.cp = cp
        y, ok, _, _ = try
            _pf_core(sim, endo_tmp, exo_tmp, ss, xss, periods, cp)
        catch e
            e isa PerfectForesightError && throw(BackwardError(e.msg))
            rethrow()
        end
        ok || throw(BackwardError("model_inversion: inversion failure in period $p"))
        endo_simul[:, p:end] = y
        exo_simul[:, p:end] = exo_tmp
    end
    times = [crange.time[1] - lag + k for k in 0:nob-1]
    mk(data, names) = MDseries(data, names, copy(names), MDates(crange.freq, times), fill("", length(names)), Pair{String,Vector{Any}}[])
    mk(Matrix(endo_simul[:, 1:nob]'), copy(m.endo_names)), mk(Matrix(exo_simul[:, 1:nob]'), copy(m.exo_names))
end

bi!("model_inversion") do I, a, nout
    length(a) == 6 || merr("model_inversion: This routine require six input arguments!")
    a[1] isa MDseries || merr("model_inversion: First input argument must be a dseries object!")
    a[2] isa MDseries || merr("model_inversion: Second input argument must be a dseries object!")
    ws = _pfo_ws(I)
    try
        r = model_inversion(ws, a[1], a[2], a[3])
        Any[r[1], r[2]][1:max(nout, 1)]
    catch e
        e isa BackwardError && merr(e.msg)
        rethrow()
    end
end
bi!("set_historical_values") do I, a, nout
    length(a) == 2 || merr("set_historical_values: two arguments expected")
    ws = _pfo_ws(I)
    ds = a[1]
    ds isa MDseries || merr("set_historical_values: the first argument must be a dseries (got $(typeof(ds)) $(ds isa JDyn.Tainted ? ds.why : ""))")
    try
        set_historical_values(ws, ds, a[2])
    catch e
        e isa BackwardError && merr(e.msg)
        rethrow()
    end
    Any[]
end

# dates of an N-row simulation that starts at `init`
_bwd_dates(init::Union{Nothing,MDseries}, N) = init === nothing || isempty(init.dates.time) ? MDates(1, collect(1.0:N)) :
    MDates(init.dates.freq, init.dates.time[1] .+ collect(0.0:N-1))
_with_dates(d::MDseries, dts::MDates) = (d.dates = dts; d)
_bwd_cellstrs(x, what) = x isa Cell ? String[x.items[i] isa AbstractString ? String(x.items[i]) : merr("$what: cell of strings expected") for i in eachindex(x.items)] :
                     merr("$what has to be a cell of strings")

bi!("backward_model_irf") do I, a, nout
    length(a) >= 3 || merr("backward_model_irf: not enough input arguments")
    ws = _pfo_ws(I)
    init = a[1] isa MDseries && !isempty(a[1].data) ? a[1] : nothing
    (init === nothing && !(a[1] isa AbstractMatrix && isempty(a[1])) && !(a[1] isa MDseries)) && merr("backward_model_irf: first argument must be a dseries or []")
    base = a[2] isa MDseries && !isempty(a[2].data) ? a[2] : nothing
    shocks = a[3]
    shocks isa Cell || merr("Third input argument has to be a cell of string or dseries objects!")
    exo = ws.model.exo_names
    if all(x -> x isa AbstractString, shocks.items)
        list = Any[_bwd_cellstrs(shocks, "Third input argument")...]
    elseif all(x -> x isa MDseries, shocks.items)
        if init === nothing                  # irf.m: one period (1Y) with M_.endo_histval; the shocks start at 2Y or later
            h = ws.M_.endo_histval
            n = ws.model.n_endo
            (h isa AbstractArray && length(h) == n) || merr("Use histval block to set the initial condition.")
            nms = copy(ws.model.endo_names)
            init = MDseries(Matrix{Float64}(reshape(Float64.(vec(h)), 1, n)), nms, copy(nms), MDates(1, [1.0]), fill("", n), Pair{String,Vector{Any}}[])
        end
        list = Any[]
        for (i, d) in enumerate(shocks.items)
            all(in(exo), d.name) || merr("In experiment n°$i, some of the declared shocks are unknown!")
            at = Int.(d.dates.time .- init.dates.time[end])
            minimum(at) >= 1 || merr("In experiment n°$i, the shock period must follow the initial condition!")
            X = zeros(maximum(at), length(exo))
            for (j, nm) in enumerate(d.name), (l, t) in enumerate(at); X[t, findfirst(==(nm), exo)] += d.data[l, j]; end
            push!(list, "experiment_$i" => X)
        end
    else
        merr("Elements of third input argument must all be char arrays or dseries objects!")
    end
    vars = length(a) >= 4 && a[4] isa Cell ? _bwd_cellstrs(a[4], "Fourth input argument") : nothing
    periods = length(a) >= 5 && !(a[5] isa AbstractMatrix && isempty(a[5])) ? Int(round(scalar(a[5], "backward_model_irf"))) : 40
    length(a) >= 6 && !(a[6] isa AbstractMatrix && isempty(a[6])) && throw(Unsupported("backward_model_irf with a transformation", "feature"))
    dev, basel, lev = try
        backward_model_irf(ws, list; periods=periods, initialconditions=init, innovationbaseline=base, variables=vars, levels=true)
    catch e
        e isa BackwardError && merr(e.msg)
        rethrow()
    end
    S = MStruct(); L = MStruct()
    for sh in list
        sh = String(sh isa Pair ? first(sh) : sh)
        haskey(dev, sh) || continue
        S[sh] = _with_dates(dev[sh], _bwd_dates(init, size(dev[sh].data, 1)))
        L[sh] = _with_dates(lev[sh], _bwd_dates(init, size(lev[sh].data, 1)))
    end
    _with_dates(basel, _bwd_dates(init, size(basel.data, 1)))
    # irf.m: the endogenous variables merged with the second argument (nothing is added when that is empty)
    no = orig_endo_nbr(ws.model)
    basel = MDseries(basel.data[:, 1:no], basel.name[1:no], copy(basel.name[1:no]), basel.dates, fill("", no), Pair{String,Vector{Any}}[])
    base === nothing || (basel = ds_merge(basel, copy_ds(base)))
    Any[S, basel, L][1:max(nout, 1)]
end

bi!("backward_model_forecast") do I, a, nout
    length(a) >= 1 || merr("backward_model_forecast: not enough input arguments")
    ws = _pfo_ws(I)
    a[1] isa MDseries || merr("backward_model_forecast: the first argument must be a dseries")
    init = a[1]
    vars = length(a) >= 2 ? _bwd_cellstrs(a[2], "Second argument") : ws.model.endo_names
    periods = length(a) >= 3 ? Int(round(scalar(a[3], "backward_model_forecast"))) : 8
    unc = length(a) >= 4 ? truth(a[4]) : false
    r = try
        backward_model_forecast(ws, vars; periods=periods, initialconditions=init, withuncertainty=unc)
    catch e
        e isa BackwardError && merr(e.msg)
        rethrow()
    end
    mk(M) = MDseries(M, copy(vars), copy(vars), _bwd_dates(init, size(M, 1)), fill("", length(vars)), Pair{String,Vector{Any}}[])
    S = MStruct()
    S.pointforecast = mk(r.pointforecast)
    S.start = MDates(init.dates.freq, [init.dates.time[end] + 1])
    if unc
        S.meanforecast = mk(r.mean); S.medianforecast = mk(r.median); S.stdforecast = mk(r.std); S.lb = mk(r.lb); S.ub = mk(r.ub)
    end
    S
end

# `isoctave` is true in a workspace made with `dynare(...; random=:octave)` (the one that reproduces Octave's numbers), so that the
# branches of a .mod file for Octave (looser tolerances of the inversion tests, ...) are the ones Dynare's Octave run took.
BUILTINS["isoctave"] = (I, a, nout) -> ISOCTAVE[] || (try rng_kind(_pfo_ws(I).model) === :octave catch; false end)
