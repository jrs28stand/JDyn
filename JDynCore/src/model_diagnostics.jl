# The `model_diagnostics` command and the rank check of the perfect foresight solver's Jacobian. Ported from Dynare 7.2 (GPL-3.0-or-later):
# matlab/model_diagnostics.m, matlab/utilities/general/compute_nullspace.m, matlab/display_problematic_vars_Jacobian.m,
# matlab/test_for_deep_parameters_calibration.m and `check_Jacobian_for_singularity` of matlab/perfect-foresight-models/sim1.m, with pydyn's
# diagnostics.py as the guide. Both only print: nothing in oo_, M_ or options_ changes. `options_.jacobian_tolerance` is the tolerance of
# Octave's `rank` and `null` in them.

"options_.jacobian_tolerance (`nothing`: the default of `rank` and `null`)."
_jacobian_tolerance(m::Model) = (v = line_value(m, "jacobian_tolerance", nothing); v === nothing ? nothing : Float64(scalar(v, "options_.jacobian_tolerance")))

_rank_tol(A, s, tol) = tol === nothing ? maximum(size(A)) * (isempty(s) ? 0.0 : s[1]) * eps(Float64) : tol
"Octave's `rank (A, tol)`; the number of rows when the singular values cannot be computed (the callers' `catch`)."
function octave_rank(A::Matrix{Float64}, tol=nothing)
    s = try octave_exact() ? osvdvals(A) : svdvals(A) catch; return size(A, 1); end
    count(>(_rank_tol(A, s, tol)), s)
end
"Octave's `null (A, tol)`."
function octave_null(A::Matrix{Float64}, tol=nothing)
    # null.m: `svd (A, 0)`, whose singular vectors of a multiple singular value differ from those of the full decomposition
    _, s, Vt = octave_exact() ? osvd_full(A; econ=size(A, 1) >= size(A, 2)) : (F = svd(A; full=true); (F.U, F.S, Matrix(F.Vt)))
    Z = permutedims(Vt[count(>(_rank_tol(A, s, tol)), s)+1:end, :])
    Z[abs.(Z).<eps(Float64)] .= 0.0
    Z
end
"The members of a collinear relation: the first threshold 10^-j at which the entries above it satisfy the relation."
function _collinear(v, product)
    k = Int[]
    for j in 1:10
        k = findall(x -> abs(x) > 10.0^-j, v)
        !isempty(k) && maximum(abs, product(k)) < 1e-6 && break
    end
    k
end
_diag_say(lines...) = _CONSOLE[] ? foreach(println, lines) : nothing

"""
`check_Jacobian_for_singularity` of sim1.m (`options_.simul.check_jacobian_singularity`): prints whether the stacked Jacobian has full rank and,
if not, the collinear variables and equations. Returns the rank.
"""
function check_jacobian_for_singularity(J::Matrix{Float64}, endo_names, tol=nothing)
    r = octave_rank(J, tol)
    n = length(endo_names)
    if r >= size(J, 1)
        _diag_say("sim1:  The Jacobian of the dynamic model has full rank.")
        return r
    end
    _diag_say("sim1:  The Jacobian of the dynamic model is singular",
              "sim1:  there is $(size(J, 2) - r) collinear relationships between the variables and the equations")
    ncol = octave_null(J, tol)
    for i in axes(ncol, 2)
        size(ncol, 2) > 1 && _diag_say("Relation $i")
        k = _collinear(view(ncol, :, i), k -> J[:, k] * ncol[k, i])
        _diag_say("Collinear variables:", (endo_names[mod1(q, n)] for q in k)...)
    end
    neq = octave_null(permutedims(J), tol)
    for i in axes(neq, 2)
        size(neq, 2) > 1 && _diag_say("Relation $i")
        k = _collinear(view(neq, :, i), k -> vec(neq[k, i]' * J[k, :]))
        _diag_say("Collinear equations", (@sprintf("Equation %5d, period %5d", mod1(q, n), (q - 1) ÷ n + 1) for q in k)...)
    end
    r
end

"The warnings of perfect_foresight_solver_core.m where `check_jacobian_singularity` is ignored."
function _pf_check_singularity_warnings(m::Model, o, has_lag::Bool, has_lead::Bool)
    o["simul.check_jacobian_singularity"] || return
    w(what) = warn_once(m, "perfect_foresight_solver: check_jacobian_singularity is not compatible with $what and will be ignored.")
    algo = o["lmmcp.status"] ? 7 : Int(o["stack_solve_algo"])
    if uses_block(m)
        w("the block model-option")
    elseif get(o, "linear", false) === true && algo == 0
        w("the linear model-option when stack_solve_algo=0")
    end
    uses_bytecode(m) && w("bytecode")
    o["linear_approximation"] && w("the linear_approximation option")
    o["lmmcp.status"] && w("the lmmcp option")
    has_lag && has_lead || w("purely backward or forward models")
    algo in (0, 2, 3, 8, 9, 10) ||
        warn_once(m, "perfect_foresight_solver: check_jacobian_singularity is only compatible with stack_solve_algo=[0,2,3,8,9,10] and will be ignored.")
    nothing
end

"The `name` tag of equation `i`."
function _equation_line(m::Model, i::Int)
    eqs = get(m.raw, "model", nothing)
    tag = eqs isa AbstractVector && i <= length(eqs) && eqs[i] isa AbstractDict ? get(get_or(eqs[i], "tags", Dict{String,Any}()), "name", "") : ""
    isempty(tag) ? "    Equation $i" : "    Equation $i: $tag"
end

"display_problematic_vars_Jacobian.m"
function _problematic_vars(m::Model, bad, ys, dynamic::Bool)
    out, n, no = String[""], m.n_endo, orig_endo_nbr(m)
    first_eq = Int(get(m.raw, "ramsey_orig_endo_nbr", 0))
    aux = Dict(Int(a["endo_index"]) => a for a in get_or(m.raw, "aux_vars", []))
    num(x) = _mfmt_g(x)
    for I in bad
        row, col = Tuple(I)
        head = row <= first_eq ? "Derivative of Auxiliary Equation $row" : "Derivative of Equation $(row - first_eq)"
        lag = ""
        if dynamic
            col > 3n + m.n_exo && continue
            if col > 3n
                push!(out, "$head with respect to  shock $(m.exo_names[col-3n]) ")
                continue
            end
            lag = ("lag of", "", "lead of")[(col - 1) ÷ n + 1]
            col = mod1(col, n)
        end
        a = col > no ? get(aux, col, nothing) : nothing
        if a !== nothing && a["type"] == 6
            push!(out, "$head with respect to $(dynamic ? lag * " of " : "")Lagrange multiplier of equation $(get(a, "eq_nbr", "")) (initial value: $(num(ys[col]))) ")
            continue
        end
        shown = a === nothing ? col : Int(get(a, "orig_index", col))
        push!(out, "$head with respect to $(dynamic ? lag * " Variable" : "Variable") $(m.endo_names[shown])  (initial value of $(m.endo_names[shown]): $(num(ys[shown]))) ")
    end
    c = "MODEL_DIAGNOSTICS: "
    push!(out, "", "$c  The problem most often occurs, because a variable with", "$c  exponent smaller than $(dynamic ? 0 : 1) has been initialized to 0. Taking the derivative",
          "$c  and evaluating it at the steady state then results in a division by 0.", "$c  If you are using model-local variables (# operator), check their values as well.")
    _diag_say(out...)
end
_mfmt_g(x) = _cfmt("%g", Float64(x))

"`model_diagnostics(M_, options_, oo_)`: prints what may be wrong with the model."
function model_diagnostics!(ws)
    m = ws.model
    say, bar = _diag_say, "="^80
    n = m.n_endo
    problem = false
    c = "MODEL_DIAGNOSTICS: "
    if is_ramsey(m)
        ni = length(ramsey_info(m).instruments)
        implied = ramsey_info(m).inst_nbr
        ni > 0 && ni != implied && @warn "You have specified $(ni > implied ? "more" : "fewer") steady state instruments than there are omitted equations. While there are use cases for this setup, it is rather unusual. Check whether this is desired."
        ni == 0 && _has_steady_file(m) && @warn "You have specified a steady state file, but not provided steady state instruments. In this case, you typically need to make sure to provide all steady state values, including the ones for the planner's instrument(s)."
    end
    if _has_steady_file(m)
        for (nm, names, what) in (("ys", m.endo_names, "an endogenous variable"), ("ys", m.param_names, "a parameter"), ("M_", m.endo_names, "an endogenous variable"),
                                  ("M_", m.param_names, "a parameter"))
            nm in names || continue
            say("$(c)using the name $nm for $what will typically conflict with the internal naming in user-defined steady state files.")
            problem = true
        end
    end
    present = falses(n)
    for col in m.fns.g1_cols
        n < col <= 2n && (present[col-n] = true)
    end
    if !all(present)
        problem = true
        say("$(c)The following endogenous variables aren't present at the current period in the model:", m.endo_names[.!present]...)
    end
    nanp = [p for (p, v) in zip(m.param_names, m.params) if isnan(v)]
    if !isempty(nanp)                                      # test_for_deep_parameters_calibration.m
        problem = true
        @warn "Some of the parameters have no value ($(join(nanp, ", "))) when using model_diagnostics. If these parameters are not initialized in a steadystate file or a steady_state_model-block, Dynare may not be able to solve the model. Note that simul, perfect_foresight_setup, and perfect_foresight_solver do not automatically call the steady state file."
    end
    x = exo_steady(m)
    if !isempty(m.occbin_constraints) && any(!iszero, x)
        say("$(c)OccBin was detected in conjunction with a non-zero steady state of the exogenous variables. That will usually create issues.")
        problem = true
    end
    kept = copy(m.params)
    ys, params, failed = try
        # evaluate_steady_state(oo_.steady_state, ...): from the stored steady state, in levels
        s = Float64.(vec(ws.oo_.steady_state))
        get(ws.state, :logged_ss, false) === true && (s = Float64[get(m.oo, v, 0.0) for v in m.endo_names])
        y, p = with_logger(() -> _with_options(() -> steady_state(m; guess=s), ws, _SOLVE_KINDS), NullLogger())
        y, p, false
    catch e
        e isa SteadyStateError || e isa OptimalPolicyError || rethrow()
        rec = get(m.cache, :steady_failed, nothing)
        rec !== nothing && rec[1] === e ? (rec[2], kept, true) : (Float64[], kept, true)
    finally
        m.params .= kept
        delete!(m.cache, :steady_failed)
    end
    if failed
        say("$(c)The steady state cannot be computed")
        any(isnan, ys) && say("$(c)Steady state contains NaNs")
        any(isinf, ys) && say("$(c)Steady state contains Inf")
        return nothing
    end
    tol = _jacobian_tolerance(m)
    function varlines(k)
        nm = m.endo_names[k]
        length(nm) > 5 ? ["    " * join(nm[i:min(i + 9, end)], ", ") for i in 1:10:length(nm)] : ["    " * v for v in nm]
    end
    function collinear_equations(title, J, eqs)
        neq = octave_null(permutedims(J), tol)
        for i in axes(neq, 2)
            k = _collinear(view(neq, :, i), k -> vec(neq[k, i]' * J[k, :]))
            say("", "--- $title: Collinear equations (relation $i of $(size(neq, 2))) ---", (_equation_line(m, eqs[q]) for q in k)...)
        end
        say("")
    end
    function collinear_variables(title, J, vars)
        ncol = octave_null(J, tol)
        for i in axes(ncol, 2)
            k = _collinear(view(ncol, :, i), k -> J[:, k] * ncol[k, i])
            say("", "--- $title: Collinear variables (relation $i of $(size(ncol, 2))) ---", varlines(vars[k])...)
        end
    end
    function not_finite(J, kind)
        bad = findall(!isfinite, J)
        isempty(bad) && return
        problem = true
        say("", "$(c)The Jacobian of the $kind model contains Inf or NaN. The problem arises from: ", "")
        _problematic_vars(m, bad, ys, kind == "dynamic")
    end
    # the static Jacobian (block by block under model(block): evaluated blocks have none)
    S = static_jac(m, ys, x, params)
    blocks = [(collect(1:n), collect(1:n))]
    if uses_block(m)
        st = bytecode_block_structure(m)["static"]["blocks"]
        blocks = [(Int.(b["equation"]), Int.(b["variable"])) for (_, b) in sort!(collect(st); by=first) if !(b["Simulation_Type"] in (1, 2))]
    end
    singular = false
    for (eqs, vars) in blocks
        J = S[eqs, vars]
        not_finite(J, "static")
        r = all(isfinite, J) ? octave_rank(J, tol) : size(J, 1)
        r < size(J, 1) || continue
        problem = singular = true
        say("", bar, "$(c)Singularity in Static Jacobian", bar, "The Jacobian of the static model is singular.",
            "There are $(size(J, 2) - r) collinear relationship(s) between the variables and the equations.")
        collinear_variables("Static Jacobian", J, vars)
        collinear_equations("Static Jacobian", J, eqs)
    end
    if singular
        ev = try
            sol = with_logger(() -> _with_options(() -> first_order(m; reduction=nothing), ws, _SOLVE_KINDS), NullLogger())
            sol.eigenvalues
        catch e
            e isa InterruptException && rethrow()
            e isa BlanchardKahnError ? e.eigenvalues : ComplexF64[]
        end
        any(z -> abs(abs(z) - 1) < 1e-6, ev) &&
            say("$c The singularity seems to be (partly) caused by the presence of a unit root", "$c as the absolute value of one eigenvalue is in the range of +-1e-6 to 1.",
                "$c If the model is actually supposed to feature unit root behavior, such a warning is expected,",
                "$c but you should nevertheless check whether there is an additional singularity problem.")
        say("$c The presence of a singularity problem typically indicates that there is one", "$c redundant equation entered in the model block, while another non-redundant equation",
            "$c is missing. The problem often derives from Walras Law.")
    end
    # the dynamic Jacobian
    yy = repeat(ys, 3)
    G = dynamic_jac(m, yy, x, params, ys)
    not_finite(G, "dynamic")
    finite = all(isfinite, G)
    r = finite ? octave_rank(G, tol) : n
    if r < n
        problem = true
        say("", bar, "$(c)Singularity in Dynamic Jacobian", bar, "The Jacobian of the dynamic model is singular.", "There are $(n - r) redundant equation(s) in the model.")
        collinear_equations("Dynamic Jacobian", G, 1:n)
    end
    C = G[:, n+1:2n]
    r = finite ? octave_rank(C, tol) : n
    if r < n
        problem = true
        say("", bar, "$(c)Singularity in Contemporaneous Dynamic Jacobian", bar, "The contemporaneous part of the Jacobian of the dynamic model is singular.",
            "There are $(n - r) collinear relationship(s) between the variables and the equations.")
        collinear_variables("Contemporaneous Dynamic Jacobian", C, 1:n)
        collinear_equations("Contemporaneous Dynamic Jacobian", C, 1:n)
    end
    if _opti(ws, "order", 2) >= 2 && m.fns.dyn_g2 !== nothing && !all(isfinite, dynamic_sparse_derivs(m, 2, yy, x, params, ys)[3])
        problem = true
        say("", "$(c)The Hessian of the dynamic model contains Inf or NaN.")
    end
    problem || say("$c No obvious problems with this mod-file were detected.")
    nothing
end
_has_steady_file(m::Model) = m.steady_state_file !== nothing || m.steady_state_model !== nothing || m.steady_state_fn !== nothing
