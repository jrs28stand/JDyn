# Which options of each Dynare statement JDyn acts on: nothing is silently ignored.
#
# Every option the Dynare 7.2 preprocessor can emit for a statement (src/option_tables.jl, read from DynareBison.yy by
# tools/gen_option_policy.py) is in exactly one of three sets of `OPTION_SPECS[statement]`:
#   honoured: JDyn reads it and the results depend on it (tools/options_probe*.jl, the sweep, or review);
#   harmless: it cannot change a number or a field JDyn computes (printing, figures, the name of an output folder, an algorithm that
#             gives the same solution), with the reason in `HARMLESS_REASONS`;
#   refused:  Dynare acts on it and JDyn does not; `dynare()` stops with an error naming the statement and the option.
# An option in none of them (unknown to Dynare 7.2's grammar for that statement, e.g. from a later Dynare) is refused as well.
# Statements in `UNIMPLEMENTED_STATEMENTS` are not run at all (JDyn says so when one is reached); their options are not classified.
# The plain Model API warns (once) about refused options of the file's statements instead of stopping, since it may be used for the
# parts of the file JDyn supports.

include("option_tables.jl")

_num_of(v) = v isa Real ? Float64(v) : v isa AbstractString ? something(tryparse(Float64, strip(v)), NaN) :
             (v isa AbstractVector && length(v) == 1) ? _num_of(v[1]) : NaN
_at_most(limit) = v -> (x = _num_of(v); !isnan(x) && x <= limit)
_at_least(limit) = v -> (x = _num_of(v); !isnan(x) && x >= limit)

"fsolve_options = ('Display','iter','AutoScaling','on'): only options of fsolve that do not move its solution."
function _fsolve_options_harmless(v)
    toks = String[strip(t) for t in split(string(v), ",")]
    isodd(length(toks)) && return false
    names = String[]
    for t in toks[1:2:end]
        mt = match(r"^''(\w+)''$", t)
        mt === nothing && return false
        push!(names, mt.captures[1])
    end
    !isempty(names) && all(n -> n in ("Display", "AutoScaling", "Diagnostics", "FunValCheck", "OutputFcn", "PlotFcns"), names)
end

"""
Options refused unless their value cannot change the result. Dynare's defaults (default_option_values.m): a looser tolerance (or
fewer iterations) changes the stored solution (decision_rules/first_order/walsh.mod: cycle reduction at tol 1e-1 differs from QZ); at
the default or tighter, cycle and logarithmic reduction agree with QZ to 4e-15 (pydyn checked under Octave).
"""
const VALUE_OK = Dict{String,Function}(
    "fsolve_options" => _fsolve_options_harmless,
    "dr_cycle_reduction_tol" => _at_most(1e-7), "dr_cycle_reduction_maxiter" => _at_least(100),
    "dr_logarithmic_reduction_tol" => _at_most(1e-12), "dr_logarithmic_reduction_maxiter" => _at_least(100),
    # markowitz is read by the bytecode solvers only (mex/sources/bytecode: the pivot threshold of solve_algo=5); steady(solve_algo=5,
    # markowitz=50) moves Octave's steady state by 1.2e-13 (pydyn). `steady` honours it through the bytecode MEX file (src/bytecode.jl, `_promote!` below);
    # in the other statements any other value than the default is refused
    "markowitz" => (v -> (x = v isa Real ? Float64(v) : tryparse(Float64, string(v)); x !== nothing && x == 0.5)))
"lyapunov=fixed_point at its default tolerance is 1.6e-8 away from the doubling algorithm (pydyn, Octave): refused. doubling and square_root_solver agree to 6e-13."
const ALWAYS_REFUSED = ("lyapunov_fp", "lyapunov_fixed_point_tol")

const _REFUSAL_REASONS = (
    ("particle.", "particle filters need order=2 (nonlinear filters); at order 1 they have no meaning"),
    ("skewed_kalman.", "the skewed Kalman filter is not implemented"),
    ("irf_opt.", "generalised impulse responses (EM / analytical GIRF) are not implemented"),
    ("shock_decomp.", "this realtime shock decomposition option is not implemented"),
    ("posterior_importance_sampling.", "importance sampling of the posterior is not implemented"))
_reason(key) = (for (p, why) in _REFUSAL_REASONS; startswith(key, p) && return why; end; "JDyn does not implement it")

# the tables, with the value-aware options and the always-refused ones moved out of `harmless` (see above)
for (st, s) in collect(OPTION_SPECS)
    h, r = copy(s.harmless), copy(s.refused)
    for k in (ALWAYS_REFUSED..., keys(VALUE_OK)...)
        if k in h; delete!(h, k); push!(r, k); end
    end
    OPTION_SPECS[st] = (honoured=s.honoured, harmless=h, refused=r)
end

# options JDyn acts on now that the generated table lists as harmless or refused
function _promote!(st, ks)
    s = OPTION_SPECS[st]
    h, r, o = copy(s.harmless), copy(s.refused), copy(s.honoured)
    for k in ks
        delete!(h, k); delete!(r, k); push!(o, k)
    end
    OPTION_SPECS[st] = (honoured=o, harmless=h, refused=r)
end
_promote!("estimation", ["fast_kalman_filter", "conditional_likelihood.status", "convergence.geweke.geweke_interval", "convergence.geweke.taper_steps",
                         "convergence.rafterylewis.indicator", "convergence.rafterylewis.qrs", "convergence.brooksgelman.plotrows", "additional_optimizer_steps", "no_init_estimation_check_first_obs",
                         "lyapunov_db", "lyapunov_srs", "lyapunov_doubling_tol", "mh_initialize_from_previous_mcmc.status",
                         "mh_initialize_from_previous_mcmc.directory", "mh_initialize_from_previous_mcmc.record", "mh_initialize_from_previous_mcmc.prior"])

# markowitz changes the static solve of a bytecode model (the MEX file's solve_algo=5 Markowitz pivoting): src/bytecode.jl reads it
_promote!("steady", ["markowitz"])
# check(markowitz=...) too: options_.markowitz persists in options_ and resol.m's steady state of check reads it through the same MEX file
_promote!("check", ["markowitz"])
# stack_solve_algo = 2 / 3 on the stacked system (src/iter_solvers.jl) read these
for st in ("perfect_foresight_solver", "perfect_foresight_with_expectation_errors_solver")
    haskey(OPTION_SPECS, st) && _promote!(st, ["simul.iter_maxit", "simul.iter_tol", "simul.gmres_restart", "simul.preconditioner", "simul.block_diagonal_lu_maxlu",
                                               "simul.block_diagonal_lu_nlu", "simul.block_diagonal_lu_nperiods", "simul.block_diagonal_lu_relu"])
end

# dr=cycle_reduction / dr=logarithmic_reduction: stoch_simul solves with the ported reductions (src/reduction.jl); the other solving
# statements still use QZ, which is the same solution at Dynare's default tolerance or tighter (VALUE_OK above)
_promote!("stoch_simul", ["dr_cycle_reduction", "dr_cycle_reduction_tol", "dr_cycle_reduction_maxiter", "dr_logarithmic_reduction",
                          "dr_logarithmic_reduction_tol", "dr_logarithmic_reduction_maxiter"])

const _SOLVING_WITH_QZ = ("estimation", "osr", "ramsey_policy", "discretionary_policy")
"""
Message (or `nothing`) when options_ still holds `dr=cycle_reduction` / `logarithmic_reduction` settings of an earlier stoch_simul that
make Dynare's solution of this `statement` differ from JDyn's QZ one (a tolerance looser or fewer iterations than Dynare's defaults).
`get(name)` reads options_ (`nothing` if unset).
"""
function persisted_reduction_refusal(statement::AbstractString, get)
    statement in _SOLVING_WITH_QZ || return nothing
    for kind in ("cycle", "logarithmic")
        v = get("dr_$(kind)_reduction")
        (v === true || (v isa Real && v != 0)) || continue
        for key in ("dr_$(kind)_reduction_tol", "dr_$(kind)_reduction_maxiter")
            x = get(key)
            x === nothing && continue
            VALUE_OK[key](x) || return "options_.$key = $x (left by an earlier stoch_simul with dr=$(kind)_reduction) is looser than Dynare's default and Dynare's $statement would solve with it; JDyn solves with QZ here and refuses rather than differ"
        end
    end
    nothing
end

# prior_function / posterior_function (src/estimation_internals.jl)
OPTION_SPECS["prior_posterior_function"] = (honoured=Set(GRAMMAR_OPTIONS["prior_posterior_function"]), harmless=Set{String}(), refused=Set{String}())

"`:honoured`, `:harmless` or `:refused` for option `key` of `statement` (`nothing`: JDyn does not run that statement or it is not in the table)."
function classify_option(statement::AbstractString, key::AbstractString)
    s = get(OPTION_SPECS, statement, nothing)
    s === nothing && return nothing
    key in s.honoured && return :honoured
    (key in s.harmless || any(p -> startswith(key, p), keys(HARMLESS_PREFIXES))) && return :harmless
    :refused
end

_unset_value(v) = v === false || v == 0 && !(v isa AbstractString) || v === nothing || v == "false" || v == "0" || v == "" || (v isa AbstractVector && isempty(v))

"""
`[(option, reason)]` for the options of `statement` that JDyn does not act on (empty for a statement outside the table). A refused
option set to false/0 is the same as not set and is let through; `particle.*` options of `estimation` are honoured at order 2 only.
"""
function refused_options(statement::AbstractString, options)
    out = Tuple{String,String}[]
    options isa AbstractDict || return out
    haskey(OPTION_SPECS, statement) || return out
    for key in sort!(String.(collect(keys(options))))
        v = options[key]
        c = classify_option(statement, key)
        if c === :honoured && statement == "estimation" && (startswith(key, "particle.") || key == "pruning")
            o = _num_of(get(options, "order", 1))
            o == 2 && continue
            push!(out, (key, "particle filters belong to order=2 estimation; at order $(isnan(o) ? 1 : Int(o)) the option has no effect and is refused"))
        elseif c === :refused
            haskey(VALUE_OK, key) && VALUE_OK[key](v) && continue
            known = key in OPTION_SPECS[statement].refused
            if haskey(VALUE_OK, key)
                why = key == "fsolve_options" ? "fsolve options other than Display, AutoScaling, ... can move the solution" :
                      key == "markowitz" ? "markowitz is the pivot threshold of Dynare's bytecode sparse solver (solve_algo=5), which JDyn runs for steady only (steady(markowitz=...) with the bytecode option); in this statement the default value 0.5 is accepted" :
                      "JDyn solves with QZ; a value looser than Dynare's default would make Dynare's stored solution differ from it"
            elseif known
                why = _reason(key)
                _unset_value(v) && continue
            else
                why = "not an option of this statement in Dynare 7.2"
            end
            push!(out, (key, why))
        end
    end
    out
end

"Message refusing the statement because of its options (`nothing`: all of them are acted on)."
function option_policy_message(statement::AbstractString, options)
    bad = refused_options(statement, options)
    isempty(bad) && return nothing
    "JDyn does not act on " * join(["$k ($why)" for (k, why) in bad], ", ") * "; the $statement statement is refused rather than run without it"
end

"Plain Model API: warn (once per model) about the refused options of the file's statements; `dynare()` refuses the statement."
function warn_refused_options(m)
    bad = Dict{String,Set{String}}()
    for st in m.statements
        st isa AbstractDict || continue
        name = String(get(st, "statementName", ""))
        for (k, _) in refused_options(name, get(st, "options", nothing))
            push!(get!(bad, name, Set{String}()), k)
        end
    end
    for name in sort!(collect(keys(bad)))
        warn_once(m, "JDyn does not act on these $name options of the .mod file: $(join(sort!(collect(bad[name])), ", ")) (dynare() refuses the statement)")
    end
    bad
end
