# MATLAB driver scripts that call Dynare: run_matlab("driver.m") / @run_matlab.
#
# The script runs in JDyn's MATLAB interpreter. `dynare model [options]` (command or function syntax) runs the .mod
# file with JDyn.dynare and then, as in MATLAB, leaves M_, options_, oo_ and the file's own MATLAB variables in the
# script's workspace, so later lines can post-process them. As in Dynare:
#   - without `noclearall`, the script's variables are cleared before the .mod file runs;
#   - with `noclearall`, they are visible to the .mod file's MATLAB lines (calibration computed in the script);
#   - `-Dname=value` and other preprocessor options are passed to the preprocessor.

# Variables a driver script hands to the .mod file it runs (`dynare ... noclearall`); read by ModSession (session.jl).
const _PRESET_VARS = Ref{Any}(nothing)
# Workspace variables that belong to Dynare's own structures: never handed from the script to a new run.
const _DYNARE_GLOBALS = Set(["M_", "options_", "oo_", "estim_params_", "bayestopt_", "dataset_", "dataset_info",
                             "estimation_info", "oo_recursive_", "ans"])
# Options of MATLAB's dynare command that only change MATLAB-side behaviour (logging, console, timing): accepted.
const _DRIVER_HARMLESS = Set(["nolog", "console", "nointeractive", "notime", "nowarn", "nopreprocessoroutput",
                              "nopathchange", "noemptylinemacro", "fast", "nograph"])

# The dynare() keywords of the current run_matlab call (plots, random, ...), used by the `dynare` builtin.
const _DRIVER_KW = Ref{Any}(nothing)

function _driver_dynare(I, a, nout)
    kw = _DRIVER_KW[]
    kw === nothing && throw(Unsupported("calling dynare from MATLAB code outside run_matlab", "function"))
    words = String[strip(String(x), ['\'', '"']) for x in a if x isa AbstractString]
    length(words) == length(a) && !isempty(words) || merr("dynare: arguments must be char arrays")
    name = words[1]
    isempty(splitext(name)[2]) && (name *= ".mod")
    path = isabspath(name) ? name : joinpath(something(I.dir, pwd()), name)
    isfile(path) || merr("dynare: can't open $(words[1])")
    noclear = false
    extra = String[]
    for w in words[2:end]
        if w == "noclearall"
            noclear = true
        elseif w in _DRIVER_HARMLESS
            continue
        elseif startswith(w, "-D") || startswith(w, "-I") || occursin('=', w) || w in ("nostrict", "savemacro",
                    "onlymacro", "linemacro", "notmpterms", "nolinemacro", "stochastic", "minimal_workspace",
                    "compute_xrefs", "transform_unary_ops", "onlyclearglobals", "debug")
            push!(extra, w)
        else
            throw(Unsupported("dynare option '$w' in a driver script", "function"))
        end
    end
    base = I.base.vars
    if noclear
        _PRESET_VARS[] = Dict{String,Any}(k => v for (k, v) in base if !(k in _DYNARE_GLOBALS))
    else
        empty!(base)                                    # Dynare's `clear all` before running the file
        empty!(I.globals)
        _PRESET_VARS[] = nothing
    end
    ws = try
        dynare(path; extra_args=vcat(extra, get(kw, :extra_args, String[])), (k => v for (k, v) in kw if !(k in (:extra_args, :_workspaces)))...)
    finally
        _PRESET_VARS[] = nothing
    end
    CURRENT[] = ws
    for (k, v) in ws.vars
        k in HOST_GLOBALS || (base[k] = v)
    end
    _driver_sync_out!(I, ws)
    for g in ("estim_params_", "bayestopt_")                   # Dynare's driver declares them global: [] unless an estimation filled them
        haskey(base, g) || haskey(I.globals, g) || (base[g] = zeros(0, 0))
    end
    push!(get!(() -> Any[], kw, :_workspaces), ws)
    nout > 0 && merr("dynare does not return a value")
    Any[]
end
bi!(_driver_dynare, "dynare")

"""
    run_matlab(script; variables=Dict(), mod=nothing, kw...) -> (vars, workspaces)

Run a MATLAB script that calls Dynare, such as a driver that calibrates, runs `dynare model noclearall` and then
post-processes `oo_`. The script runs in JDyn's MATLAB interpreter; each `dynare` call runs the `.mod` file with
[`dynare`](@ref) (keywords `kw...` such as `plots=true` or `random=:octave` are passed on) and leaves `M_`, `options_`,
`oo_` and the file's variables in the script's workspace, as in MATLAB. Without `noclearall` the script's variables
are cleared first, as Dynare does; with it they are visible to the `.mod` file's MATLAB lines. Code the interpreter
cannot follow stops with an error naming it.

MATLAB graphics (`figure`, `plot`, `subplot`, `hold`, `title`, `legend`, `print`, `saveas`, ...) in the script, in the
functions it calls and in the `.mod` file's MATLAB lines build a figure model; with Plots.jl loaded (`using Plots`) it is
drawn, and `print('-dpng', f)`, `saveas(gcf, f)` and `exportgraphics` write png, pdf, eps or svg files. `graphics` says what
happens to the figures: `:auto` (default: display them at `drawnow`/`pause`/the end of the script when the session is
interactive and Plots is loaded), `:display` (display even when not interactive), `:files` (only write the files that
`print`/`saveas` ask for), `:off` (no display, no files). Without Plots nothing is drawn and `print`/`saveas` refuse.

Returns the script's final variables (a `Dict`), the DynareWorkspace of each `dynare` call and `figures`, the figure
model of the script (`JDyn.GFigure`s). With `mod` (a module)
the variables are also defined there; `@run_matlab "driver.m"` does that in your session.
"""
function run_matlab(script::AbstractString; variables=Dict{String,Any}(), mod::Union{Nothing,Module}=nothing, graphics::Symbol=:auto, display::Union{Symbol,Bool}=:auto, kw...)
    path = abspath(script)
    _resolve_display(display)                                  # validates
    graphics === :auto && display !== :auto && (graphics = display === true ? :display : :files)
    isfile(path) || throw(ArgumentError("no file $script"))
    kwd = Dict{Symbol,Any}(kw)
    kwd[:_workspaces] = Any[]
    kwd[:display] = display
    old = _DRIVER_KW[]
    _DRIVER_KW[] = kwd
    figs = GFigure[]
    vars = try
        cd(dirname(path)) do
            I = Interp(dirname(path))
            merge!(I.base.vars, Dict{String,Any}(variables))
            body, funcs = mparse(read(path, String))
            I.base.funcs = funcs
            out, figs_ = _with_graphics(I, graphics) do
                try
                    exec_block(I, body, I.base)
                catch e
                    e isa ReturnSig || rethrow()
                end
                out = copy(I.base.vars)
                for nm in HOST_GLOBALS
                    haskey(I.globals, nm) && (out[nm] = I.globals[nm])
                end
                out
            end
            figs = figs_
            out
        end
    finally
        _DRIVER_KW[] = old
    end
    wss = kwd[:_workspaces]
    mod === nothing || _define_in(mod, vars)
    (vars=vars, workspaces=wss, figures=figs)
end

function _define_in(mod::Module, vars)
    for (k, v) in vars
        Base.isidentifier(k) || continue
        name = Symbol(k)
        if isdefined(mod, name) && !(k in ("M_", "options_", "oo_"))
            old = getfield(mod, name)
            (old isa Function || old isa Type || old isa Module || isconst(mod, name)) && continue
        end
        try
            Core.eval(mod, Expr(:global, Expr(:(=), name, QuoteNode(v))))
        catch
        end
    end
end

"""
    @run_matlab "driver.m" [kw...]

Run a MATLAB driver script with [`run_matlab`](@ref) and define its final variables (`M_`, `oo_`, `options_`,
anything the script computed) in your session, as after running the script in MATLAB.
"""
macro run_matlab(file, kws...)
    kwargs = [Expr(:kw, k.args[1], k.args[2]) for k in kws if k isa Expr && k.head == :(=)]
    esc(quote
        $JDynCore.run_matlab($file; mod=$__module__, $(kwargs...))
    end)
end

# ------------------------------------------------------------------------------------------------------------------
# Dynare commands called from the driver script after `dynare`: they act on the last workspace (CURRENT[]), after
# taking in edits the script made to M_ / options_ / oo_ (e.g. `M_.params(3) = 0.9;`), and hand the results back.

_in_driver(I) = I.session === nothing && _DRIVER_KW[] !== nothing && CURRENT[] !== nothing

function _driver_sync_in!(I, ws)
    for (nm, field) in (("M_", ws.M_), ("options_", ws.options_), ("oo_", ws.oo_))
        v = get(I.globals, nm, nothing)             # M_, options_, oo_ are globals of the base workspace (interp.jl)
        (v isa MStruct && v !== field) || continue
        for k in keys(v)
            x = v[k]
            # MATLAB scalars are 1x1 matrices: the interpreter hands back a Float64 for a one-element M_.params etc.
            (x isa Real && k in ("params", "Sigma_e", "H", "steady_state", "exo_steady_state")) && (x = fill(Float64(x), 1, 1))
            field[k] = x
        end
    end
end

function _driver_sync_out!(I, ws)
    for (nm, v) in (("M_", ws.M_), ("options_", ws.options_), ("oo_", ws.oo_))
        I.globals[nm] = v
        delete!(I.base.vars, nm)
    end
end

_driver_varlist(x) = x isa AbstractString ? (isempty(x) ? String[] : [String(x)]) :
                     x isa Cell ? String[String(s) for s in x.items] :
                     x isa AbstractArray ? String[String(s) for s in vec(x)] : String[]

let f0 = BUILTINS["set_param_value"]
    bi!("set_param_value") do I, a, nout
        _in_driver(I) || return f0(I, a, nout)
        _nargs(a, 2, 2, "set_param_value")
        ws = CURRENT[]
        _driver_sync_in!(I, ws)
        set_param_value!(ws, _str(a[1], "set_param_value"), Float64(only(a[2])))
        _driver_sync_out!(I, ws)
        I.base.vars[a[1]] = a[2]
        Any[]
    end
end

# [info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list) or stoch_simul(var_list)
bi!("stoch_simul") do I, a, nout
    indrv = _in_driver(I)
    # in the MATLAB lines of a .mod file run by dynare(): the workspace of that session (M_ and oo_ are its live structs)
    ws = indrv ? CURRENT[] : (I.host === nothing ? nothing : _pf_host_ws(I.host))
    ws === nothing && throw(Unsupported("unknown function or variable 'stoch_simul'", "function"))
    indrv && _driver_sync_in!(I, ws)
    if length(a) == 4
        for (x, field) in zip(a[1:3], (ws.M_, ws.options_, ws.oo_))
            x isa MStruct && x !== field && foreach(k -> (field[k] = x[k]), keys(x))
        end
        vl = _driver_varlist(a[4])
    elseif length(a) <= 1
        # Dynare 7.2's stoch_simul.m has the signature (M_, options_, oo_, var_list): called with one argument from a .mod file's
        # MATLAB lines it fails at its first use of options_ (tests/decision_rules/ar_qz_test.mod relies on that error inside a try);
        # the one-argument form is JDyn's MATLAB-driver convenience only
        indrv || merr("'options_' undefined")
        vl = isempty(a) ? String[] : _driver_varlist(a[1])
    else
        merr("stoch_simul: expected stoch_simul(var_list) or stoch_simul(M_, options_, oo_, var_list)")
    end
    delete!(ws.state, :stoch_simul_info)
    try
        if indrv
            kw = _DRIVER_KW[]
            stoch_simul!(ws, vl; plots=get(kw, :plots, nothing), display=get(kw, :display, nothing))
            _driver_sync_out!(I, ws)
        else
            _apply_matlab_options!(ws)
            stoch_simul!(ws, vl; plots=false, display=false)
        end
    catch e
        # stoch_simul.m: `if info(1); print_info(info, options_.noprint, options_); return; end`: print_info's error() is a MATLAB
        # error the .mod file's try/catch sees
        e isa Union{SteadyStateError,BlanchardKahnError} && merr(sprint(showerror, e))
        rethrow()
    end
    info = Float64(get(ws.state, :stoch_simul_info, 0))
    # under a .mod file the caller's M_ and options_ (the MATLAB lines' own copies) go back as they came, oo_ as a copy of the workspace's
    out = indrv ? Any[info, ws.oo_, ws.options_, ws.M_] :
          Any[info, deepcopy(ws.oo_), length(a) == 4 ? a[2] : ws.options_, length(a) == 4 ? a[1] : ws.M_]
    out[1:min(max(nout, 1), 4)]
end

# steady; (command) or [ys, params, info] = steady_(M_, options_, oo_)
bi!("steady") do I, a, nout
    _in_driver(I) || throw(Unsupported("unknown function or variable 'steady'", "function"))
    ws = CURRENT[]
    _driver_sync_in!(I, ws)
    steady!(ws)
    _driver_sync_out!(I, ws)
    Any[]
end
bi!("steady_") do I, a, nout
    _in_driver(I) || throw(Unsupported("unknown function or variable 'steady_'", "function"))
    ws = CURRENT[]
    _driver_sync_in!(I, ws)
    steady!(ws)
    _driver_sync_out!(I, ws)
    Any[ws.oo_.steady_state, ws.M_.params, 0.0][1:min(max(nout, 1), 3)]
end

# The other Dynare commands, under the names and signatures Dynare 7.2's generated driver uses for them
# (preprocessor/src/ComputingTasks.cc). The perfect-foresight, backward-model, extended-path and send_*_to_workspace
# functions already exist as builtins; they find the driver's workspace through `_pfo_ws` (pf_functions.jl).

# A builtin (or package function) that runs in a driver script and keeps whatever was registered before otherwise.
function _driver_cmd!(f, table::Dict, name)
    f0 = get(table, name, nothing)
    table[name] = function (I, a, nout)
        if !_in_driver(I)
            f0 === nothing && throw(Unsupported("unknown function or variable '$name'", "function"))
            return f0(I, a, nout)
        end
        ws = CURRENT[]
        _driver_sync_in!(I, ws)
        out = f(I, ws, a, nout)
        _driver_sync_out!(I, ws)
        out
    end
end
_plots_kw() = get(_DRIVER_KW[], :plots, nothing)
_display_kw() = get(_DRIVER_KW[], :display, nothing)
_firstn(v, nout) = v[1:min(max(nout, 1), length(v))]

# oo_recursive_ = dynare_estimation(var_list_)           (estimation; options from options_ and the .mod file)
_driver_cmd!(BUILTINS, "dynare_estimation") do I, ws, a, nout
    estimation!(ws, isempty(a) ? String[] : _driver_varlist(a[1]); plots=_plots_kw(), display=_display_kw())
    Any[get(ws.vars, "oo_recursive_", Cell(Any[], (0, 0)))]
end

# [oo_, M_, options_, bayestopt_] = evaluate_smoother('calibration', var_list_, M_, oo_, options_, bayestopt_, estim_params_)
_driver_cmd!(BUILTINS, "evaluate_smoother") do I, ws, a, nout
    isempty(a) && merr("evaluate_smoother: not enough input arguments")
    p = a[1]
    p isa AbstractString && p == "calibration" ||
        throw(Unsupported("evaluate_smoother at '$(p isa AbstractString ? p : "a parameter vector")' from a driver script (only 'calibration')", "function"))
    calib_smoother!(ws, length(a) >= 2 ? _driver_varlist(a[2]) : String[]; plots=_plots_kw(), display=_display_kw())
    nout > 4 && throw(Unsupported("evaluate_smoother with more than 4 outputs from a driver script", "function"))
    _firstn(Any[ws.oo_, ws.M_, ws.options_, get(ws.vars, "bayestopt_", MStruct())], nout)
end

# oo_.forecast = forecasts.run(var_list_, M_, options_, oo_, 'simul')
_driver_cmd!(PKG_FUNCS, "forecasts.run") do I, ws, a, nout
    length(a) >= 5 && a[5] isa AbstractString && a[5] != "simul" &&
        throw(Unsupported("forecasts.run with task '$(a[5])' from a driver script (only 'simul')", "function"))
    forecast!(ws, isempty(a) ? String[] : _driver_varlist(a[1]); plots=_plots_kw(), display=_display_kw())
    Any[ws.oo_.forecast]
end

# [eigenvalues_, result, info] = check(M_, options_, oo_)
_driver_cmd!(BUILTINS, "check") do I, ws, a, nout
    ok = try
        check!(ws); true
    catch e
        e isa BlanchardKahnError || rethrow()
        false
    end
    _firstn(Any[ws.oo_.dr.eigval, ok ? 1.0 : 0.0, ok ? 0.0 : 1.0], nout)
end

# oo_.planner_objective_value = evaluate_planner_objective(M_, options_, oo_)
_driver_cmd!(BUILTINS, "evaluate_planner_objective") do I, ws, a, nout
    evaluate_planner_objective!(ws)
    Any[ws.oo_.planner_objective_value]
end

# [info, oo_, options_, M_] = discretionary_policy(M_, options_, oo_, var_list_)
_driver_cmd!(BUILTINS, "discretionary_policy") do I, ws, a, nout
    discretionary_policy!(ws, length(a) >= 4 ? _driver_varlist(a[4]) : String[])
    _firstn(Any[0.0, ws.oo_, ws.options_, ws.M_], nout)
end

# [oo_.dr, oo_.occbin.simul] = occbin.solver(M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state)
_driver_cmd!(PKG_FUNCS, "occbin.solver") do I, ws, a, nout
    occbin_solver!(ws)
    _firstn(Any[ws.oo_.dr, ws.oo_.occbin.simul], nout)
end

# irfs = occbin.irf(M_, oo_, options_)
_driver_cmd!(PKG_FUNCS, "occbin.irf") do I, ws, a, nout
    Any[_occbin_irf_struct(_sync_model!(ws), ws.options_)]
end

# [dr, info, params] = resol(check_flag, M_, options_, dr_in, endo_steady_state, exo_steady_state, exo_det_steady_state)   (Dynare 7.2's
# stochastic_solver/resol.m). Solves at the current M_.params (edits are taken in) and returns the decision rules of options_.order without storing
# them: as in Dynare the caller assigns `oo_.dr = dr`. The steady state is recomputed at M_.params (the steady-state arguments are not used);
# with check_flag = 1 only dr.eigval is returned. info is 0, or [code penalty] for a failed Blanchard-Kahn condition (3 no stable solution,
# 4 indeterminacy, 5 rank condition, 1 other), as Dynare's.
_driver_cmd!(BUILTINS, "resol") do I, ws, a, nout
    length(a) >= 3 || merr("resol: not enough input arguments (check_flag, M_, options_, dr_in, endo_steady_state, exo_steady_state, exo_det_steady_state)")
    check_flag = Float64(only(a[1])) != 0
    m = _sync_model!(ws)
    order = _opti(ws, "order", 1)
    oo = MStruct()
    info = 0.0
    params = ws.M_.params
    try
        # resol.m converts ghx/ghu with options_.loglinear (stochastic_solvers.m) and keeps dr.ys in levels
        loglin = _optb(ws, "loglinear", false)
        sol = _with_options(() -> first_order(m; loglinear=loglin), ws, _SOLVE_KINDS)
        params = _col(sol.params)
        if check_flag
            oo.dr = MStruct()
            isempty(sol.eigenvalues) || (oo.dr.eigval = _eigcol(sol.eigenvalues))
        else
            pruning = _optb(ws, "pruning", false)
            kos = _optb(ws, "k_order_solver", false) || order >= 3
            _check_korder_varexo_det(ws, m, kos)
            dr, p = (order == 1 && !kos) ? (as_dr(sol), sol.params) :
                    (order == 2 && !kos) ? (d = second_order_dynare(m, sol); d["pruning"] = pruning; (d, d["params"])) :
                    (d = k_order(m; order=order, pruning=pruning); (d, d["params"]))
            (loglin && order == 1 && !kos) && (dr["ys"] = sol.steady_state)
            _store_dr!(oo, dr, m.n_endo; sol=sol, kos=kos)
            order == 2 && !kos && (oo.dr.fuu = _col(_dr_fuu(m, dr, sol.jacobian)))
            isempty(sol.eigenvalues) || (oo.dr.eigval = _eigcol(sol.eigenvalues))
        end
    catch e
        e isa BlanchardKahnError || rethrow()
        code = occursin("indeterminacy", e.msg) ? 4.0 : occursin("no stable", e.msg) ? 3.0 : occursin("rank", e.msg) ? 5.0 : 1.0
        info = isnan(e.penalty) ? code : [code e.penalty]
        oo.dr = MStruct()
        isempty(e.eigenvalues) || (oo.dr.eigval = _eigcol(e.eigenvalues))
    end
    _firstn(Any[oo.dr, info, params], nout)
end

# [info, oo_, options_, M_] = osr.run(M_, options_, oo_, var_list_, params)            (Dynare 7.2's +osr/run.m; the preprocessor writes this
# call for `osr`, with params = M_.osr.param_names). The legacy form with optim_weights (i_var, W) is not supported; weights come from the
# planner_objective / optim_weights of the .mod file.
_driver_cmd!(PKG_FUNCS, "osr.run") do I, ws, a, nout
    length(a) in (4, 5) || length(a) > 5 && throw(Unsupported("osr.run with i_var and W (the legacy optim_weights form) from a driver script", "function"))
    length(a) >= 4 || merr("osr.run: not enough input arguments")
    pn = length(a) >= 5 ? _driver_varlist(a[5]) : nothing
    osr!(ws, _driver_varlist(a[4]); param_names=pn === nothing || isempty(pn) ? nothing : pn)
    _firstn(Any[0.0, ws.oo_, ws.options_, ws.M_], nout)
end

# oo_.conditional_forecast = conditional_forecasts.run(M_, options_, oo_, bayestopt_, estim_params_, constrained_paths_, constrained_vars_, options_cond_fcst_)
# (Dynare 7.2's +conditional_forecasts/run.m, as the preprocessor calls it). constrained_vars_ are indices into M_.endo_names, constrained_paths_
# the m x p targets (NaN where unconstrained). The estimated parameters come from oo_ (parameter_set) and the model's estimated_params, not from
# the bayestopt_ / estim_params_ arguments; a numeric parameter_set (a parameter vector) is not supported.
_driver_cmd!(PKG_FUNCS, "conditional_forecasts.run") do I, ws, a, nout
    length(a) == 8 || merr("conditional_forecasts.run: expected (M_, options_, oo_, bayestopt_, estim_params_, constrained_paths, constrained_vars, options_cond_fcst)")
    m = ws.model
    ocf = a[8]
    ocf isa MStruct || merr("conditional_forecasts.run: options_cond_fcst must be a structure")
    P = Matrix{Float64}(farr(a[6]))
    idx = Int.(vec(farr(a[7])))
    all(1 .<= idx .<= m.n_endo) || merr("conditional_forecasts.run: constrained_vars out of range")
    size(P, 1) == length(idx) || merr("conditional_forecasts.run: constrained_paths has $(size(P, 1)) rows for $(length(idx)) constrained variables")
    opts = Dict{Symbol,Any}()
    for k in keys(ocf)
        v = ocf[k]
        if k == "controlled_varexo"
            opts[:controlled_varexo] = _driver_varlist(v)
        elseif k == "parameter_set"
            v isa AbstractString || throw(Unsupported("conditional_forecasts.run with a numeric parameter_set from a driver script", "function"))
            opts[:parameter_set] = String(v)
        elseif k in ("replic", "periods")
            opts[Symbol(k)] = Int(only(v))
        elseif k == "conditional_forecast" && v isa MStruct && haskey(v, "conf_sig")
            opts[:conf_sig] = Float64(only(v["conf_sig"]))
        else
            throw(Unsupported("conditional_forecasts.run: options_cond_fcst.$k from a driver script", "function"))
        end
    end
    conditional_forecast!(ws; paths=(String[m.endo_names[i] for i in idx], P), plots=false, opts...)
    Any[ws.oo_.conditional_forecast]
end
