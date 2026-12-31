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
        for k in setdiff(copy(keys(field)), keys(v)); delete!(field, k); end        # the struct the script holds now, no more and no less
        for k in copy(keys(v))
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

# The other Dynare commands, under the names and signatures Dynare 7.2's generated driver uses for them
# (preprocessor/src/ComputingTasks.cc). The perfect-foresight, backward-model, extended-path and send_*_to_workspace
# functions already exist as builtins; they find the driver's workspace through `_pfo_ws` (pf_functions.jl). stoch_simul, check, steady,
# resol, evaluate_steady_state, discretionary_policy and osr.run are in matlab_commands.jl.

# A builtin (or package function) that runs in a driver script and keeps whatever was registered before otherwise.
function _driver_cmd!(f, table::Dict, name)
    f0 = get(table, name, nothing)
    table[name] = function (I, a, nout)
        if !_in_driver(I)
            f0 === nothing && throw(_unknown_function(name, a))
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
bi!("evaluate_smoother") do I, a, nout
    ws = _cmd_ws(I, "evaluate_smoother")
    isempty(a) && merr("evaluate_smoother: not enough input arguments")
    where_ = _in_driver(I) ? "from a driver script" : "from a MATLAB line"
    p = a[1]
    p isa AbstractString && p == "calibration" ||
        throw(Unsupported("evaluate_smoother at '$(p isa AbstractString ? p : "a parameter vector")' $where_ (only 'calibration')", "function"))
    nout > 4 && throw(Unsupported("evaluate_smoother with more than 4 outputs $where_", "function"))
    length(a) >= 5 || merr("evaluate_smoother: not enough input arguments")
    _in_driver(I) && _driver_sync_in!(I, ws)
    M, oo, O = _own(ws, a[3]), _own(ws, a[4]), _own(ws, a[5])
    out = _on_structs(I, ws, M, O, oo, "evaluate_smoother") do
        calib_smoother!(ws, _driver_varlist(a[2]); _cmd_plots(I)...)
        _firstn(Any[_oo_out(ws), _M_out(ws, M), _O_out(ws, O), get(ws.vars, "bayestopt_", MStruct())], nout)
    end
    _in_driver(I) && _driver_sync_out!(I, ws)
    out
end

# oo_.forecast = forecasts.run(var_list_, M_, options_, oo_, 'simul')
_driver_cmd!(PKG_FUNCS, "forecasts.run") do I, ws, a, nout
    length(a) >= 5 && a[5] isa AbstractString && a[5] != "simul" &&
        throw(Unsupported("forecasts.run with task '$(a[5])' from a driver script (only 'simul')", "function"))
    length(a) >= 4 || merr("Invalid call to forecasts.run")
    _on_structs(I, ws, _own(ws, a[2]), _own(ws, a[3]), _own(ws, a[4]), "forecasts.run") do
        forecast!(ws, _driver_varlist(a[1]); plots=_plots_kw(), display=_display_kw())
        Any[ws.oo_.forecast]
    end
end

# oo_.planner_objective_value = evaluate_planner_objective(M_, options_, oo_)
_driver_cmd!(BUILTINS, "evaluate_planner_objective") do I, ws, a, nout
    length(a) == 3 || merr("Invalid call to evaluate_planner_objective")
    _on_structs(I, ws, _own(ws, a[1]), _own(ws, a[2]), _own(ws, a[3]), "evaluate_planner_objective") do
        evaluate_planner_objective!(ws)
        Any[ws.oo_.planner_objective_value]
    end
end

# [oo_.dr, oo_.occbin.simul] = occbin.solver(M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state)
_driver_cmd!(PKG_FUNCS, "occbin.solver") do I, ws, a, nout
    length(a) == 6 || merr("Invalid call to occbin.solver")
    oo = clone(ws.oo_)
    oo["dr"] = a[3]; oo["steady_state"] = _col(vec(farr(a[4]))); oo["exo_steady_state"] = _col(vec(farr(a[5])))
    _on_structs(I, ws, _own(ws, a[1]), _own(ws, a[2]), oo, "occbin.solver") do
        occbin_solver!(ws)
        _firstn(Any[ws.oo_.dr, ws.oo_.occbin.simul], nout)
    end
end

# irfs = occbin.irf(M_, oo_, options_)
_driver_cmd!(PKG_FUNCS, "occbin.irf") do I, ws, a, nout
    length(a) == 3 || merr("Invalid call to occbin.irf")
    _on_structs(() -> Any[_occbin_irf_struct(_sync_model!(ws), ws.options_, ws.oo_)], I, ws, _own(ws, a[1]), _own(ws, a[3]), _own(ws, a[2]), "occbin.irf")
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
    _on_structs(I, ws, _own(ws, a[1]), _own(ws, a[2]), _own(ws, a[3]), "conditional_forecasts.run") do
        conditional_forecast!(ws; paths=(String[m.endo_names[i] for i in idx], P), plots=false, opts...)
        Any[ws.oo_.conditional_forecast]
    end
end
