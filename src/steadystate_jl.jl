# `<modname>_steadystate.jl` next to the .mod file: a Julia steady-state function.
#
# The file is `include`d once per Model into a fresh module (so it cannot clobber JDyn or Main) and must define
# `steadystate`, in either of two forms (chosen by the methods the file defines):
#
#   steadystate(ys, exo, M_, options_) -> (ys, params, check)     Dynare's MATLAB form (a `_steadystate.m` ports mechanically)
#   steadystate(model, params, exo)    -> ys  or  (ys, params)    JDyn's `steady_state_fn` form
#
# The MATLAB form gets what the interpreted `_steadystate.m` path gets (`SteadyStateFile` in matlab/session.jl): `ys` is
# the initial values in declaration order (all endogenous variables, auxiliary ones included), `exo` the exogenous steady
# state, `M_` / `options_` MATLAB-style structs (`M_.params`, `M_.param_names`, ...). The returned `params` replace the
# parameters. `check != 0` signals failure (a SteadyStateError, as the .m path). Both forms then go through the same
# post-processing as any `steady_state_fn` (auxiliary variables, shorter `ys`, returned parameters: `_steady_state`).

"`<model>_steadystate.jl` as a steady-state function: `f(model, params, exo) -> ys` or `(ys, params)`."
mutable struct SteadyStateJl
    path::String
    mod::Union{Nothing,Module}
    fn::Any
    form::Symbol                     # :matlab (ys, exo, M_, options_) or :jdyn (model, params, exo)
end
SteadyStateJl(path::AbstractString) = SteadyStateJl(String(path), nothing, nothing, :none)

"Line in `path` of the first stack frame inside that file, or nothing."
function _ssjl_line(path::AbstractString, bt)
    for fr in Base.stacktrace(bt)
        String(fr.file) == path && return fr.line
    end
    nothing
end

function _ssjl_error(f::SteadyStateJl, e, bt; what="")
    e isa SteadyStateError && return e
    file, line = f.path, nothing
    if e isa LoadError
        file, line, e = String(e.file), e.line, e.error
        e isa LoadError && ((file, line, e) = (String(e.file), e.line, e.error))
    else
        line = _ssjl_line(f.path, bt)
    end
    msg = e isa Base.Meta.ParseError ? sprint(showerror, e) : first(sprint(showerror, e), 400)
    SteadyStateError("$(basename(f.path))$(line === nothing ? "" : ", line $line")$(isempty(what) ? "" : " ($what)"): $msg" *
                     (file == f.path ? "" : " [in $file]"))
end

function _ssjl_load!(f::SteadyStateJl)
    f.mod === nothing || return f
    mod = Module(:SteadyStateFile)
    try
        Core.eval(mod, :(using LinearAlgebra))
        Base.include(mod, f.path)
    catch e
        throw(_ssjl_error(f, e, catch_backtrace(); what="while loading the file"))
    end
    Base.invokelatest(isdefined, mod, :steadystate) ||
        throw(SteadyStateError("$(basename(f.path)) must define a function `steadystate(ys, exo, M_, options_)` or `steadystate(model, params, exo)`"))
    fn = Base.invokelatest(getfield, mod, :steadystate)
    form = if Base.invokelatest(hasmethod, fn, Tuple{Vector{Float64},Vector{Float64},MStruct,MStruct})
        :matlab
    elseif Base.invokelatest(hasmethod, fn, Tuple{Model,Vector{Float64},Vector{Float64}})
        :jdyn
    else
        throw(SteadyStateError("$(basename(f.path)): `steadystate` has no method steadystate(ys, exo, M_, options_) or steadystate(model, params, exo)"))
    end
    f.mod, f.fn, f.form = mod, fn, form
    f
end

function (f::SteadyStateJl)(model, params, exo)
    _ssjl_load!(f)
    exo = Vector{Float64}(vec(exo))
    if f.form === :jdyn
        return try
            Base.invokelatest(f.fn, model, Vector{Float64}(params), exo)
        catch e
            throw(_ssjl_error(f, e, catch_backtrace()))
        end
    end
    # Dynare's form: the same M_ / options_ / ys the interpreted .m path builds
    host = Host(model; params=Vector{Float64}(params))
    host.readonly = true
    M_ = snapshot(host.M)
    options_ = snapshot(host.options)
    ys0 = Float64[get(model.initval, v, 0.0) for v in model.endo_names]
    out = try
        Base.invokelatest(f.fn, ys0, exo, M_, options_)
    catch e
        throw(_ssjl_error(f, e, catch_backtrace()))
    end
    (out isa Tuple && length(out) in (2, 3)) ||
        throw(SteadyStateError("$(basename(f.path)): steadystate(ys, exo, M_, options_) must return (ys, params, check)"))
    ys, new = out[1], out[2]
    check = length(out) == 3 ? out[3] : 0
    (check === nothing || check === false || (check isa Real && check == 0)) ||
        throw(SteadyStateError("$(basename(f.path)) signalled failure (check = $(check isa Real ? check : repr(check)))"))
    newv = new === nothing ? Vector{Float64}(params) : Vector{Float64}(vec(new))
    length(newv) == length(model.param_names) ||
        throw(SteadyStateError("$(basename(f.path)) returned $(length(newv)) parameters, the model has $(length(model.param_names))"))
    Vector{Float64}(vec(ys)), newv
end
