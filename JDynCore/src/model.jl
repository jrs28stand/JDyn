# Model: symbols and calibration from the preprocessor's JSON, residuals and derivatives from the
# Julia code the preprocessor writes (language=julia), statements run by the MATLAB session.

struct ModelError <: Exception
    msg::String
    cause::Any          # the exception (e.g. a MatlabError raised by the file's own error()) this wraps, :dynare for an error() of Dynare's own code, or nothing
end
ModelError(msg::AbstractString) = ModelError(String(msg), nothing)
Base.showerror(io::IO, e::ModelError) = print(io, "ModelError: ", e.msg)

_prefs_file() = joinpath(first(DEPOT_PATH), "prefs", "JDyn.toml")

"Preprocessor path saved by `set_preprocessor`, or `nothing`."
function _saved_preprocessor()
    f = _prefs_file()
    isfile(f) || return nothing
    d = try; TOML.parsefile(f); catch; return nothing; end
    get(d, "preprocessor", nothing)
end

"""
    set_preprocessor(path)

Remember the Dynare 7.2 preprocessor (`dynare-preprocessor`, or `dynare-preprocessor.exe` in a Windows Dynare
install) for this and later Julia sessions. Saved in `~/.julia/prefs/JDyn.toml`.
"""
function set_preprocessor(path::AbstractString)
    isfile(path) || throw(ArgumentError("no file at $path"))
    f = _prefs_file()
    mkpath(dirname(f))
    d = isfile(f) ? TOML.parsefile(f) : Dict{String,Any}()
    d["preprocessor"] = abspath(path)
    open(io -> TOML.print(io, d), f, "w")
    return abspath(path)
end

# Dynare's Windows installer puts each version under C:\dynare\<version>; prefer 7.2, then the newest.
function _windows_dynare_preprocessor()
    Sys.iswindows() || return nothing
    for root in ("C:\\dynare", joinpath(get(ENV, "ProgramFiles", "C:\\Program Files"), "Dynare"))
        isdir(root) || continue
        vers = sort(filter(v -> isdir(joinpath(root, v)), readdir(root)); by=v -> (startswith(v, "7.2") ? 1 : 0, v), rev=true)
        for v in vers, sub in ("preprocessor", joinpath("matlab", "preprocessor64"), "bin", "")
            f = joinpath(root, v, sub, "dynare-preprocessor.exe")
            isfile(f) && return f
        end
    end
    return nothing
end

"""
Locate the Dynare 7.2 preprocessor: explicit path, \$DYNARE_PREPROCESSOR, the path saved by `set_preprocessor`,
`dynare-preprocessor` on the PATH, or (Windows) a Dynare install under `C:\\dynare`. In an interactive session it
asks for the path once if none is found, and saves the answer.
"""
function find_preprocessor(explicit=nothing)
    for cand in (explicit, get(ENV, "DYNARE_PREPROCESSOR", nothing), _saved_preprocessor(),
                 Sys.which("dynare-preprocessor"), _windows_dynare_preprocessor())
        (cand !== nothing && isfile(cand)) && return String(cand)
    end
    if isinteractive() && stdin isa Base.TTY
        println("JDyn needs Dynare 7.2's preprocessor (dynare-preprocessor", Sys.iswindows() ? ".exe" : "",
                "), which comes with a Dynare install.")
        print("Path to it (saved for later sessions; empty to cancel): ")
        ans = strip(strip(readline()), ['"', '\''])
        !isempty(ans) && isfile(ans) && return set_preprocessor(ans)
    end
    throw(ArgumentError("dynare-preprocessor not found. Point JDyn at the one in your Dynare 7.2 install once with " *
                        "`JDyn.set_preprocessor(path)` (saved for later sessions), or set DYNARE_PREPROCESSOR."))
end

"""
    run_preprocessor(modfile; preprocessor=nothing, output=nothing, extra_args=String[]) -> json_dir

Run the Dynare preprocessor on `modfile` (JSON and Julia output) and return the folder holding the JSON
files. `output="second"` or `"third"` asks for derivatives up to that order whatever the `.mod` file says.
"""
function run_preprocessor(modfile::AbstractString; preprocessor=nothing, output=nothing, extra_args=String[])
    if _PP_TIMER[] < 0                                  # timing hook off (the default): nothing is measured
        return _run_preprocessor(modfile; preprocessor=preprocessor, output=output, extra_args=extra_args)
    end
    t0 = time_ns()
    try
        return _run_preprocessor(modfile; preprocessor=preprocessor, output=output, extra_args=extra_args)
    finally
        _PP_TIMER[] += (time_ns() - t0) / 1e9
    end
end
"""
Timing hook for bench/tier2: `JDynCore._PP_TIMER[] = 0.0` switches it on (seconds spent in `run_preprocessor`, i.e. the
preprocessor run and the sidecar/MATLAB-output preparation, accumulate in it); a negative value (the default) switches it off.
"""
const _PP_TIMER = Ref(-1.0)

function _run_preprocessor(modfile::AbstractString; preprocessor=nothing, output=nothing, extra_args=String[])
    modfile = abspath(modfile)
    exe = find_preprocessor(preprocessor)
    args = [basename(modfile), "json=compute", "language=julia"]
    output !== nothing && push!(args, "output=$(output)")
    append!(args, extra_args)
    out = IOBuffer(); err = IOBuffer()
    proc = run(pipeline(ignorestatus(Cmd(`$exe $args`; dir=dirname(modfile))); stdout=out, stderr=err))
    name = splitext(basename(modfile))[1]
    # On Windows an assertion that fails ends the process with a code of its own (abort: 3), not by a signal
    # (its message goes to standard output there)
    asserted(p, from=(0, 0)) = process_signaled_(p) || (Sys.iswindows() && p.exitcode != 0 &&
                               any(((b, n),) -> occursin("Assertion failed", String(Vector{UInt8}(b.data[n+1:b.size]))), zip((out, err), from)))
    seen = (0, 0)
    if asserted(proc) && !any(startswith("params_derivs_order"), args)
        # the Julia output of the parameter derivatives stops on an assertion for a model with STEADY_STATE() (ExprNode.cc: ss_param_deriv is written
        # for MATLAB only), before the last files: once more without them; src/analytic_derivation.jl takes the MATLAB output instead
        seen = (out.size, err.size)
        proc = run(pipeline(ignorestatus(Cmd(`$exe $args params_derivs_order=0`; dir=dirname(modfile))); stdout=out, stderr=err))
    end
    # still a signal (heterogeneous agents: no Julia output either): the JSON files are there, and the model loader says what is not supported
    if proc.exitcode != 0 && !(Sys.iswindows() && asserted(proc, seen))
        msg = String(take!(out)) * "\n" * String(take!(err))
        if occursin("`use_dll` option is not compatible with Julia", msg)
            # use_dll only says how Dynare compiles the model under MATLAB: drop it and preprocess again
            _preprocess_without_use_dll(exe, modfile, name, args, extra_args)
        else
            occursin("bad_variant_access", msg) && occursin(r"\bmarkov_switching\b[^;]*\bduration\s*=\s*\[", _blank_comments_strings(read(modfile, String))) &&
                error("the preprocessor of Dynare 7.2 crashes on markov_switching(duration = [vector]) (std::bad_variant_access). Give one " *
                      "number and set the others in MATLAB lines after the statement: options_.ms.ms_chain(1).regime(2).duration = 4;")
            error("preprocessor failed:\n$msg")
        end
    end
    jd = joinpath(dirname(modfile), name, "model", "json")
    isfile(joinpath(jd, "modfile.json")) || error("no JSON output in $jd")
    _surprise_overwrite_sidecar(exe, modfile, extra_args, jd)
    _bvar_sidecar(exe, modfile, extra_args, jd)
    _svar_sidecar(exe, modfile, extra_args, jd)
    _heterogeneity_sidecar(exe, modfile, extra_args, jd)      # src/heterogeneity_host.jl: the agents' equations as MATLAB files
    _latex_prepare(exe, modfile, extra_args, jd)
    _semi_prepare(exe, modfile, extra_args, jd)       # src/pac.jl: MATLAB-mode output for var_model / pac_model / ... (a no-op otherwise)
    octave_exact() ? _octave_m_prepare(exe, modfile, extra_args, jd) : rm(joinpath(dirname(jd), "octave_m"); recursive=true, force=true)
    # the MATLAB-output model files are made later when a Dynare checkpoint needs Octave's complex evaluation (src/octave_mode.jl)
    _PP_ARGS[jd] = (exe, modfile, copy(extra_args))
    jd
end
"Did the process end by a signal (an assertion that failed: SIGABRT)? `sh` as a parent reports 128 + the signal."
process_signaled_(p::Base.Process) = p.termsignal != 0 || p.exitcode in (134, 139)

"""
The preprocessor options that still matter once the macros are expanded (exclude_eqs, include_eqs, nostrict, ...), for a second run on the expanded
file in the folder `tmp`; a file such an option names is copied there.
"""
function _args_after_macros(extra_args, modfile, tmp)
    out = String[]
    for a in extra_args
        (startswith(a, "-D") || startswith(a, "-I") || startswith(a, "savemacro") || a in ("onlymacro", "linemacro", "nolinemacro", "noemptylinemacro")) && continue
        startswith(a, "output=") || startswith(a, "language=") || startswith(a, "json=") ? continue : push!(out, String(a))
        v = split(a, '='; limit=2)
        if length(v) == 2 && v[1] in ("exclude_eqs", "include_eqs") && isfile(joinpath(dirname(modfile), v[2])) && !isabspath(v[2])
            mkpath(dirname(joinpath(tmp, v[2]))); cp(joinpath(dirname(modfile), v[2]), joinpath(tmp, v[2]); force=true)
        end
    end
    out
end

"How each JSON folder was preprocessed (preprocessor, .mod file, extra arguments): the MATLAB output can be made on demand."
const _PP_ARGS = Dict{String,Any}()


"""
The 7.2 preprocessor's JSON of `shocks(surprise, overwrite)` has no `overwrite` key (the MATLAB output does, `M_.surprise_shocks = [`
against `[ M_.surprise_shocks;`). Expand the macros (`onlymacro savemacro=`) and write the flag of every `shocks(...surprise...)` header,
in file order, to `surprise_overwrite.txt` next to modfile.json; `_read_modfile_json` puts it back into the statements.
"""
function _surprise_overwrite_sidecar(exe, modfile, extra_args, jd)
    sidecar = joinpath(jd, "surprise_overwrite.txt")
    rm(sidecar; force=true)
    hside = joinpath(jd, "homotopy_from_initval.txt")
    rm(hside; force=true)
    rside = joinpath(jd, "resampling_systematic.txt")
    rm(rside; force=true)
    try
        text = read(modfile, String)
        (occursin("surprise", text) || occursin("from_initval_to_endval", text) || occursin("resampling", text) || occursin("@#include", text)) || return
        tmp = mktempdir()
        try
            expanded = joinpath(tmp, "expanded.mod")
            out = IOBuffer(); err = IOBuffer()
            proc = run(pipeline(ignorestatus(Cmd(`$exe $(basename(modfile)) savemacro=$expanded onlymacro $extra_args`; dir=dirname(modfile)));
                                stdout=out, stderr=err))
            (proc.exitcode == 0 && isfile(expanded)) || return
            flags = Bool[]
            code = _blank_comments_strings(read(expanded, String))
            for mt in eachmatch(r"(?<![\w.])shocks\s*\(([^)]*)\)\s*;", code)            # also after another statement on the line
                opts = [strip(o) for o in split(mt.captures[1], ",")]
                "surprise" in opts && push!(flags, "overwrite" in opts)
            end
            isempty(flags) || write(sidecar, join(Int.(flags), "\n"))
            # homotopy_setup(from_initval_to_endval): the JSON has no key for the option either
            hflags = Bool[occursin("from_initval_to_endval", something(mt.captures[1], "")) for mt in eachmatch(r"(?m)(?<![\w.])homotopy_setup\s*(\([^)]*\))?\s*;", code)]
            any(hflags) && write(hside, join(Int.(hflags), "\n"))
            # estimation(resampling=systematic): the preprocessor writes nothing for it, neither in the JSON nor in the driver (`resampling-systematic-ignored`)
            rflags = Bool[occursin(r"\bresampling\s*=\s*systematic\b", something(mt.captures[1], "")) for mt in
                          eachmatch(r"(?<![\w.])estimation\s*(\((?:[^()]|\([^()]*\))*\))?[^;=()]*;", code)]
            any(rflags) && write(rside, join(Int.(rflags), "\n"))
        finally
            rm(tmp; recursive=true, force=true)
        end
    catch e
        @debug "surprise_overwrite sidecar not written" e
    end
    nothing
end

"""
Preprocess `modfile` without its `use_dll` option (which the preprocessor refuses with language=julia):
expand the macros, remove `use_dll` from the `model(...)` options and the `// --+ options: +--` line,
preprocess that text in a scratch folder, and move the output next to the original file.
"""
function _preprocess_without_use_dll(exe, modfile, name, args, extra_args)
    tmp = mktempdir()
    try
        expanded = joinpath(tmp, name * ".mod")
        out = IOBuffer(); err = IOBuffer()
        proc = run(pipeline(ignorestatus(Cmd(`$exe $(basename(modfile)) savemacro=$expanded onlymacro $extra_args`; dir=dirname(modfile)));
                            stdout=out, stderr=err))
        (proc.exitcode == 0 && isfile(expanded)) || error("preprocessor failed (macro expansion):\n$(String(take!(out)))\n$(String(take!(err)))")
        text = read(expanded, String)
        strip_opt(opts) = join(filter(o -> strip(o) != "use_dll", split(opts, ",")), ",")
        text = replace(text, r"\bmodel\s*\(([^()]*)\)" => m -> begin
            inner = strip_opt(match(r"\(([^()]*)\)", m).captures[1])
            isempty(strip(inner)) ? "model" : "model($inner)"
        end)
        text = replace(text, r"(--\+\s*options:[^\n]*?)\buse_dll\b" => s"\1")
        write(expanded, text)
        _args_after_macros(extra_args, modfile, tmp)                  # copies the files that exclude_eqs / include_eqs name
        out = IOBuffer(); err = IOBuffer()
        proc = run(pipeline(ignorestatus(Cmd(`$exe $args`; dir=tmp)); stdout=out, stderr=err))
        proc.exitcode == 0 || error("preprocessor failed:\n$(String(take!(out)))\n$(String(take!(err)))")
        dest = joinpath(dirname(modfile), name)
        rm(dest; recursive=true, force=true)
        mv(joinpath(tmp, name), dest)
    finally
        rm(tmp; recursive=true, force=true)
    end
end

# ---------------------------------------------------------------------- generated model functions
"Functions the preprocessor's Julia output refers to."
# Octave's scalar power, exp and log (glibc; src/octave_arith.jl) for Float64 operands, as in the preprocessor's .m files: defined in the
# model's module before its generated functions (the steady-state module has its own, SSM_NAMES)
# and glibc's elementary functions (src/glibc_math.jl: sin, cos, tan, asin, ..., atanh, expm1, log1p, cbrt) for Float64 arguments
const MODEL_ARITH_DEFS = let
    ex = quote
        ^(x::Union{Float64,Int}, y::Union{Float64,Int}) = $(GlobalRef(@__MODULE__, :_mpow))(Float64(x), Float64(y))
        ^(x, y) = $(Base.:^)(x, y)
        exp(x::Float64) = $(GlobalRef(@__MODULE__, :_mexp))(x)
        exp(x) = $(Base.exp)(x)
        log(x::Float64) = $(GlobalRef(@__MODULE__, :_mlog))(x)
        log(x) = $(Base.log)(x)
    end
    for nm in (:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh, :expm1, :log1p, :cbrt)
        push!(ex.args, :($nm(x::Float64) = $(GlobalRef(@__MODULE__, Symbol("_m", nm)))(x)))
        push!(ex.args, :($nm(x) = $(GlobalRef(Base, nm))(x)))
    end
    ex
end

const RUNTIME_DEFS = quote
    # MATLAB's max/min (used in Dynare's generated model files) ignore a NaN operand
    max(a::Real, b::Real) = isnan(a) ? b : isnan(b) ? a : (a > b ? a : b)
    min(a::Real, b::Real) = isnan(a) ? b : isnan(b) ? a : (a < b ? a : b)
    function get_power_deriv(x::Real, p::Real, k::Integer)
        if abs(x) < 1e-12 && p >= 0 && k > p && abs(p - round(p)) < 1e-12
            return 0.0
        end
        dxp = x^(p - k)
        for i in 0:k-1
            dxp *= p - i
        end
        dxp
    end
    normcdf(x::Real) = 0.5 * $(GlobalRef(@__MODULE__, :_merfc))(Float64(-x / sqrt(2.0)))
    # the 7.2 preprocessor's Julia output writes the three-argument forms as normcdf(mu, sigma, x)
    # (ExprNode.cc: "Julia API is normcdf(mu, sigma, x)"), not MATLAB's normcdf(x, mu, sigma)
    normcdf(mu::Real, sigma::Real, x::Real) = normcdf((x - mu) / sigma)
    # Octave's statistics package normpdf (stdnormal_pdf((x - mu) / sigma) / sigma, stdnormal_pdf(z) = (2*pi)^(-1/2) * exp(-z^2/2) in glibc's
    # pow and exp, the operation order of src/matlab/builtins.jl's normpdf)
    normpdf(x::Real) = $(GlobalRef(@__MODULE__, :_std_normpdf))(Float64(x))
    normpdf(mu::Real, sigma::Real, x::Real) = (isinf(mu) || !(sigma > 0) || !(sigma < Inf)) ? NaN : $(GlobalRef(@__MODULE__, :_std_normpdf))(Float64((x - mu) / sigma)) / sigma
    erf(x::Real) = $(GlobalRef(@__MODULE__, :_merf))(x)
    erfc(x::Real) = $(GlobalRef(@__MODULE__, :_merfc))(x)
    ln(x::Real) = log(x)
    cbrt(x::Real) = $(GlobalRef(@__MODULE__, :_mcbrt))(x)
end

Core.eval(_TapeFns, MODEL_ARITH_DEFS)            # src/tape.jl: the same functions for models that are not compiled
Core.eval(_TapeFns, RUNTIME_DEFS)

# While the package is precompiled (src/precompile.jl) a model may only be loaded into modules of the package itself:
# Core.eval into an anonymous module is refused then.
_generating() = ccall(:jl_generating_output, Cint, ()) == 1
module _WorkloadModel end
module _WorkloadModel2 end          # the second model of the workload (estimation step): same function names, so another module
const _WORKLOAD_LOADS = Ref(0)
# A package that runs a workload of its own on top of this one supplies a module it owns: evaluating into a
# module of another package while precompiling is lost (and warned about), so the wrapper's workload cannot use ours.
const _WORKLOAD_MODULE_OVERRIDE = Ref{Union{Module,Nothing}}(nothing)
_workload_module() = (ov = _WORKLOAD_MODULE_OVERRIDE[]; ov === nothing || return ov;
                      _WORKLOAD_LOADS[] += 1; _WORKLOAD_LOADS[] == 1 ? _WorkloadModel : _WorkloadModel2)
baremodule _WorkloadSSM end

# ---------------------------------------------------------------------- the steady_state_model module
# The preprocessor's Julia text of a steady_state_model block runs in a bare module: no Base, so a MATLAB function
# name that Julia also has cannot get Julia's meaning (round(2.5) is 3, mod(x, 0) is x) and one that only Julia has
# (exit, sleep, ...) is undefined, which sends the block to the interpreter (src/matlab), where it is unknown. What
# the module sees is listed here: the operators and types of the generated text, and MATLAB's functions.
_ssm_round(x::Real) = _mround(Float64(x))
_ssm_sign(x::Real) = (y = Float64(x); y == 0 ? 0.0 : _msign(y))
_ssm_mod(x::Real, y::Real) = _mmod1(Float64(x), Float64(y), false)
_ssm_rem(x::Real, y::Real) = _mmod1(Float64(x), Float64(y), true)
_ssm_pow(x::Real, y::Real) = _mpow(Float64(x), Float64(y))      # Octave's pow (glibc); a negative base with a fractional exponent: DomainError
_ssm_exp(x::Union{Float64,Integer}) = _mexp(Float64(x))
_ssm_exp(x) = Base.exp(x)
_ssm_log(x::Union{Float64,Integer}) = _mlog(Float64(x))
_ssm_log(x) = Base.log(x)
_ssm_periodic(f) = x -> (y = Float64(x); isinf(y) ? NaN : f(y))
_ssm_gamma(x::Real) = _mgamma(Float64(x))
_ssm_gammaln(x::Real) = _mgammaln(Float64(x))
_ssm_atan2(y::Real, x::Real) = _gatan2(Float64(y), Float64(x))
_ssm_fix(x::Real) = Base.trunc(Float64(x))

const SSM_NAMES = Dict{Symbol,Any}(
    # syntax the generated text uses
    :+ => Base.:+, :- => Base.:-, :* => Base.:*, :/ => Base.:/, :^ => _ssm_pow, :(:) => Base.:(:),
    :< => Base.:<, :> => Base.:>, :<= => Base.:<=, :>= => Base.:>=, :(==) => Base.:(==), :(!=) => Base.:(!=),
    :! => Base.:!, :Real => Base.Real, :Vector => Base.Vector, :Inf => Base.Inf, :NaN => Base.NaN, :pi => Base.pi,
    :Integer => Base.Integer, :Bool => Base.Bool, :Float64 => Base.Float64, :Int => Base.Int,
    # MATLAB functions: the same on real arguments in Julia (a complex result is a DomainError: the interpreter decides)
    :exp => _ssm_exp, :log => _ssm_log, :log10 => Base.log10, :log2 => Base.log2, :log1p => _mlog1p,
    :expm1 => _mexpm1, :sqrt => Base.sqrt, :cbrt => _mcbrt, :abs => Base.abs, :asin => _masin,
    :acos => _macos, :atan => _matan, :sinh => _msinh, :cosh => _mcosh, :tanh => _mtanh,
    :asinh => _masinh, :acosh => _macosh, :atanh => _matanh, :floor => Base.floor, :ceil => Base.ceil,
    :hypot => ((x, y) -> _ghypot(Float64(x), Float64(y))), :isnan => Base.isnan, :isinf => Base.isinf, :isfinite => Base.isfinite,
    # MATLAB's own semantics where Julia differs
    :round => _ssm_round, :fix => _ssm_fix, :sign => _ssm_sign, :mod => _ssm_mod, :rem => _ssm_rem,
    :sin => _ssm_periodic(_msin), :cos => _ssm_periodic(_mcos), :tan => _ssm_periodic(_mtan),
    :gamma => _ssm_gamma, :lgamma => _ssm_gammaln, :gammaln => _ssm_gammaln, :atan2 => _ssm_atan2,
    :power => _ssm_pow)

"A module with only what a steady_state_model block may use (see SSM_NAMES), the functions of RUNTIME_DEFS, and `helpers`."
function steady_state_module(helpers=Dict{String,Any}())
    _generating() && return _WorkloadSSM          # precompile workload: no steady_state_model block, nothing to define
    mod = Module(gensym(:JDynSSM), false, false)
    for (n, f) in SSM_NAMES
        Core.eval(mod, Expr(:const, Expr(:(=), n, QuoteNode(f))))
    end
    Core.eval(mod, :(macro inbounds(ex); return $(GlobalRef(Base, :esc))(ex); end))
    Core.eval(mod, RUNTIME_DEFS)                      # max, min (NaN operands ignored), normcdf, normpdf, erf, erfc, ln, cbrt
    for (name, f) in helpers
        Core.eval(mod, Expr(:const, Expr(:(=), Symbol(name), QuoteNode(f))))
    end
    mod
end
"Names the steady-state module defines itself: a helper function of the same name (it takes precedence in MATLAB) forces the interpreter."
const SSM_RESERVED = Set(vcat(string.(keys(SSM_NAMES)), ["max", "min", "normcdf", "normpdf", "erf", "erfc", "ln", "cbrt", "get_power_deriv", "steady_state!"]))

"Compiled residual and derivative functions of a model, with the sparse layout of the derivatives."
mutable struct ModelFunctions
    mod::Module
    dyn_resid::Function
    dyn_resid_tt::Function
    dyn_g1::Function
    dyn_g1_tt::Function
    dyn_g2::Union{Nothing,Function}
    dyn_g2_tt::Union{Nothing,Function}
    dyn_g3::Union{Nothing,Function}
    dyn_g3_tt::Union{Nothing,Function}
    sta_resid::Function
    sta_resid_tt::Function
    sta_g1::Function
    sta_g1_tt::Function
    steady_state::Union{Nothing,Function}
    dyn_tmp::Vector{Int}            # number of temporary terms per derivative order (cumulated in T)
    sta_tmp::Vector{Int}
    g1_rows::Vector{Int}            # dynamic Jacobian: entry k is at (g1_rows[k], g1_cols[k])
    g1_cols::Vector{Int}
    sg1_rows::Vector{Int}           # static Jacobian
    sg1_cols::Vector{Int}
    g2_idx::Matrix{Int}             # nnz x 3: (equation, column 1, column 2), each symmetric entry once
    g3_idx::Matrix{Int}             # nnz x 4
    hi::Dict{Int,Tuple{Function,Function,Matrix{Int}}}      # derivatives of order 4 and above: (G!, GTT!, indices nnz x order)
    byname::Dict{Symbol,ModelFunction}                      # the functions of src/tape.jl, which `mod` does not hold before they are compiled
end
"The generated function `name` (`SparseStaticG2!` ...), or nothing."
function model_function(f::ModelFunctions, name::Symbol)
    haskey(f.byname, name) && return f.byname[name]
    Base.invokelatest(isdefined, f.mod, name) ? Base.invokelatest(getfield, f.mod, name)::Function : nothing
end

function _csc_cols(colptr::Vector{Int})
    cols = Int[]
    for j in 1:length(colptr)-1
        append!(cols, fill(j, colptr[j+1] - colptr[j]))
    end
    cols
end

function _idx_matrix(v, k)
    isempty(v) && return zeros(Int, 0, k)
    M = zeros(Int, length(v), k)
    for (i, row) in enumerate(v)
        M[i, :] .= Int.(row)
    end
    M
end

"""
Rewrite chained comparisons `a < b < c` in the generated code as MATLAB evaluates them, `(a < b) < c`
(Julia would read `a < b && b < c`; the preprocessor prints MATLAB's left-associative chains unchanged).
"""
function _matlab_comparisons(ex)
    ex isa Expr || return ex
    args = map(_matlab_comparisons, ex.args)
    if ex.head == :comparison && length(args) > 3
        acc = Expr(:call, args[2], args[1], args[3])
        for i in 4:2:length(args)
            acc = Expr(:call, args[i], acc, args[i+1])
        end
        return acc
    end
    Expr(ex.head, args...)
end

"Whether the MATLAB output (Octave mode) and the Julia output have the same temporary terms, by their numbers, in the residuals and the Jacobian of `kind`."
function _same_temporary_terms(json_dir, jdir, files, kind)
    "Sparse$(kind)G2TT!.jl" in files || return true
    dir = joinpath(dirname(json_dir), "octave_m")
    isdir(dir) || return true
    last_(path, rx) = isfile(path) ? maximum(parse(Int, x[1]) for x in eachmatch(rx, read(path, String)); init=0) : -1
    all((("ResidTT", "resid_tt"), ("G1TT", "g1_tt"))) do (a, b)
        j = last_(joinpath(jdir, "Sparse$(kind)$(a)!.jl"), r"^\s*T\[(\d+)\] ="m)
        o = last_(joinpath(dir, "$(lowercase(kind))_$b.m"), r"^\s*T\((\d+)\) ="m)
        j < 0 || o < 0 || j == o
    end
end

"The model's modules (generated functions; steady_state_model block), whether the Octave-mode translation was missing, and the functions of src/tape.jl."
function _build_model_modules(json_dir, jdir, files, helpers, oct::Bool, mod_dir=dirname(dirname(dirname(json_dir))))
    mod = _generating() ? _workload_module() : Module(gensym(:JDynModel))
    Core.eval(mod, MODEL_ARITH_DEFS)
    Core.eval(mod, RUNTIME_DEFS)
    for (name, f) in helpers                          # MATLAB helper functions called in steady_state_model
        Core.eval(mod, :($(Symbol(name))(args...) = $(f)(args...)))
    end
    fns = Dict{Symbol,ModelFunction}()
    # external functions (src/external.jl) change the files that use them, which call functions of the others: all are compiled then
    tapes = !oct && TAPE_CALLS[] > 0 && !any(f -> endswith(f, ".jl") && f != "SteadyState2.jl" && _has_external(read(joinpath(jdir, f), String)), files)
    # Octave mode: the temporary terms come from the MATLAB output, and the higher derivatives of the Julia output go on from them. That needs the same
    # terms: with another derivation order (output=third) they are others, and the higher derivatives then get the Julia output's own.
    own_terms = String[k for k in (oct ? ("Dynamic", "Static") : ()) if !_same_temporary_terms(json_dir, jdir, files, k)]
    function external(text)                            # external functions (src/external.jl): their MATLAB-style lines are rewritten
        _has_external(text) || return text
        isdefined(mod, :_EXT) || _install_external!(mod, ExternalFunctions(helpers, mod_dir))
        _rewrite_external(text)
    end
    for k in own_terms, f in ("Sparse$(k)ResidTT!.jl", "Sparse$(k)G1TT!.jl")
        Base.include_string(_matlab_comparisons, mod, external(replace(read(joinpath(jdir, f), String), "Sparse$(k)" => "Own$(k)")), joinpath(jdir, f))
    end
    ssm_ok = !any(n -> n in SSM_RESERVED, keys(helpers))
    ssmod = steady_state_module(ssm_ok ? helpers : Dict{String,Any}())
    for f in files
        endswith(f, ".jl") || continue
        if f == "SteadyState2.jl"
            ssm_ok || continue
            # the steady_state_model block: the 7.2 preprocessor writes invalid Julia for a call with several
            # outputs ([ys_[1], kk, info] = f(...)); such a block is interpreted instead (steady.jl)
            try
                Base.include(_matlab_comparisons, ssmod, joinpath(jdir, f))
            catch e
                e isa LoadError || rethrow()
            end
            continue
        end
        path = joinpath(jdir, f)
        text = read(path, String)
        for k in own_terms
            startswith(f, "Sparse$(k)G2TT") && (text = replace(text, "Sparse$(k)G1TT!(" => "Own$(k)G1TT!("))
        end
        if _has_external(text)
            Base.include_string(_matlab_comparisons, mod, external(text), path)
        elseif tapes && _model_functions!(fns, _matlab_comparisons, mod, text, path)
            nothing                                    # compiled when they have been called often (src/tape.jl)
        else
            Base.include_string(_matlab_comparisons, mod, text, path)
        end
    end
    owarn = false
    if oct                                            # Octave mode: the residuals and Jacobians of the MATLAB output (src/octave_mode.jl)
        osrc = _octave_m_source(joinpath(dirname(json_dir), "octave_m"))
        if osrc === nothing
            owarn = true
        else
            Base.include_string(_matlab_comparisons, mod, osrc, joinpath(dirname(json_dir), "octave_m", "translated.jl"))
        end
    end
    _link_model_functions!(fns)
    mod, ssmod, owarn, fns
end

# ---------------------------------------------------------------------- in-process cache of compiled generated code
# Each model load evaluates the preprocessor's Julia output into a new module, and every generated function is then compiled on its first
# call (the largest cost of a warm `dynare()` call of a small model). The modules (and the planner objective's functions) are a function of
# the generated text alone, so they are kept, keyed by that text, and reused by a later load of the same text in the same process:
# parameters, steady state, options and every other input stay per run. `JDYN_MODEL_CACHE=<n>` (read at load; default 32, 0 turns it off)
# or `set_model_cache_size!(n)` bounds it to the n most recently used entries of each kind; `release!()` empties it.
const _MODEL_CACHE_LOCK = ReentrantLock()
const _MODEL_CACHE = Dict{Any,Tuple{Any,Int}}()          # key => (value, last use)
const _MODEL_CACHE_MAX = Ref{Int}(32)
const _MODEL_CACHE_CLOCK = Ref{Int}(0)
const _MODEL_CACHE_STATS = [0, 0]                         # hits, misses
function _init_model_cache!()
    v = strip(get(ENV, "JDYN_MODEL_CACHE", ""))
    n = isempty(v) ? 32 : something(tryparse(Int, v), 32)
    _MODEL_CACHE_MAX[] = max(n, 0)
    clear_model_cache!()
end

"""
    set_model_cache_size!(n) -> previous size

The most compiled models JDyn keeps in the session for reuse by later `dynare()` calls of the
same generated code (least recently used evicted first; the compiled functions of planner objectives are kept apart, up to 4n);
`0` turns the cache off. A smaller size evicts down to it at once. The
default is 32, or the environment variable `JDYN_MODEL_CACHE` when the package is loaded.
"""
function set_model_cache_size!(n::Integer)
    n >= 0 || throw(ArgumentError("the model cache size must be 0 (off) or positive"))
    lock(_MODEL_CACHE_LOCK) do
        prev = _MODEL_CACHE_MAX[]
        _MODEL_CACHE_MAX[] = Int(n)
        _model_cache_evict!(:model, Int(n)); _model_cache_evict!(:objective, 4 * Int(n))
        prev
    end
end
"The model cache's size limit (`set_model_cache_size!`) and its current number of entries, hits and misses."
model_cache_info() = lock(_MODEL_CACHE_LOCK) do
    (; size=_MODEL_CACHE_MAX[], models=count(k -> k[1] === :model, keys(_MODEL_CACHE)),
       objectives=count(k -> k[1] === :objective, keys(_MODEL_CACHE)), hits=_MODEL_CACHE_STATS[1], misses=_MODEL_CACHE_STATS[2])
end
"Forget the compiled models kept for reuse (`release!()` calls it)."
clear_model_cache!() = lock(_MODEL_CACHE_LOCK) do
    empty!(_MODEL_CACHE); _MODEL_CACHE_STATS .= 0
    nothing
end
function _model_cache_evict!(kind::Symbol, n::Int)
    while true
        ks = [k for k in keys(_MODEL_CACHE) if k[1] === kind]
        length(ks) <= n && return
        _, i = findmin(k -> _MODEL_CACHE[k][2], ks)
        delete!(_MODEL_CACHE, ks[i])
    end
end
_model_cache_on() = _MODEL_CACHE_MAX[] > 0 && !_generating()
# the cached value for `key` (a tuple whose first element is the kind, :model or :objective), or `build()`'s, which is kept
function _model_cache_get!(build, key::Tuple)
    _model_cache_on() || return build()
    lock(_MODEL_CACHE_LOCK) do
        _MODEL_CACHE_CLOCK[] += 1
        e = get(_MODEL_CACHE, key, nothing)
        if e !== nothing
            _MODEL_CACHE[key] = (e[1], _MODEL_CACHE_CLOCK[])
            _MODEL_CACHE_STATS[1] += 1
            return e[1]
        end
        v = build()
        _MODEL_CACHE_STATS[2] += 1
        _MODEL_CACHE_MAX[] > 0 || return v
        _MODEL_CACHE[key] = (v, _MODEL_CACHE_CLOCK[])
        _model_cache_evict!(key[1], key[1] === :objective ? 4 * _MODEL_CACHE_MAX[] : _MODEL_CACHE_MAX[])
        v
    end
end
# two independent 64-bit hashes of a list of strings (names and contents of the files that are compiled)
function _text_key(parts::Vector{String})
    h1 = UInt64(0x4a44796e4d6f6431); h2 = UInt64(0x9e3779b97f4a7c15)
    for p in parts
        h1 = hash(p, hash(ncodeunits(p), h1))
        h2 = hash(p, h2 ⊻ 0x5bd1e9955bd1e995) + 0x2545f4914f6cdd1d
    end
    (h1, h2)
end

function load_model_functions(json_dir::AbstractString, raw::Dict{String,Any}; helpers=Dict{String,Any}(), mod_dir=dirname(dirname(dirname(json_dir))))
    jdir = joinpath(dirname(json_dir), "julia")
    # a file without a model block (a BVAR alone, src/bvar.jl): the preprocessor writes no Julia files
    !isdir(jdir) && haskey(raw, "model") && isempty(raw["model"]) && return _no_model_functions()
    isdir(jdir) || throw(ModelError("no Julia output from the preprocessor in $jdir (run it with language=julia)"))
    files = readdir(jdir)
    oct = octave_exact() && !_generating()
    # what is compiled: the generated Julia files and, in Octave mode, the model's MATLAB files that are translated (src/octave_mode.jl);
    # MATLAB helper functions and external functions are run-time objects: such a model is not cached
    key = nothing
    if _model_cache_on() && isempty(helpers)
        parts = String["mode=" * (oct ? "octave" : "default")]
        cacheable = true
        for f in files
            endswith(f, ".jl") || continue
            text = read(joinpath(jdir, f), String)
            (f != "SteadyState2.jl" && _has_external(text)) && (cacheable = false; break)
            push!(parts, f, text)
        end
        if oct
            odir = joinpath(dirname(json_dir), "octave_m")
            for f in _OCTAVE_M_FILES
                p = joinpath(odir, f)
                push!(parts, f, isfile(p) ? read(p, String) : "\0missing")
            end
        end
        cacheable && (key = (:model, _text_key(parts)...))
    end
    mod, ssmod, owarn, fns = key === nothing ? _build_model_modules(json_dir, jdir, files, helpers, oct, mod_dir) :
                        _model_cache_get!(() -> _build_model_modules(json_dir, jdir, files, helpers, oct, mod_dir), key)
    owarn && @warn "Octave mode: the model's MATLAB functions are not available or not translatable; the Julia output is used (derivatives may differ from Dynare's in the last bits)"
    get(n, m=mod) = m === mod && haskey(fns, Symbol(n)) ? fns[Symbol(n)] : Base.invokelatest(isdefined, m, Symbol(n)) ? Base.invokelatest(getfield, m, Symbol(n)) : nothing
    req(n) = (f = get(n); f === nothing ? throw(ModelError("generated function $n is missing")) : f)
    dtmp = Int.(get_or(raw, "dynamic_tmp_nbr", [0, 0, 0, 0]))
    stmp = Int.(get_or(raw, "static_tmp_nbr", [0, 0, 0, 0]))
    g1r = Int.(raw["dynamic_g1_sparse_rowval"]); g1c = _csc_cols(Int.(raw["dynamic_g1_sparse_colptr"]))
    sg1r = Int.(raw["static_g1_sparse_rowval"]); sg1c = _csc_cols(Int.(raw["static_g1_sparse_colptr"]))
    ModelFunctions(mod, req("SparseDynamicResid!"), req("SparseDynamicResidTT!"), req("SparseDynamicG1!"),
                   req("SparseDynamicG1TT!"), get("SparseDynamicG2!"), get("SparseDynamicG2TT!"),
                   get("SparseDynamicG3!"), get("SparseDynamicG3TT!"),
                   req("SparseStaticResid!"), req("SparseStaticResidTT!"), req("SparseStaticG1!"), req("SparseStaticG1TT!"),
                   get("steady_state!", ssmod), dtmp, stmp, g1r, g1c, sg1r, sg1c,
                   _idx_matrix(get_or(raw, "dynamic_g2_sparse_indices", []), 3),
                   _idx_matrix(get_or(raw, "dynamic_g3_sparse_indices", []), 4),
                   _higher_derivs(raw, get), fns)
end

function _no_model_functions()
    none(args...) = nothing
    ModelFunctions(Module(:NoModel), none, none, none, none, nothing, nothing, nothing, nothing, none, none, none, none, nothing,
                   zeros(Int, 4), zeros(Int, 4), Int[], Int[], Int[], Int[], zeros(Int, 0, 3), zeros(Int, 0, 4),
                   Dict{Int,Tuple{Function,Function,Matrix{Int}}}(), Dict{Symbol,ModelFunction}())
end

"The preprocessor's derivatives of order 4 and above (written for `stoch_simul(order=k)`, `extended_path(hybrid=k)`: orders up to k)."
function _higher_derivs(raw, get)
    hi = Dict{Int,Tuple{Function,Function,Matrix{Int}}}()
    for k in 4:20
        g, tt = get("SparseDynamicG$(k)!"), get("SparseDynamicG$(k)TT!")
        (g === nothing || tt === nothing) && break
        hi[k] = (g, tt, _idx_matrix(get_or(raw, "dynamic_g$(k)_sparse_indices", []), k + 1))
    end
    hi
end
get_or(d, k, default) = haskey(d, k) && d[k] !== nothing ? d[k] : default

# ---------------------------------------------------------------------- the model
mutable struct Model
    json_dir::String
    mod_dir::String
    name::String
    raw::Dict{String,Any}
    endo_names::Vector{String}
    exo_names::Vector{String}
    param_names::Vector{String}
    ie::Dict{String,Int}
    ix::Dict{String,Int}
    ip::Dict{String,Int}
    n_endo::Int
    n_exo::Int
    lead_lag_incidence::Matrix{Int}
    info::Dict{String,Any}
    varobs::Vector{String}
    statements::Vector{Any}
    fns::ModelFunctions
    functions::Dict{String,Any}
    matlab_functions::Dict{String,Any}
    steady_state_model::Union{Nothing,Vector{Any}}     # (lhs, rhs) pairs; lhs a name or a vector of names
    ssm_compiled_ok::Bool
    steady_state_file::Union{Nothing,String}
    steady_state_fn::Any
    # calibration and statement data
    params::Vector{Float64}
    initval::Dict{String,Float64}
    endval::Dict{String,Float64}
    det_shocks::Vector{Tuple{Int,Int,Int,Float64}}
    Sigma_e::Matrix{Float64}
    measurement_errors::Dict{String,Float64}
    occbin_constraints::Vector{Any}
    options::Dict{String,Any}
    matlab_options::MStruct
    matlab_skipped::Vector{Any}
    unhandled_statements::Vector{String}
    oo::Dict{String,Float64}            # what Dynare holds in oo_.steady_state / oo_.exo_steady_state
    homotopy::Any
    n_surprise::Int
    warned::Set{String}
    max_deriv_order::Int
    session::Any
    cache::Dict{Symbol,Any}
end

"""
    Model(json_dir; functions=Dict(), steady_state_fn=nothing)

Load a model from the preprocessor output in `json_dir` (see `run_preprocessor`) and run its
statements (calibration, shocks, initval, ... and the MATLAB lines between them).

`functions` maps names of functions called in a `steady_state_model` block to Julia callables; they
take precedence over MATLAB function files next to the `.mod` file. `steady_state_fn(model, params, exo)`
replaces a `steady_state_model` block, a `_steadystate.jl` or a `_steadystate.m` file; it returns `ys` or `(ys, params)`.
Precedence: `steady_state_fn` keyword, then the `steady_state_model` block, then `<name>_steadystate.jl`, then `<name>_steadystate.m`.
"""
function Model(json_dir::AbstractString; functions=Dict{String,Any}(), steady_state_fn=nothing, on_command=nothing, mod_dir=nothing)
    json_dir = abspath(json_dir)
    mod_dir = mod_dir === nothing ? dirname(dirname(dirname(json_dir))) : abspath(mod_dir)      # `load` reads a private copy of the output
    name = basename(dirname(dirname(json_dir)))
    raw = _read_modfile_json(joinpath(json_dir, "modfile.json"))
    endo = String[d["name"] for d in raw["endogenous"]]
    exo = String[d["name"] for d in raw["exogenous"]]
    par = String[d["name"] for d in raw["parameters"]]
    info = raw["model_info"]
    n = length(endo)
    lli_raw = info["lead_lag_incidence"]
    lli = isempty(lli_raw) ? zeros(Int, 0, 1) : reduce(vcat, [reshape(Int.(r), 1, :) for r in lli_raw])
    cols = Vector{Vector{Int}}()
    push!(cols, info["maximum_endo_lag"] > 0 ? lli[:, 1] : zeros(Int, n))
    push!(cols, lli[:, info["maximum_endo_lag"] > 0 ? 2 : 1])
    push!(cols, info["maximum_endo_lead"] > 0 ? lli[:, end] : zeros(Int, n))
    lead_lag = hcat(cols...)
    (info["maximum_endo_lag"] > 1 || info["maximum_endo_lead"] > 1) &&
        throw(ModelError("expected the preprocessor to reduce the model to one lead/lag"))
    ssm = nothing
    ssm_path = joinpath(json_dir, "steady_state_model.json")
    if isfile(ssm_path)
        js = JSON.parse(read(ssm_path, String); dicttype=Dict{String,Any})
        ssm = Any[(d["lhs"] isa AbstractVector ? String.(d["lhs"]) : String(d["lhs"]), String(d["rhs"])) for d in js["steady_state_model"]]
    end
    fnames = Dict{String,Any}(String(k) => v for (k, v) in functions)
    mfuns = Dict{String,Any}()
    if ssm !== nothing
        used = Set(m.match for m in eachmatch(r"[A-Za-z_]\w*", read(ssm_path, String)))
        mfuns = helper_functions(mod_dir, used, union(Set(keys(fnames)), Set(keys(BUILTINS))))
    end
    fns = try
        # heterogeneous agents: the preprocessor writes no Julia code; the equations are evaluated by src/heterogeneity.jl
        isempty(get_or(raw, "heterogeneity_dimension", [])) ? load_model_functions(json_dir, raw; helpers=fnames, mod_dir=mod_dir) :
            _no_model_functions()
    catch e
        e isa LoadError || rethrow()
        throw(ModelError("the preprocessor's Julia code for the model could not be loaded (a construct the Julia output does not support, such as external functions): " *
                         first(sprint(showerror, e.error), 200)))
    end
    ssfile = joinpath(mod_dir, name * "_steadystate.m")
    ssjl = joinpath(mod_dir, name * "_steadystate.jl")
    if isfile(ssjl)                                      # `<name>_steadystate.jl` (src/steadystate_jl.jl) takes the place of the .m file
        if isfile(ssfile) && ssm === nothing && steady_state_fn === nothing
            @warn "both $(basename(ssjl)) and $(basename(ssfile)) exist next to the .mod file: using $(basename(ssjl)) and ignoring $(basename(ssfile))"
        end
        ssfile = ssjl
    end
    m = Model(json_dir, mod_dir, name, raw, endo, exo, par,
              Dict(v => i for (i, v) in enumerate(endo)), Dict(v => i for (i, v) in enumerate(exo)),
              Dict(v => i for (i, v) in enumerate(par)), n, length(exo), lead_lag, info,
              String.(get_or(raw, "varobs", String[])), _expand_simul(get_or(raw, "statements", [])), fns,
              fnames, mfuns, ssm, isempty(mfuns), isfile(ssfile) ? ssfile : nothing, steady_state_fn,
              fill(NaN, length(par)), Dict{String,Float64}(), Dict{String,Float64}(), Tuple{Int,Int,Int,Float64}[],
              zeros(length(exo), length(exo)), Dict{String,Float64}(), Any[], Dict{String,Any}(), MStruct(), Any[],
              String[], Dict{String,Float64}(), nothing, 0, Set{String}(),
              1 + (fns.dyn_g2 !== nothing) + (fns.dyn_g3 !== nothing) + length(fns.hi),
              nothing, Dict{Symbol,Any}())
    _semi_init!(m)                                       # src/pac.jl: M_.var, M_.pac, ... of the preprocessor's MATLAB output
    _run_statements!(m; on_command=on_command)
    m
end

"""
    load(modfile; kwargs...) -> Model

Run the preprocessor on `modfile` and load the model (`Model(run_preprocessor(modfile))`). `extra_args` are
command-line options of the preprocessor (e.g. `["-DA=3"]` macro definitions, `"-I path"`), as in `dynare file -DA=3`.
"""
function load(modfile::AbstractString; preprocessor=nothing, output=nothing, extra_args=String[], kwargs...)
    modfile = abspath(modfile)
    folder, name = dirname(modfile), splitext(basename(modfile))[1]
    # The preprocessor writes to `<name>/model`, whichever process calls it: one run at a time in a folder, and each model reads its own copy
    priv = mktempdir(; prefix="jdyn_")
    try
        _with_folder_lock(joinpath(folder, "." * name * ".jdynlock")) do
            jd = run_preprocessor(modfile; preprocessor=preprocessor, output=output, extra_args=String.(extra_args))
            mkpath(joinpath(priv, name))
            cp(dirname(jd), joinpath(priv, name, "model"))
            own = joinpath(priv, name, "model", "json")
            haskey(_PP_ARGS, jd) && (_PP_ARGS[own] = pop!(_PP_ARGS, jd))
        end
    catch
        rm(priv; recursive=true, force=true)
        rethrow()
    end
    own = joinpath(priv, name, "model", "json")
    m = Model(own; mod_dir=folder, kwargs...)
    _keep_private_folder!(m, priv, own)
    m
end

"The private folders of the loaded models; a folder is deleted once its model is no longer in use (looked at when the next model is loaded)."
const _PRIVATE_FOLDERS = Tuple{WeakRef,String,String}[]
const _PRIVATE_LOCK = ReentrantLock()
function _keep_private_folder!(m, priv, jd)
    lock(_PRIVATE_LOCK) do
        gone = [i for (i, (r, _, _)) in enumerate(_PRIVATE_FOLDERS) if r.value === nothing]
        for i in gone
            _, d, j = _PRIVATE_FOLDERS[i]
            rm(d; recursive=true, force=true)
            delete!(_PP_ARGS, j)
        end
        deleteat!(_PRIVATE_FOLDERS, gone)
        push!(_PRIVATE_FOLDERS, (WeakRef(m), priv, jd))
    end
    nothing
end

"""
Run `f` while holding the lock file `path`, which other processes wait for. A lock left by a process of this machine that no longer runs, or
older than `stale` seconds, is taken over; in a folder that cannot be written `f` runs without a lock.
"""
function _with_folder_lock(f, path::AbstractString; stale::Real=300.0)
    mine = "$(getpid()) $(gethostname())"
    held = false
    while !held
        try
            io = Base.Filesystem.open(path, Base.Filesystem.JL_O_CREAT | Base.Filesystem.JL_O_EXCL | Base.Filesystem.JL_O_WRONLY, 0o644)
            write(io, mine); close(io)
            held = true
        catch e
            e isa Base.IOError || rethrow()
            isfile(path) || (e.code == Base.UV_EEXIST ? continue : break)
            owner = try; read(path, String); catch; ""; end
            age = try; time() - mtime(path); catch; 0.0; end
            pid = tryparse(Int32, String(first(split(owner * " ", " "))))
            dead = pid !== nothing && endswith(owner, " " * gethostname()) && pid != getpid() && ccall(:uv_kill, Cint, (Cint, Cint), pid, 0) == Base.UV_ESRCH
            if dead || age > stale
                (try; read(path, String); catch; ""; end) == owner && rm(path; force=true)
            else
                sleep(0.02 + 0.03 * rand(Random.RandomDevice()))
            end
        end
    end
    try
        f()
    finally
        held && rm(path; force=true)
    end
end

"""
Dynare 7.2's JSON has the BVAR statements without their number of lags (and `bvar_irf` without its identification): both are read from
the macro-expanded text (`bvar_arguments`, src/bvar.jl) into `bvar_arguments.txt` next to modfile.json.
"""
function _bvar_sidecar(exe, modfile, extra_args, jd)
    sidecar = joinpath(jd, "bvar_arguments.txt")
    rm(sidecar; force=true)
    text = read(modfile, String)
    (occursin("bvar_", text) || occursin("@#include", text)) || return
    tmp = mktempdir()
    try
        expanded = joinpath(tmp, "expanded.mod")
        proc = run(pipeline(ignorestatus(Cmd(`$exe $(basename(modfile)) savemacro=$expanded onlymacro $extra_args`; dir=dirname(modfile)));
                            stdout=IOBuffer(), stderr=IOBuffer()))
        (proc.exitcode == 0 && isfile(expanded)) || return
        args = bvar_arguments(read(expanded, String))
        isempty(args) || write(sidecar, join((join(a, "\t") for a in args), "\n"))
    finally
        rm(tmp; recursive=true, force=true)
    end
    nothing
end

"""
The JSON of `svar_identification` leaves out the lags of the restrictions: the lines that Dynare's driver has for the block are taken from
the preprocessor's MATLAB output (of the macro-expanded file, in a scratch folder) into `svar_identification.txt` next to modfile.json.
"""
function _svar_sidecar(exe, modfile, extra_args, jd)
    sidecar = joinpath(jd, "svar_identification.txt")
    rm(sidecar; force=true)
    text = read(modfile, String)
    (occursin("svar_identification", text) || occursin("@#include", text)) || return
    tmp = mktempdir()
    try
        expanded = joinpath(tmp, "expanded.mod")
        quiet(cmd) = run(pipeline(ignorestatus(cmd); stdout=IOBuffer(), stderr=IOBuffer()))
        proc = quiet(Cmd(`$exe $(basename(modfile)) savemacro=$expanded onlymacro $extra_args`; dir=dirname(modfile)))
        (proc.exitcode == 0 && isfile(expanded) && occursin("svar_identification", read(expanded, String))) || return
        quiet(Cmd(`$exe expanded.mod $(_args_after_macros(extra_args, modfile, tmp))`; dir=tmp))
        driver = joinpath(tmp, "+expanded", "driver.m")
        isfile(driver) || return
        lines = split(read(driver, String), '\n')
        at = findfirst(l -> startswith(l, "% SVAR IDENTIFICATION"), lines)
        at === nothing && return
        block = String[]
        for l in lines[at+2:end]
            occursin(r"^options_\.ms\.(?:upper_cholesky|lower_cholesky|constants_exclusion|Qi|Ri|nlags)\b", l) || break
            push!(block, rstrip(l))
        end
        isempty(block) || write(sidecar, join(block, "\n"))
    finally
        rm(tmp; recursive=true, force=true)
    end
    nothing
end

"Read modfile.json, repairing the invalid JSON the 7.2 preprocessor writes for a few statements."
function _read_modfile_json(path)
    raw = _read_modfile_json_text(path)
    side = joinpath(dirname(path), "bvar_arguments.txt")
    if isfile(side)
        args = [split(l, '\t') for l in split(read(side, String), '\n')]
        blocks = [st for st in get_or(raw, "statements", []) if startswith(get(st, "statementName", ""), "bvar_")]
        length(args) == length(blocks) && all(a[1] == st["statementName"] for (a, st) in zip(args, blocks)) ||
            throw(ModelError("the numbers of lags of the BVAR statements could not be matched to the statements of the file"))
        for (a, st) in zip(args, blocks)
            st["nlags"] = parse(Int, a[2])
            a[1] == "bvar_irf" && (st["identification"] = String(a[3]))
        end
    end
    side = joinpath(dirname(path), "svar_identification.txt")
    if isfile(side)
        lines = String.(split(read(side, String), '\n'))
        for st in get_or(raw, "statements", [])
            get(st, "statementName", "") == "svar_identification" && (st["driver_lines"] = lines)
        end
    end
    side = joinpath(dirname(path), "surprise_overwrite.txt")
    if isfile(side)
        flags = [l == "1" for l in split(strip(read(side, String)), "\n"; keepempty=false)]
        raw["surprise_overwrite_known"] = true
        blocks = [st for st in get_or(raw, "statements", []) if get(st, "statementName", "") == "shocks" && get(st, "surprise", false) == true]
        length(flags) == length(blocks) || throw(ModelError("shocks(surprise): the overwrite options could not be matched to the blocks of the file"))
        for (st, f) in zip(blocks, flags); st["overwrite"] = f; end
    end
    side = joinpath(dirname(path), "homotopy_from_initval.txt")
    if isfile(side)
        flags = [l == "1" for l in split(strip(read(side, String)), "\n"; keepempty=false)]
        blocks = [st for st in get_or(raw, "statements", []) if get(st, "statementName", "") == "homotopy"]
        length(flags) == length(blocks) || throw(ModelError("homotopy_setup: the from_initval_to_endval options could not be matched to the blocks of the file"))
        for (st, f) in zip(blocks, flags); st["from_initval_to_endval"] = f; end
    end
    side = joinpath(dirname(path), "resampling_systematic.txt")
    if isfile(side)
        flags = [l == "1" for l in split(strip(read(side, String)), "\n"; keepempty=false)]
        blocks = [st for st in get_or(raw, "statements", []) if get(st, "statementName", "") == "estimation"]
        length(flags) == length(blocks) || throw(ModelError("estimation(resampling=systematic): the option could not be matched to the statements of the file"))
        for (st, f) in zip(blocks, flags); f && (st["resampling_systematic"] = true); end
    end
    raw
end
function _read_modfile_json_text(path)
    text = read(path, String)
    try
        return JSON.parse(text; dicttype=Dict{String,Any})
    catch
    end
    text = replace(text, r"(\"dsge_var\":\s*)(-?Inf)\b" => s"\1\"\2\"")     # dsge_var=Inf
    # evaluate_planner_objective(periods=, drop=) is written with its options in front of the statement:
    #   ... }, \n, "options": {...}{"statementName": "evaluate_planner_objective"}   (same repair as pydyn)
    text = replace(text, r"\n\s*,\s*\"options\":\s*(\{[^{}]*\})\s*\{\"statementName\":\s*\"evaluate_planner_objective\"\}" =>
                         s"\n{\"statementName\": \"evaluate_planner_objective\", \"options\": \1}")
    text = replace(text, r"(\"period2\":\s*)\}(\d+)" => s"\1\2")
    text = replace(text, r"\"(lower_bound|upper_bound)\":\s*\((-[^)\"]*)\)" => s"\"\1\": \"\2\"")
    text = replace(text, r"\\(.)" => m -> (m[2] in "\"\\/bfnrtu") ? m : "\\\\" * m[2:2])
    text = replace(text, r"(\"period2\"\s*:\s*\"[^\"\n]*\")\"" => s"\1")
    text = replace(text, r"(\"period2\"\s*:\s*-?\d+)\"" => s"\1")            # shock_paths with integer periods
    # model_comparison: one object with a repeated "name" and "prior" for all the models
    text = replace(text, r"\"filename_list\":\s*\{([^{}]*)\}" => t -> "\"filename_list\": [" * join(("{" * mt[1] * ", " * mt[2] * "}"
        for mt in eachmatch(r"(\"name\":\s*\"[^\"\n]*\"),?\s*(\"prior\":\s*\"[^\"\n]*\")", t)), ", ") * "]")
    text = replace(text, r"(\"name\":\s*\"[^\"\n]*\")(\"prior\":)" => s"\1, \2")
    text = replace(text, r"(\"exo\d\":\s*)([A-Za-z_]\w*\")" => s"\1\"\2")
    text = replace(text, r"(\"[\w.]*colormap\":\s*)([A-Za-z_]\w*)(?=\s*[,}])" => s"\1\"\2\"")
    text = replace(text, r"([:\[,]\s*)\.(\d)" => s"\g<1>0.\2")
    text = replace(text, r"([:\[,]\s*)0+(\d+)(?=\s*[,\]}])" => s"\1\2")
    # a bare Inf inside a numeric option (sensitivity(threshold_redform = [0 Inf])). Not with `allownan`: it reads every whole number of the file as a Float64
    text = replace(text, r"([:\[,]\s*)(-?)Inf(?=\s*[,\]}])" => s"\1\"\2__Inf__\"")
    # the restrictions of markov_switching, repeated as an object without a name after the options: }, {{...}, {...}}}
    text = replace(text, r"(\"statementName\": \"markov_switching\", \"options\": \{[^{}]*\}), \{\{.*\}\}\}" => s"\1}")
    _json_inf(JSON.parse(text; dicttype=Dict{String,Any}))
end
_json_inf(x) = x == "__Inf__" ? Inf : x == "-__Inf__" ? -Inf : x
_json_inf(x::AbstractVector) = Any[_json_inf(v) for v in x]
function _json_inf(d::AbstractDict)
    for (k, v) in d; w = _json_inf(v); w === v || (d[k] = w); end
    d
end

orig_endo_nbr(m::Model) = Int(get_or(m.raw, "orig_endo_nbr", m.n_endo))
orig_endo_names(m::Model) = m.endo_names[1:orig_endo_nbr(m)]
aux_names(m::Model) = m.endo_names[orig_endo_nbr(m)+1:end]
param_dict(m::Model) = Dict(zip(m.param_names, m.params))

get_param(m::Model, name::AbstractString) = m.params[m.ip[name]]
"Counterpart of Dynare's `set_param_value`; takes effect at the next solve."
set_param!(m::Model, name::AbstractString, value::Real) = (m.params[m.ip[name]] = Float64(value); m)
"All-or-nothing: every name is checked before any parameter is changed."
function set_params!(m::Model, values=Dict(); kw...)
    pairs = Tuple{String,Float64}[(String(k), Float64(v)) for (k, v) in Iterators.flatten((values, kw))]
    for (k, _) in pairs
        haskey(m.ip, k) || throw(ModelError("set_params!: $k is not a parameter of the model"))
    end
    for (k, v) in pairs; m.params[m.ip[k]] = v; end
    m
end
"""
Counterpart of Dynare's `set_shock_stderr_value`: sets the diagonal element `Sigma_e(i,i) = value^2` only. As in
Dynare, covariances given earlier (`corr`/`covariance` in a `shocks` block) are kept, so the implied correlation changes.
"""
function set_shock_stderr!(m::Model, name::AbstractString, value::Real)
    haskey(m.ix, name) || throw(ModelError("set_shock_stderr!: $name is not an exogenous variable of the model"))
    i = m.ix[name]
    m.Sigma_e[i, i] = Float64(value)^2
    m
end

"oo_.exo_steady_state as the file has left it so far (initval, endval, a homotopy, load_params_and_steady_state)."
function exo_steady(m::Model)
    live = haskey(m.cache, :dynare_driver)           # a model that was only loaded keeps initval's values, whatever endval says
    Float64[(live && haskey(m.oo, v)) ? m.oo[v] : get(m.initval, v, 0.0) for v in m.exo_names]
end

# ---------------------------------------------------------------------- varexo_det
"Names of the `varexo_det` variables (they follow the stochastic exogenous variables in the generated code's `x`)."
exo_det_names(m::Model) = String[d["name"] for d in get_or(m.raw, "exogenous_deterministic", [])]
n_exo_det(m::Model) = length(get_or(m.raw, "exogenous_deterministic", []))
"Steady-state values of the `varexo_det` variables (initval, else 0), as `oo_.exo_det_steady_state`."
exo_det_steady(m::Model) = Float64[get(m.oo, v, get(m.initval, v, 0.0)) for v in exo_det_names(m)]
"""
The exogenous vector the generated functions take: `x` (n_exo) followed, for a model with `varexo_det`, by the deterministic
exogenous variables at their steady-state values (or `xd`); a vector that already has all of them is left alone.
"""
function _xfull(m::Model, x, xd=nothing)
    x = x === nothing ? zeros(m.n_exo) : Vector{Float64}(x)
    nd = n_exo_det(m)
    (nd == 0 || length(x) == m.n_exo + nd) && return x
    vcat(x, xd === nothing ? exo_det_steady(m) : Vector{Float64}(xd))
end

# ---------------------------------------------------------------------- evaluation
_tmp(n::Int) = zeros(max(n, 1))

# A complex intermediate value of the model code (a negative base with a fractional exponent, the log or square root of a negative number): Octave
# goes on in complex arithmetic; JDyn's ordinary evaluation is real and gives NaN (a solver rejects the step, as pydyn's does), without a warning.
# Dynare's checkpoints, where the complex values decide an error code and its penalty (the steady state of a steady_state_model block, its
# static residuals, the dynamic Jacobian of stochastic_solvers.m), evaluate the model's MATLAB functions again with Octave's complex semantics
# (src/octave_mode.jl, docs/METHODS_AUDIT.md row 157).

"Call a generated function; a DomainError (log of a negative number, ...) gives NaN values, as in MATLAB."
function _safe!(f, out, args...)
    try
        Base.invokelatest(f, args...)
    catch e
        e isa DomainError || rethrow()
        fill!(out, NaN)
    end
    out
end

function static_resid(m::Model, y::AbstractVector, x=nothing, params=nothing)
    f = m.fns
    x = _xfull(m, x)
    p = params === nothing ? m.params : Vector{Float64}(params)
    y = Vector{Float64}(y)
    T = _tmp(f.sta_tmp[1])
    neq = _neq(m)
    r = zeros(neq)
    try
        Base.invokelatest(f.sta_resid_tt, T, y, x, p)
        Base.invokelatest(f.sta_resid, T, r, y, x, p)
    catch e
        e isa DomainError || rethrow()
        fill!(r, NaN)
    end
    neq == m.n_endo ? r : vcat(r, zeros(m.n_endo - neq))
end
"Number of equations written in the model block (fewer than the variables under `discretionary_policy`)."
_neq(m::Model) = (v = get(m.raw, "model", nothing); v isa AbstractVector && !isempty(v) && length(v) < m.n_endo ? length(v) : m.n_endo)

function static_jac(m::Model, y::AbstractVector, x=nothing, params=nothing)
    f = m.fns
    x = _xfull(m, x)
    p = params === nothing ? m.params : Vector{Float64}(params)
    y = Vector{Float64}(y)
    T = _tmp(f.sta_tmp[1] + f.sta_tmp[2])
    v = zeros(length(f.sg1_rows))
    try
        Base.invokelatest(f.sta_g1_tt, T, y, x, p)
        Base.invokelatest(f.sta_g1, T, v, y, x, p)
    catch e
        e isa DomainError || rethrow()
        fill!(v, NaN)
    end
    J = zeros(m.n_endo, m.n_endo)
    for k in eachindex(v)
        J[f.sg1_rows[k], f.sg1_cols[k]] += v[k]
    end
    J
end

function dynamic_resid(m::Model, yy::AbstractVector, x=nothing, params=nothing, ss=nothing)
    f = m.fns
    x = _xfull(m, x)
    p = params === nothing ? m.params : Vector{Float64}(params)
    ss = ss === nothing ? zeros(m.n_endo) : Vector{Float64}(ss)
    T = _tmp(f.dyn_tmp[1])
    neq = _neq(m)
    r = zeros(neq)
    try
        Base.invokelatest(f.dyn_resid_tt, T, Vector{Float64}(yy), x, p, ss)
        Base.invokelatest(f.dyn_resid, T, r, Vector{Float64}(yy), x, p, ss)
    catch e
        e isa DomainError || rethrow()
        fill!(r, NaN)
    end
    neq == m.n_endo ? r : vcat(r, zeros(m.n_endo - neq))
end

"Structural non-zeros of the dynamic Jacobian (at `(m.fns.g1_rows, m.fns.g1_cols)`)."
function dynamic_jac_values(m::Model, yy::AbstractVector, x=nothing, params=nothing, ss=nothing)
    f = m.fns
    x = _xfull(m, x)
    p = params === nothing ? m.params : Vector{Float64}(params)
    ss = ss === nothing ? zeros(m.n_endo) : Vector{Float64}(ss)
    T = _tmp(f.dyn_tmp[1] + f.dyn_tmp[2])
    v = zeros(length(f.g1_rows))
    try
        Base.invokelatest(f.dyn_g1_tt, T, Vector{Float64}(yy), x, p, ss)
        Base.invokelatest(f.dyn_g1, T, v, Vector{Float64}(yy), x, p, ss)
    catch e
        e isa DomainError || rethrow()
        fill!(v, NaN)
    end
    v
end

"Dense dynamic Jacobian, columns ordered [y(-1), y, y(+1), exogenous] (each of length n or n_exo)."
function dynamic_jac(m::Model, yy::AbstractVector, x=nothing, params=nothing, ss=nothing)
    v = dynamic_jac_values(m, yy, x, params, ss)
    f = m.fns
    J = zeros(m.n_endo, 3 * m.n_endo + m.n_exo)
    for k in eachindex(v)
        f.g1_cols[k] > size(J, 2) && continue          # varexo_det columns: see dynamic_full_derivs
        J[f.g1_rows[k], f.g1_cols[k]] += v[k]
    end
    J
end

"The columns of the current variables of `dynamic_jac`: an n x n matrix."
function dynamic_jac_current(m::Model, yy::AbstractVector, x=nothing, params=nothing, ss=nothing)
    v = dynamic_jac_values(m, yy, x, params, ss)
    rows, cols, n = m.fns.g1_rows, m.fns.g1_cols, m.n_endo
    J = zeros(n, n)
    @inbounds for k in eachindex(v)
        c = cols[k] - n
        1 <= c <= n && (J[rows[k], c] += v[k])
    end
    J
end

"""
    dynamic_sparse_derivs(m, order, yy, x, params, ss) -> (rows, cols, vals)

Derivatives of order 1 and above (as many as the preprocessor wrote) of the dynamic model: `cols` is nnz x order, 1-based, columns ordered
[y(-1), y, y(+1), exogenous]; for order >= 2 each symmetric entry appears once.
"""
function dynamic_sparse_derivs(m::Model, order::Int, yy, x=nothing, params=nothing, ss=nothing)
    r, c, v = _dynamic_sparse_derivs(m, order, yy, x, params, ss)
    n_exo_det(m) == 0 && return r, c, v
    keep = findall(k -> all(<=(3 * m.n_endo + m.n_exo), view(c, k, :)), eachindex(r))      # the stochastic view: no varexo_det columns
    r[keep], c[keep, :], v[keep]
end

"`dynamic_sparse_derivs` with the `varexo_det` columns (`[y(-1), y, y(+1), x, x_det]`)."
dynamic_full_derivs(m::Model, order::Int, yy, x=nothing, params=nothing, ss=nothing) = _dynamic_sparse_derivs(m, order, yy, x, params, ss)

function _dynamic_sparse_derivs(m::Model, order::Int, yy, x=nothing, params=nothing, ss=nothing)
    f = m.fns
    if order == 1
        return f.g1_rows, reshape(f.g1_cols, :, 1), dynamic_jac_values(m, yy, x, params, ss)
    end
    x = _xfull(m, x)
    p = params === nothing ? m.params : Vector{Float64}(params)
    ss = ss === nothing ? zeros(m.n_endo) : Vector{Float64}(ss)
    if order == 2
        f.dyn_g2 === nothing && throw(ModelError("second derivatives were not computed by the preprocessor (use output=second)"))
        T = _tmp(sum(f.dyn_tmp[1:3]))
        v = zeros(size(f.g2_idx, 1))
        Base.invokelatest(f.dyn_g2_tt, T, Vector{Float64}(yy), x, p, ss)
        Base.invokelatest(f.dyn_g2, T, v, Vector{Float64}(yy), x, p, ss)
        return f.g2_idx[:, 1], f.g2_idx[:, 2:3], v
    elseif order == 3
        f.dyn_g3 === nothing && throw(ModelError("third derivatives were not computed by the preprocessor (use output=third)"))
        T = _tmp(sum(f.dyn_tmp[1:4]))
        v = zeros(size(f.g3_idx, 1))
        Base.invokelatest(f.dyn_g3_tt, T, Vector{Float64}(yy), x, p, ss)
        Base.invokelatest(f.dyn_g3, T, v, Vector{Float64}(yy), x, p, ss)
        return f.g3_idx[:, 1], f.g3_idx[:, 2:4], v
    end
    haskey(f.hi, order) || throw(ModelError("derivatives of order $order were not computed by the preprocessor (the .mod file asks for $(m.max_deriv_order))"))
    g, tt, idx = f.hi[order]
    T = _tmp(sum(f.dyn_tmp[1:order+1]))
    v = zeros(size(idx, 1))
    Base.invokelatest(tt, T, Vector{Float64}(yy), x, p, ss)
    Base.invokelatest(g, T, v, Vector{Float64}(yy), x, p, ss)
    return idx[:, 1], idx[:, 2:order+1], v
end

# ---------------------------------------------------------------------- statements
"`simul(...)`, the old command: the preprocessor's driver runs perfect_foresight_setup and perfect_foresight_solver with its options."
function _expand_simul(statements)
    out = Any[]
    for st in statements
        if st isa AbstractDict && get(st, "statementName", "") == "simul"
            o = get_or(st, "options", Dict{String,Any}())
            setup = Dict{String,Any}(k => v for (k, v) in o if k in ("periods", "datafile"))
            push!(out, Dict{String,Any}("statementName" => "perfect_foresight_setup", "options" => setup))
            push!(out, Dict{String,Any}("statementName" => "perfect_foresight_solver", "options" => Dict{String,Any}(k => v for (k, v) in o if !haskey(setup, k))))
        else
            push!(out, st)
        end
    end
    out
end

"""
The Dynare statements of the .mod file executed so far, in the order of execution (all of them once the file has run). Dynare's driver runs the
file line by line: a command sees the blocks above it, never those below, and a block's expressions have the values of the moment the block ran.
Every reader of blocks or options goes through this list, not through `m.statements`, which is the text of the whole file.
"""
executed(m::Model) = get(m.cache, :executed, m.statements)::Vector{Any}

# keys whose value is an expression that Dynare's driver evaluates where the block stands. Not listed: expressions the driver stores as text
# (observation_trends, filter_initial_state) and the statements _exec_statement! evaluates at once (param_init, stderr / var / corr of shocks)
const _BLOCK_EXPRESSIONS = Dict{String,Vector{String}}(
    "histval" => ["value"], "endval" => ["value"], "shocks" => ["value"], "mshocks" => ["value"], "heteroskedastic_shocks" => ["value"],
    "perfect_foresight_controlled_paths" => ["value"], "shock_paths" => ["value"], "conditional_forecast_paths" => ["value"],
    "homotopy" => ["initial_value", "final_value"], "optim_weights" => ["value"], "osr_params_bounds" => ["bounds"],
    "estimated_params" => ["init_val", "lower_bound", "upper_bound", "mean", "std", "p3", "p4", "jscale"],
    "estimated_params_init" => ["init_val"], "estimated_params_bounds" => ["lower_bound", "upper_bound"])

_evaluated(m::Model, x, keys, vector) = x
_evaluated(m::Model, x::AbstractVector, keys, vector) = Any[_evaluated(m, v, keys, vector) for v in x]
function _evaluated(m::Model, x::AbstractDict, keys, vector)
    out = Dict{String,Any}()
    function value(v)
        v isa AbstractString && !isempty(v) || return v
        try
            r = _value(m, v; vector=vector)
            r isa Real ? Float64(r) : Float64.(vec(r))
        catch e
            e isa Union{ModelError,Unsupported,MatlabError,MethodError} || rethrow()
            v                                       # evaluated (and refused) by the command that needs it
        end
    end
    for (k, v) in x
        out[k] = if k in keys && v isa AbstractString
            value(v)
        elseif k in keys && v isa AbstractVector && all(y -> y isa AbstractString, v)         # osr_params_bounds: [lower, upper]
            Any[value(y) for y in v]
        else
            _evaluated(m, v, keys, vector)
        end
    end
    out
end

"The statement as executed now: a copy with the expressions of its block evaluated, and the parameters of this moment under `_params`."
function _as_executed(m::Model, st)
    kind = st["statementName"]
    out = Dict{String,Any}(st)
    if kind == "initval" || (kind == "endval" && !haskey(st, "learnt_in"))
        # an entry may refer to the ones above it: evaluated by _exec_statement!, which stores the values
        stored = kind == "initval" ? m.initval : m.endval
        out["vals"] = Any[merge(Dict{String,Any}(d), Dict{String,Any}("value" => Float64(stored[d["name"]]))) for d in get_or(st, "vals", [])]
    elseif haskey(_BLOCK_EXPRESSIONS, kind)
        out = _evaluated(m, out, _BLOCK_EXPRESSIONS[kind], kind in ("shocks", "mshocks"))
    end
    kind == "steady" && (out["_params"] = copy(m.params))
    out
end
"Apply the statements of the .mod file in order, with the MATLAB lines between them."
function _run_statements!(m::Model; on_command=nothing)
    m.params = fill(NaN, length(m.param_names))
    sess = ModSession(m)
    m.session = sess
    sess.on_command = on_command === nothing ? nothing : on_command(m)
    on_command === nothing && warn_refused_options(m)         # src/option_policy.jl (dynare() refuses the statements instead)
    m.cache[:executed] = Any[]
    run!(sess, m.statements)
    m.cache[:params_after_file] = copy(m.params)
    m.n_surprise > 1 && get(m.raw, "surprise_overwrite_known", false) != true &&
        @warn "several shocks(surprise) blocks: they are merged; Dynare's 'overwrite' option is not visible in the preprocessor output"
    isempty(m.unhandled_statements) || @warn "statements not handled: $(sort(unique(m.unhandled_statements)))"
    m
end

"""
(first period, last period, value) entries of a `values` expression over `p1:p2`: a scalar gives the range as one entry, a
vector as long as the range gives one entry per period (MATLAB's `x(p1:p2) = a`).
"""
function _period_values(m::Model, expr, p1::Int, p2::Int, what)
    v = _value(m, expr; vector=true)
    v isa Real && return [(p1, p2, Float64(v))]
    length(v) == p2 - p1 + 1 || throw(ModelError("$what: $(length(v)) values for the periods $p1:$p2"))
    [(p1 + i - 1, p1 + i - 1, Float64(v[i])) for i in eachindex(v)]
end

"Value of an expression in a Dynare statement (Dynare passes these to MATLAB)."
_value(m::Model, s; locals=nothing, vector::Bool=false) = eval_value(m.session, string(s), locals; vector=vector)

"Value of an initval/endval right-hand side: references to variables read oo_.steady_state."
function _eval_with_vars(m::Model, s)
    s = string(s)
    locals = Dict{String,Float64}()
    for mt in eachmatch(r"[A-Za-z_]\w*", s)
        name = mt.match
        if haskey(m.ie, name)
            locals[name] = oo_value(m.session, name)
        elseif haskey(m.ix, name)
            locals[name] = get(m.oo, name, 0.0)
        end
    end
    _value(m, s; locals=locals)
end

const _STORED_KINDS = Set(["stoch_simul", "estimation", "occbin_solver", "estimated_params",
    "estimated_params_init", "estimated_params_remove", "varobs", "perfect_foresight_setup", "perfect_foresight_solver", "calib_smoother",
    "shock_decomposition", "initial_condition_decomposition", "shock_groups", "observation_trends", "heteroskedastic_shocks",
    "estimated_params_bounds", "plot_shock_decomposition", "realtime_shock_decomposition",
    "squeeze_shock_decomposition", "init2shocks", "filter_initial_state",
    "perfect_foresight_with_expectation_errors_setup", "perfect_foresight_with_expectation_errors_solver",
    "histval", "mshocks", "forecast", "conditional_forecast_paths", "conditional_forecast", "plot_conditional_forecast",
    "occbin_write_regimes_xls"])
const _LATEX_KINDS = Set(["write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model",
    "write_latex_steady_state_model", "collect_latex_files", "write_latex_definitions"])

# commands whose options live in Dynare's shared `options_`
const _ACCUMULATED_KINDS = Set(["stoch_simul", "estimation", "calib_smoother"])
"`options_` of the solution commands: the options of all their statements, in file order (key \"options_\" of `m.options`)."
_accumulate_options!(m::Model, o) = (m.options["options_"] = merge(get(m.options, "options_", Dict{String,Any}()), o))

"""
Statements of Dynare toolboxes that JDyn does not port, by the preprocessor's statement kind: (name in the .mod file, toolbox).
Reaching one is an error None at present.
"""
const TOOLBOX_STATEMENTS = Dict{String,Tuple{String,String}}()

# `name.prior(...)`, `name.options(...)`, `subsamples`: made for an estimation of Markov-switching DSGE models that Dynare 7.2 does not have
const _DSGE_PRIOR_KINDS = Set(["prior", "std_prior", "corr_prior", "joint_prior", "options", "std_options", "corr_options", "subsamples",
                               "prior_equal", "options_equal", "subsamples_equal"])

"One Dynare statement of the .mod file."
function _exec_statement!(m::Model, st)
    kind = st["statementName"]
    if kind == "param_init"
        # change_type: a value given to what is no parameter (any more) is a workspace variable only (Dynare's driver writes it into M_.params at
        # the symbol's number among the variables of its new type, where a later assignment or nothing reads it; the size of M_.params grows)
        if haskey(m.ip, st["name"])
            m.params[m.ip[st["name"]]] = _value(m, st["value"])
        else
            k = something(findfirst(==(st["name"]), m.endo_names), findfirst(==(st["name"]), m.exo_names),
                          findfirst(==(st["name"]), exo_det_names(m)), 0)
            # only a number inside M_.params changes a parameter (bug `change-type-parameter-value`)
            1 <= k <= length(m.params) && dynare_bug("change-type-parameter-value", _model_replicate_bugs(m)) &&
                (m.params[k] = _value(m, st["value"]))
        end
    elseif kind == "endval" && haskey(st, "learnt_in")
        # endval(learnt_in=...) is news for perfect_foresight_with_expectation_errors, not a terminal condition
        # (perfect_foresight.jl reads these blocks from the statements)
    elseif kind == "initval" || kind == "endval"
        target = kind == "initval" ? m.initval : m.endval
        for d in st["vals"]
            v = _eval_with_vars(m, d["value"])
            target[d["name"]] = v
            m.oo[d["name"]] = v
            push!(m.session.oo_written, d["name"])
        end
    elseif kind == "load_params_and_steady_state"
        for d in get_or(st, "values", [])
            if haskey(m.ip, d["name"])
                m.params[m.ip[d["name"]]] = _value(m, d["value"])
            else
                v = _value(m, d["value"])
                m.initval[d["name"]] = v; m.oo[d["name"]] = v
                push!(m.session.oo_written, d["name"])
            end
        end
    elseif kind == "save_params_and_steady_state"
        _save_params_and_steady_state(m, st["filename"])
    elseif kind in ("ramsey_model", "ramsey_policy")
        o = get_or(st, "options", Dict{String,Any}())
        m.options[kind] = o
        kind == "ramsey_policy" && _accumulate_options!(m, o)
        ins = get(o, "instruments", nothing)
        # options_.instruments as Dynare holds it (a column cell array), for _steadystate.m files that read it
        ins === nothing || (m.matlab_options["instruments"] = Cell(Any[String(v) for v in (ins isa AbstractDict ? ins["symbol_list"] : ins)], (length(ins isa AbstractDict ? ins["symbol_list"] : ins), 1)))
    elseif kind == "shocks" && get(st, "surprise", false) == true
        m.n_surprise += 1
        paths = get!(m.options, "shock_paths", Any[])
        get(st, "overwrite", false) == true && filter!(p -> get(p, "surprise", false) != true, paths)       # M_.surprise_shocks = [ ...
        # the driver writes the values into M_.surprise_shocks here: a parameter that changes later does not move them
        e = try _surprise_entries(m, st) catch; nothing end                       # (not computable yet: evaluated when they are used)
        push!(paths, e === nothing ? st : merge(st, Dict{String,Any}("_entries" => e)))
    elseif kind == "shocks" && haskey(st, "heterogeneity")
        _het_shocks!(m, st)                                   # src/heterogeneity_host.jl: M_.heterogeneity.Sigma_e
    elseif kind == "shocks"
        _shocks!(m, st)
    elseif kind == "occbin_constraints"
        m.occbin_constraints = collect(Any, st["constraints"])
    elseif kind == "homotopy"
        # options_.homotopy_values and options_.homotopy_from_initval_to_endval (steady.m adds one row per exogenous variable not listed;
        # the option comes from the file's text, `_surprise_overwrite_sidecar`; JSON made without it: an empty block can only mean the option)
        m.homotopy = collect(Any, get_or(st, "values", []))
        m.options["homotopy_from_initval_to_endval"] = get(st, "from_initval_to_endval", isempty(m.homotopy)) == true
    elseif kind in ("occbin_setup", "occbin_solver")
        # Dynare applies every occbin_setup / occbin_solver statement to options_.occbin in order: merge them
        o = get_or(st, "options", Dict{String,Any}())
        m.options[kind] = merge(get(m.options, kind, Dict{String,Any}()), o)
        m.options["occbin_options"] = merge(get(m.options, "occbin_options", Dict{String,Any}()), o)
        if _api_route(m)                             # the statement comes after the lines so far: its options replace theirs
            for k in keys(o)
                p = split(k, '.')
                s = _field_at(m.matlab_options, ["occbin"; p[1:end-1]])
                s isa MStruct && haskey(s, p[end]) || continue
                kind == "occbin_setup" && !startswith(k, "simul.") && !_occ_setup_copies(m, k) || delete!(s, String(p[end]))
            end
        end
    elseif kind in ("steady", "check", "occbin_graph", "rplot")
        # Dynare's options_ persists from one statement to the next: later statements add to (and override) earlier ones
        o = get_or(st, "options", Dict{String,Any}())
        m.options[kind] = merge(get(m.options, kind, Dict{String,Any}()), o)
        kind == "check" && _accumulate_options!(m, o)
        # homotopy_setup + steady(homotopy_mode=...): stepped as Dynare's homotopy1/2/3 (src/homotopy.jl); moves the parameters and
        # exogenous variables to their final values and leaves the steady state there
        # Under dynare() steady! does it, from the live oo_. homotopy_mode stays in options_ for a later `steady;` in Dynare
        # (`homotopy-mode-persists`): by default only a statement with the option walks
        if kind == "steady" && get(m.options["steady"], "homotopy_mode", 0) != 0 && (m.session === nothing || m.session.on_command === nothing)
            (haskey(get_or(st, "options", Dict()), "homotopy_mode") || (m.homotopy !== nothing && _homotopy_would_move(m) &&
                dynare_bug("homotopy-mode-persists", _model_replicate_bugs(m)))) && _steady_homotopy!(m, m.options["steady"])
        end
    elseif kind in _STORED_KINDS
        if kind == "estimated_params"
            m.options[kind] = st
        elseif kind in _ACCUMULATED_KINDS
            # options_ persists: an option given to an earlier stoch_simul (hp_filter, nomoments, ...) still applies to
            # the later ones (the preprocessor writes an explicit `order` for every stoch_simul, which resets it)
            o = get_or(st, "options", Dict{String,Any}())
            m.options[kind] = merge(get(m.options, kind, Dict{String,Any}()), o)
            _accumulate_options!(m, o)
        else
            m.options[kind] = get_or(st, "options", Dict{String,Any}())
        end
    elseif kind in ("planner_objective", "evaluate_planner_objective", "discretionary_policy", "osr", "osr_params", "optim_weights",
                    "osr_params_bounds", "ramsey_constraints")
        # read by src/optimal_policy.jl and src/results_policy.jl; the solution commands' options persist in options_
        o = get_or(st, "options", Dict{String,Any}())
        m.options[kind] = merge(get(m.options, kind, Dict{String,Any}()), o)
        kind in ("discretionary_policy", "osr") && _accumulate_options!(m, o)
    elseif kind == "extended_path"
        # run where it stands by dynare() (src/extended_path.jl); its options are written into options_.ep there
    elseif kind in ("estimation_data", "set_time")
        # the `data` command and set_time are read by dynare() where they stand (src/results.jl, src/results_estimation.jl)
    elseif kind in ("irf_calibration", "moment_calibration")
        # the restrictions of the blocks (src/gsa_restrictions.jl): declared where dynare() reaches them; the Julia API reads the file's
    elseif kind in ("sensitivity", "dynare_sensitivity")
        # run where it stands by dynare() (src/gsa_run.jl); the plain Model API cannot
        (m.session !== nothing && m.session.on_command !== nothing) || push!(m.unhandled_statements, kind)
    elseif kind == "prior_posterior_function"
        # prior_function / posterior_function run where they stand under dynare() (src/estimation_internals.jl); the plain Model API cannot
        (m.session !== nothing && m.session.on_command !== nothing) || push!(m.unhandled_statements, kind)
    elseif kind == "mshocks" && _het_is_model(m)
        _het_mshocks!(m, st)                                  # heterogeneity_simulate reads the news from M_.det_shocks
    elseif kind in ("bvar_density", "bvar_forecast", "bvar_irf", "model_comparison", "smoother_2_histval") || kind in _MS_STATEMENTS || startswith(kind, "heterogeneity_")
        # run where it stands by dynare() (src/bvar.jl, src/ms_sbvar_statements.jl, src/heterogeneity_host.jl, src/results_parity2.jl); the plain Model API cannot
        (m.session !== nothing && m.session.on_command !== nothing) || push!(m.unhandled_statements, kind)
    elseif kind in _DSGE_PRIOR_KINDS
        warn_once(m, "the statements name.prior(...), name.options(...) and subsamples have no effect in Dynare 7.2 (it stores them in " *
                     "estimation_info, which no command reads), nor in JDyn, which does not fill estimation_info; priors for estimation go " *
                     "into the estimated_params block")
    elseif haskey(TOOLBOX_STATEMENTS, kind)
        # Dynare toolboxes JDyn does not port (excluded by decision, Jacob 16 Dec 2026, as pydyn): the file is refused where it reaches
        # the statement rather than run without their results (docs/ACCEPTANCE.md, "Excluded by decision")
        (name, toolbox) = TOOLBOX_STATEMENTS[kind]
        throw(ModelError("$name is not supported: Dynare's $toolbox is not ported (excluded by decision)"))
    elseif kind in ("matched_moments", "matched_irfs", "matched_irfs_weights", "method_of_moments") && m.session !== nothing && m.session.on_command !== nothing
        # run where they stand by dynare() (src/mom_run.jl)
    elseif kind in ("native", "verbatim", "perfect_foresight_controlled_paths", "shock_paths", "initval_file") || kind in _LATEX_KINDS || kind in _SEMI_KINDS
        # native lines are run by the MATLAB session
    else
        push!(m.unhandled_statements, kind)
    end
    nothing
end

"""
    declared_correlation_matrix(m) -> Matrix

Dynare's `M_.Correlation_matrix` as the preprocessor's code leaves it: the identity, with the entries of `corr` statements of `shocks`
blocks (calibrated ones included; `var a, b = value` covariances do not enter it) and reset by `shocks(overwrite)`.
"""
declared_correlation_matrix(m::Model) = get!(() -> Matrix{Float64}(LinearAlgebra.I, m.n_exo, m.n_exo), m.options, "Correlation_matrix")::Matrix{Float64}

"Calibrated covariances of pairs of measurement errors (`M_.H` off-diagonal entries), keyed by the two names (both orders)."
me_offdiag(m::Model) = get!(() -> Dict{Tuple{String,String},Float64}(), m.options, "ME_offdiag")::Dict{Tuple{String,String},Float64}
"Declared correlations of pairs of measurement errors (`M_.Correlation_matrix_ME` off-diagonal entries), keyed by the two names (both orders)."
me_corr_entries(m::Model) = get!(() -> Dict{Tuple{String,String},Float64}(), m.options, "ME_corr")::Dict{Tuple{String,String},Float64}

"`M_.H` for the observed variables `names`: calibrated variances on the diagonal, covariances of `shocks` blocks off it."
function me_H(m::Model, names::AbstractVector{<:AbstractString})
    p = length(names)
    H = zeros(p, p)
    for (i, a) in enumerate(names)
        H[i, i] = get(m.measurement_errors, a, 0.0)
    end
    for ((a, b), v) in me_offdiag(m)
        i, j = findfirst(==(a), names), findfirst(==(b), names)
        (i === nothing || j === nothing) &&
            throw(ModelError("measurement-error covariance of $a and $b: both must be observed variables (varobs)"))
        H[i, j] = v
    end
    H
end
"`M_.Correlation_matrix_ME` for the observed variables `names` (identity plus the declared correlations)."
function me_corr_matrix(m::Model, names::AbstractVector{<:AbstractString})
    p = length(names)
    C = Matrix{Float64}(LinearAlgebra.I, p, p)
    for ((a, b), v) in me_corr_entries(m)
        i, j = findfirst(==(a), names), findfirst(==(b), names)
        (i === nothing || j === nothing) && continue
        C[i, j] = v
    end
    C
end

"""
    skew_table(m) -> Matrix

Dynare's `M_.Skew_e`: one row `i, j, k, value` for each skewness or co-skewness coefficient that is not zero, with the numbers of the shocks `i <= j <= k`.
"""
skew_table(m::Model) = get!(() -> zeros(0, 4), m.options, "Skew_e")::Matrix{Float64}
set_skew_table!(m::Model, A::AbstractMatrix) = (m.options["Skew_e"] = Matrix{Float64}(A))
"""
    set_shock_skew!(m, shock, value)      set_shock_skew!(m, shock1, shock2, shock3, value)

Dynare's `set_shock_skew_value` on a model: the skewness (co-skewness) coefficient of a shock. JDyn's name follows `set_param_value!`.
"""
function set_shock_skew!(m::Model, args...)
    names, value = args[1:end-1], args[end]
    length(names) in (1, 3) || throw(ModelError("set_shock_skew!: (shock, value) or (shock1, shock2, shock3, value)"))
    ix = map(n -> haskey(m.ix, n) ? m.ix[n] : throw(ModelError("Shock name $n doesn't exist")), length(names) == 3 ? names : (names[1], names[1], names[1]))
    set_skew_table!(m, with_skewness(skew_table(m), ix, Float64(value)))
    m
end
"The `skewness` and `coskewness` entries of a shocks block (Shocks.cc, writeSkewShocks): the old row goes, the new one is appended, zeros are dropped at the end."
function _shocks_skewness!(m::Model, entries)
    isempty(entries) && return m
    A = skew_table(m)
    for d in entries
        A = with_skewness(A, map(k -> m.ix[d[k]], ("name", "name2", "name3")), Float64(_value(m, d["skewness"])); keep_zero=true)
    end
    set_skew_table!(m, A[A[:, 4] .!= 0, :])
    m
end
# shocks(overwrite): the coefficients of earlier blocks go with the variances (Dynare keeps them, `skew-overwrite-keeps-skewness`)
function _shocks_overwrite_skewness!(m::Model, entries)
    A = skew_table(m)
    declared = Set(sort!([m.ix[d[k]] for k in ("name", "name2", "name3")]) for d in entries)
    any(r -> !(Int.(A[r, 1:3]) in declared), axes(A, 1)) || return m             # the others are replaced
    dynare_bug("skew-overwrite-keeps-skewness", _model_replicate_bugs(m)) || set_skew_table!(m, zeros(0, 4))
    m
end

"`M_.H = H` (observed variables in `varobs` order): the variances and covariances of the measurement errors; the declared correlations stay, as in Dynare."
function set_me_H!(m::Model, H::AbstractMatrix)
    v = m.varobs
    size(H) == (length(v), length(v)) || throw(ModelError("M_.H has size $(size(H)), the model has $(length(v)) observed variables"))
    for (i, a) in enumerate(v), (j, b) in enumerate(v)
        if i == j
            (H[i, i] != 0 || haskey(m.measurement_errors, a)) && (m.measurement_errors[a] = H[i, i])
        elseif H[i, j] != 0 || haskey(me_offdiag(m), (a, b))
            me_offdiag(m)[(a, b)] = H[i, j]
        end
    end
    m
end

"`M_.dname`: the name of the output folder, the model's name or the `dirname` option of the last estimation."
dname(m::Model) = String(get(m.options, "M_.dname", m.name))
"The output folder `<dname>` (Dynare's CheckPath), and its subfolder `sub`."
output_folder(m::Model, sub...) = joinpath(m.mod_dir, dname(m), sub...)

"""
`M_.sigma_e_is_diagonal`: Dynare's driver starts with true; a `shocks` block with a covariance or a correlation makes it false, `shocks(overwrite)`
without one true again, and the estimation command sets it anew. A MATLAB line that changes M_.Sigma_e leaves it as it is.
"""
sigma_e_flag(m::Model) = get(m.cache, :sigma_e_is_diagonal, true)::Bool
function set_sigma_e_flag!(m::Model, v::Bool)
    m.cache[:sigma_e_is_diagonal] = v
    M = m.session === nothing ? nothing : m.session.host.M.results          # the workspace's M_ while the file runs
    M === nothing || (M["sigma_e_is_diagonal"] = v)
    v
end

"One shocks block, applied in Dynare's order: reset, variances, covariances, correlations."
function _shocks!(m::Model, st)
    ix, S = m.ix, m.Sigma_e
    if any(k -> !isempty(get_or(st, k, [])), ("covariance", "correlation"))       # Shocks.cc: of measurement errors too
        set_sigma_e_flag!(m, false)
    elseif get(st, "overwrite", false) == true
        set_sigma_e_flag!(m, true)
    end
    if get(st, "overwrite", false) == true
        S .= 0
        empty!(m.det_shocks)                                  # the driver's `M_.det_shocks = struct([])` (also the varexo_det entries)
        haskey(m.cache, :det_shocks_exo_det) && empty!(m.cache[:det_shocks_exo_det])
        m.options["Correlation_matrix"] = Matrix{Float64}(LinearAlgebra.I, m.n_exo, m.n_exo)
        empty!(m.measurement_errors)
        empty!(me_offdiag(m)); empty!(me_corr_entries(m))
        _shocks_overwrite_skewness!(m, get_or(st, "skewness", []))
    end
    for (key, pw) in (("variance", 1), ("stderr", 2))
        for d in get_or(st, key, [])
            val = pw == 2 ? _opow2(Float64(_value(m, d[key]))) : _value(m, d[key])   # the driver's (stderr)^2 is pow in Octave
            if haskey(ix, d["name"])
                S[ix[d["name"]], ix[d["name"]]] = val
            else
                m.measurement_errors[d["name"]] = val
            end
        end
    end
    for key in ("covariance", "correlation")
        for d in get_or(st, key, [])
            if !haskey(ix, d["name"]) && !haskey(ix, d["name2"])
                # covariance / correlation of two measurement errors: M_.H(i,j) and M_.Correlation_matrix_ME(i,j) (kept by name)
                val = _value(m, d[key])
                a, b = d["name"], d["name2"]
                if key == "correlation"
                    me_corr_entries(m)[(a, b)] = val
                    me_corr_entries(m)[(b, a)] = val
                    val *= sqrt(get(m.measurement_errors, a, 0.0) * get(m.measurement_errors, b, 0.0))
                end
                me_offdiag(m)[(a, b)] = val
                me_offdiag(m)[(b, a)] = val
                continue
            elseif !haskey(ix, d["name"]) || !haskey(ix, d["name2"])
                push!(m.unhandled_statements, "shocks: covariance between a structural shock and a measurement error")
                continue
            end
            i, j = ix[d["name"]], ix[d["name2"]]
            val = _value(m, d[key])
            if key == "correlation"
                C = declared_correlation_matrix(m)
                C[i, j] = C[j, i] = val
                val *= sqrt(S[i, i] * S[j, j])
            end
            S[i, j] = S[j, i] = val
        end
    end
    for d in get_or(st, "deterministic_shocks", [])
        if !haskey(ix, d["var"]) && d["var"] in exo_det_names(m)
            # shocks on varexo_det variables (Dynare's M_.det_shocks with exo_det = true): periods and values for the forecasts
            for v in d["values"]
                push!(get!(m.cache, :det_shocks_exo_det, Tuple{Int,Any,Any,Float64}[]),
                      (findfirst(==(d["var"]), exo_det_names(m)), v["period1"], v["period2"], _value(m, v["value"])))
            end
            continue
        end
        for v in d["values"]
            # dated periods are resolved against first_simulation_period when the perfect foresight statements are replayed
            (v["period1"] isa AbstractString && startswith(v["period1"], "dates(")) && continue
            p1, p2 = Int(_numval(v["period1"])), Int(_numval(v["period2"]))
            for (q1, q2, val) in _period_values(m, v["value"], p1, p2, "shocks: $(d["var"])")       # `values (a)` with a vector a: one value per period
                push!(m.det_shocks, (ix[d["var"]], q1, q2, val))
            end
        end
    end
    _shocks_skewness!(m, get_or(st, "skewness", []))
end
_numval(x::Real) = x
function _numval(x::AbstractString)
    v = tryparse(Float64, x)
    v === nothing && throw(ModelError("shock period $(repr(x)) is not a number (dates are not supported in `shocks` blocks of the load API)"))
    v
end

warn_once(m::Model, msg::AbstractString) = (msg in m.warned) || (push!(m.warned, msg); @warn msg)
