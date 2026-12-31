# Dynare's bytecode MEX file (`model(bytecode)`, `model_options(bytecode)`) run inside JDyn (port of pydyn/bytecode.py).
#
# Dynare 7.2's `mex/sources/bytecode` (Interpreter.cc, Evaluate.cc, Mem_Mngr.cc, BasicSymbolTable.cc, bytecode.cc: its block Newton
# solver, its Markowitz sparse elimination, its UMFPACK calls for the stacked problem, its residual and Jacobian evaluation of the
# preprocessor's `.cod` code) is compiled unchanged into `deps/bytecode/libjdyn_bytecode.so` (`deps/bytecode/build.sh`;
# `deps/bytecode/jdyn_bytecode_mex.cc` is the in-memory MEX API it runs on) and called with `ccall` with what Dynare's MATLAB code
# gives it: the `M_` and `options_` structures it reads (only the fields it reads), the endogenous and exogenous matrices, the
# parameters, and the preprocessor's `<fname>/model/bytecode/{static,dynamic}.{cod,bin}` and `block/` files (written next to the
# JSON, whatever the model options say).
#
# JDyn never replaces a bytecode configuration it does not run by one of its own solvers: it refuses (`BytecodeError`).
using Libdl

"A bytecode configuration JDyn does not run (it never falls back to its own solver), or the library is missing."
struct BytecodeError <: Exception
    msg::String
end
Base.showerror(io::IO, e::BytecodeError) = print(io, "BytecodeError: ", e.msg)

"The MEX file stopped with `mexErrMsgTxt` (Dynare's own message): Dynare's MATLAB code catches it and treats it as a failed solve."
struct BytecodeFailure <: Exception
    msg::String
end
Base.showerror(io::IO, e::BytecodeFailure) = print(io, "BytecodeFailure: ", e.msg)

"Dynare's defaults of `options_.markowitz` and `options_.minimal_solving_periods`."
const BYTECODE_DEFAULT_MARKOWITZ = 0.5
const BYTECODE_DEFAULT_MINIMAL_SOLVING_PERIODS = 1

# ------------------------------------------------------------------------------------------------------------ the library
const _bytecode_lib = Ref{Ptr{Cvoid}}(C_NULL)
const _bytecode_path = Ref{String}("")
const _bytecode_fns = Ref{Any}(nothing)
const _bytecode_lock = ReentrantLock()      # the MEX file keeps process-wide state (arena, printed text)

"Default location of the library: `deps/bytecode/libjdyn_bytecode.so` in the package folder."
default_bytecode_library() = joinpath(dirname(@__DIR__), "deps", "bytecode", "libjdyn_bytecode." * Libdl.dlext)

"""
    bytecode_library() -> String

Path of the library holding Dynare's bytecode MEX file: the environment variable `JDYN_BYTECODE_LIB`, else
`deps/bytecode/libjdyn_bytecode.so` in the package folder (built with `deps/bytecode/build.sh /path/to/dynare-7.2`; needs g++ >= 13,
SuiteSparse's UMFPACK and its header, BLAS and LAPACK). Loads it on first use; throws `BytecodeError` with build instructions if there is
none: JDyn does not substitute its own solvers for the bytecode option.
"""
function bytecode_library()
    lock(_bytecode_lock) do
        _bytecode_lib[] != C_NULL && return _bytecode_path[]
        cands = String[]
        haskey(ENV, "JDYN_BYTECODE_LIB") && push!(cands, ENV["JDYN_BYTECODE_LIB"])
        push!(cands, default_bytecode_library())
        for c in cands
            if isfile(c)
                # In a namespace of its own, like the MEX files (mex.jl). In the base namespace its libumfpack.so.6 is the one that Julia brings, whose
                # dependency libblastrampoline then answers for the BLAS of liblapack.so.3. In Julia's own builds that has no 32-bit BLAS behind it:
                # "no BLAS/LAPACK library loaded for dswap_()", and wrong numbers here and in every library that uses liblapack.so.3 afterwards.
                h = Sys.islinux() ? ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, c, 1) : C_NULL      # LM_ID_NEWLM, RTLD_LAZY
                h == C_NULL && (h = Libdl.dlopen(c, Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL))
                _bytecode_lib[] = h
                _bytecode_path[] = abspath(c)
                _bytecode_fns[] = (reset=Libdl.dlsym(h, :jdyn_mx_reset), double=Libdl.dlsym(h, :jdyn_mx_double),
                                   logical=Libdl.dlsym(h, :jdyn_mx_logical), string=Libdl.dlsym(h, :jdyn_mx_string),
                                   cell=Libdl.dlsym(h, :jdyn_mx_cell), cell_set=Libdl.dlsym(h, :jdyn_mx_cell_set),
                                   mkstruct=Libdl.dlsym(h, :jdyn_mx_struct), struct_set=Libdl.dlsym(h, :jdyn_mx_struct_set),
                                   info=Libdl.dlsym(h, :jdyn_mx_info), data=Libdl.dlsym(h, :jdyn_mx_data),
                                   nfields=Libdl.dlsym(h, :jdyn_mx_nfields), fieldname=Libdl.dlsym(h, :jdyn_mx_fieldname),
                                   nel=Libdl.dlsym(h, :jdyn_mx_nel), fieldvalue_at=Libdl.dlsym(h, :jdyn_mx_fieldvalue_at),
                                   printed=Libdl.dlsym(h, :jdyn_mx_printed), call=Libdl.dlsym(h, :jdyn_mex_call))
                return _bytecode_path[]
            end
        end
        throw(BytecodeError("the model uses the bytecode option, which JDyn runs with Dynare's bytecode MEX file compiled into " *
                            "deps/bytecode/libjdyn_bytecode.so (looked for $(join(cands, ", "))). Build it with " *
                            "`deps/bytecode/build.sh /path/to/dynare-7.2` (needs g++ >= 13, SuiteSparse's UMFPACK and umfpack.h, BLAS and " *
                            "LAPACK) or set JDYN_BYTECODE_LIB. JDyn does not substitute its own solvers for the bytecode option."))
    end
end

"Whether the bytecode library can be found (for tests that skip without it)."
bytecode_available() = try; bytecode_library(); true; catch e; e isa BytecodeError ? false : rethrow(); end

# ------------------------------------------------------------------------------------------------------------ MEX values
# Julia values and the MEX arrays they become: Real -> double scalar, Bool -> logical scalar, String -> char, Vector{String} -> cell,
# Matrix -> double matrix (a vector is a column), Dict -> 1x1 struct. Outputs: double matrices, and struct arrays as Vector{Dict}.
function _mx(f, v)
    if v isa Bool
        ccall(f.logical, Ptr{Cvoid}, (Cint,), v ? 1 : 0)
    elseif v isa Real
        ccall(f.double, Ptr{Cvoid}, (Cint, Cint, Ptr{Float64}), 1, 1, Float64[Float64(v)])
    elseif v isa AbstractString
        ccall(f.string, Ptr{Cvoid}, (Cstring,), String(v))
    elseif v isa AbstractVector{<:AbstractString}
        c = ccall(f.cell, Ptr{Cvoid}, (Cint, Cint), length(v), 1)
        for (i, s) in enumerate(v)
            ccall(f.cell_set, Cvoid, (Ptr{Cvoid}, Cint, Ptr{Cvoid}), c, i - 1, _mx(f, s))
        end
        c
    elseif v isa AbstractMatrix
        A = Matrix{Float64}(v)
        ccall(f.double, Ptr{Cvoid}, (Cint, Cint, Ptr{Float64}), size(A, 1), size(A, 2), A)
    elseif v isa AbstractVector
        A = Vector{Float64}(v)
        ccall(f.double, Ptr{Cvoid}, (Cint, Cint, Ptr{Float64}), length(A), 1, A)
    elseif v isa AbstractDict
        s = ccall(f.mkstruct, Ptr{Cvoid}, ())
        for (k, x) in v
            ccall(f.struct_set, Cvoid, (Ptr{Cvoid}, Cstring, Ptr{Cvoid}), s, String(k), _mx(f, x))
        end
        s
    else
        throw(ArgumentError("bytecode: cannot pass a $(typeof(v)) to the MEX file"))
    end
end

function _unmx(f, p::Ptr{Cvoid})
    p == C_NULL && return nothing
    m = Ref{Csize_t}(0); n = Ref{Csize_t}(0)
    cls = ccall(f.info, Cint, (Ptr{Cvoid}, Ptr{Csize_t}, Ptr{Csize_t}), p, m, n)
    if cls == 6                                                      # double
        out = Matrix{Float64}(undef, Int(m[]), Int(n[]))
        if length(out) > 0
            src = ccall(f.data, Ptr{Float64}, (Ptr{Cvoid},), p)
            unsafe_copyto!(pointer(out), src, length(out))
        end
        return out
    elseif cls == 2                                                  # struct array
        nel = Int(ccall(f.nel, Csize_t, (Ptr{Cvoid},), p))
        nf = Int(ccall(f.nfields, Cint, (Ptr{Cvoid},), p))
        names = [unsafe_string(ccall(f.fieldname, Cstring, (Ptr{Cvoid}, Cint), p, i - 1)) for i in 1:nf]
        return [Dict{String,Any}(names[i] => _unmx(f, ccall(f.fieldvalue_at, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint), p, e - 1, i - 1))
                                 for i in 1:nf) for e in 1:nel]
    end
    nothing                                                          # logicals, chars and cells are not returned by the MEX file
end

"""
    bytecode_mex(args...; nlhs=1) -> (outputs::Vector{Any}, printed::String)

`[o1, ...] = bytecode(args...)` of Dynare's MEX file. Throws `BytecodeFailure` where the MEX file stops with `mexErrMsgTxt` (Dynare's
message in `msg`) and `BytecodeError` where it would call a MATLAB function that is not available here (`ilu`, `gmres`, `bicgstab`,
the user's external functions): those are refused, not replaced.
"""
function bytecode_mex(args...; nlhs::Int=1)
    bytecode_library()
    f = _bytecode_fns[]
    lock(_bytecode_lock) do
        ccall(f.reset, Cvoid, ())
        prhs = Ptr{Cvoid}[_mx(f, a) for a in args]
        plhs = fill(Ptr{Cvoid}(C_NULL), max(nlhs, 1))
        err = zeros(UInt8, 4096)
        rc = GC.@preserve prhs plhs err ccall(f.call, Cint, (Cstring, Cint, Ptr{Ptr{Cvoid}}, Cint, Ptr{Ptr{Cvoid}}, Ptr{UInt8}, Cint),
                                              "bytecode", nlhs, plhs, length(prhs), prhs, err, length(err))
        printed = unsafe_string(ccall(f.printed, Cstring, ()))
        if rc != 0
            msg = String(err[1:something(findfirst(==(0x00), err), length(err) + 1)-1])
            occursin("is not available outside MATLAB/Octave", msg) &&
                throw(BytecodeError("$msg; JDyn does not substitute another solver or function for it"))
            throw(BytecodeFailure(msg))
        end
        outs = Any[_unmx(f, plhs[i]) for i in 1:nlhs]
        outs, printed
    end
end

# ------------------------------------------------------------------------------------------------------------ the model
"The options (lower case words) of the `model` and `model_options` statements of the macro-expanded .mod file, e.g. `Set([\"block\", \"bytecode\"])`."
function model_block_options(m::Model)
    get!(m.cache, :model_block_options) do
        modfile = joinpath(m.mod_dir, m.name * ".mod")
        text = try
            isfile(modfile) ? macro_expanded_text(modfile) : ""
        catch
            ""
        end
        text = replace(text, r"/\*.*?\*/"s => "")
        text = replace(text, r"(//|%)[^\n]*" => "")
        opts = Set{String}()
        for mt in eachmatch(r"\bmodel(?:_options)?\s*\(([^)]*)\)\s*;", text)
            for o in split(mt.captures[1], ",")
                o = strip(o)
                isempty(o) || push!(opts, lowercase(strip(first(split(o, "=")))))
            end
        end
        opts
    end
end

"Whether the model asks for Dynare's bytecode solvers (`model(bytecode)`, `model_options(bytecode)`)."
uses_bytecode(m::Model) = "bytecode" in model_block_options(m)
"Whether the model has the `block` option."
uses_block(m::Model) = "block" in model_block_options(m)

"A one-off `onlymodel` run of the preprocessor (MATLAB language, so `driver.m` and the bytecode files) in a scratch folder: its path."
function _bytecode_scratch(m::Model)
    get!(m.cache, :bytecode_scratch) do
        exe = find_preprocessor()
        modfile = joinpath(m.mod_dir, m.name * ".mod")
        isfile(modfile) || throw(BytecodeError("the .mod file $modfile is not there: the bytecode files need the preprocessor"))
        text = macro_expanded_text(modfile)
        text = replace(text, r"\bmodel\s*\(([^()]*)\)" => s -> begin
            inner = join(filter(o -> strip(o) != "use_dll", split(match(r"\(([^()]*)\)", s).captures[1], ",")), ",")
            isempty(strip(inner)) ? "model" : "model($inner)"
        end)
        tmp = mktempdir()
        _keep_private_folder!(m, tmp, tmp)               # deleted once the model is no longer in use
        write(joinpath(tmp, m.name * ".mod"), text)
        out = IOBuffer(); err = IOBuffer()
        proc = run(pipeline(ignorestatus(Cmd(`$exe $(m.name).mod onlymodel -I$(m.mod_dir)`; dir=tmp)); stdout=out, stderr=err))
        (proc.exitcode == 0 && isfile(joinpath(tmp, m.name, "model", "bytecode", "dynamic.cod"))) ||
            throw(BytecodeError("the preprocessor wrote no bytecode files for the model:\n$(String(take!(out)))\n$(String(take!(err)))"))
        tmp
    end
end

"""
`M_.fname` as the MEX file needs it: the folder holding `model/bytecode/{static,dynamic}.{cod,bin}` (and `block/`). The files the
preprocessor wrote next to the JSON when the model was loaded, else those of a scratch `onlymodel` run.
"""
function bytecode_fname(m::Model)
    here = abspath(joinpath(m.mod_dir, m.name))
    isfile(joinpath(here, "model", "bytecode", "dynamic.cod")) && return here
    joinpath(_bytecode_scratch(m), m.name)
end

"`M_.block_structure` and `M_.block_structure_stat` of the preprocessor's driver (a scratch `onlymodel` run), parsed into Dicts."
function bytecode_block_structure(m::Model)
    get!(m.cache, :bytecode_block_structure) do
        driver = joinpath(_bytecode_scratch(m), "+" * m.name, "driver.m")
        isfile(driver) || throw(BytecodeError("the preprocessor wrote no driver.m with the block decomposition"))
        _parse_block_structure(read(driver, String))
    end
end

function _bc_vec(s::AbstractString)
    s = replace(s, r"int32\(|\)|\[|\]|," => " ")
    Float64[parse(Float64, t) for t in split(s)]
end

function _parse_block_structure(text::AbstractString)
    out = Dict{String,Any}("dynamic" => Dict{String,Any}("blocks" => Dict{Int,Dict{String,Any}}(), "time_recursive" => false, "tmp_nbr" => 0),
                           "static" => Dict{String,Any}("blocks" => Dict{Int,Dict{String,Any}}(), "time_recursive" => false, "tmp_nbr" => 0))
    mt = match(r"(?m)^M_\.block_structure\.time_recursive\s*=\s*(true|false)\s*;", text)
    mt === nothing || (out["dynamic"]["time_recursive"] = mt.captures[1] == "true")
    mt = match(r"(?m)^M_\.block_structure\.dyn_tmp_nbr\s*=\s*(\d+)\s*;", text)
    mt === nothing || (out["dynamic"]["tmp_nbr"] = parse(Int, mt.captures[1]))
    mt = match(r"(?m)^M_\.block_structure_stat\.tmp_nbr\s*=\s*(\d+)\s*;", text)
    mt === nothing || (out["static"]["tmp_nbr"] = parse(Int, mt.captures[1]))
    for mt in eachmatch(r"(?m)^M_\.block_structure(_stat)?\.block\((\d+)\)\.(\w+)\s*=\s*(.*?)\s*;\s*$", text)
        which = mt.captures[1] === nothing ? "dynamic" : "static"
        k, field, val = parse(Int, mt.captures[2]), String(mt.captures[3]), String(mt.captures[4])
        blk = get!(out[which]["blocks"], k) do; Dict{String,Any}(); end
        if field in ("Simulation_Type", "endo_nbr", "mfs")
            blk[field] = Int(parse(Float64, val))
        elseif field in ("variable", "equation", "g1_sparse_rowval", "g1_sparse_colval", "g1_sparse_colptr", "bytecode_jacob_cols_to_sparse")
            blk[field] = Int.(_bc_vec(val))
        elseif field == "is_linear"
            blk[field] = strip(val) == "true"
        end
    end
    out
end

# ----------------------------------------------------------------------------------------------------------- the structs
function _bc_M(m::Model, fname)
    Dict{String,Any}("maximum_lag" => Float64(m.info["maximum_lag"]), "maximum_lead" => Float64(m.info["maximum_lead"]), "fname" => fname,
                     "endo_names" => String.(m.endo_names), "exo_names" => String.(m.exo_names),
                     "exo_det_names" => exo_det_names(m), "param_names" => String.(m.param_names))
end

"""
The fields of `options_` that bytecode.cc and Interpreter.cc read. `tolf` is `options_.dynatol.f` for the dynamic problem and
`options_.solve_tolf` for the static one (the MEX file picks by the call type); `maxit` is `options_.simul.maxit` and
`options_.steady.maxit`. The iterative-solver fields (read for stack_solve_algo 2 and 3 and solve_algo 7 and 8, refused here) hold
Dynare's defaults.
"""
function _bc_options(; stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50, markowitz=BYTECODE_DEFAULT_MARKOWITZ,
                     minimal_solving_periods=BYTECODE_DEFAULT_MINIMAL_SOLVING_PERIODS, verbosity=0)
    ilu = Dict{String,Any}("type" => "ilutp", "droptol" => 1e-12, "udiag" => true)
    Dict{String,Any}("verbosity" => Float64(verbosity),
                     "simul" => Dict{String,Any}("maxit" => Float64(maxit), "iter_tol" => zeros(0, 0), "iter_maxit" => 500.0,
                                                 "gmres_restart" => 100.0, "incomplete_lu" => ilu, "preconditioner" => "incomplete_lu"),
                     "steady" => Dict{String,Any}("maxit" => Float64(maxit), "incomplete_lu" => ilu),
                     "markowitz" => Float64(markowitz), "minimal_solving_periods" => Float64(minimal_solving_periods),
                     "stack_solve_algo" => Float64(stack_solve_algo), "solve_algo" => Float64(solve_algo),
                     "solve_tolf" => Float64(tolf), "dynatol" => Dict{String,Any}("f" => Float64(tolf)))
end

"Refuse what the MEX file would hand to MATLAB (`ilu`, `gmres`, `bicgstab`), or what Dynare itself refuses with the bytecode option."
function bytecode_refuse_unsupported(; stack_solve_algo=nothing, solve_algo=nothing)
    if solve_algo !== nothing && Int(solve_algo) in (7, 8)
        throw(BytecodeError("solve_algo=$(Int(solve_algo)) with the bytecode option is GMRES/BiCGStab with an incomplete LU preconditioner, " *
                            "which the bytecode MEX file runs with MATLAB's ilu, gmres and bicgstab; JDyn has no such callbacks and does " *
                            "not substitute another solver"))
    end
    if stack_solve_algo !== nothing
        a = Int(stack_solve_algo)
        a in (2, 3) && throw(BytecodeError("stack_solve_algo=$a with the bytecode option is GMRES/BiCGStab with an incomplete LU " *
                                           "preconditioner, which the bytecode MEX file runs with MATLAB's ilu, gmres and bicgstab; JDyn " *
                                           "has no such callbacks and does not substitute another solver"))
        a in (8, 9, 10) && throw(ArgumentError("perfect_foresight_solver: bytecode is not compatible with stack_solve_algo=$a"))
    end
    nothing
end

_bc_show(printed::AbstractString) = (isempty(printed) || print(stdout, printed); nothing)

# ------------------------------------------------------------------------------------------------------------------ calls
"""
`bytecode('dynamic'[, 'block_decomposed'], M_, options_, y, exo_simul, M_.params, steady_state, periods)` of
perfect_foresight_solver_core.m. `endo` is `endo_nbr x (lag + periods + lead)`, `exo` `(lag + periods + lead) x exo_nbr`. Returns
`(endo, success)`: where the MEX file stops with an error the input comes back and `success` is false (Dynare's `catch`), the message
being printed at `options_.verbosity >= 1`.
"""
function bytecode_simulate(m::Model, endo, exo, params, ss, periods; stack_solve_algo, tolf, maxit, markowitz, minimal_solving_periods,
                           solve_algo=4, block::Bool=false, verbose::Bool=false)
    bytecode_refuse_unsupported(stack_solve_algo=stack_solve_algo)
    fname = bytecode_fname(m)
    o = _bc_options(; stack_solve_algo, solve_algo, tolf, maxit, markowitz, minimal_solving_periods, verbosity=verbose ? 1 : 0)
    ssv = Vector{Float64}(vec(ss))
    args = Any["dynamic"]
    block && push!(args, "block_decomposed")
    append!(args, Any[_bc_M(m, fname), o, Matrix{Float64}(endo), Matrix{Float64}(exo), Vector{Float64}(params),
                      block ? reshape(ssv, :, 1) : repeat(ssv, 1, periods + 2), Float64(periods)])
    try
        outs, printed = bytecode_mex(args...; nlhs=1)
        verbose && _bc_show(printed)
        return Matrix{Float64}(outs[1]), true
    catch e
        e isa BytecodeFailure || rethrow()
        verbose && println(e.msg)
        return Matrix{Float64}(endo), false
    end
end

function _bc_default_options()
    _bc_options(; stack_solve_algo=0, solve_algo=4, tolf=1e-5, maxit=50)
end

"""
compute_maxerror.m's `bytecode('dynamic', 'evaluate', M_, options_, endo_simul, exo_simul, M_.params, steady_state, periods)`: the residuals
(`endo_nbr x periods`). `exo` is `(lag + periods + lead) x exo_nbr`.
"""
function bytecode_residuals(m::Model, endo, exo, params, ss, periods)
    fname = bytecode_fname(m)
    try
        outs, _ = bytecode_mex("dynamic", "evaluate", _bc_M(m, fname), _bc_default_options(), Matrix{Float64}(endo), Matrix{Float64}(exo),
                               Vector{Float64}(params), Vector{Float64}(vec(ss)), Float64(periods); nlhs=1)
        return Matrix{Float64}(outs[1])
    catch e
        e isa BytecodeFailure && throw(BytecodeError("bytecode evaluate failed: $(e.msg)"))
        rethrow()
    end
end

"""
`dynamicmodel` of sim1_lbj.m for `options_.bytecode`: `[r, s] = bytecode('dynamic', 'evaluate', M_, options_, y3n, x3n, M_.params,
steadystate, 1)` with `y3n` the `endo_nbr x 3` and `x3n` the `3 x exo_nbr` values of the period. Returns the residuals and `s.g1`
(the dense `endo_nbr x (nyp + endo_nbr + nyf)` Jacobian of the existing entries) and `s.g1_x`.
"""
function bytecode_evaluate_period(m::Model, y3n, x3n, params, ss)
    fname = bytecode_fname(m)
    try
        outs, _ = bytecode_mex("dynamic", "evaluate", _bc_M(m, fname), _bc_default_options(), Matrix{Float64}(y3n), Matrix{Float64}(x3n),
                               Vector{Float64}(params), Vector{Float64}(vec(ss)), 1.0; nlhs=2)
        loc = outs[2][1]
        return vec(Matrix{Float64}(outs[1])), Matrix{Float64}(loc["g1"]), loc
    catch e
        e isa BytecodeFailure && throw(BytecodeError("bytecode evaluate failed: $(e.msg)"))
        rethrow()
    end
end

"""
The `bytecode_wrapper` of solve_block_decomposed_problem.m: `[r, g1, ypath, T] = bytecode('evaluate', 'dynamic', 'block_decomposed',
'block=<k>', M_, options_, ypath, xpath, params, ys, 1, true, T)` for one period of block `k` (1-based); `ypath` is `endo_nbr x 3`,
`xpath` `3 x exo_nbr` and `T` the period's temporary terms.
"""
function bytecode_evaluate_block_dynamic(m::Model, k::Int, ypath, xpath, params, ss, T)
    fname = bytecode_fname(m)
    try
        outs, _ = bytecode_mex("evaluate", "dynamic", "block_decomposed", "block=$k", _bc_M(m, fname), _bc_default_options(),
                               Matrix{Float64}(ypath), Matrix{Float64}(xpath), Vector{Float64}(params), Vector{Float64}(vec(ss)), 1.0, true,
                               Vector{Float64}(vec(T)); nlhs=4)
        return vec(Matrix{Float64}(outs[1])), Matrix{Float64}(outs[2]), Matrix{Float64}(outs[3]), vec(Matrix{Float64}(outs[4]))
    catch e
        e isa BytecodeFailure && throw(BytecodeError("bytecode evaluate failed: $(e.msg)"))
        rethrow()
    end
end

"""
`bytecode('static'[, 'block_decomposed'], M_, options_, ys_init, exo_ss, params)` of evaluate_steady_state.m for `solve_algo` 5 to 8
(7 and 8 are refused). Returns `(ys, failed)`: `failed` where the MEX file stops with an error (Dynare: `check = 1`).
"""
function bytecode_static_solve(m::Model, ys_init, exo_ss, params; solve_algo, tolf, maxit, markowitz, block::Bool, verbose::Bool=false)
    bytecode_refuse_unsupported(solve_algo=solve_algo)
    fname = bytecode_fname(m)
    o = _bc_options(; stack_solve_algo=0, solve_algo, tolf, maxit, markowitz, verbosity=verbose ? 1 : 0)
    args = Any["static"]
    block && push!(args, "block_decomposed")
    append!(args, Any[_bc_M(m, fname), o, reshape(Vector{Float64}(ys_init), :, 1), reshape(Vector{Float64}(exo_ss), :, 1), Vector{Float64}(params)])
    try
        outs, printed = bytecode_mex(args...; nlhs=1)
        verbose && _bc_show(printed)
        return vec(Matrix{Float64}(outs[1])), false
    catch e
        e isa BytecodeFailure || rethrow()
        verbose && println(e.msg)
        return Vector{Float64}(ys_init), true
    end
end

"""
The static residual and Jacobian. Without `block_number`: `bytecode(M_, options_, y, exo, params, y, 1, exo, 'evaluate', 'static')` of
evaluate_steady_state.m (`[r, s]`, the Jacobian `s.g1`). With `block_number` (1-based): the block's `[r, g1, y, T]` of
`block_bytecode_mfs_steadystate`, `T` the temporary terms vector (NaN-filled at the first call).
"""
function bytecode_static_evaluate(m::Model, y, x, params; block_number=nothing, T=nothing)
    fname = bytecode_fname(m)
    yv = reshape(Vector{Float64}(y), :, 1); xv = reshape(Vector{Float64}(x), :, 1); p = Vector{Float64}(params)
    try
        if block_number === nothing
            outs, _ = bytecode_mex(_bc_M(m, fname), _bc_default_options(), yv, xv, p, yv, 1.0, xv, "evaluate", "static"; nlhs=2)
            return vec(Matrix{Float64}(outs[1])), Matrix{Float64}(outs[2])
        end
        outs, _ = bytecode_mex(_bc_M(m, fname), _bc_default_options(), yv, xv, p, yv, 1.0, yv, reshape(Vector{Float64}(T), :, 1),
                               "evaluate", "static", "block_decomposed", "block=$(Int(block_number))"; nlhs=4)
        return vec(Matrix{Float64}(outs[1])), Matrix{Float64}(outs[2]), vec(Matrix{Float64}(outs[3])), vec(Matrix{Float64}(outs[4]))
    catch e
        e isa BytecodeFailure && throw(BytecodeError("bytecode evaluate failed: $(e.msg)"))
        rethrow()
    end
end

"evaluate_static_model.m for `options_.bytecode`: `bytecode('evaluate', 'static', M_, options_, ys, exo_ss, params, ys, 1)`, the static residuals."
function bytecode_static_residual(m::Model, y, x, params)
    fname = bytecode_fname(m)
    yv = reshape(Vector{Float64}(y), :, 1)
    try
        outs, _ = bytecode_mex("evaluate", "static", _bc_M(m, fname), _bc_default_options(), yv, reshape(Vector{Float64}(x), :, 1),
                               Vector{Float64}(params), yv, 1.0; nlhs=1)
        return vec(Matrix{Float64}(outs[1]))
    catch e
        e isa BytecodeFailure && throw(BytecodeError("bytecode evaluate failed: $(e.msg)"))
        rethrow()
    end
end

"""
print_bytecode_static_model.m / print_bytecode_dynamic_model.m: `bytecode('print', 'static'|'dynamic', ...)`, the MEX file's own listing
(returned, and printed to `io`).
"""
function bytecode_print_model(m::Model, kind::AbstractString, ss, exo, params; io::IO=stdout)
    fname = bytecode_fname(m)
    block = uses_block(m)
    o = _bc_options(; verbosity=1)
    ssv = reshape(Vector{Float64}(ss), :, 1); exov = Vector{Float64}(exo); p = Vector{Float64}(params)
    mid = block ? Any["block_decomposed"] : Any[]
    args = if kind == "static"
        Any["print", "static", mid..., _bc_M(m, fname), o, ssv, reshape(exov, :, 1), p]
    else
        k = Int(m.info["maximum_lead"]) + Int(m.info["maximum_lag"]) + 1
        Any["print", "dynamic", mid..., _bc_M(m, fname), o, repeat(ssv, 1, k), repeat(reshape(exov, 1, :), k, 1), p, ssv, 1.0]
    end
    try
        _, printed = bytecode_mex(args...; nlhs=0)
        print(io, printed)
        return printed
    catch e
        e isa BytecodeFailure && throw(BytecodeError("bytecode print failed: $(e.msg)"))
        rethrow()
    end
end

# ------------------------------------------------------------------------------------------------------- the steady state
"`options_.markowitz` as the statements left it (a `steady(markowitz=...)` or `options_.markowitz = ...`), or the override of a terminal steady state."
function _bc_markowitz(m::Model)
    ov = get(m.cache, :bytecode_steady_markowitz, nothing)
    ov === nothing || return Float64(ov)
    so = get(m.options, "steady", Dict{String,Any}())
    haskey(so, "markowitz") && return Float64(so["markowitz"])
    Float64(solver_option(m, "markowitz", BYTECODE_DEFAULT_MARKOWITZ))
end

"""
The numerical branch of evaluate_steady_state.m for `options_.bytecode`: `solve_algo` 5 and 6 run in the MEX file on the whole model
(`block_decomposed` with `block`; 7 and 8 are refused); the other values go through `dynare_solve` on the MEX file's residuals and Jacobian
(the whole model), or block after block with `block_bytecode_mfs_steadystate` and the MEX file's `evaluate` of each block (`block`).
Returns the steady state; throws `SteadyStateError` where Dynare sets `check = 1`.
"""
function _bytecode_steady(m::Model, y0, x, params; tolf, tolx, maxit, algo::Int, factor::Float64=1.0)
    (0 <= algo <= 14) || throw(SteadyStateError("STEADY: solve_algo must be between 0 and 14"))
    algo == 11 && throw(SteadyStateError("STEADY: you can't use solve_algo = 11 under Octave"))
    block = uses_block(m)
    mk = _bc_markowitz(m)
    verbose = false
    fail(msg="") = throw(SteadyStateError("steady state not found with the bytecode option (solve_algo=$algo)" * (isempty(msg) ? "" : ": $msg")))
    if 5 <= algo <= 8
        ys, failed = bytecode_static_solve(m, y0, x, params; solve_algo=algo, tolf=tolf, maxit=maxit, markowitz=mk, block=block, verbose=verbose)
        failed && fail("the bytecode MEX file stopped with an error")
        return ys
    end
    algo in (1, 2, 4, 9, 12, 13, 14) ||
        throw(BytecodeError("solve_algo=$algo with the bytecode option: dynare_solve's algorithm $algo is not ported to JDyn, and JDyn does not substitute another solver for the bytecode option"))
    rng = dynare_rng(m)
    bugs = _model_replicate_bugs(m)
    solve(fun, jac, z0) = _dynare_solve(fun, jac, z0; tolf=tolf, tolx=tolx, maxit=maxit, rng=rng, algo=algo, factor=factor, bugs=bugs, flags=solve_flags(m))
    if !block
        last = Ref{Any}(nothing)
        ev(y) = (last[] !== nothing && last[][1] == y) ? last[][2] : (r = bytecode_static_evaluate(m, y, x, params); last[] = (copy(y), r); r)
        ys, ok = try
            z, ok, = solve(y -> ev(y)[1], y -> ev(y)[2], Vector{Float64}(y0))
            z, ok
        catch e
            e isa BytecodeError && occursin("evaluate failed", e.msg) ? (Vector{Float64}(y0), false) : rethrow()
        end
        ok || fail()
        return ys
    end
    st = bytecode_block_structure(m)["static"]
    ys = Vector{Float64}(y0)
    T = fill(NaN, st["tmp_nbr"])
    for b in sort!(collect(keys(st["blocks"])))
        blk = st["blocks"][b]
        if blk["Simulation_Type"] != 1 && blk["Simulation_Type"] != 2
            mfs = blk["mfs"]
            idx = mfs > 0 ? blk["variable"][blk["endo_nbr"]-mfs+1:end] : Int[]
            base = copy(ys); Tb = copy(T)
            last = Ref{Any}(nothing)
            function evb(z)
                (last[] !== nothing && last[][1] == z) && return last[][2]
                yall = copy(base); yall[idx] = z
                r, g1, _, _ = bytecode_static_evaluate(m, yall, x, params; block_number=b, T=Tb)
                out = (r, g1[:, end-mfs+1:end])
                last[] = (copy(z), out)
                out
            end
            ok = true
            try
                z, ok, = solve(z -> evb(z)[1], z -> evb(z)[2], ys[idx])
                ok && (ys[idx] = z)
            catch e
                e isa BytecodeError && occursin("evaluate failed", e.msg) ? (ok = false) : rethrow()
            end
            ok || fail("block $b")
        end
        try
            _, _, ys, T = bytecode_static_evaluate(m, ys, x, params; block_number=b, T=T)
        catch e
            e isa BytecodeError && occursin("evaluate failed", e.msg) ? fail("block $b: $(e.msg)") : rethrow()
        end
    end
    ys
end
