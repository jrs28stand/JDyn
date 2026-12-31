# Dynare 7.2's Fortran MEX files (k_order_simul, k_order_mean, folded_to_unfolded_dr, local_state_space_iteration_k and _3),
# compiled unchanged into deps/korder/libjdyn_mex.so (build_mex.sh) behind a small in-memory implementation of the MEX API
# (jdyn_mex_capi.cc), and called with `ccall` (port of pydyn.korder.mex_call).
using Libdl

const _mex_lib = Ref{Ptr{Cvoid}}(C_NULL)
const _mex_lock = ReentrantLock()

default_mex_library() = joinpath(dirname(@__DIR__), "deps", "korder", "libjdyn_mex." * Libdl.dlext)

"""
    mex_library() -> String

Path of the library holding Dynare's Fortran MEX files: the environment variable `JDYN_MEX_LIB`, else
`deps/korder/libjdyn_mex.so` (built by `deps/korder/build_mex.sh`; needs gfortran). Loads it on first use.
"""
function mex_library()
    _NO_COMPILED[] && throw(KOrderError("the library with Dynare's Fortran MEX files was not found (JDynCore._NO_COMPILED is set)"))
    lock(_mex_lock) do
        if _mex_lib[] == C_NULL
            cands = String[]
            haskey(ENV, "JDYN_MEX_LIB") && push!(cands, ENV["JDYN_MEX_LIB"])
            push!(cands, default_mex_library())
            i = findfirst(isfile, cands)
            i === nothing && throw(KOrderError("the library with Dynare's Fortran MEX files was not found (looked for $(join(cands, ", "))); " *
                                               "build it with `deps/korder/build_mex.sh /path/to/dynare-7.2` (needs gfortran) or set JDYN_MEX_LIB"))
            # Opened with dlmopen in a namespace of its own, like the reference LAPACK (reflapack.jl): in the process's base namespace
            # the library's liblapack.so.3 / libblas.so.3 dependencies are satisfied by Julia's OpenBLAS (same SONAME, already loaded),
            # and gensylv's Schur decomposition then differs from Octave's (netlib LAPACK) in the last bit.
            h = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, cands[i], 1)      # LM_ID_NEWLM, RTLD_LAZY
            _mex_lib[] = h != C_NULL ? h : Libdl.dlopen(cands[i], Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL)
        end
        return "ok"
    end
end

"Whether the library with Dynare's Fortran MEX files can be loaded."
mex_available() = try; mex_library(); true; catch e; e isa KOrderError ? false : rethrow(); end

struct MexError <: Exception
    msg::String
end
Base.showerror(io::IO, e::MexError) = print(io, e.msg)

# the library's entry points, looked up once per library handle (a dlsym by name on every foreign call was a fifth of a simulation's time)
const _MEX_SYMS = Dict{Symbol,Ptr{Cvoid}}()
const _MEX_SYMS_LIB = Ref{Ptr{Cvoid}}(C_NULL)
function _msym(name::Symbol)
    h = _mex_lib[]
    if h != _MEX_SYMS_LIB[]
        empty!(_MEX_SYMS)
        _MEX_SYMS_LIB[] = h
    end
    get!(() -> Libdl.dlsym(h, name), _MEX_SYMS, name)
end

"""
    mex_call(name, nlhs, args...) -> Vector

Call Dynare's MEX file `name` as MATLAB would: `args` are numbers (double scalars), `Bool` (logical scalars), vectors (columns),
matrices (double), sparse matrices (`SparseMatrixCSC`), `AbstractDict`s (1x1 structs, recursively) and strings; returns the `nlhs` outputs as matrices (or Dicts for structs).
Throws `MexError` with the MEX file's own message when it calls `mexErrMsgTxt`.
"""
function mex_call(name::AbstractString, nlhs::Integer, args...)
    mex_library()
    lock(_mex_lock) do
        ccall(_msym(:jdyn_mx_reset), Cvoid, ())
        try
            to_mx(a) = begin
                if a isa AbstractDict
                    st = ccall(_msym(:jdyn_mx_struct), Ptr{Cvoid}, ())
                    for (k, v) in a
                        ccall(_msym(:jdyn_mx_struct_set), Cvoid, (Ptr{Cvoid}, Cstring, Ptr{Cvoid}), st, String(k), to_mx(v))
                    end
                    st
                elseif a isa SparseMatrixCSC
                    S = dropzeros(SparseMatrixCSC{Float64,Int}(a))          # Octave stores no zeros
                    cp, rv, vv = Int64.(S.colptr .- 1), Int64.(S.rowval .- 1), Vector{Float64}(S.nzval)
                    ccall(_msym(:jdyn_mx_sparse), Ptr{Cvoid}, (Cint, Cint, Clong, Ptr{Clong}, Ptr{Clong}, Ptr{Float64}),
                          size(S, 1), size(S, 2), length(vv), cp, isempty(rv) ? Int64[0] : rv, isempty(vv) ? Float64[0.0] : vv)
                elseif a isa Bool
                    ccall(_msym(:jdyn_mx_logical), Ptr{Cvoid}, (Cint,), Int(a))
                elseif a isa AbstractString
                    ccall(_msym(:jdyn_mx_string), Ptr{Cvoid}, (Cstring,), String(a))
                else
                    # a Vector{Float64} or Matrix{Float64} is passed as it is (jdyn_mx_double copies the data); anything else is converted first
                    M = a isa Number ? fill(Float64(a), 1, 1) : a isa Vector{Float64} ? a : a isa AbstractVector ? Vector{Float64}(a) :
                        a isa Matrix{Float64} ? a : Matrix{Float64}(a)
                    ccall(_msym(:jdyn_mx_double), Ptr{Cvoid}, (Cint, Cint, Ptr{Float64}), size(M, 1), size(M, 2), isempty(M) ? C_NULL : M)
                end
            end
            function from_mx(p)
                m, n = Ref{Csize_t}(0), Ref{Csize_t}(0)
                cls = ccall(_msym(:jdyn_mx_info), Cint, (Ptr{Cvoid}, Ptr{Csize_t}, Ptr{Csize_t}), p, m, n)
                if cls == 2
                    d = Dict{String,Any}()
                    for i in 0:ccall(_msym(:jdyn_mx_nfields), Cint, (Ptr{Cvoid},), p)-1
                        v = ccall(_msym(:jdyn_mx_fieldvalue), Ptr{Cvoid}, (Ptr{Cvoid}, Cint), p, i)
                        v == C_NULL && continue
                        d[unsafe_string(ccall(_msym(:jdyn_mx_fieldname), Cstring, (Ptr{Cvoid}, Cint), p, i))] = from_mx(v)
                    end
                    return d
                end
                cls == 6 || throw(MexError("mex_call: unexpected output class $cls from $name"))
                out = Matrix{Float64}(undef, Int(m[]), Int(n[]))
                isempty(out) && return out
                ptr = ccall(_msym(:jdyn_mx_data), Ptr{Float64}, (Ptr{Cvoid},), p)
                copyto!(out, unsafe_wrap(Array, ptr, length(out)))
                out
            end
            prhs = Ptr{Cvoid}[to_mx(a) for a in args]
            isempty(prhs) && push!(prhs, C_NULL)
            plhs = fill(C_NULL, max(nlhs, 1))
            err = zeros(UInt8, 2048)
            rc = GC.@preserve prhs plhs err ccall(_msym(:jdyn_mex_call), Cint,
                    (Cstring, Cint, Ptr{Ptr{Cvoid}}, Cint, Ptr{Ptr{Cvoid}}, Ptr{UInt8}, Cint),
                    String(name), nlhs, plhs, length(args), prhs, err, length(err))
            printed = unsafe_string(ccall(_msym(:jdyn_mx_printed), Cstring, ()))
            isempty(printed) || print(printed)
            rc == 0 || throw(MexError(unsafe_string(pointer(err))))
            return Any[plhs[i] == C_NULL ? nothing : from_mx(plhs[i]) for i in 1:nlhs]
        finally
            ccall(_msym(:jdyn_mx_reset), Cvoid, ())
        end
    end
end
