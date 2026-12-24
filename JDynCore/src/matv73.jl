# MAT-files of version 7.3 (HDF5), read through the HDF5 C library (HDF5_jll). HDF5.jl and MAT.jl are not used here: loading either of them
# in the middle of a run makes Julia throw away most of JDyn's compiled code (their new methods of `convert`, `lastindex`, ... apply to
# it), and the next run compiles for a minute. The library alone adds no methods and loads in 0.06 s.
#
# The conventions are MATLAB's: a variable is a dataset (numbers, characters, cells as references) or a group (structs, sparse matrices) whose
# class is the attribute MATLAB_class; an array without elements holds its dimensions. Values come out as `mat_read` gives those of the other
# versions. MATLAB's own objects (string, datetime, table, classdef) go to MAT.jl (`_M5Other`).

const _H5_SYMS = Dict{Symbol,Ptr{Cvoid}}()
const _H5_LIB = Ref{Ptr{Cvoid}}(C_NULL)
function _h5(s::Symbol)::Ptr{Cvoid}
    if _H5_LIB[] == C_NULL
        J = Base.require(@__MODULE__, :HDF5_jll)
        path = Base.invokelatest(getproperty, J, :libhdf5_path)::String
        _H5_LIB[] = Libdl.dlopen(path)
        ccall(Libdl.dlsym(_H5_LIB[], :H5open), Cint, ())
        ccall(Libdl.dlsym(_H5_LIB[], :H5Eset_auto2), Cint, (Int64, Ptr{Cvoid}, Ptr{Cvoid}), 0, C_NULL, C_NULL)      # errors are ours to report
    end
    get!(() -> Libdl.dlsym(_H5_LIB[], s), _H5_SYMS, s)
end
_h5ok(r::Integer, what::String) = r < 0 ? error("MAT-file (version 7.3): $what failed") : r
"The library's id of a predefined type, for example `:H5T_NATIVE_DOUBLE_g`."
_h5type(s::Symbol) = unsafe_load(Ptr{Int64}(_h5(s)))
const _H5_NATIVE = Dict{DataType,Symbol}(Float64 => :H5T_NATIVE_DOUBLE_g, Float32 => :H5T_NATIVE_FLOAT_g, Int8 => :H5T_NATIVE_INT8_g, UInt8 => :H5T_NATIVE_UINT8_g,
    Int16 => :H5T_NATIVE_INT16_g, UInt16 => :H5T_NATIVE_UINT16_g, Int32 => :H5T_NATIVE_INT32_g, UInt32 => :H5T_NATIVE_UINT32_g,
    Int64 => :H5T_NATIVE_INT64_g, UInt64 => :H5T_NATIVE_UINT64_g)
const _H5_CLASSES = Dict{String,DataType}("double" => Float64, "single" => Float32, "int8" => Int8, "uint8" => UInt8, "int16" => Int16, "uint16" => UInt16,
    "int32" => Int32, "uint32" => UInt32, "int64" => Int64, "uint64" => UInt64, "logical" => Bool)

_h5close(f::Symbol, id::Int64) = (ccall(_h5(f), Cint, (Int64,), id); nothing)
_h5dims(space::Int64) = begin
    n = Int(_h5ok(ccall(_h5(:H5Sget_simple_extent_ndims), Cint, (Int64,), space), "reading the dimensions"))
    d = Vector{UInt64}(undef, n)
    n > 0 && ccall(_h5(:H5Sget_simple_extent_dims), Cint, (Int64, Ptr{UInt64}, Ptr{UInt64}), space, d, C_NULL)
    Int.(reverse(d))                                   # C order in the file: MATLAB's dimensions backwards
end
_h5has(id::Int64, name::String) = ccall(_h5(:H5Aexists), Cint, (Int64, Cstring), id, name) > 0

"`f(attribute, its type, its dimensions)`"
function _h5attr(@nospecialize(f::Function), id::Int64, name::String)
    a = _h5ok(ccall(_h5(:H5Aopen), Int64, (Int64, Cstring, Int64), id, name, 0), "opening the attribute $name")
    t = ccall(_h5(:H5Aget_type), Int64, (Int64,), a)
    s = ccall(_h5(:H5Aget_space), Int64, (Int64,), a)
    try
        return f(a, t, s)
    finally
        _h5close(:H5Sclose, s); _h5close(:H5Tclose, t); _h5close(:H5Aclose, a)
    end
end
"The class of a variable, \"\" for a field of a struct array (which has none)."
function _h5class(id::Int64)::String
    _h5has(id, "MATLAB_class") || return ""
    _h5attr(id, "MATLAB_class") do a, t, s
        ccall(_h5(:H5Tis_variable_str), Cint, (Int64,), t) == 0 || throw(_M5Other())
        b = zeros(UInt8, Int(ccall(_h5(:H5Tget_size), Csize_t, (Int64,), t)))
        _h5ok(ccall(_h5(:H5Aread), Cint, (Int64, Int64, Ptr{UInt8}), a, t, b), "reading a class")
        String(b[1:something(findfirst(==(0x00), b), length(b) + 1)-1])
    end
end
function _h5int(id::Int64, name::String)::Int
    _h5attr(id, name) do a, t, s
        v = Ref{Int64}(0)
        _h5ok(ccall(_h5(:H5Aread), Cint, (Int64, Int64, Ptr{Int64}), a, _h5type(:H5T_NATIVE_INT64_g), v), "reading the attribute $name")
        Int(v[])
    end
end
"The field names of a struct in their order: the attribute MATLAB_fields, else the links of the group."
function _h5fields(id::Int64)::Vector{String}
    _h5has(id, "MATLAB_fields") || return _h5links(id)
    _h5attr(id, "MATLAB_fields") do a, t, s
        ccall(_h5(:H5Tget_class), Cint, (Int64,), t) == 9 || throw(_M5Other())          # H5T_VLEN, of single characters
        v = Vector{Tuple{Csize_t,Ptr{UInt8}}}(undef, prod(_h5dims(s)))
        _h5ok(ccall(_h5(:H5Aread), Cint, (Int64, Int64, Ptr{Cvoid}), a, t, v), "reading the field names")
        names = String[unsafe_string(p, n) for (n, p) in v]
        ccall(_h5(:H5Dvlen_reclaim), Cint, (Int64, Int64, Int64, Ptr{Cvoid}), t, s, 0, v)
        names
    end
end
function _h5links(id::Int64)::Vector{String}
    names = String[]
    for i in 0:typemax(Int32)                          # by name, increasing; the size first
        n = ccall(_h5(:H5Lget_name_by_idx), Cssize_t, (Int64, Cstring, Cint, Cint, UInt64, Ptr{UInt8}, Csize_t, Int64), id, ".", 0, 0, i, C_NULL, 0, 0)
        n < 0 && break
        b = Vector{UInt8}(undef, n + 1)
        ccall(_h5(:H5Lget_name_by_idx), Cssize_t, (Int64, Cstring, Cint, Cint, UInt64, Ptr{UInt8}, Csize_t, Int64), id, ".", 0, 0, i, b, n + 1, 0)
        push!(names, String(b[1:n]))
    end
    names
end

function _h5data(d::Int64, ::Type{T}, dims::Vector{Int}) where {T}
    A = Array{T}(undef, dims...)
    isempty(A) || _h5ok(ccall(_h5(:H5Dread), Cint, (Int64, Int64, Int64, Int64, Int64, Ptr{T}), d, _h5type(_H5_NATIVE[T]), 0, 0, 0, A), "reading a variable")
    A
end
function _h5complex(d::Int64, ::Type{T}, dims::Vector{Int}) where {T}
    A = Array{Complex{T}}(undef, dims...)
    m = ccall(_h5(:H5Tcreate), Int64, (Cint, Csize_t), 6, 2 * sizeof(T))
    try
        ccall(_h5(:H5Tinsert), Cint, (Int64, Cstring, Csize_t, Int64), m, "real", 0, _h5type(_H5_NATIVE[T]))
        ccall(_h5(:H5Tinsert), Cint, (Int64, Cstring, Csize_t, Int64), m, "imag", sizeof(T), _h5type(_H5_NATIVE[T]))
        _h5ok(ccall(_h5(:H5Dread), Cint, (Int64, Int64, Int64, Int64, Int64, Ptr{Complex{T}}), d, m, 0, 0, 0, A), "reading a complex variable")
    finally
        _h5close(:H5Tclose, m)
    end
    A
end
function _h5numbers(d::Int64, ::Type{T}, dims::Vector{Int}) where {T}
    T === Bool && return map(!=(0x00), _h5data(d, UInt8, dims))
    t = ccall(_h5(:H5Dget_type), Int64, (Int64,), d)
    c = ccall(_h5(:H5Tget_class), Cint, (Int64,), t)
    _h5close(:H5Tclose, t)
    c == 6 ? _h5complex(d, T, dims) : _h5data(d, T, dims)
end
"The objects a dataset of references points to: the elements of a cell, or the values of one field over a struct array."
function _h5cell(d::Int64, dims::Vector{Int})::Array{Any}
    refs = Array{UInt64}(undef, dims...)
    _h5ok(ccall(_h5(:H5Dread), Cint, (Int64, Int64, Int64, Int64, Int64, Ptr{UInt64}), d, _h5type(:H5T_STD_REF_OBJ_g), 0, 0, 0, refs), "reading references")
    out = Array{Any}(undef, dims...)
    for i in eachindex(refs)
        o = _h5ok(ccall(_h5(:H5Rdereference2), Int64, (Int64, Int64, Cint, Ptr{UInt64}), d, 0, 0, Ref(refs, i)), "following a reference")
        out[i] = _h5object(o)
    end
    out
end

"The value of an open object, which is closed. `handle`: inside a function handle."
function _h5object(o::Int64, handle::Bool=false)::Any
    try
        return ccall(_h5(:H5Iget_type), Cint, (Int64,), o) == 2 ? _h5group(o, handle) : _h5dataset(o, handle)
    finally
        _h5close(:H5Oclose, o)
    end
end
function _h5dataset(d::Int64, handle::Bool)::Any
    class = _h5class(d)
    s = ccall(_h5(:H5Dget_space), Int64, (Int64,), d)
    dims = _h5dims(s)
    _h5close(:H5Sclose, s)
    if _h5has(d, "MATLAB_empty")
        dims = Int.(vec(_h5data(d, UInt64, dims)))
        class == "char" && return String[]
        class == "canonical empty" && return Matrix{Union{}}(undef, 0, 0)
        class == "cell" && return Array{Any}(undef, dims...)
        if class == "struct"
            names = _h5has(d, "MATLAB_fields") ? _h5fields(d) : String[]
            isempty(names) || return MatSArray(names, Array{Any}[Array{Any}(undef, dims...) for _ in names])
            return prod(dims) == 1 ? Dict{String,Any}() : [Dict{String,Any}() for _ in CartesianIndices(Tuple(dims))]
        end
        haskey(_H5_CLASSES, class) || throw(_M5Other())
        return Array{_H5_CLASSES[class]}(undef, dims...)
    end
    if _h5has(d, "MATLAB_object_decode")               # one of MATLAB's own objects; in a function handle the workspace, which JDyn cannot use
        return handle ? Dict{String,Any}() : throw(_M5Other())
    end
    class == "cell" && return _h5cell(d, dims)
    class == "char" && return _mat_chars(_h5data(d, UInt16, dims))
    haskey(_H5_CLASSES, class) || throw(_M5Other())
    A = _h5numbers(d, _H5_CLASSES[class], dims)
    length(A) == 1 ? A[1] : A
end
"The rows of a character array of UTF-16 codes: a string for one row."
function _mat_chars(A::Array{UInt16})
    ndims(A) == 2 || throw(_M5Other())
    row(i) = String(transcode(UInt8, A[i, :]))
    size(A, 1) == 1 ? row(1) : String[row(i) for i in axes(A, 1)]
end
function _h5child(@nospecialize(f::Function), g::Int64, name::String)
    o = _h5ok(ccall(_h5(:H5Oopen), Int64, (Int64, Cstring, Int64), g, name, 0), "opening $name")
    try
        return f(o)
    finally
        _h5close(:H5Oclose, o)
    end
end
function _h5vector(g::Int64, name::String, ::Type{T}) where {T}
    _h5child(g, name) do d
        s = ccall(_h5(:H5Dget_space), Int64, (Int64,), d)
        dims = _h5dims(s)
        _h5close(:H5Sclose, s)
        vec(_h5numbers(d, T, dims))
    end
end
function _h5group(g::Int64, handle::Bool)::Any
    class = _h5class(g)
    if _h5has(g, "MATLAB_sparse")
        haskey(_H5_CLASSES, class) || throw(_M5Other())
        jc = _h5vector(g, "jc", Int64) .+ 1
        full = "ir" in _h5links(g)
        ir = full ? _h5vector(g, "ir", Int64) .+ 1 : Int64[]
        v = full ? _h5vector(g, "data", _H5_CLASSES[class]) : _H5_CLASSES[class][]
        return SparseMatrixCSC(_h5int(g, "MATLAB_sparse"), length(jc) - 1, jc, ir, v)
    end
    decode = _h5has(g, "MATLAB_object_decode") ? _h5int(g, "MATLAB_object_decode") : 0
    class == "struct" && decode == 0 || class == "function_handle" && decode == 1 || decode == 2 || throw(_M5Other())
    names = _h5fields(g)
    isempty(names) && throw(_M5Other())
    array = _h5child(d -> ccall(_h5(:H5Iget_type), Cint, (Int64,), d) == 5 && !_h5has(d, "MATLAB_class"), g, names[1])
    if array                                           # a struct array: each field a dataset of references without a class
        vals = Array{Any}[_h5child(g, k) do d
                              s = ccall(_h5(:H5Dget_space), Int64, (Int64,), d)
                              dims = _h5dims(s)
                              _h5close(:H5Sclose, s)
                              _h5cell(d, dims)
                          end for k in names]
        return MatSArray(names, vals, class == "struct" ? "" : class)
    end
    d = Dict{String,Any}()
    for k in names
        d[k] = _h5object(_h5ok(ccall(_h5(:H5Oopen), Int64, (Int64, Cstring, Int64), g, k, 0), "opening $k"), handle || class == "function_handle")
    end
    class in ("struct", "function_handle") ? d : MatObject(d, class)
end

function _mat73_read(path::String)::Dict{String,Any}
    f = _h5ok(ccall(_h5(:H5Fopen), Int64, (Cstring, Cuint, Int64), path, 0, 0), "opening $path")
    try
        d = Dict{String,Any}()
        for k in _h5links(f)
            startswith(k, "#") && continue             # #refs# and #subsystem#
            d[k] = _h5object(_h5ok(ccall(_h5(:H5Oopen), Int64, (Int64, Cstring, Int64), f, k, 0), "opening $k"))
        end
        return d
    finally
        _h5close(:H5Fclose, f)
    end
end
