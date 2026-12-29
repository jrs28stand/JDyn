# MAT-files. JDyn writes level 5 (MATLAB's and Octave's `save -v6`, uncompressed) and reads levels 5 and 7 (MATLAB's default, compressed)
# itself, and version 7.3 through the HDF5 library (matv73.jl). MAT.jl is loaded by the first file of another kind (version 4, a file with
# objects of MATLAB's own format) or by a variable too large for level 5 (4 GB); loading it makes Julia compile much of JDyn again.
#
# The writer keeps the order of the variables and of the struct fields: Dynare's files of the posterior sampler (<fname>_mh<k>_blck<b>.mat,
# <fname>_mh_history_<n>.mat, ...) are written in the order Dynare saves them. Values: Float64 / UInt32 / complex arrays and scalars, Bool, strings,
# cells (arrays of anything else), structs (`MatStruct`, Dict), struct arrays and objects. A `Vector` is a column, a 1xn row is a `Matrix`.
# The reader returns what MAT.jl returns (a Dict for a struct, `MatSArray` and `MatObject` for its struct-array and object types).

"A struct array as read from a file: `values[k]` holds the values of the field `names[k]` over the elements."
struct MatSArray
    names::Vector{String}
    values::Vector{Array{Any}}
    class::String
end
MatSArray(names, values) = MatSArray(names, Array{Any}[v for v in values], "")
"An object of the (old-style) class `class`: its fields as a struct."
struct MatObject <: AbstractDict{String,Any}
    d::Dict{String,Any}
    class::String
end
Base.length(o::MatObject) = length(o.d)
Base.iterate(o::MatObject, i...) = iterate(o.d, i...)
Base.haskey(o::MatObject, k::AbstractString) = haskey(o.d, k)
Base.getindex(o::MatObject, k::AbstractString) = o.d[k]
Base.get(o::MatObject, k::AbstractString, default) = get(o.d, k, default)

"An ordered struct array of `dims` (default 1x1): `names` and, for each element, the values of its fields in that order."
struct MatStruct
    names::Vector{String}
    elems::Vector{Vector{Any}}
    dims::Tuple{Int,Int}
end
MatStruct(names::Vector{String}, vals::Vector{Any}) = MatStruct(names, [vals], (1, 1))
MatStruct(ps::Pair...) = MatStruct(String[String(first(p)) for p in ps], Any[last(p) for p in ps])
"A 1xn struct array of the given elements (each a `MatStruct` with the same fields, in the same order)."
function MatStruct(elems::AbstractVector{MatStruct})
    isempty(elems) && return MatStruct(String[], Vector{Any}[], (0, 0))
    MatStruct(elems[1].names, [e.elems[1] for e in elems], (1, length(elems)))
end
Base.haskey(s::MatStruct, k::AbstractString) = k in s.names
Base.getindex(s::MatStruct, k::AbstractString) = s.elems[1][findfirst(==(String(k)), s.names)]
function Base.setindex!(s::MatStruct, v, k::AbstractString)
    i = findfirst(==(String(k)), s.names)
    if i === nothing
        push!(s.names, String(k)); foreach(e -> push!(e, v), s.elems)
    else
        s.elems[1][i] = v
    end
    v
end

const _M5_CLASS = (cell=1, structure=2, object=3, char=4, sparse=5, double=6, uint8=9, uint32=13)
const _M5_MI = (int8=1, uint8=2, uint16=4, int32=5, uint32=6, double=9, matrix=14, utf16=17)

# ------------------------------------------------------------------------------------------------------------- writing
# The file is written as it is made: what has gathered in `buf` goes to disk at every megabyte. The length of a matrix stands before its body, so the
# lengths of the few that are still open then are noted and filled in at the end.
mutable struct _M5Out <: IO
    buf::IOBuffer; file::IOStream; off::Int; patches::Vector{Pair{Int,UInt32}}
end
_M5Out(f::IOStream) = _M5Out(IOBuffer(; sizehint=2^16), f, 0, Pair{Int,UInt32}[])
Base.position(o::_M5Out) = o.off + position(o.buf)
function _m5_spill!(o::_M5Out)
    n = position(o.buf)
    GC.@preserve o unsafe_write(o.file, pointer(o.buf.data), n)
    o.off += n; seekstart(o.buf); truncate(o.buf, 0)
    nothing
end
Base.write(o::_M5Out, x::UInt8) = write(o.buf, x)
function Base.unsafe_write(o::_M5Out, p::Ptr{UInt8}, n::UInt)
    position(o.buf) + n > 2^20 && _m5_spill!(o)
    n <= 2^20 && return unsafe_write(o.buf, p, n)
    unsafe_write(o.file, p, n); o.off += n
    n
end
function _m5_patch!(o::_M5Out, at::Int, v::UInt32)
    at < o.off && (push!(o.patches, at => v); return)
    last = position(o.buf)
    seek(o.buf, at - o.off); write(o.buf, v); seek(o.buf, last)
    nothing
end
_m5_patch!(io::IO, at, v::UInt32) = (last = position(io); seek(io, at); write(io, v); seek(io, last); nothing)
function _m5_finish!(o::_M5Out)
    _m5_spill!(o)
    for (at, v) in o.patches; seek(o.file, at); write(o.file, v); end
    nothing
end

_m5_pad(io::IO, n::Integer) = for _ in 1:mod(-n, 8); write(io, 0x00); end
function _m5_elem(io::IO, mi::Integer, a)
    n = a isa Base.CodeUnits ? length(a) : sizeof(a)
    write(io, UInt32(mi), UInt32(n)); write(io, a); _m5_pad(io, n)
end
_m5_dims(x::AbstractArray) = ndims(x) == 1 ? (length(x), 1) : size(x)

# a matrix element; its length is filled in when the body is written
function _m5_matrix(@nospecialize(body::Function), io::IO, name::AbstractString, class::Int, @nospecialize(dims), flags::Integer=0)
    write(io, UInt32(_M5_MI.matrix)); at = position(io); write(io, UInt32(0))
    _m5_elem(io, _M5_MI.uint32, UInt32[class | (Int(flags) << 8), 0])
    _m5_elem(io, _M5_MI.int32, Int32[dims...])
    _m5_elem(io, _M5_MI.int8, codeunits(String(name)))
    body(io)
    _m5_patch!(io, at, UInt32(position(io) - at - 4))
    nothing
end

function _m5_fields(io::IO, names::Vector{String})
    # 64 characters a name (MATLAB's limit is 63), more for the names of fields that are longer
    w = max(64, 8 * cld(maximum(ncodeunits, names; init=0) + 1, 8))
    write(io, UInt32(_M5_MI.int32 | 4 << 16), Int32(w))           # the short form of an element: Octave reads no other here
    nm = zeros(UInt8, w * length(names))
    for (i, k) in enumerate(names)
        copyto!(nm, w * (i - 1) + 1, codeunits(k), 1, ncodeunits(k))
    end
    _m5_elem(io, _M5_MI.int8, nm)
end

function _m5_write(io::IO, name::AbstractString, @nospecialize(x))::Nothing
    if x isa Matrix{Float64} || x isa Vector{Float64} || x isa Array{Float64}
        _m5_matrix(b -> _m5_elem(b, _M5_MI.double, x), io, name, _M5_CLASS.double, _m5_dims(x))
    elseif x isa MatStruct
        _m5_matrix(io, name, _M5_CLASS.structure, x.dims) do b
            _m5_fields(b, x.names)
            for e in x.elems, v in e
                _m5_write(b, "", v)
            end
        end
    elseif x isa AbstractDict                          # MatObject included
        d = x isa MatObject ? x.d : x
        ks = sort!(String[String(k) for k in keys(d)])
        _m5_matrix(io, name, x isa MatObject ? _M5_CLASS.object : _M5_CLASS.structure, (1, 1)) do b
            x isa MatObject && _m5_elem(b, _M5_MI.int8, codeunits(x.class))
            _m5_fields(b, ks)
            for k in ks
                _m5_write(b, "", d[k])
            end
        end
    elseif x isa MatSArray
        n = isempty(x.values) ? 0 : length(x.values[1])
        _m5_matrix(io, name, _M5_CLASS.structure, isempty(x.values) ? (0, 0) : _m5_dims(x.values[1])) do b
            _m5_fields(b, x.names)
            for i in 1:n, v in x.values
                _m5_write(b, "", v[i])
            end
        end
    elseif x isa AbstractString
        u = isempty(x) ? UInt16[] : transcode(UInt16, String(x))
        _m5_matrix(b -> _m5_elem(b, any(>(0xff), u) ? _M5_MI.utf16 : _M5_MI.uint16, u), io, name, _M5_CLASS.char, isempty(u) ? (0, 0) : (1, length(u)))
    elseif x isa Bool
        _m5_write(io, name, fill(x, 1, 1))
    elseif x isa AbstractArray{Bool}
        _m5_matrix(b -> _m5_elem(b, _M5_MI.uint8, UInt8[v for v in vec(x)]), io, name, _M5_CLASS.uint8, _m5_dims(x), 0x02)
    elseif x isa UInt32
        _m5_write(io, name, fill(x, 1, 1))
    elseif x isa AbstractArray{UInt32}
        _m5_matrix(b -> _m5_elem(b, _M5_MI.uint32, collect(vec(x))), io, name, _M5_CLASS.uint32, _m5_dims(x))
    elseif x isa Real
        _m5_write(io, name, fill(Float64(x), 1, 1))
    elseif x isa SparseMatrixCSC{<:Real}
        _m5_matrix(io, name, _M5_CLASS.sparse, size(x)) do b
            _m5_elem(b, _M5_MI.int32, Int32[i - 1 for i in rowvals(x)])
            _m5_elem(b, _M5_MI.int32, Int32[i - 1 for i in x.colptr])
            _m5_elem(b, _M5_MI.double, Float64[v for v in nonzeros(x)])
        end
    elseif x isa AbstractArray{<:Real}
        _m5_write(io, name, Array{Float64}(x))
    elseif x isa AbstractArray{<:Complex}
        _m5_matrix(io, name, _M5_CLASS.double, _m5_dims(x), 0x08) do b
            _m5_elem(b, _M5_MI.double, Float64[real(v) for v in vec(x)]); _m5_elem(b, _M5_MI.double, Float64[imag(v) for v in vec(x)])
        end
    elseif x isa Complex
        _m5_write(io, name, fill(ComplexF64(x), 1, 1))
    elseif x isa AbstractArray
        _m5_matrix(io, name, _M5_CLASS.cell, _m5_dims(x)) do b
            for v in x
                _m5_write(b, "", v)
            end
        end
    else
        error("MAT-file writer: cannot write a $(typeof(x))")
    end
    nothing
end

"""
    mat5_write(path, vars::Pair...)

Writes the variables in the order given (`mat5_write(path, "x2" => X, "logpo2" => L)`): a MAT-file level 5, as Octave's and MATLAB's
`save` read it. Appending to a file (`save -append`) is `mat5_append`.
"""
mat5_write(path::AbstractString, vars::Pair...) = _mat5_write(path, Pair{String,Any}[String(first(v)) => last(v) for v in vars])
function _mat5_write(path::AbstractString, vars::Vector{Pair{String,Any}})
    mkpath(dirname(abspath(path)))
    tmp = path * ".part"                                   # a value that cannot be written leaves the file as it was
    try
        open(tmp, "w") do f
            io = _M5Out(f)
            hdr = rpad("MATLAB 5.0 MAT-file, written by JDyn", 116)
            write(io, codeunits(hdr)[1:116], zeros(UInt8, 8), UInt16(0x0100), UInt8('I'), UInt8('M'))
            for (n, v) in vars
                _m5_write(io, n, v)
            end
            _m5_finish!(io)
        end
    catch
        rm(tmp; force=true); rethrow()
    end
    mv(tmp, path; force=true)
    path
end

"Writes the variables of `d` (in alphabetical order); a variable too large for a level 5 file goes through MAT.jl (level 7.3)."
function mat_write(path::AbstractString, d::AbstractDict)
    vars = Pair{String,Any}[String(k) => d[k] for k in sort!(collect(keys(d)))]
    try
        _mat5_write(path, vars)
    catch e
        e isa InexactError || rethrow()
        M = _matjl()
        _latest(M, :matwrite, path, Dict{String,Any}(k => _to_matjl(M, v) for (k, v) in vars))
    end
    path
end

# ------------------------------------------------------------------------------------------------------------- reading
struct _M5Other <: Exception end                       # something this reader leaves to MAT.jl
const _M5_TYPES = (Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32, nothing, Float64, nothing, nothing, Int64, UInt64)
const _M5_CLASSES = Dict{Int,DataType}(6 => Float64, 7 => Float32, 8 => Int8, 9 => UInt8, 10 => Int16, 11 => UInt16, 12 => Int32, 13 => UInt32, 14 => Int64, 15 => UInt64)

mutable struct _M5In
    b::Vector{UInt8}
    at::Int                                            # position of the next byte
    handle::Bool                                       # inside a function handle
end
_M5In(b, at) = _M5In(b, at, false)
_m5_u32(s::_M5In, i::Int=s.at) = (i + 3 <= length(s.b) || throw(EOFError()); reinterpret(UInt32, view(s.b, i:i+3))[1])
"The tag of the next element: `(type, position of its data, number of bytes)`; the position moves on to the element after it."
function _m5_tag!(s::_M5In)
    w = _m5_u32(s)
    if w & 0xffff0000 != 0
        t, n, at = Int(w & 0xffff), Int(w >> 16), s.at + 4
        s.at += 8
    else
        t, n, at = Int(w), Int(_m5_u32(s, s.at + 4)), s.at + 8
        s.at = at + n + (t == 15 ? 0 : mod(-n, 8))     # a compressed element is not padded
    end
    at + n - 1 <= length(s.b) || throw(EOFError())
    t, at, n
end
function _m5_numbers(b::Vector{UInt8}, t::Int, at::Int, n::Int, ::Type{T})::Vector{T} where {T}
    S = 1 <= t <= 13 ? _M5_TYPES[t] : nothing
    S === nothing && throw(_M5Other())
    _m5_convert(b, S, at, n, T)
end
function _m5_convert(b::Vector{UInt8}, ::Type{S}, at::Int, n::Int, ::Type{T}) where {S,T}
    raw = Vector{S}(undef, n ÷ sizeof(S))
    GC.@preserve b raw unsafe_copyto!(Ptr{UInt8}(pointer(raw)), pointer(b, at), sizeof(raw))
    S === T ? raw : convert(Vector{T}, raw)
end
_m5_next(s::_M5In, ::Type{T}) where {T} = (e = _m5_tag!(s); _m5_numbers(s.b, e[1], e[2], e[3], T))
_m5_text(s::_M5In) = ((t, at, n) = _m5_tag!(s); String(s.b[at:at+n-1]))

"zlib's `uncompress` of `src`, whose uncompressed size the file does not say."
function _m5_inflate(src::AbstractVector{UInt8})
    cap = max(4096, 6 * length(src))
    while true
        out = Vector{UInt8}(undef, cap)
        n = Ref{Culong}(cap)
        rc = GC.@preserve src ccall((:uncompress, Zlib_jll.libz), Cint, (Ptr{UInt8}, Ref{Culong}, Ptr{UInt8}, Culong), out, n, pointer(src), length(src))
        rc == 0 && return resize!(out, Int(n[]))
        rc == -5 && cap < 2^38 || error("MAT-file: a compressed variable cannot be read (zlib: $rc)")
        cap *= 4
    end
end

function _m5_string(s::_M5In, dims::Vector{Int})
    t, at, n = _m5_tag!(s)
    raw = t in (1, 2, 16) ? UInt32.(view(s.b, at:at+n-1)) : t in (3, 4, 17) ? UInt32.(_m5_convert(s.b, UInt16, at, n, UInt16)) :
          t == 18 ? _m5_convert(s.b, UInt32, at, n, UInt32) : error("MAT-file: unsupported character data")
    length(dims) == 2 || throw(_M5Other())
    dims[2] == 0 && return String[]
    length(raw) == prod(dims) || throw(_M5Other())     # UTF-8 text with characters of several bytes
    A = reshape(raw, dims[1], dims[2])
    function row(i)
        r = A[i, :]
        t in (1, 2, 16) && return String(UInt8.(r))
        t == 18 && return String(transcode(UInt8, r))
        t == 17 && return String(transcode(UInt8, UInt16.(r)))
        # one character code a value; a row with a value above 0xff holds UTF-8 bytes in pairs (old MATLAB) or UTF-16 codes: as MAT.jl reads it
        packed = any(>(0xff), r); io = IOBuffer()
        for c in r
            hi, lo = UInt8(c >> 8), UInt8(c & 0xff)
            hi == 0 && (lo < 0x80 || packed) ? write(io, lo) : hi == 0 ? write(io, 0xc0 | (lo >> 6), 0x80 | (lo & 0x3f)) : write(io, hi, lo)
        end
        String(take!(io))
    end
    dims[1] == 1 ? row(1) : String[row(i) for i in 1:dims[1]]
end

function _m5_struct(s::_M5In, dims::Vector{Int}, object::Bool)
    class = object ? _m5_text(s) : ""
    w = Int(_m5_next(s, Int32)[1])
    t, at, n = _m5_tag!(s)
    names = String[String(s.b[i:something(findnext(==(0x00), s.b, i), i + w) - 1]) for i in at:w:at+n-1]
    if prod(dims) == 1
        d = Dict{String,Any}()
        for k in names
            d[k] = _m5_read(s)[2]
        end
        return object ? MatObject(d, class) : d
    end
    isempty(names) && return object ? throw(_M5Other()) : [Dict{String,Any}() for _ in CartesianIndices(Tuple(dims))]
    vals = Array{Any}[Array{Any}(undef, dims...) for _ in names]
    for i in 1:prod(dims), v in vals
        v[i] = _m5_read(s)[2]
    end
    MatSArray(names, vals, class)
end

"The next variable (or element of a cell or struct): `(name, value)`."
function _m5_read(s::_M5In)::Tuple{String,Any}
    t, at, n = _m5_tag!(s)
    t == 15 && return _m5_read(_M5In(_m5_inflate(view(s.b, at:at+n-1)), 1, s.handle))
    t == 14 || error("MAT-file: unexpected element of type $t")
    n == 0 && return "", Matrix{Union{}}(undef, 0, 0)
    after = s.at
    s.at = at
    flags = _m5_next(s, UInt32)[1]
    class = Int(flags & 0xff)
    if class == 17                                     # an object of MATLAB's own format (string, datetime, table, classdef)
        s.handle || throw(_M5Other())                  # in a function handle: the workspace of an anonymous function, which JDyn cannot use
        name = _m5_text(s); s.at = after
        return name, Dict{String,Any}()
    end
    dims = Int.(_m5_next(s, Int32))
    name = _m5_text(s)
    v = if class == 1
        c = Array{Any}(undef, dims...)
        for i in eachindex(c); c[i] = _m5_read(s)[2]; end
        c
    elseif class == 2 || class == 3
        _m5_struct(s, dims, class == 3)
    elseif class == 4
        _m5_string(s, dims)
    elseif class == 5
        _m5_sparse(s, dims, flags)
    elseif class == 16                                 # a function handle: a struct that describes it
        if prod(dims) == 0
            Array{Any}(undef, dims...)
        else
            was, s.handle = s.handle, true
            h = _m5_read(s)[2]; s.handle = was
            h
        end
    else
        haskey(_M5_CLASSES, class) || throw(_M5Other())
        _m5_array(s, dims, flags, _M5_CLASSES[class])
    end
    s.at = after
    name, v
end
function _m5_array(s::_M5In, dims::Vector{Int}, flags::UInt32, ::Type{T}) where {T}
    if flags & 0x200 != 0
        a = _m5_next(s, Float64)
        length(a) == prod(dims) || error("MAT-file: invalid element length")
        return all(==(1), dims) ? a[1] != 0 : reshape(Bool[x != 0 for x in a], dims...)
    end
    a = _m5_next(s, T)
    length(a) == prod(dims) || error("MAT-file: invalid element length")
    if flags & 0x800 != 0
        z = complex.(a, _m5_next(s, T))
        return all(==(1), dims) ? z[1] : reshape(z, dims...)
    end
    all(==(1), dims) ? a[1] : length(dims) == 2 ? reshape(a, dims[1], dims[2]) : reshape(a, dims...)
end
function _m5_sparse(s::_M5In, dims::Vector{Int}, flags::UInt32)
    length(dims) == 2 || throw(_M5Other())
    ir, jc = Int.(_m5_next(s, Int32)) .+ 1, Int.(_m5_next(s, Int32)) .+ 1
    if flags & 0x200 != 0
        t, at, n = _m5_tag!(s)                         # one byte a value, though the element may say that it holds doubles
        pr = Bool[x != 0 for x in (n < 8 * (jc[end] - 1) ? _m5_numbers(s.b, 2, at, n, UInt8) : _m5_numbers(s.b, t, at, n, Float64))]
    else
        pr = _m5_next(s, Float64)
        flags & 0x800 != 0 && (pr = complex.(pr, _m5_next(s, Float64)))
    end
    resize!(ir, min(length(ir), length(pr)))
    SparseMatrixCSC(dims[1], dims[2], jc, ir, pr)
end

const _HDF5_SIGNATURE = UInt8[0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]
"""
    mat_read(path) -> Dict{String,Any}

The variables of a MAT-file, as MAT.jl's `matread` gives them.
"""
function mat_read(path::AbstractString)
    b = open(io -> read(io, 520), path)
    try
        # level 5 or 7, little-endian; bytes 117 to 124 are the position of MATLAB's own data on objects, 0 or blank without them
        if length(b) >= 128 && b[125:128] == [0x00, 0x01, UInt8('I'), UInt8('M')]
            own = all(==(0x20), b[117:124]) ? 0 : Int(reinterpret(UInt64, b[117:124])[1])
            s = _M5In(read(path), 129); d = Dict{String,Any}()
            while s.at <= length(s.b)
                if own != 0 && s.at == own + 1; _m5_tag!(s); continue; end
                k, v = _m5_read(s); d[k] = v
            end
            return d
        elseif any(i -> length(b) >= i + 7 && b[i:i+7] == _HDF5_SIGNATURE, (513, 1))      # version 7.3
            return _mat73_read(String(path))
        end
    catch e
        e isa _M5Other || rethrow()
    end
    M = _matjl()
    _from_matjl(_latest(M, :matread, path))
end

# ------------------------------------------------------------------------------------------------------------- MAT.jl
_matjl() = Base.require(@__MODULE__, :MAT)
_latest(M::Module, f::Symbol, args...) = Base.invokelatest(Base.invokelatest(getproperty, M, f), args...)       # in the world after the load
_from_matjl(@nospecialize(x)) = begin
    n = nameof(typeof(x))
    n === :MatlabStructArray && return MatSArray(copy(x.names), Array{Any}[Array{Any}(map(_from_matjl, v)) for v in x.values], x.class)
    n === :MatlabClassObject && return MatObject(Dict{String,Any}(k => _from_matjl(v) for (k, v) in x.d), x.class)
    x isa Dict{String,Any} && return Dict{String,Any}(k => _from_matjl(v) for (k, v) in x)
    # a type of MAT.jl that behaves as a dictionary: its methods are newer than the code that runs
    x isa AbstractDict && return Dict{String,Any}(String(k) => _from_matjl(v) for (k, v) in Base.invokelatest(collect, x)::Vector)
    x isa Array{Any} && return Array{Any}(map(_from_matjl, x))
    x
end
function _to_matjl(M, @nospecialize(x))
    x isa MatSArray && return _latest(M, :MatlabStructArray, x.names, [map(v -> _to_matjl(M, v), a) for a in x.values], x.class)
    x isa MatObject && return _latest(M, :MatlabClassObject, Dict{String,Any}(k => _to_matjl(M, v) for (k, v) in x.d), x.class)
    x isa AbstractDict && return Dict{String,Any}(String(k) => _to_matjl(M, v) for (k, v) in x)
    x isa Array{Any} && return Array{Any}(map(v -> _to_matjl(M, v), x))
    x
end
