# A MAT-file level 5 writer that keeps the order of the variables and of the struct fields (MAT.jl writes only v4 and v7.3, whose
# HDF5 groups come back sorted): Dynare's files of the posterior sampler (<fname>_mh<k>_blck<b>.mat, <fname>_mh_history_<n>.mat, ...)
# are written with it in the order Dynare saves them. Uncompressed; values: Float64 / UInt32 arrays and scalars, Bool, strings,
# cells (`Matrix{Any}`) and structs / struct arrays (`MatStruct`). A `Vector` is a column, a 1xn row is a `Matrix`.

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

const _M5_CLASS = (cell=1, structure=2, char=4, double=6, uint8=9, uint32=13)
const _M5_MI = (int8=1, uint8=2, uint16=4, int32=5, uint32=6, double=9, matrix=14)

function _m5_elem(io::IO, mi::Integer, bytes::AbstractVector{UInt8})
    write(io, UInt32(mi), UInt32(length(bytes)))
    write(io, bytes)
    r = length(bytes) % 8
    r == 0 || write(io, zeros(UInt8, 8 - r))
end
_m5_bytes(a) = collect(reinterpret(UInt8, vec(a)))
_m5_dims(x::AbstractArray) = ndims(x) == 1 ? (length(x), 1) : size(x)

function _m5_matrix(name::AbstractString, class::Integer, dims, body::Function; flags::Integer=0)
    b = IOBuffer()
    _m5_elem(b, _M5_MI.uint32, _m5_bytes(UInt32[class | (Int(flags) << 8), 0]))
    _m5_elem(b, _M5_MI.int32, _m5_bytes(Int32[dims...]))
    _m5_elem(b, _M5_MI.int8, collect(codeunits(String(name))))
    body(b)
    out = IOBuffer(); _m5_elem(out, _M5_MI.matrix, take!(b)); take!(out)
end

function _m5_value(name::AbstractString, x)::Vector{UInt8}
    if x isa MatStruct
        n = length(x.names)
        return _m5_matrix(name, _M5_CLASS.structure, x.dims, b -> begin
            _m5_elem(b, _M5_MI.int32, _m5_bytes(Int32[64]))
            nm = zeros(UInt8, 64 * n)
            for (i, k) in enumerate(x.names)
                ncodeunits(k) < 64 || error("MAT-file: field name $k is too long")
                nm[64(i-1)+1:64(i-1)+ncodeunits(k)] .= codeunits(k)
            end
            _m5_elem(b, _M5_MI.int8, nm)
            for e in x.elems, v in e
                write(b, _m5_value("", v))
            end
        end)
    elseif x isa Matrix{Any}
        return _m5_matrix(name, _M5_CLASS.cell, size(x), b -> for v in x; write(b, _m5_value("", v)); end)
    elseif x isa AbstractString
        u = isempty(x) ? UInt16[] : transcode(UInt16, String(x))
        return _m5_matrix(name, _M5_CLASS.char, isempty(u) ? (0, 0) : (1, length(u)), b -> _m5_elem(b, _M5_MI.uint16, _m5_bytes(u)))
    elseif x isa Bool
        return _m5_value(name, fill(x, 1, 1))
    elseif x isa AbstractArray{Bool}
        return _m5_matrix(name, _M5_CLASS.uint8, _m5_dims(x), b -> _m5_elem(b, _M5_MI.uint8, UInt8.(vec(x))); flags=0x02)
    elseif x isa UInt32
        return _m5_value(name, fill(x, 1, 1))
    elseif x isa AbstractArray{UInt32}
        return _m5_matrix(name, _M5_CLASS.uint32, _m5_dims(x), b -> _m5_elem(b, _M5_MI.uint32, _m5_bytes(x)))
    elseif x isa Real
        return _m5_value(name, fill(Float64(x), 1, 1))
    elseif x isa AbstractArray{<:Real}
        y = x isa AbstractArray{Float64} ? x : Float64.(x)
        return _m5_matrix(name, _M5_CLASS.double, _m5_dims(y), b -> _m5_elem(b, _M5_MI.double, _m5_bytes(y)))
    elseif x isa AbstractArray{<:Complex}
        y = ComplexF64.(x)
        return _m5_matrix(name, _M5_CLASS.double, _m5_dims(y), b -> (_m5_elem(b, _M5_MI.double, _m5_bytes(real.(y))); _m5_elem(b, _M5_MI.double, _m5_bytes(imag.(y)))); flags=0x08)
    elseif x isa Complex
        return _m5_value(name, fill(ComplexF64(x), 1, 1))
    end
    error("MAT-file writer: cannot write a $(typeof(x))")
end

"""
    mat5_write(path, vars::Pair...)

Writes the variables in the order given (`mat5_write(path, "x2" => X, "logpo2" => L)`): a MAT-file level 5, as Octave's and MATLAB's
`save` read it. Appending to a file (`save -append`) is `mat5_append`.
"""
function mat5_write(path::AbstractString, vars::Pair...)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        hdr = rpad("MATLAB 5.0 MAT-file, written by JDyn", 116)
        write(io, codeunits(hdr)[1:116], zeros(UInt8, 8), UInt16(0x0100), UInt8('I'), UInt8('M'))
        for (n, v) in vars
            write(io, _m5_value(String(n), v))
        end
    end
    path
end
