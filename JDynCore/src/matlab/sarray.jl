# Struct arrays (the type `SArray` is in values.jl). A 1x1 result is always an `MStruct`. Where elements move (indexing, growth, deletion,
# concatenation, repmat, reshape) the operation is done on an array of their positions, so that the sizes, the orientation and the errors are
# those of the numeric indexing code. Behaviour and messages as Octave 8.4.

_is_struct(v) = v isa MStruct || v isa SArray
_sarray(names, items, shape) = shape == (1, 1) ? items[1] : SArray(names, items, (Int(shape[1]), Int(shape[2])))
"`(names, elements, shape)` of a struct or struct array."
_sa_parts(v::SArray) = (v.names, v.items, v.shape)
_sa_parts(v::MStruct) = (v._keys, MStruct[v], (1, 1))
_sa_blank(names) = MStruct(copy(names), Dict{String,Any}(n => zeros(0, 0) for n in names), nothing)
"`s` with exactly the fields `names` in that order (a missing one is [])."
_sa_conform(s::MStruct, names) =
    s._keys == names ? s : MStruct(copy(names), Dict{String,Any}(n => get(s, n, zeros(0, 0)) for n in names), s._kind)
"The positions of the elements as a numeric array of the struct array's size (1-based, column-major)."
_sa_positions(shape, from::Int=0) = reshape(Float64.(from+1:from+shape[1]*shape[2]), shape)
"The struct array of the elements of `pool` at the positions `p` (0: a new element)."
function _sa_take(names, pool, p)
    q = arr(p)
    _sarray(names, MStruct[k == 0 ? _sa_blank(names) : pool[Int(k)] for k in vec(q)], size(q))
end

function _sa_index(v::SArray, args)
    sub = mindex(_sa_positions(v.shape), args)
    is_nd(sub) && _unsup("struct arrays with more than two dimensions")
    _sa_take(v.names, v.items, sub)
end
_sa_transpose(v::SArray) = _sa_take(v.names, v.items, permutedims(_sa_positions(v.shape)))

"`[a, b]` / `[a; b]` with struct operands."
function _sa_cat(vals, dim)
    parts = Matrix{Float64}[]
    names = nothing
    pool = MStruct[]
    last = nothing                                    # a struct operand, the result when all are empty
    for v in vals
        if !_is_struct(v)
            _is00(v) && continue
            merr("concatenation operator not implemented for 'struct' by '$(mclass(v) == "double" ? "matrix" : mclass(v))' operations")
        end
        ns, items, shape = _sa_parts(v)
        if isempty(items)
            last = v
            continue
        end
        if names === nothing
            names = ns
        elseif !issetequal(names, ns)
            merr("cat: field names mismatch in concatenating structs")
        end
        push!(parts, _sa_positions(shape, length(pool)))
        append!(pool, MStruct[_sa_conform(x, names) for x in items])
    end
    names === nothing && return last === nothing ? zeros(0, 0) : last
    length(parts) == 1 && return _sa_take(names, pool, parts[1])
    keep, dims = _cat_parts(parts, dim, dim == 1 ? "vertical" : "horizontal")
    _sa_take(names, pool, reduce(dim == 1 ? vcat : hcat, keep))
end

"`cur(args) = value` where `cur` is a struct (array), [] or not defined."
function _sa_assign(cur, args, value)
    names, items, shape = _is_struct(cur) ? _sa_parts(cur) : (String[], MStruct[], (0, 0))
    n = length(items)
    if !_is_struct(value)
        (value isa AbstractMatrix && size(value) == (0, 0)) || merr("invalid structure assignment")
        return _sa_take(names, items, assign_index(_sa_positions(shape), args, zeros(0, 0)))
    end
    rnames, ritems, rshape = _sa_parts(value)
    if _is_struct(cur) && !(isempty(items) && isempty(names))
        issetequal(names, rnames) || merr("incompatible fields in struct assignment")
    else
        names = rnames
    end
    if isempty(ritems)                                  # nothing to store (an empty right-hand side is not a deletion here)
        sel = assign_index(_sa_positions(shape), args, -1.0)
        any(==(-1), arr(sel)) && merr("A(I) = X: X must have the same size as I")
        return cur
    end
    pool = vcat(MStruct[_sa_conform(x, names) for x in items], MStruct[_sa_conform(x, names) for x in ritems])
    a = isempty(items) && shape == (0, 0) ? zeros(0, 0) : _sa_positions(shape)
    _sa_take(names, pool, assign_index(a, args, _sa_positions(rshape, n)))
end

"`cur(args).name... = value`: the assignment goes into one element of a struct array, which grows if needed."
function _sa_element(I, cur, args, chain, i, value, sc)
    names, items, shape = _is_struct(cur) ? _sa_parts(cur) : (String[], MStruct[], (0, 0))
    chain[i+1] isa FieldE || merr("a struct array element can only be followed by a field name")
    a = isempty(items) && shape == (0, 0) ? zeros(0, 0) : _sa_positions(shape)
    marked = arr(assign_index(a, args, -1.0))
    hit = findall(==(-1.0), marked)
    length(hit) == 1 || merr("invalid number of elements in the indexed assignment of a struct array field")
    at = hit[1]
    old(p::CartesianIndex) = p[1] <= shape[1] && p[2] <= shape[2] ? items[(p[2]-1)*shape[1]+p[1]] : nothing
    elem = old(at)
    new = _assign_chain(I, elem === nothing ? _sa_blank(names) : elem, chain, i + 1, value, sc)
    new isa MStruct || merr("invalid structure assignment")
    allnames = copy(names)
    for k in new._keys
        k in allnames || push!(allnames, k)
    end
    out = Vector{MStruct}(undef, length(marked))
    for (k, p) in enumerate(CartesianIndices(marked))
        x = p == at ? new : old(p)
        out[k] = x === nothing ? _sa_blank(allnames) : _sa_conform(x, allnames)
    end
    _sarray(allnames, out, size(marked))
end

"A Julia `Vector{MStruct}` (a row) or `Matrix{MStruct}` as the interpreter's struct array."
function _sa_from_julia(a::Array{MStruct})
    shape = ndims(a) == 1 ? (1, length(a)) : (size(a, 1), size(a, 2))
    isempty(a) && return SArray(String[], MStruct[], (0, 0))
    names = a[1]._keys
    all(x -> issetequal(x._keys, names), a) || _unsup("a struct array whose elements have different fields")
    _sarray(copy(names), MStruct[deepcopy(_sa_conform(x, names)) for x in vec(a)], shape)
end

# ---------------------------------------------------------------------- built-ins
bi!("struct") do I, a, nout
    length(a) == 1 && _is_struct(a[1]) && return a[1]
    length(a) == 1 && a[1] isa AbstractMatrix && isempty(a[1]) && return SArray(String[], MStruct[], (0, 0))
    length(a) % 2 == 1 && merr("struct: additional arguments must occur as \"field\", VALUE pairs")
    names = String[]
    vals = Any[]
    shape = (1, 1)
    first = 0
    for i in 1:2:length(a)
        name = _str(a[i], "struct")
        v = a[i+1]
        if v isa Cell && v.shape != (1, 1)
            if first == 0
                shape, first = v.shape, i + 1
            elseif v.shape != shape
                merr("struct: dimensions of parameter $(first ÷ 2) do not match those of parameter $((i + 1) ÷ 2)")
            end
        end
        k = findfirst(==(name), names)
        k === nothing ? (push!(names, name); push!(vals, v)) : (vals[k] = v)
    end
    el(v, j) = v isa Cell ? (v.shape == (1, 1) ? v.items[1] : v.items[j]) : v
    n = shape[1] * shape[2]
    n > MAX_ELEMENTS && _unsup("array with more than $MAX_ELEMENTS elements")
    _sarray(names, MStruct[MStruct(copy(names), Dict{String,Any}(k => el(v, j) for (k, v) in zip(names, vals)), nothing) for j in 1:n], shape)
end

"Replace the built-in `name` for arguments that `takes` accepts; the other calls go on to the one defined before."
function _sa_wrap(f, name, takes)
    old = BUILTINS[name]
    BUILTINS[name] = (I, a, nout) -> takes(a) ? f(I, a, nout) : old(I, a, nout)
end
_first_sa(a) = !isempty(a) && a[1] isa SArray

_sa_wrap("fieldnames", _first_sa) do I, a, nout
    s = a[1]
    Cell(Any[s.names...], (length(s.names), 1))
end
_sa_wrap("rmfield", _first_sa) do I, a, nout
    s = a[1]
    drop = String[_str(x, "rmfield") for x in (a[2] isa Cell ? a[2].items : Any[a[2]])]
    for k in drop
        k in s.names || merr("rmfield: no field named $(repr(k))")
    end
    names = String[k for k in s.names if !(k in drop)]
    SArray(names, MStruct[MStruct(copy(names), Dict{String,Any}(k => x[k] for k in names), nothing) for x in s.items], s.shape)
end
bi!("orderfields") do I, a, nout
    _nargs(a, 1, 2, "orderfields")
    s = a[1]
    _is_struct(s) || merr("orderfields: argument S1 must be a struct")
    names, items, shape = _sa_parts(s)
    s isa MStruct && s._kind !== nothing && _unsup("orderfields of $(s._kind)")
    new = if length(a) == 1
        sort(names)
    elseif _is_struct(a[2])
        copy(_sa_parts(a[2])[1])
    elseif a[2] isa Cell
        String[_str(x, "orderfields") for x in a[2].items]
    else
        p = vec(farr(a[2]))
        sort(p) == 1:length(names) || merr("orderfields: invalid permutation vector")
        names[Int.(p)]
    end
    (length(new) == length(names) && issetequal(new, names)) || merr("orderfields: the field names do not match those of S1")
    perm = Float64[findfirst(==(k), names) for k in new]
    out = _sarray(new, MStruct[_sa_conform(x, new) for x in items], shape)
    Any[out, ret(reshape(perm, :, 1))][1:max(nout, 1)]
end
_sa_wrap("struct2cell", _first_sa) do I, a, nout
    s = a[1]
    nf, n = length(s.names), length(s.items)
    s.shape[2] == 1 || _unsup("struct2cell of a struct array that is not a column (the result has three dimensions)")
    Cell(Any[x[k] for x in s.items for k in s.names], (nf, n))
end
bi!("cell2struct") do I, a, nout
    _nargs(a, 2, 3, "cell2struct")
    c = a[1] isa Cell ? a[1] : merr("cell2struct: argument CELL must be of type cell array")
    names = a[2] isa Cell ? String[_str(x, "cell2struct") for x in a[2].items] : a[2] isa AbstractString ? [String(a[2])] :
            merr("cell2struct: FIELDS must be a cell array of strings or a character matrix")
    dim = length(a) == 3 ? Int(scalar(a[3], "cell2struct")) : 1
    dim in (1, 2) || merr("cell2struct: DIM must be a valid dimension")
    c.shape[dim] == length(names) || merr("cell2struct: number of FIELDS does not match dimension")
    allunique(names) || _unsup("cell2struct with repeated field names")
    n = c.shape[3-dim]
    at(k, j) = dim == 1 ? c.items[(j-1)*c.shape[1]+k] : c.items[(k-1)*c.shape[1]+j]
    _sarray(names, MStruct[MStruct(copy(names), Dict{String,Any}(name => at(k, j) for (k, name) in enumerate(names)), nothing) for j in 1:n], (n, 1))
end
# repmat and reshape move elements only
for name in ("repmat", "reshape")
    old = BUILTINS[name]
    BUILTINS[name] = function (I, a, nout)
        (!isempty(a) && (a[1] isa SArray || (a[1] isa MStruct && a[1]._kind === nothing) || a[1] isa Cell)) || return old(I, a, nout)
        v = a[1]
        items = v isa Cell ? v.items : _sa_parts(v)[2]
        shape = v isa Cell ? v.shape : _sa_parts(v)[3]
        p = old(I, Any[_sa_positions(shape), a[2:end]...], nout)
        is_nd(p) && _unsup("$name to more than two dimensions")
        q = arr(p)
        v isa Cell ? Cell(Any[items[Int(k)] for k in vec(q)], size(q)) : _sa_take(_sa_parts(v)[1], items, q)
    end
end
