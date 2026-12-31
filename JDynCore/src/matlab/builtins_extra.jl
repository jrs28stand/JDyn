# More MATLAB built-ins for the interpreter, added for Dynare's test suite (see docs/ACCEPTANCE.md): timing,
# random numbers (when the file is run by `dynare()`), cell/struct conversions, set operations.

import Random
import Printf

# ---------------------------------------------------------------------- timing
"Start of the last `tic` (seconds); `t = tic` returns it."
const TIC = Ref(time())
bi!("tic") do I, a, nout
    t = time()
    nout == 0 && (TIC[] = t; return Any[])
    t       # `id = tic`: the id is the start time; it does not touch the global timer
end
bi!("toc") do I, a, nout
    t0 = isempty(a) ? TIC[] : scalar(a[1], "toc")
    dt = time() - t0
    nout == 0 && return Any[]       # MATLAB prints "Elapsed time is ... seconds"; nothing is printed here
    dt
end
bi!("cputime") do I, a, nout
    time_ns() / 1e9
end

# ---------------------------------------------------------------------- random numbers
"""
Random numbers exist only when the file is run by `dynare()` (the loader of `load(...)` refuses them, as the
numbers of MATLAB's generators cannot be reproduced). `MRNG` is the generator they draw from.
"""
const ALLOW_RANDOM = Ref(false)
const MRNG = Ref{Random.AbstractRNG}(Random.default_rng())
# with a model (dynare()), draws come from its reproducible stream (src/seeds.jl), which set_dynare_seed seeds
_mrng(I) = (s = getfield(I, :session); s === nothing ? MRNG[] : dynare_rng(s.model))

function _rand_dims(a, name)
    isempty(a) && return (1, 1)
    if length(a) == 1
        x = a[1]
        if x isa Real
            n = as_index_int(x, name); return (max(n, 0), max(n, 0))
        end
        v = vec(farr(x)); length(v) == 2 || _unsup("$name with a size vector of $(length(v)) elements")
        return (max(Int(v[1]), 0), max(Int(v[2]), 0))
    end
    length(a) == 2 || _unsup("$name with more than two dimensions")
    (max(as_index_int(a[1], name), 0), max(as_index_int(a[2], name), 0))
end

"rand('seed'|'state'|'twister', x) and friends set the generator: reproducible within JDyn, not equal to MATLAB's."
function _rand_seed!(I, a)
    if !isempty(a) && a[1] isa AbstractString && lowercase(a[1]) in ("seed", "state", "twister", "default")
        s = getfield(I, :session)
        if length(a) >= 2 && is_num(a[2])
            seed = hash(Tuple(vec(farr(a[2])))) % UInt32
            s === nothing ? (MRNG[] = Random.MersenneTwister(seed)) : set_dynare_seed!(s.model, Int(seed))
        elseif lowercase(a[1]) == "default"
            s === nothing ? (MRNG[] = Random.MersenneTwister(0)) : set_dynare_seed!(s.model, "default")
        end
        return true
    end
    false
end

function _rand_gen(name, gen)
    BUILTINS[name] = function (I, a, nout)
        ALLOW_RANDOM[] || throw(Unsupported("random numbers are not reproduced by JDyn", "random"))
        _rand_seed!(I, a) && return Any[]
        any(x -> x isa AbstractString, a) && _unsup("$name with a class argument")
        r, c = _rand_dims(a, name)
        ret(gen(_mrng(I), r, c))
    end
end
_rand_gen("rand", (g, r, c) -> rand(g, r, c))
_rand_gen("randn", (g, r, c) -> randn(g, r, c))

bi!("randi") do I, a, nout
    ALLOW_RANDOM[] || throw(Unsupported("random numbers are not reproduced by JDyn", "random"))
    isempty(a) && merr("randi: not enough input arguments")
    lim = vec(farr(a[1]))
    lo, hi = length(lim) == 1 ? (1.0, lim[1]) : (lim[1], lim[2])
    hi >= lo || merr("randi: require lower bound <= upper bound")
    r, c = _rand_dims(a[2:end], "randi")
    ret(Float64.(rand(_mrng(I), Int(lo):Int(hi), r, c)))
end
bi!("randperm") do I, a, nout
    ALLOW_RANDOM[] || throw(Unsupported("random numbers are not reproduced by JDyn", "random"))
    n = as_index_int(a[1], "randperm")
    k = length(a) > 1 ? as_index_int(a[2], "randperm") : n
    reshape(Float64.(Random.randperm(_mrng(I), n)[1:k]), 1, k) |> ret
end
bi!("normrnd") do I, a, nout
    ALLOW_RANDOM[] || throw(Unsupported("random numbers are not reproduced by JDyn", "random"))
    length(a) >= 2 || merr("normrnd: not enough input arguments")
    mu, sg = a[1], a[2]
    r, c = length(a) > 2 ? _rand_dims(a[3:end], "normrnd") : (max(size(arr(mu), 1), size(arr(sg), 1)), max(size(arr(mu), 2), size(arr(sg), 2)))
    ret(farr(mu) .+ farr(sg) .* randn(_mrng(I), r, c))
end
bi!("unifrnd") do I, a, nout
    ALLOW_RANDOM[] || throw(Unsupported("random numbers are not reproduced by JDyn", "random"))
    length(a) >= 2 || merr("unifrnd: not enough input arguments")
    lo, hi = a[1], a[2]
    r, c = length(a) > 2 ? _rand_dims(a[3:end], "unifrnd") : (max(size(arr(lo), 1), size(arr(hi), 1)), max(size(arr(lo), 2), size(arr(hi), 2)))
    ret(farr(lo) .+ (farr(hi) .- farr(lo)) .* rand(_mrng(I), r, c))
end
bi!("mvnrnd") do I, a, nout
    ALLOW_RANDOM[] || throw(Unsupported("random numbers are not reproduced by JDyn", "random"))
    length(a) >= 2 || merr("mvnrnd: not enough input arguments")
    mu = vec(farr(a[1])); S = farr(a[2]); n = length(a) > 2 ? as_index_int(a[3], "mvnrnd") : 1
    (size(S) == (length(mu), length(mu))) || merr("mvnrnd: dimensions of mu and sigma do not match")
    L = try
        LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S)).L
    catch
        merr("mvnrnd: sigma must be symmetric positive semi-definite")
    end
    ret(reshape(mu, 1, :) .+ randn(_mrng(I), n, length(mu)) * L')
end
# gamrnd, betarnd, wblrnd draw from Octave's unseeded randg / rande: reproducible only by replaying a recording (src/replay.jl, test mode).
for (nm, f) in (("gamrnd", :gamrnd), ("betarnd", :betarnd), ("wblrnd", :wblrnd))
    @eval bi!($nm) do I, a, nout
        ALLOW_RANDOM[] || throw(Unsupported("random numbers are not reproduced by JDyn", "random"))
        replay_current() === nothing && _unsup($(nm) * " (Octave's randg / rande are not seeded by Dynare: only a recording can be replayed)")
        length(a) == 2 || _unsup($(nm) * ": only the two-argument form is implemented")
        ret($f(farr(a[1]), farr(a[2])))
    end
end

# ---------------------------------------------------------------------- cells and structs
bi!("cell2mat") do I, a, nout
    _nargs(a, 1, 1, "cell2mat")
    c = a[1]
    c isa Cell || merr("cell2mat: C must be a cell array")
    (0 in c.shape) && return zeros(0, 0)
    any(x -> x isa Cell || x isa MStruct || x isa Handle, c.items) && _unsup("cell2mat of cells, structs or function handles")
    kinds = Set(x isa AbstractString ? :char : x isa Bool || x isa AbstractMatrix{Bool} ? :logical : :double for x in c.items)
    length(kinds) == 1 || merr("cell2mat: wrong type elements or mixed cells")
    r, k = c.shape
    rows = Any[mhcat(Any[c.items[i + (j - 1) * r] for j in 1:k]) for i in 1:r]
    mvcat(rows)
end
# cellfun / arrayfun: the function is a handle or a name; 'UniformOutput' (default true: every result a scalar, joined in the
# shape of the input) and 'ErrorHandler' (not supported).  The legacy names ('isempty', 'length', 'numel', 'ndims', 'prodofsize',
# 'isreal', 'isclass') are ordinary functions of the same names here.
function _mapfun(I, who, a, nout, items_of, shape_of)
    length(a) >= 2 || merr("Invalid call to $who")
    f = a[1]
    f isa Handle || (f isa AbstractString && occursin(r"^[A-Za-z_]\w*$", f)) || merr("$who: argument NAME must be a string or function handle")
    rest = Any[a[2:end]...]
    uniform = true
    while length(rest) >= 2 && rest[end-1] isa AbstractString && lowercase(rest[end-1]) in ("uniformoutput", "errorhandler")
        key = lowercase(rest[end-1])
        key == "errorhandler" && _unsup("$who with an ErrorHandler")
        uniform = truth(rest[end]); rest = rest[1:end-2]
    end
    isempty(rest) && merr("Invalid call to $who")
    shape = shape_of(rest[1])
    for r in rest[2:end]
        shape_of(r) == shape || merr("$who: all the input arguments must have the same size and shape (arg 1 and arg 2)")
    end
    its = [items_of(r) for r in rest]
    n = length(its[1])
    nres = max(nout, 1)
    res = [Vector{Any}(undef, n) for _ in 1:nres]
    for i in 1:n
        args = Any[it[i] for it in its]
        out = f isa Handle ? call_handle(I, f, args, nout) : mcall(I, f, args, nout, I.scope_stack[end])
        if nout == 0 && isempty(out)
            continue
        end
        length(out) >= nres || merr("$who: function returned fewer than nargout values")
        for k in 1:nres
            res[k][i] = out[k]
        end
    end
    nout == 0 && n > 0 && !isassigned(res[1], 1) && return Any[]
    outs = Any[]
    for k in 1:nres
        if uniform
            vals = res[k]
            if !isempty(vals) && all(v -> v isa MStruct, vals)                  # Octave joins 1x1 structs into a struct array
                names = vals[1]._keys
                all(v -> issetequal(v._keys, names), vals) || merr("cat: field names mismatch in concatenating structs")
                push!(outs, _sarray(names, MStruct[_sa_conform(v, names) for v in vals], shape))
                continue
            end
            all(v -> (v isa Real) || (v isa AbstractMatrix{<:Real} && length(v) == 1), vals) ||
                merr("$who: all values must be scalars when UniformOutput = true; use the 'UniformOutput', false option")
            sc = Any[v isa Real ? v : v[1] for v in vals]
            allb = !isempty(sc) && all(v -> v isa Bool, sc)
            M = allb ? Matrix{Bool}(reshape(Bool[v for v in sc], shape)) : Matrix{Float64}(reshape(Float64[v for v in sc], shape))
            push!(outs, ret(M))
        else
            push!(outs, Cell(Any[res[k]...], shape))
        end
    end
    outs
end
bi!("cellfun") do I, a, nout
    _mapfun(I, "cellfun", a, nout, c -> (c isa Cell || merr("cellfun: C must be a cell array"); c.items), c -> c.shape)
end
bi!("arrayfun") do I, a, nout
    _mapfun(I, "arrayfun", a, nout,
            x -> x isa SArray ? x.items : x isa MStruct ? Any[x] : x isa Cell ? [Cell(Any[i], (1, 1)) for i in x.items] : is_num(x) ? Any[ret(fill(m, 1, 1)) for m in arr(x)] :
                 _unsup("arrayfun over a $(mclass(x))"),
            x -> x isa Cell || x isa SArray ? x.shape : is_num(x) ? size(arr(x)) : (1, 1))
end
bi!("struct2cell") do I, a, nout
    _nargs(a, 1, 1, "struct2cell")
    s = a[1]
    s isa MStruct || merr("struct2cell: argument must be of type structure")
    s._kind === nothing || _snapshot_field_names(s)
    Cell(Any[s[k] for k in s._keys], (length(s._keys), 1))
end
bi!("struct2array") do I, a, nout       # Dynare's matlab/missing/struct2array: vertcat of vec() of the fields
    _nargs(a, 1, 1, "struct2array")
    s = a[1]
    s isa MStruct || merr("struct2array:: Argument has to be a structure!")
    s._kind === nothing || _snapshot_field_names(s)
    parts = Any[]
    for k in s._keys
        v = s[k]
        is_num(v) || _unsup("struct2array of non-numeric fields")
        push!(parts, ret(reshape(arr(v), :, 1)))
    end
    isempty(parts) ? zeros(0, 1) : mvcat(parts)
end
bi!("num2cell") do I, a, nout
    _nargs(a, 1, 1, "num2cell")
    x = a[1]
    is_num(x) || _unsup("num2cell of a $(mclass(x))")
    m = arr(x)
    Cell(Any[ret(fill(m[i], 1, 1)) for i in eachindex(m)], size(m))
end
bi!("cellstr") do I, a, nout
    _nargs(a, 1, 1, "cellstr")
    x = a[1]
    x isa Cell && return x
    x isa AbstractString || merr("cellstr: argument STRING must be a 2-D character array")
    Cell(Any[rstrip(x)], (1, 1))
end
bi!("isequaln") do I, a, nout
    length(a) < 2 && merr("isequaln: at least two arguments")
    function same(x, y)
        if x isa AbstractString || y isa AbstractString
            return x isa AbstractString && y isa AbstractString && x == y
        end
        if x isa Cell || y isa Cell
            return x isa Cell && y isa Cell && x.shape == y.shape && all(same(p, q) for (p, q) in zip(x.items, y.items))
        end
        if x isa SArray || y isa SArray
            return x isa SArray && y isa SArray && x.shape == y.shape && issetequal(x.names, y.names) && all(same(p, q) for (p, q) in zip(x.items, y.items))
        end
        if x isa MStruct || y isa MStruct
            return x isa MStruct && y isa MStruct && Set(keys(x)) == Set(keys(y)) && all(same(x[k], y[k]) for k in keys(x))
        end
        (is_num(x) && is_num(y)) || _unsup("isequaln on this kind of value")
        p, q = arr(x), arr(y)
        size(p) == size(q) && all(isequal.(Float64.(p), Float64.(q)) .| (Float64.(p) .== Float64.(q)))
    end
    all(same(a[1], y) for y in a[2:end])
end

# ---------------------------------------------------------------------- set operations
"Sorted unique elements (numbers, or the strings of a cell), with the index of the last... MATLAB: first occurrence."
function _set_items(x, name)
    if x isa Cell
        all(c -> c isa AbstractString, x.items) || _unsup("$name of a cell that is not a cell array of strings")
        return (String[c for c in x.items], true, x.shape)
    elseif x isa AbstractString
        return (String[x], true, (1, 1))
    end
    is_num(x) || _unsup("$name of a $(mclass(x))")
    m = farr(x)
    (Float64[m...], false, size(m))
end
_setout(vals, iscell, rowlike) = iscell ? Cell(Any[vals...], rowlike ? (1, length(vals)) : (length(vals), 1)) :
                                 ret(rowlike ? reshape(Float64.(vals), 1, :) : reshape(Float64.(vals), :, 1))
function _setop(name, a, nout)
    length(a) < 2 && merr("$name: not enough input arguments")
    length(a) > 2 && _unsup("$name with options ('rows', 'stable', ...)")
    xa, ca, sa = _set_items(a[1], name); xb, cb, sb = _set_items(a[2], name)
    ca == cb || (isempty(xa) || isempty(xb)) || merr("$name: cell array of strings cannot be combined with a double")
    iscell = ca || cb
    # orientation of the result: a row if both inputs are rows, a column if both are columns (an empty or scalar
    # input follows the other one). MATLAB and Octave disagree when a row meets a column, and on empty results of
    # empty inputs: refused.
    isrow(s) = s[1] == 1 && s[2] >= 1
    iscol(s) = s[2] == 1 && s[1] > 1
    isneutral(s) = s == (1, 1) || 0 in s
    if name != "setdiff"
        (isempty(xa) && isempty(xb)) && _unsup("$name of two empty arrays (MATLAB and Octave return different sizes)")
        ((isrow(sa) && iscol(sb)) || (iscol(sa) && isrow(sb))) && _unsup("$name of a row and a column (MATLAB and Octave return different orientations)")
    end
    rowlike = name == "setdiff" ? !iscol(sa) : !((iscol(sa) || isneutral(sa)) && (iscol(sb) || isneutral(sb)) && (iscol(sa) || iscol(sb)))
    ua = sort(unique(xa)); ub = sort(unique(xb))
    if name == "union"
        r = sort(unique(vcat(xa, xb)))
        nout > 1 && _unsup("union with several outputs")
        return _setout(r, iscell, rowlike)
    elseif name == "intersect"
        r = [x for x in ua if x in Set(ub)]
        outs = Any[_setout(r, iscell, rowlike)]
        if nout > 1
            ia = [findfirst(==(x), xa) for x in r]; ib = [findfirst(==(x), xb) for x in r]
            push!(outs, _setout(Float64.(ia), false, false), _setout(Float64.(ib), false, false))
        end
        return outs
    else  # setdiff
        r = [x for x in ua if !(x in Set(xb))]
        outs = Any[_setout(r, iscell, rowlike)]
        if nout > 1
            push!(outs, _setout(Float64[findfirst(==(x), xa) for x in r], false, false))
        end
        return outs
    end
end
bi!("union") do I, a, nout; _setop("union", a, nout); end
bi!("intersect") do I, a, nout; _setop("intersect", a, nout); end
bi!("setdiff") do I, a, nout; _setop("setdiff", a, nout); end

# ---------------------------------------------------------------------- Dynare helper functions
# varlist_indices(sublist, list [, nocheck_dummy]) -> [i_var, nvar, index_unique_present]
# (Dynare's matlab/varlist_indices.m): positions of the names of `sublist` in the cell `list`; a name that is not
# in the list is an error unless nocheck_dummy; a name given twice is kept once (with a warning).
bi!("varlist_indices") do I, a, nout
    _nargs(a, 2, 3, "varlist_indices")
    sub, list = a[1], a[2]
    nocheck = length(a) > 2 && truth(a[3])
    list isa Cell || merr("varlist_indices: LIST must be a cell array of names")
    names = Any[x for x in list.items]
    if _isemptyarr(sub) || (sub isa Cell && isempty(sub.items))
        return Any[zeros(0, 0), 0.0, zeros(0, 1)]
    end
    subs = sub isa Cell ? sub.items : (sub isa AbstractString ? Any[sub] : merr("varlist_indices: SUBLIST must be a cell array or a string"))
    shp = sub isa Cell ? sub.shape : (1, 1)
    i_var = Int[let k = findfirst(==(s), names); k === nothing ? 0 : k end for s in subs]
    check = i_var .!= 0
    if !all(check) && !nocheck
        merr("The following symbols are not endogenous variables:" * join(" " .* [string(subs[k]) for k in findall(.!check)]))
    end
    not_present = findall(==(0), i_var)
    nvar_present = count(check)
    seen = Dict{Int,Int}()
    for (k, v) in enumerate(i_var)
        haskey(seen, v) || (seen[v] = k)
    end
    first_pos = sort([k for (v, k) in seen if !(k in not_present)])
    uniq = i_var[first_pos]
    if length(uniq) != nvar_present
        dup = [k for k in eachindex(i_var) if !(k in first_pos) && i_var[k] != 0]
        @warn "The following symbols are specified twice in the variable list and are considered only once:" * join(" " .* [string(subs[k]) for k in dup])
    end
    out = shp[1] == 1 ? reshape(Float64.(uniq), 1, :) : reshape(Float64.(uniq), :, 1)
    Any[ret(out), Float64(length(uniq)), ret(reshape(Float64.(first_pos), :, 1))]
end

# ---------------------------------------------------------------------- files (only when the file is run by dynare())
_need_exec(what) = ALLOW_RANDOM[] || throw(Unsupported("$what: file-system access is only available when the file is run by dynare()", "file"))
_mat_value(v::Bool) = v
_mat_value(v::Real) = Float64(v)
_mat_value(v::AbstractString) = String(v)
_mat_value(v::AbstractMatrix{<:Real}) = v isa AbstractMatrix{Bool} ? ret(Matrix{Bool}(v)) : ret(Matrix{Float64}(v))
_mat_value(v::AbstractVector{<:Real}) = ret(reshape(Float64.(v), :, 1))
function _mat_value(v::AbstractDict)
    s = MStruct()
    ks = sort(String.(collect(keys(v))))
    ord = get(v, _FIELD_ORDER_KEY, nothing)
    if ord !== nothing
        names = String[String(x) for x in (ord isa AbstractArray ? vec(ord) : [ord])]
        ks = vcat(filter(k -> k in ks, names), setdiff(ks, names, [_FIELD_ORDER_KEY]))
    end
    for k in ks
        k == _FIELD_ORDER_KEY && continue
        s[String(k)] = _mat_value(v[k])
    end
    s
end
_mat_value(v::AbstractArray{<:Real}) = ndret(Array{Float64}(v))          # three or more dimensions (the matrix and vector methods are more specific)
_mat_value(v::AbstractArray) = Cell(Any[_mat_value(x) for x in vec(v)], ndims(v) == 1 ? (length(v), 1) : (size(v, 1), size(v, 2)))
# complex values are kept as oo_.dr.eigval holds them (a struct read from a file may carry them along); arithmetic on them stays refused
_mat_value(v::Complex) = iszero(imag(v)) ? Float64(real(v)) : fill(ComplexF64(v), 1, 1)
_mat_value(v::AbstractVecOrMat{<:Complex}) = all(iszero ∘ imag, v) ? _mat_value(real.(v)) : Matrix{ComplexF64}(reshape(v, size(v, 1), size(v, 2)))
function _mat_value(v::MatSArray)
    names = String[string(k) for k in v.names]
    isempty(names) && throw(Unsupported("load: a struct array without fields", "file"))
    shape = size(v.values[1])
    length(shape) == 2 || throw(Unsupported("load: a struct array with more than two dimensions", "file"))
    n = prod(shape)
    _sarray(names, MStruct[MStruct(copy(names), Dict{String,Any}(k => _mat_value(v.values[f][i]) for (f, k) in enumerate(names)), nothing) for i in 1:n], shape)
end
_mat_value(v) = throw(Unsupported("load: a value of class $(typeof(v)) in the MAT-file", "file"))

"`s = load(file)`: the variables of a MAT-file as a struct, or the matrix of a text file of numbers."
function _load_to_struct(I, a)
    name = String(a[1])
    cands = isabspath(name) ? [name, name * ".mat"] : [joinpath(I.dir === nothing ? pwd() : I.dir, name), joinpath(I.dir === nothing ? pwd() : I.dir, name * ".mat"), name, name * ".mat"]
    path = findfirst(isfile, cands)
    if path === nothing
        # run by dynare(): Octave's error, which stops the file as in Dynare (a later file must not go on without what an earlier run
        # did not write); while a file is only loaded the file may be written by a run that has not happened yet
        ALLOW_RANDOM[] && merr("load: unable to find file $name")
        throw(Unsupported("load: unable to find file $name (it may be written by another run)", "file"))
    end
    p = cands[path]
    data = try
        mat_read(p)
    catch
        A = _ascii_matrix(p)
        A === nothing && throw(Unsupported("load: $(basename(p)) is neither a MAT-file nor a text file of numbers that can be read", "file"))
        return ret(A)
    end
    names = String[x for x in a[2:end]]
    s = MStruct()
    for k in sort(collect(keys(data)))
        (isempty(names) || k in names) && (s[String(k)] = _mat_value(data[k]))
    end
    s
end

bi!("fullfile") do I, a, nout
    all(x -> x isa AbstractString, a) || merr("fullfile: all arguments must be strings")
    parts = [x for x in a if !isempty(x)]
    isempty(parts) && return ""
    r = parts[1]
    for x in parts[2:end]
        r = (endswith(r, "/") ? r : r * "/") * lstrip(x, '/')
    end
    String(r)
end
bi!("fileparts") do I, a, nout
    _nargs(a, 1, 1, "fileparts")
    a[1] isa AbstractString || merr("fileparts: FILENAME must be a single string")
    f = String(a[1])
    i = Sys.iswindows() ? findlast(in(('/', '\\')), f) : findlast('/', f); dir = i === nothing ? "" : (i == 1 ? "/" : f[1:i-1]); rest = i === nothing ? f : f[i+1:end]
    j = findlast('.', rest)
    (j === nothing) ? Any[dir, rest, ""] : Any[dir, rest[1:j-1], rest[j:end]]
end
bi!("pwd") do I, a, nout
    _need_exec("pwd"); pwd()
end
bi!("isfile") do I, a, nout
    _need_exec("isfile"); a[1] isa AbstractString || merr("isfile: argument must be a string"); isfile(a[1])
end
bi!("isfolder", "isdir") do I, a, nout
    _need_exec("isfolder"); a[1] isa AbstractString || merr("isfolder: argument must be a string"); isdir(a[1])
end
bi!("getenv") do I, a, nout
    _need_exec("getenv"); a[1] isa AbstractString || merr("getenv: argument must be a string"); String(get(ENV, a[1], ""))
end
bi!("mkdir") do I, a, nout
    _need_exec("mkdir"); mkpath(String(a[end])); nout > 0 ? Any[true, "", ""] : Any[]
end

# copyfile(source, destination [, 'f']): a file (or the files of a pattern-free path) to a file or a folder; run by dynare() only
bi!("copyfile") do I, a, nout
    _need_exec("copyfile")
    length(a) >= 2 && a[1] isa AbstractString && a[2] isa AbstractString || merr("copyfile: source and destination must be strings")
    src = String(a[1]); dst = String(a[2])
    rel(p) = isabspath(p) ? p : joinpath(I.dir === nothing ? pwd() : I.dir, p)
    src, dst = rel(src), rel(dst)
    ok = true; msg = ""
    if !ispath(src) && occursin(r"_mh\d+_blck\d+\.mat$", src)
        throw(Unsupported("copyfile of Dynare's MCMC history file $(basename(src)): JDyn does not write the metropolis/*_mh*_blck*.mat files, so the mh_recover / load_mh_file workflow that reads them is not available", "file"))
    elseif !ispath(src)
        ok = false; msg = "copyfile: no files to move"
    else
        isdir(dst) && !isdir(src) && (dst = joinpath(dst, basename(src)))
        cp(src, dst; force=true)
    end
    nout == 0 && !ok && merr(msg)
    nout > 0 ? Any[ok, msg, ok ? "" : "copyfile"] : Any[]
end

# delete(file): removes the files of a path (wildcards * and ? in the last component allowed); run by dynare() only. A path without a
# match is a warning in MATLAB and Octave: nothing happens here either.
bi!("delete") do I, a, nout
    _need_exec("delete")
    for x in a
        x isa AbstractString || merr("delete: FILE must be a string")
        p = String(x)
        p = isabspath(p) ? p : joinpath(I.dir === nothing ? pwd() : I.dir, p)
        d, f = dirname(p), basename(p)
        if occursin(r"[*?]", f)
            re = Regex("^" * join((c == '*' ? ".*" : c == '?' ? "." : (isletter(c) || isdigit(c) || c == '_') ? string(c) : "\\" * c for c in f)) * "\$")
            isdir(d) && for g in readdir(d); occursin(re, g) && isfile(joinpath(d, g)) && rm(joinpath(d, g); force=true); end
        elseif isfile(p)
            rm(p; force=true)
        end
    end
    Any[]
end

# ---------------------------------------------------------------------- save
const _FIELD_ORDER_KEY = "jdyn_field_order"
_to_mat(v::Union{Bool,Real,AbstractString}) = v isa AbstractString ? String(v) : v isa Bool ? v : Float64(v)       # MAT.jl cannot write a SubString
_to_mat(v::Union{Matrix{Float64},Array{Float64,3}}) = v       # it is only written, so not copied
_to_mat(v::SparseMatrixCSC{Float64,Int}) = v                   # stays sparse in the file, as Octave writes it
_to_mat(v::AbstractMatrix{<:Real}) = v isa AbstractMatrix{Bool} ? Matrix{Bool}(v) : Matrix{Float64}(v)
function _to_mat(v::MStruct)
    d = Dict{String,Any}()
    for k in v._keys
        x = v[k]
        (x isa Handle || x isa HostStruct || x isa Tainted) && continue
        try
            d[k] = _to_mat(x)
        catch e
            e isa Unsupported || rethrow()          # a field of a class MAT-files cannot hold here is left out
        end
    end
    # MAT.jl keeps a struct as an unordered Dict: the field order (Dynare's SmoothedVariables are in decision-rule order, and a
    # file can compare struct2array of a loaded struct with a live one) travels in a companion field that `_mat_value` strips
    length(d) > 1 && (d[_FIELD_ORDER_KEY] = Any[k for k in v._keys if haskey(d, k)])
    d
end
function _to_mat(v::SArray)
    values = Matrix{Any}[reshape(Any[_to_mat(x[k]) for x in v.items], v.shape) for k in v.names]
    MatSArray(v.names, values)
end
function _to_mat(v::Cell)
    a = Array{Any}(undef, v.shape...)
    for (i, x) in enumerate(v.items)
        a[i] = _to_mat(x)
    end
    a
end
_to_mat(v) = throw(Unsupported("save of a $(mclass(v)) value", "file"))

"""
`save` over a file that JDyn did not write (Jacob, 23 December): the file is replaced, as in MATLAB, with a warning, and the original is kept once as
`<file>.orig` (`.orig2`, ... if that name holds something else). A link, or a name that does not end in `.mat`, is refused.
"""
function _keep_original(path::AbstractString)
    endswith(lowercase(path), ".mat") || throw(Unsupported("save: $(basename(path)) (JDyn saves to names ending in .mat only)", "file"))
    islink(path) && throw(Unsupported("save: $(basename(path)) is a link to another file, which JDyn does not overwrite", "file"))
    isfile(path) || return
    startswith(String(open(io -> read(io, 36), path)), "MATLAB 5.0 MAT-file, written by JDyn") && return
    k = 1
    while true
        kept = path * ".orig" * (k == 1 ? "" : string(k))
        if !ispath(kept)
            cp(path, kept); break
        end
        filesize(kept) == filesize(path) && read(kept) == read(path) && break
        k += 1
    end
    @warn "save: $(basename(path)) was not written by JDyn and is replaced; the original is kept as $(basename(path)).orig$(k == 1 ? "" : string(k))"
    nothing
end

"Write the named variables of a scope into a MAT-file (MATLAB's `save file var1 var2`; no names: all variables)."
function _save_mat(path::String, vars::Dict{String,Any}, names; append=false, globals=nothing)
    d = Dict{String,Any}()
    if append && isfile(path)
        merge!(d, mat_read(path))
    end
    for n in names
        if haskey(vars, n)
            d[n] = _to_mat(vars[n])
        elseif n in ("M_", "oo_", "options_", "estim_params_", "bayestopt_", "dataset_", "dataset_info") && globals !== nothing && haskey(globals, n)
            d[n] = _to_mat(globals[n])          # Dynare's global structures
        else
            merr("save: no such variable '$n'")
        end
    end
    mat_write(path, d)
end

bi!("save") do I, a, nout
    _need_exec("save")
    isempty(a) && merr("save: not enough input arguments")
    all(x -> x isa AbstractString, a) || _unsup("save with computed variable names or a struct argument")
    k = findfirst(x -> !startswith(x, "-"), a)                 # Octave takes the options before the file name too: save('-v7', 'out.mat', 'x')
    k === nothing && merr("save: not enough input arguments")
    a = vcat(a[k:k], a[1:k-1], a[k+1:end])
    opts = [x for x in a[2:end] if startswith(x, "-") || x in ("mat", "ascii")]
    names = [x for x in a[2:end] if !(x in opts)]
    any(o -> o in ("-ascii", "ascii", "-text", "-binary"), opts) && _unsup("save with option $(join(opts, ' '))")
    f = String(a[1]); occursin('.', basename(f)) || (f *= ".mat")
    path = isabspath(f) ? f : joinpath(I.dir === nothing ? pwd() : I.dir, f)
    vars = I.scope_stack[end].vars
    if "-struct" in opts                                      # save(file, '-struct', 's', fields...): the fields of s as variables
        isempty(names) && merr("save: missing struct name")
        S = get(vars, names[1], nothing)
        S isa MStruct || merr("save: '$(names[1])' is not a scalar structure")
        fields = names[2:end]
        for f in fields; haskey(S, f) || merr("save: no such field '$(names[1]).$f'"); end
        vars, names = Dict{String,Any}(k => S[k] for k in keys(S)), isempty(fields) ? copy(keys(S)) : fields
    end
    isempty(names) && (names = sort(collect(keys(vars))))
    _keep_original(path)
    _save_mat(path, vars, names; append="-append" in opts, globals=I.globals)
    Any[]
end

# datatomfile(s, var_list, names): write rows of oo_.endo_simul to <s>.m as `name = [ ... ];` (datatomfile.m), %15.8g per value
function _g15(x::Real)
    isnan(x) && return lpad("NaN", 15)
    isinf(x) && return lpad(x > 0 ? "Inf" : "-Inf", 15)
    Printf.format(Printf.Format("%15.8g"), x)
end
bi!("datatomfile") do I, a, nout
    _need_exec("datatomfile")
    isempty(a) && merr("Invalid call to datatomfile")
    a[1] isa AbstractString || merr("datatomfile: the file name must be a string")
    oo, M = I.globals["oo_"], I.globals["M_"]
    es = try
        get_field(oo, "endo_simul")
    catch
        zeros(0, 0)
    end
    (es isa AbstractMatrix && !isempty(es)) || merr("datatomfile: oo_.endo_simul is empty. Check why the simulation failed.")
    f = String(a[1]); ext = splitext(f)[2]
    isempty(ext) ? (f *= ".m") : ext == ".m" || merr("You did not provide a .m file as name of the datafile.")
    endo = String[string(x) for x in get_field(M, "endo_names").items]
    _names(x) = x isa Cell ? String[string(y) for y in x.items] : x isa AbstractString ? [String(x)] : merr("datatomfile: invalid variable list")
    vl = length(a) >= 2 && !(a[2] isa AbstractMatrix && isempty(a[2])) ? _names(a[2]) : endo[1:Int(get_field(M, "orig_endo_nbr"))]
    nm = length(a) >= 3 ? _names(a[3]) : vl
    length(nm) == length(vl) || merr("datatomfile:: Second and third arguments must have the same number of rows (variables)!")
    idx = Int[]
    for v in vl
        i = findfirst(==(v), endo)
        i === nothing && merr("One of the specified variables does not exist")
        push!(idx, i)
    end
    path = isabspath(f) ? f : joinpath(I.dir === nothing ? pwd() : I.dir, f)
    open(path, "w") do io
        println(io, "% Dataset generated by ", get_field(M, "fname"), ".mod")
        for (k, i) in enumerate(idx)
            println(io, nm[k], " = [")
            for x in es[i, :]
                println(io, _g15(x))
            end
            println(io, "];\n")
        end
    end
    Any[]
end

"Dynare writes <M_.dname>/Output/<fname>_results.mat (M_, oo_, options_) at the end of a run; other tests load it."
function save_results_mat(dir::AbstractString, fname::AbstractString, M_, oo_, options_)
    out = joinpath(dir, haskey(M_, "dname") ? String(M_["dname"]) : fname, "Output"); mkpath(out)
    d = Dict{String,Any}()
    for (n, v) in (("M_", M_), ("oo_", oo_), ("options_", options_))
        try
            d[n] = _to_mat(v)
        catch e
            @warn "$(fname)_results.mat: $n was not saved ($(first(replace(sprint(showerror, e), r"\s+" => " "), 200)))"
        end
    end
    mat_write(joinpath(out, fname * "_results.mat"), d)
end

# ---------------------------------------------------------------------- regexp / regexpi / regexprep
# PCRE through Julia's Regex.  Output order as Octave: start, end, token extents, match, tokens, names, split; selectors
# 'match', 'tokens', 'names', 'start', 'end', 'split', 'once' reorder the outputs; a cell array of strings maps over its elements.
function _re_one(str::AbstractString, pat::AbstractString, opts::Vector{String}, nout::Int, icase::Bool)
    occursin(r"\(\?<[A-Za-z]", pat) && _unsup("regexp with named tokens")
    once = "once" in opts
    sel = [o for o in opts if o in ("match", "tokens", "names", "start", "end", "split", "tokenExtents")]
    rx = Regex(pat, icase || "ignorecase" in opts ? "i" : "")
    ms = collect(eachmatch(rx, str))
    once && length(ms) > 1 && (ms = ms[1:1])
    starts = Float64[m.offset for m in ms]
    ends = Float64[m.offset + ncodeunits(m.match) - 1 for m in ms]
    mt = Any[m.match for m in ms]
    ntok(m) = isempty(m.captures) ? Any[m.match] : Any[c === nothing ? "" : String(c) for c in m.captures]
    tk = Any[(c = ntok(m); Cell(c, (1, length(c)))) for m in ms]
    # split
    pieces = Any[]
    pos = 1
    for m in ms
        push!(pieces, String(str[pos:prevind(str, m.offset)]))
        pos = m.offset + ncodeunits(m.match)
    end
    push!(pieces, pos <= ncodeunits(str) ? String(str[pos:end]) : "")
    function pack(v, kind)
        if once
            if kind in (:start, :end)
                return isempty(v) ? zeros(0, 0) : v[1]
            elseif kind == :match
                return isempty(v) ? "" : v[1]
            elseif kind == :tokens
                return isempty(v) ? Cell(Any[], (0, 0)) : v[1]
            end
        end
        kind in (:start, :end) && return isempty(v) ? zeros(1, 0) : ret(reshape(Float64.(v), 1, :))
        Cell(Any[v...], (1, length(v)))
    end
    nmstruct = MStruct()
    vals = Dict(:start => pack(starts, :start), :end => pack(ends, :end), :match => pack(mt, :match), :tokens => pack(tk, :tokens),
                :names => nmstruct, :split => Cell(pieces, (1, length(pieces))), :tokenExtents => Cell(Any[], (1, 0)))
    default = [:start, :end, :tokenExtents, :match, :tokens, :names, :split]
    order = isempty(sel) ? default : vcat([Symbol(o) for o in sel], [d for d in default if !(String(d) in sel)])
    Any[vals[o] for o in order[1:max(nout, 1)]]
end
function _regexp(I, a, nout, icase, who)
    length(a) >= 2 || merr("Invalid call to $who")
    pat = _str(a[2], who)
    opts = String[_str(o, who) for o in a[3:end]]
    s = a[1]
    if s isa Cell
        n = max(nout, 1)
        outs = [Vector{Any}(undef, length(s.items)) for _ in 1:n]
        for (i, x) in enumerate(s.items)
            x isa AbstractString || merr("$who: all cells must be strings")
            r = _re_one(x, pat, opts, n, icase)
            for k in 1:n; outs[k][i] = r[k]; end
        end
        return Any[Cell(outs[k], s.shape) for k in 1:n]
    end
    s isa AbstractString || merr("$who: the input must be a string or a cell array of strings")
    _re_one(s, pat, opts, nout, icase)
end
bi!("regexp") do I, a, nout; _regexp(I, a, nout, false, "regexp"); end
bi!("regexpi") do I, a, nout; _regexp(I, a, nout, true, "regexpi"); end
bi!("regexprep") do I, a, nout
    length(a) >= 3 || merr("Invalid call to regexprep")
    rep = replace(_str(a[3], "regexprep"), r"\$(\d)" => s"\\\1")
    once = any(o -> o isa AbstractString && o == "once", a[4:end])
    f(x) = replace(x, Regex(_rx_words(_str(a[2], "regexprep"))) => SubstitutionString(rep); count=once ? 1 : typemax(Int))
    a[1] isa Cell ? Cell(Any[f(x) for x in a[1].items], a[1].shape) : f(_str(a[1], "regexprep"))
end

# collect_latex_files (a Dynare command that arrives as MATLAB text when the file calls it with a semicolon): it only writes the
# <fname>_TeX_binder.tex of the files Dynare wrote with the tex options; nothing in the workspace changes
bi!("collect_latex_files") do I, a, nout
    Any[]
end

# matlab/getPowerDeriv.m: the k-th derivative of x^p (used by the preprocessor's static and dynamic block files)
bi!("getPowerDeriv") do I, a, nout
    length(a) == 3 || merr("Invalid call to getPowerDeriv")
    x, p, k = Float64(farr(a[1])[1]), Float64(farr(a[2])[1]), Float64(farr(a[3])[1])
    # the file's own operations: MATLAB's round, `^` as the interpreter's (glibc pow; a complex result is refused), as the compiled block functions
    ret(_bf_get_power_deriv(x, p, Int(k)))
end
