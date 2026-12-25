# Built-ins of ordinary user code around Dynare commands: sortrows, unique, mode, magic, histc, prctile, trapz, polyfit, eig, containers.Map.
# Each follows Octave 8.4's function of the same name.

"The order of `key` as Octave's sort gives it: stable, NaN last when ascending and first when descending."
_sort_order(key::AbstractVector{Float64}, desc::Bool) =
    sortperm(key; alg=MergeSort, lt = desc ? ((p, q) -> q < p || (isnan(p) && !isnan(q))) : ((p, q) -> p < q || (isnan(q) && !isnan(p))))
_sort_order(key::AbstractVector{String}, desc::Bool) = sortperm(key; alg=MergeSort, rev=desc)

_cellstr(c::Cell, who) = String[x isa AbstractString ? String(x) : merr("$who: only cell arrays of character strings may be sorted") for x in c.items]

"`[s, k] = sort(x, dim, mode)`."
function _msort(I, a, nout)
    _nargs(a, 1, 3, "sort")
    x = a[1]
    dim, desc = 0, false
    for o in a[2:end]
        if o isa AbstractString
            m = lowercase(o)
            m in ("ascend", "descend") || merr("sort: MODE must be either \"ascend\" or \"descend\"")
            desc = m == "descend"
        else
            dim = as_index_int(o, "sort: DIM")
            dim in (1, 2) || _unsup("sort along dimension $dim")
        end
    end
    shp = shape_of(x)
    d = dim != 0 ? dim : shp[1] == 1 ? 2 : 1
    pos = reshape(collect(1:shp[1]*shp[2]), shp)
    order, ind = copy(pos), zeros(shp)
    key = x isa Cell ? _cellstr(x, "sort") : x isa AbstractString ? Float64.(_chars(x)) : vec(farr(x))
    if x isa Cell && !(1 in shp) && !isempty(x.items)
        _unsup("sort of a cell matrix")
    end
    for k in 1:shp[3-d]
        slice = d == 1 ? pos[:, k] : pos[k, :]
        p = _sort_order(key[slice], desc)
        for (i, q) in enumerate(p)
            r, c = d == 1 ? (i, k) : (k, i)
            order[r, c] = slice[q]
            ind[r, c] = q
        end
    end
    out = if x isa Cell
        Cell(Any[x.items[i] for i in vec(order)], shp)
    elseif x isa AbstractString
        cs = collect(x)
        String(Char[cs[i] for i in vec(order)])
    else
        v = arr(x)
        ret(v[order])
    end
    nout > 1 ? Any[out, ret(ind)] : out
end
BUILTINS["sort"] = _msort

"sortrows.m for a numeric matrix (column by column, last first) or a cell array of strings."
function _sortrows(x, spec)
    if x isa Cell
        x.shape[2] == 1 || x.shape[1] <= 1 || _unsup("sortrows of a cell matrix")
        spec === nothing || length(spec) == 1 && spec[1] == 1 || _unsup("sortrows of a cell array with column numbers")
        idx = x.shape[2] == 1 ? _sort_order(_cellstr(x, "sortrows"), false) : collect(1:length(x.items))
        return Cell(Any[x.items[i] for i in idx], x.shape), idx
    end
    A = arr(x)
    n, m = size(A)
    cols = spec === nothing ? collect(1:m) : spec
    all(c -> c != 0 && abs(c) <= m, cols) || merr("sortrows: invalid column specification")
    idx = collect(1:n)
    for c in reverse(cols)
        p = _sort_order(Float64.(A[idx, abs(c)]), c < 0)
        idx = idx[p]
    end
    A[idx, :], idx
end
bi!("sortrows") do I, a, nout
    _nargs(a, 1, 2, "sortrows")
    spec = nothing
    if length(a) == 2
        a[2] isa AbstractString && _unsup("sortrows with a mode string")
        spec = Int[as_index_int(v, "sortrows: column") for v in vec(farr(a[2]))]
    end
    B, idx = _sortrows(a[1], spec)
    out = B isa Cell ? B : ret(B)
    nout > 1 ? Any[out, ret(reshape(Float64.(idx), :, 1))] : out
end

"unique.m: `[u, i, j] = unique(x, 'rows' | 'first' | 'last' | 'stable' | 'sorted')`."
function _unique(I, a, nout)
    isempty(a) && merr("Invalid call to unique")
    x = a[1]
    opts = String[_str(o, "unique") for o in a[2:end]]
    for o in opts
        o in ("rows", "first", "last", "stable", "sorted") || merr("unique: invalid option")
    end
    rows_, stable, lastocc = "rows" in opts, "stable" in opts, "last" in opts
    (lastocc && ("first" in opts || stable || "sorted" in opts)) && merr("unique: cannot specify \"first\"/\"last\" with these options")
    (x isa Cell || x isa AbstractString || is_num(x)) || merr("unique: X must be an array or cell array of strings")
    x isa Cell && (_cellstr(x, "unique"); rows_ = false)
    shp = shape_of(x)
    rows_ && x isa AbstractString && _unsup("unique(..., 'rows') of a string")
    n = rows_ ? shp[1] : shp[1] * shp[2]
    none = zeros(0, 0)
    outputs(u, i, j) = Any[u, i, j][1:max(nout, 1)]
    if n == 0
        u = x
        (!rows_ && shp != (0, 0)) && (u = x isa Cell ? Cell(Any[], (0, 1)) : x isa AbstractString ? "" : zeros(0, 1))
        return outputs(u, none, none)
    end
    n == 1 && return outputs(x, 1.0, 1.0)
    vector = shp[1] == 1 || shp[2] == 1
    # the items in the order they are given: rows, or the elements in column-major order
    flat = rows_ ? nothing : x isa Cell ? x.items : x isa AbstractString ? collect(x) : vec(arr(x))
    ind = rows_ ? _sortrows(x, nothing)[2] :
          x isa Cell ? _sort_order(_cellstr(x, "unique"), false) : _sort_order(Float64[v isa Char ? Int(v) : v for v in flat], false)
    A = rows_ ? arr(x) : nothing
    match = rows_ ? Bool[all(A[ind[k], :] .== A[ind[k+1], :]) for k in 1:n-1] : Bool[flat[ind[k]] == flat[ind[k+1]] for k in 1:n-1]
    drop = falses(n)                                        # which of the sorted positions go
    if stable
        for k in 1:n-1; match[k] && (drop[k+1] = true); end
    else
        for k in 1:n-1; match[k] && (drop[lastocc ? k : k+1] = true); end
    end
    keep = ind[.!drop]
    stable && sort!(keep)
    u = if rows_
        ret(A[stable ? keep : ind[[!(k < n && match[k]) for k in 1:n]], :])
    else
        items = Any[flat[i] for i in keep]
        ushape = !vector || (shp[2] == 1) ? (length(items), 1) : (1, length(items))
        if x isa Cell
            Cell(items, ushape)
        elseif x isa AbstractString
            String(Char[items...])
        else
            v = arr(x)
            ret(reshape(eltype(v)[items...], ushape))
        end
    end
    column(v) = ret(reshape(Float64.(v), :, 1))
    j = none
    if nout > 2
        if stable
            @warn "unique: third output J is not yet implemented"       # Octave's warning; J is []
        else
            jj = zeros(n); g = 1
            for k in 1:n
                k > 1 && !match[k-1] && (g += 1)
                jj[ind[k]] = g
            end
            j = column(jj)
        end
    end
    outputs(u, column(keep), j)
end
BUILTINS["unique"] = _unique

bi!("mode") do I, a, nout
    _nargs(a, 1, 1, "mode")
    nout > 2 && _unsup("mode with three outputs")
    x = farr(a[1])
    isempty(x) && _unsup("mode of an empty array")
    any(isnan, x) && _unsup("mode with NaN")
    one(v) = begin
        s = sort(v); best, f, i = s[1], 0, 1
        while i <= length(s)
            j = i
            while j < length(s) && s[j+1] == s[i]; j += 1; end
            j - i + 1 > f && ((best, f) = (s[i], j - i + 1))
            i = j + 1
        end
        (best, Float64(f))
    end
    r = size(x, 1) == 1 ? [one(x[1, :])] : [one(x[:, k]) for k in 1:size(x, 2)]
    m, f = reshape(first.(r), 1, :), reshape(last.(r), 1, :)
    nout > 1 ? Any[ret(m), ret(f)] : ret(m)
end

"magic.m"
function _magic(n::Int)
    n < 1 && return zeros(0, 0)
    n == 1 && return ones(1, 1)
    if isodd(n)
        M = zeros(n * n)
        for k in 0:n*n-1
            shift = fld(k, n)
            c = mod(k + 1 - shift + (n - 3) ÷ 2, n)
            r = mod(n * n - k + 2 * shift, n)
            M[c*n+r+1] = k + 1
        end
        return reshape(M, n, n)
    elseif n % 4 == 0
        M = permutedims(reshape(Float64.(1:n*n), n, n))
        for start in ((1, 4), (2, 3))
            ix = vcat(collect(start[1]:4:n), collect(start[2]:4:n))
            M[ix, ix] = M[reverse(ix), reverse(ix)]
        end
        return M
    end
    m = n ÷ 2
    A = _magic(m)
    M = [A A.+2m*m; A.+3m*m A.+m*m]
    k = (m - 1) ÷ 2
    if k > 1
        ix, jx = collect(1:m), vcat(collect(2:k), collect(n-k+2:n))
        M[vcat(ix, ix .+ m), jx] = M[vcat(ix .+ m, ix), jx]
    end
    ix = vcat(collect(1:k), collect(k+2:m))
    M[vcat(ix, ix .+ m), 1] = M[vcat(ix .+ m, ix), 1]
    i = k + 1
    M[[i, i+m], i] = M[[i+m, i], i]
    M
end
bi!("magic") do I, a, nout
    _nargs(a, 1, 1, "magic")
    n = trunc(Int, scalar(a[1], "magic"))
    n < 0 && merr("magic: N must be non-negative")
    n > 4000 && _unsup("magic of an order above 4000")
    ret(_magic(n))
end

# `histc(x, edges)` of vectors (with an output; without one JDyn draws nothing, src/matlab/graphics.jl)
let draw = BUILTINS["histc"]
    BUILTINS["histc"] = function (I, a, nout)
        nout == 0 && return draw(I, a, nout)
        length(a) == 2 || _unsup("histc with a dimension argument")
        x, e = farr(a[1]), vec(farr(a[2]))
        (minimum(size(x)) <= 1 && minimum(size(farr(a[2]))) <= 1) || _unsup("histc of a matrix")
        (issorted(e) && !any(isnan, e)) || merr("histc: EDGES must be monotonically increasing")
        c = zeros(length(e))
        for v in x
            isnan(v) && continue
            if v == e[end]
                c[end] += 1
            else
                k = searchsortedlast(e, v)
                1 <= k < length(e) && (c[k] += 1)
            end
        end
        ret(size(x, 1) == 1 ? reshape(c, 1, :) : reshape(c, :, 1))
    end
end

bi!("prctile") do I, a, nout
    _nargs(a, 1, 3, "prctile")
    p = length(a) < 2 || (a[2] isa AbstractMatrix && isempty(a[2])) ? [0.0, 25.0, 50.0, 75.0, 100.0] : vec(farr(a[2]))
    x = farr(a[1])
    d = length(a) == 3 ? as_index_int(a[3], "prctile: DIM") : _dim1(x)
    q = reshape(p ./ 100, d == 1 ? (:, 1) : (1, :))
    BUILTINS["quantile"](I, Any[a[1], ret(q), Float64(d)], nout)
end

bi!("trapz") do I, a, nout
    _nargs(a, 1, 2, "trapz")
    y = farr(a[end])
    d = _dim1(y)
    Y = d == 2 ? permutedims(y) : y
    n = size(Y, 1)
    r = if length(a) == 1
        [sum(0.5 .* (Y[2:n, k] .+ Y[1:n-1, k])) for k in 1:size(Y, 2)]
    else
        x = vec(farr(a[1]))
        length(x) == n || merr("trapz: length of X and length of Y along DIM must match")
        [sum(0.5 .* diff(x) .* (Y[2:n, k] .+ Y[1:n-1, k])) for k in 1:size(Y, 2)]
    end
    ret(d == 2 ? reshape(r, :, 1) : reshape(r, 1, :))
end

# polyfit.m: a pivoted QR of the Vandermonde matrix.
bi!("polyfit") do I, a, nout
    _nargs(a, 3, 3, "polyfit")
    yrow = shape_of(a[2])[1] == 1
    x, y = vec(farr(a[1])), vec(farr(a[2]))
    length(x) == length(y) || merr("polyfit: X and Y must have the same number of points")
    a[3] isa AbstractMatrix{Bool} && _unsup("polyfit with a mask of powers")
    d = scalar(a[3], "polyfit: N")
    (d >= 0 && isfinite(d) && d == floor(d)) || merr("polyfit: N must be a non-negative integer")
    n = Int(d)
    n < length(x) || _unsup("polyfit with a degree not below the number of points")
    mu = nothing
    if nout > 2
        mean_ = sum(x) / length(x)
        mu = [mean_, length(x) == 1 ? 0.0 : sqrt(sum(abs2, x .- mean_) / (length(x) - 1))]
        x = (x .- mu[1]) ./ mu[2]
    end
    X = Float64[_pow(xi, Float64(n - j)) for xi in x, j in 0:n]
    F, tau, k = LinearAlgebra.LAPACK.geqp3!(copy(X))
    R = LinearAlgebra.triu(F[1:n+1, :])
    Q = LinearAlgebra.LAPACK.orgqr!(F, tau)
    z = LinearAlgebra.UpperTriangular(R) \ (Q' * y)
    p = zeros(n + 1); p[k] = z
    out = Any[ret(reshape(p, 1, :))]
    if nout > 1
        yf = X * p
        S = MStruct()
        S["yf"] = ret(yrow ? reshape(yf, 1, :) : reshape(yf, :, 1))
        S["X"] = ret(X)
        C = try
            U = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(R' * R)).U
            Ui = inv(U)
            (Ui * Ui')[k, k]
        catch
            fill(NaN, n, n)
        end
        S["R"] = ret(R)
        S["C"] = ret(C)
        S["df"] = Float64(max(0, length(x) - n - 1))
        S["normr"] = LinearAlgebra.norm(yf - y)
        push!(out, S)
        nout > 2 && push!(out, ret(reshape(mu, 1, :)))
    end
    out
end

bi!("rank") do I, a, nout
    length(a) == 1 || _unsup("rank with a tolerance")
    A = farr(a[1])
    isempty(A) && return 0.0
    all(isfinite, A) || merr("rank: matrix contains Inf or NaN values")
    s = LinearAlgebra.svdvals(A)
    Float64(count(>(maximum(size(A)) * maximum(s) * eps(Float64)), s))
end

bi!("eig") do I, a, nout
    length(a) == 1 || _unsup("eig with options or two matrices")
    A = farr(a[1])
    size(A, 1) == size(A, 2) || merr("eig: argument must be a square matrix")
    all(isfinite, A) || merr("eig: matrix contains Inf or NaN values")
    isempty(A) && return nout > 1 ? Any[zeros(0, 0), zeros(0, 0)] : zeros(0, 1)
    (A == A' || isreal(LinearAlgebra.eigvals(A))) || _cplx()
    w, V = _oeig_real(Matrix{Float64}(A); force=true)
    nout <= 1 && return ret(reshape(w, :, 1))
    nout == 2 || _unsup("eig with three outputs")
    Any[ret(Matrix(V)), ret(Matrix(LinearAlgebra.Diagonal(w)))]
end

bi!("poly") do I, a, nout
    length(a) == 1 || merr("Invalid call to poly")
    x = farr(a[1])
    isempty(x) && return 1.0
    minimum(size(x)) == 1 || _unsup("poly of a matrix")
    all(isfinite, x) || merr("poly: inputs must not contain Inf or NaN")
    y = zeros(length(x) + 1)
    y[1] = 1.0
    for (k, v) in enumerate(vec(x))
        y[2:k+1] .-= v .* y[1:k]
    end
    ret(reshape(y, 1, :))
end

# polynomials and filtering
_polyvector(v, who) = (x = farr(v); (minimum(size(x)) == 1 || (isempty(x) && who != "conv")) || merr("$who: argument must be a vector"); vec(x))
function _conv_sums(x, y)
    out = zeros(length(x) + length(y) - 1)
    for j in eachindex(y), i in eachindex(x)
        out[i+j-1] += x[i] * y[j]
    end
    out
end
bi!("conv") do I, a, nout
    length(a) == 2 || _unsup("conv with a shape argument")
    x, y = _polyvector(a[1], "conv"), _polyvector(a[2], "conv")
    out = _conv_sums(x, y)
    row = (length(x) > length(y) && shape_of(a[1])[1] == 1) || (length(x) <= length(y) && shape_of(a[2])[1] == 1)
    ret(row ? reshape(out, 1, :) : reshape(out, :, 1))
end
bi!("polyder") do I, a, nout
    (length(a) == 1 && nout <= 1) || _unsup("polyder of a product or a quotient")
    p = _polyvector(a[1], "polyder")
    n = length(p)
    n == 1 && return 0.0
    n == 0 && return zeros(0, 0)
    ret(reshape(p[1:n-1] .* collect(n-1:-1.0:1), 1, :))
end
bi!("polyint") do I, a, nout
    _nargs(a, 1, 2, "polyint")
    p = _polyvector(a[1], "polyint")
    isempty(p) && return zeros(0, 0)
    k = length(a) == 2 ? scalar(a[2], "polyint: K") : 0.0
    ret(reshape(vcat(p ./ collect(length(p):-1.0:1), k), 1, :))
end
function _filter_columns(b, d, X, n)
    Y = zeros(size(X))
    row = size(X, 1) == 1
    for c in 1:(row ? 1 : size(X, 2))
        x = row ? vec(X) : X[:, c]
        z = zeros(n)
        for i in eachindex(x)
            y = z[1] + b[1] * x[i]
            for k in 1:n-1
                z[k] = z[k+1] - d[k+1] * y + b[k+1] * x[i]
            end
            row ? (Y[1, i] = y) : (Y[i, c] = y)
        end
    end
    Y
end
# filter.cc: direct form II transposed, on each column of a matrix (a vector along its length)
bi!("filter") do I, a, nout
    (length(a) == 3 && nout <= 1) || _unsup("filter with initial conditions or a dimension")
    b, d = _polyvector(a[1], "filter"), _polyvector(a[2], "filter")
    X = farr(a[3])
    (isempty(d) || d[1] == 0) && merr("filter: a(1) must be nonzero")
    n = max(length(b), length(d))
    b = vcat(b, zeros(n - length(b))) ./ d[1]
    d = vcat(d, zeros(n - length(d))) ./ d[1]
    ret(_filter_columns(b, d, X, n))
end
_isprime(n) = n >= 2 && all(p -> n % p != 0, 2:isqrt(n))
bi!("isprime") do I, a, nout
    _nargs(a, 1, 1, "isprime")
    x = farr(a[1])
    all(isinteger, x) || merr("isprime: X contains non-integer entries")
    all(v -> abs(v) <= 1e10, x) || _unsup("isprime of a number above 1e10")
    ret(Matrix{Bool}(map(v -> _isprime(abs(Int(v))), x)))
end
bi!("primes") do I, a, nout
    _nargs(a, 1, 1, "primes")
    n = scalar(a[1], "primes: N")
    n > 1e7 && _unsup("primes above 1e7")
    p = Float64[k for k in 2:floor(Int, max(n, 1)) if _isprime(k)]
    ret(reshape(p, 1, :))
end
for (name, f) in (("gcd", gcd), ("lcm", lcm))
    bi!(name) do I, a, nout
        (length(a) == 2 && nout <= 1) || _unsup("$name with these arguments")
        x, y = farr(a[1]), farr(a[2])
        (all(v -> isinteger(v) && abs(v) <= 9.007199254740992e15, x) && all(v -> isinteger(v) && abs(v) <= 9.007199254740992e15, y)) || merr("$name: all values must be integers")
        (size(x) == size(y) || length(x) == 1 || length(y) == 1) || merr("$name: nonconformant arguments")
        ret(broadcast((p, q) -> Float64(f(Int(p), Int(q))), x, y))
    end
end
for (name, front) in (("postpad", false), ("prepad", true))
    bi!(name) do I, a, nout
        _nargs(a, 2, 3, name)
        x = farr(a[1])
        minimum(size(x)) <= 1 || _unsup("$name of a matrix")
        l = as_index_int(a[2], "$name: L")
        l < 0 && merr("$name: second argument must be a positive scaler")
        c = length(a) == 3 && !(a[3] isa AbstractMatrix && isempty(a[3])) ? scalar(a[3], "$name: C") : 0.0
        v, n = vec(x), length(x)
        out = n >= l ? (front ? v[n-l+1:n] : v[1:l]) : front ? vcat(fill(c, l - n), v) : vcat(v, fill(c, l - n))
        ret(size(x, 1) == 1 && size(x, 2) != 1 ? reshape(out, 1, :) : reshape(out, :, 1))
    end
end
bi!("sumsq") do I, a, nout
    _nargs(a, 1, 1, "sumsq")
    x = farr(a[1])
    size(x) == (0, 0) && return 0.0
    d = size(x, 1) == 1 ? 2 : 1
    ret(sum(abs2, x; dims=d))
end
bi!("validatestring") do I, a, nout
    length(a) >= 2 && a[1] isa AbstractString && a[2] isa Cell || _unsup("validatestring with these arguments")
    s = lowercase(a[1])
    hits = String[c for c in a[2].items if c isa AbstractString && startswith(lowercase(c), s)]
    length(hits) == 1 && return hits[1]
    exact = findfirst(c -> lowercase(c) == s, hits)
    exact === nothing || return hits[exact]
    merr("validatestring: '$(a[1])' does not match any valid string:\n" * join(a[2].items, "\n"))
end

# strings
const _BLANKS = (' ', '\t', '\n', '\v', '\f', '\r')
_charmask(f, s::AbstractString) = isempty(s) ? Matrix{Bool}(undef, 0, 0) : ret(reshape(Bool[f(c) for c in s], 1, :))
bi!("isspace") do I, a, nout
    _nargs(a, 1, 1, "isspace")
    a[1] isa AbstractString ? _charmask(c -> c in _BLANKS, a[1]) : _unsup("isspace of a $(mclass(a[1]))")
end
bi!("isstrprop") do I, a, nout
    _nargs(a, 2, 2, "isstrprop")
    s = a[1]
    s isa AbstractString || _unsup("isstrprop of a $(mclass(s))")
    all(isascii, s) || _unsup("isstrprop of non-ASCII text")
    kind = _str(a[2], "isstrprop")
    f = kind == "alpha" ? isletter : kind == "digit" ? isdigit : kind in ("alphanum", "alphanumeric") ? (c -> isletter(c) || isdigit(c)) :
        kind in ("wspace", "space") ? (c -> c in _BLANKS) : kind == "upper" ? isuppercase : kind == "lower" ? islowercase : _unsup("isstrprop type $kind")
    _charmask(f, s)
end
bi!("strtok") do I, a, nout
    _nargs(a, 1, 2, "strtok")
    s = a[1] isa AbstractString ? String(a[1]) : _unsup("strtok of a $(mclass(a[1]))")
    delim = length(a) == 2 ? collect(_str(a[2], "strtok")) : collect(_BLANKS)
    cs = collect(s)
    i = findfirst(c -> !(c in delim), cs)
    if i === nothing
        tok, rest = "", ""
    else
        j = findnext(c -> c in delim, cs, i)
        tok = String(cs[i:(j === nothing ? end : j - 1)])
        rest = j === nothing ? "" : String(cs[j:end])
    end
    Any[tok, rest][1:max(nout, 1)]
end
for (name, find_) in (("index", findfirst), ("rindex", findlast))
    bi!(name) do I, a, nout
        _nargs(a, 2, 2, name)
        s, t = _str(a[1], name), _str(a[2], name)
        (isascii(s) && isascii(t)) || _unsup("$name of non-ASCII text")
        isempty(t) && return 0.0
        hits = [i for i in 1:ncodeunits(s)-ncodeunits(t)+1 if startswith(SubString(s, i), t)]
        isempty(hits) ? 0.0 : Float64(name == "index" ? first(hits) : last(hits))
    end
end

# ---------------------------------------------------------------------- containers.Map
"A containers.Map: a handle object (copies share it), its keys in sorted order."
mutable struct MMap <: MObject
    keytype::String
    valtype::String
    d::Dict{Any,Any}
end
mclass(::MMap) = "containers.Map"
_map_keys(m::MMap) = sort!(collect(keys(m.d)))
_keycell(ks) = Cell(Any[ks...], (1, length(ks)))
function _map_key(m::MMap, k)
    if m.keytype == "char"
        k isa AbstractString && return String(k)
    elseif k isa Real && !(k isa Bool) || (k isa Bool)
        return Float64(k)
    end
    merr("containers.Map: specified key type does not match the type of this container")
end
_numscalar(v) = v isa Float64 || v isa Bool
function _map_store!(m::MMap, k, v)
    k = _map_key(m, k)
    ((m.valtype == "char" && !(v isa AbstractString)) || (m.valtype == "double" && !_numscalar(v))) &&
        merr("containers.Map: specified value type does not match the type of this container")
    m.d[k] = v
    m
end
function _map_lookup(m::MMap, k)
    k = _map_key(m, k)
    get(m.d, k) do
        merr("containers.Map: specified key <$(k isa Float64 ? _g_fmt(k) : k)> does not exist")
    end
end
function _map_new(I, a, nout)
    m = MMap("char", "any", Dict{Any,Any}())
    isempty(a) && return m
    if length(a) in (4, 6) && a[1] == "KeyType" || (length(a) == 4 && a[1] == "ValueType")
        opts = Dict(a[i] => a[i+1] for i in 1:2:length(a))
        kt, vt = get(opts, "KeyType", "char"), get(opts, "ValueType", "any")
        kt in ("char", "double") || _unsup("containers.Map with KeyType $kt")
        vt in ("any", "char", "double") || _unsup("containers.Map with ValueType $vt")
        return MMap(kt, vt, Dict{Any,Any}())
    end
    length(a) == 2 || _unsup("containers.Map with these arguments")
    ks = a[1] isa Cell ? a[1].items : a[1] isa AbstractMatrix ? Any[x for x in vec(farr(a[1]))] : Any[a[1]]
    vs = a[1] isa Cell || a[1] isa AbstractMatrix ? (a[2] isa Cell ? a[2].items : a[2] isa AbstractMatrix ? Any[ret(fill(x, 1, 1)) for x in vec(arr(a[2]))] : Any[a[2]]) : Any[a[2]]
    length(ks) == length(vs) || merr("Map: the number of keys must match the number of values")
    if all(k -> k isa AbstractString, ks)
        m.keytype = "char"
    elseif all(k -> k isa Real, ks)
        m.keytype = "double"
    else
        merr("containers.Map: keys must be all numbers or all strings")
    end
    m.valtype = all(v -> v isa AbstractString, vs) ? "char" : all(_numscalar, vs) ? "double" : "any"
    for (k, v) in zip(ks, vs)
        _map_store!(m, k, v)
    end
    m
end
PKG_FUNCS["containers.Map"] = _map_new

function _map_values(I, a, nout)
    m = a[1]
    ks = length(a) == 1 ? _map_keys(m) : (a[2] isa Cell ? a[2].items : merr("containers.Map: input argument 'keySet' must be a cell"))
    vals = Any[haskey(m.d, _map_key(m, k)) ? m.d[_map_key(m, k)] : merr("containers.Map: key <$k> does not exist") for k in ks]
    Cell(vals, (1, length(vals)))
end
const _MAP_METHODS = Dict{String,Function}(
    "keys" => (I, a, nout) -> _keycell(_map_keys(a[1])),
    "values" => _map_values,
    "isKey" => function (I, a, nout)
        length(a) == 2 || merr("Invalid call to isKey")
        m, k = a[1], a[2]
        has(x) = (m.keytype == "char" ? x isa AbstractString : x isa Real) && haskey(m.d, _map_key(m, x))
        k isa Cell ? ret(reshape(Bool[has(x) for x in k.items], k.shape)) : has(k)
    end,
    "remove" => function (I, a, nout)
        length(a) == 2 || merr("Invalid call to remove")
        m = a[1]
        for k in (a[2] isa Cell ? a[2].items : Any[a[2]])
            key = _map_key(m, k)
            haskey(m.d, key) || merr("containers.Map: key <$k> does not exist")
            delete!(m.d, key)
        end
        m
    end,
    "length" => (I, a, nout) -> Float64(length(a[1].d)),
    "numel" => (I, a, nout) -> 1.0,
    "isempty" => (I, a, nout) -> isempty(a[1].d),
    "size" => function (I, a, nout)
        n = Float64(length(a[1].d))
        length(a) == 1 && nout <= 1 || _unsup("size of a containers.Map with these arguments")
        n == 0 ? [0.0 1.0] : [n 1.0]
    end)
OBJM["containers.Map"] = _MAP_METHODS
_isprop(o::MMap, n) = n in ("KeyType", "ValueType", "Count")
function _property(o::MMap, n)
    n == "KeyType" && return o.keytype
    n == "ValueType" && return o.valtype
    _unsup("the property Count of a containers.Map (a uint64 in MATLAB, whose arithmetic JDyn does not do; use length(m))")
end
function obj_field(I, o::MMap, name)
    _isprop(o, name) && return _property(o, name)
    f = get(_MAP_METHODS, name, nothing)
    f === nothing && merr("containers.Map: unknown property '$name'")
    _one_value(f(I, Any[o], 1))
end
function obj_method_call(I, o::MMap, name::AbstractString, argnodes, sc, nargout)
    _isprop(o, name) && return Any[_property(o, name)]
    f = get(_MAP_METHODS, name, nothing)
    f === nothing && merr("containers.Map: unknown method '$name'")
    _aslist(f(I, Any[o; ev_arglist(I, argnodes, sc)], nargout))
end
function obj_index(I, v::MMap, args)
    length(args) == 1 || merr("containers.Map: only '()' indexing with exactly one key is supported")
    _map_lookup(v, args[1])
end
function obj_assign(I, cur::MMap, chain, i, value, sc)
    acc = chain[i]
    (i == length(chain) && acc isa IndexE && !acc.brace) || _unsup("this assignment into a containers.Map")
    args = Any[a isa ColonAll ? ":" : ev(I, a, sc) for a in acc.args]
    length(args) == 1 || merr("containers.Map: only '()' indexing with exactly one key is supported")
    _map_store!(cur, args[1], value)
end

# Two of Dynare's functions with a registered bug.
_host_replicates(I) = (m = I.host.model; m isa Model && _model_replicate_bugs(m))

"nanmean.m of the dseries toolbox, which Dynare uses under Octave: for a row vector it averages down the columns (bug `nanmean-row-vector`)."
BUILTINS["nanmean"] = function (I, a, nout)
    _nargs(a, 1, 2, "nanmean")
    a[1] isa Union{AbstractString,Cell,MStruct} && _unsup("nanmean of this kind of argument")
    ndims(arr(a[1])) > 2 && merr("This function is not implemented for arrays with dimension greater than two!")
    x = farr(a[1])
    dim = if length(a) == 2
        d = farr(a[2])
        length(d) == 1 && isnan(d[1]) ? 0 : length(d) == 1 && d[1] == 1 ? 1 : 2
    elseif size(x, 1) == 1 && size(x, 2) > 1
        dynare_bug("nanmean-row-vector", _host_replicates(I)) ? 1 : 2
    else
        length(x) == 1 || isempty(x) ? 0 : 1
    end
    dim == 0 && return ret(copy(x))
    avg(v) = (c = filter(!isnan, v); isempty(c) ? NaN : _ssum(c) / length(c))
    dim == 1 ? ret(reshape(Float64[avg(view(x, :, j)) for j in axes(x, 2)], 1, :)) : ret(reshape(Float64[avg(view(x, i, :)) for i in axes(x, 1)], :, 1))
end

"""
get_irf.m, which without a list of variables takes their names from the first fields of oo_.irfs instead of the fields of the shock asked for (bug
`get-irf-without-list`): with them the shipped file does what was meant.
"""
BUILTINS["get_irf"] = function (I, a, nout)
    if length(a) == 1 && a[1] isa AbstractString && I.host.model isa Model
        oo = I.host.oo.results
        r = oo isa MStruct && haskey(oo, "irfs") ? oo["irfs"] : nothing
        if r isa MStruct
            fields, tail = String[String(k) for k in keys(r)], "_" * a[1]
            own = filter(f -> endswith(f, tail), fields)
            names = String[chop(f; tail=length(tail)) for f in own]
            filter!(in(I.host.model.endo_names), names)              # not the fields of a shock whose name ends in _<shock>
            if !isempty(names) && fields[1:length(own)] != [n * tail for n in names] && !dynare_bug("get-irf-without-list", _host_replicates(I))
                a = Any[a[1]; names]
            end
        end
    end
    u = unit(I, "get_irf")
    u isa ParseError && throw(Unsupported("Dynare's get_irf.m cannot be parsed: $(u.msg)", "syntax"))
    call_user(I, u.main, u.funcs, a, nout)
end

