# Functions of Octave 8.4 that .mod files and their helpers use often and the interpreter lacked (review M14, M27), statement for statement
# from Octave's scripts where rounding matters. Forms that are not handled are refused (Unsupported), never approximated.

_dbl(v, who) = (mclass(v) in ("double", "logical") && !is_nd(v)) ? Matrix{Float64}(farr(v)) : _unsup("$who with a $(mclass(v)) argument")
_vec1(v, who) = (x = _dbl(v, who); minimum(size(x)) <= 1 || _unsup("$who with a matrix argument"); vec(x))
_dim1(x) = size(x, 1) == 1 ? 2 : 1

bi!("xor") do I, a, nout
    _nargs(a, 2, 2, "xor")
    x, y = _dbl(a[1], "xor") .!= 0, _dbl(a[2], "xor") .!= 0
    length(x) == 1 && return ret(Matrix{Bool}(xor.(x[1], y)))
    length(y) == 1 && return ret(Matrix{Bool}(xor.(x, y[1])))
    size(x) == size(y) || merr("xor: X and Y must be of compatible size or scalars")
    ret(Matrix{Bool}(xor.(x, y)))
end

bi!("circshift") do I, a, nout
    _nargs(a, 2, 3, "circshift")
    x = _dbl(a[1], "circshift"); n = _dbl(a[2], "circshift")
    isempty(x) && return a[1]
    if length(a) == 3
        length(n) == 1 || merr("circshift: N must be a vector, no longer than the number of dimensions in X")
        d = Int(scalar(a[3], "circshift: DIM"))
        s = d == 1 ? (n[1], 0) : d == 2 ? (0, n[1]) : merr("circshift: DIM must be a valid dimension")
    elseif length(n) == 1
        s = _dim1(x) == 1 ? (n[1], 0) : (0, n[1])
    else
        length(n) == 2 || merr("circshift: N must be a vector, no longer than the number of dimensions in X")
        s = (n[1], n[2])
    end
    all(isinteger, s) || merr("circshift: N must contain only integers")
    r = circshift(x, Int.(s))
    ret(a[1] isa AbstractMatrix{Bool} ? Matrix{Bool}(r .!= 0) : r)
end

bi!("accumarray") do I, a, nout
    _nargs(a, 2, 5, "accumarray")
    a[1] isa Cell && _unsup("accumarray with a cell array of subscripts")
    S = _dbl(a[1], "accumarray"); v = vec(_dbl(a[2], "accumarray"))
    n, k = size(S)
    k <= 2 || _unsup("accumarray with $k subscript columns")
    all(x -> isinteger(x) && x >= 1, S) || merr("accumarray: dimension mismatch or invalid subscripts")
    length(v) in (1, n) || merr("accumarray: dimension mismatch")
    length(v) == 1 && (v = fill(v[1], n))
    sz = length(a) >= 3 && !_isemptyarr(a[3]) ? Int.(vec(_dbl(a[3], "accumarray"))) : k == 1 ? [Int(maximum(S; init=0.0)), 1] : [Int(maximum(S[:, j]; init=0.0)) for j in 1:2]
    length(sz) == 2 && (k == 2 || sz[2] == 1 || sz[1] == 1) || merr("accumarray: dimensions mismatch")
    length(a) == 5 && _unsup("accumarray with a fill value")
    li = k == 1 ? Int.(S[:, 1]) : Int[Int(S[i, 1]) + (Int(S[i, 2]) - 1) * sz[1] for i in 1:n]
    (all(<=(prod(sz)), li) && (k == 1 || all(i -> S[i, 1] <= sz[1], 1:n))) || merr("accumarray: index out of range")
    out = zeros(sz...)
    f = length(a) >= 4 && !_isemptyarr(a[4]) ? a[4] : nothing
    if f === nothing || (f isa Handle && f.name == "sum")
        for i in 1:n; out[li[i]] += v[i]; end
    else
        for j in sort(unique(li))
            out[j] = scalar(_one(call_handle(I, f, Any[ret(reshape(v[li .== j], :, 1))], 1)), "accumarray: the function's value")
        end
    end
    ret(out)
end

# interp1.m, method "linear" (the default): the piecewise polynomial through the points; NaN (Octave's NA) outside them
bi!("interp1") do I, a, nout
    _nargs(a, 3, 5, "interp1")
    (a[1] isa AbstractString || a[2] isa AbstractString || a[3] isa AbstractString) && _unsup("interp1(Y, XI, ...)")
    x, y, xi = _vec1(a[1], "interp1"), _vec1(a[2], "interp1"), _dbl(a[3], "interp1")
    length(a) >= 4 && !(a[4] isa AbstractString && lowercase(a[4]) in ("linear", "*linear")) && _unsup("interp1 with method $(repr(a[4]))")
    extrap = NaN; ext = false
    if length(a) == 5
        a[5] isa AbstractString ? (a[5] == "extrap" ? (ext = true) : _unsup("interp1 with $(repr(a[5]))")) : (extrap = scalar(a[5], "interp1: EXTRAP"))
    end
    n = length(x)
    n >= 2 || merr("interp1: minimum of 2 points required in each dimension")
    length(y) == n || merr("interp1: dimensions of X and Y must match")
    issorted(x) || (p = sortperm(x); x = x[p]; y = y[p])
    allunique(x) || _unsup("interp1 with jumps (repeated values of X)")
    any(isnan, x) && _unsup("interp1 with NaN in X")
    s = diff(y) ./ diff(x)
    out = map(xi) do t
        isnan(t) && return NaN
        (t < x[1] || t > x[end]) && !ext && return extrap
        k = clamp(searchsortedlast(x, t), 1, n - 1)
        s[k] * (t - x[k]) + y[k]
    end
    ret(Matrix{Float64}(out))
end

bi!("quantile") do I, a, nout
    _nargs(a, 1, 4, "quantile")
    x = _dbl(a[1], "quantile")
    p = length(a) < 2 || _isemptyarr(a[2]) ? [0.0, 0.25, 0.5, 0.75, 1.0] : _vec1(a[2], "quantile")
    d = length(a) < 3 || _isemptyarr(a[3]) ? _dim1(x) : Int(scalar(a[3], "quantile: DIM"))
    length(a) == 4 && scalar(a[4], "quantile: METHOD") != 5 && _unsup("quantile with a method other than 5")
    d in (1, 2) || merr("quantile: DIM must be a positive integer")
    isempty(x) && _unsup("quantile of an empty array")
    any(isnan, x) && _unsup("quantile with NaN")
    ret(d == 1 ? Float64[quantile_r5(view(x, :, j), q) for q in p, j in axes(x, 2)] : Float64[quantile_r5(view(x, i, :), q) for i in axes(x, 1), q in p])
end

bi!("roots") do I, a, nout
    _nargs(a, 1, 1, "roots")
    v = _vec1(a[1], "roots")
    all(isfinite, v) || merr("roots: inputs must not contain Inf or NaN")
    f = findall(!=(0), v)
    isempty(f) && return zeros(0, 0)
    n, m = length(v), last(f)
    v = v[first(f):m]; l = length(v)
    r = Float64[]
    if l > 1
        A = diagm(-1 => ones(l - 2))
        A[1, :] = -v[2:l] ./ v[1]
        e = eigvals(A; sortby=nothing)
        any(z -> imag(z) != 0, e) && _cplx()
        r = Float64.(real.(e))
    end
    ret(reshape(vcat(r, zeros(n - m)), :, 1))
end

bi!("polyval") do I, a, nout
    _nargs(a, 2, 2, "polyval")
    p, x = _vec1(a[1], "polyval"), _dbl(a[2], "polyval")
    isempty(p) && return ret(zeros(size(x)))
    y = fill(p[1], size(x))
    for c in p[2:end]; y .= y .* x .+ c; end
    ret(y)
end

bi!("trapz") do I, a, nout
    _nargs(a, 1, 2, "trapz")
    y = _dbl(a[end], "trapz")
    isempty(y) && _unsup("trapz of an empty array")
    minimum(size(y)) == 1 && (y = reshape(y, :, 1))
    n = size(y, 1)
    if length(a) == 1
        return ret(Float64[0.5 * _ssum(y[1:n-1, j] .+ y[2:n, j]) for i in 1:1, j in axes(y, 2)])
    end
    x = _vec1(a[1], "trapz")
    length(x) == n || merr("trapz: length of X and length of Y along DIM must match")
    ret(Float64[0.5 * _ssum(diff(x) .* (y[1:n-1, j] .+ y[2:n, j])) for i in 1:1, j in axes(y, 2)])
end

bi!("rot90") do I, a, nout
    _nargs(a, 1, 2, "rot90")
    k = length(a) == 2 ? scalar(a[2], "rot90: K") : 1.0
    isinteger(k) || merr("rot90: K must be a single real integer")
    ret(rotl90(_dbl(a[1], "rot90"), Int(mod(k, 4))))
end

bi!("cross") do I, a, nout
    _nargs(a, 2, 2, "cross")
    x, y = _dbl(a[1], "cross"), _dbl(a[2], "cross")
    (length(x) == 3 && length(y) == 3) || _unsup("cross of arguments other than two vectors of 3 elements")
    r = [x[2] * y[3] - x[3] * y[2], x[3] * y[1] - x[1] * y[3], x[1] * y[2] - x[2] * y[1]]
    ret(size(x, 1) == 1 && size(y, 1) == 1 ? reshape(r, 1, 3) : reshape(r, 3, 1))
end

bi!("meshgrid") do I, a, nout
    _nargs(a, 1, 2, "meshgrid")
    x, y = _vec1(a[1], "meshgrid"), _vec1(a[end], "meshgrid")
    Any[ret(repeat(permutedims(x), length(y), 1)), ret(repeat(y, 1, length(x)))][1:max(nout, 1)]
end

# complex values reach MATLAB code as results only (oo_.dr.eigval): the functions that make them real
for (n, g) in ("abs" => abs, "real" => real, "imag" => imag)
    let f0 = BUILTINS[n], g = g
        BUILTINS[n] = (I, a, nout) -> length(a) == 1 && a[1] isa AbstractMatrix{<:Complex} ? ret(Matrix{Float64}(g.(a[1]))) :
                                      length(a) == 1 && n == "imag" && is_num(a[1]) ? ret(zeros(shape_of(a[1]))) : f0(I, a, nout)
    end
end
let f0 = BUILTINS["isreal"]; BUILTINS["isreal"] = (I, a, nout) -> a[1] isa AbstractMatrix{<:Complex} ? false : f0(I, a, nout); end

"The numbers of a text file as `load file.txt` reads them: a matrix (rows of numbers separated by blanks, tabs, commas or semicolons; % and # start a comment)."
function _load_text_matrix(path::AbstractString)
    rows = Vector{Float64}[]
    for l in eachline(path)
        s = strip(first(split(l, r"[%#]"; limit=2)))
        isempty(s) && continue
        t = [tryparse(Float64, w) for w in split(s, r"[\s,;]+"; keepempty=false)]
        any(isnothing, t) && _unsup("load: $(basename(path)) is neither a MAT-file nor a matrix of numbers", "file")
        push!(rows, Float64.(t))
    end
    isempty(rows) && _unsup("load: $(basename(path)) holds no numbers", "file")
    all(r -> length(r) == length(rows[1]), rows) || merr("load: unable to determine file format of '$(basename(path))'")
    permutedims(reduce(hcat, rows))
end
"The variable that `load file.txt` creates."
_load_text_name(path) = (n = replace(splitext(basename(path))[1], r"\W" => "_"); occursin(r"^\d", n) ? "X" * n : n)
_is_mat_file(path) = (h = open(io -> read(io, 8), path); length(h) == 8 && (String(copy(h[1:6])) == "MATLAB" || h == UInt8[0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]))
