# Built-in MATLAB functions for the interpreter (port of pydyn/matlab.py).
# A builtin is f(I, args::Vector{Any}, nout::Int) and returns one value, or a Vector{Any} of values
# (several outputs, or none). LAZY builtins receive their arguments unevaluated:
# f(I, argnodes, scope, nout).

const BUILTINS = Dict{String,Function}()
const LAZY = Dict{String,Function}()
"Julia implementations of package functions (`pac.update.expectation`, ...): dotted name => f(I, args, nargout) (src/pac.jl)."
const PKG_FUNCS = Dict{String,Function}()

bi!(f, names...) = (for n in names; BUILTINS[n] = f; end; f)
lazy!(f, names...) = (for n in names; LAZY[n] = f; end; f)

"""Argument count check. Too few arguments is a MATLAB error; more than JDyn implements may be a valid
MATLAB call (round(x, n), sum(x, 'omitnan'), ...), so it is refused, not raised as a MATLAB error that a
try/catch would catch."""
function _nargs(a, lo, hi=lo, name="function")
    length(a) < lo && merr("$name: not enough input arguments ($(length(a)))")
    length(a) > hi && throw(Unsupported("$name with $(length(a)) arguments", "feature"))
    true
end

_isemptyarr(x) = x isa AbstractMatrix && isempty(x)

# ---------------------------------------------------------------------- element-wise functions
"Apply a real function element-wise; a DomainError (MATLAB would return a complex number) is refused."
function _apply_elem(fn, x)
    try
        if x isa Real
            return ret(fn(Float64(x)))
        end
        return ret(fn.(farr(x)))
    catch e
        e isa DomainError && _cplx()
        rethrow()
    end
end
function _elem!(name, fn)
    BUILTINS[name] = (I, a, nout) -> begin
        _nargs(a, 1, 1, name)
        _apply_elem(fn, a[1])
    end
end

function _mround(x::Float64)
    t = trunc(x)
    t + sign(x) * (abs(x - t) >= 0.5)
end
# Octave 8.4's gamma (lo-specfun.cc xgamma: +-Inf at +-0, Inf at the negative integers and at +-Inf, else std::tgamma) and gammaln (std::lgamma)
_mgamma(x::Float64) = _ogamma(x)
_mgammaln(x::Float64) = x < 0 ? _cplx() : (x == 0 ? Inf : _glgamma(x))
_msign(x::Float64) = isnan(x) ? NaN : Float64(sign(x))
"Julia's sin/cos/tan throw a DomainError at ±Inf; MATLAB returns NaN (a real result, not a complex one)."
_periodic(f) = x -> isinf(x) ? NaN : f(x)
# Octave's sin/cos/tan are glibc's; Julia's differ in the last bit for some arguments (traced in fsolve with Updating on, r6)
# _gsin, _gcos, _gtan and the other elementary functions: src/glibc_math.jl

# exp, log, log2, log10 are glibc's, as Octave's (src/octave_arith.jl); Julia's differ in the last bit for some arguments
for (n, f) in Dict("exp" => (x -> _mexp(x)), "log" => (x -> _mlog(x)), "log2" => (x -> _mlog2(x)), "log10" => (x -> _mlog10(x)), "sqrt" => sqrt, "abs" => abs,
                   "sign" => _msign, "floor" => floor, "ceil" => ceil, "fix" => trunc, "round" => _mround,
                   "sin" => _periodic(_msin), "cos" => _periodic(_mcos), "tan" => _periodic(_mtan), "asin" => _masin, "acos" => _macos, "atan" => _matan,
                   "sinh" => _msinh, "cosh" => _mcosh, "tanh" => _mtanh, "asinh" => _masinh, "acosh" => _macosh,
                   "atanh" => _matanh, "gamma" => _mgamma, "gammaln" => _mgammaln,
                   "erf" => _merf, "erfc" => _merfc,
                   "log1p" => _mlog1p, "expm1" => _mexpm1,
                   "real" => identity, "conj" => identity, "uplus" => identity,
                   "factorial" => (x -> round(_mgamma(x + 1))))
    _elem!(n, f)
end
for (n, f) in Dict("isnan" => isnan, "isinf" => isinf, "isfinite" => isfinite)
    BUILTINS[n] = (I, a, nout) -> (_nargs(a, 1, 1, n); x = a[1]; x isa Real ? f(Float64(x)) : ret(f.(farr(x))))
end
for (n, f) in Dict("plus" => plus, "minus" => minus, "times" => times, "rdivide" => rdivide, "ldivide" => ldivide,
                   "power" => power, "mtimes" => mtimes, "mrdivide" => mrdivide, "mldivide" => mldivide, "mpower" => mpower,
                   "lt" => mlt, "gt" => mgt, "le" => mle, "ge" => mge, "eq" => meq, "ne" => mne, "and" => el_and, "or" => el_or,
                   "atan2" => ((a, b) -> _ew(_gatan2, a, b)), "hypot" => ((a, b) -> _ew(_ghypot, a, b)))
    BUILTINS[n] = (I, a, nout) -> (_nargs(a, 2, 2, n); f(a[1], a[2]))
end

BUILTINS["double"] = function (I, a, nout)
    x = a[1]
    if x isa AbstractString
        isempty(x) && return zeros(0, 0)
        return length(x) == 1 ? Float64(Int(x[1])) : reshape(_chars(x), 1, :)
    end
    ret(farr(x))
end
BUILTINS["class"] = (I, a, nout) -> mclass(a[1])
BUILTINS["uminus"] = (I, a, nout) -> uminus(a[1])
BUILTINS["not"] = (I, a, nout) -> lnot(a[1])
BUILTINS["transpose"] = BUILTINS["ctranspose"] = (I, a, nout) -> mtranspose(a[1])
BUILTINS["colon"] = (I, a, nout) -> colon(a...)
BUILTINS["horzcat"] = (I, a, nout) -> mhcat(a)
BUILTINS["vertcat"] = (I, a, nout) -> mvcat(a)
BUILTINS["pi"] = (I, a, nout) -> _const(Float64(pi), a)
BUILTINS["eps"] = (I, a, nout) -> (length(a) != 1 || !is_num(a[1])) ? _const(eps(Float64), a) : ret(map(v -> isfinite(v) ? eps(abs(v)) : NaN, farr(a[1])))
BUILTINS["Inf"] = BUILTINS["inf"] = (I, a, nout) -> _const(Inf, a)
BUILTINS["NaN"] = BUILTINS["nan"] = (I, a, nout) -> _const(NaN, a)
BUILTINS["true"] = (I, a, nout) -> isempty(a) ? true : ret(arr(_const(1.0, a)) .!= 0)
BUILTINS["false"] = (I, a, nout) -> isempty(a) ? false : ret(arr(_const(0.0, a)) .!= 0)
BUILTINS["zeros"] = (I, a, nout) -> _const(0.0, a)
BUILTINS["ones"] = (I, a, nout) -> _const(1.0, a)
BUILTINS["realmax"] = (I, a, nout) -> floatmax(Float64)
BUILTINS["realmin"] = (I, a, nout) -> floatmin(Float64)

function _dims(a, name="size")
    a = [x for x in a if !(x isa AbstractString) || _unsup("$name: class or 'like' arguments")]
    isempty(a) && return (1, 1)
    if length(a) == 1
        d = arr(a[1])
        isempty(d) && return (0, 0)                          # zeros([])
        if length(d) == 1
            n = max(0, as_index_int(d[1], "dimension"))
            return (n, n)
        end
        d = [max(0, as_index_int(x, "dimension")) for x in vec(d)]
    else
        d = [max(0, as_index_int(x, "dimension")) for x in a]
    end
    (length(d) > 2 && any(!=(1), d[3:end])) && _unsup("arrays with more than two dimensions")
    d[1] * d[2] > MAX_ELEMENTS && _unsup("array with more than $MAX_ELEMENTS elements")
    (d[1], d[2])
end
_const(value, a) = isempty(a) ? Float64(value) : ret(fill(Float64(value), _dims(a)))

bi!("eye") do I, a, nout
    r, c = _dims(a)
    ret(Matrix{Float64}(LinearAlgebra.I, r, c))
end
# set_dynare_seed(n | 'default' | 'clock' | 'reset' | algo, n): seeds the model's own stream (src/seeds.jl)
bi!("set_dynare_seed") do I, a, nout
    nout > 0 && merr("set_dynare_seed: too many output arguments")
    _matlab_set_dynare_seed(I, a)
    Any[]
end
bi!("i", "j", "complex", "imag", "angle") do I, a, nout
    _unsup("complex numbers")
end

"mod(x, y) / rem(x, y) with MATLAB's treatment of round-off (mod(1, 0.1) is 0)."
function _mmod1(x::Float64, y::Float64, isrem::Bool)
    isinf(y) && _unsup("mod/rem with an infinite divisor (MATLAB and Octave disagree)")
    (isnan(x) || isnan(y) || isinf(x)) && return NaN
    ys = y == 0 ? 1.0 : y
    q = x / ys
    n = isrem ? trunc(q) : floor(q)
    r = x - ys * n
    nq = round(q)
    near = (round(ys) != ys) && abs((q - nq) / (nq == 0 ? 1.0 : nq)) < eps(Float64) && nq != 0
    near && (r = 0.0)
    if isrem
        r = x != ys ? copysign(abs(r), x) : 0.0 * x
        y == 0 && (r = NaN)
    else
        r = x != ys ? (r == 0 ? 0.0 : copysign(abs(r), ys)) : 0.0
        y == 0 && (r = x)
    end
    r
end
matlab_mod(x, y; isrem=false) = _ew((p, q) -> _mmod1(p, q, isrem), x, y)

bi!("mod") do I, a, nout
    _nargs(a, 2, 2, "mod")
    _bcast(arr(a[1]), arr(a[2]))
    matlab_mod(a[1], a[2])
end
bi!("rem") do I, a, nout
    _nargs(a, 2, 2, "rem")
    _bcast(arr(a[1]), arr(a[2]))
    matlab_mod(a[1], a[2]; isrem=true)
end
BUILTINS["lgamma"] = BUILTINS["gammaln"]
BUILTINS["ln"] = BUILTINS["log"]
BUILTINS["cbrt"] = (I, a, nout) -> _apply_elem(_mcbrt, a[1])
BUILTINS["beta"] = (I, a, nout) -> _ew((p, q) -> SpecialFunctions.beta(p, q), a[1], a[2])
BUILTINS["betaln"] = (I, a, nout) -> _ew((p, q) -> SpecialFunctions.logbeta(p, q), a[1], a[2])

bi!("run") do I, a, nout
    name = length(a) == 1 ? _str(a[1], "run") : ""
    name = endswith(name, ".m") ? name[1:end-2] : name
    u = (occursin(r"^[A-Za-z]\w*$", name) && haskey(dir_files(I), name)) ? unit(I, name) : nothing
    if u === nothing || u isa ParseError || !is_script(u)
        throw(Unsupported("run: $(isempty(a) ? "" : repr(a[1])) is not a script next to the model file", "eval"))
    end
    run_script(I, u, I.scope_stack[end])
    Any[]
end

# Octave 8.4's nthroot.m, statement for statement (cbrt for 3 and -3, the power formula, and its "correction" step
# y = ((n-1)*y + x ./ y.^(n-1)) / n with non-finite results replaced by x)
function _nthroot(x, n::Float64)
    if n == 3
        return _apply_elem(_mcbrt, x)
    elseif n == -3
        return rdivide(1.0, _apply_elem(_mcbrt, x))
    elseif n < 0
        return rdivide(1.0, _nthroot(x, -n))
    end
    integer_n = n == trunc(n)
    if integer_n && mod(n, 2) == 1
        y = times(power(_apply_elem(abs, x), 1 / n), _apply_elem(_msign, x))
    elseif any(<(0), farr(x))
        merr("nthroot: N must be an odd integer if X contains negative values")
    else
        y = power(x, 1 / n)
    end
    if integer_n && n > 0 && isfinite(n)
        yv = farr(y)
        if length(yv) == 1 && yv[1] == 0
            # no correction (it would divide by zero, bug #43492)
        else
            y = rdivide(plus(times(n - 1, y), rdivide(x, power(y, n - 1))), n)
            y = _ew((yy, xx) -> isfinite(yy) ? yy : xx, y, x)
        end
    end
    y
end
bi!("nthroot") do I, a, nout
    _nargs(a, 2, 2, "nthroot")
    (length(farr(a[2])) == 1 && scalar(a[2]) != 0) || merr("nthroot: N must be a real nonzero scalar")
    _nthroot(a[1], Float64(scalar(a[2])))
end

"Dimension to reduce along (1 or 2): argument k if given, else the first non-singleton one; nothing if > 2."
function _dim_arg(x, a, k)
    if length(a) >= k
        d = as_index_int(a[k], "dimension")
        if !(d in (1, 2))
            d > 2 && return nothing
            merr("dimension must be a positive integer")
        end
        return d
    end
    size(x, 1) == 1 ? 2 : 1
end
function _median(v)
    any(isnan, v) && return NaN
    isempty(v) && return NaN
    s = sort(v)
    n = length(s)
    isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2
end
function _reducer!(name, fn, empty)
    BUILTINS[name] = function (I, a, nout)
        _nargs(a, 1, 2, name)
        x = farr(a[1])
        (isempty(x) && size(x) == (0, 0)) && return Float64(empty)
        ax = _dim_arg(x, a, 2)
        ax === nothing && return ret(x)
        ret(fn(x, ax))
    end
end
_reducer!("sum", (x, d) -> sum(x; dims=d), 0.0)
_reducer!("prod", (x, d) -> prod(x; dims=d), 1.0)
_reducer!("mean", (x, d) -> size(x, d) == 0 ? fill(NaN, d == 1 ? (1, size(x, 2)) : (size(x, 1), 1)) : sum(x; dims=d) ./ size(x, d), NaN)
_reducer!("median", (x, d) -> d == 1 ? reshape([_median(x[:, j]) for j in 1:size(x, 2)], 1, :) : reshape([_median(x[i, :]) for i in 1:size(x, 1)], :, 1), NaN)

function _var(I, a, nout)
    x = farr(a[1])
    w = 0.0
    if length(a) > 1 && !_isemptyarr(a[2])
        w = scalar(a[2])
        w in (0.0, 1.0) || _unsup("weighted variance")
    end
    ax = _dim_arg(x, a, 3)
    isempty(x) && return NaN
    ax === nothing && return ret(zeros(size(x)))
    n = size(x, ax)
    ddof = (w == 1 || n == 1) ? 0 : 1
    m = sum(x; dims=ax) ./ n
    ret(sum(abs2.(x .- m); dims=ax) ./ (n - ddof))
end
BUILTINS["var"] = _var
BUILTINS["std"] = (I, a, nout) -> ret(sqrt.(farr(_var(I, a, nout))))
for (nm, fn) in (("cumsum", cumsum), ("cumprod", cumprod))
    BUILTINS[nm] = function (I, a, nout)
        _nargs(a, 1, 2, nm)
        x = farr(a[1])
        isempty(x) && return ret(x)
        ax = _dim_arg(x, a, 2)
        ax === nothing && return ret(x)
        ret(fn(x; dims=ax))
    end
end

# diff(x), diff(x, n), diff(x, n, dim): differences along the first non-singleton dimension (data files of estimation)
BUILTINS["diff"] = function (I, a, nout)
    _nargs(a, 1, 3, "diff")
    x = farr(a[1])
    n = length(a) >= 2 && !_isemptyarr(a[2]) ? Int(scalar(a[2])) : 1
    n >= 0 || merr("diff: order must be a non-negative integer")
    dim = length(a) == 3 ? Int(scalar(a[3])) : (size(x, 1) != 1 ? 1 : 2)
    dim in (1, 2) || merr("diff: dimension must be 1 or 2")
    for _ in 1:n
        size(x, dim) <= 1 && return zeros(dim == 1 ? 0 : size(x, 1), dim == 1 ? size(x, 2) : 0)
        x = dim == 1 ? x[2:end, :] .- x[1:end-1, :] : x[:, 2:end] .- x[:, 1:end-1]
    end
    ret(x)
end

"max or min along dimension `ax` with the positions; NaN is skipped (position 1 when all are NaN)."
function _extrema_along(x, ax, better::F) where {F}              # on its own, so that Julia compiles the loop for the array's type
    n, m = ax == 1 ? size(x) : reverse(size(x))
    vals, idx = fill(NaN, m), ones(m)
    for j in 1:m
        best, bi = NaN, 0
        @inbounds for k in 1:n
            v = Float64(ax == 1 ? x[k, j] : x[j, k])
            isnan(v) && continue
            if bi == 0 || better(v, best)
                best, bi = v, k
            end
        end
        vals[j] = best; bi == 0 || (idx[j] = bi)
    end
    vals, idx
end
function _minmax!(name, better)
    BUILTINS[name] = function (I, a, nout)
        _nargs(a, 1, 3, name)
        if length(a) >= 2 && !_isemptyarr(a[2])
            length(a) == 3 && merr("$name: with a dimension argument the second argument must be []")
            nout > 1 && merr("$name: two outputs are not available with two inputs")
            return _ew((p, q) -> isnan(p) ? q : isnan(q) ? p : (better(q, p) ? q : p), a[1], a[2])
        end
        x = farr(a[1])
        isempty(x) && return nout > 1 ? Any[zeros(0, 0), zeros(0, 0)][1:max(nout, 1)] : zeros(0, 0)
        ax = _dim_arg(x, a, 3)
        if ax === nothing
            return nout > 1 ? Any[ret(x), ret(ones(size(x)))] : ret(x)
        end
        vals, idx = _extrema_along(x, ax, better)
        shp = ax == 1 ? (1, length(vals)) : (length(vals), 1)
        nout <= 1 && return ret(reshape(vals, shp))
        Any[ret(reshape(vals, shp)), ret(reshape(idx, shp))]
    end
end
_minmax!("max", >)
_minmax!("min", <)

function _anyall!(name, fn)
    BUILTINS[name] = function (I, a, nout)
        _nargs(a, 1, 2, name)
        # any and all look at the non-zero entries; a NaN counts as neither (any(NaN) is false, all(NaN) true)
        x0 = arr(a[1])
        if name == "all" && eltype(x0) != Bool && any(isnan, x0)
            ax0 = _dim_arg(x0, a, 2)
            (ax0 !== nothing && ax0 == 2 && size(x0, 1) > 1) && _unsup("all(X, DIM) of an array containing NaN (MATLAB and Octave differ)")
        end
        x = eltype(x0) == Bool ? x0 : (name == "any" ? ((x0 .!= 0) .& .!isnan.(x0)) : ((x0 .!= 0) .| isnan.(x0)))
        (isempty(x) && size(x) == (0, 0)) && return name == "all"
        ax = _dim_arg(x, a, 2)
        ax === nothing && return ret(x)
        ret(Matrix{Bool}(fn(x; dims=ax)))
    end
end
_anyall!("any", any)
_anyall!("all", all)

bi!("find") do I, a, nout
    _nargs(a, 1, 3, "find")
    x = a[1] isa AbstractString ? reshape(_chars(a[1]), 1, :) : arr(a[1])
    lin = findall(!=(0), vec(x))
    if length(a) >= 2
        n = as_index_int(a[2])
        n < 1 && merr("find: number of results must be a non-negative integer")
        dir = length(a) == 3 ? lowercase(_str(a[3], "find")) : "first"
        dir in ("first", "last") || merr("find: DIRECTION must be \"first\" or \"last\"")
        lin = dir == "first" ? lin[1:min(end, n)] : lin[max(end - n + 1, 1):end]
    end
    k = length(lin)
    shape = k == 0 && size(x) in ((1, 1), (0, 0)) ? (0, 0) : size(x, 1) == 1 && size(x, 2) != 1 ? (1, k) : (k, 1)
    out(v) = ret(reshape(v, shape))
    nout <= 1 && return out(Float64.(lin))
    nout <= 3 || merr("find: too many outputs")
    r = Float64[(i - 1) % size(x, 1) + 1 for i in lin]
    c = Float64[(i - 1) ÷ size(x, 1) + 1 for i in lin]
    Any[out(r), out(c), out(x[lin])][1:nout]
end

"Apply `f` to every string of a cell array (and of the cell arrays in it)."
_mapstr(f, x, who) = x isa Cell ? Cell(Any[_mapstr(f, y, who) for y in x.items], x.shape) :
                     x isa AbstractString ? f(x) : x isa CharMat ? _unsup("$who of a char matrix in a cell") : merr("$who: S argument must be a string or cellstring")
"`A(:, end:-1:1)` / `A(end:-1:1, :)` of a number, logical, cell or struct array."
function _flip(v, dim)
    v isa AbstractString && return dim == 2 ? reverse(v) : v
    if v isa Cell || v isa SArray
        shp = v.shape
        p = reverse(reshape(collect(1:shp[1]*shp[2]), shp); dims=dim)
        return v isa Cell ? Cell(Any[v.items[i] for i in vec(p)], shp) : _sa_take(v.names, v.items, Float64.(p))
    end
    v isa MStruct && return v
    ret(reverse(arr(v); dims=dim))
end
bi!("fliplr") do I, a, nout
    _flip(a[1], 2)
end
bi!("flipud") do I, a, nout
    _flip(a[1], 1)
end
bi!("size") do I, a, nout
    _nargs(a, 1, 2, "size")
    shp = shape_of(a[1])
    if length(a) == 2
        d = as_index_int(a[2], "dimension")
        d < 1 && merr("size: dimension must be positive")
        return d <= 2 ? Float64(shp[d]) : 1.0
    end
    nout <= 1 && return [Float64(shp[1]) Float64(shp[2])]
    Any[Float64(shp[1]), Float64(shp[2]), fill(1.0, nout - 2)...]
end
BUILTINS["length"] = (I, a, nout) -> (s = shape_of(a[1]); 0 in s ? 0.0 : Float64(maximum(s)))
BUILTINS["numel"] = (I, a, nout) -> (s = shape_of(a[1]); Float64(s[1] * s[2]))
BUILTINS["ndims"] = (I, a, nout) -> 2.0
BUILTINS["rows"] = (I, a, nout) -> Float64(shape_of(a[1])[1])
BUILTINS["columns"] = (I, a, nout) -> Float64(shape_of(a[1])[2])
BUILTINS["isempty"] = (I, a, nout) -> 0 in shape_of(a[1])
BUILTINS["isscalar"] = (I, a, nout) -> shape_of(a[1]) == (1, 1)
BUILTINS["isvector"] = (I, a, nout) -> !is_nd(a[1]) && 1 in shape_of(a[1])            # 1xN or Nx1, N = 0 too
BUILTINS["isrow"] = (I, a, nout) -> shape_of(a[1])[1] == 1
BUILTINS["iscolumn"] = (I, a, nout) -> shape_of(a[1])[2] == 1
BUILTINS["ismatrix"] = (I, a, nout) -> true
BUILTINS["issquare"] = (I, a, nout) -> (s = shape_of(a[1]); s[1] == s[2])
BUILTINS["isnumeric"] = BUILTINS["isfloat"] = (I, a, nout) -> mclass(a[1]) == "double"
BUILTINS["isreal"] = (I, a, nout) -> mclass(a[1]) in ("double", "logical", "char")
BUILTINS["ischar"] = (I, a, nout) -> a[1] isa AbstractString
BUILTINS["isstring"] = (I, a, nout) -> false
BUILTINS["iscell"] = (I, a, nout) -> a[1] isa Cell
BUILTINS["iscellstr"] = (I, a, nout) -> a[1] isa Cell && all(x -> x isa AbstractString, a[1].items)
BUILTINS["isstruct"] = (I, a, nout) -> mclass(a[1]) == "struct"
BUILTINS["islogical"] = (I, a, nout) -> mclass(a[1]) == "logical"
BUILTINS["is_function_handle"] = (I, a, nout) -> a[1] isa Handle
BUILTINS["squeeze"] = BUILTINS["full"] = (I, a, nout) -> a[1]
BUILTINS["vec"] = (I, a, nout) -> mindex(a[1], Any[COLON])
BUILTINS["nnz"] = (I, a, nout) -> Float64(count(!=(0), arr(a[1])))

bi!("isa") do I, a, nout
    _nargs(a, 2, 2, "isa")
    c = mclass(a[1])
    a[2] == c || (a[2] in ("float", "numeric") && c == "double")
end
bi!("logical") do I, a, nout
    ret(_logical(a[1]))
end
bi!("isequal") do I, a, nout
    length(a) < 2 && merr("isequal: at least two arguments")
    function same(x, y)
        (x isa Tainted || y isa Tainted) && arr(x isa Tainted ? x : y)
        if x isa AbstractString || y isa AbstractString
            (x isa AbstractString && y isa AbstractString) && return x == y
            return (x isa Cell || _is_struct(x) || y isa Cell || _is_struct(y)) ? false : _unsup("isequal of char and numeric")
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
        (is_num(x) && is_num(y)) || _unsup("isequal on this kind of value")
        p, q = arr(x), arr(y)
        size(p) == size(q) && all(p .== q)
    end
    all(same(a[1], y) for y in a[2:end])
end
function _linspace(a)
    _nargs(a, 2, 3, "linspace")
    n = length(a) == 3 ? as_index_int(a[3]) : 100
    lo, hi = scalar(a[1]), scalar(a[2])
    if n < 2
        return n == 1 ? hi : zeros(1, 0)
    end
    reshape(_olinspace(lo, hi, n), 1, n)
end
"Octave's linspace: built from both ends towards the middle, whose element is the mean for an odd number."
function _olinspace(lo::Float64, hi::Float64, n::Int)
    out = Vector{Float64}(undef, n)
    out[1], out[n] = lo, hi
    d = (hi - lo) / (n - 1)
    for i in 1:(n+1)÷2-1
        out[i+1] = lo + i * d; out[n-i] = hi - i * d
    end
    isodd(n) && (out[(n+1)÷2] = lo == -hi ? 0.0 : (lo + hi) / 2)
    out
end
BUILTINS["linspace"] = (I, a, nout) -> _linspace(a)
bi!("logspace") do I, a, nout
    n = length(a) == 3 ? as_index_int(a[3]) : 50
    ret(10.0 .^ farr(_linspace(Any[a[1], a[2], Float64(n)])))
end
bi!("repmat") do I, a, nout
    _nargs(a, 2, 3, "repmat")
    r, c = _dims(a[2:end])
    if a[1] isa AbstractString
        r > 1 && _unsup("char matrices")
        return repeat(a[1], c)
    end
    a[1] isa Cell && _unsup("repmat of a cell array")
    length(arr(a[1])) * r * c > MAX_ELEMENTS && _unsup("array with more than $MAX_ELEMENTS elements")
    ret(repeat(arr(a[1]), r, c))
end
bi!("reshape") do I, a, nout
    x = arr(a[1])
    dims = collect(Any, a[2:end])
    length(dims) == 1 && (dims = Any[Float64(v) for v in vec(arr(dims[1]))])
    if length(dims) > 2 && any(d -> _isemptyarr(d) || scalar(d) != 1, dims[3:end])
        _unsup("arrays with more than two dimensions")
    end
    dims = dims[1:min(2, end)]
    length(dims) != 2 && merr("reshape: bad size")
    d = Any[_isemptyarr(v) ? nothing : as_index_int(v) for v in dims]
    count(isnothing, d) > 1 && merr("reshape: only one dimension can be []")
    if any(isnothing, d)
        k = findfirst(isnothing, d)
        known = d[3-k]
        (known == 0 || length(x) % known != 0) && merr("reshape: the number of elements must not change")
        d[k] = length(x) ÷ known
    end
    d[1] * d[2] != length(x) && merr("reshape: the number of elements must not change")
    ret(reshape(x, d[1], d[2]))
end
function _diagm(v::AbstractVector, k::Int)
    n = length(v) + abs(k)
    M = zeros(n, n)
    for (i, x) in enumerate(v)
        k >= 0 ? (M[i, i+k] = x) : (M[i-k, i] = x)
    end
    M
end
bi!("diag") do I, a, nout
    _nargs(a, 1, 2, "diag")
    x = farr(a[1])
    k = length(a) == 2 ? as_index_int(a[2]) : 0
    minimum(size(x)) == 1 && return ret(_diagm(vec(x), k))
    ret(reshape(collect(LinearAlgebra.diag(x, k)), :, 1))
end
BUILTINS["triu"] = (I, a, nout) -> ret(LinearAlgebra.triu(farr(a[1]), length(a) > 1 ? as_index_int(a[2]) : 0))
BUILTINS["tril"] = (I, a, nout) -> ret(LinearAlgebra.tril(farr(a[1]), length(a) > 1 ? as_index_int(a[2]) : 0))
BUILTINS["trace"] = (I, a, nout) -> Float64(LinearAlgebra.tr(farr(a[1])))
BUILTINS["kron"] = (I, a, nout) -> ret(kron(farr(a[1]), farr(a[2])))

function _square(x, name)
    size(x, 1) != size(x, 2) && merr("$name: argument must be a square matrix")
    all(isfinite, x) || _unsup("$name of a matrix with NaN or Inf")
    x
end
bi!("inv") do I, a, nout
    x = _square(farr(a[1]), "inv")
    LinearAlgebra.cond(x) > 1e15 && _unsup("inverse of a singular or badly conditioned matrix")
    ret(inv(x))
end
BUILTINS["det"] = (I, a, nout) -> isempty(arr(a[1])) ? 1.0 : Float64(LinearAlgebra.det(_square(farr(a[1]), "det")))
bi!("norm") do I, a, nout
    _nargs(a, 1, 2, "norm")
    x = farr(a[1])
    p = length(a) == 2 ? a[2] : 2.0
    isempty(x) && return 0.0
    if p isa AbstractString
        p == "fro" && return _onorm(vec(x))          # liboctave's accumulator over all elements (src/octave_arith.jl)
        lowercase(p) == "inf" ? (p = Inf) : merr("norm: unknown norm type")
    end
    p = scalar(p)
    minimum(size(x)) == 1 && return p == 2.0 ? _onorm(vec(x)) : LinearAlgebra.norm(vec(x), p)
    p in (1.0, 2.0, Inf) && return LinearAlgebra.opnorm(x, p)
    _unsup("norm: this matrix norm")
end
bi!("chol") do I, a, nout
    lower = false
    if length(a) == 2 && a[2] isa AbstractString && lowercase(a[2]) in ("lower", "upper")
        lower = lowercase(a[2]) == "lower"
    elseif length(a) != 1
        _unsup("chol with options other than 'lower' or 'upper'")
    end
    nout > 1 && _unsup("chol with several outputs")
    x = _square(farr(a[1]), "chol")
    xs = isapprox(x, permutedims(x); rtol=1e-5, atol=1e-8) ? (x + permutedims(x)) / 2 : x
    C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(xs); check=false)
    LinearAlgebra.issuccess(C) || merr("chol: matrix must be positive definite")
    ret(lower ? Matrix(C.L) : Matrix(C.U))
end
bi!("dot") do I, a, nout
    x, y = farr(a[1]), farr(a[2])
    (minimum(size(x)) != 1 || minimum(size(y)) != 1 || length(x) != length(y)) && _unsup("dot of matrices")
    LinearAlgebra.dot(vec(x), vec(y))
end
bi!("cat") do I, a, nout
    d = as_index_int(a[1])
    d == 1 && return mvcat(a[2:end])
    d == 2 && return mhcat(a[2:end])
    _unsup("arrays with more than two dimensions")
end
bi!("nchoosek") do I, a, nout
    n, k = scalar(a[1]), scalar(a[2])
    Float64(round(SpecialFunctions.gamma(n + 1) / (SpecialFunctions.gamma(k + 1) * SpecialFunctions.gamma(n - k + 1))))
end
bi!("normcdf") do I, a, nout
    _nargs(a, 1, 3, "normcdf")
    mu = length(a) > 1 ? a[2] : 0.0
    sg = length(a) > 2 ? a[3] : 1.0
    z = rdivide(minus(a[1], mu), sg)
    _apply_elem(v -> 0.5 * SpecialFunctions.erfc(-v / sqrt(2)), z)
end
bi!("logncdf") do I, a, nout                              # the statistics package's logncdf(x, mu, sigma): 0 at x <= 0, NaN where sigma <= 0
    _nargs(a, 1, 3, "logncdf")
    mu = length(a) > 1 ? a[2] : 0.0
    sg = length(a) > 2 ? a[3] : 1.0
    x, m, s = farr(a[1]), farr(mu), farr(sg)
    f(xi, mi, si) = !(si > 0) || isnan(xi) || isnan(mi) ? NaN : xi <= 0 ? 0.0 : xi == Inf ? 1.0 : 0.5 * SpecialFunctions.erfc(-(log(xi) - mi) / si / sqrt(2))
    ret(length(m) == 1 && length(s) == 1 ? f.(x, m[1], s[1]) : f.(x, m, s))
end
bi!("normpdf") do I, a, nout
    _nargs(a, 1, 3, "normpdf")
    mu = length(a) > 1 ? a[2] : 0.0
    sg = length(a) > 2 ? a[3] : 1.0
    # the statistics package 1.6.3's normpdf.m (what Dynare uses under Octave): stdnormal_pdf((x - mu) / sigma) / sigma with
    # stdnormal_pdf(x) = (2*pi)^(-1/2) * exp(-x.^2/2) (glibc pow and exp); NaN where mu is infinite or sigma not in (0, Inf)
    x, m, s = farr(a[1]), farr(mu), farr(sg)
    f(xi, mi, si) = (isinf(mi) || !(si > 0) || !(si < Inf)) ? NaN : _std_normpdf(Float64((xi - mi) / si)) / si
    ret(length(m) == 1 && length(s) == 1 ? f.(x, m[1], s[1]) : f.(x, m, s))
end
bi!("norminv") do I, a, nout
    _nargs(a, 1, 3, "norminv")
    # the statistics package 1.6.3's norminv.m (what Dynare uses under Octave): mu + sigma * (-sqrt(2) * erfcinv(2 * p)) with liboctave's
    # erfcinv (Acklam's approximation and one Halley step: _o_norminv); NaN unless mu is finite and 0 < sigma < Inf
    mu = length(a) > 1 ? a[2] : 0.0
    sg = length(a) > 2 ? a[3] : 1.0
    p, m, s = farr(a[1]), farr(mu), farr(sg)
    lens = filter(!=(1), [length(p), length(m), length(s)])
    (isempty(lens) || all(==(lens[1]), lens)) || merr("norminv: P, MU, and SIGMA must be of common size or scalars.")
    shape = length(p) != 1 ? p : (length(m) != 1 ? m : s)
    at(v, i) = length(v) == 1 ? v[1] : v[i]
    out = similar(shape, Float64)
    for i in eachindex(out)
        out[i] = _o_norminv(Float64(at(p, i)), Float64(at(m, i)), Float64(at(s, i)))
    end
    length(out) == 1 ? out[1] : ret(out)
end
bi!("sub2ind") do I, a, nout
    _nargs(a, 3, 3, "sub2ind")
    r, c = _dims(Any[a[1]])
    i, j = farr(a[2]), farr(a[3])
    (any(<(1), i) || any(>(r), i) || any(<(1), j) || any(>(c), j)) && merr("sub2ind: index out of range")
    ret((j .- 1) .* r .+ i)
end

# ---------------------------------------------------------------------- strings, cells, structs
function _str(v, name)
    if !(v isa AbstractString)
        _isemptyarr(v) && return ""
        v isa Tainted && throw(Unsupported("unknown value", "tainted"))
        # many MATLAB text functions also take cell arrays (or string objects): refused, not a MATLAB error
        (v isa Cell || v isa MStruct || v isa HostStruct) && throw(Unsupported("$name with a $(mclass(v)) argument", "feature"))
        _unsup("$name with a $(mclass(v)) argument")
    end
    String(v)
end
function _strcmp(fn)
    function f(I, a, nout)
        x, y = a[1], a[2]
        n = length(a) > 2 ? as_index_int(a[3]) : 0
        one(p, q) = p isa AbstractString && q isa AbstractString && fn(p, q, n)
        (x isa Tainted || y isa Tainted) && throw(Unsupported("unknown value", "tainted"))
        if x isa Cell && y isa Cell
            x.shape != y.shape && merr("strcmp: cell arrays must have the same size")
            return ret(reshape(Bool[one(p, q) for (p, q) in zip(x.items, y.items)], x.shape))
        end
        x isa Cell && return ret(reshape(Bool[one(p, y) for p in x.items], x.shape))
        y isa Cell && return ret(reshape(Bool[one(x, q) for q in y.items], y.shape))
        one(x, y)
    end
end
BUILTINS["strcmp"] = _strcmp((p, q, n) -> p == q)
BUILTINS["strcmpi"] = _strcmp((p, q, n) -> lowercase(p) == lowercase(q))
BUILTINS["strncmp"] = _strcmp((p, q, n) -> length(p) >= n && length(q) >= n && p[1:n] == q[1:n])
BUILTINS["strncmpi"] = _strcmp((p, q, n) -> length(p) >= n && length(q) >= n && lowercase(p[1:n]) == lowercase(q[1:n]))
_cellmap(f, x, name) = x isa Cell ? Cell(Any[f(_str(v, name)) for v in x.items], x.shape) : f(_str(x, name))
BUILTINS["upper"] = BUILTINS["toupper"] = (I, a, nout) -> (_nargs(a, 1, 1, "upper"); _cellmap(uppercase, a[1], "upper"))
BUILTINS["lower"] = BUILTINS["tolower"] = (I, a, nout) -> (_nargs(a, 1, 1, "lower"); _cellmap(lowercase, a[1], "lower"))
const _WS0 = (' ', '\t', '\n', '\v', '\f', '\r', '\0')
BUILTINS["strtrim"] = (I, a, nout) -> _mapstr(x -> String(strip(c -> c in _WS0, x)), a[1], "strtrim")
BUILTINS["deblank"] = (I, a, nout) -> _mapstr(x -> String(rstrip(c -> c in _WS0, x)), a[1], "deblank")
"MATLAB's strrep: every occurrence is replaced, overlapping ones included (strrep('aaa', 'aa', 'b') is 'bb')."
function _strrep(s::String, p::String, r::String)
    isempty(p) && return s
    n = length(p)
    cs = collect(s)
    pos = [i for i in 1:(length(cs) - n + 1) if String(cs[i:i+n-1]) == p]
    isempty(pos) && return s
    out = IOBuffer()
    write(out, String(cs[1:pos[1]-1]))
    for (k, i) in enumerate(pos)
        k > 1 && i >= pos[k-1] + n && write(out, String(cs[pos[k-1]+n:i-1]))
        write(out, r)
    end
    write(out, String(cs[pos[end]+n:end]))
    String(take!(out))
end
bi!("strrep") do I, a, nout
    _nargs(a, 3, 3, "strrep")
    p, r = _str(a[2], "strrep"), _str(a[3], "strrep")
    a[1] isa Cell && return Cell(Any[_strrep(_str(x, "strrep"), p, r) for x in a[1].items], a[1].shape)
    _strrep(_str(a[1], "strrep"), p, r)
end
BUILTINS["blanks"] = (I, a, nout) -> " "^as_index_int(a[1])
function _strcat(a)
    any(x -> x isa Cell, a) || return join(rstrip(c -> c in (' ', '\t', '\n', '\v', '\f', '\r'), _str(x, "strcat")) for x in a)
    shape = (1, 1)
    for x in a
        x isa Cell || continue
        x.shape == (1, 1) && continue
        (shape == (1, 1) || shape == x.shape) || merr("strcat: arguments must be the same size, or be scalars")
        shape = x.shape
    end
    # strcat.m: beside a cell, a character argument goes through cellstr, which drops its trailing blanks; the cells' strings keep theirs
    el(x, k) = x isa Cell ? _str(x.items[x.shape == (1, 1) ? 1 : k], "strcat") : String(rstrip(==(' '), _str(x, "strcat")))
    Cell(Any[join(el(x, k) for x in a) for k in 1:shape[1]*shape[2]], shape)
end
BUILTINS["strcat"] = (I, a, nout) -> _strcat(a)
BUILTINS["int2str"] = (I, a, nout) -> a[1] isa Real || (a[1] isa AbstractMatrix && length(a[1]) == 1) ? _num2str(_mround(scalar(a[1], "int2str argument"))) :
    a[1] isa AbstractString ? a[1] : _num2str_array(ret(_mround.(farr(a[1]))); int=true)
BUILTINS["str2double"] = (I, a, nout) -> _str2double(a[1])
BUILTINS["filesep"] = (I, a, nout) -> "/"

function _str2double(s)
    if s isa Cell
        isempty(s.items) && return zeros(0, 0)
        return ret(reshape(Float64[_str2double(x) for x in s.items], s.shape))
    end
    s isa AbstractString || return NaN
    t = replace(replace(strip(s), 'd' => 'e'), 'D' => 'e')
    occursin(r"^[+-]?\d{1,3}(,\d{3})+(\.\d*)?([eE][+-]?\d+)?$", t) && (t = replace(t, "," => ""))
    if occursin(r"^([+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?|[+-]?(inf|Inf|nan|NaN))$", t)
        return parse(Float64, t)
    end
    NaN
end

"C-style formatting of one number with MATLAB's spelling of Inf/NaN."
function _cfmt(spec::AbstractString, x::Float64)
    conv = spec[end]
    if isnan(x) || isinf(x)
        s = isnan(x) ? "NaN" : (x > 0 ? "Inf" : "-Inf")
        m = match(r"%([-+ 0#]*)(\d*)", spec)
        (x > 0 && occursin('+', m.captures[1])) && (s = "+Inf")
        w = isempty(m.captures[2]) ? 0 : parse(Int, m.captures[2])
        return occursin('-', m.captures[1]) ? rpad(s, w) : lpad(s, w)
    end
    pm = match(r"\.(\d*)[a-zA-Z]$", spec)
    if conv in "diouxX" && x == 0 && pm !== nothing && (isempty(pm.captures[1]) || parse(Int, pm.captures[1]) == 0)
        m = match(r"%([-+ 0#]*)(\d*)", spec)          # a zero with precision 0 prints no digits
        w = isempty(m.captures[2]) ? 0 : parse(Int, m.captures[2])
        return occursin('-', m.captures[1]) ? rpad("", w) : lpad("", w)
    end
    if conv in "xXo" && occursin('#', spec) && x == 0
        spec = replace(spec, "#" => ""; count=1)
        conv == 'o' && return Printf.format(Printf.Format(spec), BigInt(0))
    end
    if conv == 'o' && occursin('#', spec) && x > 0 && x == round(x) && pm !== nothing
        s0 = Printf.format(Printf.Format(replace(spec, "#" => "")), BigInt(x))
        startswith(lstrip(s0), "0") && return s0
    end
    if conv in "di"
        if x != round(x)
            sp = occursin('.', spec) ? spec[1:end-1] * "e" : replace(spec[1:end-1], r"\.\d+" => "") * "e"
            return Printf.format(Printf.Format(sp), x)
        end
        return Printf.format(Printf.Format(spec[1:end-1] * "d"), BigInt(x))      # %.3d: at least 3 digits
    end
    if conv in "xXou"
        (x != round(x) || x < 0) && return Printf.format(Printf.Format(spec[1:end-1] * "e"), x)
        return Printf.format(Printf.Format(spec), BigInt(x))
    end
    if conv == 'c'
        (x == round(x) && 0 <= x < 0x110000 && !(0xd800 <= x < 0xe000)) ||
            return Printf.format(Printf.Format(replace(spec[1:end-1], r"\.\d+" => "") * "e"), x)   # as %s of a non-integer
        return Printf.format(Printf.Format(spec[1:end-1] * "s"), string(Char(Int(x))))
    end
    Printf.format(Printf.Format(spec), x)
end

function _num2str(x, fmt=nothing)
    x isa AbstractString && return x
    x isa Bool && return x ? "1" : "0"
    if !(x isa Real)
        a = arr(x)
        length(a) != 1 && return _num2str_array(x, fmt)
        x = a[1]
    end
    x = Float64(x)
    if fmt !== nothing
        fmt isa AbstractString && return String(strip(_sprintf(fmt, Any[x]), [' ', '\t', '\n', '\r', '\v', '\f', '\0']))     # num2str trims leading blanks
        return _cfmt("%." * string(as_index_int(fmt)) * "g", x)
    end
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    x == round(x) && return string(BigInt(x))
    dgt = Int(floor(log10(abs(x)))) + 5
    dgt = min(max(dgt, 5), 16)
    String(strip(_cfmt("%" * string(dgt + 7 + (x < 0)) * "." * string(dgt) * "g", x)))
end

"num2str.m / int2str.m of a matrix: every row printed with one format, then the common leading and trailing blanks removed."
function _num2str_array(x, fmt=nothing; int::Bool=false)
    is_nd(x) && _unsup("num2str of an N-d array")
    a = farr(x)
    isempty(a) && return ""
    fmt isa AbstractString && _unsup("num2str of an array with a format")
    v = filter(isfinite, vec(a))
    mx = isempty(v) ? -Inf : maximum(abs, v)
    nd = mx > 0 ? Int(floor(log10(mx))) : 0
    f = if fmt !== nothing
        "%$(as_index_int(fmt) + 7).$(as_index_int(fmt))g"
    elseif eltype(arr(x)) == Bool
        "%3d"
    elseif !int && (nd > 15 || any(t -> t != trunc(t), v))
        d = min(max(nd + 5, 5), 16); "%$(d + 7).$(d)g"
    else
        "%$(length(v) < length(a) ? max(nd + 3, 5) : nd + 3).0f"
    end
    f == "%3d" && (f = "%3.0f")
    w = parse(Int, match(r"%(\d+)", f)[1])
    cell(t) = isfinite(t) ? _cfmt(f, t) : lpad(isnan(t) ? "NaN" : t > 0 ? "Inf" : "-Inf", w)
    rows = [rstrip(join(cell(t) for t in r)) for r in eachrow(a)]
    k = minimum(length(r) - length(lstrip(r)) for r in rows)
    rows = [String(r[k+1:end]) for r in rows]
    length(rows) == 1 ? rows[1] : _cm_stack(rows)
end

const _FMT_RE = r"%([-+ 0#]*)(\*|\d+)?(?:\.(\*|\d+))?(?:hh|h|ll|l|L|q|j|z|t)?([diouxXfeEgGcs%])"
const _ESC = Dict('n' => "\n", 't' => "\t", '\\' => "\\", 'r' => "\r", 'a' => "\a", 'b' => "\b", 'f' => "\f", 'v' => "\v")
_unescape(s) = replace(s, r"\\(.)" => m -> get(_ESC, m[2], m))

_shortg(x::Float64) = (isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Inf" : "-Inf") : Printf.format(Printf.Format("%.5g"), x))

function _sprintf(fmt::AbstractString, args)
    fmt = _unescape(fmt)
    flat = Any[]
    for v in args
        if v isa AbstractString
            push!(flat, String(v))
        elseif v isa Cell || v isa MStruct || v isa Handle
            merr("sprintf: wrong type of argument")
        else
            x = arr(v)
            isempty(x) ? push!(flat, nothing) : append!(flat, Float64.(vec(x)))
        end
    end
    specs = collect(eachmatch(_FMT_RE, fmt))
    nconv = count(m -> m.captures[4] != "%", specs)
    out = IOBuffer()
    k = 1
    firstpass = true
    while firstpass || (k <= length(flat) && nconv > 0)
        firstpass = false
        pos = 1
        broke = false
        for m in specs
            write(out, fmt[pos:prevind(fmt, m.offset)])
            pos = m.offset + ncodeunits(m.match)
            if m.captures[4] == "%"
                write(out, "%")
                continue
            end
            width, prec = m.captures[2], m.captures[3]
            if width == "*" || prec == "*"
                star() = begin
                    (k <= length(flat) && flat[k] isa Float64 && isinteger(flat[k]) && flat[k] >= 0) || _unsup("sprintf: this '*' field width or precision")
                    k += 1
                    string(Int(flat[k-1]))
                end
                width == "*" && (width = star())
                prec == "*" && (prec = star())
            end
            if k > length(flat)
                broke = true                 # out of data: the output stops at this conversion
                break
            end
            v = flat[k]
            if v === nothing                 # an empty argument is consumed by a conversion and prints nothing
                k += 1
                continue
            end
            if v isa String && length(v) > 1 && m.captures[4] != "s"
                # a char array met by a numeric (or %c) conversion gives up one character; the rest stays for the next conversion
                cs = collect(v)
                splice!(flat, k, [string(cs[1]), String(cs[2:end])])
                v = flat[k]
            end
            k += 1
            spec = "%" * m.captures[1] * something(width, "") * (prec === nothing ? "" : "." * prec) * m.captures[4]
            if v isa String
                if m.captures[4] in ("s", "c")
                    write(out, Printf.format(Printf.Format(spec[1:end-1] * "s"), v))
                elseif length(v) == 1
                    write(out, _cfmt(spec, Float64(Int(v[1]))))
                else
                    write(out, v)
                end
            elseif m.captures[4] == "s"
                x = Float64(v)
                if x == round(x) && 0 <= x < 0x110000
                    write(out, Printf.format(Printf.Format(spec[1:end-1] * "s"), string(Char(Int(x)))))
                else
                    # "a text conversion for a numeric value: MATLAB overrides the conversion and uses %e"
                    write(out, _cfmt(replace(spec[1:end-1], r"\.\d+" => "") * "e", x))
                end
            else
                write(out, _cfmt(spec, Float64(v)))
            end
        end
        if broke
            break
        end
        write(out, fmt[pos:end])
    end
    String(take!(out))
end

bi!("num2str") do I, a, nout
    _nargs(a, 1, 2, "num2str")
    _num2str(a[1], length(a) == 2 ? a[2] : nothing)
end
bi!("sprintf") do I, a, nout
    isempty(a) && merr("sprintf: format missing")
    _sprintf(_str(a[1], "sprintf"), a[2:end])
end
bi!("mat2str") do I, a, nout
    x = arr(a[1])
    prec = length(a) > 1 ? as_index_int(a[2]) : 15
    one(v) = v isa Bool ? (v ? "true" : "false") : _cfmt("%.$(prec)g", Float64(v))
    length(x) == 1 && return one(x[1])
    "[" * join([join([one(v) for v in x[i, :]], " ") for i in 1:size(x, 1)], ";") * "]"
end
bi!("char") do I, a, nout
    (length(a) == 1 && a[1] isa AbstractString) && return a[1]
    (length(a) == 1 && a[1] isa Cell && length(a[1].items) == 1 && a[1].items[1] isa AbstractString) && return a[1].items[1]
    if length(a) == 1 && is_num(a[1])
        x = arr(a[1])
        size(x, 1) <= 1 && return String([Char(as_index_int(v)) for v in vec(x)])
    end
    _unsup("char matrices")
end
bi!("strsplit") do I, a, nout
    s = _str(a[1], "strsplit")
    ds = length(a) < 2 ? [" "] : a[2] isa Cell ? [_unescape(_str(x, "strsplit")) for x in a[2].items] : [_unescape(_str(a[2], "strsplit"))]
    collapse = true                       # MATLAB's default: consecutive delimiters count as one
    rest = a[3:end]
    if length(rest) >= 1 && (rest[1] isa Bool)      # Octave's undocumented logical third argument
        collapse = rest[1]
        rest = rest[2:end]
    end
    while length(rest) >= 2
        key = lowercase(_str(rest[1], "strsplit"))
        key == "collapsedelimiters" || _unsup("strsplit option $(repr(rest[1]))")
        collapse = truth(rest[2])
        rest = rest[3:end]
    end
    isempty(rest) || merr("strsplit: options must come in name-value pairs")
    any(isempty, ds) && merr("strsplit: delimiters must not be empty")
    alt = join([replace(d, r"([\\^$.|?*+()\[\]{}])" => s"\\\1") for d in ds], "|")
    re = Regex(collapse ? "(?:$alt)+" : "(?:$alt)")
    Cell(Any[String(x) for x in split(s, re)])
end
bi!("strjoin") do I, a, nout
    a[1] isa Cell || merr("strjoin: a cell array is required")
    d = length(a) > 1 ? _str(a[2], "strjoin") : " "
    join([_str(x, "strjoin") for x in a[1].items], _unescape(d))
end
bi!("strfind") do I, a, nout
    s, p = _str(a[1], "strfind"), _str(a[2], "strfind")
    k = isempty(p) ? Float64[] : Float64[i for i in 1:(length(s)-length(p)+1) if startswith(s[i:end], p)]
    isempty(k) ? zeros(0, 0) : ret(reshape(k, 1, :))
end
BUILTINS["contains"] = (I, a, nout) -> occursin(_str(a[2], "contains"), _str(a[1], "contains"))
"startsWith / endsWith: a char array or a cell of them against one or several patterns."
function _affix(f, a, name)
    length(a) == 2 || merr("$name: two arguments expected")
    pats = a[2] isa Cell ? String[_str(x, name) for x in a[2].items] : String[_str(a[2], name)]
    hit(x) = (s = _str(x, name); any(p -> f(s, p), pats))
    a[1] isa Cell ? ret(reshape(Bool[hit(x) for x in a[1].items], a[1].shape)) : hit(a[1])
end
BUILTINS["startsWith"] = (I, a, nout) -> _affix(startswith, a, "startsWith")
BUILTINS["endsWith"] = (I, a, nout) -> _affix(endswith, a, "endsWith")
bi!("strmatch") do I, a, nout
    _nargs(a, 2, 3, "strmatch")
    s = _str(a[1], "strmatch")
    exact = length(a) == 3 && a[3] == "exact"
    cands = a[2] isa Cell ? a[2].items : a[2] isa AbstractString ? Any[a[2]] : _unsup("strmatch on a char matrix")
    k = Float64[i for (i, c) in enumerate(cands) if c isa AbstractString && (exact ? c == s : startswith(c, s))]
    isempty(k) ? zeros(0, 1) : ret(reshape(k, :, 1))
end
bi!("ismember") do I, a, nout
    _nargs(a, 2, 2, "ismember")
    x, s = a[1], a[2]
    # Octave's lookup gives the last position of a value that the set holds more than once
    where_(items) = (d = Dict{Any,Int}(); for (i, v) in enumerate(items); d[v] = i; end; d)
    if (x isa AbstractString && s isa Cell) || (x isa Cell && s isa Cell) || (x isa Cell && s isa AbstractString)
        set = where_(s isa Cell ? Any[c for c in s.items if c isa AbstractString] : Any[s])
        s isa Cell && all(c -> c isa AbstractString, s.items) || s isa AbstractString || _unsup("ismember of a cell array that is not a cell array of strings")
        items, shp = x isa Cell ? (x.items, x.shape) : (Any[x], (1, 1))
        all(c -> c isa AbstractString, items) || _unsup("ismember of a cell array that is not a cell array of strings")
        loc = reshape(Float64[get(set, c, 0) for c in items], shp)
    elseif (is_num(x) || x isa AbstractString) && (is_num(s) || s isa AbstractString)
        xv = x isa AbstractString ? reshape(_chars(x), 1, :) : farr(x)
        sv = s isa AbstractString ? _chars(s) : vec(farr(s))
        set = where_(Any[v == 0 ? 0.0 : v for v in sv])
        loc = map(v -> Float64(isnan(v) ? 0 : get(set, v == 0 ? 0.0 : v, 0)), xv)
    else
        _unsup("ismember on these arguments")
    end
    tf = ret(loc .!= 0)
    nout > 1 ? Any[tf, ret(loc)] : tf
end
bi!("cell") do I, a, nout
    r, c = _dims(a)
    Cell(Any[zeros(0, 0) for _ in 1:(r*c)], (r, c))
end
bi!("fieldnames") do I, a, nout
    v = a[1]
    names = v isa HostStruct ? field_names(v) : v isa MStruct ? (v._kind === nothing ? copy(v._keys) : _snapshot_field_names(v)) : merr("fieldnames: a struct is required")
    Cell(Any[names...], (length(names), 1))
end
_snapshot_field_names(v::MStruct) = throw(Unsupported("the complete list of fields of $(v._kind) is not known to JDyn", "results"))
function _has_field(s, name)
    s isa HostStruct && return has_field(s, name)
    s isa SArray && return name isa AbstractString && name in s.names
    if s isa MStruct && name isa AbstractString
        haskey(s, name) && return true
        s._kind !== nothing && throw(Unsupported("JDyn does not know whether $(s._kind) has a field '$name'", "results"))
        return false
    end
    false
end
bi!("isfield") do I, a, nout
    _nargs(a, 2, 2, "isfield")
    s, f = a[1], a[2]
    f isa Cell && return ret(reshape(Bool[_has_field(s, x) for x in f.items], f.shape))
    _has_field(s, f)
end
bi!("rmfield") do I, a, nout
    a[1] isa MStruct || _unsup("rmfield on this value")
    s = clone(a[1])
    for name in (a[2] isa Cell ? a[2].items : Any[a[2]])
        haskey(s, name) || merr("rmfield: no field named $(repr(name))")
        delete!(s, name)
    end
    s
end
bi!("getfield") do I, a, nout
    _nargs(a, 2, 2, "getfield")
    getfield_(I, a[1], _str(a[2], "getfield"))
end
bi!("setfield") do I, a, nout
    _nargs(a, 3, 3, "setfield")
    a[1] isa MStruct || _unsup("setfield on this value")
    s = clone(a[1])
    s[_str(a[2], "setfield")] = a[3]
    s
end
bi!("deal") do I, a, nout
    length(a) == 1 && return nout > 1 ? Any[a[1] for _ in 1:nout] : a[1]
    length(a) != max(nout, 1) && merr("deal: number of inputs and outputs must match")
    nout > 1 ? collect(Any, a) : a[1]
end

# ---------------------------------------------------------------------- display, errors, misc
function _noop(I, argnodes, sc, nout)
    # nothing is displayed, but the arguments are evaluated (they may call functions or fail)
    for a in argnodes
        (a isa Str || a isa Num || a isa ColonAll) || ev_multi(I, a, sc, 1)
    end
    nout > 0 && throw(Unsupported("output of a display or timing function", "display"))
    Any[]
end
lazy!(_noop, "more", "beep", "fflush",             # what the .mod file displays: src/matlab/console.jl
      "format", "clc", "diary", "echo", "commandwindow", "dbstop", "profile",
      "close", "hold", "drawnow", "pause", "fclose", "print_info")

# rng: Octave's generator is driven by rng_hook (Octave mode); otherwise it only draws attention and does nothing
BUILTINS["rng"] = function (I, a, nout)
    nout > 0 && throw(Unsupported("output of a display or timing function", "display"))
    Any[]
end

const PLOT_FUNCS = split("figure plot subplot title legend xlabel ylabel zlabel axis print saveas line bar histogram hist grid box " *
    "plot3 surf mesh colorbar suptitle sgtitle xlim ylim annotation text orient hgsave savefig fill area " *
    "scatter stairs semilogy semilogx loglog clf set get gca gcf colormap shading dyn_saveas dyn_figure " *
    "errorbar patch contour quiver fplot ezplot rplot")
function _plot(I, argnodes, sc, nout)
    ALLOW_RANDOM[] || throw(Unsupported("plotting", "plot"))
    # run by dynare() (as with the `nograph` option): drawing is skipped, the arguments are still evaluated
    for a in argnodes
        (a isa Str || a isa Num || a isa ColonAll) || ev_multi(I, a, sc, 1)
    end
    nout > 0 ? Any[1.0] : Any[]
end
lazy!(_plot, PLOT_FUNCS...)

const FILE_FUNCS = split("fopen fread fwrite fgetl fgets fscanf textscan xlsread xlswrite csvread csvwrite " *
    "dlmread dlmwrite readtable writetable readmatrix writematrix movefile rmdir " *
    "rmpath cd dir ls system unix dos exist_file " *
    "matfile which websave urlread unzip zip tempdir tempname setenv " *
    "open winopen edit type input keyboard dbstack mfilename genpath path userpath")
_file(I, argnodes, sc, nout) = throw(Unsupported("file-system, shell or interactive functions are not available", "file"))
lazy!(_file, FILE_FUNCS...)

# addpath(dir, ...): the .m files of the folders become callable (the model folder keeps priority); relative folders are
# taken from the model folder. Folders that do not exist are an error as in Octave's warning-turned-refusal.
function _addpath(I, argnodes, sc, nout)
    paths = String[]
    for a in argnodes
        v = ev_multi(I, a, sc, 1)[1]
        v isa AbstractString || throw(Unsupported("addpath with a non-string argument", "file"))
        lowercase(v) in ("-begin", "-end", "-frozen") && continue
        append!(paths, split(v, ':'; keepempty=false))
    end
    files = dir_files(I)
    for p in paths
        d = isabspath(p) ? p : joinpath(something(I.dir, pwd()), p)
        isdir(d) || throw(Unsupported("addpath of a folder that does not exist: $p", "file"))
        for f in readdir(d)
            if endswith(f, ".m") && occursin(r"^[A-Za-z_]\w*\.m$", f) && !haskey(files, f[1:end-2])
                files[f[1:end-2]] = joinpath(d, f)
            end
        end
    end
    nout > 0 && throw(Unsupported("addpath with an output", "file"))
    Any[]
end
lazy!(_addpath, "addpath")

bi!("clock", "now", "date", "datestr", "etime", "datetime", "version", "ver", "computer",
    "ispc", "isunix", "ismac", "matlab_ver_less_than", "octave_ver_less_than",
    "user_has_octave_package", "matlabroot", "OCTAVE_VERSION", "feature", "gcp", "maxNumCompThreads") do I, a, nout
    nout == 0 && return Any[]
    throw(Unsupported("the value depends on the MATLAB installation or the clock", "environment"))
end

bi!("dynare_version") do I, a, nout; "7.2"; end
# user_has_matlab_license.m: JDyn, as Octave, has none of MATLAB's toolboxes (Octave's license('checkout', 'optimization_toolbox') is false)
bi!("user_has_matlab_license") do I, a, nout
    _nargs(a, 1, 1, "user_has_matlab_license")
    lowercase(_str(a[1], "user_has_matlab_license")) in ("statistics_toolbox", "optimization_toolbox", "gads_toolbox", "control_toolbox") ||
        throw(Unsupported("user_has_matlab_license('$(a[1])')", "environment"))
    0.0
end

"Value returned by `isoctave`. JDyn follows the MATLAB branch by default."
const ISOCTAVE = Ref(false)
BUILTINS["isoctave"] = (I, a, nout) -> ISOCTAVE[]

function _error_from(a)
    isempty(a) && merr("error")
    if a[1] isa MStruct
        msg = string(get(a[1], "message", "error"))
        isempty(msg) && return Any[]
        throw(MatlabError(msg, string(get(a[1], "identifier", "")), true))
    end
    fmt = a[1] isa AbstractString ? a[1] : "error"
    rest = a[2:end]
    id = ""
    # Octave: an identifier has a colon inside it and no whitespace or '%'
    if a[1] isa AbstractString && !occursin(r"[%\s]", fmt) && occursin(':', fmt) && !startswith(fmt, ":") && !endswith(fmt, ":")
        if isempty(rest)
            throw(MatlabError("call to error with message identifier '$fmt' requires message", "", true))
        end
        id = fmt
        fmt, rest = rest[1] isa AbstractString ? rest[1] : "error", rest[2:end]
    end
    # error(msg) alone prints msg as it is; with an identifier or arguments it is a format
    msg = try
        (length(a) > 1) ? _sprintf(fmt, rest) : fmt
    catch
        fmt
    end
    endswith(msg, "\n") && (msg = msg[1:end-1])
    throw(MatlabError(msg, id, true))
end
bi!("error") do I, a, nout
    _error_from(a)
end
bi!("rethrow") do I, a, nout
    _nargs(a, 1, 1, "rethrow")
    e = a[1]
    e isa MStruct || merr("rethrow: the argument must be an error struct")
    throw(MatlabError(string(get(e, "message", "")), string(get(e, "identifier", "")), true))
end
bi!("assert") do I, a, nout
    isempty(a) && merr("assert: argument missing")
    (length(a) >= 2 && !(a[2] isa AbstractString)) && _unsup("assert(observed, expected, tol) form")
    truth(a[1]) && return Any[]
    length(a) > 1 && return _error_from(a[2:end])
    throw(MatlabError("assert (cond) failed", "", true))
end
bi!("exist") do I, a, nout
    name = _str(a[1], "exist")
    kind = length(a) > 1 ? a[2] : nothing
    sc = I.scope_stack[end]
    has_var(I, sc, name) && return 1.0
    (kind == "var" && !I.open_world) && return 0.0
    (kind in (nothing, "file") && has_mfile(I, name) && !haskey(BUILTINS, name) && !haskey(LAZY, name)) && return 2.0
    throw(Unsupported("exist() for files or functions depends on the MATLAB path", "environment"))
end
BUILTINS["isvarname"] = (I, a, nout) -> a[1] isa AbstractString && occursin(r"^[A-Za-z]\w*$", a[1]) && !(a[1] in KEYWORDS)
bi!("nargin", "nargout") do I, a, nout
    merr("nargin/nargout used outside a function")
end

# ---------------------------------------------------------------------- solvers
function _options(a)
    (a === nothing || _isemptyarr(a)) && return Dict{String,Any}()
    a isa MStruct && return Dict{String,Any}(lowercase(k) => a[k] for k in keys(a))
    merr("solver options must be a struct created by optimset or optimoptions")
end
bi!("optimset", "optimoptions") do I, a, nout
    s = MStruct()
    a = collect(Any, a)
    # optimset("fsolve"): the default options of Octave's fsolve (dynare_solve.m starts from it for solve_algo = 0)
    length(a) == 1 && a[1] isa AbstractString && lowercase(strip(a[1])) == "fsolve" && return _fsolve_default_options()
    if !isempty(a) && a[1] isa MStruct
        for k in keys(a[1]); s[k] = a[1][k]; end
        a = a[2:end]
    elseif !isempty(a) && length(a) % 2 == 1 && (a[1] isa AbstractString || a[1] isa Handle)
        a = a[2:end]
    end
    length(a) % 2 == 1 && merr("optimset: arguments must be name/value pairs")
    for i in 1:2:length(a)
        s[_str(a[i], "optimset")] = a[i+1]
    end
    s
end
function _opt_num(o, names...)
    for n in names
        v = get(o, lowercase(n), nothing)
        (v !== nothing && is_num(v) && length(arr(v)) == 1) && return scalar(v)
    end
    nothing
end
struct SolverNaN <: Exception end

function _callable(I, f)
    (f isa Handle || f isa AbstractString) && return mcallable(I, f)
    f isa Function && return f
    _unsup("a $(mclass(f)) in the place of a function handle or name")
end

# fzero: Octave 8.4's fzero.m (src/priors.jl `_octave_fzero_full`, statement for statement) with its options TolX, MaxIter, MaxFunEvals and
# FunValCheck; Display only controls what fzero prints (the interpreter prints no MATLAB output); an OutputFcn is refused
bi!("fzero") do I, a, nout
    _nargs(a, 2, 3, "fzero")
    f = _callable(I, a[1])
    opts = _options(length(a) > 2 ? a[3] : nothing)
    tolx = _opt_num(opts, "TolX")
    maxit = _opt_num(opts, "MaxIter")
    maxfev = _opt_num(opts, "MaxFunEvals")
    fvc = get(opts, "funvalcheck", nothing)
    funvalcheck = fvc isa AbstractString && lowercase(fvc) == "on"
    of = get(opts, "outputfcn", nothing)
    (of === nothing || _isemptyarr(of)) || throw(Unsupported("fzero with an OutputFcn", "feature"))
    # fcn(x): the first element of a vector value, as guarded_eval does; a complex value is refused
    F(x) = (v = f(Float64(x)); v isa Real ? Float64(v) : (length(farr(v)) >= 1 ? Float64(farr(v)[1]) : merr("fzero: function value is empty")))
    x0 = vec(farr(a[2]))
    isempty(x0) && merr("fzero: X0 must not be empty")
    r = _octave_fzero_full(F, Float64.(x0); tolx=tolx === nothing ? eps(Float64) : tolx, maxiter=maxit === nothing ? Inf : maxit,
                           maxfev=maxfev === nothing ? Inf : maxfev, funvalcheck=funvalcheck, err=merr)
    x, fval, info, o = r
    nout > 1 || return x
    out = MStruct()
    out["iterations"] = Float64(o.iterations); out["funcCount"] = Float64(o.funcCount); out["algorithm"] = o.algorithm
    out["bracketx"] = reshape(o.bracketx, 1, 2); out["brackety"] = reshape(o.brackety, 1, 2)
    Any[x, fval, Float64(info), out][1:nout]
end

function _vector_fun(I, fh, shape, extra=())
    f = _callable(I, fh)
    function F(v)
        x = ret(reshape(Float64.(v), shape))
        out = try
            vec(farr(f(x, extra...)))
        catch e
            (e isa Unsupported && e.kind == "complex") && throw(SolverNaN())
            rethrow()
        end
        all(isfinite, out) || throw(SolverNaN())
        out
    end
end

# fsolve: Octave 8.4's fsolve.m, in src/matlab/fsolve_octave.jl
bi!("csolve") do I, a, nout
    length(a) < 5 && merr("csolve: five arguments are required")
    x0 = farr(a[2])
    crit = scalar(a[4])
    itmax = Int(scalar(a[5]))
    F = _vector_fun(I, a[1], size(x0), Tuple(a[6:end]))
    # csolve.m itself (Newton with backtracking, forward-difference gradient when gradfun is empty): Dynare's own csolve,
    # not a generic root finder; the random search draws from the interpreter's stream
    gradfun = a[3]
    (isempty(gradfun) || gradfun === "") || throw(Unsupported("csolve with an analytic gradient function", "function"))
    randfun = nv -> vec(farr(mcall(I, "randn", Any[Float64(nv), 1.0], 1, I.scope_stack[end])))
    x, rc = try
        csolve(F, vec(Float64.(x0)), nothing, crit, itmax; randfun=randfun)
    catch e
        e isa SolverNaN || rethrow()
        vec(Float64.(x0)), 4
    end
    out = Any[ret(reshape(x, size(x0))), Float64(rc)]
    nout > 1 ? out[1:max(nout, 1)] : out[1]
end
bi!("feval") do I, a, nout
    isempty(a) && merr("feval: function missing")
    a[1] isa Handle && return call_handle(I, a[1], collect(Any, a[2:end]), nout)
    name = _str(a[1], "feval")
    occursin(r"^[A-Za-z_]\w*$", name) || throw(Unsupported("feval of $(repr(name))", "function"))
    mcall(I, name, collect(Any, a[2:end]), nout, I.scope_stack[end])
end
bi!("str2func") do I, a, nout
    s = strip(_str(a[1], "str2func"))
    occursin(r"^[A-Za-z_]\w*$", s) && return Handle(I, nothing, nothing, nothing, String(s), I.scope_stack[end].funcs)
    body, _ = mparse(String(s))
    (length(body) == 1 && body[1] isa ExprStmt && body[1].e isa AnonFunc) && return ev(I, body[1].e, Scope())
    merr("str2func: invalid function string")
end
bi!("func2str") do I, a, nout
    (a[1] isa Handle && a[1].name !== nothing) && return a[1].name
    _unsup("func2str of an anonymous function")
end
const _EVAL_CACHE = Dict{String,Any}()
const _EVAL_NAMES = Dict{String,Vector{String}}()             # the names in an expression of _EVAL_CACHE (eval_value)
bi!("eval") do I, a, nout
    _nargs(a, 1, 2, "eval")
    code = a[1]
    (code isa Tainted || !(code isa AbstractString)) && throw(Unsupported("eval of a string that cannot be determined", "eval"))
    sc = I.scope_stack[end]
    cached = get(_EVAL_CACHE, code, nothing)
    parsed = try
        cached !== nothing ? cached : mparse(String(code))
    catch e
        e isa ParseError || rethrow()
        length(a) == 2 && return run_eval(I, a[2], sc, nout)
        throw(Unsupported("eval: cannot parse $(repr(first(code, 60))): $(e.msg)", "eval"))
    end
    body, funcs = parsed
    (cached === nothing && length(_EVAL_CACHE) < 5000) && (_EVAL_CACHE[code] = parsed)
    (!isempty(funcs) || any(s -> s isa Unparsed, body)) && throw(Unsupported("eval: cannot parse $(repr(first(code, 60)))", "eval"))
    if length(a) == 2
        try
            return run_parsed(I, body, sc, nout)
        catch e
            e isa MatlabError || rethrow()
            return run_eval(I, a[2], sc, nout)
        end
    end
    run_parsed(I, body, sc, nout)
end
bi!("evalin", "assignin", "evalc", "source", "dynare", "inputname", "builtin", "structfun", "str2num") do I, a, nout
    throw(Unsupported("this function manipulates workspaces or runs code that cannot be analysed", "eval"))
end

# ---------------------------------------------------------------------- Dynare interface
bi!("set_param_value") do I, a, nout
    _nargs(a, 2, 2, "set_param_value")
    host_set_param(need_host(I, "set_param_value"), _str(a[1], "set_param_value"), a[2])
    I.base.vars[a[1]] = a[2]          # set_param_value also does assignin('base', name, value)
    Any[]
end
bi!("get_param_by_name") do I, a, nout
    _nargs(a, 1, 1, "get_param_by_name")
    host_get_param(need_host(I, "get_param_by_name"), _str(a[1], "get_param_by_name"))
end
bi!("set_shock_stderr_value") do I, a, nout
    _nargs(a, 2, 2, "set_shock_stderr_value")
    host_set_shock_stderr(need_host(I, "set_shock_stderr_value"), _str(a[1], "set_shock_stderr_value"), a[2])
    Any[]
end
bi!("send_endogenous_variables_to_workspace", "send_exogenous_variables_to_workspace", "send_irfs_to_workspace") do I, a, nout
    throw(Unsupported("simulation results are not available while the model is loaded", "results"))
end

"Functions known to modify the model or the workspace behind the interpreter's back."
const MUTATORS = Set(["cd", "chdir", "evalin", "assignin", "run", "source", "dynare", "set_shock_skew_value", "set_all_parameters",
    "set_parameters_locally", "load_params_and_steady_state", "dynare_estimation", "dynare_estimation_1",
    "set_dynare_random_generator_state", "initvalf", "histvalf", "global_initialization", "clearvars",
    "set_local_param_value", "set_shock_stderr_value", "set_param_value", "eval", "evalc", "builtin",
    "str2num", "structfun", "feval", "set_measurement_errors", "set_exogenous_variables_for_simulation",
    "sur", "surgibbs", "dyn_ols", "olseqs", "pooled_ols", "pooled_fgls", "olsgibbs", "dynare_estimation_init",
    "set_prior", "osr1", "simulated_moments_estimation", "prior_posterior_statistics",
    "discretionary_policy", "draw_init_state_from_smoother", "dsge_conditional_likelihood_1", "dsge_likelihood",
    "evaluate_smoother", "non_linear_dsge_likelihood", "prior", "compute_moments_varendo", "set_param_value_locally", "set_parameters",
    "set_shock_stderr_value_locally", "shock_decomposition", "solve_model_for_online_filter", "write_latex_prior_table"])
const MUTATOR_DOTTED = Set(["backward_model.initialize", "cli.evaluate.smoother", "estimate.nls", "gsa.set_shocks_param",
    "mom.run", "occbin.IVF_posterior", "occbin.kalman_update_algo_1", "occbin.kalman_update_algo_3",
    "occbin.kalman_update_engine", "occbin.match_function", "occbin.setup", "osr.run",
    "pac.estimate.iterative_ols", "pac.estimate.nls",
    "pac.update.parameters", "var_expectation.update_parameters", "gsa.run", "gsa.map_calibration", "gsa.stability_mapping"])
const MUTATOR_PACKAGES = Set([split(d, ".")[1] for d in MUTATOR_DOTTED])
"Dynare functions whose M_/M_.params output only reflects what the steady-state file changed."
const SOLVE_FUNCS = Set(["resol", "evaluate_steady_state", "dynare_resolve", "stoch_simul", "steady", "steady_", "resid", "check",
    "evaluate_steady_state_file", "dyn_first_order_solver", "stochastic_solvers", "compute_decision_rules"])

"'pac.estimate.nls' for the syntax tree of that name, else nothing."
function _dotted(n)
    parts = String[]
    while n isa FieldE && n.name !== nothing
        push!(parts, n.name)
        n = n.base
    end
    n isa Id || return nothing
    join(vcat([n.name], reverse(parts)), ".")
end
