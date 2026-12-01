# Interpreter additions of branch parity6 (pydyn's lessons, section 14): cov, fataltest, fopen/fprintf/fclose (write modes, under the rule of `save`: only
# when the file is run by dynare(), relative names against the model folder), user_has_octave_package for the reference Octave installation.
# (Comma-separated lists `c{:}` as call arguments and in `[ ]`/`{ }` are in interp.jl: ev_list/ev_arglist.)

# ---------------------------------------------------------------------- cov (Octave 8: cov(x, y) is the 2 x 2 matrix of the two variables)
function _cov_core(X::AbstractMatrix{Float64}, opt::Int)
    n = size(X, 1)
    n == 1 && return zeros(size(X, 2), size(X, 2))
    mu = zeros(1, size(X, 2))
    for j in 1:size(X, 2)
        s = 0.0
        for i in 1:n
            s += X[i, j]
        end
        mu[j] = s / n
    end
    Xc = X .- mu
    (Xc' * Xc) ./ (opt == 1 ? n : n - 1)
end
bi!("cov") do I, a, nout
    isempty(a) && merr("Invalid call to cov")
    length(a) > 3 && merr("Invalid call to cov")
    is_num(a[1]) || merr("cov: X must be a numeric vector or matrix")
    X = Float64.(farr(a[1]))
    opt = 0
    Y = nothing
    rest = a[2:end]
    if !isempty(rest) && is_num(rest[end]) && length(rest) >= 1 && (length(rest) == 2 || length(arr(rest[1])) == 1) && length(farr(rest[end])) == 1 &&
       (length(rest) == 2 || (length(farr(rest[1])) == 1 && length(X) > 1 && Float64(farr(rest[1])[1]) in (0.0, 1.0)))
        opt = Int(Float64(farr(rest[end])[1]))
        rest = rest[1:end-1]
    end
    isempty(rest) || (Y = Float64.(farr(rest[1])))
    opt in (0, 1) || merr("cov: normalization scalar must be either 0 or 1")
    isvec(x) = size(x, 1) == 1 || size(x, 2) == 1
    X = (size(X, 1) == 1 && size(X, 2) > 1) ? reshape(X, :, 1) : X
    if Y !== nothing
        length(X) == length(Y) || merr("cov: X and Y must have the same number of observations")
        Y = reshape(Y, :, 1)
        X = hcat(reshape(X, :, 1), Y)
    end
    ret(_cov_core(X, opt))
end

# ---------------------------------------------------------------------- fataltest (tests/utils/fataltest.m)
bi!("fataltest") do I, a, nout
    length(a) == 3 || merr("Invalid call to fataltest")
    d = farr(a[1]) .- farr(a[2])
    m = 0.0
    for x in d
        v = abs(x)
        v > m && (m = v)
    end
    m > 1e-5 && merr("Test error in test " * string(Int(round(Float64(farr(a[3])[1])))))
    Any[]
end

# ---------------------------------------------------------------------- fopen / fprintf / fclose (write modes)
const FOPEN = Dict{Int,IOStream}()
const FOPEN_NEXT = Ref(3)
function _fopen6(I, argnodes, sc, nout)
    a = ev_arglist(I, argnodes, sc)
    _need_exec("fopen")
    (isempty(a) || !(a[1] isa AbstractString)) && _unsup("fopen with a file id or computed arguments")
    perm = length(a) >= 2 ? (a[2] isa AbstractString ? String(a[2]) : _unsup("fopen with this permission argument")) : "r"
    mode = replace(perm, "t" => "", "b" => "")
    mode in ("w", "a", "w+", "a+") || _unsup("fopen with permission '$perm' (only writing and appending are available)")
    f = String(a[1])
    path = isabspath(f) ? f : joinpath(I.dir === nothing ? pwd() : I.dir, f)
    io = try
        open(path, mode in ("w", "w+") ? "w" : "a")
    catch
        return nout >= 2 ? Any[-1.0, "fopen: could not open file"] : Any[-1.0]
    end
    fid = FOPEN_NEXT[]; FOPEN_NEXT[] += 1
    FOPEN[fid] = io
    nout >= 2 ? Any[Float64(fid), ""] : Any[Float64(fid)]
end
lazy!(_fopen6, "fopen")
function _fprintf6(I, argnodes, sc, nout)
    if isempty(FOPEN) || isempty(argnodes)
        return _noop(I, argnodes, sc, nout)
    end
    first = ev_multi(I, argnodes[1], sc, 1)
    v = isempty(first) ? nothing : first[1]
    if v isa Real && !(v isa Bool) && v == round(v) && v >= 3
        io = get(FOPEN, Int(v), nothing)
        io === nothing && merr("fprintf: invalid stream number = $(Int(v))")
        rest = ev_arglist(I, argnodes[2:end], sc)
        isempty(rest) && merr("fprintf: format TEMPLATE must be a string")
        write(io, BUILTINS["sprintf"](I, rest, 1))
        flush(io)
        nout > 0 && return Any[0.0]
        return Any[]
    end
    for x in argnodes[2:end]
        (x isa Str || x isa Num || x isa ColonAll) || ev_multi(I, x, sc, 1)
    end
    nout > 0 && throw(Unsupported("output of a display or timing function", "display"))
    Any[]
end
lazy!(_fprintf6, "fprintf")
function _fclose6(I, argnodes, sc, nout)
    isempty(FOPEN) && return _noop(I, argnodes, sc, nout)
    vals = ev_arglist(I, argnodes, sc)
    for v in vals
        if v isa AbstractString
            v == "all" || merr("fclose: invalid stream specified")
            for (_, io) in FOPEN; close(io); end
            empty!(FOPEN)
        elseif v isa Real
            io = pop!(FOPEN, Int(v), nothing)
            io === nothing ? (v in (0, 1, 2) || merr("fclose: invalid stream number = $(Int(v))")) : close(io)
        end
    end
    nout > 0 ? Any[0.0] : Any[]
end
lazy!(_fclose6, "fclose")

# ---------------------------------------------------------------------- user_has_octave_package for the reference installation
# Octave 8.4 of the reference environment (`pkg list`); true only where `isoctave` is true (a workspace made with random=:octave).
const OCTAVE_REF_PACKAGES = Dict("control" => "4.0.1", "io" => "2.6.4", "optim" => "1.6.2", "statistics" => "1.6.3", "struct" => "1.0.18")
_vparts(s) = Int[something(tryparse(Int, p), 0) for p in split(s, '.')]
function _version_lt(a, b)
    x, y = _vparts(a), _vparts(b)
    n = max(length(x), length(y))
    for i in 1:n
        xi = i <= length(x) ? x[i] : 0; yi = i <= length(y) ? y[i] : 0
        xi != yi && return xi < yi
    end
    false
end
bi!("user_has_octave_package") do I, a, nout
    (1 <= length(a) <= 2 && a[1] isa AbstractString) || merr("Invalid call to user_has_octave_package")
    isoct = BUILTINS["isoctave"](I, Any[], 1)
    isoct === true || throw(Unsupported("the value depends on the MATLAB installation or the clock", "environment"))
    v = get(OCTAVE_REF_PACKAGES, String(a[1]), nothing)
    v === nothing && return 0.0
    (length(a) == 2 && a[2] isa AbstractString && _version_lt(v, String(a[2]))) && return 0.0
    1.0
end
