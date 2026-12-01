# Char matrices for the MATLAB interpreter (struct CharMat in values.jl): char / strvcat / deblank / strtrim / strmatch / cellstr, row
# indexing, vertical concatenation with blank padding, as Octave 8.4 (cases: test/ref_gaps/cases/pydyn_char_cases.txt, pydyn's set).
# A one-row char array stays a String; `_cm_mk` gives the value of a 2-D array of character codes.

"The 2-D array of character codes of a char value (String or CharMat); numbers are their own codes."
function _cm_codes(v)
    v isa CharMat && return v.a
    v isa AbstractString && return isempty(v) ? zeros(0, 0) : reshape(_chars(v), 1, :)
    Matrix{Float64}(farr(v))
end

"The value of a 2-D array of character codes: a String for one row, else a CharMat."
function _cm_mk(a::AbstractMatrix)
    size(a) == (0, 0) && return ""
    size(a, 1) == 1 && size(a, 2) >= 1 && return String([Char(Int(c)) for c in vec(a)])
    CharMat(Matrix{Float64}(a))
end

_cm_rows(c::CharMat) = [String([Char(Int(x)) for x in c.a[i, :]]) for i in 1:size(c.a, 1)]
_is_charval(v) = v isa AbstractString || v isa CharMat

"The rows (strings) a `char` / `strvcat` argument contributes."
function _cm_rowsof(v, who)
    v isa AbstractString && return String[v]
    v isa CharMat && return _cm_rows(v)
    if v isa Cell
        out = String[]
        for x in v.items
            x isa Cell && merr("$who: wrong type argument 'cell array'")
            append!(out, _cm_rowsof(x, who))
        end
        return out
    end
    if v isa Real || v isa AbstractMatrix
        a = farr(v)
        isempty(a) && return String[""]
        return String[String([Char(as_index_int(c)) for c in a[i, :]]) for i in 1:size(a, 1)]
    end
    _unsup("$who of a $(mclass(v)) value", "function")
end

function _cm_stack(rows)
    isempty(rows) && return ""
    w = maximum(length, rows)
    (length(rows) == 1 && w == 0) && return ""
    a = zeros(length(rows), w)
    for (i, r) in enumerate(rows)
        a[i, :] = Float64[Int(c) for c in rpad(r, w)]
    end
    length(rows) > 1 ? CharMat(a) : _cm_mk(a)
end

"`[a; b]` (dim 1) and `[a, b]` (dim 2) of char arrays and char matrices (a number among them is refused)."
function _cm_cat(vals, dim)
    parts = Matrix{Float64}[]
    for v in vals
        if !_is_charval(v)
            (v isa AbstractMatrix && isempty(v)) && continue
            _unsup("concatenation of a char matrix with numbers", "function")
        end
        c = _cm_codes(v)
        size(c) == (0, 0) && continue
        push!(parts, c)
    end
    isempty(parts) && return ""
    if dim == 1 && length(unique(size(p, 2) for p in parts)) > 1          # Octave pads the rows with blanks
        w = maximum(size(p, 2) for p in parts)
        parts = [hcat(p, fill(32.0, size(p, 1), w - size(p, 2))) for p in parts]
    end
    o = dim == 1 ? 2 : 1
    if length(unique(size(p, o) for p in parts)) > 1
        what = dim == 1 ? "vertical" : "horizontal"
        q = parts[findfirst(p -> size(p, o) != size(parts[1], o), parts)]
        merr("$what dimensions mismatch ($(size(parts[1], 1))x$(size(parts[1], 2)) vs $(size(q, 1))x$(size(q, 2)))")
    end
    _cm_mk(dim == 1 ? reduce(vcat, parts) : reduce(hcat, parts))
end

function _cm_wrap(name, fn)
    old = get(BUILTINS, name, nothing)
    BUILTINS[name] = function (I, a, nout)
        any(x -> x isa CharMat, a) && return fn(I, a, nout)
        old === nothing && _unsup("unknown function or variable '$name'", "function")
        old(I, a, nout)
    end
end

_WS_CODES = Float64[32, 0, 9, 10, 11, 12, 13]

function _install_charmat!()
    old_char = BUILTINS["char"]
    bi!("char") do I, a, nout
        isempty(a) && return ""
        (length(a) == 1 && a[1] isa AbstractString) && return a[1]
        all(x -> x isa Union{AbstractString,CharMat,Cell,Real,AbstractMatrix}, a) || return old_char(I, a, nout)
        rows = String[]
        for x in a
            append!(rows, _cm_rowsof(x, "char"))
        end
        _cm_stack(rows)
    end
    bi!("strvcat") do I, a, nout
        isempty(a) && return ""
        rows = String[]
        for x in a
            append!(rows, [r for r in _cm_rowsof(x, "strvcat") if r != ""])
        end
        _cm_stack(rows)
    end
    old_cellstr = BUILTINS["cellstr"]
    bi!("cellstr") do I, a, nout
        if length(a) == 1 && a[1] isa CharMat
            items = Any[rstrip(r, ' ') for r in _cm_rows(a[1])]
            return Cell(items, (length(items), 1))
        end
        old_cellstr(I, a, nout)
    end
    _cm_wrap("ischar", (I, a, nout) -> length(a) == 1)
    _cm_wrap("double", (I, a, nout) -> ret(a[1].a))
    _cm_wrap("isnumeric", (I, a, nout) -> false)
    _cm_wrap("isreal", (I, a, nout) -> true)
    _cm_wrap("islogical", (I, a, nout) -> false)
    _cm_wrap("iscell", (I, a, nout) -> false)
    _cm_wrap("iscellstr", (I, a, nout) -> false)
    _cm_wrap("isfloat", (I, a, nout) -> false)
    BUILTINS["ischar"] = let old = BUILTINS["ischar"]
        (I, a, nout) -> (length(a) == 1 && a[1] isa CharMat) ? true : old(I, a, nout)
    end
    _cm_wrap("deblank", function (I, a, nout)
        c = a[1].a
        keep = findall(j -> any(x -> !(x in _WS_CODES), c[:, j]), 1:size(c, 2))
        isempty(keep) && return ""
        _cm_mk(c[:, 1:maximum(keep)])
    end)
    _cm_wrap("strtrim", function (I, a, nout)
        c = a[1].a
        keep = findall(j -> any(x -> !(x in _WS_CODES), c[:, j]), 1:size(c, 2))
        isempty(keep) && return CharMat(c[:, 1:0])
        _cm_mk(c[:, minimum(keep):maximum(keep)])
    end)
    casefn(f) = (I, a, nout) -> _cm_mk(Float64[Int(f(Char(Int(x)))) for x in a[1].a] |> v -> reshape(v, size(a[1].a)))
    _cm_wrap("upper", casefn(uppercase)); _cm_wrap("lower", casefn(lowercase))
    _cm_wrap("toupper", casefn(uppercase)); _cm_wrap("tolower", casefn(lowercase))
    _cm_wrap("transpose", (I, a, nout) -> _cm_mk(permutedims(a[1].a)))
    _cm_wrap("ctranspose", (I, a, nout) -> _cm_mk(permutedims(a[1].a)))
    _cm_wrap("flipud", (I, a, nout) -> _cm_mk(a[1].a[end:-1:1, :]))
    _cm_wrap("fliplr", (I, a, nout) -> _cm_mk(a[1].a[:, end:-1:1]))
    _cm_wrap("strcmp", function (I, a, nout)
        length(a) == 2 || merr("Invalid call to strcmp")
        (_is_charval(a[1]) && _is_charval(a[2])) || _unsup("strcmp of a char matrix with a cell array or a number", "function")
        _cm_codes(a[1]) == _cm_codes(a[2])
    end)
    _cm_wrap("isequal", function (I, a, nout)
        length(a) >= 2 || merr("isequal: at least two arguments")
        all(_is_charval, a) || _unsup("isequal of a char matrix with other values", "function")
        c0 = _cm_codes(a[1])
        all(x -> _cm_codes(x) == c0, a[2:end])
    end)
    _cm_wrap("repmat", function (I, a, nout)
        r, c = _dims(a[2:end])
        _cm_mk(repeat(a[1].a, r, c))
    end)
    old_repmat = BUILTINS["repmat"]
    BUILTINS["repmat"] = function (I, a, nout)
        if length(a) >= 2 && a[1] isa AbstractString && !isempty(a[1])
            r, c = _dims(a[2:end])
            r != 1 && return _cm_mk(repeat(_cm_codes(a[1]), r, c))
        end
        old_repmat(I, a, nout)
    end
    old_strmatch = BUILTINS["strmatch"]
    bi!("strmatch") do I, a, nout
        _nargs(a, 2, 3, "strmatch")
        s, cand = a[1], a[2]
        if s isa Cell        # a cell holding one string is that string (Octave)
            (length(s.items) == 1 && s.items[1] isa AbstractString) || merr("strmatch: a cell array S must contain only one string")
            s = s.items[1]
        end
        if length(a) == 3 && a[3] != "exact"
            _unsup("strmatch with an option other than 'exact'", "function")
        end
        exact = length(a) == 3
        cand isa CharMat || return old_strmatch(I, Any[s, a[2:end]...], nout)
        s isa AbstractString || merr("strmatch: S must be a string or cell array of strings")
        s == "" && merr("strmatch: bsxfun: nonconformant dimensions")
        (exact && s != rstrip(s, [' ', '\0'])) && _unsup("strmatch 'exact' with a pattern that ends in blanks", "function")
        hit = Float64[]
        for (i, row) in enumerate(_cm_rows(cand))
            ok = exact ? rstrip(row, [' ', '\0']) == s : (length(row) >= length(s) && row[1:length(s)] == s)
            ok && push!(hit, Float64(i))
        end
        isempty(hit) ? zeros(0, 0) : ret(reshape(hit, :, 1))
    end
    nothing
end
_install_charmat!()
