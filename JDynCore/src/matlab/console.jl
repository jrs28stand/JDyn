# Console output of the MATLAB lines of a .mod file: disp, display, fprintf, printf, puts, fputs, fdisp, dprintf, skipline and warning. They print while
# `dynare()` runs the file; `JDyn.load` only reads it and prints nothing. `JDyn.console_output!(false)` turns the output off.
# Numbers are shown in Octave's short format, near enough for reading; strings and fprintf / sprintf formats are exact. Not shown: the value of a statement
# without a semicolon, and what `evalc` or `diary` would capture.

const _CONSOLE = Ref(true)
"`console_output!(on)`: whether `dynare()` prints what the MATLAB lines of a .mod file display (disp, fprintf, warning, ...). On by default."
console_output!(on::Bool) = (_CONSOLE[] = on; nothing)
_console_on() = _CONSOLE[] && ALLOW_RANDOM[]
_console(text::AbstractString; io::IO=stdout) = _console_on() ? (print(io, text); flush(io); nothing) : nothing

_shortint(x) = abs(x) < 1e15 ? string(BigInt(x)) : _cfmt("%.4e", x)
function _shortnum(x::Float64)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    x == round(x) && return abs(x) < 99999.5 || abs(x) < 1e15 ? _shortint(x) : _cfmt("%.4e", x)
    0.01 <= abs(x) < 99999.5 || return _cfmt("%.4e", x)
    d = Int(floor(log10(abs(x)))) + 1
    _cfmt("%." * string(d > 0 ? max(5 - d, 1) : 5 - d) * "f", x)
end
"The text of `disp(v)`, with the line end."
function _disptext(v)::String
    v isa AbstractString && return v * "\n"
    v isa CharMat && return join(String(Char.(Int.(r))) * "\n" for r in eachrow(v.a))
    v isa Bool && return v ? "1\n" : "0\n"
    v isa Complex && return string(_shortnum(Float64(real(v))), imag(v) < 0 ? " - " : " + ", _shortnum(abs(Float64(imag(v)))), "i\n")
    v isa Real && return _shortnum(Float64(v)) * "\n"
    v isa Cell && return "{$(join(v.shape, "x")) cell}\n"
    v isa MStruct && return "  1x1 struct with fields: $(join(keys(v), ", "))\n"
    v isa MDates && return join([date2string(t, v.freq) for t in v.time], " ") * "\n"
    v isa AbstractArray && eltype(v) <: Real && ndims(v) <= 2 || return "<$(replace(string(nameof(typeof(v))), r"^M(?=[A-Z])" => ""))>\n"
    A = Float64.(v isa AbstractVector ? reshape(v, :, 1) : v)
    isempty(A) && return ""
    f = filter(isfinite, vec(A))
    cell = if all(x -> x == round(x), f)
        w = maximum(length(_shortint(x)) for x in f; init=1) + 3
        x -> lpad(isfinite(x) ? _shortint(x) : _shortnum(x), w)
    else
        dg(x) = x == 0 ? 0 : Int(floor(log10(x))) + 1
        a, b = dg(maximum(abs, f)), dg(minimum(abs, f))
        rd(d) = d > 0 ? max(5 - d, 1) : d < 0 ? 5 - d : 4
        ld, r = max(a, b, 1), min(max(rd(a), rd(b)), 9)
        w = ld + r + 4
        ld + r + 2 >= 10 ? (x -> lpad(isfinite(x) ? _cfmt("%.4e", x) : _shortnum(x), 13)) : (x -> lpad(isfinite(x) ? _cfmt("%.$(r)f", x) : _shortnum(x), w))
    end
    join(join(cell(x) for x in row) * "\n" for row in eachrow(A))
end

function _disp_fn(I, argnodes, sc, nout)
    a = ev_arglist(I, argnodes, sc)
    isempty(a) && merr("Invalid call to disp")
    nout > 0 && return Any[_disptext(a[1])]
    _console_on() && _console(_disptext(a[1]))
    Any[]
end
function _display_fn(I, argnodes, sc, nout)
    nout > 0 && throw(Unsupported("output of a display or timing function", "display"))
    a = ev_arglist(I, argnodes, sc)
    (_console_on() && !isempty(a)) || return Any[]
    t = _disptext(a[1])
    name = argnodes[1] isa Id ? argnodes[1].name : ""
    _console(isempty(name) ? t : count('\n', t) == 1 ? "$name = $(lstrip(t))" : "$name =\n\n$t\n")
    Any[]
end
# fprintf([fid,] template, ...), printf(template, ...): fid 1 the console, 2 the error stream, from 3 on a file opened with fopen
function _printf_fn(I, argnodes, sc, nout, fids::Bool)
    a = ev_arglist(I, argnodes, sc)
    isempty(a) && merr("Invalid call to fprintf")
    io = stdout
    if fids && !(a[1] isa AbstractString) && (length(a) > 1 || !isempty(FOPEN))
        v = a[1] isa AbstractArray && length(a[1]) == 1 ? a[1][1] : a[1]
        v isa Real && !(v isa Bool) && v == round(v) || merr("fprintf: invalid stream number")
        fid = Int(v)
        io = fid == 1 ? stdout : fid == 2 ? stderr : get(FOPEN, fid, nothing)
        io === nothing && merr("fprintf: invalid stream number = $fid")
        a = a[2:end]
        isempty(a) && merr("fprintf: format TEMPLATE must be a string")
    end
    text = a[1] isa AbstractString ? BUILTINS["sprintf"](I, a, 1) : _disptext(a[1])
    if io === stdout || io === stderr
        _console(text; io=io)
    else
        write(io, text); flush(io)
    end
    nout > 0 ? Any[Float64(ncodeunits(text))] : Any[]
end
lazy!(_disp_fn, "disp")
lazy!(_display_fn, "display")
lazy!((I, n, sc, nout) -> _printf_fn(I, n, sc, nout, true), "fprintf")
lazy!((I, n, sc, nout) -> _printf_fn(I, n, sc, nout, false), "printf")
lazy!((I, n, sc, nout) -> begin                                       # fdisp(fid, x)
    a = ev_arglist(I, n, sc)
    length(a) == 2 || merr("Invalid call to fdisp")
    _console(_disptext(a[2]); io=a[1] == 2 ? stderr : stdout)
    Any[]
end, "fdisp")
lazy!((I, n, sc, nout) -> begin                                       # dprintf.m: disp(sprintf(...))
    a = ev_arglist(I, n, sc)
    isempty(a) || _console(BUILTINS["sprintf"](I, a, 1) * "\n")
    Any[]
end, "dprintf")
lazy!((I, n, sc, nout) -> begin                                       # skipline.m
    a = ev_arglist(I, n, sc)
    _console("\n"^(isempty(a) ? 1 : max(as_index_int(a[1], "skipline"), 0)))
    Any[]
end, "skipline")
lazy!((I, n, sc, nout) -> begin
    a = ev_arglist(I, n, sc)
    fid = length(a) == 2 ? a[1] : 1.0
    isempty(a) || !(fid in (1, 2)) || !(a[end] isa AbstractString) || _console(a[end]; io=fid == 2 ? stderr : stdout)
    Any[]
end, "puts", "fputs")

# warning([id,] template, ...), warning(state [, id]). A message is shown as a Julia warning; `warning off` (all, or one identifier) silences.
const _WARNINGS_OFF = Set{String}()
function _warning_state!(state::AbstractString, id::AbstractString)
    if state == "off"
        push!(_WARNINGS_OFF, id)
    else
        id == "all" ? empty!(_WARNINGS_OFF) : delete!(_WARNINGS_OFF, id)
    end
    nothing
end
const _WARNING_ID = r"^[A-Za-z][\w-]*(:[\w-]+)+$"
function _warning_fn(I, argnodes, sc, nout)
    nout > 0 && throw(Unsupported("output of a display or timing function", "display"))
    a = ev_arglist(I, argnodes, sc)
    (isempty(a) || !(a[1] isa AbstractString)) && return Any[]
    if a[1] in ("on", "off", "error", "query")
        a[1] == "query" || _warning_state!(a[1], length(a) > 1 && a[2] isa AbstractString ? a[2] : "all")
        return Any[]
    end
    id = ""
    if length(a) > 1 && a[2] isa AbstractString && occursin(_WARNING_ID, a[1])
        id = String(a[1]); a = a[2:end]
    end
    (_console_on() && !("all" in _WARNINGS_OFF) && !(id in _WARNINGS_OFF)) || return Any[]
    text = chomp(BUILTINS["sprintf"](I, a, 1))
    isempty(text) || @warn text _module = nothing _file = nothing _line = nothing _group = :mod _id = :mod
    Any[]
end
lazy!(_warning_fn, "warning")
"`disp text` and `warning off`, written as commands."
function _console_command(I, name, args)
    words = String[strip(x, ['\'', '"']) for x in args]
    if name == "disp"
        isempty(words) || _console(words[1] * "\n")
    elseif !isempty(words)
        words[1] in ("on", "off", "error") && _warning_state!(words[1], length(words) > 1 ? words[2] : "all")
    end
    nothing
end
