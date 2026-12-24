# The cells of an .xlsx workbook: a zip archive of XML files, read with zlib. XLSX.jl does the same and more, but loading it (EzXML, ZipFile,
# Tables, ...) in the middle of a run makes Julia throw away about 20,000 of JDyn's compiled methods; it is the fallback for a workbook this
# reader does not understand (`_XlsxOther`). The rules for the value of a cell are XLSX.jl's (cell.jl, styles.jl, sst.jl).

struct _XlsxOther <: Exception
    why::String
end

# ---------------------------------------------------------------------------------------------------------------------- the archive
mutable struct _ZStream                                # zlib's z_stream
    next_in::Ptr{UInt8}; avail_in::Cuint; total_in::Culong
    next_out::Ptr{UInt8}; avail_out::Cuint; total_out::Culong
    msg::Ptr{UInt8}; state::Ptr{Cvoid}; zalloc::Ptr{Cvoid}; zfree::Ptr{Cvoid}; opaque::Ptr{Cvoid}
    data_type::Cint; adler::Culong; reserved::Culong
    _ZStream() = new(C_NULL, 0, 0, C_NULL, 0, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, 0, 0, 0)
end
"The `size` bytes of a deflated member without zlib's header."
function _zip_inflate(b::Vector{UInt8}, at::Int, n::Int, size::Int)::Vector{UInt8}
    out = Vector{UInt8}(undef, size)
    size == 0 && return out
    z = _ZStream()
    ver = ccall((:zlibVersion, Zlib_jll.libz), Ptr{UInt8}, ())
    ccall((:inflateInit2_, Zlib_jll.libz), Cint, (Ref{_ZStream}, Cint, Ptr{UInt8}, Cint), z, -15, ver, sizeof(_ZStream)) == 0 || throw(_XlsxOther("zlib"))
    rc = GC.@preserve b out begin
        z.next_in = pointer(b, at); z.avail_in = n; z.next_out = pointer(out); z.avail_out = size
        rc = ccall((:inflate, Zlib_jll.libz), Cint, (Ref{_ZStream}, Cint), z, 4)      # Z_FINISH
        ccall((:inflateEnd, Zlib_jll.libz), Cint, (Ref{_ZStream},), z)
        rc
    end
    rc == 1 && z.total_out == size || throw(_XlsxOther("a damaged member of the archive"))
    out
end
_le(b, i, n) = (v = 0; for k in n-1:-1:0; v = v << 8 | Int(b[i+k]); end; v)
"The members of a zip archive: name => (method, compressed size, size, crc, position of the local header)."
function _zip_directory(b::Vector{UInt8})
    e = 0
    for i in length(b)-21:-1:max(1, length(b) - 21 - 65535)
        if b[i] == 0x50 && b[i+1] == 0x4b && b[i+2] == 0x05 && b[i+3] == 0x06; e = i; break; end
    end
    e == 0 && throw(_XlsxOther("not a zip archive"))
    n, at = _le(b, e + 10, 2), _le(b, e + 16, 4) + 1
    (n == 0xffff || at == 0x100000000) && throw(_XlsxOther("a zip64 archive"))
    d = Dict{String,NTuple{5,Int}}()
    for _ in 1:n
        _le(b, at, 4) == 0x02014b50 || throw(_XlsxOther("the directory of the archive"))
        _le(b, at + 8, 2) & 1 == 0 || throw(_XlsxOther("an encrypted archive"))
        nl = _le(b, at + 28, 2)
        name = String(b[at+46:at+45+nl])
        d[lowercase(replace(name, '\\' => '/'))] = (_le(b, at + 10, 2), _le(b, at + 20, 4), _le(b, at + 24, 4), _le(b, at + 16, 4), _le(b, at + 42, 4) + 1)
        at += 46 + nl + _le(b, at + 30, 2) + _le(b, at + 32, 2)
    end
    d
end
function _zip_member(b::Vector{UInt8}, d, name::String)::String
    m = get(d, lowercase(lstrip(name, '/')), nothing)
    m === nothing && throw(_XlsxOther("no member $name"))
    method, nc, n, crc, at = m
    from = at + 30 + _le(b, at + 26, 2) + _le(b, at + 28, 2)
    from + nc - 1 <= length(b) || throw(_XlsxOther("a truncated archive"))
    out = method == 8 ? _zip_inflate(b, from, nc, n) : method == 0 && nc == n ? b[from:from+n-1] : throw(_XlsxOther("compression method $method"))
    c = GC.@preserve out ccall((:crc32, Zlib_jll.libz), Culong, (Culong, Ptr{UInt8}, Cuint), 0, pointer(out), length(out))
    Int(c) == crc || throw(_XlsxOther("a damaged member of the archive"))
    length(out) >= 2 && (out[1:2] == [0xff, 0xfe] || out[1:2] == [0xfe, 0xff]) && throw(_XlsxOther("UTF-16"))
    head = String(out[1:min(200, end)])
    enc = match(r"^\s*(?:\xef\xbb\xbf)?<\?xml[^>]*encoding\s*=\s*[\"']([^\"']+)", head)
    enc === nothing || lowercase(enc.captures[1]) in ("utf-8", "us-ascii", "ascii") || throw(_XlsxOther("encoding $(enc.captures[1])"))
    String(out)
end

# ------------------------------------------------------------------------------------------------------------------------------ XML
function _xml_text(s::AbstractString)::String
    occursin('\r', s) && (s = replace(s, "\r\n" => "\n", '\r' => '\n'))      # XML's line ends
    occursin('&', s) || return String(s)
    replace(s, r"&(#x[0-9A-Fa-f]+|#[0-9]+|\w+);" => m -> begin
        e = m[2:end-1]
        e == "amp" ? "&" : e == "lt" ? "<" : e == "gt" ? ">" : e == "quot" ? "\"" : e == "apos" ? "'" :
            startswith(e, "#x") ? string(Char(parse(UInt32, e[3:end]; base=16))) : startswith(e, "#") ? string(Char(parse(UInt32, e[2:end]))) :
            throw(_XlsxOther("the entity $m"))
    end)
end
"""
A pull parser for the XML of a workbook: `_xml_next!(x)` moves to the next tag and gives `:open`, `:close` or `:end`. `x.name` is the tag's
name without its prefix, `x.empty` tells `<a/>`, `x.text` is the character data before the tag.
"""
mutable struct _Xml
    s::String
    at::Int
    name::SubString{String}
    attrs::SubString{String}
    empty::Bool
    text::String
end
_Xml(s::String) = (e = SubString(s, 1, 0); _Xml(s, 1, e, e, false, ""))
function _xml_next!(x::_Xml)::Symbol
    s = x.s; text = ""
    while true
        i = findnext('<', s, x.at)
        i === nothing && return :end
        i > x.at && (text *= _xml_text(SubString(s, x.at, prevind(s, i))))
        if startswith(SubString(s, i), "<![CDATA[")
            j = findnext("]]>", s, i); j === nothing && throw(_XlsxOther("XML"))
            text *= SubString(s, i + 9, prevind(s, first(j)))
            x.at = last(j) + 1; continue
        elseif startswith(SubString(s, i), "<!--")
            j = findnext("-->", s, i); j === nothing && throw(_XlsxOther("XML"))
            x.at = last(j) + 1; continue
        end
        c = s[i+1]
        c == '!' && throw(_XlsxOther("a document type"))
        # the end of the tag: the first `>` outside quotes
        j = i + 1; q = '\0'
        while true
            j > ncodeunits(s) && throw(_XlsxOther("XML"))
            ch = Char(codeunit(s, j))
            if q != '\0'; ch == q && (q = '\0')
            elseif ch == '"' || ch == '\''; q = ch
            elseif ch == '>'; break
            end
            j += 1
        end
        x.at = j + 1
        c == '?' && continue
        x.text = text
        close = c == '/'
        a = i + (close ? 2 : 1)
        x.empty = !close && codeunit(s, j - 1) == UInt8('/')
        z = x.empty ? j - 1 : j                        # one past the tag's contents
        k = a
        while k < z && !(codeunit(s, k) in (0x20, 0x09, 0x0a, 0x0d)); k += 1; end
        colon = findfirst(==(UInt8(':')), view(codeunits(s), a:k-1))
        x.name = SubString(s, colon === nothing ? a : a + colon, prevind(s, k))
        x.attrs = SubString(s, k, prevind(s, z))
        return close ? :close : :open
    end
end
"The attribute `name` (as written, with its prefix) of the tag, or `nothing`."
function _xml_attr(x::_Xml, name::String)::Union{Nothing,String}
    s = x.attrs; at = 1
    while true
        r = findnext(name, s, at)
        r === nothing && return nothing
        i, j = first(r), last(r) + 1
        at = j
        i > 1 && isspace(s[prevind(s, i)]) || continue
        while j <= ncodeunits(s) && isspace(s[j]); j += 1; end
        j <= ncodeunits(s) && s[j] == '=' || continue
        j += 1
        while j <= ncodeunits(s) && isspace(s[j]); j += 1; end
        q = s[j]; e = findnext(q, s, j + 1)
        e === nothing && throw(_XlsxOther("XML"))
        return _xml_text(SubString(s, j + 1, prevind(s, e)))
    end
end

# ------------------------------------------------------------------------------------------------------------------------ the workbook
struct _XlsxBook
    b::Vector{UInt8}
    dir::Dict{String,NTuple{5,Int}}
    names::Vector{String}
    parts::Vector{String}                              # the member of each sheet
    strings::String                                    # the members of the shared strings and the styles, "" without
    styles::String
end
_xlsx_path(base, target) = startswith(target, "/") ? String(lstrip(target, '/')) : replace(normpath(base * "/" * target), '\\' => '/')
function _xlsx_rels(b, dir, name)
    out = Tuple{String,String,String}[]
    x = _Xml(_zip_member(b, dir, name))
    while (k = _xml_next!(x)) != :end
        k == :open && x.name == "Relationship" && _xml_attr(x, "TargetMode") != "External" &&
            push!(out, (something(_xml_attr(x, "Id"), ""), something(_xml_attr(x, "Type"), ""), something(_xml_attr(x, "Target"), "")))
    end
    out
end
function _xlsx_book(path::AbstractString)::_XlsxBook
    b = read(path); dir = _zip_directory(b)
    rr = _xlsx_rels(b, dir, "_rels/.rels")
    i = findfirst(r -> endswith(r[2], "/officeDocument"), rr)
    i === nothing && throw(_XlsxOther("no workbook"))
    wb = _xlsx_path("", rr[i][3]); wb = String(lstrip(wb, '/'))
    base = dirname(wb)
    rels = _xlsx_rels(b, dir, (isempty(base) ? "" : base * "/") * "_rels/" * basename(wb) * ".rels")
    part(t) = (j = findfirst(r -> endswith(r[2], t), rels); j === nothing ? "" : _xlsx_path(base, rels[j][3]))
    names, parts = String[], String[]
    x = _Xml(_zip_member(b, dir, wb))
    while (k = _xml_next!(x)) != :end
        k == :open && x.name == "sheet" || continue
        m = match(r"\s\w+:id\s*=\s*[\"']([^\"']*)", x.attrs)
        j = m === nothing ? nothing : findfirst(r -> r[1] == m.captures[1], rels)
        j === nothing && throw(_XlsxOther("a sheet without a member"))
        push!(names, something(_xml_attr(x, "name"), "")); push!(parts, _xlsx_path(base, rels[j][3]))
    end
    isempty(names) && throw(_XlsxOther("no sheets"))
    _XlsxBook(b, dir, names, parts, part("/sharedStrings"), part("/styles"))
end

"The shared strings: the text of each `si`, its runs joined, without the phonetic ones."
function _xlsx_strings(B::_XlsxBook)::Vector{String}
    out = String[]
    isempty(B.strings) && return out
    x = _Xml(_zip_member(B.b, B.dir, B.strings))
    io = IOBuffer(); phonetic = false
    while (k = _xml_next!(x)) != :end
        if k == :open
            x.name == "rPh" && !x.empty && (phonetic = true)
            x.name == "si" && x.empty && push!(out, "")
        elseif x.name == "t"
            phonetic || print(io, x.text)
        elseif x.name == "rPh"
            phonetic = false
        elseif x.name == "si"
            push!(out, String(take!(io)))
        end
    end
    out
end
"For each cell style, whether its number format shows a date or a time."
function _xlsx_date_styles(B::_XlsxBook)::Vector{Bool}
    out = Bool[]
    isempty(B.styles) && return out
    x = _Xml(_zip_member(B.b, B.dir, B.styles))
    codes = Dict{Int,String}(); ids = Int[]; inxfs = false
    while (k = _xml_next!(x)) != :end
        x.name == "cellXfs" && (inxfs = k == :open && !x.empty)
        k == :open || continue
        if x.name == "numFmt"
            id = tryparse(Int, something(_xml_attr(x, "numFmtId"), ""))
            id === nothing || (codes[id] = something(_xml_attr(x, "formatCode"), ""))
        elseif x.name == "xf" && inxfs
            push!(ids, something(tryparse(Int, something(_xml_attr(x, "numFmtId"), "0")), 0))
        end
    end
    for id in ids
        push!(out, 14 <= id <= 22 || 45 <= id <= 47 || id > 81 && begin
            haskey(codes, id) || throw(_XlsxOther("the number format $id"))
            code = replace(lowercase(codes[id]), r"\[.{2,}?\]|&quot;.+&quot;|_.|\\.|\*." => "")
            any(c -> occursin(c, code), ("d", "m", "yy", "h", "s", "a/p", "am/pm"))
        end)
    end
    out
end

"""
The cells of sheet `i` as (row, column, value) with value a Float64 (numeric cell), a String (text cell) or `nothing` (an empty cell, a
boolean). Date and time cells are refused. A cell with an error value counts as text (Octave's xlsread puts it in `txt`).
"""
function _xlsx_cells(B::_XlsxBook, i::Int)
    cells = Tuple{Int,Int,Union{Float64,String,Nothing}}[]
    strings = _xlsx_strings(B); dates = _xlsx_date_styles(B)
    x = _Xml(_zip_member(B.b, B.dir, B.parts[i]))
    r, c, ref, t, s, v, found, inside, inline = 0, 0, "", "", "", "", false, false, false
    data = false
    while (k = _xml_next!(x)) != :end
        x.name == "sheetData" && (data = k == :open; k == :close && break; continue)
        data || continue
        if k == :open
            if x.name == "c"
                ref = something(_xml_attr(x, "r"), ""); t = something(_xml_attr(x, "t"), ""); s = something(_xml_attr(x, "s"), "")
                m = match(r"^([A-Z]+)([0-9]+)$", ref)
                m === nothing && throw(_XlsxOther("a cell without its position"))
                c, r = _col_number(m.captures[1]), parse(Int, m.captures[2])
                v = ""; found = false; inside = true; inline = false
            end
            (x.name == "c" && x.empty) || continue
        elseif inside && x.name == "v" && t != "inlineStr"
            found && throw(_XlsxOther("two values in $ref")); found = true
            v = x.text; continue
        elseif inside && x.name == "t" && t == "inlineStr"
            inline || (v = x.text); inline = true; continue                                 # the first run only, as XLSX.jl
        elseif x.name != "c"
            continue
        end
        inside = false
        val = if t == "e"
            "#ERROR"
        elseif isempty(v) || t == "b"
            nothing
        elseif t == "s"
            k0 = tryparse(Int, v)
            k0 !== nothing && 0 <= k0 < length(strings) || throw(_XlsxOther("a shared string"))
            isempty(strings[k0+1]) ? nothing : strings[k0+1]
        elseif t == "" || t == "n"
            k0 = isempty(s) ? -1 : something(tryparse(Int, s), -1)
            isempty(s) || 0 <= k0 < length(dates) || throw(_XlsxOther("a style"))
            k0 >= 0 && dates[k0+1] && throw(XlsxError("a date or time cell ($ref) is not supported: write dates as text such as 1990Q1"))
            y = tryparse(Float64, v)
            y === nothing && throw(_XlsxOther("the number $v"))
            y
        elseif t == "str" || t == "inlineStr"
            v
        else
            throw(_XlsxOther("a cell of type $t"))
        end
        push!(cells, (r, c, val))
    end
    cells
end
