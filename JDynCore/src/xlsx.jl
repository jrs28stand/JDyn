# Spreadsheet data files (.xlsx): Dynare's dseries/src/read/load_xls_file_data.m with the part of Octave's io-package xlsread that it
# uses. Self-contained (a zip reader with an inflate, and regular expressions over the XML of the workbook), so that no package is
# needed. Port of pydyn/xlsread.py.
#
# xlsread(file, sheet, range) returns `num` (the smallest rectangle holding the numeric cells of the range, other cells NaN) and
# `txt` (the text cells, in a rectangle anchored at the top left of the range and as large as the text). load_xls_file_data then
# decides from the shape of `txt` whether the first column holds dates and the first row names. Old binary .xls files are not read
# (Octave's io package does not read them either: "XLS files not supported with Octave! Please use XLSX instead.").

struct XlsxError <: Exception
    msg::String
end
Base.showerror(io::IO, e::XlsxError) = print(io, "XlsxError: ", e.msg)

# ---------------------------------------------------------------------- inflate (RFC 1951)
mutable struct _Bits
    data::Vector{UInt8}
    pos::Int            # next byte
    bitbuf::UInt32
    bitcnt::Int
end

function _getbits(b::_Bits, n::Int)
    while b.bitcnt < n
        b.pos > length(b.data) && throw(XlsxError("the xlsx file is damaged (compressed data end too early)"))
        b.bitbuf |= UInt32(b.data[b.pos]) << b.bitcnt
        b.pos += 1
        b.bitcnt += 8
    end
    v = b.bitbuf & ((UInt32(1) << n) - 1)
    b.bitbuf >>= n
    b.bitcnt -= n
    Int(v)
end

struct _Huff
    count::Vector{Int}     # number of codes of each length 0:15
    symbol::Vector{Int}
end

function _huff(lengths::AbstractVector{Int})
    count = zeros(Int, 16)
    for l in lengths
        count[l+1] += 1
    end
    offs = zeros(Int, 17)             # offs[l+1]: next free place of the codes of length l (0-based place in `symbol`)
    for l in 1:14
        offs[l+2] = offs[l+1] + count[l+1]
    end
    symbol = zeros(Int, length(lengths))
    for (s, l) in enumerate(lengths)
        if l != 0
            symbol[offs[l+1]+1] = s - 1
            offs[l+1] += 1
        end
    end
    _Huff(count, symbol)
end

function _decode(b::_Bits, h::_Huff)
    code = 0; first = 0; index = 0
    for len in 1:15
        code |= _getbits(b, 1)
        cnt = h.count[len+1]
        if code - cnt < first
            return h.symbol[index + (code - first) + 1]
        end
        index += cnt; first += cnt; first <<= 1; code <<= 1
    end
    throw(XlsxError("the xlsx file is damaged (bad Huffman code)"))
end

const _LBASE = (3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258)
const _LEXT = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0)
const _DBASE = (1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577)
const _DEXT = (0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13)

function _inflate_codes!(out::Vector{UInt8}, b::_Bits, lh::_Huff, dh::_Huff)
    while true
        sym = _decode(b, lh)
        if sym < 256
            push!(out, UInt8(sym))
        elseif sym == 256
            return
        else
            sym -= 257
            sym >= 29 && throw(XlsxError("the xlsx file is damaged (bad length symbol)"))
            len = _LBASE[sym+1] + _getbits(b, _LEXT[sym+1])
            ds = _decode(b, dh)
            ds >= 30 && throw(XlsxError("the xlsx file is damaged (bad distance symbol)"))
            dist = _DBASE[ds+1] + _getbits(b, _DEXT[ds+1])
            dist > length(out) && throw(XlsxError("the xlsx file is damaged (distance too far back)"))
            start = length(out) - dist
            for k in 1:len
                push!(out, out[start+k])
            end
        end
    end
end

const _CLORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)

"Inflate raw deflate data."
function _inflate(data::AbstractVector{UInt8}, sizehint::Int=0)
    b = _Bits(Vector{UInt8}(data), 1, UInt32(0), 0)
    out = UInt8[]
    sizehint > 0 && sizehint!(out, sizehint)
    fixed_l = fixed_d = nothing
    while true
        last = _getbits(b, 1)
        typ = _getbits(b, 2)
        if typ == 0
            b.bitbuf = UInt32(0); b.bitcnt = 0
            b.pos + 3 > length(b.data) && throw(XlsxError("the xlsx file is damaged (stored block)"))
            len = Int(b.data[b.pos]) | (Int(b.data[b.pos+1]) << 8)
            b.pos += 4
            b.pos + len - 1 > length(b.data) && throw(XlsxError("the xlsx file is damaged (stored block)"))
            append!(out, @view b.data[b.pos:b.pos+len-1])
            b.pos += len
        elseif typ == 1
            if fixed_l === nothing
                l = zeros(Int, 288)
                l[1:144] .= 8; l[145:256] .= 9; l[257:280] .= 7; l[281:288] .= 8
                fixed_l = _huff(l)
                fixed_d = _huff(fill(5, 30))
            end
            _inflate_codes!(out, b, fixed_l, fixed_d)
        elseif typ == 2
            nlen = _getbits(b, 5) + 257
            ndist = _getbits(b, 5) + 1
            ncode = _getbits(b, 4) + 4
            lengths = zeros(Int, 19)
            for i in 1:ncode
                lengths[_CLORDER[i]+1] = _getbits(b, 3)
            end
            ch = _huff(lengths)
            ll = zeros(Int, nlen + ndist)
            i = 1
            while i <= nlen + ndist
                sym = _decode(b, ch)
                if sym < 16
                    ll[i] = sym; i += 1
                else
                    prev = 0
                    if sym == 16
                        i == 1 && throw(XlsxError("the xlsx file is damaged (repeat with no previous length)"))
                        prev = ll[i-1]; rep = 3 + _getbits(b, 2)
                    elseif sym == 17
                        rep = 3 + _getbits(b, 3)
                    else
                        rep = 11 + _getbits(b, 7)
                    end
                    i + rep - 1 > nlen + ndist && throw(XlsxError("the xlsx file is damaged (too many code lengths)"))
                    for _ in 1:rep
                        ll[i] = prev; i += 1
                    end
                end
            end
            _inflate_codes!(out, b, _huff(ll[1:nlen]), _huff(ll[nlen+1:end]))
        else
            throw(XlsxError("the xlsx file is damaged (bad block type)"))
        end
        last == 1 && break
    end
    out
end

# ---------------------------------------------------------------------- zip
_u16(d, i) = Int(d[i]) | (Int(d[i+1]) << 8)
_u32(d, i) = Int(d[i]) | (Int(d[i+1]) << 8) | (Int(d[i+2]) << 16) | (Int(d[i+3]) << 24)

"The members of a zip file: name => bytes."
function _zip_members(path::AbstractString)
    d = read(path)
    length(d) >= 22 || throw(XlsxError("$path is not an xlsx file (not a zip archive)"))
    e = 0
    for i in length(d)-21:-1:max(1, length(d) - 65557)
        if d[i] == 0x50 && d[i+1] == 0x4b && d[i+2] == 0x05 && d[i+3] == 0x06
            e = i; break
        end
    end
    e == 0 && throw(XlsxError("$path is not an xlsx file (not a zip archive)"))
    n = _u16(d, e + 10)
    off = _u32(d, e + 16)
    (n == 0xffff || off == 0xffffffff) && throw(XlsxError("zip64 archives are not supported"))
    out = Dict{String,Vector{UInt8}}()
    p = off + 1
    for _ in 1:n
        _u32(d, p) == 0x02014b50 || throw(XlsxError("$path is damaged (central directory)"))
        method = _u16(d, p + 10)
        csize = _u32(d, p + 20); usize = _u32(d, p + 24)
        nl = _u16(d, p + 28); el = _u16(d, p + 30); cl = _u16(d, p + 32)
        lo = _u32(d, p + 42)
        name = String(d[p+46:p+45+nl])
        p += 46 + nl + el + cl
        _u32(d, lo + 1) == 0x04034b50 || throw(XlsxError("$path is damaged (local header)"))
        start = lo + 30 + _u16(d, lo + 27) + _u16(d, lo + 29) + 1
        raw = @view d[start:start+csize-1]
        out[name] = method == 0 ? Vector{UInt8}(raw) : method == 8 ? _inflate(raw, usize) :
                    throw(XlsxError("zip member $name uses compression method $method"))
    end
    out
end

# ---------------------------------------------------------------------- XML pieces
function _xml_unescape(s::AbstractString)
    occursin('&', s) || return String(s)
    replace(s, r"&(#x[0-9A-Fa-f]+|#[0-9]+|amp|lt|gt|quot|apos);" => function (m)
        t = m[2:end-1]
        t == "amp" ? "&" : t == "lt" ? "<" : t == "gt" ? ">" : t == "quot" ? "\"" : t == "apos" ? "'" :
        startswith(t, "#x") ? string(Char(parse(Int, t[3:end]; base=16))) : string(Char(parse(Int, t[2:end])))
    end)
end

_xml_attr(attrs::AbstractString, name::AbstractString) = (m = match(Regex("(?:^|\\s)" * name * "\\s*=\\s*\"([^\"]*)\""), attrs); m === nothing ? nothing : _xml_unescape(m.captures[1]))

"The text of a <si> or <is> element (its <t> runs; phonetic runs left out)."
function _xml_text(s::AbstractString)
    s = replace(s, r"<rPh\b.*?</rPh>"s => "")
    io = IOBuffer()
    for m in eachmatch(r"<t\b[^>]*?(?:/>|>(.*?)</t>)"s, s)
        m.captures[1] === nothing || print(io, _xml_unescape(m.captures[1]))
    end
    String(take!(io))
end

function _col_number(s::AbstractString)
    n = 0
    for ch in uppercase(s)
        n = n * 26 + (Int(ch) - 64)
    end
    n
end

function _cell_ref(r::AbstractString)
    m = match(r"^([A-Za-z]+)([0-9]+)$", r)
    m === nothing && throw(XlsxError("cell reference $r cannot be read"))
    parse(Int, m.captures[2]), _col_number(m.captures[1])
end

function _range_bounds(rng::AbstractString)
    m = match(r"^\s*([A-Za-z]+)(\d+)\s*(?::\s*([A-Za-z]+)(\d+))?\s*$", rng)
    m === nothing && throw(XlsxError("xls_range $(repr(rng)) is not a range of cells such as a1:b54"))
    c1, r1 = _col_number(m.captures[1]), parse(Int, m.captures[2])
    c2, r2 = m.captures[3] === nothing ? (c1, r1) : (_col_number(m.captures[3]), parse(Int, m.captures[4]))
    min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2)
end

# number formats that make a numeric cell a date or a time
function _date_format(id::Int, code::Union{Nothing,String})
    code === nothing && return (14 <= id <= 22) || (45 <= id <= 47)
    c = replace(code, r"\"[^\"]*\"" => "", r"\[[^\]]*\]" => "", r"\\." => "", r"_." => "", r"\*." => "")
    occursin(r"[ydhsYDHS]|[mM]{1,5}", c) && !occursin(r"^\s*General\s*$"i, c) && !occursin(r"^[#0?.,%E+\-() ]*$", c)
end

function _date_styles(members)
    haskey(members, "xl/styles.xml") || return Set{Int}()
    s = String(members["xl/styles.xml"])
    codes = Dict{Int,String}()
    for m in eachmatch(r"<numFmt\b([^>]*?)/?>", s)
        id = _xml_attr(m.captures[1], "numFmtId"); fc = _xml_attr(m.captures[1], "formatCode")
        (id === nothing || fc === nothing) && continue
        codes[parse(Int, id)] = fc
    end
    out = Set{Int}()
    cx = match(r"<cellXfs\b[^>]*>(.*?)</cellXfs>"s, s)
    cx === nothing && return out
    k = 0
    for m in eachmatch(r"<xf\b([^>]*?)(?:/>|>.*?</xf>)"s, cx.captures[1])
        id = _xml_attr(m.captures[1], "numFmtId")
        idn = id === nothing ? 0 : parse(Int, id)
        _date_format(idn, get(codes, idn, nothing)) && push!(out, k)
        k += 1
    end
    out
end

function _member(members, name)
    haskey(members, name) || throw(XlsxError("the xlsx file has no $name"))
    String(members[name])
end

"Path of the worksheet XML of a sheet given by number (1-based) or by name."
function _sheet_member(members, sheet)
    wb = _member(members, "xl/workbook.xml")
    rels = _member(members, "xl/_rels/workbook.xml.rels")
    sheets = Tuple{String,String}[]
    for m in eachmatch(r"<sheet\b([^>]*?)/?>", wb)
        nm = _xml_attr(m.captures[1], "name"); rid = _xml_attr(m.captures[1], "r:id")
        (nm === nothing || rid === nothing) && continue
        push!(sheets, (nm, rid))
    end
    names = first.(sheets)
    local idx
    if sheet === nothing || (sheet isa Real && !(sheet isa Bool)) || (sheet isa AbstractString && occursin(r"^\s*[0-9]+\s*$", sheet))
        k = sheet === nothing ? 1 : sheet isa AbstractString ? parse(Int, strip(sheet)) : Int(round(sheet))
        1 <= k <= length(sheets) || throw(XlsxError("xls_sheet $k: the file has $(length(sheets)) sheet(s)"))
        idx = k
    else
        nm = strip(strip(String(sheet)), ['\'', '"'])
        idx = findfirst(==(nm), names)
        idx === nothing && throw(XlsxError("xls_sheet $(repr(nm)) is not a sheet of the file (sheets: $names)"))
    end
    rid = sheets[idx][2]
    target = nothing
    for m in eachmatch(r"<Relationship\b([^>]*?)/?>", rels)
        _xml_attr(m.captures[1], "Id") == rid && (target = _xml_attr(m.captures[1], "Target"))
    end
    target === nothing && throw(XlsxError("the xlsx file has no worksheet for sheet $(names[idx])"))
    startswith(target, "/") ? target[2:end] : "xl/" * target
end

"""
    read_xlsx(path, sheet=nothing, range=nothing) -> (names, data, init)

`load_xls_file_data.m` with Octave's xlsread: the variables' names, the (nobs, nvar) data and the first date as a (frequency, time)
pair (`nothing`: the data have no dates; Dynare then counts from 1Y).
"""
function read_xlsx(path::AbstractString, sheet=nothing, rng=nothing)
    lowercase(splitext(path)[2]) == ".xls" && throw(XlsxError("XLS files are not supported (as in Octave): use XLSX"))
    members = _zip_members(path)
    sheetxml = _member(members, _sheet_member(members, sheet))
    shared = String[]
    if haskey(members, "xl/sharedStrings.xml")
        for m in eachmatch(r"<si\b[^>]*?(?:/>|>(.*?)</si>)"s, String(members["xl/sharedStrings.xml"]))
            push!(shared, m.captures[1] === nothing ? "" : _xml_text(m.captures[1]))
        end
    end
    datestyle = _date_styles(members)
    cells = Tuple{Int,Int,Union{Float64,String,Nothing}}[]
    sd = match(r"<sheetData\b[^>]*?(?:/>|>(.*?)</sheetData>)"s, sheetxml)
    if sd !== nothing && sd.captures[1] !== nothing
        for m in eachmatch(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)"s, sd.captures[1])
            a = m.captures[1]; body = m.captures[2]
            ref = _xml_attr(a, "r")
            ref === nothing && throw(XlsxError("a cell without a reference is not supported"))
            r, c = _cell_ref(ref)
            t = something(_xml_attr(a, "t"), "n")
            val = nothing
            if body !== nothing
                v = match(r"<v\b[^>]*?>(.*?)</v>"s, body)
                if t == "inlineStr"
                    is = match(r"<is\b[^>]*?>(.*?)</is>"s, body)
                    is !== nothing && (val = _xml_text(is.captures[1]))
                elseif v !== nothing
                    vs = _xml_unescape(v.captures[1])
                    if t == "s"
                        k = parse(Int, strip(vs))
                        0 <= k < length(shared) || throw(XlsxError("the xlsx file is damaged (shared string $k)"))
                        val = shared[k+1]
                    elseif t == "str" || t == "e"
                        val = vs
                    elseif t == "b"
                        val = nothing
                    elseif t == "d"
                        throw(XlsxError("a date or time cell ($ref) is not supported: write dates as text such as 1990Q1"))
                    else
                        val = parse(Float64, strip(vs))
                        s = _xml_attr(a, "s")
                        s !== nothing && parse(Int, s) in datestyle &&
                            throw(XlsxError("a date or time cell ($ref) is not supported: write dates as text such as 1990Q1"))
                    end
                end
            end
            push!(cells, (r, c, val))
        end
    end
    if rng === nothing || isempty(strip(strip(String(rng)), ['\'', '"']))
        isempty(cells) && return String[], zeros(0, 0), nothing
        r1 = minimum(first, cells); r2 = maximum(first, cells)
        c1 = minimum(x -> x[2], cells); c2 = maximum(x -> x[2], cells)
    else
        r1, c1, r2, c2 = _range_bounds(strip(String(rng), ['\'', '"']))
    end
    nr, nc = r2 - r1 + 1, c2 - c1 + 1
    num = fill(NaN, nr, nc); isnum = falses(nr, nc)
    txt = fill("", nr, nc); istext = falses(nr, nc)
    for (r, c, v) in cells
        (r1 <= r <= r2 && c1 <= c <= c2 && v !== nothing) || continue
        i, j = r - r1 + 1, c - c1 + 1
        if v isa Float64
            num[i, j] = v; isnum[i, j] = true
        elseif v != ""
            txt[i, j] = v; istext[i, j] = true
        end
    end
    nzr = findall(vec(any(isnum; dims=2))); nzc = findall(vec(any(isnum; dims=1)))
    nummat = isempty(nzr) ? zeros(0, 0) : num[nzr[1]:nzr[end], nzc[1]:nzc[end]]
    tr = findall(vec(any(istext; dims=2))); tc = findall(vec(any(istext; dims=1)))
    t1, t2 = isempty(tr) ? (0, 0) : (tr[end], tc[end])
    n2 = size(nummat, 2)
    local notime, noname
    if t1 == 0 && t2 == 0
        notime, noname = true, true
    elseif t2 == 1 && t1 >= t2 && n2 != t2
        notime, noname = false, true
    elseif t2 == 1 && t1 >= t2 && n2 == t2
        notime, noname = true, false
    elseif t1 == 1 && t2 >= t1
        notime, noname = true, false
    else
        notime, noname = false, false
    end
    init = nothing
    if !notime
        first_date = txt[1, 1] != "" ? txt[1, 1] : (t1 > 1 ? txt[2, 1] : "")
        d = string2date(String(first_date))
        d === nothing && throw(XlsxError("load_xls_file_data: I am not able to read the dates!"))
        init = d
    end
    if !noname
        names = [String(strip(x)) for x in (notime ? txt[1, 1:t2] : txt[1, 2:t2])]
        length(names) == n2 || throw(XlsxError("the header names do not match the numeric columns"))
    else
        names = ["Variable_$i" for i in 1:n2]
    end
    names, nummat, init
end

"The variables of an .xlsx file as a name => column table (what `load_data` reads)."
function read_xlsx_table(path::AbstractString, sheet=nothing, rng=nothing)
    names, data, _ = read_xlsx(path, sheet, rng)
    Dict{String,Vector{Float64}}(String(n) => data[:, j] for (j, n) in enumerate(names))
end
