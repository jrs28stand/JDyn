# Spreadsheet data files (.xlsx): Dynare's dseries/src/read/load_xls_file_data.m with the part of Octave's io-package xlsread that it
# uses. The cells are read by xlsx_cells.jl, or by XLSX.jl where that does not understand the workbook; what is left here is xlsread's selection
# of the cells (sheet by number or name, range) and load_xls_file_data's reading of the layout. Port of pydyn/xlsread.py.
#
# xlsread(file, sheet, range) returns `num` (the smallest rectangle holding the numeric cells of the range, other cells NaN) and
# `txt` (the text cells, in a rectangle anchored at the top left of the range and as large as the text). load_xls_file_data then
# decides from the shape of `txt` whether the first column holds dates and the first row names. Old binary .xls files are not read
# (Octave's io package does not read them either: "XLS files not supported with Octave! Please use XLSX instead.").

# XLSX.jl is loaded by the first spreadsheet that needs it. Its versions from 0.11 on load Colors.jl and FixedPointNumbers.jl, whose
# methods make Julia discard thousands of JDyn's compiled ones (the next model then took 40 s), so Project.toml holds it at 0.10. The functions
# below reach it through `_XLSX[]`, in the world after the load (`Base.invokelatest` in `read_xlsx`).
const _XLSX = Ref{Union{Module,Nothing}}(nothing)
function _load_xlsx!()
    _XLSX[] === nothing && (_XLSX[] = Base.require(@__MODULE__, :XLSX))
    nothing
end

struct XlsxError <: Exception
    msg::String
end
Base.showerror(io::IO, e::XlsxError) = print(io, "XlsxError: ", e.msg)

function _col_number(s::AbstractString)
    n = 0
    for ch in uppercase(s)
        n = n * 26 + (Int(ch) - 64)
    end
    n
end

function _range_bounds(rng::AbstractString)
    m = match(r"^\s*([A-Za-z]+)(\d+)\s*(?::\s*([A-Za-z]+)(\d+))?\s*$", rng)
    m === nothing && throw(XlsxError("xls_range $(repr(rng)) is not a range of cells such as a1:b54"))
    c1, r1 = _col_number(m.captures[1]), parse(Int, m.captures[2])
    c2, r2 = m.captures[3] === nothing ? (c1, r1) : (_col_number(m.captures[3]), parse(Int, m.captures[4]))
    min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2)
end

"The position among `names` of the sheet given by number (1-based) or by name."
function _xlsx_sheet(names::Vector{String}, sheet)::Int
    local idx
    if sheet === nothing || (sheet isa Real && !(sheet isa Bool)) || (sheet isa AbstractString && occursin(r"^\s*[0-9]+\s*$", sheet))
        k = sheet === nothing ? 1 : sheet isa AbstractString ? parse(Int, strip(sheet)) : Int(round(sheet))
        1 <= k <= length(names) || throw(XlsxError("xls_sheet $k: the file has $(length(names)) sheet(s)"))
        idx = k
    else
        nm = strip(strip(String(sheet)), ['\'', '"'])
        idx = findfirst(==(nm), names)
        idx === nothing && throw(XlsxError("xls_sheet $(repr(nm)) is not a sheet of the file (sheets: $names)"))
    end
    idx
end

"""
The cells of a worksheet as (row, column, value) with value a Float64 (numeric cell), a String (text cell) or `nothing` (an empty
cell, a boolean). Date and time cells are refused. A cell with an error value counts as text (Octave's xlsread puts it in `txt`).
"""
function _xlsx_jl_cells(ws)
    XLSX = _XLSX[]::Module
    cells = Tuple{Int,Int,Union{Float64,String,Nothing}}[]
    for row in XLSX.eachrow(ws)
        r = XLSX.row_number(row)
        for cell in values(row.rowcells)
            c = XLSX.column_number(cell)
            val = nothing
            if XLSX.iserror(cell)
                val = "#ERROR"
            else
                x = XLSX.getdata(ws, cell)
                if x isa Real && !(x isa Bool)
                    val = Float64(x)
                elseif x isa AbstractString
                    val = String(x)
                elseif x isa XLSX.Dates.TimeType
                    throw(XlsxError("a date or time cell ($(cell.ref)) is not supported: write dates as text such as 1990Q1"))
                end
            end
            push!(cells, (r, c, val))
        end
    end
    cells
end

function _xlsx_jl_cells(path::AbstractString, sheet)
    _load_xlsx!()
    xf = try
        Base.invokelatest(_XLSX[].readxlsx, path)
    catch e
        e isa InterruptException && rethrow()
        throw(XlsxError("$path is not a readable xlsx file ($(first(split(sprint(showerror, e), '\n'))))"))
    end
    try
        names = String.(Base.invokelatest(_XLSX[].sheetnames, xf))
        Base.invokelatest(_xlsx_jl_cells, Base.invokelatest(getindex, xf, names[_xlsx_sheet(names, sheet)]))
    catch e
        e isa XlsxError && rethrow()
        e isa InterruptException && rethrow()
        throw(XlsxError("the xlsx file is damaged ($(first(split(sprint(showerror, e), '\n'))))"))
    end
end

"""
    read_xlsx(path, sheet=nothing, range=nothing) -> (names, data, init)

`load_xls_file_data.m` with Octave's xlsread: the variables' names, the (nobs, nvar) data and the first date as a (frequency, time)
pair (`nothing`: the data have no dates; Dynare then counts from 1Y). `warn`: say, once per run and file, that dated rows without numbers at the end are not read (for the callers
that read the data, not for those that want the date).
"""
function read_xlsx(path::AbstractString, sheet=nothing, rng=nothing; warn::Bool=false)
    names, data, init, dropped = _read_xlsx(path, sheet, rng)
    warn && dropped !== nothing && _first_time("xls-rows " * abspath(path)) && _warn_dropped_rows(path, dropped...)
    names, data, init
end
function _warn_dropped_rows(path, rows::Int, first_, last_)
    what = rows > 1 ? "the last $rows rows of the sheet have a date ($first_ to $last_) but no numbers, and are" : "the last row of the sheet has a date ($first_) but no numbers, and is"
    @warn "data file $(basename(path)): $what not read (Dynare does the same: MATLAB's xlsread cuts them off). The sample ends before $first_. If these periods are meant as missing " *
          "observations, for example to forecast, do one of these: (1) to decompose a forecast, leave the file as it is and write `options_.shock_decomp.forecast_periods = $rows;` before " *
          "shock_decomposition (JDyn and pydyn only); (2) save the sheet as a .csv file and use it as the datafile: such rows are kept there (for Dynare under Octave write NaN in the " *
          "empty cells, which it otherwise reads as zeros); (3) add a column of numbers to the sheet that is filled in every row, for example a column `row` with 1, 2, 3, ...: Excel files " *
          "with it are read to the end, in Dynare too. The text NaN in the cells and the option xls_range do not help. If you do not need the rows, delete $(rows > 1 ? "them" : "it"). " *
          "See docs/FORECAST_DECOMPOSITIONS.md."
end
"`(names, data, init, dropped)`: `dropped` is nothing, or the number of dated rows after the last number with the first and last date."
function _read_xlsx(path::AbstractString, sheet, rng)
    lowercase(splitext(path)[2]) == ".xls" && throw(XlsxError("XLS files are not supported (as in Octave): use XLSX"))
    isfile(path) || throw(XlsxError("$path not found"))
    cells = try
        B = _xlsx_book(path)
        _xlsx_cells(B, _xlsx_sheet(B.names, sheet))
    catch e
        e isa Union{XlsxError,InterruptException} && rethrow()
        _xlsx_jl_cells(path, sheet)                    # a workbook that JDyn's own reader (xlsx_cells.jl) does not understand
    end
    if rng === nothing || isempty(strip(strip(String(rng)), ['\'', '"']))
        isempty(cells) && return String[], zeros(0, 0), nothing, nothing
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
    after = isempty(nzr) ? nr : nzr[end]                            # the rows below the last number
    dated = init === nothing ? String[] : [String(strip(txt[i, 1])) for i in after+1:nr if isstringdate(String(strip(txt[i, 1])))]
    names, nummat, init, isempty(dated) ? nothing : (length(dated), first(dated), last(dated))
end

"""
    write_xlsx_sheet(path, sheet, rows)

Write `rows` (vectors of numbers and strings; `nothing` or NaN: an empty cell) to the only sheet of a new .xlsx file, from cell A1 on.
"""
function write_xlsx_sheet(path::AbstractString, sheet::AbstractString, rows::AbstractVector)
    _load_xlsx!()
    isfile(path) && rm(path)
    Base.invokelatest(_write_xlsx_sheet, _XLSX[], String(path), String(sheet), rows)
    path
end
function _write_xlsx_sheet(X, path::String, sheet::String, rows)
    X.openxlsx(path; mode="w") do xf
        s = xf[1]
        X.rename!(s, sheet)
        for (i, row) in enumerate(rows), (j, v) in enumerate(row)
            (v === nothing || (v isa Real && isnan(v))) || (s[i, j] = v)
        end
    end
end

"The cells of sheet `Regimes` of a file of `occbin_write_regimes!`."
_occ_sheet(path) = (_load_xlsx!(); X = _XLSX[]; Base.invokelatest(() -> X.readxlsx(path)["Regimes"][:]))

"The variables of an .xlsx file as a name => column table (what `load_data` reads)."
function read_xlsx_table(path::AbstractString, sheet=nothing, rng=nothing)
    names, data, _ = read_xlsx(path, sheet, rng; warn=true)
    Dict{String,Vector{Float64}}(String(n) => data[:, j] for (j, n) in enumerate(names))
end

"""
    write_xlsx(path, ["sheet" => cells, ...])

`xlswrite (path, cells, sheet)` for each sheet: `cells` is a matrix of numbers, strings and `missing` (an empty cell), written from A1. An existing file keeps
its other sheets.
"""
function write_xlsx(path::AbstractString, sheets)
    for (nm, _) in sheets
        length(nm) <= 31 || throw(XlsxError("the sheet name $nm is longer than Excel's 31 characters"))
    end
    _load_xlsx!()
    Base.invokelatest(_write_xlsx, _XLSX[], path, sheets)
    path
end
function _write_xlsx(X::Module, path, sheets)
    new = !isfile(path)
    X.openxlsx(path, mode=new ? "w" : "rw") do book
        for (i, (nm, cells)) in enumerate(sheets)
            sh = if new && i == 1
                X.rename!(book[1], nm)
                book[1]
            elseif nm in X.sheetnames(book)
                old = book[nm]
                for c in X.get_dimension(old)                  # an older table of the same name
                    old[c] = missing
                end
                old
            else
                X.addsheet!(book, nm)
            end
            for c in axes(cells, 2), r in axes(cells, 1)
                v = cells[r, c]
                v === missing || (sh[r, c] = v isa AbstractString ? String(v) : Float64(v))
            end
        end
    end
    nothing
end
