# Data inputs: .xlsx data files (Dynare's load_xls_file_data.m with Octave's xlsread; src/xlsx.jl; values as pydyn's reader gives them,
# which agreed with Octave on the Dynare test files), xls_sheet / xls_range, and the `data` command with series=<dseries>.
using Test
import JDyn
const _DI = joinpath(@__DIR__, "data", "datainputs")

@testset "xlsx reader" begin
    f = joinpath(_DI, "small.xlsx")
    n, d, init = JDyn.read_xlsx(f)                               # first sheet, no dates
    @test n == ["a", "b"] && size(d) == (5, 2) && init === nothing && d[2, :] == [1.5, -1.25]
    n, d, init = JDyn.read_xlsx(f, 2, "a1:c5")                  # dates in the first column, an empty corner cell
    @test n == ["x", "y"] && size(d) == (4, 2) && init == JDyn.string2date("1999Q4") && d[4, :] ≈ [13.0, 0.3]
    n, d, init = JDyn.read_xlsx(f, "Zwei", "a1:c3")             # sheet by name; range of the first rows
    @test n == ["x", "y"] && size(d) == (2, 2) && init == JDyn.string2date("1999Q4")
    n, d, init = JDyn.read_xlsx(f, "Zwei", "b2:c5")             # no text: names Variable_i
    @test n == ["Variable_1", "Variable_2"] && size(d) == (4, 2) && init === nothing
    n, d, init = JDyn.read_xlsx(f, "Spalte")                    # one column with its name
    @test n == ["only"] && vec(d) == [0.0, 1.0, 2.0] && init === nothing
    n, d, init = JDyn.read_xlsx(f, "OhneNamen")
    @test n == ["Variable_1", "Variable_2"] && d[:, 2] == [0.0, 2.0, 4.0, 6.0]
    @test_throws JDyn.XlsxError JDyn.read_xlsx(f, "Zwei")      # a stray text cell makes the header/dates layout unreadable, as in Dynare
    @test_throws JDyn.XlsxError JDyn.read_xlsx(f, "Datum")     # a date-typed cell is not read
    @test_throws JDyn.XlsxError JDyn.read_xlsx(f, "Nope")
    @test_throws JDyn.XlsxError JDyn.read_xlsx(f, 9)
    @test_throws JDyn.XlsxError JDyn.read_xlsx(f, 1, "zz")
    @test_throws JDyn.XlsxError JDyn.read_xlsx(joinpath(_DI, "old.xls"))
    # the files of Dynare's tests (sums and end points as pydyn's reader gives them)
    n, d, init = JDyn.read_xlsx(joinpath(_DI, "data_uav.xlsx"), "Tabelle1", "a1:b54")
    @test n == ["log_nn"] && size(d) == (53, 1) && init == JDyn.string2date("1950Q1") && sum(d) ≈ -2.472977518618893 && d[end] ≈ -0.008084390802593546
    n, d, init = JDyn.read_xlsx(joinpath(_DI, "data_uav.xlsx"), "Tabelle1", "b1:b54")
    @test n == ["log_nn"] && size(d) == (53, 1) && init === nothing
    n, d, init = JDyn.read_xlsx(joinpath(_DI, "data_ca1_xls.xlsx"), 1, "")
    @test n == ["y_obs", "pie_obs", "R_obs", "de", "dq"] && size(d) == (86, 5) && init === nothing && sum(d) ≈ 1191.3861850936603
end

@testset "xlsx reader: XLSX.jl agrees with the former hand-written reader" begin
    # xlsx_old_reader.tsv: what the former reader (zip, inflate and regular expressions over the XML; removed when XLSX.jl was
    # adopted) returned for every sheet 1:12 of the three spreadsheets of the repository, whole and with the ranges a1:c5 and b2:d9:
    # names, size, first date and the doubles as bit patterns (or the refusal message).
    n_ok = n_err = 0
    for line in eachline(joinpath(_DI, "xlsx_old_reader.tsv"))
        f = split(line, '\t')
        file, sheet, rng = split(f[1], '|')
        rng = rng == "nothing" ? nothing : String(rng)
        path = joinpath(_DI, file)
        if f[2] == "ERR"
            e = try JDyn.read_xlsx(path, parse(Int, sheet), rng); nothing catch err; err end
            @test e isa JDyn.XlsxError && e.msg == f[3]
            n_err += 1
        else
            n, d, init = JDyn.read_xlsx(path, parse(Int, sheet), rng)
            nr, nc = parse.(Int, split(f[4], 'x'))
            bits = isempty(f[6]) ? UInt64[] : parse.(UInt64, split(f[6], ','); base=16)
            @test join(n, ";") == f[3] && size(d) == (nr, nc) && reinterpret(UInt64, vec(d)) == bits
            @test (f[5] == "nothing" ? init === nothing : init == JDyn.string2date(f[5]))
            n_ok += 1
        end
    end
    @test n_ok >= 10 && n_err >= 50
end

@testset "load_data of a spreadsheet" begin
    p = joinpath(_DI, "data_ca1_xls.xlsx")
    X = JDyn.load_data(p, ["R_obs", "y_obs"])
    @test size(X) == (86, 2) && X[1, :] == [20.0, 0.928467646476]
    X = JDyn.load_data(joinpath(_DI, "data_uav"), ["log_nn"]; xls_sheet="Tabelle1", xls_range="a1:b54")   # extension optional
    @test size(X) == (53, 1)
    @test_throws JDyn.EstimationError JDyn.load_data(p, ["R_obs", "nope"])
    @test_throws JDyn.EstimationError JDyn.load_data(joinpath(_DI, "old.xls"), ["a"])
end

@testset "data command: series and spreadsheets" begin
    sc = (vars=Dict{String,Any}(),)
    ds = JDyn.MDseries()
    ds.data = [1.0 10.0; 2.0 20.0; 3.0 30.0; 4.0 40.0; 5.0 50.0]; ds.name = ["a", "b"]; ds.tex = ["a", "b"]; ds.ops = ["", ""]
    ds.dates = JDyn.MDates(4, [8001.0 + k for k in 0:4])       # quarters from 2000Q1
    sc.vars["ts"] = ds; sc.vars["notds"] = 3.0
    mk(state) = (state=state, options_=JDyn.MStruct(), model=(mod_dir=_DI, session=(sc=sc,)))
    kw = Dict{Symbol,Any}()
    JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "ts", "first_obs" => "2000Q3", "last_obs" => "2001Q1"))), kw)
    @test kw[:first_obs] == 3 && kw[:nobs] == 3 && kw[:data]["b"] == [10.0, 20.0, 30.0, 40.0, 50.0]
    kw = Dict{Symbol,Any}(:nobs => 99)
    JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "ts", "nobs" => 4))), kw)
    @test kw[:first_obs] == 1 && kw[:nobs] == 4
    @test_throws JDyn.EstimationError JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "ts", "first_obs" => "2000Q3", "nobs" => 4))), Dict{Symbol,Any}())   # past the end
    # series + datafile option: refused by default; in Octave mode Dynare's behaviour (the datafile wins, the series is ignored)
    @test_throws JDyn.EstimationError JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "ts"))), Dict{Symbol,Any}(:datafile => "x.csv"))
    let kwd = Dict{Symbol,Any}(:datafile => "x.csv"), prev = JDyn.JDynCore._OCTAVE_EXACT[]
        try
            JDyn.set_octave_exact!(true)
            if JDyn.octave_exact()          # needs the reference LAPACK, as every Octave-mode test
                JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "ts"))), kwd)
                @test kwd[:datafile] == "x.csv" && !haskey(kwd, :data)
            end
        finally
            JDyn.set_octave_exact!(prev)
        end
    end
    @test_throws JDyn.EstimationError JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "nothere"))), Dict{Symbol,Any}())
    @test_throws JDyn.EstimationError JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "notds"))), Dict{Symbol,Any}())
    @test_throws JDyn.EstimationError JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("series" => "ts", "first_obs" => "2000Y"))), Dict{Symbol,Any}())   # other frequency
    # a spreadsheet with dates: first_obs as a date counts from the date of the first row
    kw = Dict{Symbol,Any}()
    JDyn._apply_dataset!(mk(Dict{Symbol,Any}(:dataset => Dict{String,Any}("file" => "data_uav.xlsx", "xls_sheet" => "Tabelle1", "xls_range" => "a1:b54", "first_obs" => "1951Q1", "nobs" => 8))), kw)
    @test kw[:first_obs] == 5 && kw[:nobs] == 8 && kw[:xls_sheet] == "Tabelle1" && kw[:xls_range] == "a1:b54"
end

@testset "calib_smoother on a dseries (data(series=...)) equals the file with first_obs/nobs" begin
    dir = mktempdir()
    for f in ("fs2000_calib_dseries.mod", "fsdat_simul.m")
        cp(joinpath(_DI, f), joinpath(dir, f))
    end
    mod = read(joinpath(dir, "fs2000_calib_dseries.mod"), String)
    head = mod[1:first(findfirst("fsdata = dseries", mod))-1]
    write(joinpath(dir, "viafile.mod"), head * "calib_smoother(datafile='fsdat_simul', first_obs=41, nobs=84, filtered_vars, filter_step_ahead = [3:4]) m P c e W R k d n l y dA;\n")
    ws1 = cd(() -> JDyn.dynare(joinpath(dir, "fs2000_calib_dseries.mod"); plots=false), dir)
    ws2 = cd(() -> JDyn.dynare(joinpath(dir, "viafile.mod"); plots=false), dir)
    for v in (:k, :P, :dA)
        @test ws1.oo_.SmoothedVariables[v] == ws2.oo_.SmoothedVariables[v]
    end
    @test length(ws1.oo_.SmoothedVariables.k) == 84
end

@testset "heteroskedastic_shocks periods given as dates" begin
    dir = mktempdir()
    for f in ("fs2000_het_dates.mod", "fs2000_het_model.inc")
        cp(joinpath(_DI, f), joinpath(dir, f))
    end
    m = cd(() -> JDyn.load(joinpath(dir, "fs2000_het_dates.mod")), dir)
    Qv, Qs = JDyn.heteroskedastic_arrays(m, 192, 1; first_date=(1, 1901.0))     # the dataset starts in 1901Y
    ib, ia = m.ix["e_b"], m.ix["e_a"]
    @test size(Qv, 2) == 193 && all(isnan, Qv[ib, 1:99]) && all(==(0.01^2), Qv[ib, 100:120]) && all(isnan, Qv[ib, 121:end])
    @test all(==(0.0), Qs[ia, 100:120]) && all(isnan, Qs[ia, 1:99])
    # a window that starts later (first_obs / data command): the date is located from the first observation used
    Qv, _ = JDyn.heteroskedastic_arrays(m, 90, 11; first_date=(1, 1911.0))
    @test all(==(0.01^2), Qv[ib, 90:90]) && all(isnan, Qv[ib, 1:89])
    @test_throws JDyn.ModelError JDyn.heteroskedastic_arrays(m, 192, 1)
    @test_throws JDyn.ModelError JDyn.heteroskedastic_arrays(m, 192, 1; first_date=(4, 7601.0))
end
