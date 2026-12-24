# JDyn's own readers of MAT-files of version 7.3 and of spreadsheets, against MAT.jl and XLSX.jl, and the reason for them: a run that reads such
# a file loads neither package (loading one makes Julia throw away thousands of JDyn's compiled methods).
using Test, JDyn, Random
const _FR = JDyn.JDynCore
_fr_same(a, b) = begin
    n = nameof(typeof(b))
    n === :FunctionHandle && return _fr_same(a, b.d)
    n === :MatlabOpaque && return a isa AbstractDict || typeof(a) == typeof(b)
    n === :MatlabTable && return typeof(a) == typeof(b)
    b isa AbstractChar && return a == string(b)
    if n === :MatlabStructArray
        ia, ib = sortperm(a.names), sortperm(b.names)
        return a.names[ia] == b.names[ib] && a.class == b.class && all(_fr_same(a.values[i], b.values[j]) for (i, j) in zip(ia, ib))
    end
    n === :MatlabClassObject && return a.class == b.class && _fr_same(a.d, b.d)
    b isa AbstractDict && return a isa AbstractDict && Set(keys(a)) == Set(keys(b)) && all(_fr_same(a[k], b[k]) for k in keys(b))
    b isa AbstractArray && !(eltype(b) <: Union{Number,AbstractString}) && return size(a) == size(b) && all(_fr_same(x, y) for (x, y) in zip(a, b))
    typeof(a) == typeof(b) && isequal(a, b)
end

@testset "a run that reads a 7.3 MAT-file, a function handle or a spreadsheet loads no package" begin
    code = """
    using JDyn; J = JDyn.JDynCore
    src = ENV["DYNARE_SRC"]
    d = J.mat_read(joinpath(src, "tests", "occbin", "filter", "dataobsfile.mat")); print(length(d), " ")
    d = J.mat_read(joinpath(src, "tests", "block_bytecode", "lola_data.mat")); print(d["Du0"] isa Float64, " ", J._mat_value(d["f"]) isa J.MStruct, " ")
    J.read_xlsx(ARGS[1]); J._gamma_draw(J.Random.Xoshiro(1), 2.0)
    print(any(k -> k.name in ("MAT", "HDF5", "XLSX", "EzXML", "Distributions"), keys(Base.loaded_modules)))
    """
    if haskey(ENV, "DYNARE_SRC")
        x = joinpath(@__DIR__, "data", "datainputs", "small.xlsx")
        out = read(pipeline(`$(Base.julia_cmd()) --project=$(Base.active_project()) -e $code $x`; stderr=devnull), String)
        @test endswith(out, "true true false")
    end
end

@testset "MAT-files of every version as MAT.jl reads them" begin
    M = Base.require(_FR, :MAT)
    files = String[]
    for v in ("v6", "v7", "v7.3")
        dir = joinpath(pkgdir(M), "test", v)
        isdir(dir) && append!(files, filter(endswith(".mat"), readdir(dir; join=true)))
    end
    haskey(ENV, "DYNARE_SRC") && append!(files, joinpath.(ENV["DYNARE_SRC"], "tests", ["occbin/filter/dataobsfile.mat", "estimation/slice/datafile.mat",
        "occbin/ppf/swpkfest/metropolis/swpkfest_mh_history_0.mat", "occbin/ppf/swpkfest/metropolis/swpkfest_mh1_blck1.mat", "block_bytecode/lola_data.mat"]))
    for f in filter(isfile, files)
        theirs = try Base.CoreLogging.with_logger(() -> Base.invokelatest(M.matread, f), Base.CoreLogging.NullLogger()) catch; continue end
        ours = Base.CoreLogging.with_logger(() -> _FR.mat_read(f), Base.CoreLogging.NullLogger())
        for (k, v) in theirs
            # tables, dates and MATLAB's type descriptions hold MAT.jl's own values, each read anew
            occursin(r"table|timezone|datetime|type_systems", basename(f)) ? (@test haskey(ours, k)) : (@test Base.invokelatest(_fr_same, ours[k], v))
        end
    end
end

@testset "spreadsheets as XLSX.jl reads them" begin
    X = (_FR._load_xlsx!(); _FR._XLSX[])
    dirs = [joinpath(@__DIR__, "data", "datainputs"), joinpath(pkgdir(X), "data")]
    n = 0
    for dir in filter(isdir, dirs), f in filter(endswith(".xlsx"), readdir(dir; join=true))
        xf = Base.invokelatest(X.readxlsx, f)
        names = String.(Base.invokelatest(X.sheetnames, xf))
        B = _FR._xlsx_book(f)
        @test B.names == names
        for i in eachindex(names)
            get1(g) = try Set(repr.(g())) catch e; e isa _FR.XlsxError ? :refused : rethrow() end
            @test get1(() -> _FR._xlsx_cells(B, i)) == get1(() -> Base.invokelatest(_FR._xlsx_jl_cells, Base.invokelatest(getindex, xf, names[i])))
            n += 1
        end
    end
    @test n > 0
end

@testset "gamma, beta and Weibull draws are Distributions.jl's bit for bit" begin
    D = Base.require(_FR, :Distributions)
    same(draw, dist, n) = (r1 = Xoshiro(7); r2 = Xoshiro(7); all(draw(r1) === Base.invokelatest(rand, r2, dist) for _ in 1:n))
    mk(T, a...) = Base.invokelatest(getproperty(D, T), a...)
    for a in (0.05, 0.6, 1.0, 1.3, 25.0)
        @test same(r -> _FR._gamma_draw(r, a), mk(:Gamma, a, 1.0), 2000)
        @test same(r -> _FR._weibull_draw(r, a, 1.7), mk(:Weibull, a, 1.7), 200)
    end
    for a in (0.3, 1.0, 4.0), b in (0.5, 2.5)
        @test same(r -> _FR._beta_draw(r, a, b), mk(:Beta, a, b), 1000)
    end
end
