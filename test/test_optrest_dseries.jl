# dseries: chain, backcast, insert, filters, weekly and daily growth, tags and spreadsheets against Dynare 7.2 under Octave 8.4 (cases and results from
# pydyn's tests/data/dseries_rest).
using Test, Logging
import JDyn, MAT
const DSREST = joinpath(@__DIR__, "ref_optrest", "dseries")

@testset "dseries: the rest" begin
    val(x) = x === nothing || (x isa AbstractArray && isempty(x)) ? "" : x isa JDyn.Cell ? Any[val(y) for y in x.items] : x isa AbstractString ? String(x) :
             x isa AbstractArray && !(x isa AbstractArray{<:Real}) ? Any[val(y) for y in vec(x)] : x isa Real ? Float64(x) : Matrix{Float64}(x isa AbstractVector ? reshape(x, :, 1) : x)
    @testset "cases" begin
        w = with_logger(() -> JDyn.mrun(read(joinpath(DSREST, "cases.m"), String); replicate_dynare_bugs=true), NullLogger())           # (a backcast of two variables, onesidedhpcycle with 'hpfilter')
        r = MAT.matread(joinpath(DSREST, "cases.mat"))
        @test length(r) > 50
        for k in sort!(collect(keys(r)))
            got, want = val(w[k]), val(r[k])
            got isa Real && want isa Matrix && (got = fill(got, 1, 1)); want isa Real && got isa Matrix && (want = fill(want, 1, 1))
            if startswith(k, "bk") && want isa Matrix                                 # the filter's product is a BLAS one
                @test size(got) == size(want) && isapprox(got, want; rtol=1e-13)
            elseif want isa Matrix && eltype(want) <: Real
                @test size(got) == size(want) && all(isequal(a, b) || abs(a - b) <= 1e-15 for (a, b) in zip(got, want))
            else
                @test isequal(got, want)
            end
        end
    end
    head = "a = dseries([1 2;3 4;5 6;7 8], dates('2000Q1'), {'a';'b'}); b = dseries([1;2;3], dates('2005Q1'), 'c');\n"
    msg(s) = try; with_logger(() -> JDyn.mrun(head * s), NullLogger()); ""; catch e; e isa InterruptException && rethrow(); sprint(showerror, e); end
    @testset "errors, as in Dynare" begin
        for (s, m) in ("r = chain(a, b);" => "same number of variables", "r = chain(a{'a'}, b);" => "must not preceed", "a.tag('u'); a.tag('u', 'a');" => "'c' undefined",
                       "a.tag('zz', 'a', 1);" => "Tag name zz is unknown", "r = chain(a, dseries([1 NaN; 2 3], dates('2000Q4'), {'c';'d'}));" => "NaN to logical",
                       "r = backcast(a, a);" => "does not preceed", "r = insert(a, a, 1);" => "already exist", "r = insert(a, dseries([1;2], dates('2000Q1'), 'c'), 7);" => "out of bound",
                       "r = baxter_king_filter(a, 1);" => "greater than 2", "r = onesidedhpcycle(a, -1);" => "Lambda", 
                       "r = qdiff(dseries(ones(10,1), dates('2019W1')));" => "do not know yet", "r = dgrowth(a);" => "cannot compute")
            @test occursin(m, msg(s))
        end
    end
    @testset "operation histories and statistics" begin
        w = JDyn.mrun("""x = reshape(sin(1:36)+3, 12, 3);
            a = dseries(x(1:8,1:2), dates('1990Q1'), {'a';'b'}); b = dseries(x(3:12,2:3)*2, dates('1990Q3'), {'c';'d'}); p = dseries(x(1:8,1:2)*5, dates('1988Q3'), {'c';'d'});
            r = chain(log(a),b); o1 = r.ops; q = copy(a); q.chain_(b); o2 = q.ops; r = a.backcast(p,true); o3 = r.ops; r = onesidedhpcycle(a,100,'hpfilter'); o4 = r.ops;
            r = onesidedhptrend(a); o5 = r.ops; r = insert(a, log(b), 3); n6 = r.name; o6 = r.ops;
            m = dseries([1 2;NaN 3;4 5]); s1 = nanmean(m); s2 = nanstd(m); s3 = nanmean(m, true); s4 = std(dseries([1 2;2 3;4 5]), true);
            """)
        @test val(w["o1"])[1] == "chain(log(a), c)" && val(w["o2"])[2] == "chain(b, .d)" && val(w["o3"])[1] == "backcast(a, .c, diff)"
        @test val(w["o4"])[1] == "onesidedhpcycle(a, 100, 'hpfilter')" && val(w["o5"])[1] == "onesidedhptrend(a, [])"
        @test val(w["n6"]) == ["a", "b", "c"] && val(w["o6"]) == ["", "", "log(c)"]
        for (k, v) in ("s1" => [2.5 3.3333], "s2" => [2.1213 1.5275], "s3" => [2.0 3.1072], "s4" => [1.7611 1.4548])
            @test isapprox(w[k], v; atol=5e-5)
        end
    end
    @testset "spreadsheets and saved tags" begin
        d = mktempdir()
        foreach(f -> cp(joinpath(DSREST, f), joinpath(d, f)), ("tables.xlsx", "nodates.xlsx", "tagged.mat"))
        write(joinpath(d, "m.mod"), """var y; varexo e; parameters r; r = 0.5;
            model; y = r*y(-1) + e; end;
            o = dseries('tables.xlsx'); xls_data = o.data; xls_names = o.name; xls_tex = o.tex; xls_init = o.init.char;
            o = dseries('tables.xlsx', dates('2000M3')); xls_forced = o.init.char;
            o = dseries('nodates.xlsx'); nod_data = o.data; nod_names = o.name; nod_init = o.init.char;
            options_.xls_sheet = 'second'; options_.xls_range = 'a1:b3';
            o = dseries('tables.xlsx'); sheet_data = o.data; sheet_names = o.name;
            s = dseries('tagged.mat'); g = s.tags.u; s.save('again'); t = dseries('again.mat'); g2 = t.tags.u; d = t.data;
            """)
        ws = with_logger(() -> JDyn.dynare(joinpath(d, "m.mod"); display=false), NullLogger())
        r = MAT.matread(joinpath(DSREST, "files.mat"))
        for (k, v) in r
            @test isequal(val(ws.vars[k]), val(v))
        end
        @test val(ws.vars["g"]) == val(ws.vars["g2"]) == ["", "B", 5.0]
        @test ws.vars["d"] == MAT.matread(joinpath(DSREST, "tagged.mat"))["DATA__"]
    end
end

@testset "hptrend of a long series needs no square matrix" begin
    y = reshape(collect(1.0:200_000), :, 1)                              # the full matrix would take 300 GB
    @test isapprox(JDyn.JDynCore.hp_trend(y, 1600.0), y; rtol=1e-9)
    z = [sin(0.3i) + 0.01i for i in 1:60, j in 1:1]
    D = zeros(60, 60)
    for t in 1:60, (k, v) in ((-2, 1600.0), (-1, -6400.0), (0, 9601.0), (1, -6400.0), (2, 1600.0)); 1 <= t + k <= 60 && (D[t, t+k] = v); end
    D[1, 1] = D[60, 60] = 1601; D[1, 2] = D[2, 1] = D[59, 60] = D[60, 59] = -3200; D[2, 2] = D[59, 59] = 8001
    @test isapprox(JDyn.JDynCore.hp_trend(z, 1600.0), D \ z; rtol=1e-10)
end
