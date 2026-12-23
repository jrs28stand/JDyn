# The lists of methods compiled at install (JDynWarm/src and src/precompile_statements.txt) name JDynCore's functions as they were when the
# lists were made. This test fails when source changes have made more than 3% of them stale: then follow tools/precompile/README.md.
using Test, JDyn
module _PCRoot end
@testset "install-time compilation lists still apply" begin
    S = JDyn.JDynCore.Statements
    S.bind_modules!(_PCRoot)
    root = joinpath(@__DIR__, "..")
    total = 0
    for f in (joinpath(root, "JDynWarm", "src", "precompile_statements.txt"), joinpath(root, "src", "precompile_statements.txt"), joinpath(root, "JDynStart", "src", "precompile_statements.txt"))
        n = 0; stale = String[]
        for l in eachline(f)
            (isempty(l) || startswith(l, "#")) && continue
            n += 1
            ok = try Core.eval(_PCRoot, S.decode(_PCRoot, l).args[2]) isa Type catch; false end
            ok || push!(stale, l)
        end
        total += n
        @test n > 100          # the lists are halved by compile time, not by number: a few long statements can fill one half
        @test length(stale) <= 0.03n
        isempty(stale) || @info "$(length(stale)) of $n statements of $(basename(dirname(dirname(f)))) are stale, e.g. $(first(stale[1], 160))"
    end
    @test total > 3000
    # names that Julia numbers are stored by stem and rank, or by file and source line, and found again
    line = "precompile(Tuple{typeof(JDynCore.first_order), JDynCore.Model})"
    @test S.decode(_PCRoot, S.encode(_PCRoot, line)) == Meta.parse(line)
    byname, back = S._anonymous(JDyn.JDynCore)
    @test length(byname) == length(back) > 500 && all(back[v] == k for (k, v) in byname)
end
