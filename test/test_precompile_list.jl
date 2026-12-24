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

@testset "copies of methods that Julia's image holds without machine code" begin
    own = JDyn.JDynStart._OWN
    if isempty(own)
        @info "JDynStart was built without its list (or for another Julia): nothing to check"
    else
        @test length(own) > 100
        @test count(c -> c.invoke != C_NULL, own) == length(own)
        # a fresh process: `in` runs the copy, and redefining what it calls discards it
        code = """
        using JDyn
        s = Set(["a"]); f(x, s) = Base.inferencebarrier(in)(x, s)
        c = first(c for c in JDyn.JDynStart._OWN if c.def.specTypes === Tuple{typeof(in),String,Set{String}})
        print(f("a", s), c.def.cache === c, c.max_world == typemax(UInt))
        Base.ht_keyindex(h::Dict{String,Nothing}, key::String) = -1
        print(f("a", s), c.max_world == typemax(UInt))
        """
        trace = tempname()
        out = read(pipeline(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --trace-compile=$trace -e $code`; stderr=devnull), String)
        @test out == "truetruetruefalsefalse"
        first_in = findfirst(l -> occursin("typeof(Base.in), String, Base.Set{String}", l), readlines(trace))
        first_new = findfirst(l -> occursin("ht_keyindex", l), readlines(trace))
        @test first_in === nothing || (first_new !== nothing && first_in > first_new) || count(l -> occursin("typeof(Base.in), String, Base.Set{String}", l), readlines(trace)) == 1
    end
end
