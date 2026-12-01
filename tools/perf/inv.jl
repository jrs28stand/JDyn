# invalidations caused by loading the dependencies and by loading JDyn on top of them
using SnoopCompileCore
t0 = time()
invs_deps = @snoop_invalidations begin
    import JSON, MAT, NLsolve, SpecialFunctions, TOML, Artifacts
end
t1 = time()
invs_jdyn = @snoop_invalidations using JDyn
t2 = time()
using SnoopCompile
println("load deps: ", round(t1 - t0, digits=2), " s;  load JDyn: ", round(t2 - t1, digits=2), " s")
for (nm, invs) in (("deps", invs_deps), ("JDyn", invs_jdyn))
    trees = invalidation_trees(invs)
    println("\n== $nm: $(length(trees)) invalidating methods; total MIs invalidated: ", sum(SnoopCompile.countchildren(t) for t in trees; init=0))
    for t in sort(trees, by = SnoopCompile.countchildren, rev = true)[1:min(8, length(trees))]
        println("  ", SnoopCompile.countchildren(t), " MIs  <- ", t.method)
    end
end
