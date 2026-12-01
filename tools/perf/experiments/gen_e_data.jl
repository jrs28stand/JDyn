using JDyn
ws = dynare("/tmp/efix/e0.mod")
sim = ws.oo_.endo_simul
println(size(sim), " ", ws.model.endo_names)
ic = findfirst(==("c"), ws.model.endo_names)
c = vec(sim[ic, 101:180])
open("/tmp/efix/e_data.m", "w") do io
    println(io, "c = [")
    for v in c; println(io, "  ", round(v, digits=6), ";"); end
    println(io, "];")
end
