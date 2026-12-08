# Prior quantiles as Octave computes them (fidelity3, JDynCore/src/octave_specfun.jl): statistics 1.6.3 betainv/gaminv/norminv/wblinv
# and Octave 8.4 gammaincinv/betainc/gammainc, bit for bit against Octave on 672 (p, a, b) cases. The CSV holds Octave's values
# printed with exact round-trip (test/data/octave_quantiles/octave_quantiles_672_gen.m made them); pydyn cross-checks its port
# against the same file.
include("common.jl")
using JDyn

@testset "Octave prior quantiles: 7 functions x 672 cases bit-identical" begin
    lines = filter(l -> !startswith(l, "#"), readlines(joinpath(@__DIR__, "data", "octave_quantiles", "octave_quantiles_672.csv")))
    rows = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
    @test length(rows) == 672
    C = JDyn.JDynCore
    fs = [("betainv", r -> C._o_betainv(r[1], r[2], r[3])), ("gaminv", r -> C._o_gaminv(r[1], r[2], r[3])),
          ("norminv", r -> C._o_norminv(r[1], r[2], r[3])), ("wblinv", r -> C._o_wblinv(r[1], r[2], r[3])),
          ("gammaincinv", r -> C._o_gammaincinv(r[1], r[2])), ("betainc", r -> C._o_betainc(r[1], r[2], r[3])),
          ("gammainc", r -> C._o_gammainc(r[1] * r[2] * 3, r[2]))]
    for (k, (name, f)) in enumerate(fs)
        bad = count(r -> (v = f(r); o = r[3+k]; !(v === o || (isnan(v) && isnan(o)))), rows)
        @test bad == 0 || (println(name, ": ", bad, " of 672 differ"); false)
    end
end
