# mech3 (docs/MECH3_PROGRESS.md): mechanical fidelity fixes, each against Octave 8.4 values.
include("common.jl")
using MAT, JDyn

@testset "Octave arithmetic in the interpreter (glibc exp/log/pow, vector norm, array .^2)" begin
    r = matread(joinpath(@__DIR__, "data", "mech3", "arith.mat"))
    x, y, v = vec(r["x"]), vec(r["y"]), vec(r["v"])
    ws = JDyn.mrun("""
        e = exp(y); l = log(x); l10 = log10(x); l2 = log2(x);
        p = zeros(numel(x),1); for i=1:numel(x), p(i) = x(i)^y(i); end
        pv = x.^y; sq_arr = x.^2; inv_arr = x.^(-1);
        sq_sc = zeros(numel(x),1); for i=1:numel(x), sq_sc(i) = x(i)^2; end
        sq_sc2 = zeros(numel(x),1); for i=1:numel(x), sq_sc2(i) = x(i).^2; end
        nrm = zeros(1000,1); for i=1:1000, nrm(i) = norm(v((i-1)*12+(1:12))); end
        nrmfro = norm(reshape(v(1:3000),30,100),'fro');
        """; variables=Dict{String,Any}("x" => reshape(x, :, 1), "y" => reshape(y, :, 1), "v" => reshape(v, :, 1)))
    for (a, b) in (("e", "e"), ("l", "l"), ("l10", "l10"), ("l2", "l2"), ("p", "p"), ("pv", "pv"), ("sq_arr", "sq_arr"), ("sq_sc", "sq_sc"),
                   ("sq_sc2", "sq_sc2"), ("inv_arr", "inv_arr"), ("nrm", "nrm"))
        got = vec(Float64.(ws[a])); want = vec(r[b])
        @test got == want
    end
    @test Float64(ws["nrmfro"]) == r["nrmfro"]
    # the sample is chosen so that the old Julia functions would have differed
    @test count(JDyn.JDynCore._vnorm(v[(i-1)*12+1:i*12]) != LinearAlgebra.norm(v[(i-1)*12+1:i*12]) for i in 1:1000) > 100
end
