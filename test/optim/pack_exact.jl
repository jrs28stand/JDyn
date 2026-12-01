# Packs the Octave traces of the exact-replay references (test/optim/gen_exact_refs.sh) into exact_<name>.mat:
#   x (calls x n) and f (calls) of every call of the optimiser's objective, and Dynare's/Octave's reported iterations, funcCount,
#   exitflag, end point and objective.   usage: julia pack_exact.jl <name> <trace.txt> <ref.mat> <kind>   (kind: est | osr)
using MAT
name, trace, refmat, kind = ARGS
C = reduce(vcat, [parse.(Float64, split(strip(l)))' for l in readlines(trace)])
r = matread(refmat)
out = Dict{String,Any}("x" => C[:, 1:end-1], "f" => C[:, end])
if kind == "est"
    o = r["opt"]; oi = o["optimization_info"]
    out["mode"] = vec(o["mode"]); out["log_density"] = o["log_density"]
else
    r2 = r["r"]; oi = r2["optimization_info"]
    out["params"] = r2["optim_params"]; out["log_density"] = r2["objective_function"]
end
out["iterations"] = oi["iterations"]; out["funcCount"] = oi["funcCount"]; out["exitflag"] = oi["exitflag"]
haskey(oi, "message") && (out["message"] = oi["message"])
matwrite(joinpath(@__DIR__, "exact_$name.mat"), out; compress=true)
println("exact_$name.mat: ", size(C, 1), " calls")
