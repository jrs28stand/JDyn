# gen_statements.jl : regenerate src/precompile_statements.txt (the `precompile(Tuple{...})` statements of the estimation step).
#   JULIA_DEPOT_PATH=... julia --project=<repo root> tools/split/gen_statements.jl
# Why: Julia keeps in a package's image the specializations of ANOTHER package's methods only when they were inferred statically from
# that package's own code or named in a `precompile` call; specializations compiled by runtime dispatch (dynare() reaches almost
# everything that way) are dropped. JDyn's image therefore needs the list. The list is what a process that has loaded only the
# precompiled JDynCore (order-1 workload) compiles while running the estimation workload model (src/precompile_fixture/e.mod).
using Printf
root = dirname(@__DIR__) |> dirname
raw = tempname()
fx = joinpath(root, "JDynCore", "src", "precompile_fixture")
script = """
using JDynCore, Logging
const C = JDynCore
Logging.with_logger(Logging.NullLogger()) do
    mktempdir() do d
        for f in ("e.mod", "e_data.m"); cp(joinpath($(repr(fx)), f), joinpath(d, f)); end
        C.dynare(joinpath(d, "e.mod"); output="second", _json_dir=joinpath($(repr(fx)), "e", "model", "json"))
    end
end
"""
run(`$(Base.julia_cmd()) --project=$root --trace-compile=$raw -e $script`)
keep = String[]
seen = Set{String}()
for l in eachline(raw)
    startswith(l, "precompile(") || continue
    occursin("var\"##", l) && continue                       # types of the generated model module: only exist in that process
    occursin("Main.", l) && continue
    occursin("JDyn._", l) && continue
    l in seen && continue; push!(seen, l)
    push!(keep, l)
end
out = joinpath(root, "src", "precompile_statements.txt")
write(out, join(keep, "\n") * "\n")
@printf("%d statements (of %d traced) -> %s\n", length(keep), countlines(raw), out)
