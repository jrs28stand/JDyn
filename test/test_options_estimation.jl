# Estimation settings that JDyn used to refuse (docs/OPTIONS.md): the statement's options and the `options_.x = ...` lines, against Dynare 7.2
# under Octave 8.4. test/ref_options/<case> holds the .mod file and its data (from pydyn's tests/data), octave.json the numbers
# (long arrays: every `every`-th element in column order).
using Test, Logging, LinearAlgebra
import JDyn, JSON
const OJC = JDyn.JDynCore
const OREF = joinpath(@__DIR__, "ref_options")
const OCT = JSON.parsefile(joinpath(OREF, "octave.json"); dicttype=Dict{String,Any})

"Run the .mod files `mods` of test/ref_options/<folder> in a fresh folder in Octave mode with Dynare's bugs; the last workspace."
function orun(folder, mods...; edit=String[] => String[], exact=true)
    d = mktempdir()
    for f in readdir(joinpath(OREF, folder); join=true)
        cp(f, joinpath(d, basename(f)))
    end
    local ws
    prev = OJC.set_octave_exact!(exact)
    try
        for mod in mods
            p = joinpath(d, mod * ".mod")
            if edit isa Pair{String,String} || edit isa AbstractVector
                src = read(p, String)
                for (a, b) in (edit isa Pair ? [edit] : edit)
                    @assert occursin(a, src)
                    src = replace(src, a => b)
                end
                write(p, src)
            end
            ws = with_logger(NullLogger()) do
                exact ? JDyn.dynare(p; output="second", random=:octave, mcmc_rng=:octave, replicate_dynare_bugs=true) : JDyn.dynare(p; output="second")
            end
        end
    finally
        OJC.set_octave_exact!(prev)
    end
    ws
end
function ofield(oo, path)
    v = oo
    for part in split(path, '.')
        mt = match(r"^(\w+)\{(\d+)\}$", part)
        v = mt === nothing ? v[String(part)] : v[String(mt.captures[1])].items[parse(Int, mt.captures[2])]
    end
    v isa Number ? [Float64(v)] : Float64.(vec(collect(v)))
end
"The largest difference from Octave's numbers over the fields of `case`, relative to each field's largest value, and the field."
function oworst(oo, case; skip=())
    worst, at = 0.0, ""
    for (path, want) in OCT[case]
        any(s -> startswith(path, s), skip) && continue
        data = want isa AbstractDict ? want["data"] : want isa AbstractVector ? want : [want]
        r = Float64[x === nothing ? NaN : x for x in data]
        j = try ofield(oo, path) catch; return (Inf, path * " (missing)") end
        want isa AbstractDict && haskey(want, "every") && (j = j[1:Int(want["every"]):end])
        length(j) == length(r) || return (Inf, "$path (size)")
        isfinite.(j) == isfinite.(r) || return (Inf, "$path (NaN or Inf)")           # octave.json writes both as null
        k = isfinite.(r)
        any(k) || continue
        d = maximum(abs.(j[k] .- r[k])) / max(maximum(abs.(r[k])), 1e-300)
        d > worst && ((worst, at) = (d, path))
    end
    (worst, at)
end
oerr(f) = try f(); "" catch e; sprint(showerror, e) end
