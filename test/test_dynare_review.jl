# The .mod files of the December 2026 review (test/review/<area>/*.mod) against Dynare 7.2 under Octave: every numeric field of Dynare's oo_ (refs.mat,
# written by `tools/dev/trio --save`), with Octave's random numbers and Dynare's bugs reproduced. Files that Dynare stops must stop here too.
using JDyn, Test, Logging
import JDyn.JDynCore
const MATLIB = JDynCore.MAT

function review_compare(oo, ref, tol)
    names, vals = vec(ref["names"]), vec(ref["values"])
    bad = String[]
    for (p, v) in zip(names, vals)
        x = oo
        for k in split(p, ".")
            x = x isa JDyn.MStruct && haskey(x, String(k)) ? x[String(k)] : nothing
            x === nothing && break
        end
        x === nothing && (push!(bad, "$p: missing"); continue)
        x isa JDyn.Cell && length(x.items) == 1 && (x = x.items[1])
        a = x isa Number ? [ComplexF64(x)] : x isa AbstractArray{<:Number} ? ComplexF64.(vec(x)) : (push!(bad, "$p: $(typeof(x))"); continue)
        b = v isa Number ? [Float64(v)] : Float64.(vec(v))
        length(a) == length(b) || (push!(bad, "$p: $(length(a)) elements against $(length(b))"); continue)
        any(isfinite.(a) .!= isfinite.(b)) && (push!(bad, "$p: not finite"); continue)
        ok = isfinite.(b)
        any(ok) || continue
        lim = max(tol * maximum(abs, b[ok]), 1e-12)
        d = maximum(abs.(a[ok] .- b[ok]))
        d <= lim || push!(bad, "$p: differs by $d")
    end
    bad
end

# known differences without a consequence: fields that only document a run
const REVIEW_SKIP = r"\.(controlled_paths_by_period|regime_history_iter|regime_history|realtime_regime_history)\b|\.dates|\.freq|\.gui\.|optimization_info\.runtime"

@testset "review: $area" for area in sort(filter(d -> (get(ENV, "JDYN_REVIEW_AREA", d) == d) && isfile(joinpath(@__DIR__, "review", d, "refs.mat")), readdir(joinpath(@__DIR__, "review"))))
    dir = joinpath(@__DIR__, "review", area)
    refs = MATLIB.matread(joinpath(dir, "refs.mat"))["refs"]
    work = mktempdir()
    foreach(f -> cp(joinpath(dir, f), joinpath(work, f)), filter(f -> f != "refs.mat", readdir(dir)))
    # a mode search multiplies differences of the last digit: the estimation cases run in Octave's arithmetic (the testing standard), as tools/dev/trio -x
    exact0 = JDynCore.octave_exact()
    area == "est" && JDyn.set_octave_exact!(true)
    try
    @testset "$name" for name in sort(collect(keys(refs)))
        ref = refs[name]
        msg = ref["message"] isa AbstractString ? String(ref["message"]) : join(ref["message"])
        err = ""
        ws = cd(work) do
            with_logger(NullLogger()) do
                redirect_stdout(devnull) do
                    old = JDyn.octave_exact()
                    try
                        JDyn.set_octave_exact!(true)
                        JDyn.dynare(name * ".mod"; random=:octave, replicate_dynare_bugs=true, plots=false)
                    catch e
                        err = first(replace(sprint(showerror, e), r"\s+" => " "), 300)
                        nothing
                    finally
                        JDyn.set_octave_exact!(old)
                    end
                end
            end
        end
        if !isempty(msg)
            @test ws === nothing
        elseif ws === nothing
            @test err == ""
        else
            @test filter(b -> !occursin(REVIEW_SKIP, b), review_compare(ws.oo_, ref, 1e-7)) == String[]
        end
    end
    finally
        JDyn.set_octave_exact!(exact0)
    end
end
