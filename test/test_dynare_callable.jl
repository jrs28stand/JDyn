# Dynare functions called from MATLAB lines of .mod files (JDynCore/matlab/, src/matlab/shipped.jl): test/ref_callable/*.mod against Dynare 7.2
# under Octave (refs.mat, written by `tools/dev/trio --save test/ref_callable/refs.mat test/ref_callable/*.mod`), and what is refused.
using JDyn, Test, Logging
import JDyn.JDynCore
import MAT as MATLIB

"The fields of Dynare's oo_ in `ref` that `oo` does not have, or has other values of."
function callable_compare(oo, ref; tol=1e-7)
    bad = String[]
    for (p, v) in zip(vec(ref["names"]), vec(ref["values"]))
        x = oo
        for k in split(p, ".")
            x = x isa JDyn.MStruct && haskey(x, String(k)) ? x[String(k)] : nothing
            x === nothing && break
        end
        x === nothing && (push!(bad, "$p: missing"); continue)
        x isa JDyn.Cell && continue
        x isa Union{Number,AbstractArray{<:Number}} || (push!(bad, "$p: $(typeof(x))"); continue)
        a, b = x isa Number ? [ComplexF64(x)] : ComplexF64.(vec(x)), v isa Number ? [Float64(v)] : Float64.(vec(v))
        length(a) == length(b) || (push!(bad, "$p: $(length(a)) elements against $(length(b))"); continue)
        ok = isfinite.(b)
        any(isfinite.(a) .!= ok) && (push!(bad, "$p: not finite"); continue)
        any(ok) || continue
        d = maximum(abs.(a[ok] .- b[ok]))
        d <= max(tol * maximum(abs, b[ok]), 1e-12) || push!(bad, "$p: differs by $d")
    end
    bad
end

function callable_run(dir, name)
    work = mktempdir()
    foreach(f -> cp(joinpath(dir, f), joinpath(work, f)), filter(f -> f != "refs.mat", readdir(dir)))
    old = JDyn.octave_exact()
    try
        JDyn.set_octave_exact!(true)
        cd(work) do
            with_logger(NullLogger()) do
                redirect_stdout(devnull) do
                    JDyn.dynare(name * ".mod"; random=:octave, replicate_dynare_bugs=true, plots=false)
                end
            end
        end
    finally
        JDyn.set_octave_exact!(old)
    end
end

@testset "Dynare functions from MATLAB lines" begin
    dir = joinpath(@__DIR__, "ref_callable")
    refs = MATLIB.matread(joinpath(dir, "refs.mat"))["refs"]
    @testset "$name" for name in sort(collect(keys(refs)))
        ws = callable_run(dir, name)
        @test callable_compare(ws.oo_, refs[name]) == String[]
        @test isempty(ws.model.matlab_skipped)
    end

    @testset "shipped files" begin
        files = [f[1:end-2] for f in readdir(JDynCore.SHIPPED_DIR) if endswith(f, ".m")]
        @test Set(files) == JDynCore.SHIPPED_MFILES
        @test issubset(files, JDynCore.dynare_names())
        for f in filter(!=("jacobian"), files)                             # each keeps its copyright notice (jacobian.m has none)
            @test occursin("Dynare", read(joinpath(JDynCore.SHIPPED_DIR, f * ".m"), String))
        end
    end

    model = "var y; varexo e; parameters r; r = 0.5; model; y = r*y(-1) + e; end; shocks; var e; stderr 1; end;\nstoch_simul(order=1, irf=0, noprint) y;\n"
    function skipped(lines; files=())
        work = mktempdir()
        write(joinpath(work, "m.mod"), model * lines)
        foreach(((f, s),) -> write(joinpath(work, f), s), files)
        ws = cd(work) do
            with_logger(NullLogger()) do; redirect_stdout(devnull) do; JDyn.dynare("m.mod") end end
        end
        ws, join(string.(ws.model.matlab_skipped), "\n")
    end

    @testset "a .m file of the model's folder comes first" begin
        ws, s = skipped("oo_.t = demean([1;2]);\n"; files=("demean.m" => "function c = demean(x)\nc = 7;\n",))
        @test ws.oo_.t == 7 && isempty(s)
    end

    @testset "what JDyn does not have is named" begin
        _, s = skipped("x = prior_draw(1);\nz = occbin.plot_regimes(1, 2);\nw = no_such_function(1);\n")
        @test occursin("Dynare's prior_draw.m is not available in JDyn", s)
        @test occursin("Dynare's occbin.plot_regimes.m is not available in JDyn: use the occbin_graph command", s)
        @test occursin("unknown function or variable 'no_such_function'", s)
    end
end
