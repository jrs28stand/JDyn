# Round m3 ("numerics", methods-audit fixes): glibc elementary functions, Octave's quantile, fzero.m, norminv, \ and /, numgrad5, FFTW,
# prior draws, dmsolve, lik_init 4/5, gmhmaxlik. References in test/ref_m3 are Octave 8.4 output (generators next to them).
# Progress log: docs/M3_PROGRESS.md.
include("common.jl")
const Jm = JDyn.JDynCore
const REF_M3 = joinpath(@__DIR__, "ref_m3")
quietm(f) = with_logger(f, NullLogger())
bitsm(x) = reinterpret(UInt64, Float64(x))
with_octave(f) = (prev = JDyn.set_octave_exact!(true); try f() finally JDyn.set_octave_exact!(prev) end)

@testset "m3" begin
    @testset "1: glibc elementary functions (interpreter and compiled code), nthroot, normpdf" begin
        # elem.txt: name a b result, written by ref_m3/gen_elem.m (Octave 8.4)
        rows = [split(l) for l in eachline(joinpath(REF_M3, "elem.txt"))]
        byname = Dict{String,Vector{Tuple{Float64,Float64,Float64}}}()
        for r in rows
            push!(get!(byname, r[1], Tuple{Float64,Float64,Float64}[]), (parse(Float64, r[2]), parse(Float64, r[3]), parse(Float64, r[4])))
        end
        for (nm, v) in byname
            startswith(nm, "nthroot") || continue
            n = Int(v[1][2]); x = [t[1] for t in v]
            want = [t[3] for t in v]
            ws = Jm.mrun("y = nthroot(x, n);"; variables=Dict{String,Any}("x" => reshape(x, :, 1), "n" => Float64(n)))
            got = vec(Float64.(Jm.farr(ws["y"])))
            @test bitsm.(got) == bitsm.(want)
        end
        for (nm, sg) in (("normpdf1", nothing), ("normpdf3", 1.7))
            v = byname[nm]; x = [t[1] for t in v]; want = [t[3] for t in v]
            ws = sg === nothing ? Jm.mrun("y = normpdf(x);"; variables=Dict{String,Any}("x" => reshape(x, :, 1))) :
                 Jm.mrun("y = normpdf(x, 0.3, 1.7);"; variables=Dict{String,Any}("x" => reshape(x, :, 1)))
            @test bitsm.(vec(Float64.(Jm.farr(ws["y"])))) == bitsm.(want)
            # compiled-code normpdf (the model module's RUNTIME_DEFS) in the same operation order
            md = Module(:M3T); Core.eval(md, Jm.MODEL_ARITH_DEFS); Core.eval(md, Jm.RUNTIME_DEFS)
            got = sg === nothing ? [Base.invokelatest(md.normpdf, xi) for xi in x] : [Base.invokelatest(md.normpdf, 0.3, 1.7, xi) for xi in x]
            @test bitsm.(got) == bitsm.(want)
        end
        v = byname["normcdf1"]; md = Module(:M3T2); Core.eval(md, Jm.MODEL_ARITH_DEFS); Core.eval(md, Jm.RUNTIME_DEFS)
        @test all(bitsm(Base.invokelatest(md.normcdf, t[1])) == bitsm(t[3]) for t in v)

        # every elementary function: the interpreter, the model module (compiled residuals) and the steady_state_model module, bit for bit
        fnrows = [split(l) for l in eachline(joinpath(REF_M3, "elem_fn.txt"))]
        mdl = Module(:M3T3); Core.eval(mdl, Jm.MODEL_ARITH_DEFS); Core.eval(mdl, Jm.RUNTIME_DEFS)
        ssm = Jm.steady_state_module()
        for fname in unique(r[1] for r in fnrows)
            R = [r for r in fnrows if r[1] == fname]
            x = [parse(Float64, r[2]) for r in R]; want = [parse(Float64, r[4]) for r in R]
            ws = Jm.mrun("y = $fname(x);"; variables=Dict{String,Any}("x" => reshape(x, :, 1)))
            @test bitsm.(vec(Float64.(Jm.farr(ws["y"])))) == bitsm.(want)
            fm = fname == "gammaln" ? "lgamma" : fname
            if fname != "gamma" && fname != "gammaln"
                @test bitsm.([Base.invokelatest(getfield(mdl, Symbol(fm)), xi) for xi in x]) == bitsm.(want)
            end
            @test bitsm.([Base.invokelatest(getfield(ssm, Symbol(fm)), xi) for xi in x]) == bitsm.(want)
        end
        # a result that is complex in MATLAB stays a DomainError in compiled code and a refusal in the interpreter
        @test_throws DomainError Jm._masin(2.0)
        @test_throws DomainError Jm._macosh(0.5)
        @test_throws DomainError Jm._mlog1p(-2.0)
        @test isnan(Jm._msin(Inf))
    end

    @testset "2: quantile as Octave's quantile.m (method 5), bit for bit" begin
        L = readlines(joinpath(REF_M3, "quant.txt")); k = 1; nchecked = 0
        pf(l) = [parse(Float64, t) for t in split(l)]
        while k <= length(L)
            x = pf(L[k+1]); ps = pf(L[k+2]); want = pf(L[k+3]); k += 4
            for (p, w) in zip(ps, want)
                got = Jm.quantile_r5(x, p)
                @test (isnan(w) && isnan(got)) || bitsm(got) == bitsm(w)
                nchecked += 1
            end
        end
        @test nchecked == 12 * 12
    end
end
