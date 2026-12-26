# What JDyn used to refuse at run time outside estimation and OccBin: the stochastic extended path with other solvers (options_.ep.solve_algo), extended_path_mc,
# backward_model_irf with deterministic shocks and histval, identification(gsa_sample_file). References: Dynare 7.2 under Octave 8.4 on the .mod files of
# test/ref_optrest/run.
using Test, Logging
import JDyn, MAT
const J = JDyn.JDynCore
const RUNREF = joinpath(@__DIR__, "ref_optrest", "run")

function run_ref(text; name="m", exact=true)
    d = mktempdir()
    write(joinpath(d, "$name.mod"), text)
    exact && JDyn.set_octave_exact!(true)
    try
        ws = with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "$name.mod"); display=false, (exact ? (random=:octave, replicate_dynare_bugs=true) : (;))...), devnull), NullLogger())
        ws, d
    finally
        exact && JDyn.set_octave_exact!(false)
    end
end
mod(f) = read(joinpath(RUNREF, f), String)
rel(a, b) = maximum(abs, vec(Float64.(a)) .- vec(Float64.(b))) / maximum(abs, Float64.(b))
var(ws, n) = ws.model.session.sc.vars[n]

@testset "refused at run time before" begin
    @testset "stochastic extended path: ep.solve_algo" begin
        R = var(run_ref(mod("sep.mod"))[1], "R")
        ref = MAT.matread(joinpath(RUNREF, "sep_ref.mat"))["R"]
        for tree in ("full", "sparse"), a in (0, 1, 2, 3, 4, 6, 12, 13, 14)
            @test haskey(R, "$tree$a") && R["$(tree)$(a)_s"] == true
            @test haskey(R, "$tree$a") && rel(R["$tree$a"], ref["$tree$a"]) < 1e-9
        end
    end
    @testset "extended_path_mc" begin
        ws, _ = run_ref(mod("mc.mod"))
        ref = MAT.matread(joinpath(RUNREF, "mc_ref.mat"))
        for v in ("A", "B", "C")
            S = var(ws, v)
            @test size(S["data"]) == size(ref[v]["data"]) && rel(S["data"], ref[v]["data"]) < 1e-11
            @test S["innovations"] == reshape(ref[v]["innovations"], size(S["innovations"]))
            @test vec(S["info"]) == vec(ref[v]["info"])
        end
        head = first(split(mod("mc.mod"), "x0="))
        msg(line) = try run_ref(head * line * "\n"); "" catch e; sprint(showerror, e) end
        @test occursin("Number of columns in first argument", msg("A=extended_path_mc(repmat(oo_.steady_state,1,2),3,3,[],options_,M_,oo_);"))
        @test occursin("as many pages", msg("A=extended_path_mc([],3,3,zeros(3,1),options_,M_,oo_);"))
        @test occursin("order > 0", msg("options_.ep.stochastic.order=1;\nA=extended_path_mc([],3,3,[],options_,M_,oo_);"))
    end
    @testset "backward_model_irf from histval with dseries shocks" begin
        ws, _ = run_ref(mod("bw_hist.mod"))
        ref = MAT.matread(joinpath(RUNREF, "bw_hist_ref.mat"))["r"]
        for k in ("d1", "d2", "i2", "b")
            a, b = Float64.(ws.oo_[k]), Float64.(ref[k])
            @test size(a) == size(b) && isnan.(a) == isnan.(b)
            @test maximum(abs, filter(!isnan, a .- b)) < 1e-12
        end
        @test ws.oo_["t"] == ref["t"]
    end
    @testset "osr(opt_algo=3, analytic_derivation)" begin
        # Octave's fminunc with GradObj on: JDyn used finite differences there
        ws, _ = run_ref(mod("osr3_ad.mod"))
        @test isapprox(ws.oo_.osr.objective_function, 0.44208481131690824; rtol=1e-12)
        x = [0.29917617060704471, 1.5873322322595946, 16.666677258603169, 3.3018204139668175]
        got = vec(Float64.(ws.M_.params))[5:8]
        @test isapprox(got, x; rtol=1e-6)
    end
    @testset "identification(gsa_sample_file)" begin
        ws, d = run_ref(mod("ig.mod"); name="ig")
        dir = joinpath(d, "ig", "identification")
        got, ref = MAT.matread(joinpath(dir, "ig_identif.mat")), MAT.matread(joinpath(RUNREF, "ig_ref.mat"))
        @test setdiff(keys(ref), keys(got)) == Set()
        @test size(got["pdraws"]) == size(ref["pdraws"]) && rel(got["pdraws"], ref["pdraws"]) < 1e-12
        for (f, g) in ((ref, got), (MAT.matread(joinpath(RUNREF, "ig_ref_1.mat")), MAT.matread(joinpath(dir, "ig_identif_1.mat"))))
            for (k, v) in f
                v isa AbstractArray{<:Real} && !isempty(v) && all(isfinite, v) || continue
                r = haskey(g, k) && size(g[k]) == size(v) ? rel(g[k], v) : NaN
                @test r < 1e-8
            end
        end
        rng = MAT.matread(joinpath(d, "ig", "gsa", "ig_prior.mat"))
        @test size(got["pdraws"], 1) == length(rng["istable"])
        s = mod("ig.mod")
        @test occursin("does not exist", try run_ref(replace(s, r"sensitivity.*" => ""); name="ig"); "" catch e; sprint(showerror, e) end)
        # the file by its name
        ws, d2 = run_ref(replace(s, "gsa_sample_file=1" => "gsa_sample_file='ig_prior'"); name="ig")
        @test MAT.matread(joinpath(d2, "ig", "identification", "ig_identif.mat"))["pdraws"] == got["pdraws"]
    end
end
