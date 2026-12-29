# Heterogeneous agents (heterogeneity_dimension; src/heterogeneity*.jl) against Dynare 7.2 under Octave 8.4, bit for bit.
# The models are those of pydyn's tests/heterogeneity_cases.py (Krusell and Smith's on 3 x 30 points; a two-asset model on a small grid).
# References in test/ref_heterogeneity: of each run the distribution and the policies, G, J_ha, irfs and endo_simul, every 7th number
# (all of irfs and endo_simul). Each case that stops must stop with Dynare's message.
include("common.jl")
using JDyn: MStruct

const HA = joinpath(@__DIR__, "ref_heterogeneity")

function ha_run(name; exact=true, text=nothing)
    d = mktempdir()
    for f in readdir(HA)
        cp(joinpath(HA, f), joinpath(d, f))
    end
    text === nothing || write(joinpath(d, name * ".mod"), text)
    was = JDyn.set_octave_exact!(exact)
    try
        with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                dynare(joinpath(d, name * ".mod"); random=:octave, replicate_dynare_bugs=true)
            end
        end
    finally
        JDyn.set_octave_exact!(was)
    end
end

ha_vec(x) = x isa Real ? [Float64(x)] : Float64.(vec(Array(x)))
ha_same(a, b, tol) = tol == 0 ? isequal(a, b) || a == b : length(a) == length(b) && all(isapprox.(a, b; rtol=tol, atol=tol, nans=true))

function ha_compare(ws, name; tol=0.0)
    ref = JDyn.JDynCore.mat_read(joinpath(HA, name * ".mat"))["ref"]
    h = ws.oo_["heterogeneity"]
    every(x) = ha_vec(x)[1:7:end]
    @test ha_same(every(h["steady_state"]["d"]["hist"]), ha_vec(ref["hist"]), tol)
    for (v, x) in ref["pol"]
        @test ha_same(every(h["steady_state"]["pol"]["values"][v]), ha_vec(x), tol)
    end
    for (key, field) in (("G", "G"), ("J", "J_ha"))
        haskey(ref, key) || continue
        for (v, inner) in ref[key], (s, x) in inner
            @test ha_same(every(h["dr"][field][v][s]), ha_vec(x), tol)
        end
    end
    if haskey(ref, "irfs")
        for (k, x) in ref["irfs"]
            @test ha_same(ha_vec(ws.oo_["irfs"][k]), ha_vec(x), tol)
        end
    end
    haskey(ref, "endo_simul") && @test ha_same(ha_vec(ws.oo_["endo_simul"]), ha_vec(ref["endo_simul"]), tol)
end

@testset "heterogeneity: Octave mode, bit for bit" begin
    for name in ("plain", "news_given", "news_lead", "correlated", "relative", "several_dates", "lag_aux", "calibrate", "two_bounds",
                 "target_number", "two_assets", "two_assets_computed", "unconverged")
        @testset "$name" begin
            ha_compare(ha_run(name), name)
        end
    end
end

# the default mode runs other linear algebra (LU pages, the substitution of the stacked system)
@testset "heterogeneity: default mode" begin
    for name in ("plain", "news_lead", "calibrate", "two_assets")
        @testset "$name" begin
            ha_compare(ha_run(name; exact=false), name; tol=name == "calibrate" ? 1e-8 : 1e-9)
        end
    end
end

@testset "heterogeneity: stops as Dynare does" begin
    for (name, what) in (("lag_direct", "index (0,_)"), ("news_one", "periods must be positive"),
                         ("stop_on_error", "Household solver did not converge"), ("row_grid", "nonconformant arguments"),
                         ("steady_operator", "STEADY_STATE() stops"), ("elasticity", "residuals too large on aggregate equations"),
                         ("tight", "failed to converge after 8 iterations"), ("forward_iterations", "Stationary distribution"))
        @testset "$name" begin
            msg = try
                ha_run(name)
                ""
            catch e
                sprint(showerror, e)
            end
            @test occursin(what, msg)
        end
    end
end

@testset "heterogeneity: what is refused" begin
    base = read(joinpath(HA, "plain.mod"), String)
    stops(text) = try
        ha_run("plain"; text=text)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("Shock \"Y\" not found", stops(replace(base, "heterogeneity_simulate(irf=20);" => "options_.irf_shocks={'Y'};\nheterogeneity_simulate(irf=20);")))
    @test occursin("exceeds Jacobian truncation horizon",
                   stops(replace(base, "heterogeneity_simulate(irf=20);" => "heterogeneity_simulate(irf=50);")))
end

@testset "heterogeneity: rouwenhorst, find_bracket_linear_weight" begin
    y, p, P = JDyn.JDynCore.het_rouwenhorst(0.9, 0.5, 5, 1e-12, 100000)
    @test length(y) == 5 && sum(p) ≈ 1 && all(≈(1), sum(P; dims=2))
    ind, w = JDyn.JDynCore._het_bracket([0.0, 1.0, 3.0], [-1.0, 0.5, 2.0, 4.0])
    @test ind == Int32[0, 0, 1, 1] && w == [1.0, 0.5, 0.5, 0.0]
end

@testset "heterogeneity: figures" begin
    ws = ha_run("plain"; text=replace(read(joinpath(HA, "plain.mod"), String), "heterogeneity_simulate(irf=20);" =>
                                      "options_.nograph=0;\nheterogeneity_simulate(irf=20);"))
    @test haskey(ws.oo_, "irfs")
end
