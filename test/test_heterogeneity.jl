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

# ====================================================================== Dynare's faults, corrected and reproduced (Jacob's rulings of 29 December 2026)
"A case with changes to its text: workspace (or nothing), message of the stop, ids of the `het-` bugs warned about."
function ha_bugs(name, edits...; rep=false, more="", kw...)
    d = mktempdir()
    for f in readdir(HA)
        cp(joinpath(HA, f), joinpath(d, f))
    end
    text = read(joinpath(HA, name * ".mod"), String)
    for (a, b) in edits
        @assert occursin(a, text) a
        text = replace(text, a => b)
    end
    write(joinpath(d, name * ".mod"), text * more)
    JDyn.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    ws, err = nothing, ""
    with_logger(l) do
        redirect_stdout(devnull) do
            try
                ws = dynare(joinpath(d, name * ".mod"); replicate_dynare_bugs=rep, kw...)
            catch e
                err = sprint(showerror, e)
            end
        end
    end
    ws, err, sort(unique(String[r.kwargs[:dynare_bug] for r in l.logs if r.group == :dynare_bug]))
end
ha_G(ws, v, s="Z") = ws.oo_["heterogeneity"]["dr"]["G"][v][s]
ha_irf(ws, k) = ha_vec(ws.oo_["irfs"][k])

@testset "heterogeneity: correlated shocks" begin
    # Z: 0.01; D: 0.002, correlation 0.5: the column of Z is (0.01, 0.001), that of D (0, 0.002 sqrt(1 - 0.25))
    all_ = "irf_shocks=(Z)," => ""
    ws, err, ids = ha_bugs("correlated", all_)
    @test err == "" && ids == ["het-irf-correlated-shocks"]
    for v in ("Y", "K", "r")
        gz, gd = ha_G(ws, v)[1:20, 1], ha_G(ws, v, "D")[1:20, 1]
        @test ha_irf(ws, "$(v)_Z") ≈ 0.01 .* gz .+ 0.001 .* gd rtol = 1e-10
        @test ha_irf(ws, "$(v)_D") ≈ 0.002 * sqrt(0.75) .* gd rtol = 1e-10
    end
    theirs, _, ids = ha_bugs("correlated", all_; rep=true)
    @test ids == ["het-irf-correlated-shocks"]
    @test ha_irf(theirs, "K_Z") ≈ 0.01 .* ha_G(theirs, "K")[1:20, 1] rtol = 1e-12
    rel = ha_bugs("correlated", "irf_shocks=(Z)," => "relative_irf,")[1]
    @test ha_irf(rel, "K_Z") ≈ 100 .* ha_G(rel, "K")[1:20, 1] .+ 10 .* ha_G(rel, "K", "D")[1:20, 1] rtol = 1e-10
    # each shock alone, at its full standard deviation, whatever the order of declaration
    line = "heterogeneity_simulate" => "options_.irf_shock_alone = true;\nheterogeneity_simulate"
    a, err, ids = ha_bugs("correlated", all_, line)
    b = ha_bugs("correlated", all_, line, "varexo Z D;" => "varexo D Z;")[1]
    @test err == "" && isempty(ids)
    for (e, sd) in (("Z", 0.01), ("D", 0.002))
        @test ha_irf(a, "Y_$e") ≈ sd .* ha_G(a, "Y", e)[1:20, 1] rtol = 1e-12
        @test ha_irf(a, "Y_$e") ≈ ha_irf(b, "Y_$e") rtol = 1e-9
    end
    # irf_shocks leaves the random path alone
    one, _, ids = ha_bugs("correlated")
    @test ids == ["het-irf-correlated-shocks", "het-irf-shocks-in-simulation"] && one.oo_["endo_simul"] == ws.oo_["endo_simul"]
    old, _, ids = ha_bugs("correlated"; rep=true)
    @test "het-irf-shocks-in-simulation" in ids && !isapprox(old.oo_["endo_simul"], ws.oo_["endo_simul"]; rtol=1e-6)
end

@testset "heterogeneity: known shocks in a model with a lead" begin
    old, _, ids = ha_bugs("news_lead"; rep=true)
    @test ids == ["het-news-last-shock-lost"] && size(old.oo_["endo_simul"], 2) == 4
    new, _, ids = ha_bugs("news_lead")
    Y = new.oo_["endo_simul"]
    @test ids == ["het-news-last-shock-lost"] && size(Y, 2) == 5
    e = [0.01, 0.02, 0, 0, 0.01]
    k = findfirst(==("Y"), new.model.endo_names)
    @test Y[k, :] ≈ new.oo_["heterogeneity"]["mat"]["y"][k] .+ ha_G(new, "Y")[1:5, 1:5] * e rtol = 1e-10
    one = ha_bugs("news_one")[1]
    @test size(one.oo_["endo_simul"], 2) == 1
    @test occursin("Invalid simulation horizon", ha_bugs("news_one"; rep=true)[2])
    @test isempty(ha_bugs("news_given")[3])                                             # no lead: nothing is lost
end

@testset "heterogeneity: dr.J" begin
    dates(ws) = (x = ws.oo_["heterogeneity"]["dr"]["J"]["res_X"]["Y"]; x[sortperm(x[:, 1]), :])
    right, _, ids = ha_bugs("several_dates")
    @test isempty(ids)
    @test abs.(dates(right)) ≈ abs.([-1 0.2; 0 0.5; 1 0.3]) atol = 1e-15       # nothing reads the field: no warning
    theirs, _, ids = ha_bugs("several_dates"; rep=true)
    @test isempty(ids) && size(dates(theirs)) == (1, 2)
    for line in ("x = oo_.heterogeneity.dr.J.res_X.Y;", "d = oo_.heterogeneity.dr; x = d.J; y = d.J;", "x = getfield(oo_.heterogeneity.dr, 'J');"), rep in (false, true)
        _, err, ids = ha_bugs("several_dates"; rep=rep, more="\n" * line * "\n")
        @test err == "" && ids == ["het-dr-j-overwritten"]
    end
end

@testset "heterogeneity: where Dynare stops, or goes on" begin
    direct, err, ids = ha_bugs("lag_direct")
    aux = ha_bugs("lag_aux")[1]
    @test err == "" && ids == ["het-lagged-input-stops"]
    @test all(isapprox(ha_G(direct, v), ha_G(aux, v); rtol=1e-9) for v in ("Y", "K", "r", "w"))
    op, err, ids = ha_bugs("steady_operator")                                         # X = Y - its steady state: the same deviation as Y
    @test err == "" && ids == ["het-steady-state-operator"]
    @test ha_G(op, "X") ≈ ha_G(op, "Y") atol = 1e-12
    row, err, ids = ha_bugs("row_grid")
    @test err == "" && ids == ["het-d-grid-row"]
    @test ha_G(row, "K") ≈ ha_G(ha_bugs("plain")[1], "K") atol = 1e-12
    missing_ = "heterogeneity_load_steady_state(variable=ssv,tolf=10);" => "set_param_value('Z_ss',NaN);\nheterogeneity_load_steady_state(variable=ssv,tolf=10);"
    for (case, edits, id, what) in (("unconverged", (), "het-time-iteration-unconverged", "have not converged"),
                                    ("plain", (missing_,), "het-nan-residuals-pass", "aggregate equations 1, 2, 3 are NaN"))
        _, err, ids = ha_bugs(case, edits...)
        @test occursin(what, err) && ids == [id]
        _, err, ids = ha_bugs(case, edits...; rep=true)
        @test err == "" && ids == [id]
    end
    @test ha_bugs("calibrate")[2:3] == ("", String[])                                  # a run that reaches none of them
end

@testset "heterogeneity: the derivative at the last grid point" begin
    core = JDyn.JDynCore
    # policies on 3 x 4 points; x is linear in both states, so its slopes are the same everywhere; three choices, the last at the end of both grids
    ga, gb = [0.0, 0.5, 2.0], [0.0, 1.0, 1.5, 4.0]
    x = [k == 1 ? 2ga[i] + 3gb[j] : ga[i] * gb[j] for k in 1:2, i in 1:3, j in 1:4]
    x = reshape(x, 2, 12)
    pa, pb = repeat([0.2, 1.0, 2.0, 2.0], 3), repeat([4.0, 1.2, 4.0], inner=4)
    (ia, wa), (ib, wb) = core._het_bracket(ga, pa), core._het_bracket(gb, pb)
    ind, w = Int32[ia ib], [wa wb]
    inv_h = [1 ./ (ga[ia.+2] .- ga[ia.+1]) 1 ./ (gb[ib.+2] .- gb[ib.+1])]
    E = core._het_expected_dx(x, ind, w, inv_h, ones(1, 1), [3, 4], true)
    @test E[1, 1, :] ≈ fill(2.0, 12) && E[1, 2, :] ≈ fill(3.0, 12)
    @test E[2, 1, :] ≈ pb && E[2, 2, :] ≈ pa
    old = core._het_expected_dx(x, ind, w, inv_h, ones(1, 1), [3, 4])
    @test all(old[1, 1, pa.==2] .== 0) && old[1, 1, pa.<2] ≈ fill(2.0, count(<(2), pa))
    # the distribution: a change da of the choices moves the mean of the first state by the mass times da
    om, da = collect(1.0:12) ./ 78, [0.1 .* (1:12) zeros(12)]
    D = zeros(12)
    core._het_curly_d!(D, 1, 1, 1, ind, w, inv_h, da, om, ones(1, 1), [3, 4], zeros(12), true)
    @test sum(D) ≈ 0 atol = 1e-14
    @test sum(D .* repeat(ga, 4)) ≈ sum(om .* da[:, 1])
    @test sum(D .* repeat(gb, inner=3)) ≈ 0 atol = 1e-14
    core._het_curly_d!(D, 1, 1, 1, ind, w, inv_h, da, om, ones(1, 1), [3, 4], zeros(12))
    @test sum(D .* repeat(ga, 4)) ≈ sum((om .* da[:, 1])[pa.<2])
end
