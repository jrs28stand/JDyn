# obc_linearisation = rss | mean (src/obc_rss.jl), obc_order = 3 and obc_pruning (src/obc_ho3.jl): against the real DynareOBC
# (reference files copied from pydyn's reference/dynareobc_octave) and internal consistency; the port of pydyn's
# tests/test_obc_rss.py and tests/test_obc_order3.py.
using Test; include("common.jl")
using Random

const ACC_DIR = joinpath(@__DIR__, "obc", "ho")
acc_ref(name) = matread(joinpath(ACC_DIR, name))
acc_model(name; extra="") = mktempdir() do d
    p = joinpath(d, "$name.mod")
    write(p, read(joinpath(ACC_DIR, "$name.mod"), String) * extra)
    with_logger(NullLogger()) do
        JDyn.load(p; output="third")
    end
end
"DynareOBC's simulation (periods x variables) in the model's variable order."
function acc_endo(m, file)
    r = acc_ref(file)
    nm = [strip(String(x)) for x in vec(r["names"])]
    r, permutedims(r["endo"][[findfirst(==(String(v)), nm) for v in m.endo_names], :])
end
const SHOCKS = reshape(vec(acc_ref("shocks.mat")["ShockSequence"]), :, 1)
const HZ = (horizon=32, check_ahead=32)
solver(ob; form=:lcp, kw...) = form == :lcp ? JDyn.obc_ho(ob; HZ..., kw...) : JDyn.obc_ho_regime(ob; HZ..., kw...)
run_sim(h, S) = h isa JDyn.ObcHO ? JDyn.obc_ho_simulate(h, S) : JDyn.obc_hor_simulate(h, S)
dmax(a, b) = maximum(abs, a .- b)
const FIG = Dict{String,Float64}()                    # the figures quoted in the docs
note!(k, v) = (FIG[k] = max(get(FIG, k, 0.0), v); v)

@testset "obc_linearisation against DynareOBC ($lin)" for lin in (:rss, :mean)
    ob = JDyn.Occbin(acc_model("nk_occ"))
    r, E = acc_endo(ob.model, "ref_$lin.mat")
    for form in (:lcp, :regime)
        h = solver(ob; form=form, order=2, linearisation=lin)
        @test note!("rss point", dmax(h.ys, vec(r["constant"])[1:ob.n])) < 1e-13
        if form == :lcp
            @test note!("rss M", dmax(h.Mf[:, 1:32], r["M"][1:64, :])) < 1e-13
            @test abs(h.sys.cons[1].g_ss - vec(r["constant"])[ob.n+1]) < 1e-13
            @test dmax(h.Mf, JDyn.obc_ho(ob; order=1, HZ...).Mf) > 1e-6
        end
        @test note!("rss path", dmax(run_sim(h, SHOCKS).with_bound, E)) < 1e-12
    end
    @test count(<(1 + 1e-9), E[:, findfirst(==("R"), String.(ob.model.endo_names))]) > 50
    # one-region cubature with DynareOBC's root and Sobol points
    rc, Ec = acc_endo(ob.model, "ref_$(lin)cub.mat")
    @test dmax(Ec, E) > 1e-5
    h = JDyn.obc_ho(ob; order=2, linearisation=lin, cubature=true, qmc_level=9, regions=1, HZ...)
    Rd = real.(rc["Rcc"])
    @test dmax(h.R * h.R', Rd * Rd') < 1e-16
    h.R, h.xi = Rd, acc_ref("sob_o2cub.mat")["x"]
    @test note!("rss cubature", dmax(run_sim(h, SHOCKS).with_bound, Ec)) < 1e-12
    # a nonlinear bound: the constant of the switched equation is its expected residual
    obn = JDyn.Occbin(acc_model("nk_nl_occ"))
    _, En = acc_endo(obn.model, "ref_nl_$lin.mat")
    for form in (:lcp, :regime)
        @test note!("rss nonlinear", dmax(run_sim(solver(obn; form=form, order=2, linearisation=lin), SHOCKS).with_bound, En)) < 1e-12
    end
    # zero shock variance: order 1
    z = zeros(size(ob.model.Sigma_e))
    a = run_sim(JDyn.obc_ho(ob; order=1, Sigma_e=z, HZ...), SHOCKS).with_bound
    b = run_sim(JDyn.obc_ho(ob; order=2, linearisation=lin, Sigma_e=z, HZ...), SHOCKS).with_bound
    @test note!("rss zero variance", dmax(a, b)) < 1e-12
    kw = (order=2, linearisation=lin, cubature=true, qmc_level=7)
    a = run_sim(solver(ob; form=:lcp, kw...), SHOCKS[1:100, :]).with_bound
    b = run_sim(solver(ob; form=:regime, kw...), SHOCKS[1:100, :]).with_bound
    @test note!("rss regime = lcp, cubature", dmax(a, b)) < 1e-8
    # the bound violated at the point
    for form in (:lcp, :regime)
        err = try
            solver(ob; form=form, order=2, linearisation=:rss, Sigma_e=200 .* ob.model.Sigma_e); nothing
        catch e
            e
        end
        @test err isa JDyn.ObcError && err.status == :approximation_point && occursin("risky steady state violates", err.msg)
    end
end

@testset "order 3 against DynareOBC ($name, $form)" for (name, prefix) in (("nk", ""), ("nks", "nks_")), form in (:lcp, :regime)
    ob = JDyn.Occbin(acc_model("$(name)_occ"))
    _, E = acc_endo(ob.model, "$(prefix)ref_o3.mat")
    h = solver(ob; form=form, order=3, pruning=:lan_meyer_gohde)
    @test note!("o3 path", dmax(run_sim(h, SHOCKS).with_bound, E)) < 1e-12
    @test dmax(E, acc_endo(ob.model, "$(prefix)ref_o2.mat")[2]) > 1e-6
    for lin in (:rss, :mean)
        r, El = acc_endo(ob.model, "$(prefix)ref_o3$lin.mat")
        h = solver(ob; form=form, order=3, linearisation=lin)
        form == :lcp && @test note!("o3 lin M", dmax(h.Mf[:, 1:32], r["M"][1:64, :])) < 1e-13
        @test note!("o3 lin path", dmax(run_sim(h, SHOCKS).with_bound, El)) < 1e-12
    end
end

@testset "pruning: the default differs from DynareOBC at the start only (order $order)" for order in (2, 3)
    ob = JDyn.Occbin(acc_model("nks_occ"))
    _, E = acc_endo(ob.model, "nks_ref_o$(order).mat")
    d = vec(maximum(abs, run_sim(solver(ob; order=order), SHOCKS).with_bound .- E; dims=2))
    @test 1e-5 < d[1] < 1e-3 && maximum(d[41:end]) < 1e-11
    @test note!("lmg", dmax(run_sim(solver(ob; order=order, pruning=:lan_meyer_gohde), SHOCKS).with_bound, E)) < 1e-12
end

# DynareOBC counts a point as relevant at its tolerance eps^(1/4) (relative), JDyn at 1e-8: with DynareOBC's root and points the runs
# differ by up to the figure of pydyn's test on the model with an endogenous state (pydyn puts DynareOBC's rule in to show that this is all)
@testset "cubature against DynareOBC ($name, order $order)" for (name, prefix, order, sob) in
        (("nk", "", 3, "sob_o2cub.mat"), ("nks", "nks_", 2, "nks_sob.mat"), ("nks", "nks_", 3, "nks_sob.mat"))
    ob = JDyn.Occbin(acc_model("$(name)_occ"))
    r, E = acc_endo(ob.model, "$(prefix)ref_o$(order)cub.mat")
    h = JDyn.obc_ho(ob; order=order, cubature=true, qmc_level=9, regions=1, pruning=:lan_meyer_gohde, HZ...)
    Rd = real.(r["Rcc"])
    @test dmax(h.R * h.R', Rd * Rd') < 1e-16
    h.R, h.xi = Rd, acc_ref(sob)["x"]
    d = note!("cub $name o$order", dmax(run_sim(h, SHOCKS).with_bound, E))
    @test d < (name == "nk" ? 1e-12 : 2e-5)
end

@testset "order 3: fast maps, quadrature, never binding, regime = LCP ($name)" for name in ("nk", "nks")
    ob = JDyn.Occbin(acc_model("$(name)_occ"))
    h = solver(ob; order=3)
    n, nx = ob.n, ob.n_exo
    rng = MersenneTwister(1)
    y1, y2, y3, o, prev = (s .* randn(rng, n) for s in (0.02, 1e-3, 1e-4, 1e-3, 0.01))
    u = 0.01 .* randn(rng, nx)
    z = JDyn._o3_z!(h.z3, h.o3, y1 .+ y2 .+ y3, y1[h.sv], y2[h.sv], o)
    q = h.qc .+ h.G3 * z
    for c in 1:h.nc
        q[h.rows[1, c]] += dot(view(h.aC, c, :), prev) + dot(view(h.aJ, c, :), u)
    end
    E3 = JDyn.ho_expected_path(h, y1, y2, o, y3)
    @test note!("o3 fast = direct", dmax(q, JDyn.ho_gap_path(h, E3, prev, u))) < 1e-14
    g = solver(ob; form=:regime, order=3)
    a1, Y1, A1 = JDyn.hor_inputs_from_state(g, y1, y2, o, prev, u, y3)
    a2, Y2, A2 = JDyn.hor_inputs_direct(g, y1, y2, o, prev, u, y3)
    @test note!("o3 fast = direct", max(dmax(a1, a2), dmax(Y1, Y2), dmax(A1, A2))) < 1e-14
    # independent of the moment recursion: Gauss-Hermite (3 nodes, exact for the cubic) over every future shock path, 5 periods
    nodes, w = [-sqrt(3.0), 0.0, sqrt(3.0)], [1 / 6, 2 / 3, 1 / 6]
    sd, K = sqrt(h.Sigma[1, 1]), 5
    Eq = zeros(K + 1, n)
    function rec(k, a, b, c, p)
        Eq[k+1, :] .+= p .* (a .+ b .+ c)
        k < K || return
        x1, x2, x3 = a[h.sv], b[h.sv], c[h.sv]
        for (z_, q_) in zip(nodes, w)
            v = [sd * z_]
            b1 = h.ghx * x2 .+ 0.5 .* (h.ghxx * kron(x1, x1) .+ h.ghuu * kron(v, v)) .+ h.ghxu * kron(x1, v) .+ h.cst2
            c1 = copy(JDyn._o3_step!(zeros(n), h.o3, h.ghx, h.ghxx, h.ghxu, x1, x2, x3, v))
            rec(k + 1, h.ghx * x1 .+ h.ghu * v, b1, c1, p * q_)
        end
    end
    rec(0, y1, y2, y3, 1.0)
    @test note!("o3 quadrature", dmax(JDyn.ho_expected_path(h, y1, y2, zeros(n), y3)[1:K+1, :], Eq)) < 1e-14
    # never binding: the pruned third-order simulation
    r = run_sim(h, 0.05 .* SHOCKS)
    @test !any(!iszero, r.wedges)
    dr = JDyn.k_order(ob.model; order=3, ys=ob.ys, params=ob.params, pruning=true)
    ref = JDyn.simulate(dr, 0.05 .* SHOCKS; order=3, pruning=true)
    @test note!("o3 never binding", dmax(r.with_bound, ref isa AbstractMatrix ? ref : ref.y)) < 1e-13
    kw = (order=3, cubature=true, qmc_level=7)
    a = run_sim(solver(ob; form=:lcp, kw...), SHOCKS[1:60, :]).with_bound
    b = run_sim(solver(ob; form=:regime, kw...), SHOCKS[1:60, :]).with_bound
    @test note!("o3 regime = lcp, cubature", dmax(a, b)) < 1e-9
end

@testset "options and refusals (linearisation, order 3, pruning)" begin
    m = acc_model("nks_occ")
    ob = JDyn.Occbin(m)
    _, E = acc_endo(m, "nks_ref_o3.mat")
    kw = (obc_method=:news, obc_horizon=32, obc_check_ahead=32, periods=size(SHOCKS, 1))
    r = JDyn.simulate(ob, SHOCKS; obc_order=3, obc_pruning="lan_meyer_gohde", kw...)
    @test dmax(r.piecewise, E) < 1e-12
    @test r.news.info[1].order == 3 && r.news.info[1].pruning == :lan_meyer_gohde
    nat = acc_model("nks_occ"; extra="\noptions_.occbin.obc_method = 'news';\noptions_.occbin.obc_order = 3;\n" *
                                     "options_.occbin.obc_pruning = 'lan_meyer_gohde';\noptions_.occbin.obc_horizon = 32;\noptions_.occbin.obc_check_ahead = 32;\n")
    r = JDyn.simulate(JDyn.Occbin(nat), SHOCKS; periods=size(SHOCKS, 1), JDyn.mod_options(JDyn.Occbin(nat))...)
    @test dmax(r.piecewise, E) < 1e-12
    ob1 = JDyn.Occbin(acc_model("nk_occ"))
    r1, E1 = acc_endo(ob1.model, "ref_rss.mat")
    r = JDyn.simulate(ob1, SHOCKS; obc_order=2, obc_linearisation="rss", kw...)
    @test dmax(r.piecewise, E1) < 1e-12
    @test r.ys == ob1.ys && dmax(r.news.info[1].approximation_point, vec(r1["constant"])[1:ob1.n]) < 1e-13
    bad(f, text) = (e = try f(); nothing catch e; e end; e isa ArgumentError && occursin(text, e.msg))
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_method=:news, obc_pruning="lan_meyer_gohde"), "obc_order")
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_method=:news, obc_order=3, obc_linearisation="rss", obc_pruning="lan_meyer_gohde"), "obc_linearisation")
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_pruning="lan_meyer_gohde"), "obc_method")
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_linearisation="rss"), "obc_method")
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_method=:news, obc_linearisation="rss"), "obc_order")
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_method=:news, obc_order=3, obc_pruning="kim"), "obc_pruning")
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_method=:news, obc_order=2, obc_linearisation="ergodic"), "obc_linearisation")
    @test bad(() -> JDyn.simulate(ob, SHOCKS; obc_method=:news, obc_order=4), "1, 2 or 3")
    @test bad(() -> JDyn.obc_ho(ob; order=1, linearisation=:mean), "obc_order = 2")
end

for k in sort!(collect(keys(FIG)))
    @printf("  %-28s %.2g\n", k, FIG[k])
end
