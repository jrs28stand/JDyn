# The particle filter with a regime-by-regime proposal (JDynCore/src/obc_pf.jl, docs/OBC_PARTICLE.md): the port of pydyn's
# tests/test_obc_pf.py, plus equality with pydyn given its random draws (obc/filters/make_refs.py).
include(joinpath(@__DIR__, "obc", "filters", "common_filters.jl"))
using Statistics

pf(tr, rows, Y, R; kw...) = JDyn.obc_particle_filter(tr, Y, R, ones(1, 1); obs_rows=rows, kw...)

@testset "particle filter: equal to pydyn given the same draws" begin
    @testset "nk_occ $tag" for (tag, order, form) in (("o1", 1, :auto), ("o2", 2, :auto), ("o2_regime", 2, :regime))
        tr, rows = nk_transition(order; form=form)
        for name in ("full", "gaps")
            r = PFREF["$(tag)_$name"]
            Y, H = Matrix{Float64}(r["Y"]), Matrix{Float64}(r["R"])
            res = pf(tr, rows, Y, H; particles=200, draws=pf_injected(PFREF["$(tag)_draws"]))
            @test -res.LIK ≈ r["loglik"] atol = 1e-8
            @test -res.lik ≈ vec(r["lik"]) atol = 1e-8
            @test res.ess ≈ vec(r["ess"]) atol = 1e-6
            @test res.binding_share ≈ vec(r["share"]) atol = 1e-8
            @test permutedims(JDyn.sf_total(tr, permutedims(res.filtered))) ≈ r["total"] atol = 1e-10
            @test exact_nk(tr, rows, Y, H) ≈ r["exact"] atol = 1e-8
        end
    end
    @testset "NKM $tag" for (tag, order, form, gaps) in (("pf_o1", 1, "lcp", false), ("pf_o2", 2, "lcp", true),
                                                         ("pf_o2_regime", 2, "regime", false), ("pf_o1_regime_gaps", 1, "regime", true))
        e, th = nkm_est(40; data=gaps ? Matrix{Float64}(NKMREF["gaps"]) : NKMDATA, obc_filter="particle", obc_method="news",
                        obc_order=order, obc_formulation=form, obc_pf_particles=100)
        tr, Y, H, Q, _ = JDyn._sim_problem(e, th)
        r = NKMREF[tag]
        res = JDyn.obc_particle_filter(tr, Y, H, Q; particles=100, obs_rows=JDyn.sf_obs_rows(tr, e.obs_decl),
                                       draws=pf_injected(NKMREF["pf_draws_o$order"]))
        @test -res.LIK ≈ r["loglik"] atol = 1e-6
        @test -res.lik ≈ vec(r["lik"]) atol = 1e-6
        @test res.ess ≈ vec(r["ess"]) atol = 1e-5
        @test res.failed_members == 0
    end
end

@testset "particle filter: derivatives of the active set, order $order $form" for (order, form) in ((1, :lcp), (2, :lcp), (2, :regime))
    tr, rows = nk_transition(order; form=form, obs=("c", "pi", "R"))
    h, N, p = tr.h, 200, length(rows)
    X = JDyn.sf_step(tr, zeros(JDyn.sf_dim(tr), N), 2 .* randn(Xoshiro(0), 1, N))[1]
    m = JDyn._OpfModel(tr, rows, ones(1, 1))
    P = JDyn._opf_prepare(m, tr, X)
    w = JDyn._OpfWork(h, h.n, h.ns, h.nx, 1, h isa JDyn.ObcHO ? h.nT : h.nws)
    z = 1.5 .* randn(Xoshiro(1), 1, N)
    function at(z)
        E = JDyn._OpfEval(p, 1, N)
        raw = (obs=zeros(p, N), J=zeros(p, 1, N), ok=fill(false, N))
        JDyn._opf_eval!(E, w, m, P, collect(1:N), z, zeros(p), Matrix{Float64}(I, p, p); raw=raw)
        (raw.obs, raw.J, copy(E.fl), copy(E.c), copy(E.b), raw.ok)
    end
    obs, J, fl, c, b, ok = at(z)
    @test obs ≈ JDyn.sf_step(tr, X, z)[1][rows, :] atol = 1e-13
    @test all(ok) && all(>(0), c) && 0.1 < mean(fl) < 0.9
    d = 1e-6
    up, dn = at(z .+ d), at(z .- d)
    same = (up[3] .== fl) .& (dn[3] .== fl)
    err = vec(maximum(abs.((up[1] .- dn[1]) ./ 2d .- J[:, 1, :]); dims=1))[same]
    @test median(err) < 1e-9 && mean(err .< 1e-7) > 0.95          # the rest straddle a change of spell length
    err = abs.((up[4] .- dn[4]) ./ 2d .- b[1, :])[same]
    @test mean(err .< 1e-7) > 0.95
end

@testset "particle filter: the exact likelihood with the bound, order $order" for order in (1, 2)
    tr, rows = nk_transition(order)
    for name in ("full", "gaps")
        r = PFREF["o$(order)_$name"]
        Y, H = Matrix{Float64}(r["Y"]), Matrix{Float64}(r["R"])
        L = exact_nk(tr, rows, Y, H)
        runs = [pf(tr, rows, Y, H; particles=1000, seed=s) for s in 0:9]
        err = [-a.LIK - L for a in runs]
        println("  order $order $name: mean error ", round(mean(err); digits=3), ", sd ", round(std(err); digits=3))
        @test abs(mean(err)) < 0.12 && std(err) < 0.2          # measured: 0.01-0.04 and 0.10-0.12 (20 seeds)
        @test minimum(minimum(a.ess) for a in runs) > 500
    end
    Y, H = Matrix{Float64}(PFREF["o$(order)_full"]["Y"]), Matrix{Float64}(PFREF["o$(order)_full"]["R"])
    Y[:, 21:24] .= NaN
    res = pf(tr, rows, Y, H; particles=500)
    @test all(res.lik[21:24] .== 0)
    @test -res.LIK ≈ exact_nk(tr, rows, Y, H) atol = 0.6
end

@testset "particle filter: unbiased with few particles" begin
    tr, rows = nk_transition(2)
    Y, H, B = simulate_transition(tr, rows, 4, 80, 0.01)
    t0 = max(findfirst(B) - 1, 1)
    Y = Y[:, t0:t0+3]
    L = exact_nk(tr, rows, Y, H)
    r = [exp(-pf(tr, rows, Y, H; particles=20, seed=s).LIK - L) for s in 0:199]
    @test abs(mean(r) - 1) < 4 * std(r) / sqrt(200) && std(r) < 0.6
end

@testset "particle filter: the proposal is optimal without the bound" begin
    tr, rows = nk_transition(1; sig=0.0004)
    Y, H, B = simulate_transition(tr, rows, 1, 60, 0.05)
    @test !any(B)
    r = pf(tr, rows, Y, H; particles=400, dof=Inf, scale=1.0, defensive=0.0, blind=0.0)
    @test all(isapprox.(r.ess, 400; rtol=1e-6))
    @test -r.LIK ≈ exact_nk(tr, rows, Y, H; sig=0.0004) atol = 0.3
end

@testset "particle filter: threads give the same numbers" begin
    for (order, form) in ((1, :auto), (2, :regime))
        tr, rows = nk_transition(order; form=form)
        r = PFREF["o2_gaps"]
        a, b = [pf(tr, rows, r["Y"], Matrix{Float64}(r["R"]); particles=400, threads=n) for n in (1, 4)]
        @test a.LIK == b.LIK && a.lik == b.lik && a.filtered == b.filtered
    end
end

const PF = (obc_filter="particle", obc_method="news", obc_pf_particles=200)

@testset "particle filter: estimation" begin
    e, th = nkm_est(60; PF..., obc_order=2)
    a = JDyn.log_likelihood(e, th)
    @test isfinite(a) && a == JDyn.log_likelihood(e, th)
    res = JDyn.obc_filter_result(e)
    @test minimum(res.ess) > 80 && maximum(res.binding_share) > 0.9
    @test sum(JDyn.log_likelihood_contributions(e, th)) ≈ a
    b, _ = nkm_est(60; PF..., obc_order=2, obc_pf_particles=800, obc_pf_seed=3)
    @test JDyn.log_likelihood(b, th) ≈ a atol = 2.0
    d = copy(NKMDATA)
    d[1:4:end, 1] .= NaN
    d[31:33, :] .= NaN
    g, _ = nkm_est(60; data=d, PF..., obc_order=2, obc_formulation="lcp")
    @test isfinite(JDyn.log_likelihood(g, th))
    @test all(JDyn.obc_filter_result(g).lik[31:33] .== 0)
end

@testset "particle filter: options and refusals" begin
    e, th = nkm_est(60; me=0.0, PF...)
    @test occursin("measurement error", errmsg(() -> JDyn.log_likelihood(e, th)))
    e, th = nkm_est(60; PF...)
    @test occursin("smoother", errmsg(() -> JDyn.enkf_smoother_result(e, th)))
    for (kw, word) in ((merge(PF, (obc_method="occbin",)), "obc_method"), (merge(PF, (obc_order=3,)), "obc_order"),
                       (merge(PF, (obc_pf_nothing=1,)), "obc_pf_nothing"), (merge(PF, (obc_pf_particles=0,)), "particles"),
                       (merge(PF, (obc_enkf_members=10,)), "obc_enkf_members"), ((obc_pf_particles=100,), "obc_pf_particles"))
        m = errmsg(() -> nkm_est(60; kw...))
        println("  ", m)
        @test occursin(word, m)
    end
    lines = "options_.occbin.obc_filter = 'particle';\noptions_.occbin.obc_method = 'news';\n" *
            "options_.occbin.obc_pf_particles = 64;\noptions_.occbin.obc_order = 2;\n"
    n, th = nkm_est(60; model=with_native(lines))
    s = JDyn.obc_settings(n).sim
    @test s.filter == :particle && s.pf.particles == 64 && s.order == 2
    @test isfinite(JDyn.log_likelihood(n, th))
    # keywords take precedence over the file's lines
    n, th = nkm_est(60; model=with_native(lines), obc_pf_particles=32)
    @test JDyn.obc_settings(n).sim.pf.particles == 32
    two = deepcopy(NKM)
    push!(two.occbin_constraints, two.occbin_constraints[1])
    m = errmsg(() -> nkm_est(60; model=two, PF...))
    println("  ", m)
    @test occursin("one occasionally binding constraint", m)
    for (line, word) in (("options_.occbin.obc_cubature = true;\n", "obc_cubature"),
                         ("options_.occbin.obc_linearisation = 'rss';\n", "obc_linearisation"))
        m = errmsg(() -> nkm_est(60; model=with_native(line), PF...))
        println("  ", m)
        @test occursin(word, m)
    end
end

@testset "estimation lines the other filters do not use are refused" begin
    for line in ("options_.occbin.obc_order = 2;\n", "options_.occbin.obc_cubature = true;\n",
                 "options_.occbin.obc_qmc_level = 3;\n", "options_.occbin.obc_periods_of_uncertainty = 4;\n",
                 "options_.occbin.obc_pf_particles = 64;\n", "options_.occbin.obc_enkf_members = 64;\n")
        m = with_native(line)
        key = match(r"obc_\w+", line).match
        @test occursin(key, errmsg(() -> nkm_est(30; model=m, obc_filter="inversion")))
    end
    @test occursin("obc_order", errmsg(() -> nkm_est(30; obc_order=2)))
end

# NKM, bound binding often: in period 19 the shocks that fit the data without the bound have no model solution. The search gave
# up there (standard deviation over seeds: 3); it now starts closer to zero shocks. The data are pydyn's (tests/data).
@testset "particle filter: the search starts closer when its start has no solution" begin
    f = matread(joinpath(FDIR, "pf_guide_nkm.mat"))
    e, _ = nkm_est(60; obc_filter="particle", obc_method="news", obc_order=1, obc_formulation="lcp", obc_pf_particles=200)
    tr, _, _, Q, _ = JDyn._sim_problem(e, vec(f["theta"]))
    r = [JDyn.obc_particle_filter(tr, f["Y"], f["R"], Q; particles=400, seed=s, obs_rows=JDyn.sf_obs_rows(tr, e.obs_decl)) for s in 0:3]
    @test maximum(maximum(x.unguided) for x in r) == 0
    @test minimum(minimum(x.ess) for x in r) > 0.3 * 400
    @test std([-x.LIK for x in r]) < 0.6
    println("  log likelihoods: ", round.([-x.LIK for x in r]; digits=2))
end

@testset "particle filter: average of independent filters" begin
    tr, rows = nk_transition(2)
    r0 = PFREF["o2_full"]
    Y, H = copy(Matrix{Float64}(r0["Y"])), Matrix{Float64}(r0["R"])
    Y[:, 10] .= NaN
    rs = [pf(tr, rows, Y, H; particles=100, seed=s) for s in JDyn.JDynCore._opf_seeds(3, 4)]
    ll = [-r.LIK for r in rs]
    lme(v) = maximum(v) + log(sum(exp.(v .- maximum(v))) / length(v))
    a = JDyn.obc_average_filters(rs)
    @test -a.LIK ≈ lme(ll) atol = 1e-10
    @test a.filters ≈ ll
    @test -a.lik[1] ≈ lme([-r.lik[1] for r in rs]) atol = 1e-10
    one_ = JDyn.obc_average_filters(rs[1:1])
    @test one_.lik ≈ rs[1].lik atol = 1e-10
    @test one_.filtered ≈ rs[1].filtered atol = 1e-10
    @test one_.ess ≈ rs[1].ess rtol = 1e-10
    @test -JDyn.obc_average_filters(vcat(rs, [nothing])).LIK ≈ -a.LIK + log(4 / 5) atol = 1e-10
    @test JDyn.obc_average_filters(rs; presample=5).LIK ≈ sum(a.lik[6:end]) atol = 1e-10
    @test JDyn.obc_lost_from(rs[1]) === nothing && 0.3 < sum(rs[1].shock_size) / length(rs[1].shock_size) < 2
    bad = copy(Matrix{Float64}(r0["Y"]))
    n = size(bad, 2)
    bad[:, n-14:n] .+= 0.02 .* permutedims((-1.0) .^ (0:14))         # far outside what the model can do
    r = @test_logs (:warn, r"lost the state") match_mode = :any pf(tr, rows, bad, H; particles=200)
    @test JDyn.obc_lost_from(r) !== nothing
end

@testset "particle filter: obc_pf_filters in the estimation" begin
    base = merge((; PF...), (obc_order=2,))
    e, th = nkm_est(40; base..., obc_pf_filters=3)
    a = JDyn.log_likelihood(e, th)
    each = [(q = nkm_est(40; base..., obc_pf_seed=s)[1]; JDyn.log_likelihood(q, th)) for s in JDyn.JDynCore._opf_seeds(0, 3)]
    @test a ≈ maximum(each) + log(sum(exp.(each .- maximum(each))) / 3) atol = 1e-9
    @test occursin("obc_pf_filters", errmsg(() -> nkm_est(40; base..., obc_pf_filters=0)))
end
