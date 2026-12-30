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
            res = pf(tr, rows, Y, H; particles=200, draws=same_start(pf_injected(PFREF["$(tag)_draws"]), tr))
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
                                       draws=same_start(pf_injected(NKMREF["pf_draws_o$order"]), tr))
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
        E = JDyn._OpfEval(p, 1, N, m.two)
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

# In a model with little measurement error a filter can lose the state by chance: independent filters whose likelihoods are averaged, and a warning
@testset "particle filter: the average of independent filters (obc_pf_filters)" begin
    tr, rows = nk_transition(2)
    Y, R, _ = simulate_transition(tr, rows, 4, 30, 0.05)
    Y[:, 11] .= NaN
    rs = [pf(tr, rows, Y, R; particles=100, seed=s) for s in JDyn.obc_pf_seeds(3, 4)]
    logmean(x) = (m = maximum(x); m + log(mean(exp.(x .- m))))
    ll = [-r.LIK for r in rs]
    a = JDyn.obc_pf_average(rs)
    @test -a.LIK ≈ logmean(ll) atol = 1e-10
    @test a.filters == ll
    @test -a.lik[1] ≈ logmean([-r.lik[1] for r in rs]) atol = 1e-10            # the density of period 1: the plain mean
    one_ = JDyn.obc_pf_average(rs[1:1])
    @test one_.lik ≈ rs[1].lik atol = 1e-10
    @test one_.filtered ≈ rs[1].filtered atol = 1e-10
    @test one_.ess ≈ rs[1].ess rtol = 1e-10
    # a filter without a value counts as zero
    @test -JDyn.obc_pf_average(vcat(rs, nothing)).LIK ≈ -a.LIK + log(4 / 5) atol = 1e-10
    # the presample is left out of the sum but not of the weights
    @test JDyn.obc_pf_average(rs, 5).LIK ≈ sum(a.lik[6:end]) atol = 1e-10
    e, th = nkm_est(40; PF..., obc_order=2, obc_pf_filters=3)
    v = JDyn.log_likelihood(e, th)
    each = [JDyn.log_likelihood(nkm_est(40; PF..., obc_order=2, obc_pf_seed=s)[1], th) for s in JDyn.obc_pf_seeds(0, 3)]
    @test JDyn.obc_filter_result(e).filters ≈ each
    @test v ≈ logmean(each) atol = 1e-9
    @test sum(JDyn.log_likelihood_contributions(e, th)) ≈ v
    @test occursin("obc_pf_filters", errmsg(() -> nkm_est(40; PF..., obc_pf_filters=0)))
end

@testset "particle filter: warning when the filter has lost the state" begin
    tr, rows = nk_transition(2)
    Y, R, _ = simulate_transition(tr, rows, 4, 40, 0.05)
    r = pf(tr, rows, Y, R; particles=200)
    @test JDyn.obc_pf_lost_from(r) === nothing && 0.3 < mean(r.shock_size) < 2
    bad = copy(Y)
    bad[:, 16:30] .+= 0.02 .* (-1.0) .^ (0:14)'                                # far outside what the model can do
    r = @test_logs (:warn, r"lost the state") match_mode = :any pf(tr, rows, bad, R; particles=200)
    @test 6 <= JDyn.obc_pf_lost_from(r) <= 31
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

# Many observed series and states near a unit root (from a user's report): the first period's likelihood was 25 log points too low with any number of particles
@testset "particle filter: the start of the sample with many persistent states" begin
    K = 10
    names(p) = join(("$p$i" for i in 1:K), " ")
    text = """
var pi y r rn $(names("x")) $(names("w")) $(names("o")); varexo $(names("e")) $(names("v")) er; parameters rho rlb; rho = 0.985; rlb = FLOOR;
model;
y = y(+1) - (r - pi(+1)) + 0.1*x1; pi = 0.99*pi(+1) + 0.1*y + 0.02*x2; rn = 0.8*r(-1) + 0.2*(1.5*pi+0.5*y) + 0.1*er;
[name='rule', relax='zlb'] r = rn;
[name='rule', bind='zlb'] r = rlb;
$(join("x$i = rho*x$i(-1) + e$i; w$i = 0.99*w$i(-1) + 0.5*v$i; o$i = x$i + 0.3*x$(i%K+1) + 0.5*w$i + 0.2*pi;\n" for i in 1:K))end;
occbin_constraints; name 'zlb'; bind rn<rlb; relax rn>rlb; end;
steady_state_model; $(join("$v=0; " for v in split("pi y r rn " * names("x") * " " * names("w") * " " * names("o"))))end;
shocks; $(join("var $v; stderr 1; " for v in split(names("e") * " " * names("v") * " er")))end;
varobs r y $(names("o")); estimated_params; rho, beta_pdf, 0.985, 0.004; end;
"""
    d = mktempdir()
    load_(floor_) = (write(joinpath(d, "many.mod"), replace(text, "FLOOR" => string(floor_))); with_logger(() -> JDyn.load(joinpath(d, "many.mod")), NullLogger()))
    m = load_(-1e6)
    fo = JDyn.first_order(m)
    rng = Xoshiro(4)
    io, T = [findfirst(==(v), m.endo_names) for v in m.varobs], 40
    y, Y = zeros(m.n_endo), zeros(T, length(io))
    for t in -200:T
        y = fo.G * y + fo.H * randn(rng, size(fo.H, 2))
        t > 0 && (Y[t, :] = y[io])
    end
    sd = vec(std(Y; dims=1))
    Y .+= 0.1 .* sd' .* randn(rng, size(Y)...)
    est(model=m; kw...) = (e = with_logger(() -> JDyn.Estimation(model; data=Y, nobs=T, first_obs=1, mode_compute=0, mh_replic=0, kw...), NullLogger());
                           e.H0 .= Matrix(Diagonal((0.1 .* sd) .^ 2)); e)
    exact = let e = est(; occbin=Dict{String,Any}()); JDyn.log_likelihood(e, e.x0); end
    run_(; kw...) = (e = est(; obc_filter="particle", obc_method="news", obc_order=1, kw...); JDyn.log_likelihood(e, e.x0))
    errors = [run_(; obc_pf_particles=500, obc_pf_seed=s) - exact for s in 0:5]
    plain = run_(; obc_pf_particles=500, obc_pf_guided_start=false) - exact
    println("  errors: ", round.(errors; digits=2), ", with the plain start ", round(plain; digits=1))
    @test maximum(abs, errors) < 5
    # the ensemble filter's importance density had the same fault in the first period
    lik1(e) = (JDyn.log_likelihood(e, e.x0); -JDyn.obc_filter_result(e).lik[1])
    first_exact = let e = est(; occbin=Dict{String,Any}()); r = JDyn.occbin_filter(e, e.x0); -(sum(r.lik) == r.LIK ? r.lik[1] : r.lik[1] / 2); end
    first_is = [lik1(est(; obc_filter="enkf", obc_method="news", obc_order=1, obc_enkf_density="importance", obc_enkf_members=400, obc_enkf_seed=k)) for k in 0:3]
    println("  first period, ensemble filter with the importance density: ", round.(first_is .- first_exact; digits=2))
    @test maximum(abs, first_is .- first_exact) < 1
    @test plain < -20
    # a tighter start is another model of the start: for both filters the numbers change; its extreme is a start at the steady state
    for (f, n) in (("particle", (obc_pf_particles=500, obc_pf_initial_scale=0.0)), ("enkf", (obc_enkf_members=200, obc_enkf_initial_scale=0.0)))
        e = est(; obc_filter=f, obc_method="news", obc_order=1, n...)
        tr = JDyn._sim_problem(e, e.x0)[1]
        @test iszero(JDyn.sf_initial(tr, JDyn.FilterDraws(4, :random, false, 0))) && isfinite(JDyn.log_likelihood(e, e.x0))
    end
    @test occursin("initial_scale", errmsg(() -> run_(; obc_pf_initial_scale=2)))
end

# A sample that begins at the bound: the guided start with the model without the bound alone was 9 log points off (and still 3 to 6 with 20,000 particles; found by pydyn)
@testset "particle filter: a sample that begins at the bound" begin
    m = load_copy(joinpath(@__DIR__, "ref_occbin", "occest_nkm.mod"))
    X = matread(joinpath(@__DIR__, "ref_occbin", "occest_nkm_lik.mat"))["X"]
    me = [0.001, 0.0003, 0.0005]
    mk(D; kw...) = (e = with_logger(() -> JDyn.Estimation(m; data=D, nobs=size(D, 1), first_obs=1, mode_compute=0, mh_replic=0, kw...), NullLogger()); e.H0 .= Matrix(Diagonal(me .^ 2)); e)
    e0 = mk(zeros(30, 3) .+ 1; occbin=Dict{String,Any}())
    th = size(X, 1) == e0.n ? X[:, 1] : X[1, :]
    rng = Xoshiro(3)
    U = randn(rng, 30, 3)
    U[8:12, 3] .+= 2.2
    s = JDyn.simulate(JDyn.occbin_at(e0, th), U)
    first_ = findfirst(t -> s.regime_history[t][1][1][1] == 1, 1:30) + 2
    D = s.piecewise[first_:first_+3, e0.obs_decl] .+ me' .* randn(rng, 4, 3)
    ll(N, seed; kw...) = (e = mk(D; obc_filter="particle", obc_method="news", obc_order=1, obc_pf_particles=N, obc_pf_seed=seed, kw...); with_logger(() -> JDyn.log_likelihood(e, th), NullLogger()))
    ref = ll(10000, 1)
    few = [ll(200, k) for k in 1:8]
    println("  reference ", round(ref; digits=2), ", 200 particles: ", round.(few; digits=2))
    @test std(few) < 0.4 && maximum(abs, few .- ref) < 1
    @test abs(ll(10000, 2) - ref) < 0.1
    # the exact value, by integration (one state)
    tr, rows = nk_transition(1)
    Y, H, B = simulate_transition(tr, rows, 4, 80, 0.01)
    t0 = findfirst(t -> B[t] && B[t+1], 1:79) + 1
    Y = Y[:, t0:t0+3]
    L = exact_nk(tr, rows, Y, H)
    r = [-pf(tr, rows, Y, H; particles=50, seed=k, guided_start=true).LIK - L for k in 0:199]
    println("  50 particles against the exact value: mean ", round(mean(r); digits=3), ", sd ", round(std(r); digits=3))
    @test std(r) < 0.25 && abs(mean(exp.(r)) - 1) < 4 * std(exp.(r)) / sqrt(200)
end

# The start of the sample against pydyn, given the same normal draws (make_start_refs.py): orders 1 and 2, both formulations, samples that begin at the bound, two empty
# periods before the first data, and a narrower start
@testset "particle filter: the guided start equals pydyn's" begin
    R = matread(joinpath(FDIR, "pf_start_nkm.mat"))
    for (tag, r) in R
        t0, gap = Int(r["t0"]), Int(r["gap"])
        D = NKMDATA[t0+1:t0+8, :]
        D[1:gap, :] .= NaN
        e, th = nkm_est(8; data=D, obc_filter="particle", obc_method="news", obc_order=Int(r["order"]), obc_formulation=r["form"], obc_pf_initial_scale=Float64(r["scale"]))
        tr, Y, H, _, _ = JDyn._sim_problem(e, th)
        tr.burnin = Int(r["nburn"])
        b = r["burnin"]
        b = ndims(b) == 2 ? reshape(b, size(b)..., 1) : b
        d = JDyn.InjectedDraws(N=size(r["initial"], 2), initial=Matrix{Float64}(r["initial"]), burnin=Dict(t - 1 => Matrix{Float64}(b[:, :, t]) for t in 1:size(b, 3)))
        d = same_start(d, tr)
        total = size(r["X"], 1)-length(e.model.endo_names)+1:size(r["X"], 1)          # (the other blocks are in decision-rule order in pydyn)
        @test JDyn.sf_initial(tr, d)[total, :] ≈ r["plain"][total, :] atol = 1e-10
        X, lw, tot = JDyn._opf_guided_start(tr, d, Matrix{Float64}(Y), H, JDyn.sf_obs_rows(tr, e.obs_decl), 0.05)
        @test X[total, :] ≈ r["X"][total, :] atol = 1e-8
        @test lw ≈ vec(r["lw"]) atol = 1e-6
        @test tot ≈ r["total"] atol = 1e-6
    end
end
