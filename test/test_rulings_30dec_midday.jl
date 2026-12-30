# Jacob's rulings of 30 December 2026, midday: initial-state-block-ignored, redux-occbin-updated-first-period; the first period's covariance matrix where it has to be repaired;
# starting draws of the ensemble and particle filters; the slice sampler's mode, covariance matrix and bounds; lik_init 4 and 5 with OccBin.
# Dynare's numbers: Octave 8.4 (ref_rulings30d/occbin.mat, make_refs_occbin.py; the others are the printed log posterior, which was the same with and without the block).
using Test, Logging, LinearAlgebra, Statistics, Random
isdefined(@__MODULE__, :REF) || include("common.jl")
const MD = JDyn.JDynCore
const R30M = joinpath(@__DIR__, "ref_rulings30d")
const OCCM = matread(joinpath(R30M, "occbin.mat"))
const BLOCK = "initial-state-block-ignored"
const UPD1 = "redux-occbin-updated-first-period"
quietm(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
"`f()` and the ids of the bugs it warns about."
function idsm(f)
    MD.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, [String(r.kwargs[:dynare_bug]) for r in l.logs if r.group == :dynare_bug]
end
const FISM = "filter_initial_state; q(0)=3; x(0)=-1; end;\n"
const YM = (t = read(joinpath(R30M, "dfull.m"), String);
            col(v) = [parse(Float64, x) for x in split(match(Regex(v * "=\\[(.*?)\\]", "s"), t)[1], ';')]; hcat(col("y1"), col("y2")))
"The small model; `curve`: weight of the square of x(-1); `risk`: of the square of x(+1), which gives a second-order constant;
`bound`: of r (nothing: no bound)."
function modm(; fis=FISM, me=true, curve=0.0, risk=0.0, load=(;), bound=nothing, het="", unit=1.0, extra="")
    b = bound !== nothing
    build("""
    var x q z y1 y2 junk$(b ? " r" : ""); varexo e u; varobs y1 y2; parameters a; a=0.5;
    model; q=$unit*e; x=0.9*x(-1)+u+a*q(-1)/$unit+$curve*x(-1)^2$(risk == 0 ? "" : "+$risk*x(+1)^2"); z=q(-1)/$unit+0.2*x(-1); y1=x+q/$unit$(b ? "-0.2*(1.5*x-r)" : ""); y2=x-0.4*q/$unit; junk=0.9*junk(+1);
    $(b ? "[name='r',relax='LB'] r=1.5*x;\n[name='r',bind='LB'] r=$bound;" : "")
    end;
    $(b ? "occbin_constraints; name 'LB'; bind 1.5*x<$bound; relax 1.5*x>$bound; end;" : "")
    steady_state_model; x=0; q=0; z=0; y1=0; y2=0; junk=0;$(b ? " r=0;" : "") end;
    shocks; var e; stderr 0.8; var u; stderr 1; $(me ? "var y1; stderr 0.5; var y2; stderr 0.4;" : "") end;
    estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
    """ * het * fis * (b ? "occbin_setup;\n" : "") * extra; load...)
end
repm(m) = (m.matlab_options["replicate_dynare_bugs"] = true; m)
estm(m; data=YM, order=1, kw...) = quietm(() -> JDyn.Estimation(m; data=data, order=order, mode_compute=0, mh_replic=0, kw...))
llm(e) = quietm(() -> JDyn.log_likelihood(e, e.x0))
kalmanm(; m=(;), kw...) = llm(estm(modm(; m...); kw...))

@testset "conditional_likelihood with filter_initial_state" begin
    e = estm(modm(; me=false); conditional_likelihood=true)
    a, ids = idsm(() -> JDyn.log_likelihood(e, e.x0))
    @test ids == [BLOCK]
    @test a ≈ kalmanm(; m=(me=false,), lik_init=2, Harvey_scale_factor=0) rtol = 1e-9
    # by hand: q and x follow from the two series, the shocks from their laws of motion
    s, ll = [-1.0, 3.0], 0.0
    for t in axes(YM, 1)
        x, q = [1 1; 1 -0.4] \ YM[t, :]
        u = x - 0.9s[1] - 0.5s[2]
        ll += -log(2pi) - log(0.8) - 0.5 * ((q / 0.8)^2 + u^2) - log(1.4)
        s = [x, q]
    end
    @test a ≈ ll rtol = 1e-9
    prev = MD.set_octave_exact!(true)
    try; @test llm(e) ≈ a rtol = 1e-10; finally; MD.set_octave_exact!(prev); end
    r = estm(repm(modm(; me=false)); conditional_likelihood=true)
    b, ids = idsm(() -> JDyn.log_posterior(r, r.x0))
    @test ids == [BLOCK]
    @test b ≈ -405.519 atol = 6e-4
    n = estm(modm(; me=false, fis=""); conditional_likelihood=true)
    @test idsm(() -> JDyn.log_posterior(n, n.x0)) == (b, String[])
end

const NLM = (("gf", (;)), ("nlkf", (;)), ("gmf", (number_of_particles=2000,)), ("cpf", (number_of_particles=2000,)), ("apf", (number_of_particles=20_000,)), ("sis", (number_of_particles=40_000,)))
@testset "filters of order 2 and higher with filter_initial_state: $f" for (f, kw) in NLM
    # a linear model at order 2: the Kalman filter's likelihood (the data are unlikely, so that the plain particle filters are noisy)
    Y = YM ./ 3
    L, L0 = kalmanm(; data=Y), kalmanm(; data=Y, m=(fis="",))
    @test abs(L - L0) > 0.05
    e = estm(modm(); data=Y, order=2, filter_algorithm=f, kw...)
    a, ids = idsm(() -> JDyn.log_likelihood(e, e.x0))
    @test count(==(BLOCK), ids) == 1
    @test a ≈ L atol = (f in ("gf", "nlkf") ? 1e-6 : f in ("gmf", "cpf") ? 0.1 : 0.4)
    d = estm(repm(modm()); data=Y, order=2, filter_algorithm=f, kw...)
    b, ids = idsm(() -> JDyn.log_likelihood(d, d.x0))
    @test BLOCK in ids
    d0 = estm(repm(modm(; fis="")); data=Y, order=2, filter_algorithm=f, kw...)
    b0, ids = idsm(() -> JDyn.log_likelihood(d0, d0.x0))
    @test b === b0 && !(BLOCK in ids)
end
@testset "Dynare's likelihood of the Gaussian filter with the block" begin
    d = estm(repm(modm(; curve=0.05)); order=2, filter_algorithm="gf", number_of_particles=400)
    @test quietm(() -> JDyn.log_posterior(d, d.x0)) ≈ -169.5014 atol = 6e-5
end
@testset "the initial distribution at order $order" for order in (2, 3)
    run_(fis) = (local e = estm(modm(; curve=0.05, risk=0.01, fis=fis, load=(output=order == 3 ? "third" : "second",)); order=order, filter_algorithm="sis"); (e, quietm(() -> JDyn.nonlinear_filter_likelihood(e, e.x0))[3]))
    (e, r), (_, r0) = run_(FISM), run_("")
    names = e.model.endo_names[e.options["nl"].order_var[e.options["nl"].k2[r.mf0]]]
    want = [n == "x" ? -1.0 : n == "q" ? 3.0 : 0.0 for n in names]
    @test r.StateVectorMean == want && r.StateVectorVariance == r0.StateVectorVariance
    @test r0.StateVectorMean != zero(want)                                       # the second-order constant
    S = MD.semidefinite_root(r.StateVectorVariance)
    X, Xp = MD.initial_particles(r, S, 1000, MD.make_stream(:julia, 0), true, false)
    n = length(want)
    if order == 2
        @test X ≈ Xp                                                             # the deviation is first-order; the second-order part starts at zero
    else
        @test Xp[1:n, :] ≈ X && all(iszero, Xp[n+1:3n, :])
    end
    # a block that states the steady state is not the same as no block
    @test all(iszero, run_("filter_initial_state; x(0)=0; end;\n")[2].StateVectorMean)
end

@testset "online sampler with filter_initial_state, order $order" for order in (1, 2)
    # the estimated parameter does not move the path from the initial state: with the data less that path the run without the block is the same
    text = """
    var x q y1 y2 junk; varexo e u; varobs y1 y2; model; q=e; x=0.9*x(-1)+u+0.5*q(-1); y1=x+q; y2=x-0.4*q; junk=0.9*junk(+1); end;
    steady_state_model; x=0; q=0; y1=0; y2=0; junk=0; end;
    shocks; var e; stderr 0.8; var u; stderr 1; var y1; stderr 0.5; var y2; stderr 0.4; end;
    estimated_params; stderr e, 0.8, gamma_pdf, 0.8, 0.2; end;
    """
    path = [0.9^(t - 1) * (0.9 * -1 + 0.5 * 3) for t in axes(YM, 1)]
    Y = YM ./ 3
    run_(m, Y) = (e = estm(m; data=Y, order=order, posterior_sampling_method="online"); idsm(() -> JDyn.sample_smc(e; seed=1, sampler_options="'particles',200")))
    r, ids = run_(build(text * FISM), Y)
    p, i0 = run_(build(text), Y .- path)
    @test BLOCK in ids && !(BLOCK in i0)
    @test r.particles ≈ p.particles rtol = 1e-8
    n, _ = run_(build(text), Y)
    @test maximum(abs, r.particles - n.particles) > 1e-3
    d, ids = run_(repm(build(text * FISM)), Y)
    d0, _ = run_(repm(build(text)), Y)
    @test BLOCK in ids && d.particles == d0.particles
end

@testset "dsge_var refuses the block" begin
    text(fis) = """
        var x w; varexo e v; parameters r; r=0.8; model(linear); x = r*x(-1) + e; w = 0.5*w(-1) + v + 0.3*x(-1); end;
        shocks; var e; stderr 1; var v; stderr 0.7; end; varobs x w; estimated_params; r, 0.8, normal_pdf, 0.8, 0.05; end;
        $fis
        estimation(datafile='none.csv', dsge_var=1, dsge_varlag=1, mode_compute=0, mh_replic=0) x;
        """
    data = [sin(1.3i + j) + 0.2cos(i^2) for i in 1:40, j in 1:2]
    go(m) = (e = JDyn.Estimation(m; data=data, order=1, mode_compute=0, mh_replic=0, dsge_varlag=1, first_obs=2, nobs=38); JDyn.log_likelihood(e, e.x0))
    F = "filter_initial_state; x(0)=1; end;"
    @test_throws "filter_initial_state block cannot be used with dsge_var" quietm(() -> go(build(text(F))))
    a, ids = idsm(() -> go(repm(build(text(F)))))
    @test BLOCK in ids && a == quietm(() -> go(repm(build(text("")))))
end

@testset "ensemble and particle filters for a bound with filter_initial_state, order $order, $kind" for order in (1, 2), kind in ("full", "late")
    Y = YM ./ 3
    kind == "late" && (Y[1:2, :] .= NaN; Y[1:5, 2] .= NaN)
    L, L0 = kalmanm(; data=Y), kalmanm(; data=Y, m=(fis="",))
    @test abs(L - L0) > (kind == "full" ? 0.05 : 0.01)
    go(; kw...) = (local e = estm(modm(; bound=-1000); data=Y, obc_method="news", obc_order=order, kw...); (e, llm(e)))
    e, a = go(; obc_filter="enkf")
    @test a ≈ L atol = 0.02
    @test go(; obc_filter="enkf", obc_enkf_density="importance", obc_enkf_members=2000)[2] ≈ L atol = 0.1
    for guided in (true, false)
        @test mean(go(; obc_filter="particle", obc_pf_particles=2000, obc_pf_seed=s, obc_pf_guided_start=guided)[2] for s in 0:3) ≈ L atol = (guided ? 0.06 : 0.25)
    end
    big = go(; obc_filter="enkf", obc_enkf_members=30_000)[1]
    s = quietm(() -> MD.enkf_smoother_result(big, big.x0))
    k = quietm(() -> JDyn.smooth(modm(), Y))
    @test maximum(abs, s.shocks - k.shocks) < 0.02
    if order == 1
        @test go(; obc_filter="enkf", obc_method="occbin")[2] ≈ a rtol = 1e-6
        @test_throws "exclude each other" go(; obc_filter="enkf", obc_enkf_burnin=5)
    end
end
@testset "... at order 2: the start lies around the stated value" begin
    kw = (order=1, obc_method="news", obc_order=2)
    tr(fis, f="enkf") = (local e = estm(modm(; bound=-1.2, curve=0.05, fis=fis); obc_filter=f, kw...); quietm(() -> MD._sim_problem(e, e.x0))[1])
    d = MD.FilterDraws(200_000, :random, false, 1)
    a, b = tr(FISM), tr("")
    X, X0 = MD.sf_initial(a, d), MD.sf_initial(b, d)
    n = a.h.n; tot = 3n+1:4n; sv = a.h.sv
    names = a.h.ob.model.endo_names[sv]
    @test vec(mean(X[tot, :]; dims=2))[sv] ≈ [v == "x" ? -1.0 : v == "q" ? 3.0 : 0.0 for v in names] atol = 0.02
    @test cov(X[tot[sv], :]; dims=2) ≈ cov(X0[tot[sv], :]; dims=2) rtol = 1e-10
    @test abs(mean(X0[tot[findfirst(==("x"), a.h.ob.model.endo_names)], :])) > 0.1       # the second-order adjustment without the block
    # the start chosen with the data in view has the same law (order 2, a bound that is reached)
    g(guided, N) = (local e = estm(modm(; bound=-1.2, curve=0.05); data=YM ./ 3, obc_filter="particle", obc_pf_particles=N, obc_pf_guided_start=guided, kw...); llm(e))
    @test g(true, 4000) ≈ g(false, 60_000) atol = 0.15
    # filter_algorithm = enkf, a model without a bound
    f(fis) = (local e = estm(modm(; curve=0.05, fis=fis); order=2, filter_algorithm="enkf"); (e, quietm(() -> MD._sim_smooth_problem(e, e.x0, MD.covariances(e, e.x0)...))[1]))
    (e, t), (_, t0) = f(FISM), f("")
    X, X0 = MD.sf_initial(t, d), MD.sf_initial(t0, d)
    m = length(e.model.endo_names); ix = 2m .+ [e.model.ie["x"], e.model.ie["q"]]
    @test vec(mean(X[ix, :]; dims=2)) ≈ [-1, 3] atol = 0.02
    @test cov(X[ix, :]; dims=2) ≈ cov(X0[ix, :]; dims=2) rtol = 1e-10
    lin = estm(modm(); data=YM ./ 3, order=2, filter_algorithm="enkf")
    @test llm(lin) ≈ kalmanm(; data=YM ./ 3) atol = 0.02
end

@testset "starting draws do not depend on the units of the states: $f, order $order" for f in ("enkf", "particle"), order in (1, 2)
    P = [4.0 1.2 0.3; 1.2 1.0 0.1; 0.3 0.1 0.5]; U = Diagonal([1000.0, 1, 0.01])
    S = MD._sf_start_root(P)
    @test S * S' ≈ P && MD._sf_start_root(U * P * U) ≈ U * S
    @test MD._sf_start_root([2.0 0; 0 0]) ≈ [sqrt(2) 0; 0 0]
    # x and q are correlated through u: q is measured in thousandths
    ll(unit; kw...) = (local e = estm(modm(; unit=unit, curve=order == 2 ? 0.05 : 0.0, bound=-1.2, fis="", extra="shocks; corr e, u = 0.6; end;\n"); data=YM ./ 3, obc_filter=f, obc_method="news",
                                obc_order=order, kw...); llm(e))
    few = f == "enkf" ? (obc_enkf_members=60,) : (obc_pf_particles=200,)
    @test ll(1.0; few...) ≈ ll(1000.0; few...) rtol = 1e-7
end

"Likelihood, smoother and ids of a case of occbin.mat."
function occm(c; rep=false, edits=())
    d = mktempdir()
    write(joinpath(d, "m.mod"), replace(OCCM[c]["mod"], edits...))
    for f in ("dfull", "dmiss"); cp(joinpath(R30M, f * ".m"), joinpath(d, f * ".m")); end
    m = quietm(() -> JDyn.load(joinpath(d, "m.mod")))
    rep && repm(m)
    est = quietm(() -> JDyn.Estimation(m))
    s, ids = idsm(() -> JDyn.smooth(m, occursin("datafile=dmiss", OCCM[c]["mod"]) ? "dmiss" : "dfull"; estimation=est, theta=est.x0, replicate_dynare_bugs=rep))
    (m=m, est=est, s=s, ids=ids)
end
"The largest relative difference of the smoother from Octave's case `c`."
function gapm(r, c)
    o, d = OCCM[c], 0.0
    ix(names) = Dict(v => i for (i, v) in enumerate(names))
    for (f, a, id, names) in (("sm", r.s.smoothed, ix(r.m.endo_names), "xqzs"), ("up", r.s.updated, ix(r.m.endo_names), "xqzs"), ("sh", r.s.shocks, ix(r.m.exo_names), "eu")), n in names
        b = vec(o[f*"_"*n]); d = max(d, maximum(abs, a[:, id[string(n)]] - b) / maximum(abs, b))
    end
    d
end
@testset "smoother_redux with OccBin: updated values in the first period: $c" for (c, full) in (("or0", nothing), ("or1", "o1"), ("orb", "ob"), ("rd", "rdn"))
    d, r = occm(c; rep=true), occm(c)
    @test gapm(d, c) < 1e-7
    @test UPD1 in d.ids && UPD1 in r.ids
    z = r.m.ie["z"]
    last_ = c == "rd" ? 2 : 1                                                    # one diffuse period
    @test all(iszero, d.s.updated[1:last_, z]) && all(!iszero, r.s.updated[1:last_, z]) && d.s.UpdatedVariables["z"][1] == 0
    full === nothing || @test gapm(r, full) < 1e-7
    f = occm(c; edits=("smoother_redux," => "",))
    @test f.s.updated ≈ r.s.updated && f.s.smoothed ≈ r.s.smoothed && !(UPD1 in f.ids)
end

@testset "lik_init 4 and 5 with OccBin: $c" for c in ("o5", "p4", "p4u", "p4i", "p4o", "p4b", "p4s", "p4m", "p5", "p5b", "p5s", "p5r", "p5rb")
    d = occm(c; rep=true)
    @test -quietm(() -> JDyn.occbin_filter(d.est, d.est.x0)).LIK ≈ OCCM[c]["ll"] rtol = 1e-8
    @test gapm(d, c) < 1e-7
    r = occm(c)
    a = -quietm(() -> JDyn.occbin_filter(r.est, r.est.x0)).LIK
    c in ("p4u", "p4i", "p5", "p5b") && @test a ≈ OCCM[c]["ll"] rtol = 1e-8       # no block and no unit root: nothing to correct
    c in ("p4", "p4o") && @test a ≈ OCCM["p4u"]["ll"] rtol = 1e-8                    # occbin-lik-init-4-predicted-twice (test_rulings_30dec_afternoon.jl)
    c in ("p4u", "p4i") && @test a ≈ OCCM["p4u"]["ll"] rtol = 1e-10
    # the bound of the early rejection
    e(base) = quietm(() -> JDyn.occbin_filter(r.est, r.est.x0; base_value=base))
    @test e(a - 1).rejected_at == 0 && e(a + 1000).rejected_at > 0
end
@testset "lik_init = 4 with OccBin and no regime updates: the Kalman filter" begin
    m = modm(; bound=-1000, fis="")
    for i in (4, 5)
        e = estm(m; lik_init=i, occbin=Dict{String,Any}("likelihood.first_period_occbin_update" => Inf))
        @test llm(e) ≈ kalmanm(; m=(fis="",), lik_init=i) rtol = 1e-8       # (the Kalman filter stops updating its gain at riccati_tol)
    end
end

const HETM = "heteroskedastic_shocks; var e; periods 1; scales 0.1; var u; periods 1; scales 0.1; end;\n"
@testset "the first period's covariance matrix is repaired alike in likelihood and smoother: lik_init $li, Harvey $h, algorithm $algo" for li in (2, 5), h in (0.05, 0.6), algo in (1, 2)
    text(het) = """
    var x q z y1 s y2; varexo e u; varobs y1 y2; parameters a; a=0.5;
    model(linear); q=e; x=x(-1)+u+a*q(-1); z=q(-1)+0.2*x(-1); y1=x+q; s=x-q+0.3*u+0.5*z; y2=x-0.4*q; end;
    shocks; var e; stderr 0.8; var u; stderr 1; var y1; stderr 0.5; var y2; stderr 0.4; end;
    estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
    """ * het
    m = build(text(HETM))
    e = estm(m; lik_init=li, Harvey_scale_factor=h, kalman_algo=algo, heteroskedastic_filter=true)
    ll = llm(e)
    s = quietm(() -> JDyn.smooth(m, YM; estimation=e, theta=e.x0, smoothed_state_uncertainty=true, filter_covariance=true))
    # the restricted filter by hand, from the repaired matrix of the states and observed variables
    b = sort(union(e.state_var, s.obs_index))
    G, R, Q = s.G[b, b], s.H[b, :], Matrix(Diagonal([0.64, 1.0]))
    P = li == 2 ? Matrix(h * I(length(b))) : quietm(() -> MD._lik_init5_pstar(G, R, Q, h, (T, R, Q) -> MD.lyapunov_symm(T, R * Q * R')[1]; smoother=true))
    V = R * (0.01Q - Q) * R'
    P1 = MD.add_first_period(P, V, R, Q, true)
    @test eigmin(Symmetric(P .+ V)) < -1e-3                                       # it had to be repaired
    @test eigmin(Symmetric(P1)) > -1e-12
    @test eigmin(Symmetric(P1 - 0.01 * R * Q * R')) > -1e-12                       # at least the first period's shocks
    z = [findfirst(==(i), b) for i in s.obs_index]; H = Diagonal([0.25, 0.16])
    a, Pt, l, store = zeros(length(b)), P1, 0.0, []
    for t in axes(YM, 1)
        v = YM[t, :] - a[z]; F = Pt[z, z] + H; K = Pt[:, z] / F
        l += -0.5 * (2log(2pi) + logdet(F) + dot(v, F \ v))
        push!(store, (a, Pt, v, F))
        a, Pt = G * (a + K * v), G * (Pt - K * Pt[z, :]) * G' + R * Q * R'
    end
    @test ll ≈ l rtol = 1e-9
    r, sm = zeros(length(b)), zeros(size(YM, 1), length(b))
    for t in reverse(axes(YM, 1))
        at, Pt, v, F = store[t]
        E = zeros(length(b), 2); for (i, k) in enumerate(z); E[k, i] = 1; end
        r = E * (F \ v) + (I - Pt * E * (F \ E'))' * (t == size(YM, 1) ? zero(r) : G' * r)
        sm[t, :] = at + Pt * r
    end
    @test s.smoothed[:, b] ≈ sm rtol = 1e-8                                        # the smoother has the same numbers
    @test all(>=(-1e-10), [s.State_uncertainty[i, i, t] for i in axes(s.State_uncertainty, 1), t in axes(s.State_uncertainty, 3)])
    @test maximum(abs, s.smoothed[2:end, :]) < 30 && all(isfinite, s.updated)
    # the complete matrix: the block is that of the likelihood, and the rest makes it a covariance matrix
    n = length(m.endo_names)
    Pf = MD.add_first_period(Matrix(h * I(n)), s.H * (0.01Q - Q) * s.H', s.H, Q, true, b)
    @test eigmin(Symmetric(Pf)) > -1e-10 && Pf ≈ Pf'
    li == 2 && @test Pf[b, b] ≈ P1
    # a valid matrix is left alone
    g = MD.add_first_period(Matrix(10.0 * I(n)), s.H * (0.01Q - Q) * s.H', s.H, Q, true, b)
    @test g == Matrix(10.0 * I(n)) .+ s.H * (0.01Q - Q) * s.H'
end

@testset "slice sampler: what is passed is used" begin
    m = modm(; fis="")
    out(f) = (p = tempname(); v = open(io -> redirect_stdout(() -> with_logger(f, NullLogger()), io), p, "w"); (v, read(p, String)))
    e, t = out(() -> JDyn.Estimation(m; data=YM, order=1, mode_compute=0, mh_replic=0, posterior_sampling_method="slice"))
    @test e.options["prior_trunc"] == 1e-10 && occursin("slice requires bounded support. Setting options_.prior_trunc=1e-10.", t)
    e, t = out(() -> JDyn.Estimation(m; data=YM, order=1, mode_compute=0, mh_replic=0))
    @test e.options["prior_trunc"] == 0 && !occursin("slice", t)
    go(; kw...) = quietm(() -> JDyn.sample_mcmc(e; method="slice", replic=3, nblocks=1, seed=2, kw...))
    r, t = out(() -> JDyn.sample_mcmc(e; method="slice", replic=3, nblocks=1, seed=2))
    @test occursin("prior_trunc=1e-10", t) && size(r.draws) == (1, 3, 1)
    @test r.x0 == [0.5;;]                                                          # Dynare's start: the prior's mode
    @test go(mode=[0.43]).x0 == [0.43;;]
    @test go(mode=[0.43], as_dynare=true).x0 == [0.5;;]
    a = go(mode=[0.43], nblocks=2)
    @test a.x0 == [0.43; 0.43;;] && a.draws[1, :, :] != a.draws[2, :, :]
    b = go(mode=[0.43], cov=[1e-6;;], nblocks=2)
    @test all(x -> 0 < abs(x - 0.43) < 0.05, b.x0)
    # directions
    m2 = build(replace("""
        var x; varexo e; varobs x; parameters a b; a=0.5; b=0; model(linear); x=(a+b)*x(-1)+e; end; shocks; var e; stderr 1; end;
        estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; b, 0, normal_pdf, 0, 0.1; end;
        """, "\n    " => "\n"))
    e2 = estm(m2; data=reshape(sin.(1:20), :, 1))
    C = [1.0 0.8; 0.8 1.0] .* 1e-2
    go2(; kw...) = quietm(() -> JDyn.sample_mcmc(e2; method="slice", replic=3, nblocks=1, seed=2, kw...))
    c = go2(cov=C, sampler_options="'rotated',1")
    @test abs.(c.info[:rotation]) ≈ fill(sqrt(0.5), 2, 2) && c.info[:rotation_widths] ≈ 3 .* sqrt.([0.2e-2, 1.8e-2])
    @test c.x0 ≈ [0.5 0.0]
    @test_logs (:warn, r"the covariance matrix has no effect on this run") match_mode = :any redirect_stdout(() -> JDyn.sample_mcmc(e2; method="slice", replic=1, nblocks=1, cov=C), devnull)
end

@testset "conditional_likelihood with estimated initial states: a stop, not states without effect" begin
    e = estm(modm(; fis="", me=false); conditional_likelihood=true, estimate_initial_states_endogenous_prior=true, posterior_sampling_method="slice")
    @test_throws "conditional_likelihood does not use estimated initial states" llm(e)
end
