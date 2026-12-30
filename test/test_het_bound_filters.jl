# heteroskedastic_shocks in the likelihoods that solve for the shocks (conditional_likelihood, OccBin's inversion filter: Dynare's bug heteroskedastic-filter-ignored,
# Jacob's ruling of 30 December 2026) and in the ensemble and particle filters for a bound. After pydyn's tests/test_het_bound_filters.py (same model and data).
# Dynare's numbers: Octave 8.4, the printed log posterior.
using Test, Logging, LinearAlgebra, Statistics
isdefined(@__MODULE__, :REF) || include("common.jl")
const HB = JDyn.JDynCore
const IGN = "heteroskedastic-filter-ignored"
const YB = [1.2 0.3; 0.4 0.5; -0.6 0.1; -1.5 -0.7; -0.8 -0.9; 0.3 0.2; 0.9 0.6; 1.1 -0.1; -0.2 -0.4; -0.9 0.35]
const HETB = "heteroskedastic_shocks;\nvar e; periods 1 4:6; scales 3 0.5;\nvar v; periods 2:3; values 0.4;\nend;\n"
const OFFB = "heteroskedastic_shocks;\nvar e; periods 1 4:6; scales 3 0;\nvar v; periods 5:7; values 0;\nend;\n"      # one shock off in some periods, both in one
const MEB = "var y1; stderr 0.3;\nvar y2; stderr 0.2;"
"The model: without a bound (`level === nothing`), with one that is never reached (-1000) or often (-0.3). `junk`: JDyn has no second order for purely backward models."
function modb(het=""; level=nothing, extra="")
    i(x) = level === nothing ? "" : x
    text = """
    var x w y1 y2 junk$(i(" i"));
    varexo e v;
    model;
    x = 0.8*x(-1) + e + 0.2*v;
    w = 0.5*w(-1) + v + 0.3*x(-1);
    y1 = x + 0.5*w$(level == -0.3 ? " - 0.1*i" : "");
    y2 = w - 0.3*x;
    junk = 0.9*junk(+1);
    $(i("[name='pol', relax='zlb'] i = 0.5*x;\n[name='pol', bind='zlb'] i = $level;"))
    end;
    steady_state_model;
    x = 0; w = 0; y1 = 0; y2 = 0; junk = 0;$(i(" i = 0;"))
    end;
    $(i("occbin_constraints;\nname 'zlb'; bind i <= $level-1e-8; relax 0.5*x > $level+1e-8;\nend;"))
    shocks;
    var e; stderr 1;
    var v; stderr 0.7;
    $extra
    end;
    varobs y1 y2;
    estimated_params;
    stderr e, 1, normal_pdf, 1, 0.1;
    end;
    $(i("occbin_setup;"))
    """ * het
    build(text)
end
silentb(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
"`f()` and the bugs about changing variances that it warns about."
function idsb(f)
    HB.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, [String(r.kwargs[:dynare_bug]) for r in l.logs if r.group == :dynare_bug && startswith(r.kwargs[:dynare_bug], "heterosk")]
end
estb(m; data=YB, het=true, kw...) = silentb(() -> JDyn.Estimation(m; data=data, order=1, mode_compute=0, mh_replic=0, heteroskedastic_filter=het, kw...))
repb(m) = (m.matlab_options["replicate_dynare_bugs"] = true; m)
"Standard deviations of the shocks by period under HETB."
sdb() = (sd = repeat([1.0 0.7], 10); sd[1, 1] = 3; sd[4:6, 1] .= 0.5; sd[2:3, 2] .= 0.4; sd)

@testset "conditional_likelihood, presample $pre" for (pre, dynare, pydyn) in ((0, -19.1611, -19.150840110979928), (2, -15.3204, -14.942008926429164))
    corr = "corr e, v = 0.3;"
    est = estb(modb(HETB; extra=corr); conditional_likelihood=true, presample=pre)
    a, ids = idsb(() -> JDyn.log_likelihood(est, est.x0))
    @test ids == [IGN]
    # by hand: x and w from zero, the shocks from the two series, their density with each period's covariance matrix
    S, ll = zeros(2), 0.0
    for t in 1:10
        # y1 = x + 0.5 w, y2 = w - 0.3 x
        x, w = [1 0.5; -0.3 1] \ YB[t, :]
        v = w - 0.5S[2] - 0.3S[1]; e = x - 0.8S[1] - 0.2v
        S = [x, w]
        s = sdb()[t, :]
        C = [s[1]^2 0.3s[1]*s[2]; 0.3s[1]*s[2] s[2]^2]
        t > pre && (ll += -log(2pi) - 0.5logdet(C) - 0.5 * dot([e, v], C \ [e, v]) - log(abs(det([1 0.5; -0.3 1] * [1 0.2; 0 1]))))
    end
    @test a ≈ ll rtol = 1e-10
    @test a ≈ pydyn rtol = 1e-9
    # the Kalman filter from the known initial state
    k = estb(modb(HETB; extra=corr); lik_init=2, Harvey_scale_factor=0, presample=pre)
    @test a ≈ silentb(() -> JDyn.log_likelihood(k, k.x0)) rtol = 1e-9
    prev = HB.set_octave_exact!(true)
    try
        @test silentb(() -> JDyn.log_likelihood(est, est.x0)) ≈ a rtol = 1e-10
    finally
        HB.set_octave_exact!(prev)
    end
    r = estb(repb(modb(HETB; extra=corr)); conditional_likelihood=true, presample=pre)
    b, ids = idsb(() -> JDyn.log_posterior(r, r.x0))
    @test ids == [IGN]
    @test b ≈ dynare atol = 6e-5
    p = estb(modb(HETB; extra=corr); conditional_likelihood=true, presample=pre, het=false)
    @test idsb(() -> JDyn.log_posterior(p, p.x0)) == (b, String[])
    f = silentb(() -> HB._dsge_likelihood(est, est.x0; with_lik=true))
    @test sum(f[6]) ≈ -a rtol = 1e-12
end

@testset "inversion filter, a bound that is never reached: $method" for method in ("occbin", "news")
    est = estb(modb(HETB; level=-1000); obc_filter="inversion", obc_method=method)
    a, ids = idsb(() -> JDyn.log_likelihood(est, est.x0))
    k = estb(modb(HETB); lik_init=2, Harvey_scale_factor=0)
    @test a ≈ silentb(() -> JDyn.log_likelihood(k, k.x0)) rtol = 1e-7
    @test ids == [IGN]
end
@testset "inversion filter with the bound, presample $pre" for (pre, dynare, pydyn) in ((0, -19.6019, -19.67217083809624), (2, -15.554, -15.393781582092647))
    run_(m; kw...) = (e = estb(m; obc_filter="inversion", presample=pre, kw...); (e, silentb(() -> JDyn.occbin_filter(e, e.x0))))
    _, r0 = run_(modb(HETB; level=-0.3); het=false)
    e, r = run_(modb(HETB; level=-0.3))
    @test r.filtered_errs ≈ r0.filtered_errs && any(!=(HB.base_regime(1)), r.regime_history)
    z0, z = r0.filtered_errs ./ [1 0.7], r.filtered_errs ./ sdb()
    @test -r.lik ≈ -r0.lik .+ vec(sum(log.([1 0.7]) .- log.(sdb()) .+ (z0 .^ 2 .- z .^ 2) ./ 2; dims=2)) rtol = 1e-7
    @test -r.LIK ≈ pydyn rtol = 1e-7
    _, n = run_(modb(HETB; level=-0.3); obc_method="news")
    @test -n.LIK ≈ pydyn rtol = 1e-6
    m = repb(modb(HETB; level=-0.3))
    d = estb(m; obc_filter="inversion", presample=pre)
    b, ids = idsb(() -> JDyn.log_posterior(d, d.x0))
    @test b ≈ dynare atol = 6e-5
    @test ids == [IGN]
    # the smoother: the shocks do not depend on the variances
    s, s0 = (silentb(() -> JDyn.smooth(modb(HETB; level=-0.3), YB; heteroskedastic_filter=h, occbin=Dict{String,Any}("smoother.inversion_filter" => true))) for h in (true, false))
    @test s.shocks == s0.shocks
    @test s.shocks ≈ r.filtered_errs rtol = 1e-6
end
@testset "shocks switched off where the likelihood solves for them" begin
    go(; kw...) = (e = estb(modb(OFFB; level=-1000); obc_filter="inversion", kw...); silentb(() -> JDyn.occbin_filter(e, e.x0)))
    @test_throws "switches the shock e off in period 4" go()
    @test isfinite(go(presample=7).LIK)
    Z = copy(YB); Z[4:6, 1] .= NaN; Z[5:7, 2] .= NaN                                  # the first shock goes with the first series
    r = go(data=Z)
    sd = repeat([1.0 0.7], 10); sd[1, 1] = 3
    A = [1.0 0.7; -0.3 0.94]
    want = map(1:10) do t
        s = findall(isfinite, Z[t, :])
        isempty(s) ? 0.0 : sum(-log(sd[t, i]) - 0.5log(2pi) - 0.5 * (r.filtered_errs[t, i] / sd[t, i])^2 for i in s) - log(abs(det(A[s, s])))
    end
    @test -r.lik ≈ want atol = 1e-7
    e = estb(modb(OFFB); conditional_likelihood=true)
    @test_throws "switches the shock e off in period 4" silentb(() -> JDyn.log_likelihood(e, e.x0))
    # a shock that the inversion filter does not use, because it has no variance in the shocks block
    m = modb("shocks(overwrite);\nvar e; stderr 1;\nvar v; stderr 0;\nend;\n" * HETB; level=-1000)
    e = estb(m; obc_filter="piecewise_kalman")
    @test_throws "gives v a variance in some periods" HB._ivf_variances(e, [1.0 0; 0 0], [1])
end
@testset "dsge_var" begin
    m() = build("""
        var x w; varexo e v; parameters r; r=0.8;
        model(linear); x = r*x(-1) + e; w = 0.5*w(-1) + v + 0.3*x(-1); end;
        shocks; var e; stderr 1; var v; stderr 0.7; end;
        varobs x w; estimated_params; r, 0.8, normal_pdf, 0.8, 0.05; end;
        """ * HETB * "estimation(datafile='none.csv', dsge_var=1, dsge_varlag=1, mode_compute=0, mh_replic=0) x;\n")
    data = repeat(YB, 4) .+ 0.1 .* [sin(3i + j) for i in 1:40, j in 1:2]
    go(m; het=true) = (e = JDyn.Estimation(m; data=data, order=1, mode_compute=0, mh_replic=0, heteroskedastic_filter=het, dsge_varlag=1, first_obs=2, nobs=38); JDyn.log_likelihood(e, e.x0))
    @test_throws "constant shock variances" silentb(() -> go(m()))
    a, ids = idsb(() -> go(repb(m())))
    @test ids == [IGN] && a == silentb(() -> go(repb(m()); het=false))
end

gapsb(kind) = (Z = copy(YB); kind == "gaps" && (Z[3, 1] = Z[7, 2] = NaN; Z[5, :] .= NaN); kind == "late" && (Z[1, :] .= NaN; Z[1:4, 2] .= NaN); Z)
@testset "ensemble and particle filters on a linear model: $hn, $kind, order $order" for (hn, het) in (("changed", HETB), ("off", OFFB)), kind in ("full", "gaps", "late"), order in (1, 2)
    kw = (data=gapsb(kind), presample=1)
    ex = estb(modb(het; extra=MEB); kw...)
    L = silentb(() -> JDyn.log_likelihood(ex, ex.x0))
    @test abs(L - silentb(() -> (e = estb(modb(het; extra=MEB); kw..., het=false); JDyn.log_likelihood(e, e.x0)))) > 0.25
    m = modb(het; level=-1000, extra=MEB)
    e = estb(m; obc_filter="enkf", obc_method="news", obc_order=order, kw...)
    a, ids = idsb(() -> JDyn.log_likelihood(e, e.x0))
    @test abs(a - L) < (order == 1 ? 0.01 : 0.06) && isempty(ids)
    @test silentb(() -> -JDyn.occbin_filter(e, e.x0).LIK) ≈ a rtol = 1e-9
    # the general code (with the ensembles kept) gives the numbers of the fast one
    @test silentb(() -> -HB._sim_run(e, e.x0; store=true).LIK) ≈ a rtol = 1e-7
    M, N = het == HETB ? (3, 800) : (20, 3000)
    r = map(0:M-1) do s
        p = estb(m; obc_filter="particle", obc_method="news", obc_order=order, obc_pf_seed=s, obc_pf_particles=N, kw...)
        silentb(() -> JDyn.occbin_filter(p, p.x0))
    end
    l = [-x.LIK for x in r]
    @test abs(mean(l) - L) < (M == 3 ? 0.12 : 0.5)          # no shock at all in two periods: much noise (100 runs: ratio of the likelihoods 1.0 +- 0.1, logarithm -0.15)
    if order == 1
        g = estb(m; obc_filter="enkf", obc_method="news", obc_enkf_density="importance", obc_enkf_members=1500, kw...)
        @test abs(silentb(() -> JDyn.log_likelihood(g, g.x0)) - L) < (het == HETB ? 0.15 : 0.4)
        s = silentb(() -> HB.enkf_smoother_result(e, e.x0))
        k = silentb(() -> JDyn.smooth(ex.model, kw.data; heteroskedastic_filter=true))
        @test maximum(abs, s.shocks - k.shocks) < 0.01
    end
end
@testset "ensemble and particle filters with the bound" begin
    m = modb(HETB; level=-0.3, extra=MEB)
    a, b = (silentb(() -> (e = estb(m; obc_filter="enkf", obc_method=x, obc_enkf_members=60); JDyn.log_likelihood(e, e.x0))) for x in ("occbin", "news"))
    @test a ≈ b rtol = 1e-6
    for (order, enkf, pf) in ((1, -20.957576617485348, -20.9090536681075), (2, -20.95863757044051, -20.911937179614913))                   # pydyn's, other random numbers
        e = estb(m; obc_filter="enkf", obc_method="news", obc_order=order, obc_enkf_members=4000)
        @test silentb(() -> JDyn.log_likelihood(e, e.x0)) ≈ enkf atol = 0.02
        l = map(0:3) do s
            p = estb(m; obc_filter="particle", obc_method="news", obc_order=order, obc_pf_seed=s, obc_pf_particles=2000)
            silentb(() -> JDyn.log_likelihood(p, p.x0))
        end
        @test mean(l) ≈ pf atol = 0.06
    end
    # the option without a change of the variances: the same numbers
    n, h = modb(; level=-0.3, extra=MEB), modb("heteroskedastic_shocks;\nvar e; periods 2:4; scales 1;\nend;\n"; level=-0.3, extra=MEB)
    for f in ("enkf", "particle")
        x, y = estb(n; het=false, obc_filter=f, obc_method="news"), estb(h; obc_filter=f, obc_method="news")
        @test silentb(() -> JDyn.log_likelihood(x, x.x0)) == silentb(() -> JDyn.log_likelihood(y, y.x0))
    end
end
@testset "particle filter, fast and general code: $hn, $kind, order $order, $form" for (hn, het) in (("changed", HETB), ("off", OFFB)), kind in ("full", "gaps", "late"), order in (1, 2), form in ("regime", "lcp")
    e = estb(modb(het; level=-0.3, extra=MEB); data=gapsb(kind), obc_filter="particle", obc_method="news", obc_order=order, obc_formulation=form, obc_pf_particles=150)
    fast = silentb(() -> (JDyn.log_likelihood(e, e.x0); HB.obc_filter_result(e)))
    HB._SF_LEAN[] = false
    slow = try silentb(() -> (JDyn.log_likelihood(e, e.x0); HB.obc_filter_result(e))) finally HB._SF_LEAN[] = true end
    @test getfield(fast, :later) !== nothing && getfield(slow, :later) === nothing                    # which code ran
    @test fast.LIK ≈ slow.LIK atol = 1e-7
    @test fast.failed_periods == slow.failed_periods
    for f in (:lik, :ess, :binding_share, :shock_size)
        x, y = getfield(fast, f), getfield(slow, f)
        @test isnan.(x) == isnan.(y) && maximum(abs, replace(x .- y, NaN => 0.0)) < 1e-6 * max(1, maximum(abs, replace(y, NaN => 0.0)))
    end
    x, y = silentb(() -> fast.filtered), slow.filtered                                                  # read later: found by the general code
    @test isnan.(x) == isnan.(y) && maximum(abs, replace(x .- y, NaN => 0.0)) < 1e-12
end
