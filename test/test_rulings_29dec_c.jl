# The samplers DIME and online (list of 29 December 2026, evening): the corrected behaviour against an independent answer, Dynare's with replicate_dynare_bugs.
# Octave's own runs are in test_smc_samplers.jl, all with replicate_dynare_bugs.
using Test, Logging, LinearAlgebra, Statistics, Random
import JDyn
const RC = JDyn.JDynCore
const PSC = joinpath(@__DIR__, "ref_smc")
silentc(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
"`f()` and the ids of the bugs it warns about."
function ids_c(f)
    RC.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, unique(String[r.kwargs[:dynare_bug] for r in l.logs if r.group == :dynare_bug])
end
"A case of ref_smc in a fresh folder with changes to its .mod file: workspace, ids, folder. `octave`: Octave's random numbers and operations."
function run_c(case, edits...; replicate=false, octave=false, kw...)
    d = mktempdir()
    cp(joinpath(PSC, case, "dat.csv"), joinpath(d, "dat.csv"))
    mod = only(filter(endswith(".mod"), readdir(joinpath(PSC, case))))
    src = read(joinpath(PSC, case, mod), String)
    for (a, b) in edits
        @assert occursin(a, src) a
        src = replace(src, a => b)
    end
    write(joinpath(d, mod), src)
    prev = RC.set_octave_exact!(octave)
    try
        ws, ids = ids_c(() -> octave ? JDyn.dynare(joinpath(d, mod); random=:octave, mcmc_rng=:octave, replicate_dynare_bugs=replicate, kw...) :
                                       JDyn.dynare(joinpath(d, mod); replicate_dynare_bugs=replicate, kw...))
        return ws, filter(i -> startswith(i, "dime") || startswith(i, "online"), ids), joinpath(d, splitext(mod)[1])
    finally
        RC.set_octave_exact!(prev)
    end
end
"The estimation of a case, for sample_smc."
function est_c(case, edits...; replicate=false, kw...)
    d = mktempdir(); cp(joinpath(PSC, case, "dat.csv"), joinpath(d, "dat.csv"))
    mod = only(filter(endswith(".mod"), readdir(joinpath(PSC, case))))
    write(joinpath(d, mod), replace(read(joinpath(PSC, case, mod), String), edits...))
    silentc() do
        m = JDyn.load(joinpath(d, mod))
        replicate && (m.matlab_options["replicate_dynare_bugs"] = true)
        JDyn.Estimation(m; smoother=false, forecast=0, kw...)
    end
end
const PLAIN = ", bayesian_irf, irf=8, smoother, moments_varendo, forecast=4" => ""

@testset "dime-missing-jacobian: exact distributions" begin
    # Beta(2,3) on (0,1), Gamma(3) above 0, a standard normal, and a uniform whose bounds are widened by 0.01: without the Jacobian the first two become
    # Beta(1,2) and Gamma(2)
    logp(x) = (0 < x[1] < 1 && x[2] > 0 && 0 <= x[4] <= 1) ? log(x[1]) + 2log(1 - x[1]) + 2log(x[2]) - x[2] - x[3]^2 / 2 : -Inf
    lb, ub = [0.0, 0.0, -Inf, -0.01], [1.0, Inf, Inf, 1.01]
    r = Xoshiro(3)
    P0 = hcat(rand(r, 40), 3 .* rand(r, 40), randn(r, 40), rand(r, 40))
    go(jac) = RC._dime_run!(logp, Xoshiro(1), RC._to_unconstrained(P0, lb, ub), [logp(P0[i, :]) for i in 1:40], lb, ub, 2.38 / sqrt(8), 12000, 10, 1e-5, 0.1, 0.999, jac, false)
    m(X) = (vec(mean(X; dims=1)), vec(var(X; dims=1)))
    X, lp = go(true)
    mu, v = m(reshape(X[2001:end, :, :], :, 4))
    @test mu ≈ [0.4, 3.0, 0.0, 0.5] atol = 0.025
    @test v ≈ [0.04, 3.0, 1.0, 1 / 12] rtol = 0.03
    @test all(lp[k, c] ≈ logp(X[k, c, :]) for k in 1:997:12000, c in 1:40)          # stored: the log posterior of the parameters
    mu, v = m(reshape(go(false)[1][2001:end, :, :], :, 4))
    @test mu[1:3] ≈ [1 / 3, 2.0, 0.0] atol = 0.025
    @test v[1:3] ≈ [1 / 18, 2.0, 1.0] rtol = 0.03
    @test v[4] > 1.2 / 12                                                              # pulled to both ends
    # the Jacobian against differences, and far out
    x = [-3.0 -3.0 -3.0 -3.0; 0.1 0.1 0.1 0.1; 2.5 2.5 2.5 2.5]; h = 1e-6
    d = log.((RC._to_constrained(x .+ h, lb, ub) .- RC._to_constrained(x .- h, lb, ub)) ./ 2h)
    @test RC._log_jacobian(x, lb, ub) ≈ vec(sum(d; dims=2)) atol = 1e-7
    @test all(isfinite, RC._log_jacobian([900.0 1 1 -900.0], lb, ub))
end

@testset "DIME in a run" begin
    (a, ia, da), (b, ib, db) = run_c("dime_d1"; octave=true), run_c("dime_d1"; octave=true, replicate=true)
    all5 = ["dime-initial-log-posterior", "dime-logpost-index", "dime-missing-jacobian", "dime-posterior-mean-divisor", "dime-tune-one-more"]
    @test sort(ia) == all5 && sort(ib) == all5
    f, g = RC.mat_read(joinpath(da, "dime", "chains.mat")), RC.mat_read(joinpath(db, "dime", "chains.mat"))
    @test g["chains"] == RC.mat_read(joinpath(PSC, "dime_d1", "chains.mat"))["chains"]
    @test size(a.oo_["lprob"]) == (30, 8) && size(b.oo_["lprob"]) == (31, 8)
    kept = reshape(f["chains"][31:60, :, :], :, 3)
    met = a.oo_["posterior"]["metropolis"]
    @test vec(met["mean"]) ≈ vec(mean(kept; dims=1)) rtol = 1e-12
    @test met["Variance"] ≈ cov(kept; corrected=false) rtol = 1e-10
    @test vec(b.oo_["posterior"]["metropolis"]["mean"]) ≈ vec(sum(reshape(g["chains"][30:60, :, :], :, 3); dims=1)) ./ 3 rtol = 1e-12
    @test vec(a.oo_["posterior"]["metropolis"]["mean"]) ≈ [a.oo_["posterior_mean"]["shocks_std"]["e"], a.oo_["posterior_mean"]["parameters"]["rho"], a.oo_["posterior_mean"]["parameters"]["kappa"]] rtol = 1e-10
    # the first ensemble
    est = est_c("dime_d1", PLAIN)
    for (F, dir, prior) in ((f, da, true), (g, db, false))
        P = RC.mat_read(joinpath(dir, "dime", "particles-1-60.mat"))
        still = [c for c in 1:8 if F["chains"][1, c, :] ≈ P["particles"][:, c]]
        @test !isempty(still)
        for c in still
            lp = JDyn.log_posterior(est, P["particles"][:, c])
            @test F["lprobs"][1, c] ≈ (prior ? lp : lp - RC.logpdf(est.prior, P["particles"][:, c])) rtol = 1e-10
        end
        @test maximum(abs(F["lprobs"][60, c] - JDyn.log_posterior(est, F["chains"][60, c, :])) for c in 1:8) < 1e-9      # the posterior of the parameters
    end
    # tune = niter, and tune = 0
    @test size(run_c("dime_d1", PLAIN, "'tune',30" => "'tune',60")[1].oo_["lprob"]) == (60, 8)
    @test_throws "at least 1" run_c("dime_d1", PLAIN, "'tune',30" => "'tune',0")
    # the log posterior of subsampled draws
    for rep in (false, true)
        est = est_c("dime_d1", PLAIN; replicate=rep)
        mc = RC.as_mcmc(silentc(() -> JDyn.sample_smc(est; method="dime_mcmc")))
        x, lp = silentc(() -> RC._particle_subsample(mc, 40, Xoshiro(1)))
        own = [JDyn.log_posterior(est, x[i, :]) for i in 1:40]
        @test (lp ≈ own) == !rep
    end
end

@testset "dime-missing-jacobian: a model against a grid and Metropolis-Hastings" begin
    # one standard deviation with its posterior against the lower bound
    one = "rho, 0.5, 0, 0.99, uniform_pdf, , , 0, 0.99;\nkappa, normal_pdf, 0.2, 0.1;\nstderr e, normal_pdf, 0.6, 0.2;" => "stderr u, 0.3, uniform_pdf, , , 0.05, 1;"
    est = est_c("dime_d1", PLAIN, one)
    grid = 0.05 .+ ((1:400) .- 0.5) .* 0.95 ./ 400
    lp = [JDyn.log_posterior(est, [v]) for v in grid]
    function moments(w)
        p = exp.(lp .- maximum(lp)) .* w; p ./= sum(p)
        mu = dot(p, grid); mu, sqrt(dot(p, (grid .- mu) .^ 2))
    end
    exact, sd = moments(1.0)
    divided = moments(1 ./ ((grid .- 0.04) .* (1.01 .- grid)))[1]
    @test abs(exact - divided) > 0.3sd
    for (rep, target) in ((false, exact), (true, divided))
        e = est_c("dime_d1", PLAIN, one; replicate=rep)
        X = JDyn.kept_draws(silentc(() -> JDyn.sample_smc(e; method="dime_mcmc", sampler_options="'niter',1500,'tune',1200,'nchain',10")))
        @test abs(mean(X) - target) < 0.1sd
    end
    # beta, gamma, inverse gamma and normal priors against random-walk Metropolis-Hastings. With 720000 draws of that and 140000 of DIME the corrected means were
    # within 0.009 posterior standard deviations and the spreads within 1.5%; Dynare's formula was off by up to 0.51 (rho) and its spread 16% too small
    dime(rep) = JDyn.kept_draws(silentc(() -> JDyn.sample_smc(est_c("dime_d2", PLAIN; replicate=rep); method="dime_mcmc", sampler_options="'niter',3000,'tune',2500,'nchain',20")))
    est, X, B = est_c("dime_d2", PLAIN), dime(false), dime(true)
    x, S = mean(X; dims=1)[:], cholesky(Symmetric(cov(X))).L
    lpx = JDyn.log_posterior(est, x)
    r, D = Xoshiro(5), zeros(60000, 4)
    for k in 1:60000
        c = x .+ 1.19 .* (S * randn(r, 4))
        l = JDyn.log_posterior(est, c)
        log(rand(r)) < l - lpx && ((x, lpx) = (c, l))
        D[k, :] = x
    end
    s = vec(std(D; dims=1))
    off(Z) = abs.(vec(mean(Z; dims=1)) .- vec(mean(D; dims=1))) ./ s
    @test maximum(off(X)) < 0.08
    @test vec(std(X; dims=1)) ≈ s rtol = 0.06
    @test off(B)[2] > 0.3
end

# ====================================================================== the online sampler
"y = x + c x^2 + noise, x = rho x(-1) + e: at order 2 the rules are exact, so the posterior of (stderr e, rho) can be had by numerical integration over x."
function quadratic_model(c, T; seed=1)
    d = mktempdir(); r = Xoshiro(seed)
    x = 0.0; y = zeros(T)
    for t in 1:T
        x = 0.7x + 0.5randn(r); y[t] = x + c * x^2 + 0.3randn(r)
    end
    write(joinpath(d, "dat.csv"), "y\n" * join(string.(y), "\n") * "\n")
    write(joinpath(d, "q.mod"), """
        var y x z; varexo e; parameters rho c; rho = 0.7; c = $c;
        model; y = x + c*x^2; x = rho*x(-1) + e; z = 0.5*z(+1) + x; end;
        steady_state_model; x = 0; y = 0; z = 0; end;
        shocks; var e; stderr 0.5; var y; stderr 0.3; end;
        estimated_params; stderr e, 0.5, uniform_pdf, , , 0.1, 1.2; rho, 0.7, uniform_pdf, , , 0, 0.95; end;
        varobs y;
        """)
    joinpath(d, "q.mod"), y
end
"Posterior means and standard deviations of (stderr e, rho) with uniform priors: the filter on a grid of x, for a grid of parameters."
function exact_posterior(c, y; n=30, m=161)
    S, R = range(0.1, 1.2; length=2n + 1)[2:2:end], range(0, 0.95; length=2n + 1)[2:2:end]
    lp = map(Iterators.product(S, R)) do (s, rho)
        sd = s / sqrt(1 - rho^2)
        x = range(-6sd, 6sd; length=m)
        K = [exp(-0.5 * ((a - rho * b) / s)^2) for a in x, b in x]
        K ./= sum(K; dims=1)
        p = exp.(-0.5 .* (x ./ sd) .^ 2); p ./= sum(p)
        l = 0.0
        for v in y
            p = (K * p) .* exp.(-0.5 .* ((v .- x .- c .* x .^ 2) ./ 0.3) .^ 2)
            t = sum(p); l += log(t); p ./= t
        end
        l
    end
    w = exp.(lp .- maximum(lp)); w ./= sum(w)
    ms, mr = sum(w .* S), sum(w .* R')
    [ms, mr], sqrt.([sum(w .* (S .- ms) .^ 2), sum(w .* (R' .- mr) .^ 2)])
end
"Root mean square error of the posterior means over the seeds, in posterior standard deviations; `wrong`: the faults of Dynare to have."
function online_error(mod, exact, order, wrong; seeds=1:3, N=500, pruning=false)
    m = silentc(() -> JDyn.load(mod))
    isempty(wrong) || (m.matlab_options["replicate_dynare_bugs"] = true)
    pruning && (m.matlab_options["particle.pruning"] = true)
    all_ = ("online-student-weights", "online-resampling-threshold", "online-pruning-states-stuck")
    union!(empty!(RC.CORRECTED_BUGS), setdiff(all_, wrong))
    try
        est = silentc(() -> JDyn.Estimation(m; data=joinpath(dirname(mod), "dat.csv"), order=order, smoother=false, forecast=0, posterior_sampling_method="online"))
        e = map(seeds) do s
            r = silentc(() -> JDyn.sample_smc(est; seed=s, sampler_options="'particles',$N"))
            (r.mean[:, end] .- exact[1]) ./ exact[2]
        end
        return sqrt.(mean(abs2, reduce(hcat, e); dims=2))[:]
    finally
        empty!(RC.CORRECTED_BUGS)
    end
end

@testset "online: posterior means against numerical integration" begin
    mod, y = quadratic_model(0.0, 40)
    exact = exact_posterior(0.0, y)
    est = silentc(() -> JDyn.Estimation(JDyn.load(mod); data=joinpath(dirname(mod), "dat.csv"), order=1, smoother=false, forecast=0))      # the integration against the Kalman filter
    g = [JDyn.log_posterior(est, [s, r]) for s in range(0.1, 1.2; length=61)[2:2:end], r in range(0, 0.95; length=61)[2:2:end]]
    w = exp.(g .- maximum(g)); w ./= sum(w)
    @test sum(sum(w; dims=2) .* range(0.1, 1.2; length=61)[2:2:end]) ≈ exact[1][1] rtol = 1e-3
    right, weights = online_error(mod, exact, 1, ()), online_error(mod, exact, 1, ("online-student-weights",))
    @test maximum(right) < 1 && sum(weights) > 1.2sum(right)                        # (3000 particles, 4 seeds: 0.12 and 0.14; 0.80 and 0.64 with Dynare's weights)
    # the pruned states: at order 2 the first-order state of this model is the state itself, so a run with pruning is the one without it (short, as rounding
    # differences grow with every resampling). With 40 periods and 2000 particles the errors were 0.60 and 0.23 posterior standard deviations, 1.50 and 0.94
    # with Dynare's pruned states that never move (3 seeds).
    mod, y = quadratic_model(1.0, 6)
    short(wrong, pruning) = online_error(mod, (zeros(2), ones(2)), 2, wrong; pruning=pruning, seeds=1:2, N=200)
    @test short((), true) ≈ short((), false) rtol = 1e-8
    @test !isapprox(short(("online-pruning-states-stuck",), true), short((), false); rtol=1e-3)
end

@testset "online in a run" begin
    # pydyn's corrected particles in Octave mode (4b9a7012), whose own evidence is an independent Liu and West filter
    ref = joinpath(@__DIR__, "ref_smc", "online_corrected.txt")
    lines = split.(readlines(ref)); P(name) = reduce(hcat, [parse.(Float64, l[2:end]) for l in lines if l[1] == name])'
    eight(order) = ("order=$order," => "order=$order, nobs=8,", "'particles',120" => "'particles',200")     # (with all 30 periods 120 particles collapse)
    for (case, edits, name, also) in (("online_l1", (eight(1)..., "sub_draws=120" => "sub_draws=200"), "l1", String[]),
                                      ("online_l3", (eight(2)..., ",'second_resampling',1" => ""), "l3", ["online-pruning-states-stuck"]))
        _, ids, dir = run_c(case, edits...; octave=true)
        @test sort(setdiff(ids, ["online-resampling-threshold"])) == sort(vcat(["online-student-weights"], also))
        a = RC.mat_read(joinpath(dir, "online", "parameters_particles_final.mat"))["param"]
        @test a ≈ P(name) rtol = 1e-9
        @test sort(run_c(case; octave=true, replicate=true)[2]) == sort(vcat(["online-resampling-threshold", "online-student-weights"], also))
    end
    for rep in (false, true)                                                         # the variance of the parameter step is frozen, or never
        r, ids = ids_c(() -> JDyn.sample_smc(est_c("online_l1"; replicate=rep, nobs=15); sampler_options="'particles',1000"))
        @test (r.frozen_at > 0) == rep && "online-resampling-threshold" in ids
    end
    # 120 particles: a few take all the weight, and rounding hides it from chol
    @test_throws "particles have collapsed" run_c("online_l1"; octave=true)
end

@testset "online: percentiles, figure, collapsed particles" begin
    r = Xoshiro(2)
    x = randn(r, 2, 101)
    lo, med, up = zeros(2), zeros(2), zeros(2)
    _, ids = ids_c(() -> RC._online_equal_moments!(zeros(2), zeros(2), lo, med, up, x, false))
    @test ids == ["online-percentile-index"]
    for (q, p) in ((lo, 0.025), (med, 0.5), (up, 0.975)), k in 1:2
        at = count(<=(q[k]), x[k, :])
        @test at / 101 >= p && (at - 1) / 101 < p
    end
    @test_throws "multiple of 40" RC._online_equal_moments!(zeros(2), zeros(2), lo, med, up, x, true)
    @test isempty(ids_c(() -> RC._online_equal_moments!(zeros(2), zeros(2), lo, med, up, x[:, 1:80], true))[2])
    sorted = sort(x[1, 1:80]); @test (lo[1], med[1], up[1]) == (sorted[2], sorted[40], sorted[78])
    for n in 1:40
        nr, nc = silentc(() -> RC._online_grid(n, false))
        @test nr * nc >= n && (nr * floor(Int, sqrt(n)) < n || nc == floor(Int, sqrt(n)))
    end
    three = "stderr u, 0.3, uniform_pdf, , , 0.05, 1;\n" => ""
    ws, ids, dir = run_c("online_l1", three, "nograph, " => "", "order=1," => "order=1, nobs=8,", "'particles',120" => "'particles',300", "sub_draws=120" => "sub_draws=300"; plots=true)
    @test "online-subplot-grid" in ids && any(startswith("l1_param_traj1"), readdir(joinpath(dir, "online")))
    @test_throws "grid" run_c("online_l1", three; replicate=true)                      # Dynare draws this figure with nograph too
    # particles that are all the same: advice, not a bare error of chol
    est = est_c("online_l1"; posterior_sampler_options="'particles',40")
    s = RC.OnlineSolver(est, 1, fill(-Inf, 4), fill(Inf, 4), est.options["nl_extensions"])
    same = repeat(Vector{Float64}(est.x0), 1, 40)
    @test_throws "particles have collapsed" silentc(() -> RC._online_run!(s, permutedims(est.data), zeros(length(s.mf0), 40), nothing, same, fill(1 / 40, 40), Xoshiro(1),
                                                                         0.99, 50, false, 0.5, 2, est.names, false))
end
