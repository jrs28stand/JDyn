# slice-initial-states-fixed-values with estimated initial states that obey exact relations: a slice step in one parameter against the exact posterior of that parameter (the
# likelihood of the usual estimation on a grid). After pydyn's tests/test_slice_tied_states.py, with its data. Second review of 30 December 2026, FI-10.
using Test, Logging, LinearAlgebra, Statistics, Random
isdefined(@__MODULE__, :REF) || include("common.jl")
const TS = JDyn.JDynCore
const YTS = [0.399, 0.195, 0.7241, 0.3029, 0.6167, 0.6298, 0.0247, 0.1212, 0.0551, -0.2706, -0.5731, -0.49, -0.1872, -0.9713, -1.2674, -1.6586, -1.3458, -1.6006, -1.8262, -1.3485,
             -0.4937, -1.3939, -1.6659, -1.3109, -1.1655, -0.4514, 0.0079, -0.1593, 0.5969, 1.6934, 1.7772, 1.1185, 1.57, 1.3504, 1.3849, 1.0317, 0.8769, 1.1494, 0.319, 0.7387]
const XTS = [-0.8622, -0.1012, 0.0628, -0.1438, 0.8364, -0.0135, 0.9822, -0.3676, -0.729, -0.592, -0.1005, -0.5169, 0.0095, -0.1798, -0.4679, -0.6038, -0.9517, -1.0777, -1.6966, -1.9508,
             -1.0217, -0.5229, -0.6631, -1.8255, -1.4339, -1.6573, -1.5136, -1.1746, -0.351, 0.3245, 1.0906, 1.0435, 0.659, 0.7899, 0.6176, 0.8455, 0.2998, -0.2363, -0.4146, -0.2919]
quietts(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
headts(k) = "varexo e u; parameters rho a k; rho=0.8; a=0.5; k=$k;\n"
endts(prior, obs) = "shocks; var e; stderr 0.5; var u; stderr 0.5; end;\nestimated_params; k, $prior; end; varobs $obs;\n"
const CASETS = Dict(
    # the relation s = y - x + k has a constant: the steady state moves with k
    "constant" => ("var y x s;" * headts(0) * "model(linear); y=rho*y(-1)+e; x=a*x(-1)+0.3*(s(-1)+x(-1)-k)+u; s=y-x+k; end;\nsteady_state_model; y=0; x=0; s=k; end;\n" *
                   endts("normal_pdf, 0, 0.5", "y s"), hcat(YTS, YTS .- XTS .+ 0.7), false),
    # w = k*y: the space the states live in moves with k
    "slope" => ("var y x w;" * headts(1) * "model(linear); y=rho*w(-1)/k+e; x=a*x(-1)+0.3*y(-1)+u; w=k*y; end;\n" * endts("inv_gamma_pdf, 1, 0.25", "x w"), hcat(XTS, YTS), false),
    "slope-loglinear" => ("var y x w;" * headts(1) * "model; log(y)=0.5*(1-rho)+rho*log(w(-1))/k+e; log(x)=a*log(x(-1))+0.3*(log(y(-1))-0.5)+u; log(w)=k*log(y); end;\n" *
                          "steady_state_model; y=exp(0.5); x=1; w=y^k; end;\n" * endts("inv_gamma_pdf, 1, 0.25", "x w"), hcat(exp.(XTS), exp.(YTS .+ 0.5)), true))
function estts(name; kw...)
    text, data, log_ = CASETS[name]
    quietts(() -> JDyn.Estimation(build(text); data=data, order=1, mode_compute=0, mh_replic=0, loglinear=log_, kw...))
end
statests(name) = estts(name; estimate_initial_states_endogenous_prior=true, posterior_sampling_method="slice")
"Mean and standard deviation of k's posterior in the usual estimation."
function exactts(name)
    est = estts(name)
    grid = est.x0[1] > 0.5 ? range(0.02, 2.6, 517) : range(-1.5, 3.0, 901)
    b = TS.prior_bounds(est.prior, 1e-10)
    lp = quietts(() -> [JDyn.log_posterior(est, [g]; bounds=b) for g in grid])
    w = exp.(lp .- maximum(lp)); w ./= sum(w)
    m = dot(w, grid)
    m, sqrt(dot(w, (grid .- m) .^ 2))
end
"`n` draws of k, the initial states drawn from the smoother after each step."
function chaints(name, n; replicate=false, rotated=false)
    est = statests(name)
    b = TS.prior_bounds(est.prior, 1e-10)
    is = TS.InitStates(est, b, b; replicate_bugs=replicate)
    k, r = findfirst(==("k"), est.names), Xoshiro(4)
    logpost(v) = JDyn.log_posterior(est, v; bounds=b)
    z = TS.draw_init_state(is, true, Float64.(est.x0), NaN, r)[1]
    out, worst = zeros(n), 0.0
    for i in 1:n
        if rotated
            v = zeros(est.n, 1); v[k] = 1
            z, lp, _ = TS.rotated_slice_iteration(logpost, z, b[1], b[2], v, [0.6], r; init_states=is)
            z, lp, _ = TS.draw_init_state(is, (false, 1), z, lp, r)
        else
            z, lp, _, _ = TS.slice_iteration(logpost, z, b[1], b[2], fill(0.6, est.n), r, nothing, false, NaN; init_states=is, replicate_bugs=replicate)
        end
        worst = max(worst, abs(lp - logpost(z)))
        out[i] = z[k]
    end
    out, worst
end
@testset "a step in a parameter that moves the relation between the states: $name$(rotated ? ", rotated" : "")" for name in ("constant", "slope", "slope-loglinear"), rotated in (false, true)
    m, s = exactts(name)
    draws, worst = quietts(() -> chaints(name, 2000; rotated=rotated))
    se = std(vec(mean(reshape(draws, :, 20); dims=1))) / sqrt(20)
    println("  ", name, rotated ? " (rotated)" : "", ": exact ", round.((m, s); digits=4), ", draws ", round.((mean(draws), std(draws)); digits=4), " +- ", round(se; digits=4))
    @test worst < 1e-8                                                      # the kernel that the sampler reports is that of the point
    @test se < 0.08s
    @test abs(mean(draws) - m) < 4se
    @test std(draws) ≈ s rtol = 0.12
end
@testset "the warning, and models whose states are free" begin
    said(f) = (TS.reset_dynare_bug_warnings!(); l = Test.TestLogger(min_level=Logging.Warn); with_logger(() -> redirect_stdout(f, devnull), l);
               [String(r.kwargs[:dynare_bug]) for r in l.logs if r.group == :dynare_bug])
    BUG = "slice-initial-states-fixed-values"
    @test count(==(BUG), said(() -> chaints("slope", 3))) == 1
    free = build("var y x;" * headts(0) * "model(linear); y=rho*y(-1)+e; x=a*x(-1)+0.3*y(-1)+k*e+u; end;\n" * endts("normal_pdf, 0, 0.5", "y x"))
    est = quietts(() -> JDyn.Estimation(free; data=hcat(YTS, XTS), order=1, mode_compute=0, mh_replic=0, estimate_initial_states_endogenous_prior=true, posterior_sampling_method="slice"))
    @test !(BUG in said(() -> JDyn.sample_mcmc(est; replic=3, nblocks=1, seed=1)))
end
