# Round eis (16 Dec): estimate_initial_states_endogenous_prior ported as Dynare 7.2 runs it (docs/EIS_PROGRESS.md). References in test/ref_eis:
# Octave 8.4 + Dynare 7.2 runs of Dynare's tests/estimation/slice/bf.mod (the `if ~isoctave` guard removed; the posterior-stage options removed in
# bf_eis.mod, the MCMC is the same) and of short variants of tests/estimation/slice/fs2000_estimate_initial_states.mod (p_*.mod, two draws each),
# one per combination Dynare runs: their Metropolis-Hastings draws (octave_chains.mat). Every run here is in Octave mode with Dynare's bugs
# reproduced and Octave's random numbers replayed (the testing standard).
using Test; include("common.jl")
using MAT, Logging, LinearAlgebra, Random

const EREF = joinpath(@__DIR__, "ref_eis")
const EJC = JDyn.JDynCore
const FS2000_INC = joinpath(DYNARE_SRC, "tests", "estimation", "slice", "fs2000.inc")
const OCHAINS = matread(joinpath(EREF, "octave_chains.mat"))

"Run `name` (a .mod file of test/ref_eis, or `src`) in a fresh folder under the testing standard; returns the folder."
function eis_run(name; src=read(joinpath(EREF, name * ".mod"), String), files=String[], replay=nothing, replicate=true)
    d = mktempdir()
    write(joinpath(d, name * ".mod"), src)
    isfile(FS2000_INC) && cp(FS2000_INC, joinpath(d, "fs2000.inc"))
    for (f, as) in files
        cp(f, joinpath(d, as))
    end
    prev = EJC.set_octave_exact!(true)
    ws = try
        go() = with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, name * ".mod"); output="second", random=:octave, mcmc_rng=:octave, particle_rng=:octave,
                        replicate_dynare_bugs=replicate)
        end
        replay === nothing ? go() : EJC.replay_using(_ -> go(), replay)
    finally
        EJC.set_octave_exact!(prev)
    end
    EIS_LAST_WARNED[] = EJC.dynare_bugs_warned()
    EIS_LAST_WS[] = ws
    d
end
const EIS_LAST_WARNED = Ref{Vector{String}}(String[])
const EIS_LAST_WS = Ref{Any}(nothing)
eis_chain(d, name, f) = matread(joinpath(d, name, "metropolis", f * ".mat"))
"The error message of running `src` (or nothing)."
eis_error(name, src; kw...) = try
    eis_run(name; src=src, kw...); nothing
catch e
    sprint(showerror, e)
end

@testset "eis: OccBin (Dynare's bf.mod): PKF from the estimated initial states, fast rejection, OccBin smoother draws" begin
    bfdata = joinpath(@__DIR__, "obc", "est", "occest_bf_data.mat")          # Dynare's tests/estimation/slice/datafile.mat
    d = eis_run("bf_eis"; files=[(bfdata, "datafile.mat")])
    j = eis_chain(d, "bf_eis", "bf_eis_mh1_blck1"); o = OCHAINS["bf_mh1_blck1"]
    # 20 slice draws (1103 likelihood evaluations in Octave and in JDyn, every one at the same point). The piecewise Kalman filter and the OccBin
    # smoother of the initial-state draws are not in Octave's operation order (docs/METHODS_AUDIT.md row 193): the draws agree to 2.5e-16, the log
    # posteriors to 2.5e-12 (traced, docs/EIS_PROGRESS.md)
    @test size(j["x2"]) == size(o["x2"]) == (20, 8)
    @test maximum(abs.(j["x2"] .- o["x2"])) < 1e-14
    @test maximum(abs.(j["logpo2"] .- o["logpo2"])) < 1e-9
    # the likelihood at the initial values (Dynare prints 573.5022) and the unconditional likelihood of draw_init_state_from_smoother's check
    m = load_copy(joinpath(EREF, "bf_eis.mod"); extra=[bfdata])
    cp(bfdata, joinpath(m.mod_dir, "datafile.mat"); force=true)
    est = with_logger(NullLogger()) do; JDyn.Estimation(m); end
    @test est.names == ["stderr epsu", "stderr epsr", "init rlag", "init u", "init q", "phip", "rhop", "rhor"]
    @test abs(JDyn.log_posterior(est, est.x0) - 573.5022029524675) < 1e-9
    @test isfinite(JDyn.log_posterior(est, est.x0; unconditional=true))
    # fast rejection: a threshold above the posterior stops the PKF early (the value is then an upper bound, below the threshold)
    lp = JDyn.log_posterior(est, est.x0)
    r = JDyn.JDynCore.rejection_log_posterior(est, est.x0, lp + 50.0)
    @test r < lp + 50.0
    @test JDyn.JDynCore.rejection_log_posterior(est, est.x0, lp - 50.0) == lp
end

@testset "eis: OccBin classical smoother from the estimated initial states (mode_file, mh_replic=0)" begin
    bfdata = joinpath(@__DIR__, "obc", "est", "occest_bf_data.mat")
    d = eis_run("bf_sm"; src=read(joinpath(EREF, "bf_sm.mod"), String), files=[(bfdata, "datafile.mat"), (joinpath(EREF, "bf_mode.mat"), "bf_mode.mat")])
    o = matread(joinpath(EREF, "octave_bf_smoother.mat"))
    oo = EIS_LAST_WS[].oo_
    n = 0
    for (k, v) in o
        fld, var = split(k, "_"; limit=2)
        # PKF smoother (not in Octave's operation order): <= 1e-15 seen
        @test maximum(abs.(vec(v) .- vec(Float64.(oo[fld][var])))) < 1e-13
        n += 1
    end
    @test n == 17
end

@testset "eis: the combinations Dynare runs, bit for bit against Octave" begin
    for name in ("p_log", "p_fast", "p_dirs", "p_fis", "p_ka2", "p_trend2", "p_load", "p_prev", "p_rot3")
        d = eis_run(name)
        for f in sort(filter(k -> startswith(k, name * "_mh"), collect(keys(OCHAINS))))
            j = eis_chain(d, name, f); o = OCHAINS[f]
            @test j["x2"] == o["x2"]
            @test j["logpo2"] == o["logpo2"]
        end
    end
    # missing observations: the data file of the Octave run (the .mod file sets two observations to NaN with evalin, which JDyn does not run)
    src = read(joinpath(EREF, "p_miss2.mod"), String)
    src = replace(src, r"evalin\('base'[^\n]*\n" => "", "datatomfile('fsdat_miss'" => "datatomfile('fsdat_unused'", "datafile=fsdat_miss" => "datafile=fsdat_miss_oct")
    d = eis_run("p_miss2"; src=src, files=[(joinpath(EREF, "fsdat_miss_oct.m"), "fsdat_miss_oct.m")])
    @test eis_chain(d, "p_miss2", "p_miss2_mh1_blck1")["x2"] == OCHAINS["p_miss2_mh1_blck1"]["x2"]
    # two chains (prior draws of the starting points: Octave's randg replayed)
    d = eis_run("p_nb2"; replay=joinpath(EREF, "p_nb2_randg.jsonl"))
    for b in 1:2
        @test eis_chain(d, "p_nb2", "p_nb2_mh1_blck$b")["x2"] == OCHAINS["p_nb2_mh1_blck$b"]["x2"]
    end
end

@testset "eis: what Dynare 7.2 stops on gives its message" begin
    base = read(joinpath(EREF, "p_log.mod"), String)
    v(opt) = replace(base, ",loglinear" => opt)
    for (opt, msg) in ((",conditional_likelihood", "draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother"),
                       (",endogenous_prior", "Endogenous prior not supported with non-stationary models"),
                       (",kalman_algo=3", "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings"),
                       (",diffuse_filter", "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings"),
                       (",posterior_sampler_options=('use_prior_draws',1)", "never finds a valid prior draw"))
        e = eis_error("p_err", v(opt))
        @test e !== nothing && occursin(msg, e)
    end
    het = replace(v(",heteroskedastic_filter"), "estimation(" => "heteroskedastic_shocks;\nvar e_a;\nperiods 100:120;\nscales 2;\nend;\nestimation(")
    e = eis_error("p_err", het)
    @test e !== nothing && occursin("nonconformant", e)
    # the draw options without the option: slice_sampler.m reads M_.endo_initial_state.values
    nooption = replace(replace(base, ",loglinear" => ",posterior_sampler_options=('draw_init_state_from_smoother',1)"), "estimate_initial_states_endogenous_prior," => "")
    e = eis_error("p_err", nooption)
    @test e !== nothing && occursin("structure has no member 'values'", e)
end

@testset "eis: registered Dynare bugs (both settings)" begin
    # mode-hessian-init-states: dynare_estimation_1.m reshapes the Hessian at the mode with nx leaving out the initial states
    # (with slice_initialize_with_mode: without it check_posterior_sampler_options.m sets mode_compute = 0 and cova_compute = 0 for the slice)
    src = replace(read(joinpath(EREF, "p_log.mod"), String), ",loglinear" => ",posterior_sampler_options=('slice_initialize_with_mode',1)",
                  "mode_compute=0" => "mode_compute=4")
    e = eis_error("p_mode", src)
    @test e !== nothing && occursin("reshape: can't reshape 1x169 array to 9x9 array", e)
    # corrected: the Hessian covers every estimated parameter, the initial states included (mh_replic=0: this model's Hessian at the mode is not
    # positive definite, on which the sampler's chol(vv) would stop, posterior_sampler_initialization.m)
    e = eis_error("p_mode", replace(src, "mh_replic=2" => "mh_replic=0"); replicate=false)
    @test e === nothing
    ws = EIS_LAST_WS[]
    @test size(ws.oo_.posterior.optimization.Variance) == (13, 13)       # the 9 parameters and the four initial states (169 = 13^2)
    # draw-init-state-loglinear-rw-center: the random-walk centre after an accepted draw under loglinear. Reached when the current point beats
    # the smoothed initial states (smooth_optimal false: the smoothed state clipped to the sampler bounds, or a stale logpost0); for a linear
    # model the smoothed state is otherwise the better one, so draw_init_state_from_smoother is called here directly with logpost0 one above
    # the posterior at the current point
    d = eis_run("p_log"; src=replace(read(joinpath(EREF, "p_log.mod"), String), "mh_replic=2" => "mh_replic=0"))
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "p_log.mod")); end
    m.matlab_options["replicate_dynare_bugs"] = true
    est = with_logger(NullLogger()) do; JDyn.Estimation(m); end
    mlb, mub = EJC.prior_bounds(est.prior, est.options["prior_trunc"])
    slb, sub = EJC._sampler_default_bounds(est, mlb, mub, true)
    out = Dict{Bool,Any}()
    prev = EJC.set_octave_exact!(true)
    try
        for rep in (true, false)
            is = EJC.InitStates(est, (mlb, mub), (slb, sub); replicate_bugs=rep)
            r = EJC.OctaveRNG(7)
            x = EJC.draw_init_state(is, true, Float64.(est.x0), NaN, r)[1]
            lp0 = EJC.log_posterior(est, x; bounds=(mlb, mub))
            w0 = copy(EJC.dynare_bugs_warned())
            out[rep] = with_logger(NullLogger()) do; EJC.draw_init_state(is, (false, 5), x, lp0 + 1, r); end
            rep && @test "draw-init-state-loglinear-rw-center" in setdiff(EJC.dynare_bugs_warned(), w0)
        end
    finally
        EJC.set_octave_exact!(prev)
    end
    @test out[true][1] != out[false][1]
    @test out[true][3] > out[false][3]          # Dynare's proposals, centred on a level deviation read as a log one, are mostly rejected
    # slice-prior-draws-rejection-theta: with use_prior_draws and fast_likelihood_evaluation_for_rejection, slice_sampler.m evaluates the current
    # point instead of the prior draw. A toy posterior: the current point is the mode, the prior draw is far from it
    lp(x) = -sum(abs2, x)
    rej(x, thr) = lp(x)
    for (rep, kept) in ((true, true), (false, false))
        r = EJC.OctaveRNG(1)
        th, fx, _, upd = EJC.slice_iteration(lp, [0.0], [-10.0], [10.0], [1.0], r, () -> [3.0], true, 0.0; rejection=rej, replicate_bugs=rep)
        @test upd == kept           # Dynare keeps drawing from the prior (the draw "passed" on the current point's value); corrected: it stops
    end
end
