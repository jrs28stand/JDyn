# Round r3b: slice-init-state-missing-ys0 (shared id with pydyn), the numgrad5 / gmhmaxlik / lik_init=5 ids, PosteriorIRF and posterior
# moments at order 2. Tests whose references are Octave's run under Octave mode, restored in finally; they run in temp copies.
include("common.jl")
using JDyn.JDynCore: DYNARE_BUGS

const DTESTS = joinpath(DYNARE_SRC, "tests")
octave(f) = (JDyn.set_octave_exact!(true); try f() finally JDyn.set_octave_exact!(false) end)

@testset "r3b: slice-init-state-missing-ys0 is registered and in the README" begin
    @test any(b -> b.id == "slice-init-state-missing-ys0", DYNARE_BUGS)
    @test occursin("dynare-bug-slice-init-state-missing-ys0", read(joinpath(@__DIR__, "..", "README.md"), String))
end

@testset "r3b: slice sampler past 30 evaluations with estimated initial states" begin
    src = joinpath(DTESTS, "estimation", "slice", "fs2000_estimate_initial_states.mod")
    if !isfile(src)
        @info "Dynare tests folder not found: skipped"
    else
        d = mktempdir()
        cp(joinpath(DTESTS, "estimation", "slice", "fs2000.inc"), joinpath(d, "fs2000.inc"))
        cp(joinpath(DTESTS, "estimation", "fsdat_simul.m"), joinpath(d, "fsdat_simul.m"))
        txt = replace(read(src, String), "mh_replic=50" => "mh_replic=4",
                      "posterior_sampling_method='slice'," => "posterior_sampling_method='slice', posterior_sampler_options=('initial_step_size',1e-8),")
        write(joinpath(d, "s.mod"), txt)
        # default: the corrected call (ys0 passed), the run completes and the bug warning is logged
        logger = Test.TestLogger(min_level=Logging.Warn)
        ws = with_logger(logger) do
            octave() do
                JDyn.dynare(joinpath(d, "s.mod"); output="second", random=:octave, mcmc_rng=:octave, particle_rng=:octave)
            end
        end
        @test ws.oo_.posterior_mode.init_state isa JDyn.JDynCore.MStruct
        @test any(r -> get(r.kwargs, :dynare_bug, "") == "slice-init-state-missing-ys0", logger.logs)
        # replicate_dynare_bugs: Octave 8.4's message from set_all_parameters.m
        e = try
            with_logger(NullLogger()) do
                octave() do
                    JDyn.dynare(joinpath(d, "s.mod"); output="second", random=:octave, mcmc_rng=:octave, particle_rng=:octave, replicate_dynare_bugs=true)
                end
            end
            nothing
        catch e
            e
        end
        @test e !== nothing && occursin("structure has no member 'nvx'", sprint(showerror, e))
    end
end

# ------------------------------------------------------------------------------------------------ the three ids agreed with pydyn
@testset "r3b: registry and README have numgrad5-unrestored-x, gmhmaxlik-restarts-from-initial-point, lik-init-5-pstar-nunit" begin
    readme = read(joinpath(@__DIR__, "..", "README.md"), String)
    for id in ("numgrad5-unrestored-x", "gmhmaxlik-restarts-from-initial-point", "lik-init-5-pstar-nunit")
        @test any(b -> b.id == id, DYNARE_BUGS)
        @test occursin("dynare-bug-$id", readme)
    end
    @test occursin(JDyn.dynare_bugs_markdown(), readme)
end

@testset "r3b: numgrad5_ restores x(i) by default, Dynare's shifted points with replicate_dynare_bugs" begin
    ng = JDyn.JDynCore._numgrad
    f(x) = (sum(abs2, x) + 3 * x[1] * x[2] + exp(0.3 * x[1]) + x[2]^3 + x[1] * x[3]^2, 0, 0.0)
    x0 = [0.4, -0.3, 0.7]
    f0 = f(x0)[1]
    h = 1e-3
    five(x, i) = (xp = (d) -> (y = copy(x); y[i] += d; f(y)[1]); (8 * (xp(h) - xp(-h)) + xp(-2h) - xp(2h)) / (12h))
    gres = ng(15, f, f0, x0, 1e8, h; replicate_dynare_bugs=false)[1]
    @test gres ≈ [five(x0, i) for i in 1:3] rtol = 1e-12
    grep = with_logger(NullLogger()) do
        ng(15, f, f0, x0, 1e8, h; replicate_dynare_bugs=true)[1]
    end
    # Dynare: x(i) stays at xi - 2h, so component i is differentiated at the earlier coordinates shifted by -2h
    xs = copy(x0)
    exp_rep = zeros(3)
    for i in 1:3
        exp_rep[i] = five(xs, i)
        xs[i] -= 2h
    end
    @test grep ≈ exp_rep rtol = 1e-12
    @test grep[1] == gres[1]
    @test !(grep[2] ≈ gres[2] && grep[3] ≈ gres[3])
    # numgrad5 (method 5) restores in both modes
    @test ng(5, f, f0, x0, 1e8, h; replicate_dynare_bugs=true)[1] ≈ [five(x0, i) for i in 1:3] rtol = 1e-12
end

@testset "r3b: gmhmaxlik passes start from the previous mode and mean by default, from the initial point as Dynare with replicate_dynare_bugs" begin
    function run(rep)
        pts = Vector{Float64}[]
        fun(x) = (push!(pts, copy(x)); 0.5 * sum(abs2, x .- [1.0, -2.0]) + 0.3 * x[1] * x[2])
        xinit = [0.0, 0.0]
        gopts = Dict{String,Any}("iterations" => 2, "number" => 300, "nclimb" => 400, "nscale" => 400, "target" => 1 / 3, "silent" => true)
        r = with_logger(NullLogger()) do
            JDyn.JDynCore.gmhmaxlik(fun, xinit, nothing, 0.8, [-20.0 20.0; -20.0 20.0], [1.0, 1.0], gopts, Dict{String,Any}(), JDyn.JDynCore.Random.MersenneTwister(7);
                                    oct=false, replicate_dynare_bugs=rep)
        end
        pts, r
    end
    pd, rd = run(false)
    pr, rr = run(true)
    k = findfirst(i -> i > length(pd) || i > length(pr) || pd[i] != pr[i], 1:max(length(pd), length(pr)))
    @test k !== nothing && k > 2
    @test pr[k] == [0.0, 0.0]                     # Dynare: pass 2 restarts from xinit
    @test pd[k] == pd[k-1] && pd[k] != [0.0, 0.0]  # corrected: from the previous pass's PostMode (the point just evaluated)
    @test rd[1] != rr[1]
end

@testset "r3b: lik_init=5 initial covariance: eye(np) by default, Harvey*eye(nunit) as Dynare with replicate_dynare_bugs" begin
    p5 = JDyn.JDynCore._lik_init5_pstar
    lyap(Tt, Rt, Qt) = 0.3 * Matrix(1.0I, size(Tt, 1), size(Tt, 1))
    # unit root in the middle: Dynare's Harvey*eye(1) grows to 3x3 and the unit-root state has no Harvey diagonal
    T = [0.5 0 0; 0 1 0; 0 0 0.6]; R = Matrix(1.0I, 3, 3); Q = Matrix(1.0I, 3, 3)
    P = with_logger(NullLogger()) do; p5(T, R, Q, 10.0, lyap; replicate_dynare_bugs=false); end
    @test P == [0.3 0 0; 0 10.0 0; 0 0 0.3]
    P = with_logger(NullLogger()) do; p5(T, R, Q, 10.0, lyap; replicate_dynare_bugs=true); end
    @test P == [0.3 0 0; 0 0 0; 0 0 0.3]
    # unit root last: Dynare's matrix is 1x1 (the filter fails on a nonconformant product); the default is np x np
    T2 = [0.5 0; 0 1.0]; R2 = Matrix(1.0I, 2, 2); Q2 = Matrix(1.0I, 2, 2)
    P = with_logger(NullLogger()) do; p5(T2, R2, Q2, 10.0, lyap; replicate_dynare_bugs=false); end
    @test P == [0.3 0; 0 10.0]
    e = try; with_logger(NullLogger()) do; p5(T2, R2, Q2, 10.0, lyap; replicate_dynare_bugs=true); end; nothing; catch e; e; end
    @test e !== nothing && occursin("nonconformant", sprint(showerror, e))
    # the smoother's call is unchanged
    @test p5(T2, R2, Q2, 10.0, lyap; smoother=true, replicate_dynare_bugs=true) == [0.3 0; 0 10.0]
end

@testset "r3b: oo_.dr.inv_order_var is a row, M_.H and M_.Correlation_matrix_ME are 1x1 without measurement errors, options_.linear for model(linear)" begin
    function run(linear)
        d = mktempdir()
        write(joinpath(d, "m.mod"), """
        var y c;
        varexo e;
        parameters rho;
        rho = 0.5;
        model$(linear ? "(linear)" : "");
        y = rho*y(-1) + e;
        c = y + 0.1*c(+1);
        end;
        shocks; var e = 1; end;
        stoch_simul(order=1, irf=0, nograph);
        """)
        with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, "m.mod"))
        end
    end
    ws = run(true)
    dr = ws.oo_.dr
    @test size(dr.inv_order_var) == (1, 2)
    @test size(dr.order_var) == (2, 1)
    @test size(dr.state_var, 1) == 1
    @test ws.M_.H == zeros(1, 1) && ws.M_.Correlation_matrix_ME == ones(1, 1)
    @test ws.options_.linear == 1
    ws2 = run(false)
    @test ws2.options_.linear == 0
end

@testset "r3b: order-2 particle estimation: Kord (persistent k_order_solver) has no Z22 rank check; PosteriorIRF and posterior moments at order 2" begin
    src = "/root/ref/dynare-7.2/tests/particle"
    if !isfile(joinpath(src, "first_spec_MCMC.mod"))
        @test_skip false
    else
        d = mktempdir()
        for f in ("first_spec_MCMC.mod", "first_spec_common.inc"); cp(joinpath(src, f), joinpath(d, f)); end
        mod = read(joinpath(d, "first_spec_MCMC.mod"), String)
        mod = replace(mod, "mh_replic=2" => "mh_replic=4,mh_nblocks=1,mh_drop=0.5,sub_draws=2,moments_varendo,bayesian_irf,irf=4")
        write(joinpath(d, "first_spec_MCMC.mod"), mod)
        old = JDyn.octave_exact()
        JDyn.set_octave_exact!(true)
        try
            ws = with_logger(NullLogger()) do
                JDyn.dynare(joinpath(d, "first_spec_MCMC.mod"); random=:octave, particle_rng=:octave, mcmc_rng=:octave, replicate_dynare_bugs=true)
            end
            est = ws.state[:est_last].est
            # ies = -1.0301...: rcond(Z22) = 9.2e-10 < 1e-9 would be info 5 in dyn_first_order_solver.m, but the model is solved by Kord
            r = JDyn.JDynCore._nonlinear_dsge_likelihood(est, [-1.030107862839559])
            @test isfinite(r[1]) && r[2] == 0
            P = ws.oo_.PosteriorIRF.dsge
            @test P.Mean !== nothing
            M = ws.oo_.PosteriorTheoreticalMoments.dsge
            @test M !== nothing
        finally
            JDyn.set_octave_exact!(old)
        end
    end
end
