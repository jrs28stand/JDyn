# Chains side by side in Julia threads (src/mcmc_driver.jl, `_chain_threads`): the draws must be those of the chains run one after the other, bit for
# bit, for every sampler. The number of threads is fixed when Julia starts, so this file runs itself in a second process when it has one thread.
using Test
include("common.jl")
using Random
if Base.Threads.nthreads() < 2 && get(ENV, "JDYN_PARALLEL_CHILD", "") != "1"
    @testset "chains in threads (in a process with two)" begin
        cmd = `$(Base.julia_cmd()) -t 2 --project=$(Base.active_project()) $(@__FILE__)`
        @test success(pipeline(addenv(cmd, "JDYN_PARALLEL_CHILD" => "1"); stdout=stdout, stderr=stderr))
    end
else
    PCJ = JDyn.JDynCore
    PCD = joinpath(@__DIR__, "ref_samplers")
    @testset "chains in threads" begin
        d = mktempdir()
        for f in readdir(PCD); (any(e -> endswith(f, e), (".mod", ".mat")) || f == "est_nk_data.m") && cp(joinpath(PCD, f), joinpath(d, f)); end
        est = with_logger(() -> JDyn.Estimation(JDyn.load(joinpath(d, "smp_nk.mod"); extra_args=["-DCASE=8"]); allow_unsupported=true), NullLogger())
        est.options["prior_trunc"] = 1e-10                       # the slice sampler needs finite bounds
        @test Threads.nthreads() == 2
        @test PCJ._chain_threads(est, 3, 10) == 2 && PCJ._chain_threads(est, 1, 10) == 1
        cov = Matrix(1e-4I, est.n, est.n)
        for (method, replic, kw) in (("random_walk_metropolis_hastings", 400, (;)), ("random_walk_metropolis_hastings", 200, (rng=:octave,)),
                                     ("independent_metropolis_hastings", 100, (;)), ("slice", 4, (;)), ("tailored_random_block_metropolis_hastings", 2, (;)))
            run() = with_logger(() -> JDyn.sample_mcmc(est; method=method, replic=replic, nblocks=3, cov=method == "slice" ? nothing : cov, seed=3, kw...), NullLogger())
            a = withenv(run, "JDYN_PARALLEL" => "0")
            b = run()
            @test a.draws == b.draws
            @test a.log_posterior == b.log_posterior
            @test a.accepted == b.accepted && repr(a.info[:last_seeds]) == repr(b.info[:last_seeds])
        end
        # estimated initial states: each thread draws them with its own copy
        ini = build("""
            var x q y1 y2; varexo e u; varobs y1 y2; parameters a; a=0.5;
            model(linear); q=0.6*q(-1)+e; x=0.9*x(-1)+u+a*q(-1); y1=x+q; y2=x-0.4*q; end;
            shocks; var e; stderr 0.8; var u; stderr 1; var y1; stderr 0.5; var y2; stderr 0.4; end;
            estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
            """)
        D = [sin(0.7i + j) + 0.3cos(3i) for i in 1:15, j in 1:2]
        ei = with_logger(() -> redirect_stdout(() -> JDyn.Estimation(ini; data=D, order=1, mode_compute=0, mh_replic=0, posterior_sampling_method="slice", lik_init=2, Harvey_scale_factor=0,
                                                                     estimate_initial_states_endogenous_prior=true), devnull), NullLogger())
        @test PCJ._chain_threads(ei, 3, 10) == 2
        for opts in ("", "'draw_init_state_with_rotated_slice',1,'draw_init_state_from_smoother',0")
            go() = with_logger(() -> JDyn.sample_mcmc(ei; replic=6, nblocks=3, seed=4, (isempty(opts) ? (;) : (sampler_options=opts,))...), NullLogger())
            a = withenv(go, "JDYN_PARALLEL" => "0")
            b = go()
            @test a.draws == b.draws && a.log_posterior == b.log_posterior && size(a.draws, 3) == ei.n > 1
        end
        # what a likelihood keeps between evaluations: side by side only where the draws are the same, else in turn, with the reason
        small(; extra="", bound=false, head="") = build(head * """
            var x q y1 y2 junk$(bound ? " r" : ""); varexo e u; varobs y1 y2; parameters a c; a=0.5; c=0.2;
            model; q=0.6*q(-1)+e; x=0.8*x(-1)+u+a*q(-1)+c*(exp(x(-1)/10)-1); y1=x+q; y2=x-0.4*q; junk=0.9*junk(+1); $(bound ? "[name='r',relax='B'] r=x; [name='r',bind='B'] r=-1;" : "") end;
            $(bound ? "occbin_constraints; name 'B'; bind x<-1; relax x>-1; end;" : "")
            initval; x=0.1; q=0.1; y1=0.1; y2=0.1; junk=0; end;
            shocks; var e; stderr 0.8; var u; stderr 1; var y1; stderr 0.5; var y2; stderr 0.4; end;
            estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; c, 0.2, normal_pdf, 0.2, 0.05; end;
            """ * extra)
        esti(m; data=D, kw...) = with_logger(() -> redirect_stdout(() -> JDyn.Estimation(m; data=data, order=1, mode_compute=0, mh_replic=0, kw...), devnull), NullLogger())
        gaps = (Z = copy(D); Z[3, 1] = NaN; Z[6, :] .= NaN; Z)
        het = "heteroskedastic_shocks; var e; periods 1, 6:7; scales 2, 0.3; end;\n"
        fis = "filter_initial_state; q(0)=1; x(0)=-1; end;\n"
        # an estimation of its own for each run (`make`): what a likelihood keeps stays in the estimation, so that a second run with it starts elsewhere
        function both(make; replic=40, method="random_walk_metropolis_hastings")
            go() = (l = Test.TestLogger(); e = make(); r = with_logger(() -> redirect_stdout(() -> JDyn.sample_mcmc(e; method=method, replic=replic, nblocks=3, cov=Matrix(1e-3I, e.n, e.n), seed=5), devnull), l);
                    (r, [x.message for x in l.logs if occursin("chains run one after the other", string(x.message))]))
            (a, _), (b, said) = withenv(go, "JDYN_PARALLEL" => "0"), go()
            @test a.draws == b.draws && a.log_posterior == b.log_posterior && length(unique(a.draws[1, :, 1])) > 1
            said
        end
        for (m, kw) in ((small(), (;)), (small(), (lik_init=4,)), (small(), (data=gaps,)), (small(extra=het), (heteroskedastic_filter=true,)), (small(extra=fis), (;)), (small(), (kalman_algo=2,)),
                        (small(), (diffuse_filter=true,)), (small(), (endogenous_prior=true,)), (small(), (lik_init=2,)), (small(), (use_univariate_filters_if_singularity_is_detected=1,)))
            @test PCJ._chain_threads(esti(m; kw...), 3, 40) == 2 && isempty(both(() -> esti(m; kw...)))
        end
        for (make, why) in ((() -> esti(small(); lyapunov_fp=true), "fixed_point"), (() -> esti(small(bound=true)), "OccBin"),
                         (() -> esti(small(); order=2, filter_algorithm="sis", number_of_particles=200, nonlinear_filter_initialization=2), "nonlinear filters"),
                         (() -> esti(small(); order=2, filter_algorithm="gf"), "nonlinear filters"))
            @test PCJ._chain_threads(make(), 3, 40) == 1
            said = both(make; replic=8)
            @test length(said) == 1 && occursin(why, only(said))
        end
        dis = build("""
            var p y r; varexo e; varobs p; parameters k; k=0.3; model(linear); p=0.9*p(+1)+k*y+e; y=y(+1)-r+p(+1); end; shocks; var e; stderr 1; end;
            planner_objective p^2+0.5*y^2; discretionary_policy(instruments=(r), planner_discount=0.99, nograph, noprint, irf=0);
            estimated_params; k, 0.3, normal_pdf, 0.3, 0.05; end;
            """)
        @test any(contains("discretionary_policy"), PCJ.model_parallel_objections(dis))
        # a chain that fails: the others stop, and the error names the chain and the reason (JDyn has threads, no worker processes, so that nothing can be waited for that is gone)
        make(e) = (e, x -> 0.0)
        for (bad, why) in ((() -> error("no solution here"), "no solution here"), (() -> throw(OutOfMemoryError()), "OutOfMemoryError"))
            stop = Threads.Atomic{Bool}(false)
            work(j, w) = j == 2 ? bad() : while !stop[]; yield(); end               # without the signal chain 1 would never end
            e = try PCJ._parallel_chains(work, est, 3, 2, make, est.x0, stop); nothing catch err; err end
            @test e isa JDyn.EstimationError && occursin("chain 2 stopped with an error", e.msg) && occursin(why, e.msg)
        end
        # the points of a gradient (optim UseParallel)
        broken = PCJ.fd_parallel_gather(k -> (x -> x[1] > 1 ? error("point $(x[1])") : x[1]), [0.0])
        @test broken([[0.5], [0.7]]) == [0.5, 0.7]
        @test_throws "point 2.0" broken([[0.5], [2.0], [0.1], [3.0]])
        # statistics over posterior draws
        params = est.x0' .+ 1e-3 .* randn(Xoshiro(4), 120, est.n) .* est.x0'
        for f in (() -> JDyn.posterior_theoretical_moments(est; params=params), () -> JDyn.posterior_irf(est; params=params),
                  () -> PCJ.posterior_smoother_statistics(est; params=params, smoother=true, filtered_vars=true))
            quiet() = with_logger(f, NullLogger())
            a = withenv(quiet, "JDYN_PARALLEL" => "0")
            b = quiet()
            @test all(k -> repr(getfield(a, k)) == repr(getfield(b, k)), fieldnames(typeof(a)))
        end
    end
end
