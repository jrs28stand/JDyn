# Parity round 5: options and fields pydyn gained after parity 4 (pydyn PRs #19-#24). Numbers are Dynare 7.2 under Octave 8.4
# (the reference runs behind pydyn's tests; the .mod/.mat inputs are in test/ref_parity5).
include("common.jl")

const P5 = joinpath(@__DIR__, "ref_parity5")

function p5_dir(files...)
    d = mktempdir()
    for f in files
        cp(joinpath(P5, f), joinpath(d, f))
    end
    d
end

p5_run(d, name, txt; kw...) = (write(joinpath(d, name * ".mod"), txt); with_logger(NullLogger()) do
    JDyn.dynare(joinpath(d, name * ".mod"); kw...)
end)

"est_conv.mod up to its estimation statement, then `est`."
function p5_est_conv(est; name="t")
    lines = split(read(joinpath(P5, "est_conv.mod"), String), "\n")
    i = findfirst(l -> startswith(l, "estimation("), lines)
    d = p5_dir("fsdat_simul.m", "est_conv_mode.mat")
    p5_run(d, name, join(lines[1:i-1], "\n") * "\n" * est * "\n")
end

const P5_BASE = "estimation(order=1,datafile=fsdat_simul,nobs=150,first_obs=3,loglinear,mode_compute=0,mode_file=est_conv_mode,mh_replic=0,silent_optimizer,nograph"

@testset "parity5 estimation options" begin
    @testset "fast_kalman_filter (kalman_filter_fast.m)" begin
        for (extra, ref) in (("", 909.219367804493), (",fast_kalman_filter", 909.219367821956))
            ws = p5_est_conv(P5_BASE * ",smoother$extra) gp_obs;")
            @test ws.oo_.MarginalDensity.LaplaceApproximation ≈ ref atol = 1e-8
        end
        @test_throws Exception p5_est_conv(P5_BASE * ",fast_kalman_filter,kalman_algo=2) gp_obs;")
    end

    @testset "conditional_likelihood (dsge_conditional_likelihood_1.m)" begin
        d = p5_dir("fsdat_simul.m", "cond_lik_mode.mat")
        txt = read(joinpath(P5, "cond_lik_base.mod"), String) *
              "estimation(conditional_likelihood,silent_optimizer,order=1,datafile=fsdat_simul,nobs=192,mode_compute=0,mode_file=cond_lik_mode,loglinear,mh_replic=0,nograph);\n"
        ws = p5_run(d, "t", txt)
        @test ws.oo_.MarginalDensity.LaplaceApproximation ≈ 1172.75469599273 atol = 1e-7
    end

    @testset "selected_variables_only (store_smoother_results.m)" begin
        ws = p5_est_conv(P5_BASE * ",smoother,filtered_vars,filter_step_ahead=[1,3],selected_variables_only) gp_obs y m;")
        oo = ws.oo_
        tot(x) = sum(sum(x[k]) for k in keys(x))
        @test sort(collect(keys(oo.SmoothedVariables))) == ["gp_obs", "m", "y"]
        @test sort(collect(keys(oo.Smoother.Constant))) == ["gp_obs", "gy_obs", "m", "y"]
        @test tot(oo.SmoothedVariables) ≈ 58.4305374365 rtol = 1e-8
        @test tot(oo.UpdatedVariables) ≈ 58.4813842537 rtol = 1e-8
        @test tot(oo.FilteredVariables) ≈ 58.3419463987 rtol = 1e-8
        fk = oo.FilteredVariablesKStepAhead
        @test size(fk) == (2, 3, 153)
        @test sum(fk[:, 1, :]) ≈ 3.31407962041 rtol = 1e-8
        @test sum(fk[:, 2, :]) ≈ 2.97211311556 rtol = 1e-8
    end

    @testset "oo_.dr.restrict_var_list / restrict_columns" begin
        dr = p5_est_conv(P5_BASE * ",smoother) gp_obs;").oo_.dr
        @test vec(dr.restrict_var_list) == [7, 8, 10, 11, 12, 13]
        @test vec(dr.restrict_columns) == [3, 4, 5, 6]
    end

    @testset "data command: a file without INIT__ starts at 1Y" begin
        lines = split(read(joinpath(P5, "est_conv.mod"), String), "\n")
        i = findfirst(l -> startswith(l, "estimation("), lines)
        base = join(lines[1:i-1], "\n") * "\n"
        d = p5_dir("fsdat_simul.m", "est_conv_mode.mat")
        a = p5_run(d, "a", base * "data(file=fsdat_simul,first_obs=3Y,nobs=150);\nestimation(order=1,loglinear,mode_compute=0,mode_file=est_conv_mode,mh_replic=0,silent_optimizer,nograph) gp_obs;\n")
        b = p5_run(d, "b", base * P5_BASE * ") gp_obs;\n")
        # data(first_obs=) leaves options_.first_obs at 1, so the observation trends count from the sample's first period: another number (Octave 8.4)
        @test a.oo_.MarginalDensity.LaplaceApproximation ≈ 909.2174288169722 atol = 1e-8
        @test b.oo_.MarginalDensity.LaplaceApproximation ≈ 909.2193678044927 atol = 1e-8
    end

    @testset "order-2 particle estimation under dynare()" begin
        d = p5_dir("pf_sample.m", "pf_base.inc")
        ws = p5_run(d, "t", "@#include \"pf_base.inc\"\n\nestimation(order=2,nograph,filter_algorithm=sis,number_of_particles=300,mh_replic=0,mode_compute=8,optim=('MaxIter',15),silent_optimizer,cova_compute=0);\n"; random=:octave)
        @test ws.oo_.posterior.optimization.log_density ≈ 497.833067201875 rtol = 1e-6
        @test Set(keys(ws.oo_.dr)) == Set(["order_var", "inv_order_var", "restrict_var_list", "restrict_columns"])
    end

    @testset "oo_.dr.fuu at order 2" begin
        # RBC model with correlated shocks (pydyn tests: Octave 1.7157260641558e-06 in the Euler equation, zero elsewhere)
        mod = """var y c k a; varexo e u;
parameters alpha beta delta rho;
alpha=0.36;beta=0.99;delta=0.025;rho=0.9;
model;
c^(-1)=beta*c(+1)^(-1)*(alpha*a(+1)*k^(alpha-1)+1-delta);
k=a*k(-1)^alpha+(1-delta)*k(-1)-c;
y=a*k(-1)^alpha;
log(a)=rho*log(a(-1))+e+u;
end;
steady_state_model; a=1; k=(alpha*beta/(1-beta*(1-delta)))^(1/(1-alpha)); y=k^alpha; c=y-delta*k; end;
steady;
shocks; var e; stderr 0.01; var u; stderr 0.007; corr e,u=0.3; end;
stoch_simul(order=2,irf=0,nograph,noprint);
"""
        ws = p5_run(mktempdir(), "f", mod)
        fuu = vec(ws.oo_.dr.fuu)
        @test fuu[1] ≈ 1.7157260641558e-06 rtol = 1e-9
        @test all(==(0), fuu[2:end])
    end
end

@testset "parity5 det fixes (pydyn 3c5b719)" begin
    @testset "smoother reads .m data files through the interpreter (log transforms)" begin
        d = mktempdir()
        write(joinpath(d, "d.m"), "a = [1; 2; 4];\nb = [2; 2; 2];\na = log(a);\nb = b * 3;\n")
        got = JDyn.load_data(joinpath(d, "d"), ["a", "b"])
        @test got[:, 1] ≈ log.([1, 2, 4]) && all(got[:, 2] .≈ 6.0)
    end

    @testset "resol under loglinear: dr.ys at the parameters of the given M_" begin
        mod = """
var y;
varexo e;
parameters rho ybar;
rho = 0.9; ybar = 2;
model;
log(y) - log(ybar) = rho*(log(y(-1)) - log(ybar)) + e;
end;
steady_state_model;
y = ybar;
end;
shocks;
var e; stderr 0.01;
end;
steady;
stoch_simul(order=1, loglinear, irf=0, noprint);
M_.params(2) = 3;
[dr, info, params] = resol(0, M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
ys_new = dr.ys;
save('out.mat', 'ys_new');
"""
        d = mktempdir()
        write(joinpath(d, "rl.mod"), mod)
        cd(d) do
            with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "rl.mod")); end
        end
        @test only(matread(joinpath(d, "out.mat"))["ys_new"]) ≈ 3.0
    end

    @testset "forecast at order 2 replays Octave's draws: $nm" for (nm, mat) in (("fc_order2", "fc_order2"), ("fc_varexo_det_o2", "fc_varexo_det_o2"))
        d = p5_dir(nm * ".mod")
        ws = p5_run(d, nm, read(joinpath(d, nm * ".mod"), String); random=:octave)
        ref = matread(joinpath(P5, mat * ".mat"))["fc"]
        for k in ("Mean", "HPDinf", "HPDsup")
            @test vec(ws.oo_.forecast[k].A) ≈ vec(ref[k]["A"]) rtol = 1e-9 atol = 1e-12
        end
    end
end

@testset "parity5 fix list (pydyn 649e986 / cbaaf42)" begin
    @testset "osr opt_algo 1 and 3: algo 3 is the fminunc port, algo 1 a stand-in; both reach the csminwel optimum of the objective" begin
        osrdir = joinpath(DYNARE_SRC, "tests", "optimal_policy", "OSR")
        if isdir(osrdir)
            fobj = Dict{Int,Float64}()
            for k in (4, 1, 3)
                d = mktempdir()
                f = "osr_obj_corr_algo_$k.mod"
                cp(joinpath(osrdir, f), joinpath(d, f))
                # the file checks its own objective function against the variances and compares parameters between runs
                ws = with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, f)); end
                fobj[k] = only(ws.oo_.osr.objective_function)
            end
            @test fobj[1] ≈ fobj[4] rtol = 1e-4
            @test fobj[3] ≈ fobj[4] rtol = 1e-4
        end
        @test_throws Exception let d = mktempdir()
            write(joinpath(d, "o.mod"), "var y; varexo e; parameters a; a=0.5; model; y=a*y(-1)+e; end; shocks; var e; stderr 1; end; osr_params a; optim_weights; y 1; end; osr(opt_algo=12) y;")
            with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "o.mod")); end
        end
    end

    @testset "var_list_ is a cell column before a var-list statement" begin
        mod = """
var a y k; varexo e; parameters r; r=0.5;
model; a=r*a(-1)+e; y=a; k=y(-1); end;
shocks; var e; stderr 0.1; end;
stoch_simul(irf=0,noprint,nograph) a k;
v1 = var_list_;
stoch_simul(irf=0,noprint,nograph);
v2 = var_list_;
"""
        d = mktempdir(); write(joinpath(d, "t.mod"), mod)
        ws = with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "t.mod")); end
        @test ws.vars["v1"] isa JDyn.Cell && ws.vars["v1"].shape == (2, 1) && ws.vars["v1"].items == ["a", "k"]
        @test ws.vars["v2"] isa JDyn.Cell && ws.vars["v2"].shape == (0, 0)
    end

    @testset "conditional_variance_decomposition_ME / variance_decomposition_ME (the file checks its own sums)" begin
        f = joinpath(DYNARE_SRC, "tests", "conditional_variance_decomposition", "example1.mod")
        if isfile(f)
            d = mktempdir(); cp(f, joinpath(d, "example1.mod"))
            ws = cd(d) do; with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "example1.mod")); end; end
            @test haskey(ws.oo_, "conditional_variance_decomposition_ME")
        end
    end
end
