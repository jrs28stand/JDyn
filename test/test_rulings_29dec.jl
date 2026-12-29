# The Dynare bugs that Jacob ruled on 29 December 2026: the corrected behaviour against an independent answer, Dynare's with replicate_dynare_bugs. The sixth,
# pruned-order3-autocovariances, is in test_pruned_moments.jl. test/ref_rulings29: Octave 8.4 with Dynare 7.2 (b1, b2) and with the assignment of zeros in
# missing_DiffuseKalmanSmootherH3_Z.m made only when the indicator is empty (b3, the same .mod file as b1).
using Test, Logging, LinearAlgebra
import JDyn, MAT
const RC = JDyn.JDynCore
const RREF = joinpath(@__DIR__, "ref_rulings29")

"`f()` and the ids of the bugs it warns about."
function bugs_of(f)
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, String[r.kwargs[:dynare_bug] for r in l.logs if r.group == :dynare_bug]
end
"Run the .mod text in a fresh folder with the files of `folder`; the workspace and the ids of the bugs."
function rrun(text, folder=nothing; replicate=false, kw...)
    d = mktempdir()
    folder === nothing || foreach(f -> endswith(f, ".mod") || cp(joinpath(folder, f), joinpath(d, f)), readdir(folder))
    write(joinpath(d, "m.mod"), text)
    bugs_of(() -> JDyn.dynare(joinpath(d, "m.mod"); replicate_dynare_bugs=replicate, kw...))
end

@testset "the bugs ruled on 29 December 2026" begin
@testset "smc-estimated-params-bounds" begin
    for case in ("bounds_hssmc", "bounds_dsmh")
        dir = joinpath(@__DIR__, "ref_smc", case)
        src = read(joinpath(dir, only(filter(endswith(".mod"), readdir(dir)))), String)
        cut = "stderr e_u, 0.009, 0.001, 0.0105, uniform_pdf"
        @assert occursin(cut, src)
        a, ids = rrun(src, dir)
        b, none = rrun(replace(src, cut => "stderr e_u, uniform_pdf"), dir)
        c, idc = rrun(src, dir; replicate=true)
        file = case == "bounds_hssmc" ? "hssmc/particles-8-8.mat" : "dsmh/parameters_particles_final.mat"
        pa, pb, pc = (RC.mat_read(joinpath(w.model.mod_dir, "m", split(file, '/')...))["particles"] for w in (a, b, c))      # parameters x particles
        @test pa == pb                                                   # as if there were no bounds
        @test maximum(pa[1, :]) > 0.0105 && maximum(pc[1, :]) <= 0.0105  # Dynare's posterior stops at the bound
        @test "smc-estimated-params-bounds" in ids && "smc-estimated-params-bounds" in idc && !("smc-estimated-params-bounds" in none)
    end
end

@testset "occbin-mean-retry-without-steady-state" begin
    # the constraint never binds: from the mean of the smoothed initial state the smoother returns the path it had before
    src = """
    var x z r; varexo e u; parameters rho;
    rho = 0.7;
    model;
    x = 3 + rho*(x(-1) - 3) + 0.4*(z(-1) - 2) + e;
    z = 2 + 0.5*(z(-1) - 2) + u;
    [name='rule', relax='floor']
    r = 1 + 0.5*(x - 3);
    [name='rule', bind='floor']
    r = -50;
    end;
    occbin_constraints; name 'floor'; bind r < -50; relax r > -50; end;
    steady_state_model; x = 3; z = 2; r = 1; end;
    shocks; var e; stderr 0.1; var u; stderr 0.2; end;
    varobs x;
    estimated_params; rho, 0.7, beta_pdf, 0.7, 0.1; end;
    occbin_setup(likelihood_piecewise_kalman_filter, smoother_piecewise_kalman_filter);
    """
    d = mktempdir(); write(joinpath(d, "m.mod"), src)
    y = [3 + 0.3 * sin(0.7t) + 0.1 * cos(2.1t) for t in 1:30]
    for rep in (false, true)
        m = with_logger(() -> JDyn.load(joinpath(d, "m.mod")), NullLogger())
        rep && (m.matlab_options["replicate_dynare_bugs"] = true)
        est = with_logger(() -> JDyn.Estimation(m; data=reshape(y, :, 1)), NullLogger())
        calls, results = Any[], Any[]
        # the smoother of a draw; the first random initial state is made to fail, as an OccBin model's can
        function run(; more...)
            r = with_logger(() -> JDyn.smooth(m; estimation=est, theta=[0.7], data=reshape(y, :, 1), smoothed_state_uncertainty=true, more...), NullLogger())
            push!(calls, get(more, :occbin_initial_state, nothing)); push!(results, copy(r.occbin.smoother.smoothed))
            length(calls) == 2 && (r.occbin.smoother.error_flag = 310)
            r
        end
        RC.reset_dynare_bug_warnings!()
        _, ids = bugs_of(() -> RC._occbin_draw_smoother(est, run, RC.dynare_rng(m); uncertainty=true))
        @test ids == ["occbin-mean-retry-without-steady-state"]
        s0 = with_logger(() -> run(), NullLogger()).occbin.smoother.smoothed0
        x, z = m.ie["x"], m.ie["z"]
        @test calls[3][[x, z]] ≈ s0[[x, z]] .- (rep ? [3.0, 2.0] : 0.0) atol = 1e-12
        @test isapprox(results[3], results[1]; atol=1e-8) == !rep
    end
end

@testset "occbin-smoother-binding-indicator" begin
    text(c) = String(first(split(read(joinpath(RREF, c * ".mod"), String), "S=oo_")))
    for (c, ref, rep, bug) in (("b1", "b1", true, true), ("b1", "b3", false, true), ("b2", "b2", true, false), ("b2", "b2", false, false))
        ws, ids = rrun(text(c), RREF; replicate=rep)
        r = MAT.matread(joinpath(RREF, ref * "_ref.mat"))
        S = ws.oo_.occbin.smoother.realtime_regime_history.items
        list(x) = x isa Number ? [Float64(x)] : vec(Float64.(x))
        @test [list(s.regimestart) for s in S] == list.(vec(r["rt"])) && [list(s.regime) for s in S] == list.(vec(r["rg"]))
        @test maximum(abs, vec(ws.oo_.SmoothedVariables.pi) .- vec(r["ys"])) < 1e-9 && maximum(abs, vec(ws.oo_.SmoothedShocks.e_u) .- vec(r["es"])) < 1e-9
        @test ("occbin-smoother-binding-indicator" in ids) == bug
    end
    @test RC.classify_option_field("occbin.smoother.init_binding_indicator") === nothing
end

@testset "extended-path-mc-initial-column" begin
    src = read(joinpath(@__DIR__, "ref_optrest", "run", "mc.mod"), String)
    src = String(first(split(src, "A=extended_path_mc"))) * """
    B=extended_path_mc(x0,4,3,ex,options_,M_,oo_);
    for i=1:3, C{i}=extended_path_mc(x0(:,i),4,1,ex(:,:,i),options_,M_,oo_); end
    """
    for rep in (false, true)
        ws, ids = rrun(src; replicate=rep)
        v = ws.model.session.sc.vars
        B, one = v["B"]["data"], [reshape(c["data"], size(v["B"]["data"])[1:2]) for c in v["C"].items]
        for i in 1:3
            @test isapprox(B[:, :, i], one[i]; rtol=1e-10) == (!rep || i == 1)
        end
        @test ids == ["extended-path-mc-initial-column"]
    end
end

@testset "loglinear-varexo-det-levels" begin
    O = joinpath(@__DIR__, "ref_options")
    # the same models with every variable replaced by the exponential of its log
    inlogs(s) = replace(s, "log(y/2)=r*log(y(-1)/2)+0.3*log(y(+1)/2)+e+d; c=0.5*y+0.1*c(-1)+0.2*d;" =>
                           "y-log(2)=r*(y(-1)-log(2))+0.3*(y(+1)-log(2))+e+d; exp(c)=0.5*exp(y)+0.1*exp(c(-1))+0.2*d;",
                        "initval; y=2; c=10/9; d=0; end;" => "initval; y=log(2); c=log(10/9); d=0; end;", ",loglinear" => "")
    for (case, est) in (("q_xdl1", false), ("xdest", true))
        s = read(joinpath(O, case, case * ".mod"), String)
        s = replace(s, "initval; y=2; c=1.2; d=0; end;" => "initval; y=2; c=10/9; d=0; end;\nsteady;")
        t = inlogs(s)
        @assert t != s && !occursin("loglinear", t)
        if est                                                           # the data in logs: declared as such for the second model
            t = replace(t, "datafile='d.m'" => "datafile='dl.m'")
        end
        d = mktempdir(); foreach(f -> endswith(f, ".mod") || cp(joinpath(O, case, f), joinpath(d, f)), readdir(joinpath(O, case)))
        if est
            y = RC.load_data(joinpath(O, case, "d.m"), ["y"])
            write(joinpath(d, "dl.m"), "y = [" * join(string.(log.(vec(y))), ";") * "];\n")
        end
        a, ids = rrun(s, d); b, none = rrun(t, d); c, idc = rrun(s, d; replicate=true)
        for v in ("y", "c"), f in ("Mean", "HPDinf", "HPDsup")
            x, z, w = (vec(k.oo_.forecast[f][v]) for k in (a, b, c))
            @test x ≈ z rtol = (est ? 1e-6 : 1e-10)            # (two mode searches)
            @test !isapprox(w, z; rtol=1e-3)
        end
        @test ids == idc == ["loglinear-varexo-det-levels"] && isempty(none)
        est || @test a.oo_.dr.ghud.items[1] ≈ b.oo_.dr.ghud.items[1] rtol = 1e-10
    end
end
end
