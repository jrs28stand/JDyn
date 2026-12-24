# Findings of the December 2026 review on the solution, the policy commands and MATLAB code (S-J*, S-B*, M*) that the comparison with Dynare field by
# field (test_dynare_review.jl on test/review/sol and test/review/sol_matlab) does not cover: refusals, preprocessor options, the default mode.
using JDyn, Test, Logging
const RS = joinpath(@__DIR__, "review")

"Run file `f` of folder `d` (a copy of it) and return the workspace and the warnings, or the exception."
function rs_run(d, f; kw...)
    w = mktempdir(); foreach(x -> isfile(joinpath(d, x)) && cp(joinpath(d, x), joinpath(w, x)), readdir(d))
    log = Test.TestLogger(min_level=Logging.Warn)
    r = try
        cd(() -> with_logger(() -> redirect_stdout(() -> JDyn.dynare(f; kw...), devnull), log), w)
    catch e
        e
    end
    r, [string(l.message) for l in log.logs]
end
rs_text(text; kw...) = (d = mktempdir(); write(joinpath(d, "m.mod"), text); rs_run(d, "m.mod"; kw...))
const RS_AR = """
var y k; varexo e; parameters r m; r=0.5; m=2;
model; y=m*(1-r)+r*y(-1)+e; k=0.3*y+0.2*k(-1); end;
steady_state_model; y=m; k=0.3*m/0.8; end;
shocks; var e; stderr 1; end;
"""

@testset "M14: what the interpreter lacks is not caught by the file's try" begin
    e, _ = rs_run(joinpath(@__DIR__, "data", "review_sol"), "m14_refuse.mod")         # Dynare: M_.params(1) = 0.7
    @test e isa JDyn.ModelError && occursin("cannot be interpreted", e.msg)
    # a feature it has since learnt runs in the try
    ws, _ = rs_text(RS_AR * "verbatim;\ntry\n q=containers.Map(); M_.params(1)=0.7;\ncatch\n M_.params(1)=0.9;\nend\nend;\nstoch_simul(order=1,irf=0,nograph);")
    @test ws.M_.params[1] == 0.7
    # an error MATLAB raises is caught
    ws, _ = rs_text(RS_AR * "try\n x=ones(2,3)*ones(2,3); r=0.7;\ncatch\n r=0.9;\nend\nstoch_simul(order=1,irf=0,nograph);")
    @test ws.M_.params[1] == 0.9
end

@testset "M25: exclude_eqs reaches the second run of the preprocessor" begin
    old = JDyn.octave_exact()
    try
        for ox in (true, false)
            JDyn.set_octave_exact!(ox)
            ws, _ = rs_text("""
                var y k z; varexo e; parameters r; r=0.5;
                model; [name='a'] y=r*y(-1)+e; [name='b'] k=0.3*y+0.2*k(-1); [name='c'] z=0.9*z(-1)+k; end;
                steady_state_model; y=0; k=0; end; shocks; var e; stderr 1; end; stoch_simul(order=1,irf=0,nograph);"""; extra_args=["exclude_eqs=[name='c']"])
            @test collect(ws.M_.endo_names) == ["y", "k"] && ws.oo_.dr.ghx ≈ [0.5 0.0; 0.15 0.2]
        end
    finally
        JDyn.set_octave_exact!(old)
    end
end

@testset "S-J1: the simulation is not longer than drop: message, the earlier moments stay" begin
    ws, w = rs_text(RS_AR * "stoch_simul(order=1,irf=3,nograph); stoch_simul(order=1,irf=2,periods=50,drop=100,nograph);")
    @test length(ws.oo_.irfs.y_e) == 3
    @test all(isfinite, ws.oo_.mean)
    @test any(x -> occursin("shorter than the number of observations", x), w)
end

@testset "M1: run_matlab: a command on copies leaves M_, options_ and oo_ alone" begin
    d = mktempdir(); write(joinpath(d, "m.mod"), RS_AR * "stoch_simul(order=1,irf=4,nograph) y;")
    write(joinpath(d, "drv.m"), """
    dynare m
    M2 = M_; M2.params(1) = 0.9; O2 = options_; O2.irf = 2;
    [info, oo2, O3, M3] = stoch_simul(M2, O2, oo_, {'k'});
    a = [M_.params' options_.irf numel(oo_.irfs.y_e) M3.params' O3.irf numel(oo2.irfs.k_e)]; b = isfield(oo_.irfs, 'k_e');
    [dr, info] = resol(0, M2, O2, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state); c = [dr.ghx(1,1) oo_.dr.ghx(1,1) M_.params(1)];
    """)
    v = with_logger(() -> redirect_stdout(() -> run_matlab(joinpath(d, "drv.m")), devnull), NullLogger()).vars
    @test vec(v["a"]) == [0.5, 2, 4, 4, 0.9, 2, 2, 2] && v["b"] == false
    @test vec(v["c"]) ≈ [0.9, 0.5, 0.5]
end

@testset "S-P8: orders above 1 on models without leads or lags stop before the library, whoever calls" begin
    for f in ("sb4_backward3", "sb4_backward2k", "sb4_forward3", "sb4_static3", "sb4_static2")
        e, _ = rs_run(joinpath(RS, "sol"), f * ".mod")
        @test e isa JDyn.ModelError && occursin("not implemented for purely", e.msg)
    end
end
