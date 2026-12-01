# run_matlab / @run_matlab: MATLAB driver scripts that call Dynare
include("common.jl")

function _driver_dir()
    d = mktempdir()
    write(joinpath(d, "ar1.mod"), """
    @#ifndef horizon
    @#define horizon = 5
    @#endif
    var y; varexo e; parameters rho;
    rho = 0.5;
    set_param_value('rho', rho_val);
    model; y = rho*y(-1) + e; end;
    shocks; var e; stderr 1; end;
    stoch_simul(order=1, irf=@{horizon}, nograph);
    """)
    write(joinpath(d, "driver.m"), """
    rho_val = 0.8;
    dynare ar1 noclearall -Dhorizon=7
    g1 = oo_.dr.ghx;
    n1 = length(oo_.irfs.y_e);
    rho_val = 0.4;
    dynare('ar1', 'noclearall');
    g2 = oo_.dr.ghx;
    n2 = length(oo_.irfs.y_e);
    ratio = g1 / g2;
    """)
    write(joinpath(d, "loop.m"), """
    rho_val = 0.8;
    dynare ar1 noclearall
    vals = [0.2 0.6];
    g = zeros(1, 2);
    for i = 1:2
        set_param_value('rho', vals(i));
        [info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, {'y'});
        g(i) = oo_.dr.ghx;
    end
    M_.params(1) = 0.3;
    stoch_simul('y');
    g3 = oo_.dr.ghx;
    """)
    write(joinpath(d, "commands.m"), """
    rho_val = 0.5;
    dynare ar1 noclearall
    [eig, ok, info] = check(M_, options_, oo_);
    fc = forecasts.run({'y'}, M_, options_, oo_, 'simul');
    has_mean = isfield(fc, 'Mean');
    options_.periods = 10;
    oo_ = perfect_foresight_setup(M_, options_, oo_);
    oo_.exo_simul(2) = 1;
    oo_ = perfect_foresight_solver(M_, options_, oo_);
    path = oo_.endo_simul;
    """)
    write(joinpath(d, "clears.m"), """
    rho_val = 0.8;
    dynare ar1
    """)
    d
end

@testset "run_matlab: driver script with noclearall, -D and post-processing" begin
    d = _driver_dir()
    r = with_logger(NullLogger()) do
        run_matlab(joinpath(d, "driver.m"))
    end
    v = r.vars
    @test v["g1"][1] ≈ 0.8 && v["g2"][1] ≈ 0.4 && v["ratio"][1] ≈ 2.0
    @test v["n1"] == 7 && v["n2"] == 5
    @test length(r.workspaces) == 2 && r.workspaces[2].oo_.dr.ghx[1] ≈ 0.4
    @test v["oo_"] === r.workspaces[2].oo_ && JDyn.CURRENT[] === r.workspaces[2]
    # without noclearall the script's variables are cleared first, as Dynare does: rho_val is gone
    @test_throws Exception with_logger(NullLogger()) do
        run_matlab(joinpath(d, "clears.m"))
    end
    # @run_matlab defines the script's variables in the caller's module
    m = Module(:RMTest)
    Core.eval(m, :(using JDyn))
    with_logger(NullLogger()) do
        Core.eval(m, :(@run_matlab $(joinpath(d, "driver.m"))))
    end
    @test Core.eval(m, :(ratio))[1] ≈ 2.0 && Core.eval(m, :(oo_.dr.ghx))[1] ≈ 0.4
end

@testset "run_matlab: Dynare commands from the script (set_param_value, stoch_simul, M_ edits)" begin
    d = _driver_dir()
    r = with_logger(NullLogger()) do
        run_matlab(joinpath(d, "loop.m"))
    end
    @test r.vars["g"] ≈ [0.2 0.6]
    @test r.vars["g3"][1] ≈ 0.3
    @test r.workspaces[1].M_.params[1] ≈ 0.3
end

@testset "run_matlab: check, forecasts.run and perfect foresight from the script" begin
    d = _driver_dir()
    r = with_logger(NullLogger()) do
        run_matlab(joinpath(d, "commands.m"))
    end
    v = r.vars
    @test v["eig"][1] ≈ 0.5 && v["ok"] == 1.0 && v["info"] == 0.0
    @test v["has_mean"] == true
    p = vec(v["path"])
    @test length(p) == 11 && p[2] ≈ 1.0 && p[3] ≈ 0.5 && p[4] ≈ 0.25
end

# ---------------------------------------------------------------------------------------------------------------------------
# resol, osr.run, conditional_forecasts.run, the second output of perfect_foresight_solver, and the estimation / smoother / OccBin /
# discretionary wrappers, each compared with the same computation run from the .mod file.
_drv(d, name, txt; kw...) = (write(joinpath(d, name), txt); with_logger(NullLogger()) do; run_matlab(joinpath(d, name); kw...); end)
_mod_ws(path; kw...) = with_logger(NullLogger()) do; JDyn.dynare(path; kw...); end
function _re_dir()
    re = joinpath(@__DIR__, "ref_oo_estimation")
    d = mktempdir()
    for f in readdir(re; join=true)
        isfile(f) && cp(f, joinpath(d, basename(f)))
    end
    d
end
_maxabs(a, b) = maximum(abs.(Float64.(a) .- Float64.(b)))

@testset "run_matlab: resol and the dseries of perfect_foresight_solver" begin
    d = _driver_dir()
    r = _drv(d, "resol_driver.m", """
    rho_val = 0.5;
    dynare ar1 noclearall
    [dr, info, params] = resol(0, M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
    g1 = dr.ghx; i1 = info; p1 = params;
    M_.params(1) = 0.9;
    [dr2, info2] = resol(0, M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
    g2 = dr2.ghx; gu2 = dr2.ghu;
    oo_.dr = dr2;
    [dr3, info3] = resol(1, M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
    ev3 = dr3.eigval;
    M_.params(1) = 1.5;                       % explosive: Blanchard-Kahn fails
    [dr4, info4] = resol(0, M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
    options_.periods = 5;
    oo_ = perfect_foresight_setup(M_, options_, oo_);
    oo_.exo_simul(2) = 1;
    M_.params(1) = 0.5;
    [oo_, ts] = perfect_foresight_solver(M_, options_, oo_);
    tsd = ts.y.data;
    n = ts.nobs;
    path = oo_.endo_simul;
    """)
    v = r.vars
    @test v["g1"][1] ≈ 0.5 && v["i1"] == 0 && v["p1"][1] ≈ 0.5
    @test v["g2"][1] ≈ 0.9 && v["gu2"][1] ≈ 1 && v["info2"] == 0
    @test v["ev3"][1] ≈ 0.9
    @test v["info4"][1] == 4 || v["info4"][1] == 3                           # unstable root of a backward model: no (or too many) stable roots
    @test v["n"] == 6 && vec(v["tsd"]) ≈ vec(v["path"])                       # initial period + the 5 simulated ones
end

@testset "run_matlab: osr.run against osr in the .mod file" begin
    d = mktempdir()
    cp(joinpath(@__DIR__, "ref_optimal_policy", "pol_osr.mod"), joinpath(d, "pol_osr.mod"))
    ws = _mod_ws(joinpath(d, "pol_osr.mod"))
    ref = ws.oo_.osr.optim_params
    r = _drv(d, "osr_driver.m", """
    dynare pol_osr nograph
    opt0 = [oo_.osr.optim_params.gammax0 oo_.osr.optim_params.gammac0];
    % back to the file's starting values, then optimise again with Dynare 7.2's call
    start = [0.2 1.5 8 3];
    for i = 1:length(M_.osr.param_names)
        M_.params(M_.osr.param_indices(i)) = start(i);
    end
    var_list_ = {};
    [info, oo_, options_, M_] = osr.run(M_, options_, oo_, var_list_, M_.osr.param_names);
    opt1 = [oo_.osr.optim_params.gammax0 oo_.osr.optim_params.gammac0 oo_.osr.optim_params.gamma_y_ oo_.osr.optim_params.gamma_inf_];
    f1 = oo_.osr.objective_function;
    p1 = M_.params(M_.osr.param_indices);
    """)
    v = r.vars
    @test v["info"] == 0
    @test _maxabs(vec(v["opt1"]), [ref.gammax0, ref.gammac0, ref.gamma_y_, ref.gamma_inf_]) < 1e-5
    @test abs(v["f1"] - ws.oo_.osr.objective_function) < 1e-8
    @test _maxabs(vec(v["p1"]), vec(v["opt1"])) < 1e-12                       # the optimum is left in M_.params
    # a subset of the rule's parameters, named in the call
    r2 = _drv(d, "osr_driver2.m", """
    dynare pol_osr nograph
    [info, oo_, options_, M_] = osr.run(M_, options_, oo_, {}, {'gammax0'; 'gammac0'});
    names = fieldnames(oo_.osr.optim_params);
    nn = length(names);
    """)
    @test r2.vars["nn"] == 2
end

@testset "run_matlab: conditional_forecasts.run against conditional_forecast in the .mod file" begin
    d = mktempdir()
    cp(joinpath(@__DIR__, "forecast", "fc_cal.mod"), joinpath(d, "fc_cal.mod"))
    ws = _mod_ws(joinpath(d, "fc_cal.mod"))                                    # CF1: both shocks controlled, so deterministic
    cf1 = ws.vars["CF1"]
    r = _drv(d, "cf_driver.m", """
    dynare fc_cal nograph
    M_.endo_histval = [];                       % the file's later histval block is not the start of CF1
    ig = find(strcmp(M_.endo_names, 'gy_obs'));
    ip = find(strcmp(M_.endo_names, 'gp_obs'));
    constrained_vars_ = [ig; ip];
    constrained_paths_ = NaN(2, 7);
    constrained_paths_(1, 1:5) = [1.01 0.996 1.003 1.003 1.003];
    constrained_paths_(2, 1:7) = 1.012;
    options_cond_fcst_ = struct();
    options_cond_fcst_.controlled_varexo = {'e_a'; 'e_m'};
    options_cond_fcst_.parameter_set = 'calibration';
    options_cond_fcst_.replic = 20;
    options_cond_fcst_.periods = 12;
    oo_.conditional_forecast = conditional_forecasts.run(M_, options_, oo_, bayestopt_, estim_params_, constrained_paths_, constrained_vars_, options_cond_fcst_);
    cf = oo_.conditional_forecast;
    """)
    cf = r.vars["cf"]
    for k in keys(cf1)
        a, b = cf1[k], cf[k]
        if a isa MStruct
            for vn in keys(a)
                x, y = a[vn], b[vn]
                x isa MStruct || continue
                for f in keys(x)
                    @test _maxabs(x[f], y[f]) < 1e-12
                end
            end
        end
    end
    @test !isempty(keys(cf)) && collect(keys(cf)) == collect(keys(cf1))
    # options_cond_fcst_.parameter_set as a numeric vector is refused
    @test_throws Exception _drv(d, "cf_bad.m", """
    dynare fc_cal nograph
    options_cond_fcst_ = struct(); options_cond_fcst_.controlled_varexo = {'e_a'; 'e_m'}; options_cond_fcst_.parameter_set = [1 2];
    cf = conditional_forecasts.run(M_, options_, oo_, bayestopt_, estim_params_, [1.01], 12, options_cond_fcst_);
    """)
end

@testset "run_matlab: dynare_estimation, evaluate_smoother, occbin.solver and discretionary_policy against the .mod file" begin
    # estimation (+ smoother) at the calibration (mode_compute=0): the driver changes options_, the reference is the .mod statement with the smoother
    d = _re_dir()
    r = _drv(d, "est_driver.m", """
    dynare est_small -DVARIANT=2 nograph
    options_.smoother = 1;
    oo_recursive_ = dynare_estimation({'y'; 'pi'});
    sm = oo_.SmoothedVariables.y;
    """)
    ws = _mod_ws(joinpath(d, "est_small.mod"); extra_args=["-DVARIANT=1"])
    @test _maxabs(r.vars["sm"], ws.oo_.SmoothedVariables.y) < 1e-12
    # calib_smoother through evaluate_smoother('calibration', ...)
    r = _drv(d, "smo_driver.m", """
    dynare est_small -DVARIANT=7 nograph
    options_.datafile = 'est_nk_data';
    [oo_, M_, options_, bayestopt_] = evaluate_smoother('calibration', {'y'; 'pi'}, M_, oo_, options_, bayestopt_, estim_params_);
    sm = oo_.SmoothedVariables.y;
    """)
    ws = _mod_ws(joinpath(d, "est_small.mod"); extra_args=["-DVARIANT=4"])
    @test _maxabs(r.vars["sm"], ws.oo_.SmoothedVariables.y) < 1e-12
    # OccBin: a different bound set in the script, as the file with that bound
    d = mktempdir()
    zlb = read(joinpath(@__DIR__, "obc", "obc_zlb.mod"), String)
    write(joinpath(d, "obc_zlb.mod"), zlb)
    write(joinpath(d, "obc_zlb2.mod"), replace(zlb, "rbar=-0.01" => "rbar=-0.02"))
    r = _drv(d, "occ_driver.m", """
    dynare obc_zlb nograph
    set_param_value('rbar', -0.02);
    [oo_.dr, oo_.occbin.simul] = occbin.solver(M_, options_, oo_.dr, oo_.steady_state, oo_.exo_steady_state, oo_.exo_det_steady_state);
    pw = oo_.occbin.simul.piecewise;
    """)
    ws = _mod_ws(joinpath(d, "obc_zlb2.mod"))
    @test _maxabs(r.vars["pw"], ws.oo_.occbin.simul.piecewise) < 1e-12
    ws0 = _mod_ws(joinpath(d, "obc_zlb.mod"))
    @test _maxabs(r.vars["pw"], ws0.oo_.occbin.simul.piecewise) > 1e-6          # the bound mattered
    # discretionary_policy at another calibration
    d = mktempdir()
    gd = read(joinpath(@__DIR__, "ref_optimal_policy", "pol_gali_disc.mod"), String)
    write(joinpath(d, "pol_gali_disc.mod"), gd)
    write(joinpath(d, "pol_gali_disc2.mod"), replace(gd, "theta=2/3;" => "theta=0.5;"))
    r = _drv(d, "disc_driver.m", """
    dynare pol_gali_disc nograph
    set_param_value('theta', 0.5);
    var_list_ = {'y_gap'; 'pi'; 'p'; 'u'};
    [info, oo_, options_, M_] = discretionary_policy(M_, options_, oo_, var_list_);
    gx = oo_.dr.ghx;
    gu = oo_.dr.ghu;
    """)
    ws = _mod_ws(joinpath(d, "pol_gali_disc2.mod"))
    @test r.vars["info"] == 0 && _maxabs(r.vars["gx"], ws.oo_.dr.ghx) < 1e-10 && _maxabs(r.vars["gu"], ws.oo_.dr.ghu) < 1e-10
    ws0 = _mod_ws(joinpath(d, "pol_gali_disc.mod"))
    @test _maxabs(r.vars["gu"], ws0.oo_.dr.ghu) > 1e-4
end
