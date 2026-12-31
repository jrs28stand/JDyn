# The second review of 30 December 2026, part B: findings in estimation, moments, sensitivity, OccBin's commands, the semi-structural toolbox, dseries and the LaTeX files, and Jacob's
# rulings of the same day on ten Dynare bugs and on pydyn's pull request 114. Dynare's numbers: Octave 8.4 on the same files.
using Test, Logging, LinearAlgebra, Statistics
isdefined(@__MODULE__, :REF) || include("common.jl")
const AB = JDyn.JDynCore
"`dynare` on a text: the workspace, the ids of the bugs met, the messages and the folder."
function abrun(text; files=Dict{String,String}(), kw...)
    dir = mktempdir()
    for (k, v) in files; write(joinpath(dir, k), v); end
    write(joinpath(dir, "m.mod"), text)
    AB.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Info)
    ws = with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(dir, "m.mod"); kw...), devnull), l)
    (ws=ws, bugs=AB.dynare_bugs_warned(), msgs=[string(r.message) for r in l.logs], dir=dir)
end
aberror(text; kw...) = try; abrun(text; kw...); ""; catch e; sprint(showerror, e); end
said(r, s) = any(occursin(s, x) for x in r.msgs)

@testset "matched_irfs_weights: the weighting matrix is inverted" begin
    text = """var y pi; varexo e u; parameters r a; r=0.7; a=0.4;
    model(linear); y=r*y(-1)+e; pi=a*pi(-1)+0.3*y+u; end;
    shocks; var e; stderr 1; var u; stderr 1; end;
    varobs y pi;
    matched_irfs;
    var y; varexo e; periods 1 2; values 1.0 0.6; weights 5 5;
    var pi; varexo e; periods 1 2; values 0.3 0.4; weights 5 5;
    end;
    MARK
    estimated_params; r, 0.7; a, 0.4; end;
    method_of_moments(mom_method=irf_matching, mode_compute=0, nograph);
    """
    with, without = abrun(replace(text, "MARK" => "matched_irfs_weights; y(1), e, pi(1), e, 1; end;")), abrun(replace(text, "MARK" => ""))
    W = with.ws.oo_.mom.weighting_info.W
    @test W[1, 3] == 1 && with.ws.oo_.mom.weighting_info.Winv ≈ inv(W)
    @test without.ws.oo_.mom.weighting_info.W[1, 3] == 0
end

@testset "sensitivity: which draws are explosive" begin
    counts(r) = (d = AB.mat_read(joinpath(r.dir, "m", "gsa", "m_prior.mat")); [length(d[k]) for k in ("istable", "iunstable", "iindeterm")])
    neg = """var a b x y z; varexo e u v; parameters rho; rho=0.5;
    model(linear); a=0.5*a(-1)+u; b=0.6*b(-1)+v; x=rho*x(-1)+e; y(+1)=-3*y+a+x; z(+1)=-4*z+b; end;
    shocks; var e; stderr 1; var u; stderr 1; var v; stderr 1; end;
    varobs a x;
    estimated_params; rho, uniform_pdf,,, 0.1, 1.9; end;
    sensitivity(nodisplay,nograph,Nsam=32);
    """
    # rho above one adds an unstable root to two (-3 and -4) for two forward-looking variables: explosive, never indeterminate
    r = abrun(neg); @test counts(r) == [16, 16, 0] && "gsa-negative-unstable-roots" in r.bugs
    @test counts(abrun(neg; replicate_dynare_bugs=true)) == [16, 16, 16]                           # Octave's
    # a zero coefficient gives an infinite root of either sign, which is not a small one
    inf = replace(neg, "y(+1)=-3*y+a+x; z(+1)=-4*z+b;" => "y=0.5*y(+1)+a+x; z=b+0.3*x;")
    r = abrun(inf); @test counts(r)[3] == 0 && !("gsa-negative-unstable-roots" in r.bugs)
end

@testset "dseries: detrend of a series with missing observations" begin
    r = abrun("""var y; varexo e; model; y=.5*y(-1)+e; end;
    verbatim;
    c=dseries([NaN 1;1 2;2 3;-3 6;NaN NaN;5 NaN;6 NaN;7 NaN],'2000Q1',{'c1','c2'}); r=(c.detrend()); oo_.zz=r.data; s=(c.center()); oo_.zc=s.data;
    end;
    """)
    @test isequal(r.ws.oo_.zz, [NaN -2; -2 -1; -1 0; -6 3; NaN NaN; 2 NaN; 3 NaN; 4 NaN])
    @test all(isnan, r.ws.oo_.zc)                              # center takes the ordinary mean, as Dynare
end

@testset "an epilogue block on one line" begin
    e1 = AB.parse_epilogue("var a; epilogue; g = b-b(-1); h=exp(a); end; model; a=1; end;")
    @test e1 == [("g", "b-b(-1)"), ("h", "exp(a)")]
    @test AB.parse_epilogue("epilogue;\n g = b-b(-1);\n h=exp(a);\nend;\nmodel; a=1; end;") == e1
    @test isempty(AB.parse_epilogue("model; a=1; end;"))
end

const SDMOD = """var pb a b ob p2; varexo ep ea eb; parameters r1 r2; r1=.7; r2=.5;
model; a=r1*a(-1)+ea; b=r2*b(-1)+.2*a+eb; pb-.5=.4*(pb(-1)-.5)+.3*b-.2*a+ep; ob=a+.3*b+1+0*pb(-2); p2=pb(-1)+.1*a(+1); end;
steady_state_model; a=0;b=0;pb=.5;ob=1;p2=.5; end;
shocks; var ep; stderr .3; var ea; stderr .6; var eb; stderr .4; end;
varobs pb ob;
shock_groups(name=gg); 'sup' = ea, ep; 'dem'=eb; end;
shock_groups(name=g2); one = eb; end;
init2shocks; a ea; b eb; end;
"""
const SDDATA = "ob,pb\n" * join(["$(round(1 + 0.6sin(1.3i) + 0.3cos(2.9i), digits=6)),$(round(0.5 + 0.2sin(0.7i + 1), digits=6))" for i in 1:44], "\n") * "\n"
function sheet(r, name)
    cells = AB._xlsx_cells(AB._xlsx_book(joinpath(r.dir, "m", "Output", name)), 1)
    M = Matrix{Any}(missing, maximum(c -> c[1], cells), maximum(c -> c[2], cells))
    for (i, j, v) in cells; v === nothing || (M[i, j] = v); end
    M
end

@testset "spreadsheets of the decompositions" begin
    sd(extra="") = "shock_decomposition(datafile='d.csv',first_obs=2,nobs=36,parameter_set=calibration,nograph$extra);\n"
    f = Dict("d.csv" => SDDATA)
    names(r) = filter(endswith(".xlsx"), readdir(joinpath(r.dir, "m", "Output")))
    # options_.initial_date also dates initial_condition_decomposition
    r = abrun(SDMOD * "options_.initial_date=dates('2000Q2');\n" * sd() * "initial_condition_decomposition(write_xls,type=yoy) ob;\n"; files=f)
    @test sheet(r, only(names(r)))[2, 1] == 2001.0
    # the legend: the shocks of no group, and a shock with the initial condition that init2shocks gives it
    r = abrun(SDMOD * sd() * "plot_shock_decomposition(nograph,write_xls,use_shock_groups=g2) ob;\n"; files=f)
    c = sheet(r, only(names(r)))
    @test isequal(c[end-1:end, 1:3], ["one" "eb" missing; "Others + Initial Values" "ep" "ea"])
    r = abrun(SDMOD * sd() * "plot_shock_decomposition(nograph,write_xls,init2shocks,use_shock_groups=gg) ob;\n"; files=f)
    c = sheet(r, only(names(r)))
    @test isequal(c[end-2:end, 1:3], ["sup" "ea + a" "ep"; "dem" "eb + b" missing; "Initial values" missing missing])
end

@testset "figures of stoch_simul(order=2) in a linear model" begin
    r = abrun("var y; varexo e; model; y=.5*y(-1)+e; end;\nshocks; var e; stderr 1; end;\nstoch_simul(order=2,irf=5,noprint);\n"; plots=true)
    @test any(endswith(f, ".svg") for (_, _, fs) in walkdir(r.dir) for f in fs)
end

@testset "LaTeX files" begin
    plain(x) = replace(x, r"^% \d\d-\w+-\d+ [\d:]+,"m => "% ,")
    text = """var y x; varexo e; parameters r; r=.5; model; y=r*y(+1)*.5+x; x=.5*x(-1)+e; end;
    steady_state_model; x=0; y=0; end;
    shocks; var e; stderr 1; end;
    write_latex_dynamic_model;
    stoch_simul(order=1,irf=0,TeX);
    write_latex_static_model;
    write_latex_definitions; write_latex_parameter_table;
    """
    r = abrun(text)
    tex = joinpath(r.dir, "m", "latex")
    ref = joinpath(@__DIR__, "ref_audit2b", "latex")
    for f in readdir(ref)
        @testset "$f" begin; @test isfile(joinpath(tex, "m_" * f)) || isfile(joinpath(tex, f)); end
        p = isfile(joinpath(tex, f)) ? joinpath(tex, f) : joinpath(tex, "m_" * f)
        isfile(p) && @testset "$f text" begin; @test plain(read(p, String)) == plain(read(joinpath(ref, f), String)); end
    end
    # filtered, second-order, pruned and simulated moments
    model = "var y x; varexo e u; parameters r; r=.5; model; y=r*y(+1)*.5+x+0.1*x^2+u; x=.5*x(-1)+e; end; steady_state_model; x=0; y=0; end;\nshocks; var e; stderr 1; var u; stderr 0.5; end;\nset_dynare_seed(5);\n"
    more = joinpath(@__DIR__, "ref_audit2b", "latex_tables")
    for (c, o) in (("a", "order=1,hp_filter=1600"), ("b", "order=2"), ("c", "order=2,pruning"), ("d", "order=1,periods=300,drop=50"))
        r = abrun(model * "stoch_simul($o,irf=0,TeX);\n"; random=:octave)
        for f in filter(startswith("tex_$(c)_"), readdir(more))
            p = joinpath(r.dir, "m", "latex", replace(f, "tex_$(c)_" => "m_"))
            a, b = isfile(p) ? plain(read(p, String)) : "", plain(read(joinpath(more, f), String))
            a == b || foreach(((x, y),) -> x == y || println(f, ": ", x, " | ", y), zip(split(a, "\n"), split(b, "\n")))
            @testset "$f" begin; @test a == b; end
        end
    end
end

# ------------------------------------------------------------------------------------------------ OccBin
const NKB = """var y p r rn a u; varexo ey ep er; parameters be si ka fp fy rho ra ru rlb hb;
be=0.99; si=1.5; ka=0.03; fp=1.8; fy=0.15; rho=0.6; ra=0.8; ru=0.5; rlb=-0.01; hb=0.2;
model; #rgap = r - p(+1);
y = hb*y(-1) + (1-hb)*y(+1) - 1/si*rgap + a; p = be*p(+1) + ka*y + u;
rn = rho*r(-1) + (1-rho)*(fp*p + fy*y) + er;
[name='rate', relax='elb'] r = rn; [name='rate', bind='elb'] r = rlb;
a = ra*a(-1) + ey; u = ru*u(-1) + ep;  end;
occbin_constraints; name 'elb'; bind rn < rlb; relax rn > rlb; end;
steady_state_model; y=0; p=0; r=0; rn=0; a=0; u=0;  end; steady;
shocks; var ey; stderr 0.012; var ep; stderr 0.003; var er; stderr 0.002;  end;
"""
const NKDATA = read(joinpath(@__DIR__, "ref_audit2b", "nk.csv"), String)
const NKF = Dict("d.csv" => NKDATA)
const OBR = matread(joinpath(@__DIR__, "ref_audit2b", "occbin.mat"))
const NKSM = "varobs rn y p;\noccbin_setup(likelihood_piecewise_kalman_filter,smoother_piecewise_kalman_filter);\n"
near(a, b, tol) = size(a) == size(b) && maximum(abs, a .- b) < tol

@testset "OccBin: filter_decomposition, occbin.shock_decomposition, occbin.irf in a smoothed state" begin
    r = abrun(NKB * NKSM * "calib_smoother(datafile='d.csv',filter_decomposition,filter_step_ahead=[1 2]);\n"; files=NKF)
    @test near(r.ws.oo_.FilteredVariablesShockDecomposition, OBR["fdecomp"], 1e-8)
    @test near(r.ws.oo_.occbin.linear_smoother.decomp, OBR["fldecomp"], 1e-8)
    head = NKB * "stoch_simul(order=1,irf=0,noprint);\n" * NKSM * "calib_smoother(datafile='d.csv');\n"
    dec = "oo_=occbin.shock_decomposition(oo_,M_,options_,{'y'});\n"
    r = abrun(head * dec * "options_.irf=8;\noptions_.occbin.irf.t0=5;\nir=occbin.irf(M_,oo_,options_); oo_.irp=ir.piecewise.y_ey_neg; oo_.irl=ir.linear.y_ey_neg;\n"; files=NKF)
    S, L = r.ws.oo_.occbin.smoother, r.ws.oo_.occbin.linear_smoother
    for (x, k) in ((S.decomp, "decomp"), (S.wdecomp, "wdecomp"), (S.init_decomp, "init"), (L.decomp, "ldecomp"), (L.init_decomp, "linit"))
        @testset "$k" begin; @test near(x, OBR[k], 1e-8); end
    end
    @test near(vec(r.ws.oo_.irp), vec(OBR["irp"]), 1e-9) && near(vec(r.ws.oo_.irl), vec(OBR["irl"]), 1e-9)
    # periods after the sample (occbin-decomposition-forecast-stops): the shocks and the initial state still add up to the path without new shocks
    more = head * "options_.occbin.shock_decomp.nfrcst=6;\n" * dec
    f = abrun(more; files=NKF)
    @test "occbin-decomposition-forecast-stops" in f.bugs
    D = f.ws.oo_.occbin.smoother.decomp
    @test size(D, 3) == size(S.decomp, 3) + 6 && near(D[:, :, 1:end-6], S.decomp, 1e-12)
    @test maximum(abs, sum(D[:, 1:end-1, :]; dims=2) .- D[:, end:end, :]) < 1e-10
    m = f.ws.model
    ob, inv = AB.Occbin(m), Int.(vec(f.ws.oo_.dr.inv_order_var))
    last_ = f.ws.oo_.occbin.smoother.alphahat[inv, end]
    path = AB.simulate(ob, zeros(6, m.n_exo); init=last_, periods=60, check_ahead_periods=200).piecewise[1:6, :] .- ob.ys'
    miss = maximum(abs, S.decomp[:, end, end] .- last_)
    @test miss < 1e-10 && maximum(abs, D[:, end, end-5:end]' .- path) < 1e-10
    @test occursin("out of bound", aberror(more; files=NKF, replicate_dynare_bugs=true))
end

@testset "OccBin: commands that are linear after its smoother say so" begin
    text = NKB * "%s calib_smoother(datafile='d.csv');\nshock_decomposition(parameter_set=calibration) y;\nshock_decomposition(parameter_set=calibration) p;\ninitial_condition_decomposition y;\nsmoother2histval;\nforecast(periods=5) y;\n"
    r = abrun(replace(text, "%s" => NKSM); files=NKF)
    for kind in ("shock_decomposition", "initial_condition_decomposition", "forecast")
        @test count(startswith("$kind works with the linear model"), r.msgs) == 1
    end
    r = abrun(replace(text, "%s" => "varobs rn y p;\noptions_.occbin.smoother.status=false;\n"); files=NKF)
    @test !said(r, "works with the linear model")
end

@testset "OccBin: init_binding_indicator" begin
    r = abrun(NKB * "shocks(surprise); var ey; periods 1; values -0.05; end;\noccbin_setup;\noptions_.occbin.simul.init_binding_indicator=[true(6,1);false(195,1)];\noccbin_solver(simul_periods=20);\n")
    @test near(r.ws.oo_.occbin.simul.piecewise, OBR["ind"], 1e-10)
end

@testset "occbin.forecast: rows of shock paths, shocks without variance" begin
    f = "[fc,ef,yf]=occbin.forecast(options_,M_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state,4);\n"
    head = NKB * "histval; y(0)=0; end;\nstoch_simul(order=1,irf=0,noprint);\noccbin_setup;\noptions_.occbin.forecast.replic=0;\n"
    row = head * "options_.occbin.forecast.SHOCKS0={{'er',[0.004 0 0 0]},{'ey',[-0.03 -0.01 0 0]}};\n" * f * "oo_.yf=yf;\n"
    col = replace(row, "},{'ey'" => "};{'ey'")
    r, c = abrun(row), abrun(col)
    @test near(r.ws.oo_.yf, OBR["col"], 1e-10) && near(c.ws.oo_.yf, OBR["col"], 1e-10)
    @test r.bugs == ["occbin-forecast-row-cell"] && isempty(c.bugs)
    @test near(abrun(row; replicate_dynare_bugs=true).ws.oo_.yf, OBR["row"], 1e-10)
    # replications: with no variance at all but in er the draws are tiny, the path of ey is what remains
    draws = replace(col, "replic=0" => "replic=8", "var ey; stderr 0.012" => "var ey; stderr 0", "var er; stderr 0.002" => "var er; stderr 1e-9", "var ep; stderr 0.003" => "var ep; stderr 0",
                    "oo_.yf=yf" => "oo_.y=fc.piecewise.Mean.y")
    k = findfirst(==("y"), r.ws.model.endo_names)
    x = abrun(draws)
    @test "occbin-forecast-zero-variance-path" in x.bugs && maximum(abs, vec(x.ws.oo_.y) .- OBR["col"][2:end, k]) < 1e-6
    @test maximum(abs, vec(abrun(draws; replicate_dynare_bugs=true).ws.oo_.y) .- OBR["col"][2:end, k]) > 1e-3
end

@testset "OccBin: options that a likelihood with the constraint cannot honour" begin
    est(o, pre="") = NKB * "varobs rn y p;\nestimated_params; rho, 0.6, beta_pdf, 0.6, 0.1; end;\n" * pre * "occbin_setup;\noptions_.debug=true;\nestimation(datafile='d.csv',mode_compute=0,mh_replic=0,cova_compute=0,nograph$o);\n"
    lik(r) = r.ws.oo_.likelihood_at_initial_parameters
    plain = replace(NKB, r"occbin_constraints;.*?end;"s => "", "[name='rate', relax='elb'] r = rn; [name='rate', bind='elb'] r = rlb;" => "r = rn;")
    linear = abrun(replace(est(",conditional_likelihood"), NKB => plain, "occbin_setup;\n" => ""); files=NKF)
    e = aberror(est(",conditional_likelihood"); files=NKF)
    @test occursin("conditional_likelihood cannot be combined with occbin_constraints", e)
    r = abrun(est(",conditional_likelihood"); files=NKF, replicate_dynare_bugs=true)
    @test lik(r) ≈ lik(linear) rtol = 1e-9
    @test "occbin-conditional-likelihood-drops-bound" in r.bugs
    r = abrun(est(",conditional_likelihood", "options_.occbin.likelihood.status = false;\n"); files=NKF)
    @test lik(r) ≈ lik(linear) rtol = 1e-9
    @test isempty(r.bugs)
    @test occursin("dsge_var cannot be combined with occbin_constraints", aberror(est(",dsge_var=1,dsge_varlag=1,first_obs=2"); files=NKF))
    r = abrun(est(",dsge_var=1,dsge_varlag=1,first_obs=2"); files=NKF, replicate_dynare_bugs=true)
    @test lik(r) ≈ lik(abrun(replace(est(",dsge_var=1,dsge_varlag=1,first_obs=2"), NKB => plain, "occbin_setup;\n" => ""); files=NKF, replicate_dynare_bugs=true)) rtol = 1e-9
    # irf_calibration and moment_calibration act on the linear solution, as in dsge_likelihood.m
    cal(lo) = "irf_calibration; y(1), ey, [$lo, 9]; end;\n"
    base = abrun(est(""); files=NKF)
    @test lik(abrun(est("", cal(-9)); files=NKF)) == lik(base)
    @test occursin("violates one (many) endogenous prior restriction", aberror(est("", cal(5)); files=NKF))
end

# ------------------------------------------------------------------------------------------------ identification
const IDMOD = """var x pinf rr a; varexo e u v; parameters bet kap sig phi rho rhoa;
bet=0.99; kap=0.1; sig=1.5; phi=1.5; rho=0.6; rhoa=0.8;
model;
x=x(+1)-(1/sig)*(rr-pinf(+1))+a;
pinf=bet*pinf(+1)+kap*x+u;
rr=rho*rr(-1)+(1-rho)*phi*pinf+v;
a=rhoa*a(-1)+e;
end;
shocks; var e; stderr 0.5; var u; stderr 0.3; var v; stderr 0.2; end;
estimated_params; stderr e, inv_gamma_pdf, 0.5, 2; stderr u, inv_gamma_pdf, 0.3, 2; kap, gamma_pdf, 0.12, 0.05;
phi, normal_pdf, 1.6, 0.2; rho, beta_pdf, 0.5, 0.1; rhoa, beta_pdf, 0.7, 0.1; end;
varobs x pinf rr;
"""
idrun(pre="", opts=""; mod=IDMOD, kw...) = abrun(mod * pre * "\nidentification(no_identification_spectrum,no_identification_minimal$opts);\n"; random=:octave, kw...)
idhess(r) = AB.mat_read(joinpath(r.dir, "m", "identification", "m_identif.mat"))["ide_hess_point"]

@testset "identification: the strength uses the filter's settings" begin
    base = idhess(idrun())
    @test vec(base["ide_strength_dMOMENTS"]) ≈ [10.081709, 22.095305, 8.000117, 25.819035, 26.364954, 19.882373] rtol = 1e-6           # Octave's
    for (pre, opts) in (("options_.presample=100;", ""), ("", ",lik_init=2"), ("", ",lik_init=4"), ("", ",kalman_algo=2"), ("options_.kalman_algo=2;", ""), ("filter_initial_state; rr(0)=1; end;", ""))
        A = idhess(idrun(pre, opts))["AHess"]
        @testset "$pre $opts" begin; @test maximum(abs, A .- base["AHess"]) > 1e-6 * maximum(abs, base["AHess"]); end
    end
    # lik_init = 5 of a model without unit roots is lik_init = 1
    five, dyn = idrun("", ",lik_init=5"), idrun("", ",lik_init=5"; replicate_dynare_bugs=true)
    @test idhess(five)["AHess"] ≈ base["AHess"] rtol = 1e-10
    @test vec(idhess(dyn)["ide_strength_dMOMENTS"]) ≈ [10.073735, 22.056678, 7.983226, 25.784034, 26.333849, 19.823922] rtol = 1e-6      # Octave's
    @test "ident-lik-init5-initial-covariance-derivative" in five.bugs
    for o in (",lik_init=3", ",diffuse_filter"); @test idhess(idrun("", o))["flag_score"] == 0; end                                     # simulated moments instead
end

@testset "identification: options left over, options without effect, stops" begin
    first_ = "identification(no_identification_spectrum,no_identification_minimal);"
    base = idhess(idrun(first_))
    for (o, text) in (("diffuse_filter", "Previously the diffuse_filter option was used"), ("fast_kalman_filter", "options_.fast_kalman_filter, left by an estimation"),
                      ("heteroskedastic_filter", "options_.heteroskedastic_filter, left by an estimation"))
        r = idrun("options_.$o=1;\n$first_")
        @testset "$o" begin; @test idhess(r)["AHess"] == base["AHess"]; @test count(occursin(text, x) for x in r.msgs) == 1; end
    end
    @test said(idrun("", ",max_dim_cova_group=2"), "max_dim_cova_group: no effect here")
    @test occursin("analytic_derivation isn't available for heteroskedastic_filter", try; idrun("", ",heteroskedastic_filter"); ""; catch e; sprint(showerror, e); end)
    @test occursin("outside parameter bounds", try; idrun("", ",prior_trunc=0.4"); ""; catch e; sprint(showerror, e); end)
    e = try; idrun("", ",prior_mc=3,prior_range=1"); ""; catch e; sprint(showerror, e); end
    @test occursin("not finite for stderr_e, stderr_u, kap, phi", e) || occursin("drop prior_range", e)
    # prior_mc without normalisation: the draws' analyses run
    r = abrun(IDMOD * "identification(prior_mc=3,normalize_jacobians=0);\n"; random=:octave)
    @test isfile(joinpath(r.dir, "m", "identification", "m_identif_1.mat"))
end

@testset "identification: one parameter" begin
    one_ = "var y z; varexo e; parameters r; r=0.6; model; y=r*y(-1)+e; z=y+0.5*r*y(-1); end;\nshocks; var e; stderr 1; end;\nvarobs y;\nestimated_params; r, 0.6; end;\nidentification;\n"
    ind(r) = length(AB.mat_read(joinpath(r.dir, "m", "identification", "m_identif.mat"))["ide_reducedform_point"]["ind_dREDUCEDFORM"])
    a, b = abrun(one_), abrun(one_; replicate_dynare_bugs=true)
    @test ind(a) > 1 && !("ident-one-parameter-first-row" in b.bugs) == (ind(b) == ind(a))
    @test ind(b) == 1 && "ident-one-parameter-first-row" in b.bugs
end

# ------------------------------------------------------------------------------------------------ moments, expectations, filters
@testset "GMM: calibrated measurement errors" begin
    text(me, x="", method="GMM") = """var y z; varexo e; parameters r; r=0.7;
    model; y=r*y(-1)+e; z=0.5*y; end;
    shocks; var e; stderr 0.2; $me end;
    varobs y z;
    matched_moments; y*y; y*z; y*y(-1); z*z; end;
    estimated_params; r, 0.7; end;
    method_of_moments(mom_method=$method,datafile='d.csv',mode_compute=0,nograph$x);
    """
    d = Dict("d.csv" => "y,z\n" * join(["$(0.3sin(1.1i)),$(0.2cos(0.7i))" for i in 1:80], "\n") * "\n")
    mm(r) = vec(r.ws.oo_.mom.model_moments)
    me = "var y; stderr 0.3; var z; stderr 0.1; var y, z = 0.01;"
    plain, r, dyn = abrun(text(""); files=d), abrun(text(me); files=d), abrun(text(me); files=d, replicate_dynare_bugs=true)
    @test mm(r) - mm(plain) ≈ [0.09, 0.01, 0, 0.01] atol = 1e-12
    @test mm(dyn) == mm(plain) && r.bugs == ["mom-gmm-calibrated-measurement-error"] && isempty(plain.bugs)
    # options that the estimator does not read
    r = abrun(text("", ",burnin=10,replic=20"); files=d)
    @test said(r, "method_of_moments(burnin, replic): no effect")
end

@testset "var_expectation_model: a parameter in the expression" begin
    text = """// --+ options: json=compute, stochastic +--
    var foo x y; varexo ex ey; parameters a b c d w beta;
    a=.7; b=.1; c=.2; d=.5; w=.25; beta=.95;
    var_model(model_name=toto,eqtags=['X','Y']);
    var_expectation_model(model_name=ve,expression=w*x+2*y,auxiliary_model_name=toto,horizon=1,discount=beta);
    model;
    [name='X'] x=a*x(-1)+b*y(-1)+ex;
    [name='Y'] y=c*x(-1)+d*y(-1)+ey;
    foo=.5*foo(-1)+var_expectation(ve);
    end;
    var_expectation.initialize('ve');
    var_expectation.update('ve');
    shocks; var ex=.01; var ey=.01; end;
    verbatim;
    oo_.zz=M_.params;
    end;
    """
    r = abrun(text)
    @test vec(r.ws.oo_.zz)[end-2:end] ≈ [0; 0.95 * ([0.25 2] * [0.7 0.1; 0.2 0.5])'] && r.bugs == ["var-expectation-parameter-index"]
    @test vec(abrun(text; replicate_dynare_bugs=true).ws.oo_.zz)[end-2:end] ≈ [0, 3.705, 1.425]         # Octave's: 5, the number of w, in place of 0.25
    # two terms with the same variable add up; Dynare keeps the one with the parameter
    twice = replace(text, "w*x+2*y" => "w*x+2*y-x")
    r = abrun(twice)
    @test vec(r.ws.oo_.zz)[end-2:end] ≈ [0; 0.95 * ([-0.75 2] * [0.7 0.1; 0.2 0.5])'] && r.bugs == ["var-expectation-parameter-index"]
    @test vec(abrun(twice; replicate_dynare_bugs=true).ws.oo_.zz)[end-2:end] ≈ [0, 3.705, 1.425]
end

@testset "dyn_ols: the constant of a restriction" begin
    dir = mktempdir()
    text(c) = """// --+ options: json=compute, stochastic +--
    var y x; varexo e u; parameters a; a=0.3;
    model; [name='E'] diff(y)=($c-a)*x(-1)+a*y(-1)+e; [name='X'] x=0.5*x(-1)+u; end;
    verbatim;
    ds=dseries([$(join(["$(0.1i + sin(1.7i)) $(cos(2.3i))" for i in 1:30], ";"))],'2000Q1',{'y','x'});
    dyn_ols(ds,{},{'E'}); oo_.zz=M_.params(1);
    end;
    """
    y, x = [0.1i + sin(1.7i) for i in 1:30], [cos(2.3i) for i in 1:30]
    est(c) = (z = y[1:29] .- x[1:29]; z \ (diff(y) .- c .* x[1:29]))
    r = abrun(text("0.123456789"))
    @test only(r.ws.oo_.zz) ≈ est(0.123456789) rtol = 1e-10
    @test r.bugs == ["ols-constant-rounded"]
    @test only(abrun(text("0.123456789"); replicate_dynare_bugs=true).ws.oo_.zz) ≈ est(0.12346) rtol = 1e-10
    @test isempty(abrun(text("0.25")).bugs)
    # two constants that agree to six digits (all that the preprocessor's tree has)
    c1, c2 = 0.123456789, 0.123456999
    r = abrun(replace(text("0.123456789"), "+a*y(-1)" => "+(0.123456999-a)*y(-1)"))
    z = -y[1:29] .- x[1:29]
    @test only(r.ws.oo_.zz) ≈ z \ (diff(y) .- c1 .* x[1:29] .- c2 .* y[1:29]) rtol = 1e-11
end

@testset "the warning about a bug that was met while warnings were silenced" begin
    AB.reset_dynare_bug_warnings!()
    AB.with_logger(() -> AB.dynare_bug("ols-constant-rounded", false), AB.NullLogger())
    @test AB.dynare_bugs_warned() == ["ols-constant-rounded"]
    @test_logs (:warn, r"ols-constant-rounded") AB.dynare_bug("ols-constant-rounded", false)
    @test_logs AB.dynare_bug("ols-constant-rounded", false)
    AB.reset_dynare_bug_warnings!()
end

@testset "nonlinear filters with one observed variable" begin
    mod = """var w a k p y; varexo e u; parameters rho del kap bet; rho=0.8; del=0.3; kap=0.4; bet=0.9;
model; a=rho*a(-1)+e; k=(1-del)*k(-1)+del*(exp(a)-1)+kap*k(-1)*a(-1)+u; p=bet*0.5*p(+1)+k*k+a; y=k; w=1.5*k+0.8*a+0.1*(p-a); end;
steady_state_model; a=0;k=0;p=0;y=0;w=0; end; steady; check;
shocks; var e; stderr 0.1; var u; stderr 0.05; corr e,u=0.3; var y; stderr 0.04;  end;
estimated_params; rho, beta_pdf, 0.8, 0.1; stderr e, inv_gamma_pdf, 0.1, 2; corr e,u, beta_pdf, 0,0.3,-1,1; end;
varobs y;
options_.debug=true;
"""
    lik(alg, rep; opts="") = abrun(mod * "estimation(datafile='nl.csv',mode_compute=0,mh_replic=0,cova_compute=0,nograph,order=2,filter_algorithm=$alg,number_of_particles=1000$opts);\n";
                                   files=Dict("nl.csv" => "y\n" * replace("-0.03161235;-0.06330646;0.01425622;-0.05962740;-0.08616469;-0.06855685;-0.04267718;-0.03323032;-0.00335237;-0.02451428;-0.02688837;0.05439803;0.08227386;0.03883759;0.13394845;-0.01228972;-0.00477105;0.03627452;0.08736307;0.07659396;0.03819260;0.06569695;0.04095017;0.06124296;-0.12240223;-0.07503143;-0.10746473;-0.02951588;0.02125573;0.06073451;0.02431627;0.04550028;0.01586855;0.02559050;0.01234321;-0.04240622;0.08469709;0.11118464;-0.03445056;0.02605713", ";" => "\n") * "\n"), replicate_dynare_bugs=rep, random=:octave, particle_rng=:octave)
    val(r) = r.ws.oo_.likelihood_at_initial_parameters
    near = val(lik("nlkf", false))
    for (alg, dynare) in (("gf", 58.59910099018113), ("gmf", 83.10469053907723), ("nlkf", 997.5863570761873))          # Octave's
        a, b = lik(alg, false), lik(alg, true)
        @testset "$alg" begin
            @test val(b) ≈ dynare rtol = 1e-9
            @test "probability2-one-variable" in b.bugs
            @test abs(val(a) - near) < 0.2 && !("probability2-one-variable" in a.bugs)
        end
    end
    # options that act at order 1 only are named
    r = abrun(replace(mod, "varobs y;" => "varobs y;\nmoment_calibration; k,k, [5, 9]; end;") * "estimation(datafile='nl.csv',mode_compute=0,mh_replic=0,cova_compute=0,nograph,order=2,filter_algorithm=nlkf);\n";
              files=Dict("nl.csv" => "y\n" * replace("-0.03161235;-0.06330646;0.01425622;-0.05962740;-0.08616469;-0.06855685;-0.04267718;-0.03323032;-0.00335237;-0.02451428;-0.02688837;0.05439803;0.08227386;0.03883759;0.13394845;-0.01228972;-0.00477105;0.03627452;0.08736307;0.07659396;0.03819260;0.06569695;0.04095017;0.06124296;-0.12240223;-0.07503143;-0.10746473;-0.02951588;0.02125573;0.06073451;0.02431627;0.04550028;0.01586855;0.02559050;0.01234321;-0.04240622;0.08469709;0.11118464;-0.03445056;0.02605713", ";" => "\n") * "\n"))
    @test said(r, "irf_calibration and moment_calibration: the restrictions are not imposed")
end

@testset "OccBin: the ensemble smoother with observation_trends" begin
    # a bound that is never reached: the smoothed values are near those of the Kalman smoother of the same model and data with a trend
    est(trend) = NKB * "varobs rn y p;\n" * (trend ? "observation_trends; y (0.002); end;\n" : "") * "estimated_params; rho, 0.6, beta_pdf, 0.6, 0.1; end;\noccbin_setup;\n" *
                 "options_.occbin.obc_filter='enkf'; options_.occbin.obc_enkf_members=2000;\nestimation(datafile='d.csv',mode_compute=0,mh_replic=0,cova_compute=0,nograph,smoother);\n"
    text(t) = replace(est(t), "bind rn < rlb; relax rn > rlb;" => "bind rn < rlb-1; relax rn > rlb-1;", "bind='elb'] r = rlb" => "bind='elb'] r = rlb-1")
    rows = [parse.(Float64, split(l, ",")) for l in split(strip(NKDATA), "\n")[2:end]]
    head, iy = first(split(NKDATA, "\n")), findfirst(==("y"), split(first(split(NKDATA, "\n")), ","))
    with = head * "\n" * join([join([j == iy ? x + 0.002t : x for (j, x) in enumerate(r)], ",") for (t, r) in enumerate(rows)], "\n") * "\n"
    a, b = abrun(text(false); files=NKF), abrun(text(true); files=Dict("d.csv" => with))
    sy(r, v) = vec(r.ws.oo_.SmoothedVariables[v])
    @test sy(b, "p") ≈ sy(a, "p") rtol = 1e-8
    @test sy(b, "y") ≈ sy(a, "y") .+ 0.002 .* (1:length(rows)) rtol = 1e-8
end

@testset "clear messages" begin
    e = try; AB._a2alpha([0.4]); ""; catch x; sprint(showerror, x); end
    @test occursin("no lagged change", e)
    text(o) = "var y; varexo e; parameters r; r=0.5; model(bytecode); y=0.5*r*y(+1)+r*y(-1)^2+e; end;\ninitval; y=0; end;\nsteady;\nshocks; var e; stderr 0.01; end;\n$(o)extended_path(periods=5);\n"
    @test occursin("options_.ep.stack_solve_algo = 0", aberror(text("")))
end

@testset "OccBin: curb_retrench releases a period inside the guess" begin
    # the path is hump-shaped: of a guess that binds in the periods 1 to 8 the first ones have to go, while the last ones are right. The multiplier of a slack period is zero; with a
    # small tolerance in the condition its rounding decides nothing. Octave: no solution within simul_maxit
    text = """var x w z mu; varexo e;
model;
x=1.5*x(-1)-0.56*w(-1)+e; w=x(-1);
[name='cap', relax='c'] z=x; [name='cap', bind='c'] z=1;
mu=x-z;
end;
occbin_constraints; name 'c'; bind x > 1; relax mu < -1e-9; end;
steady_state_model; x=0; w=0; z=0; mu=0; end;
steady;
shocks; var e; stderr 1; end;
shocks(surprise); var e; periods 1; values 0.7; end;
occbin_setup(simul_curb_retrench);
options_.occbin.simul.init_binding_indicator=[true(8,1);false(193,1)];
occbin_solver(simul_periods=20);
    """
    two = replace(text, "var x w z mu;" => "var x w z mu q nu;", "mu=x-z;" => "mu=x-z;\n[name='two', relax='d'] q=x; [name='two', bind='d'] q=1.05;\nnu=x-q;",
                  "relax mu < -1e-9;" => "relax mu < -1e-9; name 'd'; bind x > 1.05; relax nu < -1e-9;", "z=0; mu=0;" => "z=0; mu=0; q=0; nu=0;", "[true(8,1);false(193,1)]" => "[true(8,2);false(193,2)]")
    for (t, caps) in ((text, (3 => 1.0,)), (two, (3 => 1.0, 5 => 1.05)))
        r = abrun(t)
        y = r.ws.oo_.occbin.simul.piecewise
        @test maximum(y[:, 1]) > 1.05 && y[1, 1] < 1
        for (j, cap) in caps; @test maximum(abs, y[:, j] .- min.(y[:, 1], cap)) < 1e-10; end
        @test r.bugs == ["occbin-curb-retrench-rounding"]
        @test !isempty(aberror(t; replicate_dynare_bugs=true))
    end
end
