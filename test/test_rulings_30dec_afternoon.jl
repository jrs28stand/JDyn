# Jacob's rulings of 30 December 2026, afternoon: aoa-decomposition-first-year-dropped, decomposition-spreadsheet-names, occbin-lik-init-4-predicted-twice; the states that a
# filter_initial_state block does not name; oo_.occbin.linear_smoother with smoother_redux. Dynare's numbers: Octave 8.4 (ref_rulings30d/linear.mat: oo_.occbin.linear_smoother of
# the models of make_refs_occbin.py). pydyn's: main 897a90b on ref_rulings30d/named (nl.mod, obc.mod, y.csv).
using Test, Logging, LinearAlgebra, Statistics, Random, DelimitedFiles
isdefined(@__MODULE__, :REF) || include("common.jl")
const AF = JDyn.JDynCore
const RAF = joinpath(@__DIR__, "ref_rulings30d")
quieta(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
"`f()` and the ids of the bugs it warns about."
function idsa(f)
    AF.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, [String(r.kwargs[:dynare_bug]) for r in l.logs if r.group == :dynare_bug]
end
folder(files...) = (d = mktempdir(); foreach(f -> cp(joinpath(RAF, f), joinpath(d, basename(f))), files); d)

# ====================================================================== annual figures and the names of the spreadsheets
const AOAH = """
    var x y; varexo e u; varobs y; parameters rho; rho=0.9;
    model; x=rho*x(-1)+e; y=x+u; end;
    steady_state_model; x=0; y=0; end;
    shocks; var e; stderr 1; var u; stderr 0.5; end;
    """
const YEAR1, NAMES = "aoa-decomposition-first-year-dropped", "decomposition-spreadsheet-names"
function aoa(data, date, commands; rep=false)
    d = folder("named/$data")
    write(joinpath(d, "m.mod"), AOAH * "options_.initial_date=dates('$date');\ncalib_smoother(datafile='$data') x y;\nshock_decomposition(parameter_set=calibration,datafile='$data',nograph) y;\n" * commands)
    ws, ids = idsa(() -> JDyn.dynare(joinpath(d, "m.mod"); replicate_dynare_bugs=rep))
    (ws=ws, ids=ids, files=unique(basename.(get(ws.state, :spreadsheets, String[]))), path=get(ws.state, :spreadsheets, String[]))
end
"Years and the last column with numbers of the sheet's table (the smoothed series), by its heading."
function years(path)
    b = AF._xlsx_book(path); c = AF._xlsx_cells(b, AF._xlsx_sheet(b.names, first(b.names)))
    j = only(x[2] for x in c if x[1] == 1 && x[3] == "Smoot Var")
    rows = sort([x[1] for x in c if x[2] == 1 && x[3] isa Real])
    at(i, j) = only(x[3] for x in c if x[1] == i && x[2] == j)
    [at(i, 1) for i in rows], [at(i, j) for i in rows]
end
@testset "type=aoa: the first full year, $date" for (data, date, first_, octave) in (("d1.csv", "1990Q1", 1990, [0.47198, 0.7905, 0.58868, 0.24031, 0.7612]),
                                                                                       ("d3.csv", "1990Q3", 1991, [0.66201, 0.57101, 0.51278, 0.21504]))
    r, d = (aoa(data, date, "plot_shock_decomposition(write_xls, type=aoa) y;\n"; rep=rep) for rep in (false, true))
    @test r.ids == [YEAR1, NAMES] == d.ids
    (y, v), (yd, vd) = years(only(r.path)), years(only(d.path))
    @test yd == first_ .+ (1:length(octave))
    # Octave: the call of graph_decomp.m, which printed the smoothed x (the first variable)
    vx = years(only(aoa(data, date, "plot_shock_decomposition(write_xls, type=aoa) x;\n"; rep=true).path))[2]
    @test maximum(abs, vx - octave) < 5.01e-6                                      # (printed with five decimals)
    @test y == vcat(first_, yd) && v[2:end] == vd
    quarter4 = (first_ == 1990 ? 4 : 6)
    @test v[1] ≈ vec(r.ws.oo_.SmoothedVariables.y)[quarter4]
    s = aoa(data, date, "plot_shock_decomposition(write_xls, type=aoa, plot_init_date=1992Q1) y;\n")          # what the user asks for
    @test years(only(s.path))[1][1] == 1992 && !(YEAR1 in s.ids)
    # annualised from the quarters: levels have a first year, growth rates have not
    q2a(p) = "options_.plot_shock_decomp.q2a.qname='y';\noptions_.plot_shock_decomp.q2a.name='yy';\noptions_.plot_shock_decomp.q2a.gname='gy';\noptions_.plot_shock_decomp.q2a.type=1;\n" *
             "options_.plot_shock_decomp.q2a.islog=0;\noptions_.plot_shock_decomp.q2a.aux=0;\noptions_.plot_shock_decomp.q2a.GYTREND0=0;\noptions_.plot_shock_decomp.q2a.cumfix=1;\n" *
             "options_.plot_shock_decomp.q2a.plot=$p;\nplot_shock_decomposition(write_xls, type=aoa) y;\n"
    l, g, b = (aoa(data, date, q2a(p)) for p in (2, 1, 0))
    yl, vl = years(only(l.path))
    @test yl[1] == first_ && YEAR1 in l.ids && all(isfinite, vl)
    sm = vec(r.ws.oo_.SmoothedVariables.y)
    @test vl[1] ≈ sum(sm[quarter4-3:quarter4])
    for x in (g, b); @test years(only(x.path))[1][1] == first_ + 1 && !(YEAR1 in x.ids); end
    @test years(only(aoa(data, date, q2a(2); rep=true).path))[1][1] == first_ + 1
end
@testset "write_xls: a file for each type" begin
    text = join("plot_shock_decomposition(write_xls$(t)) y;\n" for t in ("", ", type=qoq", ", type=yoy", ", type=aoa", ", type=aoa, fig_name='my run'"))
    r, d = (aoa("d1.csv", "1990Q1", text; rep=rep) for rep in (false, true))
    @test r.files == ["m_shock_decomposition$(t).xlsx" for t in ("", "_qoq", "_yoy", "_aoa", "_aoa_my_run")]
    @test d.files == ["m_shock_decomposition.xlsx", "m_shock_decomposition_my_run.xlsx"]
    @test NAMES in r.ids && NAMES in d.ids
    @test isempty(aoa("d1.csv", "1990Q1", "plot_shock_decomposition(write_xls) y;\n").ids)
end

# ====================================================================== lik_init = 4 with OccBin
const TWICE4 = "occbin-lik-init-4-predicted-twice"
const YAF = (t = read(joinpath(RAF, "dfull.m"), String); col(v) = [parse(Float64, x) for x in split(match(Regex(v * "=\\[(.*?)\\]", "s"), t)[1], ';')]; hcat(col("y1"), col("y2")))
function model4(bound; fis="", het="")
    b = bound !== nothing
    build("""
    var x q z y1 s y2$(b ? " r" : ""); varexo e u; varobs y1 y2; parameters a; a=0.5;
    model; q=e; x=0.9*x(-1)+u+a*q(-1)$(b ? "-0.2*(1.5*x-r)" : ""); z=q(-1)+0.2*x(-1); y1=x+q; s=x-q+0.3*u; y2=x-0.4*q;
    $(b ? "[name='r',relax='LB'] r=1.5*x;\n[name='r',bind='LB'] r=$bound;" : "")
    end;
    $(b ? "occbin_constraints; name 'LB'; bind 1.5*x<$bound; relax 1.5*x>$bound; end;" : "")
    steady_state_model; x=0; q=0; z=0; y1=0; s=0; y2=0;$(b ? " r=0;" : "") end;
    shocks; var e; stderr 0.8; var u; stderr 1; var y1; stderr 0.5; var y2; stderr 0.4; end;
    estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
    """ * het * fis * (b ? "occbin_setup(likelihood_periodic_solution);\n" : ""))
end
est4(m; data=YAF, occbin=Dict{String,Any}(), kw...) = quieta(() -> JDyn.Estimation(m; data=data, order=1, mode_compute=0, mh_replic=0, riccati_tol=1e-14, (isempty(occbin) ? (;) : (occbin=occbin,))..., kw...))
@testset "lik_init = 4 with OccBin: the Kalman filter where nothing binds: $name" for (name, kw, m) in (
        ("plain", (;), (;)), ("missing data", (data=(Y = copy(YAF); Y[1, 2] = Y[4, 1] = NaN; Y[7, :] .= NaN; Y),), (;)), ("initial state", (;), (fis="filter_initial_state; q(0)=3; x(0)=-1; end;\n",)),
        ("changed variances", (heteroskedastic_filter=true,), (het="heteroskedastic_shocks; var e; periods 1, 6:7; scales 6, 0.3; var u; periods 1, 9; values 2.5, 0.1; end;\n",)))
    k = est4(model4(nothing; m...); lik_init=4, kw...)
    L = quieta(() -> JDyn.log_likelihood(k, k.x0))
    for occ in (Dict{String,Any}(), Dict{String,Any}("likelihood.use_updated_regime" => false), Dict{String,Any}("likelihood.first_period_occbin_update" => 4))
        e = est4(model4(-1000; m...); lik_init=4, occbin=occ, kw...)
        a, ids = idsa(() -> JDyn.log_likelihood(e, e.x0))
        @test a ≈ L rtol = 1e-9
        @test (TWICE4 in ids) == !haskey(occ, "likelihood.first_period_occbin_update")
        # the bound of the early rejection
        r(base) = quieta(() -> JDyn.occbin_filter(e, e.x0; base_value=base))
        @test r(a - 1).rejected_at == 0 && r(a + 1000).rejected_at > 0
    end
    mr = model4(-1000; m...); mr.matlab_options["replicate_dynare_bugs"] = true
    d = est4(mr; lik_init=4, kw...)
    b, ids = idsa(() -> JDyn.log_likelihood(d, d.x0))
    @test abs(b - L) > 1e-3 && TWICE4 in ids
end
@testset "... a bound that binds in the first period: the likelihood after 300 periods at the steady state" begin
    # the filter's covariance matrix has settled there, and the state is estimated at the steady state: what lik_init = 4 assumes
    Y = -0.5 .* YAF
    m = model4(-1.2)
    e = est4(m; data=Y, lik_init=4)
    r = quieta(() -> JDyn.occbin_filter(e, e.x0))
    @test r.regimes[1] != AF.base_regime(1)
    long = est4(m; data=vcat(zeros(300, 2), Y), presample=300)
    rl = quieta(() -> JDyn.occbin_filter(long, long.x0))
    @test all(==(AF.base_regime(1)), rl.regimes[1:290])
    @test r.LIK ≈ rl.LIK rtol = 1e-8
    @test r.lik ≈ rl.lik[301:end] rtol = 1e-7
    mr = model4(-1.2); mr.matlab_options["replicate_dynare_bugs"] = true
    d = est4(mr; data=Y, lik_init=4)
    @test abs(quieta(() -> JDyn.occbin_filter(d, d.x0)).LIK - rl.LIK) > 1e-3
end

@testset "... the smoother: the ordinary one where nothing binds" begin
    het = "heteroskedastic_shocks; var e; periods 1, 6:7; scales 6, 0.3; var u; periods 1, 9; values 2.5, 0.1; end;\n"
    gaps = (Y = copy(YAF); Y[1, 2] = Y[4, 1] = NaN; Y[7, :] .= NaN; Y)
    smooth4(e, m) = JDyn.smooth(m, e.data; estimation=e, theta=e.x0)
    for (Y, kw, md) in ((YAF, (;), (;)), (gaps, (;), (;)), (YAF, (heteroskedastic_filter=true,), (het=het,)))
        k0 = model4(nothing; md...); k = est4(k0; data=Y, lik_init=4, kw...)
        a = quieta(() -> smooth4(k, k0))
        nv = size(a.smoothed, 2)
        for occ in (Dict{String,Any}(), Dict{String,Any}("smoother.first_period_occbin_update" => 4))
            m = model4(-1000; md...); e = est4(m; data=Y, lik_init=4, occbin=occ, kw...)
            b, ids = idsa(() -> smooth4(e, m))
            @test maximum(abs, a.shocks .- b.shocks) < 1e-8
            @test maximum(abs, a.smoothed .- b.smoothed[:, 1:nv]) < 1e-8
            @test TWICE4 in ids
        end
        mr = model4(-1000; md...); mr.matlab_options["replicate_dynare_bugs"] = true; d = est4(mr; data=Y, lik_init=4, kw...)
        @test maximum(abs, a.shocks .- quieta(() -> smooth4(d, mr)).shocks) > 1e-3
    end
    # a bound that binds in the first period: the smoothed values after 300 periods at the steady state
    Y = -0.5 .* YAF
    m = model4(-1.2)
    e = est4(m; data=Y, lik_init=4); long = est4(m; data=vcat(zeros(300, 2), Y))
    a, b = quieta(() -> smooth4(e, m)), quieta(() -> smooth4(long, m))
    @test maximum(abs, a.smoothed .- b.smoothed[301:end, :]) < 1e-6
    @test maximum(abs, a.shocks .- b.shocks[301:end, :]) < 1e-6
end

# ====================================================================== states that the block does not name
namedir() = folder("named/nl.mod", "named/obc.mod")
const YN = readdlm(joinpath(RAF, "named", "y.csv"), ',')
loadn(f; edits=()) = (d = namedir(); p = joinpath(d, f); isempty(edits) || write(p, replace(read(p, String), edits...)); quieta(() -> JDyn.load(p)))
estn(m; order=1, kw...) = quieta(() -> JDyn.Estimation(m; data=YN, order=order, mode_compute=0, mh_replic=0, kw...))
const BLOCKA = "initial-state-block-ignored"
const NOBLOCK = ("filter_initial_state; q(0)=1.5; x(0)=-0.8; end;" => "",)
@testset "states that filter_initial_state does not name keep their mean" begin
    m, m0 = loadn("nl.mod"), loadn("nl.mod"; edits=NOBLOCK)
    rf(m) = (local e = estn(m; order=2, filter_algorithm="sis"); (e, quieta(() -> JDyn.nonlinear_filter_likelihood(e, e.x0))[3]))
    (e, a), (_, b) = rf(m), rf(m0)
    names = e.model.endo_names[e.options["nl"].order_var[e.options["nl"].k2[a.mf0]]]
    k = findfirst(==("w"), names)
    @test [v == "q" ? 1.5 : v == "x" ? -0.8 : b.StateVectorMean[k] for v in names] == a.StateVectorMean && abs(b.StateVectorMean[k]) > 0.01
    X, P = AF.initial_particles(a, AF.semidefinite_root(a.StateVectorVariance), 50, AF.make_stream(:julia, 0), true, false)
    @test X .- P ≈ repeat(ifelse.(names .== "w", b.StateVectorMean, 0.0), 1, 50)             # the second-order part: the constant of w alone
    # a block that states the value that holds anyway changes nothing and says nothing
    c = b.StateVectorMean[k]
    n, n0 = (estn(loadn("nl.mod"; edits=(NOBLOCK[1][1] => t,)); order=2, filter_algorithm="gf") for t in ("filter_initial_state; w(0)=$(repr(c)); end;", ""))
    v, ids = idsa(() -> JDyn.log_likelihood(n, n.x0))
    @test !(BLOCKA in ids) && v == quieta(() -> JDyn.log_likelihood(n0, n0.x0))
    # the filters with a bound: the start's mean, with a stated value for x and q
    d = AF.FilterDraws(200_000, :random, false, 1)
    tr(edits) = (local e = estn(loadn("obc.mod"; edits=edits); obc_filter="enkf", obc_method="news", obc_order=2); quieta(() -> AF._sim_problem(e, e.x0))[1])
    t, t0 = tr(()), tr(NOBLOCK)
    nv = t.h.n; tot = 3nv+1:4nv; ie = t.h.ob.model.ie
    A, B = AF.sf_initial(t, d), AF.sf_initial(t0, d)
    @test vec(mean(A[tot, :]; dims=2))[[ie["x"], ie["q"]]] ≈ [-0.8, 1.5] atol = 0.01
    @test A[tot[ie["w"]], :] == B[tot[ie["w"]], :] && abs(mean(B[tot[ie["w"]], :])) > 0.02
end
@testset "pydyn's likelihoods with the block" begin
    # deterministic filters: the same numbers; the others have random numbers of their own
    m = loadn("nl.mod")
    for (f, kw, theirs, tol) in (("gf", (;), -56.601064848170665, 1e-8), ("nlkf", (;), -56.509266555784954, 1e-8), ("cpf", (number_of_particles=60_000,), -56.496689176241304, 0.06),
                                 ("sis", (number_of_particles=40_000,), -56.58120853491587, 0.1))
        e = estn(m; order=2, filter_algorithm=f, kw...)
        @test quieta(() -> JDyn.log_likelihood(e, e.x0)) ≈ theirs atol = tol
    end
    # the online sampler on Octave's random numbers: draw for draw
    for (order, μ, σ, first_) in ((1, 0.5575194078536405, 0.00960879538605605, 0.5384213044198449), (2, 0.5524769722449391, 0.04644779863409369, 0.5089544693847672))
        e = estn(m; order=order, posterior_sampling_method="online")
        p = vec(quieta(() -> JDyn.sample_smc(e; rng=:octave, sampler_options="'particles',60")).particles)
        @test mean(p) ≈ μ rtol = 1e-8
        @test std(p; corrected=false) ≈ σ rtol = 1e-7
        @test p[1] ≈ first_ rtol = 1e-8
    end
    ob = loadn("obc.mod")
    for (f, order, kw, theirs) in (("enkf", 1, (obc_enkf_members=20_000,), -56.87588525578729), ("particle", 1, (obc_pf_particles=5000,), -56.808785913646794),
                                   ("enkf", 2, (obc_enkf_members=20_000,), -56.56104066575514), ("particle", 2, (obc_pf_particles=5000,), -56.34895295338768))
        e = estn(ob; obc_filter=f, obc_method="news", obc_order=order, kw...)
        @test quieta(() -> JDyn.log_likelihood(e, e.x0)) ≈ theirs atol = (f == "enkf" ? 0.02 : 0.06)
    end
end

# ====================================================================== oo_.occbin.linear_smoother with smoother_redux
const LINM = matread(joinpath(RAF, "linear.mat"))
@testset "oo_.occbin.linear_smoother: $c" for c in ("plain", "miss", "het", "hetmiss", "unit", "unitmiss", "unithet", "fis", "bind")
    function run_(tag; rep)
        d = folder("dfull.m", "dmiss.m")
        write(joinpath(d, "m.mod"), LINM[tag]["mod"])
        idsa(() -> JDyn.dynare(joinpath(d, "m.mod"); replicate_dynare_bugs=rep).oo_.occbin.linear_smoother)[1]
    end
    gap(L, o, f) = maximum(abs, vec(Float64.(L[f])) - vec(Float64.(o[f])))
    fields = ("ahat", "alphahat", "etahat", "alphahat0")
    n, N = LINM["n"*c], LINM["r"*c]
    full = run_("n" * c; rep=true)
    @test maximum(f -> gap(full, n, f), fields) < 1e-7
    if c == "unithet"
        @test_throws "smoother_redux with heteroskedastic_filter and a diffuse phase" run_("r" * c; rep=true)
    else
        red = run_("r" * c; rep=true)
        @test maximum(f -> gap(red, N, f), fields) < 1e-7                                    # the reduced smoother's values, with Dynare's bugs
    end
    # default: those of the smoother over all variables, but for what JDyn has as Dynare: zeros in the diffuse periods, period 0 of the variables that are not states
    def = run_("r" * c; rep=false)
    diffuse = startswith(c, "unit") ? 2 : 0
    @test maximum(abs, def.ahat[:, diffuse+1:end] - run_("n" * c; rep=false).ahat[:, diffuse+1:end]) < 1e-8
    @test maximum(abs, def.alphahat - run_("n" * c; rep=false).alphahat) < 1e-8
end
