# Rulings of 25 December 2026 (group E and the identification entries of order 1): nanmean of a row vector, get_irf without a list, the number of shocks of the
# inversion filter (no Dynare bug: an error in both settings), the rank of the spectrum criterion, identification(prior_mc) with one observed variable or one row.
using Test; include("common.jl")
using Random, Statistics
const R5 = JDyn.JDynCore

function run5(txt; replicate=false, files=(), kw...)
    d = mktempdir(); write(joinpath(d, "m.mod"), txt)
    foreach(((f, s),) -> write(joinpath(d, f), s), files)
    ws = with_logger(NullLogger()) do
        redirect_stdout(devnull) do; JDyn.dynare(joinpath(d, "m.mod"); replicate_dynare_bugs=replicate, plots=false, kw...); end
    end
    ws, R5.dynare_bugs_warned(), d
end
const TWO = "var a b; varexo e eta; model(linear); a = 0.5*a(-1) + e; b = 0.8*b(-1) + eta + 0.3*e; end; shocks; var e; stderr 1; var eta; stderr 2; end;\n"

@testset "nanmean of a row vector" begin
    for rep in (false, true)
        ws, said, _ = run5(TWO * "oo_.x = nanmean([1 NaN 3]); oo_.y = nanmean([1 NaN 3; 3 4 5]); oo_.z = nanmean([1; NaN; 3]); oo_.d = demean([1 2 3]);"; replicate=rep)
        @test "nanmean-row-vector" in said
        @test isequal(vec(R5.farr(ws.oo_.x)), rep ? [1, NaN, 3] : [2.0])
        @test vec(R5.farr(ws.oo_.d)) == (rep ? zeros(3) : [-1.0, 0, 1])
        @test vec(R5.farr(ws.oo_.y)) == [2, 4, 4] && vec(R5.farr(ws.oo_.z)) == [2]
        @test !("nanmean-row-vector" in run5(TWO * "oo_.y = nanmean([1 2; 3 4]); oo_.w = nanmean(5); oo_.r = nanmean([1 3], 1);"; replicate=rep)[2])
    end
end

@testset "get_irf without a list" begin
    txt = TWO * "stoch_simul(order=1,irf=5,nograph,noprint);\n"
    ws, said, _ = run5(txt * "oo_.x = get_irf('eta'); oo_.y = get_irf('e');")
    @test "get-irf-without-list" in said
    x = R5.farr(ws.oo_.x)
    @test size(R5.farr(ws.oo_.y)) == (6, 2) && x[2:end, end] ≈ 2 .* 0.8 .^ (0:4)
    @test try; ws2, = run5(txt * "oo_.x = get_irf('eta');"; replicate=true); !isempty(ws2.model.matlab_skipped) || !haskey(ws2.oo_, "x"); catch; true; end
    @test !("get-irf-without-list" in run5(txt * "oo_.y = get_irf('e');"; replicate=true)[2])         # the first shock: no difference
end

@testset "inversion filter: shocks and observed variables" begin
    ivf = """var y r rnot; varexo e_y e_r e_z; parameters a; a=0.5;
        model; rnot = 0.5*y + e_r;
        [name='taylor', relax='ELB'] r = rnot;
        [name='taylor', bind='ELB'] r = -0.02;
        y = a*y(-1) - 0.2*r + e_y + e_z; end;
        occbin_constraints; name 'ELB'; bind rnot<-0.02; relax rnot>-0.02; end;
        shocks; var e_y; stderr .01; var e_r; stderr SR; var e_z; stderr SZ; end;
        steady; varobs y r; occbin_setup(smoother_inversion_filter, likelihood_inversion_filter);
        MAPPING
        """
    rng = Xoshiro(1); csv = "y,r\n" * join([join(0.004 .* randn(rng, 2), ",") for _ in 1:20], "\n") * "\n"
    mp(s) = "options_.occbin.likelihood.IVF_shock_observable_mapping = $s;"
    fill_(sr, sz, m) = replace(ivf, "SR" => sr, "SZ" => sz, "MAPPING" => m)
    message(txt; rep) = try; run5(txt; replicate=rep, files=("d.csv" => csv,)); ""; catch e; sprint(showerror, e); end
    for cmd in ("calib_smoother(datafile=d) y r;\n", "estimated_params; a, 0.5, 0, 0.99; end;\nestimation(datafile=d, mode_compute=0, mh_replic=0, smoother, nograph);\n"), rep in (false, true)
        for (m, what) in ((mp("[1;2]"), "leaves out e_z"), ("", "1 of these shocks is in excess"))
            msg = message(fill_(".01", ".01", m) * cmd; rep=rep)
            for s in ("3 shocks with a variance (e_y, e_r, e_z)", "2 observed variables (y, r)", what, "Observe another variable, or set the variance of the extra shock to zero")
                @test occursin(s, msg)
            end
        end
        @test occursin("1 shock with a variance", message(fill_("0", "0", "") * cmd; rep=rep))
        @test occursin("zero variance shock", message(fill_(".01", "0", mp("[1;3]")) * cmd; rep=rep))
        @test occursin("name each of these shocks once", message(fill_(".01", "0", mp("[1;1]")) * cmd; rep=rep))
        for m in (mp("[1;2]"), "")
            ws, = run5(fill_(".01", "0", m) * cmd; replicate=rep, files=("d.csv" => csv,))
            @test any(!=(0), R5.farr(ws.oo_.SmoothedShocks.e_y))
        end
    end
end

const ID1 = """var y; varexo e; parameters a b; a=.8; b=.3;
model; y=a*y(-1)+b*e; end;
shocks; var e; stderr .5; end;
estimated_params; a,beta_pdf,.7,.1; stderr e,normal_pdf,.5,.1; end;
varobs y;
identification(advanced=1PMC,nodisplay,nograph);
"""
const ID2 = """var y r; varexo ea er; parameters a b c; a=.8; b=.5; c=.3;
model; y=a*y(-1)-b*r+ea; r=c*r(-1)+er; end;
shocks; var ea; stderr .5; var er; stderr .2; end;
estimated_params; a,beta_pdf,.7,.1; b,normal_pdf,.5,.2; c,beta_pdf,.4,.1; end;
varobs y;
identification(advanced=1,prior_mc=30,nodisplay,nographEXTRA);
"""
idfile(d, f) = matread(joinpath(d, "m", "identification", f))
@testset "identification: one endogenous variable, one observed variable" begin
    run5(replace(ID1, "PMC" => ""))                                            # Dynare stops
    run5(replace(ID1, "PMC" => ",prior_mc=20"))
    @test_throws "MOMENTS(4): out of bound 3" run5(replace(ID2, "EXTRA" => ""); replicate=true, random=:octave)
    ws, said, d = run5(replace(ID2, "EXTRA" => ""); random=:octave)
    @test "ident-prior-mc-one-observable" in said
    _, _, d2 = run5(replace(ID2, "EXTRA" => ",ar=2"); random=:octave)
    x, y = idfile(d, "m_identif_1.mat")["STO_si_dMOMENTS"], idfile(d2, "m_identif_1.mat")["STO_si_dMOMENTS"]
    @test size(x) == size(y)
    @test x ≈ y rtol = 1e-10
end

@testset "identification: rank of the spectrum criterion" begin
    RI5 = joinpath(@__DIR__, "ref_identification")
    function identified(case; replicate, exact)
        d = mktempdir(); before = JDyn.octave_exact()
        for f in readdir(RI5); (endswith(f, ".inc") || endswith(f, "_QT.mat") || f == case * ".mod") && cp(joinpath(RI5, f), joinpath(d, f)); end
        JDyn.set_octave_exact!(exact)
        try
            with_logger(NullLogger()) do; redirect_stdout(devnull) do; JDyn.dynare(joinpath(d, case * ".mod"); random=:octave, replicate_dynare_bugs=replicate); end; end
        finally
            JDyn.set_octave_exact!(before)
        end
        matread(joinpath(d, case, "identification", case * "_identif.mat")), R5.dynare_bugs_warned()
    end
    spectrum(case; kw...) = (r = identified(case; kw...); (r[1]["ide_spectrum_point"], "ident-spectrum-rank-rounding" in r[2]))
    for case in ("fl1", "forward_looking_varobs_x")                        # one white-noise observable: rank 1
        s, said = spectrum(case; replicate=true, exact=true)
        @test s["rank"] == 3 && said
        s, said = spectrum(case; replicate=false, exact=true)
        @test s["rank"] == 1 && said
        @test spectrum(case; replicate=false, exact=false)[1]["rank"] == 1
    end
    # one row of derivatives of the moments: Dynare's number is the norm over the parameters, the corrected one each parameter's own
    r, said = identified("forward_looking_varobs_x"; replicate=true, exact=true)
    q, said2 = identified("forward_looking_varobs_x"; replicate=false, exact=true)
    @test "ident-prior-mc-one-row-norm" in said && "ident-prior-mc-one-row-norm" in said2
    a, b = r["IDE_MOMENTS"]["si_dMOMENTSnorm"], q["IDE_MOMENTS"]["si_dMOMENTSnorm"]
    sd = vec(std(r["pdraws"]; dims=1))
    @test sqrt.(sum(abs2, b ./ sd'; dims=2)) ≈ a[:, 1] ./ sd[1] rtol = 1e-10
end
