# plot_shock_decomposition under dynare(): type, realtime, vintage, the plot dates, the annual squeeze (options_.plot_shock_decomp.q2a), shock groups and init2shocks
# with them, the spreadsheets, figures after squeeze_shock_decomposition and with_epilogue, against Dynare 7.2 under Octave 8.4. ref_optrest/shockdec: r0 to r3.mod
# and the *pr.m scripts that Octave ran after them (from pydyn's tests/data/q2a; octave.mat holds what plot_shock_decomposition(..., get_decomp_only) returned; a
# configuration that is not there is one at which Dynare stops), gr.mod with groups.mat (made for JDyn), squeeze and epilogue (pydyn's).
using Test, Logging
import JDyn, MAT
const J = JDyn.JDynCore
const SDREF = joinpath(@__DIR__, "ref_optrest", "shockdec")

function sd_run(text; files=(), exact=true, kw...)
    d = mktempdir()
    foreach(f -> cp(f, joinpath(d, basename(f))), files)
    write(joinpath(d, "m.mod"), text)
    exact && JDyn.set_octave_exact!(true)
    try
        with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "m.mod"); display=false, (exact ? (random=:octave, replicate_dynare_bugs=true) : (;))..., kw...), devnull), NullLogger())
    finally
        exact && JDyn.set_octave_exact!(false)
    end
end
sd_error(text; kw...) = try sd_run(text; kw...); "" catch e; e isa InterruptException && rethrow(); sprint(showerror, e) end
sdstruct(; kw...) = J.MStruct(Pair{String,Any}[String(k) => v for (k, v) in kw])
data3(x) = ndims(x) == 2 ? reshape(Float64.(x), size(x)..., 1) : Float64.(x)
same(a, b, tol) = size(a) == size(b) && all(isequal(x, y) || abs(x - y) <= tol for (x, y) in zip(a, b))

@testset "plot_shock_decomposition: time options" begin
    qdata = (joinpath(SDREF, "q.mat"),)
    aux(t, l, g) = sdstruct(y="p", type=t, islog=Float64(l), GYTREND0=g)
    # the list Q of the probe scripts
    Q = [sdstruct(name="y"), sdstruct(name="y", type=2.0, plot=0.0), sdstruct(name="y", type=3.0, plot=2.0), sdstruct(name="y", type=4.0), sdstruct(name="y", type=5.0, plot=0.0, aux=aux(1.0, 0, 0.002)),
         sdstruct(name="y", type=6.0, plot=0.0, aux=aux(1.0, 1, 0.0)), sdstruct(name="y", type=7.0, plot=0.0, aux=aux(2.0, 0, 0.001)), sdstruct(name="y", type=8.0, plot=0.0, aux=aux([1.0 2.0], 0, 0.001)),
         sdstruct(name="y", islog=1.0, GYTREND0=0.005, cumfix=0.0, plot=0.0), sdstruct(name="y", islog=2.0, plot=0.0), sdstruct(gname="zz", tex_gname="z", name="y", plot=0.0)]
    ref = MAT.matread(joinpath(SDREF, "octave.mat"))
    @testset "annual squeeze: $case" for case in ("r0", "r1", "r2", "r3")
        ws = sd_run(replace(read(joinpath(SDREF, "$case.mod"), String), "$(case)pr;\n" => ""); files=qdata)
        n = 0
        for probe in split(read(joinpath(SDREF, "$(case)pr.m"), String), "o=options_;")[2:end]
            tag = match(r"P\.(\w+)=z", probe).captures[1]
            o = Dict(String(x.captures[1]) => parse(Float64, x.captures[2]) for x in eachmatch(r"o\.plot_shock_decomp\.(realtime|vintage|flip|diff)=(\d+)", probe))
            k = parse(Int, match(r"if (\d+)>0", probe).captures[1])
            for key in ("realtime", "vintage", "flip", "diff"); J._setpath!(ws.options_, "plot_shock_decomp.$key", get(o, key, 0.0)); end
            J._setpath!(ws.options_, "plot_shock_decomp.type", "aoa")
            q = k == 0 ? 0.0 : (s = J.clone(Q[k]); s["qname"] = "y"; s)
            J._setpath!(ws.options_, "plot_shock_decomp.q2a", q)
            got = try
                JDyn.set_octave_exact!(true)
                J.shock_decomposition_plot_data(ws, ["y"]; crop=false)
            catch e
                e isa JDyn.ModelError || rethrow()
                @test !haskey(ref, "$(case)__$tag")
                continue
            finally
                JDyn.set_octave_exact!(false)
            end
            if !haskey(ref, "$(case)__$tag")                       # q2a type 4 of a series that changes sign: complex numbers in Dynare, of which the figures show the real parts
                @test k == 4
                case == "r0" && @test same(got.z, data3(MAT.matread(joinpath(SDREF, "type4.mat"))["c4"]), 1e-12)
                continue
            end
            z = data3(ref["$(case)__$tag"])
            @test same(got.z, z, 0.0)
            @test same(got.ss, vec(J.farr(ref["$(case)__$(tag)_ss"])), 1e-12)
            n += 1
        end
        @test n >= 8
    end
    @testset "shock groups and init2shocks" begin
        text = first(split(read(joinpath(SDREF, "gr.mod"), String), "oo_ = initial_cond"))
        rest = last(split(read(joinpath(SDREF, "gr.mod"), String), "estim_params_);\n"))
        ws = sd_run(text * replace(rest, "probe;" => ""); files=qdata)
        P = MAT.matread(joinpath(SDREF, "groups.mat"))["P"]
        g, i = "grp", "ini"
        s = sdstruct(name="y", qname="y", plot=0.0, aux=0.0)
        for (tag, o) in ("g0q" => (type="qoq", use_shock_groups=g), "g0y" => (type="yoy", use_shock_groups=g), "g0a" => (type="aoa", use_shock_groups=g), "g0s" => (type="aoa", use_shock_groups=g, q2a=s),
                         "i0q" => (type="qoq", init2shocks=i), "i0s" => (type="aoa", init2shocks=i, q2a=s), "i0g" => (type="yoy", init2shocks=i, use_shock_groups=g),
                         "g1s" => (type="aoa", realtime=1.0, use_shock_groups=g, q2a=s), "g2s" => (type="aoa", realtime=2.0, vintage=28.0, use_shock_groups=g, q2a=s),
                         "g3y" => (type="yoy", realtime=3.0, vintage=28.0, use_shock_groups=g), "d0y" => (type="yoy", diff=true, flip=true))
            for k in (:realtime, :vintage, :flip, :diff); J._setpath!(ws.options_, "plot_shock_decomp.$k", 0.0); end
            for k in (:use_shock_groups, :init2shocks); J._setpath!(ws.options_, "plot_shock_decomp.$k", ""); end
            J._setpath!(ws.options_, "plot_shock_decomp.q2a", 0.0)
            for (k, v) in pairs(o); J._setpath!(ws.options_, "plot_shock_decomp.$k", v); end
            got = (JDyn.set_octave_exact!(true); try; J.shock_decomposition_plot_data(ws, ["y"]; crop=false); finally; JDyn.set_octave_exact!(false); end)
            @test same(got.z, data3(P[tag]), 0.0)
            @test same(got.ss, vec(J.farr(P[tag * "_ss"])), 1e-12)
        end
    end
    base = read(joinpath(SDREF, "r1.mod"), String)
    head = first(split(base, "options_.initial_date"))
    q2a = "options_.initial_date=dates('2000Q1');\noptions_.plot_shock_decomp.q2a.qname='y';\noptions_.plot_shock_decomp.q2a.name='yy';\noptions_.plot_shock_decomp.q2a.aux=0;\n"
    @testset "statements: figures and spreadsheets" begin
        ws = sd_run(head * q2a * "plot_shock_decomposition(type=aoa, realtime=1) y;\nplot_shock_decomposition(type=aoa, realtime=2, vintage=28, write_xls) y;\nsqueeze_shock_decomposition y;\n"; files=qdata)
        books = ws.state[:spreadsheets]
        @test basename.(books) == ["m_shock_decomposition_4-step_ahead_conditional_forecast_(given_2006Q4).xlsx"]
        names, tab, _ = J.read_xlsx(books[1], "Gyy", nothing)
        @test tab[:, 1] == [2006, 2007] || tab[1:2, 1] == [2006, 2007]
        @test length(ws.oo_.shock_decomposition_info.i_var) == 1
        ws = sd_run(head * "options_.initial_date=dates('2000Q1');\nplot_shock_decomposition(type=yoy, plot_init_date=2003Q1, plot_end_date=2005Q4) y;\n" *
                    "plot_shock_decomposition(realtime=1, vintage=28, detail_plot) y;\nplot_shock_decomposition(type=qoq, flip, diff) y p;\n" |> t -> replace(t, "realtime_shock_decomposition(" =>
                    "shock_decomposition(datafile=q, parameter_set=calibration, nobs=40, nograph) y;\nrealtime_shock_decomposition(") ; files=qdata, exact=false, plots=true)
        stems = first.(splitext.(basename.(ws.state[:figure_files])))
        @test filter(startswith("m_shock"), stems) == ["m_shock_decomposition_y_yoy_calibration", "m_shock_decomposition_y_realtime_2006Q4_calibration_detail",
                       "m_shock_decomposition_y_qoq_flip_diff_calibration", "m_shock_decomposition_p_qoq_flip_diff_calibration"]
        # shock_decomposition writes the spreadsheet that a line asks for
        ws = sd_run(replace(head, r"realtime_shock_decomposition.*" => "options_.plot_shock_decomp.write_xls = true;\nshock_decomposition(datafile=q, parameter_set=calibration, nobs=40) y p;"); files=qdata, exact=false)
        @test basename.(ws.state[:spreadsheets]) == ["m_shock_decomposition.xlsx"]
        _, tab, _ = J.read_xlsx(ws.state[:spreadsheets][1], "p", nothing)
        @test isapprox(tab[1:40, 5], ws.oo_.shock_decomposition[2, 4, :]; rtol=1e-12) || isapprox(tab[1:40, 6], ws.oo_.shock_decomposition[2, 5, :]; rtol=1e-12)
    end
    @testset "where Dynare stops" begin
        for (extra, stmt, m) in ((replace(q2a, "options_.plot_shock_decomp.q2a.name='yy';\n" => ""), "plot_shock_decomposition(type=aoa, realtime=1) y;\n", "q2a.name"),
                                 (q2a, "plot_shock_decomposition(type=aoa, realtime=1) p;\n", "no entry"),
                                 (replace(q2a, r"options_.initial_date.*\n" => ""), "plot_shock_decomposition(type=aoa, realtime=1) y;\n", "initial_date"),
                                 (q2a, "plot_shock_decomposition(type=qoq, realtime=3, vintage=28, plot_init_date=2001Q1, write_xls) y;\n", "plot_init_date"))
            @test occursin(m, sd_error(head * extra * stmt; files=qdata))
        end
    end
    @testset "after squeeze_shock_decomposition" begin
        dir = joinpath(SDREF, "squeeze"); csv = (joinpath(dir, "dat.csv"),)
        text = read(joinpath(dir, "s.mod"), String)
        ws = sd_run(text; files=csv)
        o = MAT.matread(joinpath(dir, "octave.mat"))["oo_"]
        @test ws.oo_.shock_decomposition == o["shock_decomposition"]
        @test !haskey(ws.oo_.shock_decomposition_info, "i_var")
        ws = sd_run(first(split(text, "options_.nograph")) * "calib_smoother(datafile='dat.csv');\nshock_decomposition(nograph) y r pi;\nsqueeze_shock_decomposition y pi;\nplot_shock_decomposition y pi;\n";
                    files=csv, plots=true)
        @test size(ws.oo_.shock_decomposition) == (2, 4, 30)
        @test sort(filter(startswith("m_shock"), first.(splitext.(basename.(ws.state[:figure_files]))))) == ["m_shock_decomposition_pi_calibration", "m_shock_decomposition_y_calibration"]
    end
    @testset "with_epilogue" begin
        dir = joinpath(SDREF, "epilogue"); csv = (joinpath(dir, "dat.csv"),)
        text = read(joinpath(dir, "a.mod"), String)
        ws = sd_run(first(split(text, "verbatim;")); files=csv)
        o = MAT.matread(joinpath(dir, "octave.mat"))["oo_"]
        for f in ("shock_decomposition", "initval_decomposition")
            @test isequal(ws.oo_[f], o[f])
        end
        for f in ("realtime_shock_decomposition", "conditional_shock_decomposition", "realtime_forecast_shock_decomposition", "realtime_conditional_shock_decomposition")
            @test Set(keys(ws.oo_[f])) == Set(keys(o[f]))
            for k in keys(o[f])
                @test same(ws.oo_[f][k], o[f][k], 0.0)           # equal; the zeros of one variable have the other sign
            end
        end
        @test vec(ws.oo_.shock_decomposition_info.epilogue_steady_state) == vec(o["shock_decomposition_info"]["epilogue_steady_state"])
        t = replace(first(split(text, "initial_condition_decomposition")), "(with_epilogue, nograph) y r;" => "(with_epilogue) y;\nplot_shock_decomposition z;")
        ws = sd_run(t; files=csv, plots=true)
        @test size(ws.oo_.shock_decomposition, 1) == 6
        @test any(f -> startswith(basename(f), "m_shock_decomposition_z_calibration"), ws.state[:figure_files])
    end
end
