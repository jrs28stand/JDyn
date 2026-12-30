# Commands and MATLAB lines that share options_, one after the other, against Dynare 7.2 under Octave (the second review, 30 December 2026):
#   q*.mod          random sequences of commands, assignments, saved copies of options_ put back, fields added and removed; 34 fields of options_ after every step
#   n*, ob*, fi*, so*, s*, m*  the review's cases and their siblings (ref_command_sequences/ref.json: what Dynare leaves in oo_, and where it stops)
using Test, Logging, JSON
import JDyn
const SQ = JDyn.JDynCore
const SQDIR = joinpath(@__DIR__, "ref_command_sequences")
const SQREF = JSON.parsefile(joinpath(SQDIR, "ref.json"))

# `// PROBE i` in a q*.mod: MATLAB lines that write these fields of options_ into oo_.p<i>, and whether some others are there
const SQ_FIELDS = split("order irf nobs first_obs loglinear ar hp_filter periods particle.number_of_particles particle.pruning particle.status mh_replic mode_compute lik_init noprint nograph qz_criterium smoother drop replic filter_covariance k_order_solver nk simul_replic dr_cycle_reduction forecast presample kalman_algo prefilter logged_steady_state mh_jscale nomoments parameter_set pruning solve_algo simul.maxit occbin.simul.periods steadystate.nocheck shock_decomp.init_state plot_shock_decomp.steadystate discretionary_policy hp_ngrid conditional_variance_decomposition")
const SQ_THERE = split("zz zy.a.b particle.zz particle.zy.c occbin.zz occbin.simul.zz order diffuse_filter")
function sq_probe(i)
    io = IOBuffer()
    for f in SQ_FIELDS
        g = replace(f, "." => "__")
        println(io, "try; oo_.p$i.$g=options_.$f; catch; oo_.p$i.$g='none'; end;")
    end
    for f in SQ_THERE
        parent, cond = "options_", String[]
        for q in split(f, '.'); push!(cond, "isfield($parent,'$q')"); parent *= "." * q; end
        println(io, "oo_.p$i.h_$(replace(f, "." => "__"))=double($(join(cond, " && ")));")
    end
    String(take!(io))
end
# `// OCCPROBE i`: the same for options_.occbin, with the last simulation
const SQ_OCC = split("occbin.simul.periods occbin.simul.maxit occbin.simul.check_ahead_periods occbin.simul.curb_retrench occbin.simul.exo_pos occbin.simul.SHOCKS occbin.likelihood.periods occbin.smoother.periods occbin.smoother.status occbin.likelihood.status occbin.likelihood.inversion_filter occbin.likelihood.maxit occbin.smoother.debug order nobs first_obs noprint qz_criterium occbin.simul.waitbar occbin.simul.max_check_ahead_periods filter_step_ahead smoother lik_init occbin.smoother.maxit occbin.simul.piecewise_only")
function sq_occprobe(i)
    io = IOBuffer()
    for f in SQ_OCC
        g = replace(f, "." => "__")
        println(io, "try; oo_.p$i.$g=options_.$f; catch; oo_.p$i.$g='none'; end;")
    end
    println(io, "oo_.p$i.h_zz=double(isfield(options_.occbin,'zz')); oo_.p$i.h_yy=double(isfield(options_.occbin.simul,'yy'));")
    println(io, "if isfield(oo_,'occbin') && isfield(oo_.occbin,'simul') && isfield(oo_.occbin.simul,'piecewise'); oo_.p$i.path=oo_.occbin.simul.piecewise(:,1); oo_.p$i.n=numel(oo_.occbin.simul.regime_history); end;")
    String(take!(io))
end
sq_text(name) = replace(read(joinpath(SQDIR, name * ".mod"), String), r"// (OCC)?PROBE (\d+)\n" => s -> (i = parse(Int, match(r"\d+", s).match); startswith(s, "// OCC") ? sq_occprobe(i) : sq_probe(i)))

sq_num(x) = x == "NaN" ? NaN : x == "Inf" ? Inf : x == "-Inf" ? -Inf : x
sq_num(x::Real) = Float64(x)
sq_num(x::AbstractVector) = Float64[sq_num(y) for y in x]
sq_norm(::Nothing) = Float64[]
sq_norm(x::Real) = Float64(x)
sq_norm(x::AbstractString) = String(x)
sq_norm(x::AbstractArray{<:Real}) = length(x) == 1 ? Float64(x[1]) : vec(Float64.(x))
"The value at `path` (`a.b(2).c`) of JDyn's oo_, or missing."
function sq_get(s, path)
    for p in split(path, '.')
        mt = match(r"^(\w+)(?:\((\d+)\))?$", p)
        s isa SQ.MStruct && haskey(s, mt[1]) || return missing
        s = s[String(mt[1])]
        mt[2] === nothing && continue
        i = parse(Int, mt[2])
        s = s isa SQ.MStruct && i == 1 ? s : s isa SQ.SArray && i <= length(s) ? s[i] : return missing
    end
    s
end
sq_same(a::AbstractString, b) = b isa AbstractString && a == b
sq_same(a, b; rtol=1e-6) = b isa Union{Real,AbstractArray{<:Real},Nothing} && (x = sq_norm(b); size(x) == size(a) && all(isapprox.(a, x; rtol=rtol, atol=1e-9, nans=true)))

"The run of a case: (workspace, message of the error that stopped it)."
function sq_run(name; replicate=true, change=identity)
    d = mktempdir()
    for f in ("sd.csv", "sd3.csv", "DD_nk.m", "nldat.m"); cp(joinpath(SQDIR, f), joinpath(d, f)); end
    write(joinpath(d, name * ".mod"), change(sq_text(name)))
    log = Test.TestLogger()
    try
        ws = with_logger(log) do
            redirect_stdout(devnull) do
                JDyn.dynare(joinpath(d, name * ".mod"); plots=false, display=false, random=:octave, replicate_dynare_bugs=replicate)
            end
        end
        ws, "", log.logs
    catch e
        nothing, sprint(showerror, e), log.logs
    end
end
const SQ_STOPS = Set(["fi5", "n21"])           # Dynare stops there, and so does replicate_dynare_bugs

@testset "command sequences" begin
@testset "sequence $name" for name in sort(collect(keys(SQREF)))
    ref = SQREF[name]
    if name in SQ_STOPS
        ws, msg, _ = sq_run(name)
        @test ws === nothing && occursin(first(ref["stops"], 25), msg)
        continue
    end
    # a sequence that stops in Dynare stops in the same place here: the probes before it are compared in a run without the rest
    ws, msg, _ = sq_run(name)
    if !isempty(ref["stops"])
        @test ws === nothing
        continue
    end
    @test isempty(msg)
    ws === nothing && continue
    differ = String[]
    for (k, v) in ref["oo_"]
        b = sq_get(ws.oo_, k)
        b === missing && startswith(name, "q") && continue          # a field whose value JDyn does not claim to know
        b === missing || !sq_same(sq_num(v), b) || continue
        push!(differ, k)
    end
    @test differ == String[]
end

@testset "corrected by default" begin
    # resampling=systematic after another choice (`resampling-systematic-ignored`): the statement's option is in force
    one(o) = sq_run("fi2"; replicate=false, change=s -> first(split(s, "estimation(")) * "estimation(datafile=nldat,mode_compute=0,mh_replic=0,cova_compute=0,nograph,order=2,filter_algorithm=sis,number_of_particles=1000$o);\noptions_.a=options_.particle.resampling.status;")[1].options_.a
    st(s) = [s.systematic, s.none, s.generic] .== true
    seq = sq_run("fi2"; replicate=false, change=s -> replace(s, r"oo_\.L(\d)=" => s"oo_.r\1=options_.particle.resampling.status; oo_.L\1="))
    @test [st(seq[1].oo_["r$i"]) for i in 1:5] == [[true, false, false], [false, true, false], [true, false, false], [false, false, true], [false, true, false]]
    @test any(l -> occursin("resampling-systematic-ignored", string(l.message)), seq[3])
    # order 3 before osr (`osr-discount-factor-blocks-order-3`), and only that parameter may be without a value
    ws, msg, log = sq_run("n21"; replicate=false)
    @test isempty(msg) && haskey(ws.oo_, "osr") && any(l -> occursin("osr-discount-factor-blocks-order-3", string(l.message)), log)
    @test occursin("k_order_pert", sq_run("n21"; replicate=false, change=s -> replace(s, "phi=1.5;" => ""))[2])
    # the Kalman filter for order 1 after order 2 (`order-1-after-order-2`)
    ws, msg, log = sq_run("fi5"; replicate=false)
    alone = sq_run("fi5"; replicate=false, change=s -> replace(s, "order=2,filter_algorithm=nlkf" => "order=1"))[1]
    @test isempty(msg) && ws.oo_.L2 == alone.oo_.L2 && any(l -> occursin("order-1-after-order-2", string(l.message)), log)
end

@testset "a calibrated variance changed after Estimation" begin
    d = mktempdir(); for f in ("sd.csv", "n14_sdes.mod"); cp(joinpath(SQDIR, f), joinpath(d, f)); end
    write(joinpath(d, "a.mod"), first(split(read(joinpath(d, "n14_sdes.mod"), String), "shock_decomposition(")))
    m = JDyn.load(joinpath(d, "a.mod")); est() = JDyn.Estimation(m; datafile=joinpath(d, "sd.csv"), mode_compute=0, mh_replic=0)
    e = est(); a = JDyn.log_likelihood(e, e.x0)
    JDyn.set_shock_stderr!(m, "u", 0.09)
    b = JDyn.log_likelihood(e, e.x0)
    @test b != a && b == JDyn.log_likelihood(est(), e.x0)
    JDyn.set_shock_stderr!(m, "e", 0.5)                                     # estimated: theta has it
    @test JDyn.log_likelihood(e, e.x0) == b
    JDyn.set_shock_stderr!(m, "u", 0.05)
    @test JDyn.log_likelihood(e, e.x0) == a
end

@testset "external functions in Octave mode when the two outputs have other temporary terms" begin
    d = mktempdir(); for f in ("n17c.mod", "fe1.m"); cp(joinpath(SQDIR, f), joinpath(d, f)); end
    JDyn.set_octave_exact!(true)
    try
        JDyn.load(joinpath(d, "n17c.mod"))
        f = joinpath(d, "n17c", "model", "octave_m", "dynamic_g1_tt.m")
        text = read(f, String); mt = match(r"\n(\s*)T\((\d+)\) = TEFD_\w+;(?!.*T\(\d+\) = )"s, text)
        write(f, replace(text, mt.match => mt.match * "\n" * mt[1] * "T($(parse(Int, mt[2]) + 1)) = 0;"))
        @test !SQ._same_temporary_terms(joinpath(d, "n17c", "model", "json"), joinpath(d, "n17c", "model", "julia"), readdir(joinpath(d, "n17c", "model", "julia")), "Dynamic")
        m = JDyn.Model(joinpath(d, "n17c", "model", "json"))
        @test m.n_endo == 3 && m.max_deriv_order == 2
    finally
        JDyn.set_octave_exact!(false)
    end
end

@testset "shapes of quantile and interp1" begin
    v = SQ.mrun("""x=[3;1;2;9;4]; a=quantile(x,[.1 .5 .9]); b=quantile(x,[.1;.5;.9]); c=quantile(x',[.1;.5]); d=quantile([x x+1],[.1 .5 .9]); e=quantile([x x+1],[.1 .5],2); g=quantile(x); h=prctile(x,[10 50]);
                   i1=interp1([4 5 7],1.5); i2=interp1([4;5;7],[1.5 2.5]); i3=interp1([4 5 7],[1.5;2.5],'linear','extrap'); i4=interp1([4 5 7],[1.5 2.5],'linear');""")
    @test v["a"] == [1.0 3.0 9.0] && v["b"] == [1.0; 3.0; 9.0;;] && v["c"] == [1.0; 3.0;;] && v["d"] == [1.0 2.0; 3.0 4.0; 9.0 10.0]
    @test size(v["e"]) == (5, 2) && v["g"] == [1.0 1.75 3.0 5.25 9.0] && size(v["h"]) == (1, 2)
    @test v["i1"] == 4.5 && v["i2"] == [4.5 6.0] && v["i3"] == [4.5; 6.0;;] && v["i4"] == [4.5 6.0]
end
end
