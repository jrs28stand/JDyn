# Global sensitivity analysis (sensitivity, irf_calibration, moment_calibration; src/gsa*.jl) against Dynare 7.2 under Octave 8.4.
# References: test/ref_gsa holds cases and data of pydyn's tests/data/gsa; expected.mat is the part of its expected.npz that is plain
# arrays of the files under gsa/: per array its shape and up to 20 values. Cases: g_lhs (Latin hypercube), g_calrel (relative_irf),
# g_cal (calibration blocks, load_stab), g_scr2 (threshold mapping, scrambled Sobol points), g_scr3t (Morris screening), g_width
# (neighborhood_width), g_ll (loglinear, fit of the series), g_trd (observation trends), g_two (two commands, the second with the
# univariate smoother). g_lik, g_scr3, g_wid2, g_load and g_mcm reach Dynare bugs.
include("common.jl")

const GV = joinpath(@__DIR__, "ref_gsa")

function gv_run(name; text=nothing, exact=true, rep=true, kw...)
    d = mktempdir()
    for f in readdir(GV)
        endswith(f, "expected.mat") || cp(joinpath(GV, f), joinpath(d, f))
    end
    text === nothing || write(joinpath(d, name * ".mod"), text)
    was = JDyn.set_octave_exact!(exact)
    out = joinpath(d, "printed.txt")
    try
        ws = open(out, "w") do io
            with_logger(NullLogger()) do
                redirect_stdout(io) do
                    dynare(joinpath(d, name * ".mod"); random=:octave, replicate_dynare_bugs=rep, kw...)
                end
            end
        end
        ws, d
    finally
        JDyn.set_octave_exact!(was)
    end
end

gv_message(f) = try
    f(); ""
catch e
    sprint(showerror, e)
end

function gv_sample(a)
    a = a isa AbstractArray ? a : fill(a, 1, 1)
    sz = collect(Float64, ndims(a) == 1 ? (length(a), 1) : size(a))
    v = eltype(a) <: Complex ? vcat(vec(Float64.(real.(a))), vec(Float64.(imag.(a)))) : vec(Float64.(a))
    sz, v[1:max(1, length(v) ÷ 20):end]
end

gv_vec(x) = x isa AbstractArray ? vec(x) : [x]
const GV_EXPECTED = let d = matread(joinpath(GV, "expected.mat"))
    Dict(String(n) => (gv_vec(s), gv_vec(v)) for (n, s, v) in zip(vec(d["names"]), vec(d["shapes"]), vec(d["values"])))
end

# The names of the arrays of case `name` that differ from Dynare's; `exact`: bit for bit
function gv_differences(dir, name; exact=true)
    want = Dict(k[length(name)+2:end] => v for (k, v) in GV_EXPECTED if startswith(k, name * "|"))
    bad, seen, n = String[], Dict{String,Any}(), 0
    for (k, (shape, v)) in want
        path, var = split(k, '|')
        data = get!(() -> isfile(joinpath(dir, path)) ? matread(joinpath(dir, path)) : nothing, seen, String(path))
        x = data === nothing ? nothing : get(data, String(var), nothing)
        x === nothing && (push!(bad, k * " (missing)"); continue)
        (x isa Number || x isa AbstractArray{<:Number}) || continue
        n += 1
        s, w = gv_sample(x)
        same = (0 in s && 0 in shape) || (s == shape && length(w) == length(v) &&
               (exact ? isequal(w, v) : all(i -> isequal(w[i], v[i]) || abs(w[i] - v[i]) <= 1e-6 * abs(v[i]) + 1e-7, eachindex(v))))
        same || push!(bad, k)
    end
    bad, n
end

@testset "GSA against Dynare: $name" for name in ("g_lhs", "g_calrel", "g_cal", "g_scr2", "g_scr3t", "g_width", "g_ll", "g_trd", "g_two")
    _, d = gv_run(name)
    bad, n = gv_differences(d, name)
    @test n > 10
    @test sort(bad) == String[]
end

@testset "GSA, default mode" begin
    _, d = gv_run("g_calrel"; exact=false, rep=false)
    bad, n = gv_differences(d, "g_calrel"; exact=false)
    @test n > 10
    @test sort(bad) == String[]
end

# where Dynare stops, the default mode runs; replicate_dynare_bugs keeps Dynare's behaviour
@testset "GSA corrections: $name" for (name, message) in (("g_lik", "'r2_MC' undefined"), ("g_scr3", "anamendo_tex(1,_): out of bound 0"),
                                                          ("g_wid2", "unable to find file"), ("g_load", "anamendo_tex(1): out of bound 0"))
    @test occursin(message, gv_message(() -> gv_run(name)))
    @test gv_message(() -> gv_run(name; rep=false)) == ""
end

@testset "GSA corrections: the fit at the mode" begin
    _, d = gv_run("g_mcm"; rep=false)
    r = matread(joinpath(d, "g_mcm", "gsa", "g_mcm_mc.mat"))
    # Dynare attributes the forecasts to the wrong series and dates: 1.51, 1.01, 1.18
    @test maximum(r["rmse_mode"]) < 1.05 && minimum(r["rmse_mode"]) > 0.3
end

const GV_HEAD = "@#include \"gnk.inc\"\n"

@testset "GSA from MATLAB lines" begin
    ws, _ = gv_run("g_fn"; text=GV_HEAD * "[H,P,d]=gsa.smirnov_test((1:9)'/9,([2 4 4 7 8]'/9).^2,0.1);\n")
    v = ws.model.session.sc.vars
    @test only(v["H"]) == 0 && only(v["P"]) ≈ 0.3092274022289943 && only(v["d"]) ≈ 0.4888888888888889
    # gsa.run starts from the options_gsa that the statement before it left
    _, d = gv_run("g_run"; text=GV_HEAD * "sensitivity(nodisplay,Nsam=40,prior_range=0);\noptions_gsa.ilptau=0;\n" *
                                "gsa.run(M_,oo_,options_,bayestopt_,estim_params_,options_gsa);\n")
    @test size(matread(joinpath(d, "g_run", "gsa", "g_run_prior.mat"))["lpmat"], 1) == 40
end

@testset "GSA calibration lags" begin
    text = GV_HEAD * "moment_calibration;\nyobs,robs(-(1:2)), [-0.5, inf];\nend;\nsensitivity(nodisplay,Nsam=40,prior_range=0);\n"
    ws, d = gv_run("g_neg"; text=text)
    @test isfile(joinpath(d, "g_neg", "gsa", "g_neg_prior.mat"))
end

@testset "GSA errors" begin
    for (lines, message) in (("sensitivity(nodisplay,Nsam=20,pprior=0);", "unable to find file"),
                             ("sensitivity(nodisplay,Nsam=20,redform=1,namendo=(y),namexo=(ea));", "SS-ANOVA-R"),
                             ("options_gsa.namendo_tex={'y'};\ngsa.run(M_,oo_,options_,bayestopt_,estim_params_,options_gsa);", "namendo_tex"))
        @test occursin(message, gv_message(() -> gv_run("g_err"; text=GV_HEAD * lines)))
    end
end

@testset "GSA figures" begin
    _, d = gv_run("g_calrel"; rep=false, plots=true, display=false)
    @test any(f -> endswith(f, ".svg"), readdir(joinpath(d, "g_calrel", "gsa")))
end
