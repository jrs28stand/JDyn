# Bayesian VARs a la Sims (bvar_density, bvar_forecast, bvar_irf; src/bvar.jl) against Dynare 7.2 under Octave 8.4.
# References: test/ref_bvar is pydyn's tests/data/bvar (cases and data) with expected.npz rewritten as expected.mat: per array its shape and
# up to 20 values. Cases: b_opt (every prior option, presample, nobs, conf_sig), b_csv (noconstant, SquareRoot, .csv), b_pre (prefilter,
# flat prior, RMSE), b_one (one period), b_uni (one variable), b_mat (the functions in MATLAB lines), b_exp (explosive draws), b_xls
# (loglinear, .xlsx with sheet and range).
include("common.jl")
using JDyn: MStruct, Cell

const BV = joinpath(@__DIR__, "ref_bvar")

function bv_run(name; text=nothing, exact=true, rep=true, kw...)
    d = mktempdir()
    for f in readdir(BV)
        endswith(f, ".mat") || cp(joinpath(BV, f), joinpath(d, f))
    end
    text === nothing || write(joinpath(d, name * ".mod"), text)
    was = JDyn.set_octave_exact!(exact)
    try
        ws = with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                dynare(joinpath(d, name * ".mod"); random=:octave, replicate_dynare_bugs=rep, kw...)
            end
        end
        ws, d
    finally
        JDyn.set_octave_exact!(was)
    end
end

function bv_flat!(out, x, pre)
    if x isa MStruct
        for k in keys(x)
            startswith(String(k), "jdyn_") || bv_flat!(out, x[k], pre * "." * String(k))
        end
    elseif x isa Cell
        for (i, v) in enumerate(x.items)
            bv_flat!(out, v, pre * "{$i}")
        end
    else
        out[pre] = x
    end
    out
end
function bv_sample(a)
    a = a isa Number ? fill(Float64(a), 1, 1) : Array{Float64}(a)
    sz = collect(Float64, ndims(a) == 1 ? (length(a), 1) : size(a))
    v = vec(a)
    sz, v[1:max(1, length(v) ÷ 20):end]
end
function bv_collect(ws, dir, name)
    out = Dict{String,Any}()
    bv_flat!(out, ws.oo_.bvar, "bvar")
    for sub in ("bvar_forecast", "bvar_irf")
        f = joinpath(dir, name, sub, "simulations.mat")
        isfile(f) && for (k, v) in matread(f)
            out["$sub|$k"] = v
        end
    end
    Dict(k => bv_sample(v) for (k, v) in out)
end

bv_vec(x) = x isa AbstractArray ? vec(x) : [x]
const BV_EXPECTED = let d = matread(joinpath(BV, "expected.mat"))
    Dict(String(n) => (bv_vec(s), bv_vec(v)) for (n, s, v) in zip(vec(d["names"]), vec(d["shapes"]), vec(d["values"])))
end

@testset "BVAR against Dynare: $name, $(exact ? "Octave" : "default") mode" for name in ("b_opt", "b_csv", "b_pre", "b_one", "b_uni", "b_mat", "b_exp", "b_xls"),
                                                                                 exact in (true, false)
    ws, d = bv_run(name; exact=exact)
    got = bv_collect(ws, d, name)
    want = Dict(k[length(name)+2:end] => v for (k, v) in BV_EXPECTED if startswith(k, name * "|"))
    @test length(want) > 10
    @test sort(collect(keys(got))) == sort(collect(keys(want)))
    bad = String[]
    for (k, (shape, v)) in want
        haskey(got, k) || continue
        s, w = got[k]
        same = s == shape && length(w) == length(v) &&
            (exact ? isequal(w, v) : all(i -> isequal(w[i], v[i]) || abs(w[i] - v[i]) <= 1e-8 * abs(v[i]) + 1e-10, eachindex(v)))
        same || push!(bad, k)
    end
    @test bad == String[]
end

const BV_HEAD = "var aa bb cc;\nvarobs aa bb cc;\n"

@testset "BVAR errors" begin
    for (lines, message) in (
            ("bvar_forecast(datafile=bv3,first_obs=8) 2;", "you must specify \"forecast\" option"),
            ("bvar_density(datafile=bv3) 1;", "dataset(nan,_): subscripts"),
            ("bvar_density(datafile=bv3,first_obs=2) 2;", "first_obs+presample should be > nlags"),
            ("bvar_density(datafile=bv3,first_obs=5,bvar_prior_train=4) 1;", "first_obs+presample-train should be > nlags"),
            ("bvar_density(datafile=bv3,first_obs=5,nobs=80) 1;", "Inconsistent number of observations."),
            ("bvar_density(datafile=bv3,first_obs=5,bvar_prior_omega=0,bvar_prior_lambda=0,bvar_prior_mu=0,bvar_prior_flat) 1;",
             "product: nonconformant arguments (op1 is 4x4, op2 is 4x3)"),
            ("bvar_density(datafile=bv3,first_obs=8,bvar_prior_flat,bvar_prior_omega=0) 1;", "Too few degrees of freedom"),
            ("bvar_forecast(datafile=bv3,first_obs=8,bvar_prior_train=5,forecast=2,bvar_replic=2) 1;", "sims_no_shock_sort(_,_,0): subscripts must be"),
            ("bvar_density(datafile=bv3,first_obs=9) 1;\nbvar_irf(1,'triangular');", "Unknown identification option"),
            ("bvar_density(datafile=nofile,first_obs=9) 1;", "Can't find datafile: nofile.{m,mat,xls,xlsx,csv}"))
        msg = try
            bv_run("b_err"; text=BV_HEAD * lines); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin(message, msg)
    end
end

# the corrections (default mode; replicate_dynare_bugs keeps Dynare's behaviour, which the cases above check)
@testset "BVAR corrections" begin
    uni = "var aa;\nvarobs aa;\nbvar_density(datafile=bv3,first_obs=5,bvar_prior_omega=0,bvar_prior_train=3) 1;\n"
    @test_throws Exception bv_run("b_dim"; text=uni)
    ws, _ = bv_run("b_dim"; text=uni, rep=false)
    @test isfinite(only(ws.oo_.bvar.log_marginal_data_density))
    _, da = bv_run("b_exp"; rep=false)
    a, _ = bv_run("b_exp"; rep=false)
    b, db = bv_run("b_exp")
    draws(d) = size(matread(joinpath(d, "b_exp", "bvar_forecast", "simulations.mat"))["sims_no_shock"], 3)
    @test draws(da) == 80 && draws(db) == 81
    irfs = matread(joinpath(da, "b_exp", "bvar_irf", "simulations.mat"))["sampled_irfs"]
    @test irfs[2, 1, 1, 1] == 0 && irfs[1, 2, 1, 1] != 0                  # shock 2 leaves variable 1 alone on impact
    @test a.oo_.bvar.irf.Mean.aa.bb[1] == 0 && a.oo_.bvar.irf.Mean.bb.aa[1] != 0           # <variable>.<shock>
    one, _ = bv_run("b_one"; rep=false)
    @test length(one.oo_.bvar.forecast.with_shocks.Mean.aa) == 1
    pre, _ = bv_run("b_pre"; rep=false)
    @test only(pre.oo_.bvar.forecast.rmse.aa) < 1                           # 4.27 against the series in levels
    ws, _ = bv_run("b_fst"; text=BV_HEAD * "bvar_density(datafile=bv3,presample=6) 1;\n", rep=false)
    @test isfinite(only(ws.oo_.bvar.log_marginal_data_density))
end

@testset "BVAR figure" begin
    ws, d = bv_run("b_one"; rep=false, plots=true)
    @test any(f -> startswith(f, "b_one_BVAR_forecast_1"), readdir(joinpath(d, "b_one", "graphs")))
end
