# Dynare's semi-structural tools (dyn_ols, sur, pooled_ols, pooled_fgls, olsgibbs, surgibbs, cherrypick, aggregate, equation.evaluate, plot_contributions;
# src/semi_*.jl) against Dynare 7.2 under Octave 8.4, and the 16 Dynare bugs in both settings against values that do not come from JDyn.
#
# test/ref_semi is pydyn's tests/data/semistructural: <case>.mod runs the tools in MATLAB lines and saves `x` to out.mat, <case>.mat is what Dynare saved,
# <case>.files.json the text of the files it wrote, gibbs.randg.jsonl the numbers of Octave's randg, which Dynare does not seed.
include("common.jl")
import JSON, Random, Statistics
using JDyn: MStruct, Cell

const SM = joinpath(@__DIR__, "ref_semi")

function sm_case(case; exact=true)
    d = mktempdir()
    cp(joinpath(SM, case * ".mod"), joinpath(d, case * ".mod"))
    go() = with_logger(NullLogger()) do
        redirect_stdout(devnull) do
            dynare(joinpath(d, case * ".mod"); random=:octave, replicate_dynare_bugs=true)
        end
    end
    rec = joinpath(SM, case * ".randg.jsonl")
    was = JDyn.set_octave_exact!(exact)
    try
        ws = isfile(rec) ? JDyn.replay_using(_ -> go(), rec) : go()
        return ws, d
    finally
        JDyn.set_octave_exact!(was)
    end
end
sm_flat!(out, x, p) = (x isa AbstractDict ? foreach(k -> sm_flat!(out, x[k], "$p.$k"), keys(x)) :
                       x isa Array{Any} ? foreach(i -> sm_flat!(out, x[i], "$p{$i}"), eachindex(x)) : (out[p] = x); out)
sm_saved(f) = sm_flat!(Dict{String,Any}(), JDyn.mat_read(f)["x"], "x")
sm_num(x) = x isa Number ? fill(Float64(x), 1, 1) : Float64.(x)
"The fields that differ from Dynare's: at all, or by more than `tol` of their size."
function sm_differences(case, dir, tol)
    ref, got = sm_saved(joinpath(SM, case * ".mat")), sm_saved(joinpath(dir, "out.mat"))
    bad = String[]
    # JDyn's mat files also keep the order of the fields
    names(d) = sort([k for k in keys(d) if !occursin("jdyn_field_order", k)])
    names(ref) == names(got) || return ["the fields are not the same"]
    for (k, a) in ref
        b = got[k]
        if a isa AbstractString
            a == b || push!(bad, k)
            continue
        end
        a, b = sm_num(a), sm_num(b)
        size(a) == size(b) || (push!(bad, k * " (size)"); continue)
        big = max(1.0, maximum(abs, filter(isfinite, a); init=0.0))
        tol == 0 ? isequal(a, b) || push!(bad, k) :
            all(i -> isequal(a[i], b[i]) || abs(a[i] - b[i]) <= tol * big, eachindex(a)) || push!(bad, k)
    end
    bad
end

@testset "against Dynare: $case, $(exact ? "Octave" : "default") mode" for case in ("estimators", "parse", "gibbs", "evaluate"), exact in (true, false)
    ws, d = sm_case(case; exact)
    @test isempty(ws.model.matlab_skipped)
    @test sm_differences(case, d, exact ? 0.0 : 1e-9) == String[]
end

@testset "error messages" begin
    _, d = sm_case("errmsg")
    msgs(f) = [strip(replace(String(m), "\n" => "\\n")) for m in vec(JDyn.mat_read(f)["x"]["msg"])]
    @test msgs(joinpath(d, "out.mat")) == msgs(joinpath(SM, "errmsg.mat"))
end

@testset "files of cherrypick and aggregate: $case" for case in ("cherry1", "cherry2")
    _, d = sm_case(case)
    for (f, text) in JSON.parsefile(joinpath(SM, case * ".files.json"))
        @test read(joinpath(d, f), String) == text
    end
end

@testset "plot_contributions" begin
    ref = JDyn.mat_read(joinpath(SM, "contrib.mat"))["x"]
    text = read(joinpath(SM, "contrib.mod"), String)
    d = mktempdir(); f = joinpath(d, "contrib.mod"); write(f, text)
    # the equation has a parameter called b, which Dynare overwrites (contributions-parameter-names): its numbers need the bug
    ws = with_logger(() -> dynare(f; plots=true, replicate_dynare_bugs=true), NullLogger())
    svg = read(joinpath(d, "contrib", "graphs", "contrib_contributions_ffr.svg"), String)
    @test occursin("Decomposition of ffr", svg) && all(v -> occursin(v, svg), ("cpi", "e1", "unrate"))
    t = 1:12
    ds1 = JDyn.dseries(hcat(cos.(t * 0.7), sin.(t * 1.3), 3 .+ cos.(t * 2.1), 0.1 * sin.(t)), "2000Q1", ["ffr", "unrate", "cpi", "e1"])
    ds0 = JDyn.dseries(hcat(zeros(12), fill(0.1, 12), 2 .+ 0.01 * t, zeros(12)), "2000Q1", ["ffr", "unrate", "cpi", "e1"])
    r = with_logger(() -> JDyn.plot_contributions(ws, "ffr", ds1, ds0), NullLogger())
    @test r.names == ["cpi", "e1", "ffr", "unrate"]
    C = r.contribution[:, 2:end]
    same(a, b) = all(i -> isequal(a[i], b[i]) || abs(a[i] - b[i]) < 1e-13, eachindex(a))
    @test same(ifelse.(C .>= 0, 0.0, C), ref["neg"]) && same(ifelse.(C .< 0, 0.0, C), ref["pos"]) && same(r.contribution[:, 1], vec(ref["total"]))
    bars = filter(c -> c.kind == :bar, r.figure.panels[1].curves)
    @test [c.label for c in bars] == r.names && same(bars[1].y, C[:, 1])
    write(f, replace(text, "verbatim;" => "options_.nograph = true;\nverbatim;"; count=1)); rm(joinpath(d, "contrib"); recursive=true)
    ws = with_logger(() -> dynare(f; plots=true), NullLogger())
    good = with_logger(() -> JDyn.plot_contributions(ws, "ffr", ds1, ds0), NullLogger())
    @test same(good.contribution[:, 2:4], C[:, 1:3]) && same(good.contribution[4:end, 5], [-0.3 * (sin(1.3 * (i - 2)) - 0.1) for i in 4:12])
    @test !isdir(joinpath(d, "contrib", "graphs"))
end

# ------------------------------------------------------------------------------------------------ the rulings of 25 December 2026
const NOBS = 100
const SM_MODEL = """
// --+ options: json=compute, stochastic +--
var y s v p q r x u z;
varexo e1 e5 ev ep ex1 ex (used='estimationonly') exx exu exz;
parameters a b m g h k;
a = 0.5; b = 0.25; m = 0.9; g = 0.4; h = 0.6; k = 0.7;
model;
[name='e1'] y = a*x + b*u(-1) + e1;
[name='e5'] s = m*x(-1) + e5;
[name='sign'] v = g*x - diff(z) - log(u) - z/2 + ev;
[name='lags'] p = h*x(-1) + k*diff(z) + x(+1) + ep;
[name='res'] q = k*u + ex1 + ex;
[name='lead'] r = h*x(+1);
[name='x'] x = 0.5*x(-1) + exx;
[name='u'] u = 0.5*u(-1) + exu;
[name='z'] z = 0.5*z(-1) + exz;
end;
"""
const SM_SYSTEM = """
// --+ options: json=compute, stochastic +--
var y s;
varexo x u e1 e5;
parameters a b m;
a = 0.5; b = 0.25; m = 0.9;
model;
[name='e1'] y = a*x + b*u(-1) + e1;
[name='e5'] s = m*x(-1) + e5;
end;
"""
function sm_workspace(text; name="m", kw...)
    f = joinpath(mktempdir(), name * ".mod")
    write(f, text)
    with_logger(() -> dynare(f; kw...), NullLogger())
end
const MODEL, SYSTEM = sm_workspace(SM_MODEL), sm_workspace(SM_SYSTEM * "options_.noprint = true;\n"; name="sys")
MODEL.options_["noprint"] = true

"`f()` as part of a run with these settings: its value and the ids of the bugs it reached."
function setting(f, ws, replicate::Bool)
    ws.options_["replicate_dynare_bugs"] = replicate
    JDyn.reset_dynare_bug_warnings!()
    lg = Test.TestLogger(min_level=Logging.Debug)
    out = with_logger(f, lg)
    ids = String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
    @test all(r -> occursin("reproduces Dynare", r.message) || replicate, [r for r in lg.logs if r.group == :dynare_bug])
    out, ids
end
lagged(v) = vcat(v[1], v[1:end-1])
const COLS = let r = Random.MersenneTwister(7), n = NOBS
    x, z, u, ex1 = 2 .+ randn(r, n), 3 .+ 0.3 .* randn(r, n), 2 .+ 0.4 .* randn(r, n), randn(r, n)
    e = randn(r, n, 2) * cholesky([1.0 0.8; 0.8 1.0]).U
    Dict("x" => x, "z" => z, "u" => u, "ex1" => ex1, "y" => 0.5 .* x .+ 0.25 .* lagged(u) .+ e[:, 1], "s" => 0.9 .* lagged(x) .+ 0.5 .* e[:, 2],
         "v" => vcat(0.0, 2 .* x[2:end] .- diff(z) .- log.(u[2:end]) .- z[2:end] ./ 2),            # g is 2, without error
         "p" => zeros(n), "q" => zeros(n), "r" => zeros(n), "e1" => zeros(n), "ex" => ones(n))
end
sm_series(names; c=COLS) = JDyn.dseries(reduce(hcat, [c[n] for n in names]), "2000Q1", names)
param(ws, name) = vec(ws.M_.params)[ws.model.ip[name]]
const YSXU = sm_series(["y", "s", "x", "u"])
# the stacked system of e1 and e5
const TT = NOBS - 1
const SX = [vcat(COLS["x"][2:end], zeros(TT)) vcat(COLS["u"][1:end-1], zeros(TT)) vcat(zeros(TT), COLS["x"][1:end-1])]
const SY = vcat(COLS["y"][2:end], COLS["s"][2:end])
"Zellner's iterated feasible GLS: `(beta, its covariance matrix, residuals)`"
function gls()
    beta = SX \ SY
    local W
    for _ in 1:200
        E = reshape(SY - SX * beta, TT, 2)
        W = kron(inv(E' * E / TT), Matrix(1.0I, TT, TT))
        beta = (SX' * W * SX) \ (SX' * W * SY)
    end
    beta, inv(SX' * W * SX), reshape(SY - SX * beta, TT, 2)
end
const GLS_BETA, GLS_COV, GLS_E = gls()

@testset "ols-term-sign-dropped" begin
    ds = sm_series(["v", "x", "z", "u"])
    _, ids = setting(() -> JDyn.dyn_ols(MODEL, ds; eqtags="sign"), MODEL, true)
    @test abs(param(MODEL, "g") - 2) > 1e-3 && ids == ["ols-term-sign-dropped"]
    _, ids = setting(() -> JDyn.dyn_ols(MODEL, ds; eqtags="sign"), MODEL, false)
    @test param(MODEL, "g") ≈ 2 rtol = 1e-12
    @test ids == ["ols-term-sign-dropped"]
    out, ids = setting(() -> JDyn.dyn_ols(MODEL, sm_series(["y", "x", "u"]); eqtags=["e1"]), MODEL, false)
    @test isempty(ids) && "e1_FIT" in out.name
    X = SX[1:TT, 1:2]
    o = MODEL.oo_.ols.e1
    @test vec(o.beta) ≈ X \ COLS["y"][2:end]
    e = COLS["y"][2:end] - X * vec(o.beta)
    @test vec(o.stderr) ≈ sqrt.(sum(abs2, e) / (TT - 2) .* diag(inv(X' * X))) && o.dw ≈ sum(abs2, diff(e)) / sum(abs2, e)
    @test o.R2 ≈ 1 - sum(abs2, e) / sum(abs2, COLS["y"][2:end] .- Statistics.mean(COLS["y"][2:end])) && o.dof == TT - 2
    @test read(joinpath(MODEL.model.mod_dir, "m", "model", "ols", "e1-declare.inc"), String) == "parameters a b;\n"
end

@testset "sur-standard-errors, sur-durbin-watson" begin
    _, ids = setting(() -> JDyn.sur(SYSTEM, YSXU; eqtags=["e1", "e5"], model_name="old"), SYSTEM, true)
    @test sort(ids) == ["sur-durbin-watson", "sur-standard-errors"]
    o, se, dw = SYSTEM.oo_.sur.old, sqrt.(diag(GLS_COV)), sum(abs2, diff(GLS_E; dims=1)) / sum(abs2, GLS_E)
    @test !isapprox(vec(o.stderr), se; rtol=0.02) && !isapprox(o.dw, dw; rtol=0.02)
    _, ids = setting(() -> JDyn.sur(SYSTEM, YSXU; eqtags=["e1", "e5"], model_name="new"), SYSTEM, false)
    @test sort(ids) == ["sur-durbin-watson", "sur-standard-errors"]
    o = SYSTEM.oo_.sur.new
    @test vec(o.beta) ≈ GLS_BETA rtol = 1e-5
    @test vec(o.stderr) ≈ se rtol = 1e-5
    @test o.dw ≈ dw rtol = 1e-5
    @test SYSTEM.M_.Sigma_e[3:4, 3:4] ≈ GLS_E' * GLS_E / TT rtol = 1e-4
    @test isempty(setting(() -> JDyn.sur(SYSTEM, YSXU; eqtags=["e1"], model_name="one"), SYSTEM, false)[2])          # one equation: the formulas are right
end

@testset "dyn-ols-update-params" begin
    ds = sm_series(["y", "x", "u"])
    start = [0.5, 0.25, 0.9, 0.4, 0.6, 0.7]
    MODEL.M_.params = copy(start)
    _, ids = setting(() -> JDyn.dyn_ols(MODEL, ds; eqtags="e1", update_params=false), MODEL, true)
    @test param(MODEL, "a") != 0.5 && ids == ["dyn-ols-update-params"]
    MODEL.M_.params = copy(start)
    _, ids = setting(() -> JDyn.dyn_ols(MODEL, ds; eqtags="e1", update_params=false), MODEL, false)
    @test vec(MODEL.M_.params) == start && ids == ["dyn-ols-update-params"]
    @test vec(MODEL.oo_.ols.e1.beta) ≈ SX[1:TT, 1:2] \ COLS["y"][2:end]                      # the estimates are still reported
end

@testset "pooled-ols-no-common, ols-param-names-unchecked" begin
    @test_throws "cellstr" setting(() -> JDyn.pooled_ols(SYSTEM, YSXU), SYSTEM, true)
    redirect_stdout(devnull) do
        _, ids = setting(() -> JDyn.pooled_ols(SYSTEM, YSXU), SYSTEM, false)
        @test ids == ["pooled-ols-no-common"]
    end
    @test vec(SYSTEM.oo_.ols.e1.beta) ≈ SX[1:TT, 1:2] \ SY[1:TT] && only(SYSTEM.oo_.ols.e5.beta) ≈ only(SX[TT+1:end, 3:3] \ SY[TT+1:end])
    _, ids = setting(() -> JDyn.dyn_ols(SYSTEM, YSXU; eqtags=["e5"], param_names=[["m", "nope"]]), SYSTEM, true)
    @test ids == ["ols-param-names-unchecked"]
    @test_throws "nope" setting(() -> JDyn.dyn_ols(SYSTEM, YSXU; eqtags=["e5"], param_names=[["m", "nope"]]), SYSTEM, false)
    @test isempty(setting(() -> JDyn.dyn_ols(SYSTEM, YSXU; eqtags=["e5"], param_names=[["m"]]), SYSTEM, false)[2])
    @test_throws "nope" setting(() -> JDyn.dyn_ols(SYSTEM, YSXU; eqtags=["e5"], param_names=[["nope"]]), SYSTEM, true)       # none found: Dynare stops too
end

sm_gibbs(n=6000; kw...) = JDyn.surgibbs(SYSTEM, YSXU, ["a", "b", "m"], zeros(3), 1e6 * Matrix(1.0I, 3, 3), n; discarddraws=500, thin=1, kw...)
"The textbook sampler of Zellner's model with a flat prior: Sigma | beta inverse Wishart with scale E'E and T degrees of freedom, beta | Sigma normal."
function own_gibbs(n=6000, discard=500)
    r, beta, out = Random.MersenneTwister(11), zeros(3), Vector{Float64}[]
    for i in 1:n
        E = reshape(SY - SX * beta, TT, 2)
        Z = randn(r, TT, 2) * cholesky(Symmetric(inv(E' * E))).U                          # Z'Z is Wishart: the inverse of Sigma
        P = Z' * Z
        A = zeros(3, 3); b = zeros(3)
        for i in 1:2, j in 1:2
            Xi, Xj = SX[(i-1)*TT+1:i*TT, :], SX[(j-1)*TT+1:j*TT, :]
            A .+= P[i, j] .* (Xi' * Xj); b .+= P[i, j] .* (Xi' * SY[(j-1)*TT+1:j*TT])
        end
        V = Symmetric(inv(A))
        beta = V * b + cholesky(V).L * randn(r, 3)
        i > discard && push!(out, beta)
    end
    reduce(hcat, out)'
end

@testset "surgibbs-wishart-scale" begin
    own = own_gibbs()
    sd = vec(Statistics.std(own; dims=1))
    _, ids = setting(() -> sm_gibbs(; model_name="old"), SYSTEM, true)
    @test "surgibbs-wishart-scale" in ids && all(sd ./ sqrt.(diag(SYSTEM.oo_.surgibbs.old.posterior.variance.beta)) .> 5)
    _, ids = setting(() -> sm_gibbs(; model_name="new"), SYSTEM, false)
    p = SYSTEM.oo_.surgibbs.new.posterior
    got = sqrt.(diag(p.variance.beta))
    @test "surgibbs-wishart-scale" in ids && all(abs.(got ./ sd .- 1) .< 0.05) && all(abs.(got ./ sqrt.(diag(GLS_COV)) .- 1) .< 0.08)
    @test all(abs.(vec(p.mean.beta) .- vec(Statistics.mean(own; dims=1))) .< 0.1 .* got)
end

@testset "surgibbs: tags, Sigma_e, five arguments" begin
    _, ids = setting(() -> sm_gibbs(600; eqtags=["nothere"], model_name="old"), SYSTEM, true)
    @test SYSTEM.oo_.surgibbs.old.neqs == 2 && "surgibbs-tags-ignored" in ids
    before = copy(SYSTEM.M_.Sigma_e)
    _, ids = setting(() -> sm_gibbs(600; model_name="old"), SYSTEM, true)
    @test SYSTEM.M_.Sigma_e == before && "surgibbs-sigma-not-stored" in ids && !("surgibbs-tags-ignored" in ids)
    _, ids = setting(() -> sm_gibbs(600; eqtags=["e1", "e5"], model_name="all"), SYSTEM, false)
    @test !("surgibbs-tags-ignored" in ids) && "surgibbs-sigma-not-stored" in ids
    E = reshape(SY - SX * vec(SYSTEM.oo_.surgibbs.all.posterior.mean.beta), TT, 2)
    @test SYSTEM.M_.Sigma_e[3:4, 3:4] ≈ E' * E / TT rtol = 1e-3                             # Dynare averages the residuals of the draw before each kept one
    @test_throws "no equations selected" setting(() -> sm_gibbs(600; eqtags=["nothere"], model_name="bad"), SYSTEM, false)
    _, ids = setting(() -> sm_gibbs(600; eqtags=["e5", "e1"], model_name="new"), SYSTEM, false)
    @test "surgibbs-tags-ignored" in ids
    function five(; extra...)
        ws = sm_workspace(SM_SYSTEM * "options_.noprint = true;\n")
        _, ids = setting(() -> JDyn.surgibbs(ws, YSXU, ["a", "b", "m"], zeros(3), Matrix(1.0I, 3, 3), 50; extra...), ws, false)
        @test ("surgibbs-five-arguments" in ids) == isempty(extra)
        ws.oo_.surgibbs.surgibbs_model_number_1.betadraws
    end
    @test size(five()) == (50, 3) && five() == five(discarddraws=0, thin=1)
    @test_throws "'thin' undefined" setting(() -> JDyn.surgibbs(SYSTEM, YSXU, ["a", "b", "m"], zeros(3), Matrix(1.0I, 3, 3), 50), SYSTEM, true)
end

@testset "gibbs-density-unsorted" begin
    # to the kernel sum with Silverman's bandwidth, no draw repeated; Dynare's kernel_density_estimate.m puts the draws on a grid of 512 steps, the abscissa has 511 (kernel-density-grid-shift)
    function gap(replicate)
        _, ids = setting(() -> JDyn.olsgibbs(SYSTEM, YSXU, "e5", [0.0], 100.0, 1.0, 4, 4000; model_name="d"), SYSTEM, replicate)
        @test "gibbs-density-unsorted" in ids
        o = SYSTEM.oo_.olsgibbs.d
        x, f = eachcol(o.posterior.density.m)
        b = o.draws[:, 1]
        h = (4 / (3 * length(b)))^0.2 * Statistics.std(b)
        direct = [sum(exp(-((t - v) / h)^2 / 2) for v in b) / (length(b) * h * sqrt(2pi)) for t in x[1] .+ (0:511) .* ((x[end] - x[1]) / (replicate ? 512 : 511))]
        maximum(abs, f .- direct) / maximum(direct)
    end
    @test gap(true) > 0.05
    @test gap(false) < 0.003
end

@testset "contributions-parameter-names, contributions-lead-message" begin
    names = ["y", "x", "u", "e1"]
    one, zero_ = sm_series(names), sm_series(names; c=merge(COLS, Dict("x" => zeros(NOBS), "u" => ones(NOBS))))
    want = [0.5 .* COLS["x"][2:end] 0.25 .* (COLS["u"][1:end-1] .- 1)]                      # a*x and b*u(-1) against the baseline
    MODEL.M_.params = [0.5, 0.25, 0.9, 0.4, 0.6, 0.7]
    r, ids = setting(() -> JDyn.plot_contributions(MODEL, "e1", one, zero_), MODEL, true)
    @test r.names == ["e1", "u", "x"] && !isapprox(r.contribution[2:end, 3], want[:, 2]) && ids == ["contributions-parameter-names"]
    r, ids = setting(() -> JDyn.plot_contributions(MODEL, "e1", one, zero_), MODEL, false)
    @test r.contribution[2:end, [4, 3]] ≈ want && r.contribution[2:end, 1] ≈ vec(sum(want; dims=2)) && ids == ["contributions-parameter-names"]
    ds = sm_series(["r", "x"])
    @test_throws "lineno" setting(() -> JDyn.plot_contributions(MODEL, "lead", ds, ds), MODEL, true)
    @test_throws "you cannot have leads in equation r = " setting(() -> JDyn.plot_contributions(MODEL, "lead", ds, ds), MODEL, false)
end

@testset "evaluate-lags-cut" begin
    ds = sm_series(["p", "x", "z"])
    p(out) = out.data[:, findfirst(==("p"), out.name)]
    out, ids = setting(() -> JDyn.equation_evaluate(MODEL, ds, "lags"; first="2001Q1", last="2005Q4"), MODEL, true)
    @test isnan(p(out)[5]) && isnan(p(out)[24]) && ids == ["evaluate-lags-cut"]
    out, ids = setting(() -> JDyn.equation_evaluate(MODEL, ds, "lags"; first="2001Q1", last="2005Q4"), MODEL, false)
    t = 5:24
    @test p(out)[t] ≈ 0.6 .* COLS["x"][t.-1] .+ 0.7 .* (COLS["z"][t] .- COLS["z"][t.-1]) .+ COLS["x"][t.+1] rtol = 1e-14
    @test ids == ["evaluate-lags-cut"]
    out, ids = setting(() -> JDyn.equation_evaluate(MODEL, ds, "lags"), MODEL, false)       # the whole sample: nothing around it
    @test isnan(p(out)[1]) && isnan(p(out)[end]) && !any(isnan, p(out)[2:end-1]) && isempty(ids)
end

@testset "residual-removed-as-text" begin
    for (rhs, want) in (("k*ex1+u+ex", "k*ex1+u"), ("k*ex1 + ex + u", "k*ex1 + u"), ("u-ex", "u"), ("ex+u", "u"), ("ex-u", "-u"), ("rho*ex+u", "rho*0+u"),
                        ("u+ex*k", "u+0*k"), ("log(ex)+u", "log(0)+u"), ("u+(ex)", "u+(0)"), ("ex1+exa", "ex1+exa"))
        @test JDyn._ss_drop_residual(rhs, "ex") == want
    end
    ds = sm_series(["q", "u", "ex1", "ex"])
    picked() = replace(read(joinpath(MODEL.model.mod_dir, "part", "model.inc"), String), " " => "")
    @test_throws "k1" setting(() -> JDyn.equation_evaluate(MODEL, ds, "res"), MODEL, true)            # "+ex" also went from "+ex1": u*k1
    _, ids = setting(() -> JDyn.cherrypick(MODEL, "m", "part", ["res"]), MODEL, true)
    @test occursin("q=u*k1;", picked()) && ids == ["residual-removed-as-text"]
    out, ids = setting(() -> JDyn.equation_evaluate(MODEL, ds, "res"), MODEL, false)
    @test out.data[:, findfirst(==("q"), out.name)] ≈ 0.7 .* COLS["u"] .+ COLS["ex1"] && ids == ["residual-removed-as-text"]
    setting(() -> JDyn.cherrypick(MODEL, "m", "part", ["res"]), MODEL, false)
    @test occursin("q=u*k+ex1;", picked())
    @test_throws "would be deleted" JDyn.cherrypick(MODEL, "m", ".", ["res"])
    @test_throws "would be deleted" JDyn.cherrypick(MODEL, "m", "..", ["res"])
end

@testset "aggregate-loses-tags" begin
    f = mkpath(joinpath(MODEL.model.mod_dir, "f1"))
    write(joinpath(f, "model.inc"), "[name='eq:x', foo='bar']\nx = a*x(-1) + e_x;\n\n[name='eq_y', foo='bar']\ny = a*y(-1) + e_y;\n\n[foo='bar']\nz = a*z(-1);\n")
    write(joinpath(f, "endogenous.inc"), "var\n\tx\n\ty\n\tz;")
    write(joinpath(f, "exogenous.inc"), "varexo\n\te_x\n\te_y;")
    function tags(rep)
        _, ids = setting(() -> JDyn.aggregate(MODEL, "out.mod", ["f1"]), MODEL, rep)
        @test ids == ["aggregate-loses-tags"]
        filter(startswith("["), strip.(readlines(joinpath(MODEL.model.mod_dir, "out.mod"))))
    end
    @test tags(true) == ["[name='x']", "[name='y', foo='bar']", "[name='z']"]                 # what Octave 8.4 writes
    @test tags(false) == ["[name='x', foo='bar']", "[name='y', foo='bar']", "[name='z', foo='bar']"]
end

@testset "from a .mod file, replicate = $rep" for rep in (false, true)
    d = mktempdir()
    open(joinpath(d, "d.csv"), "w") do io
        println(io, "y,s,x,u")
        foreach(r -> println(io, join(r, ",")), eachrow(YSXU.data))
    end
    write(joinpath(d, "m.mod"), SM_SYSTEM * """
        verbatim;
          ds = dseries('d.csv');
          sur(ds, {}, {'e1';'e5'}, 'one');
          sur(ds, {}, {'e1';'e5'}, 'two');
        end;
        """)
    lg = Test.TestLogger(min_level=Logging.Debug)
    out = mktemp() do path, io                             # the tables are printed as Dynare's
        ws = redirect_stdout(() -> with_logger(() -> dynare(joinpath(d, "m.mod"); replicate_dynare_bugs=rep), lg), io)
        flush(io)
        ids = String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
        @test count(==("sur-standard-errors"), ids) == count(==("sur-durbin-watson"), ids) == 1          # two calls, one warning
        @test isapprox(vec(ws.oo_.sur.two.stderr), sqrt.(diag(GLS_COV)); rtol=1e-5) != rep
        @test read(joinpath(d, "m", "model", "sur", "one-declare.inc"), String) == "parameters a b m;\n"
        read(path, String)
    end
    @test occursin("SUR Estimation", out) && occursin("No. Equations: 2", out) && occursin("Durbin-Watson: ", out)
end

@testset "from a driver script, and what is refused" begin
    d = mktempdir()
    write(joinpath(d, "sys.mod"), SM_SYSTEM * "options_.noprint = true;\n")
    write(joinpath(d, "driver.m"), "dynare sys noclearall\nout = dyn_ols(ds, {'e1', 'yfit'}, {'e1'});\nbeta = oo_.ols.e1.beta; p = M_.params;\n")
    r = with_logger(() -> run_matlab(joinpath(d, "driver.m"); variables=Dict{String,Any}("ds" => YSXU)), NullLogger())
    @test vec(r.vars["beta"]) ≈ SX[1:TT, 1:2] \ SY[1:TT] && r.vars["p"][1:2] == vec(r.vars["beta"]) && "yfit" in r.vars["out"].name
    write(joinpath(d, "sys.mod"), SM_SYSTEM * "create_sur_report();\n")
    e = try; with_logger(() -> dynare(joinpath(d, "sys.mod")), NullLogger()); catch e; e; end
    @test e isa Exception && occursin("create_sur_report is not supported: Dynare's reporting package", sprint(showerror, e))
    # a file that is only read (JDyn.load) estimates, but writes no files
    d = mktempdir()
    write(joinpath(d, "sys.mod"), SM_SYSTEM * "verbatim;\nds = dseries([1 2 3 4; 2 1 3 5; 4 1 2 2; 3 3 1 4], dates('2000Q1'), {'y';'s';'x';'u'});\ndyn_ols(ds, {}, {'e5'});\nend;\n")
    m = with_logger(() -> JDyn.load(joinpath(d, "sys.mod")), NullLogger())
    @test m.params[3] ≈ [3.0, 3.0, 2.0] \ [1.0, 1.0, 3.0] && !isdir(joinpath(d, "sys", "model", "ols"))
end

# kernel_density_estimate.m and mh_optimal_bandwidth.m run in Octave (200 sorted draws, the bandwidth, abscissa and density): the posterior densities of the
# estimation commands use the same code
@testset "posterior density: Dynare's transform, bit for bit in Octave mode" begin
    z = parse.(Float64, readlines(joinpath(@__DIR__, "ref_semi", "kernel_density.csv")))
    x, grid, f = z[1:200], z[202:713], z[714:1225]
    rep = JDyn.RepeatedDraws(200; replicate=true)                    # kernel-density-grid-shift: Dynare's grid
    d = JDyn.JDynCore._posterior_density(x; repeats=rep)
    @test d[:, 1] ≈ grid rtol = 1e-14
    @test maximum(abs, d[:, 2] .- f) < 1e-13 * maximum(f)
    JDyn.set_octave_exact!(true)
    try
        # the system's FFTW is needed for the last bit
        e = JDyn.JDynCore._posterior_density(x; repeats=rep)
        @test JDyn.JDynCore._ss_fftw() === false ? e[:, 2] ≈ f : e == hcat(grid, f)
    finally
        JDyn.set_octave_exact!(false)
    end
end

@testset "kernel-density-grid-shift: the density is where the draws are" begin
    # equally spaced quantiles of the normal distribution; the exact estimate is the average of the kernels
    x = sort(JDyn.JDynCore.SpecialFunctions.erfinv.(2 .* ((1:4000) .- 0.5) ./ 4000 .- 1) .* sqrt(2))
    h = JDyn.JDynCore._ss_bandwidth(x)
    err(rep) = (d = JDyn.JDynCore._ss_kde(x, h; replicate=rep); maximum(abs, d[:, 2] .- [sum(v -> exp(-0.5 * ((g - v) / h)^2), x) / (4000h * sqrt(2pi)) for g in d[:, 1]]))
    println("  largest error, Dynare's grid ", err(true), ", corrected ", err(false))
    @test err(false) < 1e-4 && err(true) > 2e-3
end

@testset "ols-parameter-named-i" begin
    text = """
var y x z; varexo e1 e2 e3; parameters i b2 a g; i = 0.5; b2 = 0.25; a = 0.5; g = 0.1;
model; [name='e1'] y = i*x + b2*z + e1; [name='e2'] x = a*x(-1) + e2; [name='e3'] z = g*z(-1) + e3; end;
verbatim;
t = (1:50)'; x0 = sin(t*1.3)+0.1*cos(t); y0 = 0.7*x0 + 0.05*cos(t*2.7); z0 = cos(t*0.9);
ds = dseries([y0 x0 z0], dates('2000Q1'), {'y'; 'x'; 'z'});
dyn_ols(ds, {}, {'e1'});
end;
"""
    run_(rep) = (d = mktempdir(); write(joinpath(d, "named.mod"), "// --+ options: json=compute, stochastic +--\n" * text);
                 with_logger(() -> JDyn.dynare(joinpath(d, "named.mod"); replicate_dynare_bugs=rep), NullLogger()))
    t = 1:50
    x0, z0 = sin.(t .* 1.3) .+ 0.1 .* cos.(t), cos.(t .* 0.9)
    beta = vec(run_(false).oo_["ols"]["e1"]["beta"])
    @test beta ≈ [x0 z0] \ (0.7 .* x0 .+ 0.05 .* cos.(t .* 2.7)) rtol = 1e-10
    @test_throws "imaginary unit" run_(true)
end
