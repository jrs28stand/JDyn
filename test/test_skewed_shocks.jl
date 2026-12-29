# Skewed shocks, the closed skew normal distribution and the pruned skewed Kalman filter and smoother (kalman_algo=5; src/skew_normal.jl,
# src/skewed_kalman.jl, src/results_skew.jl) against Dynare 7.2 under Octave 8.4: bit for bit in Octave mode, to rounding in the default mode.
# References: test/ref_skew is pydyn's tests/data/skew (cases and data) with octave.npz rewritten as expected.mat (per array its shape and up to 20 values) and
# 16 of the 36 cases of csn_octave.npz as csn.mat (inputs and outputs of the functions of distributions/closed_skew_normal and of mvncdf).
include("common.jl")
using JDyn: MStruct, Cell, CSN
using Random

const SK = joinpath(@__DIR__, "ref_skew")
const JC = JDyn.JDynCore

function sk_run(name; text=nothing, exact=false, rep=false, dir=mktempdir(), kw...)
    for f in readdir(SK)
        endswith(f, ".mat") || cp(joinpath(SK, f), joinpath(dir, f); force=true)
    end
    text === nothing || write(joinpath(dir, name * ".mod"), text)
    was = JDyn.set_octave_exact!(exact)
    try
        with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                dynare(joinpath(dir, name * ".mod"); random=:octave, replicate_dynare_bugs=rep, kw...)
            end
        end
    finally
        JDyn.set_octave_exact!(was)
    end
end
sk_message(text; kw...) = try
    sk_run("bad"; text=text, kw...); ""
catch e
    sprint(showerror, e)
end
"(result, ids of the Dynare bugs the run reached)"
sk_warned(name; kw...) = (ws = sk_run(name; kw...); (ws, JC.dynare_bugs_warned()))
exactly(f, on::Bool) = (was = JDyn.set_octave_exact!(on); try f() finally JDyn.set_octave_exact!(was) end)

function sk_flat!(out, x, pre)
    if x isa MStruct
        for k in keys(x); sk_flat!(out, x[k], isempty(pre) ? String(k) : pre * "." * String(k)); end
    elseif x isa Cell
        for (i, v) in enumerate(x.items); sk_flat!(out, v, pre * "{$i}"); end
    elseif x isa Union{Number,AbstractArray{<:Number}}
        out[pre] = x
    end
    out
end
function sk_sample(a)
    a = a isa Number ? fill(a, 1, 1) : a
    v = vec(collect(a))
    collect(Float64, ndims(a) == 1 ? (length(a), 1) : size(a)), v[1:max(1, length(v) ÷ 20):end]
end
sk_vec(x) = x isa AbstractArray ? vec(x) : [x]
const SK_EXPECTED = let d = matread(joinpath(SK, "expected.mat"))
    Dict(String(n) => (sk_vec(s), sk_vec(v)) for (n, s, v) in zip(vec(d["names"]), vec(d["shapes"]), vec(d["values"])))
end
sk_wanted(name) = Dict(k[length(name)+2:end] => v for (k, v) in SK_EXPECTED if startswith(k, name * "|"))
"the fields of oo_ that differ: `ok(field, got, want)`"
function sk_bad(ws, name, ok)
    got = sk_flat!(Dict{String,Any}(), ws.oo_, "")
    bad = String[]
    for (k, (shape, v)) in sk_wanted(name)
        haskey(got, k) || (push!(bad, "$k missing"); continue)
        s, w = sk_sample(got[k])
        s == shape && length(w) == length(v) || (push!(bad, "$k size $s $shape"); continue)
        ok(k, w, v) || push!(bad, k)
    end
    sort(bad)
end
near(w, v; rtol, atol) = all(i -> isequal(w[i], v[i]) || abs(w[i] - v[i]) <= rtol * abs(v[i]) + atol, eachindex(v))

# ------------------------------------------------------------------------------------------------ the distribution
const CSN_UNITS = let d = matread(joinpath(SK, "csn.mat")), out = Dict{Int,Dict{String,Matrix{Float64}}}()
    for (n, v) in zip(vec(d["names"]), vec(d["values"]))
        i, f = split(String(n), "|")
        get!(() -> Dict{String,Matrix{Float64}}(), out, parse(Int, i))[String(f)] = v isa AbstractMatrix ? Matrix{Float64}(v) : fill(Float64(v), 1, 1)
    end
    out
end

@testset "closed skew normal distribution, $(exact ? "Octave" : "default") mode" for exact in (true, false)
    exactly(exact) do
        same(a, b, tol=1e-9) = exact ? isequal(vec(collect(a)), vec(b)) : isapprox(vec(collect(a)), vec(b); rtol=tol, atol=1e-10, nans=true)
        for (i, s) in sort(collect(CSN_UNITS); by=first)
            mu, nu, S, G, D = vec(s["mu"]), vec(s["nu"]), s["Sigma"], s["Gamma"], s["Delta"]
            q = length(nu)
            @testset "case $i, $q skewness dimensions" begin
                @test same([JC.csn_log_mvncdf_mendell_elston(vec(s["z"]), s["C"])], s["me"])
                @test same(JC.csn_mean(mu, S, G, nu, D), s["mean"])
                @test same(JC.csn_variance(S, G, nu, D), s["var"])
                _, a, b, c = JC.csn_prune_distribution(S, G, nu, D, 0.4)
                @test same(a, s["pG"]) && same(b, s["pn"]) && same(c, s["pD"])
                rng = JC.OctaveRNG(i + 1)
                if q <= 5                                        # one, two, three and more dimensions: four algorithms (the last draws uniforms)
                    @test same([JC.csn_mvncdf(vec(s["z"]), nu, D; rng=rng, replicate=true)], s["mv"], 1e-5)
                    @test same(JC.csn_mean(mu, S, G, nu, D, "mvncdf"; rng=rng, replicate=true), s["meanmv"], 1e-7)
                end
                if q <= 3
                    @test same(JC.csn_variance(S, G, nu, D, "mvncdf"; rng=rng, replicate=true), s["varmv"])
                    rng = JC.OctaveRNG(i + 1)
                    @test same(JC.rand_multivariate_csn(40, mu, S, G, nu, D, rng), s["draw"])
                    @test same(randn(rng, 1, 1), s["next"])      # as many normals taken as in Dynare
                end
                t = JC.csn_statespace_linear_transform(s["G"], mu, s["S2"], G, nu, D)
                @test all(same(t[k], s["t$k"]) for k in 1:5)
                r = s["r"][1]
                @test same([JC.csn_bvncdf(vec(s["x2"]), (0.1, -0.2), [1.0 r; r 1.0])], s["bv"])
                u = JC.csn_update_specification(s["v"], [1.0 1.0 1.0 s["sk"][1]])
                @test same([u.mu[1], u.Sigma[1], u.Gamma[1]], s["u"])
                if haskey(s, "q")
                    for (a, f) in enumerate(("gaussian_log_mvncdf_mendell_elston", "mvncdf")), (b, o) in enumerate(("lsqnonlin", "fminunc", "fminsearch"))
                        @test same(JC.csn_quantile(0.3, u.mu, u.Sigma, u.Gamma, [0.0], ones(1, 1), f, o), [s["q"][a, b]], 1e-5)
                    end
                end
            end
        end
    end
end

@testset "moments of the specification" begin
    for value in (-0.99, -0.3, 0.6, 0.995)                       # mean zero, the given variance and the given skewness
        u = JC.csn_update_specification(fill(0.49, 1, 1), [1.0 1.0 1.0 value])
        @test abs(JC.csn_mean(u.mu, u.Sigma, u.Gamma, u.nu, u.Delta)[1]) < 1e-15
        @test JC.csn_variance(u.Sigma, u.Gamma, u.nu, u.Delta)[1] ≈ 0.49 rtol = 1e-13
        x = vec(JC.rand_multivariate_csn(200000, u, JC.OctaveRNG(1)))
        m = sum(x) / length(x); s2 = sum(abs2, x .- m) / length(x)
        @test sum((x .- m) .^ 3) / length(x) / s2^1.5 ≈ value atol = 0.03
    end
    @test JC.SKEW_BOUND ≈ 0.9952717 atol = 1e-7
    msg(f) = try f(); "" catch e; sprint(showerror, e) end
    @test occursin("beyond the bound", msg(() -> JC.csn_update_specification(ones(1, 1), [1.0 1.0 1.0 0.9953])))
    @test occursin("cannot be correlated", msg(() -> JC.csn_update_specification([1.0 0.1; 0.1 1.0], [1.0 1.0 1.0 0.5])))
    @test occursin("co-skewness", msg(() -> JC.csn_update_specification(Matrix(1.0I, 2, 2), [1.0 1.0 2.0 0.5])))
end

@testset "mvncdf: the scaling of Octave's package (skew-mvncdf-scaling)" begin
    S3, S4 = 0.5 * Matrix(1.0I, 3, 3) .+ 0.5, Matrix(1.0I, 4, 4) .+ 1e-12 .* (1 .- Matrix(1.0I, 4, 4))
    phi4 = 0.8413447460685429^4
    with_logger(NullLogger()) do
        for (rep, three, four) in ((true, 0.164975, 0.912), (false, 0.25, phi4))
            @test JC.csn_mvncdf(zeros(3), zeros(3), S3; replicate=rep) ≈ three atol = 1e-6
            @test JC.csn_mvncdf(ones(4), zeros(4), S4; rng=JC.OctaveRNG(0), replicate=rep) ≈ four atol = 1e-3
        end
    end
end

# ------------------------------------------------------------------------------------------------ the filter
function sk_system(seed; n=6, ne=3, pp=2, smpl=30)
    rng = MersenneTwister(seed)
    u(a, b, d...) = a .+ (b - a) .* rand(rng, d...)
    T = randn(rng, n, n) * 0.3
    T[:, 1] .= 0
    T .*= min(1.0, 0.9 / maximum(abs, eigvals(T)))
    R = randn(rng, n, ne)
    s = u(-0.99, 0.99, ne)
    csn = JC.csn_update_specification(Matrix(Diagonal(u(0.2, 2, ne))), hcat(1.0:ne, 1.0:ne, 1.0:ne, s))
    Q = Matrix(Diagonal(u(0.2, 2, ne)))
    P = Matrix(1.0I, n, n)
    for _ in 1:300; P = T * P * T' + R * Q * R'; end
    H = 0.1 * Matrix(1.0I, pp, pp)
    pp == 3 && (H[1, 3] = H[3, 1] = 0.04)
    randn(rng, pp, smpl), zeros(n), (P + P') / 2, T, R, [5, 2, 4][1:pp], csn, H
end
sk_filter(a...; kw...) = JC.skewed_kalman_filter(a...; kw...)

@testset "the compiled recursion is the m-file's steps, $(exact ? "Octave" : "default") mode" for exact in (true, false)
    exactly(exact) do
        for kw in ((;), (; prune_tol=0.0), (; prune_tol=0.2, rescale=true), (; presample=5), (; predicted=true)), seed in 0:3, gaps in (false, true)
            args = sk_system(seed; pp=2 + seed % 2)
            Y = args[1]
            if gaps
                Y[rand(MersenneTwister(seed), size(Y)...) .< 0.3] .= NaN
                Y[:, [1, 8, 9, end]] .= NaN
                seed == 2 && (Y[2, :] .= NaN)
            end
            a, b = sk_filter(args...; kw...), sk_filter(args...; steps=true, kw...)
            @test isfinite(a[1])
            @test exact ? isequal(a, b) : isapprox(a[2], b[2]; rtol=1e-10, atol=1e-9)
        end
        Y, a, P, T, R, z, csn, H = sk_system(0)
        @test sk_filter(Y, a, P * 0, T, R * 0 + 1e-9 * Matrix(1.0I, 6, 6)[:, 1:3], z, csn, H * 0)[1] == Inf
        # without skewness: the ordinary filter
        Q = Matrix(Diagonal([0.5, 1.0, 2.0]))
        g = JC.csn_update_specification(Q, zeros(0, 4))
        QQ = R * Q * R'
        @test sk_filter(Y, a, P, T, R, z, g, H)[1] ≈ JC.kalman_filter(Y, a, T * P * T' + QQ, T, QQ, H, z)[1] rtol = 1e-6
    end
end

@testset "skewed_kalman_mvnlogcdf = 'mvncdf' (skew-mvncdf-columns)" begin
    args = sk_system(2; smpl=6)
    with_logger(NullLogger()) do
        a = sk_filter(args...; prune_tol=0.15)[1]
        b = sk_filter(args...; prune_tol=0.15, mvnlogcdf="mvncdf", rng=JC.OctaveRNG(0))[1]
        @test abs(a - b) < 0.05 && a != b
        @test sk_filter(args...; prune_tol=0.15, mvnlogcdf="mvncdf", replicate=true)[1] == Inf
    end
end

"x(t) = rho x(t-1) + e(t), y(t) = c x(t) + noise, by integration over a grid: log likelihood, posterior means of x(0) .. x(T) and of the shocks."
function grid_posterior(Y, rho, sd, skew, c, h, P0; n=1601, top=16.0)
    u = JC.csn_update_specification(fill(sd^2, 1, 1), [1.0 1.0 1.0 skew])
    x = range(-top, top; length=n)
    d = step(x)
    pdf(z, s) = exp(-z^2 / 2s^2) / sqrt(2pi) / s
    cdf(z) = JC._gerfc(-z / sqrt(2)) / 2
    w, g = sqrt(u.Sigma[1]), u.Gamma[1]
    E = [xi - rho * xj for xi in x, xj in x]
    K = [2 * pdf(e - u.mu[1], w) * cdf(g * (e - u.mu[1])) * d for e in E]
    seen = [[prod(isnan(Y[i, t]) ? 1.0 : pdf(Y[i, t] - c[i] * xi, sqrt(h)) for i in 1:2) for xi in x] for t in axes(Y, 2)]
    fwd = [[pdf(xi, sqrt(P0)) for xi in x]]
    bwd = [ones(n)]
    for like in seen; push!(fwd, like .* (K * fwd[end])); end
    for like in reverse(seen); pushfirst!(bwd, K' * (like .* bwd[1])); end
    total = sum(fwd[end]) * d
    log(total), [sum(x .* a .* b) * d / total for (a, b) in zip(fwd, bwd)],
    [sum((E .* K) .* (seen[t] .* bwd[t+1]) .* fwd[t]') * d / total for t in eachindex(seen)]
end

@testset "skewed shocks with missing data against integration: $(name)" for (name, gaps) in (("complete", []), ("one value", [(2, 2)]), ("a period", [(1, 2), (2, 2)]),
        ("first period", [(1, 1), (2, 1)]), ("a series", [(2, 1), (2, 2), (2, 3)]))
    # exact with exact distribution functions (mvncdf), to 0.03 with the approximation of Mendell and Elston
    Y = [2.65 -0.74 0.55; -0.59 0.12 -0.45]
    for (i, j) in gaps; Y[i, j] = NaN; end
    rho, sd, h, skew = 0.8, 1.1, 0.3, 0.9
    P0 = sd^2 / (1 - rho^2)
    lik, states, shocks = grid_posterior(Y, rho, sd, skew, (1.0, 0.5), h, P0)
    args = (Y, zeros(2), P0 * [1 0.5; 0.5 0.25], [rho 0; 0.5rho 0], reshape([1.0, 0.5], 2, 1), [1, 2], JC.csn_update_specification(fill(sd^2, 1, 1), [1.0 1.0 1.0 skew]), h * Matrix(1.0I, 2, 2))
    with_logger(NullLogger()) do
        for (f, tol) in (("mvncdf", 1e-5), ("gaussian_log_mvncdf_mendell_elston", 0.03))
            @test -sk_filter(args...; prune_tol=1e-9, mvnlogcdf=f)[1] ≈ lik atol = tol
            @test -sk_filter(args...; prune_tol=1e-9, mvnlogcdf=f, transform=true)[1] ≈ lik atol = tol
            a, eps, eta, a0 = JC.skewed_kalman_smoother(args...; prune_tol=1e-9, mvnlogcdf=f)
            @test maximum(abs, vcat(a0[1], a[1, :]) .- states) < tol
            @test maximum(abs, eta[1, :] .- shocks) < tol
            @test isnan.(eps) == isnan.(Y)
        end
    end
end

# ------------------------------------------------------------------------------------------------ .mod files
const SK_CASES = sort(unique(first.(split.(collect(keys(SK_EXPECTED)), "|"))))
# computed with other operations than Octave's: equal to rounding only
const SK_ROUNDED = ("variance_decomposition", "posterior.metropolis.Variance", "posterior_median", "posterior_deciles", "shock_decomposition")

@testset "as Dynare, bit for bit in Octave mode: $case" for case in SK_CASES
    ws = sk_run(case; exact=true, rep=true)
    @test length(sk_wanted(case)) > 3
    @test sk_bad(ws, case, (k, w, v) -> any(startswith(k, r) for r in SK_ROUNDED) ? near(w, v; rtol=1e-12, atol=1e-14) : isequal(w, v)) == String[]
end

@testset "default mode: $case" for case in ("sksim", "sksim2", "lpre", "mc1", "estpre", "nlo2")
    ws = sk_run(case)
    corrected(k) = any(startswith(k, r) for r in ("posterior.metropolis.Variance", "posterior_variance", "posterior_std."))        # a corrected Dynare bug
    # smoothed values depend on rounding (docs/SKEWED_SHOCKS.md): within the error of the pruning
    @test sk_bad(ws, case, (k, w, v) -> corrected(k) || (t = occursin("Smooth", k) ? 5e-2 : 1e-7; near(w, v; rtol=t, atol=t))) == String[]
end

const SK_HEAD = split(read(joinpath(SK, "eststd.mod"), String), "estimated_params;")[1]
const SK_GAUSS = join(filter(l -> !startswith(l, "skew"), split(SK_HEAD, "\n")), "\n")
const SK_EST = "estimated_params; stderr eta_e, 0.021228, 0, 10; skew eta_r, 0.8128; end;\n"
sk_call(more; file="post1980", n=15) = "estimation(datafile='ireland2004_$file.csv',mode_compute=0,nobs=$n,cova_compute=0,nograph$more);\n"

@testset "refusals" begin
    for o in ("smoother_redux", "smoothed_state_uncertainty", "forecast=3", "filter_covariance", "filter_decomposition", "filtered_vars", "heteroskedastic_filter")
        @test occursin("pruned skewed Kalman filter is not yet compatible with the $(split(o, "=")[1]) option", sk_message(SK_HEAD * SK_EST * sk_call(",kalman_algo=5," * o)))
    end
    @test occursin("Skewed shocks have been declared", sk_message(SK_HEAD * SK_EST * sk_call("")))
    @test occursin("Skewness parameters have been declared", sk_message(SK_GAUSS * SK_EST * sk_call("")))
    @test occursin("Skewed shocks have been declared", sk_message(SK_HEAD * "identification;"))
    @test occursin("analytic derivation is incompatible", sk_message(SK_HEAD * "identification(kalman_algo=5);"))
    @test occursin("skewness of a shock is not among", sk_message(SK_GAUSS * SK_EST * "identification(kalman_algo=5,order=2);"))
    @test occursin("filtered_vars", sk_message(SK_HEAD * "estimated_params; OMEGA,,,,beta_pdf,0.15,0.05; end; sensitivity(kalman_algo=5,Nsam=16);"))
    @test occursin("requires Diffuse filter", sk_message(SK_HEAD * SK_EST * sk_call(",kalman_algo=5,diffuse_filter")))
    @test occursin("0.995272", sk_message(SK_HEAD * "set_shock_skew_value('eta_a', 1.1);\nstoch_simul(order=1,irf=0) xhat;"))
    @test occursin("no member 'csn'", sk_message(SK_HEAD * "calib_smoother(datafile='ireland2004_post1980.csv',kalman_algo=5,nobs=9);"; rep=true))
    @test occursin("cannot be correlated", sk_message(SK_HEAD * "shocks; corr eta_a, eta_e = 0.2; end;" * SK_EST * sk_call(",kalman_algo=5")))
    # Octave's mvncdf stops on the filter's column vectors, so that every draw is rejected
    @test occursin("became singular", sk_message(SK_HEAD * SK_EST * sk_call(",kalman_algo=5,skewed_kalman_mvnlogcdf='mvncdf'"); rep=true))
    @test occursin("the possible values are", sk_message(SK_HEAD * SK_EST * sk_call(",kalman_algo=5,skewed_kalman_mvnlogcdf='foo'")))
    @test occursin("doesn't exist", sk_message(SK_HEAD * "set_shock_skew_value('nope', 0.1);"))
end

@testset "the table of skewness coefficients (skew-overwrite-keeps-skewness)" begin
    text = SK_HEAD * "set_shock_skew_value('eta_r','eta_a','eta_e',0.5); a = get_shock_skew_by_name('eta_e','eta_r','eta_a'); " *
           "b = get_shock_skew_by_name('eta_a'); set_shock_skew_value('eta_z',0);\nshocks(overwrite); var eta_a = 1; skew eta_e = 0.1; end;"
    ws, ids = sk_warned("tab"; text=text, rep=true)
    @test ws.M_.Skew_e == [1 1 1 -0.1948; 4 4 4 0.8128; 1 2 4 0.5; 2 2 2 0.1]
    @test ws.vars["a"] == 0.5 && ws.vars["b"] == -0.1948 && "skew-overwrite-keeps-skewness" in ids
    ws, ids = sk_warned("tab"; text=text)
    @test ws.M_.Skew_e == [2 2 2 0.1] && "skew-overwrite-keeps-skewness" in ids
    all_ = "shocks(overwrite); var eta_a = 1; skew eta_a = 0.1; skew eta_r = 0.2; skew eta_e = 0.1; skew eta_z = 0; end;\n"
    @test !("skew-overwrite-keeps-skewness" in sk_warned("tab"; text=SK_HEAD * all_)[2])
end

@testset "csn_* functions in MATLAB lines" begin
    ws = sk_run("lines"; text=SK_HEAD * """csn = csn_update_specification(M_.Sigma_e, M_.Skew_e);
q = csn_quantile(0.16, csn.mu_e(4,1), csn.Sigma_e(4,4), csn.Gamma_e(4,4), 0, 1, 'mvncdf');
m = csn_mean(csn.mu_e(4,1), csn.Sigma_e(4,4), csn.Gamma_e(4,4), 0, 1, 'mvncdf');
v = csn_variance(csn.Sigma_e(4,4), csn.Gamma_e(4,4), 0, 1, 'mvncdf');
x = rand_multivariate_csn(5, csn.mu_e, csn.Sigma_e, csn.Gamma_e, csn.nu_e, csn.Delta_e);
k = csn_mean([0;0;0], eye(3), eye(3), [0;0;0], eye(3), 'mvncdf');
""")
    v = ws.vars
    @test only(v["q"]) ≈ -0.273 atol = 1e-3
    @test abs(only(v["m"])) < 1e-15 && only(v["v"]) ≈ 0.28384^2 && size(v["x"]) == (4, 5)
    @test vec(v["k"]) ≈ fill(1 / sqrt(pi), 3) atol = 1e-6        # independent: E[x | x + e > 0] = 1/sqrt(pi)
end

sk_shocks(ws) = reduce(hcat, [vec(ws.oo_.SmoothedShocks[k]) for k in ("eta_a", "eta_e", "eta_z", "eta_r")])

@testset "calib_smoother takes the current skewness (skew-calib-smoother-stale)" begin
    calib = "calib_smoother(datafile='ireland2004_post1980.csv',kalman_algo=5,nobs=15);\n"
    first_, change = "stoch_simul(order=1,irf=0,periods=120,nomoments,nograph) xhat;\n", "set_shock_skew_value('eta_r',-0.5);\n"
    want = sk_shocks(sk_run("want"; text=SK_HEAD * change * sk_call(",kalman_algo=5,smoother")))
    old = sk_shocks(sk_run("old"; text=SK_HEAD * calib))
    new, ids = sk_warned("new"; text=SK_HEAD * first_ * change * calib)
    @test sk_shocks(new) ≈ want atol = 1e-12
    @test "skew-calib-smoother-stale" in ids
    asd, ids = sk_warned("asd"; text=SK_HEAD * first_ * change * calib, rep=true)
    @test maximum(abs, sk_shocks(asd) - old) < 5e-2 && "skew-calib-smoother-stale" in ids
    @test maximum(abs, want - old) > 0.1
end

@testset "missing observations (skew-missing-data)" begin
    text = SK_HEAD * SK_EST * sk_call(",kalman_algo=5,smoother"; file="miss")
    d, ids = sk_warned("asd"; text=text, rep=true)
    @test all(isnan, sk_shocks(d)) && "skew-missing-data" in ids
    c, ids = sk_warned("cor"; text=text)
    @test all(isfinite, sk_shocks(c)) && "skew-missing-data" in ids
    ll(ws, algo) = with_logger(() -> (e = Estimation(ws.model; statement=0, data=joinpath(SK, "ireland2004_miss.csv"), nobs=15, kalman_algo=algo); JDyn.log_likelihood(e, e.x0)), NullLogger())
    g = sk_run("g"; text=SK_GAUSS * replace(SK_EST, "skew eta_r, 0.8128;" => "") * sk_call(""; file="miss"))
    @test ll(d, 5) ≈ ll(g, 1) atol = 1e-6                        # Dynare: the likelihood of normal shocks
    @test abs(ll(c, 5) - ll(d, 5)) > 0.1
end

@testset "without skewness: the ordinary filter and smoother (skew-lik-init-double-prediction)" begin
    run1 = sk_run("one"; text=SK_GAUSS * "estimated_params; OMEGA, 0.15356, 0, 1; end;\n" * sk_call("")).model
    run5 = sk_run("five"; text=SK_GAUSS * "estimated_params; OMEGA, 0.15356, 0, 1; skew eta_r, 0; end;\n" * sk_call(",kalman_algo=5")).model
    raw = [parse.(Float64, split(l, ",")) for l in readlines(joinpath(SK, "ireland2004_post1980.csv"))[2:31]]
    names = split(readline(joinpath(SK, "ireland2004_post1980.csv")), ",")
    X = Float64[raw[t][findfirst(==(v), strip.(names))] for t in 1:30, v in run1.varobs]
    gaps = copy(X); gaps[[1, 10, 11, 12, 30], :] .= NaN; gaps[5, 2] = NaN; gaps[16:20, 3] .= NaN
    with_logger(NullLogger()) do
        for data in (X, gaps), init in ((;), (; lik_init=2), (; lik_init=2, Harvey_scale_factor=0.0), (; lik_init=4), (; lik_init=5))
            e1 = Estimation(run1; statement=0, data=data, nobs=30, kalman_algo=1, riccati_tol=1e-15, init...)
            e5 = Estimation(run5; statement=0, data=data, nobs=30, kalman_algo=5, init...)
            big = haskey(init, :lik_init) && init.lik_init == 2 && !haskey(init, :Harvey_scale_factor)
            @test startswith(e5.names[1], "skew")
            @test JDyn.log_likelihood(e5, [0.0, 0.15356]) ≈ JDyn.log_likelihood(e1, [0.15356]) atol = (big ? 1e-4 : 1e-9)
            a, b = (JDyn.smooth(run1, data; nobs=30, kalman_algo=k, init...) for k in (1, 5))
            # lik_init=2: the skew smoother inverts the prediction's covariance matrix, which is badly conditioned with this large initial variance. Its largest error against the
            # exact shocks (next test set) is 4e-5 to 1.8e-4 on shocks of up to 9.6, depending on the processor's BLAS kernels; hence 1e-3 (agreed with Jacob, 29 Dec 2026)
            for f in (:SmoothedVariables, :SmoothedShocks), (k, v) in getfield(a, f)
                @test maximum(abs, getfield(b, f)[k] - v) < (big ? 1e-3 : 1e-9)
            end
        end
    end
    # with replicate_dynare_bugs the numbers of Octave for kalman_algo 1 and 5
    for (init, ordinary, dynare_) in (("2", 183.16, 187.18), ("4", 151.90, 186.69)), (rep, value) in ((true, dynare_), (false, ordinary))
        ws, ids = sk_warned("ini"; rep=rep, text=SK_GAUSS * "estimated_params; OMEGA, 0.15356, 0, 1; end;\n" *
                            replace(sk_call(",kalman_algo=5,lik_init=$init"; n=20), "mode_compute=0" => "mode_compute=8,optim=('MaxFunEvals',1,'MaxIter',1)"))
        @test only(ws.oo_.posterior.optimization.log_density) ≈ value atol = 0.006
        @test "skew-lik-init-double-prediction" in ids
    end
end

# Dynare 7.2 under Octave 8.4 with lik_init=2 (30 periods, the ordinary and the skewed smoother, without and with skewness), and the exact smoothed shocks of periods 2 to 30
# without skewness: the conditional expectation E[shocks | data] of the linear model, solved with 60 digits (`truth`: eta_a, eta_e, eta_z, eta_r)
@testset "large initial variance (lik_init=2): Dynare's bits, and the exact shocks" begin
    R = matread(joinpath(SK, "large_initial_variance.mat"))
    call(k) = "estimated_params; OMEGA, 0.15356, 0, 1; end;\n" * sk_call(",kalman_algo=$k,lik_init=2,consider_all_endogenous,smoother"; n=30)
    for (name, head, algo) in (("k1i2g", SK_GAUSS, 1), ("k5i2g", SK_GAUSS, 5), ("k5i2s", SK_HEAD, 5))
        ws = sk_run(name; text=head * "\n" * call(algo), exact=true, rep=true)
        for (tag, field) in (("sh", "SmoothedShocks"), ("va", "SmoothedVariables"))
            keys_ = [k for k in keys(R) if startswith(k, "$(name)_$(tag)_")]
            @test length(keys_) == (tag == "sh" ? 4 : 8)
            @test all(k -> vec(Float64.(ws.oo_[field][split(k, "_$(tag)_")[2]])) == vec(R[k]), keys_)
        end
    end
    ws = sk_run("exact"; text=SK_GAUSS * call(1))
    @test maximum(abs, sk_shocks(ws)[2:30, :] - R["truth"]) < 1e-6              # the ordinary smoother: 1e-8 to 5e-8 with five sets of BLAS kernels
    ws = sk_run("exact5"; text=SK_GAUSS * call(5))
    @test maximum(abs, sk_shocks(ws)[2:30, :] - R["truth"]) < 1e-3              # the skewed smoother, corrected (default mode)
end

@testset "filter_initial_state (skew-filter-initial-state)" begin
    text = SK_GAUSS * "\nfilter_initial_state; rhat(0)=0.01; yhat(0)=0.02; end;\nestimated_params; OMEGA, 0.15356, 0, 1; end;\n" * sk_call(""; n=20)
    for rep in (true, false)
        m = sk_run("fis"; text=text, rep=rep).model
        a, b = (with_logger(() -> JDyn.log_likelihood(Estimation(m; statement=0, data=joinpath(SK, "ireland2004_post1980.csv"), nobs=20, kalman_algo=k), [0.15356]), NullLogger()) for k in (1, 5))
        @test rep ? abs(a - b) > 1 : abs(a - b) < 1e-5
    end
end

@testset "the smoother does not depend on rounding (skew-smoother-rounding)" begin
    text = replace(read(joinpath(SK, "eststd.mod"), String), "nobs=20" => "nobs=60")
    gap(rep) = maximum(abs, sk_shocks(sk_run("rnd"; text=text, exact=true, rep=rep)) - sk_shocks(sk_run("rnd"; text=text, rep=rep)))
    @test gap(false) < 1e-9
    @test gap(true) > 1e-6
end

@testset "estimated skewness: bounds, names, maximum likelihood" begin
    ws = sk_run("ml"; text=SK_HEAD * SK_EST * replace(sk_call(",kalman_algo=5"; file="miss"), "mode_compute=0" => "mode_compute=8", "cova_compute=0" => "cova_compute=1"))
    @test haskey(ws.oo_.mle_mode.shocks_skew, "eta_r") && haskey(ws.oo_.mle_std_at_mode.shocks_skew, "eta_r")      # NaN: the mode is at the bound
    e = with_logger(() -> Estimation(ws.model; statement=0, data=joinpath(SK, "ireland2004_miss.csv"), nobs=15, kalman_algo=5), NullLogger())
    @test e.names == ["stderr eta_e", "skew eta_r"] && JDyn.dynare_parameter_name(e, 2) == "SKEW_eta_r"
    @test abs(e.ub[2]) <= JC.SKEW_BOUND && abs(e.lb[2]) <= JC.SKEW_BOUND
    start = sk_run("st"; text=SK_HEAD * SK_EST * sk_call(",kalman_algo=5"; file="miss"))
    @test -only(ws.oo_.posterior.optimization.log_density) < 0
    @test ws.M_.Skew_e[end, 1:3] == [4, 4, 4] && haskey(ws.M_, "csn")
end

@testset "trace plots and autocorrelations of the draws of a skewness coefficient" begin
    lines = """
options_.TeX=1; generate_trace_plots(1);
trace_plot(options_,M_,estim_params_,'StructuralShock',1,'eta_r','eta_r','eta_r');
mh_autocorrelation_function(options_,M_,estim_params_,'StructuralShock',1,'eta_r','eta_r','eta_r');
trace_plot(options_,M_,estim_params_,'StructuralShock',1,'eta_a','eta_a','eta_a');
"""
    text = replace(read(joinpath(SK, "estbay.mod"), String), "mode_compute=0," => "mode_compute=4,mh_replic=60,mh_nblocks=1,mh_jscale=0.1,nodiagnostic,plot_priors=0,",
                   r"write_latex_prior_table;.*"s => lines, "skew eta_z,,,,uniform_pdf,,,-1,1;" => "skew eta_r, 0.5,,, beta_pdf, 0, 0.4, -1, 1;",
                   "skew eta_a, , , , beta_pdf, 0, 0.4, -1, 1;" => "", ",cova_compute=0,nograph,consider_all_endogenous,smoother" => "")
    ws = sk_run("tr"; text=text, plots=true)
    files = basename.(ws.state[:figure_files])
    @test all(in(files), ["TracePlot_Posterior_blck_1.svg", "TracePlot_SKEW_eta_r_blck_1.svg", "TracePlot_SE_eta_r_blck_1.svg", "MH_Autocorrelation_SKEW_eta_r.svg"])
    @test !any(contains("eta_a"), files)                                                  # not estimated: Dynare's message, no figure
    tex = read(joinpath(dirname(ws.state[:figure_files][end]), "tr_TracePlot_SKEW_eta_r_blck_1.tex"), String)
    @test occursin("Trace plot for the skewness coefficient of structural shock", tex)
    @test occursin("co-skewness parameters", sk_message(replace(text, "'eta_a','eta_a','eta_a'" => "'eta_r','eta_e','eta_r'")))
end

@testset "a warning where the skewness does not count" begin
    text = """var x z junk; varexo e; parameters rho; rho=0.5;
model; x=rho*x(-1)+e; z=x+0.7*x^2; junk=0.9*junk(+1); end; steady_state_model; x=0; z=0; junk=0; end;
shocks; var e; stderr 0.8; skew e=0.9; end; stoch_simul(order=2,pruning,irf=0,nograph); """
    d = mktempdir(); write(joinpath(d, "w.mod"), text)
    @test_logs (:warn, r"theoretical moments at order 2: the skewness") match_mode = :any redirect_stdout(() -> dynare(joinpath(d, "w.mod")), devnull)
end
