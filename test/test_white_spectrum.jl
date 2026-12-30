# The spectrum of the pruned solution at order 3 (criterion of identification). Dynare takes the innovations of the state space as uncorrelated with the lagged state, which they are not
# at order 3 (bug `pruned-order3-spectrum`, after pydyn's tests/test_white_spectrum.py): corrected, the spectrum integrates to the variance and has the autocovariances as Fourier coefficients.
using Test; include("common.jl")
using LinearAlgebra, Logging, MAT, Random
const WS = JDyn.JDynCore

"Symmetric random rules of `nx` states and one other variable, `nu` shocks."
function ws_rules(seed; nx=2, nu=2)
    r = MersenneTwister(seed); n = nx + 1
    function sym(kind)
        dims = Tuple(k == 'x' ? nx : nu for k in kind); t = 0.1 .* randn(r, dims..., n); k = length(dims); o = zero(t); c = 0
        for p in (((1,),), ((1, 2), (2, 1)), ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)))[k]
            all(i -> kind[i] == kind[p[i]], 1:k) || continue
            o .+= permutedims(t, (p..., k + 1)); c += 1
        end
        permutedims(reshape(o ./ c, :, n))
    end
    g = Dict{String,Matrix{Float64}}(k => sym(replace(k[3:end], "ss" => "")) for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"))
    g["ghs2"] = 0.1 .* randn(r, n, 1)
    g["ghx"][1:nx, :] = [0.7 0.1; 0.0 0.5][1:nx, 1:nx]
    g
end
ws_dr(g) = (n = size(g["ghx"], 1); merge(Dict{String,Any}(g), Dict{String,Any}("ys" => zeros(n), "order_var" => collect(1:n))))
ws_system(g, S, ix, iy, nlags; kw...) = with_logger(() -> WS.pruned_system(ws_dr(g), S, ix, iy, 3, nlags, WS._pruned_options(); system=true, kw...), NullLogger())
"The autocovariances of lags 0 to `lags` from the spectral density at `n` points."
function ws_fourier(r, n, lags)
    A, B, C, D, V = (r[k] for k in (:A, :B, :C, :D, :Varinov)); F = [zeros(size(C, 1), size(C, 1)) for _ in 0:lags]
    for j in 0:n-1
        w = 2π * j / n; T = D + C * ((exp(im * w) * I - A) \ B); f = T * V * T' ./ n
        for k in 0:lags; F[k+1] .+= real.(exp(im * w * k) .* f); end
    end
    F
end

@testset "the spectrum has the autocovariances as Fourier coefficients" begin
    S = [0.5 0.1; 0.1 0.4]; g = ws_rules(1)
    r = ws_system(g, S, [1, 2], [1, 3], 4; white=true); big = maximum(abs, r[:Var_y])
    for (a, b) in zip(ws_fourier(r, 1024, 4), [[r[:Var_y]]; r[:Var_yi]]); @test maximum(abs, a - b) < 1e-12 * big; end
    d = ws_system(g, S, [1, 2], [1, 3], 4)
    @test maximum(abs, ws_fourier(d, 1024, 0)[1] ./ d[:Var_y] .- 1) > 1e-3
    @test all(k -> d[k] == r[k], (:Var_y, :Var_yi, :E_y, :B, :D))                   # only the matrices of the state space change
    # y = 1 + x + x^2/2 + x^3/6 with x = 0.9 x(-1) + e: the autocovariances are known without a state space
    a = 0.9; h = Dict{String,Matrix{Float64}}(k => zeros(2, 1) for k in keys(g))
    h["ghx"] .= a; h["ghu"] .= 1.0
    for (k, v) in (("ghxx", a^2), ("ghxu", a), ("ghuu", 1.0), ("ghxxx", a^3), ("ghxxu", a^2), ("ghxuu", a), ("ghuuu", 1.0)); h[k][2] = v; end
    s2 = 0.04 / (1 - a^2)
    got = ws_fourier(ws_system(h, fill(0.04, 1, 1), [1], [2], 4; white=true), 2048, 4)
    for k in 0:4; q = s2 * a^k; @test got[k+1][1] ≈ (1 + s2 / 2)^2 * q + q^2 / 2 + q^3 / 6 rtol = 1e-12; end
end

@testset "derivatives of the state space with white innovations" begin
    g, dg, S, dS = ws_rules(1), ws_rules(2), [0.5 0.1; 0.1 0.4], [0.3 0.05; 0.05 0.0]
    # parameter 1 moves the covariance of the shocks, parameter 2 the rules
    derivs = Dict{Symbol,Any}(Symbol("d", k) => cat(zero(v), dg[k]; dims=3) for (k, v) in g)
    merge!(derivs, Dict{Symbol,Any}(:dSigma_e => cat(dS, zero(dS); dims=3), :dYssfull => zeros(3, 2), :n_shock_params => 1))
    r = ws_system(g, S, [1, 2], [1, 3], 2; derivs=derivs, white=true)
    h = 1e-6
    for p in 1:2
        up, down = (ws_system(Dict(k => v + s * h * (p == 2) * dg[k] for (k, v) in g), S + s * h * (p == 1) * dS, [1, 2], [1, 3], 0; white=true) for s in (1, -1))
        for k in (:A, :B, :C, :D, :Varinov)
            d = r[Symbol("d", k)]
            @test maximum(abs, d[:, :, p] - (up[k] - down[k]) ./ 2h) < 1e-7 * max(1, maximum(abs, d))
        end
    end
end

const WS_ZERO = """
var x y z; varexo e w; parameters rho m; rho = 0.8; m = 0;
model; x = rho*x(-1) + e; y = x(-1) + m*x(-1)*e^2 + w; z = 0.5*z(+1) + x; end;
steady_state_model; x = 0; y = 0; z = 0; end;
shocks; var e; stderr 0.5; var w; stderr 0.3; end;
varobs x y;
estimated_params; rho, 0.8, normal_pdf, 0.8, 0.05; m, 0, normal_pdf, 0, 0.2; stderr e, 0.5, inv_gamma_pdf, 0.5, 2; stderr w, 0.3, inv_gamma_pdf, 0.3, 2; end;
steady;
identification(order=3, parameter_set=calibration, grid_nbr=50);
"""
@testset "the rank can change (replicate = $rep)" for (rep, rank) in ((true, 3), (false, 4))
    # `m` moves the mean response to x(-1) by m*var(e). Dynare's spectrum does not see it at m = 0 ("m is not identified!"), its moments criterion does.
    d = mktempdir(); write(joinpath(d, "zero.mod"), WS_ZERO); log = Test.TestLogger()
    with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "zero.mod"); plots=false, replicate_dynare_bugs=rep), devnull), log)
    f = matread(joinpath(d, "zero", "identification", "zero_identif.mat"))
    @test f["ide_moments_point"]["rank"] == 4 && f["ide_spectrum_point"]["rank"] == rank
    @test any(l -> occursin("pruned-order3-spectrum", string(l.message)), log.logs)
end
