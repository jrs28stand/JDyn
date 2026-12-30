# Jacob's rulings of 30 December 2026: heteroskedastic-first-period, redux-filter-initial-state, the online sampler's warning about too few effective particles.
# Corrected: against the joint normal distribution of the states, the shocks and the data, by linear algebra in BigFloat, and against Dynare's smoother without
# smoother_redux. Dynare's numbers (replicate_dynare_bugs): ref_rulings30d/ref.mat, Dynare 7.2 under Octave 8.4 (ref_rulings30d/make_refs.py writes the .mod files).
using Test, Logging, LinearAlgebra
isdefined(@__MODULE__, :REF) || include("common.jl")
const R30 = joinpath(@__DIR__, "ref_rulings30d")
const O30 = matread(joinpath(R30, "ref.mat"))
silent30(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
"`f()` and the ids of the bugs it warns about."
function ids30(f)
    JDyn.JDynCore.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, [String(r.kwargs[:dynare_bug]) for r in l.logs if r.group == :dynare_bug]
end
const HET30 = "heteroskedastic_shocks; var e; periods 1, 6:7; scales 6, 0.3; var u; periods 1, 9; values 2.5, 0.1; end;\n"
const FIS30 = "filter_initial_state; q(0)=3; x(0)=-1; end;\n"
function text30(; rho=0.9, corr=false, het=HET30, fis="", edits=())
    s = """
    var x q z y1 s y2; varexo e u; varobs y1 y2; parameters a; a=0.5;
    model(linear); q=e; x=$rho*x(-1)+u+a*q(-1); z=q(-1)+0.2*x(-1); y1=x+q; s=x-q+0.3*u; y2=x-0.4*q; end;
    shocks; var e; stderr 0.8; var u; stderr 1; var y1; stderr 0.5; var y2; stderr 0.4; $(corr ? "corr y1, y2 = 0.4;" : "") end;
    estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
    """ * het * fis
    isempty(edits) ? s : replace(s, edits...)
end
data30(f="dfull") = (t = read(joinpath(R30, f * ".m"), String);
    col(v) = [parse(Float64, x) for x in split(match(Regex(v * "=\\[(.*?)\\]", "s"), t)[1], ';')]; hcat(col("y1"), col("y2")))
"Estimation of the small model; `kw`: estimation options."
function est30(; data=data30(), replicate=false, rho=0.9, corr=false, het=HET30, fis="", edits=(), kw...)
    m = build(text30(; rho, corr, het, fis, edits))
    replicate && (m.matlab_options["replicate_dynare_bugs"] = true)
    m, silent30(() -> JDyn.Estimation(m; data=data, order=1, mode_compute=0, mh_replic=0, heteroskedastic_filter=!isempty(het), kw...))
end
"Likelihood, smoother and the ids of the bugs reached."
function run30(; smoother=(;), kw...)
    m, est = est30(; kw...)
    rep = get(kw, :replicate, false)
    ll, i1 = ids30(() -> JDyn.log_likelihood(est, est.x0))
    s, i2 = ids30(() -> JDyn.smooth(m, get(kw, :data, data30()); estimation=est, theta=est.x0, replicate_dynare_bugs=rep, smoother...))
    (m=m, est=est, ll=ll, s=s, ids=(i1, i2))
end

"""
The exact answer. `P0`, `a0`: covariance and mean of the state of period 0; or `P1`: the covariance of the first prediction with the ordinary variances `Q`. `Qs[t]`:
the shocks' covariance matrix of period t. Returns the log likelihood and the smoothed states and shocks, and the updated states.
"""
function exact30(G, Hs, Z, Q, Qs, H, Y; P0=nothing, a0=zeros(size(G, 1)), P1=nothing, skip=0)
    n, r, T = size(Hs)..., size(Y, 2)
    B(x) = BigFloat.(x)
    # everything is linear in (state of period 0 or the part of the first state that the first shocks do not explain, shocks); measurement errors are added to the data
    N = n + r * T
    S = zeros(BigFloat, N, N)
    S[1:n, 1:n] = P1 === nothing ? B(P0) : B(P1) - B(Hs) * B(Q) * B(Hs)'
    for t in 1:T; k = n+(t-1)*r+1:n+t*r; S[k, k] = B(Qs[t]); end
    A = Matrix{BigFloat}[]; mu = Vector{BigFloat}[]
    X = zeros(BigFloat, n, N); X[1:n, 1:n] = Matrix{BigFloat}(I, n, n); c = B(a0)
    for t in 1:T
        (t == 1 && P1 !== nothing) || (X = B(G) * X)
        c = B(G) * c
        X[:, n+(t-1)*r+1:n+t*r] += B(Hs)
        push!(A, copy(X)); push!(mu, c)
    end
    E(t) = (k = zeros(BigFloat, r, N); k[:, n+(t-1)*r+1:n+t*r] = Matrix{BigFloat}(I, r, r); k)
    function given(last, first=1)
        rows = [(i, t) for t in first:last for i in axes(Y, 1) if !isnan(Y[i, t])]
        isempty(rows) && return nothing
        C = vcat((B(Z[i:i, :]) * A[t] for (i, t) in rows)...)
        V = C * S * C'
        for (a, (i, t)) in enumerate(rows), (b, (j, s)) in enumerate(rows); t == s && (V[a, b] += H[i, j]); end
        v = [B(Y[i, t]) - (B(Z[i:i, :]) * mu[t])[1] for (i, t) in rows]
        F = lu(V)
        w = S * (C' * (F \ v))
        -(length(rows) * log(2 * BigFloat(pi)) + log(abs(det(F))) + dot(v, F \ v)) / 2, w
    end
    all_ = given(T)
    ll = all_[1] - (skip == 0 ? 0 : (g = given(skip); g === nothing ? 0 : g[1]))
    updated = zeros(n, T)
    for t in 1:T; g = given(t); updated[:, t] = Float64.(mu[t] + (g === nothing ? zeros(BigFloat, n) : A[t] * g[2])); end
    (ll=Float64(ll), states=hcat((Float64.(mu[t] + A[t] * all_[2]) for t in 1:T)...), shocks=hcat((Float64.(E(t) * all_[2]) for t in 1:T)...), updated=updated,
     state0=P1 === nothing ? Float64.(B(a0) + all_[2][1:n]) : nothing)
end
"The matrices of `r` for `exact30`: `sc`, `va`: scales of e and standard deviations of u by period, as in the block."
function parts30(r; first=1, scales=Dict(1 => 6.0, 6 => 0.3, 7 => 0.3), sds=Dict(1 => 2.5, 9 => 0.1))
    Q = Matrix(Diagonal([0.64, 1.0]))
    T = size(r.s.data, 1)
    Qs = [Matrix(Diagonal([0.64 * get(scales, t + first - 1, 1.0)^2, get(sds, t + first - 1, 1.0)^2])) for t in 1:T]
    Z = zeros(2, length(r.m.endo_names)); for (i, k) in enumerate(r.s.obs_index); Z[i, k] = 1; end
    r.s.G, r.s.H, Z, Q, Qs, r.s.me_cov, permutedims(r.s.data)
end
lyap30(G, V) = reshape((I(length(V)) - kron(G, G)) \ vec(V), size(V))
"The largest difference between JDyn's result and the exact one, relative to the largest value (states, shocks, updated states)."
off30(r, x; first=1) = maximum(maximum(abs, a[:, first:end] - b[:, first:end]) / maximum(abs, b) for (a, b) in
                               ((permutedims(r.s.smoothed), x.states), (permutedims(r.s.shocks), x.shocks), (permutedims(r.s.updated), x.updated)))
"The largest relative difference from Octave's case `c`."
function octave30(r, c)
    o, m = O30[c], r.m
    ix = Dict(v => i for (i, v) in enumerate(m.endo_names)); ex = Dict(v => i for (i, v) in enumerate(m.exo_names))
    d = abs(r.ll - o["ll"]) / abs(o["ll"])
    for (f, a, id, names) in (("sm", r.s.smoothed, ix, "xqzs"), ("up", r.s.updated, ix, "xqzs"), ("sh", r.s.shocks, ex, "eu")), n in names
        b = vec(o[f*"_"*n])
        d = max(d, maximum(abs, a[:, id[string(n)]] - b) / maximum(abs, b))
    end
    d
end
const HID = "heteroskedastic-first-period"

@testset "a changed variance in the first period: the note's model" begin
    text(p) = "var x y; varexo e u; varobs y; parameters rho; rho=0.9;\nmodel; x=rho*x(-1)+e; y=x+u; end;\nshocks; var e; stderr 1; var u; stderr 0.5; end;\n" *
              "estimated_params; rho, 0.9, normal_pdf, 0.9, 0.05; end;\nheteroskedastic_shocks; var e; periods $p; scales 25; end;\n"
    Y = reshape([6.0, 5.0, 5.2, 4.0, 3.1, 3.5, 2.2, 1.0, 1.4, 0.3], :, 1)
    function go(p; rep=false, kw...)
        m = build(text(p)); rep && (m.matlab_options["replicate_dynare_bugs"] = true)
        est = silent30(() -> JDyn.Estimation(m; data=Y, order=1, mode_compute=0, mh_replic=0, heteroskedastic_filter=true, kw...))
        ids30(() -> (JDyn.log_posterior(est, est.x0), JDyn.smooth(m, Y; estimation=est, theta=est.x0, replicate_dynare_bugs=rep)))
    end
    (lp, s), ids = go(1)
    @test ids == [HID]                                                            # one warning for the likelihood and the smoother
    @test lp ≈ -13.5416 atol = 5e-5
    @test s.shocks[1, 1] ≈ 5.909 atol = 5e-4
    @test s.smoothed[1, 1] ≈ 5.949 atol = 5e-4
    (lp, s), ids = go(1; rep=true)                                               # Octave: -14.3742, 679.1, 5.718
    @test ids == [HID]
    @test lp ≈ -14.3742 atol = 5e-5
    @test s.shocks[1, 1] ≈ 679.1 atol = 0.05
    @test s.smoothed[1, 1] ≈ 5.718 atol = 5e-4
    (a, sa), ids = go(2)
    (b, sb), _ = go(2; rep=true)
    @test isempty(ids) && a == b && sa.shocks == sb.shocks
    @test a ≈ -17.4211 atol = 5e-5
    # the change in the first observation used: `periods` counts from the start of the data file, as in Dynare
    @test go(3; first_obs=3, nobs=8)[2] == [HID] && isempty(go(1; first_obs=3, nobs=8)[2])
end

@testset "a changed variance in the first period: $name" for (name, ref, kw) in (
        ("multivariate", "h1", (;)), ("univariate", "h2", (kalman_algo=2,)),
        ("missing data", "h1m", (data=data30("dmiss"),)), ("missing data, univariate", "h2m", (data=data30("dmiss"), kalman_algo=2)),
        ("no data in the first period", "h1n", (data=data30("dnone"),)),
        ("correlated measurement errors", "hc1", (corr=true,)), ("correlated measurement errors, univariate", "hc2", (corr=true, kalman_algo=2)),
        ("lik_init=2", "hl2", (lik_init=2,)), ("lik_init=2, known state", "h0", (lik_init=2, Harvey_scale_factor=0)),
        ("lik_init=4", "hl4", (lik_init=4,)), ("presample", "hp", (presample=3,)),
        ("smoother_redux", "hr", (smoother=(smoother_redux=true,),)))
    r = run30(; kw...)
    G, Hs, Z, Q, Qs, H, Y = p = parts30(r)
    known = haskey(kw, :Harvey_scale_factor)
    P1 = get(kw, :lik_init, 1) == 2 ? 10.0 * I(6) : get(kw, :lik_init, 1) == 4 ? JDyn.JDynCore._kalman_steady_state(G, Hs, Q, r.s.obs_index, H) : nothing
    x = known ? exact30(p...; P0=zeros(6, 6)) : P1 === nothing ? exact30(p...; P0=lyap30(G, Hs * Q * Hs'), skip=get(kw, :presample, 0)) : exact30(p...; P1=Matrix(P1))
    @test r.ll ≈ x.ll rtol = 1e-9
    @test off30(r, x) < 1e-8
    x.state0 === nothing || @test r.s.init_state[[1, 2]] ≈ x.state0[[1, 2]] atol = 1e-8
    if known                                                                      # the first smoothed shocks are right in Dynare, the likelihood is not
        @test r.ids[1] == [HID] && isempty(r.ids[2])
    else
        @test r.ids[1] == [HID] && HID in r.ids[2]
    end
    d = run30(; kw..., replicate=true)
    @test HID in d.ids[1]
    @test octave30(d, ref) < 1e-8
    @test abs(d.ll - r.ll) > 1e-3
end

@testset "a changed variance in the first period: diffuse start, $name" for (name, ref, kw) in (
        ("kalman_algo=3", "hd3", (kalman_algo=3,)), ("kalman_algo=4", "hd4", (kalman_algo=4,)), ("missing data", "hd3m", (kalman_algo=3, data=data30("dmiss"))),
        ("correlated measurement errors", "hd4c", (kalman_algo=4, corr=true)))
    kw = merge(kw, (diffuse_filter=true, rho=1))
    later = replace(HET30, "periods 1, 6:7; scales 6, 0.3" => "periods 6:7; scales 0.3", "periods 1, 9; values 2.5, 0.1" => "periods 9; values 0.1")
    r, r0 = run30(; kw...), run30(; kw..., het=later)
    # the variance of the unit root in period 0 is 1e14; the constant of the diffuse likelihood drops out of the difference from the run without a change in period 1
    P0 = Matrix(Diagonal([1e14, 0.64, 0, 0, 0, 0]))
    x = exact30(parts30(r)...; P0=P0)
    x0 = exact30(parts30(r0; scales=Dict(6 => 0.3, 7 => 0.3), sds=Dict(9 => 0.1))...; P0=P0)
    @test r.ll - r0.ll ≈ x.ll - x0.ll atol = 1e-7
    @test off30(r, x) < 1e-7 && off30(r0, x0) < 1e-7
    @test r.ids[1] == [HID] && !(HID in r.ids[2]) && !(HID in vcat(r0.ids...))       # the smoother was right already
    d = run30(; kw..., replicate=true)
    @test d.ids[1] == [HID] && !(HID in d.ids[2])
    @test octave30(d, ref) < 1e-8
end

@testset "a changed variance in the first period: lik_init=5, and the uncertainty of the smoothed states" begin
    r = run30(; lik_init=5, rho=1)
    G, Hs, Z, Q, Qs, H, Y = p = parts30(r)
    # with a unit root lik_init=5 gives the variables that it moves the variance 10, and the others their stationary one (q alone here)
    P1 = Matrix(10.0 * I(6)); P1[2, 2] = 0.64
    x = exact30(p...; P1=P1)
    @test r.ll ≈ (l = exact30(p...; P1=P1).ll) rtol = 1e-9
    @test maximum(abs, permutedims(r.s.shocks) - x.shocks) < 1e-8
    @test HID in r.ids[1] && r.ids[2] == [HID]                                     # (the likelihood: lik-init-5-pstar-nunit too)
    # shocks with more variance than lik_init=2 gives the first state (10), switched off in the first period: still a covariance matrix
    big = ("var e; stderr 0.8;" => "var e; stderr 5;", "periods 1, 6:7; scales 6, 0.3" => "periods 1; scales 0.1", "periods 1, 9; values 2.5, 0.1" => "periods 9; values 0.1")
    a, b = (run30(; lik_init=2, kalman_algo=k, edits=big) for k in (1, 2))
    @test isfinite(a.ll) && a.ll ≈ b.ll && a.s.shocks ≈ b.s.shocks
    G, Hs, Z, _, _, H, Y = parts30(a)
    Q, Q1 = Diagonal([25.0, 1]), Diagonal([0.25, 1])
    F = eigen(Symmetric(10.0 * I(6) - Hs * Q * Hs')); rest = F.vectors * Diagonal(max.(F.values, 0)) * F.vectors'
    @test a.ll ≈ run30(; lik_init=2, edits=big, kalman_algo=2).ll && minimum(F.values) < -1
    x = exact30(G, Hs, Z, Q, [t == 1 ? Q1 : t == 9 ? Diagonal([25.0, 0.01]) : Q for t in 1:14], H, Y; P1=Matrix(rest + Hs * Q * Hs'))
    @test maximum(abs, permutedims(a.s.shocks) - x.shocks) < 1e-8
    # lik_init=5 and smaller variances: finite, and the same with both filters
    a, b = (run30(; lik_init=5, rho=1, kalman_algo=k, edits=("periods 1, 6:7; scales 6, 0.3" => "periods 1; scales 0.1", "values 2.5, 0.1" => "values 0.2, 0.1")) for k in (1, 2))
    @test isfinite(a.ll) && a.ll ≈ b.ll && a.s.shocks ≈ b.s.shocks && maximum(abs, a.s.shocks[1, :]) < 1
    # smaller variances in the first period: every start
    small = ("periods 1, 6:7; scales 6, 0.3" => "periods 1, 6:7; scales 0.1, 0.3", "values 2.5, 0.1" => "values 0.2, 0.1")
    sc, sd = Dict(1 => 0.1, 6 => 0.3, 7 => 0.3), Dict(1 => 0.2, 9 => 0.1)
    for kw in ((;), (lik_init=2,), (lik_init=2, Harvey_scale_factor=0), (lik_init=4,))
        r = run30(; kw..., edits=small)
        G, Hs, Z, Q, Qs, H, Y = p = parts30(r; scales=sc, sds=sd)
        x = length(kw) == 2 ? exact30(p...; P0=zeros(6, 6)) : isempty(kw) ? exact30(p...; P0=lyap30(G, Hs * Q * Hs')) :
            exact30(p...; P1=kw.lik_init == 2 ? Matrix(10.0 * I(6)) : JDyn.JDynCore._kalman_steady_state(G, Hs, Q, r.s.obs_index, H))
        @test r.ll ≈ x.ll rtol = 1e-9
        @test off30(r, x) < 1e-8
    end
    later = ("periods 1, 6:7; scales 6, 0.3" => "periods 6:7; scales 0.3", "periods 1, 9; values 2.5, 0.1" => "periods 9; values 0.1")
    P0 = Matrix(Diagonal([1e14, 0.64, 0, 0, 0, 0]))
    for k in (3, 4)
        r, r0 = (run30(; kalman_algo=k, diffuse_filter=true, rho=1, edits=e) for e in (small, later))
        x, x0 = exact30(parts30(r; scales=sc, sds=sd)...; P0=P0), exact30(parts30(r0; scales=Dict(6 => 0.3, 7 => 0.3), sds=Dict(9 => 0.1))...; P0=P0)
        @test r.ll - r0.ll ≈ x.ll - x0.ll atol = 1e-7
        @test off30(r, x) < 1e-7
    end
    # State_uncertainty and Variance, and that of the state of period 0: the first period alone, so that one regression gives them
    for algo in (1, 2)
        r = run30(; data=data30()[1:1, :], kalman_algo=algo, smoother=(smoothed_state_uncertainty=true, filter_covariance=true))
        G, Hs, Z, Q, Qs, H, Y = parts30(r)
        P0 = lyap30(G, Hs * Q * Hs')
        P = G * P0 * G' + Hs * Qs[1] * Hs'
        K = inv(Z * P * Z' + H)
        @test r.s.Variance[:, :, 1] ≈ P atol = 1e-9
        @test r.s.State_uncertainty[:, :, 1] ≈ P - P * Z' * K * Z * P atol = 1e-9
        @test r.s.Init_State_uncertainty ≈ P0 - P0 * G' * Z' * K * Z * G * P0 atol = 1e-9
    end
end

const RID = "redux-filter-initial-state"
@testset "smoother_redux with an initial state: $name" for (name, ref, kw) in (
        ("multivariate", "r1", (;)), ("univariate", "r2", (kalman_algo=2,)), ("no data in the first period", "r1n", (data=data30("dnone"),)),
        ("missing data", "r1m", (data=data30("dmiss"),)), ("known state", "r0", (lik_init=2, Harvey_scale_factor=0)), ("changing variances", "r1h", (het=HET30,)))
    kw = merge((het="", fis=FIS30), kw)
    r = run30(; kw..., smoother=(smoother_redux=true,))
    full = run30(; kw...)
    p = parts30(r; (isempty(kw.het) ? (scales=Dict{Int,Float64}(), sds=Dict{Int,Float64}()) : (;))...)
    a0 = [-1.0, 3, 0, 0, 0, 0]
    x = exact30(p...; P0=haskey(kw, :lik_init) ? zeros(6, 6) : lyap30(p[1], p[2] * p[4] * p[2]'), a0=a0)
    @test off30(r, x) < 1e-8 && off30(full, x) < 1e-8
    @test RID in r.ids[2] && !(RID in full.ids[2])
    d = run30(; kw..., smoother=(smoother_redux=true,), replicate=true)
    @test RID in d.ids[2]
    @test octave30(d, ref) < 1e-8
    @test abs(d.s.updated[1, 3] - r.s.updated[1, 3]) > 2 && d.s.smoothed[2:end, :] ≈ full.s.smoothed[2:end, :] || !isempty(kw.het)
end
@testset "smoother_redux with an initial state: diffuse start, and where nothing differs" begin
    for (algo, ref) in ((3, "d3r"), (4, "d4r"))
        kw = (het="", fis=FIS30, rho=1, diffuse_filter=true, kalman_algo=algo)
        d = run30(; kw..., smoother=(smoother_redux=true,), replicate=true)
        @test octave30(d, ref) < 1e-8
        r, full = run30(; kw..., smoother=(smoother_redux=true,)), run30(; kw...)
        @test r.s.smoothed ≈ full.s.smoothed
    end
    @test !(RID in run30(; het="", smoother=(smoother_redux=true,)).ids[2])                                      # no initial state
    # z depends on current states: q(-1) is a state that the model carries on
    @test !(RID in run30(; het="", fis=FIS30, edits=("q=e;" => "q=0.5*q(-1)+e;",), smoother=(smoother_redux=true,)).ids[2])
end

@testset "a changed variance in the first period: OccBin, a constraint that never binds" begin
    text = replace(text30(), "var x q z y1 s y2;" => "var x q z y1 s y2 r;", "model(linear);" => "model;", "y2=x-0.4*q; end;" => "y2=x-0.4*q; [name='r',relax='LB'] r=1.5*x;\n[name='r',bind='LB'] r=-1000; end;") *
           "occbin_constraints; name 'LB'; bind r<-1000; relax 1.5*x>-1000; end;\noccbin_setup(likelihood_periodic_solution, smoother_periodic_solution);\n"
    lin = run30()
    P1 = lyap30(lin.s.G, lin.s.H * Diagonal([0.64, 1.0]) * lin.s.H')
    x = exact30(parts30(lin)...; P0=P1)
    function occ(o; rep=false, base=nothing, kw...)
        local m, est, r, ids
        m = build(text); rep && (m.matlab_options["replicate_dynare_bugs"] = true)
        est = silent30(() -> JDyn.Estimation(m; data=data30(), order=1, mode_compute=0, mh_replic=0, heteroskedastic_filter=true, occbin=Dict{String,Any}(o...), kw...))
        r, ids = ids30(() -> JDyn.occbin_filter(est, est.x0; base_value=base))
        m, est, r, ids
    end
    late, off = "likelihood.first_period_occbin_update" => 4, "likelihood.use_updated_regime" => false
    # the update of OccBin makes the first prediction itself, with the first period's variances
    m, est, r, ids = occ(())
    @test -r.LIK ≈ x.ll rtol = 1e-8
    @test isempty(ids)
    @test -occ((); rep=true)[3].LIK ≈ x.ll rtol = 1e-8
    for o in ((late,), (off,))
        _, _, r, ids = occ(o)
        @test -r.LIK ≈ x.ll rtol = 1e-8
        @test ids == [HID]
        _, _, d, ids = occ(o; rep=true)
        @test ids == [HID]
        o == (late,) ? (@test -d.LIK ≈ O30["h1"]["ll"] rtol = 1e-8) : (@test abs(d.LIK - r.LIK) > 1e-3)     # (the number of Dynare's Kalman filter without OccBin)
    end
    # known state of period 0: the first prediction is R Q1 R' alone
    x0 = exact30(parts30(lin)...; P0=zeros(6, 6))
    for o in ((), (late,)); @test -occ(o; lik_init=2, Harvey_scale_factor=0)[3].LIK ≈ x0.ll rtol = 1e-8; end
    # the bound of the early rejection is one: a value above the threshold is not rejected
    for o in ((), (late,), (late, "likelihood.max_number_of_iterations" => 5))
        e = occ(o; base=x.ll - 1)[3]
        @test e.rejected_at == 0 && -e.LIK ≈ x.ll
        @test occ(o; base=x.ll + 1000)[3].rejected_at > 0
    end
    # the smoother: the piecewise one was right, the linear one before it was not
    s, ids = ids30(() -> JDyn.smooth(m, data30(); estimation=est, theta=est.x0))
    @test HID in ids
    @test maximum(abs, permutedims(s.smoothed[:, 1:6]) - x.states) < 1e-8 && maximum(abs, permutedims(s.shocks) - x.shocks) < 1e-8
    l = s.occbin.linear
    @test maximum(abs, permutedims(l.shocks) - x.shocks) < 1e-8
    @test maximum(abs, permutedims(s.occbin.smoother.linear_shocks) - x.shocks) < 1e-8 && maximum(abs, permutedims(s.occbin.smoother.linear_smoothed[:, 1:6]) - x.states) < 1e-8
    md, estd = occ((); rep=true)
    sd, _ = ids30(() -> JDyn.smooth(md, data30(); estimation=estd, theta=estd.x0, replicate_dynare_bugs=true))
    @test sd.shocks ≈ s.shocks && maximum(abs, sd.occbin.smoother.linear_shocks[1, :] - x.shocks[:, 1]) > 100
end

# ====================================================================== filter_initial_state with OccBin
# ref_rulings30d/occbin.mat: `<case>` has the .mod file, the log likelihood and the smoother of Dynare 7.2 (make_refs_occbin.py). In the cases ob* the bound is reached.
const OCC30 = matread(joinpath(R30, "occbin.mat"))
const TWICE = "occbin-initial-state-moved-twice"
const A0 = [-1.0, 3, 0, 0, 0, 0]
"Likelihood (a filter result), smoother and ids of a case; `edits`: of its .mod file."
function occ30(c; rep=false, edits=(), data=data30(occursin("datafile=dmiss", OCC30[c]["mod"]) ? "dmiss" : "dfull"), smooth=true, base=nothing, occbin=nothing, kw...)
    d = mktempdir()
    write(joinpath(d, "m.mod"), replace(OCC30[c]["mod"], edits...))
    for f in ("dfull", "dmiss"); cp(joinpath(R30, f * ".m"), joinpath(d, f * ".m")); end
    m = silent30(() -> JDyn.load(joinpath(d, "m.mod")))
    rep && (m.matlab_options["replicate_dynare_bugs"] = true)
    est = silent30(() -> JDyn.Estimation(m; (occbin === nothing ? (;) : (occbin=occbin,))..., kw...))
    r, i1 = ids30(() -> JDyn.occbin_filter(est, est.x0; base_value=base))
    s, i2 = smooth ? ids30(() -> JDyn.smooth(m, data; estimation=est, theta=est.x0, replicate_dynare_bugs=rep)) : (nothing, String[])
    (m=m, est=est, r=r, ll=-r.LIK, s=s, ids=(i1, i2))
end
function occ_octave(r, c; updated=true)
    o, d = OCC30[c], abs(r.ll - OCC30[c]["ll"]) / abs(OCC30[c]["ll"])
    ix(names) = Dict(v => i for (i, v) in enumerate(names))
    for (f, a, id, names) in (("sm", r.s.smoothed, ix(r.m.endo_names), "xqzs"), ("up", r.s.updated, ix(r.m.endo_names), "xqzs"), ("sh", r.s.shocks, ix(r.m.exo_names), "eu")), n in names
        f == "up" && !updated && continue
        b = vec(o[f*"_"*n]); d = max(d, maximum(abs, a[:, id[string(n)]] - b) / maximum(abs, b))
    end
    d
end

@testset "filter_initial_state with OccBin: the note's model" begin
    text = """
    var x y r; varexo e u; varobs y; parameters rho; rho=0.9;
    model; x=rho*x(-1)+e; y=x+u; [name='r',relax='LB'] r=1.5*x; [name='r',bind='LB'] r=-1000; end;
    occbin_constraints; name 'LB'; bind r<-1000; relax 1.5*x>-1000; end;
    steady_state_model; x=0; y=0; r=0; end;
    shocks; var e; stderr 1; var u; stderr 0.5; end;
    estimated_params; rho, 0.9, normal_pdf, 0.9, 0.05; end;
    filter_initial_state; x(0)=3; end;
    """
    Y = reshape([6.0, 5.0, 5.2, 4.0, 3.1, 3.5, 2.2, 1.0, 1.4, 0.3], :, 1)
    function lp(; rep=false, x0=3, occbin...)
        m = build(replace(text, "x(0)=3" => "x(0)=$x0")); rep && (m.matlab_options["replicate_dynare_bugs"] = true)
        est = silent30(() -> JDyn.Estimation(m; data=Y, order=1, mode_compute=0, mh_replic=0, occbin=Dict{String,Any}("likelihood." * String(k) => v for (k, v) in occbin)))
        ids30(() -> (JDyn.log_posterior(est, est.x0); JDyn.log_posterior(est, est.x0)))
    end
    a, ids = lp()
    @test a ≈ -12.1062 atol = 5e-5
    @test ids == [TWICE]                                                         # one warning for the run
    @test a ≈ lp(status=false)[1] rtol = 1e-8                                    # the Kalman filter without OccBin
    b, ids = lp(rep=true)
    @test b ≈ -12.2731 atol = 5e-5
    @test ids == [TWICE]
    @test b ≈ lp(x0=2.7)[1] rtol = 1e-10
    for rep in (false, true)                                                     # the first update later: right in Dynare
        c, ids = lp(rep=rep, first_period_occbin_update=5)
        @test c ≈ a rtol = 1e-10
        @test isempty(ids)
    end
    @test isempty(lp(x0=0)[2])
    @test lp(x0=0)[1] ≈ -14.3742 atol = 5e-5
    for v in (Inf, 5); @test lp(first_period_occbin_update=v)[1] ≈ a rtol = 1e-10; end
end

@testset "filter_initial_state with OccBin, a bound that is never reached: $c" for (c, how) in (
        ("o1", ""), ("o1m", ""), ("o4", ""), ("oo", ""), ("oh", "het"), ("oh4", "het"), ("oho", "het"), ("ok", "known"), ("ok4", "known"), ("oko", "known"), ("oH", "wide"))
    r = occ30(c)
    p = parts30(r; (how == "het" ? (;) : (scales=Dict{Int,Float64}(), sds=Dict{Int,Float64}()))...)
    G, Hs, Z, Q, Qs, H, Y = p
    P0 = how == "known" ? zeros(7, 7) : how == "wide" ? Matrix(10.0 * I(7)) : lyap30(G, Hs * Q * Hs')
    x = exact30(p...; P0=P0, a0=[A0; 0])
    @test r.ll ≈ x.ll rtol = 1e-9
    @test off30(r, x) < 1e-8
    # Dynare: likelihood and smoother
    d = occ30(c; rep=true)
    @test occ_octave(d, c) < 1e-8
    twice = !(c in ("o4", "oh4", "ok", "ok4", "oH"))
    @test (TWICE in r.ids[1]) == twice == (TWICE in d.ids[1])
    c == "oh4" || @test twice == (abs(d.ll - x.ll) > 1e-3)                          # (oh4: heteroskedastic-first-period)
    @test !(TWICE in r.ids[2]) && maximum(abs, r.s.smoothed - d.s.smoothed) < 1e-9          # Dynare's smoother starts from the right state
    # the bound of the early rejection
    e = occ30(c; smooth=false, base=r.ll - 1).r
    @test e.rejected_at == 0 && -e.LIK ≈ r.ll
    @test occ30(c; smooth=false, base=r.ll + 1000).r.rejected_at > 0
end

@testset "filter_initial_state with OccBin, a bound that is reached: $c" for c in ("ob", "obm", "obh", "ob4", "obo", "obk", "ob0")
    d = occ30(c; rep=true)
    @test occ_octave(d, c) < 1e-7
    @test any(!=(JDyn.JDynCore.base_regime(1)), d.r.regimes)
    r = occ30(c)
    @test maximum(abs, r.s.smoothed - d.s.smoothed) < 1e-7
    c in ("ob0", "obk", "ob4") || @test abs(r.ll - d.ll) > 1e-3
end
@testset "... the corrected likelihood is Dynare's from the state one period earlier: $c" for c in ("obs", "obsm", "obsh")
    # Dynare starts from T a: with x(0) = -2/0.9 and q(0) = 0 from x(0) = -2
    @test occ30(c; edits=("x(0)=-2/0.9;" => "x(0)=-2;",), smooth=false).ll ≈ OCC30[c]["ll"] rtol = 1e-8
    @test occ_octave(occ30(c; rep=true), c) < 1e-7
end

@testset "filter_initial_state with OccBin: the other filters" begin
    # Dynare's particle filter where nothing binds: the piecewise filter's distribution, from the right state
    for rep in (false, true)
        p = occ30("o1"; rep=rep, smooth=false, occbin=Dict{String,Any}("filter.particle.status" => true))
        @test p.r.particles !== nothing && TWICE in p.ids[1]
        @test p.ll ≈ occ30("o1"; rep=rep, smooth=false).ll atol = 0.05
    end
    # the inversion filter: exact from the known state that the block sets; Dynare ignores the block
    none = ("filter_initial_state; q(0)=3; x(0)=-1; end;" => "",)
    r, r0 = occ30("oiv"), occ30("oiv"; edits=none)
    G, Hs, Z, Q, Qs, H, Y = p = parts30(r; scales=Dict{Int,Float64}(), sds=Dict{Int,Float64}())
    for (q, a0) in ((r, [A0; 0]), (r0, zeros(7)))
        x = exact30(p...; P0=zeros(7, 7), a0=a0)
        @test q.ll ≈ x.ll rtol = 1e-6
        @test maximum(abs, permutedims(q.s.shocks) - x.shocks) < 1e-5 && maximum(abs, permutedims(q.s.smoothed) - x.states) < 1e-5
        @test q.s.init_state ≈ a0
    end
    d = occ30("oiv"; rep=true)
    @test d.ll == r0.ll && d.s.shocks == r0.s.shocks
    for (n, i) in (("e", 1), ("u", 2)), c in ("oiv", "oivb")
        q = c == "oiv" ? d : occ30(c; rep=true)
        @test maximum(abs, q.s.shocks[:, i] - vec(OCC30[c]["sh_$n"])) < 1e-5
    end
    # the simulation filters start from the unconditional distribution: a stop, not a block without effect
    for f in ("enkf", "particle"); @test_throws "filter_initial_state block is not supported" occ30("o1"; smooth=false, obc_filter=f, obc_method="news"); end
end

@testset "estimated initial states with OccBin: the same start" begin
    text = replace(OCC30["o1"]["mod"], "filter_initial_state; q(0)=3; x(0)=-1; end;" => "")
    x = exact30(parts30(occ30("ok"); scales=Dict{Int,Float64}(), sds=Dict{Int,Float64}())...; P0=zeros(7, 7), a0=[A0; 0])
    for (o, right) in ((Dict{String,Any}(), true), (Dict{String,Any}("likelihood.first_period_occbin_update" => 4), true), (Dict{String,Any}("likelihood.use_updated_regime" => false), false)),
        rep in (false, true)

        m = build(text); rep && (m.matlab_options["replicate_dynare_bugs"] = true)
        est = silent30(() -> JDyn.Estimation(m; data=data30(), order=1, mode_compute=0, mh_replic=0, estimate_initial_states_endogenous_prior=true, posterior_sampling_method="slice", occbin=o))
        th = copy(est.x0)
        for (i, v) in enumerate(m.endo_names), (n, a) in (("x", -1.0), ("q", 3.0)); v == n || continue
            k = findfirst(j -> (t = copy(th); t[j] += 1; JDyn.JDynCore._init_state_deviation(est, t, zeros(7))[i] != JDyn.JDynCore._init_state_deviation(est, th, zeros(7))[i]), eachindex(th))
            th[k] = a
        end
        r, ids = ids30(() -> JDyn.occbin_filter(est, th))
        @test (TWICE in ids) == !right
        @test isapprox(-r.LIK, x.ll; rtol=1e-8) == (right || !rep)
    end
end

@testset "filter_initial_state with OccBin: the smoother after MCMC" begin
    e = ("mh_replic=0" => "mh_replic=60,mh_nblocks=1,mh_drop=0.2,mh_jscale=0.5", "cova_compute=0" => "cova_compute=1", "mode_compute=0" => "mode_compute=4")
    d = mktempdir(); foreach(f -> cp(joinpath(R30, f), joinpath(d, f)), ("dfull.m",))
    write(joinpath(d, "m.mod"), "options_.smoothed_state_uncertainty=true;\n" * replace(OCC30["ob"]["mod"], e...))
    ws, ids = ids30(() -> JDyn.dynare(joinpath(d, "m.mod")))
    @test TWICE in ids
    z = ws.oo_.SmoothedVariables.Mean.z
    @test abs(z[1] - 2.4) < 0.4                                                  # (-0.28 without the block)
end

# The same bug without a block: with a state of period 0 that is known exactly, the steady state, and use_updated_regime = 0 (ok0, k0h, k0m, k0b).
@testset "OccBin from the known steady state, a bound that is never reached: $c" for c in ("k0", "k04", "k0i", "k4o", "ok0", "k0h", "k0m")
    r, d = occ30(c), occ30(c; rep=true)
    x = exact30(parts30(r; (c == "k0h" ? (;) : (scales=Dict{Int,Float64}(), sds=Dict{Int,Float64}()))...)...; P0=zeros(7, 7), a0=zeros(7))
    @test r.ll ≈ x.ll rtol = 1e-9
    @test off30(r, x) < 1e-8
    @test occ_octave(d, c) < 1e-8
    wrong = c in ("ok0", "k0h", "k0m")
    @test (TWICE in r.ids[1]) == wrong == (TWICE in d.ids[1])
    @test wrong == (abs(d.ll - x.ll) > 1e-3)
    @test !(TWICE in r.ids[2]) && maximum(abs, r.s.smoothed - d.s.smoothed) < 1e-9          # Dynare's smoother is right
end
@testset "... a bound that is reached: $c" for (c, wrong) in (("k0b", true), ("k4b", false))
    r, d = occ30(c), occ30(c; rep=true)
    @test occ_octave(d, c) < 1e-7
    @test any(!=(JDyn.JDynCore.base_regime(1)), d.r.regimes)
    @test (abs(r.ll - d.ll) > 1) == wrong == (TWICE in r.ids[1])
end

@testset "smoother_redux with a known state of period 0" begin
    kw = (het="", lik_init=2, Harvey_scale_factor=0)
    r, d = (run30(; kw..., smoother=(smoother_redux=true,), replicate=rep) for rep in (false, true))
    full = run30(; kw...)
    @test octave30(d, "r00") < 1e-8 && octave30(full, "f00") < 1e-8
    @test d.s.updated[1, 3] ≈ -0.421228 atol = 1e-6
    @test abs(r.s.updated[1, 3]) < 1e-12 && r.s.updated ≈ full.s.updated && r.s.smoothed ≈ d.s.smoothed
    @test r.ids[2] == d.ids[2] == [RID] && isempty(full.ids[2])
    @test !(RID in run30(; kw..., data=data30("dnone"), smoother=(smoother_redux=true,)).ids[2])       # no data in period 1: nothing to update
end

@testset "online sampler: too few effective particles" begin
    RC30, P = JDyn.JDynCore, joinpath(@__DIR__, "ref_smc", "online_l1")
    function run_(N; replicate=false, nobs=8, second=0)
        d = mktempdir(); foreach(f -> cp(joinpath(P, f), joinpath(d, f)), ("l1.mod", "dat.csv"))
        l = Test.TestLogger(min_level=Logging.Warn)
        r = with_logger(l) do
            m = JDyn.load(joinpath(d, "l1.mod"))
            replicate && (m.matlab_options["replicate_dynare_bugs"] = true)
            JDyn.sample_smc(JDyn.Estimation(m; smoother=false, forecast=0, nobs=nobs); seed=2, sampler_options="'particles',$N,'second_resampling',$second")
        end
        r, [string(x.message) for x in l.logs if x.group == :online_particles]
    end
    r, w = run_(200)
    @test length(w) == 1 && size(r.particles, 1) == 200                          # once, though five periods are concerned, and the run goes on
    k = match(r"in period (\d+) .* particles is ([\d.]+), for (\d+) estimated parameters", w[1])
    @test k !== nothing && k[1] == "2" && parse(Float64, k[2]) <= 4 && k[3] == "4" && occursin("docs/ONLINE.md", w[1])
    @test length(run_(40; second=1, nobs=2)[2]) == 1                                    # the weights before the resampling, which makes them equal
    @test isempty(run_(200; replicate=true)[2])
    @test isempty(run_(200; nobs=1)[2])
    # 1/sum(w^2): n equal weights count n, and exactly as many as there are parameters is too few
    say(w, n) = with_logger(() -> RC30._online_few_particles(w, n, 1), NullLogger())
    @test !say(fill(0.2, 5), 4) && say(fill(0.25, 4), 4) && say([0.7, 0.3, 0, 0, 0, 0], 2) && !say([0.5, 0.25, 0.25], 2)
end

@testset "lik_init 4 and 5 with OccBin: a stop, not the start of lik_init = 2" begin
    text = replace(text30(; het=""), "var x q z y1 s y2;" => "var x q z y1 s y2 r;", "model(linear);" => "model;",
                   "y2=x-0.4*q; end;" => "y2=x-0.4*q; [name='r',relax='LB'] r=1.5*x;\n[name='r',bind='LB'] r=-1000; end;") *
           "occbin_constraints; name 'LB'; bind r<-1000; relax 1.5*x>-1000; end;\n"
    est(i) = silent30(() -> JDyn.Estimation(build(text); data=data30(), order=1, mode_compute=0, mh_replic=0, lik_init=i))
    @test est(2) isa JDyn.Estimation
    for i in (4, 5); @test_throws "lik_init = $i is not supported with OccBin" est(i); end
end
